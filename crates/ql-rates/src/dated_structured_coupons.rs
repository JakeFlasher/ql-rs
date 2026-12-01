//! Dated digital IBOR/CMS coupons, IBOR/RFR range-accrual coupons, and FX-correlated quanto
//! rate coupon pricers (`DigitalIborCoupon`, `DigitalCmsCoupon`, `RangeAccrualFloatersCoupon`,
//! `BlackIborQuantoCouponPricer`).

use crate::{
    CmsError, CmsMarginalPricer, CmsPayoff, DatedCapFloorStrike, DatedCmsCoupon, DatedCmsTerms,
    DatedSwapIndex, DatedSwapIndexMarket, SwaptionVolQuery, SwaptionVolQuote,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, SwapValuationDates,
    TodayFixing, YieldTermStructure, forecast_log_growth,
};
use ql_instruments::{IborCoupon, IborCouponError, IborTiming, IndexMarket};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError};
use ql_vol::{OptionletError, OptionletModel};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StructuredCouponError {
    #[error("invalid digital, range-accrual, or quanto coupon terms")]
    InvalidTerms,
    #[error("invalid settlement, observation, or volatility dates")]
    InvalidDates,
    #[error("invalid call-spread replication gap or non-monotone digital spread")]
    InvalidReplication,
    #[error("invalid FX volatility or correlation outside [-1, 1]")]
    InvalidQuanto,
    #[error("nonfinite structured coupon value")]
    InvalidValue,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Cms(#[from] CmsError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigitalPosition {
    Long,
    Short,
}

impl DigitalPosition {
    #[inline]
    pub fn sign(self) -> f64 {
        match self {
            Self::Long => 1.0,
            Self::Short => -1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DigitalPayoffKind<T: Real = f64> {
    /// Fixed payoff rate when the digital condition is met (`isCallCashOrNothing_` in QuantLib).
    CashOrNothing(T),
    /// Pays the geared coupon rate $R = g \cdot I + s$ when the digital condition is met.
    AssetOrNothing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallSpreadKind {
    /// Central finite difference `[K - gap/2, K + gap/2]` (`Replication::Central`).
    Central,
    /// Left one-sided spread `[K - gap, K]`.
    Left,
    /// Right one-sided spread `[K, K + gap]`.
    Right,
    /// Position-aware sub-replication (`Replication::Sub` in QuantLib `DigitalCoupon`).
    Sub,
    /// Position-aware super-replication (`Replication::Super` in QuantLib `DigitalCoupon`).
    Super,
}

/// Call/put-spread replication settings matching QuantLib `DigitalReplication`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallSpreadReplication {
    pub kind: CallSpreadKind,
    pub gap: f64,
}

impl Default for CallSpreadReplication {
    fn default() -> Self {
        Self {
            kind: CallSpreadKind::Central,
            gap: 1e-4,
        }
    }
}

impl CallSpreadReplication {
    pub fn new(kind: CallSpreadKind, gap: f64) -> Result<Self, StructuredCouponError> {
        if !gap.is_finite() || gap <= 0.0 {
            return Err(StructuredCouponError::InvalidReplication);
        }
        Ok(Self { kind, gap })
    }
    pub fn central(gap: f64) -> Result<Self, StructuredCouponError> {
        Self::new(CallSpreadKind::Central, gap)
    }
    pub fn left(gap: f64) -> Result<Self, StructuredCouponError> {
        Self::new(CallSpreadKind::Left, gap)
    }
    pub fn right(gap: f64) -> Result<Self, StructuredCouponError> {
        Self::new(CallSpreadKind::Right, gap)
    }
    pub fn sub(gap: f64) -> Result<Self, StructuredCouponError> {
        Self::new(CallSpreadKind::Sub, gap)
    }
    pub fn super_replication(gap: f64) -> Result<Self, StructuredCouponError> {
        Self::new(CallSpreadKind::Super, gap)
    }

    pub(crate) fn valid(self) -> bool {
        self.gap.is_finite() && self.gap > 0.0
    }

    /// Return `(left_eps, right_eps)` around `strike` (`[K - left_eps, K + right_eps]`)
    /// matching QuantLib `DigitalCoupon` lines 107–173.
    pub(crate) fn epsilons(self, is_call: bool, position: DigitalPosition) -> (f64, f64) {
        let g = self.gap;
        match self.kind {
            CallSpreadKind::Central => (0.5 * g, 0.5 * g),
            CallSpreadKind::Left => (g, 0.0),
            CallSpreadKind::Right => (0.0, g),
            CallSpreadKind::Sub => match (is_call, position) {
                (true, DigitalPosition::Long) | (false, DigitalPosition::Short) => (0.0, g),
                (true, DigitalPosition::Short) | (false, DigitalPosition::Long) => (g, 0.0),
            },
            CallSpreadKind::Super => match (is_call, position) {
                (true, DigitalPosition::Long) | (false, DigitalPosition::Short) => (g, 0.0),
                (true, DigitalPosition::Short) | (false, DigitalPosition::Long) => (0.0, g),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DigitalValuationMethod {
    /// Exact analytical digital density under `OptionletModel` (`Normal` or `ShiftedLognormal`).
    ExactDensity,
    /// Call/put-spread replication matching QuantLib `DigitalCoupon`.
    CallSpread(CallSpreadReplication),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DigitalOptionLeg<T: Real = f64> {
    pub strike: T,
    pub position: DigitalPosition,
    pub include_atm: bool,
    pub payoff: DigitalPayoffKind<T>,
}

impl<T: Real> DigitalOptionLeg<T> {
    fn valid(&self) -> bool {
        self.strike.all_lanes_finite()
            && match self.payoff {
                DigitalPayoffKind::CashOrNothing(c) => c.all_lanes_finite(),
                DigitalPayoffKind::AssetOrNothing => true,
            }
    }

    fn realized_payoff(&self, underlying_rate: T, is_call: bool) -> T {
        let diff = if is_call {
            underlying_rate.val() - self.strike.val()
        } else {
            self.strike.val() - underlying_rate.val()
        };
        let triggered = diff > 1e-16 || (self.include_atm && diff.abs() <= 1e-16);
        if !triggered {
            return T::zero();
        }
        match self.payoff {
            DigitalPayoffKind::CashOrNothing(c) => c,
            DigitalPayoffKind::AssetOrNothing => underlying_rate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DigitalCouponSpec<T: Real = f64> {
    pub call: Option<DigitalOptionLeg<T>>,
    pub put: Option<DigitalOptionLeg<T>>,
    /// If `true`, excludes the underlying floating coupon rate from the coupon payout.
    pub naked_option: bool,
    pub method: DigitalValuationMethod,
}

impl<T: Real> DigitalCouponSpec<T> {
    pub fn valid(&self) -> bool {
        if self.call.is_none() && self.put.is_none() {
            return false;
        }
        if let DigitalValuationMethod::CallSpread(r) = self.method
            && !r.valid()
        {
            return false;
        }
        self.call.as_ref().is_none_or(DigitalOptionLeg::valid)
            && self.put.as_ref().is_none_or(DigitalOptionLeg::valid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedDigitalCouponCash<T: Real = f64> {
    pub index_fixing: T,
    pub adjusted_fixing: T,
    pub underlying_rate: T,
    pub call_option_rate: T,
    pub put_option_rate: T,
    pub rate: T,
    pub amount: T,
    pub seasoned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedDigitalCouponValue<T: Real = f64> {
    pub cash: Option<DatedDigitalCouponCash<T>>,
    pub npv: T,
}

/// Analytical probability $\mathbb{P}(I > k)$ (if `tail_above` is `true`) or $\mathbb{P}(I < k)$
/// (if `false`) and vanilla option unit price under `OptionletModel<T>`.
fn exact_index_digital_and_vanilla<T: Real>(
    model: OptionletModel<T>,
    adjusted_forward: T,
    index_strike: T,
    expiry: f64,
    sigma: T,
    tail_above: bool,
) -> Result<(T, T), StructuredCouponError> {
    let vanilla = model.unit_price(adjusted_forward, index_strike, expiry, sigma, tail_above)?;
    let std_dev = sigma * expiry.sqrt();
    if std_dev.val() <= 0.0 {
        let diff = if tail_above {
            adjusted_forward.val() - index_strike.val()
        } else {
            index_strike.val() - adjusted_forward.val()
        };
        let prob = if diff > 0.0 {
            T::one()
        } else if diff < 0.0 {
            T::zero()
        } else {
            T::from_f64(0.5)
        };
        return Ok((prob, vanilla));
    }
    let prob = match model {
        OptionletModel::Normal => {
            let d = (adjusted_forward - index_strike) / std_dev;
            if tail_above {
                d.norm_cdf()
            } else {
                (-d).norm_cdf()
            }
        }
        OptionletModel::ShiftedLognormal { shift } => {
            let fs = adjusted_forward + shift;
            let ks = index_strike + shift;
            if fs.val() <= 0.0 || ks.val() < 0.0 {
                return Err(StructuredCouponError::InvalidTerms);
            }
            if ks.val() == 0.0 {
                return Ok((if tail_above { T::one() } else { T::zero() }, vanilla));
            }
            let d2 = ((fs / ks).ln() - std_dev * std_dev * 0.5) / std_dev;
            if tail_above {
                d2.norm_cdf()
            } else {
                (-d2).norm_cdf()
            }
        }
    };
    Ok((prob, vanilla))
}

fn evaluate_digital_spread<T: Real>(
    leg: DigitalOptionLeg<T>,
    is_call: bool,
    rep: CallSpreadReplication,
    mut vanilla_rate_option: impl FnMut(T, bool) -> Result<T, StructuredCouponError>,
) -> Result<T, StructuredCouponError> {
    let (eps_l, eps_r) = rep.epsilons(is_call, leg.position);
    let width = eps_l + eps_r;
    let k_lo = leg.strike - eps_l;
    let k_hi = leg.strike + eps_r;
    let step_prob = if is_call {
        (vanilla_rate_option(k_lo, true)? - vanilla_rate_option(k_hi, true)?) / width
    } else {
        (vanilla_rate_option(k_hi, false)? - vanilla_rate_option(k_lo, false)?) / width
    };
    match leg.payoff {
        DigitalPayoffKind::CashOrNothing(pay) => Ok(pay * step_prob),
        DigitalPayoffKind::AssetOrNothing => {
            if is_call {
                Ok(leg.strike * step_prob + vanilla_rate_option(leg.strike, true)?)
            } else {
                Ok(leg.strike * step_prob - vanilla_rate_option(leg.strike, false)?)
            }
        }
    }
}

fn evaluate_digital_exact<T: Real>(
    leg: DigitalOptionLeg<T>,
    is_call: bool,
    gearing: T,
    spread: T,
    adjusted_forward: T,
    mut exact_model_lookup: impl FnMut(T) -> Result<(OptionletModel<T>, T, f64), StructuredCouponError>,
) -> Result<T, StructuredCouponError> {
    let k_idx = (leg.strike - spread) / gearing;
    if !k_idx.all_lanes_finite() {
        return Err(StructuredCouponError::InvalidTerms);
    }
    let tail_above = is_call == (gearing.val() > 0.0);
    let (model, sigma, expiry) = exact_model_lookup(k_idx)?;
    let (prob, unit_opt) =
        exact_index_digital_and_vanilla(model, adjusted_forward, k_idx, expiry, sigma, tail_above)?;
    let rate_opt = gearing.abs() * unit_opt;
    match leg.payoff {
        DigitalPayoffKind::CashOrNothing(pay) => Ok(pay * prob),
        DigitalPayoffKind::AssetOrNothing => {
            if is_call {
                Ok(leg.strike * prob + rate_opt)
            } else {
                Ok(leg.strike * prob - rate_opt)
            }
        }
    }
}

/// Dated digital IBOR coupon (`DigitalIborCoupon`) supporting cash-or-nothing and asset-or-nothing
/// call/put legs, exact normal/shifted-lognormal digital density, and central/left/right/sub/super
/// call-spread replication, with seasoned fixing resolution.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedDigitalIborCoupon<T: Real = f64> {
    coupon: IborCoupon,
    notional: f64,
    gearing: T,
    spread: T,
    timing: Option<IborTiming<T>>,
    spec: DigitalCouponSpec<T>,
}

impl<T: Real> DatedDigitalIborCoupon<T> {
    pub fn new(
        coupon: IborCoupon,
        notional: f64,
        gearing: T,
        spread: T,
        timing: Option<IborTiming<T>>,
        spec: DigitalCouponSpec<T>,
    ) -> Result<Self, StructuredCouponError> {
        if !notional.is_finite()
            || notional <= 0.0
            || !gearing.all_lanes_finite()
            || gearing.val() == 0.0
            || !spread.all_lanes_finite()
            || !spec.valid()
        {
            return Err(StructuredCouponError::InvalidTerms);
        }
        Ok(Self {
            coupon,
            notional,
            gearing,
            spread,
            timing,
            spec,
        })
    }

    pub fn coupon(&self) -> &IborCoupon {
        &self.coupon
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn gearing(&self) -> T {
        self.gearing
    }
    pub fn spread(&self) -> T {
        self.spread
    }
    pub fn spec(&self) -> &DigitalCouponSpec<T> {
        &self.spec
    }

    /// Hypothetical digital IBOR coupon cash (with optional quanto adjustment on future fixings).
    pub fn cash_with_quanto<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        quanto: Option<&QuantoRateAdjustment<T>>,
        mut vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        if let Some(q) = quanto {
            q.validate()?;
        }
        let fixing_date = self.coupon.fixing_date();

        // Check seasoned / historical print first (matching QuantLib `DigitalCoupon::performCalculations`).
        let hist = self.coupon.index().historical_fixing(
            fixing_date,
            market.as_of,
            market.policy,
            market.history,
        )?;
        let expiry =
            if hist.is_some() || fixing_date <= market.as_of || fixing_date <= vol_reference {
                0.0
            } else {
                let t = vol_clock.year_fraction(vol_reference, fixing_date, None, None);
                if !t.is_finite() || t < 0.0 {
                    return Err(StructuredCouponError::InvalidDates);
                }
                t
            };

        if expiry == 0.0 {
            let base = self.coupon.value_with_timing(
                market,
                1.0,
                T::one(),
                T::zero(),
                if hist.is_some() { None } else { self.timing },
            )?;
            let adj = base.adjusted_fixing;
            let und_rate = self.gearing.mul_add(adj, self.spread);
            let call_rate = self
                .spec
                .call
                .map_or_else(T::zero, |c| c.realized_payoff(und_rate, true));
            let put_rate = self
                .spec
                .put
                .map_or_else(T::zero, |p| p.realized_payoff(und_rate, false));
            let call_csi = self.spec.call.map_or(0.0, |c| c.position.sign());
            let put_csi = self.spec.put.map_or(0.0, |p| p.position.sign());
            let rate = (if self.spec.naked_option {
                T::zero()
            } else {
                und_rate
            }) + call_rate * call_csi
                + put_rate * put_csi;
            let amount = rate * (self.coupon.accrual_fraction() * self.notional);
            if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
                return Err(StructuredCouponError::InvalidValue);
            }
            return Ok(DatedDigitalCouponCash {
                index_fixing: base.fixing,
                adjusted_fixing: adj,
                underlying_rate: und_rate,
                call_option_rate: call_rate,
                put_option_rate: put_rate,
                rate,
                amount,
                seasoned: true,
            });
        }

        let base = self
            .coupon
            .value_with_timing(market, 1.0, T::one(), T::zero(), self.timing)?;
        let raw_fixing = base.fixing;
        let mut adj_fixing = base.adjusted_fixing;
        if let Some(q) = quanto {
            let atm_sigma = vol_lookup(fixing_date, raw_fixing)?;
            adj_fixing = q.adjust_forward(adj_fixing, atm_sigma, expiry, model)?;
        }
        let und_rate = self.gearing.mul_add(adj_fixing, self.spread);

        let (call_rate, put_rate) = match self.spec.method {
            DigitalValuationMethod::CallSpread(rep) => {
                let mut rate_opt =
                    |rate_strike: T, is_cap: bool| -> Result<T, StructuredCouponError> {
                        let k = (rate_strike - self.spread) / self.gearing;
                        if !k.all_lanes_finite() {
                            return Err(StructuredCouponError::InvalidTerms);
                        }
                        let sigma = vol_lookup(fixing_date, k)?;
                        let call_on_idx = is_cap == (self.gearing.val() > 0.0);
                        Ok(self.gearing.abs()
                            * model.unit_price(adj_fixing, k, expiry, sigma, call_on_idx)?)
                    };
                let c = match self.spec.call {
                    Some(leg) => evaluate_digital_spread(leg, true, rep, &mut rate_opt)?,
                    None => T::zero(),
                };
                let p = match self.spec.put {
                    Some(leg) => evaluate_digital_spread(leg, false, rep, &mut rate_opt)?,
                    None => T::zero(),
                };
                (c, p)
            }
            DigitalValuationMethod::ExactDensity => {
                let mut exact_lk =
                    |k_idx: T| -> Result<(OptionletModel<T>, T, f64), StructuredCouponError> {
                        Ok((model, vol_lookup(fixing_date, k_idx)?, expiry))
                    };
                let c = match self.spec.call {
                    Some(leg) => evaluate_digital_exact(
                        leg,
                        true,
                        self.gearing,
                        self.spread,
                        adj_fixing,
                        &mut exact_lk,
                    )?,
                    None => T::zero(),
                };
                let p = match self.spec.put {
                    Some(leg) => evaluate_digital_exact(
                        leg,
                        false,
                        self.gearing,
                        self.spread,
                        adj_fixing,
                        &mut exact_lk,
                    )?,
                    None => T::zero(),
                };
                (c, p)
            }
        };

        let call_csi = self.spec.call.map_or(0.0, |c| c.position.sign());
        let put_csi = self.spec.put.map_or(0.0, |p| p.position.sign());
        let rate = (if self.spec.naked_option {
            T::zero()
        } else {
            und_rate
        }) + call_rate * call_csi
            + put_rate * put_csi;
        let amount = rate * (self.coupon.accrual_fraction() * self.notional);
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }

        Ok(DatedDigitalCouponCash {
            index_fixing: raw_fixing,
            adjusted_fixing: adj_fixing,
            underlying_rate: und_rate,
            call_option_rate: call_rate,
            put_option_rate: put_rate,
            rate,
            amount,
            seasoned: false,
        })
    }

    pub fn cash<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        self.cash_with_quanto(market, model, vol_reference, vol_clock, None, vol_lookup)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedDigitalCouponValue<T>, StructuredCouponError> {
        if !dates.valid(market.as_of, discount.reference_date()) {
            return Err(StructuredCouponError::InvalidDates);
        }
        let pay = self.coupon.payment_date();
        if !dates.entitled(pay)
            || self
                .coupon
                .ex_coupon_date()
                .is_some_and(|ex| ex <= dates.settlement)
        {
            return Ok(DatedDigitalCouponValue {
                cash: None,
                npv: T::zero(),
            });
        }
        let cash = self.cash(market, model, vol_reference, vol_clock, vol_lookup)?;
        let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(pay)?;
        let npv = cash.amount * df;
        if !npv.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }
        Ok(DatedDigitalCouponValue {
            cash: Some(cash),
            npv,
        })
    }
}

/// Dated digital CMS coupon (`DigitalCmsCoupon`) supporting `LinearTsr` and `Hagan` marginal CMS
/// convexity replication, exact normal/shifted-lognormal digital density, and call-spread
/// replication (`Central`, `Left`, `Right`, `Sub`, `Super`), plus seasoned fixing resolution.
#[derive(Clone, Debug)]
pub struct DatedDigitalCmsCoupon<T: Real = f64> {
    index: DatedSwapIndex,
    base_terms: DatedCmsTerms<T, CmsPayoff<T>>,
    plain_coupon: DatedCmsCoupon<T>,
    spec: DigitalCouponSpec<T>,
}

impl<T: Real> DatedDigitalCmsCoupon<T> {
    pub fn new(
        index: &DatedSwapIndex,
        terms: DatedCmsTerms<T, DigitalCouponSpec<T>>,
    ) -> Result<Self, StructuredCouponError> {
        if !terms.payoff.valid() || terms.gearing.val() == 0.0 {
            return Err(StructuredCouponError::InvalidTerms);
        }
        let spec = terms.payoff;
        let base_terms = DatedCmsTerms {
            start: terms.start,
            end: terms.end,
            payment: terms.payment,
            reference_period: terms.reference_period,
            ex_coupon: terms.ex_coupon,
            day_counter: terms.day_counter,
            fixing_days: terms.fixing_days,
            fixing_convention: terms.fixing_convention,
            in_arrears: terms.in_arrears,
            notional: terms.notional,
            gearing: terms.gearing,
            spread: terms.spread,
            payoff: CmsPayoff::Plain,
        };
        let plain_coupon = DatedCmsCoupon::new(index, base_terms.clone())?;
        Ok(Self {
            index: index.clone(),
            base_terms,
            plain_coupon,
            spec,
        })
    }

    pub fn fixing_date(&self) -> Date {
        self.plain_coupon.fixing_date()
    }
    pub fn payment_date(&self) -> Date {
        self.plain_coupon.payment_date()
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.plain_coupon.accrual_fraction()
    }
    pub fn spec(&self) -> &DigitalCouponSpec<T> {
        &self.spec
    }

    pub fn cash_with_quanto(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        pricer: CmsMarginalPricer<'_, T>,
        quanto: Option<&QuantoRateAdjustment<T>>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        if let Some(q) = quanto {
            q.validate()?;
        }
        if market.index.terms() != self.index.terms() {
            return Err(StructuredCouponError::InvalidTerms);
        }
        let as_of = market.ibor.as_of;
        let fixing = self.fixing_date();
        let (vol_ref, vol_clock) = match pricer {
            CmsMarginalPricer::LinearTsr(cfg) => (cfg.vol_reference, cfg.vol_clock),
            CmsMarginalPricer::Hagan(cfg) => (cfg.vol_reference, cfg.vol_clock),
        };

        // Check seasoned / historical swap fixing resolution.
        let is_seasoned = fixing < as_of
            || (fixing == as_of && market.today != TodayFixing::Forecast)
            || fixing <= vol_ref;
        if is_seasoned {
            let f = market
                .rate(fixing, self.index.tenor())
                .map_err(CmsError::from)?;
            let und_rate = self.base_terms.gearing.mul_add(f, self.base_terms.spread);
            let call_rate = self
                .spec
                .call
                .map_or_else(T::zero, |c| c.realized_payoff(und_rate, true));
            let put_rate = self
                .spec
                .put
                .map_or_else(T::zero, |p| p.realized_payoff(und_rate, false));
            let call_csi = self.spec.call.map_or(0.0, |c| c.position.sign());
            let put_csi = self.spec.put.map_or(0.0, |p| p.position.sign());
            let rate = (if self.spec.naked_option {
                T::zero()
            } else {
                und_rate
            }) + call_rate * call_csi
                + put_rate * put_csi;
            let amount = rate * (self.plain_coupon.accrual_fraction() * self.base_terms.notional);
            return Ok(DatedDigitalCouponCash {
                index_fixing: f,
                adjusted_fixing: f,
                underlying_rate: und_rate,
                call_option_rate: call_rate,
                put_option_rate: put_rate,
                rate,
                amount,
                seasoned: true,
            });
        }

        let expiry = vol_clock.year_fraction(vol_ref, fixing, None, None);
        if !expiry.is_finite() || expiry <= 0.0 {
            return Err(StructuredCouponError::InvalidDates);
        }

        // Plain CMS cash yields the foreign/base payment-measure adjusted CMS swap rate.
        let eval_cms =
            |cpn: &DatedCmsCoupon<T>,
             lk: &mut dyn FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>|
             -> Result<crate::CmsCash<T>, StructuredCouponError> {
                let c = match pricer {
                    CmsMarginalPricer::LinearTsr(cfg) => cpn.cash(market, cfg, lk)?,
                    CmsMarginalPricer::Hagan(cfg) => cpn.cash_hagan(market, cfg, lk)?,
                };
                Ok(c)
            };

        let plain_cash = eval_cms(&self.plain_coupon, &mut lookup)?;
        let raw_forward = plain_cash
            .index_fixing
            .ok_or(StructuredCouponError::InvalidValue)?;
        let mut adj_forward = plain_cash
            .adjusted_fixing
            .ok_or(StructuredCouponError::InvalidValue)?;
        let swap_length = f64::from(self.index.tenor().months()) / 12.0;

        if let Some(q) = quanto {
            let atm_q = lookup(SwaptionVolQuery {
                exercise: fixing,
                swap_length,
                strike: raw_forward,
                forward: raw_forward,
            })?;
            adj_forward = q.adjust_forward(adj_forward, atm_q.volatility, expiry, atm_q.model)?;
        }
        let und_rate = self
            .base_terms
            .gearing
            .mul_add(adj_forward, self.base_terms.spread);

        let (call_rate, put_rate) = match self.spec.method {
            DigitalValuationMethod::CallSpread(rep) => {
                let mut cms_rate_opt =
                    |rate_strike: T, is_cap: bool| -> Result<T, StructuredCouponError> {
                        if quanto.is_some() {
                            let k_idx =
                                (rate_strike - self.base_terms.spread) / self.base_terms.gearing;
                            let q = lookup(SwaptionVolQuery {
                                exercise: fixing,
                                swap_length,
                                strike: k_idx,
                                forward: raw_forward,
                            })?;
                            let call_on_idx = is_cap == (self.base_terms.gearing.val() > 0.0);
                            return Ok(self.base_terms.gearing.abs()
                                * q.model.unit_price(
                                    adj_forward,
                                    k_idx,
                                    expiry,
                                    q.volatility,
                                    call_on_idx,
                                )?);
                        }
                        let strike_spec = if is_cap {
                            DatedCapFloorStrike::Cap(rate_strike)
                        } else {
                            DatedCapFloorStrike::Floor(rate_strike)
                        };
                        let mut opt_terms = self.base_terms.clone();
                        opt_terms.payoff = CmsPayoff::Naked(strike_spec);
                        let opt_cpn = DatedCmsCoupon::new(&self.index, opt_terms)?;
                        Ok(eval_cms(&opt_cpn, &mut lookup)?.rate)
                    };
                let c = match self.spec.call {
                    Some(leg) => evaluate_digital_spread(leg, true, rep, &mut cms_rate_opt)?,
                    None => T::zero(),
                };
                let p = match self.spec.put {
                    Some(leg) => evaluate_digital_spread(leg, false, rep, &mut cms_rate_opt)?,
                    None => T::zero(),
                };
                (c, p)
            }
            DigitalValuationMethod::ExactDensity => {
                let mut exact_lk =
                    |k_idx: T| -> Result<(OptionletModel<T>, T, f64), StructuredCouponError> {
                        let q = lookup(SwaptionVolQuery {
                            exercise: fixing,
                            swap_length,
                            strike: k_idx,
                            forward: raw_forward,
                        })?;
                        Ok((q.model, q.volatility, expiry))
                    };
                let c = match self.spec.call {
                    Some(leg) => evaluate_digital_exact(
                        leg,
                        true,
                        self.base_terms.gearing,
                        self.base_terms.spread,
                        adj_forward,
                        &mut exact_lk,
                    )?,
                    None => T::zero(),
                };
                let p = match self.spec.put {
                    Some(leg) => evaluate_digital_exact(
                        leg,
                        false,
                        self.base_terms.gearing,
                        self.base_terms.spread,
                        adj_forward,
                        &mut exact_lk,
                    )?,
                    None => T::zero(),
                };
                (c, p)
            }
        };

        let call_csi = self.spec.call.map_or(0.0, |c| c.position.sign());
        let put_csi = self.spec.put.map_or(0.0, |p| p.position.sign());
        let rate = (if self.spec.naked_option {
            T::zero()
        } else {
            und_rate
        }) + call_rate * call_csi
            + put_rate * put_csi;
        let amount = rate * (self.plain_coupon.accrual_fraction() * self.base_terms.notional);
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }

        Ok(DatedDigitalCouponCash {
            index_fixing: raw_forward,
            adjusted_fixing: adj_forward,
            underlying_rate: und_rate,
            call_option_rate: call_rate,
            put_option_rate: put_rate,
            rate,
            amount,
            seasoned: false,
        })
    }

    pub fn cash(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        pricer: CmsMarginalPricer<'_, T>,
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        self.cash_with_quanto(market, pricer, None, lookup)
    }

    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: CmsMarginalPricer<'_, T>,
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedDigitalCouponValue<T>, StructuredCouponError> {
        if !dates.valid(market.ibor.as_of, discount.reference_date()) {
            return Err(StructuredCouponError::InvalidDates);
        }
        let pay = self.payment_date();
        if !dates.entitled(pay)
            || self
                .base_terms
                .ex_coupon
                .is_some_and(|ex| ex <= dates.settlement)
        {
            return Ok(DatedDigitalCouponValue {
                cash: None,
                npv: T::zero(),
            });
        }
        let cash = self.cash(market, pricer, lookup)?;
        let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(pay)?;
        let npv = cash.amount * df;
        if !npv.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }
        Ok(DatedDigitalCouponValue {
            cash: Some(cash),
            npv,
        })
    }
}

// ============================================================================
// DatedRangeAccrualCoupon
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeAccrualObservation {
    pub observation_date: Date,
    pub fixing_date: Date,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeObservationWindow {
    /// Exclude both `start` and `end` dates of the observation schedule (QuantLib `RangeAccrualFloatersCoupon`).
    InteriorOnly,
    /// Include `start` and interior dates, excluding `end` (`[d_0 .. d_{n-2}]`).
    StartToBeforeEnd,
    /// Include all dates in the supplied schedule.
    AllScheduleDates,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RangeAccrualPayoff<T: Real = f64> {
    /// Standard fixed-coupon range accrual: `accrual_rate * in_range_fraction + spread`.
    FixedRate { accrual_rate: T, spread: T },
    /// Corridor floater: each in-range observation $i$ pays `(gearing * X_i + spread) * w_i / W`, plus `base_spread`.
    FloatingObservation {
        gearing: T,
        spread: T,
        base_spread: T,
    },
    /// QuantLib `RangeAccrualFloatersCoupon` style: `gearing * period_forward * in_range_fraction + spread`.
    PeriodFloater { gearing: T, spread: T },
}

impl<T: Real> RangeAccrualPayoff<T> {
    fn valid(self) -> bool {
        match self {
            Self::FixedRate {
                accrual_rate,
                spread,
            } => accrual_rate.all_lanes_finite() && spread.all_lanes_finite(),
            Self::FloatingObservation {
                gearing,
                spread,
                base_spread,
            } => {
                gearing.all_lanes_finite()
                    && spread.all_lanes_finite()
                    && base_spread.all_lanes_finite()
            }
            Self::PeriodFloater { gearing, spread } => {
                gearing.all_lanes_finite() && spread.all_lanes_finite()
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeObservationDetail<T: Real = f64> {
    pub observation_date: Date,
    pub fixing_date: Date,
    pub forward_or_fixing: T,
    pub in_range_probability: T,
    pub rate_contribution: T,
    pub seasoned: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedRangeAccrualCash<T: Real = f64> {
    pub expected_in_range_fraction: T,
    pub rate: T,
    pub amount: T,
    pub known_observations: usize,
    pub future_observations: usize,
    pub observations: Vec<RangeObservationDetail<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedRangeAccrualValue<T: Real = f64> {
    pub cash: Option<DatedRangeAccrualCash<T>>,
    pub npv: T,
}

/// Dated range-accrual coupon on an IBOR or overnight/RFR [`RateIndex`], resolving seasoned
/// observations from [`ql_curves::IndexFixings`] and valuing future observations via smile
/// call-spread digital replication or exact normal/shifted-lognormal optionlets.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedRangeAccrualCoupon<T: Real = f64> {
    index: Arc<RateIndex>,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    accrual_fraction: f64,
    notional: f64,
    period_fixing_date: Date,
    observations: Vec<RangeAccrualObservation>,
    total_weight: f64,
    lower: T,
    upper: T,
    payoff: RangeAccrualPayoff<T>,
    method: DigitalValuationMethod,
}

impl<T: Real> DatedRangeAccrualCoupon<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: Arc<RateIndex>,
        start: Date,
        end: Date,
        payment: Date,
        ex_coupon: Option<Date>,
        day_counter: &DayCounter,
        notional: f64,
        fixing_days: u32,
        observations: Vec<RangeAccrualObservation>,
        lower: T,
        upper: T,
        payoff: RangeAccrualPayoff<T>,
        method: DigitalValuationMethod,
    ) -> Result<Self, StructuredCouponError> {
        if start >= end
            || payment < start
            || ex_coupon.is_some_and(|ex| ex > payment)
            || !notional.is_finite()
            || notional <= 0.0
            || observations.is_empty()
            || !lower.all_lanes_finite()
            || !upper.all_lanes_finite()
            || lower.val() >= upper.val()
            || !payoff.valid()
        {
            return Err(StructuredCouponError::InvalidTerms);
        }
        if let DigitalValuationMethod::CallSpread(r) = method
            && !r.valid()
        {
            return Err(StructuredCouponError::InvalidReplication);
        }
        let accrual_fraction = day_counter.year_fraction(start, end, Some(start), Some(end));
        if !accrual_fraction.is_finite() || accrual_fraction <= 0.0 {
            return Err(StructuredCouponError::InvalidDates);
        }
        let mut total_weight = 0.0;
        for obs in &observations {
            if !obs.weight.is_finite() || obs.weight <= 0.0 || obs.fixing_date > payment {
                return Err(StructuredCouponError::InvalidTerms);
            }
            total_weight += obs.weight;
        }
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return Err(StructuredCouponError::InvalidTerms);
        }
        let lag = i32::try_from(fixing_days).map_err(|_| StructuredCouponError::InvalidDates)?;
        let period_fixing_date = index.fixing_calendar().try_advance(
            start,
            Period::Days(-lag),
            BusinessDayConvention::Preceding,
            false,
        )?;
        Ok(Self {
            index,
            start,
            end,
            payment,
            ex_coupon,
            accrual_fraction,
            notional,
            period_fixing_date,
            observations,
            total_weight,
            lower,
            upper,
            payoff,
            method,
        })
    }

    /// Construct from an observation `Schedule` with uniform weights, deriving each observation's
    /// fixing date on the index fixing calendar by `fixing_days` business days.
    #[allow(clippy::too_many_arguments)]
    pub fn from_schedule(
        index: Arc<RateIndex>,
        start: Date,
        end: Date,
        payment: Date,
        ex_coupon: Option<Date>,
        day_counter: &DayCounter,
        notional: f64,
        fixing_days: u32,
        observation_schedule: &Schedule,
        window: RangeObservationWindow,
        lower: T,
        upper: T,
        payoff: RangeAccrualPayoff<T>,
        method: DigitalValuationMethod,
    ) -> Result<Self, StructuredCouponError> {
        let all = &observation_schedule.dates;
        let slice = match window {
            RangeObservationWindow::InteriorOnly => {
                if all.len() < 3 || all[0] != start || *all.last().unwrap() != end {
                    return Err(StructuredCouponError::InvalidDates);
                }
                &all[1..all.len() - 1]
            }
            RangeObservationWindow::StartToBeforeEnd => {
                if all.len() < 2 {
                    return Err(StructuredCouponError::InvalidDates);
                }
                &all[..all.len() - 1]
            }
            RangeObservationWindow::AllScheduleDates => {
                if all.is_empty() {
                    return Err(StructuredCouponError::InvalidDates);
                }
                &all[..]
            }
        };
        let lag = i32::try_from(fixing_days).map_err(|_| StructuredCouponError::InvalidDates)?;
        let cal = index.fixing_calendar();
        let mut obs = Vec::with_capacity(slice.len());
        for &d in slice {
            let fix = cal.try_advance(
                d,
                Period::Days(-lag),
                BusinessDayConvention::Preceding,
                false,
            )?;
            obs.push(RangeAccrualObservation {
                observation_date: d,
                fixing_date: fix,
                weight: 1.0,
            });
        }
        Self::new(
            index,
            start,
            end,
            payment,
            ex_coupon,
            day_counter,
            notional,
            fixing_days,
            obs,
            lower,
            upper,
            payoff,
            method,
        )
    }

    pub fn index(&self) -> &Arc<RateIndex> {
        &self.index
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual_fraction
    }
    pub fn observations(&self) -> &[RangeAccrualObservation] {
        &self.observations
    }
    pub fn bounds(&self) -> (T, T) {
        (self.lower, self.upper)
    }

    fn resolve_or_forecast_fixing<F: YieldTermStructure<T> + ?Sized>(
        &self,
        fixing_date: Date,
        market: &IndexMarket<'_, F>,
    ) -> Result<(T, bool), StructuredCouponError> {
        if let Some(h) = self.index.historical_fixing(
            fixing_date,
            market.as_of,
            market.policy,
            market.history,
        )? {
            return Ok((T::from_f64(h), true));
        }
        let val_date = self.index.value_date(fixing_date)?;
        let mat_date = self.index.maturity_date(val_date)?;
        let tau = self
            .index
            .day_counter()
            .year_fraction(val_date, mat_date, None, None);
        if !tau.is_finite() || tau <= 0.0 {
            return Err(StructuredCouponError::InvalidDates);
        }
        let fwd = forecast_log_growth(val_date, mat_date, market.forward, market.curve_clock)?
            .exp_m1()
            / tau;
        Ok((fwd, false))
    }

    pub fn cash<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        mut vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedRangeAccrualCash<T>, StructuredCouponError> {
        let period_ref_rate = if matches!(self.payoff, RangeAccrualPayoff::PeriodFloater { .. }) {
            Some(
                self.resolve_or_forecast_fixing(self.period_fixing_date, market)?
                    .0,
            )
        } else {
            None
        };

        let mut known_count = 0usize;
        let mut future_count = 0usize;
        let mut weighted_prob = T::zero();
        let mut weighted_rate_sum = T::zero();
        let mut details = Vec::with_capacity(self.observations.len());

        for obs in &self.observations {
            let (fwd, has_hist) = self.resolve_or_forecast_fixing(obs.fixing_date, market)?;
            let seasoned =
                has_hist || obs.fixing_date <= market.as_of || obs.fixing_date <= vol_reference;

            let (prob_in, asset_in) = if seasoned {
                known_count += 1;
                let inside = fwd.val() >= self.lower.val() && fwd.val() <= self.upper.val();
                if inside {
                    (T::one(), fwd)
                } else {
                    (T::zero(), T::zero())
                }
            } else {
                future_count += 1;
                let expiry = vol_clock.year_fraction(vol_reference, obs.fixing_date, None, None);
                if !expiry.is_finite() || expiry <= 0.0 {
                    return Err(StructuredCouponError::InvalidDates);
                }
                match self.method {
                    DigitalValuationMethod::ExactDensity => {
                        let sig_lo = vol_lookup(obs.fixing_date, self.lower)?;
                        let sig_hi = vol_lookup(obs.fixing_date, self.upper)?;
                        let (p_lo, call_lo) = exact_index_digital_and_vanilla(
                            model, fwd, self.lower, expiry, sig_lo, true,
                        )?;
                        let (p_hi, call_hi) = exact_index_digital_and_vanilla(
                            model, fwd, self.upper, expiry, sig_hi, true,
                        )?;
                        let prob = (p_lo - p_hi).max_val(T::zero());
                        // E[X * 1_{L <= X <= U}] = E[X * 1_{X > L}] - E[X * 1_{X > U}]
                        //                        = (L * p_lo + call_lo) - (U * p_hi + call_hi)
                        let asset = (self.lower * p_lo + call_lo) - (self.upper * p_hi + call_hi);
                        (prob, asset)
                    }
                    DigitalValuationMethod::CallSpread(rep) => {
                        let (eps_l, eps_r) = rep.epsilons(true, DigitalPosition::Long);
                        let width = eps_l + eps_r;
                        let mut call_at = |strike: T| -> Result<T, StructuredCouponError> {
                            // For shifted-lognormal, clamp spread sub-strike cleanly if strike == 0 and eps_l > 0.
                            if let OptionletModel::ShiftedLognormal { shift } = model
                                && (strike + shift).val() <= 0.0
                            {
                                return Err(StructuredCouponError::InvalidReplication);
                            }
                            let sig = vol_lookup(obs.fixing_date, strike)?;
                            Ok(model.unit_price(fwd, strike, expiry, sig, true)?)
                        };
                        let d_lo =
                            (call_at(self.lower - eps_l)? - call_at(self.lower + eps_r)?) / width;
                        let d_hi =
                            (call_at(self.upper - eps_l)? - call_at(self.upper + eps_r)?) / width;
                        if d_lo.val() < d_hi.val() - 1e-12 {
                            return Err(StructuredCouponError::InvalidReplication);
                        }
                        let prob = (d_lo - d_hi).max_val(T::zero());
                        let need_asset =
                            matches!(self.payoff, RangeAccrualPayoff::FloatingObservation { .. });
                        let asset = if need_asset {
                            let a_lo = self.lower * d_lo + call_at(self.lower)?;
                            let a_hi = self.upper * d_hi + call_at(self.upper)?;
                            a_lo - a_hi
                        } else {
                            T::zero()
                        };
                        (prob, asset)
                    }
                }
            };

            let w_norm = obs.weight / self.total_weight;
            weighted_prob += prob_in * w_norm;
            let obs_contrib = match self.payoff {
                RangeAccrualPayoff::FixedRate { accrual_rate, .. } => accrual_rate * prob_in,
                RangeAccrualPayoff::FloatingObservation {
                    gearing, spread, ..
                } => gearing * asset_in + spread * prob_in,
                RangeAccrualPayoff::PeriodFloater { gearing, .. } => {
                    gearing * period_ref_rate.unwrap() * prob_in
                }
            } * w_norm;
            weighted_rate_sum += obs_contrib;

            details.push(RangeObservationDetail {
                observation_date: obs.observation_date,
                fixing_date: obs.fixing_date,
                forward_or_fixing: fwd,
                in_range_probability: prob_in,
                rate_contribution: obs_contrib,
                seasoned,
            });
        }

        let base_spread = match self.payoff {
            RangeAccrualPayoff::FixedRate { spread, .. }
            | RangeAccrualPayoff::PeriodFloater { spread, .. } => spread,
            RangeAccrualPayoff::FloatingObservation { base_spread, .. } => base_spread,
        };
        let rate = weighted_rate_sum + base_spread;
        let amount = rate * (self.accrual_fraction * self.notional);
        if !rate.all_lanes_finite()
            || !amount.all_lanes_finite()
            || !weighted_prob.all_lanes_finite()
        {
            return Err(StructuredCouponError::InvalidValue);
        }

        Ok(DatedRangeAccrualCash {
            expected_in_range_fraction: weighted_prob,
            rate,
            amount,
            known_observations: known_count,
            future_observations: future_count,
            observations: details,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedRangeAccrualValue<T>, StructuredCouponError> {
        if !dates.valid(market.as_of, discount.reference_date()) {
            return Err(StructuredCouponError::InvalidDates);
        }
        if !dates.entitled(self.payment) || self.ex_coupon.is_some_and(|ex| ex <= dates.settlement)
        {
            return Ok(DatedRangeAccrualValue {
                cash: None,
                npv: T::zero(),
            });
        }
        let cash = self.cash(market, model, vol_reference, vol_clock, vol_lookup)?;
        let df =
            CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(self.payment)?;
        let npv = cash.amount * df;
        if !npv.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }
        Ok(DatedRangeAccrualValue {
            cash: Some(cash),
            npv,
        })
    }
}

// ============================================================================
// QuantoRateAdjustment (QuantoCouponPricer)
// ============================================================================

/// FX quotation convention governing the sign of the correlation $\rho$ between the foreign
/// interest rate $R_f$ and the FX spot rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantoFxConvention {
    /// Standard $X = \text{DOM}/\text{FOR}$ (units of domestic currency per 1 unit of foreign
    /// currency): Girsanov measure change from $\mathbb{Q}^{\text{FOR}, T_p}$ to
    /// $\mathbb{Q}^{\text{DOM}, T_p}$ induces drift $-\rho \sigma_{\text{FX}} \sigma_{\text{rate}}$.
    #[default]
    DomesticPerForeign,
    /// Inverse $X = \text{FOR}/\text{DOM}$ (units of foreign currency per 1 unit of domestic
    /// currency, matching QuantLib `BlackIborQuantoCouponPricer` / Hull p. 642): drift
    /// $+\rho \sigma_{\text{FX}} \sigma_{\text{rate}}$.
    ForeignPerDomestic,
}

/// Black-76 / Bachelier FX correlation drift adjustment ($-\rho \sigma_{\text{FX}} \sigma_{\text{rate}}$)
/// for foreign-currency IBOR or CMS coupons paid in domestic currency (`QuantoCouponPricer`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantoRateAdjustment<T: Real = f64> {
    pub fx_volatility: T,
    pub correlation: T,
    pub fx_convention: QuantoFxConvention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantoCouponValue<T: Real = f64> {
    pub unadjusted_forward: Option<T>,
    pub quanto_forward: Option<T>,
    pub rate: Option<T>,
    pub amount: Option<T>,
    pub npv: T,
}

impl<T: Real> QuantoRateAdjustment<T> {
    pub fn new(fx_volatility: T, correlation: T) -> Result<Self, StructuredCouponError> {
        let s = Self {
            fx_volatility,
            correlation,
            fx_convention: QuantoFxConvention::DomesticPerForeign,
        };
        s.validate()?;
        Ok(s)
    }

    pub fn with_fx_convention(mut self, fx_convention: QuantoFxConvention) -> Self {
        self.fx_convention = fx_convention;
        self
    }

    pub fn validate(&self) -> Result<(), StructuredCouponError> {
        if !self.fx_volatility.all_lanes_finite()
            || self.fx_volatility.val() < 0.0
            || !self.correlation.all_lanes_finite()
            || self.correlation.val().abs() > 1.0
        {
            return Err(StructuredCouponError::InvalidQuanto);
        }
        Ok(())
    }

    /// Instantaneous quanto drift rate: $-\rho \sigma_{\text{FX}} \sigma_{\text{rate}}$ under
    /// [`QuantoFxConvention::DomesticPerForeign`] (or $+\rho \sigma_{\text{FX}} \sigma_{\text{rate}}$
    /// under [`QuantoFxConvention::ForeignPerDomestic`]).
    #[inline]
    pub fn drift_rate(&self, rate_volatility: T) -> T {
        let sign = match self.fx_convention {
            QuantoFxConvention::DomesticPerForeign => -1.0,
            QuantoFxConvention::ForeignPerDomestic => 1.0,
        };
        self.correlation * self.fx_volatility * rate_volatility * sign
    }

    /// Apply the Black-76 / shifted-lognormal or Bachelier / normal quanto drift adjustment over
    /// `expiry_time` to a foreign payment-measure forward rate `forward`.
    pub fn adjust_forward(
        &self,
        forward: T,
        rate_volatility: T,
        expiry_time: f64,
        model: OptionletModel<T>,
    ) -> Result<T, StructuredCouponError> {
        self.validate()?;
        if !forward.all_lanes_finite()
            || !rate_volatility.all_lanes_finite()
            || rate_volatility.val() < 0.0
            || !expiry_time.is_finite()
            || expiry_time < 0.0
        {
            return Err(StructuredCouponError::InvalidTerms);
        }
        if expiry_time == 0.0 {
            return Ok(forward);
        }
        let integrated_drift = self.drift_rate(rate_volatility) * expiry_time;
        let out = match model {
            OptionletModel::Normal => forward + integrated_drift,
            OptionletModel::ShiftedLognormal { shift } => {
                if !shift.all_lanes_finite() || shift.val() < 0.0 || (forward + shift).val() <= 0.0
                {
                    return Err(StructuredCouponError::InvalidTerms);
                }
                (forward + shift) * integrated_drift.exp() - shift
            }
        };
        out.all_lanes_finite()
            .then_some(out)
            .ok_or(StructuredCouponError::InvalidValue)
    }

    /// Value a foreign-currency IBOR coupon (plain or capped/floored, covered or naked) paid in
    /// domestic currency on `domestic_discount`. Seasoned fixings have zero remaining FX-rate
    /// covariance and resolve from `foreign_market` without volatility lookup.
    #[allow(clippy::too_many_arguments)]
    pub fn price_ibor_coupon<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        coupon: &IborCoupon,
        notional: f64,
        gearing: T,
        spread: T,
        strikes: Option<(DatedCapFloorStrike<T>, bool)>, // (strikes, naked_option)
        timing: Option<IborTiming<T>>,
        foreign_market: &IndexMarket<'_, F>,
        domestic_discount: &D,
        domestic_clock: &DayCounter,
        dates: SwapValuationDates,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        mut rate_vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<QuantoCouponValue<T>, StructuredCouponError> {
        self.validate()?;
        if !notional.is_finite()
            || notional <= 0.0
            || !gearing.all_lanes_finite()
            || gearing.val() == 0.0
            || !spread.all_lanes_finite()
        {
            return Err(StructuredCouponError::InvalidTerms);
        }
        if !dates.valid(foreign_market.as_of, domestic_discount.reference_date()) {
            return Err(StructuredCouponError::InvalidDates);
        }
        let pay = coupon.payment_date();
        if !dates.entitled(pay)
            || coupon
                .ex_coupon_date()
                .is_some_and(|ex| ex <= dates.settlement)
        {
            return Ok(QuantoCouponValue {
                unadjusted_forward: None,
                quanto_forward: None,
                rate: None,
                amount: None,
                npv: T::zero(),
            });
        }

        let df_dom =
            CashflowDiscount::new(domestic_discount, domestic_clock, dates.npv_date)?.at(pay)?;
        let fixing_date = coupon.fixing_date();
        let hist = coupon.index().historical_fixing(
            fixing_date,
            foreign_market.as_of,
            foreign_market.policy,
            foreign_market.history,
        )?;
        let expiry = if hist.is_some()
            || fixing_date <= foreign_market.as_of
            || fixing_date <= vol_reference
        {
            0.0
        } else {
            let t = vol_clock.year_fraction(vol_reference, fixing_date, None, None);
            if !t.is_finite() || t < 0.0 {
                return Err(StructuredCouponError::InvalidDates);
            }
            t
        };

        let base = coupon.value_with_timing(
            foreign_market,
            1.0,
            T::one(),
            T::zero(),
            if expiry == 0.0 && hist.is_some() {
                None
            } else {
                timing
            },
        )?;
        let unadj_fwd = base.adjusted_fixing;
        let quanto_fwd = if expiry == 0.0 {
            unadj_fwd
        } else {
            let sig_atm = rate_vol_lookup(fixing_date, base.fixing)?;
            self.adjust_forward(unadj_fwd, sig_atm, expiry, model)?
        };

        let raw_rate = gearing.mul_add(quanto_fwd, spread);
        let rate = match strikes {
            None => raw_rate,
            Some((st, naked)) => {
                let mut opt = |rate_k: T, is_cap: bool| -> Result<T, StructuredCouponError> {
                    if expiry == 0.0 {
                        return Ok((if is_cap {
                            raw_rate - rate_k
                        } else {
                            rate_k - raw_rate
                        })
                        .max_val(T::zero()));
                    }
                    let k_idx = (rate_k - spread) / gearing;
                    if !k_idx.all_lanes_finite() {
                        return Err(StructuredCouponError::InvalidTerms);
                    }
                    let sig = rate_vol_lookup(fixing_date, k_idx)?;
                    let call_idx = is_cap == (gearing.val() > 0.0);
                    Ok(gearing.abs()
                        * model.unit_price(quanto_fwd, k_idx, expiry, sig, call_idx)?)
                };
                match (st, naked) {
                    (DatedCapFloorStrike::Cap(k), false) => raw_rate - opt(k, true)?,
                    (DatedCapFloorStrike::Floor(k), false) => raw_rate + opt(k, false)?,
                    (DatedCapFloorStrike::Collar { cap, floor }, false) => {
                        raw_rate + opt(floor, false)? - opt(cap, true)?
                    }
                    (DatedCapFloorStrike::Cap(k), true) => opt(k, true)?,
                    (DatedCapFloorStrike::Floor(k), true) => opt(k, false)?,
                    (DatedCapFloorStrike::Collar { cap, floor }, true) => {
                        opt(cap, true)? - opt(floor, false)?
                    }
                }
            }
        };

        let amount = rate * (coupon.accrual_fraction() * notional);
        let npv = amount * df_dom;
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }
        Ok(QuantoCouponValue {
            unadjusted_forward: Some(unadj_fwd),
            quanto_forward: Some(quanto_fwd),
            rate: Some(rate),
            amount: Some(amount),
            npv,
        })
    }

    /// Value a foreign-currency CMS coupon (plain, covered, or naked cap/floor/collar) paid in
    /// domestic currency on `domestic_discount`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_cms_coupon<D: YieldTermStructure<T> + ?Sized>(
        &self,
        cms_coupon: &DatedCmsCoupon<T>,
        notional: f64,
        gearing: T,
        spread: T,
        foreign_market: &DatedSwapIndexMarket<'_, T>,
        domestic_discount: &D,
        domestic_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: CmsMarginalPricer<'_, T>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<QuantoCouponValue<T>, StructuredCouponError> {
        self.validate()?;
        if !notional.is_finite()
            || notional <= 0.0
            || !gearing.all_lanes_finite()
            || !spread.all_lanes_finite()
        {
            return Err(StructuredCouponError::InvalidTerms);
        }
        if !dates.valid(
            foreign_market.ibor.as_of,
            domestic_discount.reference_date(),
        ) {
            return Err(StructuredCouponError::InvalidDates);
        }
        let pay = cms_coupon.payment_date();
        if !dates.entitled(pay)
            || cms_coupon
                .ex_coupon_date()
                .is_some_and(|ex| ex <= dates.settlement)
        {
            return Ok(QuantoCouponValue {
                unadjusted_forward: None,
                quanto_forward: None,
                rate: None,
                amount: None,
                npv: T::zero(),
            });
        }
        let df_dom =
            CashflowDiscount::new(domestic_discount, domestic_clock, dates.npv_date)?.at(pay)?;
        let realized_rate = |fwd: T| -> T {
            let raw = gearing.mul_add(fwd, spread);
            let call = |k: T| (raw - k).max_val(T::zero());
            let put = |k: T| (k - raw).max_val(T::zero());
            match cms_coupon.payoff() {
                CmsPayoff::Plain => raw,
                CmsPayoff::Covered(DatedCapFloorStrike::Cap(k)) => raw.min_val(k),
                CmsPayoff::Covered(DatedCapFloorStrike::Floor(k)) => raw.max_val(k),
                CmsPayoff::Covered(DatedCapFloorStrike::Collar { cap, floor }) => {
                    raw.max_val(floor).min_val(cap)
                }
                CmsPayoff::Naked(DatedCapFloorStrike::Cap(k)) => call(k),
                CmsPayoff::Naked(DatedCapFloorStrike::Floor(k)) => put(k),
                CmsPayoff::Naked(DatedCapFloorStrike::Collar { cap, floor }) => {
                    call(cap) - put(floor)
                }
            }
        };
        if gearing.val() == 0.0 && !gearing.has_nonzero_derivative_lanes() {
            let rate = realized_rate(T::zero());
            let amount = rate * (cms_coupon.accrual_fraction() * notional);
            let npv = amount * df_dom;
            if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
                return Err(StructuredCouponError::InvalidValue);
            }
            return Ok(QuantoCouponValue {
                unadjusted_forward: None,
                quanto_forward: None,
                rate: Some(rate),
                amount: Some(amount),
                npv,
            });
        }
        let fixing = cms_coupon.fixing_date();
        let (vol_ref, vol_clock) = match pricer {
            CmsMarginalPricer::LinearTsr(cfg) => (cfg.vol_reference, cfg.vol_clock),
            CmsMarginalPricer::Hagan(cfg) => (cfg.vol_reference, cfg.vol_clock),
        };

        if fixing <= foreign_market.ibor.as_of || fixing <= vol_ref {
            let seasoned_fwd = if fixing <= foreign_market.ibor.as_of {
                foreign_market
                    .rate(fixing, cms_coupon.tenor())
                    .map_err(CmsError::from)?
            } else {
                let dref = foreign_market.discount.reference_date();
                let under = foreign_market
                    .index
                    .underlying_swap(fixing, cms_coupon.tenor())
                    .map_err(CmsError::from)?;
                under
                    .price(
                        &foreign_market.ibor,
                        foreign_market.discount,
                        foreign_market.discount_clock,
                        SwapValuationDates {
                            npv_date: dref,
                            settlement: foreign_market.ibor.as_of.max(dref),
                            include_settlement_payments: false,
                        },
                        T::zero(),
                        T::one(),
                        T::zero(),
                    )
                    .map_err(CmsError::from)?
                    .fair_fixed_rate
                    .ok_or(CmsError::InvalidValue)?
            };
            let rate = realized_rate(seasoned_fwd);
            let amount = rate * (cms_coupon.accrual_fraction() * notional);
            let npv = amount * df_dom;
            if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
                return Err(StructuredCouponError::InvalidValue);
            }
            return Ok(QuantoCouponValue {
                unadjusted_forward: Some(seasoned_fwd),
                quanto_forward: Some(seasoned_fwd),
                rate: Some(rate),
                amount: Some(amount),
                npv,
            });
        }

        let foreign_cash = match pricer {
            CmsMarginalPricer::LinearTsr(cfg) => {
                cms_coupon.cash(foreign_market, cfg, &mut lookup)?
            }
            CmsMarginalPricer::Hagan(cfg) => {
                cms_coupon.cash_hagan(foreign_market, cfg, &mut lookup)?
            }
        };

        let Some(raw_idx) = foreign_cash.index_fixing else {
            let rate = realized_rate(T::zero());
            let amount = rate * (cms_coupon.accrual_fraction() * notional);
            let npv = amount * df_dom;
            if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
                return Err(StructuredCouponError::InvalidValue);
            }
            return Ok(QuantoCouponValue {
                unadjusted_forward: None,
                quanto_forward: None,
                rate: Some(rate),
                amount: Some(amount),
                npv,
            });
        };
        let unadj_cms = foreign_cash.adjusted_fixing.unwrap_or(raw_idx);

        let expiry = vol_clock.year_fraction(vol_ref, fixing, None, None);
        if !expiry.is_finite() || expiry <= 0.0 {
            return Err(StructuredCouponError::InvalidDates);
        }
        let swap_length = f64::from(cms_coupon.tenor().months()) / 12.0;
        let atm_q = lookup(SwaptionVolQuery {
            exercise: fixing,
            swap_length,
            strike: raw_idx,
            forward: raw_idx,
        })?;
        let quanto_cms = self.adjust_forward(unadj_cms, atm_q.volatility, expiry, atm_q.model)?;
        if gearing.val() == 0.0 {
            let rate = realized_rate(quanto_cms);
            let amount = rate * (cms_coupon.accrual_fraction() * notional);
            let npv = amount * df_dom;
            if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
                return Err(StructuredCouponError::InvalidValue);
            }
            return Ok(QuantoCouponValue {
                unadjusted_forward: Some(unadj_cms),
                quanto_forward: Some(quanto_cms),
                rate: Some(rate),
                amount: Some(amount),
                npv,
            });
        }
        let raw_quanto_rate = gearing.mul_add(quanto_cms, spread);

        let mut opt_fn = |rate_k: T, is_cap: bool| -> Result<T, StructuredCouponError> {
            let k_idx = (rate_k - spread) / gearing;
            if !k_idx.all_lanes_finite() {
                return Err(StructuredCouponError::InvalidTerms);
            }
            let q = lookup(SwaptionVolQuery {
                exercise: fixing,
                swap_length,
                strike: k_idx,
                forward: raw_idx,
            })?;
            let call_idx = is_cap == (gearing.val() > 0.0);
            Ok(gearing.abs()
                * q.model
                    .unit_price(quanto_cms, k_idx, expiry, q.volatility, call_idx)?)
        };

        let rate = match cms_coupon.payoff() {
            CmsPayoff::Plain => raw_quanto_rate,
            CmsPayoff::Covered(DatedCapFloorStrike::Cap(k)) => raw_quanto_rate - opt_fn(k, true)?,
            CmsPayoff::Covered(DatedCapFloorStrike::Floor(k)) => {
                raw_quanto_rate + opt_fn(k, false)?
            }
            CmsPayoff::Covered(DatedCapFloorStrike::Collar { cap, floor }) => {
                raw_quanto_rate + opt_fn(floor, false)? - opt_fn(cap, true)?
            }
            CmsPayoff::Naked(DatedCapFloorStrike::Cap(k)) => opt_fn(k, true)?,
            CmsPayoff::Naked(DatedCapFloorStrike::Floor(k)) => opt_fn(k, false)?,
            CmsPayoff::Naked(DatedCapFloorStrike::Collar { cap, floor }) => {
                opt_fn(cap, true)? - opt_fn(floor, false)?
            }
        };
        let amount = rate * (cms_coupon.accrual_fraction() * notional);
        let npv = amount * df_dom;
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }
        Ok(QuantoCouponValue {
            unadjusted_forward: Some(unadj_cms),
            quanto_forward: Some(quanto_cms),
            rate: Some(rate),
            amount: Some(amount),
            npv,
        })
    }
}
