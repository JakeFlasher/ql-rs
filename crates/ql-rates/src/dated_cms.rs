//! Dated CMS cash from a linear terminal swap-rate replication. Replication
//! uses the swap index's discounting annuity; the investor discounts separately.
use crate::{
    DatedCapFloorStrike as Strike, DatedSwapIndex, DatedSwapIndexMarket, DatedSwapIndexTerms,
    SwapIndexError, SwaptionVolQuery, SwaptionVolQuote,
};
use crate::{g2::decay_ratio, quadrature::gauss_legendre};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_instruments::{DatedIborError, DatedIborSwap};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmsPayoff<T: Real = f64> {
    Plain,
    /// Underlying coupon minus the caplet and/or plus the floorlet.
    Covered(Strike<T>),
    /// Long standalone caplet/floorlet, or long caplet minus floorlet for a collar.
    Naked(Strike<T>),
}
impl<T: Real> CmsPayoff<T> {
    pub(crate) fn valid(self) -> bool {
        match self {
            CmsPayoff::Plain => true,
            CmsPayoff::Covered(k) | CmsPayoff::Naked(k) => match k {
                Strike::Cap(k) | Strike::Floor(k) => k.all_lanes_finite(),
                Strike::Collar { cap, floor } => {
                    cap.all_lanes_finite() && floor.all_lanes_finite() && floor.val() <= cap.val()
                }
            },
        }
    }
}
#[derive(Clone, Debug)]
pub struct DatedCmsTerms<T: Real = f64, P = CmsPayoff<T>> {
    pub start: Date,
    pub end: Date,
    pub payment: Date,
    pub reference_period: Option<(Date, Date)>,
    pub ex_coupon: Option<Date>,
    pub day_counter: DayCounter,
    pub fixing_days: u32,
    pub fixing_convention: BusinessDayConvention,
    pub in_arrears: bool,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    pub payoff: P,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmsWingPolicy {
    /// Reject a requested option strike at or outside the declared rate bounds.
    Reject,
    /// QuantLib's rate-bound convention: a cap at/above the upper cutoff,
    /// or a floor at/below the lower cutoff, is assigned zero. Not a full-tail option value.
    QuantLibRateBound,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsRateBounds {
    /// Displaced strike bounds for shifted Black; absolute rate bounds for normal.
    pub lower: f64,
    pub upper: f64,
    pub outside: CmsWingPolicy,
}
#[derive(Clone, Copy, Debug)]
pub struct CmsLinearTsr<'a, T: Real = f64> {
    pub vol_reference: Date,
    pub vol_clock: &'a DayCounter,
    pub mean_reversion: T,
    /// If supplied, the smile's option prices use this forward. The swap
    /// annuity mapping and rate-option payoff remain centered on the swap fixing.
    pub smile_forward: Option<T>,
    pub bounds: CmsRateBounds,
    /// Gauss-Legendre nodes (2..=1024) per interval, split at the actual forward.
    pub quadrature_order: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCmsCoupon<T: Real = f64> {
    index: DatedSwapIndexTerms,
    fixing: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    accrual: f64,
    notional: f64,
    gearing: T,
    spread: T,
    payoff: CmsPayoff<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsCash<T: Real = f64> {
    /// Absent if contractual terms fix the cash without an index observation.
    pub index_fixing: Option<T>,
    pub adjusted_fixing: Option<T>,
    pub underlying_rate: Option<T>,
    pub rate: T,
    pub amount: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsValue<T: Real = f64> {
    pub cash: Option<CmsCash<T>>,
    pub npv: T,
}
#[derive(Debug, Error)]
pub enum CmsError {
    #[error("invalid CMS coupon or index convention")]
    InvalidTerms,
    #[error("invalid CMS dates, accrual or model time")]
    InvalidDates,
    #[error("invalid CMS smile, volatility or strike bounds")]
    InvalidSmile,
    #[error("nonfinite value or singular terminal swap-rate mapping")]
    InvalidValue,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] SwapIndexError),
    #[error(transparent)]
    Swap(#[from] DatedIborError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}
pub(crate) struct CmsProjection<T: Real> {
    pub swap: DatedIborSwap,
    pub forward: T,
    pub annuity: T,
    pub time: f64,
}
impl<T: Real> DatedCmsCoupon<T> {
    pub fn new(index: &DatedSwapIndex, t: DatedCmsTerms<T>) -> Result<Self, CmsError> {
        let (a, b) = t.reference_period.unwrap_or((t.start, t.end));
        if t.start >= t.end
            || a >= b
            || t.payment <= t.start
            || t.ex_coupon.is_some_and(|d| d > t.payment)
        {
            return Err(CmsError::InvalidDates);
        }
        let accrual = t
            .day_counter
            .year_fraction(t.start, t.end, Some(a), Some(b));
        if !accrual.is_finite() || accrual <= 0. {
            return Err(CmsError::InvalidDates);
        }
        if !t.payoff.valid()
            || !t.notional.is_finite()
            || t.notional <= 0.
            || !t.gearing.all_lanes_finite()
            || t.gearing.val() == 0. && t.gearing.has_nonzero_derivative_lanes()
            || !t.spread.all_lanes_finite()
        {
            return Err(CmsError::InvalidTerms);
        }
        let lag = i32::try_from(t.fixing_days).map_err(|_| CmsError::InvalidDates)?;
        let fixing = index.fixing_calendar().try_advance(
            if t.in_arrears { t.end } else { t.start },
            Period::Days(-lag),
            t.fixing_convention,
            false,
        )?;
        if fixing > t.payment || !index.fixing_calendar().is_business_day(fixing) {
            return Err(CmsError::InvalidDates);
        }
        Ok(Self {
            index: index.terms().clone(),
            fixing,
            payment: t.payment,
            ex_coupon: t.ex_coupon,
            accrual,
            notional: t.notional,
            gearing: t.gearing,
            spread: t.spread,
            payoff: t.payoff,
        })
    }
    pub fn fixing_date(&self) -> Date {
        self.fixing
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

    pub fn payoff(&self) -> CmsPayoff<T> {
        self.payoff
    }
    pub fn gearing(&self) -> T {
        self.gearing
    }
    pub fn spread(&self) -> T {
        self.spread
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub(crate) fn with_payoff(&self, payoff: CmsPayoff<T>) -> Self {
        let mut out = self.clone();
        out.payoff = payoff;
        out
    }
    pub fn tenor(&self) -> Period {
        self.index.tenor
    }
    fn realized(&self, forward: T) -> (T, T) {
        let rate = self.gearing.mul_add(forward, self.spread);
        let call = |k: T| (rate - k).max_val(T::zero());
        let put = |k: T| (k - rate).max_val(T::zero());
        let cash_rate = match self.payoff {
            CmsPayoff::Plain => rate,
            CmsPayoff::Covered(Strike::Cap(k)) => rate.min_val(k),
            CmsPayoff::Covered(Strike::Floor(k)) => rate.max_val(k),
            CmsPayoff::Covered(Strike::Collar { cap, floor }) => rate.max_val(floor).min_val(cap),
            CmsPayoff::Naked(Strike::Cap(k)) => call(k),
            CmsPayoff::Naked(Strike::Floor(k)) => put(k),
            CmsPayoff::Naked(Strike::Collar { cap, floor }) => call(cap) - put(floor),
        };
        (rate, cash_rate)
    }
    pub(crate) fn cash_with_projection(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        future: impl FnOnce(CmsProjection<T>) -> Result<CmsCash<T>, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        if self.gearing.val() == 0. {
            let (raw, rate) = self.realized(T::zero());
            return self.cash_result(None, None, Some(raw), rate);
        }
        if let CmsPayoff::Covered(Strike::Collar { cap, floor }) = self.payoff
            && floor.val() == cap.val()
            && !floor.has_nonzero_derivative_lanes()
            && !cap.has_nonzero_derivative_lanes()
        {
            return self.cash_result(None, None, None, floor);
        }
        if market.index.terms() != &self.index {
            return Err(CmsError::InvalidTerms);
        }
        let as_of = market.ibor.as_of;
        let exercise = self.fixing;
        let tenor = self.index.tenor;
        let t = if exercise <= as_of {
            0.
        } else {
            if vol_reference > exercise {
                return Err(CmsError::InvalidDates);
            }
            let x = vol_clock.year_fraction(vol_reference, exercise, None, None);
            if !x.is_finite() || x < 0. {
                return Err(CmsError::InvalidDates);
            }
            x
        };
        if t == 0. {
            let f = market.rate(exercise, tenor)?;
            let (raw, rate) = self.realized(f);
            return self.make_cash(f, f, raw, rate);
        }
        let index_curve = market.discount;
        let dref = index_curve.reference_date();
        let under = market.index.underlying_swap(exercise, tenor)?;
        let u = under.price(
            &market.ibor,
            index_curve,
            market.discount_clock,
            SwapValuationDates {
                npv_date: dref,
                settlement: as_of.max(dref),
                include_settlement_payments: false,
            },
            T::zero(),
            T::one(),
            T::zero(),
        )?;
        let f = u.fair_fixed_rate.ok_or(CmsError::InvalidValue)?;
        future(CmsProjection {
            swap: under,
            forward: f,
            annuity: u.fixed_annuity,
            time: t,
        })
    }
    fn make_cash(&self, f: T, adjusted: T, raw: T, rate: T) -> Result<CmsCash<T>, CmsError> {
        self.cash_result(Some(f), Some(adjusted), Some(raw), rate)
    }
    fn cash_result(
        &self,
        index_fixing: Option<T>,
        adjusted_fixing: Option<T>,
        underlying_rate: Option<T>,
        rate: T,
    ) -> Result<CmsCash<T>, CmsError> {
        let amount = rate * self.accrual * self.notional;
        if !rate.all_lanes_finite()
            || !amount.all_lanes_finite()
            || [index_fixing, adjusted_fixing, underlying_rate]
                .into_iter()
                .flatten()
                .any(|v| !v.all_lanes_finite())
        {
            return Err(CmsError::InvalidValue);
        }
        Ok(CmsCash {
            index_fixing,
            adjusted_fixing,
            underlying_rate,
            rate,
            amount,
        })
    }
    pub(crate) fn cash_from_options(
        &self,
        forward: T,
        adjusted: T,
        mut option: impl FnMut(T, bool) -> Result<T, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        let raw = self.gearing.mul_add(adjusted, self.spread);
        let mut opt = |k: T, cap: bool| {
            let strike = (k - self.spread) / self.gearing;
            if !strike.all_lanes_finite() {
                return Err(CmsError::InvalidValue);
            }
            option(strike, cap == (self.gearing.val() > 0.)).map(|v| self.gearing.abs() * v)
        };
        let r = match self.payoff {
            CmsPayoff::Plain => raw,
            CmsPayoff::Covered(Strike::Cap(k)) => raw - opt(k, true)?,
            CmsPayoff::Covered(Strike::Floor(k)) => raw + opt(k, false)?,
            CmsPayoff::Covered(Strike::Collar { cap, floor }) => {
                raw + (opt(floor, false)? - opt(cap, true)?)
            }
            CmsPayoff::Naked(Strike::Cap(k)) => opt(k, true)?,
            CmsPayoff::Naked(Strike::Floor(k)) => opt(k, false)?,
            CmsPayoff::Naked(Strike::Collar { cap, floor }) => opt(cap, true)? - opt(floor, false)?,
        };
        self.make_cash(forward, adjusted, raw, r)
    }
    /// Hypothetical coupon cash, without payment entitlement. Today's optional
    /// unpublished swap print can require a par forecast but has no smile variance.
    pub fn cash(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        cfg: CmsLinearTsr<'_, T>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.cash_with_projection(market, cfg.vol_reference, cfg.vol_clock, |p| {
                let (t, f, exercise, tenor) = (p.time, p.forward, self.fixing, self.index.tenor);
                let index_curve = market.discount;
                let dref = index_curve.reference_date();
                let disc = CashflowDiscount::new(index_curve, market.discount_clock, dref)?;
                if !cfg.mean_reversion.all_lanes_finite() || cfg.mean_reversion.val() < 0. {
                    return Err(CmsError::InvalidValue);
                }
                let g_t = |d| {
                    let u = cfg.vol_clock.year_fraction(exercise, d, None, None);
                    decay_ratio(cfg.mean_reversion * u) * u
                };
                let mut gx = T::zero();
                let mut last = None;
                for c in p.swap.fixed_unit_leg() {
                    if c.payment_date <= dref {
                        return Err(CmsError::InvalidDates);
                    }
                    let x = disc.at(c.payment_date)? * g_t(c.payment_date);
                    gx += x * c.amount;
                    last = Some(x);
                }
                let gy = p.annuity;
                let dp = disc.at(self.payment)?;
                let denom = f.mul_add(gx, last.ok_or(CmsError::InvalidValue)?);
                if !denom.all_lanes_finite() || denom.val() == 0. {
                    return Err(CmsError::InvalidValue);
                }
                let a = dp * (gx / gy - g_t(self.payment)) / denom;
                let b = dp / gy - a * f;
                if ![a, b].iter().all(|x| x.all_lanes_finite()) {
                    return Err(CmsError::InvalidValue);
                }
                let query = |strike| SwaptionVolQuery {
                    exercise,
                    forward: f,
                    swap_length: f64::from(tenor.months()) / 12.,
                    strike,
                };
                let atm = lookup(query(f))?;
                let pricing_forward = cfg.smile_forward.unwrap_or(f);
                // The model and displacement belong to the whole section. Annual
                // volatility, on the other hand, must be requested at every strike.
                atm.model
                    .unit_price(pricing_forward, f, t, atm.volatility, true)?;
                let shift = match atm.model {
                    OptionletModel::Normal => T::zero(),
                    OptionletModel::ShiftedLognormal { shift } => shift,
                };
                let lower = T::from_f64(cfg.bounds.lower) - shift;
                let upper = T::from_f64(cfg.bounds.upper) - shift;
                if !lower.all_lanes_finite()
                    || !upper.all_lanes_finite()
                    || f.val() <= lower.val()
                    || f.val() >= upper.val()
                    || matches!(atm.model, OptionletModel::ShiftedLognormal { .. })
                        && cfg.bounds.lower < 0.
                    || !(2..=1024).contains(&cfg.quadrature_order)
                {
                    return Err(CmsError::InvalidSmile);
                }
                let gl = gauss_legendre(cfg.quadrature_order);
                let mut psi = |k: T, call| {
                    let q = lookup(query(k))?;
                    if q.model != atm.model {
                        return Err(CmsError::InvalidSmile);
                    }
                    Ok(atm
                        .model
                        .unit_price(pricing_forward, k, t, q.volatility, call)?)
                };
                let mut option = |k: T, call: bool| -> Result<T, CmsError> {
                    if !k.all_lanes_finite() {
                        return Err(CmsError::InvalidValue);
                    }
                    if cfg.bounds.outside == CmsWingPolicy::Reject
                        && (k.val() <= lower.val() || k.val() >= upper.val())
                    {
                        return Err(CmsError::InvalidSmile);
                    }
                    if (call && k.val() >= upper.val()) || (!call && k.val() <= lower.val()) {
                        return Ok(T::zero());
                    }
                    let sign = if call { 1. } else { -1. };
                    let otm_call = k.val() >= f.val();
                    // Choose the intrinsic branch and the OTM quote consistently.
                    // At K=F a call is the quoted side, so its intrinsic term and
                    // that term's strike derivative are both zero.
                    let gap = if call == otm_call {
                        T::zero()
                    } else {
                        (f - k) * sign
                    };
                    let boundary = gap * a.mul_add(f, b) + a.mul_add(k, b) * psi(k, otm_call)?;
                    let (x, y) = if call { (k, upper) } else { (lower, k) };
                    let mut sum = T::zero();
                    for (left, right, side) in [(x, y.min_val(f), false), (x.max_val(f), y, true)] {
                        if right.val() <= left.val() {
                            continue;
                        }
                        let half = (right - left) * 0.5;
                        let mut value = T::zero();
                        for (&z, &w) in gl.nodes().iter().zip(gl.weights()) {
                            value += psi(half.mul_add(T::from_f64(z + 1.), left), side)? * w;
                        }
                        sum += value * half;
                    }
                    let value = gy / dp * ((a * (sign * 2.)).mul_add(sum, boundary));
                    if !value.all_lanes_finite() || value.val() < 0. {
                        return Err(CmsError::InvalidValue);
                    }
                    Ok(value)
                };
                let adjusted = f + (option(f, true)? - option(f, false)?);
                self.cash_from_options(f, adjusted, option)
            })
        })
    }
    /// Investor PV on the nominal reporting date. Paid/ex-coupon rights are
    /// excluded before the fixing, smile or any discount factor is requested.
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        cfg: CmsLinearTsr<'_, T>,
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<CmsValue<T>, CmsError> {
        self.discounted_cash(market.ibor.as_of, discount, discount_clock, dates, || {
            self.cash(market, cfg, lookup)
        })
    }
    pub(crate) fn discounted_cash<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        cash: impl FnOnce() -> Result<CmsCash<T>, CmsError>,
    ) -> Result<CmsValue<T>, CmsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(CmsError::InvalidDates);
            }
            if !dates.entitled(self.payment)
                || self.ex_coupon.is_some_and(|e| e <= dates.settlement)
            {
                return Ok(CmsValue {
                    cash: None,
                    npv: T::zero(),
                });
            }
            let cash = cash()?;
            let npv = cash.amount
                * CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                    .at(self.payment)?;
            if !npv.all_lanes_finite() {
                return Err(CmsError::InvalidValue);
            }
            Ok(CmsValue {
                cash: Some(cash),
                npv,
            })
        })
    }
}
