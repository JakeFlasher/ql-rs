//! Dated CMS cash from a linear terminal swap-rate replication. Replication
//! uses the swap index's discounting annuity; the investor discounts separately.
use crate::dated_capfloor::coupon_gap;
use crate::{
    DatedCapFloorStrike as Strike, DatedSwapIndex, DatedSwapIndexMarket, DatedSwapIndexTerms,
    SwapIndexError, SwaptionVolQuery, SwaptionVolQuote,
};
use crate::{cms::integrate_smile, quadrature::gauss_legendre};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_instruments::{DatedIborError, DatedIborSwap};
use ql_math::ou_moments::decay_ratio;
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

// G(end)−G(start) can resolve a late payment adjustment after the
// individual loadings have both rounded to the reversion limit.
pub(super) fn loading_difference<T: Real>(mr: T, start: f64, end: f64) -> T {
    let dt = end - start;
    (-mr * start.min(end)).exp() * decay_ratio(mr * dt.abs()) * dt
}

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
            CmsPayoff::Covered(k) | CmsPayoff::Naked(k) => k.valid_bound(),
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
    /// Gauss-Legendre nodes (2..=1024) per panel. Split at the actual forward
    /// and near it when the smile is narrow relative to the bounds.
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
pub(super) struct LinearTsrWeight<T: Real> {
    pub model: OptionletModel<T>,
    pub slope: T,
    pub bounds: (f64, f64),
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
    pub(super) fn matches_index(&self, index: &DatedSwapIndex) -> bool {
        index.terms() == &self.index
    }

    pub(super) fn with_unit_terms(&self, gearing: T, spread: T, payoff: CmsPayoff<T>) -> Self {
        Self {
            notional: 1.,
            gearing,
            spread,
            payoff,
            ..self.clone()
        }
    }

    pub(crate) fn with_payoff(&self, payoff: CmsPayoff<T>) -> Self {
        let mut out = self.clone();
        out.payoff = payoff;
        out
    }
    pub fn tenor(&self) -> Period {
        self.index.tenor
    }
    pub(super) fn realized(&self, forward: T) -> (T, T) {
        let rate = self.gearing.mul_add(forward, self.spread);
        let gap = |k| coupon_gap(self.gearing, forward, self.spread, k);
        let call = |k: T| gap(k).max_val(T::zero());
        let put = |k: T| (-gap(k)).max_val(T::zero());
        let cash_rate = match self.payoff {
            CmsPayoff::Plain => rate,
            CmsPayoff::Covered(st) if let Some(k) = st.common_strike() => k,
            CmsPayoff::Naked(st) if let Some(k) = st.common_strike() => gap(k),
            CmsPayoff::Covered(Strike::Cap(k)) => rate.min_val(k),
            CmsPayoff::Covered(Strike::Floor(k)) => rate.max_val(k),
            CmsPayoff::Covered(Strike::Collar { cap, floor }) => rate.max_val(floor).min_val(cap),
            CmsPayoff::Naked(Strike::Cap(k)) => call(k),
            CmsPayoff::Naked(Strike::Floor(k)) => put(k),
            CmsPayoff::Naked(Strike::Collar { cap, floor }) => call(cap) - put(floor),
        };
        (rate, cash_rate)
    }
    pub(super) fn fixed_rate(&self) -> Option<T> {
        if self.gearing.val() == 0. && !self.gearing.has_nonzero_derivative_lanes() {
            return Some(self.realized(T::zero()).1);
        }
        if let CmsPayoff::Covered(st) = self.payoff {
            return st.common_strike();
        }
        None
    }

    pub(crate) fn cash_with_projection(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        future: impl FnOnce(CmsProjection<T>) -> Result<CmsCash<T>, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        if let Some(rate) = self.fixed_rate() {
            return self.cash_result(
                None,
                None,
                (self.gearing.val() == 0.).then_some(self.spread),
                rate,
            );
        }
        if !self.matches_index(market.index) {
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
            let x = ql_curves::curve_time(vol_clock, vol_reference, exercise);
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
    pub(super) fn cash_from_options(
        &self,
        forward: T,
        adjusted: T,
        parity: impl Fn(T) -> bool,
        mut option: impl FnMut(T, bool) -> Result<T, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        let raw = self.gearing.mul_add(adjusted, self.spread);
        let opt = |k: T, cap: bool| {
            let strike = (k - self.spread) / self.gearing;
            if !strike.all_lanes_finite() {
                return Err(CmsError::InvalidValue);
            }
            option(strike, cap == (self.gearing.val() > 0.)).map(|v| self.gearing.abs() * v)
        };
        let r = match self.payoff {
            CmsPayoff::Plain => raw,
            CmsPayoff::Covered(st) | CmsPayoff::Naked(st) => {
                crate::dated_structured_coupons::combine_cap_floor_rate(
                    raw,
                    st,
                    matches!(self.payoff, CmsPayoff::Naked(_)),
                    parity,
                    |k| coupon_gap(self.gearing, adjusted, self.spread, k),
                    opt,
                )?
            }
        };
        self.make_cash(forward, adjusted, raw, r)
    }
    // QuantLibRateBound cuts off only one option at a wing. Its
    // complement may retain a nonzero boundary quote there.
    pub(super) fn inside_parity_bounds(&self, k: T, bounds: Option<(f64, f64)>) -> bool {
        let strike = (k.val() - self.spread.val()) / self.gearing.val();
        bounds.is_some_and(|(lo, hi)| lo < strike && strike < hi)
    }

    /// Hypothetical coupon cash, without payment entitlement. Today's optional
    /// unpublished swap print can require a par forecast but has no smile variance.
    pub fn cash(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        cfg: CmsLinearTsr<'_, T>,
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        self.cash_and_weight(market, cfg, lookup)
            .map(|(cash, _)| cash)
    }

    pub(super) fn cash_and_weight(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        cfg: CmsLinearTsr<'_, T>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<(CmsCash<T>, Option<LinearTsrWeight<T>>), CmsError> {
        let mut weight = None;
        let cash = ql_ad::TapeScope::rollback_on_err(|| {
            self.cash_with_projection(market, cfg.vol_reference, cfg.vol_clock, |p| {
                let (t, f, exercise, tenor) = (p.time, p.forward, self.fixing, self.index.tenor);
                let index_curve = market.discount;
                let dref = index_curve.reference_date();
                let disc = CashflowDiscount::new(index_curve, market.discount_clock, dref)?;
                if !cfg.mean_reversion.all_lanes_finite() || cfg.mean_reversion.val() < 0. {
                    return Err(CmsError::InvalidValue);
                }
                let time = |d| cfg.vol_clock.year_fraction(exercise, d, None, None);
                let pay = time(self.payment);
                let mut shifted = T::zero();
                let mut gx = T::zero();
                let mut last = None;
                for c in p.swap.fixed_unit_leg() {
                    if c.payment_date <= dref {
                        return Err(CmsError::InvalidDates);
                    }
                    let df = disc.at(c.payment_date)?;
                    let t = time(c.payment_date);
                    let g = decay_ratio(cfg.mean_reversion * t) * t;
                    shifted += df * c.amount * loading_difference(cfg.mean_reversion, pay, t);
                    gx += df * c.amount * g;
                    last = Some(df * g);
                }
                // Validate the payment discount, which cancels from the
                // normalized mapping 1 + slope * (S - forward).
                disc.at(self.payment)?;
                let denom = f.mul_add(gx, last.ok_or(CmsError::InvalidValue)?);
                if !denom.all_lanes_finite() || denom.val() == 0. {
                    return Err(CmsError::InvalidValue);
                }
                let slope = shifted / denom;
                if !slope.all_lanes_finite() {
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
                let atf = atm
                    .model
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
                let width = atm.volatility
                    * t.sqrt()
                    * match atm.model {
                        OptionletModel::Normal => T::one(),
                        OptionletModel::ShiftedLognormal { .. } => pricing_forward + shift,
                    };
                let delta = cfg.smile_forward.map_or(T::zero(), |s| s - f);
                let mut psi = |k: T, gap: T, call: bool| -> Result<T, CmsError> {
                    let q = lookup(query(k))?;
                    if q.model != atm.model {
                        return Err(CmsError::InvalidSmile);
                    }
                    Ok(q.model.unit_price_with_difference(
                        pricing_forward,
                        k,
                        gap,
                        t,
                        q.volatility,
                        call,
                    )?)
                };
                // The contractual OTM side changes at f. If the smile uses
                // another forward, integrate the intervening intrinsic triangle
                // exactly and center the time value on the smile forward.
                let intrinsic = |x: T, from_right: bool| {
                    // At a moving split, take the derivative from inside
                    // the panel, just as for its time-value integral.
                    let negative = |x: T| {
                        if from_right {
                            T::zero().min_val(x)
                        } else {
                            x.min_val(T::zero())
                        }
                    };
                    let a = negative(x) - delta;
                    let b = negative(x - delta);
                    (a - b) * (a + b) * 0.5
                };
                let integrate =
                    |lo: T, hi: T, psi: &mut dyn FnMut(T, T, bool) -> Result<T, CmsError>| {
                        let tv = integrate_smile(&gl, lo - delta, hi - delta, width, |u| {
                            Ok::<_, CmsError>((
                                T::one(),
                                psi(pricing_forward + u, -u, u.val() >= 0.)?,
                            ))
                        })?;
                        Ok::<_, CmsError>(if cfg.smile_forward.is_some() {
                            tv + (intrinsic(hi, false) - intrinsic(lo, true))
                        } else {
                            tv
                        })
                    };
                let right = integrate(T::zero(), upper - f, &mut psi)?;
                let left = integrate(lower - f, T::zero(), &mut psi)?;
                // Integrate the adjustment itself. ATM time value cancels
                // analytically and can dwarf both wing integrals.
                let twice = slope * 2.;
                for side in [twice.mul_add(right, atf), (-twice).mul_add(left, atf)] {
                    if !side.all_lanes_finite() || side.val() < 0. {
                        return Err(CmsError::InvalidValue);
                    }
                }
                let adjustment = twice * (left + right);
                let adjusted = f + adjustment;
                let option = |k: T, call: bool| -> Result<T, CmsError> {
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
                    // Use the same OTM wing as the boundary quote at K=F.
                    // Differentiating a call quote with a put integral loses
                    // twice the mapping slope in the floor's strike gamma.
                    let x = k - f;
                    let otm = x.val() >= 0.;
                    let inside = lower.val() <= k.val() && k.val() <= upper.val();
                    let wing = if inside { otm } else { call };
                    let sign = if wing { 1. } else { -1. };
                    let boundary = slope.mul_add(x, T::one()) * psi(k, delta - x, otm)?;
                    let (lo, hi) = if wing { (x, upper - f) } else { (lower - f, x) };
                    let mut value = (twice * sign).mul_add(integrate(lo, hi, &mut psi)?, boundary);
                    if call != otm {
                        value += if inside {
                            (x - adjustment) * sign
                        } else {
                            -x * sign
                        };
                    }
                    if !value.all_lanes_finite() || value.val() < 0. {
                        return Err(CmsError::InvalidValue);
                    }
                    Ok(value)
                };
                let bounds = (lower.val(), upper.val());
                weight = Some(LinearTsrWeight {
                    slope,
                    bounds,
                    model: atm.model,
                });
                self.cash_from_options(
                    f,
                    adjusted,
                    |k| self.inside_parity_bounds(k, Some(bounds)),
                    option,
                )
            })
        })?;
        Ok((cash, weight))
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
            if !dates.entitled_coupon(self.payment, self.ex_coupon) {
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
