//! Dated digital IBOR/CMS coupons, IBOR/RFR range-accrual coupons, and FX-correlated quanto
//! rate coupon pricers (`DigitalIborCoupon`, `DigitalCmsCoupon`, `RangeAccrualFloatersCoupon`,
//! `BlackIborQuantoCouponPricer`).

use crate::dated_capfloor::{coupon_gap, coupon_option_price, option_gap};
use crate::{
    CmsError, CmsMarginalPricer, CmsPayoff, DatedCapFloorStrike, DatedCmsCoupon, DatedCmsTerms,
    DatedSwapIndex, DatedSwapIndexMarket, SwaptionVolQuery, SwaptionVolQuote,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, SwapValuationDates,
    YieldTermStructure,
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

    fn strikes<T: Real>(
        self,
        k: T,
        is_call: bool,
        position: DigitalPosition,
    ) -> Result<(T, T, f64), StructuredCouponError> {
        let (left, right) = self.epsilons(is_call, position);
        let (lo, hi) = (k - left, k + right);
        // Normalize by the spread actually quoted. Around a power of two,
        // the strikes can round by different amounts on either side.
        let width = hi.val() - lo.val();
        if !lo.all_lanes_finite() || !hi.all_lanes_finite() || !width.is_finite() || width <= 0. {
            return Err(StructuredCouponError::InvalidReplication);
        }
        Ok((lo, hi, width))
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

/// Cash-weighted digital and vanilla unit option at a common index strike.
#[allow(clippy::too_many_arguments)]
fn exact_index_digital_and_vanilla<T: Real>(
    model: OptionletModel<T>,
    adjusted_forward: T,
    index_strike: T,
    gap: Option<T>,
    expiry: f64,
    sigma: T,
    tail_above: bool,
    include_atm: bool,
    cash: T,
) -> Result<(T, T), StructuredCouponError> {
    let vanilla = model.discounted_price(
        adjusted_forward,
        index_strike,
        gap,
        expiry,
        sigma,
        T::one(),
        tail_above,
    )?;
    let delta = gap.unwrap_or_else(|| adjusted_forward - index_strike);
    let std_dev = sigma * expiry.sqrt();
    if std_dev.val() <= 0.0 {
        let diff = if tail_above {
            delta.val()
        } else {
            -delta.val()
        };
        let digital = if diff > 0.0 || (diff == 0. && include_atm) {
            cash
        } else {
            T::zero()
        };
        return Ok((digital, vanilla));
    }
    let digital = match model {
        OptionletModel::Normal => {
            let d = delta / std_dev;
            let sign = if tail_above { 1. } else { -1. };
            if d.val() * sign <= -8. {
                // In the far tail only the paid probability may be representable.
                ql_vol::bachelier_greeks(
                    delta,
                    T::zero(),
                    sigma,
                    T::from_f64(expiry),
                    cash,
                    tail_above,
                )
                .1 * sign
            } else {
                cash * (d * sign).norm_cdf()
            }
        }
        OptionletModel::ShiftedLognormal { shift } => {
            // unit_price above has already validated both displaced levels.
            ql_vol::black76_digital_with_difference(
                adjusted_forward + shift,
                index_strike + shift,
                delta,
                std_dev,
                cash,
                tail_above,
            )
        }
    };
    Ok((digital, vanilla))
}

// Integrate a short interval directly when subtracting the two digital
// tails (or the two asset digitals) would lose most of the result.
fn narrow_range<T: Real>(
    model: OptionletModel<T>,
    f: T,
    lo: T,
    hi: T,
    sl: T,
    sh: T,
) -> Option<(T, T)> {
    if sl.val() <= 0. || sh.val() <= 0. {
        return None;
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let (z, width, scale) = match model {
            OptionletModel::Normal => {
                let z = (lo - f) / sl;
                (z, ((hi - lo) - z * (sh - sl)) / sh, T::one())
            }
            OptionletModel::ShiftedLognormal { shift } => {
                let k = lo + shift;
                if k.val() <= 0. {
                    return Err(());
                }
                let z = ((lo - f) / (f + shift)).ln_1p() / sl + sl * 0.5;
                let width = (((hi - lo) / k).ln_1p() + (sh - sl) * ((sh + sl) * 0.5 - z)) / sh;
                (z, width, k)
            }
        };
        if !z.val().is_finite()
            || !width.val().is_finite()
            || width.val().abs() * (1. + z.val().abs()) > 0.125
            || (matches!(model, OptionletModel::ShiftedLognormal { .. })
                && width.val().abs() * sl.val() > 0.125)
        {
            return Err(());
        }
        let rule = ql_math::quadrature::gauss_legendre(8);
        let mut p = T::zero();
        let mut first = T::zero();
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = width * ((1. + node) * 0.5);
            let density = (z + u).norm_pdf() * (weight * 0.5);
            let rate = match model {
                OptionletModel::Normal => lo + sl * u,
                OptionletModel::ShiftedLognormal { .. } => lo + scale * (sl * u).exp_m1(),
            };
            p += density;
            first += rate * density;
        }
        // The integral uses the lower strike's volatility at both ends.
        // Restore the upper asset digital, including its independent risk.
        let upper = z + width;
        let correction = match model {
            OptionletModel::Normal => (sl - sh) * upper.norm_pdf(),
            OptionletModel::ShiftedLognormal { shift } => {
                (f + shift) * ql_math::normal_cdf_increment(upper - sl, sl - sh)
            }
        };
        Ok((p * width, first * width + correction))
    })
    .ok()
}

fn range_probability<T: Real>(p: T, q: T) -> Result<T, StructuredCouponError> {
    if !p.all_lanes_finite() || !q.all_lanes_finite() {
        return Err(StructuredCouponError::InvalidValue);
    }
    let tol = 1e-12;
    if p.val() > 1. + tol
        || q.val() < -tol
        || p.val() < q.val() - tol * p.val().abs().max(q.val().abs())
    {
        return Err(StructuredCouponError::InvalidReplication);
    }
    Ok((p - q).max_val(T::zero()).min_val(T::one()))
}

// Vertical spreads have nonnegative mass. With a normalized marginal
// the undiscounted unit payoff also bounds their value from above.
fn checked_digital<T: Real>(
    value: T,
    unit: f64,
    normalized: bool,
) -> Result<T, StructuredCouponError> {
    if !value.all_lanes_finite() {
        return Err(StructuredCouponError::InvalidValue);
    }
    let tolerance = unit * 1e-12;
    if value.val() < -tolerance || (normalized && value.val() - unit > tolerance) {
        return Err(StructuredCouponError::InvalidReplication);
    }
    Ok(if value.val() < 0. {
        T::zero()
    } else if normalized && value.val() > unit {
        T::from_f64(unit)
    } else {
        value
    })
}

/// A rate `gearing * index + spread` priced from index optionlets.
#[derive(Clone, Copy)]
pub(super) struct RateOptionlet<T: Real> {
    forward: T,
    gearing: T,
    spread: T,
    expiry: f64,
}

impl<T: Real> RateOptionlet<T> {
    pub(super) fn simple(forward: T, expiry: f64) -> Self {
        Self {
            forward,
            expiry,
            gearing: T::one(),
            spread: T::zero(),
        }
    }

    fn strike(self, k: T) -> Result<T, StructuredCouponError> {
        let idx = (k - self.spread) / self.gearing;
        idx.all_lanes_finite()
            .then_some(idx)
            .ok_or(StructuredCouponError::InvalidTerms)
    }

    fn index_gap(self, k: T, idx: T) -> Option<T> {
        option_gap(self.gearing, self.forward, self.spread, k, idx).map(|d| d / self.gearing)
    }

    // When the endpoint prices almost coincide, integrate their derivative
    // along the straight line joining the two (strike, volatility) quotes.
    // This is the same finite spread, without a new market lookup.
    fn narrow_slope(
        self,
        [lo, hi]: [T; 2],
        model: OptionletModel<T>,
        [sl, sh]: [T; 2],
        skew: Option<T>,
        call: bool,
        cash: T,
    ) -> Option<T> {
        use crate::{RateDigitalCallSpreadEngine, RateDigitalKind, RateDigitalSmileModel};
        let Self {
            forward: f,
            gearing: g,
            spread,
            expiry,
        } = self;
        let width = hi.val() - lo.val();
        let std = sl.val().min(sh.val()) * expiry.sqrt();
        let k = (lo.val() - spread.val()) / g.val();
        let (model, scale) = match model {
            OptionletModel::Normal => (RateDigitalSmileModel::Normal, std),
            OptionletModel::ShiftedLognormal { shift } => (
                RateDigitalSmileModel::ShiftedLognormal { shift },
                (k + shift.val()) * std.min(1.),
            ),
        };
        let z = ((f.val() - k) / scale).abs();
        let rel_vol = (sh.val() - sl.val()).abs() / sl.val().min(sh.val());
        let delta = width / g.val().abs() / scale;
        if !(scale > 0.
            && z < 48.
            && delta <= 1e-3
            && (delta + rel_vol * (1. + z)) * (1. + z) < 0.125)
        {
            return None;
        }
        let kind = if call == (g.val() > 0.) {
            RateDigitalKind::CashOrNothingCall
        } else {
            RateDigitalKind::CashOrNothingPut
        };
        ql_ad::TapeScope::rollback_on_err(|| {
            // The analytic smile can resolve a skew hidden by rounded quotes.
            let slope = skew
                .filter(|_| rel_vol <= f64::EPSILON.sqrt())
                .unwrap_or_else(|| (sh - sl) / width);
            let rule = ql_math::quadrature::gauss_legendre(8);
            // Shift the origin to the forward for this digital and vega.
            // Interpolate in the quoted rate interval before rounding.
            let gap = self.index_gap(lo, (lo - spread) / g);
            let (origin, model) = match (gap, model) {
                (Some(_), RateDigitalSmileModel::ShiftedLognormal { shift }) => (
                    T::zero(),
                    RateDigitalSmileModel::ShiftedLognormal { shift: f + shift },
                ),
                (Some(_), _) => (T::zero(), model),
                _ => (f, model),
            };
            let mut value = T::zero();
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let u = (1. + node) * 0.5;
                let strike = gap.map_or_else(
                    || (lo + u * width - spread) / g,
                    |d| T::from_f64(u * width) / g - d,
                );
                let vol = sl + (sh - sl) * u;
                let (p, _, vega) = RateDigitalCallSpreadEngine::flat_digital_and_vega(
                    model, kind, origin, strike, vol, expiry, cash,
                )
                .map_err(|_| ())?;
                let skew_value = g.abs() * vega * slope;
                value += (if call { p - skew_value } else { p + skew_value }) * (weight * 0.5);
            }
            value.all_lanes_finite().then_some(value).ok_or(())
        })
        .ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn digital(
        self,
        [lo, k, hi]: [T; 3],
        call: bool,
        cash: T,
        asset: bool,
        skew: Option<T>,
        ascending: bool,
        mut quote: impl FnMut(T) -> Result<(OptionletModel<T>, T), StructuredCouponError>,
    ) -> Result<T, StructuredCouponError> {
        let Self {
            forward: f,
            gearing: g,
            spread,
            expiry,
        } = self;
        let underlying = g.mul_add(f, spread);
        // Use the complementary spread if both options would be in the money.
        let flip = if call {
            underlying.val() > hi.val()
        } else {
            underlying.val() < lo.val()
        };
        let side = (call != flip) == (g.val() > 0.);
        let mut endpoint = |strike: T| -> Result<_, StructuredCouponError> {
            let idx = self.strike(strike)?;
            let (model, vol) = quote(idx)?;
            let gap = self.index_gap(strike, idx);
            let unit = model.discounted_price(f, idx, gap, expiry, vol, T::one(), side)?;
            Ok((model, vol, (idx, gap), unit))
        };
        let (low, high) = if ascending {
            (endpoint(lo)?, endpoint(hi)?)
        } else {
            let high = endpoint(hi)?;
            (endpoint(lo)?, high)
        };
        let ((ml, vl, _, pl), (mh, vh, _, ph)) = (low, high);
        // A remote spread can survive in cash units after the per-unit
        // vanilla prices have both underflowed.
        let scale = if pl.val().max(ph.val()) < 1e-260 {
            cash.val().abs().max(1.)
        } else {
            1.
        };
        let paid = |(model, vol, (idx, gap), unit): (OptionletModel<T>, T, (T, Option<T>), T)| {
            if scale == 1. {
                Ok(unit)
            } else {
                model.discounted_price(f, idx, gap, expiry, vol, T::from_f64(scale), side)
            }
        };
        let has_same_shift = match (ml, mh) {
            (OptionletModel::Normal, OptionletModel::Normal) => true,
            (
                OptionletModel::ShiftedLognormal { shift: l },
                OptionletModel::ShiftedLognormal { shift: h },
            ) => l.same_value_and_risk(&h),
            _ => false,
        };
        let narrow = if has_same_shift {
            self.narrow_slope(
                [lo, hi],
                ml,
                [vl, vh],
                skew,
                call != flip,
                T::from_f64(scale),
            )
        } else {
            None
        };
        let sign = if call { 1. } else { -1. };
        let slope = if let Some(value) = narrow {
            if flip { -value } else { value }
        } else {
            let diff = paid(low)? - paid(high)?;
            (diff * sign / (hi.val() - lo.val())) * g.abs()
        };
        let orientation = if flip { -1. } else { 1. };
        let slope = checked_digital(slope * orientation, scale, true)? * orientation;
        let amount = if asset {
            let vanilla = paid(endpoint(k)?)? * g.abs();
            let asset = k.mul_add(slope, vanilla * sign);
            if flip {
                underlying * scale + asset
            } else {
                asset
            }
        } else if flip {
            slope + scale
        } else {
            slope
        };
        Ok((cash / scale) * amount)
    }

    // For narrow verticals, cancel the common replication integral.
    // In coupon units Y = g S + s the density multiplier is
    // A(K) = 1 + β(K - Y₀), β = TSR slope / g. The call spread is
    // A(lo) D + β(2 average(C) - C(hi)), with the opposite sign for puts.
    fn linear_spread(
        self,
        [lo, k, hi]: [T; 3],
        call: bool,
        slope: T,
        mut quote: impl FnMut(T) -> Result<(OptionletModel<T>, T), StructuredCouponError>,
    ) -> Result<T, StructuredCouponError> {
        let width = hi.val() - lo.val();
        let d = self.digital([lo, k, hi], call, T::one(), false, None, call, &mut quote)?;
        let beta = slope / self.gearing;
        let signed = if call { beta } else { -beta };
        let gap = coupon_gap(self.gearing, self.forward, self.spread, lo);
        let boundary = self.vanilla(hi, call, &mut quote)?;
        let mut avg = T::zero();
        let side = call == (self.gearing.val() > 0.);
        for (u, w) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
            let idx = self.strike(lo + u * width)?;
            let (model, vol) = quote(idx)?;
            let offset = (gap - u * width) / self.gearing;
            avg += model.unit_price_with_difference(
                self.forward,
                idx,
                offset,
                self.expiry,
                vol,
                side,
            )? * w;
        }
        let value =
            (T::one() - beta * gap) * d + signed * (self.gearing.abs() * avg * 2. - boundary);
        checked_digital(value, 1., true)
    }

    fn vanilla(
        self,
        k: T,
        call: bool,
        mut lookup: impl FnMut(T) -> Result<(OptionletModel<T>, T), StructuredCouponError>,
    ) -> Result<T, StructuredCouponError> {
        let idx = self.strike(k)?;
        let (model, sigma) = lookup(idx)?;
        let side = call == (self.gearing.val() > 0.);
        Ok(coupon_option_price(
            model,
            self.forward,
            idx,
            self.gearing,
            option_gap(self.gearing, self.forward, self.spread, k, idx),
            self.expiry,
            sigma,
            self.gearing.abs(),
            side,
        )?)
    }

    fn legs(
        self,
        spec: &DigitalCouponSpec<T>,
        mut lookup: impl FnMut(T) -> Result<(OptionletModel<T>, T), StructuredCouponError>,
    ) -> Result<(T, T), StructuredCouponError> {
        evaluate_digital_legs(spec, |leg, call| match spec.method {
            DigitalValuationMethod::CallSpread(rep) => {
                let (lo, hi, _) = rep.strikes(leg.strike, call, leg.position)?;
                let (cash, asset) = match leg.payoff {
                    DigitalPayoffKind::CashOrNothing(cash) => (cash, false),
                    DigitalPayoffKind::AssetOrNothing => (T::one(), true),
                };
                self.digital(
                    [lo, leg.strike, hi],
                    call,
                    cash,
                    asset,
                    None,
                    call,
                    &mut lookup,
                )
            }
            DigitalValuationMethod::ExactDensity => {
                let idx = self.strike(leg.strike)?;
                let (model, sigma) = lookup(idx)?;
                let cash = match leg.payoff {
                    DigitalPayoffKind::CashOrNothing(cash) => cash,
                    DigitalPayoffKind::AssetOrNothing => leg.strike,
                };
                let (digital, unit) = exact_index_digital_and_vanilla(
                    model,
                    self.forward,
                    idx,
                    self.index_gap(leg.strike, idx),
                    self.expiry,
                    sigma,
                    call == (self.gearing.val() > 0.),
                    leg.include_atm,
                    cash,
                )?;
                if matches!(leg.payoff, DigitalPayoffKind::CashOrNothing(_)) {
                    Ok(digital)
                } else {
                    let vanilla = self.gearing.abs() * unit;
                    Ok(if call {
                        digital + vanilla
                    } else {
                        digital - vanilla
                    })
                }
            }
        })
    }
}

fn evaluate_digital_legs<T: Real>(
    spec: &DigitalCouponSpec<T>,
    mut eval: impl FnMut(DigitalOptionLeg<T>, bool) -> Result<T, StructuredCouponError>,
) -> Result<(T, T), StructuredCouponError> {
    let c = spec.call.map(|leg| eval(leg, true)).transpose()?;
    let p = spec.put.map(|leg| eval(leg, false)).transpose()?;
    Ok((c.unwrap_or_else(T::zero), p.unwrap_or_else(T::zero)))
}

#[allow(clippy::too_many_arguments)]
fn build_digital_cash<T: Real>(
    spec: &DigitalCouponSpec<T>,
    index_fixing: T,
    adjusted_fixing: T,
    underlying_rate: T,
    call_option_rate: T,
    put_option_rate: T,
    accrual_notional: f64,
    seasoned: bool,
) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
    let call_csi = spec.call.map_or(0.0, |c| c.position.sign());
    let put_csi = spec.put.map_or(0.0, |p| p.position.sign());
    let rate = (if spec.naked_option {
        T::zero()
    } else {
        underlying_rate
    }) + call_option_rate * call_csi
        + put_option_rate * put_csi;
    let amount = rate * accrual_notional;
    if ![
        index_fixing,
        adjusted_fixing,
        underlying_rate,
        call_option_rate,
        put_option_rate,
        rate,
        amount,
    ]
    .iter()
    .all(Real::all_lanes_finite)
    {
        return Err(StructuredCouponError::InvalidValue);
    }
    Ok(DatedDigitalCouponCash {
        index_fixing,
        adjusted_fixing,
        underlying_rate,
        call_option_rate,
        put_option_rate,
        rate,
        amount,
        seasoned,
    })
}

fn build_seasoned_digital_cash<T: Real>(
    spec: &DigitalCouponSpec<T>,
    index_fixing: T,
    adjusted_fixing: T,
    gearing: T,
    spread: T,
    accrual_notional: f64,
) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
    let underlying_rate = gearing.mul_add(adjusted_fixing, spread);
    let call_rate = spec
        .call
        .map_or_else(T::zero, |c| c.realized_payoff(underlying_rate, true));
    let put_rate = spec
        .put
        .map_or_else(T::zero, |p| p.realized_payoff(underlying_rate, false));
    build_digital_cash(
        spec,
        index_fixing,
        adjusted_fixing,
        underlying_rate,
        call_rate,
        put_rate,
        accrual_notional,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn discount_entitled_cash<T: Real, C, D: YieldTermStructure<T> + ?Sized>(
    as_of: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
    eval_cash: impl FnOnce() -> Result<C, StructuredCouponError>,
    amount_of: impl FnOnce(&C) -> T,
) -> Result<(Option<C>, T), StructuredCouponError> {
    if !dates.valid(as_of, discount.reference_date()) {
        return Err(StructuredCouponError::InvalidDates);
    }
    if !dates.entitled_coupon(payment, ex_coupon) {
        return Ok((None, T::zero()));
    }
    let cash = eval_cash()?;
    let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(payment)?;
    let npv = amount_of(&cash) * df;
    if !npv.all_lanes_finite() {
        return Err(StructuredCouponError::InvalidValue);
    }
    Ok((Some(cash), npv))
}

fn entitled_discount_factor<T: Real, D: YieldTermStructure<T> + ?Sized>(
    as_of: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
) -> Result<Option<T>, StructuredCouponError> {
    if !dates.valid(as_of, discount.reference_date()) {
        return Err(StructuredCouponError::InvalidDates);
    }
    if !dates.entitled_coupon(payment, ex_coupon) {
        return Ok(None);
    }
    Ok(Some(
        CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(payment)?,
    ))
}

pub(super) fn combine_cap_floor_rate<T: Real, E>(
    raw_rate: T,
    strikes: DatedCapFloorStrike<T>,
    naked: bool,
    parity: impl Fn(T) -> bool,
    gap: impl Fn(T) -> T,
    mut option_rate: impl FnMut(T, bool) -> Result<T, E>,
) -> Result<T, E> {
    match (strikes, naked) {
        // Keep the clipped coupon and add only out-of-the-money time value.
        (DatedCapFloorStrike::Cap(k), false) => {
            let above = raw_rate.val() > k.val() && parity(k);
            Ok((if above { k } else { raw_rate }) - option_rate(k, !above)?)
        }
        (DatedCapFloorStrike::Floor(k), false) => {
            let below = raw_rate.val() < k.val() && parity(k);
            Ok((if below { k } else { raw_rate }) + option_rate(k, below)?)
        }
        (DatedCapFloorStrike::Collar { cap, floor }, false) => {
            let below = raw_rate.val() < floor.val() && parity(floor);
            let above = raw_rate.val() > cap.val() && parity(cap);
            let base = if below {
                floor
            } else if above {
                cap
            } else {
                raw_rate
            };
            Ok(base + (option_rate(floor, below)? - option_rate(cap, !above)?))
        }
        (DatedCapFloorStrike::Cap(k), true) => option_rate(k, true),
        (DatedCapFloorStrike::Floor(k), true) => option_rate(k, false),
        (DatedCapFloorStrike::Collar { cap, floor }, true) => {
            // Difference two prices on the same side before adding parity.
            // Retain separate strike/quote risk and deterministic ties.
            if cap.val() == floor.val() && parity(cap) {
                let call = raw_rate.val() <= cap.val();
                let d = gap(if call { floor } else { cap });
                if d.val() != 0. || cap.same_value_and_risk(&floor) {
                    return Ok((option_rate(cap, call)? - option_rate(floor, call)?) + d);
                }
            }
            Ok(option_rate(cap, true)? - option_rate(floor, false)?)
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
        vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.cash_with_quanto_inner(market, model, vol_reference, vol_clock, quanto, vol_lookup)
        })
    }

    fn cash_with_quanto_inner<F: YieldTermStructure<T> + ?Sized>(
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

        let accrual_notional = self.coupon.accrual_fraction() * self.notional;
        if expiry == 0.0 {
            let base = self.coupon.value_with_timing(
                market,
                1.0,
                T::one(),
                T::zero(),
                if hist.is_some() { None } else { self.timing },
            )?;
            return build_seasoned_digital_cash(
                &self.spec,
                base.fixing,
                base.adjusted_fixing,
                self.gearing,
                self.spread,
                accrual_notional,
            );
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

        let (call_rate, put_rate) = RateOptionlet {
            forward: adj_fixing,
            gearing: self.gearing,
            spread: self.spread,
            expiry,
        }
        .legs(&self.spec, |k| Ok((model, vol_lookup(fixing_date, k)?)))?;

        build_digital_cash(
            &self.spec,
            raw_fixing,
            adj_fixing,
            und_rate,
            call_rate,
            put_rate,
            accrual_notional,
            false,
        )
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
        ql_ad::TapeScope::rollback_on_err(|| {
            let (cash, npv) = discount_entitled_cash(
                market.as_of,
                self.coupon.payment_date(),
                self.coupon.ex_coupon_date(),
                discount,
                discount_clock,
                dates,
                || self.cash(market, model, vol_reference, vol_clock, vol_lookup),
                |c| c.amount,
            )?;
            Ok(DatedDigitalCouponValue { cash, npv })
        })
    }
}

// The supplied affine terms act on the foreign CMS fixing in its
// payment measure. Transport the entire payoff, including its strikes,
// through the same deterministic quanto map as its mean.
struct CmsMarginal<T: Real> {
    raw: T,
    adjusted: T,
    quanto: T,
    expiry: f64,
    coupon: DatedCmsCoupon<T>,
    linear: Option<crate::dated_cms::LinearTsrWeight<T>>,
    unit_mass: bool,
    zero_vol: bool,
}

impl<T: Real> CmsMarginalPricer<'_, T> {
    fn cash(
        self,
        coupon: &DatedCmsCoupon<T>,
        market: &DatedSwapIndexMarket<'_, T>,
        lookup: &mut impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<crate::CmsCash<T>, CmsError> {
        match self {
            Self::LinearTsr(cfg) => coupon.cash(market, cfg, lookup),
            Self::Hagan(cfg) => coupon.cash_hagan(market, cfg, lookup),
        }
    }

    // At zero variance the exact endpoint payment is known in coupon
    // units. Still check the native model bounds and every smile lookup.
    fn endpoint(
        self,
        coupon: &DatedCmsCoupon<T>,
        market: &DatedSwapIndexMarket<'_, T>,
        fixed: Option<T>,
        lookup: &mut impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<T, CmsError> {
        if let Some(f) = fixed {
            ql_ad::TapeScope::probe(|| {
                self.cash(coupon, market, &mut |query| {
                    let q = lookup(query)?;
                    if q.volatility.val() != 0. || q.volatility.has_nonzero_derivative_lanes() {
                        return Err(CmsError::InvalidSmile);
                    }
                    Ok(q)
                })
                .map(|_| ())
            })?;
            return Ok(coupon.realized(f).1);
        }
        Ok(self.cash(coupon, market, lookup)?.rate)
    }

    fn marginal(
        self,
        coupon: &DatedCmsCoupon<T>,
        market: &DatedSwapIndexMarket<'_, T>,
        quanto: Option<&QuantoRateAdjustment<T>>,
        lookup: &mut impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<CmsMarginal<T>, StructuredCouponError> {
        if !coupon.matches_index(market.index) {
            return Err(StructuredCouponError::InvalidTerms);
        }
        let plain = coupon.with_unit_terms(T::one(), T::zero(), CmsPayoff::Plain);
        let mut zero_vol = !matches!(self, Self::LinearTsr(cfg) if cfg.smile_forward.is_some());
        let track = |query| {
            let q = lookup(query)?;
            zero_vol &= q.volatility.val() == 0. && !q.volatility.has_nonzero_derivative_lanes();
            Ok(q)
        };
        let (cash, linear) = match self {
            Self::LinearTsr(cfg) => plain.cash_and_weight(market, cfg, track)?,
            Self::Hagan(cfg) => (plain.cash_hagan(market, cfg, track)?, None),
        };
        let unit_mass = zero_vol
            || !matches!(
                self,
                Self::Hagan(crate::CmsHagan {
                    replication: crate::HaganReplication::Numerical { .. },
                    ..
                })
            );
        let raw = cash
            .index_fixing
            .ok_or(StructuredCouponError::InvalidValue)?;
        let adjusted = cash
            .adjusted_fixing
            .ok_or(StructuredCouponError::InvalidValue)?;
        let fixing = coupon.fixing_date();
        let (reference, clock) = match self {
            Self::LinearTsr(cfg) => (cfg.vol_reference, cfg.vol_clock),
            Self::Hagan(cfg) => (cfg.vol_reference, cfg.vol_clock),
        };
        let expiry = if fixing <= market.ibor.as_of {
            0.
        } else {
            ql_curves::curve_time(clock, reference, fixing)
        };
        let mut forward = adjusted;
        let mut translated = coupon.clone();
        if let Some(q) = quanto
            && expiry > 0.
        {
            let quote = lookup(SwaptionVolQuery {
                exercise: fixing,
                swap_length: f64::from(coupon.tenor().months()) / 12.,
                forward: raw,
                strike: raw,
            })?;
            forward = q.adjust_forward(adjusted, quote.volatility, expiry, quote.model)?;
            let d = q.drift_rate(quote.volatility) * expiry;
            let (g, s) = match quote.model {
                OptionletModel::Normal => (
                    coupon.gearing(),
                    coupon.gearing().mul_add(d, coupon.spread()),
                ),
                OptionletModel::ShiftedLognormal { shift } => (
                    coupon.gearing() * d.exp(),
                    coupon
                        .gearing()
                        .mul_add(shift * d.exp_m1(), coupon.spread()),
                ),
            };
            if !g.all_lanes_finite()
                || !s.all_lanes_finite()
                || g.val() == 0. && coupon.gearing().val() != 0.
            {
                return Err(StructuredCouponError::InvalidValue);
            }
            translated = coupon.with_unit_terms(g, s, coupon.payoff());
        }
        Ok(CmsMarginal {
            raw,
            adjusted,
            quanto: forward,
            expiry,
            coupon: translated,
            linear,
            unit_mass,
            zero_vol,
        })
    }
}

/// Dated digital CMS coupon (`DigitalCmsCoupon`) supporting `LinearTsr` and `Hagan` marginal CMS
/// convexity replication, exact normal/shifted-lognormal digital density, and call-spread
/// replication (`Central`, `Left`, `Right`, `Sub`, `Super`), plus seasoned fixing resolution.
/// Call spreads reprice native CMS options under the same affine quanto map
/// as [`QuantoRateAdjustment::price_cms_coupon`]. Exact density uses the
/// selected optionlet distribution centered on the adjusted CMS fixing.
/// An unresolved numerical spread returns [`StructuredCouponError::InvalidReplication`].
#[derive(Clone, Debug)]
pub struct DatedDigitalCmsCoupon<T: Real = f64> {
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
        let plain_coupon = DatedCmsCoupon::new(index, base_terms)?;
        Ok(Self { plain_coupon, spec })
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
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.cash_with_quanto_inner(market, pricer, quanto, lookup)
        })
    }

    fn cash_with_quanto_inner(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        pricer: CmsMarginalPricer<'_, T>,
        quanto: Option<&QuantoRateAdjustment<T>>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedDigitalCouponCash<T>, StructuredCouponError> {
        if let Some(q) = quanto {
            q.validate()?;
        }
        let base = &self.plain_coupon;
        let state = pricer.marginal(base, market, quanto, &mut lookup)?;
        let accrual_notional = base.accrual_fraction() * base.notional();
        if state.expiry == 0. {
            return build_seasoned_digital_cash(
                &self.spec,
                state.raw,
                state.adjusted,
                base.gearing(),
                base.spread(),
                accrual_notional,
            );
        }
        let translated = &state.coupon;
        let (call_rate, put_rate) = match self.spec.method {
            DigitalValuationMethod::CallSpread(rep) => {
                evaluate_digital_legs(&self.spec, |leg, call| {
                    let (lo, hi, width) = rep.strikes(leg.strike, call, leg.position)?;
                    let rate = translated.gearing().mul_add(state.raw, translated.spread());
                    let inside = state.linear.as_ref().is_none_or(|m| {
                        [lo, hi]
                            .iter()
                            .all(|&k| translated.inside_parity_bounds(k, Some(m.bounds)))
                    });
                    let scale = leg
                        .strike
                        .val()
                        .abs()
                        .max(rate.val().abs())
                        .max(translated.spread().val().abs());
                    let fixed = (inside && state.zero_vol).then_some(state.raw);
                    let tiny = fixed.is_none() && width < f64::EPSILON.sqrt() * scale;
                    let price = |k, side, lookup: &mut _| -> Result<T, StructuredCouponError> {
                        let strike = if side {
                            DatedCapFloorStrike::Cap(k)
                        } else {
                            DatedCapFloorStrike::Floor(k)
                        };
                        let option = translated.with_payoff(CmsPayoff::Naked(strike));
                        Ok(pricer.endpoint(&option, market, fixed, lookup)?)
                    };
                    let slope = if tiny
                        && inside
                        && let Some(m) = &state.linear
                        && matches!(pricer, CmsMarginalPricer::LinearTsr(cfg) if cfg.smile_forward.is_none())
                    {
                        RateOptionlet {
                            forward: state.raw,
                            gearing: translated.gearing(),
                            spread: translated.spread(),
                            expiry: state.expiry,
                        }
                        .linear_spread(
                            [lo, leg.strike, hi],
                            call,
                            m.slope,
                            |strike| {
                                let q = lookup(SwaptionVolQuery {
                                    exercise: base.fixing_date(),
                                    swap_length: f64::from(base.tenor().months()) / 12.,
                                    forward: state.raw,
                                    strike,
                                })?;
                                if q.model != m.model {
                                    return Err(CmsError::InvalidSmile.into());
                                }
                                Ok((q.model, q.volatility))
                            },
                        )?
                    } else {
                        // Only the normalized models have complementary tails.
                        let flip = state.unit_mass
                            && inside
                            && if call {
                                rate.val() > hi.val()
                            } else {
                                rate.val() < lo.val()
                            };
                        let side = call != flip;
                        let (a, b) = if call {
                            (price(lo, side, &mut lookup)?, price(hi, side, &mut lookup)?)
                        } else {
                            (price(hi, side, &mut lookup)?, price(lo, side, &mut lookup)?)
                        };
                        // Independently integrated values and rounded index strikes
                        // cannot resolve this interval. A zero OTM wing is exact.
                        if tiny && (a.val() != 0. || b.val() != 0.) {
                            return Err(StructuredCouponError::InvalidReplication);
                        }
                        let diff = if flip { b - a } else { a - b };
                        let p = checked_digital(diff / width, 1., state.unit_mass)?;
                        // Numerical Hagan does not have unit mass. A tail above
                        // one is admissible only if its complement is nonnegative.
                        if !state.unit_mass && p.val() > 1. + 1e-12 {
                            ql_ad::TapeScope::probe(|| {
                                let other = (price(hi, !side, &mut lookup)?
                                    - price(lo, !side, &mut lookup)?)
                                    / width;
                                checked_digital(if call { other } else { -other }, 1., false)
                                    .map(|_| ())
                            })?;
                        }
                        if flip { T::one() - p } else { p }
                    };
                    Ok(match leg.payoff {
                        DigitalPayoffKind::CashOrNothing(cash) => cash * slope,
                        DigitalPayoffKind::AssetOrNothing => {
                            let vanilla = price(leg.strike, call, &mut lookup)?;
                            leg.strike
                                .mul_add(slope, if call { vanilla } else { -vanilla })
                        }
                    })
                })?
            }
            DigitalValuationMethod::ExactDensity => RateOptionlet {
                forward: state.adjusted,
                gearing: translated.gearing(),
                spread: translated.spread(),
                expiry: state.expiry,
            }
            .legs(&self.spec, |strike| {
                let q = lookup(SwaptionVolQuery {
                    exercise: base.fixing_date(),
                    swap_length: f64::from(base.tenor().months()) / 12.,
                    forward: state.raw,
                    strike,
                })?;
                Ok((q.model, q.volatility))
            })?,
        };
        build_digital_cash(
            &self.spec,
            state.raw,
            state.quanto,
            base.gearing().mul_add(state.quanto, base.spread()),
            call_rate,
            put_rate,
            accrual_notional,
            false,
        )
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
        ql_ad::TapeScope::rollback_on_err(|| {
            let (cash, npv) = discount_entitled_cash(
                market.ibor.as_of,
                self.payment_date(),
                self.plain_coupon.ex_coupon_date(),
                discount,
                discount_clock,
                dates,
                || self.cash(market, pricer, lookup),
                |c| c.amount,
            )?;
            Ok(DatedDigitalCouponValue { cash, npv })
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
    /// Includes unpublished fixings with no remaining model variance.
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
        let fwd = self
            .index
            .forecast_fixing(fixing_date, market.forward, market.curve_clock)?;
        Ok((fwd, false))
    }

    fn forecast_window(
        &self,
        f: T,
        model: OptionletModel<T>,
        expiry: f64,
        mut quote: impl FnMut(T) -> Result<T, OptionletError>,
    ) -> Result<(T, T), StructuredCouponError> {
        let (lo, hi) = (self.lower, self.upper);
        let floating = matches!(self.payoff, RangeAccrualPayoff::FloatingObservation { .. });
        // Below the forward subtract put digitals to retain the lower tail.
        // Inclusive bounds require P(X<=H)-P(X<L) or P(X>=L)-P(X>H).
        let mut call = f.val() <= hi.val();
        let (pl, ph, vl, vh) = match self.method {
            DigitalValuationMethod::ExactDensity => {
                let sl = quote(lo)?;
                let sh = quote(hi)?;
                if let OptionletModel::ShiftedLognormal { shift } = model {
                    let log = ((f.val() - hi.val()) / (hi.val() + shift.val())).ln_1p();
                    call = log <= 0.5 * sh.val() * sh.val() * expiry;
                }
                let (pl, vl) = exact_index_digital_and_vanilla(
                    model,
                    f,
                    lo,
                    None,
                    expiry,
                    sl,
                    call,
                    call,
                    T::one(),
                )?;
                let (ph, vh) = exact_index_digital_and_vanilla(
                    model,
                    f,
                    hi,
                    None,
                    expiry,
                    sh,
                    call,
                    !call,
                    T::one(),
                )?;
                if (pl.val() - ph.val()).abs() <= 0.02 * pl.val().max(ph.val())
                    && let Some((p, asset)) =
                        narrow_range(model, f, lo, hi, sl * expiry.sqrt(), sh * expiry.sqrt())
                {
                    return self.checked_window(range_probability(p, T::zero())?, asset, vl, vh);
                }
                (pl, ph, vl, vh)
            }
            DigitalValuationMethod::CallSpread(rep) => {
                let (l1, l2, _) = rep.strikes(lo, true, DigitalPosition::Long)?;
                let (h1, h2, _) = rep.strikes(hi, true, DigitalPosition::Long)?;
                let mut lookup = |k: T| {
                    if let OptionletModel::ShiftedLognormal { shift } = model
                        && (k + shift).val() <= 0.
                    {
                        return Err(StructuredCouponError::InvalidReplication);
                    }
                    Ok((model, quote(k)?))
                };
                // Hold the original call-spread strikes and quote order fixed.
                let option = RateOptionlet::simple(f, expiry);
                let mut probability = |strikes| {
                    option.digital(strikes, call, T::one(), false, None, true, &mut lookup)
                };
                let pl = probability([l1, lo, l2])?;
                let ph = probability([h1, hi, h2])?;
                let (vl, vh) = if floating {
                    (
                        model.unit_price(f, lo, expiry, lookup(lo)?.1, call)?,
                        model.unit_price(f, hi, expiry, lookup(hi)?.1, call)?,
                    )
                } else {
                    (T::zero(), T::zero())
                };
                (pl, ph, vl, vh)
            }
        };
        let (p, asset) = if call {
            (range_probability(pl, ph)?, (lo * pl + vl) - (hi * ph + vh))
        } else {
            (range_probability(ph, pl)?, (hi * ph - vh) - (lo * pl - vl))
        };
        self.checked_window(p, asset, vl, vh)
    }

    fn checked_window(
        &self,
        p: T,
        asset: T,
        vl: T,
        vh: T,
    ) -> Result<(T, T), StructuredCouponError> {
        if matches!(self.payoff, RangeAccrualPayoff::FloatingObservation { .. })
            && matches!(self.method, DigitalValuationMethod::ExactDensity)
        {
            // A valid first moment lies between L*P and H*P.
            let support = self.lower.val().abs().max(self.upper.val().abs());
            let scale = (support * p.val()).max(vl.val().abs()).max(vh.val().abs());
            let tol = 256. * f64::EPSILON * scale;
            if asset.val() < self.lower.val() * p.val() - tol
                || asset.val() > self.upper.val() * p.val() + tol
            {
                return Err(StructuredCouponError::InvalidReplication);
            }
        }
        Ok((p, asset))
    }

    pub fn cash<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedRangeAccrualCash<T>, StructuredCouponError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.cash_inner(market, model, vol_reference, vol_clock, vol_lookup)
        })
    }

    fn cash_inner<F: YieldTermStructure<T> + ?Sized>(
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
        let mut weighted_prob = T::zero();
        let mut weighted_rate_sum = T::zero();
        let mut details = Vec::with_capacity(self.observations.len());

        for obs in &self.observations {
            let (fwd, has_hist) = self.resolve_or_forecast_fixing(obs.fixing_date, market)?;
            known_count += usize::from(has_hist);
            let (prob_in, asset_in) = if has_hist
                || obs.fixing_date <= market.as_of
                || obs.fixing_date <= vol_reference
            {
                let inside = fwd.val() >= self.lower.val() && fwd.val() <= self.upper.val();
                if inside {
                    (T::one(), fwd)
                } else {
                    (T::zero(), T::zero())
                }
            } else {
                let expiry = vol_clock.year_fraction(vol_reference, obs.fixing_date, None, None);
                if !expiry.is_finite() || expiry <= 0.0 {
                    return Err(StructuredCouponError::InvalidDates);
                }
                self.forecast_window(fwd, model, expiry, |k| vol_lookup(obs.fixing_date, k))?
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
                seasoned: has_hist,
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
            future_observations: self.observations.len() - known_count,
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
        ql_ad::TapeScope::rollback_on_err(|| {
            let (cash, npv) = discount_entitled_cash(
                market.as_of,
                self.payment,
                self.ex_coupon,
                discount,
                discount_clock,
                dates,
                || self.cash(market, model, vol_reference, vol_clock, vol_lookup),
                |c| c.amount,
            )?;
            Ok(DatedRangeAccrualValue { cash, npv })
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

impl<T: Real> QuantoCouponValue<T> {
    fn unentitled() -> Self {
        Self {
            unadjusted_forward: None,
            quanto_forward: None,
            rate: None,
            amount: None,
            npv: T::zero(),
        }
    }

    fn from_rate(
        unadjusted_forward: Option<T>,
        quanto_forward: Option<T>,
        rate: T,
        accrual_notional: f64,
        df_dom: T,
    ) -> Result<Self, StructuredCouponError> {
        let amount = rate * accrual_notional;
        let npv = amount * df_dom;
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite() {
            return Err(StructuredCouponError::InvalidValue);
        }
        Ok(Self {
            unadjusted_forward,
            quanto_forward,
            rate: Some(rate),
            amount: Some(amount),
            npv,
        })
    }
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
        ql_ad::TapeScope::rollback_on_err(|| {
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
                    if !shift.all_lanes_finite()
                        || shift.val() < 0.0
                        || (forward + shift).val() <= 0.0
                    {
                        return Err(StructuredCouponError::InvalidTerms);
                    }
                    if integrated_drift.val().abs() <= 0.5 {
                        (forward + shift).mul_add(integrated_drift.exp_m1(), forward)
                    } else {
                        (forward + shift) * integrated_drift.exp() - shift
                    }
                }
            };
            out.all_lanes_finite()
                .then_some(out)
                .ok_or(StructuredCouponError::InvalidValue)
        })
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
        rate_vol_lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<QuantoCouponValue<T>, StructuredCouponError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_ibor_coupon_inner(
                coupon,
                notional,
                gearing,
                spread,
                strikes,
                timing,
                foreign_market,
                domestic_discount,
                domestic_clock,
                dates,
                model,
                vol_reference,
                vol_clock,
                rate_vol_lookup,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_ibor_coupon_inner<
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
            || strikes.is_some_and(|(k, _)| !k.valid_bound())
            || !spread.all_lanes_finite()
        {
            return Err(StructuredCouponError::InvalidTerms);
        }
        let Some(df_dom) = entitled_discount_factor(
            foreign_market.as_of,
            coupon.payment_date(),
            coupon.ex_coupon_date(),
            domestic_discount,
            domestic_clock,
            dates,
        )?
        else {
            return Ok(QuantoCouponValue::unentitled());
        };
        if let Some((st, false)) = strikes
            && let Some(k) = st.common_strike()
        {
            return QuantoCouponValue::from_rate(
                None,
                None,
                k,
                coupon.accrual_fraction() * notional,
                df_dom,
            );
        }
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
            Some((st, naked)) => combine_cap_floor_rate(
                raw_rate,
                st,
                naked,
                |_| true,
                |k| coupon_gap(gearing, quanto_fwd, spread, k),
                |rate_k, is_cap| {
                    if expiry == 0.0 {
                        let gap = coupon_gap(gearing, quanto_fwd, spread, rate_k);
                        return Ok((if is_cap { gap } else { -gap }).max_val(T::zero()));
                    }
                    RateOptionlet {
                        forward: quanto_fwd,
                        gearing,
                        spread,
                        expiry,
                    }
                    .vanilla(rate_k, is_cap, |k_idx| {
                        Ok((model, rate_vol_lookup(fixing_date, k_idx)?))
                    })
                },
            )?,
        };

        QuantoCouponValue::from_rate(
            Some(unadj_fwd),
            Some(quanto_fwd),
            rate,
            coupon.accrual_fraction() * notional,
            df_dom,
        )
    }

    /// Value a foreign-currency CMS coupon (plain, covered, or naked cap/floor/collar) paid in
    /// domestic currency on `domestic_discount`. The explicit notional, gearing
    /// and spread override the template's. With domestic currency per foreign
    /// unit, the deterministic drift is −ρ σFX σCMS times expiry under the
    /// domestic payment measure. Add it to the normal fixing, or multiply
    /// the displaced Black fixing by its exponential. The native foreign
    /// CMS pricer values the resulting affine payoff at translated strikes.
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
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<QuantoCouponValue<T>, StructuredCouponError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_cms_coupon_inner(
                cms_coupon,
                notional,
                gearing,
                spread,
                foreign_market,
                domestic_discount,
                domestic_clock,
                dates,
                pricer,
                lookup,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_cms_coupon_inner<D: YieldTermStructure<T> + ?Sized>(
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
        let Some(df_dom) = entitled_discount_factor(
            foreign_market.ibor.as_of,
            cms_coupon.payment_date(),
            cms_coupon.ex_coupon_date(),
            domestic_discount,
            domestic_clock,
            dates,
        )?
        else {
            return Ok(QuantoCouponValue::unentitled());
        };
        let accrual_notional = cms_coupon.accrual_fraction() * notional;
        let coupon = cms_coupon.with_unit_terms(gearing, spread, cms_coupon.payoff());
        if let Some(rate) = coupon.fixed_rate() {
            return QuantoCouponValue::from_rate(None, None, rate, accrual_notional, df_dom);
        }
        let state = pricer.marginal(&coupon, foreign_market, Some(self), &mut lookup)?;
        let rate = if state.expiry == 0.
            || gearing.val() == 0.
            || matches!(coupon.payoff(), CmsPayoff::Plain)
        {
            coupon.realized(state.quanto).1
        } else {
            pricer
                .cash(&state.coupon, foreign_market, &mut lookup)?
                .rate
        };
        QuantoCouponValue::from_rate(
            Some(state.adjusted),
            Some(state.quanto),
            rate,
            accrual_notional,
            df_dom,
        )
    }
}
