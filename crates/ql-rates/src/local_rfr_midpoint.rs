//! QuantLib/ORE midpoint approximation for a *one-sided* local overnight
//! bound, not a joint daily-reset model. All values are undiscounted.
use crate::{OptionletError, OptionletModel};
use ql_ad::Real;
use ql_curves::{RateIndexError, YieldTermStructure, forecast_log_growth};
use ql_instruments::{
    IndexMarket, OvernightAveraging, OvernightCoupon, OvernightCouponError, OvernightCouponValue,
    OvernightLocalBounds, OvernightLocalProjection,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RfrMidpointStrike<T: Real = f64> {
    Cap(T),
    Floor(T),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RfrMidpointValue<T: Real = f64> {
    pub plain: OvernightCouponValue<T>,
    pub covered_rate: T,
    pub covered_amount: T,
    /// Long standalone cap or floor, scaled by the absolute gearing.
    pub naked_rate: T,
    pub naked_amount: T,
    /// None for the exact, fully historical calculation.
    pub midpoint_time: Option<f64>,
}
#[derive(Debug, Error, PartialEq)]
pub enum RfrMidpointError {
    #[error("live midpoint requires aligned deposit/weight and accrual dates on the index clock")]
    UnsupportedWindow,
    #[error(
        "nonzero gearing is required; the live daily-spread approximation requires unit gearing"
    )]
    InvalidGearing,
    #[error("invalid midpoint time or unrepresentable growth/payoff")]
    InvalidValue,
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

/// Bound daily fixings (or daily fixing plus inside spread), then apply the
/// signed gearing and any outside spread. Query *raw annual* volatility at
/// the midpoint in volatility-clock time and the effective *index* strike.
/// A zero-vol midpoint still uses a representative forward; use the coupon's
/// deterministic-forward clipping API for exact pathwise nonflat clipping.
#[allow(clippy::too_many_arguments)]
pub fn price_local_rfr_midpoint<T: Real, C: YieldTermStructure<T> + ?Sized>(
    coupon: &OvernightCoupon,
    market: &IndexMarket<'_, C>,
    notional: f64,
    gearing: T,
    spread: T,
    strike: RfrMidpointStrike<T>,
    model: OptionletModel<T>,
    vol_reference: Date,
    vol_clock: &DayCounter,
    mut annual_vol: impl FnMut(f64, T) -> Result<T, OptionletError>,
) -> Result<RfrMidpointValue<T>, RfrMidpointError> {
    if !gearing.all_lanes_finite() || gearing.val() == 0. {
        return Err(RfrMidpointError::InvalidGearing);
    }
    let (bound, k, call) = match strike {
        RfrMidpointStrike::Cap(k) => (OvernightLocalBounds::Cap(k), k, true),
        RfrMidpointStrike::Floor(k) => (OvernightLocalBounds::Floor(k), k, false),
    };
    let finish = |plain: OvernightCouponValue<T>,
                  covered_rate: T,
                  covered_amount: T,
                  naked_rate: T,
                  midpoint_time| {
        let naked_amount = naked_rate * coupon.accrual_fraction() * notional;
        if ![covered_rate, covered_amount, naked_rate, naked_amount]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(RfrMidpointError::InvalidValue);
        }
        Ok(RfrMidpointValue {
            plain,
            covered_rate,
            covered_amount,
            naked_rate,
            naked_amount,
            midpoint_time,
        })
    };
    match coupon.local_bounded_value(
        market,
        notional,
        gearing,
        spread,
        bound,
        OvernightLocalProjection::KnownOnly,
    ) {
        Ok(v) => {
            let naked = (v.bounded_rate - v.plain.rate).abs();
            return finish(v.plain, v.bounded_rate, v.bounded_amount, naked, None);
        }
        Err(OvernightCouponError::UnresolvedLocalReset(_)) => (),
        Err(e) => return Err(e.into()),
    }
    let convention = coupon.convention();
    if convention.daily_spread && gearing.val() != 1. {
        return Err(RfrMidpointError::InvalidGearing);
    }
    let resets = coupon.resets();
    let index = coupon.index();
    if coupon.day_counter() != index.day_counter()
        || (convention.averaging == OvernightAveraging::Compounded
            && coupon.compounding_fraction()? != coupon.accrual_fraction())
        || resets
            .first()
            .is_none_or(|r| r.weight_start != coupon.accrual_start())
        || resets
            .last()
            .is_none_or(|r| r.weight_end != coupon.accrual_end())
        || resets.iter().any(|r| {
            r.weight_start != r.interest_start
                || r.weight_end != r.interest_end
                || r.weight_start != r.observation.value_date
                || r.weight_end != r.observation.maturity_date
        })
    {
        return Err(RfrMidpointError::UnsupportedWindow);
    }
    let compound = convention.averaging == OvernightAveraging::Compounded;
    let inside = if convention.daily_spread {
        spread
    } else {
        T::zero()
    };
    let mut raw_log = T::zero();
    let mut change = T::zero();
    // In compound mode store log(raw product) and log(clipped/raw), so the
    // correction remains accurate even when the two proxy products are close.
    let mut accumulate =
        |raw: T, delta: T, dt: f64, repetitions: f64| -> Result<(), RfrMidpointError> {
            if compound {
                let growth = raw * dt;
                if !growth.all_lanes_finite() || growth.val() <= -1. {
                    return Err(RfrMidpointError::InvalidValue);
                }
                let rel = delta * dt / (T::one() + growth);
                if !rel.all_lanes_finite() || rel.val() <= -1. {
                    return Err(RfrMidpointError::InvalidValue);
                }
                raw_log += growth.ln_1p() * repetitions;
                change += rel.ln_1p() * repetitions;
            } else {
                change += delta * (dt * repetitions);
            }
            Ok(())
        };
    let mut first = None;
    for r in resets {
        match index.historical_fixing(
            r.observation.fixing_date,
            market.as_of,
            market.policy,
            market.history,
        )? {
            Some(_) if first.is_some() => return Err(RfrMidpointError::UnsupportedWindow),
            Some(f) => {
                let raw = T::from_f64(f) + inside;
                let bounded = if call { raw.min_val(k) } else { raw.max_val(k) };
                accumulate(raw, bounded - raw, r.weight, 1.)?;
            }
            None => {
                first.get_or_insert(r.weight_start);
            }
        }
    }
    let start = first.ok_or(RfrMidpointError::UnsupportedWindow)?;
    let end = coupon.accrual_end();
    let tau = coupon.day_counter().year_fraction(start, end, None, None);
    if !tau.is_finite() || tau <= 0. {
        return Err(RfrMidpointError::UnsupportedWindow);
    }
    let t0 = vol_clock.year_fraction(vol_reference, start, None, None);
    let t1 = vol_clock.year_fraction(vol_reference, end, None, None);
    let mid = 0.5 * (t0 + t1);
    if !mid.is_finite() || mid < 0. || t1 < t0 {
        return Err(RfrMidpointError::InvalidValue);
    }
    let plain = coupon.value(market, notional, gearing, spread)?;
    let avg = forecast_log_growth(start, end, market.forward, market.curve_clock)? / tau;
    let idx_k = k - inside;
    if !avg.all_lanes_finite() || !idx_k.all_lanes_finite() {
        return Err(RfrMidpointError::InvalidValue);
    }
    let vol = if mid > 0. {
        annual_vol(mid, idx_k)?
    } else {
        T::zero()
    };
    let premium = model.unit_price(avg, idx_k, mid, vol, call)?;
    let days = f64::from(end - start);
    accumulate(
        avg + inside,
        if call { -premium } else { premium },
        tau / days,
        days,
    )?;
    let correction = if compound {
        raw_log.exp() * change.exp_m1()
    } else {
        change
    } / coupon.accrual_fraction();
    let covered = plain.rate + gearing * correction;
    let naked = gearing.abs() * if call { -correction } else { correction };
    finish(
        plain,
        covered,
        covered * coupon.accrual_fraction() * notional,
        naked,
        Some(mid),
    )
}
