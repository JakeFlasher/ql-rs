//! QuantLib/ORE midpoint approximation for a *one-sided* local overnight
//! bound, not a joint daily-reset model. All values are undiscounted.
use crate::{OptionletError, OptionletModel, rfr::overnight_amount};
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
    #[error(
        "live midpoint requires compatible index/coupon day counters and positive additive accrual weights"
    )]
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
/// Supports lookback (with or without observation shift), lockout, and
/// late-published fixings. A zero-vol midpoint still uses a representative
/// forward; use the coupon's deterministic-forward clipping API for exact
/// pathwise nonflat clipping.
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
    ql_ad::TapeScope::rollback_on_err(|| {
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
            let naked_amount = overnight_amount(naked_rate, coupon.accrual_fraction(), notional);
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
                let mut naked = (v.bounded_rate - v.plain.rate).abs();
                // An outside spread cancels in the standalone option. Reprice
                // just that difference if adding the spread erased its digits.
                if !coupon.convention().daily_spread && naked.val() < 1e-8 * spread.val().abs() {
                    let unspread = coupon.local_bounded_value(
                        market,
                        1.,
                        gearing,
                        T::zero(),
                        bound,
                        OvernightLocalProjection::KnownOnly,
                    )?;
                    naked = (unspread.bounded_rate - unspread.plain.rate).abs();
                }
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
        let compound = convention.averaging == OvernightAveraging::Compounded;
        if coupon.day_counter() != index.day_counter()
            || index.is_annual_effective()
            || resets.is_empty()
        {
            return Err(RfrMidpointError::UnsupportedWindow);
        }
        let sum_all_weights: f64 = resets.iter().map(|r| r.weight).sum();
        let tau_coupon = if compound {
            coupon.compounding_fraction()?
        } else if resets[0].interest_start != coupon.accrual_start()
            || resets.last().unwrap().interest_end != coupon.accrual_end()
        {
            sum_all_weights
        } else {
            coupon.accrual_fraction()
        };
        if !tau_coupon.is_finite()
            || tau_coupon <= 0.
            || !sum_all_weights.is_finite()
            || (sum_all_weights - tau_coupon).abs() > 1e-12 * tau_coupon.max(1.)
        {
            return Err(RfrMidpointError::UnsupportedWindow);
        }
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
        let mut unfixed = Vec::new();
        let mut tau_unfixed = 0.0;
        let mut n_unfixed_days = 0.0;
        for r in resets {
            match index.historical_fixing(
                r.observation.fixing_date,
                market.as_of,
                market.policy,
                market.history,
            )? {
                Some(f) => {
                    let raw = T::from_f64(f) + inside;
                    let bounded = if call { raw.min_val(k) } else { raw.max_val(k) };
                    accumulate(raw, bounded - raw, r.weight, 1.)?;
                }
                None => {
                    if !r.weight.is_finite() || r.weight <= 0. {
                        return Err(RfrMidpointError::UnsupportedWindow);
                    }
                    tau_unfixed += r.weight;
                    n_unfixed_days += f64::from(r.weight_end - r.weight_start).max(1.);
                    unfixed.push(r);
                }
            }
        }
        if unfixed.is_empty() || !tau_unfixed.is_finite() || tau_unfixed <= 0. {
            return Err(RfrMidpointError::UnsupportedWindow);
        }
        let mut obs_start = unfixed[0].observation.value_date;
        let mut obs_end = unfixed[0].observation.maturity_date;
        for r in &unfixed[1..] {
            obs_start = obs_start.min(r.observation.value_date);
            obs_end = obs_end.max(r.observation.maturity_date);
        }
        let t0 = vol_clock.year_fraction(vol_reference, obs_start, None, None);
        let t1 = vol_clock.year_fraction(vol_reference, obs_end, None, None);
        if !t0.is_finite() || !t1.is_finite() || t1 < t0 || t1 < 0. {
            return Err(RfrMidpointError::InvalidValue);
        }
        let mid = (0.5 * (t0 + t1)).max(0.);
        let plain = coupon.value(market, notional, gearing, spread)?;

        // Compute the weighted representative forward rate over the exact unresolved
        // observations, telescoping contiguous aligned windows identically to `OvernightCoupon`.
        let mut unfixed_log_growth = T::zero();
        let mut projected: Option<(Date, Date)> = None;
        let mut last_obs: Option<(Date, T)> = None;
        let flush =
            |range: &mut Option<(Date, Date)>, acc: &mut T| -> Result<(), RfrMidpointError> {
                if let Some((s, e)) = range.take() {
                    *acc += forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                }
                Ok(())
            };
        for r in &unfixed {
            let obs = r.observation;
            if !obs.year_fraction.is_finite() || obs.year_fraction <= 0. {
                return Err(RfrMidpointError::UnsupportedWindow);
            }
            let aligned = r.weight_start == obs.value_date
                && r.weight_end == obs.maturity_date
                && (r.weight - obs.year_fraction).abs() <= 1e-15 * obs.year_fraction.max(1.);
            if aligned {
                if projected.is_some_and(|(_, e)| e != obs.value_date) {
                    flush(&mut projected, &mut unfixed_log_growth)?;
                }
                let s = projected.map_or(obs.value_date, |(s, _)| s);
                projected = Some((s, obs.maturity_date));
                continue;
            }
            flush(&mut projected, &mut unfixed_log_growth)?;
            let g = if let Some((_, prev_g)) = last_obs.filter(|(d, _)| *d == obs.fixing_date) {
                prev_g
            } else {
                let val = forecast_log_growth(
                    obs.value_date,
                    obs.maturity_date,
                    market.forward,
                    market.curve_clock,
                )?;
                last_obs = Some((obs.fixing_date, val));
                val
            };
            unfixed_log_growth += g * (r.weight / obs.year_fraction);
        }
        flush(&mut projected, &mut unfixed_log_growth)?;
        let avg = unfixed_log_growth / tau_unfixed;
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
        accumulate(
            avg + inside,
            if call { -premium } else { premium },
            tau_unfixed / n_unfixed_days,
            n_unfixed_days,
        )?;
        let correction = if compound {
            raw_log.exp() * change.exp_m1()
        } else {
            change
        } / tau_coupon;
        let covered = plain.rate + gearing * correction;
        let naked = gearing.abs() * if call { -correction } else { correction };
        finish(
            plain,
            covered,
            overnight_amount(covered, coupon.accrual_fraction(), notional),
            naked,
            Some(mid),
        )
    })
}
