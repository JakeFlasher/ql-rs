//! Single-expiry 25-delta broker strangle, not an average-volatility butterfly.
//! The market-strangle strikes stay fixed during the smile fit. The smile's own
//! 25-delta put/call strikes move with the two calibrated absolute volatilities.
use super::{
    ClarkFxDeltaConventionSpec as Input, ClarkFxSmileCalibrationReport as Report, FxAtmConvention,
    FxDeltaCalculator, FxDeltaConvention, FxDeltaError, FxOptionSide, black_delta::log_ratio,
};
use ql_ad::{Dual, Real};
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ClarkSmileError {
    #[error("invalid Clark strangle market input")]
    InvalidInput,
    #[error("the put, ATM and call strikes do not form an ordered smile")]
    InvalidKnots,
    #[error("invalid interpolated annual volatility or premium")]
    InvalidSmile,
    #[error("the strangle premium does not identify a regular butterfly")]
    NotIdentified,
    #[error("no regular premium-repricing root found")]
    NoConvergence,
    #[error(transparent)]
    Delta(#[from] FxDeltaError),
}
struct Wings<T: Real> {
    put: T,
    call: T,
    vp: T,
    vc: T,
}
struct Market<T: Real> {
    spot: T,
    dd: T,
    df: T,
    t: T,
    f: T,
    conv: FxDeltaConvention,
    atm: T,
    katm: T,
    kp: T,
    kc: T,
    mp: T,
    mc: T,
}
impl<T: Real> Market<T> {
    fn new(s: &Input<T>) -> Result<Self, ClarkSmileError> {
        if ![
            s.spot,
            s.rr_25d,
            s.expiry,
            s.r_dom,
            s.r_for,
            s.atm_vol,
            s.market_strangle_25d,
            s.query_strike,
        ]
        .into_iter()
        .all(|x| x.all_lanes_finite())
            || s.spot.val() <= 0.
            || s.query_strike.val() <= 0.
            || s.expiry.val() <= 0.
            || s.atm_vol.val() <= 0.
        {
            return Err(ClarkSmileError::InvalidInput);
        }
        use FxDeltaConvention::*;
        let conv = match (s.is_premium_included_delta, s.is_forward_delta) {
            (false, false) => Spot,
            (false, true) => Forward,
            (true, false) => PremiumAdjustedSpot,
            (true, true) => PremiumAdjustedForward,
        };
        let (dd, df) = ((-s.r_dom * s.expiry).exp(), (-s.r_for * s.expiry).exp());
        let calc =
            |v, side| FxDeltaCalculator::new(side, conv, s.spot, dd, df, v * s.expiry.sqrt());
        let atm = calc(s.atm_vol, FxOptionSide::Call)?;
        let (f, katm) = (
            atm.forward(),
            atm.atm_strike(FxAtmConvention::DeltaNeutral)?,
        );
        let ms = s.atm_vol + s.market_strangle_25d;
        let kp = calc(ms, FxOptionSide::Put)?.strike_from_delta(T::from_f64(-0.25))?;
        let kc = calc(ms, FxOptionSide::Call)?.strike_from_delta(T::from_f64(0.25))?;
        if !(kp.val() < katm.val() && katm.val() < kc.val()) {
            return Err(ClarkSmileError::InvalidKnots);
        }
        let (mp, mc) = (
            black76_price(f, kp, ms, s.expiry, dd, false),
            black76_price(f, kc, ms, s.expiry, dd, true),
        );
        let cost = mp + mc;
        if !cost.all_lanes_finite() || cost.val() <= 0. {
            return Err(ClarkSmileError::NotIdentified);
        }
        Ok(Self {
            spot: s.spot,
            dd,
            df,
            t: s.expiry,
            f,
            conv,
            atm: s.atm_vol,
            katm,
            kp,
            kc,
            mp,
            mc,
        })
    }
    fn primal(&self) -> Market<Dual<1>> {
        let v = |x: T| Dual::from_value(x.val());
        Market {
            spot: v(self.spot),
            dd: v(self.dd),
            df: v(self.df),
            t: v(self.t),
            f: v(self.f),
            conv: self.conv,
            atm: v(self.atm),
            katm: v(self.katm),
            kp: v(self.kp),
            kc: v(self.kc),
            mp: v(self.mp),
            mc: v(self.mc),
        }
    }
    fn calc(&self, v: T, side: FxOptionSide) -> Result<FxDeltaCalculator<T>, FxDeltaError> {
        FxDeltaCalculator::new(
            side,
            self.conv,
            self.spot,
            self.dd,
            self.df,
            v * self.t.sqrt(),
        )
    }
    fn wings(&self, mean: T, rr: T) -> Result<Wings<T>, ClarkSmileError> {
        let (vp, vc) = (mean - rr * 0.5, mean + rr * 0.5);
        let put = self
            .calc(vp, FxOptionSide::Put)?
            .strike_from_delta(T::from_f64(-0.25))?;
        let call = self
            .calc(vc, FxOptionSide::Call)?
            .strike_from_delta(T::from_f64(0.25))?;
        if !(put.val() < self.katm.val() && self.katm.val() < call.val()) {
            return Err(ClarkSmileError::InvalidKnots);
        }
        Ok(Wings { put, call, vp, vc })
    }
    /// Legacy log-strike quadratic, evaluated without floors; its wings extrapolate.
    fn vol(&self, w: &Wings<T>, k: T) -> Result<T, ClarkSmileError> {
        let a = log_ratio(k, self.katm) / log_ratio(w.put, self.katm) * log_ratio(k, w.call)
            / log_ratio(w.put, w.call);
        let c = log_ratio(k, w.put) / log_ratio(w.call, w.put) * log_ratio(k, self.katm)
            / log_ratio(w.call, self.katm);
        let v = a.mul_add(w.vp - self.atm, c.mul_add(w.vc - self.atm, self.atm));
        if v.all_lanes_finite() && v.val() >= 0. {
            Ok(v)
        } else {
            Err(ClarkSmileError::InvalidSmile)
        }
    }
    fn residual(&self, mean: T, rr: T) -> Result<T, ClarkSmileError> {
        self.cost_error(&self.wings(mean, rr)?)
    }
    fn cost_error(&self, w: &Wings<T>) -> Result<T, ClarkSmileError> {
        let p = black76_price(
            self.f,
            self.kp,
            self.vol(w, self.kp)?,
            self.t,
            self.dd,
            false,
        );
        let c = black76_price(
            self.f,
            self.kc,
            self.vol(w, self.kc)?,
            self.t,
            self.dd,
            true,
        );
        let r = ((p - self.mp) + (c - self.mc)) / (self.mp + self.mc);
        if r.all_lanes_finite() && p.val() >= 0. && c.val() >= 0. {
            Ok(r)
        } else {
            Err(ClarkSmileError::InvalidSmile)
        }
    }
}
// The regular zero-skew branch has positive premium sensitivity. Trial invalid
// wings or non-decreasing residuals shorten the Newton step, never alter the quotes.
fn solve(m: &Market<Dual<1>>, rr: f64, mut mean: f64) -> Result<(f64, f64), ClarkSmileError> {
    let eval = |x: f64| m.residual(Dual::variable(x, 0), Dual::from_value(rr));
    let mut r = eval(mean)?;
    for _ in 0..40 {
        let slope = r.d[0];
        if !slope.is_finite() || slope * mean <= 16. * f64::EPSILON {
            return Err(ClarkSmileError::NotIdentified);
        }
        let step = r.val / slope;
        if r.val.abs() <= 1e-13 && step.abs() <= 1e-13 * mean.max(1.) {
            return Ok((mean, slope));
        }
        let mut move_by = step;
        let mut improved = None;
        for _ in 0..40 {
            let trial = mean - move_by;
            if trial == mean {
                break;
            }
            if let Ok(next) = eval(trial)
                && next.d[0] > 0.
                && next.val.abs() < r.val.abs()
            {
                improved = Some((trial, next));
                break;
            }
            move_by *= 0.5;
        }
        (mean, r) = improved.ok_or(ClarkSmileError::NoConvergence)?;
    }
    Err(ClarkSmileError::NoConvergence)
}

/// Fit the true two-option market premium. Extrapolated query vols must remain
/// finite and nonnegative; a quadratic smile is not an arbitrage-free surface.
pub fn try_calibrate_clark_fx_delta_smile<T: Real>(
    s: &Input<T>,
) -> Result<Report<T>, ClarkSmileError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let market = Market::new(s)?;
        let primal = market.primal();
        let ms = s.atm_vol + s.market_strangle_25d;
        let (mut mean, mut progress, mut step) = (ms.val(), 0.0_f64, 1.0_f64);
        let mut result = None;
        for _ in 0..64 {
            let target = (progress + step).min(1.);
            match solve(&primal, s.rr_25d.val() * target, mean) {
                Ok((r, deriv)) => {
                    if target == 1. {
                        result = Some((r, deriv));
                        break;
                    }
                    mean = r;
                    progress = target;
                    step *= 2.;
                }
                Err(e) => {
                    step *= 0.5;
                    if progress + step == progress {
                        return Err(e);
                    }
                }
            }
        }
        let (root, slope) = result.ok_or(ClarkSmileError::NoConvergence)?;
        let mut fitted = T::from_f64(root);
        // The fixed-slope Newton map has zero derivative in the iterate at the root.
        // Two jet corrections recover implicit delta and Hessian, including moving knots.
        for _ in 0..2 {
            fitted -= market.residual(fitted, s.rr_25d)? / slope;
        }
        let w = market.wings(fitted, s.rr_25d)?;
        if market.cost_error(&w)?.val().abs() > 5e-13 {
            return Err(ClarkSmileError::NoConvergence);
        }
        let qvol = market.vol(&w, s.query_strike)?;
        let price = black76_price(market.f, s.query_strike, qvol, s.expiry, market.dd, true);
        let delta = market
            .calc(qvol, FxOptionSide::Call)?
            .delta_from_strike(s.query_strike)?;
        let diff = ms - fitted;
        let bf = s.market_strangle_25d - diff;
        if ![price, bf, diff].into_iter().all(|x| x.all_lanes_finite()) || price.val() < 0. {
            return Err(ClarkSmileError::InvalidSmile);
        }
        Ok(Report {
            k_atm_dns: market.katm,
            k_25d_put_ms: market.kp,
            k_25d_call_ms: market.kc,
            k_25d_put_smile: w.put,
            k_25d_call_smile: w.call,
            calibrated_smile_bf_25d: bf,
            strangle_convexity_spread: diff,
            query_implied_vol: qvol,
            query_call_price: price,
            query_premium_adjusted_delta: delta,
        })
    })
}
pub(crate) fn invalid_report<T: Real>() -> Report<T> {
    let n = T::from_f64(f64::NAN);
    Report {
        k_atm_dns: n,
        k_25d_put_ms: n,
        k_25d_call_ms: n,
        k_25d_put_smile: n,
        k_25d_call_smile: n,
        calibrated_smile_bf_25d: n,
        strangle_convexity_spread: n,
        query_implied_vol: n,
        query_call_price: n,
        query_premium_adjusted_delta: n,
    }
}
