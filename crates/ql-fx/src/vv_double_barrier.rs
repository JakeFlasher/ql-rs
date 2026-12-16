//! Joint-survival-damped Vanna–Volga approximation for a continuously monitored,
//! two-wall FX option with no rebate and a vanilla payoff at expiry. Both collateral
//! DFs define terminal-equivalent constant carry; they do not identify a stochastic path law.
use crate::{
    FxBarrierBound, FxBarrierHedge, FxBarrierState, FxDoubleBarrier, FxDoubleBarrierError,
    FxOptionSide, FxVvAnchors, FxVvBarrierError, FxVvBarrierValue,
    vv_barrier::{vv_parity_target, vv_pillar_hedge},
};
use ql_ad::Real;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxVvDoubleBarrier<T: Real = f64> {
    pub strike: T,
    pub lower: T,
    pub upper: T,
    pub side: FxOptionSide,
    pub already_touched: bool,
    pub foreign_notional: f64,
    /// Adapted vanilla PV, in domestic currency per unit foreign.
    pub external_vanilla: Option<T>,
}
#[derive(Debug, Error)]
pub enum FxVvDoubleBarrierError {
    #[error("invalid double-wall terms or notional")]
    InvalidTerms,
    #[error("nonfinite double-wall cash or unresolved hedge bump inside the corridor")]
    Numerical,
    #[error(transparent)]
    Flat(#[from] FxDoubleBarrierError),
    #[error(transparent)]
    Hedge(#[from] FxVvBarrierError),
}
fn finite<T: Real>(x: T) -> Result<T, FxVvDoubleBarrierError> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(FxVvDoubleBarrierError::Numerical)
    }
}

/// Price both complementary contracts. Knock-out and knock-in are total domestic
/// PVs; smile, quoted target and hedge diagnostics are per unit of foreign notional.
/// A past hit or a payoff impossible inside the corridor requires no hedge.
pub fn price_fx_vv_double_barrier<T: Real>(
    a: &FxVvAnchors<T>,
    o: FxVvDoubleBarrier<T>,
) -> Result<FxVvBarrierValue<T>, FxVvDoubleBarrierError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![o.strike, o.lower, o.upper]
            .iter()
            .all(|x| x.all_lanes_finite() && x.val() > 0.)
            || o.lower.val() >= o.upper.val()
            || !o.foreign_notional.is_finite()
            || o.foreign_notional <= 0.
        {
            return Err(FxVvDoubleBarrierError::InvalidTerms);
        }
        let (s, vol) = (a.spot(), a.volatilities()[1]);
        let state = if s.val() <= o.lower.val() || s.val() >= o.upper.val() {
            FxBarrierState::AtOrBeyond
        } else if o.already_touched {
            FxBarrierState::PreviouslyHit
        } else {
            FxBarrierState::Live
        };
        let (smile, target) = vv_parity_target(a, o.strike, o.side, o.external_vanilla)?;
        let result = |out: T, survival, hedge| {
            Ok(FxVvBarrierValue {
                state,
                forward: a.forward(),
                smile_vanilla: smile,
                parity_target: target,
                survival_probability: survival,
                knock_out: finite(out * o.foreign_notional)?,
                knock_in: finite((target - out) * o.foreign_notional)?,
                hedge,
            })
        };
        if state != FxBarrierState::Live {
            return result(T::zero(), T::zero(), None);
        }
        let flat = |spot, volatility| {
            FxDoubleBarrier {
                side: o.side,
                spot,
                strike: o.strike,
                lower: o.lower,
                upper: o.upper,
                time: a.expiry(),
                domestic_df: a.domestic_df(),
                foreign_df: a.foreign_df(),
                volatility,
                previously_touched: false,
            }
            .price()
        };
        let value = flat(s, vol)?;
        let (base, survival) = (value.knock_out, value.survival_probability);
        if (o.side == FxOptionSide::Call && o.strike.val() >= o.upper.val())
            || (o.side == FxOptionSide::Put && o.strike.val() <= o.lower.val())
        {
            return result(T::zero(), survival, None);
        }
        // Quote convention: the vega is a +0.001 annual-vol bump; differentiate
        // that vega and the spot delta with a +0.0001 vol bump. Pillar strikes are frozen.
        let p = |spot, v| flat(spot, v).map(|x| x.knock_out);
        let (hv, hg) = (0.001, 0.0001);
        let up = p(s, vol + hv)?;
        let small = p(s, vol + hg)?;
        let vega = (up - base) / hv;
        let volga = ((p(s, vol + hg + hv)? - small) / hv - vega) / hg;
        let h = s * 0.0001;
        let ds = |v, p0| -> Result<T, FxVvDoubleBarrierError> {
            if (s - h).val() > o.lower.val()
                && (s + h).val() < o.upper.val()
                && (s - h).val() < s.val()
                && (s + h).val() > s.val()
            {
                Ok((p(s + h, v)? - p(s - h, v)?) / (h * 2.))
            } else {
                // Near a wall, switch to a second-order inward stencil. A crossing
                // bump would mix a knocked-out state into the live hedge derivative.
                let left = s - o.lower;
                let right = o.upper - s;
                let (sign, room) = if left.val() <= right.val() {
                    (1., right)
                } else {
                    (-1., left)
                };
                let step = (if h.val() < room.val() / 3. {
                    h
                } else {
                    room / 3.
                }) * sign;
                let s1 = s + step;
                let s2 = s + step * 2.;
                if s1.val() == s.val()
                    || s1.val() == s2.val()
                    || s2.val() <= o.lower.val()
                    || s2.val() >= o.upper.val()
                {
                    return Err(FxVvDoubleBarrierError::Numerical);
                }
                let p1 = p(s1, v)?;
                Ok(((p1 - p0) * 3. - (p(s2, v)? - p1)) / (step * 2.))
            }
        };
        let vanna = (ds(vol + hg, small)? - ds(vol, base)?) / hg;
        let greeks = [finite(vega)?, finite(vanna)?, finite(volga)?];
        let (weights, costs, adjust) = vv_pillar_hedge(a, greeks, false)?;
        let raw = finite(survival.mul_add(adjust + (target - smile), base))?;
        let (out, bound) = if raw.val() < 0. {
            (T::zero(), FxBarrierBound::Zero)
        } else if raw.val() > target.val() {
            (target, FxBarrierBound::Vanilla)
        } else {
            (raw, FxBarrierBound::None)
        };
        result(
            out,
            survival,
            Some(FxBarrierHedge {
                flat_out: base,
                barrier_greeks: greeks,
                weights,
                pillar_costs: costs,
                undamped_correction: adjust,
                unbounded_out: raw,
                bound,
            }),
        )
    })
}
