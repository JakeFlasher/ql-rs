//! Joint-survival-damped Vanna–Volga approximation for a continuously monitored,
//! two-wall FX option with no rebate and a vanilla payoff at expiry. Both collateral
//! DFs define terminal-equivalent constant carry; they do not identify a stochastic path law.
use crate::{
    FxBarrierHedge, FxBarrierState, FxDoubleBarrier, FxDoubleBarrierError, FxOptionSide,
    FxVvAnchors, FxVvBarrierError, FxVvBarrierValue,
    vv_barrier::{BarrierJet, damped_pair, vv_parity_target, vv_pillar_hedge},
};
use ql_ad::{Dual, Real, ScaledJetCoeff};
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

// Keep both small complementary claims from the flat barrier integration.
fn flat_jet<T: Real>(
    [spot, k, lo, hi, dd, df, vol]: [T; 7],
    time: f64,
    side: FxOptionSide,
) -> Result<[T; 7], FxVvDoubleBarrierError> {
    // A power-of-two currency unit keeps the differentiated Black and
    // bridge formulas in range. Vanna is invariant to this unit change.
    let unit = ql_ad::scalbn_bits(1., ql_ad::frexp_bits(spot.val()).1 - 1);
    let unit = if [spot, k, lo, hi, dd, df, vol]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
        && [spot, k, lo, hi]
            .iter()
            .all(|x| (x.val() / unit).is_normal())
    {
        unit
    } else {
        1.
    };
    let v = FxDoubleBarrier {
        side,
        spot: BarrierJet::var_s(spot / unit),
        strike: BarrierJet::constant(k / unit),
        lower: BarrierJet::constant(lo / unit),
        upper: BarrierJet::constant(hi / unit),
        time,
        domestic_df: BarrierJet::constant(dd),
        foreign_df: BarrierJet::constant(df),
        volatility: BarrierJet::var_v(vol),
        previously_touched: false,
    }
    .price()?;
    Ok([
        v.knock_out.v * unit,
        v.knock_in.v * unit,
        v.survival_probability.v,
        v.touch_cash.v,
        v.knock_out.dv * unit,
        v.knock_out.dsv,
        v.knock_out.dvv * unit,
    ])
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
        let result = |out: T, hit: T, survival, hedge| {
            Ok(FxVvBarrierValue {
                state,
                forward: a.forward(),
                smile_vanilla: smile,
                parity_target: target,
                survival_probability: survival,
                knock_out: finite(out * o.foreign_notional)?,
                knock_in: finite(hit * o.foreign_notional)?,
                hedge,
            })
        };
        if state != FxBarrierState::Live {
            return result(T::zero(), target, T::zero(), None);
        }
        if (o.side == FxOptionSide::Call && o.strike.val() >= o.upper.val())
            || (o.side == FxOptionSide::Put && o.strike.val() <= o.lower.val())
        {
            let value = FxDoubleBarrier {
                side: o.side,
                spot: s,
                strike: o.strike,
                lower: o.lower,
                upper: o.upper,
                time: a.expiry(),
                domestic_df: a.domestic_df(),
                foreign_df: a.foreign_df(),
                volatility: vol,
                previously_touched: false,
            }
            .price()?;
            return result(T::zero(), target, value.survival_probability, None);
        }
        let inputs = [
            s,
            o.strike,
            o.lower,
            o.upper,
            a.domestic_df(),
            a.foreign_df(),
            vol,
        ];
        // Lift first-order risks without recording the quadrature on the caller's tape.
        let values = if !inputs.iter().any(|x| x.has_nonzero_derivative_lanes()) {
            flat_jet(inputs.map(Real::val), a.expiry(), o.side)?.map(T::from_f64)
        } else if !T::needs_second_order() {
            let seeds: [Dual<7>; 7] = std::array::from_fn(|i| {
                if inputs[i].has_nonzero_derivative_lanes() {
                    Dual::variable(inputs[i].val(), i)
                } else {
                    Dual::from_value(inputs[i].val())
                }
            });
            flat_jet(seeds, a.expiry(), o.side)?.map(|d| {
                T::lift_jet2_fn(
                    &inputs,
                    d.val,
                    |i| ScaledJetCoeff::from_f64(d.d[i]),
                    |_, _| ScaledJetCoeff::ZERO,
                )
            })
        } else {
            flat_jet(inputs, a.expiry(), o.side)?
        };
        if !values.iter().all(Real::all_lanes_finite) {
            return Err(FxVvDoubleBarrierError::Numerical);
        }
        let [base, flat_in, survival, touch_cash, vega, vanna, volga] = values;
        let greeks = [vega, vanna, volga];
        let (weights, costs, adjust) = vv_pillar_hedge(a, greeks, false)?;
        let (out, hit, raw, bound) =
            damped_pair(base, survival, smile, target, adjust, false, || {
                let flat = ql_vol::black76_price(
                    a.forward(),
                    o.strike,
                    vol,
                    T::from_f64(a.expiry()),
                    a.domestic_df(),
                    o.side == FxOptionSide::Call,
                );
                (flat, flat_in, touch_cash / a.domestic_df())
            })
            .ok_or(FxVvDoubleBarrierError::Numerical)?;
        result(
            out,
            hit,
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
