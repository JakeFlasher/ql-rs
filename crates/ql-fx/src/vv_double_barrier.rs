//! Joint-survival-damped Vanna–Volga approximation for a continuously monitored,
//! two-wall FX option with no rebate and a vanilla payoff at expiry. Both collateral
//! DFs define terminal-equivalent constant carry; they do not identify a stochastic path law.
use crate::{
    FxBarrierBound, FxBarrierHedge, FxBarrierState, FxDoubleBarrier, FxDoubleBarrierError,
    FxOptionSide, FxVvAnchors, FxVvBarrierError, FxVvBarrierValue,
    vv_barrier::{BarrierJet, vv_parity_target, vv_pillar_hedge},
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
            return result(T::zero(), value.survival_probability, None);
        }
        // Exact 2D order-2 analytic jet in `(ds, dv)` over `<T: Real>` for flat
        // double-barrier `(vega, vanna, volga)`. Pillar strikes stay frozen.
        // For first-order AD (`TapeVar`, `Dual<N>`) and primal `f64`, evaluate the
        // quadrature kernel in `f64`/`Dual<7>` and lift the 5 scalar outputs via
        // `T::lift_jet2_fn` so reverse-mode tapes record only ~O(1) linear nodes
        // instead of unrolling the entire Gauss-Legendre refinement onto the tape.
        let inputs = [
            s,
            o.strike,
            o.lower,
            o.upper,
            a.domestic_df(),
            a.foreign_df(),
            vol,
        ];
        let (base, survival, greeks) = if !inputs.iter().any(|x| x.has_nonzero_derivative_lanes()) {
            let value_jet = FxDoubleBarrier {
                side: o.side,
                spot: BarrierJet::var_s(s.val()),
                strike: BarrierJet::constant(o.strike.val()),
                lower: BarrierJet::constant(o.lower.val()),
                upper: BarrierJet::constant(o.upper.val()),
                time: a.expiry(),
                domestic_df: BarrierJet::constant(a.domestic_df().val()),
                foreign_df: BarrierJet::constant(a.foreign_df().val()),
                volatility: BarrierJet::var_v(vol.val()),
                previously_touched: false,
            }
            .price()?;
            (
                finite(T::from_f64(value_jet.knock_out.v))?,
                finite(T::from_f64(value_jet.survival_probability.v))?,
                [
                    finite(T::from_f64(value_jet.knock_out.dv))?,
                    finite(T::from_f64(value_jet.knock_out.dsv))?,
                    finite(T::from_f64(value_jet.knock_out.dvv))?,
                ],
            )
        } else if !T::needs_second_order() {
            let seed = |idx: usize| -> Dual<7> {
                if inputs[idx].has_nonzero_derivative_lanes() {
                    Dual::variable(inputs[idx].val(), idx)
                } else {
                    Dual::from_value(inputs[idx].val())
                }
            };
            let value_jet = FxDoubleBarrier {
                side: o.side,
                spot: BarrierJet::var_s(seed(0)),
                strike: BarrierJet::constant(seed(1)),
                lower: BarrierJet::constant(seed(2)),
                upper: BarrierJet::constant(seed(3)),
                time: a.expiry(),
                domestic_df: BarrierJet::constant(seed(4)),
                foreign_df: BarrierJet::constant(seed(5)),
                volatility: BarrierJet::var_v(seed(6)),
                previously_touched: false,
            }
            .price()?;
            let lift = |d: Dual<7>| -> Result<T, FxVvDoubleBarrierError> {
                if !d.all_lanes_finite() {
                    return Err(FxVvDoubleBarrierError::Numerical);
                }
                finite(T::lift_jet2_fn(
                    &inputs,
                    d.val,
                    |j| ScaledJetCoeff::from_f64(d.d[j]),
                    |_, _| ScaledJetCoeff::from_f64(0.0),
                ))
            };
            (
                lift(value_jet.knock_out.v)?,
                lift(value_jet.survival_probability.v)?,
                [
                    lift(value_jet.knock_out.dv)?,
                    lift(value_jet.knock_out.dsv)?,
                    lift(value_jet.knock_out.dvv)?,
                ],
            )
        } else {
            let value_jet = FxDoubleBarrier {
                side: o.side,
                spot: BarrierJet::var_s(s),
                strike: BarrierJet::constant(o.strike),
                lower: BarrierJet::constant(o.lower),
                upper: BarrierJet::constant(o.upper),
                time: a.expiry(),
                domestic_df: BarrierJet::constant(a.domestic_df()),
                foreign_df: BarrierJet::constant(a.foreign_df()),
                volatility: BarrierJet::var_v(vol),
                previously_touched: false,
            }
            .price()?;
            (
                finite(value_jet.knock_out.v)?,
                finite(value_jet.survival_probability.v)?,
                [
                    finite(value_jet.knock_out.dv)?,
                    finite(value_jet.knock_out.dsv)?,
                    finite(value_jet.knock_out.dvv)?,
                ],
            )
        };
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
