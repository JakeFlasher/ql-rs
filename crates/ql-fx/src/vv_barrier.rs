//! Survival-damped vanna-volga hedge for a single continuously monitored,
//! zero-rebate FX barrier, under terminal-DF-equivalent constant carry.
use crate::black_delta::log_ratio;
use crate::{FxDeltaError, FxOptionSide, FxVvAnchors, solve3_fx_checked};
use ql_ad::Real;
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxBarrierDirection {
    Up,
    Down,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxBarrierState {
    Live,
    AtOrBeyond,
    PreviouslyHit,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxBarrierBound {
    /// Even a surviving spot cannot deliver the terminal option payoff.
    Unreachable,
    None,
    Zero,
    Vanilla,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxVvBarrier<T: Real = f64> {
    pub strike: T,
    pub barrier: T,
    pub direction: FxBarrierDirection,
    pub side: FxOptionSide,
    /// A past touch is not undone if spot has since moved back inside.
    pub already_touched: bool,
    pub foreign_notional: f64,
    /// Optional adapted vanilla PV in domestic currency per unit foreign.
    pub external_vanilla: Option<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxBarrierHedge<T: Real = f64> {
    pub flat_out: T,
    /// Annual volatility vega, spot/annual-vol vanna and annual-vol volga of the flat out.
    pub barrier_greeks: [T; 3],
    /// Hedge units, in pillar order: put wing, ATM, call wing.
    pub weights: [T; 3],
    /// Wing premium differences against the ATM-vol instruments, in the same order.
    pub pillar_costs: [T; 3],
    pub undamped_correction: T,
    /// Unbounded per-unit knock-out including survival damping and any external-target adaptation.
    pub unbounded_out: T,
    pub bound: FxBarrierBound,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxVvBarrierValue<T: Real = f64> {
    pub state: FxBarrierState,
    pub forward: T,
    /// Domestic smile PV per unit foreign. Never replaced by the external target.
    pub smile_vanilla: T,
    pub parity_target: T,
    pub survival_probability: T,
    /// Domestic-currency amounts for the specified foreign notional.
    pub knock_in: T,
    pub knock_out: T,
    /// No flat barrier Greeks or hedge system are needed after a touch.
    pub hedge: Option<FxBarrierHedge<T>>,
}
#[derive(Debug, Error)]
pub enum FxVvBarrierError {
    #[error("invalid single FX barrier terms or vanilla target")]
    InvalidTerms,
    #[error("unrepresentable barrier probability, Greek or cash value")]
    Numerical,
    #[error("FX pillar sensitivities do not identify a stable three-instrument hedge")]
    SingularHedge,
    #[error(transparent)]
    Smile(#[from] FxDeltaError),
}
fn finite<T: Real>(x: T) -> Result<T, FxVvBarrierError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(FxVvBarrierError::Numerical)
}

// Phi(-x)/phi(x) for x>8 via Laplace's continued fraction. Forming a large
// image power times a vanishing CDF separately can give inf*0 even at ordinary FX spot.
fn log_mills<T: Real>(x: T) -> T {
    let mut den = x;
    for n in (1..=24).rev() {
        den = x + T::from_f64(n as f64) / den;
    }
    -den.ln()
}

// Cumulative probability below x<=h of a Gaussian with drift m, killed
// on crossing upper log barrier h. The second Gaussian is the reflected image.
fn killed<T: Real>(x: T, h: T, m: T, sd: T) -> Result<T, FxVvBarrierError> {
    let z = (x - m) / sd;
    let zh = h / sd;
    let zi = z - zh * 2.;
    let cdf = z.norm_cdf();
    let log_ratio = if zi.val() < -8. {
        let e = zh * ((x - h) / sd) * 2.;
        if z.val() < -8. {
            e + log_mills(-zi) - log_mills(-z)
        } else {
            e + log_mills(-zi) - z * z * 0.5 - 0.5 * std::f64::consts::TAU.ln() - cdf.ln()
        }
    } else {
        zh * (m / sd) * 2. + zi.norm_cdf().ln() - cdf.ln()
    };
    // Mathematically image <= original; tolerate rounding of their log ratio at coincidence only.
    if log_ratio.val() > 64. * f64::EPSILON || log_ratio.val().is_nan() {
        return Err(FxVvBarrierError::Numerical);
    }
    let v = finite(cdf * (-log_ratio.min_val(T::zero()).exp_m1()))?;
    if (0.0..=1.0).contains(&v.val()) {
        Ok(v)
    } else {
        Err(FxVvBarrierError::Numerical)
    }
}

#[derive(Clone, Copy)]
struct FlatOut<T: Real> {
    dd: T,
    df: T,
    t: f64,
    k: T,
    h: T,
    up: bool,
    call: bool,
}
impl<T: Real> FlatOut<T> {
    fn touched(self, s: T) -> bool {
        if self.up {
            s.val() >= self.h.val()
        } else {
            s.val() <= self.h.val()
        }
    }
    fn price_and_survival(self, s: T, vol: T) -> Result<(T, T), FxVvBarrierError> {
        if self.touched(s) {
            return Ok((T::zero(), T::zero()));
        }
        let eta = if self.up { 1. } else { -1. };
        let ph = if self.call { 1. } else { -1. };
        let sd = vol * self.t.sqrt();
        let var = sd * sd;
        let drift = log_ratio(self.df, self.dd);
        let h = log_ratio(self.h, s) * eta;
        let k = log_ratio(self.k, s) * eta;
        let m = (drift - var * 0.5) * eta;
        let survival = killed(h, h, m, sd)?;
        if self.call == self.up && k.val() >= h.val() {
            return Ok((T::zero(), survival));
        }
        let mass = |mu: T, at_h: T| -> Result<T, FxVvBarrierError> {
            if self.call == self.up {
                Ok(at_h - killed(k, h, mu, sd)?)
            } else if k.val() >= h.val() {
                Ok(at_h)
            } else {
                killed(k, h, mu, sd)
            }
        };
        let m1 = m + var * eta;
        let stock = s * self.df;
        let bond = self.k * self.dd;
        let p0 = mass(m, survival)?;
        let p1 = mass(m1, killed(h, h, m1, sd)?)?;
        let pv = finite((stock.mul_add(p1, -bond * p0)) * ph)?;
        if pv.val() < 0. {
            if pv.val() < -64. * f64::EPSILON * (stock.val() + bond.val()) {
                return Err(FxVvBarrierError::Numerical);
            }
            return Ok((T::zero(), survival));
        }
        Ok((pv, survival))
    }
}

/// Assemble the QuantLib-style flat-Greek VV hedge. The barrier's volatility
/// Greeks use annual-vol forward bumps of 1bp; vanna bumps the centered spot
/// delta (±1bp relative) by 1bp annual vol. A bumped spot that crosses knocks out.
/// Pillar strikes stay fixed *inside* the hedge calculation. Across market
/// repricings the caller may regenerate them from the chosen FX delta conventions.
pub fn price_fx_vv_barrier<T: Real>(
    a: &FxVvAnchors<T>,
    o: FxVvBarrier<T>,
) -> Result<FxVvBarrierValue<T>, FxVvBarrierError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !o.strike.all_lanes_finite()
            || o.strike.val() <= 0.
            || !o.barrier.all_lanes_finite()
            || o.barrier.val() <= 0.
            || !o.foreign_notional.is_finite()
            || o.foreign_notional <= 0.
        {
            return Err(FxVvBarrierError::InvalidTerms);
        }
        let (s, dd, df, t) = (a.spot(), a.domestic_df(), a.foreign_df(), a.expiry());
        let v = a.volatilities()[1];
        let up = o.direction == FxBarrierDirection::Up;
        let call = o.side == FxOptionSide::Call;
        let flat = FlatOut {
            dd,
            df,
            t,
            k: o.strike,
            h: o.barrier,
            up,
            call,
        };
        let (smile, target) = vv_parity_target(a, o.strike, o.side, o.external_vanilla)?;
        let state = if flat.touched(s) {
            FxBarrierState::AtOrBeyond
        } else if o.already_touched {
            FxBarrierState::PreviouslyHit
        } else {
            FxBarrierState::Live
        };
        let result = |out: T, survival, hedge| -> Result<_, FxVvBarrierError> {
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
        let (base, surv) = flat.price_and_survival(s, v)?;
        let bump = 1e-4;
        let ds = s * bump;
        let pr = |spot, sigma| flat.price_and_survival(spot, sigma).map(|(p, _)| p);
        let up1 = pr(s, v + bump)?;
        let gv = (up1 - base) / bump;
        let gg = ((pr(s, v + 2. * bump)? - up1) / bump - gv) / bump;
        let d0 = (pr(s + ds, v)? - pr(s - ds, v)?) / (ds * 2.);
        let d1 = (pr(s + ds, v + bump)? - pr(s - ds, v + bump)?) / (ds * 2.);
        let greeks = [gv, (d1 - d0) / bump, gg];
        let unreachable = (up && call && o.strike.val() >= o.barrier.val())
            || (!up && !call && o.strike.val() <= o.barrier.val());
        let (weights, costs, adjust) = vv_pillar_hedge(a, greeks, unreachable)?;
        let raw = finite(surv.mul_add(adjust + (target - smile), base))?;
        let (out, bound) = if unreachable {
            (T::zero(), FxBarrierBound::Unreachable)
        } else if raw.val() < 0. {
            (T::zero(), FxBarrierBound::Zero)
        } else if raw.val() > target.val() {
            (target, FxBarrierBound::Vanilla)
        } else {
            (raw, FxBarrierBound::None)
        };
        result(
            out,
            surv,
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

/// Frozen-strike VV positions, pillar premium costs and undamped hedge value.
pub(crate) fn vv_pillar_hedge<T: Real>(
    a: &FxVvAnchors<T>,
    greeks: [T; 3],
    unreachable: bool,
) -> Result<FxPillarHedge<T>, FxVvBarrierError> {
    let (s, dd, t) = (a.spot(), a.domestic_df(), a.expiry());
    let (f, vols, ks) = (a.forward(), a.volatilities(), a.strikes());
    let asset = finite(s * a.foreign_df())?;
    let v = vols[1];
    let sd = v * t.sqrt();

    let mut mat = [[T::zero(); 4]; 3];
    let mut costs = [T::zero(); 3];
    for i in 0..3 {
        let d1 = log_ratio(f, ks[i]) / sd + sd * 0.5;
        let d2 = d1 - sd;
        let vega = asset * d1.norm_pdf() * t.sqrt();
        mat[0][i] = vega;
        mat[1][i] = -(vega / s) * d2 / sd;
        mat[2][i] = vega * d1 * d2 / v;
        if i != 1 {
            let premium = |vol| black76_price(f, ks[i], vol, T::from_f64(t), dd, i == 2);
            costs[i] = finite(premium(vols[i]) - premium(v))?;
        }
    }
    for i in 0..3 {
        mat[i][3] = greeks[i];
    }
    let weights = if unreachable {
        // The zero position replicates an identically zero knock-out; no
        // inversion or artificial hedge is required in this structural case.
        [T::zero(); 3]
    } else {
        solve3_fx_checked(mat).ok_or(FxVvBarrierError::SingularHedge)?
    };
    let adjust = finite(weights[0].mul_add(costs[0], weights[2] * costs[2]))?;
    Ok((weights, costs, adjust))
}

pub(crate) type FxPillarHedge<T> = ([T; 3], [T; 3], T);

pub(crate) fn vv_parity_target<T: Real>(
    a: &FxVvAnchors<T>,
    k: T,
    side: FxOptionSide,
    external: Option<T>,
) -> Result<(T, T), FxVvBarrierError> {
    let smile = a.vanilla_price(k, side)?;
    let target = external.unwrap_or(smile);
    let asset = finite(a.spot() * a.foreign_df())?;
    let strike = finite(k * a.domestic_df())?;
    let (lower, upper) = if side == FxOptionSide::Call {
        ((asset - strike).val().max(0.), asset.val())
    } else {
        ((strike - asset).val().max(0.), strike.val())
    };
    if !target.all_lanes_finite()
        || target.val() < 0.
        || target.val() < lower - 64. * f64::EPSILON * upper
        || target.val() > upper
    {
        return Err(FxVvBarrierError::InvalidTerms);
    }
    Ok((smile, target))
}
