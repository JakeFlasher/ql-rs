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

pub(super) fn touched<T: Real>(s: T, h: T, up: bool) -> bool {
    if up {
        s.val() >= h.val()
    } else {
        s.val() <= h.val()
    }
}

#[derive(Clone, Copy)]
pub(super) struct FlatOut<T: Real> {
    pub(super) dd: T,
    pub(super) df: T,
    pub(super) t: T,
    pub(super) k: T,
    pub(super) h: T,
    pub(super) up: bool,
    pub(super) call: bool,
}
impl<T: Real> FlatOut<T> {
    pub(super) fn unreachable(self) -> bool {
        self.call == self.up && touched(self.k, self.h, self.up)
    }
    pub(super) fn price_and_survival(self, s: T, vol: T) -> Result<(T, T), FxVvBarrierError> {
        if touched(s, self.h, self.up) {
            return Ok((T::zero(), T::zero()));
        }
        let eta = if self.up { 1. } else { -1. };
        let ph = if self.call { 1. } else { -1. };
        let sd = vol * self.t.sqrt();
        if !sd.all_lanes_finite() || sd.val() <= 0. {
            return Err(FxVvBarrierError::Numerical);
        }
        let var = sd * sd;
        let drift = log_ratio(self.df, self.dd);
        let h = log_ratio(self.h, s) * eta;
        let m = (drift - var * 0.5) * eta;
        let survival = killed(h, h, m, sd)?;
        if self.unreachable() {
            return Ok((T::zero(), survival));
        }
        let m1 = m + var * eta;
        let stock = s * self.df;
        let bond = self.k * self.dd;
        if self.k.val() == 0. {
            let price = if self.call {
                stock * killed(h, h, m1, sd)? - bond * survival
            } else {
                T::zero()
            };
            return Ok((finite(price)?, survival));
        }
        let k = log_ratio(self.k, s) * eta;
        let mass = |mu: T, at_h: T| -> Result<T, FxVvBarrierError> {
            if self.call == self.up {
                Ok(at_h - killed(k, h, mu, sd)?)
            } else if k.val() >= h.val() {
                Ok(at_h)
            } else {
                killed(k, h, mu, sd)
            }
        };
        if self.call == self.up {
            // Near the wall the payout is cubic in the gap. Integrate the
            // payoff and bridge survival directly to avoid subtracting CDFs.
            let gap = log_ratio(self.h, self.k) * eta;
            let width = gap / sd;
            // A narrow panel and a bridge exponent at most two keep the rule smooth.
            if gap.val() <= 0.125 && width.val() <= 0.125 && h.val() * width.val() <= sd.val() {
                let (mu, scale) = if self.call { (m1, stock) } else { (m, bond) };
                let start = (k - mu) / sd;
                let rate = h / sd * width * 2.;
                let integrand = |x: T| {
                    let payoff = -(-gap * x).exp_m1();
                    let live = -(-rate * (T::one() - x)).exp_m1();
                    Ok([(start + width * x).norm_pdf() * payoff * live, T::zero()])
                };
                let integral = crate::fx_double_barrier::gauss(&integrand, T::zero(), T::one())
                    .map_err(|_| FxVvBarrierError::Numerical)?;
                return Ok((finite(scale * width * integral[0])?, survival));
            }
        }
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

    // Condition on log spot at the end of monitoring. Orient the log return
    // towards the barrier so surviving endpoints have normal coordinate z < wall.
    pub(super) fn window_price(
        self,
        s: T,
        vol: T,
        start: T,
        end: T,
    ) -> Result<T, FxVvBarrierError> {
        let eta = if self.up { 1. } else { -1. };
        let sd = vol * end.sqrt();
        let carry = log_ratio(self.df, self.dd);
        let half_var = sd * sd * 0.5;
        let h = log_ratio(self.h, s) * eta / sd;
        let wall = h - (carry * (end / self.t) - half_var) * eta / sd;
        let rem = self.t - end;
        let fraction = start / end;
        let duration = (end - start) / end;
        let bridge_sd = if start.val() > 0. && start.val() < end.val() {
            (fraction * duration).sqrt()
        } else {
            T::zero()
        };
        let survival = |z: T| {
            let gap = wall - z;
            if start.val() == end.val() {
                T::one()
            } else if start.val() == 0. {
                -(-h * gap * 2.).exp_m1()
            } else {
                // Integrate the reflection principle over the conditional
                // Gaussian at window start, in units of end-time deviation.
                let x = fraction * gap;
                killed(x, x, -h * duration, bridge_sd).unwrap_or_else(|_| T::from_f64(f64::NAN))
            }
        };

        // Split at the forward strike and resolve narrow layers as the
        // remaining maturity or monitoring duration approaches zero.
        if !wall.val().is_finite() {
            return Err(FxVvBarrierError::Numerical);
        }
        let shift = sd * eta;
        let lower = shift.val().min(0.) - 39.;
        if wall.val() <= lower {
            return Ok(T::zero());
        }
        let upper = wall.min_val(T::from_f64(shift.val().max(0.) + 39.));
        let mut cuts = vec![T::from_f64(lower), upper];
        let mut add = |z: T| {
            if z.val() > lower && z.val() < upper.val() {
                cuts.push(z);
            }
        };
        if self.k.val() > 0. {
            let strike = (log_ratio(self.k, s) - carry + half_var) * eta / sd;
            if rem.val() > 0. {
                let width = (rem.val() / end.val()).sqrt() * 8.;
                for shift in [-width, 0., width] {
                    add(T::from_f64(strike.val() + shift));
                }
            } else {
                // The payoff kink must move for second derivatives.
                add(strike);
            }
        }
        add(T::zero());
        add(T::from_f64(shift.val()));
        if bridge_sd.val() > 0. {
            add(T::from_f64(
                wall.val() - bridge_sd.val() / fraction.val() * 8.,
            ));
        }
        cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
        cuts.dedup_by(|a, b| a.val() == b.val());
        let stock = s * self.df;
        let bond = self.k * self.dd;
        let tol = stock.val().max(bond.val()) * 1e-14;
        let mut pv = T::zero();
        for pair in cuts.windows(2) {
            let width = pair[1] - pair[0];
            let integral = ql_math::gauss_kronrod_integrate_report_with_relative_tol(
                |x| {
                    let z = pair[0] + width * x;
                    // Shift the normal density towards the stock when the
                    // conditional forward grows. Both exponentials stay bounded.
                    let tilt = shift * z - half_var;
                    let value = if tilt.val() > 0. {
                        black76_price(
                            stock,
                            bond * (-tilt).exp(),
                            vol,
                            rem,
                            (z - shift).norm_pdf(),
                            self.call,
                        )
                    } else {
                        black76_price(stock * tilt.exp(), bond, vol, rem, z.norm_pdf(), self.call)
                    };
                    survival(z) * value * width
                },
                0.,
                1.,
                tol,
                1e-12,
                4095,
            )
            .map_err(|_| FxVvBarrierError::Numerical)?;
            pv += integral.value;
        }
        finite(pv)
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
            t: T::from_f64(t),
            k: o.strike,
            h: o.barrier,
            up,
            call,
        };
        let (smile, target) = vv_parity_target(a, o.strike, o.side, o.external_vanilla)?;
        let state = if touched(s, o.barrier, up) {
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
        let unreachable = flat.unreachable();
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
