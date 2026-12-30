//! Domestic unit cash conditional on which of two continuously monitored FX
//! barriers is hit first. Constant effective rates and volatility up to expiry.
use crate::black_delta::log_ratio;
use crate::fx_double_barrier::{FxDoubleBarrierError as E, cash_probabilities, gauss, refine};
use ql_ad::Real;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxExitSide {
    Lower,
    Upper,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxFirstExit<T: Real = f64> {
    pub spot: T,
    pub lower: T,
    pub upper: T,
    pub time: f64,
    pub domestic_df: T,
    pub foreign_df: T,
    pub volatility: T,
    /// First hit strictly before valuation: an immediately-paid claim has settled.
    pub previous_hit: Option<FxExitSide>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxExitCash<T: Real = f64> {
    /// Unconditional probability that this side was/is first, by expiry.
    pub probability: T,
    /// PV if one domestic unit is due at expiry.
    pub at_expiry: T,
    /// Remaining PV if paid immediately at first hit (zero for a historical payment).
    pub at_hit: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxFirstExitValue<T: Real = f64> {
    pub lower: FxExitCash<T>,
    pub upper: FxExitCash<T>,
    pub survival_probability: T,
}
fn finite<T: Real>(x: T) -> Result<T, E> {
    x.all_lanes_finite().then_some(x).ok_or(E::Numerical)
}
impl<T: Real> FxFirstExit<T> {
    pub fn price(&self) -> Result<FxFirstExitValue<T>, E> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (s, l, h, dd, df) = (
                self.spot,
                self.lower,
                self.upper,
                self.domestic_df,
                self.foreign_df,
            );
            if ![s, l, h, dd, df]
                .iter()
                .all(|x| x.val() > 0. && x.all_lanes_finite())
                || l.val() >= h.val()
                || !self.time.is_finite()
                || self.time < 0.
                || !self.volatility.all_lanes_finite()
                || self.volatility.val() < 0.
                || self.time == 0. && (dd.val() != 1. || df.val() != 1.)
            {
                return Err(E::InvalidTerms);
            }
            let known = |side: Option<FxExitSide>, at_hit: T| {
                let lane = |wall| {
                    if side == Some(wall) {
                        FxExitCash {
                            probability: T::one(),
                            at_hit,
                            at_expiry: dd,
                        }
                    } else {
                        FxExitCash {
                            probability: T::zero(),
                            at_hit: T::zero(),
                            at_expiry: T::zero(),
                        }
                    }
                };
                FxFirstExitValue {
                    lower: lane(FxExitSide::Lower),
                    upper: lane(FxExitSide::Upper),
                    survival_probability: if side.is_none() { T::one() } else { T::zero() },
                }
            };
            if let Some(wall) = self.previous_hit {
                return Ok(known(Some(wall), T::zero()));
            }
            for (wall, crossed, level) in [
                (FxExitSide::Lower, s.val() <= l.val(), l),
                (FxExitSide::Upper, s.val() >= h.val(), h),
            ] {
                if crossed {
                    if s.val() == level.val() && !s.same_value_and_risk(&level) {
                        return Err(E::Numerical);
                    }
                    return Ok(known(Some(wall), T::one()));
                }
            }
            if self.time == 0. {
                return Ok(known(None, T::zero()));
            }
            let carry = finite(log_ratio(df, dd))?;
            let a = finite(log_ratio(s, l))?;
            let b = finite(log_ratio(h, s))?;
            if self.volatility.val() == 0. {
                if self.volatility.has_nonzero_derivative_lanes() {
                    return Err(E::Numerical);
                }
                let f = crate::fx_forward_rate(s.val(), dd.val(), df.val());
                let (wall, level, dist, v) = if f <= l.val() {
                    (FxExitSide::Lower, l, a, -carry)
                } else if f >= h.val() {
                    (FxExitSide::Upper, h, b, carry)
                } else {
                    return Ok(known(None, T::zero()));
                };
                // Match the deterministic double-barrier convention even when
                // the two independently rounded log distances differ by an ulp.
                if f == level.val() {
                    if (crate::fx_forward_rate(s, dd, df) - level).has_nonzero_derivative_lanes() {
                        return Err(E::Numerical);
                    }
                    return Ok(known(Some(wall), dd));
                }
                return Ok(known(Some(wall), finite((dd.ln() * (dist / v)).exp())?));
            }
            let sd = finite(self.volatility * self.time.sqrt())?;
            if sd.val() <= 0. {
                return Err(E::Numerical);
            }
            let drift = finite(carry - sd * sd * 0.5)?;
            let mu = finite(drift / sd)?;
            let end = [finite((a + drift) / sd)?, finite((b - drift) / sd)?];
            let (a, b) = (finite(a / sd)?, finite(b / sd)?);
            let [survival, total] = cash_probabilities(s, l, h, sd, carry)?;
            let mut sides = [
                flux(a, Some(b), mu, dd.ln(), end[0])?,
                flux(b, Some(a), -mu, dd.ln(), end[1])?,
            ];
            let sum = sides[0][0] + sides[1][0];
            if !sum.all_lanes_finite()
                || (sum.val() - total.val()).abs() > 2e-8 * total.val() + f64::from_bits(128)
            {
                return Err(E::Numerical);
            }
            // Keep the tiny side and survival directly. The independent terminal
            // bridge supplies total hit; use its complement for the larger side.
            let large = usize::from(sides[1][0].val() > sides[0][0].val());
            let new_prob = finite(total - sides[1 - large][0])?;
            if dd.val() > 0.5 && dd.val() < 1.5 {
                sides[large][1] = new_prob + (sides[large][1] - sides[large][0]);
            }
            sides[large][0] = new_prob;
            let side = |[p, v]: [T; 2]| -> Result<_, E> {
                let v = finite(v)?;
                let end = finite(p * dd)?;
                if p.val() < 0.
                    || v.val() < 0.
                    || v.val() < (1. - 2e-8) * p.val().min(end.val()) - f64::from_bits(128)
                    || v.val() > (1. + 2e-8) * p.val().max(end.val()) + f64::from_bits(128)
                {
                    return Err(E::Numerical);
                }
                Ok(FxExitCash {
                    probability: p,
                    at_expiry: end,
                    at_hit: v,
                })
            };
            Ok(FxFirstExitValue {
                lower: side(sides[0])?,
                upper: side(sides[1])?,
                survival_probability: survival,
            })
        })
    }
}

// Normalize the full remaining maturity to one and the volatility to one.
// a and the optional opposite wall are distances in total standard deviations.
// mu is drift away from this wall. Integrate flux on z=log(sqrt(time)).
pub(super) fn flux<T: Real>(a: T, b: Option<T>, mu: T, ld: T, end: T) -> Result<[T; 2], E> {
    if a.val() <= 0. || b.is_some_and(|b| b.val() <= 0.) {
        return Err(E::Numerical);
    }
    let width = b.map(|b| finite(a + b)).transpose()?;
    let image = |u| b.map_or(Ok(T::one()), |b| image_ratio(a, b, u));
    let threshold = (2. * (760. + ld.val().max(0.))).sqrt();
    let la = a.val().ln();
    let m = mu.val().abs();
    let lm = m.ln();
    let root_am = (0.5 * (la + lm)).exp();
    if root_am > 80. {
        // For q=a/u-|mu|u inside ±threshold we have a/u>50: only the
        // short-time representation is needed. Its Gaussian Jacobian removes
        // the narrowing ballistic peak entirely, without replacing σ by zero.
        if mu.val() > 0. || end.val() >= threshold {
            return Ok([T::zero(); 2]);
        }
        let scale = finite(a.sqrt() * (-mu).sqrt() * 2.)?;
        let mut cuts = vec![end.max_val(T::from_f64(-threshold))];
        for k in [
            -32., -24., -16., -8., -4., 0., 4., 8., 16., 24., 32., threshold,
        ] {
            if k > cuts.last().unwrap().val() {
                cuts.push(T::from_f64(k))
            }
        }
        return panels(&cuts, |q| {
            let rr = finite(ql_math::scaled_math::hypot(scale, q))?;
            let u = finite((a / (rr + q)) * 2.)?;
            let g = image(u)?;
            let weight = ((T::one() + q / rr) * g).ln() - 0.5 * (2. * PI).ln() - q * q * 0.5;
            Ok([
                finite(weight.exp())?,
                finite((weight + ld * (u * u)).exp())?,
            ])
        });
    }
    // Earlier first passage is bounded by single-wall reflection with the
    // most favourable drift. Both PV and probability there underflow.
    let cutoff = la - (0.5 * threshold + (0.5 * threshold).hypot(root_am)).ln();
    if cutoff >= 0. {
        return Ok([T::zero(); 2]);
    }
    if !cutoff.is_finite() || cutoff.exp() == 0. {
        return Err(E::Numerical);
    }
    let mut cuts = vec![cutoff, 0.];
    let mut add = |x: f64| {
        if x > cutoff && x < 0. {
            cuts.push(x)
        }
    };
    if let Some(w) = width {
        add(w.val().ln() - 0.5 * 8f64.ln());
    }
    // Resolve a narrow ballistic first-passage peak in addition to diffusive
    // time scales; chopping log-time uniformly alone can miss all its mass.
    if m > 0. {
        let center = 0.5 * (la - lm);
        for k in [
            -threshold, -24., -12., -6., -3., -1., 0., 1., 3., 6., 12., 24., threshold,
        ] {
            add(center + (k / (2. * root_am)).asinh());
        }
    }
    let chunks = (-cutoff).ceil() as usize;
    for i in 1..chunks {
        add(cutoff + f64::from(i as u32));
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let f = |z: T| -> Result<[T; 2], E> {
        let u = z.exp();
        let uow = width.map_or(T::zero(), |w| u / w);
        if uow.val() > 25. {
            return Ok([T::zero(); 2]);
        } // spectral exp(-π²u²/2w²) dominates even the largest finite DF
        let au = a / u;
        let tilt = au + mu * u;
        let log_base = if uow.val() * uow.val() <= 0.125 {
            let g = image(u)?;
            finite((au * (2. / (2. * PI).sqrt())).ln() + g.ln() - tilt * tilt * 0.5)?
        } else {
            let (b, w) = b.zip(width).ok_or(E::Numerical)?;
            let lambda = uow * uow * (0.5 * PI * PI);
            let angle = a.min_val(b) / w * PI;
            let (sn, cs) = (
                angle.sin(),
                if a.val() <= b.val() {
                    angle.cos()
                } else {
                    -angle.cos()
                },
            );
            let (mut prev, mut curr, mut series) = (T::zero(), T::one(), T::one());
            // |n sin(n*x)/sin(x)| <= n². At u²/w²>=1/8 the omitted
            // tail beyond n=12 is < 1e-42 relative to the first mode.
            for n in 2..=12 {
                (prev, curr) = (curr, curr * cs * 2. - prev);
                series += curr * f64::from(n) * (-lambda * f64::from(n * n - 1)).exp();
            }
            finite(
                (uow * uow * (2. * PI)).ln() + sn.ln() + series.ln() - lambda
                    + (au * au - tilt * tilt) * 0.5,
            )?
        };
        Ok([
            finite(log_base.exp())?,
            finite((log_base + ld * (u * u)).exp())?,
        ])
    };
    panels(&cuts.into_iter().map(T::from_f64).collect::<Vec<_>>(), f)
}
fn panels<T: Real, F: Fn(T) -> Result<[T; 2], E>>(cuts: &[T], f: F) -> Result<[T; 2], E> {
    let mut v = [T::zero(); 2];
    for c in cuts.windows(2) {
        let (a, b) = (c[0], c[1]);
        let q = refine(&f, a, b, gauss(&f, a, b)?, 0)?;
        v[0] += q[0];
        v[1] += q[1];
    }
    Ok([finite(v[0])?, finite(v[1])?])
}
// Short-time flux relative to the first image. Pair signed images around
// the *nearer* wall; expm1 retains a tiny opposite-wall first-hit probability.
fn image_ratio<T: Real>(a: T, b: T, u: T) -> Result<T, E> {
    let w = (a + b) / u;
    let x = a / u;
    let mut v = T::zero();
    if a.val() <= b.val() {
        v = T::one();
        if w.val() < 40. {
            for k in 1..=4 {
                let kw = w * f64::from(k);
                let h = kw * 4. * x;
                let exp = (-h).exp();
                let ratio = if h.val() < 1e-7 {
                    T::one() - h * (T::from_f64(0.5) - h / 6.)
                } else {
                    -(-h).exp_m1() / h
                };
                v += (-kw * (kw - x) * 2.).exp() * (exp * 2. - (kw * 2. - x) * (kw * 4.) * ratio);
            }
        }
    } else {
        let y = b / u;
        for k in 0..=4 {
            if k > 0 && w.val() >= 40. {
                break;
            }
            let kw = w * f64::from(k);
            let d = x + kw * 2.;
            let h = y * (d + y) * 2.;
            let (e, one_m) = if h.val() > 750. {
                (T::zero(), T::one())
            } else {
                ((-h).exp(), -(-h).exp_m1())
            };
            v += (-kw * (kw + x) * 2.).exp() * ((d / x) * one_m - (b / a) * 2. * e);
        }
    }
    if v.val() > 0. {
        finite(v)
    } else {
        Err(E::Numerical)
    }
}
