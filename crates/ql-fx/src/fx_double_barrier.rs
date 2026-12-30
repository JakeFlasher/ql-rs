//! Two continuous, inclusive FX barriers under constant effective rates and volatility.
//! All amounts settle at expiry, per unit of foreign notional (cash binaries pay one domestic unit).
use crate::FxOptionSide;
use ql_ad::Real;
use ql_math::scaled_math::log_ratio;
use ql_vol::{black76_price, black76_undiscounted};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxDoubleBarrier<T: Real = f64> {
    pub side: FxOptionSide,
    pub spot: T,
    pub strike: T,
    pub lower: T,
    pub upper: T,
    pub time: f64,
    pub domestic_df: T,
    pub foreign_df: T,
    pub volatility: T,
    pub previously_touched: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxDoubleBarrierValue<T: Real = f64> {
    pub vanilla: T,
    pub knock_out: T,
    pub knock_in: T,
    pub survival_probability: T,
    pub no_touch_cash: T,
    pub touch_cash: T,
}
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum FxDoubleBarrierError {
    #[error("invalid FX double barrier, discount factors, time or volatility")]
    InvalidTerms,
    #[error("numerically unresolved double-barrier price or sensitivity")]
    Numerical,
}
impl<T: Real> FxDoubleBarrier<T> {
    /// Endpoint discount factors imply constant log drift. On a
    /// deterministic path either endpoint touching a wall triggers it.
    /// Relative tail tests control the bridge expansions. The terminal integral
    /// uses successively refined Gaussian panels split at the payoff and walls.
    /// No rebates at hit or continuously varying barriers are included.
    pub fn price(&self) -> Result<FxDoubleBarrierValue<T>, FxDoubleBarrierError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            use FxDoubleBarrierError::{InvalidTerms, Numerical};
            if ![
                self.spot,
                self.strike,
                self.lower,
                self.upper,
                self.domestic_df,
                self.foreign_df,
            ]
            .iter()
            .all(|x| x.val() > 0. && x.all_lanes_finite())
                || self.lower.val() >= self.upper.val()
                || !self.volatility.all_lanes_finite()
                || self.volatility.val() < 0.
                || !self.time.is_finite()
                || self.time < 0.
                || self.time == 0. && (self.domestic_df.val() != 1. || self.foreign_df.val() != 1.)
            {
                return Err(InvalidTerms);
            }
            let dd = self.domestic_df;
            let df = self.foreign_df;
            let call = self.side == FxOptionSide::Call;
            let (f, forward) = terminal_forward(self.spot, dd, df);
            let t = T::from_f64(self.time);
            let sd = self.volatility * self.time.sqrt();
            let vanilla = if let Some(f) = forward {
                if !f.all_lanes_finite() {
                    return Err(Numerical);
                }
                black76_price(f, self.strike, self.volatility, t, dd, call)
            } else {
                // The prepaid amounts may both be finite when the outright overflows.
                let a = self.spot.val() * df.val();
                let b = self.strike.val() * dd.val();
                if a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite() {
                    black76_undiscounted(self.spot * df, self.strike * dd, self.volatility, t, call)
                } else {
                    // Bound the OTM premium by the corresponding tilted normal
                    // tail times the finite asset or strike amount.
                    let log_k = log_ratio(self.strike.val(), self.spot.val())
                        - log_ratio(df.val(), dd.val());
                    let m = if call { log_k } else { -log_k };
                    if m > (80.0 + sd.val() * 0.5) * sd.val()
                        && (if call { a } else { b }).is_finite()
                    {
                        T::zero()
                    } else {
                        return Err(Numerical);
                    }
                }
            };
            if !vanilla.all_lanes_finite() || vanilla.val() < 0. {
                return Err(Numerical);
            }
            let outside = |s: f64| s <= self.lower.val() || s >= self.upper.val();
            let deterministic = self.time == 0.0 || self.volatility.val() == 0.0;
            let touched = self.previously_touched || outside(self.spot.val());
            let known = |hit: bool| {
                let (knock_out, knock_in, survival_probability, no_touch_cash, touch_cash) = if hit
                {
                    (T::zero(), vanilla, T::zero(), T::zero(), dd)
                } else {
                    (vanilla, T::zero(), T::one(), dd, T::zero())
                };
                Ok(FxDoubleBarrierValue {
                    vanilla,
                    knock_out,
                    knock_in,
                    survival_probability,
                    no_touch_cash,
                    touch_cash,
                })
            };
            if touched || deterministic {
                if !touched && self.time > 0.0 && self.volatility.has_nonzero_derivative_lanes() {
                    return Err(Numerical);
                }
                return known(touched || outside(f));
            }
            if !sd.all_lanes_finite() || sd.val() <= 0.0 {
                return Err(Numerical);
            }
            let l = log_ratio(self.lower, self.spot);
            let h = log_ratio(self.upper, self.spot);
            let log_forward = |level: T| {
                if let Some(f) = forward {
                    log_ratio(level, f)
                } else {
                    log_ratio(level, self.spot) - log_ratio(df, dd)
                }
            };
            let (lf, hf) = (log_forward(self.lower), log_forward(self.upper));
            // Both the domestic and asset-measure image tails are beyond
            // binary64 even after any finite payment multiplier.
            let width = (h.val() - l.val()) / sd.val();
            if width < 0.03 {
                return known(true);
            }
            if (-l.val()).min(h.val()) > 80.0 * sd.val()
                && (-lf.val()).min(hf.val()) > (80.0 + sd.val() * 0.5) * sd.val()
            {
                return known(false);
            }
            let bridge = Bridge::new(-l / sd, h / sd)?;
            let (cash_weight, cash_post) = payment_weight(dd);
            let [survive, touch] = cash_on_bridge(&bridge, lf, hf, sd, cash_weight)?;
            let survival_probability = survive / cash_weight;
            let no_touch_cash = survive * cash_post;
            let touch_cash = touch * cash_post;
            let (knock_out, knock_in) = if (call && self.strike.val() >= self.upper.val())
                || (!call && self.strike.val() <= self.lower.val())
            {
                (T::zero(), vanilla)
            } else {
                // Normalize a call by the asset and integrate under its measure;
                // normalize a put by strike under the domestic measure. Conditional
                // bridge survival given both endpoints is unchanged by this tilt.
                let offset_z = if call { -sd * 0.5 } else { sd * 0.5 };
                let z = |level: T| log_forward(level) / sd + offset_z;
                let scale = if call {
                    self.spot * df
                } else {
                    self.strike * dd
                };
                let (weight, post) = payment_weight(scale);
                let low = if call {
                    self.strike.max_val(self.lower)
                } else {
                    self.lower
                };
                let high = if call {
                    self.upper
                } else {
                    self.strike.min_val(self.upper)
                };
                let span = log_ratio(high, low) / sd;
                if span.val() < 0.125 {
                    // Extremely narrow surviving payoff next to a wall: subtracting
                    // two almost identical standardized strike/wall coordinates
                    // can lose the entire integration interval. Integrate relative
                    // to its actual local endpoints instead.
                    let z0 = z(low);
                    let left = log_ratio(low, self.lower) / sd;
                    let right = log_ratio(self.upper, high) / sd;
                    let offset = if call {
                        log_ratio(low, self.strike)
                    } else {
                        log_ratio(self.strike, high)
                    };
                    let f = |u: T| -> Result<[T; 2], FxDoubleBarrierError> {
                        let back = T::one() - u;
                        let p = bridge.density(
                            z0 + span * u,
                            left + span * u,
                            right + span * back,
                            weight,
                        )?[0];
                        let distance = offset + sd * span * if call { u } else { back };
                        Ok([p * (-(-distance).exp_m1()) * span, T::zero()])
                    };
                    let whole = gauss(&f, T::zero(), T::one())?;
                    let ko = post * refine(&f, T::zero(), T::one(), whole, 0)?[0];
                    (ko, vanilla - ko)
                } else {
                    let value = integrate(
                        &bridge,
                        lf / sd + offset_z,
                        hf / sd + offset_z,
                        sd,
                        Some((z(self.strike), call)),
                        weight,
                    )?;
                    split([value[0] * post, value[1] * post], vanilla)?
                }
            };
            if ![no_touch_cash, touch_cash, knock_out, knock_in]
                .iter()
                .all(|v| v.all_lanes_finite() && v.val() >= 0.)
            {
                return Err(Numerical);
            }
            Ok(FxDoubleBarrierValue {
                vanilla,
                knock_out,
                knock_in,
                survival_probability,
                no_touch_cash,
                touch_cash,
            })
        })
    }
}
// Keep the same rounded forward in the vanilla and at every payoff
// breakpoint. Avoid tracing an unrepresentable outright on the tape.
pub(super) fn terminal_forward<T: Real>(spot: T, dd: T, df: T) -> (f64, Option<T>) {
    let f = crate::fx_forward_rate(spot.val(), dd.val(), df.val());
    let forward = (f > 0.0
        && f.is_finite()
        && (df.val() / dd.val()).is_finite()
        && (f / dd.val()).is_finite())
    .then(|| crate::fx_forward_rate(spot, dd, df));
    (f, forward)
}

// A little headroom keeps the sums of quadrature nodes representable.
// Bring a large amount inside the integral before its probability underflows.
pub(super) fn payment_weight<T: Real>(amount: T) -> (T, T) {
    if amount.val() > 16.0 {
        (amount * 0.0625, T::from_f64(16.0))
    } else {
        (T::one(), amount)
    }
}

pub(super) fn cash_on_bridge<T: Real>(
    bridge: &Bridge<T>,
    lo: T,
    hi: T,
    sd: T,
    weight: T,
) -> Result<[T; 2], FxDoubleBarrierError> {
    let pv = integrate(
        bridge,
        lo / sd + sd * 0.5,
        hi / sd + sd * 0.5,
        sd,
        None,
        weight,
    )?;
    let (survival, touch) = split(pv, weight)?;
    Ok([survival, touch])
}
pub(crate) fn cash_probabilities<T: Real>(
    spot: T,
    lower: T,
    upper: T,
    total_dev: T,
    log_carry: T,
) -> Result<[T; 2], FxDoubleBarrierError> {
    let (l, h) = (log_ratio(lower, spot), log_ratio(upper, spot));
    let bridge = Bridge::new(-l / total_dev, h / total_dev)?;
    cash_on_bridge(&bridge, l - log_carry, h - log_carry, total_dev, T::one())
}
pub(super) fn split<T: Real>(p: [T; 2], total: T) -> Result<(T, T), FxDoubleBarrierError> {
    let (small, big) = if p[0].val() <= p[1].val() {
        (0, 1)
    } else {
        (1, 0)
    };
    let sum = p[0] + p[1];
    if !sum.all_lanes_finite()
        || (sum.val() - total.val()).abs() > 2e-9 * total.val().abs() + f64::from_bits(64)
    {
        return Err(FxDoubleBarrierError::Numerical);
    }
    let mut v = p;
    v[big] = total - v[small];
    if !v.iter().all(|a| a.all_lanes_finite() && a.val() >= 0.) {
        return Err(FxDoubleBarrierError::Numerical);
    }
    Ok((v[0], v[1]))
}
pub(super) fn terminal_density<T: Real>(z: T, scale: T) -> T {
    if z.val().abs() > 36. && scale.val() > 1. {
        (scale.ln() - z * z * 0.5 - 0.918_938_533_204_672_7).exp()
    } else {
        scale * z.norm_pdf()
    }
}

pub(super) struct Bridge<T: Real> {
    left: T,
    right: T,
    width: T,
    spectral: bool,
}
pub(super) fn exp_neg<T: Real>(a: T, b: T) -> (T, T) {
    // Return exp(-a*b) and 1-exp(-a*b), including the natural underflow limit.
    if a.val() * b.val() > 745. {
        (T::zero(), T::one())
    } else {
        let p = -a * b;
        (p.exp(), -p.exp_m1())
    }
}
impl<T: Real> Bridge<T> {
    pub(super) fn new(left: T, right: T) -> Result<Self, FxDoubleBarrierError> {
        let width = left + right;
        if !width.all_lanes_finite() || width.val() <= 0. {
            return Err(FxDoubleBarrierError::Numerical);
        }
        Ok(Self {
            left,
            right,
            width,
            spectral: width.val() <= 2.,
        })
    }
    fn density(&self, z: T, yl: T, yu: T, scale: T) -> Result<[T; 2], FxDoubleBarrierError> {
        if scale.val() <= 1.0 {
            let p = self.probabilities(yl, yu)?;
            let mass = z.norm_pdf();
            return Ok([mass * p[0], mass * p[1]]);
        }
        let log_density = || scale.ln() - z * z * 0.5 - 0.918_938_533_204_672_7;
        let mass = terminal_density(z, scale);
        if yl.val() <= 0.0 || yu.val() <= 0.0 {
            return Ok([T::zero(), mass]);
        }
        let (x, xr, w) = (self.left, self.right, self.width);
        if w.val() < 0.1 {
            // The first killed sine mode is exact to binary64 here.
            let pi = std::f64::consts::PI;
            let exponent = scale.ln() - z * z * 0.5 + (yl - x) * (yl - x) * 0.5
                - T::from_f64(0.5 * pi * pi) / (w * w);
            let sine = |a: T, b: T| (a.min_val(b) / w * pi).sin();
            let survive = exponent.exp() * 2.0 / w * sine(x, xr) * sine(yl, yu);
            return Ok([survive, mass - survive]);
        }
        if (x.val() * yl.val()).min(xr.val() * yu.val()) > 330.0 {
            // Both one-wall images are in the tiny tail. Their overlap
            // is below the relative precision of either first image.
            let log_mass = log_density();
            let image = |a: T, b: T| {
                if a.val() * b.val() > 800.0 {
                    T::zero()
                } else {
                    (log_mass - a * b * 2.0).exp()
                }
            };
            let hit = image(x, yl) + image(xr, yu);
            return Ok([mass - hit, hit]);
        }
        let p = self.probabilities(yl, yu)?;
        Ok([mass * p[0], mass * p[1]])
    }
    // Distances are measured in total standard deviations. Given the two
    // endpoints, the free normal density factors out and the bridge has no drift.
    pub(super) fn probabilities(&self, yl: T, yu: T) -> Result<[T; 2], FxDoubleBarrierError> {
        if yl.val() <= 0. || yu.val() <= 0. {
            return Ok([T::zero(), T::one()]);
        }
        let w = self.width;
        let (mut x, mut xr, mut y, mut yr) = (self.left, self.right, yl, yu);
        if self.spectral {
            let pi = std::f64::consts::PI;
            let angle = |a: T, b: T| {
                let t = a.min_val(b) / w * pi;
                (
                    t.sin(),
                    if a.val() <= b.val() {
                        t.cos()
                    } else {
                        -t.cos()
                    },
                )
            };
            let (s, c) = angle(x, xr);
            let (sy, cy) = angle(y, yr);
            let c0 = T::from_f64(0.5 * pi * pi) / (w * w);
            if c0.val() > 780. {
                return Ok([T::zero(), T::one()]);
            }
            let base = 2. * (2. * pi).sqrt();
            let factor = T::from_f64(base) / w * s * sy * ((y - x) * (y - x) * 0.5 - c0).exp();
            // sin(nu)/sin(u) is a Chebyshev U polynomial with magnitude <= n.
            // Factoring out the leading sine and exponential controls relative
            // error even for tiny survival or endpoints almost on a wall.
            let (mut ax, mut bx, mut ay, mut by) = (T::zero(), T::one(), T::zero(), T::one());
            let mut sum = T::one();
            for n in 2..32 {
                let n2 = f64::from(n * n);
                let e = -c0 * (n2 - 1.);
                if n2 * e.val().exp() < 2e-16 {
                    break;
                } // subsequent bounds decrease at least geometrically for w<=2
                (ax, bx) = (bx, bx * c * 2. - ax);
                (ay, by) = (by, by * cy * 2. - ay);
                sum += bx * by * e.exp();
            }
            let p = factor * sum;
            return valid([p, T::one() - p]);
        }
        // Orient the starting point near the lower wall. Group reflections in
        // rectangular blocks: subtraction now vanishes with *both* short
        // distances, including a bridge from one wall to near the opposite wall.
        if x.val() > xr.val() {
            std::mem::swap(&mut x, &mut xr);
            std::mem::swap(&mut y, &mut yr);
        }
        let (la, ls) = exp_neg(x * 2., y);
        let (mut surv, mut hit) = (ls, la);
        let opposite = y.val() > yr.val();
        if opposite {
            let (ua, us) = exp_neg(xr * 2., yr);
            let (_, adj) = exp_neg(x * 4., yr);
            let corr = la * ua * adj;
            surv = ls * us - corr;
            hit = la + ua - la * ua + corr;
        }
        // All remaining terms after block n are bounded by a Gaussian tail
        // <= 5 exp(-2 n² w²) in free-density units (w>2). Compare to the
        // smaller of hit and survival, not to an arbitrary probability floor.
        for n in 1..32 {
            let nw = w * f64::from(n);
            let term = if opposite {
                let (d, _) = exp_neg(nw * 2., nw - x + y);
                let (a, al) = exp_neg(x * 2., nw * 2. + y);
                let (b, bl) = exp_neg(yr * 2., nw * 2. + xr);
                let (_, cl) = exp_neg(x * 4., yr);
                d * (al * bl - a * b * cl)
            } else {
                let (r, _) = exp_neg((nw - x) * 2., nw - y);
                let (a, al) = exp_neg(x * 2., nw * 2. - y);
                let (b, bl) = exp_neg(y * 2., nw * 2. - x);
                let (_, cl) = exp_neg(x * 4., y);
                -r * (al * bl - a * b * cl)
            };
            surv += term;
            hit -= term;
            let small = surv.val().min(hit.val()).max(f64::from_bits(1));
            if 5f64.ln() - 2. * nw.val() * nw.val() < small.ln() + f64::EPSILON.ln() {
                return valid([surv, hit]);
            }
        }
        Err(FxDoubleBarrierError::Numerical)
    }
}
fn valid<T: Real>(p: [T; 2]) -> Result<[T; 2], FxDoubleBarrierError> {
    if p.iter()
        .all(|p| p.all_lanes_finite() && p.val() >= 0. && p.val() <= 1. + 1e-14)
    {
        Ok(p)
    } else {
        Err(FxDoubleBarrierError::Numerical)
    }
}

fn integrate<T: Real>(
    bridge: &Bridge<T>,
    zl: T,
    zh: T,
    sd: T,
    zk: Option<(T, bool)>,
    weight: T,
) -> Result<[T; 2], FxDoubleBarrierError> {
    let layers = (!bridge.spectral).then_some((bridge.left, bridge.right));
    terminal_integral((zl, zh), sd, zk, weight, layers, None, |z, left, right| {
        bridge.density(z, left, right, weight)
    })
}

// Integrate under the appropriate terminal normal. All normalized payoff
// multipliers are in [0,1]. Split at both moving walls and the strike (so
// their sensitivities are retained), and resolve each thin boundary layer.
pub(super) fn terminal_integral<T: Real, const N: usize>(
    levels: (T, T),
    sd: T,
    zk: Option<(T, bool)>,
    weight: T,
    layers: Option<(T, T)>,
    center: Option<T>,
    density: impl Fn(T, T, T) -> Result<[T; N], FxDoubleBarrierError>,
) -> Result<[T; N], FxDoubleBarrierError> {
    let (zl, zh) = levels;
    let offset = center.map_or(0., |c| c.val());
    // Large notionals can retain cash beyond the normalized ±39σ tails.
    let limit = (2.0 * (746.0 + weight.val().ln())).sqrt().ceil().max(39.0);
    let mut cuts = Vec::with_capacity(28);
    let mut add = |z: T| {
        if (-limit..limit).contains(&(z.val() + offset)) {
            cuts.push(z);
        }
    };
    add(zl);
    add(zh);
    if let Some((z, _)) = zk {
        add(z);
    }
    if let Some((left, right)) = layers {
        for n in [0.5, 2., 8., 32.] {
            if left.val() != 0. {
                add(zl + T::from_f64(n) / left);
            }
            if right.val() != 0. {
                add(zh - T::from_f64(n) / right);
            }
        }
    }
    cuts.extend(
        [
            -39., -32., -24., -16., -10., -6., -3., 0., 3., 6., 10., 16., 24., 32., 39.,
        ]
        .into_iter()
        .map(|x| T::from_f64(x - offset)),
    );
    if limit > 39.0 {
        cuts.extend([T::from_f64(-limit - offset), T::from_f64(limit - offset)]);
    }
    cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
    cuts.dedup_by(|a, b| a.val() == b.val());
    let mut sum = [T::zero(); N];
    let reverse = center.is_some() && zk.is_some_and(|(_, call)| !call);
    for j in 0..cuts.len() - 1 {
        let i = if reverse { cuts.len() - 2 - j } else { j };
        let (a, b) = (cuts[i], cuts[i + 1]);
        if zk.is_some_and(|(k, call)| {
            if call {
                b.val() <= k.val()
            } else {
                a.val() >= k.val()
            }
        }) {
            continue;
        }
        if zk.is_none() && weight.val() == 1.0 && (b.val() <= zl.val() || a.val() >= zh.val()) {
            sum[1] += if a.val() > 0. {
                (-a).norm_cdf() - (-b).norm_cdf()
            } else {
                b.norm_cdf() - a.norm_cdf()
            };
        } else {
            // Measure distances from the panel edges to resolve thin layers
            // without subtracting nearly equal normal coordinates.
            let span = b - a;
            let f = |x: T| -> Result<[T; N], FxDoubleBarrierError> {
                let from_a = span * x;
                let from_b = span * (T::one() - x);
                let fraction = match zk {
                    Some((k, true)) => -(((k - a) - from_a) * sd).exp_m1(),
                    Some((k, false)) => -(((b - k) - from_b) * sd).exp_m1(),
                    None => T::one(),
                };
                let z = if let Some(c) = center {
                    c + a + from_a
                } else {
                    a + from_a
                };
                let p = density(z, (a - zl) + from_a, (zh - b) + from_b)?;
                Ok(p.map(|mass| mass * fraction * span))
            };
            let coarse = gauss(&f, T::zero(), T::one())?;
            // For a centered payoff integrate from the kink out and
            // control each tail against its own accumulated cash, with
            // no absolute error floor on small barrier components.
            let v = if center.is_some() {
                let tol = sum.map(|p| p.val().abs() * 4e-15);
                refine_with_tol(&f, T::zero(), T::one(), coarse, 0, &tol)?
            } else {
                refine(&f, T::zero(), T::one(), coarse, 0)?
            };
            for (p, value) in sum.iter_mut().zip(v) {
                *p += value;
            }
        }
    }
    if !sum.iter().all(|x| x.all_lanes_finite() && x.val() >= 0.) {
        return Err(FxDoubleBarrierError::Numerical);
    }
    Ok(sum)
}
pub(crate) fn gauss<T: Real, E, const N: usize, F: Fn(T) -> Result<[T; N], E>>(
    f: &F,
    a: T,
    b: T,
) -> Result<[T; N], E> {
    const RULE: [(f64, f64); 4] = [
        (0.1834346424956498, 0.362683783378362),
        (0.525532409916329, 0.3137066458778873),
        (0.7966664774136267, 0.2223810344533745),
        (0.9602898564975363, 0.1012285362903763),
    ];
    let half = (b - a) * 0.5;
    let mid = a + half;
    let mut v = [T::zero(); N];
    for (x, w) in RULE {
        let (y, z) = (f(mid - half * x)?, f(mid + half * x)?);
        for i in 0..N {
            v[i] += (y[i] + z[i]) * w;
        }
    }
    Ok(v.map(|x| x * half))
}
pub(crate) fn refine<T: Real, const N: usize, F: Fn(T) -> Result<[T; N], FxDoubleBarrierError>>(
    f: &F,
    a: T,
    b: T,
    coarse: [T; N],
    depth: u8,
) -> Result<[T; N], FxDoubleBarrierError> {
    refine_with_tol(f, a, b, coarse, depth, &[0.; N])
}

fn refine_with_tol<T: Real, const N: usize, F: Fn(T) -> Result<[T; N], FxDoubleBarrierError>>(
    f: &F,
    a: T,
    b: T,
    coarse: [T; N],
    depth: u8,
    tol: &[f64; N],
) -> Result<[T; N], FxDoubleBarrierError> {
    let m = (a + b) * 0.5;
    let l = gauss(f, a, m)?;
    let r = gauss(f, m, b)?;
    let fine = std::array::from_fn(|i| l[i] + r[i]);
    if fine.iter().zip(coarse).zip(tol).all(|((y, x), t)| {
        (y.val() - x.val()).abs() <= 3e-11 * y.val().abs() + f64::from_bits(32) + t
    }) {
        return Ok(fine);
    }
    if depth >= 14 || m.val() == a.val() || m.val() == b.val() {
        return Err(FxDoubleBarrierError::Numerical);
    }
    let l = refine_with_tol(f, a, m, l, depth + 1, tol)?;
    let r = refine_with_tol(f, m, b, r, depth + 1, tol)?;
    Ok(std::array::from_fn(|i| l[i] + r[i]))
}
