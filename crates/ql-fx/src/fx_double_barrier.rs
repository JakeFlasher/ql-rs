//! Two continuous, inclusive FX barriers under constant effective rates and volatility.
//! All amounts settle at expiry, per unit of foreign notional (cash binaries pay one domestic unit).
use crate::FxOptionSide;
use ql_ad::Real;
use ql_vol::black76_undiscounted;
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
    /// Endpoint DFs imply a constant log drift, not an arbitrary term structure.
    /// Relative tail tests control the bridge expansions; the terminal integral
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
            let f = self.spot * (df / dd);
            if !f.all_lanes_finite() || f.val() <= 0. {
                return Err(Numerical);
            }
            let call = self.side == FxOptionSide::Call;
            let vanilla = dd
                * black76_undiscounted(
                    f,
                    self.strike,
                    self.volatility,
                    T::from_f64(self.time),
                    call,
                );
            if !vanilla.all_lanes_finite() || vanilla.val() < 0. {
                return Err(Numerical);
            }
            let outside = |s: T| s.val() <= self.lower.val() || s.val() >= self.upper.val();
            let deterministic = self.time == 0. || self.volatility.val() == 0.;
            let touched = self.previously_touched || outside(self.spot);
            if touched || deterministic {
                if !touched && self.time > 0. && self.volatility.has_nonzero_derivative_lanes() {
                    return Err(Numerical); // stochastic zero-vol boundary risk is not the deterministic branch
                }
                let hit = touched || outside(f);
                let (knock_out, knock_in, survival_probability, no_touch_cash, touch_cash) = if hit
                {
                    (T::zero(), vanilla, T::zero(), T::zero(), dd)
                } else {
                    (vanilla, T::zero(), T::one(), dd, T::zero())
                };
                return Ok(FxDoubleBarrierValue {
                    vanilla,
                    knock_out,
                    knock_in,
                    survival_probability,
                    no_touch_cash,
                    touch_cash,
                });
            }
            let sd = self.volatility * self.time.sqrt();
            let var = sd * sd;
            if !var.all_lanes_finite() || var.val() == 0. {
                return Err(Numerical);
            }
            let l = log_ratio(self.lower, self.spot);
            let h = log_ratio(self.upper, self.spot);
            let k = log_ratio(self.strike, self.spot);
            let carry = log_ratio(df, dd);
            let bridge = Bridge::new(-l / sd, h / sd)?;
            let [survival_probability, touch] = cash_on_bridge(&bridge, l, h, sd, carry)?;
            let (knock_out, knock_in) = if (call && self.strike.val() >= self.upper.val())
                || (!call && self.strike.val() <= self.lower.val())
            {
                (T::zero(), vanilla)
            } else {
                // Normalize a call by the asset and integrate under its measure;
                // normalize a put by strike under the domestic measure. Conditional
                // bridge survival given both endpoints is unchanged by this tilt.
                let m = if call {
                    carry + var * 0.5
                } else {
                    carry - var * 0.5
                };
                let scale = if call {
                    self.spot * df
                } else {
                    self.strike * dd
                };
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
                    let z0 = (log_ratio(low, self.spot) - m) / sd;
                    let left = log_ratio(low, self.lower) / sd;
                    let right = log_ratio(self.upper, high) / sd;
                    let offset = if call {
                        log_ratio(low, self.strike)
                    } else {
                        log_ratio(self.strike, high)
                    };
                    let f = |u: T| -> Result<[T; 2], FxDoubleBarrierError> {
                        let back = T::one() - u;
                        let p = bridge.probabilities(left + span * u, right + span * back)?[0];
                        let distance = offset + sd * span * if call { u } else { back };
                        Ok([
                            p * (-(-distance).exp_m1()) * (z0 + span * u).norm_pdf() * span,
                            T::zero(),
                        ])
                    };
                    let whole = gauss(&f, T::zero(), T::one())?;
                    let ko = scale * refine(&f, T::zero(), T::one(), whole, 0)?[0];
                    (ko, vanilla - ko)
                } else {
                    let value = integrate(&bridge, l, h, m, sd, Some((k, call)))?;
                    split([value[0] * scale, value[1] * scale], vanilla)?
                }
            };
            let no_touch_cash = dd * survival_probability;
            let touch_cash = dd * touch;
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
// Integrate both complementary cash masses directly rather than erasing tiny
// hit or survival probabilities by subtracting from one.
fn cash_on_bridge<T: Real>(
    bridge: &Bridge<T>,
    lo: T,
    hi: T,
    sd: T,
    carry: T,
) -> Result<[T; 2], FxDoubleBarrierError> {
    let pv = integrate(bridge, lo, hi, carry - sd * sd * 0.5, sd, None)?;
    let (survival, touch) = split(pv, T::one())?;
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
    cash_on_bridge(&bridge, l, h, total_dev, log_carry)
}
fn split<T: Real>(p: [T; 2], total: T) -> Result<(T, T), FxDoubleBarrierError> {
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
fn log_ratio<T: Real>(a: T, b: T) -> T {
    if a.val() >= 0.5 * b.val() && a.val() <= 1.5 * b.val() {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}
struct Bridge<T: Real> {
    left: T,
    right: T,
    width: T,
    spectral: bool,
}
fn exp_neg<T: Real>(a: T, b: T) -> (T, T) {
    // Return exp(-a*b) and 1-exp(-a*b), including the natural underflow limit.
    if a.val() * b.val() > 745. {
        (T::zero(), T::one())
    } else {
        let p = -a * b;
        (p.exp(), -p.exp_m1())
    }
}
impl<T: Real> Bridge<T> {
    fn new(left: T, right: T) -> Result<Self, FxDoubleBarrierError> {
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
    // Distances are measured in total standard deviations. Given the two
    // endpoints, the free normal density factors out and the bridge has no drift.
    fn probabilities(&self, yl: T, yu: T) -> Result<[T; 2], FxDoubleBarrierError> {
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

// Integrate under the appropriate terminal normal. All normalized payoff
// multipliers are in [0,1]. Split at both moving walls and the strike (so
// their sensitivities are retained), and resolve each thin boundary layer.
fn integrate<T: Real>(
    bridge: &Bridge<T>,
    l: T,
    h: T,
    m: T,
    sd: T,
    option: Option<(T, bool)>,
) -> Result<[T; 2], FxDoubleBarrierError> {
    let zl = (l - m) / sd;
    let zh = (h - m) / sd;
    let zk = option.map(|(k, call)| ((k - m) / sd, call));
    // Normal mass outside ±39 is below the smallest binary64 probability.
    // Keep the moving economic breakpoint if its primal coincides with a
    // purely numerical subdivision (important to second-order risk).
    let mut cuts = Vec::with_capacity(28);
    let mut add = |z: T| {
        if (-39. ..39.).contains(&z.val()) {
            cuts.push(z);
        }
    };
    add(zl);
    add(zh);
    if let Some((z, _)) = zk {
        add(z);
    }
    if !bridge.spectral {
        for n in [0.5, 2., 8., 32.] {
            add(zl + T::from_f64(n) / bridge.left);
            add(zh - T::from_f64(n) / bridge.right);
        }
    }
    cuts.extend(
        [
            -39., -32., -24., -16., -10., -6., -3., 0., 3., 6., 10., 16., 24., 32., 39.,
        ]
        .into_iter()
        .map(T::from_f64),
    );
    cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
    cuts.dedup_by(|a, b| a.val() == b.val());
    let mut sum = [T::zero(); 2];
    for c in cuts.windows(2) {
        let (a, b) = (c[0], c[1]);
        if zk.is_some_and(|(k, call)| {
            if call {
                b.val() <= k.val()
            } else {
                a.val() >= k.val()
            }
        }) {
            continue;
        }
        if option.is_none() && (b.val() <= zl.val() || a.val() >= zh.val()) {
            sum[1] += if a.val() > 0. {
                (-a).norm_cdf() - (-b).norm_cdf()
            } else {
                b.norm_cdf() - a.norm_cdf()
            };
        } else {
            // Measure distances from the panel edges to resolve thin layers
            // without subtracting nearly equal normal coordinates.
            let span = b - a;
            let f = |x: T| -> Result<[T; 2], FxDoubleBarrierError> {
                let from_a = span * x;
                let from_b = span * (T::one() - x);
                let fraction = match zk {
                    Some((k, true)) => -(((k - a) - from_a) * sd).exp_m1(),
                    Some((k, false)) => -(((b - k) - from_b) * sd).exp_m1(),
                    None => T::one(),
                };
                let mass = (a + from_a).norm_pdf() * fraction * span;
                let p = bridge.probabilities((a - zl) + from_a, (zh - b) + from_b)?;
                Ok([p[0] * mass, p[1] * mass])
            };
            let coarse = gauss(&f, T::zero(), T::one())?;
            let v = refine(&f, T::zero(), T::one(), coarse, 0)?;
            sum[0] += v[0];
            sum[1] += v[1];
        }
    }
    if !sum.iter().all(|x| x.all_lanes_finite() && x.val() >= 0.) {
        return Err(FxDoubleBarrierError::Numerical);
    }
    Ok(sum)
}
pub(crate) fn gauss<T: Real, F: Fn(T) -> Result<[T; 2], FxDoubleBarrierError>>(
    f: &F,
    a: T,
    b: T,
) -> Result<[T; 2], FxDoubleBarrierError> {
    const RULE: [(f64, f64); 4] = [
        (0.1834346424956498, 0.362683783378362),
        (0.525532409916329, 0.3137066458778873),
        (0.7966664774136267, 0.2223810344533745),
        (0.9602898564975363, 0.1012285362903763),
    ];
    let half = (b - a) * 0.5;
    let mid = a + half;
    let mut v = [T::zero(); 2];
    for (x, w) in RULE {
        let (y, z) = (f(mid - half * x)?, f(mid + half * x)?);
        for i in 0..2 {
            v[i] += (y[i] + z[i]) * w;
        }
    }
    Ok([v[0] * half, v[1] * half])
}
pub(crate) fn refine<T: Real, F: Fn(T) -> Result<[T; 2], FxDoubleBarrierError>>(
    f: &F,
    a: T,
    b: T,
    coarse: [T; 2],
    depth: u8,
) -> Result<[T; 2], FxDoubleBarrierError> {
    let m = (a + b) * 0.5;
    let l = gauss(f, a, m)?;
    let r = gauss(f, m, b)?;
    let fine = [l[0] + r[0], l[1] + r[1]];
    if fine
        .iter()
        .zip(coarse)
        .all(|(y, x)| (y.val() - x.val()).abs() <= 3e-11 * y.val().abs() + f64::from_bits(32))
    {
        return Ok(fine);
    }
    if depth >= 14 || m.val() == a.val() || m.val() == b.val() {
        return Err(FxDoubleBarrierError::Numerical);
    }
    let l = refine(f, a, m, l, depth + 1)?;
    let r = refine(f, m, b, r, depth + 1)?;
    Ok([l[0] + r[0], l[1] + r[1]])
}
