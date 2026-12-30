//! Kahale fits shared by scalar smile sections and live Markov-functional slices.
use super::{KAHALE_SMAX, KahaleError, KahaleSmileConfig};
use crate::black::quoted_time_value;
use crate::black76_with_difference;
use crate::forward_and_varswap::unit_mean;
use ql_ad::{Dual, Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d_iterated};
use ql_math::{brent_solve, inv_norm_cdf, normal_mills_ratio_ad, scaled_math::log_ratio};

/// Retained shifted knots and their fitted pieces. A missing interior piece
/// delegates to the original smile. Prices and risks share the same intervals.
#[derive(Clone, Debug)]
pub struct KahaleInterpolation<T: Real> {
    pub(super) strikes: Vec<f64>,
    pub(super) calls: Vec<f64>,
    pub(super) left: usize,
    pub(super) right: usize,
    pieces: Vec<Option<Piece<T>>>,
}

#[derive(Clone, Copy, Debug)]
enum Piece<T: Real> {
    Wing {
        k: T,
        d2: T,
        s: T,
        left: bool,
    },
    Exponential {
        k: T,
        c: T,
        alpha: T,
    },
    Interior {
        k: T,
        c: T,
        slope: T,
        // Discounted call inputs can carry a more precise put at the knot.
        put: Option<f64>,
        // A straight segment has no Black curvature.
        shape: Option<(T, T)>,
    },
}

impl<T: Real> Piece<T> {
    fn map<U: Real>(self, conv: impl Fn(T) -> U) -> Piece<U> {
        match self {
            Self::Wing { k, d2, s, left } => Piece::Wing {
                k: conv(k),
                d2: conv(d2),
                s: conv(s),
                left,
            },
            Self::Exponential { k, c, alpha } => Piece::Exponential {
                k: conv(k),
                c: conv(c),
                alpha: conv(alpha),
            },
            Self::Interior {
                k,
                c,
                slope,
                put,
                shape,
            } => Piece::Interior {
                k: conv(k),
                c: conv(c),
                slope: conv(slope),
                put,
                shape: shape.map(|(d2, s)| (conv(d2), conv(s))),
            },
        }
    }

    fn price(self, x: T, forward: T, call: bool) -> T {
        match self {
            Self::Wing { k, d2, s, left } => {
                let otm = wing_price(k, x, d2, s, left);
                if call == left {
                    otm + if call { forward - x } else { x - forward }
                } else {
                    otm
                }
            }
            Self::Exponential { k, c, alpha } => {
                let value = c * (-alpha * (x - k)).exp();
                if call { value } else { value + (x - forward) }
            }
            Self::Interior {
                k,
                c,
                slope,
                put,
                shape,
            } => {
                let line = if call {
                    c + slope * (x - k)
                } else {
                    put.map(T::from_f64)
                        .unwrap_or_else(|| put_from_call(forward, k, c))
                        + (slope + 1.) * (x - k)
                };
                let Some((d2, s)) = shape else {
                    return line;
                };
                // Integrate c'(x) = slope + Phi(d2(k)) - Phi(d2(x)).
                // Anchoring at k avoids forming the possibly enormous Black forward.
                let log = log_ratio(x, k);
                let width = log / s;
                if narrow(k.val(), x.val()) {
                    return line + narrow_area(x, log, d2, width);
                }
                let z = d2 - width;
                let mass = normal_mass(d2, z);
                let moment = first_moment(k, x, d2, z, s);
                line + (x * mass - moment)
            }
        }
    }

    fn digital(self, x: T, call: bool) -> T {
        match self {
            Self::Wing { k, d2, s, .. } => {
                let z = d2 - log_ratio(x, k) / s;
                (if call { z } else { -z }).norm_cdf()
            }
            Self::Exponential { k, c, alpha } => {
                let value = c * alpha * (-alpha * (x - k)).exp();
                if call { value } else { T::one() - value }
            }
            Self::Interior {
                k, slope, shape, ..
            } => {
                let mass =
                    shape.map_or_else(T::zero, |(d2, s)| normal_mass(d2, d2 - log_ratio(x, k) / s));
                if call {
                    -slope - mass
                } else {
                    slope + 1. + mass
                }
            }
        }
    }

    fn density(self, x: T) -> T {
        match self {
            Self::Wing { k, d2, s, .. }
            | Self::Interior {
                k,
                shape: Some((d2, s)),
                ..
            } => super::black_density(d2 - log_ratio(x, k) / s, x, s),
            Self::Exponential { k, c, alpha } => c * alpha * alpha * (-alpha * (x - k)).exp(),
            Self::Interior { shape: None, .. } => T::zero(),
        }
    }
}

fn put_from_call<T: Real>(forward: T, k: T, call: T) -> T {
    // At strikes between F/2 and F the intrinsic subtraction is exact.
    if k.val() < forward.val() * 0.5 && call.val() != forward.val() - k.val() {
        quoted_time_value(forward, k, T::one(), call, true).0
    } else {
        call - (forward - k)
    }
}

fn narrow(k: f64, x: f64) -> bool {
    (x - k).abs() < 1e-4 * k
}

// For close strikes, x * mass and the first moment agree to many digits.
// Integrate (x - y) c''(y) directly in normal coordinates, using
// y = x exp(-t log(x/k)). Each panel spans at most two standard deviations.
fn narrow_area<T: Real>(x: T, log: T, d2: T, width: T) -> T {
    if width.val() == 0. && !width.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let panels = (width.val().abs() * 0.5).ceil().clamp(1., 64.) as usize;
    let mut area = T::zero();
    for i in 0..panels {
        area += unit_mean(16, |q| {
            let t = (i as f64 + q) / panels as f64;
            -(-log * t).exp_m1() * (d2 - width * (1. - t)).norm_pdf()
        });
    }
    x * ((width / panels as f64) * area)
}

fn normal_mass<T: Real>(hi: T, lo: T) -> T {
    if lo.val() >= 0. {
        (-lo).norm_cdf() - (-hi).norm_cdf()
    } else {
        hi.norm_cdf() - lo.norm_cdf()
    }
}

// Integral of x c''(x) over [k0,k1]. The product F phi(d1) equals
// K phi(d2). Only form F if d1 crosses zero, where it is bounded by k1.
fn first_moment<T: Real>(k0: T, k1: T, z0: T, z1: T, s: T) -> T {
    let (a, b) = (z0 + s, z1 + s);
    if b.val() >= 0. {
        k1 * z1.norm_pdf() * normal_mills_ratio_ad(b)
            - k0 * z0.norm_pdf() * normal_mills_ratio_ad(a)
    } else if a.val() <= 0. {
        k0 * z0.norm_pdf() * normal_mills_ratio_ad(-a)
            - k1 * z1.norm_pdf() * normal_mills_ratio_ad(-b)
    } else {
        let f = k0 * (s * (z0 + s * 0.5)).exp();
        f * normal_mass(a, b)
    }
}

// Implicit sensitivities at the calibrated scalar root. The solve and all
// rejected fitting probes are detached. Preserve the actual root on every tape.
fn lift<T: Real, const N: usize>(
    inputs: [T; N],
    root: f64,
    slope: impl FnOnce([Dual<1>; N], Dual<1>) -> Dual<1>,
    residual: impl Fn([T; N], T) -> T,
) -> Result<T, KahaleError> {
    if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
        return Ok(T::from_f64(root));
    }
    let dx = slope(
        inputs.map(|v| Dual::from_value(v.val())),
        Dual::variable(root, 0),
    )
    .d[0];
    try_ift_lift_1d_iterated(root, dx, |x| {
        let r = residual(inputs, x);
        r - r.val()
    })
    .map_err(|_| KahaleError::InvalidInput("singular Kahale calibration derivative"))
}

fn wing_price<T: Real>(k: T, x: T, d2: T, s: T, left: bool) -> T {
    let log = s * (d2 + s * 0.5);
    let f = k * log.exp();
    let gap = if log.val().abs() < 0.5 {
        k * log.exp_m1() + (k - x)
    } else {
        f - x
    };
    black76_with_difference(f, x, gap, s, T::one(), !left)
}

fn wing_residual<T: Real>([d2, premium]: [T; 2], s: T, left: bool) -> T {
    wing_price(T::one(), T::one(), d2, s, left) - premium
}

fn wing<T: Real>(k: T, c: T, p: T, put: Option<T>) -> Result<Option<Piece<T>>, KahaleError> {
    if !(p.val() > -1. && p.val() < 0. && c.val() > 0.) {
        return Ok(None);
    }
    let left = put.is_some();
    let premium = put.unwrap_or(c);
    if premium.val() <= 0. {
        return Ok(None);
    }
    let d2 = inv_norm_cdf(-p);
    let inputs = [d2, premium / k];
    let params = inputs.map(Real::val);
    let residual = |s| wing_residual(params, s, left);
    let Ok(root) = brent_solve(residual, 0., KAHALE_SMAX, 0., 300) else {
        return Ok(None);
    };
    if root <= 0. || residual(root).abs() > 1e-12 * params[1] {
        return Ok(None);
    }
    let s = lift(
        inputs,
        root,
        |a, s| wing_residual(a, s, left),
        |a, s| wing_residual(a, s, left),
    )?;
    if !(k.val() * (root * (d2.val() + 0.5 * root)).exp()).is_normal() {
        return Ok(None);
    }
    Ok(Some(Piece::Wing { k, d2, s, left }))
}

fn shape<T: Real>([k0, k1, _, _, p, q]: [T; 6], u: T) -> (T, T, T) {
    // Logit of (a-q)/(1+p-q). The two small probabilities are
    // computed directly, even when their complements round to one.
    let width = (T::one() + p) - q;
    let (p1, q0) = if u.val() >= 0. {
        let w = (-u).exp();
        let hi = width / (w + 1.);
        (hi, hi * w)
    } else {
        let w = u.exp();
        let hi = width / (w + 1.);
        (hi * w, hi)
    };
    let mass = q - p;
    let d0 = if q0.val() < 0.5 {
        -inv_norm_cdf(q0)
    } else {
        inv_norm_cdf(mass + p1)
    };
    let d1 = if p1.val() < 0.5 {
        inv_norm_cdf(p1)
    } else {
        -inv_norm_cdf(mass + q0)
    };
    let delta = d0 - d1;
    let s = log_ratio(k1, k0) / delta;
    (d0, d1, s)
}

fn chord<T: Real>(inputs: [T; 6], u: T) -> T {
    let [k0, k1, c0, c1, p, q] = inputs;
    let (d0, d1, s) = shape(inputs, u);
    if !(s.val() > 0. && s.val().is_finite()) {
        return T::from_f64(f64::NAN);
    }
    if narrow(k0.val(), k1.val()) {
        return p * (k1 - k0) - (c1 - c0) + narrow_area(k1, log_ratio(k1, k0), d0, d0 - d1);
    }
    let moment = first_moment(k0, k1, d0, d1, s);
    // Integration by parts: c1-c0 = k1 q - k0 p - integral x c''(x) dx.
    (q - p) * k0 + (q * (k1 - k0) - (c1 - c0)) - moment
}

fn interior<T: Real>(inputs: [T; 6], put: Option<f64>) -> Result<Option<Piece<T>>, KahaleError> {
    let [k0, k1, c0, c1, p, q] = inputs;
    let sec = (c1 - c0) / (k1 - k0);
    if (q.val() - p.val()).abs() <= 1e-14 && (sec.val() - p.val()).abs() <= 1e-14 {
        return Ok(Some(Piece::Interior {
            k: k0,
            c: c0,
            put,
            slope: sec,
            shape: None,
        }));
    }
    if !(p.val() >= -1. && p.val() < sec.val() && sec.val() < q.val() && q.val() <= 0.) {
        return Ok(None);
    }
    let params = inputs.map(Real::val);
    let residual = |u| chord(params, u);
    let mut bound = 1.;
    let root = loop {
        if residual(-bound) >= 0. && residual(bound) <= 0. {
            let Ok(r) = brent_solve(residual, -bound, bound, 1e-14, 200) else {
                return Ok(None);
            };
            break r;
        }
        if bound >= 680. {
            return Ok(None);
        }
        bound = (bound * 2.).min(680.);
    };
    if residual(root).abs() > 5e-13 * k1.val() {
        return Ok(None);
    }
    let u = lift(inputs, root, chord, chord)?;
    let (d2, _, s) = shape(inputs, u);
    if !d2.all_lanes_finite() || !s.all_lanes_finite() {
        return Err(KahaleError::InvalidInput("invalid fitted interior"));
    }
    Ok(Some(Piece::Interior {
        k: k0,
        c: c0,
        put,
        slope: p,
        shape: Some((d2, s)),
    }))
}

// A rounded undiscounted call can sit below F-K even though the
// original discounted quote has strictly positive time value.
fn origin_slope<T: Real>(f: T, k: T, c: T, put: Option<f64>) -> T {
    match put {
        Some(p) if p.abs() < k.val() * 1e-6 => T::from_f64(p) / k - 1.,
        _ => (c - f) / k,
    }
}

#[inline]
fn convex<T: Real>(
    k: &[T],
    c: &[T],
    i0: usize,
    i: usize,
    i1: usize,
    put: &impl Fn(f64) -> Option<f64>,
) -> bool {
    if i == 0 {
        return true;
    }
    let q1 = if i > i0 {
        (c[i].val() - c[i - 1].val()) / (k[i].val() - k[i - 1].val())
    } else {
        origin_slope(c[0].val(), k[i].val(), c[i].val(), put(k[i].val()))
    };
    if !(-1.0..=0.0).contains(&q1) {
        return false;
    }
    if i >= i1 {
        return true;
    }
    let q2 = (c[i + 1].val() - c[i].val()) / (k[i + 1].val() - k[i].val());
    q1 <= q2 && q2 <= 0.0
}

fn core<T: Real>(
    k: &mut Vec<T>,
    c: &mut Vec<T>,
    f_shifted: f64,
    delete_arbitrage_points: bool,
    put: &impl Fn(f64) -> Option<f64>,
) -> Result<(usize, usize), KahaleError> {
    if k.len() < 3 {
        return Err(KahaleError::InsufficientArbitrageFreeCore);
    }
    let mut central = k
        .partition_point(|x| x.val() < f_shifted)
        .clamp(1, k.len() - 2);
    while central < k.len() - 1 && !convex(k, c, central, central, central + 1, put) {
        central += 1;
    }
    if central >= k.len() {
        return Err(KahaleError::InsufficientArbitrageFreeCore);
    }
    let mut left_idx = central;
    let mut right_idx = central;
    let mut done = false;
    while !done {
        done = true;
        let mut is_af = true;
        while is_af && right_idx < k.len() - 1 {
            right_idx += 1;
            is_af = convex(k, c, left_idx, right_idx, right_idx, put)
                && convex(k, c, left_idx, right_idx - 1, right_idx, put);
        }
        if !is_af {
            right_idx -= 1;
        }
        is_af = true;
        while is_af && left_idx > 1 {
            left_idx -= 1;
            is_af = convex(k, c, left_idx, left_idx, right_idx, put)
                && convex(k, c, left_idx, left_idx + 1, right_idx, put);
        }
        if !is_af {
            left_idx += 1;
        }
        if right_idx < left_idx {
            right_idx = left_idx;
        }
        if delete_arbitrage_points && left_idx > 1 {
            k.remove(left_idx - 1);
            c.remove(left_idx - 1);
            left_idx -= 1;
            right_idx = right_idx.saturating_sub(1);
            done = false;
        }
        if delete_arbitrage_points && right_idx < k.len() - 1 {
            k.remove(right_idx + 1);
            c.remove(right_idx + 1);
            right_idx = right_idx.saturating_sub(1).max(left_idx);
            done = false;
        }
    }
    if right_idx <= left_idx {
        return Err(KahaleError::InsufficientArbitrageFreeCore);
    }
    Ok((left_idx, right_idx))
}

// Deleting a knot changes both adjacent slope estimates. Refit the
// shortened core and discard the trial derivatives as a unit.
enum Retry<E> {
    Left,
    Right,
    Remove(usize),
    Failure(E),
}
impl<T: Real> KahaleInterpolation<T> {
    /// Fit shifted strikes and undiscounted call prices including the origin
    /// (0, shifted forward). When leaving the core unchanged, `digital`
    /// supplies the undiscounted digital call at a shifted strike.
    pub fn fit<E: From<KahaleError>>(
        strikes: Vec<T>,
        calls: Vec<T>,
        config: KahaleSmileConfig,
        digital: impl FnMut(T) -> Result<T, E>,
    ) -> Result<Self, E> {
        Self::fit_with_puts(strikes, calls, config, |_| None, digital)
    }

    pub(super) fn fit_with_puts<E: From<KahaleError>>(
        mut strikes: Vec<T>,
        mut calls: Vec<T>,
        config: KahaleSmileConfig,
        put: impl Fn(f64) -> Option<f64>,
        mut digital: impl FnMut(T) -> Result<T, E>,
    ) -> Result<Self, E> {
        TapeScope::rollback_on_err(|| {
            if strikes.len() != calls.len()
                || strikes.is_empty()
                || strikes[0].val() != 0.
                || calls[0].val() <= 0.
                || strikes.windows(2).any(|p| p[0].val() >= p[1].val())
                || strikes
                    .iter()
                    .chain(&calls)
                    .any(|x| !x.all_lanes_finite() || x.val() < 0.)
                || !config.gap.is_finite()
                || config.gap <= 0.
            {
                return Err(KahaleError::InvalidInput(
                    "invalid shifted strikes, prices or digital gap",
                )
                .into());
            }
            let forward = calls[0];
            let (mut l, mut r) = core(
                &mut strikes,
                &mut calls,
                forward.val(),
                config.delete_arbitrage_points,
                &put,
            )?;
            l = l.max(config.forced_left_index.unwrap_or(l));
            if l >= r {
                return Err(KahaleError::LeftExtrapolationFailed.into());
            }
            r = r.min(config.forced_right_index.unwrap_or(r));
            while l < r {
                let attempt = TapeScope::rollback_on_err(|| {
                    let fail = |e: KahaleError| Retry::Failure(E::from(e));
                    let sec =
                        |i: usize, j: usize| (calls[j] - calls[i]) / (strikes[j] - strikes[i]);
                    let left_put = put(strikes[l].val());
                    let initial = origin_slope(forward, strikes[l], calls[l], left_put);
                    let mut slope = if config.interpolate_interior {
                        (initial + sec(l, l + 1)) * 0.5
                    } else {
                        -digital(strikes[l] + config.gap * 0.5).map_err(Retry::Failure)?
                    };
                    if !slope.all_lanes_finite() {
                        return Err(fail(KahaleError::InvalidInput("nonfinite left slope")));
                    }
                    if slope.val() <= initial.val() {
                        return Err(Retry::Left);
                    }
                    let left_put = left_put
                        .map(T::from_f64)
                        .unwrap_or_else(|| put_from_call(forward, strikes[l], calls[l]));
                    let left = wing(strikes[l], calls[l], slope, Some(left_put))
                        .map_err(fail)?
                        .ok_or(Retry::Left)?;
                    let mut pieces = vec![None; r - l + 2];
                    pieces[0] = Some(left);
                    if config.interpolate_interior {
                        for i in l..r {
                            let right = if i + 1 == r {
                                T::zero()
                            } else {
                                sec(i + 1, i + 2)
                            };
                            let next = (sec(i, i + 1) + right) * 0.5;
                            let args = [
                                strikes[i],
                                strikes[i + 1],
                                calls[i],
                                calls[i + 1],
                                slope,
                                next,
                            ];
                            let fit = interior(args, put(strikes[i].val()))
                                .map_err(fail)?
                                .ok_or(Retry::Remove(i + 1))?;
                            pieces[i - l + 1] = Some(fit);
                            slope = next;
                        }
                    } else {
                        slope = -digital(strikes[r] - config.gap * 0.5).map_err(Retry::Failure)?;
                    }
                    if !slope.all_lanes_finite() {
                        return Err(fail(KahaleError::InvalidInput("nonfinite right slope")));
                    }
                    let (k, c) = (strikes[r], calls[r]);
                    let right = if config.exponential_right_wing {
                        if !(c.val() > 0. && slope.val() < 0.) {
                            return Err(Retry::Right);
                        }
                        let alpha = -slope / c;
                        if !alpha.all_lanes_finite() {
                            return Err(Retry::Right);
                        }
                        Piece::Exponential { k, c, alpha }
                    } else {
                        wing(k, c, slope, None).map_err(fail)?.ok_or(Retry::Right)?
                    };
                    pieces[r - l + 1] = Some(right);
                    Ok(pieces)
                });
                match attempt {
                    Ok(pieces) => {
                        return Ok(Self {
                            strikes: strikes.iter().map(|x| x.val()).collect(),
                            calls: calls.iter().map(|x| x.val()).collect(),
                            left: l,
                            right: r,
                            pieces,
                        });
                    }
                    Err(Retry::Left) => {
                        l += 1;
                        if l >= r {
                            return Err(KahaleError::LeftExtrapolationFailed.into());
                        }
                    }
                    Err(Retry::Right) => r -= 1,
                    Err(Retry::Remove(i)) => {
                        strikes.remove(i);
                        calls.remove(i);
                        r -= 1;
                    }
                    Err(Retry::Failure(e)) => return Err(e),
                }
            }
            Err(KahaleError::RightExtrapolationFailed.into())
        })
    }

    /// Convert frozen fitted coefficients for pricing or differentiation.
    pub fn map<U: Real>(&self, convert: impl Fn(T) -> U + Copy) -> KahaleInterpolation<U> {
        KahaleInterpolation {
            strikes: self.strikes.clone(),
            calls: self.calls.clone(),
            left: self.left,
            right: self.right,
            pieces: self
                .pieces
                .iter()
                .map(|p| p.map(|piece| piece.map(convert)))
                .collect(),
        }
    }

    fn piece(&self, x: f64) -> Option<Piece<T>> {
        let seg = self.strikes[self.left..=self.right].partition_point(|&k| k <= x);
        self.pieces[seg]
    }

    /// Return the fitted undiscounted price at positive shifted strike
    /// or `None` if the original source smile supplies this interval.
    pub fn price(&self, strike: T, forward: T, call: bool) -> Option<T> {
        self.piece(strike.val())
            .map(|p| p.price(strike, forward, call))
    }
}
impl KahaleInterpolation<f64> {
    pub(super) fn price_ad<T: Real>(&self, x: T, f: f64, call: bool) -> Option<T> {
        let piece = self.piece(x.val())?;
        // A frozen fit has exact first and second strike derivatives.
        // Use them before squaring a width outside the scalar range.
        if x.has_nonzero_derivative_lanes()
            && T::derivative_order() <= 2
            && let Piece::Interior {
                shape: Some((_, s)),
                ..
            } = piece
            && !(x.val() * s).powi(2).is_normal()
        {
            let density = piece.density(x.val());
            if density.is_normal() {
                let delta = piece.digital(x.val(), call);
                return Some(T::lift_jet2_fn(
                    &[x],
                    piece.price(x.val(), f, call),
                    |_| ScaledJetCoeff::from_f64(if call { -delta } else { delta }),
                    |_, _| ScaledJetCoeff::from_f64(density),
                ));
            }
        }
        Some(piece.map(T::from_f64).price(x, T::from_f64(f), call))
    }
    pub(super) fn digital(&self, x: f64, call: bool) -> Option<f64> {
        self.piece(x).map(|p| p.digital(x, call))
    }
    pub(super) fn density<T: Real>(&self, x: T) -> Option<T> {
        self.piece(x.val()).map(|p| p.map(T::from_f64).density(x))
    }
}
