//! The four quadrant probabilities a,b,c,d solve ad = θbc. Keep small
//! off-diagonal cells themselves, not differences of a rounded joint CDF.
use super::{PlackettCopula, check_param_range, check_unit_prob, clamp_prob_closed};
use crate::MathError;
use crate::copula_tangent::tangent_lift;
use ql_ad::{Real, ScaledJetCoeff as Coeff};

type W = Coeff;
fn w(x: f64) -> W {
    Coeff::from_f64(x)
}

// Direct unscaled square root in the body; no extended arithmetic or
// multiple square roots are needed for a scalar price in this range.
fn body(u: f64, v: f64, t: f64, p: f64, conditional: bool) -> Option<f64> {
    if t == 1. {
        return Some(if conditional { v } else { u * v });
    }
    if !(1e-8..=1e8).contains(&t) || u.min(v) < 1e-80 {
        return None;
    }
    let uv = u * (1. - u);
    let vv = v * (1. - v);
    let d = u - v;
    let td = t * d;
    let r = (td * td + p * p + 2. * t * (uv + vv)).sqrt();
    Some(if conditional {
        let a = if (0.5..2.).contains(&t) {
            (t - 1.) * d + (1. - 2. * v)
        } else {
            t * d + p
        };
        let tail = (2. * t * vv) / (r * (r + a.abs()));
        if a >= 0. { tail } else { 1. - tail }
    } else if u == 1. || v == 1. {
        u.min(v)
    } else {
        let s = t * (u + v) + p;
        let a = if s >= 0. {
            2. * t * u * v / (s + r)
        } else {
            (r - s) / (2. * (1. - t))
        };
        a.clamp((-p).max(0.), u.min(v))
    })
}

struct Geometry {
    u: f64,
    v: f64,
    t: f64,
    p: f64,
    d: f64,
    k: f64,
    h: f64,
    a: f64,
    z: f64,
    r: f64,
}
impl Geometry {
    fn new(u: f64, v: f64, t: f64, p: f64) -> Self {
        let d = u - v;
        let k = t.sqrt();
        let h = 1. / k;
        let e = (t - 1.) / k;
        let (a, z) = if (0.5..2.).contains(&t) {
            (
                e.mul_add(d, h * (1. - 2. * v)),
                (-e).mul_add(d, h * (1. - 2. * u)),
            )
        } else {
            (k.mul_add(d, h * p), (-k).mul_add(d, h * p))
        };
        let r = a.hypot(2. * v.sqrt() * (1. - v).sqrt()); // √discriminant / √θ
        Self {
            u,
            v,
            t,
            p,
            d,
            k,
            h,
            a,
            z,
            r,
        }
    }
    fn cell(&self, u: f64, v: f64, p: f64, k: f64, h: f64) -> W {
        let s = k.mul_add(u + v, h * p);
        if s >= 0. {
            (w(2. * k) * u * v) / (s + self.r)
        } else {
            w(self.r - s) / (2. * (h - k))
        }
    }
    fn mass(&self) -> f64 {
        let Self { u, v, k, h, p, .. } = *self;
        if u == 1. || v == 1. {
            return u.min(v);
        }
        self.cell(u, v, p, k, h)
            .to_f64()
            .clamp((-p).max(0.), u.min(v))
    }
    // (1−A/R)/2, rationalized on its small side: R²−A²=4v(1−v).
    fn conditional(&self, v: f64, a: f64) -> W {
        let q = w(v) * (1. - v) / self.r / self.r * (2. / (1. + a.abs() / self.r));
        if a >= 0. { q } else { w(1.) - q }
    }
}

impl Geometry {
    fn jet<T: Real>(&self, args: [T; 3], value: f64, conditional: bool) -> T {
        let Self {
            u,
            v,
            t,
            d,
            k,
            h,
            a,
            z,
            r,
            ..
        } = *self;
        let uu = w(u);
        let vv0 = w(v);
        let ub = w(1.) - uu;
        let vb = w(1.) - vv0;
        let uv = uu * ub;
        let vv = vv0 * vb;
        let l = uu * vb + vv0 * ub;
        let gap = if u.max(v) >= 0.5 {
            (w(1.) - w(u.max(v))) - w(u.min(v))
        } else {
            (w(0.5) - uu) + (w(0.5) - vv0)
        };
        let dd = uu - vv0;
        let eta = w(t) - w(1.);
        let td = dd * t;
        let az = gap + td;
        let bz = gap - td;
        let den = gap * gap + (uv + vv) * t * 2. + td * td;
        let ir = w(1.) / k / r;
        let ir3 = ir * ir * ir;
        let ir5 = ir3 * ir * ir;
        let n = -vv * eta * t * 2.;
        let m = (uu * vv0 + ub * vb + l * t) * t;
        let b = vv * bz;
        let du = eta * az;
        let dv = eta * bz;
        let dt = uv + vv + dd * td;
        // If a gradient is B/D^(3/2), its derivative is
        // (B' D − 3 B D'/2)/D^(5/2). Contract the numerator before rounding.
        let hess = |prime: W, base: W, cut: W| (prime * den - base * cut * 3.) * ir5;
        let (mut g, mut hh);
        if conditional {
            g = [n * ir3, m * ir3, b * ir3];
            hh = [
                -n * du * 3. * ir5,
                hess(eta * t * (1. - 2. * v), m, du),
                hess(-vv * (w(t) + w(1.)), b, du),
                hess(eta * t * (1. - 2. * u), m, dv),
                hess(bz * (1. - 2. * v) + vv * eta, b, dv),
                hess(-vv * dd, b, dt),
            ];
        } else {
            let x = self.cell(u, 1. - v, -d, h, k);
            let y = self.cell(1. - u, v, d, h, k);
            let ct = x * y * ir;
            g = [self.conditional(v, a), self.conditional(u, z), ct];
            hh = [
                n * ir3,
                m * ir3,
                b * ir3,
                -uv * eta * t * 2. * ir3,
                uv * az * ir3,
                ct * (-2.) * ((x + y) - ct * eta) * ir,
            ];
        }
        if t == 1. {
            if conditional {
                g = [w(0.), w(1.), vv * (1. - 2. * u)];
                hh = [
                    w(0.),
                    w(0.),
                    vv * (-2.),
                    w(0.),
                    w(1. - 2. * u) * (1. - 2. * v),
                    vv * (-2.) * (l * (1. - 2. * u) + uv * (1. - 2. * v)),
                ];
            } else {
                let ct = uv * vv;
                g = [w(v), w(u), ct];
                hh = [
                    w(0.),
                    w(1.),
                    vv * (1. - 2. * u),
                    w(0.),
                    uv * (1. - 2. * v),
                    ct * l * (-2.),
                ];
            }
        }
        let sig = if t > 1. { 1. } else { -1. };
        let (slope, offset, sign_mass) = if sig > 0. {
            (dd, w(1.), w(1.))
        } else {
            (gap, w(-t), w(t))
        };
        let nt = (offset + eta * slope * (1. - 2. * v)) * t;
        let d_t = eta * 2. * if sig > 0. { gap } else { td };
        let (gt, htt, hut, hvt, httheta) = if conditional {
            let mut hvt = hess(-eta * (w(1. - 2. * v) + slope * 2.) * t, nt, dv);
            if sig < 0. && (u.max(v) < 0.01 || u.min(v) > 0.99) {
                // The normal/tangent cross vanishes exactly at the equal
                // corners. Remove its common constant before summation.
                let (u, v, dd, gap, bz, sign) = if u.max(v) < 0.01 {
                    (uu, vv0, dd, gap, bz, 1.)
                } else {
                    (ub, vb, -dd, -gap, -bz, -1.)
                };
                let dm = eta * (l * 2. + eta * dd * dd);
                let j = -eta * (u + v + v * gap * 2.);
                let num = (w(4.) + eta * 3.) * dd + (w(3.) - u * 2. - v * 4.) * dm + j * bz * 3.;
                hvt = -eta * t * num * ir5 * sign;
            }
            (
                nt * ir3,
                hess(-eta * slope * t * (2. * sig), nt, d_t),
                hess(eta * t * (sig * (1. - 2. * v)), nt, du),
                hvt,
                hess(bz * (sig * (1. - 2. * v)) - vv * sign_mass * 2., b, d_t),
            )
        } else {
            (
                if sig > 0. { g[0] + g[1] } else { -td * ir },
                (offset + eta * slope * slope) * 2. * t * ir3,
                nt * ir3,
                if sig > 0. {
                    (w(1.) - eta * dd * (1. - 2. * u)) * t * ir3
                } else {
                    (w(t) - eta * gap * (1. - 2. * u)) * t * ir3
                },
                if sig > 0. {
                    (uv + vv + dd * td) * gap * ir3
                } else {
                    -((uv + vv) * t + gap * gap) * dd * ir3
                },
            )
        };
        tangent_lift(args, value, g, hh, sig, [gt, htt, hut, hvt, httheta])
    }
}

fn undefined<T: Real>(x: T, checked: bool) -> Result<T, MathError> {
    if !x.has_nonzero_derivative_lanes() {
        return Ok(T::zero());
    }
    if checked {
        return Err(MathError::Singular);
    }
    Ok((T::one() + (x - x.val())).powf(f64::NAN) - T::one())
}

// Keep the discriminant in units of its largest factor, including when
// the probabilities and inverse odds are both smaller than √MIN_POSITIVE.
fn nested<T: Real>([u, v, t]: [T; 3], conditional: bool) -> T {
    let one = T::one();
    let p = -crate::copulas::support_gap(u, v);
    let d = u - v;
    let variance = u.val() * (1. - u.val()) + v.val() * (1. - v.val());
    let span = p
        .val()
        .abs()
        .max((t.val() * d.val()).abs())
        .max(t.val().sqrt() * variance.sqrt());
    // Carry the 1/θ scale inside the root until its square approaches
    // underflow. This keeps high derivatives of the root representable.
    let centered = (t.val() < 0.5 && p.val().abs() <= 0.5 * span)
        || (t.val() > 2.
            && (t.val() * d.val()).abs() <= 0.5 * span
            && t.val() * u.val().max(v.val()) >= 0.25);
    let scale = if centered {
        t.val().max(1.).min(span / f64::MIN_POSITIVE.sqrt())
    } else {
        span
    };
    let k = w(1.) / scale;
    let k2 = k * k;
    let r = T::sum_products(&[
        (k2, [p, p, one, one]),
        (k2, [t, t, d, d]),
        (k2 * 2., [t, u, one - u, one]),
        (k2 * 2., [t, v, one - v, one]),
    ])
    .sqrt();
    if conditional {
        let angle = T::sum_products(&[(k, [p, one]), (k, [t, d])]);
        let z = angle / r;
        if z.val().abs() <= 0.5 {
            return (one - z) * 0.5;
        }
        let tail = T::sum_products(&[(k2 * 2., [t, v, one - v])]) / (r * (r + angle.abs()));
        return if angle.val() > 0. { tail } else { one - tail };
    }
    // Near the diagonal the linear part (u+v)/2 is exact. Separate it
    // from the square root to retain zero odd partials at the center.
    if centered {
        let e = t - 1.;
        return (u + v) * 0.5 + (one / e - r * (T::from_f64(scale) / e)) * 0.5;
    }
    // Rationalize the small cell. Reflect just one margin under strong
    // dependence so both the margin gap and the off-diagonal mass survive.
    let cell = |a: T, b: T, gap: T, weight: T, other: T| {
        let s = T::sum_products(&[(k, [gap, other]), (k, [weight, a]), (k, [weight, b])]);
        T::sum_products(&[(k * 2., [weight, a, b])]) / (r + s)
    };
    if t.val() * u.val().max(v.val()) > 1. {
        let (lo, hi) = if u.val() <= v.val() { (u, v) } else { (v, u) };
        lo - cell(lo, one - hi, hi - lo, one, t)
    } else if p.val() >= 0. {
        cell(u, v, p, t, one)
    } else {
        cell(one - u, one - v, -p, t, one) - p
    }
}

// Right Taylor expansion of the odds equation off its θ=0 support.
fn zero_odds<T: Real>(
    [u, v, t]: [T; 3],
    p: f64,
    conditional: bool,
    checked: bool,
) -> Result<T, MathError> {
    let (a, b) = (u.val(), v.val());
    if p == 0. {
        if !conditional {
            for (x, y) in [(u, v), (v, u)] {
                if !x.has_nonzero_derivative_lanes()
                    && (!y.has_nonzero_derivative_lanes() || (y.val() > 0. && y.val() < 1.))
                {
                    if x.val() == 0. {
                        return Ok(T::zero());
                    }
                    if x.val() == 1. {
                        return Ok(y);
                    }
                }
            }
        } else if b == 1. && !v.has_nonzero_derivative_lanes() {
            return Ok(T::one() + undefined(u, checked)?);
        }
        let c = if conditional { T::one() } else { T::zero() };
        return Ok(c + undefined(u + v, checked)? + undefined(t, checked)?);
    }
    let val = if conditional {
        f64::from(p < 0.)
    } else {
        (-p).max(0.)
    };
    if ![u, v, t].iter().any(Real::has_nonzero_derivative_lanes) {
        return Ok(T::from_f64(val));
    }
    if T::derivative_order() > 2 {
        return Ok(crate::copulas::at_value(
            val,
            nested([u, v, t], conditional),
        ));
    }
    let s = f64::from(p < 0.);
    let ir = w(1.) / p.abs();
    let ir3 = ir * ir * ir;
    let uv = w(a) * (1. - a);
    let vv = w(b) * (1. - b);
    let z = w(0.);
    let vt = vv * p * ir3;
    let (g, hh) = if conditional {
        (
            [z, z, vt],
            [
                z,
                z,
                vv * 2. * ir3,
                z,
                (w(1. - 2. * b) * p + vv * 2.) * ir3,
                -vv * (w(a - b) + (uv + vv) * 3. / p) * ir3,
            ],
        )
    } else {
        let (x, y) = if p > 0. { (a, b) } else { (1. - b, 1. - a) };
        let ct = w(x) * y * ir;
        (
            [w(s), w(s), ct],
            [
                z,
                z,
                vt,
                z,
                uv * p * ir3,
                ct * (-2.) * (ct + w(x) + w(y)) * ir,
            ],
        )
    };
    let tangent_theta = if conditional {
        w(2. * b - 1.) * p * ir3
    } else {
        w(b - a) * ir
    };
    Ok(tangent_lift(
        [u, v, t],
        val,
        g,
        hh,
        -1.,
        [z, z, z, z, tangent_theta],
    ))
}

impl<T: Real> PlackettCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        self.eval(u, v, false, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    /// Reject invalid inputs, undefined boundary risk and non-finite forward
    /// jets. On a reverse tape the realized risk is evaluated at extraction.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, false, true))
    }
    /// P(V≤v | U=u), continuously extended to marginal edges at positive
    /// odds; at zero odds its atom at v=1−u is included.
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.eval(u, v, true, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, true, true))
    }
    fn eval(&self, mut u: T, mut v: T, h: bool, checked: bool) -> Result<T, MathError> {
        let t = self.theta;
        check_param_range(t, 0., f64::INFINITY)?;
        if checked {
            check_unit_prob(u, v)?;
        } else {
            u = clamp_prob_closed(u).ok_or(MathError::NonFiniteEvaluation)?;
            v = clamp_prob_closed(v).ok_or(MathError::NonFiniteEvaluation)?;
        }
        let p = -crate::copulas::support_gap(u.val(), v.val());
        let args = [u, v, t];
        let out = if t.val() == 0. {
            zero_odds(args, p, h, checked)?
        } else if t.val() == 1. && !t.has_nonzero_derivative_lanes() {
            if h { v } else { u * v }
        } else {
            let val = body(u.val(), v.val(), t.val(), p, h);
            let active = args.iter().any(Real::has_nonzero_derivative_lanes);
            if let Some(value) = val
                && !active
            {
                return Ok(T::from_f64(value));
            }
            let geo = Geometry::new(u.val(), v.val(), t.val(), p);
            let val = val.unwrap_or_else(|| {
                if h {
                    geo.conditional(v.val(), geo.a).to_f64()
                } else {
                    geo.mass()
                }
            });
            if active && T::derivative_order() > 2 {
                crate::copulas::at_value(val, nested(args, h))
            } else if active {
                geo.jet(args, val, h)
            } else {
                T::from_f64(val)
            }
        };
        if checked && !out.all_lanes_finite() {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(out)
        }
    }
}
