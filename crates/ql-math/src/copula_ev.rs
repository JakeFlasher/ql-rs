//! Compensated marginal geometry for bivariate extreme-value copulas.
pub(crate) use crate::scaled_math::scaled_ln_1p as wide_log1p;
use crate::{MathError, scaled_math::scaled_ln as dd_log_coeff};
use ql_ad::{Real, ScaledJetCoeff as W};
#[derive(Clone, Copy)]
pub(crate) struct EvMargins {
    pub(crate) u: f64,
    pub(crate) v: f64,
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) dx: f64,
    pub(crate) d: f64,
}
impl EvMargins {
    pub(crate) fn new(p: f64, q: f64, upper: bool) -> Self {
        let (u, v, x, y) = if upper {
            (1. - p, 1. - q, -(-p).ln_1p(), -(-q).ln_1p())
        } else {
            (p, q, -p.ln(), -q.ln())
        };
        let (dx, d) = if (x - y).abs() < 0.5 * y.min(x) {
            // log x−log y may disappear in two separately rounded log marks.
            let gap = if upper { p - q } else { q - p };
            let dx = if gap.abs() < 0.5 * u {
                (gap / u).ln_1p()
            } else if (v / u).is_normal() {
                (v / u).ln()
            } else {
                v.ln() - u.ln()
            };
            (dx, (dx / y).ln_1p())
        } else {
            let r = x / y;
            (
                x - y,
                if r.is_normal() {
                    r.ln()
                } else {
                    x.ln() - y.ln()
                },
            )
        };
        Self { u, v, x, y, dx, d }
    }
}
fn log1pmx(r: f64) -> f64 {
    if r.abs() > 0.01 {
        return r.ln_1p() - r;
    }
    let mut p = -1. / 12.;
    for i in (2..12).rev() {
        p = if i % 2 == 0 { -1. } else { 1. } / i as f64 + r * p;
    }
    r * r * p
}

// x−1 at the stationary point of −u log u.
pub(crate) fn centered_log(z: f64, a: f64) -> f64 {
    if (z - 1.).abs() < 0.06 {
        let ie = 0.36787944117144233;
        -(((a - ie) + 1.2428753672788363e-17) / ie).ln_1p()
    } else {
        z - 1.
    }
}
// First and second common-direction differentials of log(x/y).
pub(crate) fn directional_geometry(
    dx: f64,
    d: f64,
    y: f64,
    xm: f64,
    ym: f64,
    ku: W,
    kv: W,
) -> (W, W) {
    let ratio = dx / y;
    let dklog = if ratio.abs() < 0.125 {
        log1pmx(ratio) - ratio * ym
    } else {
        d - dx
    };
    if dklog.abs() < 0.125 {
        (
            ku * dklog.exp_m1(),
            ku * ku * (W::from_f64(dx) - W::from_f64(ym) * (2. * dklog).exp_m1()),
        )
    } else {
        (kv - ku, ku * ku * xm - kv * kv * ym)
    }
}

pub(crate) fn independent<T: Real>(p: T, q: T, mode: Mode) -> T {
    if mode == Mode::Conditional {
        return q;
    }
    T::lift_jet2_fn(
        &[p, q],
        p.val() * q.val(),
        |i| W::from_f64(if i == 0 { q.val() } else { p.val() }),
        |i, j| W::from_f64(f64::from(i != j)),
    )
}
pub(crate) fn marker<T: Real>(x: T, checked: bool) -> Result<T, MathError> {
    if !x.has_nonzero_derivative_lanes() {
        Ok(T::zero())
    } else if checked {
        Err(MathError::Singular)
    } else {
        Ok((T::one() + (x - x.val())).powf(f64::NAN) - T::one())
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Joint,
    Conditional,
    Exceedance,
}
/// Resolve constrained endpoints and fixed-parameter independence after
/// the caller has checked its model's admissible parameter and margins.
pub(crate) fn boundary<T: Real>(
    p: T,
    q: T,
    t: T,
    independent_theta: f64,
    mode: Mode,
    checked: bool,
) -> Result<Option<T>, MathError> {
    let (u, v) = (p.val(), q.val());
    let (ea, eb) = (u == 0. || u == 1., v == 0. || v == 1.);
    if checked && mode == Mode::Conditional && ea {
        return Err(MathError::NotBracketed);
    }
    let out = if t.val() == independent_theta && !t.has_nonzero_derivative_lanes() {
        independent(p, q, mode)
    } else if ea || eb {
        if mode == Mode::Conditional {
            if eb {
                T::from_f64(v) + marker(q, checked)?
            } else {
                (if t.val() == independent_theta {
                    q + marker(t, checked)?
                } else {
                    T::from_f64(f64::from(u == 0.))
                }) + marker(p, checked)?
            }
        } else {
            for (x, a) in [(p, q), (q, p)] {
                if !x.has_nonzero_derivative_lanes()
                    && (!a.has_nonzero_derivative_lanes() || (a.val() > 0. && a.val() < 1.))
                {
                    if x.val() == 0. {
                        return Ok(Some(T::zero()));
                    }
                    if x.val() == 1. {
                        return Ok(Some(a));
                    }
                }
            }
            let c = if u == 0. || v == 0. {
                T::zero()
            } else if u == 1. {
                q
            } else {
                p
            };
            c + if ea { marker(p, checked)? } else { T::zero() }
                + if eb { marker(q, checked)? } else { T::zero() }
        }
    } else {
        return Ok(None);
    };
    Ok(Some(out))
}

// 1−exp(−x), preserving the scale of vanishing scores.
pub(crate) fn loss(x: W) -> W {
    let y = x.to_f64();
    if y.abs() < 1e-8 {
        x * (1. - 0.5 * y)
    } else if y > 0.69 {
        W::from_f64(1.) - W::from_log_product(1., -y)
    } else {
        W::from_f64(-(-y).exp_m1())
    }
}
pub(crate) fn decay(x: W) -> W {
    let y = x.to_f64();
    if y < 0.125 {
        W::from_f64(1.) - loss(x)
    } else {
        W::from_log_product(1., -y)
    }
}

fn contact_logs(p: f64, q: f64, upper: bool, d: f64) -> [W; 3] {
    let w = W::from_f64;
    let mark = |p: f64| {
        let u = if upper { w(1.) - w(p) } else { w(p) };
        let x = if upper && p < 0.125 {
            -wide_log1p(w(-p))
        } else {
            -dd_log_coeff(u)
        };
        (u, x)
    };
    let (u, x) = mark(p);
    let (v, y) = mark(q);
    let ratio = if d.abs() < 0.125 {
        let gap = if upper { w(p) - w(q) } else { w(q) - w(p) };
        let inc = gap / u;
        let dx = if inc.to_f64().abs() < 0.125 {
            wide_log1p(inc)
        } else {
            dd_log_coeff(v / u)
        };
        wide_log1p(dx / y)
    } else {
        dd_log_coeff(x / y)
    };
    [x, y, ratio]
}

pub(crate) fn contact_ratio(p: f64, q: f64, upper: bool, d: f64) -> W {
    contact_logs(p, q, upper, d)[2]
}

// Power mean without the 1/2 normalization. The weights and entropy
// refer to powers of exponent sign*t, either logistic family.
struct LogisticNorm {
    power: W,
    wx: W,
    wy: W,
    entropy: W,
    shift: W,
}
impl LogisticNorm {
    fn new(x: W, y: W, d: W, t: f64, sign: f64) -> Self {
        use crate::scaled_math::scaled_exp;
        let one = W::from_f64(1.);
        let first = d.hi * sign > 0.;
        let angle = if d.hi > 0. { d } else { -d };
        let odds = scaled_exp(-angle * t);
        let small = odds / (one + odds);
        let shift = wide_log1p(odds) / t;
        let power = if first { x } else { y } * scaled_exp(shift * sign);
        let entropy = shift + small * angle;
        let (wx, wy) = if first {
            (one - small, small)
        } else {
            (small, one - small)
        };
        Self {
            power,
            wx,
            wy,
            entropy,
            shift,
        }
    }
}

// A theta slope can vanish away from a parameter boundary. Recover
// the actual binary margin displacements and entropy before cancellation.
pub(crate) fn logistic_scores<const NEGATIVE: bool>(
    p: f64,
    q: f64,
    upper: bool,
    d: f64,
    t: f64,
) -> (W, W) {
    let [x, y, d] = contact_logs(p, q, upper, d);
    let LogisticNorm {
        power,
        wx,
        wy,
        entropy,
        ..
    } = LogisticNorm::new(x, y, d, t, if NEGATIVE { -1. } else { 1. });
    let j = entropy / t;
    let one = W::from_f64(1.);
    if NEGATIVE {
        let cross = wx * wy * d;
        (
            power / x * (j * (x - (one + power) * wx) + cross),
            power / y * (j * (y - (one + power) * wy) - cross),
        )
    } else {
        let radial = (power - one) * j;
        (radial + wy * d, radial - wx * d)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Family {
    Logistic,
    NegativeLogistic,
    HuslerReiss(W),
}

impl Family {
    // L is the stable tail dependence function. Compute L−max(x,y)
    // directly so the correction survives near complete dependence.
    fn nested<T: Real>(self, [p, q, t]: [T; 3], mode: Mode) -> T {
        let upper = mode == Mode::Exceedance;
        let mark = |a: T| if upper { -(-a).ln_1p() } else { -a.ln() };
        let (x, y) = (mark(p), mark(q));
        let margins = EvMargins::new(p.val(), q.val(), upper);
        let first = margins.d >= 0.;
        let (big, small, lo, hi) = if first { (x, y, p, q) } else { (y, x, q, p) };
        let d = crate::copulas::at_value(margins.d, crate::scaled_math::log_ratio(x, y));
        let delta = if first { d } else { -d };
        // Near independence carry L−(x+y). In particular all pure
        // margin corrections vanish identically at the logistic boundary.
        let independent = |extra: T, slope: T| match mode {
            Mode::Joint => p * q * (-extra).exp(),
            Mode::Conditional => q * (-extra).exp() * slope,
            Mode::Exceedance => p * q + (T::one() - p) * (T::one() - q) * (-extra).exp_m1(),
        };
        let (excess, slope) = match self {
            Self::Logistic if t.val() <= 1.25 => {
                let a = t - 1.;
                let log_p = -(-delta).exp().ln_1p();
                let log_q = log_p - delta;
                let norm = x + y;
                let shift = ((big / norm) * (a * log_p).exp_m1()
                    + (small / norm) * (a * log_q).exp_m1())
                .ln_1p()
                    / t;
                let angle = if first { log_p } else { log_q };
                return independent(norm * shift.exp_m1(), (a * (angle - shift)).exp());
            }
            Self::HuslerReiss(_) if t.val() <= 0.5 => {
                let k = T::one() / t;
                let z = d * (t * 0.5);
                return independent(
                    -x * (-k - z).norm_cdf() - y * (z - k).norm_cdf(),
                    (k + z).norm_cdf(),
                );
            }
            Self::Logistic | Self::NegativeLogistic => {
                let near = t.val() * delta.val() <= 0.5;
                let shift = if near {
                    // Center the power mean so odd angular derivatives vanish at equality.
                    crate::copulas::log_cosh_scaled(t * (delta * 0.5), t) - delta * 0.5
                } else {
                    (-t * delta).exp().ln_1p() / t
                };
                if matches!(self, Self::Logistic) {
                    let angular = if first { T::zero() } else { d };
                    let slope = if near {
                        (shift - angular).exp() * (T::one() + (t * (d * 0.5)).tanh()) * 0.5
                    } else {
                        ((t - 1.) * (angular - shift)).exp()
                    };
                    (big * shift.exp_m1(), slope)
                } else {
                    let angular = if first { d } else { T::zero() };
                    let slope = if near {
                        T::one()
                            - (T::one() - (t * (d * 0.5)).tanh()) * 0.5 * (-shift - angular).exp()
                    } else {
                        -(-(t + 1.) * (angular + shift)).exp_m1()
                    };
                    if t.val() <= 0.5 {
                        return independent(-small * (-shift).exp(), slope);
                    }
                    (-small * (-shift).exp_m1(), slope)
                }
            }
            Self::HuslerReiss(_) => {
                let k = T::one() / t;
                let z = delta * (t * 0.5);
                let band = if z.val() == 0. {
                    // Φ(k+z)+Φ(k−z)−1 contains only even powers of z.
                    // Contract k before a large z seed reaches order n.
                    let (mut prev, mut term) = (T::one(), k * z);
                    let mut sum = T::zero();
                    for j in 2..=T::derivative_order() {
                        if j % 2 == 0 {
                            sum += term * z / j as f64;
                        }
                        if j < T::derivative_order() {
                            let next = (term * (k * z) - prev * (z * z)) / j as f64;
                            prev = term;
                            term = next;
                        }
                    }
                    (k * std::f64::consts::FRAC_1_SQRT_2).erf() - k.norm_pdf() * sum * 2.
                } else {
                    crate::normal_cdf_increment(-z - k, k * 2.)
                };
                let excess = small * band - (big - small) * (-z - k).norm_cdf();
                (excess, (k + d * (t * 0.5)).norm_cdf())
            }
        };
        match mode {
            Mode::Joint => lo * (-excess).exp(),
            Mode::Exceedance => hi + (T::one() - lo) * (-excess).exp_m1(),
            Mode::Conditional => {
                let diff = if first { T::zero() } else { big - small };
                (-(excess + diff)).exp() * slope
            }
        }
    }

    // At equal margins C(u,u)=u^(1+b). D=-theta b', E=theta² b''-2D.
    // Keep b-D directly. This expansion is used only for theta >= 64.
    fn diagonal(self, t: f64) -> [W; 4] {
        let w = W::from_f64;
        let one = w(1.);
        let k = one / t;
        if matches!(self, Self::HuslerReiss(_)) {
            let k2 = k * k;
            let d =
                k * (2. / std::f64::consts::PI).sqrt() * crate::scaled_math::scaled_exp(-k2 * 0.5);
            let delta = d
                * (1..=6)
                    .rev()
                    .fold(W::ZERO, |r, n| k2 * (one + r) / f64::from(2 * n + 1));
            [d + delta, d, delta, -d * k2]
        } else {
            let a = k * std::f64::consts::LN_2;
            let z = if matches!(self, Self::Logistic) {
                a
            } else {
                -a
            };
            let d = a * crate::scaled_math::scaled_exp(z);
            let mut term = one;
            let mut sum = w(0.5);
            for n in 1..=9 {
                term = term * z / f64::from(n);
                sum = sum + term / f64::from(n + 2);
            }
            let delta = -a * z * sum;
            [d + delta, d, delta, d * z]
        }
    }

    // D=-t L_t, M=L_x+L_y-1, y D_y=mu D+K d,
    // t² L_tt=2D+E+K d², -xy L_xy=K-extra.
    fn angular(self, x: W, y: W, d: W, t: f64, td: W) -> (W, W, W, W, W, W) {
        use crate::scaled_math::{scaled_exp_m1, scaled_sqrt};
        let w = W::from_f64;
        let one = w(1.);
        if let Self::HuslerReiss(mass) = self {
            // Center the small normal band at its density.
            let mass = if t > 1e4 && d.to_f64().abs() < 1e-4 {
                td / scaled_sqrt(x * y) * (one + one / t / t / 3. + d * d / 24.)
            } else {
                mass
            };
            return (mass, w(0.5), td, td * t * t * 0.25, -td / t / t, W::ZERO);
        }
        let sign = if matches!(self, Self::Logistic) {
            1.
        } else {
            -1.
        };
        let LogisticNorm {
            power,
            wx,
            wy,
            entropy,
            shift,
        } = LogisticNorm::new(x, y, d, t, sign);
        let (sx, sy) = if d.hi * sign > 0. {
            (shift, shift + d * sign)
        } else {
            (shift - d * sign, shift)
        };
        let mass = (wx * scaled_exp_m1(sx * sign) + wy * scaled_exp_m1(sy * sign)) * sign;
        let td = power * entropy;
        let k = power * wx * wy;
        (mass, wy, td, k * t, td * entropy * sign, k * sign)
    }

    pub(crate) fn lift<T: Real>(
        self,
        args: [T; 3],
        value: f64,
        mode: Mode,
        mut g: [W; 3],
        h: [W; 6],
        mut tang: [W; 5],
    ) -> T {
        if T::derivative_order() > 2 {
            return crate::copulas::at_value(value, self.nested(args, mode));
        }
        let [p, q, t] = args.map(|v| v.val());
        if t >= 64.
            && args[2].has_nonzero_derivative_lanes()
            && (args[0].has_nonzero_derivative_lanes() || args[1].has_nonzero_derivative_lanes())
        {
            let w = W::from_f64;
            let one = w(1.);
            if mode == Mode::Conditional && p == q && p > 0.99 {
                let [b, d, _, _] = self.diagonal(t);
                let x = -wide_log1p(w(p - 1.));
                let half = crate::scaled_math::scaled_exp(-b * x) * 0.5;
                tang[0] = half * (one + b) * b / p;
                g[2] = -half * d / t * (one - (one + b) * x);
            } else if mode == Mode::Exceedance
                && T::needs_second_order()
                && p.max(q) < 0.01
                && (p - q).abs() < 0.125 * p
                && ((p - q) / p * t).abs() < 512.
            {
                let r = one - w(p);
                let curvature = if p == q {
                    let x = -wide_log1p(-w(p));
                    let [b, d, delta, e] = self.diagonal(t);
                    // w-log(1+w) and its remainder after the quadratic.
                    let z = w(p) / r;
                    let rem = z
                        * z
                        * z
                        * (3..=12)
                            .rev()
                            .fold(W::ZERO, |r, n| -one / f64::from(n) - z * r);
                    let gap = rem + z * z * 0.5;
                    let c = r * crate::scaled_math::scaled_exp(-b * x);
                    c * (delta * (one + delta) * z * z
                        + d * (rem * 2. + gap * ((one + b) * z * 2. - d * (x + z)))
                        - x * e)
                } else {
                    // L(x,y) is homogeneous. Along (dp,dq,dt)=(p,p,t)
                    // combine its angular terms before applying the large t².
                    let [x, y, d] = contact_logs(p, q, true, 0.);
                    let dk = crate::scaled_math::scaled_exp_m1(d - (x - y)) / r / x;
                    let pk = dk * p;
                    let c = r - w(q) + w(value);
                    let (mass, mu, dtheta, k, e, extra) = self.angular(x, y, d, t, g[2] * t / c);
                    let ly = (one - g[1]) * (one - w(q)) / c;
                    let lx = one + mass - ly;
                    let vi = one / (one - w(q));
                    let diff = vi - one / r;
                    let m = lx / r + ly * vi;
                    let a0 = mass * (lx / r / r + ly * vi * vi) - lx * ly * diff * diff;
                    let lag = (2..=10)
                        .rev()
                        .fold(W::ZERO, |r, n| x * (one + r) / f64::from(n));
                    c * (a0 * p * p + dtheta * 2. * (lag - m * p + mu * pk) + dtheta * dtheta - e
                        + extra * pk * pk
                        - k * (pk - d) * (pk - d))
                };
                return radial_lift(args, value, g, h, tang, curvature);
            }
        }
        crate::copula_tangent::tangent_lift(args, value, g, h, 1., tang)
    }
}

// Q is the second derivative along (p,p,t). Recover Htt via
// t² Htt = Q - p² H(1,1) - 2 p t (Hut+Hvt). Keep the products separate
// until composition so scaled marginal and parameter shocks can cancel.
fn radial_lift<T: Real>(args: [T; 3], value: f64, g: [W; 3], h: [W; 6], tang: [W; 5], q: W) -> T {
    let [u, v, t] = &args.map(|a| a - a.val());
    let a = args[0].val();
    let b = args[2].val();
    let p = &T::from_f64(a);
    let s = &T::from_f64(b);
    let one = &T::one();
    // Keep the smaller mixed partial directly. It can be nearly zero
    // at a displaced score even when the common derivative is large.
    let (i, j, mixed) = if h[2].is_zero() || (!h[4].is_zero() && h[2].exp2 <= h[4].exp2) {
        (u, v, h[2])
    } else {
        (v, u, h[4])
    };
    let angular = (tang[2] - tang[3]).scale_exp2(-2);
    let diag = (tang[1] / b / b).scale_exp2(-2);
    let cross = tang[4] / b;
    // A Dual2 may contain a large dense Hessian. Keep references here and
    // expand one product at a time into the contiguous input for sum_products.
    let terms: Vec<_> = [
        (W::from_f64(value), [one; 4]),
        (g[0], [u, one, one, one]),
        (g[1], [v, one, one, one]),
        (g[2], [t, one, one, one]),
        (-h[1].scale_exp2(-1), [u, u, one, one]),
        (h[1], [u, v, one, one]),
        (-h[1].scale_exp2(-1), [v, v, one, one]),
        (angular, [u, u, one, one]),
        (-angular, [v, v, one, one]),
        (mixed, [i, t, one, one]),
        (-mixed, [j, t, one, one]),
        (diag, [s, s, u, u]),
        (diag, [s, s, v, v]),
        (-diag.scale_exp2(1), [p, p, t, t]),
        (cross, [s, j, t, one]),
        (-cross, [p, t, t, one]),
        ((q / b / b).scale_exp2(-1), [t, t, one, one]),
    ]
    .into_iter()
    .map(|(w, xs)| (w, xs.map(|x| *x)))
    .collect();
    T::sum_products(&terms)
}
