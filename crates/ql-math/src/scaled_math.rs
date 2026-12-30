//! Scaled arithmetic for sensitive cash and probability differences.
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};
pub use ql_ad::{frexp_bits as frexp, scalbn_bits as scalbn};
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dd(pub(crate) f64, pub(crate) f64);

impl Dd {
    pub(crate) fn to_f64(self) -> f64 {
        self.0 + self.1
    }

    pub(crate) fn scaled(self) -> ScaledJetCoeff {
        ScaledJetCoeff::from_dd_exp2(self.0, self.1, 0)
    }
}

const DD_LN2: Dd = Dd(std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);

pub(crate) fn dd_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    let v = hi - a;
    Dd(hi, (a - (hi - v)) + (b - v))
}

fn dd_quick_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    Dd(hi, b - (hi - a))
}

fn dd_two_prod(a: f64, b: f64) -> Dd {
    let hi = a * b;
    Dd(hi, a.mul_add(b, -hi))
}

pub(crate) fn dd_add(a: Dd, b: Dd) -> Dd {
    let hi = dd_two_sum(a.0, b.0);
    let lo = dd_two_sum(a.1, b.1);
    let sum = dd_quick_two_sum(hi.0, hi.1 + lo.0);
    dd_quick_two_sum(sum.0, sum.1 + lo.1)
}

pub(crate) fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, Dd(-b.0, -b.1))
}

pub(crate) fn dd_add_f64(a: Dd, b: f64) -> Dd {
    dd_add(a, Dd(b, 0.0))
}

fn dd_sub_f64(a: Dd, b: f64) -> Dd {
    dd_add_f64(a, -b)
}

pub(crate) fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = dd_two_prod(a.0, b.0);
    dd_quick_two_sum(p.0, p.1 + a.0 * b.1 + a.1 * b.0 + a.1 * b.1)
}

pub(crate) fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    let p = dd_two_prod(a.0, b);
    dd_quick_two_sum(p.0, p.1 + a.1 * b)
}

pub(crate) fn dd_div(a: Dd, b: Dd) -> Dd {
    let q = a.0 / b.0;
    let r = dd_sub(a, dd_mul_f64(b, q));
    let q2 = r.0 / b.0;
    let r = dd_sub(r, dd_mul_f64(b, q2));
    dd_add_f64(dd_two_sum(q, q2), r.0 / b.0)
}

pub(crate) fn dd_div_f64(a: Dd, b: f64) -> Dd {
    dd_div(a, Dd(b, 0.0))
}

fn dd_ldexp(x: Dd, k: i32) -> Dd {
    dd_two_sum(scalbn(x.0, k), scalbn(x.1, k))
}

pub(crate) fn dd_exp_reduced(x: Dd) -> (Dd, i32) {
    let k = (x.0 * std::f64::consts::LOG2_E).round() as i32;
    let r = dd_sub(x, dd_mul_f64(DD_LN2, k as f64));
    // exp(r)-1 through degree 26, |r| <= ln(2)/2; no rounded 1/n! table.
    let mut p = Dd(1.0, 0.0);
    for n in (2..=26).rev() {
        p = dd_add_f64(dd_div_f64(dd_mul(r, p), n as f64), 1.0);
    }
    (dd_mul(r, p), k)
}

pub(crate) fn dd_expm1(x: Dd) -> Dd {
    if x.0 < -1075.0 * std::f64::consts::LN_2 {
        return Dd(-1.0, 0.0);
    }
    let (r, k) = dd_exp_reduced(x);
    if k == 0 {
        r
    } else {
        dd_sub_f64(dd_ldexp(dd_add_f64(r, 1.0), k), 1.0)
    }
}

pub(crate) fn dd_exp(x: Dd) -> Dd {
    if x.0 < -1075.0 * std::f64::consts::LN_2 {
        return Dd(0.0, 0.0);
    }
    let (r, k) = dd_exp_reduced(x);
    dd_ldexp(dd_add_f64(r, 1.0), k)
}

pub(crate) fn dd_ln_pos(x: Dd) -> Dd {
    let (x, offset) = if x.0 < f64::MIN_POSITIVE {
        (dd_ldexp(x, 54), -54)
    } else {
        (x, 0)
    };
    let mut k = ((x.0.to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let mut m = dd_ldexp(x, -k);
    if m.0 == 0.5 && m.1 <= 0.0 {
        m = dd_ldexp(m, 1);
        k -= 1;
    }
    // m in (1/2, 1]: m-1 is exact for scalar inputs, including near one.
    let d = dd_sub_f64(m, 1.0);
    let x0 = d.to_f64().ln_1p();
    let em1 = dd_expm1(Dd(x0, 0.0));
    let correction = dd_div(dd_sub(d, em1), dd_add_f64(em1, 1.0));
    let correction = dd_sub(correction, dd_mul_f64(dd_mul(correction, correction), 0.5));
    dd_add(
        dd_add_f64(correction, x0),
        dd_mul_f64(DD_LN2, (k + offset) as f64),
    )
}

/// Square root with an unbounded intermediate exponent and one Newton correction.
/// Like `f64::sqrt`, the result is NaN for negative values.
#[inline]
pub fn scaled_sqrt(x: ScaledJetCoeff) -> ScaledJetCoeff {
    if x.is_zero() || !x.hi.is_finite() || x.hi < 0. {
        return ScaledJetCoeff::from_f64(x.hi.sqrt());
    }
    let e = x.exp2.div_euclid(2);
    let z = ScaledJetCoeff {
        exp2: x.exp2.rem_euclid(2),
        ..x
    };
    let r = ScaledJetCoeff::from_f64(z.to_f64().sqrt());
    ((r + z / r) * 0.5).scale_exp2(e)
}

/// Euclidean norm retaining representable derivatives even when the sum of
/// squares overflows or underflows. The origin follows `Real::sqrt`.
pub fn hypot<T: Real>(x: T, y: T) -> T {
    let scale = x.val().abs().max(y.val().abs());
    if scale == 0. || (1e-50..=1e50).contains(&scale) || !scale.is_finite() {
        return (x * x + y * y).sqrt();
    }
    if T::has_nested_derivatives() {
        let (a, b) = (x / scale, y / scale);
        return (a * a + b * b).sqrt() * scale;
    }
    let [a, b] = [x, y].map(|z| ScaledJetCoeff::from_f64(z.val()));
    let q = scaled_sqrt(a * a + b * b);
    let (u, v) = (a / q, b / q);
    let cross = -(u * v) / q;
    T::lift_jet2(
        &[x, y],
        q.to_f64(),
        &Jet2Term {
            grad: [u, v],
            hess: [[v * v / q, cross], [cross, u * u / q]],
        },
    )
}

/// Natural log of a positive normalized scaled coefficient.
pub fn scaled_ln(x: ScaledJetCoeff) -> ScaledJetCoeff {
    if !x.hi.is_finite() || x.hi <= 0. {
        return ScaledJetCoeff::from_f64(x.hi.ln());
    }
    if x.exp2 == 0 || x.exp2 == 1 {
        let v = dd_ldexp(Dd(x.hi, x.lo), x.exp2 as i32);
        let d = dd_sub_f64(v, 1.);
        if d.0.abs() < 1e-16 {
            return dd_sub(d, dd_mul_f64(dd_mul(d, d), 0.5)).scaled();
        }
        return dd_ln_pos(v).scaled();
    }
    let hi = x.exp2 as f64;
    let low = (i128::from(x.exp2) - hi as i128) as f64;
    dd_add(dd_ln_pos(Dd(x.hi, x.lo)), dd_mul(DD_LN2, Dd(hi, low))).scaled()
}

/// Two-part exponential, with binary range reduction before final scaling.
/// Far tails beyond |x|=10,000 use the scaled coefficient's log-product convention.
pub fn scaled_exp(x: ScaledJetCoeff) -> ScaledJetCoeff {
    let v = x.to_f64();
    if v.abs() < 1e-16 {
        return ScaledJetCoeff::from_f64(1.) + (x + x * x * 0.5);
    }
    if !v.is_finite() || v.abs() > 10000. {
        return ScaledJetCoeff::from_log_product(1., v);
    }
    let low = (x - ScaledJetCoeff::from_f64(v)).to_f64();
    let (em1, k) = dd_exp_reduced(Dd(v, low));
    dd_add_f64(em1, 1.).scaled().scale_exp2(i64::from(k))
}

/// Upper Gaussian probability and density at a nonnegative argument. Retain
/// the low limb for signed cashflow sums and the exponent for remote tails.
#[doc(hidden)]
pub fn scaled_normal_tail(x: ScaledJetCoeff) -> (ScaledJetCoeff, ScaledJetCoeff) {
    let v = x.to_f64();
    if x.hi < 0. || v.is_nan() {
        return (
            ScaledJetCoeff::from_f64(f64::NAN),
            ScaledJetCoeff::from_f64(f64::NAN),
        );
    }
    let density =
        scaled_exp(-x * x * 0.5) * Dd(0.398_942_280_401_432_7, -2.492_327_202_277_73e-17).scaled();
    if density.is_zero() || x.is_zero() {
        return (
            if x.is_zero() {
                ScaledJetCoeff::from_f64(0.5)
            } else {
                density
            },
            density,
        );
    }
    let arg = Dd(v, (x - ScaledJetCoeff::from_f64(v)).to_f64());
    let tail = if v < 4. {
        // (Phi(x) - 1/2) / phi(x) = x + x^3 / 3 + x^5 / (3*5) + ...
        let square = dd_mul(arg, arg);
        let (mut t, mut s) = (arg, arg);
        for i in 1..=80 {
            t = dd_div_f64(dd_mul(t, square), (2 * i + 1) as f64);
            s = dd_add(s, t);
            if t.0 <= s.0 * 1e-33 {
                break;
            }
        }
        ScaledJetCoeff::from_f64(0.5) - density * s.scaled()
    } else {
        // Laplace's continued fraction. The adjacent convergents bracket
        // the Mills ratio, most slowly near the central series boundary.
        let depth = if v >= 24. {
            16
        } else if v >= 10. {
            32
        } else if v >= 6. {
            64
        } else {
            112
        };
        let mut r = Dd(0., 0.);
        for i in (1..=depth).rev() {
            r = dd_div(Dd(i as f64, 0.), dd_add(arg, r));
        }
        density / dd_add(arg, r).scaled()
    };
    (tail, density)
}

pub(crate) fn dd_ln_f64(x: f64) -> Dd {
    dd_ln_pos(Dd(x, 0.0))
}

/// Natural log of one plus a coefficient, preserving a near-zero input.
pub fn scaled_ln_1p(r: ScaledJetCoeff) -> ScaledJetCoeff {
    if r.is_zero() {
        return r;
    }
    if r.to_f64().abs() >= 0.125 {
        return scaled_ln(ScaledJetCoeff::from_f64(1.) + r);
    }
    let (mut sum, mut term) = (r, r);
    for n in 2..=40 {
        term = -term * r;
        sum = sum + term / f64::from(n);
        if term.exp2 < r.exp2.saturating_sub(110) {
            break;
        }
    }
    sum
}

/// exp(x)−1 without subtracting two rounded unit marks.
pub fn scaled_exp_m1(x: ScaledJetCoeff) -> ScaledJetCoeff {
    let h = x.to_f64();
    if h.abs() < 1e-16 {
        return x + x * x * (ScaledJetCoeff::from_f64(0.5) + x / 6.);
    }
    if h.abs() < 0.5 {
        return dd_expm1(Dd(h, (x - ScaledJetCoeff::from_f64(h)).to_f64())).scaled();
    }
    scaled_exp(x) - ScaledJetCoeff::from_f64(1.)
}

/// Local weight for Φ(z + h) − Φ(z) = φ(z) h w(z, h) at h = 0.
/// The displacement carries derivatives only. Multiplication by h supplies
/// the final order, so the series for w needs one fewer term.
#[doc(hidden)]
pub fn normal_shift_weight<T: Real>(z: f64, h: T) -> T {
    // Integrate exp(−z u − u²/2) term by term from 0 to h.
    let mut previous = T::zero();
    let mut term = T::one();
    let mut weight = term;
    for n in 1..T::derivative_order() {
        let next = -h * (term * z + h * previous) / n as f64;
        weight += next / (n + 1) as f64;
        previous = term;
        term = next;
    }
    weight
}

/// Cox–Ross–Rubinstein up probability for one log-carry increment and
/// a positive log jump `h`. Callers handle zero jumps and grid admissibility.
pub fn crr_probability<T: Real>(carry_dt: T, h: T) -> T {
    if h.val() < 0.125 && carry_dt.val().abs() < h.val() * 0.5 {
        // Separate p(0,h) from the carry increment. Differentiating the
        // quotient of two tiny jumps would cancel slopes of order 1/h.
        // Keep the same monotone primal across the formula switch.
        let primal = (carry_dt.val() + h.val()).exp_m1() / (2. * h.val()).exp_m1();
        let p = (carry_dt.exp_m1() / h.sinh() - (h * 0.5).tanh()) * 0.5;
        return (p - p.val()) + primal;
    }
    let up = carry_dt + h;
    if h.val() > 350. {
        // Divide both exponential differences by exp(2h) before it overflows.
        (carry_dt - h).exp() * (-up).exp_m1() / (-h * 2.).exp_m1()
    } else {
        up.exp_m1() / (h * 2.).exp_m1()
    }
}

/// Natural log of a positive ratio. Keep the spread near equality and
/// divide before taking logs when the levels have a large common scale.
#[inline]
pub fn log_ratio<T: Real>(numerator: T, denominator: T) -> T {
    let (a, b) = (numerator.val(), denominator.val());
    let near = (a - b).abs() <= 0.5 * b;
    if !T::has_nested_derivatives()
        && (a.min(b) < 1e-50 || a.max(b) > 1e50)
        && a > 0.
        && b > 0.
        && a.is_finite()
        && b.is_finite()
    {
        let value = if near {
            ((a - b) / b).ln_1p()
        } else if (a / b).is_normal() {
            (a / b).ln()
        } else {
            a.ln() - b.ln()
        };
        if !numerator.has_nonzero_derivative_lanes() && !denominator.has_nonzero_derivative_lanes()
        {
            return T::from_f64(value);
        }
        let one = ScaledJetCoeff::from_f64(1.);
        let (u, v) = (one / a, one / b);
        return T::lift_jet2(
            &[numerator, denominator],
            value,
            &Jet2Term {
                grad: [u, -v],
                hess: [
                    [-u * u, ScaledJetCoeff::ZERO],
                    [ScaledJetCoeff::ZERO, v * v],
                ],
            },
        );
    }
    if near {
        ((numerator - denominator) / denominator).ln_1p()
    } else if (a / b).is_normal() && a > 0. && b > 0. {
        (numerator / denominator).ln()
    } else {
        numerator.ln() - denominator.ln()
    }
}

#[inline]
fn small_forward_gap<T: Real>(spot: T, strike: T, growth: T) -> Option<T> {
    (growth.val().abs() < 1e-8 && (spot.val() - strike.val()).abs() <= strike.val() * 1e-4)
        .then(|| spot.mul_add(growth.exp_m1(), spot - strike))
}

/// Forward minus strike for a supplied `forward = spot * exp(growth)`.
/// Keep tiny carry even when the rounded forward equals the strike.
#[inline]
pub fn forward_gap<T: Real>(spot: T, strike: T, growth: T, forward: T) -> T {
    small_forward_gap(spot, strike, growth).unwrap_or_else(|| forward - strike)
}

/// Log forward moneyness, with continuously compounded log growth.
#[inline]
pub fn forward_log_ratio<T: Real>(spot: T, strike: T, growth: T) -> T {
    match small_forward_gap(spot, strike, growth) {
        Some(gap) => (gap / strike).ln_1p(),
        None => log_ratio(spot, strike) + growth,
    }
}

/// Compute `x * (numerator / denominator)`, retaining an independent scale
/// for the value and each derivative when the ratio itself overflows or
/// underflows. A zero denominator retains IEEE division behavior.
pub fn mul_ratio<T: Real>(x: T, numerator: T, denominator: T) -> T {
    let values = [x, numerator, denominator];
    if values
        .iter()
        .all(|v| (1e-60..=1e60).contains(&v.val().abs()))
        || denominator.val() == 0.
        || values.iter().any(|v| !v.val().is_finite())
    {
        return x * (numerator / denominator);
    }
    scaled_mul_ratio(x, numerator, denominator, ScaledJetCoeff::from_f64(1.))
}

/// As [`mul_ratio`], with a fixed multiplier kept in scaled units through
/// the requested derivative order. Callers validate the inputs and result.
#[doc(hidden)]
pub fn scaled_mul_ratio<T: Real>(x: T, numerator: T, denominator: T, scale: ScaledJetCoeff) -> T {
    let values = [x, numerator, denominator];
    let [x, n, d] = values.map(|x| ScaledJetCoeff::from_f64(x.val()));
    let inv = ScaledJetCoeff::from_f64(1.) / d;
    let m = scale / d;
    let scaled_n = n * scale;
    let f = x * scaled_n / d;
    if T::derivative_order() > 2 && !d.is_zero() && f.to_f64().is_finite() {
        return T::from_f64(f.to_f64()) + ratio_variation(values, scale);
    }
    let [a, b, c] = [scaled_n / d, x * scale / d, -f / d];
    let z = ScaledJetCoeff::ZERO;
    let jet = Jet2Term {
        grad: [a, b, c],
        hess: [
            [z, m, -a * inv],
            [m, z, -b * inv],
            [-a * inv, -b * inv, -c * inv * 2.],
        ],
    };
    T::lift_jet2(&values, f.to_f64(), &jet)
}

// With x = a + u, numerator b + v and denominator d + h, the nonlinear
// remainder is (d u − a h)(d v − b h) / (d²(d + h)). Keep common
// coefficients so proportional changes cancel before any rounding.
fn ratio_variation<T: Real>(args: [T; 3], scale: ScaledJetCoeff) -> T {
    let [a, b, d] = args.map(|x| T::from_f64(x.val()));
    let [u, v, h] = args.map(|x| x - x.val());
    let linear = scale / d.val() / d.val();
    let mut terms = vec![
        (linear, vec![u, b, d]),
        (linear, vec![a, v, d]),
        (-linear, vec![a, b, h]),
    ];
    // h has zero constant part. Its geometric series terminates exactly.
    let mut w = linear / d.val();
    for n in 2..=T::derivative_order() {
        for (c, mut factors) in [
            (w, vec![d, u, d, v]),
            (-w, vec![d, u, b, h]),
            (-w, vec![a, h, d, v]),
            (w, vec![a, h, b, h]),
        ] {
            factors.resize(n + 2, h);
            terms.push((c, factors));
        }
        w = -w / d.val();
    }
    T::sum_product_terms(&terms)
}
