mod gaussian_tail;

use crate::solvers::MathError;
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};
#[inline]
pub fn erf<T: Real>(x: T) -> T {
    x.erf()
}
#[inline]
pub fn erfc<T: Real>(x: T) -> T {
    x.erfc()
}
#[inline]
pub fn norm_cdf<T: Real>(x: T) -> T {
    x.norm_cdf()
}
#[inline]
pub fn norm_pdf<T: Real>(x: T) -> T {
    x.norm_pdf()
}

/// Log Φ(x), retaining the small negative value in the upper tail.
pub fn normal_log_cdf(x: f64) -> f64 {
    gaussian_tail::lower(x).0
}

/// Gaussian Mills ratio Φ(−x)/φ(x), finite even when both functions
/// underflow in the far upper tail.
pub fn normal_mills_ratio(x: f64) -> f64 {
    gaussian_tail::lower(-x).1.recip()
}

/// M(x) − M(x+h) for the upper Gaussian Mills ratio. Both arguments
/// must be nonnegative (otherwise NaN). Keep the scaled result until it is
/// multiplied by its cash/density factor; the drop itself can underflow.
pub fn scaled_normal_mills_drop(x: f64, h: f64) -> ScaledJetCoeff {
    let w = ScaledJetCoeff::from_f64;
    if !(x >= 0. && h >= 0.) {
        return w(f64::NAN);
    }
    if x == f64::INFINITY || h == 0. {
        return ScaledJetCoeff::ZERO;
    }
    if h == f64::INFINITY {
        return w(normal_mills_ratio(x));
    }
    if x >= 4. {
        // Laplace continued fraction M(x)=1/(x+1/(x+2/(x+...))).
        // Propagate the divided difference of each positive tail together
        // with its two endpoints; no rounded endpoint subtraction.
        let (mut a, mut b, mut d) = (0., 0., 0.);
        let y = x + h;
        for k in (1..=if x >= 8. { 18 } else { 40 }).rev() {
            let den = y + b;
            a = f64::from(k) / (x + a);
            b = f64::from(k) / den;
            d = (a / den) * (1. - d);
        }
        return w(h) * (1. - d) / (w(x) + w(a)) / (w(x) + w(h) + w(b));
    }
    if h >= 0.025 * (1. + x) {
        return w(normal_mills_ratio(x) - normal_mills_ratio(x + h));
    }
    // A short central interval: integrate -M'(z)=1-z M(z) directly.
    let slope = |z: f64| (-z).mul_add(normal_mills_ratio(z), 1.);
    let mut mean = 0.;
    for (n, v) in [
        (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    ] {
        mean += v * (slope(x + 0.5 * h * (1. - n)) + slope(x + 0.5 * h * (1. + n)));
    }
    w(h) * (0.5 * mean)
}

fn norm_pdf_f64(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

// 1^NaN has primal one and NaN derivatives only in active lanes. This
// preserves constant-correlation endpoint values without inventing rho jets.
fn correlation_boundary_jet<T: Real>(rho: T) -> T {
    (T::one() + (rho - T::from_f64(rho.val()))).powf(f64::NAN) - T::one()
}

/// Standard bivariate normal density with correlation `rho`.
/// At |rho| = 1 the density is undefined on its support, zero elsewhere.
pub fn bivariate_normal_pdf<T: Real>(a: T, b: T, rho: T) -> T {
    if !a.val().is_finite()
        || !b.val().is_finite()
        || !rho.val().is_finite()
        || rho.val().abs() > 1.0
    {
        return T::from_f64(f64::NAN);
    }
    if rho.val().abs() == 1.0 {
        if a.val() == rho.val() * b.val() {
            return T::from_f64(f64::NAN);
        }
        return correlation_boundary_jet(rho);
    }
    let one_minus = (T::one() - rho) * (T::one() + rho);
    let difference = a - rho * b;
    let exponent = -(difference * difference / one_minus + b * b) * 0.5;
    exponent.exp() / (one_minus.sqrt() * std::f64::consts::TAU)
}

/// Bivariate standard-normal CDF. Uses the Genz/Drezner rule in the body
/// and a positive conditional-normal integral with analytic jets in the tails.
pub fn bivariate_normal_cdf<T: Real>(a: T, b: T, rho: T) -> T {
    if a.val().is_nan() || b.val().is_nan() || !rho.val().is_finite() || rho.val().abs() > 1.0 {
        return T::from_f64(f64::NAN);
    }
    if a.val() == f64::NEG_INFINITY || b.val() == f64::NEG_INFINITY {
        return T::zero();
    }
    if a.val() == f64::INFINITY {
        return b.norm_cdf();
    }
    if b.val() == f64::INFINITY {
        return a.norm_cdf();
    }
    if rho.val() == 1.0 {
        return a.min_val(b).norm_cdf() + correlation_boundary_jet(rho);
    }
    if rho.val() == -1.0 {
        let mass = a.norm_cdf() + b.norm_cdf() - T::one();
        let lower = if a.val() < -b.val() {
            T::zero()
        } else if a.val() == -b.val() {
            (mass - mass.val()).max_val(T::zero())
        } else if mass.val() < 0.01 {
            mass - mass.val() + gaussian_tail::interval(-b.val(), a.val())
        } else {
            mass
        };
        return lower + correlation_boundary_jet(rho);
    }
    let (x, y, r) = (a.val(), b.val(), rho.val());
    let v = gaussian_primal(x, y, r, ((1. - r) * (1. + r)).sqrt());
    gaussian_tail::jet(a, b, rho, v)
}

/// P(U≤a, (shared·U+independent·Z)/hypot(shared,independent)≤b) for
/// independent standard normals U,Z. Keep both factor scales when normalizing
/// just the first one would round a nonsingular correlation to ±1.
pub fn bivariate_normal_cdf_from_factors(a: f64, b: f64, shared: f64, independent: f64) -> f64 {
    let max = shared.abs().max(independent);
    if !shared.is_finite()
        || !independent.is_finite()
        || independent < 0.
        || max == 0.
        || a.is_nan()
        || b.is_nan()
    {
        return f64::NAN;
    }
    let (z, w) = (shared / max, independent / max);
    let norm = z.hypot(w);
    let (r, s) = (z / norm, w / norm);
    if !a.is_finite() || !b.is_finite() || s == 0. {
        return bivariate_normal_cdf(a, b, r);
    }
    gaussian_primal(a, b, r, s)
}

fn conditional_integral(a: f64, b: f64, rho: f64, complement: f64) -> bool {
    a.min(b) < -4.
        || a.max(b) > 39.
        || rho <= -0.925
        || complement < 1e-5
        || (rho < -0.25 && a + b < -2. * (1. + rho).sqrt())
}

pub(crate) fn gaussian_copula_primal(
    [u, v]: [f64; 2],
    [x, y]: [f64; 2],
    r: f64,
    s: f64,
    [z, w]: [f64; 2],
    gap: f64,
) -> f64 {
    let base = gap.max(0.);
    let (a, b, cond) = if u <= v {
        (x, y, [z, w])
    } else {
        (y, x, [w, z])
    };
    let pa = u.min(v);
    let value = if conditional_integral(a, b, r, s) && !(x == 0. && y == 0.) {
        gaussian_tail::value_from_margins([a, b], r, s, cond, pa, gap > 0., base)
    } else {
        gaussian_primal(a, b, r, s)
    };
    value.clamp(base, pa)
}

fn gaussian_primal(a: f64, b: f64, rho: f64, complement: f64) -> f64 {
    if a == 0. && b == 0. {
        return complement.atan2(-rho) / std::f64::consts::TAU;
    }
    if conditional_integral(a, b, rho, complement) {
        return gaussian_tail::value(a, b, rho, complement);
    }
    const X: [f64; 10] = [
        0.9931285991850949,
        0.9639719272779138,
        0.912_234_428_251_326,
        0.8391169718222188,
        0.7463319064601508,
        0.636_053_680_726_515,
        0.5108670019508271,
        0.37370608871541955,
        0.2277858511416451,
        0.07652652113349733,
    ];
    const W: [f64; 10] = [
        0.017614007139152118,
        0.04060142980038694,
        0.06267204833410906,
        0.08327674157670475,
        0.1019301198172404,
        0.1181945319615184,
        0.13168863844917663,
        0.14209610931838205,
        0.14917298647260375,
        0.15275338713072585,
    ];
    if rho >= 0.925 {
        let (h, k) = (-a, -b);
        let hk = h * k;
        let ass = (1.0 - rho) * (1.0 + rho);
        let aa = ass.sqrt();
        let (bsqrt, max_hk) = if h >= k { (h - k, h) } else { (k - h, k) };
        let bs = bsqrt * bsqrt;
        let c = (4.0 - hk) / 8.0;
        let d = (12.0 - hk) / 16.0;
        let asr = -(bs / ass + hk) * 0.5;
        let mut value = 0.0;
        if asr > -100.0 {
            value += aa
                * asr.exp()
                * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0);
        }
        if (-hk) < 100.0 {
            value -= (-hk * 0.5).exp()
                * (2.0 * std::f64::consts::PI).sqrt()
                * (-bsqrt / aa).norm_cdf()
                * bsqrt
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let half_a = aa * 0.5;
        for i in 0..10 {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let xs = half_a * (1.0 - sign * X[i]);
                let xs2 = xs * xs;
                let rs = (1.0 - xs2).sqrt();
                let ar = -(bs / xs2 + hk) * 0.5;
                if ar > -100.0 {
                    value += W[i]
                        * half_a
                        * ar.exp()
                        * (((-hk * xs2 / (2.0 * (1.0 + rs) * (1.0 + rs))).exp() / rs)
                            - (1.0 + c * xs2 * (1.0 + d * xs2)));
                }
            }
        }
        value /= -(2.0 * std::f64::consts::PI);
        value += (-max_hk).norm_cdf();
        return value;
    }
    let angle = rho.atan2(complement);
    let half_ab2 = 0.5 * (a * a + b * b);
    let mut sum = 0.0;
    for i in 0..10 {
        for &sign in &[-1.0_f64, 1.0_f64] {
            let x = sign * X[i];
            let theta = angle * (1.0 - x) * 0.5;
            let s = theta.sin();
            let denom = 1.0 - s * s;
            let exponent = (s * a * b - half_ab2) / denom;
            sum += exponent.exp() * W[i];
        }
    }
    a.norm_cdf() * b.norm_cdf() + angle * sum / (4.0 * std::f64::consts::PI)
}
pub fn inv_norm_cdf_f64(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0);
    let a = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    let b = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    let c = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    let d = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let pl = 0.02425;
    let ph = 1.0 - pl;
    let mut x;
    if p < pl || p > ph {
        let (q, sign) = if p < pl {
            ((-2.0 * p.ln()).sqrt(), 1.0)
        } else {
            ((-2.0 * (1.0 - p).ln()).sqrt(), -1.0)
        };
        let num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        let den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0;
        x = sign * num / den;
    } else {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q;
        let den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0;
        x = num / den;
    }
    if p < 1e-280 {
        // Ordinary CDF residuals are quantized on the subnormal grid.
        let lp = p.ln();
        for _ in 0..2 {
            let (log_cdf, slope) = gaussian_tail::lower(x);
            x -= (log_cdf - lp) / slope;
        }
        return x;
    }
    for _ in 0..2 {
        let e = if x.abs() < 0.25 {
            // Near the median the common 1/2 is much larger than the
            // quantile displacement. Remove it before rounding the residual.
            0.5 * libm::erf(x * std::f64::consts::FRAC_1_SQRT_2) - (p - 0.5)
        } else if x > 0.0 {
            (1.0 - p) - norm_cdf_f64(-x)
        } else {
            norm_cdf_f64(x) - p
        };
        let pdf = norm_pdf_f64(x);
        if pdf > 0.0 {
            x -= e / pdf;
        }
    }
    x
}

/// Fallible inverse-normal adapter for service boundaries.  Endpoints are
/// rejected rather than being silently clamped (the mathematical values are
/// signed infinities and have no finite AD Jacobian).
pub fn try_inv_norm_cdf_f64(p: f64) -> Result<f64, MathError> {
    if p.is_nan() || !p.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if p <= 0.0 || p >= 1.0 {
        return Err(MathError::NotBracketed);
    }
    Ok(inv_norm_cdf_f64(p))
}

/// Checked generic inverse-normal adapter.  Forward scalars validate every
/// stored lane before the IFT lift; reverse scalars retain their primal-only
/// validity contract through [`Real::all_lanes_finite`].
pub fn try_inv_norm_cdf<T: Real>(p: T) -> Result<T, MathError> {
    if !p.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    let root = try_inv_norm_cdf_f64(p.val())?;
    let out = inverse_normal_jet(p, root);
    if out.all_lanes_finite() {
        Ok(out)
    } else {
        Err(MathError::NonFiniteEvaluation)
    }
}

pub fn inv_norm_cdf<T: Real>(p: T) -> T {
    if p.val().is_nan() || !p.val().is_finite() {
        return T::from_f64(if p.val().is_nan() {
            f64::NAN
        } else if p.val().is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        });
    }
    if p.val() <= 0.0 {
        return T::from_f64(f64::NEG_INFINITY);
    }
    if p.val() >= 1.0 {
        return T::from_f64(f64::INFINITY);
    }
    let root = match try_inv_norm_cdf_f64(p.val()) {
        Ok(root) => root,
        Err(_) => return T::from_f64(f64::NAN),
    };
    inverse_normal_jet(p, root)
}

fn inverse_normal_jet<T: Real>(p: T, root: f64) -> T {
    let log_inverse_pdf = 0.5 * root * root + 0.5 * std::f64::consts::TAU.ln();
    let gradient = ScaledJetCoeff::from_log_product(1., log_inverse_pdf);
    let hessian =
        ScaledJetCoeff::from_f64(root * gradient.hi * gradient.hi).scale_exp2(2 * gradient.exp2);
    T::lift_jet2(
        &[p],
        root,
        &Jet2Term {
            grad: [gradient],
            hess: [[hessian]],
        },
    )
}

fn norm_cdf_f64(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}
