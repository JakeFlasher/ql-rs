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

/// Bivariate standard-normal CDF using the 20-point Genz/Drezner rule.
/// The quadrature nodes and weights are constants; all arithmetic involving
/// inputs remains in `T`, preserving Dual/Tape derivatives.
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
    let pa = a.norm_cdf();
    let pb = b.norm_cdf();
    if rho.val() == 1.0 {
        return a.min_val(b).norm_cdf() + correlation_boundary_jet(rho);
    }
    if rho.val() == -1.0 {
        return (pa + pb - T::one()).max_val(T::zero()) + correlation_boundary_jet(rho);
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
    if rho.val().abs() >= 0.925 {
        let h = -a;
        let mut k = -b;
        let mut hk = h * k;
        let negative = rho.val() < 0.0;
        if negative {
            k = -k;
            hk = -hk;
        }
        let ass = (T::one() - rho) * (T::one() + rho);
        let aa = ass.sqrt();
        let (bsqrt, max_hk) = if h.val() >= k.val() {
            (h - k, h)
        } else {
            (k - h, k)
        };
        let bs = bsqrt * bsqrt;
        let c = (T::from_f64(4.0) - hk) / 8.0;
        let d = (T::from_f64(12.0) - hk) / 16.0;
        let asr = -(bs / ass + hk) * 0.5;
        let mut value = T::zero();
        if asr.val() > -100.0 {
            value += aa
                * asr.exp()
                * (T::one() - c * (bs - ass) * (T::one() - d * bs / 5.0) / 3.0
                    + c * d * ass * ass / 5.0);
        }
        if (-hk).val() < 100.0 {
            value -= (-hk * 0.5).exp()
                * T::from_f64((2.0 * std::f64::consts::PI).sqrt())
                * (-bsqrt / aa).norm_cdf()
                * bsqrt
                * (T::one() - c * bs * (T::one() - d * bs / 5.0) / 3.0);
        }
        let half_a = aa * 0.5;
        for i in 0..10 {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let xs = half_a * (1.0 - sign * X[i]);
                let xs2 = xs * xs;
                let rs = (T::one() - xs2).sqrt();
                let ar = -(bs / xs2 + hk) * 0.5;
                if ar.val() > -100.0 {
                    value += T::from_f64(W[i])
                        * half_a
                        * ar.exp()
                        * (((-hk * xs2 / (T::from_f64(2.0) * (T::one() + rs) * (T::one() + rs)))
                            .exp()
                            / rs)
                            - (T::one() + c * xs2 * (T::one() + d * xs2)));
                }
            }
        }
        value /= -T::from_f64(2.0 * std::f64::consts::PI);
        if !negative {
            value += (-max_hk).norm_cdf();
        } else {
            value = -value;
            if k.val() > h.val() {
                value += if h.val() >= 0.0 {
                    (-h).norm_cdf() - (-k).norm_cdf()
                } else {
                    k.norm_cdf() - h.norm_cdf()
                };
            }
        }
        return value;
    }
    // atan2(rho, sqrt(1-rho²)); Real exposes only atan, and the second
    // argument is strictly positive and bounded away from zero here.
    let angle = (rho / ((T::one() - rho) * (T::one() + rho)).sqrt()).atan();
    let half_ab2 = T::from_f64(0.5) * (a * a + b * b);
    let mut sum = T::zero();
    for i in 0..10 {
        for &sign in &[-1.0_f64, 1.0_f64] {
            let x = sign * X[i];
            let theta = angle * (T::one() - x) * 0.5;
            let s = theta.sin();
            let denom = T::one() - s * s;
            let exponent = (s * a * b - half_ab2) / denom;
            sum += exponent.exp() * W[i];
        }
    }
    pa * pb + angle * sum / T::from_f64(4.0 * std::f64::consts::PI)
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
    for _ in 0..2 {
        let e = if x > 0.0 {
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
    let k = (log_inverse_pdf * std::f64::consts::LOG2_E).round() as i64;
    let remainder = (log_inverse_pdf - k as f64 * 0.693_147_180_369_123_8)
        - k as f64 * 1.908_214_929_270_587_7e-10;
    let mantissa = remainder.exp();
    let gradient = ScaledJetCoeff::from_f64(mantissa).scale_exp2(k);
    let hessian = ScaledJetCoeff::from_f64(root * mantissa * mantissa).scale_exp2(2 * k);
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
