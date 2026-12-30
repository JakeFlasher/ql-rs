//! Dispersion of the annualized average variance.
use super::{strip::unit_integrals, unit_mean};
use ql_ad::Real;
use ql_math::ou_moments::{decay_ratio, exponential_b};

// Resolve boundary layers near both endpoints when the horizon spans
// many decay times. The panel locations do not enter the market model.
fn integrate<T: Real>(scale: f64, f: impl Fn(f64) -> T) -> T {
    if scale <= 8. {
        return unit_mean(16, f);
    }
    if !scale.is_finite() {
        return T::from_f64(f64::NAN);
    }
    let mut lo = 0.;
    let mut hi = (6. / scale).min(0.5);
    let mut sum = T::zero();
    loop {
        let span = hi - lo;
        sum += unit_mean(16, |x| {
            let u = lo + x * span;
            f(u) + f(1. - u)
        }) * span;
        if hi >= 0.5 {
            return sum;
        }
        lo = hi;
        hi = (hi * 2.).min(0.5);
    }
}

// Flat-mean CIR at V0 = theta = E[I]/T for I = integral V ds.
// With B(s) = (1−exp(−x s))/x and x = k T, W = integral B².
// Ito's formula for the cube of the centered integral gives skew
// 3 sd(I)/E[I] times J/W², with J the integral of
// B(s)² [B(s) B(1−s) + exp(−x s) B(1−s)²/2].
pub(super) fn integrated_cir<T: Real>(mean: T, eta: T, k: T, t: T) -> (T, T) {
    if mean.val() == 0. {
        return (T::zero(), T::zero());
    }
    let x = k * t;
    let (sd, ratio) = if x.val() < 2. {
        let w = ql_math::ou_moments::integrated_decay_square(x);
        // x⁵ J = x(1+2e−e²) − 8/3 + 3e − e³/3 with e = exp(−x).
        const J: [f64; 40] = {
            let mut j = [0.; 40];
            let (mut a, mut b, mut f) = (16., 81., 120.);
            let mut n = 0;
            while n < j.len() {
                j[n] = ((2. - a) * (n + 5) as f64 - 3. + b) / f;
                n += 1;
                a *= 2.;
                b *= 3.;
                f *= (n + 5) as f64;
            }
            j
        };
        let j = ql_math::ou_moments::lift_maclaurin(-x, &J);
        (eta * mean.sqrt() * t * w.sqrt(), j / (w * w))
    } else {
        // Integrate the exponentials analytically in units of x²W, x⁴J.
        let e = (-x).exp();
        let d = decay_ratio(x);
        let d2 = decay_ratio(x * 2.);
        let w = T::one() - d * 2. + d2;
        let j = T::one() + e * (T::from_f64(2.) - e) + (e * (e - 1.) * 0.5 - 3.5) * d + d2 * 2.
            - decay_ratio(x * 3.) * 0.5;
        (eta * mean.sqrt() / k * w.sqrt(), j / (w * w))
    };
    (sd, super::exposure_ratio(sd, mean) * ratio * 3.)
}

// For one year of OU volatility, integrate E[σ²], Var(integral σ²),
// and E[σ⁴]. The variance integrand comes from the squared diffusion
// coefficient of the conditional expectation of future squared volatility.
pub(super) fn ou_vol<T: Real>(initial: T, target: T, k: T, nu: T) -> [T; 3] {
    if k.val() >= 1. {
        // m(s)=target+dE, v(s)=q(1−E²), E=exp(−ks).
        // Integrate the Gaussian moments as polynomials in E. Below
        // one decay time use positive node values to avoid cancellation.
        let e = (-k).exp();
        let d1 = (T::one() - e) / k;
        let d2 = d1 * (e + 1.) * 0.5;
        let d3 = d1 * (T::one() + e + e * e) / 3.;
        let d4 = d2 * (T::one() + e * e) * 0.5;
        let q = nu * nu / k * 0.5;
        let d = initial - target;
        let a = target * target;
        let b = d * target;
        let c = d * d;
        let m2 = a + b * d1 * 2. + c * d2;
        let m4 = a * a + b * (a * d1 + c * d3) * 4. + a * c * d2 * 6. + c * c * d4;
        let mixed = m2 - (a * d2 + b * d3 * 2. + c * d4);
        let fourth = m4 + q * (mixed * 2. + q * (T::one() - d2 * 2. + d4)) * 3.;
        // The conditional slope times k has mean
        // 2 target + d exp(−ks) − h exp(−k(1−s)).
        let h = target * 2. + d * e;
        let mean_square = a * 4. + (c + h * h) * d2 - d * h * e * 2. + target * (d - h) * d1 * 4.;
        let noise = q * (T::one() - d2 * 3. + d4 + e * e * (T::from_f64(2.) - d2));
        let scale = nu / k;
        return [
            m2 + q * (T::one() - d2),
            scale * scale * (mean_square + noise),
            fourth,
        ];
    }
    unit_integrals(16, |s| {
        let x = k * s;
        let y = k * (1. - s);
        let m = initial * (-x).exp() - target * (-x).exp_m1();
        let v = nu * nu * s * decay_ratio(x * 2.);
        let b2 = decay_ratio(y * 2.) * (1. - s);
        let b = m * b2 - target * (1. - s) * decay_ratio(y) * (-y).exp_m1() * 0.5;
        let m2 = m * m;
        [
            m2 + v,
            nu * nu * 4. * (b * b + v * b2 * b2),
            m2 * m2 + v * (m2 * 6. + v * 3.),
        ]
    })
}

// Weight a transient target exp(−λs) by the integrated OU response
// 1−exp(−k(1−s)). Use the divided difference for tiny response weights.
pub(super) fn target_loading<T: Real>(k: T, lambda: T) -> T {
    if k.val() > 0.001 {
        let (low, high) = if lambda.val() < k.val() {
            (lambda, k)
        } else {
            (k, lambda)
        };
        decay_ratio(lambda) - (-low).exp() * decay_ratio(high - low)
    } else {
        k * exponential_b(k, lambda - k, 1.)
    }
}

// Under a two-state chain, Cov(X_s,X_t)=p_s(1−p_s)exp(−λ(t−s)) for s≤t.
pub(super) fn switching_target<T: Real>(k: T, lambda: T, p: T, q: T, deficit: T) -> T {
    integrate(k.val().max(lambda.val()), |s| {
        let d = deficit * (-lambda * s).exp();
        let left = 1. - s;
        let x = k * left;
        let weight = -(-x).exp_m1();
        (p - d) * (q + d) * weight * target_loading(x, lambda * left) * (2. * left)
    })
}

// dV = k(theta−V)dt + xi V dW. Integrate xi² E[V²] B_k(T−s)²/T².
// Solving for E[V²] first avoids singularities at xi² = k and 2k.
pub(super) fn garch<T: Real>(initial: T, theta: T, x: T, xi2_t: T) -> T {
    let y = x * 2. - xi2_t;
    xi2_t
        * integrate(x.val().max(y.val().abs()), |u| {
            let a = x * u;
            let b = y * u;
            let (small, large) = if a.val() < b.val() { (a, b) } else { (b, a) };
            let joint = (-small).exp() * decay_ratio(large - small);
            let target = if a.val() < 0.5 && initial.val() < theta.val() * 0.01 {
                a * (-b).exp() * exponential_b(-b, a, 1.)
            } else {
                decay_ratio(b) - joint
            };
            let second = initial * initial * (-b).exp()
                + a * theta * 2. * (initial * joint + theta * target);
            let weight = decay_ratio(x * (1. - u)) * (1. - u);
            weight * weight * second
        })
}
