use super::{mills_tails, normal_mills_ratio};
use ql_ad::{Real, ScaledJetCoeff};

// I_j(a) = ∫₀^∞ t^j exp(−at−t²/2) dt. For large a use the ratios
// I_j/I_{j−1} from Laplace's fraction to avoid repeated subtraction.
fn residual_moments(a: f64) -> [f64; 4] {
    if a >= 2. {
        let (r, s, t) = mills_tails(a);
        let m = (a + r).recip();
        [m, m * r, m * r * s, m * r * s * t]
    } else {
        let m = normal_mills_ratio(a);
        let v = (-a).mul_add(m, 1.);
        let q = (-a).mul_add(v, m);
        [m, v, q, (-a).mul_add(q, 2. * v)]
    }
}

// Moments of x + k t for a measure with moments m.
fn translated([m, v, q, r]: [f64; 4], x: f64, k: f64) -> [f64; 4] {
    let v = v * k;
    let q = q * k * k;
    let r = r * k * k * k;
    [
        m,
        x.mul_add(m, v),
        x.mul_add(x.mul_add(m, 2. * v), q),
        x.mul_add(x.mul_add(x.mul_add(m, 3. * v), 3. * q), r),
    ]
}

/// Integrate `b (z−h)³ + c (z−h)² + d (z−h) + e` against the standard
/// normal density on `[lo, hi]`. Reversed or empty intervals contribute zero.
/// Knot positions and bounds are fixed, while coefficients may be active.
pub fn gaussian_shifted_cubic_integral<T: Real>(
    b: T,
    c: T,
    d: T,
    e: T,
    h: f64,
    lo: f64,
    hi: f64,
) -> T {
    if hi <= lo {
        return T::zero();
    }
    if lo < 0. && hi > 0. {
        return gaussian_shifted_cubic_integral(b, c, d, e, h, lo, 0.)
            + gaussian_shifted_cubic_integral(b, c, d, e, h, 0., hi);
    }
    // Reflect the lower tail so the density decreases from the near endpoint.
    let (a, end, sign) = if lo >= 0. {
        (lo, hi, 1.)
    } else {
        (-hi, -lo, -1.)
    };
    let width = end - a;
    let dx = a * sign - h;
    let decay = width * (a + 0.5 * width);
    let (moments, unit, mass) = if decay < 2. {
        // Keep local displacements separate from the knot. Even one ulp
        // between knots is a full integration interval in these coordinates.
        let unit = dx.abs().max(width);
        let rule = crate::quadrature::gauss_legendre(if decay < 0.125 { 8 } else { 16 });
        let mut m = [0.; 4];
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let t = (1. + node) * 0.5;
            let u = width * t;
            let z = (sign * width / unit).mul_add(t, dx / unit);
            let p = weight * 0.5 * (-u * (a + u * 0.5)).exp();
            m[0] += p;
            m[1] += p * z;
            m[2] += p * z * z;
            m[3] += p * z * z * z;
        }
        (m, unit, width)
    } else {
        let mut m = residual_moments(a);
        if decay < 64. {
            let tail = translated(residual_moments(end), width, 1.);
            let weight = (-decay).exp();
            for (p, v) in m.iter_mut().zip(tail) {
                *p = (-weight).mul_add(v, *p);
            }
        }
        let unit = dx.abs().max(1.);
        (translated(m, dx / unit, sign / unit), unit, 1.)
    };
    let [m, v, q, r] = moments;
    let log = -0.5 * a * a;
    let norm = std::f64::consts::TAU.sqrt().recip();
    if a < 30. && (1e-24..=1e24).contains(&unit) && mass >= 1e-24 {
        let p = norm * log.exp() * mass;
        let l = p * unit;
        let s = l * unit;
        return e * (m * p) + d * (v * l) + c * (q * s) + b * (r * (s * unit));
    }
    // Combine a tiny Gaussian density with the coefficient before rounding.
    let p = ScaledJetCoeff::from_log_product(norm, log) * mass;
    let l = p * unit;
    let s = l * unit;
    T::sum_products(&[
        (p * m, [e]),
        (l * v, [d]),
        (s * q, [c]),
        (s * unit * r, [b]),
    ])
}
