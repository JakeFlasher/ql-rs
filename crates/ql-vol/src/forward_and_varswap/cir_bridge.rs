//! CIR bridge moments from Choi and Kwok (2024), equations 19–23.
use super::{BroadieKayaAffineVarianceMetrics, BroadieKayaAffineVarianceSpec};
use ql_ad::{Jet1, Real};
use ql_math::ou_moments::{decay_ratio, lift_maclaurin, mean_reverting_average};

// Q(u)=sqrt(u) coth(sqrt(u)) satisfies 2u Q' = u+Q−Q². Generate the
// four small-time factors from Q' and (Q−1)/(4u) and their derivatives.
const SMALL: [[f64; 22]; 4] = {
    let mut q = [0.; 24];
    let mut factors = [[0.; 22]; 4];
    let mut n = 1;
    while n < q.len() {
        let mut v = if n == 1 { 1. } else { 0. };
        let mut i = 1;
        while i < n {
            v -= q[i] * q[n - i];
            i += 1;
        }
        q[n] = v / (2 * n + 1) as f64;
        n += 1;
    }
    let mut i = 0;
    while i < 22 {
        factors[0][i] = q[i + 1] * (i + 1) as f64;
        factors[1][i] = -q[i + 2] * ((i + 1) * (i + 2)) as f64 * 0.5;
        factors[2][i] = q[i + 1] * 0.25;
        factors[3][i] = -q[i + 2] * (i + 1) as f64 * 0.125;
        i += 1;
    }
    factors
};

fn factors<T: Real>(a: T, p: T) -> [T; 4] {
    if a.val() <= 1. {
        return SMALL.each_ref().map(|poly| lift_maclaurin(a * a, poly));
    }
    let e = (-a * 2.).exp();
    let q = a * (T::one() + e) / (T::one() - e);
    let r = p * p;
    let u = T::one() / a / a;
    [
        (q - r) * u * 0.5,
        (q + r - q * r * 2.) * u * u * 0.125,
        (q - 1.) * u * 0.25,
        (q + r - 2.) * u * u * 0.0625,
    ]
}

// R=z I'_nu(z)/I_nu(z) satisfies z R' = z²+nu²−R². For h=hypot(z,nu)
// and u=(z/h)² expand R = h + sum P_n(u)/h^n at large h.
const LARGE: [[f64; 11]; 10] = {
    let mut p = [[0.; 11]; 10];
    p[0][1] = -0.5;
    let mut n = 0;
    while n + 1 < p.len() {
        let mut j = 1;
        while j <= n + 1 {
            p[n + 1][j] -= j as f64 * p[n][j];
            p[n + 1][j + 1] += (j as f64 + 0.5 * n as f64) * p[n][j];
            j += 1;
        }
        let mut i = 0;
        while i <= n {
            let mut j = 1;
            while j <= i + 1 {
                let mut k = 1;
                while k <= n - i + 1 {
                    p[n + 1][j + k] -= 0.5 * p[i][j] * p[n - i][k];
                    k += 1;
                }
                j += 1;
            }
            i += 1;
        }
        n += 1;
    }
    p
};

// Choi–Kwok (23). The Bessel count has weights proportional to
// lambda^n / (n! (c/b)_n), lambda = w²/b². Market risk moves both
// the order and argument. Retain the shape gap from 4 theta a coth a
// for drift at nearly stationary endpoints.
fn count_moments<T: Real>(s: &BroadieKayaAffineVarianceSpec<T>, a: T, p: T, b: T) -> (T, T, T) {
    let v = s.initial_variance;
    let end = s.terminal_variance;
    let theta = s.long_run_variance;
    let delta = v * (end - theta) + theta * (v - theta);
    let c = a * theta * 4.;
    let w2 = v * end * p * p * 4.;
    if c.val() == 0. && w2.val() == 0. {
        return (T::zero(), T::zero(), -theta * 4.);
    }
    let w = w2.val().sqrt();
    if w > 128. * b.val() && w > 0.1 * c.val() {
        // Shape = b(1+R). Differentiate in log(lambda) to get 2 b Var(N).
        let z2 = Jet1::<T> {
            v: w2 * 4.,
            dv: w2 * 4.,
        };
        let b = Jet1::constant(b);
        let nu = Jet1::constant(c) - b;
        let h = (nu * nu + z2).sqrt();
        let u = z2 / h / h;
        let inv = b / h;
        let mut correction = Jet1::zero();
        for (i, p) in LARGE.iter().enumerate().rev() {
            correction = correction * inv + lift_maclaurin(u, &p[..=i + 1]);
        }
        let offset = b * (correction + 1.);
        let shape = h + offset;
        let target = c + theta * 4. * p * (-a).exp();
        let gap = offset.v + (b.v * (b.v - c * 2.) + delta * p * p * 16.) / (h.v + target);
        return (shape.v, shape.dv * 0.5, gap);
    }
    // Backward continued fraction for I_(nu+1)/I_nu. Track mean−variance
    // separately so small positive counts survive nu close to −1.
    let depth = if w <= 0.1 * c.val() {
        14
    } else {
        let ratio = (w / b.val()).min(128.);
        14 + (8. * (2. * ratio).sqrt()) as usize
    };
    let (mut mean, mut var, mut diff) = (T::zero(), T::zero(), T::zero());
    let mut next = T::zero();
    for i in (0..depth).rev() {
        let a = c + b * (i as f64);
        next = mean;
        let den = a + mean;
        mean = w2 / den;
        (var, diff) = (mean * ((a + diff) / den), mean * (var / den));
    }
    let e = (-a).exp();
    let gap = if a.val() > 2. {
        let residual = (delta + theta * theta * e * e) * p * 2. - theta * e * next;
        p * 4. * residual / (c + next)
    } else {
        mean * 2. - theta * 4. * e * p
    };
    (c + mean * 2., var, gap)
}

pub(super) fn evaluate<T: Real>(
    s: &BroadieKayaAffineVarianceSpec<T>,
) -> BroadieKayaAffineVarianceMetrics<T> {
    let v = s.initial_variance;
    let end = s.terminal_variance;
    let theta = s.long_run_variance;
    let k = s.mean_reversion_speed;
    let sigma = s.vol_of_var;
    let t = s.horizon_years;
    if [v, end, theta, k, sigma, t]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() < 0.)
    {
        let nan = T::from_f64(f64::NAN);
        return BroadieKayaAffineVarianceMetrics {
            conditional_integrated_variance_mean: nan,
            conditional_integrated_variance_var: nan,
            exact_affine_drift_innovation: nan,
            conditional_volatility_pct: nan,
        };
    }
    let x = k * t;
    let b = sigma * sigma * t;
    let (avg, var, innovation) = if t.val() == 0. || sigma.val() == 0. {
        let target = v * (-x).exp() - theta * (-x).exp_m1();
        if (target.val() - end.val()).abs() <= 16. * f64::EPSILON * target.val().abs() {
            (mean_reverting_average(v, theta, x), T::zero(), T::zero())
        } else {
            let nan = T::from_f64(f64::NAN);
            (nan, nan, nan)
        }
    } else {
        let a = x * 0.5;
        let p = (-a).exp() / decay_ratio(x);
        let [mx, vx, mz, vz] = factors(a, p);
        let (shape, v_eta, gap) = count_moments(s, a, p, b);
        let mean = (v + end) * mx + shape * mz;
        let variance = b * ((v + end) * vx + shape * vz + v_eta * mz * mz * 4.);
        // Since 2 mx + 4 a coth(a) mz = 1, use the centered
        // coefficients before combining the endpoint innovation.
        let delta = (v - theta) + (end - theta);
        let drift = if a.val() > 1. {
            let tail = (-x).exp() * 2. / (-(-x).exp_m1()) - p * p / a;
            (end - theta) * 2. + delta * tail + x * gap * mz
        } else {
            end - v + x * (delta * mx + gap * mz)
        };
        (mean, variance, drift / sigma)
    };
    BroadieKayaAffineVarianceMetrics {
        conditional_integrated_variance_mean: avg * t,
        conditional_integrated_variance_var: var * t * t,
        exact_affine_drift_innovation: innovation,
        conditional_volatility_pct: avg.sqrt() * 100.,
    }
}
