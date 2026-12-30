//! Merton volatility strikes via Broadie and Jain (2008), equations 35–39.
//! Both contracts annualize the sum of squares by T = n Δt.

use super::{square_scale, unit_mean};
use ql_ad::{Dual, Dual2, Real, ScaledJetCoeff};

// E[sqrt(Y)] = ∫ (1−E[exp(−Y/x²)]) dx / sqrt(π).
// Use panels spanning the nonzero return scales and invert the final tail.
// Panel boundaries are passive, so risk differentiates the transform.
fn volatility<T: Real>(lo: f64, hi: f64, loss: impl Fn(f64) -> T) -> T {
    if hi == 0. {
        return T::zero();
    }
    if !hi.is_finite() || lo <= 0. || !lo.is_finite() {
        return T::from_f64(f64::NAN);
    }
    // Leave room to square the innermost Gauss node.
    let mut left = (lo * 0.25).max(1e-148);
    let mut value = unit_mean(16, |u| loss(u * left)) * left;
    while left < hi {
        let right = (left * 3.).min(hi);
        value += unit_mean(16, |u| loss(left + u * (right - left))) * (right - left);
        left = right;
    }
    value += unit_mean(16, |u| loss(hi / u) / (u * u)) * hi;
    value / std::f64::consts::PI.sqrt()
}

fn nonzero_min(a: f64, b: f64) -> f64 {
    if a == 0. || b == 0. {
        a.max(b)
    } else {
        a.min(b)
    }
}

fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}

// log E[exp(−R²/x²)] for Gaussian R. The arguments are the squared
// mean and twice the variance, including the zero-diffusion limit.
fn gaussian<T: Real>(m2: T, v2: T, x2: f64) -> T {
    -(v2 / x2).ln_1p() * 0.5 - m2 / (v2 + x2)
}

pub(super) fn continuous<T: Real>(sigma: T, lam: T, mu: T, std: T, t: T) -> T {
    if t.val() == 0. || passive_zero(lam) || (passive_zero(mu) && passive_zero(std)) {
        return sigma;
    }
    let amount = t * lam;
    let rt = t.sqrt();
    let m = mu / rt;
    let d = std / rt;
    let scale = square_scale(sigma.val().max(m.val().abs()).max(d.val()));
    let (s, m, d) = (sigma / scale, m / scale, d / scale);
    let one = m.val().hypot(d.val());
    let lo = nonzero_min(s.val(), one);
    let hi = one.max(s.val().hypot(amount.val().sqrt() * one));
    let m2 = m * m;
    let v2 = d * d * 2.;
    let diff = s * s;
    // Keep the no-jump contribution linear in a vanishing diffusion.
    let separate = s.val() < one * 0.01;
    let v = volatility(lo, hi, |x| {
        let x2 = x * x;
        let phi = gaussian(m2, v2, x2);
        let a = amount * phi.exp_m1();
        if separate {
            let nonzero = -a.exp() * (-amount * phi.exp()).exp_m1();
            -a.exp_m1() - nonzero * (-diff / x2).exp_m1()
        } else {
            -(-diff / x2 + a).exp_m1()
        }
    });
    if separate {
        v * scale + sigma * (-amount).exp()
    } else {
        v * scale
    }
}

pub(super) fn discrete<T: Real>(sigma: T, lam: T, mu: T, std: T, drift: T, n: T, t: T) -> T {
    // Divide each return by sqrt(T). Its unconditional mean is h and
    // the mean jump count is q. Center the Poisson count before adding h.
    let zero = T::zero();
    let rt = if t.val() == 0. { zero } else { t.sqrt() };
    let s = sigma / n.sqrt();
    let h = ql_math::scaled_math::mul_ratio(drift, rt, n);
    let (m, d, q) = if t.val() == 0. || passive_zero(lam) || (passive_zero(mu) && passive_zero(std))
    {
        (zero, zero, zero)
    } else {
        (
            mu / rt,
            std / rt,
            ql_math::scaled_math::mul_ratio(lam, t, n),
        )
    };
    if ![s, h, m, d, q, n].iter().all(Real::all_lanes_finite)
        || !(0.0..=(1_u64 << 52) as f64).contains(&q.val())
        || n.val() < 1.
    {
        return T::from_f64(f64::NAN);
    }
    let scale = square_scale(s.val().max(h.val().abs()).max(m.val().abs()).max(d.val()));
    // At zero intensity and zero carry, select the right sign of the
    // compensated no-jump return. Reversing all means preserves each square.
    let mean_scale =
        if q.val() == 0. && h.val() == 0. && mu.val() + std.val() * std.val() * 0.5 > 0. {
            -scale
        } else {
            scale
        };
    let input = [s / scale, h / mean_scale, m / mean_scale, d / scale, q, n];
    // Lift one local price jet on reverse tapes. Recording every normal
    // transform at every count and quadrature node grows as sqrt(q).
    if input.iter().any(|a| a.shares_recorded_node(a)) {
        let w = ScaledJetCoeff::from_f64;
        if T::needs_second_order() {
            let v = sampled(std::array::from_fn(|i| {
                if input[i].has_nonzero_derivative_lanes() {
                    Dual2::<6>::variable(input[i].val(), i)
                } else {
                    Dual2::from_value(input[i].val())
                }
            }));
            return T::lift_jet2_fn(&input, v.val, |i| w(v.d1[i]), |i, j| w(v.d2[i][j])) * scale;
        }
        let v = sampled(std::array::from_fn(|i| {
            if input[i].has_nonzero_derivative_lanes() {
                Dual::<6>::variable(input[i].val(), i)
            } else {
                Dual::from_value(input[i].val())
            }
        }));
        return T::lift_jet2_fn(&input, v.val, |i| w(v.d[i]), |_, _| ScaledJetCoeff::ZERO) * scale;
    }
    sampled(input) * scale
}

// a is the one-step transform minus one. Average the losses directly
// for fast sampling, where a is O(1/n) even for a material strike.
fn loss<T: Real>(a: T, n: T) -> T {
    if n.val() == 1. && !n.has_nonzero_derivative_lanes() {
        -a
    } else if a.val() <= -1. {
        T::one()
    } else {
        -(a.ln_1p() * n).exp_m1()
    }
}

// Norm of n independent normals, also the conditional no-jump payoff.
fn normal<T: Real>(s: T, mean: T, n: T) -> T {
    if passive_zero(s) {
        return mean.abs() * n.sqrt();
    }
    let r = s.val().hypot(mean.val());
    if r == 0. {
        // The fixed-zero-mean right slope is E[chi_n].
        return s * volatility(1., n.val().sqrt(), |x| {
            -(-n * 0.5 * (2. / (x * x)).ln_1p()).exp_m1()
        });
    }
    let scale = square_scale(r);
    let (a, b) = (mean / scale, s / scale);
    volatility(r / scale, (r / scale) * n.val().sqrt(), |x| {
        loss(gaussian(a * a, b * b * 2., x * x).exp_m1(), n)
    }) * scale
}

fn sampled<T: Real>([s, h, m, d, q, n]: [T; 6]) -> T {
    if passive_zero(q) {
        return normal(s, h, n);
    }
    let z = q.val().sqrt();
    let mut hi = h.val().hypot(s.val()).hypot(z * m.val().hypot(d.val())) * n.val().sqrt();
    if q.val() >= 1e5 {
        return wide([s, h, m, d, q, n], hi);
    }
    let mut terms = Vec::new();
    let mut lo = 0.;
    let mut add = |j| {
        let p = ql_math::poisson_pmf(j, q);
        let x = j as f64;
        let mean = (T::from_f64(x) - q) * m + h;
        let variance = s * s + d * d * x;
        let r = mean.val().hypot(variance.val().sqrt());
        lo = nonzero_min(lo, r);
        hi = f64::max(hi, r);
        terms.push((p, mean * mean, variance * 2.));
        p.val() < 1e-22
    };
    // Start near the mode even when exp(−q) rounds to zero. Retain the
    // shifted probabilities in the derivatives of the Poisson weights.
    let mode = q.val().floor() as u64;
    let span = (16. * z) as u64 + 64;
    for j in (mode.saturating_sub(span)..mode).rev() {
        if add(j) {
            break;
        }
    }
    let mut extra = T::derivative_order();
    for j in mode..=mode + span {
        if add(j) {
            if extra == 0 {
                break;
            }
            extra -= 1;
        }
    }
    if s.val() < m.val().hypot(d.val()) * 0.01 && q.val() * n.val() <= 0.5 {
        // The modal term is the compensated no-jump return. Price it
        // separately to preserve its slope as intensity vanishes.
        let mean = h - q * m;
        let rate = -q * n;
        let jump_probability = -rate.exp_m1();
        let other = volatility(lo, hi, |x| {
            let x2 = x * x;
            let a = gaussian(mean * mean, s * s * 2., x2);
            let mut b = T::zero();
            if a.val() > -0.5 {
                // Factor exp(a) from the one-step transform L. Sum L/exp(a)−1.
                for &(p, m2, v2) in &terms[1..] {
                    b += p * (gaussian(m2, v2, x2) - a).exp_m1();
                }
                (a * n).exp() * loss(b, n) - jump_probability * (a * n).exp_m1()
            } else {
                // Here b=L−exp(a−q) only contains positive counts.
                for &(p, m2, v2) in &terms[1..] {
                    b += p * gaussian(m2, v2, x2).exp();
                }
                let l = (a - q).exp() + b;
                if n.val() == 1. && !n.has_nonzero_derivative_lanes() {
                    jump_probability - b
                } else if l.val() == 0. {
                    jump_probability
                } else {
                    jump_probability - (l.ln() * n).exp() * loss(-b / l, n)
                }
            }
        });
        return rate.exp() * normal(s, mean, n) + other;
    }
    volatility(lo, hi, |x| {
        let mut a = T::zero();
        for &(p, m2, v2) in &terms {
            a += p * gaussian(m2, v2, x * x).exp_m1();
        }
        loss(a, n)
    })
}

// For very broad count laws, integrate on the integer lattice using a
// step of at most 1/16 of the narrower width down to single counts. Across
// the ±12 sqrt(q) band the conditional variance changes by at most 4%
// from its central value. Resolve narrow Gaussian peaks down to individual
// counts and sum the transform itself there, avoiding a long flat loss.
fn wide<T: Real>([s, h, m, d, q, n]: [T; 6], hi: f64) -> T {
    let z = q.val().sqrt();
    let root = s.val().hypot(d.val() * z);
    let center = if m.val() == 0. {
        q.val()
    } else {
        q.val() - h.val() / m.val()
    };
    let lo = if (center - q.val()).abs() <= 12. * z && m.val() != 0. {
        let nearest = ((center.round() - q.val()) * m.val() + h.val()).abs();
        nonzero_min(root.hypot(nearest), root.hypot(m.val()))
    } else {
        hi / n.val().sqrt()
    };
    volatility(lo, hi, |x| {
        let x2 = x * x;
        let width = (x2 + root * root * 2.).sqrt() / m.val().abs();
        let stride = ((width.min(z) / 16.).floor() as usize).max(1);
        let mut left = q.val() - 12. * z;
        let mut right = q.val() + 12. * z;
        if width < z {
            left = left.max(center - 12. * width - 2.);
            right = right.min(center + 12. * width + 2.);
        }
        let mut a = T::zero();
        for j in (left as u64..=right as u64).step_by(stride) {
            let k = j as f64;
            let mean = (T::from_f64(k) - q) * m + h;
            let variance = s * s + d * d * k;
            let log = gaussian(mean * mean, variance * 2., x2);
            let weight = if width < z { log.exp() } else { log.exp_m1() };
            a += ql_math::poisson_pmf(j, q) * weight;
        }
        let a = a * stride as f64;
        if width >= z {
            loss(a, n)
        } else if a.val() == 0. {
            T::one()
        } else {
            -(a.ln() * n).exp_m1()
        }
    })
}
