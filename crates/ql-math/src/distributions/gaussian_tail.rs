//! Positive conditional-normal integrals for Gaussian lower orthants where
//! the usual signed Genz correction would cancel the independent probability.
use crate::gauss_kronrod_integrate;
use ql_ad::{Real, ScaledJetCoeff as Coeff};
use std::f64::consts::TAU;

fn log_pdf(x: f64) -> f64 {
    -0.5 * x * x - 0.5 * TAU.ln()
}

#[inline]
fn tail_series(x: f64) -> f64 {
    let v = 1.0 / (x * x);
    let (mut series, mut term) = (1.0, 1.0);
    for n in 1..=16 {
        term *= -f64::from(2 * n - 1) * v;
        series += term;
        if term.abs() < f64::EPSILON * 0.25 {
            break;
        }
    }
    series
}

/// Returns `(ln Phi(x), phi(x) / Phi(x))` without underflow in the far lower tail.
#[inline]
pub(super) fn lower(x: f64) -> (f64, f64) {
    if x == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    if x == f64::INFINITY {
        return (0.0, 0.0);
    }
    if x < -16.0 {
        let series = tail_series(x);
        (log_pdf(x) - (-x).ln() + series.ln(), -x / series)
    } else {
        let c = x.norm_cdf();
        let log_c = if x > 0.0 {
            (-(-x).norm_cdf()).ln_1p()
        } else {
            c.ln()
        };
        (log_c, x.norm_pdf() / c)
    }
}

/// Evaluates `ln Phi(v + dv) - ln Phi(v)` without cancelling `-0.5 * v^2` in the far lower tail.
#[inline]
fn log_cdf_diff(v: f64, dv: f64, lv: f64, sv: f64) -> f64 {
    let vu = v + dv;
    if v < -16.0 && vu < -16.0 {
        let svu = tail_series(vu);
        -dv * (v + 0.5 * dv) - (dv / v).ln_1p() + (svu / sv).ln()
    } else {
        lower(vu).0 - lv
    }
}

// (b−r a)/s. If the threshold and its projected value nearly coincide,
// recover 1−|r| from the complementary scale, even when |r| rounded to one.
fn contrast(a: f64, b: f64, r: f64, s: f64) -> f64 {
    let v = if r >= 0. { a } else { -a };
    let d = b - v;
    if r.abs() > 0.5 && d.abs() < 0.25 * a.abs().max(b.abs()) {
        (d / s) + v * (s / (1. + r.abs()))
    } else {
        (-r).mul_add(a, b) / s
    }
}

// Average density relative to the midpoint on a thin interval. Four-point
// Gauss–Legendre here only sees a log-density variation below 1/8.
fn thin_weight(mid_times_width: f64, width: f64) -> f64 {
    let mut v = 0.0;
    for (x, w) in [
        (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    ] {
        let d = 0.5 * width * x;
        v += w * (-0.5 * d * d).exp() * (mid_times_width * (0.5 * x)).cosh();
    }
    v
}

/// Φ(hi)−Φ(lo), lo≤hi. In a thin interval integrate the density itself.
pub(super) fn interval(lo: f64, hi: f64) -> f64 {
    scaled_interval(0., lo, hi)
}

/// Evaluates `exp(log_power) * (Phi(hi) - Phi(lo))` for `lo <= hi` without overflow or cancellation.
fn scaled_interval(log_power: f64, lo: f64, hi: f64) -> f64 {
    let width = hi - lo;
    if width <= 0.0 {
        return 0.0;
    }
    if width * (1.0 + lo.abs().max(hi.abs())) < 0.125 {
        let mid = lo + 0.5 * width;
        let v = thin_weight(mid * width, width);
        if log_power == 0. {
            return width * (mid.norm_pdf() * v);
        }
        let log_val = log_power + width.ln() + log_pdf(mid) + v.ln();
        return if log_val < -748.0 { 0.0 } else { log_val.exp() };
    }
    if log_power == 0. {
        return if lo > 0. {
            (-lo).norm_cdf() - (-hi).norm_cdf()
        } else {
            hi.norm_cdf() - lo.norm_cdf()
        };
    }
    if hi <= 0.0 {
        let l_hi = lower(hi).0;
        if log_power + l_hi < -748.0 {
            return 0.0;
        }
        let l_lo = lower(lo).0;
        let factor = -((l_lo - l_hi).exp_m1());
        let log_val = log_power + l_hi + factor.ln();
        return if log_val < -748.0 { 0.0 } else { log_val.exp() };
    }
    if lo >= 0.0 {
        return scaled_interval(log_power, -hi, -lo);
    }
    let prob = hi.norm_cdf() - lo.norm_cdf();
    let log_val = log_power + prob.ln();
    if log_val < -748.0 { 0.0 } else { log_val.exp() }
}

/// Evaluates `exp(log_power) * int_{-inf}^a phi(x) Phi((b - r x)/s) dx` with `v = (b - r a)/s`
/// and `a <= 0`, folding `log_power` directly into the leading log-density so no intermediate
/// exponential overflows or underflows.
fn endpoint(log_power: f64, a: f64, r: f64, s: f64, v: f64) -> f64 {
    let (lv, m) = lower(v);
    let sv = if v < -16.0 { tail_series(v) } else { 1.0 };
    let den = (-r).mul_add(m, -a * s).max(s);
    let width = s / den;
    let log_width = if width.is_normal() {
        width.ln()
    } else {
        s.ln() - den.ln()
    };
    let lead = log_power + log_pdf(a) + lv + log_width;
    if !lead.is_finite() {
        return if lead.is_sign_negative() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if lead < -748.0 {
        return 0.0;
    }
    let slope_v = r / den;
    let integrand = |u: f64| {
        let dx = u * width;
        let d_log_cdf = log_cdf_diff(v, slope_v * u, lv, sv);
        ((a - 0.5 * dx) * dx + d_log_cdf).exp()
    };
    let mut total = 0.0;
    for (lo, hi) in [(0.0, 1.0), (1.0, 8.0), (8.0, 48.0)] {
        let Ok(val) = gauss_kronrod_integrate(integrand, lo, hi, 4e-14, 4000) else {
            return f64::NAN;
        };
        total += val;
    }
    if total <= 0.0 {
        return 0.0;
    }
    let log_res = lead + total.ln();
    if log_res < -748.0 { 0.0 } else { log_res.exp() }
}

// A positive integral also lets us recover log-scaled probabilities after
// the unscaled orthant probability has rounded to zero.
pub(super) fn value(mut a: f64, mut b: f64, r: f64, s: f64, log_scale: f64) -> f64 {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    let scaled = log_scale != 0.;
    let pa = if scaled {
        let log_pa = log_scale + lower(a).0;
        if log_pa < -748. {
            return 0.;
        }
        if r == 0. {
            return (log_pa + lower(b).0).exp();
        }
        log_pa.exp()
    } else {
        if a < -39. {
            return 0.;
        }
        let pa = a.norm_cdf();
        if b > 39. {
            return pa;
        }
        if r == 0. {
            return pa * b.norm_cdf();
        }
        pa
    };
    if a == 0. && b == 0. {
        let angle = s.atan2(-r);
        return if scaled {
            (log_scale + angle.ln() - TAU.ln()).exp()
        } else {
            angle / TAU
        };
    }
    let reflected = (a > -b).then(|| {
        if r >= 0. {
            0.
        } else {
            scaled_interval(log_scale, -b, a)
        }
    });
    value_from_margins(
        [a, b],
        r,
        s,
        [contrast(a, b, r, s), contrast(b, a, r, s)],
        pa,
        reflected,
        log_scale,
    )
}

// Copulas supply the original marginal and Fréchet masses and conditional
// thresholds. Rounding two close probits can lose their entire gap.
pub(super) fn value_from_margins(
    [a, b]: [f64; 2],
    r: f64,
    s: f64,
    [z, w]: [f64; 2],
    pa: f64,
    reflected: Option<f64>,
    log_scale: f64,
) -> f64 {
    if r < 0. {
        return if let Some(base) = reflected {
            base + endpoint(log_scale, -b, r, s, -w)
        } else {
            endpoint(log_scale, a, r, s, z)
        };
    }
    if z >= 8.4 {
        return pa;
    }
    if z >= -1. {
        // Conditional mass is at least Φ(z), so subtraction cannot cancel.
        let other = |scale| {
            if reflected.is_some() {
                endpoint(scale, -b, -r, s, w)
            } else {
                endpoint(scale, a, -r, s, -z)
            }
        };
        if pa.is_infinite() {
            let la = lower(a).0;
            return (log_scale + la + (-other(-la)).ln_1p()).exp();
        }
        return pa - other(log_scale);
    }
    endpoint(log_scale, a, r, s, z)
}

fn coefficient(log: f64, factor: f64) -> Coeff {
    if log < -4096. || factor == 0. {
        return Coeff::ZERO;
    }
    Coeff::from_log_product(factor, log)
}

// The thin interval divided by its width and the density at its upper
// endpoint, minus one. Retain the correction when it is below one ulp.
fn interval_correction<T: Real>(log_ratio: T, width: T) -> T {
    let order = (T::derivative_order() + 4).max(8);
    let mut extra = T::zero();
    for (theta, weight) in crate::quadrature::gauss_legendre(order).unit_interval() {
        let log = log_ratio * theta + width * width * (0.5 * theta * (1. - theta));
        extra += log.exp_m1() * weight;
    }
    extra
}

// Integrate the conditional marginal densities and Plackett's correlation
// derivative along the change from the primal. At order n the integrand is
// a polynomial in t of degree at most n−1 because every change is centered.
fn nested<T: Real>(
    [a, b, rho, log_scale]: [T; 4],
    s: f64,
    [u, v]: [f64; 2],
    [ax, by, joint, level]: [Coeff; 4],
    opposite: bool,
    result: f64,
) -> T {
    use crate::scaled_math::normal_shift_weight;
    let (x, y, r) = (a.val(), b.val(), rho.val());
    let (da, db, dr) = (a - x, b - y, rho - r);
    let dl = log_scale - log_scale.val();
    let one = T::one();
    let mut out = T::from_f64(result) + T::sum_products(&[(level, [dl.exp_m1()])]);
    // Keep 1−|r| = s²/(1+|r|) even if |r| rounds to one.
    let inv = Coeff::from_f64(1.) / s;
    let project = |p, q| {
        let sign = r.signum();
        if r.abs() > 0.5 {
            T::sum_products(&[
                (inv, [q]),
                (-inv * sign, [p]),
                (Coeff::from_f64(sign) * s / (1. + r.abs()), [p]),
            ])
        } else {
            (q - p * r) / s
        }
    };
    let (pu, pv) = (project(da, db), project(db, da));
    let scaled_dr = T::sum_products(&[(inv / s, [dr])]);
    let rule = crate::quadrature::gauss_legendre(T::derivative_order().div_ceil(2));
    for (t, w) in rule.unit_interval() {
        let (p, q) = (da * t, db * t);
        let fx = (dl - p * (p * 0.5 + x)).exp();
        let fy = (dl - q * (q * 0.5 + y)).exp();
        let gap = q - p + (y - x);
        let log_ratio = gap * 0.5 * ((da + db) * t + (x + y));
        let across = if opposite {
            da + db + da * log_ratio.exp_m1()
        } else {
            db
        };
        let mut terms = [
            (ax * w, [da, fx, one, one]),
            (by * w, [across, fy, one, one]),
            (Coeff::ZERO, [one; 4]),
            (Coeff::ZERO, [one; 4]),
            (Coeff::ZERO, [one; 4]),
        ];
        if !joint.is_zero() {
            let ratio = (one - scaled_dr * t * (dr * t + 2. * r)).sqrt();
            let change = |base, step: T, z: T| {
                (step * t - z * (scaled_dr * (s * t)) - (ratio - 1.) * base) / ratio
            };
            let du = change(u, pu, p + x);
            let dv = change(v, pv, q + y);
            let g = joint * w;
            let conditional = (-du * (du * 0.5 + u)).exp();
            if opposite {
                // In (a, a+b) coordinates the difference of the two slopes
                // contains a thin conditional interval. Its width is exactly
                // (b−a) s/(1−r), including when u and v round equal.
                let offset = gap * ratio / (T::from_f64(1. - r) - dr * t);
                let width = offset * s;
                let mass = interval_correction(log_ratio, width) + 1.;
                terms[2] = (g * s * s, [da, fx * offset, conditional, mass]);
            } else {
                terms[2] = (g * s, [da, fx, du, normal_shift_weight(u, du)]);
            }
            terms[3] = (g * s, [across, fy, dv, normal_shift_weight(v, dv)]);
            terms[4] = (g, [dr, fx, conditional, one / ratio]);
        }
        out += T::sum_products(&terms);
    }
    out
}

// Plackett's identity gives the correlation derivative. Near |rho|=1 the
// largest threshold curvatures act on b−sign(rho)*a. Contract them in that
// direction before rounding so a common shift retains its small curvature.
pub(super) fn jet<T: Real>(a: T, b: T, rho: T, s: f64, log_scale: T, result: f64) -> T {
    if ![a, b, rho, log_scale]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
    {
        return T::from_f64(result);
    }
    let (x, y, r, lp) = (a.val(), b.val(), rho.val(), log_scale.val());
    let (u, v) = (contrast(x, y, r, s), contrast(y, x, r, s));
    let ((lu, mu), (lv, mv)) = (lower(u), lower(v));
    let logs = [
        lp + log_pdf(x) + lu,
        lp + log_pdf(y) + lv,
        lp + log_pdf(x) + log_pdf(u) - s.ln(),
    ];
    // For opposite thresholds, u−v and log(phi(x)/phi(y)) can be
    // resolved even when both pairs round to the same floating-point value.
    let gap = y - x;
    let width = if r < -0.5 { gap * (s / (1. - r)) } else { 0. };
    let log_ratio = gap * (0.5 * (x + y));
    let opposite = r < -0.5 && log_ratio.abs() + width.abs() + width * width * 0.5 < 0.125;
    // The log-scale derivative is the value itself, possibly outside f64.
    // Normalize only on that rare path, allowing two binary64 seeds.
    let mut level = Coeff::from_f64(result);
    if log_scale.has_nonzero_derivative_lanes() && !result.is_normal() {
        let shift = if result.is_infinite() { -1024 } else { 1024 };
        for k in 1..=3 {
            let steps = k * shift;
            let v = value(
                x,
                y,
                r,
                s,
                (steps as f64).mul_add(std::f64::consts::LN_2, lp),
            );
            if v.is_normal() {
                level = Coeff::from_f64(v).scale_exp2(-steps);
                break;
            }
        }
    }
    if T::derivative_order() > 2 {
        let mut slopes = logs.map(|l| coefficient(l, 1.));
        let reflected_width = (x + y).abs() * (s / (1. + r));
        // Φ₂(a,b;r) = Φ(a) − Φ₂(a,−b;−r) converts coincident thresholds
        // to the same small conditional interval as opposite thresholds.
        if r > 0.5 && log_ratio.abs() + reflected_width * (1. + 0.5 * reflected_width) < 0.125 {
            return nested(
                [a, -b, -rho, log_scale],
                s,
                [-u, v],
                [
                    coefficient(lp + log_pdf(x), 1.),
                    -slopes[1],
                    -slopes[2],
                    level,
                ],
                true,
                result,
            );
        }
        if opposite {
            slopes[0] = Coeff::ZERO;
        }
        return nested(
            [a, b, rho, log_scale],
            s,
            [u, v],
            [slopes[0], slopes[1], slopes[2], level],
            opposite,
            result,
        );
    }
    let split = opposite || (T::needs_second_order() && r.abs() > 0.5);
    let sign = r.signum();
    let mut delta = if split { b - a * sign } else { T::zero() };
    // Two finite, opposite seeds need not have a representable difference.
    let contrast_scale = if split && !delta.all_lanes_finite() {
        delta = b * 0.5 - a * (0.5 * sign);
        2.
    } else {
        1.
    };
    let inputs = [a, b, rho, delta, log_scale];
    let len = if log_scale.has_nonzero_derivative_lanes() {
        5
    } else {
        3 + usize::from(split)
    };
    if opposite {
        // In (a, a+b) coordinates the first slope is a difference of two
        // marginal derivatives. Integrate their CDF gap before scaling.
        let joint = coefficient(logs[2], 1.);
        let k = joint * s * s / (1. - r);
        let across = coefficient(logs[1], 1.);
        let correction = interval_correction(log_ratio, width);
        let excess = log_ratio.exp_m1();
        let along = k * gap * (1. + correction) + across * excess;
        let c = contrast_scale;
        // Express the offsetting curvatures in (a, a+b). At |a|=1 the
        // leading term disappears, leaving the interval correction.
        let curvature =
            -k * (x.mul_add(gap, 2.) + x * gap * correction) - across * x.mul_add(excess, x + y);
        let mixed = (across * y + k) * (0.5 * c);
        let grad = [along, Coeff::ZERO, joint, across * c, level];
        return T::lift_jet2_fn(
            &inputs[..len],
            result,
            |i| grad[i],
            |i, j| match (i.min(j), i.max(j)) {
                (i, 4) => grad[i],
                // Split the two offsetting terms so mixed threshold risk
                // retains the joint density even in the far upper tail.
                (0, 0) => curvature,
                (1, 1) => Coeff::ZERO,
                (0, 2) => joint * (gap / (1. - r)),
                (0, 3) => mixed,
                (1, 3) => -mixed,
                (2, 2) => coefficient(logs[2], u.mul_add(v, r)) / s / s,
                (2, 3) if x == -y => joint * (x / (1. - r)) * c,
                (2, 3) => coefficient(logs[2], -u) / s * c,
                (3, 3) => joint * (c * c),
                _ => Coeff::ZERO,
            },
        );
    }
    let grad = |i: usize| match i {
        3 => Coeff::ZERO,
        4 => level,
        _ => coefficient(logs[i], 1.),
    };
    T::lift_jet2_fn(&inputs[..len], result, grad, |i, j| {
        let (i, j) = (i.min(j), i.max(j));
        if j == 4 {
            return grad(i);
        }
        let ratio = if split {
            sign * s / (1. + r.abs())
        } else {
            -r / s
        };
        let cross = -(x + sign * y) / (2. * (1. + r.abs()));
        let (log, factor) = match (i, j) {
            (0, 0) => (logs[0], ratio.mul_add(mu, -x)),
            (1, 1) => (logs[1], ratio.mul_add(mv, -y)),
            (0, 1) if !split => (logs[2], 1.),
            (0, 2) => (logs[2], if split { cross } else { -v / s }),
            (1, 2) => (logs[2], if split { sign * cross } else { -u / s }),
            (2, 2) => return coefficient(logs[2], u.mul_add(v, r)) / s / s,
            (2, 3) => return coefficient(logs[2], (sign * v - u) * (0.5 * contrast_scale)) / s,
            (3, 3) => (logs[2], -sign * contrast_scale * contrast_scale),
            _ => return Coeff::ZERO,
        };
        coefficient(log, factor)
    })
}
