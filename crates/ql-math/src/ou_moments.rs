//! Shared Ornstein–Uhlenbeck / exponential-decay moments, series jets, and
//! removable-singularity ratio kernels for `Real` scalars (`f64`, `Dual`, `Dual2`, `TapeVar`).

use ql_ad::{Jet2Term, Real, ScaledJetCoeff};

/// One OU rollback step on a uniform grid with positive spacing `dx`.
/// Returns the first successor index and three probabilities in increasing
/// state order. The successor grid runs from `-limit * dx` to `limit * dx`.
/// When the requested variance is infeasible on this grid, retain the
/// reachable conditional mean and use the nearest feasible second moment.
pub fn trinomial_step<T: Real>(
    dx: T,
    decay: T,
    variance: T,
    limit: isize,
) -> impl Fn(T) -> (usize, [T; 3]) {
    assert!(
        limit >= 1,
        "a trinomial step requires three successor nodes"
    );
    let dx2 = dx * dx;
    let two_dx2 = dx2 * 2.;
    move |x| {
        let mean = x * decay;
        let center = ((mean.val() / dx.val()).round() as isize).clamp(1 - limit, limit - 1);
        let first = (center + limit - 1) as usize;
        let offset = mean - dx * (center as f64);
        if offset.val() >= dx.val() {
            return (first, [T::zero(), T::zero(), T::one()]);
        }
        if offset.val() <= -dx.val() {
            return (first, [T::one(), T::zero(), T::zero()]);
        }
        let shift = offset * dx;
        let second = variance + offset * offset;
        // Non-negative outer weights require |offset| dx <= E[(X-center)²].
        // Non-negative middle weight requires E[(X-center)²] <= dx².
        if second.val() < shift.val().abs() {
            let p = offset.abs() / dx;
            let middle = T::one() - p;
            return if offset.val() < 0. {
                (first, [p, middle, T::zero()])
            } else {
                (first, [T::zero(), middle, p])
            };
        }
        if second.val() > dx2.val() {
            let p = (T::one() + offset / dx) * 0.5;
            return (first, [T::one() - p, T::zero(), p]);
        }
        let down = (second - shift) / two_dx2;
        let mid = T::one() - second / dx2;
        let up = (second + shift) / two_dx2;
        (first, [down, mid, up])
    }
}

// Compile-time Maclaurin coefficients; no factorial work in the hot paths.
pub const INV_FACTORIAL: [f64; 27] = {
    let mut c = [1.0; 27];
    let mut n = 2;
    while n < c.len() {
        c[n] = c[n - 1] / n as f64;
        n += 1;
    }
    c
};

pub const DECAY_RATIO_COEFFS: [f64; 25] = {
    let mut c = [1.0; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 1) as f64;
        n += 1;
    }
    c
};

pub const DECAY_MOMENT2_COEFFS: [f64; 25] = {
    let mut c = [0.5; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 2) as f64;
        n += 1;
    }
    c
};

pub const DECAY_SQUARE_COEFFS: [f64; 37] = {
    let mut c = [0.0; 37];
    c[0] = 1.0 / 3.0;
    let (mut pow2, mut factorial, mut sign) = (4.0, 6.0, -1.0);
    let mut n = 1;
    while n < c.len() {
        pow2 *= 2.0;
        factorial *= (n + 3) as f64;
        c[n] = sign * ((pow2 - 2.0) / factorial);
        sign = -sign;
        n += 1;
    }
    c
};

pub fn lift_series<T: Real>(x: T, value: f64, coefficients: &[f64]) -> T {
    let second_order = T::needs_second_order();
    if !second_order && !x.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let (mut first, mut second) = (0.0, 0.0);
    for n in (1..coefficients.len()).rev() {
        first = first * x.val() + n as f64 * coefficients[n];
        if second_order && n >= 2 {
            second = second * x.val() + (n * (n - 1)) as f64 * coefficients[n];
        }
    }
    if !second_order {
        T::from_f64(value) + (x - x.val()) * first
    } else {
        T::lift_jet2(
            &[x],
            value,
            &Jet2Term {
                grad: [ScaledJetCoeff::from_f64(first)],
                hess: [[ScaledJetCoeff::from_f64(second)]],
            },
        )
    }
}

pub fn lift_kernel2<T: Real>(
    x: T,
    y: T,
    scalar: fn(f64, f64) -> f64,
    first: fn(ql_ad::Dual<2>, ql_ad::Dual<2>) -> ql_ad::Dual<2>,
    second: fn(ql_ad::Dual2<2>, ql_ad::Dual2<2>) -> ql_ad::Dual2<2>,
) -> T {
    let (x0, y0) = (x.val(), y.val());
    let value = scalar(x0, y0);
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() && !y.has_nonzero_derivative_lanes() {
            return T::from_f64(value);
        }
        let jet = first(ql_ad::Dual::variable(x0, 0), ql_ad::Dual::variable(y0, 1));
        T::from_f64(value) + (x - x0) * jet.d[0] + (y - y0) * jet.d[1]
    } else {
        let jet = second(ql_ad::Dual2::variable(x0, 0), ql_ad::Dual2::variable(y0, 1));
        T::lift_jet2(
            &[x, y],
            value,
            &Jet2Term {
                grad: jet.d1.map(ScaledJetCoeff::from_f64),
                hess: jet.d2.map(|row| row.map(ScaledJetCoeff::from_f64)),
            },
        )
    }
}

#[inline]
pub fn lift_maclaurin<T: Real>(x: T, coefficients: &[f64]) -> T {
    let x0 = x.val();
    let (mut f0, mut f1, mut f2) = (0.0, 0.0, 0.0);
    for &coefficient in coefficients.iter().rev() {
        f2 = f2 * x0 + 2.0 * f1;
        f1 = f1 * x0 + f0;
        f0 = f0 * x0 + coefficient;
    }
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() {
            return T::from_f64(f0);
        }
        return T::from_f64(f0) + (x - x0) * f1;
    }
    T::lift_jet2::<1>(
        &[x],
        f0,
        &Jet2Term {
            grad: [ScaledJetCoeff::from_f64(f1)],
            hess: [[ScaledJetCoeff::from_f64(f2)]],
        },
    )
}

// Carry the rounding residual through (a * (hi + lo) + b) / c. The
// downward recurrence otherwise accumulates more than a few ulps at x=32.
pub fn moment_step(a: f64, hi: f64, lo: f64, b: f64, c: f64) -> (f64, f64) {
    let product = a * hi;
    let sum = product + b;
    let z = sum - product;
    let error = (product - (sum - z)) + (b - z);
    let tail = a.mul_add(hi, -product) + a * lo + error;
    let q = sum / c;
    let r = ((-q).mul_add(c, sum) + tail) / c;
    let value = q + r;
    (value, (q - value) + r)
}

// M_m(x) = integral_0^1 w^m exp(-x*w) dw, |x| <= 32. Two extra
// moments give exact local derivatives M'_m = -M_(m+1), M''_m = M_(m+2).
pub fn exponential_moment_values(x: f64) -> [f64; 28] {
    let ex = (-x).exp();
    let mut moments = [0.0; 28];
    let split = if x < 0.0 { (-x) as usize } else { 0 }.min(27);
    if x < 0.0 {
        moments[0] = -(-x).exp_m1() / x;
        let mut lo = 0.0;
        for m in 1..=split {
            (moments[m], lo) = moment_step(m as f64, moments[m - 1], lo, -ex, x);
        }
        if split == 27 {
            return moments;
        }
    }
    // Expansion about w=1. Its 96-term relative tail at |x|=32 is <1e-33;
    // for negative x the upward/downward split keeps each recurrence stable.
    let (mut top, mut lo) = (1.0, 0.0);
    for k in (1..=96).rev() {
        let d = (28 + k) as f64;
        (top, lo) = moment_step(x, top, lo, d, d);
    }
    (moments[27], lo) = moment_step(ex, top, lo, 0.0, 28.0);
    let stop = if x < 0.0 { split + 1 } else { 0 };
    for m in (stop + 1..=27).rev() {
        (moments[m - 1], lo) = moment_step(x, moments[m], lo, ex, m as f64);
    }
    moments
}

pub fn local_moment_jets<T: Real>(x: T) -> [T; 26] {
    let moments = exponential_moment_values(x.val());
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() {
            return std::array::from_fn(|m| T::from_f64(moments[m]));
        }
        let dx = x - x.val();
        std::array::from_fn(|m| T::from_f64(moments[m]) - dx * moments[m + 1])
    } else {
        std::array::from_fn(|m| {
            T::lift_jet2(
                &[x],
                moments[m],
                &Jet2Term {
                    grad: [ScaledJetCoeff::from_f64(-moments[m + 1])],
                    hess: [[ScaledJetCoeff::from_f64(moments[m + 2])]],
                },
            )
        })
    }
}

// E(-x) = integral_0^1 exp(-x u) du, including both jets at zero.
pub fn decay_ratio<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        // Retain the original scalar division/Horner order for the primal.
        let mut p = 1.0;
        for n in (2..=25).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p, &DECAY_RATIO_COEFFS)
    } else {
        -(-x).exp_m1() / x
    }
}

pub fn decay_moment2<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let mut p = 1.0;
        for n in (3..=26).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p * 0.5, &DECAY_MOMENT2_COEFFS)
    } else {
        (T::one() + (-x).exp_m1() / x) / x
    }
}

pub fn integrated_decay_square<T: Real>(x: T) -> T {
    if x.val().abs() <= 2.0 {
        // Preserve the original power-sum primal, including coefficient rounding.
        let (mut power, mut sum) = (1.0, DECAY_SQUARE_COEFFS[0]);
        for &coefficient in &DECAY_SQUARE_COEFFS[1..] {
            power *= x.val();
            sum += power * coefficient;
        }
        lift_series(x, sum, &DECAY_SQUARE_COEFFS)
    } else {
        ((T::one() + (-x).exp_m1() * 2.0 / x - (-x * 2.0).exp_m1() / (x * 2.0)) / x) / x
    }
}

pub fn log_ratio<T: Real>(r: T) -> T {
    const COEFFICIENTS: [f64; 45] = {
        let mut c = [0.0; 45];
        let mut sign = 1.0;
        let mut n = 0;
        while n < c.len() {
            c[n] = sign / (n + 1) as f64;
            sign = -sign;
            n += 1;
        }
        c
    };
    if r.val().abs() <= 0.25 {
        lift_maclaurin(r, &COEFFICIENTS)
    } else {
        // Normalize the denominator to reduce reverse-Hessian cancellation.
        let scale = r.val();
        (r.ln_1p() / scale) / (r / scale)
    }
}

pub fn annuity<T: Real>(r: T, n: usize) -> T {
    if n == 0 {
        return T::zero();
    }
    let n = n as f64;
    decay_ratio(r.ln_1p() * n) * log_ratio(r) * n
}

pub fn exponential_moments<T: Real>(x: T) -> [T; 26] {
    if x.val().abs() <= 32.0 {
        return local_moment_jets(x);
    }
    let neg_exp = |w: T| {
        if w.val() > 1500.0 {
            T::zero()
        } else {
            (-w).exp()
        }
    };
    let ex = neg_exp(x);
    let mut moments = [T::zero(); 26];
    moments[0] = decay_ratio(x);
    for m in 1..moments.len() {
        moments[m] = (moments[m - 1] * m as f64 - ex) / x;
    }
    moments
}

pub fn exponential_b<T: Real>(a: T, b: T, t: f64) -> T {
    let (x, y) = (a * t, b * t);
    if x.val().abs() <= 32.0 && y.val().abs() <= 0.5 {
        lift_kernel2(
            x,
            y,
            exponential_b_kernel,
            exponential_b_kernel,
            exponential_b_kernel,
        ) * (t * t)
    } else if (x.val() > 8.0 && x.val() + y.val() > 4.0)
        || (x.val().abs() > 32.0 && y.val().abs() <= 0.5)
    {
        // Avoid divided-difference cancellation and underflowed moment coefficients.
        let one_minus_ex = if x.val() > 1500.0 {
            T::one()
        } else {
            -(-x).exp_m1()
        };
        let tail = if y.val() >= -0.5 {
            let x_ex = if x.val() > 1500.0 {
                T::zero()
            } else {
                x * (-x).exp()
            };
            x_ex * decay_ratio(y)
        } else if x.val() > 1500.0 && (x + y).val() > 1500.0 {
            T::zero()
        } else {
            // Combine the exponentials before the negative-y decay ratio can overflow.
            let ex = if x.val() > 1500.0 {
                T::zero()
            } else {
                (-x).exp()
            };
            let exy = if (x + y).val() > 1500.0 {
                T::zero()
            } else {
                (-(x + y)).exp()
            };
            (x * (ex - exy)) / y
        };
        (((one_minus_ex - tail) / x) / (x + y)) * (t * t)
    } else {
        (decay_ratio(x) - decay_ratio(x + y)) / y * (t * t)
    }
}

pub fn exponential_b_kernel<T: Real>(x: T, y: T) -> T {
    let moments = exponential_moments(x);
    let mut sum = T::zero();
    for n in (0..=24).rev() {
        sum = -y * sum + moments[n + 1] * INV_FACTORIAL[n + 1];
    }
    sum
}

pub fn integrated_b_product<T: Real>(a: T, b: T, t: f64) -> T {
    let (x, y) = (a * t, b * t);
    let sum = if x.val().abs().min(y.val().abs()) <= 0.5 && x.val().abs().max(y.val().abs()) <= 32.0
    {
        lift_kernel2(x, y, b_product_kernel, b_product_kernel, b_product_kernel)
    } else {
        // Keep wide-seeded quotients in T outside the bounded local kernel.
        b_product_kernel(x, y)
    };
    sum * (t * t * t)
}

pub fn b_product_kernel<T: Real>(mut x: T, mut y: T) -> T {
    if x.val().abs() > y.val().abs() {
        std::mem::swap(&mut x, &mut y);
    }
    if y.val().abs() <= 0.5 {
        let mut sum = T::zero();
        for p in (0..=24).rev() {
            let mut row = T::zero();
            for q in (0..=24 - p).rev() {
                row = -y * row + INV_FACTORIAL[q + 1] / (p + q + 3) as f64;
            }
            sum = -x * sum + row * INV_FACTORIAL[p + 1];
        }
        sum
    } else if x.val().abs() <= 0.5 {
        let moments = exponential_moments(y);
        let mut sum = T::zero();
        for p in (0..=24).rev() {
            let coefficient = (T::from_f64(1.0 / (p + 2) as f64) - moments[p + 1]) / y;
            sum = -x * sum + coefficient * INV_FACTORIAL[p + 1];
        }
        sum
    } else {
        ((T::one() - decay_ratio(x) - decay_ratio(y) + decay_ratio(x + y)) / x) / y
    }
}
