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

// A tangent over a live scalar needs the mixed partials of the polynomial
// itself, including its third derivative for a tangent over a Hessian.
fn horner<T: Real>(x: T, coefficients: &[f64]) -> T {
    coefficients.iter().rev().fold(T::zero(), |p, &a| p * x + a)
}

pub fn lift_series<T: Real>(x: T, value: f64, coefficients: &[f64]) -> T {
    if T::has_nested_derivatives() {
        let p = horner(x, coefficients);
        return (p - p.val()) + value;
    }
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

/// Lift a supplied value, gradient and Hessian. The callbacks define a local
/// quadratic only. Evaluate the live kernel for derivatives above order two.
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
    if T::has_nested_derivatives() {
        return horner(x, coefficients);
    }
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
    let mut moments = [0.0; 28];
    fill_moments(x, &mut moments);
    moments
}

fn fill_moments(x: f64, moments: &mut [f64]) {
    let ex = (-x).exp();
    let last = moments.len() - 1;
    let split = ((-x) as usize).min(last);
    if x < 0.0 {
        moments[0] = -(-x).exp_m1() / x;
        let mut lo = 0.0;
        for m in 1..=split {
            (moments[m], lo) = moment_step(m as f64, moments[m - 1], lo, -ex, x);
        }
        if split == last {
            return;
        }
    }
    // Expansion about w=1. Its 96-term relative tail at |x|=32 is <1e-33;
    // for negative x the upward/downward split keeps each recurrence stable.
    let (mut top, mut lo) = (1.0, 0.0);
    for k in (1..=96).rev() {
        let d = (moments.len() + k) as f64;
        (top, lo) = moment_step(x, top, lo, d, d);
    }
    (moments[last], lo) = moment_step(ex, top, lo, 0.0, moments.len() as f64);
    let stop = if x < 0.0 { split + 1 } else { 0 };
    for m in (stop + 1..=last).rev() {
        (moments[m - 1], lo) = moment_step(x, moments[m], lo, ex, m as f64);
    }
}

pub fn local_moment_jets<T: Real>(x: T) -> [T; 26] {
    let order = T::derivative_order();
    if order > 2 {
        // M_m^(j)(x) = (−1)^j M_(m+j)(x). One downward sweep supplies
        // the entire Taylor expansion, including the last two moments.
        let mut moments = vec![0.; 26 + order];
        fill_moments(x.val(), &mut moments);
        let dx = x - x.val();
        return std::array::from_fn(|m| {
            let mut jet = T::from_f64(moments[m + order]);
            for j in (1..=order).rev() {
                jet = T::from_f64(moments[m + j - 1]) - (jet / j as f64) * dx;
            }
            jet
        });
    }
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

/// Weights of the initial and long-run levels in the time average of a
/// mean-reverting process, with `x = speed * horizon`.
pub fn mean_reverting_weights<T: Real>(x: T) -> (T, T) {
    let initial_weight = decay_ratio(x);
    // 1 - initial_weight loses the entire drift for small kappa * expiry.
    let drift_weight = if x.val().abs() < 0.5 {
        x * decay_moment2(x)
    } else {
        T::one() - initial_weight
    };
    (initial_weight, drift_weight)
}

// Dimensionless Riccati perturbation integrals: B1, integral B1, the
// rho² part of B2/integral B2, and the B0² part of B2/integral B2.
// B2 is the coefficient of sigma² in B0 + sigma B1 + sigma² B2.
#[doc(hidden)]
pub fn cir_riccati_integrals<T: Real>(x: T) -> [T; 6] {
    if x.val().abs() < 1.0 {
        let mut out = [T::zero(); 6];
        let mut power_over_factorial = T::one();
        let mut two_power = 8.0;
        for n in 0..=24 {
            let n2 = (n + 2) as f64;
            let n3 = (n + 3) as f64;
            let n4 = (n + 4) as f64;
            let g1 = power_over_factorial / n2;
            let g2 = power_over_factorial / (2.0 * n3);
            let g11 = power_over_factorial * ((two_power - 2.0 * n3) / ((n + 1) as f64 * n2 * n3));
            for (sum, term) in out
                .iter_mut()
                .zip([g1, g1 / n3, g2, g2 / n4, g11, g11 / n4])
            {
                *sum += term;
            }
            power_over_factorial *= -x / (n + 1) as f64;
            two_power *= 2.0;
        }
        out
    } else if x.val() > 746. {
        // Exp(-x) has rounded to zero. Positive powers up to x^4
        // can overflow while all six integrals are still representable.
        let u = T::one() / x;
        let g = u * u;
        let h = g * u;
        [
            g,
            g * (T::one() - u * 2.),
            h,
            h * (T::one() - u * 3.),
            h,
            h * (T::one() - u * 2.5),
        ]
    } else {
        let e = (-x).exp();
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x3 * x;
        [
            (T::one() - (T::one() + x) * e) / x2,
            (x - 2.0 + (x + 2.0) * e) / x3,
            (T::one() - (T::one() + x + x2 * 0.5) * e) / x3,
            (x - 3.0 + (T::from_f64(3.0) + x * 2.0 + x2 * 0.5) * e) / x4,
            (T::one() - e * e - x * e * 2.0) / x3,
            (x - 2.5 + (T::one() + x) * e * 2.0 + e * e * 0.5) / x4,
        ]
    }
}

/// Time average of the mean-reverting level, with `x = speed * horizon`.
pub fn mean_reverting_average<T: Real>(initial: T, target: T, x: T) -> T {
    let (a, b) = mean_reverting_weights(x);
    // At stationarity two rounded products can move an exactly ATM strike.
    // Retain the smaller weight when the two levels have independent seeds.
    if initial.val() != target.val() {
        initial * a + target * b
    } else if a.val() < b.val() {
        (initial - target).mul_add(a, target)
    } else {
        (target - initial).mul_add(b, initial)
    }
}

// Taylor coefficients of the initial and target weights in x = k*T.
// Derivatives of the dimensionless weights are well scaled, even when
// differentiating their composition with k*T directly would overflow.
fn cir_weight_coefficients(x: ScaledJetCoeff) -> [[ScaledJetCoeff; 4]; 2] {
    use ql_ad::{Dual2, Jet1};
    let w = ScaledJetCoeff::from_f64;
    if x.to_f64() > 746. {
        let u = w(1.) / x;
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u3 * u;
        let u5 = u4 * u;
        let a = [u3, u4 * -3., u5 * 6., u5 * u * -10.];
        let b = [u2, u3 * -2., u4 * 3., u5 * -4.];
        return [a, std::array::from_fn(|i| b[i] - a[i] * 2.5)];
    }
    let z = Jet1::<Dual2<1>>::variable(Dual2::variable(x.to_f64(), 0));
    let [_, _, _, _, g, h] = cir_riccati_integrals(z);
    let [a, b] = [g, h].map(|v| {
        [
            w(v.v.val),
            w(v.dv.val),
            w(v.dv.d1[0]) * 0.5,
            w(v.dv.d2[0][0]) / 6.,
        ]
    });
    // Keep x in the scaled domain for the target weight x*h.
    [
        a,
        [x * b[0], b[0] + x * b[1], b[1] + x * b[2], b[2] + x * b[3]],
    ]
}

fn scaled_cir_variance<T: Real>(initial: T, speed: T, target: T, sigma: T, time: T) -> T {
    let k = ScaledJetCoeff::from_f64(speed.val());
    let dk = speed - speed.val();
    let dt = time - time.val();
    let order = if !dk.has_nonzero_derivative_lanes() && !dt.has_nonzero_derivative_lanes() {
        0
    } else {
        T::derivative_order()
    };
    let x = k * time.val();
    if order > 3 {
        let one = ScaledJetCoeff::from_f64(1.);
        if x.to_f64() > 746. {
            // u = 1/(kT) in scaled units, r = change of u relative to its base.
            let u = one / x;
            let r = T::one() / ((dk / speed.val() + 1.) * (dt / time.val() + 1.));
            let u2 = u * u;
            return T::sum_products(&[
                (u2 * u, [sigma, sigma, time, initial, r, r, r]),
                (u2, [sigma, sigma, time, target, r, r, T::one()]),
                (u2 * u * -2.5, [sigma, sigma, time, target, r, r, r]),
            ]);
        }
        let [_, _, _, _, g, h] = cir_riccati_integrals(speed * time);
        return T::sum_products(&[
            (one, [sigma, sigma, time, initial, g, T::one(), T::one()]),
            (one, [sigma, sigma, time, target, h, speed, time]),
        ]);
    }
    let coeffs = cir_weight_coefficients(x);
    // Expand (dk*T + k0*dt)^n with all factors separate. Each term
    // includes the overall sigma² T and is rounded only after contraction.
    let mut terms = Vec::with_capacity((order + 1) * (order + 2));
    for (level, weights) in [initial, target].into_iter().zip(coeffs) {
        for (n, &c) in weights[..=order].iter().enumerate() {
            let mut coefficient = c;
            for j in 0..=n {
                let mut factors = [T::one(); 10];
                factors[..4].copy_from_slice(&[sigma, sigma, time, level]);
                factors[4..4 + j].fill(dt);
                factors[4 + j..].as_chunks_mut::<2>().0[..n - j].fill([dk, time]);
                terms.push((coefficient, factors));
                coefficient = coefficient * k * (n - j) as f64 / (j + 1) as f64;
            }
        }
    }
    T::sum_products(&terms)
}

/// Variance of the time average of a CIR process. The initial and target
/// levels have separate, nonnegative weights even when mean reversion is tiny.
pub fn variance_of_cir_average<T: Real>(
    initial: T,
    speed: T,
    target: T,
    sigma: T,
    horizon: T,
) -> T {
    if horizon.val() < 0. {
        return T::zero();
    }
    if speed.val() * horizon.val() > 746.
        || [initial, target, speed, sigma, horizon]
            .iter()
            .any(|v| v.val() != 0. && !(1e-45..=1e45).contains(&v.val().abs()))
    {
        return scaled_cir_variance(initial, speed, target, sigma, horizon);
    }
    let x = speed * horizon;
    let (a, b) = if x.val().abs() < 1. {
        let [_, _, _, _, g, h] = cir_riccati_integrals(x);
        (g, x * h)
    } else {
        // Avoid x^4 in the denominator at long horizons.
        let a = (decay_ratio(x * 2.) - (-x).exp()) * 2. / x / x;
        (a, integrated_decay_square(x) - a)
    };
    sigma * sigma * horizon * (initial * a + target * b)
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
        if T::derivative_order() > 2 {
            return exponential_b_kernel(x, y) * (t * t);
        }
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

/// Local squared divided difference of two exponential loadings.
/// For `0 <= m <= 80` and `|d| <= 0.25`, integrates
/// `exp(-m u) * 2 (cosh(d u) - 1) / d²` over the unit interval.
/// The removable value at `d = 0` integrates `u² exp(-m u)`.
pub fn exponential_difference_square<T: Real>(m: T, d: T) -> T {
    let moments = exponential_moments(m);
    let d2 = d * d;
    let mut norm = T::zero();
    for j in (1..=8).rev() {
        norm = d2 * norm + moments[2 * j] * (2. * INV_FACTORIAL[2 * j]);
    }
    norm
}

/// Integrate time-dependent OU loadings on `[0,t]` using a 32-point rule.
/// The slowest reversion is `a >= 0`. After forty decay times the loadings
/// are sampled at the limiting endpoint for the remaining time.
pub fn integrate_loadings(a: f64, t: f64, mut add: impl FnMut(f64, f64)) {
    let stop = if a > 0. { t.min(40. / a) } else { t };
    let rule = crate::quadrature::gauss_legendre(32);
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        add((1. + node) * 0.5 * stop, weight * 0.5 * stop);
    }
    if stop < t {
        add(t, t - stop);
    }
}

/// Moments of the difference of two nearly offsetting bond loadings with
/// `0 <= a <= b`. At elapsed time `u`, `exposure(u)` supplies the delay and
/// tenor of `A(k) = exp(-k * delay) * B(k, tenor)`. Either delay or tenor
/// increases with elapsed time while the other stays constant.
///
/// Returns the integrals of `[A(a), D, A(a)^2, A(a) D, D²]`, where
/// `D = (A(a) - A(b)) / (b - a)` including the limit at equal rates.
pub fn b_difference_moments<T: Real>(
    a: T,
    b: T,
    t: f64,
    exposure: impl Fn(f64) -> (f64, f64),
) -> [T; 5] {
    let gap = b - a;
    let loading = |k: T, dt: f64| decay_ratio(k * dt) * dt;
    let (mut ma, mut md) = (T::zero(), T::zero());
    let (mut aa, mut ad, mut dd) = (T::zero(), T::zero(), T::zero());
    integrate_loadings(a.val(), t, |u, weight| {
        let (delay, tenor) = exposure(u);
        let base = loading(a, tenor);
        // D = (A(a) - A(b)) / (b - a) stays finite at equal reversions.
        let d = exponential_b(a, gap, tenor) + loading(gap, delay) * loading(b, tenor);
        let w = (-a * (2. * delay)).exp() * weight;
        aa += base * base * w;
        ad += base * d * w;
        dd += d * d * w;
        let first = (-a * delay).exp() * weight;
        ma += base * first;
        md += d * first;
    });
    [ma, md, aa, ad, dd]
}

/// For the same bond loadings as [`b_difference_moments`], decompose
/// the variance without subtracting nearly equal covariances.
/// Returns `(mean, parallel, residual)` for `X = sigma*A(a) - eta*A(b)`.
/// The integrals of X and X² are `mean` and `parallel² + residual`.
pub fn b_difference_parts<T: Real>(
    a: T,
    b: T,
    sigma: T,
    eta: T,
    t: f64,
    exposure: impl Fn(f64) -> (f64, f64),
) -> (T, T, T) {
    let gap = b - a;
    let [ma, md, mut aa, ad, mut dd] = b_difference_moments(a, b, t, exposure);
    // Project onto the larger component. The perpendicular component
    // is quadratic in the smaller coefficient, including at a tie.
    let (mut x, mut y) = (sigma - eta, eta * gap);
    let mean = x * ma + y * md;
    if x.val().abs() * aa.val().sqrt() < y.val().abs() * dd.val().sqrt() {
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut aa, &mut dd);
    }
    if aa.val() == 0. {
        return (mean, T::zero(), y * y * dd);
    }
    let length = aa.sqrt();
    let projection = ad / length;
    let parallel = x * length + y * projection;
    let residual = y * y * (dd - projection * projection).max_val(T::zero());
    (mean, parallel, residual)
}

/// Standard deviation of a component with signed loading p and independent
/// residual variance. Rationalization keeps the linear derivative of |p|
/// when the residual is tiny relative to p².
pub fn projected_std_dev<T: Real>(p: T, residual: T) -> T {
    let (x, v) = (p.val(), residual.val());
    let wide = (x != 0. && !(x * x).is_normal()) || x * x + v > f64::MAX * 0.25;
    if wide && x.is_finite() && v.is_finite() && v >= 0. {
        // The standard deviation and its contracted risk can both fit
        // when the variance or its reciprocal cube does not.
        let value = x.hypot(v.sqrt());
        let inv = ScaledJetCoeff::from_f64(1.) / value;
        if T::derivative_order() > 2 {
            let unit = T::sum_products(&[(inv, [p])]);
            let variance = T::sum_products(&[(inv * inv, [residual])]);
            let norm = (unit * unit + variance).sqrt();
            let active = if x.abs() >= value * 0.5 {
                p.abs() + T::sum_products(&[(inv, [residual, T::one() / (norm + unit.abs())])])
            } else {
                norm * value
            };
            return T::from_f64(value) + (active - active.val());
        }
        let cube = inv * inv * inv;
        return T::lift_jet2_fn(
            &[p, residual],
            value,
            |i| inv * if i == 0 { x } else { 0.5 },
            |i, j| match i + j {
                0 => cube * v,
                1 => cube * x * -0.5,
                _ => cube * -0.25,
            },
        );
    }
    let vol = (p * p + residual).sqrt();
    if p.val() == 0. || vol.val() == 0. {
        vol
    } else {
        p.abs() + residual / (vol + p.abs())
    }
}

pub fn integrated_b_product<T: Real>(a: T, b: T, t: f64) -> T {
    let (x, y) = (a * t, b * t);
    let sum = if T::derivative_order() <= 2
        && x.val().abs().min(y.val().abs()) <= 0.5
        && x.val().abs().max(y.val().abs()) <= 32.0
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
