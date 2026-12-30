//! Adaptive & orthogonal quadratures, oscillatory Filon integration, 2D iterated
//! integration, Cash–Karp RK45 adaptive ODE solver, and Diethelm–Ford–Freed
//! fractional Adams solver matching QuantLib `ql/math/integrals` and `ql/math/ode`.
//!
//! Adaptive meshes and error estimates use primal values. AD differentiates
//! the accepted mesh. When a small or zero primal conceals oscillating
//! sensitivities, check convergence using a fixed mesh, for example
//! [`gauss_jacobi`] with both parameters zero and increasing order.

use crate::solvers::MathError;
use ql_ad::{Real, ScaledJetCoeff};

/// Result of an adaptive quadrature call with error estimate and evaluation count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadratureReport<T: Real> {
    pub value: T,
    pub estimated_error: f64,
    pub evaluations: usize,
}

fn checked_value<T: Real>(value: T) -> Result<T, MathError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(MathError::NonFiniteEvaluation)
}

// A rejected panel or ODE step must leave the preceding path intact.
// Function evaluation counts and any other callback effects still advance.
fn adaptive_trial<T>(
    trial: impl FnOnce() -> Result<Option<T>, MathError>,
) -> Result<Option<T>, MathError> {
    match ql_ad::TapeScope::rollback_on_err(|| trial().map_err(Some)?.ok_or(None)) {
        Ok(value) => Ok(Some(value)),
        Err(None) => Ok(None),
        Err(Some(e)) => Err(e),
    }
}

// Allow room for the unnormalized Lobatto weights and for subnormal
// samples that a long interval can return to the normal range.
fn needs_scaled_panel<T: Real>(half: f64, values: &[T]) -> bool {
    !(f64::MIN_POSITIVE * 4096. ..=2.0_f64.powi(128)).contains(&half)
        || values.iter().any(|v| {
            let x = v.val().abs();
            x > f64::MAX / 4096. || (x > 0. && x < f64::MIN_POSITIVE * 4096.)
        })
}

#[cold]
fn scaled_panel<T: Real, const N: usize>(
    a: f64,
    b: f64,
    y: &[T; N],
    center: usize,
    weight: impl Fn(usize) -> f64,
) -> T {
    let width = ScaledJetCoeff::from_f64(b) - ScaledJetCoeff::from_f64(a);
    // Complete the unit mass before rounding subnormal half-way cases.
    let half = width.scale_exp2(-1);
    let mut remaining = ScaledJetCoeff::from_f64(2.);
    let mut terms: [_; N] = std::array::from_fn(|i| {
        let w = if i == center {
            ScaledJetCoeff::ZERO
        } else {
            ScaledJetCoeff::from_f64(weight(i))
        };
        remaining = remaining - w;
        (half * w, [y[i]])
    });
    terms[center].0 = half * remaining;
    T::sum_products(&terms)
}

// 17-digit QUADPACK G7-K15 abscissae and weights on [-1, 1] (symmetric: 0..=7 from 0 outward).
const K15_T: [f64; 8] = [
    0.0,
    0.207_784_955_007_898_48,
    0.405_845_151_377_397_2,
    0.586_087_235_467_691_1,
    0.741_531_185_599_394_5,
    0.864_864_423_359_769_1,
    0.949_107_912_342_758_5,
    0.991_455_371_120_812_6,
];

const G7_W: [f64; 4] = [
    0.417_959_183_673_469_4,
    0.381_830_050_505_118_9,
    0.279_705_391_489_276_67,
    0.129_484_966_168_869_7,
];

const K15_W: [f64; 8] = [
    0.209_482_141_084_727_83,
    0.204_432_940_075_298_9,
    0.190_350_578_064_785_4,
    0.169_004_726_639_267_9,
    0.140_653_259_715_525_92,
    0.104_790_010_322_250_18,
    0.063_092_092_629_978_56,
    0.022_935_322_010_529_225,
];

#[allow(clippy::too_many_arguments)]
fn gk15_recursive<T: Real, F: FnMut(f64) -> T>(
    f: &mut F,
    a: f64,
    b: f64,
    tol: f64,
    relative: f64,
    max_evals: usize,
    evals: &mut usize,
    err_accum: &mut f64,
    depth: usize,
) -> Result<T, MathError> {
    if *evals + 15 > max_evals {
        return Err(MathError::MaxIterations);
    }
    let half = b.midpoint(-a);
    let center = a.midpoint(b);

    let panel = adaptive_trial(|| {
        let mut y = [T::zero(); 15];
        y[0] = checked_value(f(center))?;
        let order = [2, 4, 6, 1, 3, 5, 7];
        for j in order {
            let t = half * K15_T[j];
            let (left, right) = (f(center - t), f(center + t));
            y[2 * j - 1] = checked_value(left)?;
            y[2 * j] = checked_value(right)?;
        }
        let scaled = needs_scaled_panel(half, &y);
        let mut g7 = 0.;
        let mut k15 = T::zero();
        if !scaled {
            g7 = y[0].val() * G7_W[0];
            k15 = y[0] * K15_W[0];
            for j in order {
                let pair = y[2 * j - 1] + y[2 * j];
                if j % 2 == 0 {
                    g7 += pair.val() * G7_W[j / 2];
                }
                k15 += pair * K15_W[j];
            }
            k15 = k15 * half;
            g7 *= half;
        }
        if scaled || !k15.all_lanes_finite() || !g7.is_finite() {
            k15 = scaled_panel(a, b, &y, 0, |i| K15_W[i.div_ceil(2)]);
            g7 = scaled_panel(a, b, &y.map(Real::val), 0, |i| {
                let j = i.div_ceil(2);
                if j % 2 == 0 { G7_W[j / 2] } else { 0. }
            });
        }
        let error = checked_value((k15.val() - g7).abs())?;
        Ok((error <= tol + relative * k15.val().abs()).then_some((k15, error)))
    })?;
    *evals += 15;
    if let Some((value, error)) = panel {
        *err_accum += error;
        Ok(value)
    } else {
        if *evals + 30 > max_evals || !(a < center && center < b) || depth >= 256 {
            return Err(MathError::MaxIterations);
        }
        let half_tol = 0.5 * tol;
        if relative == 0. && !(half_tol > 0.0 && half_tol < tol) {
            return Err(MathError::MaxIterations);
        }
        let left = gk15_recursive(
            f,
            a,
            center,
            half_tol,
            relative,
            max_evals,
            evals,
            err_accum,
            depth + 1,
        )?;
        let right = gk15_recursive(
            f,
            center,
            b,
            half_tol,
            relative,
            max_evals,
            evals,
            err_accum,
            depth + 1,
        )?;
        Ok(left + right)
    }
}

/// Adaptive 15-point Gauss–Kronrod (G7–K15) quadrature on `[a, b]` with diagnostics,
/// matching `QuantLib::GaussKronrodAdaptive`.
pub fn gauss_kronrod_integrate_report<T: Real, F: FnMut(f64) -> T>(
    f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    max_evals: usize,
) -> Result<QuadratureReport<T>, MathError> {
    gauss_kronrod_integrate_report_with_relative_tol(f, a, b, abs_tol, 0., max_evals)
}

/// As above, with a relative error allowance on each accepted panel. For
/// a nonnegative integrand these relative panel allowances also sum to a
/// relative allowance on the whole integral; this is an error estimate.
pub fn gauss_kronrod_integrate_report_with_relative_tol<T: Real, F: FnMut(f64) -> T>(
    mut f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    relative_tol: f64,
    max_evals: usize,
) -> Result<QuadratureReport<T>, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !a.is_finite()
            || !b.is_finite()
            || !abs_tol.is_finite()
            || abs_tol < 0.
            || !relative_tol.is_finite()
            || relative_tol < 0.
            || (relative_tol == 0. && abs_tol == 0.)
        {
            return Err(MathError::NotBracketed);
        }
        if max_evals < 15 {
            return Err(MathError::MaxIterations);
        }
        if a == b {
            return Ok(QuadratureReport {
                value: T::zero(),
                estimated_error: 0.0,
                evaluations: 0,
            });
        }
        let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
        let mut evals = 0;
        let mut err_accum = 0.0;
        let val = gk15_recursive(
            &mut f,
            lo,
            hi,
            abs_tol,
            relative_tol,
            max_evals,
            &mut evals,
            &mut err_accum,
            0,
        )?;
        Ok(QuadratureReport {
            value: checked_value(val * sign)?,
            estimated_error: checked_value(err_accum)?,
            evaluations: evals,
        })
    })
}

/// Adaptive 15-point Gauss–Kronrod (G7–K15) quadrature on `[a, b]`.
pub fn gauss_kronrod_integrate<T: Real, F: FnMut(f64) -> T>(
    f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    max_evals: usize,
) -> Result<T, MathError> {
    Ok(gauss_kronrod_integrate_report(f, a, b, abs_tol, max_evals)?.value)
}

fn lobatto_estimate<T: Real>(lo: f64, hi: f64, y: [T; 7], scaled: bool) -> T {
    if !scaled {
        let [a, b, c, d, e, f, g] = y;
        let v = ((a + g) * 77.0 + (b + f) * 432.0 + (c + e) * 625.0 + d * 672.0)
            * (hi.midpoint(-lo) / 1470.0);
        if v.all_lanes_finite() {
            return v;
        }
    }
    scaled_panel(lo, hi, &y, 3, |i| {
        [77., 432., 625., 672.][i.min(6 - i)] / 1470.
    })
}

fn lobatto_panel<T: Real>(
    f: &mut impl FnMut(f64) -> T,
    x: [f64; 7],
    y: [T; 7],
    mut tol: f64,
    convergence: Option<f64>,
    max_evals: usize,
    evals: &mut usize,
) -> Result<T, MathError> {
    if y.iter().any(|v| !v.all_lanes_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let h = x[6].midpoint(-x[0]);
    let scaled = needs_scaled_panel(h, &y);
    let f0 = y.map(Real::val);
    let fine = lobatto_estimate(x[0], x[6], f0, scaled);
    let coarse = if scaled {
        scaled_panel(x[0], x[6], &f0, 3, |i| [1., 0., 5., 0.][i.min(6 - i)] / 6.)
    } else {
        (f0[0] + f0[6] + (f0[2] + f0[4]) * 5.) * (h / 6.)
    };
    if let Some(estimate) = convergence {
        let r = (fine - estimate).abs() / (coarse - estimate).abs();
        if r > 0. && r < 1. {
            tol /= r;
        }
    }
    let diff = fine - coarse;
    let acc = tol / f64::EPSILON;
    let converged = if acc.is_finite() {
        std::hint::black_box(acc + diff) == acc
    } else {
        diff.abs() <= tol
    };
    if converged || x[1] <= x[0] || x[6] <= x[5] {
        if !(x[0] < x[3] && x[3] < x[6]) {
            return Err(MathError::MaxIterations);
        }
        return checked_value(lobatto_estimate(x[0], x[6], y, scaled));
    }
    let mut child = |i: usize| {
        if *evals + 5 > max_evals {
            return Err(MathError::MaxIterations);
        }
        let z = lobatto_nodes(x[i], x[i + 1]);
        let v = [y[i], f(z[1]), f(z[2]), f(z[3]), f(z[4]), f(z[5]), y[i + 1]];
        *evals += 5;
        lobatto_panel(f, z, v, tol, None, max_evals, evals)
    };
    let mut total = child(0)?;
    for i in 1..6 {
        total += child(i)?;
    }
    Ok(total)
}

fn lobatto_nodes(a: f64, b: f64) -> [f64; 7] {
    let alpha = (2.0_f64 / 3.0).sqrt();
    let beta = 1.0 / 5.0_f64.sqrt();
    let m = a.midpoint(b);
    let h = b.midpoint(-a);
    [
        a,
        m - alpha * h,
        m - beta * h,
        m,
        m + beta * h,
        m + alpha * h,
        b,
    ]
}

/// Adaptive 4-point Gauss–Lobatto quadrature with Gander–Gautschi 7/13-point Kronrod
/// extension matching `QuantLib::GaussLobattoIntegral`.
pub fn gauss_lobatto_integrate_with_options<T: Real, F: FnMut(f64) -> T>(
    mut f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: Option<f64>,
    use_convergence_estimate: bool,
    max_evals: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !a.is_finite() || !b.is_finite() || !abs_tol.is_finite() || abs_tol <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        if let Some(rt) = rel_tol
            && (!rt.is_finite() || rt <= 0.0)
        {
            return Err(MathError::NotBracketed);
        }
        if max_evals < 15 {
            return Err(MathError::MaxIterations);
        }
        if a == b {
            return Ok(T::zero());
        }
        let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };

        let x = lobatto_nodes(lo, hi);
        let y = x.map(&mut f);
        // Only the seven shared samples enter the accepted quadrature.
        let extra = ql_ad::TapeScope::probe(|| {
            let h = hi.midpoint(-lo);
            let mut values = [0.; 6];
            for (ij, t) in [
                0.942_882_415_695_479_7,
                0.641_853_342_345_781_3,
                0.236_383_199_662_149_88,
            ]
            .into_iter()
            .enumerate()
            {
                values[2 * ij] = checked_value(f(x[3] - t * h))?.val();
                values[2 * ij + 1] = checked_value(f(x[3] + t * h))?.val();
            }
            Ok(values)
        })?;
        let [y1, y3, y5, y7, y9, y11, y13] = y.map(Real::val);
        let [f1, f2, f3, f4, f5, f6] = extra;
        let marks = [y1, f1, y3, f3, y5, f5, y7, f6, y9, f4, y11, f2, y13];
        let weights = [
            0.015_827_191_973_480_183,
            0.094_273_840_218_850_05,
            0.155_071_987_336_585_4,
            0.188_821_573_960_182_45,
            0.199_773_405_226_858_53,
            0.224_926_465_333_339_53,
            0.242_611_071_901_407_73,
        ];
        let h = hi.midpoint(-lo);
        let acc_est = if needs_scaled_panel(h, &marks) {
            scaled_panel(lo, hi, &marks, 6, |i| weights[i.min(12 - i)])
        } else {
            let mut sum = 0.;
            for i in 0..6 {
                sum += weights[i] * (marks[i] + marks[12 - i]);
            }
            h * (sum + weights[6] * marks[6])
        };
        let tol = if let Some(rt) = rel_tol {
            if acc_est == 0. && extra.iter().any(|v| *v != 0.) {
                return Err(MathError::Singular);
            }
            abs_tol.min(acc_est.abs() * rt.max(f64::EPSILON))
        } else {
            abs_tol
        };
        let mut evals = 13;
        let integral = lobatto_panel(
            &mut f,
            x,
            y,
            tol,
            use_convergence_estimate.then_some(acc_est),
            max_evals,
            &mut evals,
        )?;
        checked_value(integral * sign)
    })
}

/// Adaptive 4-point Gauss–Lobatto quadrature on `[a, b]` (`QuantLib::GaussLobattoIntegral`).
pub fn gauss_lobatto_integrate<T: Real, F: FnMut(f64) -> T>(
    f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    max_evals: usize,
) -> Result<T, MathError> {
    gauss_lobatto_integrate_with_options(f, a, b, abs_tol, None, true, max_evals)
}

struct DeSample<T> {
    first: T,
    second: Option<T>,
    weight: f64,
}

// Both double-exponential rules start with unit spacing and then add
// only odd nodes. The finite rule pairs its two rays, the half-infinite
// rule walks the negative ray before the positive one.
fn double_exponential<T: Real>(
    half: Option<f64>,
    rel_tol: f64,
    max_refinements: usize,
    mut sample: impl FnMut(f64) -> Result<Option<DeSample<T>>, MathError>,
) -> Result<T, MathError> {
    let (rays, min_tail, tail_factor): (&[f64], _, _) = if half.is_some() {
        (&[1.], 4, 1.)
    } else {
        (&[-1., 1.], 3, 0.1)
    };
    let tol = rel_tol.max(4. * f64::EPSILON);
    let width = half.unwrap_or(1.);
    let mut h = 1.;
    let (mut sum, mut l1) = (0., 0.);
    let (mut prev, mut prev_diff) = (0., f64::INFINITY);
    let mut shift = 0_i32;
    let mut risks = Vec::new();
    for level in 0..=max_refinements {
        let (mut layer, mut norm) = (0., 0.);
        let mut add = |node: DeSample<T>| -> Result<_, MathError> {
            let DeSample {
                first,
                second,
                weight,
            } = node;
            let w = ScaledJetCoeff::from_f64(weight);
            // The chosen mesh must depend only on cash. A derivative can
            // have an entirely different exponent. Contract the live terms
            // with their final mesh weights once the step is known.
            for x in [Some(first), second].into_iter().flatten() {
                if x.has_nonzero_derivative_lanes() {
                    let change = x - x.val();
                    if half.is_some() {
                        risks.push((w, [change]));
                    } else {
                        // This rule checks the transformed half-line
                        // integrand, including its stored sensitivities.
                        risks.push((
                            ScaledJetCoeff::from_f64(1.),
                            [checked_value(change * weight)?],
                        ));
                    }
                }
            }
            let a = first.val();
            let b = second.map_or(0., Real::val);
            let peak = a.abs().max(b.abs());
            let room = f64::MAX * 2_f64.powi(-65) / weight.max(1.);
            if shift == 0 && l1 + norm == 0. && peak > 0. && peak < f64::MIN_POSITIVE * 4096. {
                shift = 512;
            }
            if shift >= 0 && peak > room * 2_f64.powi(-shift) {
                let unit = 2_f64.powi(-64 - shift);
                shift = -64;
                sum *= unit;
                layer *= unit;
                l1 *= unit;
                norm *= unit;
                prev *= unit;
                prev_diff *= unit;
            }
            let (v, mass) = if shift == 0 {
                ((a + b) * weight, (a.abs() + b.abs()) * weight)
            } else {
                let k = w.scale_exp2(i64::from(shift));
                (
                    (k * a + k * b).to_f64(),
                    (k * a.abs() + k * b.abs()).to_f64(),
                )
            };
            layer += v;
            norm += mass;
            Ok((v.abs(), l1 + norm))
        };
        if level == 0
            && let Some(center) = sample(0.)?
        {
            add(center)?;
        }
        for &ray in rays {
            let mut k = 1_usize;
            while let Some(node) = sample(ray * (k as f64 * h))? {
                let (size, running) = add(node)?;
                if level == 0 {
                    if running > 0.
                        && k >= min_tail
                        && size <= tail_factor * f64::EPSILON * running.max(f64::MIN_POSITIVE)
                    {
                        break;
                    }
                    k += 1;
                } else {
                    if running > 0.
                        && k as f64 * h > 2.
                        && h * size <= 0.1 * f64::EPSILON * (running * h).max(f64::MIN_POSITIVE)
                    {
                        break;
                    }
                    k += 2;
                }
            }
        }
        sum += layer;
        l1 += norm;
        if !sum.is_finite() || !l1.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let estimate = sum * h;
        let diff = (estimate - prev).abs();
        let limit = tol * (l1 * h).max(estimate.abs()).max(f64::MIN_POSITIVE);
        let error = if prev_diff > 0. && diff < prev_diff {
            (diff * (diff / prev_diff)).max(diff * f64::EPSILON.sqrt())
        } else {
            diff
        };
        // A vanishing integrand supplies no estimate of resolution.
        // As with the ray cutoff, retain the full window in this case.
        let min_level = if l1 == 0. { 5 } else { 2 };
        if (level >= min_level && error <= limit)
            || (level == max_refinements && diff <= 10. * limit)
        {
            let area = ScaledJetCoeff::from_f64(width) * h;
            let value = if shift == 0 && (width * h).is_normal() {
                sum * (width * h)
            } else {
                (area.scale_exp2(-i64::from(shift)) * sum).to_f64()
            };
            let cash = T::from_f64(value);
            if risks.is_empty() {
                return checked_value(cash);
            }
            for (w, _) in &mut risks {
                *w = *w * area;
            }
            return checked_value(cash + T::sum_products(&risks));
        }
        prev = estimate;
        prev_diff = diff;
        h *= 0.5;
    }
    Err(MathError::MaxIterations)
}

/// Takahasi–Mori double-exponential `tanh-sinh` quadrature on `[a, b]`
/// (`QuantLib::TanhSinhIntegral`), handling integrable endpoint singularities.
/// Adjacent floating-point limits admit only the rounded midpoint sample.
pub fn tanh_sinh_integrate<T: Real, F: FnMut(f64) -> T>(
    mut f: F,
    a: f64,
    b: f64,
    rel_tol: f64,
    max_refinements: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !a.is_finite() || !b.is_finite() || !rel_tol.is_finite() || rel_tol <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        if max_refinements == 0 {
            return Err(MathError::MaxIterations);
        }
        if a == b {
            return Ok(T::zero());
        }
        let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
        if lo.next_up() == hi {
            return checked_value(checked_value(f(lo.midpoint(hi)))? * (b - a));
        }
        let half = hi.midpoint(-lo);
        let value = double_exponential(Some(half), rel_tol, max_refinements, |t| {
            let c = std::f64::consts::FRAC_PI_2;
            if t == 0. {
                return Ok(Some(DeSample {
                    first: checked_value(f(lo.midpoint(hi)))?,
                    second: None,
                    weight: c,
                }));
            }
            let s = c * t.sinh();
            if s > 350. {
                return Ok(None);
            }
            let z = (-2. * s).exp();
            let den = 1. + z;
            let weight = c * t.cosh() * (4. * z / (den * den));
            if weight <= 4. * f64::MIN_POSITIVE {
                return Ok(None);
            }
            // Use 1−tanh(s) directly to retain endpoint resolution.
            let offset = half * (2. * z / den);
            let (x, y) = (lo + offset, hi - offset);
            let (first, second) = match (x > lo, y < hi) {
                (true, true) => (checked_value(f(x))?, Some(checked_value(f(y))?)),
                (true, false) => (checked_value(f(x))?, None),
                (false, true) => (checked_value(f(y))?, None),
                (false, false) => return Ok(None),
            };
            Ok(Some(DeSample {
                first,
                second,
                weight,
            }))
        })?;
        Ok(value * sign)
    })
}

/// Takahasi–Mori double-exponential `exp-sinh` quadrature on the half-infinite interval
/// `[a, +inf)` (`QuantLib::ExpSinhIntegral`).
pub fn exp_sinh_integrate<T: Real, F: FnMut(f64) -> T>(
    mut f: F,
    a: f64,
    rel_tol: f64,
    max_refinements: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !a.is_finite() || !rel_tol.is_finite() || rel_tol <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        if max_refinements == 0 {
            return Err(MathError::MaxIterations);
        }
        double_exponential(None, rel_tol, max_refinements, |t| {
            let s = std::f64::consts::FRAC_PI_2 * t.sinh();
            if !(-700.0..=700.0).contains(&s) {
                return Ok(None);
            }
            let u = s.exp();
            let weight = std::f64::consts::FRAC_PI_2 * t.cosh() * u;
            let x = a + u;
            if !x.is_finite() || (s < -40. && x == a) || weight <= 4. * f64::MIN_POSITIVE {
                return Ok(None);
            }
            let first = f(x);
            // Preserve the truncation convention for overflowing expressions
            // in the far upper tail of an otherwise decaying integrand.
            if t > 3.5 && !first.val().is_finite() {
                return Ok(None);
            }
            Ok(Some(DeSample {
                first: checked_value(first)?,
                second: None,
                weight,
            }))
        })
    })
}

/// Double-exponential integration over general `[a, b]` where `b` may be `f64::INFINITY`
/// (or `f64::MAX`, matching QuantLib's `ExpSinhIntegral::integrate(f, a, QL_MAX_REAL)`)
/// or finite (delegating to [`tanh_sinh_integrate`]).
pub fn exp_sinh_integrate_range<T: Real, F: FnMut(f64) -> T>(
    mut f: F,
    a: f64,
    b: f64,
    rel_tol: f64,
    max_refinements: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if a.is_nan() || b.is_nan() {
            return Err(MathError::NotBracketed);
        }
        let a_neg_inf = a == f64::NEG_INFINITY || a == f64::MIN;
        let b_pos_inf = b == f64::INFINITY || b == f64::MAX;
        match (a_neg_inf, b_pos_inf) {
            (false, true) => exp_sinh_integrate(f, a, rel_tol, max_refinements),
            (true, false) => exp_sinh_integrate(|u| f(b - u), 0.0, rel_tol, max_refinements),
            (true, true) => {
                let right = exp_sinh_integrate(&mut f, 0.0, rel_tol, max_refinements)?;
                let left = exp_sinh_integrate(|u| f(-u), 0.0, rel_tol, max_refinements)?;
                checked_value(left + right)
            }
            (false, false) => tanh_sinh_integrate(f, a, b, rel_tol, max_refinements),
        }
    })
}

/// Orthogonal Gaussian quadrature nodes and weights.
///
/// - [`Self::weights`] holds the standard Golub–Welsch weights $w_i = \mu_0 v_{0,i}^2$ for
///   $\int g(x) \omega(x)\,dx \approx \sum_i w_i g(x_i)$.
/// - [`Self::quantlib_weights`] holds QuantLib's unweighted weights $q_i = w_i / \omega(x_i)$
///   (with log-space underflow protection matching `QuantLib::GaussianQuadrature`) for
///   $\int f(x)\,dx \approx \sum_i q_i f(x_i)$.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianQuadratureRule {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    quantlib_weights: Vec<f64>,
    // Preserve cash scaling when a raw weight rounds away in the f64 slice.
    tiny_weights: Box<[(usize, ScaledJetCoeff)]>,
}

// Check the product before it rounds away or a partial sum overflows.
// The square-root bound leaves room for any addressable number of terms.
#[inline]
fn ordinary_product(x: f64, weight: f64) -> bool {
    (f64::MIN_POSITIVE..f64::MAX.sqrt()).contains(&(x * weight).abs()) || x == 0. || weight == 0.
}

// Forward risk can have very different units from the primal. Inspect
// stored lanes directly, without creating any trial operations on a tape.
trait QuadratureSample: Real {
    fn fits(self, weight: f64) -> bool;
}

impl<T: Real> QuadratureSample for T {
    default fn fits(self, weight: f64) -> bool {
        !Self::has_nested_derivatives() && ordinary_product(self.val(), weight)
    }
}

impl<const N: usize> QuadratureSample for ql_ad::Dual<N> {
    fn fits(self, weight: f64) -> bool {
        ordinary_product(self.val, weight) && self.d.iter().all(|&x| ordinary_product(x, weight))
    }
}

impl<const N: usize> QuadratureSample for ql_ad::Dual2<N> {
    fn fits(self, weight: f64) -> bool {
        ordinary_product(self.val, weight)
            && self
                .d1
                .iter()
                .chain(self.d2.iter().flatten())
                .all(|&x| ordinary_product(x, weight))
    }
}

impl<T: Real, const D2: bool> QuadratureSample for ql_ad::Jet1<T, D2> {
    fn fits(self, weight: f64) -> bool {
        self.v.fits(weight) && self.dv.fits(weight)
    }
}

// Preserve the usual arrival order. If a partial sum or an individual
// weight exhausts its range, retain the scale through the final reduction.
fn weighted_integral<T: Real>(
    points: impl IntoIterator<Item = (T, f64)>,
    scale: ScaledJetCoeff,
) -> T {
    weighted_integral_with_tails(points, scale, &[])
}

fn weighted_integral_with_tails<T: Real>(
    points: impl IntoIterator<Item = (T, f64)>,
    scale: ScaledJetCoeff,
    mut tails: &[(usize, ScaledJetCoeff)],
) -> T {
    let mut sum = T::zero();
    let mut wide = Vec::new();
    let unit = scale.to_f64();
    let mut ordinary = unit.is_normal();
    for (i, (sample, weight)) in points.into_iter().enumerate() {
        if let Some(&(j, w)) = tails.first()
            && i == j
        {
            wide.push((scale * w, [sample]));
            tails = &tails[1..];
            continue;
        }
        if ordinary && sample.fits(weight) {
            sum += sample * weight;
            continue;
        }
        ordinary = false;
        wide.push((scale * weight, [sample]));
    }
    if wide.is_empty() {
        return sum * unit;
    }
    wide.push((scale, [sum]));
    T::sum_products(&wide)
}

impl GaussianQuadratureRule {
    fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            weights: Vec::new(),
            quantlib_weights: Vec::new(),
            tiny_weights: Box::default(),
        }
    }

    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Standard orthogonal polynomial weights $w_i$ for $\int g(x) \omega(x)\,dx$.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// QuantLib unweighted weights $w_i / \omega(x_i)$ for $\int f(x)\,dx$.
    pub fn quantlib_weights(&self) -> &[f64] {
        &self.quantlib_weights
    }

    /// Approximate $\int g(x) \omega(x)\,dx \approx \sum_i w_i g(x_i)$.
    /// The reduction retains tiny coefficients that underflow in [`Self::weights`].
    pub fn integrate_weighted<T: Real, F: FnMut(f64) -> T>(&self, mut g: F) -> T {
        let points = self
            .nodes
            .iter()
            .zip(&self.weights)
            .map(|(&x, &w)| (g(x), w));
        weighted_integral_with_tails(points, ScaledJetCoeff::from_f64(1.), &self.tiny_weights)
    }

    /// Approximate $\int f(x)\,dx \approx \sum_i q_i f(x_i)$ (`QuantLib::GaussianQuadrature::operator()`).
    pub fn integrate_unweighted<T: Real, F: FnMut(f64) -> T>(&self, mut f: F) -> T {
        self.unweighted_sum(&mut f, ScaledJetCoeff::from_f64(1.))
    }

    fn unweighted_sum<T: Real>(&self, mut f: impl FnMut(f64) -> T, scale: ScaledJetCoeff) -> T {
        let points = self
            .nodes
            .iter()
            .zip(&self.quantlib_weights)
            .map(|(&x, &w)| (f(x), w));
        weighted_integral(points, scale)
    }

    /// Map a `[-1, 1]` quadrature rule onto `[a, b]` (`QuantLib::GaussianQuadratureIntegrator`).
    pub fn integrate_interval<T: Real, F: FnMut(f64) -> T>(&self, mut f: F, a: f64, b: f64) -> T {
        let c1 = b.midpoint(-a);
        let c2 = a.midpoint(b);
        let width = ScaledJetCoeff::from_f64(b) - ScaledJetCoeff::from_f64(a);
        self.unweighted_sum(|u| f(c1 * u + c2), width.scale_exp2(-1))
    }
}

fn integration_buffer<T>(capacity: usize) -> Result<Vec<T>, MathError> {
    crate::checked_buffer(capacity, MathError::MaxIterations)
}

/// Sorted eigenvalues and the first eigenvector row of a Jacobi matrix.
/// Supply the diagonal and its `n - 1` off-diagonal entries. The squared
/// row entries are quadrature weights for a probability measure.
#[doc(hidden)]
pub fn golub_welsch_tridiagonal(
    mut d: Vec<f64>,
    mut e: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), MathError> {
    let n = d.len();
    if e.len() != n.saturating_sub(1) {
        return Err(MathError::NotBracketed);
    }
    if d.iter().chain(&e).any(|x| !x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    e.try_reserve_exact(1)
        .map_err(|_| MathError::MaxIterations)?;
    e.push(0.);
    let mut z0 = integration_buffer(n)?;
    z0.resize(n, 0.0);
    z0[0] = 1.0;

    // Scale connected blocks independently. One large diagonal must not
    // erase a disconnected, much smaller part of the spectrum.
    let mut start = 0;
    for end in 1..=n {
        if e[end - 1] == 0. {
            solve_jacobi_block(&mut d[start..end], &mut e[start..end], &mut z0[start..end])?;
            start = end;
        }
    }

    let mut pairs = integration_buffer(n)?;
    pairs.extend(d.iter().copied().zip(z0.iter().copied()));
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (i, (node, v)) in pairs.into_iter().enumerate() {
        if !node.is_finite() || !v.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        d[i] = node;
        z0[i] = v;
    }
    Ok((d, z0))
}

// Rotate the larger diagonal towards the larger-magnitude eigenvalue.
// Divide the exact determinant by that eigenvalue to recover the other
// root, including the zero of a rank-one Jacobi block.
fn jacobi_pair(d: &mut [f64], b: f64, z: &mut [f64]) {
    let i = usize::from(d[0].abs() < d[1].abs());
    let j = 1 - i;
    let unit = crate::sample_moments::magnitude_unit(d[i].abs().max(b.abs()));
    let a = d[i] / unit;
    let h = b / unit;
    let gap = (a - d[j] / unit).abs() * 0.5;
    let t = if gap == 0. {
        1_f64.copysign(b) * 1_f64.copysign(a)
    } else {
        h / (gap + gap.hypot(h)).copysign(a)
    };
    let big = t.mul_add(h, a);
    let inverse = ScaledJetCoeff::from_f64(1.) / big / unit;
    d[j] = f64::sum_products(&[(inverse, [d[i], d[j]]), (-inverse, [b, b])]);
    d[i] = big * unit;
    let cosine = 1. / t.hypot(1.);
    let sine = t * cosine;
    (z[i], z[j]) = (cosine * z[i] + sine * z[j], cosine * z[j] - sine * z[i]);
}

fn solve_jacobi_block(d: &mut [f64], e: &mut [f64], z0: &mut [f64]) -> Result<(), MathError> {
    use crate::scaled_math::{frexp, scalbn};
    let n = d.len();
    if n == 1 {
        return Ok(());
    }
    if n == 2 {
        jacobi_pair(d, e[0], z0);
        return Ok(());
    }
    let peak = d.iter().chain(e.iter()).map(|x| x.abs()).fold(0., f64::max);
    let exponent = frexp(peak).1;
    let shift = exponent - exponent.clamp(-500, 500);
    if shift != 0 {
        for x in d.iter_mut().chain(e.iter_mut()) {
            *x = scalbn(*x, -shift);
        }
    }

    for l in 0..n {
        let mut iter = 0_usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                // The normwise cutoff alone can deflate a small eigenvalue
                // whose first nonzero term is the square of this coupling.
                let link = e[m].abs();
                if link == 0.
                    || (link <= f64::EPSILON * dd
                        && link <= f64::EPSILON.sqrt() * d[m].abs().sqrt() * d[m + 1].abs().sqrt())
                {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 120 {
                return Err(MathError::MaxIterations);
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut underflow_split = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow_split = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                let fz = z0[i + 1];
                z0[i + 1] = s * z0[i] + c * fz;
                z0[i] = c * z0[i] - s * fz;
            }
            if !underflow_split {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    if shift != 0 {
        for x in d {
            *x = scalbn(*x, shift);
        }
    }
    Ok(())
}

// If the first eigenvector entry is tiny, a normwise accurate eigenvector
// can have no correct bits there. Reconstruct its square from the norm of
// the eigenvector with p0=1 (the Christoffel function). Rescale in powers
// of two so that dividing by the density later can recover a finite weight.
fn christoffel_mass(n: usize, x: f64, recurrence: &impl Fn(usize) -> (f64, f64)) -> ScaledJetCoeff {
    const BIG: f64 = f64::from_bits((1023 + 256) << 52);
    let mut norm = 1.;
    let mut exponent = 0;
    let (mut prev, mut p, mut left) = (0., 1., 0.);
    for i in 0..n - 1 {
        let (diagonal, right) = recurrence(i);
        (prev, p) = (p, (x - diagonal).mul_add(p, -left * prev) / right);
        left = right;
        if p.abs() > BIG {
            p /= BIG;
            prev /= BIG;
            norm /= BIG * BIG;
            exponent -= 512;
        }
        norm = p.mul_add(p, norm);
    }
    ScaledJetCoeff::from_f64(norm.recip()).scale_exp2(exponent)
}

// The recurrence returns the diagonal and the coupling to the next node.
// The density callback can refine an endpoint before evaluating log ω.
fn build_quadrature_rule(
    n: usize,
    log_mass: f64,
    generalized: bool,
    recurrence: impl Fn(usize) -> (f64, f64),
    density: impl Fn(usize, &mut f64) -> Option<f64>,
) -> Result<GaussianQuadratureRule, MathError> {
    if n == 0 {
        return Ok(GaussianQuadratureRule::empty());
    }
    let mut diag = integration_buffer(n)?;
    let mut subdiag = integration_buffer(n - 1)?;
    if !log_mass.is_finite() || log_mass > f64::MAX.ln() + (n as f64).ln() {
        return Err(MathError::NonFiniteEvaluation);
    }
    for i in 0..n {
        let (a, b) = recurrence(i);
        diag.push(a);
        if i + 1 < n {
            subdiag.push(b);
        }
    }
    let (mut nodes, mut weights) = golub_welsch_tridiagonal(diag, subdiag)?;
    let mut quantlib_weights = integration_buffer(n)?;
    let mut tiny = Vec::new();
    let mass = log_mass.exp();
    let wide_mass = ScaledJetCoeff::from_log_product(1., log_mass);
    // At a tiny spectral weight the absolute error of the eigenvector
    // may dominate it for nonzero shape parameters. Retain the standard
    // Hermite and Laguerre rows until the squared entry loses precision.
    let threshold = if generalized {
        f64::EPSILON.sqrt()
    } else {
        f64::MIN_POSITIVE
    };
    for (i, (x, w)) in nodes.iter_mut().zip(&mut weights).enumerate() {
        let log_density = density(i, x);
        let v = *w;
        let ordinary = mass * v * v;
        let wide = if v * v < threshold {
            wide_mass * christoffel_mass(n, *x, &recurrence)
        } else if !ordinary.is_normal() {
            wide_mass * v * v
        } else {
            ScaledJetCoeff::from_f64(ordinary)
        };
        *w = wide.to_f64();
        if *w < 2. * f64::MIN_POSITIVE {
            tiny.try_reserve(1).map_err(|_| MathError::MaxIterations)?;
            tiny.push((i, wide));
        }
        let q = if let Some(log_w) = log_density {
            let wx = log_w.exp();
            if wx.is_normal() && w.is_normal() {
                *w / wx
            } else {
                (wide / ScaledJetCoeff::from_log_product(1., log_w)).to_f64()
            }
        } else {
            0.
        };
        if !w.is_finite() || !q.is_finite() || (q == 0. && log_density.is_some()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        quantlib_weights.push(q);
    }
    Ok(GaussianQuadratureRule {
        nodes,
        weights,
        quantlib_weights,
        tiny_weights: tiny.into_boxed_slice(),
    })
}

/// Generalized Gauss–Laguerre quadrature of order `n` with parameter `s > -1`
/// ($\omega(x) = x^s e^{-x}$ on $[0, \infty)$), matching `QuantLib::GaussLaguerreIntegration`.
pub fn gauss_laguerre(n: usize, s: f64) -> Result<GaussianQuadratureRule, MathError> {
    if !s.is_finite() || s <= -1.0 {
        return Err(MathError::NotBracketed);
    }
    build_quadrature_rule(
        n,
        libm::lgamma(s + 1.),
        s != 0.,
        |i| {
            let k = (i + 1) as f64;
            (2. * i as f64 + 1. + s, (k * (k + s)).sqrt())
        },
        |_, x| Some(if s == 0. { -*x } else { s.mul_add(x.ln(), -*x) }),
    )
}

/// Generalized Gauss–Hermite quadrature of order `n` with parameter `mu > -0.5`
/// ($\omega(x) = |x|^{2\mu} e^{-x^2}$ on $(-\infty, \infty)$), matching `QuantLib::GaussHermiteIntegration`.
/// For odd orders and nonzero `mu` the unweighted quotient at the origin
/// is singular and is reported as zero. Use the weighted rule or an even order.
pub fn gauss_hermite(n: usize, mu: f64) -> Result<GaussianQuadratureRule, MathError> {
    if !mu.is_finite() || mu <= -0.5 {
        return Err(MathError::NotBracketed);
    }
    build_quadrature_rule(
        n,
        libm::lgamma(mu + 0.5),
        mu != 0.,
        |i| {
            let b = 0.5 * (i + 1) as f64 + if i % 2 == 0 { mu } else { 0. };
            (0., b.sqrt())
        },
        |i, x| {
            if mu == 0. {
                Some(-*x * *x)
            } else if n % 2 == 1 && i == n / 2 {
                *x = 0.;
                None
            } else {
                Some((2. * mu).mul_add(x.abs().ln(), -*x * *x))
            }
        },
    )
}

/// Probabilists' Gauss–Hermite quadrature of order `n` for the standard normal density
/// $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$ on $(-\infty, \infty)$:
/// nodes $z_k = \sqrt{2}\,x_k$, weights $w_k = \tilde{w}_k / \sqrt{\pi}$ ($\sum w_k = 1$),
/// and unweighted QuantLib weights $q_k = \sqrt{2}\,\tilde{q}_k$.
pub fn probabilist_gauss_hermite(n: usize) -> Result<GaussianQuadratureRule, MathError> {
    let mut rule = gauss_hermite(n, 0.0)?;
    let sqrt_pi = std::f64::consts::PI.sqrt();
    for x in &mut rule.nodes {
        *x *= std::f64::consts::SQRT_2;
    }
    for w in &mut rule.weights {
        *w /= sqrt_pi;
    }
    for (i, w) in &mut rule.tiny_weights {
        *w = *w / sqrt_pi;
        rule.weights[*i] = w.to_f64();
    }
    for qw in &mut rule.quantlib_weights {
        *qw *= std::f64::consts::SQRT_2;
    }
    Ok(rule)
}

// Solve the terminating 2F1(−n,n+α+β+1;α+1;t) for the closest root
// to the endpoint, retaining t=(1−x)/2 even if x rounds to one.
// For α near −1, the constant and linear terms give the starting value.
fn jacobi_edge(n: usize, a: f64, b: f64) -> f64 {
    let order = n as f64;
    let shift = (order - 1.) + a + b;
    let mut t = a / order / shift;
    for _ in 0..6 {
        let (mut term, mut sum, mut slope) = (1., 1., 0.);
        for j in 0..n {
            let k = j as f64;
            term *= (k - order) * (shift + k) * t / ((a + k) * (k + 1.));
            sum += term;
            slope += (k + 1.) * term;
            if term.abs() <= f64::EPSILON {
                break;
            }
        }
        let correction = sum / slope;
        t *= 1. - correction;
        if correction.abs() <= f64::EPSILON {
            break;
        }
    }
    2. * t
}

/// Gauss–Jacobi quadrature of order `n` with parameters `alpha > -1, beta > -1`
/// ($\omega(x) = (1 - x)^\alpha (1 + x)^\beta$ on $[-1, 1]$), matching `QuantLib::GaussJacobiIntegration`
/// including exact removable-singularity handling at $\alpha + \beta \in \{0, -1\}$.
/// A node within half an ulp of an endpoint can round to it. Its unweighted
/// coefficient uses the unrounded distance, but callbacks see the rounded node.
pub fn gauss_jacobi(n: usize, alpha: f64, beta: f64) -> Result<GaussianQuadratureRule, MathError> {
    if !alpha.is_finite() || !beta.is_finite() || alpha <= -1. || beta <= -1. {
        return Err(MathError::NotBracketed);
    }
    let (a, b) = (alpha + 1., beta + 1.);
    let half_sum = 0.5 * a + 0.5 * b;
    let half_diff = 0.5 * (beta - alpha);
    // μ0 = 2^(a+b−1) B(a,b). Form it via the centered binomial mass
    // to avoid cancellation of three large log gamma values and a+b.
    let log_mass = (0.5 / a + 0.5 / b).ln()
        - crate::copulas_stats_ext::log_binomial_mass(a, b, 0.5, half_diff);
    build_quadrature_rule(
        n,
        log_mass,
        true,
        |i| {
            let k = i as f64;
            let h = k + half_sum;
            let diag = if i == 0 {
                half_diff / half_sum
            } else {
                half_diff / ((k - 1.) + half_sum) * ((0.5 * alpha + 0.5 * beta) / h)
            };
            let ratio = if i == 0 {
                1.
            } else {
                (0.5 * (k - 1.) + half_sum) / (h - 0.5)
            };
            let off = (((a + k) / h) * ((b + k) / h) * ratio * (0.5 * (k + 1.))).sqrt()
                / (h + 0.5).sqrt();
            (diag, off)
        },
        |i, x| {
            if n == 1 && alpha.min(beta) < -0.5 {
                Some(alpha * (a / half_sum).ln() + beta * (b / half_sum).ln())
            } else if i + 1 == n && alpha < -0.5 {
                let d = jacobi_edge(n, a, b);
                *x = 1. - d;
                Some(alpha * d.ln() + beta * (2. - d).ln())
            } else if i == 0 && beta < -0.5 {
                let d = jacobi_edge(n, b, a);
                *x = d - 1.;
                Some(beta * d.ln() + alpha * (2. - d).ln())
            } else if x.abs() <= 0.5 {
                let common = alpha.min(beta);
                Some(
                    common * (-*x * *x).ln_1p()
                        + (alpha - common) * (-*x).ln_1p()
                        + (beta - common) * x.ln_1p(),
                )
            } else {
                Some(alpha * (-*x).ln_1p() + beta * x.ln_1p())
            }
        },
    )
}

fn chebyshev_rule(n: usize, second: bool) -> Result<GaussianQuadratureRule, MathError> {
    if n == 0 {
        return Ok(GaussianQuadratureRule::empty());
    }
    let mut nodes = integration_buffer::<f64>(n)?;
    let mut weights = integration_buffer(n)?;
    let mut quantlib_weights = integration_buffer(n)?;
    let scale = std::f64::consts::PI / (n as f64 + if second { 1. } else { 0. });
    for i in 0..n {
        let j = n - 1 - i;
        if i > j {
            nodes.push(-nodes[j]);
            weights.push(weights[j]);
            quantlib_weights.push(quantlib_weights[j]);
        } else {
            let angle = (i as f64 + if second { 1. } else { 0.5 }) * scale;
            let (s, c) = angle.sin_cos();
            nodes.push(if i == j { 0. } else { -c });
            weights.push(if second { scale * s * s } else { scale });
            quantlib_weights.push(scale * s);
        }
    }
    Ok(GaussianQuadratureRule {
        nodes,
        weights,
        quantlib_weights,
        tiny_weights: Box::default(),
    })
}

/// Closed-form Gauss–Chebyshev rule for $(1-x^2)^{-1/2}$ on $[-1,1]$.
/// Returns a capacity error if the requested vectors cannot be allocated.
pub fn try_gauss_chebyshev(n: usize) -> Result<GaussianQuadratureRule, MathError> {
    chebyshev_rule(n, false)
}

/// First-kind Gauss–Chebyshev rule. See [`try_gauss_chebyshev`] for fallible allocation.
pub fn gauss_chebyshev(n: usize) -> GaussianQuadratureRule {
    try_gauss_chebyshev(n).expect("Gauss-Chebyshev capacity")
}

/// Closed-form Gauss–Chebyshev rule for $(1-x^2)^{1/2}$ on $[-1,1]$.
/// Returns a capacity error if the requested vectors cannot be allocated.
pub fn try_gauss_chebyshev_second_kind(n: usize) -> Result<GaussianQuadratureRule, MathError> {
    chebyshev_rule(n, true)
}

/// Second-kind Gauss–Chebyshev rule. See [`try_gauss_chebyshev_second_kind`] for fallible allocation.
pub fn gauss_chebyshev_second_kind(n: usize) -> GaussianQuadratureRule {
    try_gauss_chebyshev_second_kind(n).expect("Gauss-Chebyshev capacity")
}

/// Oscillatory kernel type for [`filon_integrate`] (`QuantLib::FilonIntegral::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilonTrigKind {
    Cosine,
    Sine,
}

/// Filon's oscillatory quadrature for $\int_a^b f(x)\cos(\omega x)\,dx$ or
/// $\int_a^b f(x)\sin(\omega x)\,dx$ over `intervals` (must be positive and even),
/// matching `QuantLib::FilonIntegral` with small-$\theta$ Taylor stabilization.
pub fn filon_integrate<T: Real, F: FnMut(f64) -> T>(
    mut f: F,
    a: f64,
    b: f64,
    omega: f64,
    intervals: usize,
    kind: FilonTrigKind,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !a.is_finite() || !b.is_finite() || !omega.is_finite() {
            return Err(MathError::NotBracketed);
        }
        if intervals < 2 || intervals % 2 != 0 {
            return Err(MathError::NotBracketed);
        }
        if a == b {
            return Ok(T::zero());
        }

        let n = intervals / 2;
        let h = b.midpoint(-a) / n as f64;
        if a + h == a || b - h == b {
            return Err(MathError::MaxIterations);
        }
        let point = |i: usize| {
            if i == n {
                a.midpoint(b)
            } else if i < n {
                a + i as f64 * h
            } else {
                b - (intervals - i) as f64 * h
            }
        };
        let theta = omega * h;
        let theta2 = theta * theta;

        let (alpha, beta, gamma) = if theta.abs() < 1e-2 {
            // Abramowitz & Stegun 25.4.47 small-theta power series (avoids 0/0 as omega -> 0).
            let t4 = theta2 * theta2;
            let t6 = t4 * theta2;
            let t8 = t4 * t4;
            let alpha = theta
                * theta2
                * (2.0 / 45.0 - 2.0 * theta2 / 315.0 + 2.0 * t4 / 4725.0 - 8.0 * t6 / 467_775.0);
            let beta = 2.0 / 3.0 + 2.0 * theta2 / 15.0 - 4.0 * t4 / 105.0 + 2.0 * t6 / 567.0
                - 4.0 * t8 / 22_275.0;
            let gamma =
                4.0 / 3.0 - 2.0 * theta2 / 15.0 + t4 / 210.0 - t6 / 11_340.0 + t8 / 997_920.0;
            (alpha, beta, gamma)
        } else {
            let theta3 = theta2 * theta;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            let sin_2t = (2.0 * theta).sin();
            let alpha = 1.0 / theta + sin_2t / (2.0 * theta2) - 2.0 * sin_t * sin_t / theta3;
            let beta = 2.0 * ((1.0 + cos_t * cos_t) / theta2 - sin_2t / theta3);
            let gamma = 4.0 * (sin_t / theta3 - cos_t / theta2);
            (alpha, beta, gamma)
        };

        let mut v = integration_buffer(intervals + 1)?;
        for idx in 0..=intervals {
            v.push(checked_value(f(point(idx)))?);
        }

        type ScalarFn = fn(f64) -> f64;
        let (f1, f2, sign_alpha): (ScalarFn, ScalarFn, f64) = match kind {
            FilonTrigKind::Cosine => (f64::sin, f64::cos, 1.0),
            FilonTrigKind::Sine => (f64::cos, f64::sin, -1.0),
        };

        let mut c_2n_1 = T::zero();
        let mut c_2n = v[0] * (0.5 * f2(omega * a)) - v[intervals] * (0.5 * f2(omega * b));

        for i in 1..=n {
            c_2n += v[2 * i] * f2(omega * point(2 * i));
            c_2n_1 += v[2 * i - 1] * f2(omega * point(2 * i - 1));
        }

        let boundary = (v[intervals] * f1(omega * b) - v[0] * f1(omega * a)) * (alpha * sign_alpha);
        checked_value((boundary + c_2n * beta + c_2n_1 * gamma) * h)
    })
}

/// 2D iterated integration $\int_{a_x}^{b_x} \int_{a_y}^{b_y} f(x, y)\,dy\,dx$ using
/// caller-supplied outer and inner 1D integrators (`QuantLib::TwoDimensionalIntegral`).
pub fn two_dimensional_integrate_with<T, F, Ix, Iy>(
    mut f: F,
    a: (f64, f64),
    b: (f64, f64),
    mut integrate_x: Ix,
    mut integrate_y: Iy,
) -> Result<T, MathError>
where
    T: Real,
    F: FnMut(f64, f64) -> T,
    Ix: FnMut(&mut dyn FnMut(f64) -> Result<T, MathError>, f64, f64) -> Result<T, MathError>,
    Iy: FnMut(&mut dyn FnMut(f64) -> T, f64, f64) -> Result<T, MathError>,
{
    ql_ad::TapeScope::rollback_on_err(|| {
        let (ax, ay) = a;
        let (bx, by) = b;
        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            return Err(MathError::NotBracketed);
        }
        let mut inner = |x| checked_value(integrate_y(&mut |y| f(x, y), ay, by)?);
        checked_value(integrate_x(&mut inner, ax, bx)?)
    })
}

/// 2D iterated adaptive Gauss–Kronrod integration $\int_{a_x}^{b_x} \int_{a_y}^{b_y} f(x, y)\,dy\,dx$
/// (`QuantLib::TwoDimensionalIntegral`).
pub fn two_dimensional_integrate<T: Real, F: FnMut(f64, f64) -> T>(
    mut f: F,
    a: (f64, f64),
    b: (f64, f64),
    abs_tol: f64,
    max_evals_per_axis: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (ax, ay) = a;
        let (bx, by) = b;
        if !ax.is_finite()
            || !ay.is_finite()
            || !bx.is_finite()
            || !by.is_finite()
            || !abs_tol.is_finite()
            || abs_tol <= 0.0
        {
            return Err(MathError::NotBracketed);
        }
        if ax == bx || ay == by {
            return Ok(T::zero());
        }
        let x_span = (bx - ax).abs().max(1e-12);
        let inner_tol = (0.25 * abs_tol / x_span).max(8.0 * f64::EPSILON);
        let outer_tol = 0.75 * abs_tol;

        let mut inner_err: Option<MathError> = None;
        let res = gauss_kronrod_integrate(
            |x| match gauss_kronrod_integrate(|y| f(x, y), ay, by, inner_tol, max_evals_per_axis) {
                Ok(v) => v,
                Err(e) => {
                    inner_err = Some(e);
                    T::from_f64(f64::NAN)
                }
            },
            ax,
            bx,
            outer_tol,
            max_evals_per_axis,
        );
        match inner_err {
            Some(e) => Err(e),
            None => res,
        }
    })
}

/// Step-size control configuration for [`adaptive_runge_kutta`] (`QuantLib::AdaptiveRungeKutta`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveRungeKuttaConfig {
    pub eps: f64,
    pub h1: f64,
    pub hmin: f64,
    pub max_steps: usize,
}

impl Default for AdaptiveRungeKuttaConfig {
    fn default() -> Self {
        Self {
            eps: 1e-6,
            h1: 1e-4,
            hmin: 0.0,
            max_steps: 10_000,
        }
    }
}

fn checked_derivative<T: Real>(
    ode: &mut impl FnMut(f64, &[T]) -> Vec<T>,
    t: f64,
    y: &[T],
) -> Result<Vec<T>, MathError> {
    if !t.is_finite() || y.iter().any(|v| !v.all_lanes_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let dy = ode(t, y);
    if dy.len() != y.len() || dy.iter().any(|v| !v.all_lanes_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    Ok(dy)
}

fn rkck_step<T: Real, F: FnMut(f64, &[T]) -> Vec<T>>(
    y: &[T],
    dydx: &[T],
    x: f64,
    x_next: f64,
    derivs: &mut F,
) -> Result<(Vec<T>, Vec<f64>), MathError> {
    const A2: f64 = 0.2;
    const A3: f64 = 0.3;
    const A4: f64 = 0.6;
    const A6: f64 = 0.875;
    const B21: f64 = 0.2;
    const B31: f64 = 3.0 / 40.0;
    const B32: f64 = 9.0 / 40.0;
    const B41: f64 = 0.3;
    const B42: f64 = -0.9;
    const B43: f64 = 1.2;
    const B51: f64 = -11.0 / 54.0;
    const B52: f64 = 2.5;
    const B53: f64 = -70.0 / 27.0;
    const B54: f64 = 35.0 / 27.0;
    const B61: f64 = 1631.0 / 55_296.0;
    const B62: f64 = 175.0 / 512.0;
    const B63: f64 = 575.0 / 13_824.0;
    const B64: f64 = 44_275.0 / 110_592.0;
    const B65: f64 = 253.0 / 4096.0;
    const C1: f64 = 37.0 / 378.0;
    const C3: f64 = 250.0 / 621.0;
    const C4: f64 = 125.0 / 594.0;
    const C6: f64 = 512.0 / 1771.0;
    const DC1: f64 = C1 - 2825.0 / 27_648.0;
    const DC3: f64 = C3 - 18_575.0 / 48_384.0;
    const DC4: f64 = C4 - 13_525.0 / 55_296.0;
    const DC5: f64 = -277.0 / 14_336.0;
    const DC6: f64 = C6 - 0.25;

    let n = y.len();
    let h = x_next - x;

    let mut ytemp = vec![T::zero(); n];
    for i in 0..n {
        ytemp[i] = y[i] + dydx[i] * (B21 * h);
    }
    let ak2 = checked_derivative(derivs, x + A2 * h, &ytemp)?;

    for i in 0..n {
        ytemp[i] = y[i] + (dydx[i] * B31 + ak2[i] * B32) * h;
    }
    let ak3 = checked_derivative(derivs, x + A3 * h, &ytemp)?;

    for i in 0..n {
        ytemp[i] = y[i] + (dydx[i] * B41 + ak2[i] * B42 + ak3[i] * B43) * h;
    }
    let ak4 = checked_derivative(derivs, x + A4 * h, &ytemp)?;

    for i in 0..n {
        ytemp[i] = y[i] + (dydx[i] * B51 + ak2[i] * B52 + ak3[i] * B53 + ak4[i] * B54) * h;
    }
    let ak5 = checked_derivative(derivs, x_next, &ytemp)?;

    for i in 0..n {
        ytemp[i] =
            y[i] + (dydx[i] * B61 + ak2[i] * B62 + ak3[i] * B63 + ak4[i] * B64 + ak5[i] * B65) * h;
    }
    let ak6 = checked_derivative(derivs, x + A6 * h, &ytemp)?;

    let mut yout = Vec::with_capacity(n);
    let mut yerr = Vec::with_capacity(n);
    for i in 0..n {
        yout.push(y[i] + (dydx[i] * C1 + ak3[i] * C3 + ak4[i] * C4 + ak6[i] * C6) * h);
        yerr.push(
            h * (DC1 * dydx[i].val()
                + DC3 * ak3[i].val()
                + DC4 * ak4[i].val()
                + DC5 * ak5[i].val()
                + DC6 * ak6[i].val()),
        );
    }
    if yout.iter().any(|v| !v.all_lanes_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    Ok((yout, yerr))
}

/// Cash–Karp RK45 adaptive step-size ODE system solver matching `QuantLib::AdaptiveRungeKutta`.
///
/// Integrates $y'(x) = f(x, y(x))$ from `x1` to `x2` with initial state `y1`, propagating
/// `Dual` and `Dual2` sensitivities wrt initial conditions and ODE parameters.
pub fn adaptive_runge_kutta<T: Real, F: FnMut(f64, &[T]) -> Vec<T>>(
    mut ode: F,
    y1: &[T],
    x1: f64,
    x2: f64,
    config: &AdaptiveRungeKuttaConfig,
) -> Result<Vec<T>, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        const TINY: f64 = 1.0e-30;
        const SAFETY: f64 = 0.9;
        const PGROW: f64 = -0.2;
        const PSHRINK: f64 = -0.25;
        const ERRCON: f64 = 1.89e-4;

        if !x1.is_finite()
            || !x2.is_finite()
            || !config.eps.is_finite()
            || config.eps <= 0.0
            || !config.h1.is_finite()
            || config.h1 <= 0.0
            || !config.hmin.is_finite()
            || config.hmin < 0.0
            || config.max_steps == 0
        {
            return Err(MathError::NotBracketed);
        }
        if y1.iter().any(|v| !v.all_lanes_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        if y1.is_empty() || x1 == x2 {
            return Ok(y1.to_vec());
        }

        let n = y1.len();
        let mut y = y1.to_vec();
        let mut x = x1;
        let mut h = config.h1.copysign(x2 - x1);
        let (lo, hi) = (x1.min(x2), x1.max(x2));

        for _ in 0..config.max_steps {
            let dydx = checked_derivative(&mut ode, x, &y)?;
            loop {
                // Use the same representable interval for all stages and error scaling.
                let x_next = (x + h).clamp(lo, hi);
                h = x_next - x;
                if h == 0.0 || !h.is_finite() {
                    return Err(MathError::MaxIterations);
                }
                let mut errmax = 0.0_f64;
                let Some(ytemp) = adaptive_trial(|| {
                    let (ytemp, yerr) = rkck_step(&y, &dydx, x, x_next, &mut ode)?;
                    for i in 0..n {
                        let scale = y[i].val().abs() + (dydx[i].val() * h).abs() + TINY;
                        if !scale.is_finite() || !yerr[i].is_finite() {
                            return Err(MathError::NonFiniteEvaluation);
                        }
                        errmax = errmax.max((yerr[i] / scale).abs());
                    }
                    errmax /= config.eps;
                    if !errmax.is_finite() {
                        return Err(MathError::NonFiniteEvaluation);
                    }
                    Ok((errmax <= 1.).then_some(ytemp))
                })?
                else {
                    h *= (SAFETY * errmax.powf(PSHRINK)).max(0.1);
                    if h.abs() <= config.hmin || x + h == x_next {
                        return Err(MathError::MaxIterations);
                    }
                    continue;
                };
                if x_next == x2 {
                    return Ok(ytemp);
                }
                h = if errmax > ERRCON {
                    SAFETY * h * errmax.powf(PGROW)
                } else {
                    5.0 * h
                };
                if h.abs() <= config.hmin {
                    return Err(MathError::MaxIterations);
                }
                x = x_next;
                y = ytemp;
                break;
            }
        }

        Err(MathError::MaxIterations)
    })
}

/// Scalar 1D convenience wrapper around [`adaptive_runge_kutta`].
pub fn adaptive_runge_kutta_1d<T: Real, F: FnMut(f64, T) -> T>(
    mut ode: F,
    y1: T,
    x1: f64,
    x2: f64,
    config: &AdaptiveRungeKuttaConfig,
) -> Result<T, MathError> {
    let out = adaptive_runge_kutta(|x, ys| vec![ode(x, ys[0])], &[y1], x1, x2, config)?;
    Ok(out[0])
}

enum FractionalRule {
    Adams,
    Integral,
}

// History weights at a lag of k grid intervals. The first is a backward
// difference of x^alpha. The others integrate the initial ramp and an
// interior hat against the same fractional kernel.
fn fractional_weights(k: usize, alpha: f64, rule: FractionalRule) -> [f64; 3] {
    let n = k as f64;
    let power = n.powf(alpha);
    // Keep QuantLib's order of powers until the second difference
    // amplifies rounding by roughly n²/alpha > 2^17.
    if n * n <= 131_072. * alpha {
        let l = n - 1.;
        let r = n + 1.;
        let prev = l.powf(alpha);
        let (left, mid, right) = match rule {
            FractionalRule::Adams => (l * prev, n * power, r * r.powf(alpha)),
            FractionalRule::Integral => {
                (l.powf(alpha + 1.), n.powf(alpha + 1.), r.powf(alpha + 1.))
            }
        };
        return [
            power - prev,
            left - (l - alpha) * power,
            right + left - 2. * mid,
        ];
    }
    if k == 1 {
        return [1., alpha, 2. * (alpha * std::f64::consts::LN_2).exp_m1()];
    }
    let predictor = -power * (alpha * (-1. / n).ln_1p()).exp_m1();
    if alpha > 0.5 * n {
        let left = (n - 1.) * predictor;
        let right = (n + 1.) * power * (alpha * (1. / n).ln_1p()).exp_m1();
        return [predictor, alpha * power - left, right - left];
    }
    // Expand (1−1/n)^(1+alpha) after removing the constant and
    // linear terms. The symmetric hat keeps twice the even terms.
    // Successive magnitudes decrease by at least a factor of two.
    let mut term = 0.5 * (1. + alpha) * alpha * (power / n);
    let (mut first, mut even) = (term, term);
    for j in 3..=64 {
        term *= ((j - 2) as f64 - alpha) / (j as f64 * n);
        first += term;
        if j % 2 == 0 {
            even += term;
        }
        if term.abs() <= f64::EPSILON * first.abs() {
            break;
        }
    }
    [predictor, first, 2. * even]
}

/// Diethelm–Ford–Freed (2002) fractional Adams–Bashforth–Moulton predictor–corrector
/// for the Caputo fractional ODE $D^\alpha y(t) = f(t, y(t))$, $y(0) = y_0$, $\alpha \in (0, 1]$,
/// matching `QuantLib::FractionalAdams::solve` on the uniform grid $\{0, \Delta t, \dots, t_{\max}\}$.
pub fn fractional_adams<T: Real, F: FnMut(f64, T) -> T>(
    alpha: f64,
    mut ode: F,
    y0: T,
    t_max: f64,
    steps: usize,
) -> Result<Vec<T>, MathError> {
    let trajectory =
        fractional_adams_system(alpha, |t, ys| vec![ode(t, ys[0])], &[y0], t_max, steps)?;
    Ok(trajectory.into_iter().map(|state| state[0]).collect())
}

/// Multi-dimensional Caputo fractional ODE solver $D^\alpha y(t) = f(t, y(t))$
/// generalizing [`fractional_adams`] to vector systems.
pub fn fractional_adams_system<T: Real, F: FnMut(f64, &[T]) -> Vec<T>>(
    alpha: f64,
    mut ode: F,
    y0: &[T],
    t_max: f64,
    steps: usize,
) -> Result<Vec<Vec<T>>, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !alpha.is_finite()
            || alpha <= 0.0
            || alpha > 1.0
            || !t_max.is_finite()
            || t_max <= 0.0
            || steps == 0
            || y0.is_empty()
        {
            return Err(MathError::NotBracketed);
        }
        if y0.iter().any(|v| !v.all_lanes_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }

        let dim = y0.len();
        let nodes = steps.checked_add(1).ok_or(MathError::MaxIterations)?;
        let dt = t_max / steps as f64;
        if dt == 0.0 || (steps - 1) as f64 * dt >= t_max {
            return Err(MathError::MaxIterations);
        }
        let mut y = integration_buffer(nodes)?;
        let dt_alpha = dt.powf(alpha);
        let scale_pred = dt_alpha / libm::tgamma(alpha + 1.0);
        let scale_corr = dt_alpha / libm::tgamma(alpha + 2.0);

        let mut weights = integration_buffer(steps)?;
        weights.extend((1..=steps).map(|k| fractional_weights(k, alpha, FractionalRule::Adams)));

        let mut f_hist = Vec::with_capacity(nodes);
        y.push(y0.to_vec());
        f_hist.push(checked_derivative(&mut ode, 0.0, y0)?);

        for n in 0..steps {
            let t_next = if n + 1 == steps {
                t_max
            } else {
                (n + 1) as f64 * dt
            };
            let [b0, a0, _] = weights[n];

            let mut pred_sum = vec![T::zero(); dim];
            let mut corr_sum = vec![T::zero(); dim];
            for d in 0..dim {
                pred_sum[d] = f_hist[0][d] * b0;
                corr_sum[d] = f_hist[0][d] * a0;
            }
            for j in 1..=n {
                let [bw, _, cw] = weights[n - j];
                for d in 0..dim {
                    let fjd = f_hist[j][d];
                    pred_sum[d] += fjd * bw;
                    corr_sum[d] += fjd * cw;
                }
            }

            let y_p: Vec<T> = (0..dim).map(|d| y0[d] + pred_sum[d] * scale_pred).collect();
            let f_pred = checked_derivative(&mut ode, t_next, &y_p)?;

            let mut y_next = Vec::with_capacity(dim);
            for d in 0..dim {
                corr_sum[d] += f_pred[d];
                y_next.push(y0[d] + corr_sum[d] * scale_corr);
            }
            let f_next = checked_derivative(&mut ode, t_next, &y_next)?;
            y.push(y_next);
            f_hist.push(f_next);
        }

        Ok(y)
    })
}

// Combine the step, powers and gamma denominator before rounding any
// weight. Each factor alone may be outside the range of a binary64 value.
#[cold]
fn scaled_fractional_integral<T: Real>(y: &[T], alpha: f64, dt: f64) -> Result<T, MathError> {
    use crate::scaled_math::{scaled_exp, scaled_ln};
    let n = y.len() - 1;
    let unit = ScaledJetCoeff::from_f64(dt);
    let log_gamma = ScaledJetCoeff::from_f64(libm::lgamma(alpha + 2.));
    let mut powers = integration_buffer(y.len())?;
    powers.push(ScaledJetCoeff::ZERO);
    powers.extend((1..=n).map(|k| scaled_exp(scaled_ln(unit * k as f64) * alpha - log_gamma)));
    let mut terms = integration_buffer(y.len())?;
    let left = powers[n - 1] * (n - 1) as f64 - powers[n] * ((n - 1) as f64 - alpha);
    terms.push((left, [y[0]]));
    terms.push((powers[1], [y[n]]));
    for (j, &v) in y.iter().enumerate().take(n).skip(1) {
        let k = n - j;
        let weight = powers[k + 1] * (k + 1) as f64 + powers[k - 1] * (k - 1) as f64
            - powers[k] * (2. * k as f64);
        terms.push((weight, [v]));
    }
    checked_value(ql_ad::sum_products(&terms))
}

/// Product-trapezoidal Riemann–Liouville fractional integral $I^\alpha y(t_N)$ on a uniform
/// grid of spacing `dt`, matching `QuantLib::riemannLiouvilleIntegral`.
pub fn riemann_liouville_integral<T: Real>(y: &[T], alpha: f64, dt: f64) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !alpha.is_finite() || alpha < 0.0 || !dt.is_finite() || dt <= 0.0 || y.len() < 2 {
            return Err(MathError::NotBracketed);
        }
        if y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        let steps = y.len() - 1;
        if alpha == 0. {
            return Ok(y[steps]);
        }
        let scale = dt.powf(alpha) / libm::tgamma(alpha + 2.);
        if !scale.is_normal() || (alpha + 1.) * ((steps + 1) as f64).ln() > 700. {
            return scaled_fractional_integral(y, alpha, dt);
        }
        let [_, w0, _] = fractional_weights(steps, alpha, FractionalRule::Integral);
        let interior = y.iter().enumerate().take(steps).skip(1).map(|(j, &yj)| {
            let [_, _, wj] = fractional_weights(steps - j, alpha, FractionalRule::Integral);
            (yj, wj)
        });
        let samples = [(y[0], w0), (y[steps], 1.)].into_iter().chain(interior);
        checked_value(weighted_integral(samples, ScaledJetCoeff::from_f64(scale)))
    })
}
