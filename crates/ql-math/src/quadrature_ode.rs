//! Adaptive & orthogonal quadratures, oscillatory Filon integration, 2D iterated
//! integration, Cash–Karp RK45 adaptive ODE solver, and Diethelm–Ford–Freed
//! fractional Adams solver matching QuantLib `ql/math/integrals` and `ql/math/ode`.

use crate::solvers::MathError;
use ql_ad::Real;

/// Result of an adaptive quadrature call with error estimate and evaluation count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadratureReport<T: Real> {
    pub value: T,
    pub estimated_error: f64,
    pub evaluations: usize,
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
    let half = 0.5 * (b - a);
    let center = 0.5 * (a + b);

    let fc = f(center);
    if !fc.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    let mut g7 = fc * G7_W[0];
    let mut k15 = fc * K15_W[0];

    for (j, &gw) in G7_W.iter().enumerate().skip(1) {
        let j2 = 2 * j;
        let t = half * K15_T[j2];
        let fl = f(center - t);
        let fr = f(center + t);
        if !fl.all_lanes_finite() || !fr.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let fsum = fl + fr;
        g7 += fsum * gw;
        k15 += fsum * K15_W[j2];
    }

    for j2 in [1, 3, 5, 7] {
        let t = half * K15_T[j2];
        let fl = f(center - t);
        let fr = f(center + t);
        if !fl.all_lanes_finite() || !fr.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let fsum = fl + fr;
        k15 += fsum * K15_W[j2];
    }

    g7 = g7 * half;
    k15 = k15 * half;
    *evals += 15;

    let local_err = (k15.val() - g7.val()).abs();
    if !local_err.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if local_err <= tol + relative * k15.val().abs() {
        *err_accum += local_err;
        Ok(k15)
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
            value: val * sign,
            estimated_error: err_accum,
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

#[allow(clippy::too_many_arguments)]
fn gauss_lobatto_step<T: Real, F: FnMut(f64) -> T>(
    f: &mut F,
    a: f64,
    b: f64,
    fa: T,
    fb: T,
    acc: f64,
    max_evals: usize,
    evals: &mut usize,
) -> Result<T, MathError> {
    if *evals + 5 > max_evals {
        return Err(MathError::MaxIterations);
    }
    let alpha = (2.0_f64 / 3.0).sqrt();
    let beta = 1.0 / 5.0_f64.sqrt();
    let h = 0.5 * (b - a);
    let m = 0.5 * (a + b);
    let mll = m - alpha * h;
    let ml = m - beta * h;
    let mr = m + beta * h;
    let mrr = m + alpha * h;

    let fmll = f(mll);
    let fml = f(ml);
    let fm = f(m);
    let fmr = f(mr);
    let fmrr = f(mrr);
    if !fmll.all_lanes_finite()
        || !fml.all_lanes_finite()
        || !fm.all_lanes_finite()
        || !fmr.all_lanes_finite()
        || !fmrr.all_lanes_finite()
    {
        return Err(MathError::NonFiniteEvaluation);
    }
    *evals += 5;

    let integral2 = (fa + fb + (fml + fmr) * 5.0) * (h / 6.0);
    let integral1 = ((fa + fb) * 77.0 + (fmll + fmrr) * 432.0 + (fml + fmr) * 625.0 + fm * 672.0)
        * (h / 1470.0);

    let diff = integral1.val() - integral2.val();
    let dist = std::hint::black_box(acc + diff);
    if dist == acc || mll <= a || b <= mrr {
        if !(m > a && b > m) {
            return Err(MathError::MaxIterations);
        }
        Ok(integral1)
    } else {
        let s1 = gauss_lobatto_step(f, a, mll, fa, fmll, acc, max_evals, evals)?;
        let s2 = gauss_lobatto_step(f, mll, ml, fmll, fml, acc, max_evals, evals)?;
        let s3 = gauss_lobatto_step(f, ml, m, fml, fm, acc, max_evals, evals)?;
        let s4 = gauss_lobatto_step(f, m, mr, fm, fmr, acc, max_evals, evals)?;
        let s5 = gauss_lobatto_step(f, mr, mrr, fmr, fmrr, acc, max_evals, evals)?;
        let s6 = gauss_lobatto_step(f, mrr, b, fmrr, fb, acc, max_evals, evals)?;
        Ok(s1 + s2 + s3 + s4 + s5 + s6)
    }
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

        let alpha = (2.0_f64 / 3.0).sqrt();
        let beta = 1.0 / 5.0_f64.sqrt();
        let x1 = 0.942_882_415_695_479_7;
        let x2 = 0.641_853_342_345_781_3;
        let x3 = 0.236_383_199_662_149_88;

        let m = 0.5 * (lo + hi);
        let h = 0.5 * (hi - lo);

        let y1 = f(lo);
        let y3 = f(m - alpha * h);
        let y5 = f(m - beta * h);
        let y7 = f(m);
        let y9 = f(m + beta * h);
        let y11 = f(m + alpha * h);
        let y13 = f(hi);

        let f1 = f(m - x1 * h);
        let f2 = f(m + x1 * h);
        let f3 = f(m - x2 * h);
        let f4 = f(m + x2 * h);
        let f5 = f(m - x3 * h);
        let f6 = f(m + x3 * h);

        for v in [
            &y1, &y3, &y5, &y7, &y9, &y11, &y13, &f1, &f2, &f3, &f4, &f5, &f6,
        ] {
            if !v.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
        }

        let acc_est = h
            * (0.015_827_191_973_480_183 * (y1.val() + y13.val())
                + 0.094_273_840_218_850_05 * (f1.val() + f2.val())
                + 0.155_071_987_336_585_4 * (y3.val() + y11.val())
                + 0.188_821_573_960_182_45 * (f3.val() + f4.val())
                + 0.199_773_405_226_858_53 * (y5.val() + y9.val())
                + 0.224_926_465_333_339_53 * (f5.val() + f6.val())
                + 0.242_611_071_901_407_73 * y7.val());

        let integral2 = (y1 + y13 + (y5 + y9) * 5.0) * (h / 6.0);
        let integral1 = ((y1 + y13) * 77.0 + (y3 + y11) * 432.0 + (y5 + y9) * 625.0 + y7 * 672.0)
            * (h / 1470.0);

        let mut r = 1.0;
        if use_convergence_estimate {
            let i2 = integral2.val();
            let i1 = integral1.val();
            let denom = (i2 - acc_est).abs();
            if denom != 0.0 {
                r = (i1 - acc_est).abs() / denom;
            }
            if r == 0.0 || r > 1.0 || !r.is_finite() {
                r = 1.0;
            }
        }

        let eff_tol = match rel_tol {
            Some(rt) => {
                if acc_est == 0.0
                    && (f1.val() != 0.0
                        || f2.val() != 0.0
                        || f3.val() != 0.0
                        || f4.val() != 0.0
                        || f5.val() != 0.0
                        || f6.val() != 0.0)
                {
                    return Err(MathError::Singular);
                }
                let rt_eff = rt.max(f64::EPSILON);
                abs_tol.min(acc_est.abs() * rt_eff) / (r * f64::EPSILON)
            }
            None => abs_tol / (r * f64::EPSILON),
        };

        // Check root 7-point Lobatto convergence on the already-evaluated 13-point
        // panel before spending further evaluations on child subdivisions.
        let mll = m - alpha * h;
        let ml = m - beta * h;
        let mr = m + beta * h;
        let mrr = m + alpha * h;
        let diff = integral1.val() - integral2.val();
        let dist = std::hint::black_box(eff_tol + diff);
        let integral = if dist == eff_tol || mll <= lo || hi <= mrr {
            if !(m > lo && hi > m) {
                return Err(MathError::MaxIterations);
            }
            integral1
        } else {
            let mut evals = 13;
            let s1 = gauss_lobatto_step(&mut f, lo, mll, y1, y3, eff_tol, max_evals, &mut evals)?;
            let s2 = gauss_lobatto_step(&mut f, mll, ml, y3, y5, eff_tol, max_evals, &mut evals)?;
            let s3 = gauss_lobatto_step(&mut f, ml, m, y5, y7, eff_tol, max_evals, &mut evals)?;
            let s4 = gauss_lobatto_step(&mut f, m, mr, y7, y9, eff_tol, max_evals, &mut evals)?;
            let s5 = gauss_lobatto_step(&mut f, mr, mrr, y9, y11, eff_tol, max_evals, &mut evals)?;
            let s6 = gauss_lobatto_step(&mut f, mrr, hi, y11, y13, eff_tol, max_evals, &mut evals)?;
            s1 + s2 + s3 + s4 + s5 + s6
        };
        Ok(integral * sign)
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

/// Takahasi–Mori double-exponential `tanh-sinh` quadrature on `[a, b]`
/// (`QuantLib::TanhSinhIntegral`), handling integrable endpoint singularities.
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
        let half_len = 0.5 * (hi - lo);
        let center = 0.5 * (lo + hi);
        let tol = rel_tol.max(4.0 * f64::EPSILON);

        // At t = 0: u = 0, weight = pi / 2.
        let f0 = f(center);
        if !f0.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let w0 = std::f64::consts::FRAC_PI_2;
        let mut sum = f0 * w0;
        let mut l1 = f0.val().abs() * w0;

        // Helper evaluating symmetric pair at t > 0 using endpoint complement delta = 2 / (exp(2s) + 1)
        // so lo + half_len * delta retains full mantissa precision near both endpoints.
        let eval_pair = |f: &mut F, t: f64| -> Result<Option<(T, f64)>, MathError> {
            let sh = t.sinh();
            let s = std::f64::consts::FRAC_PI_2 * sh;
            if s > 350.0 {
                return Ok(None);
            }
            let ch_t = t.cosh();
            let exp_neg_2s = (-2.0 * s).exp();
            let one_plus = 1.0 + exp_neg_2s;
            // 1 / cosh^2(s) = 4 * exp(-2s) / (1 + exp(-2s))^2
            let sech2_s = 4.0 * exp_neg_2s / (one_plus * one_plus);
            let weight = std::f64::consts::FRAC_PI_2 * ch_t * sech2_s;
            if weight <= 4.0 * f64::MIN_POSITIVE {
                return Ok(None);
            }
            // 1 - tanh(s) = 2 * exp(-2s) / (1 + exp(-2s))
            let delta = 2.0 * exp_neg_2s / one_plus;
            let offset = half_len * delta;
            let xl = lo + offset;
            let xr = hi - offset;
            let has_left = xl > lo;
            let has_right = xr < hi;
            if !has_left && !has_right {
                return Ok(None);
            }
            let mut pair = T::zero();
            let mut abs_sum = 0.0_f64;
            if has_left {
                let fl = f(xl);
                if !fl.all_lanes_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                pair += fl;
                abs_sum += fl.val().abs();
            }
            if has_right {
                let fr = f(xr);
                if !fr.all_lanes_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                pair += fr;
                abs_sum += fr.val().abs();
            }
            let pair_sum = pair * weight;
            let pair_l1 = abs_sum * weight;
            Ok(Some((pair_sum, pair_l1)))
        };

        // Level 0: h = 1.0, j = 1, 2, ...
        let mut j = 1_usize;
        while let Some((ps, pl1)) = eval_pair(&mut f, j as f64)? {
            sum += ps;
            l1 += pl1;
            if ps.val().abs() <= f64::EPSILON * l1.max(f64::MIN_POSITIVE) && j >= 4 {
                break;
            }
            j += 1;
            if j > 64 {
                break;
            }
        }

        let mut prev_est = sum * half_len;
        let mut prev_l1 = l1 * half_len;
        let mut prev_diff = f64::INFINITY;
        let mut h = 1.0_f64;

        for level in 1..=max_refinements {
            h *= 0.5;
            let mut odd_sum = T::zero();
            let mut odd_l1 = 0.0_f64;
            let mut k = 1_usize;
            while let Some((ps, pl1)) = eval_pair(&mut f, k as f64 * h)? {
                let t = k as f64 * h;
                odd_sum += ps;
                odd_l1 += pl1;
                let scale_ref = ((l1 + odd_l1) * h).max(f64::MIN_POSITIVE);
                if h * ps.val().abs() <= 0.1 * f64::EPSILON * scale_ref && t > 2.0 {
                    break;
                }
                k += 2;
                if k > (1_usize << (level + 6)) {
                    break;
                }
            }
            sum += odd_sum;
            l1 += odd_l1;
            let est = sum * (half_len * h);
            let est_l1 = l1 * (half_len * h);
            let diff = (est.val() - prev_est.val()).abs();

            // Double-exponential error estimate: quadratic decay once asymptotic regime is entered.
            let err_est = if level >= 2 && prev_diff > 0.0 && diff < prev_diff {
                (diff * (diff / prev_diff)).max(diff * f64::EPSILON.sqrt())
            } else {
                diff
            };
            if level >= 2
                && (err_est <= tol * est_l1.max(est.val().abs()).max(f64::MIN_POSITIVE)
                    || diff == 0.0)
            {
                return Ok(est * sign);
            }
            prev_diff = diff;
            prev_est = est;
            prev_l1 = est_l1;
        }

        // Return converged finest level if residual change is within loose tolerance, else error.
        if prev_diff <= 10.0 * tol * prev_l1.max(prev_est.val().abs()).max(f64::MIN_POSITIVE) {
            Ok(prev_est * sign)
        } else {
            Err(MathError::MaxIterations)
        }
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
        let tol = rel_tol.max(4.0 * f64::EPSILON);

        let eval_point = |f: &mut F, t: f64| -> Result<Option<(T, f64)>, MathError> {
            if t.abs() > 7.0 {
                return Ok(None);
            }
            let s = std::f64::consts::FRAC_PI_2 * t.sinh();
            if !(-700.0..=700.0).contains(&s) {
                return Ok(None);
            }
            let u = s.exp();
            let w = std::f64::consts::FRAC_PI_2 * t.cosh() * u;
            if !u.is_finite() || !w.is_finite() || w <= 4.0 * f64::MIN_POSITIVE {
                return Ok(None);
            }
            let x = a + u;
            if !x.is_finite() || (s < -40.0 && x == a) {
                return Ok(None);
            }
            let fx = f(x);
            // Far out in the upper tail f(x) may underflow cleanly to 0; if x is huge and
            // an expression overflows inside f(x) beyond integrable decay, stop the tail.
            if !fx.all_lanes_finite() {
                if t > 3.5 {
                    return Ok(None);
                }
                return Err(MathError::NonFiniteEvaluation);
            }
            let term = fx * w;
            if !term.all_lanes_finite() {
                if fx.val() == 0.0 {
                    return Ok(None);
                }
                return Err(MathError::NonFiniteEvaluation);
            }
            Ok(Some((term, term.val().abs())))
        };

        // Level 0: h = 1.0, t = 0, +-1, +-2, ...
        let (mut sum, mut l1) = match eval_point(&mut f, 0.0)? {
            Some((v, a0)) => (v, a0),
            None => (T::zero(), 0.0),
        };
        for sign in [-1.0_f64, 1.0_f64] {
            let mut j = 1_usize;
            while let Some((v, av)) = eval_point(&mut f, sign * j as f64)? {
                sum += v;
                l1 += av;
                if av <= 0.1 * f64::EPSILON * l1.max(f64::MIN_POSITIVE) && j >= 3 {
                    break;
                }
                j += 1;
                if j > 16 {
                    break;
                }
            }
        }

        let mut prev_est = sum;
        let mut prev_l1 = l1;
        let mut prev_diff = f64::INFINITY;
        let mut h = 1.0_f64;

        for level in 1..=max_refinements {
            h *= 0.5;
            let mut odd_sum = T::zero();
            let mut odd_l1 = 0.0_f64;
            for sign in [-1.0_f64, 1.0_f64] {
                let mut k = 1_usize;
                while let Some((v, av)) = eval_point(&mut f, sign * (k as f64 * h))? {
                    let t = sign * (k as f64 * h);
                    odd_sum += v;
                    odd_l1 += av;
                    let ref_l1 = ((l1 + odd_l1) * h).max(f64::MIN_POSITIVE);
                    if h * av <= 0.1 * f64::EPSILON * ref_l1 && t.abs() > 2.0 {
                        break;
                    }
                    k += 2;
                    if k > (1_usize << (level + 5)) {
                        break;
                    }
                }
            }
            sum += odd_sum;
            l1 += odd_l1;
            let est = sum * h;
            let est_l1 = l1 * h;
            let diff = (est.val() - prev_est.val()).abs();
            let err_est = if level >= 2 && prev_diff > 0.0 && diff < prev_diff {
                (diff * (diff / prev_diff)).max(diff * f64::EPSILON.sqrt())
            } else {
                diff
            };
            if level >= 2
                && (err_est <= tol * est_l1.max(est.val().abs()).max(f64::MIN_POSITIVE)
                    || diff == 0.0)
            {
                return Ok(est);
            }
            prev_diff = diff;
            prev_est = est;
            prev_l1 = est_l1;
        }

        if prev_diff <= 10.0 * tol * prev_l1.max(prev_est.val().abs()).max(f64::MIN_POSITIVE) {
            Ok(prev_est)
        } else {
            Err(MathError::MaxIterations)
        }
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
        let a_neg_inf = a == f64::NEG_INFINITY || a <= -0.5 * f64::MAX;
        let b_pos_inf = b == f64::INFINITY || b >= 0.5 * f64::MAX;
        match (a_neg_inf, b_pos_inf) {
            (false, true) => exp_sinh_integrate(f, a, rel_tol, max_refinements),
            (true, false) => exp_sinh_integrate(|u| f(b - u), 0.0, rel_tol, max_refinements),
            (true, true) => {
                let right = exp_sinh_integrate(&mut f, 0.0, rel_tol, max_refinements)?;
                let left = exp_sinh_integrate(|u| f(-u), 0.0, rel_tol, max_refinements)?;
                Ok(left + right)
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
}

impl GaussianQuadratureRule {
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
    pub fn integrate_weighted<T: Real, F: FnMut(f64) -> T>(&self, mut g: F) -> T {
        let mut sum = T::zero();
        for (&x, &w) in self.nodes.iter().zip(&self.weights) {
            sum += g(x) * w;
        }
        sum
    }

    /// Approximate $\int f(x)\,dx \approx \sum_i q_i f(x_i)$ (`QuantLib::GaussianQuadrature::operator()`).
    pub fn integrate_unweighted<T: Real, F: FnMut(f64) -> T>(&self, mut f: F) -> T {
        let mut sum = T::zero();
        for (&x, &qw) in self.nodes.iter().zip(&self.quantlib_weights) {
            sum += f(x) * qw;
        }
        sum
    }

    /// Map a `[-1, 1]` quadrature rule onto `[a, b]` (`QuantLib::GaussianQuadratureIntegrator`).
    pub fn integrate_interval<T: Real, F: FnMut(f64) -> T>(&self, mut f: F, a: f64, b: f64) -> T {
        let c1 = 0.5 * (b - a);
        let c2 = 0.5 * (a + b);
        self.integrate_unweighted(|u| f(c1 * u + c2)) * c1
    }
}

/// Implicit Wilkinson-shift symmetric tridiagonal QL solver computing eigenvalues and
/// the first row `z0` of the orthogonal eigenvector matrix in $O(n^2)$ time.
fn golub_welsch_tridiagonal(
    mut d: Vec<f64>,
    mut e: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), MathError> {
    let n = d.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    e.resize(n, 0.0);
    e[n - 1] = 0.0;
    let mut z0 = vec![0.0_f64; n];
    z0[0] = 1.0;

    for l in 0..n {
        let mut iter = 0_usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd || (e[m].abs() + dd == dd) {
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

    let mut pairs: Vec<(f64, f64)> = d.into_iter().zip(z0).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let ev0: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    Ok((nodes, ev0))
}

fn build_quadrature_rule<W: Fn(f64) -> (f64, f64)>(
    mu_0: f64,
    diag: Vec<f64>,
    subdiag: Vec<f64>,
    weight_and_log_w: W,
) -> Result<GaussianQuadratureRule, MathError> {
    let (nodes, ev0) = golub_welsch_tridiagonal(diag, subdiag)?;
    let n = nodes.len();
    let mut weights = Vec::with_capacity(n);
    let mut quantlib_weights = Vec::with_capacity(n);
    let log_mu0 = mu_0.ln();

    for i in 0..n {
        let v = ev0[i];
        let wi = mu_0 * v * v;
        weights.push(wi);

        let (wx, log_wx) = weight_and_log_w(nodes[i]);
        let mut qwi = if wx > 0.0 {
            wi / wx
        } else if v != 0.0 {
            (log_mu0 + 2.0 * v.abs().ln() - log_wx).exp()
        } else {
            0.0
        };
        if !qwi.is_finite() {
            qwi = if v != 0.0 {
                let retry = (log_mu0 + 2.0 * v.abs().ln() - log_wx).exp();
                if retry.is_finite() { retry } else { 0.0 }
            } else {
                0.0
            };
        }
        quantlib_weights.push(qwi);
    }

    Ok(GaussianQuadratureRule {
        nodes,
        weights,
        quantlib_weights,
    })
}

/// Generalized Gauss–Laguerre quadrature of order `n` with parameter `s > -1`
/// ($\omega(x) = x^s e^{-x}$ on $[0, \infty)$), matching `QuantLib::GaussLaguerreIntegration`.
pub fn gauss_laguerre(n: usize, s: f64) -> Result<GaussianQuadratureRule, MathError> {
    if !s.is_finite() || s <= -1.0 {
        return Err(MathError::NotBracketed);
    }
    if n == 0 {
        return Ok(GaussianQuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
            quantlib_weights: Vec::new(),
        });
    }
    let mu_0 = libm::lgamma(s + 1.0).exp();
    let diag: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 + 1.0 + s).collect();
    let subdiag: Vec<f64> = (1..n).map(|i| (i as f64 * (i as f64 + s)).sqrt()).collect();
    build_quadrature_rule(mu_0, diag, subdiag, |x| {
        let log_w = if s == 0.0 { -x } else { s * x.ln() - x };
        (x.powf(s) * (-x).exp(), log_w)
    })
}

/// Generalized Gauss–Hermite quadrature of order `n` with parameter `mu > -0.5`
/// ($\omega(x) = |x|^{2\mu} e^{-x^2}$ on $(-\infty, \infty)$), matching `QuantLib::GaussHermiteIntegration`.
pub fn gauss_hermite(n: usize, mu: f64) -> Result<GaussianQuadratureRule, MathError> {
    if !mu.is_finite() || mu <= -0.5 {
        return Err(MathError::NotBracketed);
    }
    if n == 0 {
        return Ok(GaussianQuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
            quantlib_weights: Vec::new(),
        });
    }
    let mu_0 = libm::lgamma(mu + 0.5).exp();
    let diag = vec![0.0; n];
    let subdiag: Vec<f64> = (1..n)
        .map(|i| {
            let beta = if i % 2 != 0 {
                0.5 * i as f64 + mu
            } else {
                0.5 * i as f64
            };
            beta.sqrt()
        })
        .collect();
    build_quadrature_rule(mu_0, diag, subdiag, |x| {
        let log_w = if mu == 0.0 {
            -x * x
        } else {
            2.0 * mu * x.abs().ln() - x * x
        };
        (x.abs().powf(2.0 * mu) * (-x * x).exp(), log_w)
    })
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
    for qw in &mut rule.quantlib_weights {
        *qw *= std::f64::consts::SQRT_2;
    }
    Ok(rule)
}

/// Gauss–Jacobi quadrature of order `n` with parameters `alpha > -1, beta > -1`
/// ($\omega(x) = (1 - x)^\alpha (1 + x)^\beta$ on $[-1, 1]$), matching `QuantLib::GaussJacobiIntegration`
/// including exact removable-singularity handling at $\alpha + \beta \in \{0, -1\}$.
pub fn gauss_jacobi(n: usize, alpha: f64, beta: f64) -> Result<GaussianQuadratureRule, MathError> {
    if !alpha.is_finite()
        || !beta.is_finite()
        || alpha <= -1.0
        || beta <= -1.0
        || alpha + beta <= -2.0
    {
        return Err(MathError::NotBracketed);
    }
    if n == 0 {
        return Ok(GaussianQuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
            quantlib_weights: Vec::new(),
        });
    }
    let ab = alpha + beta;
    let mu_0 = 2.0_f64.powf(ab + 1.0)
        * (libm::lgamma(alpha + 1.0) + libm::lgamma(beta + 1.0) - libm::lgamma(ab + 2.0)).exp();

    let mut diag = Vec::with_capacity(n);
    for i in 0..n {
        if i == 0 {
            diag.push((beta - alpha) / (ab + 2.0));
        } else {
            let two_i_ab = 2.0 * i as f64 + ab;
            let num = beta * beta - alpha * alpha;
            let denom = two_i_ab * (two_i_ab + 2.0);
            if denom.abs() <= 4.0 * f64::EPSILON {
                if num.abs() > 1e-12 {
                    return Err(MathError::Singular);
                }
                diag.push(beta / (two_i_ab + 1.0));
            } else {
                diag.push(num / denom);
            }
        }
    }

    let mut subdiag = Vec::with_capacity(n.saturating_sub(1));
    for i in 1..n {
        let b_i = if i == 1 {
            let s = 2.0 + ab;
            4.0 * (1.0 + alpha) * (1.0 + beta) / (s * s * (s + 1.0))
        } else {
            let fi = i as f64;
            let two_i_ab = 2.0 * fi + ab;
            let num = 4.0 * fi * (fi + alpha) * (fi + beta) * (fi + ab);
            let denom = two_i_ab * two_i_ab * (two_i_ab * two_i_ab - 1.0);
            if denom.abs() <= 4.0 * f64::EPSILON {
                let d2 = 2.0 * two_i_ab;
                4.0 * fi * (fi + beta) * (2.0 * fi + 2.0 * alpha + beta) / (d2 * (d2 - 1.0))
            } else {
                num / denom
            }
        };
        if !b_i.is_finite() || b_i < 0.0 {
            return Err(MathError::Singular);
        }
        subdiag.push(b_i.sqrt());
    }

    build_quadrature_rule(mu_0, diag, subdiag, |x| {
        let log_w = alpha * (-x).ln_1p() + beta * x.ln_1p();
        ((1.0 - x).powf(alpha) * (1.0 + x).powf(beta), log_w)
    })
}

/// Closed-form Gauss–Chebyshev quadrature of the first kind ($\omega(x) = (1 - x^2)^{-1/2}$ on $[-1, 1]$),
/// matching `QuantLib::GaussChebyshevIntegration`.
pub fn gauss_chebyshev(n: usize) -> GaussianQuadratureRule {
    if n == 0 {
        return GaussianQuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
            quantlib_weights: Vec::new(),
        };
    }
    let w = std::f64::consts::PI / n as f64;
    let mut nodes = Vec::with_capacity(n);
    let weights = vec![w; n];
    let mut quantlib_weights = Vec::with_capacity(n);
    for i in 0..n {
        let theta = (i as f64 + 0.5) * std::f64::consts::PI / n as f64;
        nodes.push(-theta.cos());
        quantlib_weights.push(w * theta.sin());
    }
    GaussianQuadratureRule {
        nodes,
        weights,
        quantlib_weights,
    }
}

/// Closed-form Gauss–Chebyshev quadrature of the second kind ($\omega(x) = (1 - x^2)^{1/2}$ on $[-1, 1]$),
/// matching `QuantLib::GaussChebyshev2ndIntegration`.
pub fn gauss_chebyshev_second_kind(n: usize) -> GaussianQuadratureRule {
    if n == 0 {
        return GaussianQuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
            quantlib_weights: Vec::new(),
        };
    }
    let scale = std::f64::consts::PI / (n + 1) as f64;
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut quantlib_weights = Vec::with_capacity(n);
    for i in 0..n {
        let theta = (i + 1) as f64 * scale;
        let s = theta.sin();
        nodes.push(-theta.cos());
        weights.push(scale * s * s);
        quantlib_weights.push(scale * s);
    }
    GaussianQuadratureRule {
        nodes,
        weights,
        quantlib_weights,
    }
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
        let h = (b - a) / (2 * n) as f64;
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

        let mut v = Vec::with_capacity(2 * n + 1);
        for idx in 0..=2 * n {
            let x = a + idx as f64 * h;
            let val = f(x);
            if !val.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            v.push(val);
        }

        type ScalarFn = fn(f64) -> f64;
        let (f1, f2, sign_alpha): (ScalarFn, ScalarFn, f64) = match kind {
            FilonTrigKind::Cosine => (f64::sin, f64::cos, 1.0),
            FilonTrigKind::Sine => (f64::cos, f64::sin, -1.0),
        };

        let x_end = a + (2 * n) as f64 * h;
        let mut c_2n_1 = T::zero();
        let mut c_2n = v[0] * (0.5 * f2(omega * a)) - v[2 * n] * (0.5 * f2(omega * x_end));

        for i in 1..=n {
            let x_even = a + (2 * i) as f64 * h;
            let x_odd = a + (2 * i - 1) as f64 * h;
            c_2n += v[2 * i] * f2(omega * x_even);
            c_2n_1 += v[2 * i - 1] * f2(omega * x_odd);
        }

        let boundary = (v[2 * n] * f1(omega * x_end) - v[0] * f1(omega * a)) * (alpha * sign_alpha);
        Ok((boundary + c_2n * beta + c_2n_1 * gamma) * h)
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
        integrate_x(&mut |x| integrate_y(&mut |y| f(x, y), ay, by), ax, bx)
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

fn rkck_step<T: Real, F: FnMut(f64, &[T]) -> Vec<T>>(
    y: &[T],
    dydx: &[T],
    x: f64,
    h: f64,
    derivs: &mut F,
) -> Result<(Vec<T>, Vec<f64>), MathError> {
    const A2: f64 = 0.2;
    const A3: f64 = 0.3;
    const A4: f64 = 0.6;
    const A5: f64 = 1.0;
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
    let check = |v: &[T]| -> Result<(), MathError> {
        if v.len() != n || v.iter().any(|val| !val.all_lanes_finite()) {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(())
        }
    };

    let mut ytemp = vec![T::zero(); n];
    for i in 0..n {
        ytemp[i] = y[i] + dydx[i] * (B21 * h);
    }
    let ak2 = derivs(x + A2 * h, &ytemp);
    check(&ak2)?;

    for i in 0..n {
        ytemp[i] = y[i] + (dydx[i] * B31 + ak2[i] * B32) * h;
    }
    let ak3 = derivs(x + A3 * h, &ytemp);
    check(&ak3)?;

    for i in 0..n {
        ytemp[i] = y[i] + (dydx[i] * B41 + ak2[i] * B42 + ak3[i] * B43) * h;
    }
    let ak4 = derivs(x + A4 * h, &ytemp);
    check(&ak4)?;

    for i in 0..n {
        ytemp[i] = y[i] + (dydx[i] * B51 + ak2[i] * B52 + ak3[i] * B53 + ak4[i] * B54) * h;
    }
    let ak5 = derivs(x + A5 * h, &ytemp);
    check(&ak5)?;

    for i in 0..n {
        ytemp[i] =
            y[i] + (dydx[i] * B61 + ak2[i] * B62 + ak3[i] * B63 + ak4[i] * B64 + ak5[i] * B65) * h;
    }
    let ak6 = derivs(x + A6 * h, &ytemp);
    check(&ak6)?;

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
    check(&yout)?;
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
        let mut y_scale = vec![0.0_f64; n];
        let mut x = x1;
        let mut h = config.h1.abs() * if x1 <= x2 { 1.0 } else { -1.0 };

        for _ in 0..config.max_steps {
            let dydx = ode(x, &y);
            if dydx.len() != n || dydx.iter().any(|v| !v.all_lanes_finite()) {
                return Err(MathError::NonFiniteEvaluation);
            }
            for i in 0..n {
                y_scale[i] = y[i].val().abs() + (dydx[i].val() * h).abs() + TINY;
            }
            if (x + h - x2) * (x + h - x1) > 0.0 {
                h = x2 - x;
            }

            // Quality-controlled Cash-Karp step (rkqs).
            let hnext;
            loop {
                let (ytemp, yerr) = rkck_step(&y, &dydx, x, h, &mut ode)?;
                let mut errmax = 0.0_f64;
                for i in 0..n {
                    errmax = errmax.max((yerr[i] / y_scale[i]).abs());
                }
                errmax /= config.eps;
                if !errmax.is_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                if errmax > 1.0 {
                    let htemp1 = SAFETY * h * errmax.powf(PSHRINK);
                    let htemp2 = 0.1 * h;
                    h = if h >= 0.0 {
                        htemp1.max(htemp2)
                    } else {
                        htemp1.min(htemp2)
                    };
                    let xnew = x + h;
                    if xnew == x {
                        return Err(MathError::MaxIterations);
                    }
                } else {
                    hnext = if errmax > ERRCON {
                        SAFETY * h * errmax.powf(PGROW)
                    } else {
                        5.0 * h
                    };
                    x += h;
                    y = ytemp;
                    break;
                }
            }

            if (x - x2) * (x2 - x1) >= 0.0 {
                return Ok(y);
            }
            if hnext.abs() <= config.hmin {
                return Err(MathError::MaxIterations);
            }
            h = hnext;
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
        let dt = t_max / steps as f64;
        let dt_alpha = dt.powf(alpha);
        let scale_pred = dt_alpha / libm::tgamma(alpha + 1.0);
        let scale_corr = dt_alpha / libm::tgamma(alpha + 2.0);

        let mut alpha_powers = vec![0.0_f64; steps + 2];
        let mut alpha_plus_one_powers = vec![0.0_f64; steps + 2];
        for k in 0..=steps + 1 {
            let kf = k as f64;
            alpha_powers[k] = kf.powf(alpha);
            alpha_plus_one_powers[k] = alpha_powers[k] * kf;
        }

        let mut predictor_weights = vec![0.0_f64; steps];
        let mut corrector_weights = vec![0.0_f64; steps];
        for k in 0..steps {
            predictor_weights[k] = alpha_powers[k + 1] - alpha_powers[k];
            corrector_weights[k] = alpha_plus_one_powers[k + 2] + alpha_plus_one_powers[k]
                - 2.0 * alpha_plus_one_powers[k + 1];
        }

        let mut y = Vec::with_capacity(steps + 1);
        let mut f_hist = Vec::with_capacity(steps + 1);
        y.push(y0.to_vec());
        let f0 = ode(0.0, y0);
        if f0.len() != dim || f0.iter().any(|v| !v.all_lanes_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        f_hist.push(f0);

        for n in 0..steps {
            let t_next = (n + 1) as f64 * dt;
            let a0 = alpha_plus_one_powers[n] - (n as f64 - alpha) * alpha_powers[n + 1];

            let mut pred_sum = vec![T::zero(); dim];
            let mut corr_sum = vec![T::zero(); dim];
            for d in 0..dim {
                pred_sum[d] = f_hist[0][d] * predictor_weights[n];
                corr_sum[d] = f_hist[0][d] * a0;
            }
            for j in 1..=n {
                let bw = predictor_weights[n - j];
                let cw = corrector_weights[n - j];
                for d in 0..dim {
                    let fjd = f_hist[j][d];
                    pred_sum[d] += fjd * bw;
                    corr_sum[d] += fjd * cw;
                }
            }

            let y_p: Vec<T> = (0..dim).map(|d| y0[d] + pred_sum[d] * scale_pred).collect();
            let f_pred = ode(t_next, &y_p);
            if f_pred.len() != dim || f_pred.iter().any(|v| !v.all_lanes_finite()) {
                return Err(MathError::NonFiniteEvaluation);
            }

            let mut y_next = Vec::with_capacity(dim);
            for d in 0..dim {
                corr_sum[d] += f_pred[d];
                y_next.push(y0[d] + corr_sum[d] * scale_corr);
            }
            let f_next = ode(t_next, &y_next);
            if y_next.iter().any(|v| !v.all_lanes_finite())
                || f_next.len() != dim
                || f_next.iter().any(|v| !v.all_lanes_finite())
            {
                return Err(MathError::NonFiniteEvaluation);
            }
            y.push(y_next);
            f_hist.push(f_next);
        }

        Ok(y)
    })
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
        let gamma = libm::tgamma(alpha + 2.0);
        let mut pow_a1 = vec![0.0_f64; steps + 2];
        for (m, slot) in pow_a1.iter_mut().enumerate() {
            *slot = (m as f64).powf(alpha + 1.0);
        }
        let w0 = pow_a1[steps - 1] - (steps as f64 - 1.0 - alpha) * (steps as f64).powf(alpha);
        let mut sum = y[0] * w0 + y[steps];
        for (j, &yj) in y.iter().enumerate().take(steps).skip(1) {
            let k = steps - j;
            let wj = pow_a1[k + 1] + pow_a1[k - 1] - 2.0 * pow_a1[k];
            sum += yj * wj;
        }
        let out = sum * (dt.powf(alpha) / gamma);
        if !out.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        Ok(out)
    })
}
