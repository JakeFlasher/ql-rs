mod forward;
mod paths;

use super::MvnExpmAaaError;
use nalgebra::DMatrix;
use ql_ad::{Dual, Jet1, Real, ScaledJetCoeff, TapeScope, frexp_bits, scalbn_bits};

fn mat_mul<T: Real + 'static>(a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    let n = a.nrows();
    let m = b.ncols();
    let k = a.ncols();
    DMatrix::from_fn(n, m, |i, j| {
        (0..k).fold(T::zero(), |s, q| s + a[(i, q)] * b[(q, j)])
    })
}

fn mat_add<T: Real + 'static>(a: &DMatrix<T>, b: &DMatrix<T>, scale: f64) -> DMatrix<T> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + b[(i, j)] * scale)
}

fn mat_scale<T: Real + 'static>(a: &DMatrix<T>, scale: f64) -> DMatrix<T> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * scale)
}

// Compute W = 2U and V normalized by the constant coefficient. This keeps
// the linear term of W equal to A even for a subnormal off-diagonal entry.
fn pade<T: Real + 'static>(a: &DMatrix<T>) -> (DMatrix<T>, DMatrix<T>) {
    let n = a.nrows();
    let eye = DMatrix::from_fn(n, n, |r, c| if r == c { T::one() } else { T::zero() });
    let a2 = mat_mul(a, a);
    let a4 = mat_mul(&a2, &a2);
    let a6 = mat_mul(&a4, &a2);
    const DEN: f64 = 64_764_752_532_480_000.;
    let c0 = 1.;
    let c1 = 1.;
    let c2 = 7_771_770_303_897_600.0 / DEN;
    let c3 = 2. * 1_187_353_796_428_800.0 / DEN;
    let c4 = 129_060_195_264_000.0 / DEN;
    let c5 = 2. * 10_559_470_521_600.0 / DEN;
    let c6 = 670_442_572_800.0 / DEN;
    let c7 = 2. * 33_522_128_640.0 / DEN;
    let c8 = 1_323_241_920.0 / DEN;
    let c9 = 2. * 40_840_800.0 / DEN;
    let c10 = 960_960.0 / DEN;
    let c11 = 2. * 16_380.0 / DEN;
    let c12 = 182.0 / DEN;
    let c13 = 2. / DEN;
    // W = A [A6(A6*c13 + A4*c11 + A2*c9) + A6*c7 + A4*c5 + A2*c3 + I*c1]
    let inner = mat_add(
        &mat_add(&mat_add(&mat_scale(&a6, c13), &a4, c11), &a2, c9),
        &eye,
        c7,
    );
    let w_inner = mat_add(
        &mat_add(&mat_add(&mat_mul(&a6, &inner), &a4, c5), &a2, c3),
        &eye,
        c1,
    );
    let w = mat_mul(a, &w_inner);
    // V = A6(A6*c12 + A4*c10 + A2*c8) + A6*c6 + A4*c4 + A2*c2 + I*c0
    let v_inner = mat_add(
        &mat_add(&mat_add(&mat_scale(&a6, c12), &a4, c10), &a2, c8),
        &eye,
        c6,
    );
    let v = mat_add(
        &mat_add(&mat_add(&mat_mul(&a6, &v_inner), &a4, c4), &a2, c2),
        &eye,
        c0,
    );
    (w, v)
}

fn shift<T: Real>(x: T, power: i32) -> T {
    if power == 0 {
        return x;
    }
    if (-1022..=1023).contains(&power) {
        return x * scalbn_bits(1., power);
    }
    T::sum_products(&[(ScaledJetCoeff::from_f64(1.).scale_exp2(power.into()), [x])])
}

// Reduce overscaling from a change of units by balancing B = S⁻¹ A S.
// Each sweep brings the largest off-diagonal row and column exponents
// closer. The norm bound below holds even if the sweeps stop early.
fn balance<T: Real>(a: &DMatrix<T>, closed: &[bool], normalize_small: bool) -> Vec<i32> {
    let n = a.nrows();
    let mut powers = vec![0; n];
    for _ in 0..16 {
        let mut changed = false;
        for i in 0..n {
            if closed[i] {
                continue;
            }
            let exponent = |v: T, k: i32| (v.val() != 0.).then(|| frexp_bits(v.val()).1 + k);
            let others = (0..n).filter(|&j| j != i);
            let row = others
                .clone()
                .filter_map(|j| exponent(a[(i, j)], powers[j]))
                .max();
            let col = others.filter_map(|j| exponent(a[(j, i)], -powers[j])).max();
            let power = match (row, col) {
                (Some(r), Some(c)) => (r - c) / 2,
                // Explicit directions have their own scales, so they can
                // absorb the inverse of even a subnormal one-way entry.
                (Some(r), None) if normalize_small => r,
                (None, Some(c)) if normalize_small => -c,
                (Some(r), None) => r.max(0),
                (None, Some(c)) => -c.max(0),
                _ => 0,
            };
            if (power - powers[i]).abs() >= 2 {
                powers[i] = power;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if !normalize_small && powers.iter().any(|&p| p != 0) {
        preserve_small_entries(a, &mut powers, closed);
    }
    powers
}

// Changing p to p-d adds d[i]-d[j] to entry (i,j)'s exponent.
// Do not shrink any other path to rescue a small term. Every added
// contribution to the column norm should fit below 2⁻⁶⁴ in aggregate.
fn preserve_small_entries<T: Real>(a: &DMatrix<T>, powers: &mut [i32], closed: &[bool]) {
    let n = a.nrows();
    if n < 2 {
        return;
    }
    let ceiling = -64 - (usize::BITS - (n - 1).leading_zeros()) as i32;
    let mut d = vec![0_i32; n];
    // Bellman–Ford on lower and upper bounds for d[i]-d[j].
    // Keep the original plan if the constraints conflict.
    for _ in 0..n {
        let mut changed = false;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let x = a[(i, j)];
                let (lo, hi) = if x.val() == 0. {
                    if !x.has_nonzero_derivative_lanes() {
                        continue;
                    }
                    (0, 0)
                } else {
                    let e = i64::from(frexp_bits(x.val()).1) + i64::from(powers[j])
                        - i64::from(powers[i]);
                    let (Ok(lo), Ok(hi)) = (
                        i32::try_from((-960 - e).max(0)),
                        i32::try_from((i64::from(ceiling) - e).max(0)),
                    ) else {
                        return;
                    };
                    (lo, hi)
                };
                let Some(min) = d[j].checked_add(lo) else {
                    return;
                };
                if d[i] < min {
                    d[i] = min;
                    changed = true;
                }
                if let Some(floor) = d[i].checked_sub(hi)
                    && d[j] < floor
                {
                    d[j] = floor;
                    changed = true;
                }
            }
        }
        if let Some(c_max) = closed
            .iter()
            .zip(&d)
            .filter_map(|(&c, &v)| c.then_some(v))
            .max()
        {
            for (&c, v) in closed.iter().zip(&mut d) {
                if c && *v < c_max {
                    *v = c_max;
                    changed = true;
                }
            }
        }
        if !changed {
            let offset = closed
                .iter()
                .zip(&d)
                .find_map(|(&c, &v)| c.then_some(v))
                .unwrap_or(0);
            if d.iter().all(|&v| (v - offset).abs() <= i32::MAX / 4) {
                for (p, v) in powers.iter_mut().zip(d) {
                    *p -= v - offset;
                }
            }
            return;
        }
    }
}

// A closed set of conservative rows has unit mass even when unrelated
// states in the same matrix have killing or growth.
fn conservative_rows<T: Real + 'static>(a: &DMatrix<T>) -> Vec<bool> {
    let n = a.nrows();
    let mut terms = Vec::with_capacity(n);
    let mut rows: Vec<_> = a
        .row_iter()
        .enumerate()
        .map(|(i, row)| {
            if row.iter().enumerate().any(|(j, x)| i != j && x.val() < 0.) {
                return false;
            }
            terms.clear();
            terms.extend(
                row.iter()
                    .map(|x| (ScaledJetCoeff::from_f64(1.), [x.val()])),
            );
            f64::sum_products(&terms) == 0.
        })
        .collect();
    let mut removed: Vec<_> = (0..n).filter(|&i| !rows[i]).collect();
    while let Some(j) = removed.pop() {
        for i in 0..n {
            if rows[i] && a[(i, j)].val() != 0. {
                rows[i] = false;
                removed.push(i);
            }
        }
    }
    // A block of zero rows needs no correction.
    if !(0..n).any(|i| rows[i] && a[(i, i)].val() != 0.) {
        rows.fill(false);
    }
    rows
}

// Higham (2005) uses a subordinate norm. Take the log before restoring
// the scale of the 1-norm so that a finite column may sum past f64::MAX.
fn squarings<T: Real + 'static>(a: &DMatrix<T>, powers: &[i32], extreme: bool) -> i32 {
    let b = a.map_with_location(|i, j, x| scalbn_bits(x.val().abs(), powers[j] - powers[i]));
    let peak = b.max().max(1.);
    let norm = b
        .column_iter()
        .map(|c| c.iter().map(|x| x / peak).sum::<f64>())
        .fold(0., f64::max);
    // Al-Mohy & Higham (2009), θ₁₃. Leave extra headroom for large seeds.
    let theta: f64 = if extreme { 0.5 } else { 4.25 };
    (peak.log2() + norm.log2() - theta.log2()).ceil().max(0.) as i32
}

fn solve_pade<T: Real + 'static>(
    scaled: &DMatrix<T>,
    separate: &[bool],
) -> Result<DMatrix<T>, MvnExpmAaaError> {
    let (w, v) = pade(scaled);
    // Solve QX = P for X = exp(B) − D. If Dⱼⱼ = 1, the corresponding
    // column of P is (V + U) − (V − U) = W without cancellation.
    let p = w.map_with_location(|i, j, x| if separate[j] { x } else { v[(i, j)] + x * 0.5 });
    let q = mat_add(&v, &w, -0.5);
    let inv = q
        .map(Real::val)
        .try_inverse()
        .ok_or(MvnExpmAaaError::ConvergenceFailed)?
        .map(T::from_f64);
    let mut x = mat_mul(&inv, &p);
    if T::derivative_order() > 0 {
        // With Q₀ fixed, X = Q₀⁻¹(P − (Q−Q₀)X) lifts one order per step.
        let delta = q.map(|v| v - v.val());
        for _ in 0..T::derivative_order() {
            x = mat_mul(&inv, &mat_add(&p, &mat_mul(&delta, &x), -1.));
        }
    }
    Ok(x)
}

// The final column of exp([B, Bv; 0, 0]) is (exp(B)−I)v, with v
// the indicator of the closed rows. This column carries any risk that
// changes row sums, even at a conservative primal.
fn augment_row_response<T: Real + 'static>(a: DMatrix<T>, closed: &[bool]) -> DMatrix<T> {
    if !closed
        .iter()
        .enumerate()
        .any(|(i, &is_closed)| is_closed && a.row(i).iter().any(Real::has_nonzero_derivative_lanes))
    {
        return a;
    }
    let n = a.nrows();
    let mut terms = Vec::with_capacity(n);
    let response: Vec<_> = (0..n)
        .map(|i| {
            terms.clear();
            terms.extend(
                (0..n)
                    .filter(|&j| closed[j])
                    .map(|j| (ScaledJetCoeff::from_f64(1.), [a[(i, j)]])),
            );
            let v = T::sum_products(&terms);
            if closed[i] { v - v.val() } else { v }
        })
        .collect();
    if response
        .iter()
        .all(|v| v.val() == 0. && !v.has_nonzero_derivative_lanes())
    {
        return a;
    }
    DMatrix::from_fn(n + 1, n + 1, |i, j| {
        if i == n {
            T::zero()
        } else if j == n {
            response[i]
        } else {
            a[(i, j)]
        }
    })
}

fn restore_row_sum<T: Real>(x: &mut DMatrix<T>, i: usize, target: f64, closed: &[bool]) {
    let n = closed.len();
    let mut largest = i;
    for j in 0..n {
        if closed[j] && x[(i, j)].val().abs() > x[(i, largest)].val().abs() {
            largest = j;
        }
    }
    let mut residual = T::from_f64(target);
    if x.ncols() > n {
        let d = x[(i, n)];
        residual += d - d.val();
    }
    for j in 0..n {
        if closed[j] && j != largest {
            residual -= x[(i, j)];
        }
    }
    x[(i, largest)] = residual;
}

fn finite<T: Real>(x: &DMatrix<T>) -> Result<(), MvnExpmAaaError> {
    if x.iter().all(Real::all_lanes_finite) {
        Ok(())
    } else {
        Err(MvnExpmAaaError::ConvergenceFailed)
    }
}

// Restore the original units inside each dot product when the final
// square could underflow before undoing the similarity transformation.
fn unbalanced_square<T: Real + 'static>(
    x: &DMatrix<T>,
    powers: &[i32],
) -> Result<DMatrix<T>, MvnExpmAaaError> {
    let n = powers.len();
    let mut terms = Vec::with_capacity(n);
    let result = DMatrix::from_fn(n, n, |i, j| {
        let weight = ScaledJetCoeff::from_f64(1.).scale_exp2((powers[i] - powers[j]).into());
        terms.clear();
        terms.extend((0..n).map(|k| (weight, [x[(i, k)], x[(k, j)]])));
        T::sum_products(&terms)
    });
    finite(&result)?;
    Ok(result)
}

/// Scaling and squaring with a diagonal Padé approximant of order 13.
/// For acyclic matrices with a common diagonal and extreme entry scales,
/// evaluate the finite power series to avoid losing small paths.
pub fn expm_pade13(a: &DMatrix<f64>) -> Result<DMatrix<f64>, MvnExpmAaaError> {
    expm_real(a)
}

/// Matrix exponential with implicit derivatives of the Padé solve.
/// Built-in forward seeds through order four can be evaluated as
/// separate Fréchet directions when scaling would lose their units.
/// Higher orders and live reverse variables use the original scalar
/// arithmetic throughout and require representable intermediate lanes.
pub fn expm_real<T: Real + 'static>(a: &DMatrix<T>) -> Result<DMatrix<T>, MvnExpmAaaError> {
    exponential(a, true)
}

fn exponential<T: Real + 'static>(
    a: &DMatrix<T>,
    recover_forward: bool,
) -> Result<DMatrix<T>, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        let n = a.nrows();
        if n != a.ncols() || n == 0 {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if !a.iter().all(Real::all_lanes_finite) {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        if a.iter()
            .enumerate()
            .all(|(k, x)| k % (n + 1) == 0 || (x.val() == 0. && !x.has_nonzero_derivative_lanes()))
        {
            let result = a.map_with_location(|i, j, v| if i == j { v.exp() } else { v });
            finite(&result)?;
            return Ok(result);
        }
        let closed = conservative_rows(a);
        let powers = balance(a, &closed, false);
        let extreme = a.iter().any(Real::has_extreme_derivative_lanes);
        let s = squarings(a, &powers, extreme);
        if recover_forward && let Some(result) = forward::recover(a, &powers, s, extreme) {
            return result;
        }
        if let Some(y) = paths::series(a, &powers, &[]) {
            let x = y.map(|(v, _)| v);
            finite(&x)?;
            return Ok(x);
        }
        let scaled = augment_row_response(
            a.map_with_location(|i, j, x| shift(x, powers[j] - powers[i] - s)),
            &closed,
        );
        let m = scaled.nrows();
        // Keep the unit diagonal separate while a slow mode is close to
        // the identity. Otherwise it can round away before any squaring.
        let mut separate: Vec<_> = (0..m).map(|j| scaled[(j, j)].val().abs() < 0.5).collect();
        let mut x = solve_pade(&scaled, &separate)?;
        for k in (0..=s).rev() {
            let wide_square = k == 1
                && powers.iter().any(|&p| p != 0)
                && x.iter()
                    .any(|v| v.val() != 0. && v.val().abs() < f64::MIN_POSITIVE.sqrt());
            for i in 0..m {
                if separate[i] && (k == 0 || wide_square || x[(i, i)].val().abs() > 0.5) {
                    x[(i, i)] += T::one();
                    separate[i] = false;
                }
                if i < n && closed[i] {
                    restore_row_sum(&mut x, i, f64::from(!separate[i]), &closed);
                }
            }
            finite(&x)?;
            if k == 0 {
                break;
            }
            if wide_square {
                return unbalanced_square(&x, &powers);
            }
            // D² = D, so (X+D)² − D = X² + DX + XD.
            let mut next = mat_mul(&x, &x);
            for i in 0..m {
                if separate[i] {
                    for j in 0..m {
                        next[(i, j)] += x[(i, j)];
                        next[(j, i)] += x[(j, i)];
                    }
                }
            }
            x = next;
        }
        if n != m {
            x.resize_mut(n, n, T::zero());
        }
        for j in 0..n {
            for i in 0..n {
                x[(i, j)] = shift(x[(i, j)], powers[i] - powers[j]);
            }
        }
        finite(&x)?;
        Ok(x)
    })
}

// A scalar shift multiplies the exponential and every derivative by
// the same factor. Use a power of two if every relevant Gershgorin
// disc is far into the same half-plane. Passive isolated states can
// be exponentiated separately.
fn shift_origin(b: &mut DMatrix<f64>, directions: &[&DMatrix<f64>]) -> (i32, bool, Vec<bool>) {
    let n = b.nrows();
    let mut isolated = vec![false; n];
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, row) in b.row_iter().enumerate() {
        let radius: f64 = row
            .iter()
            .enumerate()
            .filter(|(j, _)| i != *j)
            .map(|(_, x)| x.abs())
            .sum();
        if radius == 0.
            && (0..n).all(|j| {
                (j == i || b[(j, i)] == 0.)
                    && directions
                        .iter()
                        .all(|d| d[(i, j)] == 0. && d[(j, i)] == 0.)
            })
        {
            isolated[i] = true;
            continue;
        }
        lo = lo.min(b[(i, i)] - radius);
        hi = hi.max(b[(i, i)] + radius);
    }
    let limit = f64::MAX.ln() * 0.5;
    let c = if hi < -limit {
        hi
    } else if lo > limit {
        lo
    } else {
        0.
    };
    let restore = (c * std::f64::consts::LOG2_E).clamp(-4096., 1024.).round() as i32;
    if restore != 0 {
        for i in 0..n {
            b[(i, i)] = if isolated[i] {
                0.
            } else {
                (-f64::from(restore)).mul_add(std::f64::consts::LN_2, b[(i, i)])
            };
        }
    }
    (restore, lo < -limit && restore == 0, isolated)
}

// Normalize the similarity and derivative directions together. A direction
// can be outside f64 in the balanced basis before the two scales cancel.
fn frechet<T: Real + 'static, const N: usize>(
    a: &DMatrix<f64>,
    directions: [&DMatrix<f64>; N],
    seed: impl Fn(f64, [f64; N]) -> T,
    extract: impl Fn(T) -> f64,
) -> Result<(DMatrix<f64>, DMatrix<f64>), MvnExpmAaaError> {
    if a.nrows() == 0 || !a.is_square() || directions.iter().any(|d| d.shape() != a.shape()) {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    if !a
        .iter()
        .chain(directions.iter().flat_map(|d| d.iter()))
        .all(|x| x.is_finite())
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if directions.iter().any(|d| d.iter().all(|&x| x == 0.)) {
        return Ok((expm_pade13(a)?, DMatrix::zeros(a.nrows(), a.ncols())));
    }
    let powers = balance(a, &conservative_rows(a), true);
    if let Some(y) = paths::series(a, &powers, &directions) {
        let n = a.nrows();
        let x = y.columns(0, n).map(|(v, _)| v);
        let d = y.columns(y.ncols() - n, n).map(|(v, _)| v);
        finite(&x)?;
        finite(&d)?;
        return Ok((x, d));
    }
    let scale = |i: usize, j: usize| powers[j] - powers[i];
    let mut b = a.map_with_location(|i, j, x| scalbn_bits(x, scale(i, j)));
    finite(&b)?;
    let (restore, unshifted_decay, isolated) = shift_origin(&mut b, &directions);
    let limits = directions.map(|d| {
        let mut min = i32::MAX;
        let mut max = i32::MIN;
        for (j, col) in d.column_iter().enumerate() {
            for (i, &v) in col.iter().enumerate() {
                if v != 0. {
                    let k = frexp_bits(v).1 + scale(i, j);
                    min = min.min(k);
                    max = max.max(k);
                }
            }
        }
        (min, max)
    });
    // Center each range of exponents. When stiff decay and slow modes
    // coexist, keep their combined scale so a small derivative can survive.
    let target = if unshifted_decay {
        (limits.iter().map(|x| x.1).sum::<i32>() / N as i32).clamp(0, 1024)
    } else {
        0
    };
    let shifts = limits.map(|(min, max)| {
        (target.max((max - min) / 2) - max)
            .max(-1021 - min)
            .min(1024 - max)
    });
    let input = b.map_with_location(|i, j, x| {
        seed(
            x,
            std::array::from_fn(|r| scalbn_bits(directions[r][(i, j)], shifts[r] + scale(i, j))),
        )
    });
    // These directions are already normalized independently.
    let y = exponential(&input, false)?;
    let total = shifts.iter().sum::<i32>();
    let val = y.map_with_location(|i, j, x| {
        if i == j && isolated[i] {
            a[(i, i)].exp()
        } else {
            scalbn_bits(x.val(), restore - scale(i, j))
        }
    });
    let out = y.map_with_location(|i, j, x| scalbn_bits(extract(x), restore - scale(i, j) - total));
    finite(&val)?;
    finite(&out)?;
    Ok((val, out))
}

/// The exponential and its Fréchet derivative in direction `e`.
pub fn expm_frechet1(
    a: &DMatrix<f64>,
    e: &DMatrix<f64>,
) -> Result<(DMatrix<f64>, DMatrix<f64>), MvnExpmAaaError> {
    frechet(a, [e], |val, d| Dual { val, d }, |v| v.d[0])
}

/// The exponential and the mixed derivative of exp(A + tE + uF) at t = u = 0.
pub fn expm_frechet2(
    a: &DMatrix<f64>,
    e: &DMatrix<f64>,
    f: &DMatrix<f64>,
) -> Result<(DMatrix<f64>, DMatrix<f64>), MvnExpmAaaError> {
    frechet(
        a,
        [e, f],
        |val, [e, f]| Jet1::<Dual<1>> {
            v: Dual { val, d: [e] },
            dv: Dual::from_value(f),
        },
        |v| v.dv.d[0],
    )
}
