//! Strict covariance factors for discontinuous basket payoffs. A Gram error
//! of one ulp can still lose an entire *relative-performance* direction.
use crate::{
    CorrelationRootKind, dated_lognormal_path::EquityPathError as E,
    mc_multi_asset_stopping::correlation_factor_matrix,
};
use num_rational::BigRational as Q;
use num_traits::{ToPrimitive, Zero};
use ql_ad::ScaledJetCoeff as Wide;

type Matrix = Vec<Vec<f64>>;
type Result<T> = std::result::Result<T, E>;

pub(super) fn factor(m: &[Vec<f64>], kind: CorrelationRootKind) -> Result<Matrix> {
    if m.iter().enumerate().any(|(i, r)| r.get(i) != Some(&1.)) {
        return Err(E::Covariance);
    }
    factor_covariance(m, kind)
}

/// Returns loadings in original log-variance units. Zero-variance names use
/// exact zero rows. The legacy spectral orientation is retained on ordinary
/// matrices; near rank loss the independent basis need not be spectral.
pub(super) fn factor_covariance(m: &[Vec<f64>], kind: CorrelationRootKind) -> Result<Matrix> {
    let n = m.len();
    if n == 0 || m.iter().any(|r| r.len() != n) {
        return Err(E::Shape);
    }
    for i in 0..n {
        if !m[i][i].is_finite() || m[i][i] < 0. {
            return Err(E::Covariance);
        }
        for j in 0..i {
            if !m[i][j].is_finite() || m[i][j] != m[j][i] || gap(m, i, j).hi < 0. {
                return Err(E::Covariance);
            }
        }
    }
    // A truly perfect pair has exactly proportional *whole* covariance rows.
    // Use the largest-variance representative so scaling never has to recover
    // a large row by amplifying an underflowed loading.
    let mut order: Vec<_> = (0..n).filter(|&i| m[i][i] > 0.).collect();
    order.sort_by(|&i, &j| m[j][j].total_cmp(&m[i][i]).then(i.cmp(&j)));
    let mut reps: Vec<usize> = Vec::new();
    let mut owner = vec![None; n];
    for i in order {
        if let Some(&j) = reps.iter().find(|&&j| gap(m, i, j).is_zero()) {
            let of = Wide::from_f64;
            if (0..n).any(|k| of(m[i][k]) * m[j][j] != of(m[j][k]) * m[i][j]) {
                return Err(E::Covariance);
            }
            owner[i] = Some(j);
        } else {
            reps.push(i);
            owner[i] = Some(i);
        }
    }
    reps.sort_unstable();
    if reps.is_empty() {
        return Ok(vec![vec![0.; n]; n]);
    }
    let block: Matrix = reps
        .iter()
        .map(|&i| reps.iter().map(|&j| m[i][j]).collect())
        .collect();
    let core = unique(&block, kind)?;
    if reps.len() == n {
        return Ok(core);
    }
    let mut root = vec![vec![0.; n]; n];
    for (i, rep) in owner.into_iter().enumerate() {
        let Some(j) = rep else { continue };
        let r = reps.binary_search(&j).expect("stored representative");
        for (k, &axis) in reps.iter().enumerate() {
            let val = if m[i][i] == m[j][j] {
                core[r][k]
            } else {
                (Wide::from_f64(core[r][k]) / m[j][j].sqrt() * m[i][i].sqrt()).to_f64()
            };
            root[i][axis] = if m[i][j] < 0. { -val } else { val };
        }
    }
    if raw_crosses(&root, m) {
        return Ok(root);
    }
    // Scaling a redundant row over an exceptionally wide dynamic range can
    // underflow a needed loading. Try the original units before giving up.
    let a = exact(m)?;
    if raw_crosses(&a, m) {
        Ok(a)
    } else {
        Err(E::Numerical)
    }
}
fn gap(m: &[Vec<f64>], i: usize, j: usize) -> Wide {
    Wide::from_f64(m[i][i]) * m[j][j] - Wide::from_f64(m[i][j]) * m[i][j]
}
fn unique(m: &[Vec<f64>], kind: CorrelationRootKind) -> Result<Matrix> {
    let n = m.len();
    let sd: Vec<_> = (0..n).map(|i| m[i][i].sqrt()).collect();
    if n == 1 {
        return Ok(vec![vec![sd[0]]]);
    }
    let mut c = vec![vec![0.; n]; n];
    let mut normal = true;
    for i in 0..n {
        c[i][i] = 1.;
        for j in 0..i {
            let r = (Wide::from_f64(m[i][j]) / sd[i] / sd[j]).to_f64();
            if r.abs() >= 1. || r == 0. && m[i][j] != 0. {
                normal = false;
            }
            c[i][j] = r;
            c[j][i] = r;
        }
    }
    if normal
        && let Ok(b) = correlation_factor_matrix(&c, kind)
        && resolved(&b, m, &c)
    {
        let scale = |mut b: Matrix, order: &[usize]| {
            for (p, &i) in order.iter().enumerate() {
                for x in &mut b[p] {
                    *x *= sd[i];
                }
            }
            if order.iter().copied().eq(0..n) {
                return b;
            }
            let mut out = vec![Vec::new(); n];
            for (i, row) in order.iter().copied().zip(b) {
                out[i] = row;
            }
            out
        };
        let mut order: Vec<_> = (0..n).collect();
        let a = scale(b, &order);
        if raw_crosses(&a, m) {
            return Ok(a);
        }
        // An almost orthogonal pair can lose its nonzero covariance in a
        // rotated basis, or in raw units after scaling. Try a triangular
        // orientation with small faces first before invoking exact pivots.
        order.sort_by(|&i, &j| sd[i].total_cmp(&sd[j]).then(i.cmp(&j)));
        let p: Matrix = order
            .iter()
            .map(|&i| order.iter().map(|&j| c[i][j]).collect())
            .collect();
        if let Ok(b) = correlation_factor_matrix(&p, CorrelationRootKind::Cholesky) {
            let a = scale(b, &order);
            if raw_crosses(&a, m) {
                return Ok(a);
            }
        }
    }
    let v = m[0][0];
    let k = m[0][1];
    let a = if (0..n).all(|i| m[i][i] == v && (0..i).all(|j| m[i][j] == k)) {
        equicorrelated(n, v, k)?
    } else {
        exact(m)?
    };
    if raw_crosses(&a, m) {
        Ok(a)
    } else {
        Err(E::Numerical)
    }
}
// Preserve the quoted nonzero cross-covariance in its own units, including
// when multiplying unit-variance rows by very different volatilities.
fn raw_crosses(b: &[Vec<f64>], m: &[Vec<f64>]) -> bool {
    let tol = 512. * b.len() as f64 * f64::EPSILON;
    for i in 0..b.len() {
        for j in 0..i {
            let k = m[i][j];
            if k == 0. {
                continue;
            }
            let g = b[i]
                .iter()
                .zip(&b[j])
                .fold(Wide::ZERO, |s, (&x, &y)| s + Wide::from_f64(x) * y);
            if g.to_f64() != k && ((g - Wide::from_f64(k)) / k).to_f64().abs() > tol {
                return false;
            }
        }
    }
    true
}
// A posteriori Gram and contrast checks, plus a lower spectral bound well
// clear of the Gram roundoff. A tolerance here chooses a more accurate
// factorization; it is never used to delete a positive mode.
fn resolved(b: &[Vec<f64>], m: &[Vec<f64>], c: &[Vec<f64>]) -> bool {
    let n = b.len();
    let tol = 64. * (n as f64) * f64::EPSILON;
    for i in 0..n {
        for j in 0..=i {
            let mut g = 0.;
            let mut v = 0.;
            let sign = c[i][j].signum();
            for (&x, &y) in b[i].iter().zip(&b[j]) {
                g = x.mul_add(y, g);
                let d = x - sign * y;
                v = d.mul_add(d, v);
            }
            if !g.is_finite() || (g - c[i][j]).abs() > tol {
                return false;
            }
            if i != j && c[i][j].abs() > 0.5 {
                // 2(1−|ρ|) without subtracting from a rounded correlation.
                let expected =
                    (gap(m, i, j) / m[i][i] / m[j][j] * (2. / (1. + c[i][j].abs()))).to_f64();
                if !(expected > 0. && (v - expected).abs() <= 8. * tol * expected) {
                    return false;
                }
            }
        }
    }
    let threshold = 4. * (n as f64) * tol;
    if (0..n).all(|i| b[i][i + 1..].iter().all(|&x| x == 0.)) {
        // Row/column sums of |L^-1| bounded by triangular substitution.
        let mut r = vec![1.; n];
        let mut s = r.clone();
        for i in 0..n {
            for j in 0..i {
                r[i] += b[i][j].abs() * r[j];
            }
            r[i] /= b[i][i].abs();
            let k = n - 1 - i;
            for j in k + 1..n {
                s[k] += b[j][k].abs() * s[j];
            }
            s[k] /= b[k][k].abs();
        }
        let max = |x: Vec<f64>| x.into_iter().fold(0., f64::max);
        return (1. / max(r)) / max(s) > threshold;
    }
    // Spectral columns are nearly orthogonal on well-conditioned inputs.
    // Gershgorin on BᵀB also detects missing non-pairwise directions.
    for i in 0..n {
        let mut lower = b.iter().map(|row| row[i] * row[i]).sum::<f64>();
        for j in 0..n {
            if j != i {
                lower -= b.iter().fold(0., |s, row| row[i].mul_add(row[j], s)).abs();
            }
        }
        if lower <= threshold {
            return false;
        }
    }
    true
}
fn sqrt_wide(v: Wide) -> f64 {
    if v.is_zero() {
        return 0.;
    }
    let e = v.exp2.div_euclid(2);
    Wide::from_f64(v.scale_exp2(-2 * e).to_f64().sqrt())
        .scale_exp2(e)
        .to_f64()
}
// Closed LDL for the common constant-off-diagonal case, including a zero
// final pivot at the negative correlation boundary.
fn equicorrelated(n: usize, v: f64, k: f64) -> Result<Matrix> {
    let (a, r) = (Wide::from_f64(v), Wide::from_f64(k));
    let mut b = vec![vec![0.; n]; n];
    for j in 0..n {
        let end = a + r * (j as f64);
        if end.hi < 0. || end.is_zero() && j + 1 < n {
            return Err(E::Covariance);
        }
        if end.is_zero() {
            break;
        }
        let d = if j == 0 {
            v.sqrt()
        } else {
            sqrt_wide((a - r) * end / (a + r * ((j - 1) as f64)))
        };
        if !d.is_finite() || d <= 0. {
            return Err(E::Numerical);
        }
        b[j][j] = d;
        let x = (r * d / end).to_f64();
        for row in &mut b[j + 1..] {
            row[j] = x;
        }
    }
    Ok(b)
}
// The remaining ambiguous Schur complements involve rational binary64 inputs.
// Exact pivot signs separate singular, barely positive, and indefinite cases.
fn exact(m: &[Vec<f64>]) -> Result<Matrix> {
    let n = m.len();
    let mut a: Vec<Vec<Q>> = m
        .iter()
        .map(|r| {
            r.iter()
                .map(|&x| Q::from_float(x).expect("finite covariance"))
                .collect()
        })
        .collect();
    let mut b = vec![vec![0.; n]; n];
    let mut ids: Vec<_> = (0..n).collect();
    for k in 0..n {
        if (k..n).any(|i| a[i][i] < Q::zero()) {
            return Err(E::Covariance);
        }
        // With exact divisions the usual roundoff-based largest-diagonal
        // preference is unnecessary. A small pivot first can retain a tiny
        // raw-unit cross loading that underflows in the opposite order.
        let pivot = (k..n)
            .filter(|&i| !a[i][i].is_zero())
            .min_by(|&i, &j| a[i][i].cmp(&a[j][j]).then_with(|| ids[i].cmp(&ids[j])))
            .unwrap_or(k);
        if pivot != k {
            a.swap(k, pivot);
            for row in &mut a {
                row.swap(k, pivot);
            }
            ids.swap(k, pivot);
        }
        let d = a[k][k].clone();
        if d < Q::zero() {
            return Err(E::Covariance);
        }
        if d.is_zero() {
            if a[k..].iter().any(|r| r[k..].iter().any(|v| !v.is_zero())) {
                return Err(E::Covariance);
            }
            break;
        }
        let diag = rational_sqrt(&d)?;
        if diag == 0. {
            return Err(E::Numerical);
        }
        b[ids[k]][k] = diag;
        for i in k + 1..n {
            let x = &a[i][k];
            if !x.is_zero() {
                let mag = rational_sqrt(&((x * x) / &d))?;
                b[ids[i]][k] = if x < &Q::zero() { -mag } else { mag };
            }
        }
        for i in k + 1..n {
            let l = &a[i][k] / &d;
            for j in k + 1..=i {
                let s = &a[i][j] - &l * &a[j][k];
                if i == j && s < Q::zero() {
                    return Err(E::Covariance);
                }
                a[j][i] = s.clone();
                a[i][j] = s;
            }
        }
    }
    Ok(b)
}
fn rational_sqrt(v: &Q) -> Result<f64> {
    let e = (i64::try_from(v.numer().bits()).map_err(|_| E::Numerical)?
        - i64::try_from(v.denom().bits()).map_err(|_| E::Numerical)?)
    .div_euclid(2);
    let s = usize::try_from(2 * e.unsigned_abs()).map_err(|_| E::Numerical)?;
    let norm = if e >= 0 {
        Q::new_raw(v.numer().clone(), v.denom() << s)
    } else {
        Q::new_raw(v.numer() << s, v.denom().clone())
    };
    let x = Wide::from_f64(norm.to_f64().ok_or(E::Numerical)?.sqrt())
        .scale_exp2(e)
        .to_f64();
    x.is_finite().then_some(x).ok_or(E::Numerical)
}
