use super::MarketModelError;
use nalgebra::{DMatrix, Dyn, SymmetricEigen};

type Spectrum = SymmetricEigen<f64, Dyn>;

fn tolerance(n: usize) -> f64 {
    32.0 * n as f64 * f64::EPSILON
}

fn diagonalize(m: DMatrix<f64>) -> Result<Spectrum, MarketModelError> {
    let n = m.nrows();
    let eig = SymmetricEigen::try_new(m, f64::EPSILON, n.saturating_mul(64))
        .ok_or(MarketModelError::Numerical)?;
    if eig
        .eigenvalues
        .iter()
        .chain(eig.eigenvectors.iter())
        .any(|x| !x.is_finite())
    {
        return Err(MarketModelError::Numerical);
    }
    Ok(eig)
}

// Test PSD after standardization: a large unrelated variance must not hide an
// indefinite correlation block in a small-variance asset pair or basket.
fn standardized(n: usize, data: &[f64]) -> Result<(Vec<f64>, Spectrum), MarketModelError> {
    if n == 0 || n.checked_mul(n) != Some(data.len()) {
        return Err(MarketModelError::Shape);
    }
    if data.iter().any(|x| !x.is_finite()) || (0..n).any(|i| data[i * n + i] < 0.0) {
        return Err(MarketModelError::Domain);
    }
    let sd: Vec<_> = (0..n).map(|i| data[i * n + i].sqrt()).collect();
    let mut corr = DMatrix::zeros(n, n);
    let tol = tolerance(n);
    for i in 0..n {
        if sd[i] != 0.0 {
            corr[(i, i)] = 1.0;
        }
        for j in 0..i {
            let (a, b) = (data[i * n + j], data[j * n + i]);
            let (lo, hi) = (sd[i].min(sd[j]), sd[i].max(sd[j]));
            if lo == 0.0 {
                if a != 0.0 || b != 0.0 {
                    return Err(MarketModelError::Domain);
                }
                continue;
            }
            // Dividing by the smaller scale first avoids losing a representable rho.
            let (x, y) = (a / lo / hi, b / lo / hi);
            if !(x.abs() <= 1.0 + tol && y.abs() <= 1.0 + tol && (x - y).abs() <= tol) {
                return Err(MarketModelError::Domain);
            }
            let r = 0.5 * (x + y);
            corr[(i, j)] = r;
            corr[(j, i)] = r;
        }
    }
    let e = diagonalize(corr)?;
    if e.eigenvalues.iter().any(|&v| v < -tol) {
        return Err(MarketModelError::Domain);
    }
    Ok((sd, e))
}

// Flat and nested quote matrices have distinct shape and precision
// contracts. Inspect the raw entries before taking their symmetric part.
pub(crate) fn correlation_min_eigenvalue<T: ql_ad::Real>(
    n: usize,
    tol: f64,
    entry: impl Fn(usize, usize) -> T,
) -> Result<f64, &'static str> {
    if !ql_math::consistent_correlation_loadings(n, |i, j| entry(i, j).val()) {
        return Err("invalid or inconsistent correlation loadings");
    }
    let mut sym = DMatrix::identity(n, n);
    for i in 0..n {
        let d = entry(i, i);
        if !d.all_lanes_finite() || (d.val() - 1.).abs() > tol {
            return Err("correlation diagonal must equal 1");
        }
        for j in 0..i {
            let (a, b) = (entry(i, j), entry(j, i));
            if !a.all_lanes_finite() || !b.all_lanes_finite() || (a.val() - b.val()).abs() > tol {
                return Err("correlation matrix must be finite and symmetric");
            }
            let avg = (a.val() + b.val()) * 0.5;
            sym[(i, j)] = avg;
            sym[(j, i)] = avg;
        }
    }
    let min = diagonalize(sym)
        .map_err(|_| "correlation eigensolver failed")?
        .eigenvalues
        .min();
    if min < -tol {
        return Err("non-PSD correlation matrix");
    }
    Ok(min)
}

// If the variance mostly cancels, combine net shocks before squaring.
// The quoted covariance may pass the caller's tolerance but be outside
// the tighter factorization tolerance. Retain the original sum then.
pub(crate) fn hedge_deviation<T: ql_ad::Real>(
    n: usize,
    weight: impl Fn(usize) -> T,
    corr: impl Fn(usize, usize) -> T,
) -> Option<T> {
    let live: Vec<_> = (0..n)
        .filter(|&i| {
            let w = weight(i);
            w.val() != 0. || w.has_nonzero_derivative_lanes()
        })
        .collect();
    if let &[i, j] = live.as_slice() {
        return Some(ql_math::correlated_difference_std_dev(
            weight(i),
            -weight(j),
            corr(i, j),
        ));
    }
    let c: Vec<Vec<_>> = live
        .iter()
        .map(|&i| live.iter().map(|&j| corr(i, j)).collect())
        .collect();
    let w: Vec<_> = live.iter().copied().map(weight).collect();
    let (_, root) = ql_math::covariance_factors(&c, true).ok()?;
    let (variance, _) = ql_math::covariance_variance_and_marginals(&c, &root, &w).ok()?;
    (variance.val() >= 0.).then(|| variance.sqrt())
}

pub(super) fn check_bucket<T: ql_ad::Real>(n: usize, quotes: &[T]) -> Result<(), MarketModelError> {
    correlation_min_eigenvalue(n, tolerance(n), |i, j| {
        let q = quotes[i * n + j];
        // An inactive zero row is independent of every live rate.
        if i == j && q.val() == 0. { T::one() } else { q }
    })
    .map(|_| ())
    .map_err(|_| MarketModelError::Domain)
}

/// Leading covariance principal-component loadings, row-normalized to preserve
/// each marginal variance. Input and output are row-major (n×n and n×factors).
/// Full rank recovers the covariance to roundoff. Factor signs are fixed by
/// the largest-magnitude loading (first row on a tie); within repeated
/// eigenspaces rotations are not unique. A cutoff splitting numerically
/// indistinguishable modes, or an unresolved positive-variance row, is an error.
pub fn factor_reduced_root(
    n: usize,
    factors: usize,
    covariance: &[f64],
) -> Result<Vec<f64>, MarketModelError> {
    if factors == 0 || factors > n {
        return Err(MarketModelError::Shape);
    }
    let (sd, ce) = standardized(n, covariance)?;
    let mut result = vec![0.0; n * factors];
    let max_sd = sd.iter().copied().fold(0.0, f64::max);
    if max_sd == 0.0 {
        return Ok(result);
    }

    // Write C = X Xᵀ with X = diag(sd) B and B Bᵀ equal to correlation.
    // Eigenvectors V of Xᵀ X give covariance PCA loadings X V. Project B
    // before restoring row scales: small assets retain their relative precision.
    let tol = tolerance(n);
    let active: Vec<_> = (0..n).filter(|&j| ce.eigenvalues[j] > 0.0).collect();
    let rank = active.len();
    let b = DMatrix::from_fn(n, rank, |i, j| {
        ce.eigenvectors[(i, active[j])] * ce.eigenvalues[active[j]].sqrt()
    });
    let x = DMatrix::from_fn(n, rank, |i, j| (sd[i] / max_sd) * b[(i, j)]);
    let pca = diagonalize(x.tr_mul(&x))?;
    let mut order: Vec<_> = (0..rank).collect();
    order.sort_by(|&i, &j| pca.eigenvalues[j].total_cmp(&pca.eigenvalues[i]));
    let mut keep = factors.min(rank);
    let resolution = tol * pca.eigenvalues[order[0]];
    let split = keep < rank
        && pca.eigenvalues[order[keep - 1]] - pca.eigenvalues[order[keep]] <= resolution;
    if split {
        if pca.eigenvalues[order[keep - 1]] > resolution {
            return Err(MarketModelError::Numerical);
        }
        // Null modes do not constitute a real tie if the resolved subspace
        // already spans every stochastic row to its own marginal precision.
        keep = order
            .iter()
            .take_while(|&&j| pca.eigenvalues[j] > resolution)
            .count();
    }
    let axes = DMatrix::from_fn(rank, keep, |i, j| pca.eigenvectors[(i, order[j])]);
    let projections = b * axes;
    for (i, row) in result.chunks_exact_mut(factors).enumerate() {
        if sd[i] == 0.0 {
            continue;
        }
        let norm = projections.row(i).iter().fold(0.0_f64, |a, &v| a.hypot(v));
        if !norm.is_finite() || norm <= tol || (split && norm < 1.0 - tol) {
            return Err(MarketModelError::Numerical);
        }
        for j in 0..keep {
            row[j] = (projections[(i, j)] / norm) * sd[i];
        }
    }
    for j in 0..keep {
        let mut pivot = result[j];
        for i in 1..n {
            if result[i * factors + j].abs() > pivot.abs() {
                pivot = result[i * factors + j];
            }
        }
        if pivot < 0.0 {
            for row in result.chunks_exact_mut(factors) {
                row[j] = -row[j];
            }
        }
    }
    Ok(result)
}
