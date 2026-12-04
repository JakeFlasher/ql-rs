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

pub(super) fn validate_psd(n: usize, data: &[f64]) -> Result<(), MarketModelError> {
    standardized(n, data).map(|_| ())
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
