use crate::DmlError;
use nalgebra::{DMatrix, SymmetricEigen};

#[derive(Clone, Debug, PartialEq)]
pub struct PcaDecomposition {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<Vec<f64>>,
    /// Per-feature mean used to center training states (zeros for non-central PCA).
    pub mean: Vec<f64>,
    pub dim: usize,
}

/// Decompose the population covariance (`center = true`) or the uncentered
/// second moment. Eigenvectors are columns in descending eigenvalue order.
pub fn try_fit_pca(mat: &[Vec<f64>], center: bool) -> Result<PcaDecomposition, DmlError> {
    let m = mat.len();
    let d = mat.first().map_or(0, Vec::len);
    if d == 0 || d > (isize::MAX as usize / size_of::<f64>()).isqrt() {
        return Err(DmlError::InvalidInput("invalid PCA dimensions".into()));
    }
    // Choose the point in each column's range nearest zero. A local origin
    // retains small variations, while mixed signs need no translation.
    let mut origin = if center { mat[0].clone() } else { vec![0.; d] };
    for row in mat {
        if row.len() != d || row.iter().any(|v| !v.is_finite()) {
            return Err(DmlError::InvalidInput(
                "PCA observations must have equal finite dimensions".into(),
            ));
        }
        for (o, &x) in origin.iter_mut().zip(row) {
            *o = 0.0_f64.clamp(o.min(x), o.max(x));
        }
    }

    let mut scales = vec![0.0_f64; d];
    let mut mean = vec![0.0; d];
    for j in 0..d {
        // Compensate before scaling so opposite observations can cancel
        // without rounding away an intervening small value.
        let (mut sum, mut correction) = (0.0_f64, 0.0);
        for row in mat {
            let x = row[j] - origin[j];
            scales[j] = scales[j].max(x.abs());
            if center {
                let next = sum + x;
                correction += if sum.abs() >= x.abs() {
                    (sum - next) + x
                } else {
                    (x - next) + sum
                };
                sum = next;
            }
        }
        if scales[j] == 0.0 {
            scales[j] = 1.0;
        }
        mean[j] = (sum + correction) / m as f64;
    }

    let mut c = DMatrix::<f64>::zeros(d, d);
    let mut residual = vec![0.0; d];
    for row in mat {
        for j in 0..d {
            residual[j] = (row[j] - origin[j] - mean[j]) / scales[j];
            for i in 0..=j {
                c[(i, j)] += residual[i] * residual[j];
            }
        }
    }
    let inv_m = 1.0 / m as f64;
    let mut diagonal = true;
    for i in 0..d {
        mean[i] += origin[i];
        if !mean[i].is_finite() {
            return Err(DmlError::InvalidInput("PCA mean overflow".into()));
        }
        for j in i..d {
            let normalized = c[(i, j)] * inv_m;
            let scale = scales[i] * scales[j];
            let cov = if scale.is_normal() {
                normalized * scale
            } else {
                normalized * scales[i].max(scales[j]) * scales[i].min(scales[j])
            };
            if !cov.is_finite() || (i == j && normalized > 0.0 && cov == 0.0) {
                return Err(DmlError::InvalidInput(
                    "unrepresentable PCA covariance".into(),
                ));
            }
            diagonal &= i == j || cov == 0.0;
            c[(i, j)] = cov;
            c[(j, i)] = cov;
        }
    }
    // A diagonal covariance is already decomposed. Rescaling it by the largest
    // entry inside the eigensolver can erase small independent variances.
    let e = if diagonal {
        SymmetricEigen {
            eigenvalues: c.diagonal(),
            eigenvectors: DMatrix::identity(d, d),
        }
    } else {
        SymmetricEigen::new(c)
    };
    if e.eigenvalues
        .iter()
        .chain(e.eigenvectors.iter())
        .any(|x| !x.is_finite())
    {
        return Err(DmlError::InvalidInput(
            "non-finite PCA eigendecomposition".into(),
        ));
    }
    let mut ix: Vec<usize> = (0..d).collect();
    ix.sort_by(|&i, &j| e.eigenvalues[j].total_cmp(&e.eigenvalues[i]));
    let vals = ix.iter().map(|&i| e.eigenvalues[i].max(0.)).collect();
    let vecs = (0..d)
        .map(|r| ix.iter().map(|&i| e.eigenvectors[(r, i)]).collect())
        .collect();
    Ok(PcaDecomposition {
        eigenvalues: vals,
        eigenvectors: vecs,
        mean,
        dim: d,
    })
}

pub fn fit_classical_pca(states: &[Vec<f64>]) -> PcaDecomposition {
    try_fit_pca(states, true).expect("invalid centered PCA input")
}
pub fn fit_differential_pca_non_central(z: &[Vec<f64>]) -> PcaDecomposition {
    try_fit_pca(z, false).expect("invalid non-central PCA input")
}
pub fn fit_differential_pca_central(z: &[Vec<f64>]) -> PcaDecomposition {
    fit_classical_pca(z)
}
impl PcaDecomposition {
    pub fn encode(&self, x: &[f64], p: usize) -> Vec<f64> {
        assert_eq!(x.len(), self.dim, "PCA vector dimension mismatch");
        (0..p.min(self.dim))
            .map(|j| {
                (0..self.dim)
                    .map(|i| self.eigenvectors[i][j] * (x[i] - self.mean[i]))
                    .sum()
            })
            .collect()
    }
    pub fn decode(&self, l: &[f64]) -> Vec<f64> {
        (0..self.dim)
            .map(|i| {
                l.iter()
                    .take(self.dim)
                    .enumerate()
                    .map(|(j, &v)| self.eigenvectors[i][j] * v)
                    .sum::<f64>()
                    + self.mean[i]
            })
            .collect()
    }
    pub fn project_vector(&self, v: &[f64], p: usize) -> Vec<f64> {
        self.decode(&self.encode(v, p))
    }
    pub fn truncation_error_bound(&self, p: usize) -> f64 {
        self.eigenvalues.iter().skip(p).sum()
    }
    pub fn explained_ratio(&self, p: usize) -> f64 {
        let total: f64 = self.eigenvalues.iter().sum();
        if total == 0.0 {
            0.0
        } else if total.is_finite() {
            self.eigenvalues.iter().take(p).sum::<f64>() / total
        } else {
            let scaled = self.eigenvalues.iter().map(|&v| v / self.eigenvalues[0]);
            scaled.clone().take(p).sum::<f64>() / scaled.sum::<f64>()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HugeSavineDifferentialPcaSpec<T: ql_ad::Real = f64> {
    pub state_samples: Vec<Vec<T>>,
    pub payoff_samples: Vec<T>,
    pub aad_gradient_samples: Vec<Vec<T>>,
    pub twin_fd_gradient_samples: Vec<Vec<T>>,
    pub retained_rank: usize,
    pub ridge_regularization: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HugeSavineDifferentialPcaReport<T: ql_ad::Real = f64> {
    pub diff_pca_eigenvalues: Vec<T>,
    pub standard_pca_eigenvalues: Vec<T>,
    pub diff_pca_explained_relevance_ratio: T,
    pub standard_pca_captured_relevance_ratio: T,
    pub truncation_gradient_mse_bound: T,
    pub diff_pca_projected_pricing_rmse: T,
    pub standard_pca_projected_pricing_rmse: T,
    pub twin_difference_dml_pricing_rmse: T,
    pub relevance_compression_gain_ratio: T,
}

fn sym_eigen_jacobi<T: ql_ad::Real>(mat: &[Vec<T>], sweeps: usize) -> (Vec<T>, Vec<Vec<T>>) {
    let n = mat.len();
    let mut a = vec![T::zero(); n * n];
    for (i, row) in mat.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            a[i * n + j] = value;
        }
    }
    let mut v = vec![T::zero(); n * n];
    for i in 0..n {
        v[i * n + i] = T::one();
    }
    // Jacobi converges quadratically; cap sweeps and stop once the off-diagonal
    // entries reach roundoff relative to the largest diagonal entry.
    let max_sweeps = sweeps.clamp(2, 64);
    for _ in 0..max_sweeps {
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let diff = a[q * n + q] - a[p * n + p];
                // At multiplicity the eigenvectors have no unique derivative.
                let scale = diff.val().abs().max(apq.val().abs());
                if scale == 0.0 {
                    continue;
                }
                let d = diff / scale;
                let b = apq / scale;
                let disc = (d * d + b * b * 4.0).sqrt();
                let tangent = b * 2.0 / (d + disc * if diff.val() >= 0.0 { 1.0 } else { -1.0 });
                let c = T::one() / (T::one() + tangent * tangent).sqrt();
                let sn = tangent * c;
                for row in 0..n {
                    let akp = a[row * n + p];
                    let akq = a[row * n + q];
                    a[row * n + p] = c * akp - sn * akq;
                    a[row * n + q] = sn * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - sn * aqk;
                    a[q * n + k] = sn * apk + c * aqk;
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - sn * vkq;
                    v[k * n + q] = sn * vkp + c * vkq;
                }
            }
        }
        let mut off_norm = 0.0_f64;
        let mut diag_norm = 0.0_f64;
        let mut active_offdiag_lanes = false;
        for i in 0..n {
            diag_norm = diag_norm.max(a[i * n + i].val().abs());
            for j in (i + 1)..n {
                off_norm = off_norm.max(a[i * n + j].val().abs());
                active_offdiag_lanes |= a[i * n + j].has_nonzero_derivative_lanes();
            }
        }
        // A diagonal matrix needs no rotations even when diagonal derivative
        // lanes are active.  If an off-diagonal jet lane is active, however,
        // keep the deterministic rotations until the sweep cap.
        if !active_offdiag_lanes && off_norm <= 1e-14 * diag_norm {
            break;
        }
    }
    let mut ix: Vec<usize> = (0..n).collect();
    ix.sort_by(|&i, &j| a[j * n + j].val().total_cmp(&a[i * n + i].val()));
    let vals = ix
        .iter()
        .map(|&i| a[i * n + i].max_val(T::zero()))
        .collect::<Vec<_>>();
    let vecs = (0..n)
        .map(|r| ix.iter().map(|&i| v[r * n + i]).collect())
        .collect();
    (vals, vecs)
}

// Differential PCA diagonalizes the gradient moment. State projections can remain correlated.
// Fit all retained coordinates jointly, including their cross-products.
fn projected_ridge<T: ql_ad::Real>(z: &[T], y: &[T], rank: usize, ridge: T) -> Vec<T> {
    if rank == 0 {
        return Vec::new();
    }
    let mut gram = vec![vec![T::zero(); rank + 1]; rank];
    for (row, &target) in z.chunks_exact(rank).zip(y) {
        for i in 0..rank {
            gram[i][i] += row[i] * row[i] + ridge;
            for j in i + 1..rank {
                gram[i][j] += row[i] * row[j];
            }
            gram[i][rank] += row[i] * target;
        }
    }

    // Eliminate in the upper triangle. Drop a redundant unregularized column
    // relative to its own scale, so changing units does not change the rank.
    let tol = f64::EPSILON * rank as f64;
    let diagonal: Vec<_> = (0..rank).map(|i| gram[i][i].val()).collect();
    for i in 0..rank {
        let (head, tail) = gram.split_at_mut(i + 1);
        let pivot = &mut head[i];
        let denom = pivot[i];
        if denom.val() <= tol * diagonal[i] {
            pivot[i..].fill(T::zero());
            continue;
        }
        for (j, row) in (i + 1..rank).zip(tail) {
            let factor = pivot[j] / denom;
            for k in j..=rank {
                row[k] -= factor * pivot[k];
            }
        }
        for value in &mut pivot[i + 1..] {
            *value /= denom;
        }
    }
    let mut beta = vec![T::zero(); rank];
    for i in (0..rank).rev() {
        let mut b = gram[i][rank];
        for j in i + 1..rank {
            b -= gram[i][j] * beta[j];
        }
        beta[i] = b;
    }
    beta
}

fn pricing_rmse<T: ql_ad::Real>(errors: impl ExactSizeIterator<Item = T> + Clone) -> T {
    let n = errors.len() as f64;
    let mut peak = 0_f64;
    let mut sum = T::zero();
    for r in errors.clone() {
        peak = peak.max(r.val().abs());
        sum += r * r;
    }
    let mse = sum / T::from_f64(n);
    if peak == 0. || mse.val().is_normal() || !mse.val().is_finite() {
        return mse.sqrt();
    }

    // For subnormal squared errors lift the norm directly. Its curvature
    // comes only from perturbations perpendicular to the residual vector.
    let ssq = errors
        .clone()
        .map(|r| (r.val() / peak).powi(2))
        .sum::<f64>();
    let rms = peak * (ssq / n).sqrt();
    if rms == 0. {
        return T::zero();
    }
    let linear = errors
        .clone()
        .fold(T::zero(), |a, r| a + (r - r.val()) * (r.val() / rms))
        / n;
    let mut result = linear + rms;
    if T::needs_second_order() {
        let curvature = errors.fold(T::zero(), |a, r| {
            let transverse = (r - r.val()) - linear * (r.val() / rms);
            a + transverse * transverse
        });
        result += (curvature / (2. * n)) / rms;
    }
    result
}

fn zero_huge_report<T: ql_ad::Real>() -> HugeSavineDifferentialPcaReport<T> {
    HugeSavineDifferentialPcaReport {
        diff_pca_eigenvalues: Vec::new(),
        standard_pca_eigenvalues: Vec::new(),
        diff_pca_explained_relevance_ratio: T::zero(),
        standard_pca_captured_relevance_ratio: T::zero(),
        truncation_gradient_mse_bound: T::zero(),
        diff_pca_projected_pricing_rmse: T::zero(),
        standard_pca_projected_pricing_rmse: T::zero(),
        twin_difference_dml_pricing_rmse: T::zero(),
        relevance_compression_gain_ratio: T::zero(),
    }
}

pub fn evaluate_huge_savine_differential_pca_and_twin_dml<T: ql_ad::Real>(
    s: &HugeSavineDifferentialPcaSpec<T>,
) -> HugeSavineDifferentialPcaReport<T> {
    let n = s
        .state_samples
        .len()
        .min(s.payoff_samples.len())
        .min(s.aad_gradient_samples.len())
        .min(s.twin_fd_gradient_samples.len());
    if n == 0 {
        return zero_huge_report();
    }
    let d = (0..n)
        .map(|i| {
            s.state_samples[i]
                .len()
                .min(s.aad_gradient_samples[i].len())
                .min(s.twin_fd_gradient_samples[i].len())
        })
        .min()
        .unwrap_or(0);
    if d == 0 {
        return zero_huge_report();
    }
    let mut cg = vec![vec![T::zero(); d]; d];
    let mut sx = vec![vec![T::zero(); d]; d];
    for i in 0..n {
        for p in 0..d {
            for q in p..d {
                cg[p][q] += s.aad_gradient_samples[i][p] * s.aad_gradient_samples[i][q];
                sx[p][q] += s.state_samples[i][p] * s.state_samples[i][q];
            }
        }
    }
    let inv_n = T::from_f64(1.0 / n as f64);
    for p in 0..d {
        for q in p..d {
            cg[p][q] *= inv_n;
            sx[p][q] *= inv_n;
            if q != p {
                cg[q][p] = cg[p][q];
                sx[q][p] = sx[p][q];
            }
        }
    }
    let ridge = s.ridge_regularization.max_val(T::zero()) * T::from_f64(1e-6);
    for i in 0..d {
        cg[i][i] += ridge;
        sx[i][i] += ridge;
    }
    let (eval_d, vec_d) = sym_eigen_jacobi(&cg, 8 * d * d);
    let (eval_s, vec_s) = sym_eigen_jacobi(&sx, 8 * d * d);
    let rank = s.retained_rank.min(d);
    let tr = eval_d.iter().copied().fold(T::zero(), |a, x| a + x);
    let total_d = if tr.val() == 0.0 { T::one() } else { tr };
    let mut diff_sum = T::zero();
    for x in eval_d.iter().take(rank) {
        diff_sum += *x;
    }
    let mut std_cap = T::zero();
    for j in 0..rank {
        let mut q = T::zero();
        for p in 0..d {
            for r in 0..d {
                q += vec_s[p][j] * cg[p][r] * vec_s[r][j];
            }
        }
        std_cap += q;
    }
    let mut diff_mse = T::zero();
    for x in eval_d.iter().skip(rank) {
        diff_mse += *x;
    }
    let mut zd_all = vec![T::zero(); n * rank];
    let mut zs_all = vec![T::zero(); n * rank];
    for i in 0..n {
        for j in 0..rank {
            let mut zd = T::zero();
            let mut zs = T::zero();
            for p in 0..d {
                zd += vec_d[p][j] * s.state_samples[i][p];
                zs += vec_s[p][j] * s.state_samples[i][p];
            }
            zd_all[i * rank + j] = zd;
            zs_all[i * rank + j] = zs;
        }
    }
    let projected_rmse = |z: &[T]| {
        let beta = projected_ridge(z, &s.payoff_samples, rank, s.ridge_regularization);
        pricing_rmse((0..n).map(|i| {
            (0..rank).fold(T::zero(), |v, j| v + z[i * rank + j] * beta[j]) - s.payoff_samples[i]
        }))
    };
    let diff_rmse = projected_rmse(&zd_all);
    let std_rmse = projected_rmse(&zs_all);
    let twin_rmse = pricing_rmse((0..n).map(|i| {
        let mut twin = T::zero();
        for p in 0..d {
            twin += s.state_samples[i][p]
                * (s.aad_gradient_samples[i][p] + s.twin_fd_gradient_samples[i][p])
                * T::from_f64(0.5);
        }
        twin - s.payoff_samples[i]
    }));
    HugeSavineDifferentialPcaReport {
        diff_pca_eigenvalues: eval_d,
        standard_pca_eigenvalues: eval_s,
        diff_pca_explained_relevance_ratio: diff_sum / total_d,
        standard_pca_captured_relevance_ratio: std_cap / total_d,
        truncation_gradient_mse_bound: diff_mse,
        diff_pca_projected_pricing_rmse: diff_rmse,
        standard_pca_projected_pricing_rmse: std_rmse,
        twin_difference_dml_pricing_rmse: twin_rmse,
        // Keep the compatibility denominator only for a perfect fit.
        relevance_compression_gain_ratio: if diff_rmse.val() == 0. {
            std_rmse / 1e-12
        } else {
            std_rmse / diff_rmse
        },
    }
}

/// Checked differential PCA. Repeated eigenvalues do not define individual eigenvector jets.
pub fn try_evaluate_huge_savine_differential_pca_and_twin_dml<T: ql_ad::Real>(
    s: &HugeSavineDifferentialPcaSpec<T>,
) -> Result<HugeSavineDifferentialPcaReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = s.state_samples.len();
        let d = s.state_samples.first().map_or(0, Vec::len);
        if n == 0
            || d == 0
            || s.payoff_samples.len() != n
            || s.aad_gradient_samples.len() != n
            || s.twin_fd_gradient_samples.len() != n
            || [
                &s.state_samples,
                &s.aad_gradient_samples,
                &s.twin_fd_gradient_samples,
            ]
            .iter()
            .any(|rows| {
                rows.iter()
                    .any(|row| row.len() != d || row.iter().any(|x| !x.all_lanes_finite()))
            })
            || s.payoff_samples.iter().any(|x| !x.all_lanes_finite())
            || !s.ridge_regularization.all_lanes_finite()
            || s.ridge_regularization.val() < 0.0
            || s.retained_rank > d
        {
            return Err("invalid differential PCA inputs");
        }
        let report = evaluate_huge_savine_differential_pca_and_twin_dml(s);
        for spectrum in [
            &report.diff_pca_eigenvalues,
            &report.standard_pca_eigenvalues,
        ] {
            if spectrum.iter().any(|x| !x.all_lanes_finite())
                || spectrum.windows(2).any(|w| w[0].val() == w[1].val())
            {
                return Err("non-finite or repeated PCA eigenvalues");
            }
        }
        if [
            report.diff_pca_explained_relevance_ratio,
            report.standard_pca_captured_relevance_ratio,
            report.truncation_gradient_mse_bound,
            report.diff_pca_projected_pricing_rmse,
            report.standard_pca_projected_pricing_rmse,
            report.twin_difference_dml_pricing_rmse,
            report.relevance_compression_gain_ratio,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite differential PCA metrics");
        }
        Ok(report)
    })
}
