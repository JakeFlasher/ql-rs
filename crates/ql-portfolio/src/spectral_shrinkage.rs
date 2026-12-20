//! Analytical nonlinear spectral covariance shrinkage (`QIS`, `LIS`, `GIS`, `ANS` Epanechnikov)
//! with exact first- and second-order Loewner / Daleckii–Krein spectral matrix sensitivities.
//!
//! References:
//! - Ledoit, O. & Wolf, M. (2020). "Analytical Nonlinear Shrinkage of Large-Dimensional
//!   Covariance Matrices." *Annals of Statistics*, 48(5), 3043–3065 (`arXiv:1807.11322`).
//! - Ledoit, O. & Wolf, M. (2022). "Quadratic Shrinkage for Large Covariance Matrices."
//!   *Journal of Financial Economics*, 143(1), 341–367.

use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use thiserror::Error;

/// Errors returned by analytical nonlinear spectral covariance shrinkage routines.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SpectralShrinkageError {
    /// Empty matrix, mismatched row lengths, non-positive effective degrees of freedom, or non-PSD input.
    #[error("invalid covariance or return matrix dimensions")]
    InvalidDimensions,
    /// Non-finite scalar encountered in returns, covariance, or bandwidth parameter.
    #[error("non-finite scalar encountered in spectral shrinkage input")]
    NonFiniteInput,
    /// Singular concentration ratio `p > n_eff` is unsupported by pure inverse shrinkers (`LIS`/`GIS`).
    #[error(
        "singular concentration ratio ({assets} assets > {observations} observations) is unsupported by LIS/GIS"
    )]
    SingularRatioUnsupported {
        /// Number of portfolio assets `p`.
        assets: usize,
        /// Number of observations or effective degrees of freedom `n`.
        observations: usize,
    },
    /// Input covariance matrix fails symmetry check.
    #[error("sample covariance matrix is not symmetric")]
    NonSymmetricCovariance,
    /// Symmetric eigendecomposition failed to converge or lost orthogonality.
    #[error("symmetric eigendecomposition failed")]
    EigendecompositionFailed,
}

/// Nonlinear spectral shrinkage estimator family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShrinkageMethod {
    /// Quadratic Inverse Shrinkage (Ledoit & Wolf, *JFE* 2022); supports both `p <= n` and `p > n`.
    #[default]
    Qis,
    /// Linear Inverse Shrinkage / smoothed Stein shrinker (Ledoit & Wolf, *JFE* 2022 §4.3);
    /// supports both `p <= n` and singular `p > n`.
    Lis,
    /// Geometric Inverse Shrinkage (Ledoit & Wolf, *JFE* 2022 §4.3);
    /// supports both `p <= n` and singular `p > n`.
    Gis,
    /// Analytical Nonlinear Shrinkage with compact-support Epanechnikov kernel
    /// (Ledoit & Wolf, *Ann. Statist.* 2020); supports both `p <= n` and `p > n`.
    AnsEpanechnikov,
}

/// Configuration for analytical nonlinear spectral shrinkage.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralShrinkageSpec<T: Real = f64> {
    /// Spectral shrinkage kernel family.
    pub method: ShrinkageMethod,
    /// Optional local bandwidth override `h` (defaults to `n_eff^{-1/3}` when `None`).
    pub bandwidth_override: Option<T>,
    /// Whether `shrink_sample_covariance` subtracts column sample means (`n_eff = n - 1`).
    pub demean: bool,
}

impl<T: Real> Default for SpectralShrinkageSpec<T> {
    fn default() -> Self {
        Self {
            method: ShrinkageMethod::Qis,
            bandwidth_override: None,
            demean: true,
        }
    }
}

impl<T: Real> SpectralShrinkageSpec<T> {
    /// Construct a default specification for the given [`ShrinkageMethod`].
    #[must_use]
    pub fn new(method: ShrinkageMethod) -> Self {
        Self {
            method,
            bandwidth_override: None,
            demean: true,
        }
    }
}

/// Output of analytical nonlinear spectral covariance shrinkage.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralShrinkageReport<T: Real = f64> {
    /// Shrunk SPD covariance estimator `\hat{\Sigma} = U diag(\hat{\delta}) U^T`.
    pub shrunk_covariance: Vec<Vec<T>>,
    /// Shrunk SPD precision estimator `\hat{\Omega} = U diag(1 / \hat{\delta}) U^T`.
    pub shrunk_precision: Vec<Vec<T>>,
    /// Ascending sample eigenvalues `\lambda_1 <= ... <= \lambda_p`.
    pub sample_eigenvalues: Vec<T>,
    /// Shrunk strictly positive eigenvalues `\hat{\delta}_1, ..., \hat{\delta}_p`.
    pub shrunk_eigenvalues: Vec<T>,
    /// Concentration ratio `c = p / n_eff`.
    pub concentration_ratio: f64,
    /// Numerical rank `#\{\lambda_j > \tau_null\}` of the sample covariance matrix.
    pub numerical_rank: usize,
    /// Absolute trace discrepancy `|tr(\hat{\Sigma}) - tr(S)|`.
    pub trace_preservation_error: T,
    /// Spectral condition number `\max_i \hat{\delta}_i / \min_i \hat{\delta}_i`.
    pub condition_number: T,
}

/// Estimate the sample covariance of an `n x p` return panel and apply analytical nonlinear
/// spectral shrinkage, lifting exact sensitivities across `T: Real`.
pub fn shrink_sample_covariance<T: Real>(
    returns: &[Vec<T>],
    spec: &SpectralShrinkageSpec<T>,
) -> Result<SpectralShrinkageReport<T>, SpectralShrinkageError> {
    TapeScope::rollback_on_err(|| shrink_sample_covariance_inner(returns, spec))
}

fn shrink_sample_covariance_inner<T: Real>(
    returns: &[Vec<T>],
    spec: &SpectralShrinkageSpec<T>,
) -> Result<SpectralShrinkageReport<T>, SpectralShrinkageError> {
    let n_obs = returns.len();
    let min_obs = if spec.demean { 2 } else { 1 };
    if n_obs < min_obs {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    let p = returns[0].len();
    if p == 0 || returns.iter().any(|row| row.len() != p) {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    if returns
        .iter()
        .flatten()
        .any(|x| !x.all_lanes_finite() || !x.val().is_finite())
    {
        return Err(SpectralShrinkageError::NonFiniteInput);
    }
    if let Some(h) = spec.bandwidth_override {
        if !h.all_lanes_finite() || !h.val().is_finite() {
            return Err(SpectralShrinkageError::NonFiniteInput);
        }
        if h.val() <= 0.0 {
            return Err(SpectralShrinkageError::InvalidDimensions);
        }
    }

    let n_eff = if spec.demean { n_obs - 1 } else { n_obs };

    let mut mean = vec![T::zero(); p];
    if spec.demean {
        let inv_n = 1.0 / (n_obs as f64);
        for row in returns {
            for j in 0..p {
                mean[j] += row[j];
            }
        }
        for m in &mut mean {
            *m = *m * inv_n;
        }
    }

    let inv_dof = 1.0 / (n_eff as f64);
    let mut sample_cov = vec![vec![T::zero(); p]; p];
    for row in returns {
        for i in 0..p {
            let di = if spec.demean {
                row[i] - mean[i]
            } else {
                row[i]
            };
            for j in i..p {
                let dj = if spec.demean {
                    row[j] - mean[j]
                } else {
                    row[j]
                };
                sample_cov[i][j] += di * dj;
            }
        }
    }
    for i in 0..p {
        for j in i..p {
            let v = sample_cov[i][j] * inv_dof;
            sample_cov[i][j] = v;
            sample_cov[j][i] = v;
        }
    }

    shrink_covariance_matrix_impl(&sample_cov, n_eff, spec)
}

/// Apply analytical nonlinear spectral shrinkage directly to a `p x p` sample covariance matrix
/// with effective sample size `n_eff` and default bandwidth `h = n_eff^{-1/3}`.
pub fn shrink_covariance_matrix<T: Real>(
    sample_cov: &[Vec<T>],
    n_eff: usize,
    method: ShrinkageMethod,
) -> Result<SpectralShrinkageReport<T>, SpectralShrinkageError> {
    TapeScope::rollback_on_err(|| {
        let spec = SpectralShrinkageSpec::new(method);
        shrink_covariance_matrix_with_spec(sample_cov, n_eff, &spec)
    })
}

/// Apply analytical nonlinear spectral shrinkage directly to a `p x p` sample covariance matrix
/// using a full [`SpectralShrinkageSpec`].
pub fn shrink_covariance_matrix_with_spec<T: Real>(
    sample_cov: &[Vec<T>],
    n_eff: usize,
    spec: &SpectralShrinkageSpec<T>,
) -> Result<SpectralShrinkageReport<T>, SpectralShrinkageError> {
    TapeScope::rollback_on_err(|| shrink_covariance_matrix_impl(sample_cov, n_eff, spec))
}

/// Reverse-mode Loewner / Daleckii–Krein vector-Jacobian product `dL / dS` given primal sample
/// covariance `S` and upstream cotangent `adj_shrunk_cov = dL / d\hat{\Sigma}`.
pub fn loewner_spectral_vjp(
    sample_cov: &[Vec<f64>],
    n_eff: usize,
    method: ShrinkageMethod,
    adj_shrunk_cov: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, SpectralShrinkageError> {
    let spec = SpectralShrinkageSpec::new(method);
    loewner_spectral_vjp_with_spec(sample_cov, n_eff, &spec, adj_shrunk_cov)
}

/// Reverse-mode Loewner / Daleckii–Krein VJP with explicit [`SpectralShrinkageSpec`].
pub fn loewner_spectral_vjp_with_spec(
    sample_cov: &[Vec<f64>],
    n_eff: usize,
    spec: &SpectralShrinkageSpec<f64>,
    adj_shrunk_cov: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, SpectralShrinkageError> {
    let p = sample_cov.len();
    if p == 0
        || n_eff == 0
        || sample_cov.iter().any(|r| r.len() != p)
        || adj_shrunk_cov.len() != p
        || adj_shrunk_cov.iter().any(|r| r.len() != p)
    {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    if sample_cov
        .iter()
        .flatten()
        .chain(adj_shrunk_cov.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(SpectralShrinkageError::NonFiniteInput);
    }
    let h_f64 = match spec.bandwidth_override {
        Some(h) => {
            if !h.is_finite() {
                return Err(SpectralShrinkageError::NonFiniteInput);
            }
            if h <= 0.0 {
                return Err(SpectralShrinkageError::InvalidDimensions);
            }
            h
        }
        None => (n_eff as f64).powf(-1.0 / 3.0),
    };

    validate_symmetry_f64(sample_cov)?;

    if p == 1 {
        if sample_cov[0][0] <= 0.0 {
            return Err(SpectralShrinkageError::InvalidDimensions);
        }
        return Ok(vec![vec![adj_shrunk_cov[0][0]]]);
    }

    let (lambda, u) = decompose_symmetric_sorted(sample_cov)?;
    let tau_null = null_threshold(&lambda, p);
    let is_pos: Vec<bool> = lambda.iter().map(|&l| l > tau_null).collect();
    let lambda_max = spectrum_scale(&lambda);
    let numerical_rank = is_pos.iter().filter(|&&b| b).count();
    if numerical_rank == 0 {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    let (delta, jac_lambda, _) =
        evaluate_shrinkage_and_jacobian(&lambda, &is_pos, n_eff, h_f64, spec.method);

    // Symmetrize upstream cotangent before projecting into eigenbasis.
    let mut adj_tilde = vec![vec![0.0_f64; p]; p];
    let mut tmp = vec![vec![0.0_f64; p]; p];
    for a in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for b in 0..p {
                let sym_ab = 0.5 * (adj_shrunk_cov[a][b] + adj_shrunk_cov[b][a]);
                s += sym_ab * u[b][j];
            }
            tmp[a][j] = s;
        }
    }
    for i in 0..p {
        for j in i..p {
            let mut s = 0.0;
            for a in 0..p {
                s += u[a][i] * tmp[a][j];
            }
            adj_tilde[i][j] = s;
            adj_tilde[j][i] = s;
        }
    }

    let mut s_tilde_bar = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        let mut diag_acc = 0.0;
        for k in 0..p {
            diag_acc += jac_lambda[k][i] * adj_tilde[k][k];
        }
        s_tilde_bar[i][i] = diag_acc;
        for j in (i + 1)..p {
            let l1 =
                loewner_first_divided_diff(i, j, &lambda, &is_pos, lambda_max, &delta, &jac_lambda);
            let v = l1 * adj_tilde[i][j];
            s_tilde_bar[i][j] = v;
            s_tilde_bar[j][i] = v;
        }
    }

    // Rotate back: \bar{S} = U \tilde{\bar{S}} U^T.
    for a in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for i in 0..p {
                s += u[a][i] * s_tilde_bar[i][j];
            }
            tmp[a][j] = s;
        }
    }
    let mut out = vec![vec![0.0_f64; p]; p];
    for a in 0..p {
        for b in a..p {
            let mut s = 0.0;
            for j in 0..p {
                s += tmp[a][j] * u[b][j];
            }
            out[a][b] = s;
            out[b][a] = s;
        }
    }
    Ok(out)
}

fn shrink_covariance_matrix_impl<T: Real>(
    sample_cov: &[Vec<T>],
    n_eff: usize,
    spec: &SpectralShrinkageSpec<T>,
) -> Result<SpectralShrinkageReport<T>, SpectralShrinkageError> {
    let p = sample_cov.len();
    if p == 0 || n_eff == 0 || sample_cov.iter().any(|r| r.len() != p) {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    if sample_cov
        .iter()
        .flatten()
        .any(|x| !x.all_lanes_finite() || !x.val().is_finite())
    {
        return Err(SpectralShrinkageError::NonFiniteInput);
    }
    let h_t = match spec.bandwidth_override {
        Some(h) => {
            if !h.all_lanes_finite() || !h.val().is_finite() {
                return Err(SpectralShrinkageError::NonFiniteInput);
            }
            if h.val() <= 0.0 {
                return Err(SpectralShrinkageError::InvalidDimensions);
            }
            h
        }
        None => T::from_f64((n_eff as f64).powf(-1.0 / 3.0)),
    };

    let mut cov_f64 = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in 0..p {
            cov_f64[i][j] = sample_cov[i][j].val();
        }
    }
    validate_symmetry_f64(&cov_f64)?;

    let concentration_ratio = (p as f64) / (n_eff as f64);

    if p == 1 {
        let s00 = sample_cov[0][0];
        if s00.val() <= 0.0 {
            return Err(SpectralShrinkageError::InvalidDimensions);
        }
        return Ok(SpectralShrinkageReport {
            shrunk_covariance: vec![vec![s00]],
            shrunk_precision: vec![vec![T::one() / s00]],
            sample_eigenvalues: vec![s00],
            shrunk_eigenvalues: vec![s00],
            concentration_ratio,
            numerical_rank: 1,
            trace_preservation_error: T::zero(),
            condition_number: T::one(),
        });
    }

    let (lambda_f64, u) = decompose_symmetric_sorted(&cov_f64)?;
    let tau_null = null_threshold(&lambda_f64, p);
    let is_pos: Vec<bool> = lambda_f64.iter().map(|&l| l > tau_null).collect();
    let numerical_rank = is_pos.iter().filter(|&&b| b).count();
    if numerical_rank == 0 {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }

    let h_f64 = h_t.val();
    let any_cov_active = sample_cov
        .iter()
        .flatten()
        .any(|x| x.has_nonzero_derivative_lanes());
    let h_active = h_t.has_nonzero_derivative_lanes();

    if !any_cov_active && !h_active {
        let delta_f64 = shrink_eigenvalues_on_mask(&lambda_f64, &is_pos, n_eff, h_f64, spec.method);
        let omega_f64: Vec<f64> = delta_f64.iter().map(|&d| 1.0 / d).collect();
        let shrunk_cov_f64 = reconstruct_from_spectrum(&u, &delta_f64);
        let shrunk_prec_f64 = reconstruct_from_spectrum(&u, &omega_f64);

        let tr_s: f64 = (0..p).map(|i| cov_f64[i][i]).sum();
        let tr_shrunk: f64 = (0..p).map(|i| shrunk_cov_f64[i][i]).sum();
        let tr_err = (tr_shrunk - tr_s).abs();
        let (min_idx, max_idx) = min_max_indices(&delta_f64);

        return Ok(SpectralShrinkageReport {
            shrunk_covariance: shrunk_cov_f64
                .into_iter()
                .map(|row| row.into_iter().map(T::from_f64).collect())
                .collect(),
            shrunk_precision: shrunk_prec_f64
                .into_iter()
                .map(|row| row.into_iter().map(T::from_f64).collect())
                .collect(),
            sample_eigenvalues: lambda_f64.into_iter().map(T::from_f64).collect(),
            shrunk_eigenvalues: delta_f64.iter().copied().map(T::from_f64).collect(),
            concentration_ratio,
            numerical_rank,
            trace_preservation_error: T::from_f64(tr_err),
            condition_number: T::from_f64(delta_f64[max_idx] / delta_f64[min_idx]),
        });
    }

    // Symmetrize input T matrix and form centered eigenbasis perturbation A = U^T (S - S_0) U.
    let mut ds = vec![vec![T::zero(); p]; p];
    for a in 0..p {
        for b in a..p {
            let sym_t = (sample_cov[a][b] + sample_cov[b][a]) * 0.5;
            let sym_0 = 0.5 * (cov_f64[a][b] + cov_f64[b][a]);
            let d = sym_t - sym_0;
            ds[a][b] = d;
            ds[b][a] = d;
        }
    }

    let mut tmp = vec![vec![T::zero(); p]; p];
    for a in 0..p {
        for j in 0..p {
            let mut acc = T::zero();
            for b in 0..p {
                acc += ds[a][b] * u[b][j];
            }
            tmp[a][j] = acc;
        }
    }
    let mut a_mat = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in i..p {
            let mut acc = T::zero();
            for a in 0..p {
                acc += tmp[a][j] * u[a][i];
            }
            let centered = acc - acc.val();
            a_mat[i][j] = centered;
            a_mat[j][i] = centered;
        }
    }
    let dh = (h_t - h_f64) - (h_t - h_f64).val();

    let need_hess = T::needs_second_order();
    let (delta_f64, jac_lambda, jac_h) =
        evaluate_shrinkage_and_jacobian(&lambda_f64, &is_pos, n_eff, h_f64, spec.method);
    let hess_opt = if need_hess {
        Some(evaluate_shrinkage_hessian(
            &lambda_f64,
            &is_pos,
            n_eff,
            h_f64,
            spec.method,
        ))
    } else {
        None
    };

    // Build precision spectral map \omega_i = 1 / \hat{\delta}_i and its exact chain-rule derivatives.
    let omega_f64: Vec<f64> = delta_f64.iter().map(|&d| 1.0 / d).collect();
    let mut omega_jac_lambda = vec![vec![0.0_f64; p]; p];
    let mut omega_jac_h = vec![0.0_f64; p];
    for i in 0..p {
        let neg_inv_d2 = -omega_f64[i] * omega_f64[i];
        omega_jac_h[i] = neg_inv_d2 * jac_h[i];
        for k in 0..p {
            omega_jac_lambda[i][k] = neg_inv_d2 * jac_lambda[i][k];
        }
    }
    let omega_hess_opt = hess_opt.as_ref().map(|h_cov| {
        let mut h_prec = ShrinkageHessian {
            d2_lambda: vec![vec![vec![0.0_f64; p]; p]; p],
            d2_lambda_h: vec![vec![0.0_f64; p]; p],
            d2_h: vec![0.0_f64; p],
        };
        for i in 0..p {
            let inv_d = omega_f64[i];
            let inv_d2 = inv_d * inv_d;
            let two_inv_d3 = 2.0 * inv_d2 * inv_d;
            h_prec.d2_h[i] = two_inv_d3 * jac_h[i] * jac_h[i] - inv_d2 * h_cov.d2_h[i];
            for a in 0..p {
                h_prec.d2_lambda_h[i][a] =
                    two_inv_d3 * jac_lambda[i][a] * jac_h[i] - inv_d2 * h_cov.d2_lambda_h[i][a];
                for b in 0..p {
                    h_prec.d2_lambda[i][a][b] = two_inv_d3 * jac_lambda[i][a] * jac_lambda[i][b]
                        - inv_d2 * h_cov.d2_lambda[i][a][b];
                }
            }
        }
        h_prec
    });

    let lambda_max = spectrum_scale(&lambda_f64);
    let sigma_tilde = lift_loewner_spectral_matrix(
        &lambda_f64,
        &is_pos,
        lambda_max,
        &delta_f64,
        &jac_lambda,
        &jac_h,
        hess_opt.as_ref(),
        &a_mat,
        dh,
    );
    let omega_tilde = lift_loewner_spectral_matrix(
        &lambda_f64,
        &is_pos,
        lambda_max,
        &omega_f64,
        &omega_jac_lambda,
        &omega_jac_h,
        omega_hess_opt.as_ref(),
        &a_mat,
        dh,
    );

    let shrunk_covariance = rotate_to_asset_basis(&u, &sigma_tilde);
    let shrunk_precision = rotate_to_asset_basis(&u, &omega_tilde);

    // Perturbed Rayleigh–Schrödinger eigenvalues (damped across confluent pairs).
    let mut sample_eigenvalues = Vec::with_capacity(p);
    for i in 0..p {
        let mut lam_i = T::from_f64(lambda_f64[i]) + a_mat[i][i];
        if need_hess {
            for k in 0..p {
                if k != i
                    && !loewner_pair_confluent(
                        lambda_f64[i],
                        lambda_f64[k],
                        is_pos[i],
                        is_pos[k],
                        lambda_max,
                        LOEWNER_SECOND_ORDER_REL_TOL,
                    )
                {
                    let diff = lambda_f64[i] - lambda_f64[k];
                    lam_i += (a_mat[i][k] * a_mat[i][k]) / diff;
                }
            }
        }
        sample_eigenvalues.push(lam_i);
    }

    let mut shrunk_eigenvalues = Vec::with_capacity(p);
    for i in 0..p {
        let mut d_i = T::from_f64(delta_f64[i]) + dh * jac_h[i];
        for k in 0..p {
            d_i += (sample_eigenvalues[k] - lambda_f64[k]) * jac_lambda[i][k];
        }
        if let Some(h_cov) = &hess_opt {
            d_i += dh * dh * (0.5 * h_cov.d2_h[i]);
            for a in 0..p {
                d_i += a_mat[a][a] * dh * h_cov.d2_lambda_h[i][a];
                for b in 0..p {
                    d_i += a_mat[a][a] * a_mat[b][b] * (0.5 * h_cov.d2_lambda[i][a][b]);
                }
            }
        }
        shrunk_eigenvalues.push(d_i);
    }

    let mut tr_s = T::zero();
    let mut tr_shrunk = T::zero();
    for i in 0..p {
        tr_s += sample_cov[i][i];
        tr_shrunk += shrunk_covariance[i][i];
    }
    let trace_preservation_error = T::from_f64((tr_shrunk - tr_s).val().abs());

    let (min_idx, max_idx) = min_max_indices(&delta_f64);
    let condition_number = shrunk_eigenvalues[max_idx] / shrunk_eigenvalues[min_idx];

    Ok(SpectralShrinkageReport {
        shrunk_covariance,
        shrunk_precision,
        sample_eigenvalues,
        shrunk_eigenvalues,
        concentration_ratio,
        numerical_rank,
        trace_preservation_error,
        condition_number,
    })
}

struct ShrinkageHessian {
    d2_lambda: Vec<Vec<Vec<f64>>>,
    d2_lambda_h: Vec<Vec<f64>>,
    d2_h: Vec<f64>,
}

const LOEWNER_FIRST_ORDER_REL_TOL: f64 = 1e-8;
const LOEWNER_SECOND_ORDER_REL_TOL: f64 = 2e-5;

#[inline]
fn loewner_pair_confluent(
    la: f64,
    lb: f64,
    pos_a: bool,
    pos_b: bool,
    lambda_max: f64,
    rel_tol: f64,
) -> bool {
    if pos_a != pos_b {
        return false;
    }
    let tol = if pos_a {
        (rel_tol * la.abs().max(lb.abs())).max(64.0 * f64::EPSILON * lambda_max)
    } else {
        rel_tol * lambda_max
    };
    (la - lb).abs() <= tol
}

#[inline]
fn spectrum_scale(lambda: &[f64]) -> f64 {
    let lmax = lambda.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    if lmax > 0.0 { lmax } else { 1.0 }
}

#[allow(clippy::too_many_arguments)]
fn lift_loewner_spectral_matrix<T: Real>(
    lambda: &[f64],
    is_pos: &[bool],
    lambda_max: f64,
    g_val: &[f64],
    jac_lambda: &[Vec<f64>],
    jac_h: &[f64],
    hess_opt: Option<&ShrinkageHessian>,
    a_mat: &[Vec<T>],
    dh: T,
) -> Vec<Vec<T>> {
    let p = lambda.len();
    let mut out = vec![vec![T::zero(); p]; p];

    let mut l1 = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        l1[i][i] = jac_lambda[i][i];
        for j in (i + 1)..p {
            let v = loewner_first_divided_diff(i, j, lambda, is_pos, lambda_max, g_val, jac_lambda);
            l1[i][j] = v;
            l1[j][i] = v;
        }
    }

    for i in 0..p {
        let mut diag_i = T::from_f64(g_val[i]) + dh * jac_h[i];
        for k in 0..p {
            let c = jac_lambda[i][k];
            if c != 0.0 {
                diag_i += a_mat[k][k] * c;
            }
        }

        if let Some(hess) = hess_opt {
            if hess.d2_h[i] != 0.0 {
                diag_i += dh * dh * (0.5 * hess.d2_h[i]);
            }
            for a in 0..p {
                if hess.d2_lambda_h[i][a] != 0.0 {
                    diag_i += a_mat[a][a] * dh * hess.d2_lambda_h[i][a];
                }
                if hess.d2_lambda[i][a][a] != 0.0 {
                    diag_i += a_mat[a][a] * a_mat[a][a] * (0.5 * hess.d2_lambda[i][a][a]);
                }
                for b in (a + 1)..p {
                    let hab = 0.5 * (hess.d2_lambda[i][a][b] + hess.d2_lambda[i][b][a]);
                    if hab != 0.0 {
                        diag_i += a_mat[a][a] * a_mat[b][b] * hab;
                    }
                }
            }

            // 1) Cross pairs (k < m, k != i, m != i): ((J_{ik} - J_{im}) / (\lambda_k - \lambda_m)) A_{km}^2
            for (k, row_k) in a_mat.iter().enumerate().take(p) {
                if k == i {
                    continue;
                }
                for (m, &akm) in row_k.iter().enumerate().take(p).skip(k + 1) {
                    if m == i {
                        continue;
                    }
                    let coeff = loewner_div_diff_or_limit(
                        lambda[k],
                        lambda[m],
                        is_pos[k],
                        is_pos[m],
                        lambda_max,
                        jac_lambda[i][k] - jac_lambda[i][m],
                        0.5 * (hess.d2_lambda[i][k][k] + hess.d2_lambda[i][m][m]
                            - hess.d2_lambda[i][k][m]
                            - hess.d2_lambda[i][m][k]),
                    );
                    if coeff != 0.0 {
                        diag_i += akm * akm * coeff;
                    }
                }
            }
            // 2) Diagonal self-coupled pairs (m != i): ((J_{ii} - J_{im}) - L^{[1]}_{im}) / (\lambda_i - \lambda_m) A_{im}^2
            for (m, &aim) in a_mat[i].iter().enumerate().take(p) {
                if m == i {
                    continue;
                }
                let coeff = loewner_div_diff_or_limit(
                    lambda[i],
                    lambda[m],
                    is_pos[i],
                    is_pos[m],
                    lambda_max,
                    (jac_lambda[i][i] - jac_lambda[i][m]) - l1[i][m],
                    0.5 * (hess.d2_lambda[i][i][i]
                        - hess.d2_lambda[i][i][m]
                        - hess.d2_lambda[i][m][i]
                        + hess.d2_lambda[i][m][m]),
                );
                if coeff != 0.0 {
                    diag_i += aim * aim * coeff;
                }
            }
        }

        out[i][i] = diag_i;

        for j in (i + 1)..p {
            let mut off_ij = a_mat[i][j] * l1[i][j];

            if let Some(hess) = hess_opt {
                let dl1_dh = loewner_div_diff_or_limit(
                    lambda[i],
                    lambda[j],
                    is_pos[i],
                    is_pos[j],
                    lambda_max,
                    jac_h[i] - jac_h[j],
                    0.5 * ((hess.d2_lambda_h[i][i] - hess.d2_lambda_h[i][j])
                        + (hess.d2_lambda_h[j][j] - hess.d2_lambda_h[j][i])),
                );
                if dl1_dh != 0.0 {
                    off_ij += a_mat[i][j] * dh * dl1_dh;
                }

                for k in 0..p {
                    if k == i || k == j {
                        continue;
                    }
                    let c_diag = loewner_div_diff_or_limit(
                        lambda[i],
                        lambda[j],
                        is_pos[i],
                        is_pos[j],
                        lambda_max,
                        jac_lambda[i][k] - jac_lambda[j][k],
                        0.5 * (hess.d2_lambda[i][i][k] + hess.d2_lambda[j][j][k]
                            - hess.d2_lambda[i][j][k]
                            - hess.d2_lambda[j][i][k]),
                    );
                    if c_diag != 0.0 {
                        off_ij += a_mat[i][j] * a_mat[k][k] * c_diag;
                    }
                }

                // Off-diagonal self-coupled terms: A_{ij} A_{ii} and A_{ij} A_{jj}
                let offdiag_self = |u: usize, v: usize| {
                    loewner_div_diff_or_limit(
                        lambda[u],
                        lambda[v],
                        is_pos[u],
                        is_pos[v],
                        lambda_max,
                        (jac_lambda[u][u] - jac_lambda[v][u]) - l1[u][v],
                        0.5 * (hess.d2_lambda[u][u][u]
                            - hess.d2_lambda[u][u][v]
                            - hess.d2_lambda[v][u][u]
                            + hess.d2_lambda[v][u][v]),
                    )
                };
                let c_left = offdiag_self(i, j);
                if c_left != 0.0 {
                    off_ij += a_mat[i][j] * a_mat[i][i] * c_left;
                }
                let c_right = offdiag_self(j, i);
                if c_right != 0.0 {
                    off_ij += a_mat[i][j] * a_mat[j][j] * c_right;
                }

                // 3-index Daleckii–Krein / Sylvester divided difference
                for k in 0..p {
                    if k == i || k == j {
                        continue;
                    }
                    let l2 =
                        loewner_second_divided_diff(i, j, k, lambda, is_pos, lambda_max, &l1, hess);
                    if l2 != 0.0 {
                        off_ij += a_mat[i][k] * a_mat[k][j] * l2;
                    }
                }
            }

            out[i][j] = off_ij;
            out[j][i] = off_ij;
        }
    }

    out
}

#[inline]
fn loewner_first_divided_diff(
    i: usize,
    j: usize,
    lambda: &[f64],
    is_pos: &[bool],
    lambda_max: f64,
    g_val: &[f64],
    jac: &[Vec<f64>],
) -> f64 {
    if loewner_pair_confluent(
        lambda[i],
        lambda[j],
        is_pos[i],
        is_pos[j],
        lambda_max,
        LOEWNER_FIRST_ORDER_REL_TOL,
    ) {
        0.5 * ((jac[i][i] - jac[i][j]) + (jac[j][j] - jac[j][i]))
    } else {
        (g_val[i] - g_val[j]) / (lambda[i] - lambda[j])
    }
}

#[inline]
fn loewner_div_diff_or_limit(
    la: f64,
    lb: f64,
    pos_a: bool,
    pos_b: bool,
    lambda_max: f64,
    num: f64,
    limit: f64,
) -> f64 {
    if loewner_pair_confluent(
        la,
        lb,
        pos_a,
        pos_b,
        lambda_max,
        LOEWNER_SECOND_ORDER_REL_TOL,
    ) {
        limit
    } else {
        num / (la - lb)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn loewner_second_divided_diff(
    i: usize,
    j: usize,
    k: usize,
    lambda: &[f64],
    is_pos: &[bool],
    lambda_max: f64,
    l1: &[Vec<f64>],
    hess: &ShrinkageHessian,
) -> f64 {
    let d_ki = (lambda[k] - lambda[i]).abs();
    let d_kj = (lambda[k] - lambda[j]).abs();
    let d_ij = (lambda[i] - lambda[j]).abs();

    let ok_kj = !loewner_pair_confluent(
        lambda[k],
        lambda[j],
        is_pos[k],
        is_pos[j],
        lambda_max,
        LOEWNER_SECOND_ORDER_REL_TOL,
    );
    let ok_ki = !loewner_pair_confluent(
        lambda[k],
        lambda[i],
        is_pos[k],
        is_pos[i],
        lambda_max,
        LOEWNER_SECOND_ORDER_REL_TOL,
    );
    let ok_ij = !loewner_pair_confluent(
        lambda[i],
        lambda[j],
        is_pos[i],
        is_pos[j],
        lambda_max,
        LOEWNER_SECOND_ORDER_REL_TOL,
    );

    // Pick the non-confluent pair with the largest spectral separation to minimize cancellation.
    let mut best_kind = 0u8;
    let mut best_dist = -1.0_f64;
    if ok_kj && d_kj > best_dist {
        best_dist = d_kj;
        best_kind = 1;
    }
    if ok_ki && d_ki > best_dist {
        best_dist = d_ki;
        best_kind = 2;
    }
    if ok_ij && d_ij > best_dist {
        best_kind = 3;
    }

    match best_kind {
        1 => (l1[i][k] - l1[i][j]) / (lambda[k] - lambda[j]),
        2 => (l1[k][j] - l1[i][j]) / (lambda[k] - lambda[i]),
        3 => (l1[i][k] - l1[j][k]) / (lambda[i] - lambda[j]),
        _ => {
            // Triple-confluent S_3-equivariant limit at \lambda_i = \lambda_j = \lambda_k
            // within the same spectral branch.
            let term_i = 0.5
                * (hess.d2_lambda[i][i][i]
                    - 2.0 * hess.d2_lambda[i][i][j]
                    - hess.d2_lambda[i][j][j]
                    + 2.0 * hess.d2_lambda[i][j][k]);
            let term_j = 0.5
                * (hess.d2_lambda[j][j][j]
                    - 2.0 * hess.d2_lambda[j][j][k]
                    - hess.d2_lambda[j][k][k]
                    + 2.0 * hess.d2_lambda[j][k][i]);
            let term_k = 0.5
                * (hess.d2_lambda[k][k][k]
                    - 2.0 * hess.d2_lambda[k][k][i]
                    - hess.d2_lambda[k][i][i]
                    + 2.0 * hess.d2_lambda[k][i][j]);
            (term_i + term_j + term_k) / 3.0
        }
    }
}

/// Core nonlinear spectral shrinkage kernel over `S: Real`, parameterized by fixed null-mode mask.
fn shrink_eigenvalues_on_mask<S: Real>(
    lambda: &[S],
    is_pos: &[bool],
    n_eff: usize,
    h: S,
    method: ShrinkageMethod,
) -> Vec<S> {
    let p = lambda.len();
    let r = is_pos.iter().filter(|&&b| b).count();
    let n_f = n_eff as f64;
    let p_f = p as f64;

    let pos_indices: Vec<usize> = (0..p).filter(|&j| is_pos[j]).collect();
    let mut raw = vec![S::zero(); p];

    match method {
        ShrinkageMethod::Qis | ShrinkageMethod::Lis | ShrinkageMethod::Gis => {
            // Inverse positive eigenvalues x_j = 1 / \lambda_j for j in positive bulk.
            let x_pos: Vec<S> = pos_indices.iter().map(|&j| S::one() / lambda[j]).collect();
            let h2 = h * h;
            let shift_const = 1.0 - (r as f64) / n_f;
            // Ledoit–Péché (2011) Theorem 1.3 & Ledoit–Wolf (2022) §4.3 singular-c shift:
            // continuous across c = p / n_eff = 1 where both branches vanish.
            let lis_shift = if r >= n_eff {
                (p as f64) / n_f - 1.0
            } else {
                shift_const
            };
            let need_split_raw = matches!(method, ShrinkageMethod::Gis) && r < p;
            let mut raw_qis = if need_split_raw {
                Some(vec![S::zero(); p])
            } else {
                None
            };
            let mut raw_lis = if need_split_raw {
                Some(vec![S::zero(); p])
            } else {
                None
            };

            let mut psi_lis_pos = if matches!(method, ShrinkageMethod::Lis | ShrinkageMethod::Gis) {
                Some(vec![S::zero(); pos_indices.len()])
            } else {
                None
            };
            let mut d_qis_pos = if matches!(method, ShrinkageMethod::Gis) {
                Some(vec![S::zero(); pos_indices.len()])
            } else {
                None
            };

            for (pos_a, &i) in pos_indices.iter().enumerate() {
                let (psi_qis, psi_lis_opt) = eval_qis_lis_entry(
                    pos_a,
                    &x_pos,
                    h,
                    h2,
                    n_f,
                    shift_const,
                    lis_shift,
                    method != ShrinkageMethod::Qis,
                );
                let d_qis = S::one() / psi_qis;

                match method {
                    ShrinkageMethod::Qis => {
                        raw[i] = d_qis;
                    }
                    ShrinkageMethod::Lis | ShrinkageMethod::Gis => {
                        psi_lis_pos.as_mut().expect("allocated for LIS/GIS")[pos_a] =
                            psi_lis_opt.expect("computed for LIS/GIS");
                        if let Some(dq) = d_qis_pos.as_mut() {
                            dq[pos_a] = d_qis;
                        }
                    }
                    ShrinkageMethod::AnsEpanechnikov => unreachable!(),
                }
            }

            if let Some(mut psi_lis_vec) = psi_lis_pos {
                let pos_lambda_f64: Vec<f64> =
                    pos_indices.iter().map(|&j| lambda[j].val()).collect();
                let lambda_max_f64 = spectrum_scale(&pos_lambda_f64);
                let h_f64 = h.val();
                let force_pool_lis = confluent_pava_pool_mask(
                    &pos_lambda_f64,
                    lambda_max_f64,
                    &psi_lis_vec,
                    n_f,
                    h_f64,
                    shift_const,
                    lis_shift,
                    None,
                );
                // Ledoit & Wolf (2022) isotonic pooling (PAVA) ensures non-increasing \psi_LIS
                // (monotone non-decreasing shrunk eigenvalues) while preserving \sum \psi_LIS
                // and exact <S: Real> sensitivities across pooled blocks.
                let lis_blocks = pava_nonincreasing(&mut psi_lis_vec, &force_pool_lis);
                if method == ShrinkageMethod::Lis {
                    for (pos_a, &i) in pos_indices.iter().enumerate() {
                        raw[i] = S::one() / psi_lis_vec[pos_a];
                    }
                } else {
                    let dq = d_qis_pos.as_ref().expect("allocated for GIS");
                    let mut psi_gis_vec: Vec<S> = pos_indices
                        .iter()
                        .enumerate()
                        .map(|(pos_a, _)| (psi_lis_vec[pos_a] / dq[pos_a]).sqrt())
                        .collect();
                    let force_pool_gis = confluent_pava_pool_mask(
                        &pos_lambda_f64,
                        lambda_max_f64,
                        &psi_gis_vec,
                        n_f,
                        h_f64,
                        shift_const,
                        lis_shift,
                        Some(&lis_blocks),
                    );
                    pava_nonincreasing(&mut psi_gis_vec, &force_pool_gis);
                    for (pos_a, &i) in pos_indices.iter().enumerate() {
                        if let (Some(rq), Some(rl)) = (raw_qis.as_mut(), raw_lis.as_mut()) {
                            rq[i] = dq[pos_a];
                            rl[i] = S::one() / psi_lis_vec[pos_a];
                        }
                        raw[i] = S::one() / psi_gis_vec[pos_a];
                    }
                }
            }

            if r < p {
                let d0 = match method {
                    ShrinkageMethod::Qis => {
                        compute_null_raw_eigenvalue(lambda, &pos_indices, &raw, p, n_eff, h)
                    }
                    ShrinkageMethod::Lis => {
                        compute_null_raw_eigenvalue_lis(lambda, &pos_indices, &raw, p, n_eff, h)
                    }
                    ShrinkageMethod::Gis => {
                        let rq = raw_qis
                            .as_ref()
                            .expect("raw_qis populated for GIS when r < p");
                        let rl = raw_lis
                            .as_ref()
                            .expect("raw_lis populated for GIS when r < p");
                        let d0_qis =
                            compute_null_raw_eigenvalue(lambda, &pos_indices, rq, p, n_eff, h);
                        let d0_lis =
                            compute_null_raw_eigenvalue_lis(lambda, &pos_indices, rl, p, n_eff, h);
                        let d0_geom = (d0_lis * d0_qis).sqrt();
                        if p > n_eff && r == n_eff {
                            let active_gis: Vec<S> = pos_indices.iter().map(|&j| raw[j]).collect();
                            smooth_reciprocal_min(&active_gis, Some(d0_geom))
                        } else {
                            d0_geom
                        }
                    }
                    ShrinkageMethod::AnsEpanechnikov => unreachable!(),
                };
                for j in 0..p {
                    if !is_pos[j] {
                        raw[j] = d0;
                    }
                }
            }
        }
        ShrinkageMethod::AnsEpanechnikov => {
            let shift_const = 1.0 - (r as f64) / n_f;
            let pi = std::f64::consts::PI;

            for &i in &pos_indices {
                let lam_i = lambda[i];
                let mut sum_hilb = S::zero();
                let mut sum_dens = S::zero();
                for &j in &pos_indices {
                    let hj = h * lambda[j];
                    let x_ij = (lam_i - lambda[j]) / hj;
                    sum_hilb += epanechnikov_hilbert(x_ij) / hj;
                    sum_dens += epanechnikov_kernel(x_ij) / hj;
                }
                let re_m = sum_hilb / n_f - S::from_f64(shift_const) / lam_i;
                let im_m = (sum_dens / n_f) * pi;
                raw[i] = S::one() / (lam_i * (re_m * re_m + im_m * im_m));
            }

            if r < p {
                let d0 = compute_null_raw_eigenvalue(lambda, &pos_indices, &raw, p, n_eff, h);
                for j in 0..p {
                    if !is_pos[j] {
                        raw[j] = d0;
                    }
                }
            }
        }
    }

    // Exact trace preservation: \sum_{i=1}^p \hat{\delta}_i = \sum_{i=1}^p \lambda_i.
    // Including all p sample eigenvalues in tr_sample preserves exact trace sensitivity
    // even under arbitrary perturbations within the null-space block.
    let tr_sample = lambda.iter().copied().fold(S::zero(), |a, b| a + b);
    let tr_raw = raw.iter().copied().fold(S::zero(), |a, b| a + b);
    let scale = if tr_raw.val() > 0.0 {
        tr_sample / tr_raw
    } else {
        S::from_f64(1.0 / p_f)
    };
    raw.into_iter().map(|d| d * scale).collect()
}

/// Smooth, scale-equivariant, permutation-symmetric log-space soft-minimum (`tau = 0.015`,
/// equivalent to `L_{-1/tau}`) of positive `active_raw` values, optionally capped against an
/// additional candidate `d0_cap`. Strictly positive and strictly bounded above by
/// `min_i active_raw[i]` (and `d0_cap`) with negligible bias away from ties.
#[inline]
fn smooth_reciprocal_min<S: Real>(active_raw: &[S], extra_cap: Option<S>) -> S {
    const TAU: f64 = 0.015;
    let mut ref_scale = active_raw
        .iter()
        .map(|x| x.val())
        .fold(f64::INFINITY, f64::min);
    if let Some(cap) = extra_cap {
        ref_scale = ref_scale.min(cap.val());
    }
    let m = ref_scale.max(f64::MIN_POSITIVE);
    let term = |x: S| {
        let arg = -(x / m).ln() / TAU;
        if arg.val() < -500.0 {
            S::zero()
        } else {
            arg.exp()
        }
    };
    let mut z = match extra_cap {
        Some(cap) => term(cap),
        None => S::zero(),
    };
    for &y in active_raw {
        z += term(y);
    }
    S::from_f64(m) * (-z.ln() * TAU).exp()
}

/// Computes the shrunk raw eigenvalue assigned to null modes (`r < p`).
///
/// - When `p > n_eff` and `r == n_eff` (full sample rank, pure sample-size singularity),
///   applies the exact Ledoit–Wolf (2022) companion Stieltjes null-bulk limit.
/// - When `p > n_eff` and `r < n_eff` (sample-size singularity with structural collinearity),
///   normalizes the companion Stieltjes limit by the active rank `r` and smoothly caps it
///   below `min_{i in P} raw[i]` so null modes cannot invert the spectrum.
/// - When `p <= n_eff` and `r < p` (structural collinearity only), assigns a smooth
///   regularizing floor `1e-6 * smooth_min_{i in P} raw[i]` so correlation signs are preserved.
#[inline]
fn compute_null_raw_eigenvalue<S: Real>(
    lambda: &[S],
    pos_indices: &[usize],
    raw: &[S],
    p: usize,
    n_eff: usize,
    h: S,
) -> S {
    let r = pos_indices.len();
    if p > n_eff {
        let r_f = r as f64;
        let sum_inv_lam = pos_indices
            .iter()
            .fold(S::zero(), |acc, &j| acc + S::one() / lambda[j]);
        let h2 = h * h;
        let m_zero = sum_inv_lam / ((S::one() + h2) * r_f);
        let c_null = ((p - r) as f64) / r_f;
        let d0_mp = S::one() / (m_zero * c_null);
        if r < n_eff {
            let active_raw: Vec<S> = pos_indices.iter().map(|&j| raw[j]).collect();
            let active_cap = smooth_reciprocal_min(&active_raw, None) * 0.9;
            smooth_reciprocal_min(&[active_cap], Some(d0_mp))
        } else {
            d0_mp
        }
    } else {
        let active_raw: Vec<S> = pos_indices.iter().map(|&j| raw[j]).collect();
        smooth_reciprocal_min(&active_raw, None) * 1e-6
    }
}

/// Computes the Stein-loss (`LIS`) null-space shrunk raw eigenvalue for `r < p`.
///
/// By Jensen's inequality on the tilted spectral measure `d\tilde{H}(\tau) \propto dH(\tau) / (1 + \tau \underline{m}(0))`,
/// the Stein-loss nullspace oracle satisfies `\delta_{0,LIS}^* <= min(\delta_{0,QIS}^*, min_{i in P} \delta_{LIS,i})`,
/// with equality for isotropic `\Sigma = \sigma^2 I_p`. Smooth log-space soft-min preserves
/// `C^\infty` differentiability, scale equivariance, and permutation symmetry across active modes.
#[inline]
fn compute_null_raw_eigenvalue_lis<S: Real>(
    lambda: &[S],
    pos_indices: &[usize],
    raw_lis: &[S],
    p: usize,
    n_eff: usize,
    h: S,
) -> S {
    let r = pos_indices.len();
    let active_raw: Vec<S> = pos_indices.iter().map(|&j| raw_lis[j]).collect();
    if p > n_eff {
        let r_f = r as f64;
        let sum_inv_lam = pos_indices
            .iter()
            .fold(S::zero(), |acc, &j| acc + S::one() / lambda[j]);
        let h2 = h * h;
        let m_zero = sum_inv_lam / ((S::one() + h2) * r_f);
        let c_null = ((p - r) as f64) / r_f;
        let d0_mp = S::one() / (m_zero * c_null);
        if r < n_eff {
            let active_cap = smooth_reciprocal_min(&active_raw, None) * 0.9;
            smooth_reciprocal_min(&[active_cap], Some(d0_mp))
        } else {
            smooth_reciprocal_min(&active_raw, Some(d0_mp))
        }
    } else {
        smooth_reciprocal_min(&active_raw, None) * 1e-6
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_qis_lis_entry<S: Real>(
    pos_a: usize,
    x_pos: &[S],
    h: S,
    h2: S,
    n_f: f64,
    shift_const: f64,
    lis_shift: f64,
    compute_lis: bool,
) -> (S, Option<S>) {
    let xi = x_pos[pos_a];
    let xi2 = xi * xi;
    let h_xi = h * xi;
    let denom_reg = h2 * xi2;

    let mut sum_re = S::zero();
    let mut sum_im = S::zero();
    for (pos_b, &xj) in x_pos.iter().enumerate() {
        if pos_b != pos_a {
            let diff = xj - xi;
            let den = diff * diff + denom_reg;
            sum_re += xj * diff / den;
            sum_im += xj * h_xi / den;
        } else {
            // At j == i: diff == 0, x_i * (h x_i) / (h^2 x_i^2) = 1 / h.
            sum_im += S::one() / h;
        }
    }

    // Note: (1 / n_eff) * sum = c * (1 / p) * sum.
    let re_term = sum_re / n_f + shift_const;
    let im_term = sum_im / n_f;
    let psi_qis = xi * (re_term * re_term + im_term * im_term);
    let psi_lis = if compute_lis {
        // LIS: \psi_1 = x_i * (|1 - c| + 2 * sum_re / n_eff), smoothly bounded
        // below by the Cauchy–Schwarz lower bound \psi_QIS <= \psi_LIS.
        let psi_lis_unclamped = xi * (sum_re * (2.0 / n_f) + lis_shift);
        Some(smooth_positive_floor(psi_lis_unclamped, psi_qis, 0.05))
    } else {
        None
    };
    (psi_qis, psi_lis)
}

/// Identify adjacent confluent positive eigenvalue pairs whose unpooled local antisymmetric
/// derivative `d(\psi_r - \psi_l)/d(\lambda_r - \lambda_l)` is strictly positive, so PAVA
/// pools them consistently with every sorted perturbation `\lambda_l < \lambda_r`.
#[allow(clippy::too_many_arguments)]
fn confluent_pava_pool_mask<S: Real>(
    pos_lambda: &[f64],
    lambda_max: f64,
    psi_vals: &[S],
    n_f: f64,
    h_f64: f64,
    shift_const: f64,
    lis_shift: f64,
    lis_blocks_for_gis: Option<&[usize]>,
) -> Vec<bool> {
    let m = pos_lambda.len();
    let mut force_pool = vec![false; m];
    if m < 2 {
        return force_pool;
    }
    let has_confluent = (1..m).any(|k| {
        loewner_pair_confluent(
            pos_lambda[k - 1],
            pos_lambda[k],
            true,
            true,
            lambda_max,
            LOEWNER_FIRST_ORDER_REL_TOL,
        )
    });
    if !has_confluent {
        return force_pool;
    }

    let h_d = Dual::<1>::from_f64(h_f64);
    let h2_d = h_d * h_d;
    let mut x_norm: Vec<Dual<1>> = pos_lambda
        .iter()
        .map(|&l| Dual::from_f64(lambda_max / l))
        .collect();

    for k in 1..m {
        let la = pos_lambda[k - 1];
        let lb = pos_lambda[k];
        if !loewner_pair_confluent(la, lb, true, true, lambda_max, LOEWNER_FIRST_ORDER_REL_TOL) {
            continue;
        }
        let va = psi_vals[k - 1].val();
        let vb = psi_vals[k].val();
        let v_scale = va.abs().max(vb.abs()).max(f64::MIN_POSITIVE);
        if va > vb + 64.0 * f64::EPSILON * v_scale {
            continue;
        }
        let l_mid = 0.5 * (la + lb) / lambda_max;
        let saved_a = x_norm[k - 1];
        let saved_b = x_norm[k];
        x_norm[k - 1] = Dual::one()
            / Dual {
                val: l_mid,
                d: [-0.5],
            };
        x_norm[k] = Dual::one()
            / Dual {
                val: l_mid,
                d: [0.5],
            };

        let (qis_a, lis_a) =
            eval_qis_lis_entry(k - 1, &x_norm, h_d, h2_d, n_f, shift_const, lis_shift, true);
        let (qis_b, lis_b) =
            eval_qis_lis_entry(k, &x_norm, h_d, h2_d, n_f, shift_const, lis_shift, true);
        let lis_a = lis_a.expect("computed");
        let lis_b = lis_b.expect("computed");

        x_norm[k - 1] = saved_a;
        x_norm[k] = saved_b;

        let (d_anti, ref_val) = match lis_blocks_for_gis {
            None => (lis_b.d[0] - lis_a.d[0], lis_a.val.abs() + lis_b.val.abs()),
            Some(blocks) if blocks[k - 1] == blocks[k] => {
                // Pooled LIS block is symmetric across (k - 1, k), so GIS monotonicity sign
                // on the cluster is determined solely by QIS.
                (qis_b.d[0] - qis_a.d[0], qis_a.val.abs() + qis_b.val.abs())
            }
            Some(_) => {
                let gis_a = (lis_a * qis_a).sqrt();
                let gis_b = (lis_b * qis_b).sqrt();
                (gis_b.d[0] - gis_a.d[0], gis_a.val.abs() + gis_b.val.abs())
            }
        };
        if d_anti > 1e-14 * ref_val / l_mid {
            force_pool[k] = true;
        }
    }
    force_pool
}

/// Pool-Adjacent-Violators Algorithm (PAVA) projecting `vals` onto the non-increasing cone
/// `v_0 >= v_1 >= ... >= v_{m-1}` (Ledoit & Wolf, *JFE* 2022 §3–§4) while preserving exact
/// `<S: Real>` sensitivities through each pooled block average.
fn pava_nonincreasing<S: Real>(vals: &mut [S], force_pool_with_prev: &[bool]) -> Vec<usize> {
    let mut blocks: Vec<(usize, usize, S, f64)> = Vec::with_capacity(vals.len());
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 && force_pool_with_prev[idx] {
            let b_l = blocks
                .last_mut()
                .expect("idx > 0 implies non-empty PAVA block stack");
            b_l.1 += 1;
            b_l.2 += v;
            b_l.3 = b_l.2.val() / (b_l.1 as f64);
        } else {
            blocks.push((idx, 1, v, v.val()));
        }
        while blocks.len() >= 2 {
            let n = blocks.len();
            if blocks[n - 2].3 < blocks[n - 1].3 {
                let (_, len_r, sum_r, _) = blocks.pop().expect("len >= 2");
                let b_l = &mut blocks[n - 2];
                b_l.1 += len_r;
                b_l.2 += sum_r;
                b_l.3 = b_l.2.val() / (b_l.1 as f64);
            } else {
                break;
            }
        }
    }
    let mut block_ids = vec![0usize; vals.len()];
    for (bid, (start, len, sum, _)) in blocks.into_iter().enumerate() {
        let mean = sum / (len as f64);
        for k in start..start + len {
            vals[k] = mean;
            block_ids[k] = bid;
        }
    }
    block_ids
}

#[inline]
fn smooth_positive_floor<S: Real>(x: S, floor: S, rel_eps: f64) -> S {
    let diff = x - floor;
    let eps = floor * rel_eps;
    let rad = (diff * diff + eps * eps).sqrt();
    let excess = if diff.val() >= 0.0 {
        (diff + rad) * 0.5
    } else {
        (eps * eps * 0.5) / (rad - diff)
    };
    floor + excess
}

/// Smooth C^\infty Epanechnikov density `\kappa(x) = (3 / (4 \sqrt{5})) [1 - x^2 / 5]_+`
/// with a tiny smooth boundary guard near `|x| = \sqrt{5}`.
#[inline]
fn epanechnikov_kernel<S: Real>(x: S) -> S {
    let coeff = 3.0 / (4.0 * 5.0_f64.sqrt());
    let y = S::one() - (x * x) * 0.2;
    let eps2 = 1e-7;
    let pos_y = if y.val() >= 0.0 {
        (y + (y * y + eps2).sqrt()) * 0.5
    } else if y.val() < -1e6 {
        S::from_f64(0.25 * eps2) / (-y)
    } else {
        S::from_f64(0.5 * eps2) / ((y * y + eps2).sqrt() - y)
    };
    pos_y * coeff
}

/// Smooth C^\infty Epanechnikov Stieltjes / Hilbert transform
/// `\Phi(x) = p.v. \int_{-\sqrt{5}}^{\sqrt{5}} \kappa(u) / (u - x) du`
/// `= -3x/10 + (3 / (4 \sqrt{5})) (x^2 / 5 - 1) \ln|(x + \sqrt{5}) / (x - \sqrt{5})|`,
/// with Taylor guard near `x = 0`, smooth log regularization near `|x| = \sqrt{5}`,
/// and exact 8-term Laurent expansion for `|x| > 40` to eliminate large-`|x|` cancellation.
#[inline]
fn epanechnikov_hilbert<S: Real>(x: S) -> S {
    let sqrt5 = 5.0_f64.sqrt();
    let ax = x.val().abs();

    if ax < 1e-3 {
        // Exact odd Taylor expansion around x = 0:
        // \Phi(x) = (3 / \sqrt{5}) [ -u + \sum_{m=1}^6 u^{2m+1} / (4m^2 - 1) ], u = x / \sqrt{5}.
        let u = x / sqrt5;
        let u2 = u * u;
        let mut poly = S::from_f64(1.0 / 143.0);
        for &(num, den) in &[
            (1.0, 99.0),
            (1.0, 63.0),
            (1.0, 35.0),
            (1.0, 15.0),
            (1.0, 3.0),
        ] {
            poly = poly * u2 + (num / den);
        }
        let series = -u + u * u2 * poly;
        return series * (3.0 / sqrt5);
    }

    if ax > 40.0 {
        // Exact odd Laurent expansion as |x| -> \infty:
        // \Phi(x) = -(3 / \sqrt{5}) \sum_{m=1}^8 v^{2m-1} / (4m^2 - 1), v = \sqrt{5} / x.
        let v = S::from_f64(sqrt5) / x;
        let v2 = v * v;
        let mut poly = S::from_f64(1.0 / 255.0);
        for &den in &[195.0, 143.0, 99.0, 63.0, 35.0, 15.0, 3.0] {
            poly = poly * v2 + (1.0 / den);
        }
        return -(v * poly) * (3.0 / sqrt5);
    }

    let xp = x + sqrt5;
    let xm = x - sqrt5;
    let eps2 = 1e-7;
    let log_ratio = ((xp * xp + eps2) / (xm * xm + eps2)).ln() * 0.5;
    let coeff = 3.0 / (4.0 * sqrt5);
    x * (-0.3) + ((x * x) * 0.2 - 1.0) * log_ratio * coeff
}

/// Evaluate primal shrunk eigenvalues `\hat{\delta}`, `p x p` Jacobian `d\hat{\delta}_i / d\lambda_k`,
/// and bandwidth derivative `d\hat{\delta}_i / dh` via chunked stack SIMD `Dual<8>` forward sweeps.
fn evaluate_shrinkage_and_jacobian(
    lambda: &[f64],
    is_pos: &[bool],
    n_eff: usize,
    h: f64,
    method: ShrinkageMethod,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    const CHUNK: usize = 8;
    let p = lambda.len();
    let total_vars = p + 1; // p eigenvalues + bandwidth h
    let mut delta = vec![0.0_f64; p];
    let mut jac_lambda = vec![vec![0.0_f64; p]; p];
    let mut jac_h = vec![0.0_f64; p];

    let mut base = 0;
    while base < total_vars {
        let width = (total_vars - base).min(CHUNK);
        let mut lam_dual: Vec<Dual<CHUNK>> = lambda.iter().map(|&v| Dual::from_f64(v)).collect();
        let mut h_dual = Dual::<CHUNK>::from_f64(h);

        for lane in 0..width {
            let var_idx = base + lane;
            if var_idx < p {
                lam_dual[var_idx].d[lane] = 1.0;
            } else {
                h_dual.d[lane] = 1.0;
            }
        }

        let out = shrink_eigenvalues_on_mask(&lam_dual, is_pos, n_eff, h_dual, method);
        if base == 0 {
            for i in 0..p {
                delta[i] = out[i].val;
            }
        }
        for lane in 0..width {
            let var_idx = base + lane;
            if var_idx < p {
                for i in 0..p {
                    jac_lambda[i][var_idx] = out[i].d[lane];
                }
            } else {
                for i in 0..p {
                    jac_h[i] = out[i].d[lane];
                }
            }
        }
        base += CHUNK;
    }

    (delta, jac_lambda, jac_h)
}

/// Evaluate exact second-order tensor `d^2 \hat{\delta}_i / d\lambda_a d\lambda_b` and bandwidth
/// cross-partials via block-pair `Dual2<8>` sweeps (invoked only when `T::needs_second_order()`).
fn evaluate_shrinkage_hessian(
    lambda: &[f64],
    is_pos: &[bool],
    n_eff: usize,
    h: f64,
    method: ShrinkageMethod,
) -> ShrinkageHessian {
    const HALF: usize = 4;
    const LANES: usize = 8;
    let p = lambda.len();
    let total_vars = p + 1;
    let num_blocks = total_vars.div_ceil(HALF);

    let mut d2_lambda = vec![vec![vec![0.0_f64; p]; p]; p];
    let mut d2_lambda_h = vec![vec![0.0_f64; p]; p];
    let mut d2_h = vec![0.0_f64; p];

    let store_entry = |d2_lambda: &mut [Vec<Vec<f64>>],
                       d2_lambda_h: &mut [Vec<f64>],
                       d2_h: &mut [f64],
                       i: usize,
                       va: usize,
                       vb: usize,
                       val: f64| {
        if va < p && vb < p {
            d2_lambda[i][va][vb] = val;
            d2_lambda[i][vb][va] = val;
        } else if va < p && vb == p {
            d2_lambda_h[i][va] = val;
        } else if vb < p && va == p {
            d2_lambda_h[i][vb] = val;
        } else if va == p && vb == p {
            d2_h[i] = val;
        }
    };

    for blk_a in 0..num_blocks {
        let start_a = blk_a * HALF;
        let len_a = (total_vars - start_a).min(HALF);

        // Diagonal block (blk_a == blk_b)
        {
            let mut lam_d2: Vec<Dual2<LANES>> =
                lambda.iter().map(|&v| Dual2::from_f64(v)).collect();
            let mut h_d2 = Dual2::<LANES>::from_f64(h);
            for la in 0..len_a {
                let v = start_a + la;
                if v < p {
                    lam_d2[v].d1[la] = 1.0;
                } else {
                    h_d2.d1[la] = 1.0;
                }
            }
            let out = shrink_eigenvalues_on_mask(&lam_d2, is_pos, n_eff, h_d2, method);
            for (i, out_i) in out.iter().enumerate().take(p) {
                for (la, row_d2) in out_i.d2.iter().enumerate().take(len_a) {
                    for (lb, &d2_val) in row_d2.iter().enumerate().take(len_a).skip(la) {
                        store_entry(
                            &mut d2_lambda,
                            &mut d2_lambda_h,
                            &mut d2_h,
                            i,
                            start_a + la,
                            start_a + lb,
                            d2_val,
                        );
                    }
                }
            }
        }

        // Off-diagonal block pairs (blk_b > blk_a)
        for blk_b in (blk_a + 1)..num_blocks {
            let start_b = blk_b * HALF;
            let len_b = (total_vars - start_b).min(HALF);
            let mut lam_d2: Vec<Dual2<LANES>> =
                lambda.iter().map(|&v| Dual2::from_f64(v)).collect();
            let mut h_d2 = Dual2::<LANES>::from_f64(h);
            for la in 0..len_a {
                let v = start_a + la;
                if v < p {
                    lam_d2[v].d1[la] = 1.0;
                } else {
                    h_d2.d1[la] = 1.0;
                }
            }
            for lb in 0..len_b {
                let v = start_b + lb;
                if v < p {
                    lam_d2[v].d1[HALF + lb] = 1.0;
                } else {
                    h_d2.d1[HALF + lb] = 1.0;
                }
            }
            let out = shrink_eigenvalues_on_mask(&lam_d2, is_pos, n_eff, h_d2, method);
            for (i, out_i) in out.iter().enumerate().take(p) {
                for (la, row_d2) in out_i.d2.iter().enumerate().take(len_a) {
                    for lb in 0..len_b {
                        store_entry(
                            &mut d2_lambda,
                            &mut d2_lambda_h,
                            &mut d2_h,
                            i,
                            start_a + la,
                            start_b + lb,
                            row_d2[HALF + lb],
                        );
                    }
                }
            }
        }
    }

    ShrinkageHessian {
        d2_lambda,
        d2_lambda_h,
        d2_h,
    }
}

fn validate_symmetry_f64(cov: &[Vec<f64>]) -> Result<(), SpectralShrinkageError> {
    let p = cov.len();
    let max_entry = cov
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_entry == 0.0 {
        return Ok(());
    }
    let tol = 1e-9 * max_entry;
    for i in 0..p {
        for j in (i + 1)..p {
            if (cov[i][j] - cov[j][i]).abs() > tol {
                return Err(SpectralShrinkageError::NonSymmetricCovariance);
            }
        }
    }
    Ok(())
}

fn null_threshold(lambda: &[f64], p: usize) -> f64 {
    let lmax = lambda.iter().copied().fold(0.0_f64, f64::max);
    let factor = ((p as f64) * f64::EPSILON).max(f64::EPSILON.sqrt());
    lmax * factor
}

/// Deterministic primal `f64` symmetric eigendecomposition with ascending eigenvalue order
/// and canonical sign convention on each eigenvector column.
fn decompose_symmetric_sorted(
    cov: &[Vec<f64>],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), SpectralShrinkageError> {
    let p = cov.len();
    let mut flat = Vec::with_capacity(p * p);
    let mut frob_sq = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            let sym = 0.5 * (cov[i][j] + cov[j][i]);
            frob_sq += sym * sym;
            flat.push(sym);
        }
    }
    let mat = DMatrix::from_row_slice(p, p, &flat);
    let eig = SymmetricEigen::new(mat);

    if eig.eigenvalues.iter().any(|x| !x.is_finite())
        || eig.eigenvectors.iter().any(|x| !x.is_finite())
    {
        return Err(SpectralShrinkageError::EigendecompositionFailed);
    }

    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a, &b| {
        eig.eigenvalues[a]
            .total_cmp(&eig.eigenvalues[b])
            .then_with(|| a.cmp(&b))
    });

    let max_abs = eig
        .eigenvalues
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    let min_ev = eig.eigenvalues[order[0]];
    if min_ev < -1e-7 * max_abs.max(f64::MIN_POSITIVE) {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }

    let mut lambda = Vec::with_capacity(p);
    let mut u = vec![vec![0.0_f64; p]; p];
    for (col_out, &col_in) in order.iter().enumerate() {
        lambda.push(eig.eigenvalues[col_in]);
        for r in 0..p {
            u[r][col_out] = eig.eigenvectors[(r, col_in)];
        }
    }

    // Apply two quadratic-convergence Rutishauser Jacobi polish sweeps on M = U^T sym(cov) U
    // to eliminate ~1e-13 QR-shift termination jitter down to full 53-bit machine precision.
    let mut tmp = vec![vec![0.0_f64; p]; p];
    for r in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for c_idx in 0..p {
                s += 0.5 * (cov[r][c_idx] + cov[c_idx][r]) * u[c_idx][j];
            }
            tmp[r][j] = s;
        }
    }
    let mut m_mat = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in i..p {
            let mut s = 0.0;
            for r in 0..p {
                s += u[r][i] * tmp[r][j];
            }
            m_mat[i][j] = s;
            m_mat[j][i] = s;
        }
    }
    for _sweep in 0..2 {
        for i in 0..p {
            for j in (i + 1)..p {
                let mij = m_mat[i][j];
                let scale_ij = (m_mat[i][i].abs() + m_mat[j][j].abs()).max(f64::MIN_POSITIVE);
                if mij.abs() <= 0.25 * f64::EPSILON * scale_ij {
                    continue;
                }
                let tau = (m_mat[j][j] - m_mat[i][i]) / (2.0 * mij);
                let t = if tau == 0.0 {
                    1.0
                } else if tau > 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                m_mat[i][i] -= t * mij;
                m_mat[j][j] += t * mij;
                m_mat[i][j] = 0.0;
                m_mat[j][i] = 0.0;
                for k in 0..p {
                    if k != i && k != j {
                        let mik = m_mat[i][k];
                        let mjk = m_mat[j][k];
                        let new_ik = c * mik - s * mjk;
                        let new_jk = s * mik + c * mjk;
                        m_mat[i][k] = new_ik;
                        m_mat[k][i] = new_ik;
                        m_mat[j][k] = new_jk;
                        m_mat[k][j] = new_jk;
                    }
                }
                for row_u in u.iter_mut().take(p) {
                    let uri = row_u[i];
                    let urj = row_u[j];
                    row_u[i] = c * uri - s * urj;
                    row_u[j] = s * uri + c * urj;
                }
            }
        }
    }

    let mut polished_order: Vec<usize> = (0..p).collect();
    polished_order.sort_by(|&a, &b| m_mat[a][a].total_cmp(&m_mat[b][b]).then_with(|| a.cmp(&b)));
    let u_prev = u;
    u = vec![vec![0.0_f64; p]; p];
    lambda.clear();
    for (col_out, &col_in) in polished_order.iter().enumerate() {
        lambda.push(m_mat[col_in][col_in].max(0.0));
        let mut pivot_row = 0;
        let mut pivot_abs = -1.0_f64;
        for (r, row_u) in u_prev.iter().enumerate() {
            let a = row_u[col_in].abs();
            if a > pivot_abs {
                pivot_abs = a;
                pivot_row = r;
            }
        }
        let sign = if u_prev[pivot_row][col_in] >= 0.0 {
            1.0
        } else {
            -1.0
        };
        for r in 0..p {
            u[r][col_out] = sign * u_prev[r][col_in];
        }
    }

    // Verify reconstruction residual ||U \Lambda U^T - S||_F.
    let recon = reconstruct_from_spectrum(&u, &lambda);
    let mut err_sq = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            let d = recon[i][j] - 0.5 * (cov[i][j] + cov[j][i]);
            err_sq += d * d;
        }
    }
    if !err_sq.is_finite() || err_sq.sqrt() > 1e-7 * frob_sq.sqrt().max(f64::MIN_POSITIVE) {
        return Err(SpectralShrinkageError::EigendecompositionFailed);
    }

    Ok((lambda, u))
}

fn reconstruct_from_spectrum(u: &[Vec<f64>], diag: &[f64]) -> Vec<Vec<f64>> {
    let p = diag.len();
    let mut out = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in i..p {
            let mut s = 0.0;
            for k in 0..p {
                s += u[i][k] * diag[k] * u[j][k];
            }
            out[i][j] = s;
            out[j][i] = s;
        }
    }
    out
}

fn rotate_to_asset_basis<T: Real>(u: &[Vec<f64>], tilde: &[Vec<T>]) -> Vec<Vec<T>> {
    let p = u.len();
    let mut tmp = vec![vec![T::zero(); p]; p];
    for a in 0..p {
        for j in 0..p {
            let mut s = T::zero();
            for i in 0..p {
                s += tilde[i][j] * u[a][i];
            }
            tmp[a][j] = s;
        }
    }
    let mut out = vec![vec![T::zero(); p]; p];
    for a in 0..p {
        for b in a..p {
            let mut s = T::zero();
            for j in 0..p {
                s += tmp[a][j] * u[b][j];
            }
            out[a][b] = s;
            out[b][a] = s;
        }
    }
    out
}

fn min_max_indices(vals: &[f64]) -> (usize, usize) {
    let mut min_idx = 0;
    let mut max_idx = 0;
    for (idx, &v) in vals.iter().enumerate().skip(1) {
        if v < vals[min_idx] {
            min_idx = idx;
        }
        if v > vals[max_idx] {
            max_idx = idx;
        }
    }
    (min_idx, max_idx)
}
