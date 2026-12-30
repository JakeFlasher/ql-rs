//! Analytical nonlinear spectral covariance shrinkage (`QIS`, `LIS`, `GIS`, `ANS` Epanechnikov)
//! with first- and second-order Loewner / Daleckii–Krein spectral matrix sensitivities.
//! Derivatives hold rank and pooling fixed. Close roots use local divided-difference
//! limits. Ordered individual roots need not be differentiable at an exact tie.
//!
//! References:
//! - Ledoit, O. & Wolf, M. (2020). "Analytical Nonlinear Shrinkage of Large-Dimensional
//!   Covariance Matrices." *Annals of Statistics*, 48(5), 3043–3065 (doi:10.1214/19-AOS1921).
//! - Ledoit, O. & Wolf, M. (2022). "Quadratic Shrinkage for Large Covariance Matrices."
//!   *Bernoulli*, 28(3), 1519–1547 (doi:10.3150/20-BEJ1315).

use std::borrow::Cow;

use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Dual, Dual2, Jet1, Real, ScaledJetCoeff, TapeScope};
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
    /// Quadratic Inverse Shrinkage (Ledoit & Wolf, *Bernoulli* 2022); supports both `p <= n` and `p > n`.
    #[default]
    Qis,
    /// Linear Inverse Shrinkage / smoothed Stein shrinker (Ledoit & Wolf, 2022)
    /// includes local pooling, regularization and an extension to singular `p > n`.
    Lis,
    /// Geometric Inverse Shrinkage (Ledoit & Wolf, 2022, Remark 4.3)
    /// includes local pooling, regularization and an extension to singular `p > n`.
    Gis,
    /// Analytical Nonlinear Shrinkage with compact-support Epanechnikov kernel
    /// (Ledoit & Wolf, *Ann. Statist.* 2020). This API also matches
    /// the sample trace. For bandwidths reaching zero (including the
    /// default when `n_eff < 12`), the null-mode integral uses its
    /// principal value. At a support edge the sensitivity is undefined.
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
    /// Ascending sample eigenvalues. At unresolved multiplicities, individual
    /// derivatives refer to the chosen basis, with no within-block rotations.
    /// The matrix estimates use smooth divided differences independently.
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
/// spectral shrinkage, lifting sensitivities across `T: Real`.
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

    // Center in coordinates relative to the first observation. Adding a
    // large common cash return must leave the entire covariance jet intact.
    let mut origin = vec![0.; p];
    if spec.demean {
        for j in 0..p {
            origin[j] = returns[0][j].val();
        }
    }

    let mut mean = vec![0.; p];
    if spec.demean {
        for row in returns {
            for j in 0..p {
                mean[j] += row[j].val() - origin[j];
            }
        }
        for m in &mut mean {
            *m /= n_obs as f64;
        }
    }

    // Form the same scalar covariance in every mode. Different rounding
    // can move a sample eigenvalue across a rank cutoff.
    let peak = returns.iter().fold(0.0_f64, |peak, row| {
        (0..p).fold(peak, |m, j| m.max((row[j].val() - origin[j]).abs()))
    });
    let unit = spectral_unit(peak);
    let mut deviation = vec![0.; p];
    let mut sample_cov = vec![vec![0.; p]; p];
    for row in returns {
        for j in 0..p {
            let x = if spec.demean {
                row[j].val() - origin[j] - mean[j]
            } else {
                row[j].val()
            };
            deviation[j] = if unit == 1. { x } else { x / unit };
        }
        for i in 0..p {
            for j in i..p {
                sample_cov[i][j] += deviation[i] * deviation[j];
            }
        }
    }
    let inv_dof = 1.0 / (n_eff as f64);
    for i in 0..p {
        for j in i..p {
            let v = sample_cov[i][j] * inv_dof * unit * unit;
            sample_cov[i][j] = v;
            sample_cov[j][i] = v;
        }
    }

    let mut sample_cov: Vec<Vec<_>> = sample_cov
        .into_iter()
        .map(|row| row.into_iter().map(T::from_f64).collect())
        .collect();
    // In a live panel the rounded mean can lose an entire hedged risk
    // direction. Contract n Σxy − (Σx)(Σy) before dividing by n(n−1).
    if returns
        .iter()
        .flatten()
        .any(Real::has_nonzero_derivative_lanes)
    {
        let columns: Vec<Vec<_>> = (0..p)
            .map(|j| returns.iter().map(|row| row[j] - origin[j]).collect())
            .collect();
        let mut terms = Vec::with_capacity(n_obs + 4);
        // Keep both parts of each scaled column total. The power-of-two
        // weight bounds the intermediate products without rounding 1/n.
        let n = n_obs as f64;
        let one = ScaledJetCoeff::from_f64(1.);
        let scale = 1. / n_obs.next_power_of_two() as f64;
        let mut sums = vec![[T::zero(); 2]; p];
        let weight = if spec.demean {
            one * (scale * scale * n)
        } else {
            one / n
        };
        for i in 0..p {
            if spec.demean {
                terms.clear();
                terms.extend(columns[i].iter().map(|&x| (one * scale, [x, T::one()])));
                let hi = T::sum_products(&terms);
                terms.push((-one, [hi, T::one()]));
                sums[i] = [hi, T::sum_products(&terms)];
            }
            for j in 0..=i {
                terms.clear();
                terms.extend(
                    columns[i]
                        .iter()
                        .zip(&columns[j])
                        .map(|(&x, &y)| (weight, [x, y])),
                );
                if spec.demean {
                    for x in sums[i] {
                        for y in sums[j] {
                            terms.push((-one, [x, y]));
                        }
                    }
                }
                let mut value = T::sum_products(&terms);
                if spec.demean {
                    value = value / (scale * scale * n * n_eff as f64);
                }
                let value = sample_cov[i][j] + (value - value.val());
                sample_cov[i][j] = value;
                sample_cov[j][i] = value;
            }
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

// The spectral map is homogeneous of degree one, so scaling inputs by a
// passive power of two leaves its covariance Jacobian unchanged. Keep both
// eigenvalues and their reciprocal powers in range through the Hessian.
fn spectral_unit(peak: f64) -> f64 {
    if peak == 0. || !peak.is_finite() || (1e-24..=1e24).contains(&peak) {
        1.
    } else {
        f64::from_bits((peak.to_bits() >> 52).max(1) << 52)
    }
}

fn normalized_matrix<T: Real>(cov: &[Vec<T>]) -> (Cow<'_, [Vec<T>]>, f64) {
    let peak = cov
        .iter()
        .flatten()
        .map(|x| x.val().abs())
        .fold(0., f64::max);
    let unit = spectral_unit(peak);
    (crate::allocation::normalized(cov, unit), unit)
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

    validate_symmetry(sample_cov)?;

    if p == 1 {
        if sample_cov[0][0] <= 0.0 {
            return Err(SpectralShrinkageError::InvalidDimensions);
        }
        return Ok(vec![vec![adj_shrunk_cov[0][0]]]);
    }

    let (normalized, _) = normalized_matrix(sample_cov);
    let (lambda, u) = decompose_symmetric_sorted(&normalized, sample_cov)?;
    let tau_null = null_threshold(&lambda, p);
    let is_pos: Vec<bool> = lambda.iter().map(|&l| l > tau_null).collect();
    let numerical_rank = is_pos.iter().filter(|&&b| b).count();
    if numerical_rank == 0 {
        return Err(SpectralShrinkageError::InvalidDimensions);
    }
    let map = SpectralMap::new(&lambda, &is_pos, n_eff, h_f64, spec.method, false);

    // Scale the cotangent independently. Its units need not match S,
    // and symmetrizing a finite near-MAX pair can overflow.
    let (mut scaled, adj_unit) = normalized_matrix(adj_shrunk_cov);
    // One scale may erase an unrelated small block. Split in disjoint
    // exponent ranges and use linearity of the pullback in the seed.
    let cutoff = adj_unit * f64::MIN_POSITIVE.sqrt();
    let small = |x: f64| x != 0. && x.abs() < cutoff;
    let rest = if adj_shrunk_cov.iter().flatten().any(|&x| small(x)) {
        let mut tail = vec![vec![0.; p]; p];
        let main = scaled.to_mut();
        for i in 0..p {
            for j in 0..p {
                let x = adj_shrunk_cov[i][j];
                if small(x) {
                    tail[i][j] = x;
                    main[i][j] = 0.;
                }
            }
        }
        Some(loewner_spectral_vjp_with_spec(
            sample_cov, n_eff, spec, &tail,
        )?)
    } else {
        None
    };
    let adj_shrunk_cov = scaled.as_ref();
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
            diag_acc += map.jac[k][i] * adj_tilde[k][k];
        }
        s_tilde_bar[i][i] = diag_acc;
        for j in (i + 1)..p {
            let l1 = map.first_difference(i, j).val;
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
            out[a][b] = s * adj_unit + rest.as_ref().map_or(0., |m| m[a][b]);
            out[b][a] = out[a][b];
        }
    }
    if out.iter().flatten().any(|x| !x.is_finite()) {
        return Err(SpectralShrinkageError::NonFiniteInput);
    }
    Ok(out)
}

fn shrink_covariance_matrix_impl<T: Real>(
    sample_cov: &[Vec<T>],
    n_eff: usize,
    spec: &SpectralShrinkageSpec<T>,
) -> Result<SpectralShrinkageReport<T>, SpectralShrinkageError> {
    let (normalized, unit) = normalized_matrix(sample_cov);
    let mut report = shrink_normalized_covariance(&normalized, sample_cov, n_eff, spec)?;
    if unit != 1. {
        for x in report
            .shrunk_covariance
            .iter_mut()
            .flatten()
            .chain(&mut report.sample_eigenvalues)
            .chain(&mut report.shrunk_eigenvalues)
            .chain([&mut report.trace_preservation_error])
        {
            *x = *x * unit;
        }
        for x in report.shrunk_precision.iter_mut().flatten() {
            *x = *x / unit;
        }
    }
    if report
        .shrunk_covariance
        .iter()
        .flatten()
        .chain(report.shrunk_precision.iter().flatten())
        .chain(&report.sample_eigenvalues)
        .chain(&report.shrunk_eigenvalues)
        .chain([&report.trace_preservation_error, &report.condition_number])
        .any(|x| !x.all_lanes_finite())
        || report.shrunk_eigenvalues.iter().any(|x| x.val() <= 0.)
    {
        return Err(SpectralShrinkageError::NonFiniteInput);
    }
    Ok(report)
}

fn shrink_normalized_covariance<T: Real>(
    sample_cov: &[Vec<T>],
    original: &[Vec<T>],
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
    validate_symmetry(original)?;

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

    let (lambda_f64, u) = decompose_symmetric_sorted(&cov_f64, original)?;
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
            let x = sample_cov[a][b] - cov_f64[a][b];
            let d = if a == b {
                x
            } else {
                let y = sample_cov[b][a] - cov_f64[b][a];
                let half = ScaledJetCoeff::from_f64(0.5);
                T::sum_products(&[(half, [x]), (half, [y])])
            };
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
    let dh = h_t - h_f64;

    let need_hess = T::needs_second_order();
    let map = SpectralMap::new(&lambda_f64, &is_pos, n_eff, h_f64, spec.method, need_hess);
    let delta_f64 = &map.value;
    let (sigma_tilde, slope) = map.lift(&a_mat, dh);
    // In the sample eigenbasis Ω₀ is diagonal. Apply the inverse
    // differential −Ω₀ΔΣΩ₀ and its second order term only once.
    let mut omega_tilde = vec![vec![T::zero(); p]; p];
    let inv: Vec<_> = delta_f64
        .iter()
        .map(|&d| ScaledJetCoeff::from_f64(1.) / d)
        .collect();
    let ds = |i: usize, j: usize| sigma_tilde[i][j] - sigma_tilde[i][j].val();
    let mut terms = Vec::with_capacity(p + 1);
    for i in 0..p {
        for j in i..p {
            let wij = inv[i] * inv[j];
            terms.clear();
            terms.push((-wij, [ds(i, j), T::one()]));
            if need_hess {
                for (k, &wk) in inv.iter().enumerate() {
                    terms.push((wij * wk, [ds(i, k), ds(k, j)]));
                }
            }
            let mut x = T::sum_products(&terms);
            if i == j {
                x = x + 1. / delta_f64[i];
            }
            omega_tilde[i][j] = x;
            omega_tilde[j][i] = x;
        }
    }

    let shrunk_covariance = rotate_to_asset_basis(&u, &sigma_tilde);
    let shrunk_precision = rotate_to_asset_basis(&u, &omega_tilde);

    // Unlike the smooth matrix map, the curvature of an individual
    // eigenvalue grows as the inverse gap. Do not apply its Loewner cutoff.
    let diagonal = cov_f64
        .iter()
        .enumerate()
        .all(|(i, row)| row.iter().enumerate().all(|(j, &x)| i == j || x == 0.));
    let mut sample_eigenvalues = Vec::with_capacity(p);
    let mut shrunk_eigenvalues = Vec::with_capacity(p);
    for i in 0..p {
        let mut lam = T::from_f64(lambda_f64[i]) + a_mat[i][i];
        let mut shrunk = sigma_tilde[i][i];
        if need_hess {
            for k in 0..p {
                let gap = lambda_f64[i] - lambda_f64[k];
                if gap != 0. && (diagonal || gap.abs() > 4. * f64::EPSILON * map.scale) {
                    let scale = ScaledJetCoeff::from_f64(1.) / gap;
                    let pair = [a_mat[i][k]; 2];
                    lam += T::sum_products(&[(scale, pair)]);
                    shrunk += T::sum_products(&[(scale * slope[i][k].val, pair)]);
                }
            }
        }
        sample_eigenvalues.push(lam);
        shrunk_eigenvalues.push(shrunk);
    }

    let mut tr_s = T::zero();
    let mut tr_shrunk = T::zero();
    for i in 0..p {
        tr_s += sample_cov[i][i];
        tr_shrunk += shrunk_covariance[i][i];
    }
    let trace_preservation_error = T::from_f64((tr_shrunk - tr_s).val().abs());

    let (min_idx, max_idx) = min_max_indices(delta_f64);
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

const PAVA_REL_TOL: f64 = 1e-8;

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

// Keep one set of spectral derivatives for the forward and reverse
// lifts. The last derivative coordinate is always the bandwidth.
struct SpectralMap<'a> {
    lambda: &'a [f64],
    is_pos: &'a [bool],
    scale: f64,
    n_eff: usize,
    h: f64,
    method: ShrinkageMethod,
    value: Vec<f64>,
    jac: Vec<Vec<f64>>,
    hessian: Option<Vec<Vec<Vec<f64>>>>,
}

impl<'a> SpectralMap<'a> {
    fn new(
        lambda: &'a [f64],
        is_pos: &'a [bool],
        n_eff: usize,
        h: f64,
        method: ShrinkageMethod,
        second: bool,
    ) -> Self {
        const WIDTH: usize = 8;
        const HALF: usize = WIDTH / 2;
        let p = lambda.len();
        let mut value = vec![0.; p];
        let mut jac = vec![vec![0.; p + 1]; p];
        let inputs = lambda.iter().copied().chain([h]);
        let hessian = if second {
            let mut tensor = vec![vec![vec![0.; p + 1]; p + 1]; p];
            // Seed pairs of four-column blocks, including the diagonal.
            // Each sweep supplies both the gradient and the mixed block.
            for a in (0..=p).step_by(HALF) {
                for b in (a..=p).step_by(HALF) {
                    let mut x: Vec<_> = inputs.clone().map(Dual2::<WIDTH>::from_value).collect();
                    let left = a..(a + HALF).min(p + 1);
                    let right = b..(b + HALF).min(p + 1);
                    for j in left.clone() {
                        x[j].d1[j - a] = 1.;
                    }
                    for j in right.clone() {
                        x[j].d1[HALF + j - b] = 1.;
                    }
                    let out = shrink_eigenvalues_on_mask(&x[..p], is_pos, n_eff, x[p], method);
                    for (i, y) in out.iter().enumerate() {
                        if a == b {
                            value[i] = y.val;
                            jac[i][left.clone()].copy_from_slice(&y.d1[..left.len()]);
                        }
                        for j in left.clone() {
                            for k in right.clone().filter(|&k| k >= j) {
                                let v = y.d2[j - a][HALF + k - b];
                                tensor[i][j][k] = v;
                                tensor[i][k][j] = v;
                            }
                        }
                    }
                }
            }
            Some(tensor)
        } else {
            for a in (0..=p).step_by(WIDTH) {
                let mut x: Vec<_> = inputs.clone().map(Dual::<WIDTH>::from_value).collect();
                let block = a..(a + WIDTH).min(p + 1);
                for j in block.clone() {
                    x[j].d[j - a] = 1.;
                }
                let out = shrink_eigenvalues_on_mask(&x[..p], is_pos, n_eff, x[p], method);
                for (i, y) in out.iter().enumerate() {
                    value[i] = y.val;
                    jac[i][block.clone()].copy_from_slice(&y.d[..block.len()]);
                }
            }
            None
        };
        Self {
            lambda,
            is_pos,
            scale: spectrum_scale(lambda),
            n_eff,
            h,
            method,
            value,
            jac,
            hessian,
        }
    }

    fn confluent(&self, i: usize, j: usize) -> bool {
        loewner_pair_confluent(
            self.lambda[i],
            self.lambda[j],
            self.is_pos[i],
            self.is_pos[j],
            self.scale,
            4e-7,
        )
    }

    fn quotient(&self, i: usize, j: usize, numerator: f64, limit: f64) -> f64 {
        if self.confluent(i, j) {
            limit
        } else {
            numerator / (self.lambda[i] - self.lambda[j])
        }
    }

    fn second_difference(
        &self,
        i: usize,
        j: usize,
        k: usize,
        slope: &[Vec<Dual<1>>],
        hess: &[Vec<Vec<f64>>],
    ) -> f64 {
        let lambda = self.lambda;
        // The widest pair gives the best conditioned difference.
        let mut best = None;
        let mut widest = 0.;
        for (u, v, w) in [(k, j, i), (k, i, j), (i, j, k)] {
            let width = (lambda[u] - lambda[v]).abs();
            if width > widest && !self.confluent(u, v) {
                best = Some((u, v, w));
                widest = width;
            }
        }
        if let Some((u, v, w)) = best {
            return (slope[u][w].val - slope[v][w].val) / (lambda[u] - lambda[v]);
        }
        // Permutation-symmetric limit in a repeated eigenspace.
        let term = |a: usize, b: usize, c: usize| {
            let h = &hess[a];
            (h[a][a] - 2. * h[a][b] - h[b][b] + 2. * h[b][c]) * 0.5
        };
        (term(i, j, k) + term(j, k, i) + term(k, i, j)) / 3.
    }

    // The dual lane stores the bandwidth derivative for the Hessian.
    fn first_difference(&self, i: usize, j: usize) -> Dual<1> {
        let lambda = self.lambda;
        let jac = &self.jac;
        let is_pos = self.is_pos;
        let g_val = &self.value;
        let p = lambda.len();
        let value = |k: usize| Dual {
            val: g_val[k],
            d: [jac[k][p]],
        };
        let gap = lambda[i] - lambda[j];
        if g_val[i] == g_val[j] && jac[i] == jac[j] {
            return Dual::zero();
        }
        if gap.abs() <= 1e-9 * lambda[j].max(lambda[i]) && is_pos[i] == is_pos[j] {
            let val = 0.5 * ((jac[i][i] - jac[i][j]) + (jac[j][j] - jac[j][i]));
            let h = self.hessian.as_ref().map_or(0., |hess| {
                0.5 * ((hess[i][i][p] - hess[i][j][p]) + (hess[j][j][p] - hess[j][i][p]))
            });
            return Dual { val, d: [h] };
        }
        let num = value(i) - value(j);
        if is_pos[i] && is_pos[j] && gap.abs() <= 1e-4 * lambda[j] {
            let secant = if self.hessian.is_some() {
                self.local_slope(i, j, Dual::variable(self.h, 0), value(i))
            } else {
                Dual::from_value(self.local_slope(i, j, self.h, g_val[i]))
            };
            // A pool boundary or a kernel edge can interrupt smoothness.
            // In that case the endpoint difference takes precedence.
            if (secant.val * gap - num.val).abs() <= 64. * f64::EPSILON * g_val[i].max(g_val[j]) {
                return secant;
            }
        }
        num / gap
    }

    // Holding the sample and trace scale fixed, integrate one row’s
    // derivative at three Gauss–Legendre nodes. Offsets from λᵢ keep
    // the abscissae accurate even within a few ulps. Cost is O(p).
    fn local_slope<S: Real>(&self, i: usize, j: usize, h: S, value: S) -> S {
        let h = Jet1::<S>::constant(h);
        let method = self.method;
        let p = self.lambda.len();
        let start = self.is_pos.partition_point(|&b| !b);
        let sources: Vec<_> = self.lambda[start..]
            .iter()
            .copied()
            .map(Jet1::<S>::from_f64)
            .collect();
        let n = self.n_eff as f64;
        let shift = 1. - sources.len() as f64 / n;
        let lis_shift = if sources.len() >= self.n_eff {
            p as f64 / n - 1.
        } else {
            shift
        };
        let base = Jet1::<S>::from_f64(self.lambda[i]);
        let row = |offset: Jet1<S>| {
            if method == ShrinkageMethod::AnsEpanechnikov {
                return eval_ans_entry(base, offset, sources.iter().copied(), h, n, shift);
            }
            let (q, l) = eval_qis_lis_entry(
                base,
                offset,
                &sources,
                h,
                n,
                shift,
                lis_shift,
                method != ShrinkageMethod::Qis,
            );
            match (method, l) {
                (ShrinkageMethod::Lis, Some(l)) => Jet1::<S>::one() / l,
                (ShrinkageMethod::Gis, Some(l)) => Jet1::<S>::one() / (l * q).sqrt(),
                _ => Jet1::<S>::one() / q,
            }
        };
        let a = self.lambda[i];
        let b = self.lambda[j];
        let mid = (b - a) * 0.5;
        let delta = mid * 0.6_f64.sqrt();
        let slope = |x| row(Jet1::<S>::variable(S::from_f64(x))).dv;
        let scale = value / row(Jet1::<S>::zero()).v;
        scale * ((slope(mid - delta) + slope(mid + delta)) * 5. + slope(mid) * 8.) / 18.
    }

    // Divided differences between eigenvalues m+t and m−t. The even
    // part has slope/t ≃ its curvature. For the odd part v(t),
    // (v′(t) − v(t)/t)/t ≃ v″(t)/3, retaining the leading gap term.
    fn pair_limits(hess: &[Vec<Vec<f64>>], i: usize, j: usize) -> (f64, f64) {
        let at = |k: usize| {
            let h = &hess[k];
            h[i][i] - 2. * h[i][j] + h[j][j]
        };
        let odd = (at(i) - at(j)) / 12.;
        let diagonal = (at(i) + at(j)) * 0.25 + odd;
        (diagonal, 2. * odd)
    }

    fn lift<T: Real>(&self, a_mat: &[Vec<T>], dh: T) -> (Vec<Vec<T>>, Vec<Vec<Dual<1>>>) {
        let p = self.lambda.len();
        let jac = &self.jac;
        let mut out = vec![vec![T::zero(); p]; p];

        let mut l1 = vec![vec![Dual::zero(); p]; p];
        for i in 0..p {
            for j in (i + 1)..p {
                let v = self.first_difference(i, j);
                l1[i][j] = v;
                l1[j][i] = v;
            }
        }

        for i in 0..p {
            let mut diag_i = T::from_f64(self.value[i]) + dh * jac[i][p];
            for k in 0..p {
                let c = jac[i][k];
                if c != 0.0 {
                    diag_i += a_mat[k][k] * c;
                }
            }

            if let Some(hess) = &self.hessian {
                if hess[i][p][p] != 0.0 {
                    diag_i += dh * dh * (0.5 * hess[i][p][p]);
                }
                for a in 0..p {
                    if hess[i][a][p] != 0.0 {
                        diag_i += a_mat[a][a] * dh * hess[i][a][p];
                    }
                    if hess[i][a][a] != 0.0 {
                        diag_i += a_mat[a][a] * a_mat[a][a] * (0.5 * hess[i][a][a]);
                    }
                    for b in (a + 1)..p {
                        let hab = hess[i][a][b];
                        if hab != 0.0 {
                            diag_i += a_mat[a][a] * a_mat[b][b] * hab;
                        }
                    }
                }

                // A cross pair k,m perturbs both inputs to row i.
                for (k, row_k) in a_mat.iter().enumerate().take(p) {
                    if k == i {
                        continue;
                    }
                    for (m, &akm) in row_k.iter().enumerate().take(p).skip(k + 1) {
                        if m == i {
                            continue;
                        }
                        let coeff = self.quotient(
                            k,
                            m,
                            jac[i][k] - jac[i][m],
                            0.5 * (hess[i][k][k] + hess[i][m][m] - hess[i][k][m] - hess[i][m][k]),
                        );
                        if coeff != 0.0 {
                            diag_i += akm * akm * coeff;
                        }
                    }
                }
                // A pair involving i also rotates its eigenvector.
                for (m, &aim) in a_mat[i].iter().enumerate().take(p) {
                    if m == i {
                        continue;
                    }
                    let coeff = self.quotient(
                        i,
                        m,
                        (jac[i][i] - jac[i][m]) - l1[i][m].val,
                        Self::pair_limits(hess, i, m).0,
                    );
                    if coeff != 0.0 {
                        diag_i += aim * aim * coeff;
                    }
                }
            }

            out[i][i] = diag_i;

            for j in (i + 1)..p {
                let mut off_ij = a_mat[i][j] * l1[i][j].val;

                if let Some(hess) = &self.hessian {
                    let dl1_dh = l1[i][j].d[0];
                    if dl1_dh != 0.0 {
                        off_ij += a_mat[i][j] * dh * dl1_dh;
                    }

                    let mut external = 0.;
                    for k in 0..p {
                        if k == i || k == j {
                            continue;
                        }
                        let c_diag = self.quotient(
                            i,
                            j,
                            jac[i][k] - jac[j][k],
                            0.5 * (hess[i][i][k] + hess[j][j][k] - hess[i][j][k] - hess[j][i][k]),
                        );
                        if c_diag != 0.0 {
                            external += self.lambda[k] * c_diag;
                            off_ij += a_mat[i][j] * a_mat[k][k] * c_diag;
                        }
                    }

                    let la = self.lambda[i];
                    let lb = self.lambda[j];
                    let (c_left, c_right) = if self.confluent(i, j) {
                        // L is homogeneous of degree zero. Combine Euler’s
                        // identity Σ λₖ ∂ₖL=0 with the antisymmetric derivative.
                        if la + lb == 0. {
                            (0., 0.)
                        } else {
                            let diff = Self::pair_limits(hess, i, j).1;
                            (
                                (lb * diff - external) / (la + lb),
                                (-la * diff - external) / (la + lb),
                            )
                        }
                    } else {
                        (
                            ((jac[i][i] - jac[j][i]) - l1[i][j].val) / (la - lb),
                            ((jac[j][j] - jac[i][j]) - l1[i][j].val) / (lb - la),
                        )
                    };
                    if c_left != 0.0 {
                        off_ij += a_mat[i][j] * a_mat[i][i] * c_left;
                    }
                    if c_right != 0.0 {
                        off_ij += a_mat[i][j] * a_mat[j][j] * c_right;
                    }

                    // 3-index Daleckii–Krein / Sylvester divided difference
                    for k in 0..p {
                        if k == i || k == j {
                            continue;
                        }
                        let l2 = self.second_difference(i, j, k, &l1, hess);
                        if l2 != 0.0 {
                            off_ij += a_mat[i][k] * a_mat[k][j] * l2;
                        }
                    }
                }

                out[i][j] = off_ij;
                out[j][i] = off_ij;
            }
        }

        (out, l1)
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
            let positive = &lambda[p - r..];
            let shift_const = 1.0 - (r as f64) / n_f;
            // Local LIS extension. The two full-rank branches meet at p = n_eff.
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
                    lambda[i],
                    S::zero(),
                    positive,
                    h,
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
                // Pool inverse eigenvalues locally to preserve ordering and their sum.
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
                        compute_null_raw_eigenvalue(lambda, &pos_indices, &raw, p, n_eff, S::one())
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
                        let d0_qis = compute_null_raw_eigenvalue(
                            lambda,
                            &pos_indices,
                            rq,
                            p,
                            n_eff,
                            S::one(),
                        );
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
            for &i in &pos_indices {
                raw[i] = eval_ans_entry(
                    lambda[i],
                    S::zero(),
                    pos_indices.iter().map(|&j| lambda[j]),
                    h,
                    n_f,
                    shift_const,
                );
            }

            if r < p {
                let d0 = compute_null_raw_eigenvalue(
                    lambda,
                    &pos_indices,
                    &raw,
                    p,
                    n_eff,
                    epanechnikov_null_factor(h),
                );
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
///   QIS uses the mean inverse eigenvalue without a bandwidth correction
///   (`h = 0`). Other kernels retain their finite-bandwidth regularization.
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
    factor: S,
) -> S {
    let r = pos_indices.len();
    if p > n_eff {
        let r_f = r as f64;
        let sum_inv_lam = pos_indices
            .iter()
            .fold(S::zero(), |acc, &j| acc + S::one() / lambda[j]);
        let m_zero = sum_inv_lam * factor / r_f;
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

/// The local LIS extension also caps the null estimate below all active
/// estimates when the rank deficiency comes entirely from sample size.
#[inline]
fn compute_null_raw_eigenvalue_lis<S: Real>(
    lambda: &[S],
    pos_indices: &[usize],
    raw_lis: &[S],
    p: usize,
    n_eff: usize,
    h: S,
) -> S {
    let d0 = compute_null_raw_eigenvalue(
        lambda,
        pos_indices,
        raw_lis,
        p,
        n_eff,
        S::one() / (S::one() + h * h),
    );
    if p > n_eff && pos_indices.len() == n_eff {
        let active_raw: Vec<S> = pos_indices.iter().map(|&j| raw_lis[j]).collect();
        smooth_reciprocal_min(&active_raw, Some(d0))
    } else {
        d0
    }
}

fn eval_ans_entry<S: Real>(
    base: S,
    offset: S,
    positive: impl Iterator<Item = S>,
    h: S,
    n_f: f64,
    shift_const: f64,
) -> S {
    let point = base + offset;
    let mut sum_hilb = S::zero();
    let mut sum_dens = S::zero();
    for x in positive {
        let hj = h * x;
        let z = ((base - x) + offset) / hj;
        sum_hilb += epanechnikov_hilbert(z) / hj;
        sum_dens += epanechnikov_kernel(z) / hj;
    }
    let re_m = sum_hilb / n_f - S::from_f64(shift_const) / point;
    let im_m = (sum_dens / n_f) * std::f64::consts::PI;
    S::one() / (point * (re_m * re_m + im_m * im_m))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_qis_lis_entry<S: Real>(
    base: S,
    offset: S,
    positive: &[S],
    h: S,
    n_f: f64,
    shift_const: f64,
    lis_shift: f64,
    compute_lis: bool,
) -> (S, Option<S>) {
    let h2 = h * h;
    let xi = S::one() / (base + offset);
    let mut sum_re = S::zero();
    let mut sum_im = S::zero();
    for &source in positive {
        // Eq. (4.9), after dividing by x_j². Form
        // (x_j − x_i)/x_j as (λ_i − λ_j)/λ_i before inversion.
        let diff = ((base - source) + offset) * xi;
        let den = diff * diff + h2;
        sum_re += diff / den;
        sum_im += h / den;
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
            PAVA_REL_TOL,
        )
    });
    if !has_confluent {
        return force_pool;
    }

    let h_d = Dual::<1>::from_f64(h_f64);
    let mut normalized: Vec<Dual<1>> = pos_lambda
        .iter()
        .map(|&l| Dual::from_f64(l / lambda_max))
        .collect();

    for k in 1..m {
        let la = pos_lambda[k - 1];
        let lb = pos_lambda[k];
        if !loewner_pair_confluent(la, lb, true, true, lambda_max, PAVA_REL_TOL) {
            continue;
        }
        let va = psi_vals[k - 1].val();
        let vb = psi_vals[k].val();
        let v_scale = va.abs().max(vb.abs()).max(f64::MIN_POSITIVE);
        if va > vb + 64.0 * f64::EPSILON * v_scale {
            continue;
        }
        let l_mid = 0.5 * (la + lb) / lambda_max;
        let saved_a = normalized[k - 1];
        let saved_b = normalized[k];
        normalized[k - 1] = Dual {
            val: l_mid,
            d: [-0.5],
        };
        normalized[k] = Dual {
            val: l_mid,
            d: [0.5],
        };

        let (qis_a, lis_a) = eval_qis_lis_entry(
            normalized[k - 1],
            Dual::zero(),
            &normalized,
            h_d,
            n_f,
            shift_const,
            lis_shift,
            true,
        );
        let (qis_b, lis_b) = eval_qis_lis_entry(
            normalized[k],
            Dual::zero(),
            &normalized,
            h_d,
            n_f,
            shift_const,
            lis_shift,
            true,
        );
        let lis_a = lis_a.expect("computed");
        let lis_b = lis_b.expect("computed");

        normalized[k - 1] = saved_a;
        normalized[k] = saved_b;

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
/// `v_0 >= v_1 >= ... >= v_{m-1}` while preserving exact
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

/// Ledoit–Wolf (2020), Eq. (4.6). At a kernel edge the log term
/// has limit zero. No smooth sensitivity exists there.
fn epanechnikov_kernel<S: Real>(x: S) -> S {
    if x.val().abs() >= 5_f64.sqrt() {
        S::zero()
    } else {
        (S::one() - x * x * 0.2) * (3. / (4. * 5_f64.sqrt()))
    }
}

// Integral of the unit kernel over 1/(1+h u), Eq. (C.8). Use its
// principal value for samples below 12 whose bandwidth reaches zero.
fn epanechnikov_null_factor<S: Real>(h: S) -> S {
    if h.val() < 0.025 {
        epanechnikov_series(h * h * 5.)
    } else {
        epanechnikov_hilbert(-S::one() / h) / h
    }
}

// Even large-argument expansion in v² = 5/x², through v^14.
fn epanechnikov_series<S: Real>(v2: S) -> S {
    let mut poly = S::from_f64(1.0 / 255.0);
    for &den in &[195.0, 143.0, 99.0, 63.0, 35.0, 15.0, 3.0] {
        poly = poly * v2 + (1.0 / den);
    }
    poly * 3.
}

/// Principal value of ∫ κ(u)/(u−x) du. The tails use a Laurent
/// expansion to avoid subtracting two terms proportional to x.
fn epanechnikov_hilbert<S: Real>(x: S) -> S {
    let sqrt5 = 5.0_f64.sqrt();
    let ax = x.val().abs();
    if ax > 40.0 {
        let v = S::from_f64(sqrt5) / x;
        return -epanechnikov_series(v * v) / x;
    }
    if ax == sqrt5 {
        return x * -0.3;
    }
    let log_ratio = if ax < 0.5 * sqrt5 {
        let y = x / sqrt5;
        y.ln_1p() - (-y).ln_1p()
    } else if ax > 2. * sqrt5 {
        let v = S::from_f64(sqrt5) / x;
        v.ln_1p() - (-v).ln_1p()
    } else {
        ((x + sqrt5) / (x - sqrt5)).abs().ln()
    };
    x * -0.3 + ((x * x) * 0.2 - 1.0) * log_ratio * (3. / (4. * sqrt5))
}

fn validate_symmetry<T: Real>(cov: &[Vec<T>]) -> Result<(), SpectralShrinkageError> {
    let p = cov.len();
    for i in 0..p {
        for j in (i + 1)..p {
            let tol = 1e-9 * cov[i][i].val().sqrt() * cov[j][j].val().sqrt();
            if (cov[i][j].val() - cov[j][i].val()).abs() > tol {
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
fn decompose_symmetric_sorted<T: Real>(
    cov: &[Vec<f64>],
    original: &[Vec<T>],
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
    // When the smallest block is at the numerical rank cutoff, distinguish
    // genuine collinearity from an indefinite block in correlation units.
    if min_ev <= f64::EPSILON.sqrt() * max_abs
        && crate::allocation::validate_covariance(original, true).is_err()
    {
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
