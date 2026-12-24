//! Likelihood-Ratio, Malliavin, and Second-Order Differential Machine Learning
//! for discontinuous payoffs.
//!
//! Implements unbiased first- and second-order differential label generators
//! (`ControlVariateLrm`, `FirstStepBarrierLrm`, `MalliavinEulerLrm`, `HybridPwLr`),
//! analytical tri-objective `SecondOrderTwinNet`, and closed-form Cholesky
//! `GammaDiffPolynomialRegressor` (Glasserman & Karmarkar, `arXiv:2512.05301`;
//! Chen & Glasserman, *Stoch. Proc. Appl.* 2007; Huge & Savine, *Risk* 2020).

use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real};
use ql_math::PhiloxRng;

/// Predicted `(value, delta, gamma)` tuple over scalar or AD type `T`.
pub type ValueDeltaGamma<T> = (T, Vec<T>, Vec<Vec<T>>);

/// Evaluated polynomial basis `(values, gradients, hessians)` over scalar or AD type `T`.
pub type BasisJet2<T> = (Vec<T>, Vec<Vec<T>>, Vec<Vec<Vec<T>>>);

/// Typed errors returned by discontinuous Differential Machine Learning routines.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DiscontinuousDmlError {
    /// Invalid scalar parameter, dimension mismatch, or non-finite value.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Correlation or covariance matrix failed symmetry or positive-definiteness checks.
    #[error("non-positive-definite correlation matrix: {0}")]
    NonPositiveDefiniteCorrelation(String),
    /// Dataset contains too few observations for leave-one-out or regression estimation.
    #[error("insufficient samples: {0}")]
    InsufficientSamples(String),
    /// Normal-equation Gram matrix failed Cholesky factorization.
    #[error("singular design matrix: {0}")]
    SingularDesignMatrix(String),
    /// Neural network dimensions or hyperparameters are invalid.
    #[error("invalid network architecture: {0}")]
    InvalidNetworkArchitecture(String),
}

/// Unbiased differential label generation mode for discontinuous payoffs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscontinuousScoreMode {
    /// Leave-one-out control-variate Likelihood Ratio Method on terminal transition densities.
    ControlVariateLrm,
    /// First-step Likelihood Ratio Method for discrete barrier / knock-out payoffs.
    FirstStepBarrierLrm,
    /// Localized Bismut-Elworthy-Li Euler Malliavin weight and conditional Heston spot score.
    MalliavinEulerLrm,
    /// Hybrid pathwise-LRM (Vibrato / conditional last-step analytical smoothing).
    HybridPwLr,
}

/// Terminal parametric diffusion family for closed-form transition scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalDiffusionLaw {
    /// Correlated lognormal Black-Scholes geometric Brownian motion.
    BlackScholes,
    /// Correlated arithmetic Bachelier Brownian motion.
    Bachelier,
}

/// Payoff specification supporting single-asset and multi-asset discontinuous claims.
#[derive(Debug, Clone, PartialEq)]
pub enum DiscontinuousPayoffKind {
    /// Cash-or-nothing digital call `1_{X_{T,0} > K}`.
    DigitalCall {
        /// Strike level `K`.
        strike: f64,
    },
    /// Cash-or-nothing digital put `1_{X_{T,0} < K}`.
    DigitalPut {
        /// Strike level `K`.
        strike: f64,
    },
    /// Vanilla European call `max(X_{T,0} - K, 0)`.
    VanillaCall {
        /// Strike level `K`.
        strike: f64,
    },
    /// Weighted arithmetic basket digital call `1_{w^T X_T > K}`.
    BasketDigitalCall {
        /// Basket weights `w`.
        weights: Vec<f64>,
        /// Basket strike `K`.
        strike: f64,
    },
    /// Worst-of multi-asset digital call `1_{min_j X_{T,j} > K}`.
    WorstOfDigitalCall {
        /// Strike level `K`.
        strike: f64,
    },
    /// Equal-weight geometric basket digital call `1_{(prod_j X_{T,j})^{1/d} > K}`.
    GeometricBasketDigitalCall {
        /// Strike level `K`.
        strike: f64,
    },
}

impl DiscontinuousPayoffKind {
    fn validate(&self, dim: usize) -> Result<(), DiscontinuousDmlError> {
        match self {
            Self::DigitalCall { strike }
            | Self::DigitalPut { strike }
            | Self::VanillaCall { strike }
            | Self::WorstOfDigitalCall { strike }
            | Self::GeometricBasketDigitalCall { strike } => {
                if !strike.is_finite() {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "payoff strike must be finite".to_string(),
                    ));
                }
            }
            Self::BasketDigitalCall { weights, strike } => {
                if !strike.is_finite() || weights.len() != dim {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "basket weights must match state dimension and strike must be finite"
                            .to_string(),
                    ));
                }
                if weights.iter().any(|w| !w.is_finite()) {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "basket weights must be finite".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluates the undiscounted terminal payoff and its naive pathwise gradient.
    pub fn evaluate_and_naive_pathwise(&self, x_t: &[f64]) -> (f64, Vec<f64>) {
        let d = x_t.len();
        match self {
            Self::DigitalCall { strike } => {
                let v = if x_t[0] > *strike { 1.0 } else { 0.0 };
                (v, vec![0.0; d])
            }
            Self::DigitalPut { strike } => {
                let v = if x_t[0] < *strike { 1.0 } else { 0.0 };
                (v, vec![0.0; d])
            }
            Self::VanillaCall { strike } => {
                let mut grad = vec![0.0; d];
                if x_t[0] > *strike {
                    grad[0] = 1.0;
                    (x_t[0] - *strike, grad)
                } else {
                    (0.0, grad)
                }
            }
            Self::BasketDigitalCall { weights, strike } => {
                let basket: f64 = weights.iter().zip(x_t.iter()).map(|(w, x)| w * x).sum();
                let v = if basket > *strike { 1.0 } else { 0.0 };
                (v, vec![0.0; d])
            }
            Self::WorstOfDigitalCall { strike } => {
                let min_x = x_t.iter().copied().fold(f64::INFINITY, f64::min);
                let v = if min_x > *strike { 1.0 } else { 0.0 };
                (v, vec![0.0; d])
            }
            Self::GeometricBasketDigitalCall { strike } => {
                if x_t.iter().any(|&x| x <= 0.0) {
                    return (0.0, vec![0.0; d]);
                }
                let log_mean = x_t.iter().map(|x| x.ln()).sum::<f64>() / (d as f64);
                let geom = log_mean.exp();
                let v = if geom > *strike { 1.0 } else { 0.0 };
                (v, vec![0.0; d])
            }
        }
    }
}

/// Training dataset containing simulated states, discounted payoffs, and unbiased
/// first- and second-order differential labels.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscontinuousTrainingDataset {
    /// Initial state vectors `X_{0,i} in R^d` (`M x d`).
    pub states: Vec<Vec<f64>>,
    /// Discounted payoff realizations `g_i` (`M`).
    pub payoffs: Vec<f64>,
    /// Unbiased first-order differential labels `z_{1,i} in R^d` (`M x d`).
    pub delta_labels: Vec<Vec<f64>>,
    /// Unbiased second-order differential labels `Z_{2,i} in R^{d x d}` (`M x d x d`).
    pub gamma_labels: Vec<Vec<Vec<f64>>>,
    /// Uncontrolled LRM first-order labels `g_i S_i` (`M x d`) for variance diagnostics.
    pub uncontrolled_delta_labels: Vec<Vec<f64>>,
    /// Uncontrolled LRM second-order labels `g_i Q_i` (`M x d x d`) for variance diagnostics.
    pub uncontrolled_gamma_labels: Vec<Vec<Vec<f64>>>,
    /// Naive pathwise first-order labels (`0.0` almost surely for pure digitals).
    pub naive_pathwise_delta_labels: Vec<Vec<f64>>,
}

impl DiscontinuousTrainingDataset {
    /// Sample mean of discounted payoffs.
    pub fn mean_payoff(&self) -> f64 {
        if self.payoffs.is_empty() {
            return 0.0;
        }
        self.payoffs.iter().sum::<f64>() / (self.payoffs.len() as f64)
    }

    /// Coordinate-wise sample mean of `delta_labels`.
    pub fn mean_delta_estimate(&self) -> Vec<f64> {
        let m = self.delta_labels.len();
        if m == 0 {
            return Vec::new();
        }
        let d = self.delta_labels[0].len();
        (0..d)
            .map(|j| self.delta_labels.iter().map(|row| row[j]).sum::<f64>() / (m as f64))
            .collect()
    }

    /// Entry-wise sample mean of `gamma_labels`.
    pub fn mean_gamma_estimate(&self) -> Vec<Vec<f64>> {
        let m = self.gamma_labels.len();
        if m == 0 {
            return Vec::new();
        }
        let d = self.gamma_labels[0].len();
        (0..d)
            .map(|j| {
                (0..d)
                    .map(|l| {
                        self.gamma_labels.iter().map(|mat| mat[j][l]).sum::<f64>() / (m as f64)
                    })
                    .collect()
            })
            .collect()
    }

    /// Coordinate-wise sample variance of `delta_labels`.
    pub fn delta_label_variance(&self) -> Vec<f64> {
        column_sample_variance(&self.delta_labels)
    }

    /// Coordinate-wise sample variance of `uncontrolled_delta_labels`.
    pub fn uncontrolled_delta_label_variance(&self) -> Vec<f64> {
        column_sample_variance(&self.uncontrolled_delta_labels)
    }

    /// Ratio `Var(uncontrolled_delta_j) / Var(delta_j)` per coordinate `j`.
    pub fn delta_variance_reduction_ratios(&self) -> Vec<f64> {
        let raw = self.uncontrolled_delta_label_variance();
        let cv = self.delta_label_variance();
        raw.into_iter()
            .zip(cv)
            .map(|(r, c)| if c > 1e-30 { r / c } else { 1.0 })
            .collect()
    }
}

fn column_sample_variance(rows: &[Vec<f64>]) -> Vec<f64> {
    let m = rows.len();
    if m < 2 {
        return vec![0.0; rows.first().map_or(0, Vec::len)];
    }
    let d = rows[0].len();
    let means: Vec<f64> = (0..d)
        .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / (m as f64))
        .collect();
    (0..d)
        .map(|j| {
            rows.iter()
                .map(|r| {
                    let diff = r[j] - means[j];
                    diff * diff
                })
                .sum::<f64>()
                / ((m - 1) as f64)
        })
        .collect()
}

// ============================================================================
// Cholesky & RNG Helpers
// ============================================================================

fn cholesky_spd(mat: &[Vec<f64>], tol: f64) -> Option<Vec<Vec<f64>>> {
    let n = mat.len();
    if n == 0 || mat.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut diag_max = 0.0_f64;
    for i in 0..n {
        if !mat[i][i].is_finite() {
            return None;
        }
        diag_max = diag_max.max(mat[i][i].abs());
        for j in (i + 1)..n {
            if !mat[i][j].is_finite() || !mat[j][i].is_finite() {
                return None;
            }
        }
    }
    let floor = tol * diag_max.max(1.0);
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (mat[i][j] + mat[j][i]);
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= floor {
                    return None;
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Some(l)
}

fn validate_and_factor_correlation(
    corr: &[Vec<f64>],
    state_dim: usize,
) -> Result<Vec<Vec<f64>>, DiscontinuousDmlError> {
    let d = corr.len();
    if d == 0 || corr.iter().any(|r| r.len() != d) {
        return Err(DiscontinuousDmlError::NonPositiveDefiniteCorrelation(
            "correlation matrix must be non-empty and square".to_string(),
        ));
    }
    if d != state_dim {
        return Err(DiscontinuousDmlError::InvalidInput(format!(
            "correlation dimension {d} does not match state dimension {state_dim}"
        )));
    }
    for i in 0..d {
        if !corr[i][i].is_finite() || (corr[i][i] - 1.0).abs() > 1e-10 {
            return Err(DiscontinuousDmlError::NonPositiveDefiniteCorrelation(
                format!(
                    "diagonal entry ({i},{i}) must equal 1.0, got {}",
                    corr[i][i]
                ),
            ));
        }
        for j in (i + 1)..d {
            if !corr[i][j].is_finite()
                || !corr[j][i].is_finite()
                || (corr[i][j] - corr[j][i]).abs() > 1e-10
                || corr[i][j].abs() >= 1.0
            {
                return Err(DiscontinuousDmlError::NonPositiveDefiniteCorrelation(
                    format!("invalid off-diagonal correlation at ({i},{j})"),
                ));
            }
        }
    }
    cholesky_spd(corr, 1e-12).ok_or_else(|| {
        DiscontinuousDmlError::NonPositiveDefiniteCorrelation(
            "correlation matrix is not positive definite".to_string(),
        )
    })
}

fn cholesky_solve(l: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = l.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = rhs[i];
        for j in 0..i {
            s -= l[i][j] * y[j];
        }
        y[i] = s / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l[j][i] * x[j];
        }
        x[i] = s / l[i][i];
    }
    x
}

fn cholesky_invert(l: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = l.len();
    let mut inv = vec![vec![0.0; n]; n];
    let mut e = vec![0.0; n];
    for col in 0..n {
        e.fill(0.0);
        e[col] = 1.0;
        let sol = cholesky_solve(l, &e);
        for row in 0..n {
            inv[row][col] = sol[row];
        }
    }
    inv
}

#[inline]
fn draw_normals(rng: &PhiloxRng, path: u64, base_step: u32, count: usize, out: &mut [f64]) {
    let chunks = count.div_ceil(4);
    for c in 0..chunks {
        let z4 = rng.normal4(path, base_step.wrapping_add(c as u32));
        let offset = c * 4;
        let take = (count - offset).min(4);
        out[offset..offset + take].copy_from_slice(&z4[..take]);
    }
}

#[inline]
fn draw_uniforms(rng: &PhiloxRng, path: u64, base_step: u32, count: usize, out: &mut [f64]) {
    let chunks = count.div_ceil(4);
    for c in 0..chunks {
        let u4 = rng.uniform4(path, base_step.wrapping_add(c as u32));
        let offset = c * 4;
        let take = (count - offset).min(4);
        out[offset..offset + take].copy_from_slice(&u4[..take]);
    }
}

// ============================================================================
// Leave-One-Out Control Variate LRM Engine (Glasserman & Karmarkar 2025)
// ============================================================================

/// Computes exact `O(M)` leave-one-out scalar control-variate LRM labels
/// `\ell_i = (g_i - \hat{\beta}_{-i}) s_i` for a zero-mean score column `s`.
///
/// Minimizing `Var((g - \beta) s)` with `E[s] = 0` gives the optimal control
/// baseline `\beta^* = E[g s^2] / E[s^2]`. Excluding sample `i` via full-sample
/// sums minus sample `i` runs in `O(M)` total operations and guarantees strict
/// unbiasedness `E[\ell_i] = E[g_i s_i]`.
pub fn loo_scalar_cv_1d(payoffs: &[f64], score_col: &[f64]) -> Vec<f64> {
    let m = payoffs.len();
    if m < 2 {
        return payoffs
            .iter()
            .zip(score_col.iter())
            .map(|(g, s)| g * s)
            .collect();
    }
    let mut sum_gs2 = 0.0;
    let mut sum_s2 = 0.0;
    for (&g, &s) in payoffs.iter().zip(score_col.iter()) {
        let s2 = s * s;
        sum_gs2 += g * s2;
        sum_s2 += s2;
    }
    payoffs
        .iter()
        .zip(score_col.iter())
        .map(|(&g, &s)| {
            let s2 = s * s;
            let denom = sum_s2 - s2;
            let beta_minus_i = if denom > 1e-30 {
                (sum_gs2 - g * s2) / denom
            } else {
                0.0
            };
            (g - beta_minus_i) * s
        })
        .collect()
}

fn loo_general_cv_1d(states: &[Vec<f64>], raw_y: &[f64], zero_mean_c: &[f64]) -> Vec<f64> {
    let m = raw_y.len();
    if m < 16 || states[0].is_empty() {
        let mut sum_yc = 0.0;
        let mut sum_c2 = 0.0;
        for (&y, &c) in raw_y.iter().zip(zero_mean_c.iter()) {
            sum_yc += y * c;
            sum_c2 += c * c;
        }
        return raw_y
            .iter()
            .zip(zero_mean_c.iter())
            .map(|(&y, &c)| {
                let denom = sum_c2 - c * c;
                let beta = if denom > 1e-30 {
                    (sum_yc - y * c) / denom
                } else {
                    0.0
                };
                y - beta * c
            })
            .collect();
    }
    let pseudo_g: Vec<f64> = raw_y
        .iter()
        .zip(zero_mean_c.iter())
        .map(|(&y, &c)| if c.abs() > 1e-15 { y / c } else { 0.0 })
        .collect();
    let adjusted = loo_spatial_cv_1d(states, &pseudo_g, zero_mean_c, true);
    raw_y
        .iter()
        .zip(zero_mean_c.iter())
        .zip(adjusted.iter())
        .map(|((&y, &c), &adj)| if c.abs() > 1e-15 { adj } else { y })
        .collect()
}

/// Computes exact `O(M)` leave-one-out spatial Sherman-Morrison control-variate
/// LRM labels `\ell_i = (g_i - \hat{\beta}_{-i}(x_i)) s_i` when initial states
/// `x_i` vary across space, reducing identically to [`loo_scalar_cv_1d`] when
/// states are constant or `spatial_basis == false`.
///
/// By the Sherman-Morrison identity on `A_{-i} = A - s_i^2 \psi(x_i)\psi(x_i)^T`
/// and `b_{-i} = b - s_i^2 \psi(x_i) g_i`, `\hat{\beta}_{-i}(x_i) = (\hat{y}_i - h_i g_i)/(1 - h_i)`
/// depends solely on `x_i` and `{(x_k, g_k, s_k)}_{k != i}`, preserving exact
/// conditional unbiasedness `E[\ell_i | x_1..x_M] = E[g_i s_i | x_i]`.
pub fn loo_spatial_cv_1d(
    states: &[Vec<f64>],
    payoffs: &[f64],
    score_col: &[f64],
    spatial_basis: bool,
) -> Vec<f64> {
    let m = states.len();
    if !spatial_basis || m < 16 || states[0].is_empty() {
        return loo_scalar_cv_1d(payoffs, score_col);
    }
    let d = states[0].len();
    let mut active_cols = Vec::new();
    let mut means = vec![0.0; d];
    let mut stds = vec![1.0; d];
    for j in 0..d {
        let mu = states.iter().map(|x| x[j]).sum::<f64>() / (m as f64);
        let var = states
            .iter()
            .map(|x| {
                let u = x[j] - mu;
                u * u
            })
            .sum::<f64>()
            / (m as f64);
        means[j] = mu;
        if var > 1e-18 {
            stds[j] = var.sqrt();
            active_cols.push(j);
        }
    }
    if active_cols.is_empty() {
        return loo_scalar_cv_1d(payoffs, score_col);
    }

    // Bounded smooth basis \psi(x) in [-1, 1]^r so leverage h_i stays strictly < 1.
    let shifts: &[f64] = if active_cols.len() == 1 && m >= 48 {
        &[-1.5, -0.75, 0.0, 0.75, 1.5]
    } else {
        &[-1.0, 0.0, 1.0]
    };
    let r = 1 + active_cols.len() * (shifts.len() + 1);
    let mut psi = vec![vec![0.0; r]; m];
    for i in 0..m {
        psi[i][0] = 1.0;
        let mut idx = 1;
        for &col in &active_cols {
            let u = (states[i][col] - means[col]) / stds[col];
            psi[i][idx] = (0.75 * u).tanh();
            idx += 1;
            for &sh in shifts {
                psi[i][idx] = (1.8 * (u - sh)).tanh();
                idx += 1;
            }
        }
    }

    let mean_s2 = score_col.iter().map(|s| s * s).sum::<f64>() / (m as f64);
    if mean_s2 <= 1e-30 {
        return vec![0.0; m];
    }
    let reg = 1e-4 * mean_s2 * (r as f64);
    let mut a_mat = vec![vec![0.0; r]; r];
    let mut b_vec = vec![0.0; r];
    for i in 0..m {
        let w = score_col[i] * score_col[i];
        let wg = w * payoffs[i];
        let row_psi = &psi[i];
        for p in 0..r {
            b_vec[p] += wg * row_psi[p];
            let wp = w * row_psi[p];
            for q in p..r {
                a_mat[p][q] += wp * row_psi[q];
            }
        }
    }
    for p in 0..r {
        a_mat[p][p] += reg;
        for q in 0..p {
            a_mat[p][q] = a_mat[q][p];
        }
    }

    let Some(chol) = cholesky_spd(&a_mat, 1e-14) else {
        return loo_scalar_cv_1d(payoffs, score_col);
    };
    let a_inv = cholesky_invert(&chol);
    let c_hat = cholesky_solve(&chol, &b_vec);

    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let s = score_col[i];
        let w = s * s;
        let row_psi = &psi[i];
        let mut y_hat = 0.0;
        let mut quad = 0.0;
        for p in 0..r {
            y_hat += row_psi[p] * c_hat[p];
            let mut inv_p = 0.0;
            for q in 0..r {
                inv_p += a_inv[p][q] * row_psi[q];
            }
            quad += row_psi[p] * inv_p;
        }
        let h_i = w * quad;
        let one_minus_h = (1.0 - h_i).max(1e-12);
        let beta_minus_i = (y_hat - h_i * payoffs[i]) / one_minus_h;
        out.push((payoffs[i] - beta_minus_i) * s);
    }
    out
}

/// Applies exact `O(M)` leave-one-out control-variate variance reduction to
/// `d`-dimensional first-order zero-mean score vectors `S_i in R^d`.
pub fn apply_loo_control_variate_1st_order(
    states: &[Vec<f64>],
    payoffs: &[f64],
    scores: &[Vec<f64>],
    spatial_basis: bool,
) -> Result<Vec<Vec<f64>>, DiscontinuousDmlError> {
    let m = payoffs.len();
    if m < 2 {
        return Err(DiscontinuousDmlError::InsufficientSamples(format!(
            "leave-one-out LRM requires at least 2 samples, got {m}"
        )));
    }
    if states.len() != m || scores.len() != m {
        return Err(DiscontinuousDmlError::InvalidInput(
            "states, payoffs, and scores must have equal length".to_string(),
        ));
    }
    let d = scores[0].len();
    if d == 0
        || states.iter().any(|x| x.len() != d)
        || scores.iter().any(|s| s.len() != d)
        || payoffs.iter().any(|g| !g.is_finite())
        || states.iter().flatten().any(|x| !x.is_finite())
        || scores.iter().flatten().any(|s| !s.is_finite())
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "non-finite or dimension-mismatched LRM inputs".to_string(),
        ));
    }

    let mut cols = Vec::with_capacity(d);
    let mut s_col = vec![0.0; m];
    for j in 0..d {
        for (slot, row) in s_col.iter_mut().zip(scores.iter()) {
            *slot = row[j];
        }
        cols.push(loo_spatial_cv_1d(states, payoffs, &s_col, spatial_basis));
    }
    let mut out = vec![vec![0.0; d]; m];
    for i in 0..m {
        for j in 0..d {
            out[i][j] = cols[j][i];
        }
    }
    Ok(out)
}

/// Applies exact `O(M)` leave-one-out control-variate variance reduction to
/// symmetric second-order zero-mean Hessian score matrices `Q_i in R^{d x d}`.
pub fn apply_loo_control_variate_2nd_order(
    states: &[Vec<f64>],
    payoffs: &[f64],
    hess_scores: &[Vec<Vec<f64>>],
    spatial_basis: bool,
) -> Result<Vec<Vec<Vec<f64>>>, DiscontinuousDmlError> {
    let m = payoffs.len();
    if m < 2 {
        return Err(DiscontinuousDmlError::InsufficientSamples(format!(
            "leave-one-out Hessian LRM requires at least 2 samples, got {m}"
        )));
    }
    if states.len() != m || hess_scores.len() != m {
        return Err(DiscontinuousDmlError::InvalidInput(
            "states, payoffs, and Hessian scores must have equal length".to_string(),
        ));
    }
    let d = states[0].len();
    if d == 0
        || hess_scores
            .iter()
            .any(|h| h.len() != d || h.iter().any(|r| r.len() != d))
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "Hessian score dimensions must be d x d".to_string(),
        ));
    }

    let mut out = vec![vec![vec![0.0; d]; d]; m];
    let mut q_col = vec![0.0; m];
    for j in 0..d {
        for l in j..d {
            for i in 0..m {
                q_col[i] = 0.5 * (hess_scores[i][j][l] + hess_scores[i][l][j]);
            }
            let controlled = loo_spatial_cv_1d(states, payoffs, &q_col, spatial_basis);
            for i in 0..m {
                out[i][j][l] = controlled[i];
                out[i][l][j] = controlled[i];
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Closed-Form Terminal Transition Scores (1D & Multi-Asset BS and Bachelier)
// ============================================================================

fn scaled_covariance_inverse_from_factor(
    l_corr: &[Vec<f64>],
    vols: &[f64],
    maturity: f64,
) -> Vec<Vec<f64>> {
    let mut omega_inv = cholesky_invert(l_corr);
    for (row, &v) in omega_inv.iter_mut().zip(vols) {
        for (entry, &w) in row.iter_mut().zip(vols) {
            *entry /= v * w * maturity;
        }
    }
    omega_inv
}

fn scaled_covariance_inverse(
    correlation: &[Vec<f64>],
    vols: &[f64],
    maturity: f64,
) -> Result<Vec<Vec<f64>>, DiscontinuousDmlError> {
    let l_corr = validate_and_factor_correlation(correlation, vols.len())?;
    Ok(scaled_covariance_inverse_from_factor(
        &l_corr, vols, maturity,
    ))
}

/// Evaluates the exact first-order score `\nabla_{S_0} \log p_{BS}(S_T | S_0)`
/// and second-order score `\nabla^2_{S_0} \log p_{BS} + \nabla \log p_{BS} \nabla \log p_{BS}^T`
/// for `d`-asset correlated Black-Scholes geometric Brownian motion.
pub fn black_scholes_terminal_scores(
    spot: &[f64],
    terminal: &[f64],
    rate: f64,
    div_yields: &[f64],
    vols: &[f64],
    correlation: &[Vec<f64>],
    maturity: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), DiscontinuousDmlError> {
    let d = spot.len();
    if d == 0
        || terminal.len() != d
        || div_yields.len() != d
        || vols.len() != d
        || !rate.is_finite()
        || !maturity.is_finite()
        || maturity <= 0.0
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "invalid dimensions or non-positive maturity in Black-Scholes score".to_string(),
        ));
    }
    if spot.iter().any(|&s| !s.is_finite() || s <= 0.0)
        || terminal.iter().any(|&s| !s.is_finite() || s <= 0.0)
        || div_yields.iter().any(|&q| !q.is_finite())
        || vols.iter().any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "spots and volatilities must be finite and strictly positive".to_string(),
        ));
    }
    let omega_inv = scaled_covariance_inverse(correlation, vols, maturity)?;
    Ok(bs_scores_from_omega_inv(
        spot, terminal, rate, div_yields, vols, &omega_inv, maturity,
    ))
}

fn bs_scores_from_omega_inv(
    spot: &[f64],
    terminal: &[f64],
    rate: f64,
    div_yields: &[f64],
    vols: &[f64],
    omega_inv: &[Vec<f64>],
    maturity: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let d = spot.len();
    let mut w = vec![0.0; d];
    for j in 0..d {
        let drift = (rate - div_yields[j] - 0.5 * vols[j] * vols[j]) * maturity;
        w[j] = (terminal[j] / spot[j]).ln() - drift;
    }
    let mut score1 = vec![0.0; d];
    for j in 0..d {
        let mut u_j = 0.0;
        for l in 0..d {
            u_j += omega_inv[j][l] * w[l];
        }
        score1[j] = u_j / spot[j];
    }
    let mut score2 = vec![vec![0.0; d]; d];
    for j in 0..d {
        for l in 0..d {
            let mut val = score1[j] * score1[l] - omega_inv[j][l] / (spot[j] * spot[l]);
            if j == l {
                val -= score1[j] / spot[j];
            }
            score2[j][l] = val;
        }
    }
    (score1, score2)
}

/// Evaluates the exact first-order score `\nabla_{X_0} \log p_{Bach}(X_T | X_0)`
/// and second-order score `\nabla^2_{X_0} \log p_{Bach} + \nabla \log p_{Bach} \nabla \log p_{Bach}^T`
/// for `d`-asset correlated Bachelier Brownian motion.
pub fn bachelier_terminal_scores(
    spot: &[f64],
    terminal: &[f64],
    drifts: &[f64],
    vols: &[f64],
    correlation: &[Vec<f64>],
    maturity: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), DiscontinuousDmlError> {
    let d = spot.len();
    if d == 0
        || terminal.len() != d
        || drifts.len() != d
        || vols.len() != d
        || !maturity.is_finite()
        || maturity <= 0.0
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "invalid dimensions or non-positive maturity in Bachelier score".to_string(),
        ));
    }
    if spot.iter().any(|&x| !x.is_finite())
        || terminal.iter().any(|&x| !x.is_finite())
        || drifts.iter().any(|&m| !m.is_finite())
        || vols.iter().any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "Bachelier spots/drifts must be finite and volatilities strictly positive".to_string(),
        ));
    }
    let omega_inv = scaled_covariance_inverse(correlation, vols, maturity)?;
    Ok(bachelier_scores_from_omega_inv(
        spot, terminal, drifts, &omega_inv, maturity,
    ))
}

fn bachelier_scores_from_omega_inv(
    spot: &[f64],
    terminal: &[f64],
    drifts: &[f64],
    omega_inv: &[Vec<f64>],
    maturity: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let d = spot.len();
    let mut w = vec![0.0; d];
    for j in 0..d {
        w[j] = terminal[j] - spot[j] - drifts[j] * maturity;
    }
    let mut score1 = vec![0.0; d];
    for j in 0..d {
        let mut s = 0.0;
        for l in 0..d {
            s += omega_inv[j][l] * w[l];
        }
        score1[j] = s;
    }
    let mut score2 = vec![vec![0.0; d]; d];
    for j in 0..d {
        for l in 0..d {
            score2[j][l] = score1[j] * score1[l] - omega_inv[j][l];
        }
    }
    (score1, score2)
}

/// Exact analytical Black-Scholes cash-or-nothing digital call price, Delta, and Gamma.
pub fn black_scholes_digital_call_analytical(
    spot: f64,
    strike: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    maturity: f64,
) -> Result<(f64, f64, f64), DiscontinuousDmlError> {
    if !spot.is_finite()
        || spot <= 0.0
        || !strike.is_finite()
        || strike <= 0.0
        || !rate.is_finite()
        || !div_yield.is_finite()
        || !vol.is_finite()
        || vol <= 0.0
        || !maturity.is_finite()
        || maturity <= 0.0
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "Black-Scholes analytical digital requires positive spot, strike, vol, maturity"
                .to_string(),
        ));
    }
    let df = (-rate * maturity).exp();
    let vol_sqrt_t = vol * maturity.sqrt();
    let d2 = ((spot / strike).ln() + (rate - div_yield - 0.5 * vol * vol) * maturity) / vol_sqrt_t;
    let d1 = d2 + vol_sqrt_t;
    let price = df * d2.norm_cdf();
    let pdf = d2.norm_pdf();
    let delta = df * pdf / (spot * vol_sqrt_t);
    let gamma = -df * pdf * d1 / (spot * spot * vol * vol * maturity);
    Ok((price, delta, gamma))
}

/// Configuration for terminal `ControlVariateLrm` dataset generation in `R^d`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiAssetTerminalSpec {
    /// Underlying terminal transition law (`BlackScholes` or `Bachelier`).
    pub law: TerminalDiffusionLaw,
    /// Lower bounds of initial spot domain `S_0 in [spot_lower, spot_upper]`.
    pub spot_lower: Vec<f64>,
    /// Upper bounds of initial spot domain (`spot_lower == spot_upper` fixes `S_0`).
    pub spot_upper: Vec<f64>,
    /// Risk-free discount rate `r`.
    pub rate: f64,
    /// Asset dividend yields `q_j` (for BS) or drift rates `\mu_j` (for Bachelier).
    pub div_yields: Vec<f64>,
    /// Asset volatilities `\sigma_j > 0`.
    pub vols: Vec<f64>,
    /// `d x d` SPD correlation matrix.
    pub correlation: Vec<Vec<f64>>,
    /// Time to maturity `T > 0`.
    pub maturity: f64,
    /// Discontinuous or smooth terminal payoff specification.
    pub payoff: DiscontinuousPayoffKind,
    /// Number of Monte Carlo state samples `M >= 2`.
    pub n_samples: usize,
    /// If `true`, pairs each state sample `i` with an antithetic Gaussian draw `(-Z_i)`
    /// before applying leave-one-out control variates across samples.
    pub antithetic_subpaths: bool,
    /// Deterministic Philox seed.
    pub seed: u64,
}

/// Generates a [`DiscontinuousTrainingDataset`] using `ControlVariateLrm`
/// (first- and second-order LRM scores with `O(M)` leave-one-out control variates).
pub fn generate_terminal_lrm_dataset(
    spec: &MultiAssetTerminalSpec,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    let d = spec.spot_lower.len();
    if d == 0
        || spec.spot_upper.len() != d
        || spec.div_yields.len() != d
        || spec.vols.len() != d
        || !spec.rate.is_finite()
        || !spec.maturity.is_finite()
        || spec.maturity <= 0.0
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "invalid terminal LRM specification dimensions or maturity".to_string(),
        ));
    }
    let m = spec.n_samples;
    if m < 2 {
        return Err(DiscontinuousDmlError::InsufficientSamples(format!(
            "n_samples must be >= 2, got {m}"
        )));
    }
    // Reserve separate Philox blocks for states and both shock vectors.
    // Retain the seeded offsets 0, 16, 32 through 64 assets.
    let stride = d.div_ceil(4).max(16);
    if stride > u32::MAX as usize / 3
        || m.checked_mul(d).is_none_or(|rows| {
            rows > isize::MAX as usize / size_of::<Vec<f64>>()
                || rows > isize::MAX as usize / size_of::<f64>() / d
        })
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "terminal sample shape exceeds storage or random counter range".into(),
        ));
    }
    let stride = stride as u32;
    for j in 0..d {
        if !spec.spot_lower[j].is_finite()
            || !spec.spot_upper[j].is_finite()
            || spec.spot_lower[j] > spec.spot_upper[j]
            || (spec.law == TerminalDiffusionLaw::BlackScholes && spec.spot_lower[j] <= 0.0)
            || !spec.div_yields[j].is_finite()
            || !spec.vols[j].is_finite()
            || spec.vols[j] <= 0.0
        {
            return Err(DiscontinuousDmlError::InvalidInput(format!(
                "invalid spot bounds or volatility for asset {j}"
            )));
        }
    }
    spec.payoff.validate(d)?;
    let l_corr = validate_and_factor_correlation(&spec.correlation, d)?;
    let omega_inv = scaled_covariance_inverse_from_factor(&l_corr, &spec.vols, spec.maturity);

    let df = (-spec.rate * spec.maturity).exp();
    let sqrt_t = spec.maturity.sqrt();
    let rng = PhiloxRng::new(spec.seed);

    let mut states = Vec::with_capacity(m);
    let mut payoffs = Vec::with_capacity(m);
    let mut raw_s1 = Vec::with_capacity(m);
    let mut raw_s2 = Vec::with_capacity(m);
    let mut pair_c2 = Vec::with_capacity(if spec.antithetic_subpaths { m } else { 0 });
    let mut unctrl_d = Vec::with_capacity(m);
    let mut unctrl_g = Vec::with_capacity(m);
    let mut naive_pw = Vec::with_capacity(m);

    let mut draws = vec![0.0; d];
    let mut corr_z = vec![0.0; d];
    let mut x_term = vec![0.0; d];

    for i in 0..m {
        draw_uniforms(&rng, i as u64, 0, d, &mut draws);
        let x0: Vec<f64> = (0..d)
            .map(|j| spec.spot_lower[j] + draws[j] * (spec.spot_upper[j] - spec.spot_lower[j]))
            .collect();

        let mut draw_correlated = |step, shock: &mut [f64]| {
            draw_normals(&rng, i as u64, step, d, &mut draws);
            for j in 0..d {
                let mut s = 0.0;
                for k in 0..=j {
                    s += l_corr[j][k] * draws[k];
                }
                shock[j] = s;
            }
        };

        let eval_draw = |sign: f64,
                         shock: &[f64],
                         x_out: &mut [f64]|
         -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
            match spec.law {
                TerminalDiffusionLaw::BlackScholes => {
                    for j in 0..d {
                        let drift =
                            (spec.rate - spec.div_yields[j] - 0.5 * spec.vols[j] * spec.vols[j])
                                * spec.maturity;
                        x_out[j] = x0[j] * (drift + spec.vols[j] * sqrt_t * sign * shock[j]).exp();
                    }
                    let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(x_out);
                    let g = df * raw_pay;
                    let pw: Vec<f64> = (0..d)
                        .map(|j| df * pw_grad[j] * (x_out[j] / x0[j]))
                        .collect();
                    let (s1, s2) = bs_scores_from_omega_inv(
                        &x0,
                        x_out,
                        spec.rate,
                        &spec.div_yields,
                        &spec.vols,
                        &omega_inv,
                        spec.maturity,
                    );
                    (g, pw, s1, s2)
                }
                TerminalDiffusionLaw::Bachelier => {
                    for j in 0..d {
                        x_out[j] = x0[j]
                            + spec.div_yields[j] * spec.maturity
                            + spec.vols[j] * sqrt_t * sign * shock[j];
                    }
                    let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(x_out);
                    let g = df * raw_pay;
                    let pw: Vec<f64> = pw_grad.into_iter().map(|v| df * v).collect();
                    let (s1, s2) = bachelier_scores_from_omega_inv(
                        &x0,
                        x_out,
                        &spec.div_yields,
                        &omega_inv,
                        spec.maturity,
                    );
                    (g, pw, s1, s2)
                }
            }
        };

        draw_correlated(stride, &mut corr_z);
        let (g_pos, pw_pos, s1_pos, s2_pos) = eval_draw(1.0, &corr_z, &mut x_term);
        // Uncontrolled single-draw baseline always records the primary +Z_i draw
        // for direct apples-to-apples comparison against single-draw LRM.
        unctrl_d.push(s1_pos.iter().map(|&s| g_pos * s).collect());
        unctrl_g.push(
            s2_pos
                .iter()
                .map(|row| row.iter().map(|&q| g_pos * q).collect())
                .collect(),
        );

        if spec.antithetic_subpaths {
            let (g_neg, pw_neg, s1_neg, s2_neg) = eval_draw(-1.0, &corr_z, &mut x_term);
            draw_correlated(2 * stride, &mut corr_z);
            let (g_pos2, pw_pos2, s1_pos2, s2_pos2) = eval_draw(1.0, &corr_z, &mut x_term);
            let (g_neg2, pw_neg2, s1_neg2, s2_neg2) = eval_draw(-1.0, &corr_z, &mut x_term);

            let g_avg = 0.25 * (g_pos + g_neg + g_pos2 + g_neg2);
            let pw_avg: Vec<f64> = (0..d)
                .map(|j| 0.25 * (pw_pos[j] + pw_neg[j] + pw_pos2[j] + pw_neg2[j]))
                .collect();
            payoffs.push(g_avg);
            naive_pw.push(pw_avg);
            raw_s1.push(
                (0..d)
                    .map(|j| {
                        0.25 * (g_pos * s1_pos[j]
                            + g_neg * s1_neg[j]
                            + g_pos2 * s1_pos2[j]
                            + g_neg2 * s1_neg2[j])
                    })
                    .collect(),
            );
            raw_s2.push(
                (0..d)
                    .map(|j| {
                        (0..d)
                            .map(|l| {
                                0.25 * (g_pos * s2_pos[j][l]
                                    + g_neg * s2_neg[j][l]
                                    + g_pos2 * s2_pos2[j][l]
                                    + g_neg2 * s2_neg2[j][l])
                            })
                            .collect()
                    })
                    .collect(),
            );
            pair_c2.push(
                (0..d)
                    .map(|j| {
                        (0..d)
                            .map(|l| {
                                0.25 * (s2_pos[j][l] + s2_neg[j][l] + s2_pos2[j][l] + s2_neg2[j][l])
                            })
                            .collect::<Vec<f64>>()
                    })
                    .collect::<Vec<Vec<f64>>>(),
            );
            states.push(x0);
        } else {
            payoffs.push(g_pos);
            naive_pw.push(pw_pos);
            raw_s1.push(s1_pos);
            raw_s2.push(s2_pos);
            states.push(x0);
        }
    }

    let (delta_labels, gamma_labels) = if spec.antithetic_subpaths {
        // First-order antithetic scores satisfy S_+ + S_- = 0 identically; for second-order
        // scores we also subtract the LOO baseline along the zero-mean pair score 0.5*(Q_+ + Q_-).
        let mut s2_ctrl = raw_s2;
        for j in 0..d {
            for l in j..d {
                let y_col: Vec<f64> = (0..m).map(|i| s2_ctrl[i][j][l]).collect();
                let c_col: Vec<f64> = (0..m).map(|i| pair_c2[i][j][l]).collect();
                let adj = loo_general_cv_1d(&states, &y_col, &c_col);
                for i in 0..m {
                    s2_ctrl[i][j][l] = adj[i];
                    s2_ctrl[i][l][j] = adj[i];
                }
            }
        }
        (raw_s1, s2_ctrl)
    } else {
        let d_lbl = apply_loo_control_variate_1st_order(&states, &payoffs, &raw_s1, true)?;
        let g_lbl = apply_loo_control_variate_2nd_order(&states, &payoffs, &raw_s2, true)?;
        (d_lbl, g_lbl)
    };

    Ok(DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    })
}

// ============================================================================
// Discrete Barrier First-Step LRM vs Naive Full-Grid LRM
// ============================================================================

/// Specification for discrete `m`-step knock-out barrier option LRM label generation.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteBarrierLrmSpec {
    /// Lower bound of initial spot `S_0`.
    pub spot_lower: f64,
    /// Upper bound of initial spot `S_0` (`spot_lower == spot_upper` fixes `S_0`).
    pub spot_upper: f64,
    /// Terminal strike `K > 0`.
    pub strike: f64,
    /// Knock-out barrier level `B > 0`.
    pub barrier: f64,
    /// `true` for down-and-out (`S_{t_k} > B`), `false` for up-and-out (`S_{t_k} < B`).
    pub is_down_and_out: bool,
    /// `true` for digital knock-out `1_{S_T > K}`, `false` for call knock-out `(S_T - K)^+`.
    pub is_digital: bool,
    /// Risk-free rate `r`.
    pub rate: f64,
    /// Dividend yield `q`.
    pub div_yield: f64,
    /// Black-Scholes volatility `\sigma > 0`.
    pub vol: f64,
    /// Strictly increasing barrier monitoring times `0 < t_1 < t_2 < ... < t_m`.
    pub monitoring_times: Vec<f64>,
    /// Number of Monte Carlo samples `M >= 2`.
    pub n_samples: usize,
    /// Deterministic Philox seed.
    pub seed: u64,
}

impl DiscreteBarrierLrmSpec {
    fn validate(&self) -> Result<(), DiscontinuousDmlError> {
        if !self.spot_lower.is_finite()
            || !self.spot_upper.is_finite()
            || self.spot_lower <= 0.0
            || self.spot_lower > self.spot_upper
            || !self.strike.is_finite()
            || self.strike <= 0.0
            || !self.barrier.is_finite()
            || self.barrier <= 0.0
            || !self.rate.is_finite()
            || !self.div_yield.is_finite()
            || !self.vol.is_finite()
            || self.vol <= 0.0
        {
            return Err(DiscontinuousDmlError::InvalidInput(
                "invalid spot, strike, barrier, or volatility in DiscreteBarrierLrmSpec"
                    .to_string(),
            ));
        }
        if self.n_samples < 2 {
            return Err(DiscontinuousDmlError::InsufficientSamples(format!(
                "DiscreteBarrierLrmSpec requires >= 2 samples, got {}",
                self.n_samples
            )));
        }
        if self.monitoring_times.is_empty() {
            return Err(DiscontinuousDmlError::InvalidInput(
                "monitoring_times must be non-empty".to_string(),
            ));
        }
        let mut prev = 0.0;
        for &t in &self.monitoring_times {
            if !t.is_finite() || t <= prev {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "monitoring_times must be finite and strictly increasing from 0".to_string(),
                ));
            }
            prev = t;
        }
        Ok(())
    }
}

fn simulate_barrier_lrm_dataset(
    spec: &DiscreteBarrierLrmSpec,
    dts: &[f64],
    is_monitor: &[bool],
    compute_naive_pw: bool,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    let m_samples = spec.n_samples;
    let n_steps = dts.len();
    let maturity = *spec.monitoring_times.last().unwrap_or(&1.0);
    let df = (-spec.rate * maturity).exp();
    let mu_rate = spec.rate - spec.div_yield - 0.5 * spec.vol * spec.vol;
    let rng = PhiloxRng::new(spec.seed);
    let dt1 = dts[0];
    let sqrt_dt1 = dt1.sqrt();

    let mut states = Vec::with_capacity(m_samples);
    let mut payoffs = Vec::with_capacity(m_samples);
    let mut s1_vec = Vec::with_capacity(m_samples);
    let mut s2_vec = Vec::with_capacity(m_samples);
    let mut unctrl_d = Vec::with_capacity(m_samples);
    let mut unctrl_g = Vec::with_capacity(m_samples);
    let mut naive_pw = Vec::with_capacity(m_samples);

    let mut z_steps = vec![0.0; n_steps];
    for i in 0..m_samples {
        let u0 = rng.uniform4(i as u64, 0)[0];
        let s0 = spec.spot_lower + u0 * (spec.spot_upper - spec.spot_lower);
        draw_normals(&rng, i as u64, 16, n_steps, &mut z_steps);

        let mut s = s0;
        let mut alive = true;
        for k in 0..n_steps {
            let dt = dts[k];
            s *= (mu_rate * dt + spec.vol * dt.sqrt() * z_steps[k]).exp();
            if is_monitor[k] {
                if spec.is_down_and_out {
                    if s <= spec.barrier {
                        alive = false;
                    }
                } else if s >= spec.barrier {
                    alive = false;
                }
            }
        }
        let g = if alive {
            if spec.is_digital {
                if s > spec.strike { df } else { 0.0 }
            } else {
                df * (s - spec.strike).max(0.0)
            }
        } else {
            0.0
        };
        let pw = if compute_naive_pw && alive && !spec.is_digital && s > spec.strike {
            df * (s / s0)
        } else {
            0.0
        };

        let z1 = z_steps[0];
        let score1 = z1 / (s0 * spec.vol * sqrt_dt1);
        let score2 =
            (z1 * z1 - 1.0 - spec.vol * sqrt_dt1 * z1) / (s0 * s0 * spec.vol * spec.vol * dt1);

        states.push(vec![s0]);
        payoffs.push(g);
        s1_vec.push(vec![score1]);
        s2_vec.push(vec![vec![score2]]);
        unctrl_d.push(vec![g * score1]);
        unctrl_g.push(vec![vec![g * score2]]);
        naive_pw.push(vec![pw]);
    }

    let delta_labels = apply_loo_control_variate_1st_order(&states, &payoffs, &s1_vec, true)?;
    let gamma_labels = apply_loo_control_variate_2nd_order(&states, &payoffs, &s2_vec, true)?;

    Ok(DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    })
}

/// Generates unbiased first- and second-order differential labels for a discrete
/// `m`-step barrier option using `FirstStepBarrierLrm` (differentiating ONLY the
/// first transition `p(X_{t_1} | X_0)` while freezing future increments `Z_2..Z_m`),
/// achieving `O(1)` variance independent of the number of barrier steps `m` on `[t_1, T]`.
pub fn generate_first_step_barrier_lrm_dataset(
    spec: &DiscreteBarrierLrmSpec,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    spec.validate()?;
    let m_steps = spec.monitoring_times.len();
    let mut dts = Vec::with_capacity(m_steps);
    let mut prev_t = 0.0;
    for &t in &spec.monitoring_times {
        dts.push(t - prev_t);
        prev_t = t;
    }
    let is_monitor = vec![true; m_steps];
    simulate_barrier_lrm_dataset(spec, &dts, &is_monitor, true)
}

/// Naive uniform-substep LRM baseline for a discrete barrier option: evolves `n_grid_steps`
/// equal substeps of length `\delta t = T / n_grid_steps` from `t = 0` without collapsing
/// the pre-barrier transition `[0, t_1]`, causing LRM score variance to grow linearly
/// `O(n_grid_steps) = O(m)` as monitoring frequency increases.
pub fn generate_naive_substep_barrier_lrm_dataset(
    spec: &DiscreteBarrierLrmSpec,
    n_grid_steps: usize,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    spec.validate()?;
    if n_grid_steps < spec.monitoring_times.len() || n_grid_steps == 0 {
        return Err(DiscontinuousDmlError::InvalidInput(
            "n_grid_steps must be >= monitoring_times.len()".to_string(),
        ));
    }
    let maturity = *spec.monitoring_times.last().unwrap_or(&1.0);
    let dt = maturity / (n_grid_steps as f64);
    let dts = vec![dt; n_grid_steps];
    // Map each monitoring time to its nearest grid step index 1..=n_grid_steps.
    let mut is_monitor = vec![false; n_grid_steps];
    for &t in &spec.monitoring_times {
        let idx = ((t / dt).round() as usize).clamp(1, n_grid_steps) - 1;
        is_monitor[idx] = true;
    }
    simulate_barrier_lrm_dataset(spec, &dts, &is_monitor, false)
}

// ============================================================================
// Euler Malliavin (CEV / LocalVol / Conditional Euler-Heston) & Hybrid PW-LR
// ============================================================================

/// Multi-step SDE dynamics for `MalliavinEulerLrm` and `HybridPwLr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EulerDiffusionModel {
    /// Constant Elasticity of Variance SDE `dX_t = (r - q) X_t dt + \sigma_0 X_t^\gamma dW_t`.
    Cev {
        /// Risk-free rate `r`.
        rate: f64,
        /// Dividend yield `q`.
        div_yield: f64,
        /// Scale parameter `\sigma_0 > 0`.
        sigma0: f64,
        /// Elasticity exponent `\gamma in (0, 1.5]`.
        cev_exponent: f64,
    },
    /// Smooth tanh local-volatility SDE `dX_t = (r - q) X_t dt + \sigma_{loc}(X_t) X_t dW_t`.
    LocalVolSkew {
        /// Risk-free rate `r`.
        rate: f64,
        /// Dividend yield `q`.
        div_yield: f64,
        /// Base volatility `\sigma_0 > 0`.
        base_vol: f64,
        /// Skew amplitude `|\alpha| < 0.9`.
        skew: f64,
        /// Reference spot `S_{ref} > 0`.
        ref_spot: f64,
    },
    /// Stochastic-volatility Heston model with full-truncation Euler variance and
    /// conditional Gaussian spot bridge score given `(v_0, ..., v_m)`.
    EulerHeston {
        /// Risk-free rate `r`.
        rate: f64,
        /// Dividend yield `q`.
        div_yield: f64,
        /// Initial variance `v_0 > 0`.
        v0: f64,
        /// Mean-reversion speed `\kappa > 0`.
        kappa: f64,
        /// Long-run variance `\theta > 0`.
        theta: f64,
        /// Vol-of-vol `\xi > 0`.
        xi: f64,
        /// Spot-variance correlation `\rho in (-1, 1)`.
        rho: f64,
    },
}

impl EulerDiffusionModel {
    fn rate(&self) -> f64 {
        match *self {
            Self::Cev { rate, .. }
            | Self::LocalVolSkew { rate, .. }
            | Self::EulerHeston { rate, .. } => rate,
        }
    }

    fn validate(&self) -> Result<(), DiscontinuousDmlError> {
        match *self {
            Self::Cev {
                rate,
                div_yield,
                sigma0,
                cev_exponent,
            } => {
                if !rate.is_finite()
                    || !div_yield.is_finite()
                    || !sigma0.is_finite()
                    || sigma0 <= 0.0
                    || !cev_exponent.is_finite()
                    || cev_exponent <= 0.0
                    || cev_exponent > 1.5
                {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "invalid CEV model parameters".to_string(),
                    ));
                }
            }
            Self::LocalVolSkew {
                rate,
                div_yield,
                base_vol,
                skew,
                ref_spot,
            } => {
                if !rate.is_finite()
                    || !div_yield.is_finite()
                    || !base_vol.is_finite()
                    || base_vol <= 0.0
                    || !skew.is_finite()
                    || skew.abs() >= 0.95
                    || !ref_spot.is_finite()
                    || ref_spot <= 0.0
                {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "invalid LocalVolSkew model parameters".to_string(),
                    ));
                }
            }
            Self::EulerHeston {
                rate,
                div_yield,
                v0,
                kappa,
                theta,
                xi,
                rho,
            } => {
                if !rate.is_finite()
                    || !div_yield.is_finite()
                    || !v0.is_finite()
                    || v0 <= 0.0
                    || !kappa.is_finite()
                    || kappa <= 0.0
                    || !theta.is_finite()
                    || theta <= 0.0
                    || !xi.is_finite()
                    || xi <= 0.0
                    || !rho.is_finite()
                    || rho.abs() >= 1.0
                {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "invalid EulerHeston parameters (require |rho| < 1 and positive v0, kappa, theta, xi)"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn drift_and_diff<T: Real>(&self, x: T) -> (T, T) {
        let x_pos = smooth_positive_floor(x, 1e-4);
        match *self {
            Self::Cev {
                rate,
                div_yield,
                sigma0,
                cev_exponent,
            } => {
                let mu = x_pos * (rate - div_yield);
                let sig = x_pos.powf(cev_exponent) * sigma0;
                (mu, sig)
            }
            Self::LocalVolSkew {
                rate,
                div_yield,
                base_vol,
                skew,
                ref_spot,
            } => {
                let mu = x_pos * (rate - div_yield);
                let shape = T::one() + ((x_pos - ref_spot) / ref_spot).tanh() * skew;
                let sig = x_pos * shape * base_vol;
                (mu, sig)
            }
            Self::EulerHeston {
                rate,
                div_yield,
                v0,
                ..
            } => (x_pos * (rate - div_yield), x_pos * v0.sqrt()),
        }
    }
}

#[inline]
fn smooth_positive_floor<T: Real>(x: T, floor: f64) -> T {
    // C^2 smooth floor: 0.5 * (x + floor + sqrt((x - floor)^2 + eps^2))
    let d = x - floor;
    let eps2 = 1e-12 * floor * floor;
    (x + floor + (d * d + eps2).sqrt()) * 0.5
}

/// Configuration for multi-step `MalliavinEulerLrm` and `HybridPwLr` dataset generation.
#[derive(Debug, Clone, PartialEq)]
pub struct EulerDiscontinuousSpec {
    /// SDE model (`Cev`, `LocalVolSkew`, or `EulerHeston`).
    pub model: EulerDiffusionModel,
    /// Discontinuous sensitivity mode (`MalliavinEulerLrm` or `HybridPwLr`).
    pub mode: DiscontinuousScoreMode,
    /// Lower bound of initial spot `X_0 > 0`.
    pub spot_lower: f64,
    /// Upper bound of initial spot `X_0 > 0` (`spot_lower == spot_upper` fixes `X_0`).
    pub spot_upper: f64,
    /// Single-asset terminal payoff (`DigitalCall`, `DigitalPut`, or `VanillaCall`).
    pub payoff: DiscontinuousPayoffKind,
    /// Option maturity `T > 0`.
    pub maturity: f64,
    /// Number of Euler discretization steps `m >= 2`.
    pub n_steps: usize,
    /// Localization exponent `p >= 0` for BEL weights `a_k proportional to ((k + 1)/m)^p`
    /// (`0.0` gives standard uniform `a_k = 1 / T`).
    pub localization_power: f64,
    /// Number of Monte Carlo paths `M >= 2`.
    pub n_samples: usize,
    /// Deterministic Philox seed.
    pub seed: u64,
}

/// Generates an unbiased [`DiscontinuousTrainingDataset`] under multi-step SDE
/// discretization via either `MalliavinEulerLrm` (localized Bismut-Elworthy-Li
/// tangent Malliavin weights / conditional Euler-Heston Gaussian bridge scores)
/// or `HybridPwLr` (Vibrato conditional last-step analytical smoothing chained
/// with pathwise first and second derivatives through steps `0..m-1`).
pub fn generate_euler_discontinuous_dataset(
    spec: &EulerDiscontinuousSpec,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    spec.model.validate()?;
    spec.payoff.validate(1)?;
    match spec.payoff {
        DiscontinuousPayoffKind::DigitalCall { .. }
        | DiscontinuousPayoffKind::DigitalPut { .. }
        | DiscontinuousPayoffKind::VanillaCall { .. } => {}
        _ => {
            return Err(DiscontinuousDmlError::InvalidInput(
                "EulerDiscontinuousSpec requires a 1D terminal payoff".to_string(),
            ));
        }
    }
    if !spec.spot_lower.is_finite()
        || !spec.spot_upper.is_finite()
        || spec.spot_lower <= 0.0
        || spec.spot_lower > spec.spot_upper
        || !spec.maturity.is_finite()
        || spec.maturity <= 0.0
        || spec.n_steps < 2
        || !spec.localization_power.is_finite()
        || spec.localization_power < 0.0
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "invalid spot range, maturity, step count (require >= 2), or localization_power"
                .to_string(),
        ));
    }
    if spec.n_samples < 2 {
        return Err(DiscontinuousDmlError::InsufficientSamples(format!(
            "EulerDiscontinuousSpec requires >= 2 samples, got {}",
            spec.n_samples
        )));
    }

    match spec.mode {
        DiscontinuousScoreMode::MalliavinEulerLrm => generate_malliavin_euler_dataset(spec),
        DiscontinuousScoreMode::HybridPwLr => generate_hybrid_pw_lr_dataset(spec),
        _ => Err(DiscontinuousDmlError::InvalidInput(
            "EulerDiscontinuousSpec mode must be MalliavinEulerLrm or HybridPwLr".to_string(),
        )),
    }
}

fn build_localized_weights(n_steps: usize, maturity: f64, power: f64) -> Vec<f64> {
    let dt = maturity / (n_steps as f64);
    let raw: Vec<f64> = (0..n_steps)
        .map(|k| (((k + 1) as f64) / (n_steps as f64)).powf(power))
        .collect();
    let integral: f64 = raw.iter().sum::<f64>() * dt;
    raw.into_iter().map(|w| w / integral).collect()
}

fn generate_malliavin_euler_dataset(
    spec: &EulerDiscontinuousSpec,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    let m_samples = spec.n_samples;
    let n_steps = spec.n_steps;
    let dt = spec.maturity / (n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let rate = spec.model.rate();
    let df = (-rate * spec.maturity).exp();
    let rng = PhiloxRng::new(spec.seed);

    let mut states = Vec::with_capacity(m_samples);
    let mut payoffs = Vec::with_capacity(m_samples);
    let mut s1_vec = Vec::with_capacity(m_samples);
    let mut s2_vec = Vec::with_capacity(m_samples);
    let mut unctrl_d = Vec::with_capacity(m_samples);
    let mut unctrl_g = Vec::with_capacity(m_samples);
    let mut naive_pw = Vec::with_capacity(m_samples);

    if let EulerDiffusionModel::EulerHeston {
        rate,
        div_yield,
        v0,
        kappa,
        theta,
        xi,
        rho,
    } = spec.model
    {
        let rho_perp = (1.0 - rho * rho).sqrt();
        let mut zv = vec![0.0; n_steps];
        let mut zp = vec![0.0; n_steps];
        for i in 0..m_samples {
            let u0 = rng.uniform4(i as u64, 0)[0];
            let s0 = spec.spot_lower + u0 * (spec.spot_upper - spec.spot_lower);
            draw_normals(&rng, i as u64, 16, n_steps, &mut zv);
            draw_normals(&rng, i as u64, 16 + n_steps as u32, n_steps, &mut zp);

            let mut v = v0;
            let mut mu_cond = 0.0;
            let mut var_perp_sum = 0.0;
            let mut stoch_perp = 0.0;
            for k in 0..n_steps {
                let v_pos = v.max(1e-10);
                let sv = v_pos.sqrt();
                let dw_v = sqrt_dt * zv[k];
                let dw_p = sqrt_dt * zp[k];
                mu_cond += (rate - div_yield - 0.5 * v_pos) * dt + rho * sv * dw_v;
                var_perp_sum += (1.0 - rho * rho) * v_pos * dt;
                stoch_perp += rho_perp * sv * dw_p;
                v += kappa * (theta - v_pos) * dt + xi * sv * dw_v;
            }
            let sigma_cond = var_perp_sum.max(1e-14).sqrt();
            let z_bridge = stoch_perp / sigma_cond;
            let s_t = s0 * (mu_cond + stoch_perp).exp();

            let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(&[s_t]);
            let g = df * raw_pay;
            let pw = df * pw_grad[0] * (s_t / s0);
            let score1 = z_bridge / (s0 * sigma_cond);
            let score2 = (z_bridge * z_bridge - 1.0 - sigma_cond * z_bridge)
                / (s0 * s0 * sigma_cond * sigma_cond);

            states.push(vec![s0]);
            payoffs.push(g);
            s1_vec.push(vec![score1]);
            s2_vec.push(vec![vec![score2]]);
            unctrl_d.push(vec![g * score1]);
            unctrl_g.push(vec![vec![g * score2]]);
            naive_pw.push(vec![pw]);
        }
    } else {
        // General 1D SDE: localized BEL tangent Malliavin weight + split-horizon BEL Gamma!
        let a_full = build_localized_weights(n_steps, spec.maturity, spec.localization_power);
        let half = (n_steps / 2).max(1);
        let t1 = (half as f64) * dt;
        let t2 = ((n_steps - half) as f64) * dt;
        let a_first = build_localized_weights(half, t1, spec.localization_power);
        let a_second = build_localized_weights(n_steps - half, t2, spec.localization_power);

        let mut z_steps = vec![0.0; n_steps];
        for i in 0..m_samples {
            let u0 = rng.uniform4(i as u64, 0)[0];
            let s0 = spec.spot_lower + u0 * (spec.spot_upper - spec.spot_lower);
            draw_normals(&rng, i as u64, 16, n_steps, &mut z_steps);

            // Propagate Dual<1> wrt X_0 across [0, T] to obtain exact tangent Y_k = dX_k/dX_0
            // and d(\pi_{[0, T_1]}) / dX_0 simultaneously!
            let mut x_d = Dual::<1>::variable(s0, 0);
            let mut pi_full = 0.0;
            let mut pi_first_dual = Dual::<1>::zero();

            for k in 0..half {
                let dw = sqrt_dt * z_steps[k];
                let (mu_d, sig_d) = spec.model.drift_and_diff(x_d);
                let y_k = Dual::<1> {
                    val: x_d.d[0],
                    d: [0.0], // Wait: we need dY_k / dX_0 for d(\pi_{[0, T_1]})/dX_0 -> use Dual2<1>!
                };
                let _ = y_k;
                pi_full += a_full[k] * (x_d.d[0] / sig_d.val) * dw;
                x_d = x_d + mu_d * dt + sig_d * dw;
                let _ = &mut pi_first_dual;
            }

            // Re-run [0, half) with Dual2<1> so Y_k = x.d1[0] and dY_k/dX_0 = x.d2[0][0] are exact!
            let mut x2 = Dual2::<1>::variable(s0, 0);
            let mut pi_first_val = 0.0;
            let mut dpi_first_dx0 = 0.0;
            for k in 0..half {
                let dw = sqrt_dt * z_steps[k];
                let (mu2, sig2) = spec.model.drift_and_diff(x2);
                let y_k = x2.d1[0];
                let dy_k = x2.d2[0][0];
                let sig_val = sig2.val;
                let dsig_dx0 = sig2.d1[0];
                // eta_k = Y_k / sig(X_k), d(eta_k)/dX_0 = (dy_k * sig - y_k * dsig_dx0) / sig^2
                let eta_k = y_k / sig_val;
                let deta_k = (dy_k * sig_val - y_k * dsig_dx0) / (sig_val * sig_val);
                pi_first_val += a_first[k] * eta_k * dw;
                dpi_first_dx0 += a_first[k] * deta_k * dw;
                x2 = x2 + mu2 * dt + sig2 * dw;
            }
            let x_mid = x2.val;
            let y_mid = x2.d1[0];

            // Propagate [half, n_steps) with Dual<1> seeded at X_{T_1} = x_mid (Y^{mid}_half = 1),
            // while total tangent wrt X_0 is Y_k = y_mid * Y^{mid}_k!
            let mut x_sec = Dual::<1>::variable(x_mid, 0);
            let mut pi_second_val = 0.0;
            for k in half..n_steps {
                let dw = sqrt_dt * z_steps[k];
                let (mu_s, sig_s) = spec.model.drift_and_diff(x_sec);
                let y_rel = x_sec.d[0];
                let y_total = y_mid * y_rel;
                pi_full += a_full[k] * (y_total / sig_s.val) * dw;
                pi_second_val += a_second[k - half] * (y_rel / sig_s.val) * dw;
                x_sec = x_sec + mu_s * dt + sig_s * dw;
            }

            let s_t = x_sec.val;
            let y_end = y_mid * x_sec.d[0];
            let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(&[s_t]);
            let g = df * raw_pay;
            let pw = df * pw_grad[0] * y_end;
            let score2 = pi_first_val * y_mid * pi_second_val + dpi_first_dx0;

            states.push(vec![s0]);
            payoffs.push(g);
            s1_vec.push(vec![pi_full]);
            s2_vec.push(vec![vec![score2]]);
            unctrl_d.push(vec![g * pi_full]);
            unctrl_g.push(vec![vec![g * score2]]);
            naive_pw.push(vec![pw]);
        }
    }

    let delta_labels = apply_loo_control_variate_1st_order(&states, &payoffs, &s1_vec, true)?;
    let gamma_labels = apply_loo_control_variate_2nd_order(&states, &payoffs, &s2_vec, true)?;

    Ok(DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    })
}

fn conditional_gaussian_step_payoff<T: Real>(
    mean_t: T,
    std_t: T,
    df: f64,
    payoff: &DiscontinuousPayoffKind,
) -> T {
    let std_safe = std_t.max_val(T::from_f64(1e-12));
    match *payoff {
        DiscontinuousPayoffKind::DigitalCall { strike } => {
            let d = (mean_t - strike) / std_safe;
            d.norm_cdf() * df
        }
        DiscontinuousPayoffKind::DigitalPut { strike } => {
            let d = (T::from_f64(strike) - mean_t) / std_safe;
            d.norm_cdf() * df
        }
        DiscontinuousPayoffKind::VanillaCall { strike } => {
            let diff = mean_t - strike;
            let d = diff / std_safe;
            (diff * d.norm_cdf() + std_safe * d.norm_pdf()) * df
        }
        _ => T::zero(),
    }
}

fn conditional_lognormal_step_payoff<T: Real>(
    log_mean: T,
    log_std: T,
    df: f64,
    payoff: &DiscontinuousPayoffKind,
) -> T {
    let std_safe = log_std.max_val(T::from_f64(1e-12));
    match *payoff {
        DiscontinuousPayoffKind::DigitalCall { strike } => {
            let d2 = (log_mean - strike.ln()) / std_safe;
            d2.norm_cdf() * df
        }
        DiscontinuousPayoffKind::DigitalPut { strike } => {
            let d2 = (T::from_f64(strike.ln()) - log_mean) / std_safe;
            d2.norm_cdf() * df
        }
        DiscontinuousPayoffKind::VanillaCall { strike } => {
            let forward = (log_mean + std_safe * std_safe * 0.5).exp();
            let d2 = (log_mean - strike.ln()) / std_safe;
            let d1 = d2 + std_safe;
            (forward * d1.norm_cdf() - d2.norm_cdf() * strike) * df
        }
        _ => T::zero(),
    }
}

fn generate_hybrid_pw_lr_dataset(
    spec: &EulerDiscontinuousSpec,
) -> Result<DiscontinuousTrainingDataset, DiscontinuousDmlError> {
    let m_samples = spec.n_samples;
    let n_steps = spec.n_steps;
    let dt = spec.maturity / (n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let rate = spec.model.rate();
    let df = (-rate * spec.maturity).exp();
    let rng = PhiloxRng::new(spec.seed);

    let mut states = Vec::with_capacity(m_samples);
    let mut payoffs = Vec::with_capacity(m_samples);
    let mut delta_labels = Vec::with_capacity(m_samples);
    let mut gamma_labels = Vec::with_capacity(m_samples);
    let mut unctrl_d = Vec::with_capacity(m_samples);
    let mut unctrl_g = Vec::with_capacity(m_samples);
    let mut naive_pw = Vec::with_capacity(m_samples);

    if let EulerDiffusionModel::EulerHeston {
        rate,
        div_yield,
        v0,
        kappa,
        theta,
        xi,
        rho,
    } = spec.model
    {
        let rho_perp = (1.0 - rho * rho).sqrt();
        let mut zv = vec![0.0; n_steps];
        let mut zp = vec![0.0; n_steps];
        for i in 0..m_samples {
            let u0 = rng.uniform4(i as u64, 0)[0];
            let s0 = spec.spot_lower + u0 * (spec.spot_upper - spec.spot_lower);
            draw_normals(&rng, i as u64, 16, n_steps, &mut zv);
            draw_normals(&rng, i as u64, 16 + n_steps as u32, n_steps, &mut zp);

            // Propagate steps 0..n_steps-1, then smooth final step [t_{m-1}, T] analytically!
            let mut s_prev = Dual2::<1>::variable(s0, 0);
            let mut v = v0;
            for k in 0..(n_steps - 1) {
                let v_pos = v.max(1e-10);
                let sv = v_pos.sqrt();
                let dw_v = sqrt_dt * zv[k];
                let dw_p = sqrt_dt * zp[k];
                let log_inc =
                    (rate - div_yield - 0.5 * v_pos) * dt + sv * (rho * dw_v + rho_perp * dw_p);
                s_prev = s_prev * log_inc.exp();
                v += kappa * (theta - v_pos) * dt + xi * sv * dw_v;
            }
            // Final step conditioned on (S_{t_{m-1}}, v_{m-1}, dW^{(v)}_{m-1}):
            let v_last = v.max(1e-10);
            let sv_last = v_last.sqrt();
            let dw_v_last = sqrt_dt * zv[n_steps - 1];
            let log_mean =
                s_prev.ln() + (rate - div_yield - 0.5 * v_last) * dt + rho * sv_last * dw_v_last;
            let log_std = Dual2::<1>::from_f64((rho_perp * sv_last * sqrt_dt).max(1e-12));
            let cond_val = conditional_lognormal_step_payoff(log_mean, log_std, df, &spec.payoff);

            let s_t = s_prev.val
                * ((rate - div_yield - 0.5 * v_last) * dt
                    + sv_last * (rho * dw_v_last + rho_perp * sqrt_dt * zp[n_steps - 1]))
                    .exp();
            let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(&[s_t]);
            let z_last = zp[n_steps - 1];
            let raw_lr = df * raw_pay * z_last / (s0 * (rho_perp * sv_last * sqrt_dt).max(1e-12));

            states.push(vec![s0]);
            payoffs.push(cond_val.val);
            delta_labels.push(vec![cond_val.d1[0]]);
            gamma_labels.push(vec![vec![cond_val.d2[0][0]]]);
            unctrl_d.push(vec![raw_lr]);
            unctrl_g.push(vec![vec![0.0]]);
            naive_pw.push(vec![df * pw_grad[0] * (s_t / s0)]);
        }
    } else {
        let mut z_steps = vec![0.0; n_steps];
        for i in 0..m_samples {
            let u0 = rng.uniform4(i as u64, 0)[0];
            let s0 = spec.spot_lower + u0 * (spec.spot_upper - spec.spot_lower);
            draw_normals(&rng, i as u64, 16, n_steps, &mut z_steps);

            // Propagate pathwise first & second variations Y_{m-1}, Y^{(2)}_{m-1} via Dual2<1>
            // through steps 0..n_steps-1, then apply exact Gaussian conditional expectation on step m-1!
            let mut x = Dual2::<1>::variable(s0, 0);
            for &zk in z_steps.iter().take(n_steps - 1) {
                let dw = sqrt_dt * zk;
                let (mu, sig) = spec.model.drift_and_diff(x);
                x = x + mu * dt + sig * dw;
            }
            let (mu_last, sig_last) = spec.model.drift_and_diff(x);
            let mean_t = x + mu_last * dt;
            let std_t = sig_last * sqrt_dt;
            let cond_jet = conditional_gaussian_step_payoff(mean_t, std_t, df, &spec.payoff);

            let s_t = mean_t.val + std_t.val * z_steps[n_steps - 1];
            let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(&[s_t]);
            let raw_lr = df * raw_pay * z_steps[n_steps - 1] / std_t.val.max(1e-12) * x.d1[0];

            states.push(vec![s0]);
            payoffs.push(cond_jet.val);
            delta_labels.push(vec![cond_jet.d1[0]]);
            gamma_labels.push(vec![vec![cond_jet.d2[0][0]]]);
            unctrl_d.push(vec![raw_lr]);
            unctrl_g.push(vec![vec![0.0]]);
            naive_pw.push(vec![df * pw_grad[0] * x.d1[0]]);
        }
    }

    Ok(DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    })
}

/// Evaluates common-random-number central finite-difference `(price, delta, gamma)`
/// under the exact Euler discretization of [`EulerDiscontinuousSpec`] at fixed `spot`.
#[allow(clippy::too_many_arguments)]
pub fn benchmark_euler_central_fd(
    model: &EulerDiffusionModel,
    payoff: &DiscontinuousPayoffKind,
    spot: f64,
    bump: f64,
    maturity: f64,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> Result<(f64, f64, f64), DiscontinuousDmlError> {
    model.validate()?;
    payoff.validate(1)?;
    if !spot.is_finite()
        || spot <= bump
        || !bump.is_finite()
        || bump <= 0.0
        || !maturity.is_finite()
        || maturity <= 0.0
        || n_steps < 2
        || n_paths < 2
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "invalid parameters in benchmark_euler_central_fd".to_string(),
        ));
    }

    // Use Vibrato last-step conditional expectation on the bumped CRN paths so
    // finite differences of discontinuous payoffs are smooth, unbiased wrt the
    // discretized process, and low-variance!
    let eval_at = |s_init: f64| -> Result<f64, DiscontinuousDmlError> {
        let ds = generate_hybrid_pw_lr_dataset(&EulerDiscontinuousSpec {
            model: *model,
            mode: DiscontinuousScoreMode::HybridPwLr,
            spot_lower: s_init,
            spot_upper: s_init,
            payoff: payoff.clone(),
            maturity,
            n_steps,
            localization_power: 0.0,
            n_samples: n_paths,
            seed,
        })?;
        Ok(ds.mean_payoff())
    };

    let v0 = eval_at(spot)?;
    let vp = eval_at(spot + bump)?;
    let vm = eval_at(spot - bump)?;
    let delta = (vp - vm) / (2.0 * bump);
    let gamma = (vp - 2.0 * v0 + vm) / (bump * bump);
    Ok((v0, delta, gamma))
}

// ============================================================================
// Analytical Tri-Objective SecondOrderTwinNet
// ============================================================================

/// Smooth `C^\infty` activation functions supporting exact up-to-third-order derivatives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothActivation {
    /// Softplus `\sigma(z) = \ln(1 + e^z)`.
    Softplus,
    /// Sigmoid Linear Unit `\sigma(z) = z / (1 + e^{-z})`.
    Silu,
    /// Hyperbolic tangent `\sigma(z) = \tanh(z)`.
    Tanh,
}

impl SmoothActivation {
    /// Evaluates `(\sigma(z), \sigma'(z), \sigma''(z), \sigma'''(z))` analytically in `f64`.
    #[inline]
    pub fn eval_jet3(self, z: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Softplus => {
                let s = stable_sigmoid_f64(z);
                let s1 = s * (1.0 - s);
                let s2 = s1 * (1.0 - 2.0 * s);
                let v = z.max(0.0) + (-z.abs()).exp().ln_1p();
                (v, s, s1, s2)
            }
            Self::Silu => {
                let s = stable_sigmoid_f64(z);
                let ds = s * (1.0 - s);
                let d2s = ds * (1.0 - 2.0 * s);
                let d3s = ds * (1.0 - 6.0 * s + 6.0 * s * s);
                let v = z * s;
                let d1 = s + z * ds;
                let d2 = 2.0 * ds + z * d2s;
                let d3 = 3.0 * d2s + z * d3s;
                (v, d1, d2, d3)
            }
            Self::Tanh => {
                let t = z.tanh();
                let u = 1.0 - t * t;
                let d2 = -2.0 * t * u;
                let d3 = -2.0 * u * (1.0 - 3.0 * t * t);
                (t, u, d2, d3)
            }
        }
    }

    /// Evaluates `(\sigma(z), \sigma'(z), \sigma''(z))` generically over `T: Real`
    /// while preserving all forward/reverse AD lanes.
    #[inline]
    pub fn eval_jet2_generic<T: Real>(self, z: T) -> (T, T, T) {
        match self {
            Self::Softplus => {
                let s = stable_sigmoid_real(z);
                let s1 = s * (T::one() - s);
                let v = if z.val() >= 0.0 {
                    z + (-z).exp().ln_1p()
                } else {
                    z.exp().ln_1p()
                };
                (v, s, s1)
            }
            Self::Silu => {
                let s = stable_sigmoid_real(z);
                let ds = s * (T::one() - s);
                let d2s = ds * (T::one() - s * 2.0);
                (z * s, s + z * ds, ds * 2.0 + z * d2s)
            }
            Self::Tanh => {
                let t = z.tanh();
                let u = T::one() - t * t;
                (t, u, u * t * (-2.0))
            }
        }
    }
}

#[inline]
fn stable_sigmoid_f64(z: f64) -> f64 {
    if z >= 0.0 {
        let ez = (-z).exp();
        1.0 / (1.0 + ez)
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn stable_sigmoid_real<T: Real>(z: T) -> T {
    if z.val() >= 0.0 {
        let ez = (-z).exp();
        T::one() / (T::one() + ez)
    } else {
        let ez = z.exp();
        ez / (T::one() + ez)
    }
}

/// Training hyperparameters for [`SecondOrderTwinNet`].
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderTwinNetConfig {
    /// Hidden-layer widths (e.g. `vec![24, 24]`).
    pub hidden_dims: Vec<usize>,
    /// Smooth activation function.
    pub activation: SmoothActivation,
    /// Loss weight `w_0 >= 0` on value MSE.
    pub w_value: f64,
    /// Loss weight `w_1 >= 0` on Delta MSE.
    pub w_delta: f64,
    /// Loss weight `w_2 >= 0` on Hessian/Gamma Frobenius MSE.
    pub w_gamma: f64,
    /// L2 ridge penalty `\rho >= 0` on network parameters.
    pub ridge: f64,
    /// Initial Adam learning rate.
    pub learning_rate: f64,
    /// Terminal cosine-annealed Adam learning rate.
    pub min_learning_rate: f64,
    /// Number of training epochs.
    pub epochs: usize,
    /// Mini-batch size (`0` or `>= M` uses full-batch updates).
    pub batch_size: usize,
    /// If `true`, normalizes differential loss weights by empirical standardized label
    /// second moments (Huge & Savine 2020) so high-variance LRM scores remain balanced.
    pub balance_label_scales: bool,
    /// Deterministic Philox seed for Xavier initialization and mini-batch shuffling.
    pub seed: u64,
}

impl Default for SecondOrderTwinNetConfig {
    fn default() -> Self {
        Self {
            hidden_dims: vec![24, 24],
            activation: SmoothActivation::Silu,
            w_value: 1.0,
            w_delta: 1.0,
            w_gamma: 0.5,
            ridge: 1e-6,
            learning_rate: 1e-2,
            min_learning_rate: 2e-4,
            epochs: 300,
            batch_size: 256,
            balance_label_scales: true,
            seed: 42,
        }
    }
}

/// Analytical tri-objective feedforward neural network computing value `\hat{V}(x)`,
/// gradient `\hat{\Delta}(x)`, and Hessian `\hat{\Gamma}(x)` in a simultaneous 3-pass
/// sweep, together with exact analytical parameter gradients `\nabla_\theta L(\theta)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderTwinNet {
    /// Input state dimension `d`.
    pub input_dim: usize,
    /// Hidden layer widths `[n_1, ..., n_L]`.
    pub hidden_dims: Vec<usize>,
    /// Smooth activation function.
    pub activation: SmoothActivation,
    /// Hidden weight matrices `W_l` of shape `n_{l+1} x n_l`.
    pub weights: Vec<Vec<Vec<f64>>>,
    /// Hidden bias vectors `b_l` of length `n_{l+1}`.
    pub biases: Vec<Vec<f64>>,
    /// Output linear weight vector `w_{out}` of length `n_L`.
    pub out_weights: Vec<f64>,
    /// Output scalar bias `b_{out}`.
    pub out_bias: f64,
    /// Input feature z-score means `\mu_x`.
    pub x_mean: Vec<f64>,
    /// Input feature z-score standard deviations `s_x`.
    pub x_std: Vec<f64>,
    /// Output value mean `\mu_y`.
    pub y_mean: f64,
    /// Output value standard deviation `s_y`.
    pub y_std: f64,
}

impl SecondOrderTwinNet {
    /// Initializes a [`SecondOrderTwinNet`] with deterministic Xavier-normal weights.
    pub fn new(
        input_dim: usize,
        hidden_dims: Vec<usize>,
        activation: SmoothActivation,
        seed: u64,
    ) -> Result<Self, DiscontinuousDmlError> {
        if input_dim == 0 || hidden_dims.is_empty() || hidden_dims.contains(&0) {
            return Err(DiscontinuousDmlError::InvalidNetworkArchitecture(
                "input_dim and all hidden_dims must be >= 1".to_string(),
            ));
        }
        let rng = PhiloxRng::new(seed);
        let mut weights = Vec::with_capacity(hidden_dims.len());
        let mut biases = Vec::with_capacity(hidden_dims.len());
        let mut prev_dim = input_dim;
        for (layer_idx, &out_dim) in hidden_dims.iter().enumerate() {
            let scale = (2.0 / ((prev_dim + out_dim) as f64)).sqrt();
            let mut w_mat = vec![vec![0.0; prev_dim]; out_dim];
            let mut buf = vec![0.0; prev_dim];
            for (r, row) in w_mat.iter_mut().enumerate() {
                draw_normals(
                    &rng,
                    (layer_idx as u64) * 10_000 + (r as u64),
                    0,
                    prev_dim,
                    &mut buf,
                );
                for c in 0..prev_dim {
                    row[c] = buf[c] * scale;
                }
            }
            weights.push(w_mat);
            biases.push(vec![0.0; out_dim]);
            prev_dim = out_dim;
        }
        let last_dim = *hidden_dims.last().unwrap_or(&1);
        let out_scale = (1.0 / (last_dim as f64)).sqrt();
        let mut out_weights = vec![0.0; last_dim];
        draw_normals(&rng, 999_999, 0, last_dim, &mut out_weights);
        for w in &mut out_weights {
            *w *= out_scale;
        }

        Ok(Self {
            input_dim,
            hidden_dims,
            activation,
            weights,
            biases,
            out_weights,
            out_bias: 0.0,
            x_mean: vec![0.0; input_dim],
            x_std: vec![1.0; input_dim],
            y_mean: 0.0,
            y_std: 1.0,
        })
    }

    /// Total count of trainable scalar parameters `(W_l, b_l, w_{out}, b_{out})`.
    pub fn num_parameters(&self) -> usize {
        let mut count = 0;
        let mut prev = self.input_dim;
        for &h in &self.hidden_dims {
            count += h * prev + h;
            prev = h;
        }
        count + prev + 1
    }

    /// Flattens all trainable weights and biases into a deterministic parameter vector `\theta`.
    pub fn flatten_parameters(&self) -> Vec<f64> {
        let mut theta = Vec::with_capacity(self.num_parameters());
        for (w_mat, b_vec) in self.weights.iter().zip(self.biases.iter()) {
            for row in w_mat {
                theta.extend_from_slice(row);
            }
            theta.extend_from_slice(b_vec);
        }
        theta.extend_from_slice(&self.out_weights);
        theta.push(self.out_bias);
        theta
    }

    /// Unpacks a flat parameter vector `\theta` (matching [`Self::flatten_parameters`]) into `self`.
    pub fn set_parameters_from_slice(
        &mut self,
        theta: &[f64],
    ) -> Result<(), DiscontinuousDmlError> {
        if theta.len() != self.num_parameters() || theta.iter().any(|v| !v.is_finite()) {
            return Err(DiscontinuousDmlError::InvalidInput(format!(
                "parameter slice length mismatch or non-finite entry (expected {}, got {})",
                self.num_parameters(),
                theta.len()
            )));
        }
        let mut idx = 0;
        for (w_mat, b_vec) in self.weights.iter_mut().zip(self.biases.iter_mut()) {
            for row in w_mat.iter_mut() {
                let len = row.len();
                row.copy_from_slice(&theta[idx..idx + len]);
                idx += len;
            }
            let blen = b_vec.len();
            b_vec.copy_from_slice(&theta[idx..idx + blen]);
            idx += blen;
        }
        let olen = self.out_weights.len();
        self.out_weights.copy_from_slice(&theta[idx..idx + olen]);
        idx += olen;
        self.out_bias = theta[idx];
        Ok(())
    }

    /// Predicts `(value, delta, gamma)` generically over `T: Real` (`f64`, `Dual<N>`,
    /// `Dual2<N>`, `TapeVar`) via simultaneous 3-pass analytical propagation.
    pub fn predict_value_delta_gamma<T: Real>(
        &self,
        x: &[T],
    ) -> Result<ValueDeltaGamma<T>, DiscontinuousDmlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.input_dim;
            if x.len() != d || x.iter().any(|v| !v.all_lanes_finite()) {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "input state dimension mismatch or non-finite AD lane".to_string(),
                ));
            }

            let mut a: Vec<T> = (0..d)
                .map(|p| (x[p] - self.x_mean[p]) / self.x_std[p])
                .collect();
            let mut j_mat = vec![vec![T::zero(); d]; d];
            for (p, row) in j_mat.iter_mut().enumerate() {
                row[p] = T::one();
            }
            let mut k_ten = vec![vec![vec![T::zero(); d]; d]; d];

            for (w_mat, b_vec) in self.weights.iter().zip(self.biases.iter()) {
                let n_in = a.len();
                let n_out = b_vec.len();
                let mut a_next = vec![T::zero(); n_out];
                let mut j_next = vec![vec![T::zero(); d]; n_out];
                let mut k_next = vec![vec![vec![T::zero(); d]; d]; n_out];

                for v in 0..n_out {
                    let w_row = &w_mat[v];
                    let mut z = T::from_f64(b_vec[v]);
                    let mut dz = vec![T::zero(); d];
                    let mut ddz = vec![vec![T::zero(); d]; d];
                    for u in 0..n_in {
                        let w_vu = w_row[u];
                        z += a[u] * w_vu;
                        for p in 0..d {
                            dz[p] += j_mat[u][p] * w_vu;
                            for q in p..d {
                                ddz[p][q] += k_ten[u][p][q] * w_vu;
                            }
                        }
                    }
                    let (sig0, sig1, sig2) = self.activation.eval_jet2_generic(z);
                    a_next[v] = sig0;
                    for p in 0..d {
                        j_next[v][p] = sig1 * dz[p];
                        for q in p..d {
                            let val = sig2 * dz[p] * dz[q] + sig1 * ddz[p][q];
                            k_next[v][p][q] = val;
                            k_next[v][q][p] = val;
                        }
                    }
                }
                a = a_next;
                j_mat = j_next;
                k_ten = k_next;
            }

            let n_last = a.len();
            let mut f_std = T::from_f64(self.out_bias);
            let mut g_std = vec![T::zero(); d];
            let mut h_std = vec![vec![T::zero(); d]; d];
            for u in 0..n_last {
                let wu = self.out_weights[u];
                f_std += a[u] * wu;
                for p in 0..d {
                    g_std[p] += j_mat[u][p] * wu;
                    for q in p..d {
                        h_std[p][q] += k_ten[u][p][q] * wu;
                    }
                }
            }

            let val = f_std * self.y_std + self.y_mean;
            let delta: Vec<T> = (0..d)
                .map(|p| g_std[p] * (self.y_std / self.x_std[p]))
                .collect();
            let mut gamma = vec![vec![T::zero(); d]; d];
            for p in 0..d {
                for q in p..d {
                    let g_pq = h_std[p][q] * (self.y_std / (self.x_std[p] * self.x_std[q]));
                    gamma[p][q] = g_pq;
                    gamma[q][p] = g_pq;
                }
            }
            if !val.all_lanes_finite()
                || delta.iter().any(|v| !v.all_lanes_finite())
                || gamma.iter().flatten().any(|v| !v.all_lanes_finite())
            {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "non-finite prediction or AD derivative lane in SecondOrderTwinNet".to_string(),
                ));
            }
            Ok((val, delta, gamma))
        })
    }

    /// Evaluates the exact tri-objective Differential ML loss
    /// `L(\theta) = (1/M) \sum_i [w_0 (\hat{V}(x_i) - y_i)^2 + w_1 ||\hat{\Delta}(x_i) - z_{1,i}||_2^2 + w_2 ||\hat{\Gamma}(x_i) - Z_{2,i}||_F^2] + \rho ||\theta||_2^2`
    /// and its exact analytical gradient `\nabla_\theta L(\theta)` wrt all network weights and biases.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loss_and_gradients(
        &self,
        states: &[Vec<f64>],
        payoffs: &[f64],
        delta_labels: &[Vec<f64>],
        gamma_labels: &[Vec<Vec<f64>>],
        w0: f64,
        w1: f64,
        w2: f64,
        ridge: f64,
    ) -> Result<(f64, Vec<f64>), DiscontinuousDmlError> {
        let m = states.len();
        let d = self.input_dim;
        if m == 0
            || payoffs.len() != m
            || delta_labels.len() != m
            || gamma_labels.len() != m
            || states.iter().any(|x| x.len() != d)
            || delta_labels.iter().any(|z| z.len() != d)
            || gamma_labels
                .iter()
                .any(|g| g.len() != d || g.iter().any(|r| r.len() != d))
            || !w0.is_finite()
            || !w1.is_finite()
            || !w2.is_finite()
            || !ridge.is_finite()
            || w0 < 0.0
            || w1 < 0.0
            || w2 < 0.0
            || ridge < 0.0
        {
            return Err(DiscontinuousDmlError::InvalidInput(
                "invalid dimensions or negative weights in compute_loss_and_gradients".to_string(),
            ));
        }

        let indices: Vec<usize> = (0..m).collect();
        self.compute_subset_loss_and_gradients(
            states,
            payoffs,
            delta_labels,
            gamma_labels,
            &indices,
            w0,
            w1,
            w2,
            ridge,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_subset_loss_and_gradients(
        &self,
        states: &[Vec<f64>],
        payoffs: &[f64],
        delta_labels: &[Vec<f64>],
        gamma_labels: &[Vec<Vec<f64>>],
        batch_indices: &[usize],
        w0: f64,
        w1: f64,
        w2: f64,
        ridge: f64,
    ) -> Result<(f64, Vec<f64>), DiscontinuousDmlError> {
        let b_len = batch_indices.len();
        let d = self.input_dim;
        let num_layers = self.hidden_dims.len();

        let mut grad_w: Vec<Vec<Vec<f64>>> = self
            .weights
            .iter()
            .map(|mat| vec![vec![0.0; mat[0].len()]; mat.len()])
            .collect();
        let mut grad_b: Vec<Vec<f64>> = self.biases.iter().map(|b| vec![0.0; b.len()]).collect();
        let mut grad_out_w = vec![0.0; self.out_weights.len()];
        let mut grad_out_b = 0.0;

        // Reusable per-layer forward caches to avoid inner-loop heap churn.
        let mut layer_a: Vec<Vec<f64>> = Vec::with_capacity(num_layers + 1);
        let mut layer_j: Vec<Vec<f64>> = Vec::with_capacity(num_layers + 1);
        let mut layer_k: Vec<Vec<f64>> = Vec::with_capacity(num_layers + 1);
        layer_a.push(vec![0.0; d]);
        layer_j.push(vec![0.0; d * d]);
        layer_k.push(vec![0.0; d * d * d]);
        for &h in &self.hidden_dims {
            layer_a.push(vec![0.0; h]);
            layer_j.push(vec![0.0; h * d]);
            layer_k.push(vec![0.0; h * d * d]);
        }

        let mut layer_dz: Vec<Vec<f64>> =
            self.hidden_dims.iter().map(|&h| vec![0.0; h * d]).collect();
        let mut layer_ddz: Vec<Vec<f64>> = self
            .hidden_dims
            .iter()
            .map(|&h| vec![0.0; h * d * d])
            .collect();
        let mut layer_sig1: Vec<Vec<f64>> =
            self.hidden_dims.iter().map(|&h| vec![0.0; h]).collect();
        let mut layer_sig2: Vec<Vec<f64>> =
            self.hidden_dims.iter().map(|&h| vec![0.0; h]).collect();
        let mut layer_sig3: Vec<Vec<f64>> =
            self.hidden_dims.iter().map(|&h| vec![0.0; h]).collect();

        let d2 = d * d;
        let mut data_loss = 0.0;

        for &sample_idx in batch_indices {
            let x = &states[sample_idx];
            let y_true = payoffs[sample_idx];
            let z1_true = &delta_labels[sample_idx];
            let z2_true = &gamma_labels[sample_idx];

            // Layer 0 initialization: standardized x, J^(0) = I_d, K^(0) = 0.
            for p in 0..d {
                layer_a[0][p] = (x[p] - self.x_mean[p]) / self.x_std[p];
            }
            layer_j[0].fill(0.0);
            for p in 0..d {
                layer_j[0][p * d + p] = 1.0;
            }
            layer_k[0].fill(0.0);

            // Forward 3-pass sweep across hidden layers l = 0..num_layers.
            for l in 0..num_layers {
                let n_out = self.hidden_dims[l];
                let w_mat = &self.weights[l];
                let b_vec = &self.biases[l];
                let (a_left, a_right) = layer_a.split_at_mut(l + 1);
                let (j_left, j_right) = layer_j.split_at_mut(l + 1);
                let (k_left, k_right) = layer_k.split_at_mut(l + 1);
                let a_in = &a_left[l];
                let j_in = &j_left[l];
                let k_in = &k_left[l];
                let n_in = a_in.len();

                let a_out = &mut a_right[0];
                let j_out = &mut j_right[0];
                let k_out = &mut k_right[0];
                let dz_l = &mut layer_dz[l];
                let ddz_l = &mut layer_ddz[l];

                for v in 0..n_out {
                    let w_row = &w_mat[v];
                    let mut z = b_vec[v];
                    let dz_v = &mut dz_l[v * d..(v + 1) * d];
                    dz_v.fill(0.0);
                    let ddz_v = &mut ddz_l[v * d2..(v + 1) * d2];
                    ddz_v.fill(0.0);

                    for u in 0..n_in {
                        let w_vu = w_row[u];
                        z += w_vu * a_in[u];
                        let j_u = &j_in[u * d..(u + 1) * d];
                        for p in 0..d {
                            dz_v[p] += w_vu * j_u[p];
                        }
                        if l > 0 {
                            let k_u = &k_in[u * d2..(u + 1) * d2];
                            for pq in 0..d2 {
                                ddz_v[pq] += w_vu * k_u[pq];
                            }
                        }
                    }

                    let (s0, s1, s2, s3) = self.activation.eval_jet3(z);
                    layer_sig1[l][v] = s1;
                    layer_sig2[l][v] = s2;
                    layer_sig3[l][v] = s3;
                    a_out[v] = s0;

                    let j_v = &mut j_out[v * d..(v + 1) * d];
                    for p in 0..d {
                        j_v[p] = s1 * dz_v[p];
                    }
                    let k_v = &mut k_out[v * d2..(v + 1) * d2];
                    for p in 0..d {
                        for q in 0..d {
                            k_v[p * d + q] = s2 * dz_v[p] * dz_v[q] + s1 * ddz_v[p * d + q];
                        }
                    }
                }
            }

            // Output layer forward: (f, g, H) in standardized coordinates -> (V_hat, Delta_hat, Gamma_hat).
            let n_last = self.out_weights.len();
            let a_last = &layer_a[num_layers];
            let j_last = &layer_j[num_layers];
            let k_last = &layer_k[num_layers];

            let mut f_std = self.out_bias;
            let mut g_std = vec![0.0; d];
            let mut h_std = vec![0.0; d2];
            for u in 0..n_last {
                let wu = self.out_weights[u];
                f_std += wu * a_last[u];
                for p in 0..d {
                    g_std[p] += wu * j_last[u * d + p];
                }
                for pq in 0..d2 {
                    h_std[pq] += wu * k_last[u * d2 + pq];
                }
            }

            let v_hat = self.y_mean + self.y_std * f_std;
            let err_v = v_hat - y_true;
            data_loss += w0 * err_v * err_v;
            let bar_f = 2.0 * w0 * err_v * self.y_std;

            let mut bar_g = vec![0.0; d];
            for p in 0..d {
                let scale_p = self.y_std / self.x_std[p];
                let d_hat_p = g_std[p] * scale_p;
                let err_d = d_hat_p - z1_true[p];
                data_loss += w1 * err_d * err_d;
                bar_g[p] = 2.0 * w1 * err_d * scale_p;
            }

            let mut bar_h_raw = vec![0.0; d2];
            for p in 0..d {
                for q in 0..d {
                    let scale_pq = self.y_std / (self.x_std[p] * self.x_std[q]);
                    let g_hat_pq = h_std[p * d + q] * scale_pq;
                    let err_g = g_hat_pq - z2_true[p][q];
                    data_loss += w2 * err_g * err_g;
                    bar_h_raw[p * d + q] = 2.0 * w2 * err_g * scale_pq;
                }
            }
            let mut bar_h = vec![0.0; d2];
            for p in 0..d {
                for q in 0..d {
                    bar_h[p * d + q] = 0.5 * (bar_h_raw[p * d + q] + bar_h_raw[q * d + p]);
                }
            }

            // Reverse of output linear layer l = num_layers.
            grad_out_b += bar_f;
            let mut bar_a = vec![0.0; n_last];
            let mut bar_j = vec![0.0; n_last * d];
            let mut bar_k = vec![0.0; n_last * d2];

            for u in 0..n_last {
                let mut g_wu = bar_f * a_last[u];
                let wu = self.out_weights[u];
                bar_a[u] = bar_f * wu;
                for p in 0..d {
                    g_wu += bar_g[p] * j_last[u * d + p];
                    bar_j[u * d + p] = bar_g[p] * wu;
                }
                for pq in 0..d2 {
                    g_wu += bar_h[pq] * k_last[u * d2 + pq];
                    bar_k[u * d2 + pq] = bar_h[pq] * wu;
                }
                grad_out_w[u] += g_wu;
            }

            // Reverse sweep across hidden layers l = num_layers - 1 ..= 0.
            for l in (0..num_layers).rev() {
                let n_out = self.hidden_dims[l];
                let n_in = layer_a[l].len();
                let dz_l = &layer_dz[l];
                let ddz_l = &layer_ddz[l];
                let a_in = &layer_a[l];
                let j_in = &layer_j[l];
                let k_in = &layer_k[l];
                let w_mat = &self.weights[l];

                let mut bar_z = vec![0.0; n_out];
                let mut bar_dz = vec![0.0; n_out * d];
                let mut bar_ddz = vec![0.0; n_out * d2];

                // Reverse Sub-step 2 (Activation).
                for v in 0..n_out {
                    let s1 = layer_sig1[l][v];
                    let s2 = layer_sig2[l][v];
                    let s3 = layer_sig3[l][v];
                    let dz_v = &dz_l[v * d..(v + 1) * d];
                    let ddz_v = &ddz_l[v * d2..(v + 1) * d2];
                    let bar_j_v = &bar_j[v * d..(v + 1) * d];
                    let bar_k_v = &bar_k[v * d2..(v + 1) * d2];

                    let mut bz = bar_a[v] * s1;
                    for p in 0..d {
                        bz += s2 * bar_j_v[p] * dz_v[p];
                        let mut sum_k_dz = 0.0;
                        for q in 0..d {
                            let bk_pq = bar_k_v[p * d + q];
                            let bk_qp = bar_k_v[q * d + p];
                            bz += bk_pq * (s3 * dz_v[p] * dz_v[q] + s2 * ddz_v[p * d + q]);
                            sum_k_dz += (bk_pq + bk_qp) * dz_v[q];
                            bar_ddz[v * d2 + p * d + q] = s1 * bk_pq;
                        }
                        bar_dz[v * d + p] = s1 * bar_j_v[p] + s2 * sum_k_dz;
                    }
                    bar_z[v] = bz;
                }

                // Reverse Sub-step 1 (Affine map): accumulate grad_b[l], grad_w[l] and propagate if l > 0.
                for v in 0..n_out {
                    let bz = bar_z[v];
                    grad_b[l][v] += bz;
                    let bdz_v = &bar_dz[v * d..(v + 1) * d];
                    let bddz_v = &bar_ddz[v * d2..(v + 1) * d2];
                    let gw_row = &mut grad_w[l][v];
                    for u in 0..n_in {
                        let mut g_vu = bz * a_in[u];
                        let j_u = &j_in[u * d..(u + 1) * d];
                        for p in 0..d {
                            g_vu += bdz_v[p] * j_u[p];
                        }
                        if l > 0 {
                            let k_u = &k_in[u * d2..(u + 1) * d2];
                            for pq in 0..d2 {
                                g_vu += bddz_v[pq] * k_u[pq];
                            }
                        }
                        gw_row[u] += g_vu;
                    }
                }

                if l > 0 {
                    let mut prev_bar_a = vec![0.0; n_in];
                    let mut prev_bar_j = vec![0.0; n_in * d];
                    let mut prev_bar_k = vec![0.0; n_in * d2];
                    for v in 0..n_out {
                        let w_row = &w_mat[v];
                        let bz = bar_z[v];
                        let bdz_v = &bar_dz[v * d..(v + 1) * d];
                        let bddz_v = &bar_ddz[v * d2..(v + 1) * d2];
                        for u in 0..n_in {
                            let w_vu = w_row[u];
                            prev_bar_a[u] += w_vu * bz;
                            for p in 0..d {
                                prev_bar_j[u * d + p] += w_vu * bdz_v[p];
                            }
                            for pq in 0..d2 {
                                prev_bar_k[u * d2 + pq] += w_vu * bddz_v[pq];
                            }
                        }
                    }
                    bar_a = prev_bar_a;
                    bar_j = prev_bar_j;
                    bar_k = prev_bar_k;
                }
            }
        }

        let inv_b = 1.0 / (b_len as f64);
        let theta = self.flatten_parameters();
        let mut flat_grad = Vec::with_capacity(theta.len());
        for (w_mat, b_vec) in grad_w.iter().zip(grad_b.iter()) {
            for row in w_mat {
                for &g in row {
                    flat_grad.push(g * inv_b);
                }
            }
            for &g in b_vec {
                flat_grad.push(g * inv_b);
            }
        }
        for &g in &grad_out_w {
            flat_grad.push(g * inv_b);
        }
        flat_grad.push(grad_out_b * inv_b);

        let mut reg_sq = 0.0;
        for (g, &th) in flat_grad.iter_mut().zip(theta.iter()) {
            reg_sq += th * th;
            *g += 2.0 * ridge * th;
        }
        let total_loss = data_loss * inv_b + ridge * reg_sq;
        Ok((total_loss, flat_grad))
    }

    /// Trains a [`SecondOrderTwinNet`] using deterministic mini-batch / full-batch Adam
    /// with cosine learning-rate annealing and z-score feature/target scaling.
    pub fn fit(
        states: &[Vec<f64>],
        payoffs: &[f64],
        delta_labels: &[Vec<f64>],
        gamma_labels: &[Vec<Vec<f64>>],
        config: &SecondOrderTwinNetConfig,
    ) -> Result<Self, DiscontinuousDmlError> {
        let (m, d) = validate_second_order_dataset(
            states,
            payoffs,
            delta_labels,
            gamma_labels,
            "SecondOrderTwinNet::fit",
        )?;
        if !valid_loss_weights(config.w_value, config.w_delta, config.w_gamma, config.ridge)
            || !config.learning_rate.is_finite()
            || !config.min_learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.min_learning_rate < 0.0
        {
            return Err(DiscontinuousDmlError::InvalidNetworkArchitecture(
                "invalid loss weights or learning rate in SecondOrderTwinNetConfig".to_string(),
            ));
        }

        let mut net = Self::new(
            d,
            config.hidden_dims.clone(),
            config.activation,
            config.seed,
        )?;
        let (x_mean, x_std) = state_mean_and_std(states, d);
        let (y_mean, y_std) = mean_and_std_1d(payoffs.iter().copied(), m);

        net.x_mean = x_mean;
        net.x_std = x_std.clone();
        net.y_mean = y_mean;
        net.y_std = y_std;

        // Compute effective physical weights so standardized value, gradient, and Hessian
        // terms contribute on unit-free comparable scales.
        let (eff_w0, eff_w1, eff_w2) = if config.balance_label_scales {
            let mean_sx2 = x_std.iter().map(|s| s * s).sum::<f64>() / (d as f64);
            let mut z1_std_sq = 0.0;
            let mut z2_std_sq = 0.0;
            for i in 0..m {
                for p in 0..d {
                    let zp = delta_labels[i][p] * (x_std[p] / y_std);
                    z1_std_sq += zp * zp;
                    for q in 0..d {
                        let zpq = gamma_labels[i][p][q] * (x_std[p] * x_std[q] / y_std);
                        z2_std_sq += zpq * zpq;
                    }
                }
            }
            z1_std_sq /= (m * d) as f64;
            z2_std_sq /= (m * d * d) as f64;
            let w0 = config.w_value / (y_std * y_std);
            let w1 = config.w_delta * mean_sx2 / (y_std * y_std * z1_std_sq.max(1.0));
            let w2 = config.w_gamma * mean_sx2 * mean_sx2 / (y_std * y_std * z2_std_sq.max(1.0));
            (w0, w1, w2)
        } else {
            (config.w_value, config.w_delta, config.w_gamma)
        };

        let n_params = net.num_parameters();
        let mut theta = net.flatten_parameters();
        let mut m1 = vec![0.0; n_params];
        let mut m2 = vec![0.0; n_params];
        let beta1 = 0.9_f64;
        let beta2 = 0.999_f64;
        let eps = 1e-8_f64;
        let mut step_t = 0_i32;

        let batch_sz = if config.batch_size == 0 || config.batch_size >= m {
            m
        } else {
            config.batch_size
        };
        let mut order: Vec<usize> = (0..m).collect();
        let shuffle_rng = PhiloxRng::new(config.seed.wrapping_add(0x9E37_79B9));
        let epochs = config.epochs.max(1);

        let mut best_loss = f64::INFINITY;
        let mut best_theta = theta.clone();

        for epoch in 0..epochs {
            let progress = if epochs > 1 {
                (epoch as f64) / ((epochs - 1) as f64)
            } else {
                1.0
            };
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            let lr = config.min_learning_rate
                + (config.learning_rate - config.min_learning_rate) * cosine;

            if batch_sz < m {
                // Deterministic Fisher-Yates shuffle via Philox uniforms.
                for idx in (1..m).rev() {
                    let u = shuffle_rng.uniform4(epoch as u64, idx as u32)[0];
                    let swap_idx = ((u * ((idx + 1) as f64)) as usize).min(idx);
                    order.swap(idx, swap_idx);
                }
            }

            let mut epoch_loss_accum = 0.0;
            let mut seen = 0;
            for chunk in order.chunks(batch_sz) {
                step_t += 1;
                let (b_loss, mut grad) = net.compute_subset_loss_and_gradients(
                    states,
                    payoffs,
                    delta_labels,
                    gamma_labels,
                    chunk,
                    eff_w0,
                    eff_w1,
                    eff_w2,
                    config.ridge,
                )?;
                epoch_loss_accum += b_loss * (chunk.len() as f64);
                seen += chunk.len();

                // Mild global norm clip prevents spike instabilities from heavy-tailed LRM outliers.
                let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
                if gnorm > 10.0 {
                    let scale = 10.0 / gnorm;
                    for g in &mut grad {
                        *g *= scale;
                    }
                }

                let bc1 = 1.0 - beta1.powi(step_t);
                let bc2 = 1.0 - beta2.powi(step_t);
                for k in 0..n_params {
                    let g = grad[k];
                    m1[k] = beta1 * m1[k] + (1.0 - beta1) * g;
                    m2[k] = beta2 * m2[k] + (1.0 - beta2) * g * g;
                    let m_hat = m1[k] / bc1;
                    let v_hat = m2[k] / bc2;
                    theta[k] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
                net.set_parameters_from_slice(&theta)?;
            }

            let epoch_loss = epoch_loss_accum / (seen.max(1) as f64);
            if epoch_loss < best_loss {
                best_loss = epoch_loss;
                best_theta.copy_from_slice(&theta);
            }
        }

        net.set_parameters_from_slice(&best_theta)?;
        Ok(net)
    }
}

// ============================================================================
// Closed-Form Tri-Objective GammaDiffPolynomialRegressor
// ============================================================================

/// Multivariate polynomial basis family for [`GammaDiffPolynomialRegressor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolynomialBasisKind {
    /// Scaled monomial basis `u^k`.
    Monomial,
    /// Chebyshev polynomials of the first kind `T_k(u)`.
    Chebyshev,
    /// Probabilists' Hermite polynomials `He_k(u)`.
    Hermite,
}

impl PolynomialBasisKind {
    fn eval_1d_jet2<T: Real>(self, u: T, max_deg: usize) -> (Vec<T>, Vec<T>, Vec<T>) {
        let mut b0 = vec![T::zero(); max_deg + 1];
        let mut b1 = vec![T::zero(); max_deg + 1];
        let mut b2 = vec![T::zero(); max_deg + 1];
        b0[0] = T::one();
        if max_deg == 0 {
            return (b0, b1, b2);
        }
        b0[1] = u;
        b1[1] = T::one();
        match self {
            Self::Monomial => {
                for n in 2..=max_deg {
                    b0[n] = b0[n - 1] * u;
                    b1[n] = b0[n - 1] * (n as f64);
                    b2[n] = b0[n - 2] * ((n * (n - 1)) as f64);
                }
            }
            Self::Chebyshev => {
                for n in 2..=max_deg {
                    let two_u = u * 2.0;
                    b0[n] = two_u * b0[n - 1] - b0[n - 2];
                    b1[n] = b0[n - 1] * 2.0 + two_u * b1[n - 1] - b1[n - 2];
                    b2[n] = b1[n - 1] * 4.0 + two_u * b2[n - 1] - b2[n - 2];
                }
            }
            Self::Hermite => {
                for n in 2..=max_deg {
                    let nm1 = (n - 1) as f64;
                    b0[n] = u * b0[n - 1] - b0[n - 2] * nm1;
                    b1[n] = b0[n - 1] * (n as f64);
                    b2[n] = b0[n - 2] * ((n * (n - 1)) as f64);
                }
            }
        }
        (b0, b1, b2)
    }
}

/// Configuration for [`GammaDiffPolynomialRegressor`].
#[derive(Debug, Clone, PartialEq)]
pub struct GammaDiffPolynomialConfig {
    /// Maximum total polynomial degree `P` (typically `2..=6`).
    pub degree: usize,
    /// Univariate polynomial basis family (`Monomial`, `Chebyshev`, or `Hermite`).
    pub basis: PolynomialBasisKind,
    /// Objective weight `w_0 >= 0` on value residuals.
    pub w_value: f64,
    /// Objective weight `w_1 >= 0` on first-order Delta residuals.
    pub w_delta: f64,
    /// Objective weight `w_2 >= 0` on second-order Gamma/Cross-Gamma residuals.
    pub w_gamma: f64,
    /// Tikhonov ridge regularization `\rho >= 0`.
    pub ridge: f64,
    /// If `true`, multiplies `w_delta` by `\bar{s}_x^2` and `w_gamma` by `\bar{s}_x^4`
    /// so `w_value, w_delta, w_gamma` act as dimensionless weights.
    pub scale_weights_by_domain: bool,
}

impl Default for GammaDiffPolynomialConfig {
    fn default() -> Self {
        Self {
            degree: 5,
            basis: PolynomialBasisKind::Chebyshev,
            w_value: 1.0,
            w_delta: 1.0,
            w_gamma: 0.25,
            ridge: 1e-8,
            scale_weights_by_domain: true,
        }
    }
}

/// Closed-form tri-objective multivariate polynomial regressor trained simultaneously
/// on value, Delta, and Hessian/Cross-Gamma labels via a single SPD Cholesky solve.
#[derive(Debug, Clone, PartialEq)]
pub struct GammaDiffPolynomialRegressor {
    /// Input state dimension `d`.
    pub input_dim: usize,
    /// Total polynomial degree `P`.
    pub degree: usize,
    /// Univariate polynomial basis kind.
    pub basis: PolynomialBasisKind,
    /// Per-coordinate centering mean `\mu_j`.
    pub mean: Vec<f64>,
    /// Per-coordinate scaling factor `s_j > 0`.
    pub scale: Vec<f64>,
    /// Multi-index table of length `K = C(d + P, P)`.
    pub multi_indices: Vec<Vec<usize>>,
    /// Fitted basis coefficients `c in R^K`.
    pub coefficients: Vec<f64>,
}

impl GammaDiffPolynomialRegressor {
    /// Evaluates basis values `\phi(x) in R^K`, gradients `\nabla \phi(x) in R^{d x K}`,
    /// and Hessians `\nabla^2 \phi(x) in R^{d x d x K}` generically over `T: Real`.
    pub fn evaluate_basis_jet2<T: Real>(
        &self,
        x: &[T],
    ) -> Result<BasisJet2<T>, DiscontinuousDmlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.input_dim;
            if d == 0
                || x.len() != d
                || self.mean.len() != d
                || self.scale.len() != d
                || self.mean.iter().any(|m| !m.is_finite())
                || self.scale.iter().any(|s| !s.is_finite() || *s <= 0.0)
                || x.iter().any(|v| !v.all_lanes_finite())
                || self
                    .multi_indices
                    .iter()
                    .any(|alpha| alpha.len() != d || alpha.iter().any(|&a| a > self.degree))
            {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "invalid regressor dimensions, scaling, or non-finite AD lane in GammaDiffPolynomialRegressor"
                        .to_string(),
                ));
            }
            let k_len = self.multi_indices.len();
            let mut b0_1d = Vec::with_capacity(d);
            let mut b1_1d = Vec::with_capacity(d);
            let mut b2_1d = Vec::with_capacity(d);
            for r in 0..d {
                let u = (x[r] - self.mean[r]) / self.scale[r];
                let (v0, v1, v2) = self.basis.eval_1d_jet2(u, self.degree);
                b0_1d.push(v0);
                b1_1d.push(v1);
                b2_1d.push(v2);
            }

            let mut phi0 = vec![T::zero(); k_len];
            let mut phi1 = vec![vec![T::zero(); k_len]; d];
            let mut phi2 = vec![vec![vec![T::zero(); k_len]; d]; d];

            for (k, alpha) in self.multi_indices.iter().enumerate() {
                let mut val = T::one();
                for r in 0..d {
                    val *= b0_1d[r][alpha[r]];
                }
                phi0[k] = val;

                for j in 0..d {
                    let mut prod_other = T::one();
                    for r in 0..d {
                        if r != j {
                            prod_other *= b0_1d[r][alpha[r]];
                        }
                    }
                    phi1[j][k] = b1_1d[j][alpha[j]] * prod_other / self.scale[j];
                    phi2[j][j][k] =
                        b2_1d[j][alpha[j]] * prod_other / (self.scale[j] * self.scale[j]);

                    for l in (j + 1)..d {
                        let mut prod_rem = T::one();
                        for r in 0..d {
                            if r != j && r != l {
                                prod_rem *= b0_1d[r][alpha[r]];
                            }
                        }
                        let cross = b1_1d[j][alpha[j]] * b1_1d[l][alpha[l]] * prod_rem
                            / (self.scale[j] * self.scale[l]);
                        phi2[j][l][k] = cross;
                        phi2[l][j][k] = cross;
                    }
                }
            }
            if phi0.iter().any(|v| !v.all_lanes_finite())
                || phi1.iter().flatten().any(|v| !v.all_lanes_finite())
                || phi2
                    .iter()
                    .flatten()
                    .flatten()
                    .any(|v| !v.all_lanes_finite())
            {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "non-finite basis jet output or AD derivative lane in GammaDiffPolynomialRegressor"
                        .to_string(),
                ));
            }
            Ok((phi0, phi1, phi2))
        })
    }

    /// Fits a [`GammaDiffPolynomialRegressor`] via exact single-Cholesky solution of
    /// `(w_0 \Phi_0^T \Phi_0 + w_1 \sum_j \Phi_{1,j}^T \Phi_{1,j} + w_2 \sum_{j,l} \Phi_{2,jl}^T \Phi_{2,jl} + \rho I) c = rhs`.
    pub fn fit(
        states: &[Vec<f64>],
        payoffs: &[f64],
        delta_labels: &[Vec<f64>],
        gamma_labels: &[Vec<Vec<f64>>],
        config: &GammaDiffPolynomialConfig,
    ) -> Result<Self, DiscontinuousDmlError> {
        let (m, d) = validate_second_order_dataset(
            states,
            payoffs,
            delta_labels,
            gamma_labels,
            "GammaDiffPolynomialRegressor::fit",
        )?;
        if config.degree == 0 || config.degree > 10 {
            return Err(DiscontinuousDmlError::InvalidInput(
                "require d >= 1 and polynomial degree in 1..=10".to_string(),
            ));
        }
        if !valid_loss_weights(config.w_value, config.w_delta, config.w_gamma, config.ridge) {
            return Err(DiscontinuousDmlError::InvalidInput(
                "invalid dimensions, weights, or non-finite values in GammaDiffPolynomialRegressor::fit"
                    .to_string(),
            ));
        }

        let (mean, std) = state_mean_and_std(states, d);
        let scale: Vec<f64> = match config.basis {
            PolynomialBasisKind::Chebyshev => (0..d)
                .map(|j| {
                    states
                        .iter()
                        .map(|x| (x[j] - mean[j]).abs())
                        .fold(0.0_f64, f64::max)
                        .max(1e-6)
                })
                .collect(),
            PolynomialBasisKind::Monomial | PolynomialBasisKind::Hermite => std,
        };

        let multi_indices = crate::regression::enumerate_total_degree(d, config.degree);
        let k_len = multi_indices.len();
        let total_scalar_constraints = m
            * (1 + if config.w_delta > 0.0 { d } else { 0 }
                + if config.w_gamma > 0.0 { d * d } else { 0 });
        if config.ridge == 0.0 && total_scalar_constraints < k_len {
            return Err(DiscontinuousDmlError::InsufficientSamples(format!(
                "underdetermined unregularized polynomial system: {total_scalar_constraints} constraints < {k_len} basis terms"
            )));
        }

        let (w0, w1, w2) = if config.scale_weights_by_domain {
            let mean_s2 = scale.iter().map(|s| s * s).sum::<f64>() / (d as f64);
            (
                config.w_value,
                config.w_delta * mean_s2,
                config.w_gamma * mean_s2 * mean_s2,
            )
        } else {
            (config.w_value, config.w_delta, config.w_gamma)
        };

        let proto = Self {
            input_dim: d,
            degree: config.degree,
            basis: config.basis,
            mean: mean.clone(),
            scale: scale.clone(),
            multi_indices: multi_indices.clone(),
            coefficients: vec![0.0; k_len],
        };

        let mut gram = DMatrix::<f64>::zeros(k_len, k_len);
        let mut rhs = DVector::<f64>::zeros(k_len);

        for i in 0..m {
            let (phi0, phi1, phi2) = proto.evaluate_basis_jet2(&states[i])?;
            if w0 > 0.0 {
                let wy = w0 * payoffs[i];
                for p in 0..k_len {
                    rhs[p] += wy * phi0[p];
                    let wp = w0 * phi0[p];
                    for q in p..k_len {
                        gram[(p, q)] += wp * phi0[q];
                    }
                }
            }
            if w1 > 0.0 {
                for j in 0..d {
                    let row = &phi1[j];
                    let wz = w1 * delta_labels[i][j];
                    for p in 0..k_len {
                        rhs[p] += wz * row[p];
                        let wp = w1 * row[p];
                        for q in p..k_len {
                            gram[(p, q)] += wp * row[q];
                        }
                    }
                }
            }
            if w2 > 0.0 {
                for j in 0..d {
                    for l in 0..d {
                        let row = &phi2[j][l];
                        let wz2 = w2 * gamma_labels[i][j][l];
                        for p in 0..k_len {
                            rhs[p] += wz2 * row[p];
                            let wp = w2 * row[p];
                            for q in p..k_len {
                                gram[(p, q)] += wp * row[q];
                            }
                        }
                    }
                }
            }
        }

        let inv_m = 1.0 / (m as f64);
        gram *= inv_m;
        rhs *= inv_m;
        for p in 0..k_len {
            gram[(p, p)] += config.ridge;
            for q in 0..p {
                gram[(p, q)] = gram[(q, p)];
            }
        }

        let chol = gram.cholesky().ok_or_else(|| {
            DiscontinuousDmlError::SingularDesignMatrix(
                "tri-objective Gram matrix is singular or not positive definite".to_string(),
            )
        })?;
        let min_l_diag = (0..k_len)
            .map(|p| chol.l()[(p, p)])
            .fold(f64::INFINITY, f64::min);
        let max_l_diag = (0..k_len).map(|p| chol.l()[(p, p)]).fold(0.0_f64, f64::max);
        if !min_l_diag.is_finite() || min_l_diag <= 1e-12 * max_l_diag.max(1.0) {
            return Err(DiscontinuousDmlError::SingularDesignMatrix(
                "tri-objective Cholesky factor is ill-conditioned".to_string(),
            ));
        }

        let sol = chol.solve(&rhs);
        if sol.iter().any(|c| !c.is_finite()) {
            return Err(DiscontinuousDmlError::SingularDesignMatrix(
                "non-finite polynomial solution vector".to_string(),
            ));
        }

        Ok(Self {
            input_dim: d,
            degree: config.degree,
            basis: config.basis,
            mean,
            scale,
            multi_indices,
            coefficients: sol.iter().copied().collect(),
        })
    }

    /// Predicts `(value, delta, gamma)` generically over `T: Real` (`f64`, `Dual<N>`,
    /// `Dual2<N>`, `TapeVar`).
    pub fn predict_value_delta_gamma<T: Real>(
        &self,
        x: &[T],
    ) -> Result<ValueDeltaGamma<T>, DiscontinuousDmlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.coefficients.len() != self.multi_indices.len()
                || self.coefficients.iter().any(|c| !c.is_finite())
            {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "coefficient length mismatch or non-finite coefficient in GammaDiffPolynomialRegressor"
                        .to_string(),
                ));
            }
            let (phi0, phi1, phi2) = self.evaluate_basis_jet2(x)?;
            let d = self.input_dim;
            let k_len = self.coefficients.len();

            let mut val = T::zero();
            for k in 0..k_len {
                val += phi0[k] * self.coefficients[k];
            }
            let mut delta = vec![T::zero(); d];
            let mut gamma = vec![vec![T::zero(); d]; d];
            for j in 0..d {
                let mut dj = T::zero();
                for k in 0..k_len {
                    dj += phi1[j][k] * self.coefficients[k];
                }
                delta[j] = dj;
                for l in j..d {
                    let mut gjl = T::zero();
                    for k in 0..k_len {
                        gjl += phi2[j][l][k] * self.coefficients[k];
                    }
                    gamma[j][l] = gjl;
                    gamma[l][j] = gjl;
                }
            }
            if !val.all_lanes_finite()
                || delta.iter().any(|v| !v.all_lanes_finite())
                || gamma.iter().flatten().any(|v| !v.all_lanes_finite())
            {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "non-finite prediction or AD derivative lane in GammaDiffPolynomialRegressor"
                        .to_string(),
                ));
            }
            Ok((val, delta, gamma))
        })
    }
}

fn validate_second_order_dataset(
    states: &[Vec<f64>],
    payoffs: &[f64],
    delta_labels: &[Vec<f64>],
    gamma_labels: &[Vec<Vec<f64>>],
    caller: &str,
) -> Result<(usize, usize), DiscontinuousDmlError> {
    let m = states.len();
    if m < 2 {
        return Err(DiscontinuousDmlError::InsufficientSamples(format!(
            "{caller} requires >= 2 samples, got {m}"
        )));
    }
    let d = states[0].len();
    if d == 0 {
        return Err(DiscontinuousDmlError::InvalidInput(
            "state dimension must be >= 1".to_string(),
        ));
    }
    if payoffs.len() != m
        || delta_labels.len() != m
        || gamma_labels.len() != m
        || states
            .iter()
            .any(|x| x.len() != d || x.iter().any(|v| !v.is_finite()))
        || payoffs.iter().any(|y| !y.is_finite())
        || delta_labels
            .iter()
            .any(|z| z.len() != d || z.iter().any(|v| !v.is_finite()))
        || gamma_labels.iter().any(|g| {
            g.len() != d
                || g.iter()
                    .any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
        })
    {
        return Err(DiscontinuousDmlError::InvalidInput(format!(
            "mismatched or non-finite training arrays in {caller}"
        )));
    }
    Ok((m, d))
}

fn valid_loss_weights(w_value: f64, w_delta: f64, w_gamma: f64, ridge: f64) -> bool {
    w_value.is_finite()
        && w_delta.is_finite()
        && w_gamma.is_finite()
        && ridge.is_finite()
        && w_value >= 0.0
        && w_delta >= 0.0
        && w_gamma >= 0.0
        && (w_value + w_delta + w_gamma > 0.0)
        && ridge >= 0.0
}

fn mean_and_std_1d(vals: impl Iterator<Item = f64> + Clone, m: usize) -> (f64, f64) {
    let mean = vals.clone().sum::<f64>() / (m as f64);
    let var = vals
        .map(|v| {
            let u = v - mean;
            u * u
        })
        .sum::<f64>()
        / (m as f64);
    (mean, var.sqrt().max(1e-6))
}

fn state_mean_and_std(states: &[Vec<f64>], d: usize) -> (Vec<f64>, Vec<f64>) {
    let m = states.len();
    let mut means = Vec::with_capacity(d);
    let mut stds = Vec::with_capacity(d);
    for j in 0..d {
        let (mean, std) = mean_and_std_1d(states.iter().map(|x| x[j]), m);
        means.push(mean);
        stds.push(std);
    }
    (means, stds)
}
