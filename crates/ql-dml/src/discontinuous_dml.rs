//! Likelihood-Ratio, Malliavin, and Second-Order Differential Machine Learning
//! for discontinuous payoffs.
//!
//! Implements unbiased first- and second-order differential label generators
//! (`ControlVariateLrm`, `FirstStepBarrierLrm`, `MalliavinEulerLrm`, `HybridPwLr`),
//! analytical tri-objective `SecondOrderTwinNet`, and closed-form Cholesky
//! `GammaDiffPolynomialRegressor` (Glasserman & Karmarkar, `arXiv:2512.05301`;
//! Chen & Glasserman, *Stoch. Proc. Appl.* 2007; Huge & Savine, *Risk* 2020).

use crate::regression::{ColumnScale, standardized_value};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual2, Real, ScaledJetCoeff as Wide};
use ql_math::{
    PhiloxRng,
    scaled_math::{log_ratio, scaled_exp},
};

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
    fn checked(self) -> Result<Self, DiscontinuousDmlError> {
        if self
            .states
            .iter()
            .chain(&self.delta_labels)
            .chain(&self.uncontrolled_delta_labels)
            .chain(&self.naive_pathwise_delta_labels)
            .chain(self.gamma_labels.iter().flatten())
            .chain(self.uncontrolled_gamma_labels.iter().flatten())
            .flatten()
            .chain(&self.payoffs)
            .any(|x| !x.is_finite())
        {
            return Err(DiscontinuousDmlError::InvalidInput(
                "non-finite sample, payoff or differential label".into(),
            ));
        }
        Ok(self)
    }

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
        let raw = column_standard_errors(&self.uncontrolled_delta_labels);
        let cv = column_standard_errors(&self.delta_labels);
        raw.zip(cv)
            .map(|(r, c)| {
                if c > 0. {
                    (r / c).powi(2)
                        * (self.uncontrolled_delta_labels.len() as f64
                            / self.delta_labels.len() as f64)
                } else {
                    1.
                }
            })
            .collect()
    }
}

// Take ratios before squaring to avoid overflow or underflow in label units.
fn column_standard_errors(rows: &[Vec<f64>]) -> impl Iterator<Item = f64> + '_ {
    (0..rows.first().map_or(0, Vec::len)).map(move |j| {
        if rows.len() < 2 {
            return 0.;
        }
        let mut moments = ql_math::sample_moments::MonteCarloMoments::default();
        for row in rows {
            if row.get(j).is_none_or(|&v| moments.push(v).is_err()) {
                return f64::NAN;
            }
        }
        moments.estimate().map_or(f64::NAN, |(_, se)| se)
    })
}

fn column_sample_variance(rows: &[Vec<f64>]) -> Vec<f64> {
    column_standard_errors(rows)
        .map(|se| se * (se * rows.len() as f64))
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
    loo_cv(&[], payoffs, score_col, None)
}

/// Computes exact `O(M)` leave-one-out spatial Sherman-Morrison control-variate
/// LRM labels `\ell_i = (g_i - \hat{\beta}_{-i}(x_i)) s_i` when initial states
/// `x_i` vary across space, reducing identically to [`loo_scalar_cv_1d`] when
/// states are constant or `spatial_basis == false`.
///
/// Compute the ridge from the remaining scores for each omission.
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
    loo_cv(
        if spatial_basis { states } else { &[] },
        payoffs,
        score_col,
        None,
    )
}

// For paired draws the raw label is already a payoff-score product. Fit it
// directly, without dividing by the control, which can be exactly zero.
fn loo_cv(
    states: &[Vec<f64>],
    labels: &[f64],
    scores: &[f64],
    paired_center: Option<f64>,
) -> Vec<f64> {
    let m = labels.len().min(scores.len());
    let peak_except = |omit: usize| {
        (0..m)
            .filter(|&j| j != omit)
            .map(|j| scores[j].abs())
            .fold(0., f64::max)
    };
    let peak = peak_except(m);
    let adjust = |i: usize, baseline: f64, scale: f64| {
        if let Some(center) = paired_center {
            if scale == 0. {
                // With no remaining control preserve the original raw product.
                labels[i] + center * scores[i]
            } else {
                labels[i] - (scores[i] / scale) * baseline
            }
        } else {
            (labels[i] - baseline) * scores[i]
        }
    };
    if m < 2 || peak == 0. {
        return (0..m).map(|i| adjust(i, 0., 0.)).collect();
    }
    let observation = |i: usize, scale: f64| {
        let c = scores[i] / scale;
        (
            c * c,
            labels[i] * if paired_center.is_some() { c } else { c * c },
        )
    };
    let (weights, targets): (Vec<_>, Vec<_>) = (0..m).map(|i| observation(i, peak)).unzip();
    let mass = weights.iter().sum::<f64>();
    let scalar = || {
        let sum = targets.iter().sum::<f64>();
        (0..m)
            .map(|i| {
                let den = mass - weights[i];
                if den > weights[i] {
                    return adjust(i, (sum - targets[i]) / den, peak);
                }
                // A dominant omitted score can absorb every other squared
                // weight. Renormalize the remaining rows before summing.
                let scale = peak_except(i);
                if scale == 0. {
                    return adjust(i, 0., 0.);
                }
                let (mut num, mut denom) = (0., 0.);
                for k in 0..m {
                    if k != i {
                        let (w, t) = observation(k, scale);
                        num += t;
                        denom += w;
                    }
                }
                adjust(i, num / denom, scale)
            })
            .collect()
    };
    let d = states.first().map_or(0, Vec::len);
    if m < 16 || states.len() != m || d == 0 || states.iter().any(|row| row.len() != d) {
        return scalar();
    }
    let active_cols: Vec<_> = (0..d)
        .filter_map(|j| ColumnScale::fit(states.iter().map(|x| x[j])).map(|scale| (j, scale)))
        .collect();
    if active_cols.is_empty() {
        return scalar();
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
        for (col, scale) in &active_cols {
            let u = scale.normalize(states[i][*col]);
            psi[i][idx] = (0.75 * u).tanh();
            idx += 1;
            for &sh in shifts {
                psi[i][idx] = (1.8 * (u - sh)).tanh();
                idx += 1;
            }
        }
    }

    // The ridge depends on the scores *excluding* i. One eigendecomposition
    // handles all diagonal shifts before the Sherman-Morrison downdate.
    let normal_system = |omit: usize, scale: f64| {
        let mut gram = DMatrix::<f64>::zeros(r, r);
        let mut rhs = DVector::<f64>::zeros(r);
        let mut sum = 0.;
        for (i, row) in psi.iter().enumerate() {
            if i == omit {
                continue;
            }
            let (w, t) = observation(i, scale);
            sum += w;
            for p in 0..r {
                rhs[p] += t * row[p];
                let wp = w * row[p];
                for q in 0..=p {
                    gram[(p, q)] += wp * row[q];
                }
            }
        }
        (gram, rhs, sum)
    };
    let (gram, rhs, _) = normal_system(m, peak);
    if gram.iter().chain(rhs.iter()).any(|x: &f64| !x.is_finite()) {
        return scalar();
    }
    let eig = gram.symmetric_eigen();
    let rhs = eig.eigenvectors.tr_mul(&rhs);
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let remaining = mass - weights[i];
        let ridge = 1e-4 * (r as f64) * remaining / ((m - 1) as f64);
        let mut y_hat = 0.;
        let mut leverage = 0.;
        // Avoid subtracting a dominant row from the full normal system.
        if remaining > weights[i] {
            for j in 0..r {
                let projection = eig
                    .eigenvectors
                    .column(j)
                    .iter()
                    .zip(&psi[i])
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                let inv = projection / (eig.eigenvalues[j].max(0.) + ridge);
                y_hat += inv * rhs[j];
                leverage += inv * projection;
            }
            let den = 1. - weights[i] * leverage;
            if den > 1e-6 {
                out.push(adjust(i, (y_hat - targets[i] * leverage) / den, peak));
                continue;
            }
        }
        // Refit an exceptional row explicitly near unit leverage.
        let scale = peak_except(i);
        if scale == 0. {
            out.push(adjust(i, 0., 0.));
            continue;
        }
        let (mut a, b, sum) = normal_system(i, scale);
        for j in 0..r {
            a[(j, j)] += 1e-4 * r as f64 * sum / (m - 1) as f64;
        }
        let baseline = a.cholesky().map_or(0., |c| {
            c.solve(&b).dot(&DVector::from_column_slice(&psi[i]))
        });
        out.push(adjust(i, baseline, scale));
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

    let mut out = vec![vec![0.0; d]; m];
    let mut s_col = vec![0.0; m];
    for j in 0..d {
        for (slot, row) in s_col.iter_mut().zip(scores.iter()) {
            *slot = row[j];
        }
        let controlled = loo_spatial_cv_1d(states, payoffs, &s_col, spatial_basis);
        if controlled.iter().any(|v| !v.is_finite()) {
            return Err(DiscontinuousDmlError::InvalidInput(
                "non-finite controlled Delta".into(),
            ));
        }
        for (row, value) in out.iter_mut().zip(controlled) {
            row[j] = value;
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
        || states
            .iter()
            .any(|x| x.len() != d || x.iter().any(|s| !s.is_finite()))
        || payoffs.iter().any(|p| !p.is_finite())
        || hess_scores
            .iter()
            .flatten()
            .flatten()
            .any(|s| !s.is_finite())
        || hess_scores
            .iter()
            .any(|h| h.len() != d || h.iter().any(|r| r.len() != d))
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "non-finite or dimension-mismatched Hessian LRM inputs".to_string(),
        ));
    }

    let mut out = vec![vec![vec![0.0; d]; d]; m];
    let mut q_col = vec![0.0; m];
    for j in 0..d {
        for l in j..d {
            for i in 0..m {
                q_col[i] = hess_scores[i][j][l].midpoint(hess_scores[i][l][j]);
            }
            let controlled = loo_spatial_cv_1d(states, payoffs, &q_col, spatial_basis);
            if controlled.iter().any(|v| !v.is_finite()) {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "non-finite controlled Gamma".into(),
                ));
            }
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
) -> Result<Vec<Vec<f64>>, DiscontinuousDmlError> {
    let mut omega_inv = cholesky_invert(l_corr);
    for (i, (row, &v)) in omega_inv.iter_mut().zip(vols).enumerate() {
        for (entry, &w) in row.iter_mut().zip(vols) {
            let variance = v * w * maturity;
            *entry /= if variance.is_normal() {
                variance
            } else {
                (v * maturity.sqrt()) * (w * maturity.sqrt())
            };
        }
        if row[i] <= 0. || row.iter().any(|x| !x.is_finite()) {
            return Err(DiscontinuousDmlError::InvalidInput(
                "unrepresentable terminal precision matrix".into(),
            ));
        }
    }
    Ok(omega_inv)
}

fn checked_scores(
    scores: (Vec<f64>, Vec<Vec<f64>>),
) -> Result<(Vec<f64>, Vec<Vec<f64>>), DiscontinuousDmlError> {
    if scores
        .0
        .iter()
        .chain(scores.1.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "non-finite terminal likelihood score".into(),
        ));
    }
    Ok(scores)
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
    let l_corr = validate_and_factor_correlation(correlation, d)?;
    let omega_inv = scaled_covariance_inverse_from_factor(&l_corr, vols, maturity)?;
    let w: Vec<_> = (0..d)
        .map(|j| {
            let drift = (rate - div_yields[j] - 0.5 * vols[j] * vols[j]) * maturity;
            log_ratio(terminal[j], spot[j]) - drift
        })
        .collect();
    checked_scores(terminal_scores_from_innovation(
        &w,
        1.,
        &omega_inv,
        Some(spot),
    ))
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
    let l_corr = validate_and_factor_correlation(correlation, d)?;
    let omega_inv = scaled_covariance_inverse_from_factor(&l_corr, vols, maturity)?;
    let w: Vec<_> = (0..d)
        .map(|j| terminal[j] - spot[j] - drifts[j] * maturity)
        .collect();
    checked_scores(terminal_scores_from_innovation(&w, 1., &omega_inv, None))
}

fn terminal_scores_from_innovation(
    shock: &[f64],
    sign: f64,
    omega_inv: &[Vec<f64>],
    log_spots: Option<&[f64]>,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let d = shock.len();
    let mut score1 = vec![0.; d];
    for j in 0..d {
        let u = omega_inv[j]
            .iter()
            .zip(shock)
            .map(|(a, w)| a * w)
            .sum::<f64>();
        score1[j] = sign * u / log_spots.map_or(1., |x| x[j]);
    }
    let mut score2 = vec![vec![0.; d]; d];
    for j in 0..d {
        for l in 0..d {
            let precision = log_spots.map_or(omega_inv[j][l], |x| {
                let scale = x[j] * x[l];
                if scale.is_normal() {
                    omega_inv[j][l] / scale
                } else {
                    (Wide::from_f64(omega_inv[j][l]) / x[j] / x[l]).to_f64()
                }
            });
            score2[j][l] = score1[j] * score1[l] - precision;
        }
        if let Some(spot) = log_spots {
            score2[j][j] -= score1[j] / spot[j];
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
    let d2 =
        (log_ratio(spot, strike) + (rate - div_yield - 0.5 * vol * vol) * maturity) / vol_sqrt_t;
    let d1 = d2 + vol_sqrt_t;
    let price = df * d2.norm_cdf();
    let density = df * d2.norm_pdf();
    let denominator = spot * spot * vol * vol * maturity;
    let (delta, gamma) = if density.is_normal() && denominator.is_normal() {
        (density / (spot * vol_sqrt_t), -density * d1 / denominator)
    } else if d2.is_infinite() {
        (0.0, 0.0)
    } else {
        // Either the Gaussian density or the spot square can leave the binary64
        // range before the final sensitivity is expressed in spot units.
        let log_density = Wide::from_f64(-rate) * maturity - Wide::from_f64(0.5) * d2 * d2;
        let delta = scaled_exp(log_density) / std::f64::consts::TAU.sqrt() / spot / vol_sqrt_t;
        (delta.to_f64(), (-delta * d1 / spot / vol_sqrt_t).to_f64())
    };
    if !price.is_finite() || !delta.is_finite() || !gamma.is_finite() {
        return Err(DiscontinuousDmlError::InvalidInput(
            "non-finite analytical digital price or risk".into(),
        ));
    }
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
    let omega_inv = scaled_covariance_inverse_from_factor(&l_corr, &spec.vols, spec.maturity)?;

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
    let mut paired_center = 0.;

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
                shock[j] = spec.vols[j] * sqrt_t * s;
            }
        };

        // Scores use the actual Gaussian increment. Recovering it from a rounded
        // terminal state breaks antithetic cancellation at short expiries.
        let lognormal = spec.law == TerminalDiffusionLaw::BlackScholes;
        let eval_draw = |sign: f64, shock: &[f64], x_out: &mut [f64]| {
            for j in 0..d {
                x_out[j] = if lognormal {
                    let drift =
                        (spec.rate - spec.div_yields[j] - 0.5 * spec.vols[j] * spec.vols[j])
                            * spec.maturity;
                    x0[j] * (drift + sign * shock[j]).exp()
                } else {
                    x0[j] + spec.div_yields[j] * spec.maturity + sign * shock[j]
                };
                if !x_out[j].is_finite() || (lognormal && x_out[j] <= 0.) {
                    return Err(DiscontinuousDmlError::InvalidInput(
                        "invalid simulated terminal state".into(),
                    ));
                }
            }
            let (raw_pay, mut pw) = spec.payoff.evaluate_and_naive_pathwise(x_out);
            for (j, v) in pw.iter_mut().enumerate() {
                *v *= df;
                if lognormal {
                    *v *= x_out[j] / x0[j];
                }
            }
            let (s1, s2) = terminal_scores_from_innovation(
                shock,
                sign,
                &omega_inv,
                lognormal.then_some(x0.as_slice()),
            );
            Ok((df * raw_pay, pw, s1, s2))
        };

        draw_correlated(stride, &mut corr_z);
        // A scalar control fit is invariant to a common cash shift. Subtract
        // the deterministic payoff before multiplying by short-expiry scores.
        if i == 0 && spec.antithetic_subpaths && spec.spot_lower == spec.spot_upper {
            paired_center = eval_draw(0., &corr_z, &mut x_term)?.0;
        }
        let (g_pos, pw_pos, s1_pos, s2_pos) = eval_draw(1.0, &corr_z, &mut x_term)?;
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
            let (g_neg, pw_neg, _, s2_neg) = eval_draw(-1.0, &corr_z, &mut x_term)?;
            draw_correlated(2 * stride, &mut corr_z);
            let (g_pos2, pw_pos2, s1_pos2, s2_pos2) = eval_draw(1.0, &corr_z, &mut x_term)?;
            let (g_neg2, pw_neg2, _, s2_neg2) = eval_draw(-1.0, &corr_z, &mut x_term)?;

            let g_avg = 0.25 * (g_pos + g_neg + g_pos2 + g_neg2);
            let pw_avg: Vec<f64> = (0..d)
                .map(|j| 0.25 * (pw_pos[j] + pw_neg[j] + pw_pos2[j] + pw_neg2[j]))
                .collect();
            payoffs.push(g_avg);
            naive_pw.push(pw_avg);
            raw_s1.push(
                (0..d)
                    .map(|j| 0.25 * ((g_pos - g_neg) * s1_pos[j] + (g_pos2 - g_neg2) * s1_pos2[j]))
                    .collect(),
            );
            raw_s2.push(
                (0..d)
                    .map(|j| {
                        (0..d)
                            .map(|l| {
                                0.25 * ((g_pos - paired_center) * s2_pos[j][l]
                                    + (g_neg - paired_center) * s2_neg[j][l]
                                    + (g_pos2 - paired_center) * s2_pos2[j][l]
                                    + (g_neg2 - paired_center) * s2_neg2[j][l])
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
                let adj = loo_cv(&states, &y_col, &c_col, Some(paired_center));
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

    DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    }
    .checked()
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

fn validate_path_shape(samples: usize, steps: usize) -> Result<(), DiscontinuousDmlError> {
    // The second Heston stream starts at 16 + steps, consuming ceil(steps / 4) counters.
    if samples > isize::MAX as usize / size_of::<Vec<f64>>()
        || steps > isize::MAX as usize / size_of::<f64>()
        || steps.saturating_add(steps.div_ceil(4)) > u32::MAX as usize - 16
    {
        return Err(DiscontinuousDmlError::InvalidInput(
            "sample shape exceeds storage or counter range".into(),
        ));
    }
    Ok(())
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

    DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    }
    .checked()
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
    validate_path_shape(spec.n_samples, m_steps)?;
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
    validate_path_shape(spec.n_samples, n_grid_steps)?;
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

    validate_path_shape(spec.n_samples, spec.n_steps)?;
    match spec.mode {
        DiscontinuousScoreMode::MalliavinEulerLrm => generate_malliavin_euler_dataset(spec),
        DiscontinuousScoreMode::HybridPwLr => generate_hybrid_pw_lr_dataset(spec),
        _ => Err(DiscontinuousDmlError::InvalidInput(
            "EulerDiscontinuousSpec mode must be MalliavinEulerLrm or HybridPwLr".to_string(),
        )),
    }
}

fn build_localized_weights(n_steps: usize, power: f64) -> Vec<f64> {
    let mut weights: Vec<f64> = (1..=n_steps)
        .map(|k| (k as f64 / n_steps as f64).powf(power))
        .collect();
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum;
    }
    weights
}

// For X' = m + s Z, differentiate the Gaussian log density at fixed X'.
// Return the score and its pathwise derivative at fixed Z for the split Gamma.
fn gaussian_step_score(m: Dual2<1>, s: Dual2<1>, z: f64) -> (f64, f64) {
    let q = z * z - 1.;
    let score = (m.d1[0] * z + s.d1[0] * q) / s.val;
    let derivative = (m.d2[0][0] * z + s.d2[0][0] * q - s.d1[0] * score) / s.val;
    (score, derivative)
}

// The second likelihood ratio holds the endpoint fixed, so Z also changes.
fn gaussian_likelihood_ratios(m: Dual2<1>, s: Dual2<1>, z: f64) -> (f64, f64) {
    let (score, derivative) = gaussian_step_score(m, s, z);
    let dz = -(m.d1[0] + s.d1[0] * z) / s.val;
    let ds_dz = (m.d1[0] + 2. * s.d1[0] * z) / s.val;
    (score, score * score + derivative + ds_dz * dz)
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
            let sigma_cond = var_perp_sum.sqrt();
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
        let half = n_steps / 2;
        let a_full = build_localized_weights(n_steps, spec.localization_power);
        let a_first = build_localized_weights(half, spec.localization_power);
        let a_second = build_localized_weights(n_steps - half, spec.localization_power);

        let mut z_steps = vec![0.0; n_steps];
        for i in 0..m_samples {
            let u0 = rng.uniform4(i as u64, 0)[0];
            let s0 = spec.spot_lower + u0 * (spec.spot_upper - spec.spot_lower);
            draw_normals(&rng, i as u64, 16, n_steps, &mut z_steps);

            // Average the discrete transition scores (Glasserman–Karmarkar,
            // §3.6). For Gamma, differentiate the first-half weight and use
            // an independent second-half score for the remaining payoff.
            let mut x = Dual2::<1>::variable(s0, 0);
            let (mut pi_full, mut pi_first, mut dpi_first, mut pi_second) = (0., 0., 0., 0.);
            for (k, &z) in z_steps.iter().enumerate() {
                let (mu, sigma) = spec.model.drift_and_diff(x);
                let mean = x + mu * dt;
                let (score, dscore) = gaussian_step_score(mean, sigma * sqrt_dt, z);
                pi_full += a_full[k] * score;
                if k < half {
                    pi_first += a_first[k] * score;
                    dpi_first += a_first[k] * dscore;
                } else {
                    pi_second += a_second[k - half] * score;
                }
                x = mean + sigma * (sqrt_dt * z);
            }
            let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(&[x.val]);
            let g = df * raw_pay;
            let pw = df * pw_grad[0] * x.d1[0];
            let score2 = pi_first * pi_second + dpi_first;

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

    DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    }
    .checked()
}

fn conditional_gaussian_step_payoff<T: Real>(
    mean_t: T,
    std_t: T,
    df: f64,
    payoff: &DiscontinuousPayoffKind,
) -> T {
    match *payoff {
        DiscontinuousPayoffKind::DigitalCall { strike } => {
            let d = (mean_t - strike) / std_t;
            d.norm_cdf() * df
        }
        DiscontinuousPayoffKind::DigitalPut { strike } => {
            let d = (T::from_f64(strike) - mean_t) / std_t;
            d.norm_cdf() * df
        }
        DiscontinuousPayoffKind::VanillaCall { strike } => {
            let diff = mean_t - strike;
            let d = diff / std_t;
            (diff * d.norm_cdf() + std_t * d.norm_pdf()) * df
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
    match *payoff {
        DiscontinuousPayoffKind::DigitalCall { strike } if strike <= 0. => T::from_f64(df),
        DiscontinuousPayoffKind::DigitalPut { strike } if strike <= 0. => T::zero(),
        DiscontinuousPayoffKind::VanillaCall { strike } if strike <= 0. => {
            ((log_mean + log_std * log_std * 0.5).exp() - strike) * df
        }
        DiscontinuousPayoffKind::DigitalCall { strike } => {
            let d2 = (log_mean - strike.ln()) / log_std;
            d2.norm_cdf() * df
        }
        DiscontinuousPayoffKind::DigitalPut { strike } => {
            let d2 = (T::from_f64(strike.ln()) - log_mean) / log_std;
            d2.norm_cdf() * df
        }
        DiscontinuousPayoffKind::VanillaCall { strike } => {
            let forward = (log_mean + log_std * log_std * 0.5).exp();
            let d2 = (log_mean - strike.ln()) / log_std;
            let d1 = d2 + log_std;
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
            let log_std = Dual2::<1>::from_f64(rho_perp * sv_last * sqrt_dt);
            let cond_val = conditional_lognormal_step_payoff(log_mean, log_std, df, &spec.payoff);

            let s_t = s_prev.val
                * ((rate - div_yield - 0.5 * v_last) * dt
                    + sv_last * (rho * dw_v_last + rho_perp * sqrt_dt * zp[n_steps - 1]))
                    .exp();
            let (raw_pay, pw_grad) = spec.payoff.evaluate_and_naive_pathwise(&[s_t]);
            let (s1, s2) = gaussian_likelihood_ratios(log_mean, log_std, zp[n_steps - 1]);

            states.push(vec![s0]);
            payoffs.push(cond_val.val);
            delta_labels.push(vec![cond_val.d1[0]]);
            gamma_labels.push(vec![vec![cond_val.d2[0][0]]]);
            unctrl_d.push(vec![df * raw_pay * s1]);
            unctrl_g.push(vec![vec![df * raw_pay * s2]]);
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
            let (s1, s2) = gaussian_likelihood_ratios(mean_t, std_t, z_steps[n_steps - 1]);

            states.push(vec![s0]);
            payoffs.push(cond_jet.val);
            delta_labels.push(vec![cond_jet.d1[0]]);
            gamma_labels.push(vec![vec![cond_jet.d2[0][0]]]);
            unctrl_d.push(vec![df * raw_pay * s1]);
            unctrl_g.push(vec![vec![df * raw_pay * s2]]);
            let dx_t = mean_t.d1[0] + std_t.d1[0] * z_steps[n_steps - 1];
            naive_pw.push(vec![df * pw_grad[0] * dx_t]);
        }
    }

    DiscontinuousTrainingDataset {
        states,
        payoffs,
        delta_labels,
        gamma_labels,
        uncontrolled_delta_labels: unctrl_d,
        uncontrolled_gamma_labels: unctrl_g,
        naive_pathwise_delta_labels: naive_pw,
    }
    .checked()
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
        let ds = generate_euler_discontinuous_dataset(&EulerDiscontinuousSpec {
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
    if !v0.is_finite() || !delta.is_finite() || !gamma.is_finite() {
        return Err(DiscontinuousDmlError::InvalidInput(
            "non-finite Euler finite difference".into(),
        ));
    }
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
                let (s, s1, e) = sigmoid_and_slope(z);
                let s2 = s1 * (1.0 - 2.0 * s);
                let v = z.max(0.0) + e.ln_1p();
                (v, s, s1, s2)
            }
            Self::Silu => {
                let (s, ds, _) = sigmoid_and_slope(z);
                let d2s = ds * (1.0 - 2.0 * s);
                let d3s = ds * (1.0 - 6.0 * s + 6.0 * s * s);
                let v = z * s;
                let d1 = s + z * ds;
                let d2 = 2.0 * ds + z * d2s;
                let d3 = 3.0 * d2s + z * d3s;
                (v, d1, d2, d3)
            }
            Self::Tanh => {
                let (t, u) = tanh_and_slope(z);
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
                let (s, s1, e) = sigmoid_and_slope(z);
                let v = if z.val() >= 0.0 {
                    z + e.ln_1p()
                } else {
                    e.ln_1p()
                };
                (v, s, s1)
            }
            Self::Silu => {
                let (s, ds, _) = sigmoid_and_slope(z);
                let d2s = ds * (T::one() - s * 2.0);
                (z * s, s + z * ds, ds * 2.0 + z * d2s)
            }
            Self::Tanh => {
                let (t, u) = tanh_and_slope(z);
                (t, u, u * t * (-2.0))
            }
        }
    }
}

// Keep the small exponential even when the activation rounds to one.
#[inline]
fn sigmoid_and_slope<T: Real>(z: T) -> (T, T, T) {
    let positive = z.val() >= 0.0;
    let e = if positive { -z } else { z }.exp();
    let den = T::one() + e;
    let s = if positive { T::one() } else { e } / den;
    (s, e / (den * den), e)
}

#[inline]
pub(crate) fn tanh_and_slope<T: Real>(z: T) -> (T, T) {
    let t = z.tanh();
    let slope = if z.val().abs() < 2. {
        T::one() - t * t
    } else {
        let e = (-z.abs()).exp();
        let sech = (e * 2.) / (T::one() + e * e);
        sech * sech
    };
    (t, slope)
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
    /// Train on standardized values and derivatives (Huge & Savine 2020).
    /// Each Delta and Gamma residual is divided by its own standardized label
    /// RMS, floored at one. With `false`, all residuals are in physical units.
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

fn network_parameters(d: usize, hidden: &[usize]) -> Option<usize> {
    if d == 0 || hidden.is_empty() || hidden.contains(&0) {
        return None;
    }
    let limit = isize::MAX as usize / size_of::<f64>();
    let (mut count, mut prev) = (0usize, d);
    for &width in hidden {
        // Each row needs a representable last Philox block and per-unit Hessian.
        if u32::try_from((width - 1) / 4).is_err()
            || width > limit / d / d
            || width > isize::MAX as usize / size_of::<Vec<f64>>()
        {
            return None;
        }
        count = count.checked_add(width.checked_mul(prev.checked_add(1)?)?)?;
        prev = width;
    }
    count.checked_add(prev + 1).filter(|n| *n <= limit)
}

// Rescale an output derivative or its adjoint in one step if forming the
// physical-unit conversion first would erase a finite result.
fn physical_derivative<T: Real>(v: T, y: f64, x1: f64, x2: f64) -> T {
    let area = x1 * x2;
    let factor = y / area;
    if area.is_normal() && factor.is_normal() {
        v * factor
    } else {
        T::sum_products(&[(Wide::from_f64(y) / x1 / x2, [v])])
    }
}

// In physical units the prediction is D * sy/(sx_i sx_j). Balancing divides
// both sides by max(sy/(sx_i sx_j), RMS(label)), separately for each pair.
#[derive(Clone, Copy)]
enum DerivativeUnits {
    Physical { y: f64, x1: f64, x2: f64 },
    Balanced { prediction: f64, label: Wide },
}

fn label_rms(labels: impl ExactSizeIterator<Item = f64> + Clone) -> Wide {
    let peak = labels.clone().map(f64::abs).fold(0., f64::max);
    if peak == 0. {
        return Wide::ZERO;
    }
    let n = labels.len() as f64;
    Wide::from_f64(peak) * (labels.map(|z| (z / peak).powi(2)).sum::<f64>() / n).sqrt()
}

// Measure the active derivative targets in cash units at payoff roots.
fn derivative_cash_scale(
    delta: &[Vec<f64>],
    gamma: &[Vec<Vec<f64>>],
    scales: &[f64],
    config: &SecondOrderTwinNetConfig,
) -> Wide {
    let mut scale = Wide::ZERO;
    let mut include = |v: Wide| {
        if (v - scale).hi > 0. {
            scale = v;
        }
    };
    for (i, &xi) in scales.iter().enumerate() {
        if config.w_delta > 0. {
            include(label_rms(delta.iter().map(|z| z[i])) * xi);
        }
        if config.w_gamma > 0. {
            for (j, &xj) in scales.iter().enumerate() {
                include(label_rms(gamma.iter().map(|z| z[i][j])) * xi * xj);
            }
        }
    }
    scale
}

impl DerivativeUnits {
    fn new(
        y: f64,
        x1: f64,
        x2: f64,
        labels: impl ExactSizeIterator<Item = f64> + Clone,
        balance: bool,
    ) -> Self {
        if !balance {
            return Self::Physical { y, x1, x2 };
        }
        let unit = Wide::from_f64(y) / x1 / x2;
        let one = Wide::from_f64(1.);
        let rms = label_rms(labels);
        if (rms - unit).hi > 0. {
            return Self::Balanced {
                prediction: (unit / rms).to_f64(),
                label: one / rms,
            };
        }
        Self::Balanced {
            prediction: 1.,
            label: one / unit,
        }
    }

    fn accumulate(self, predicted: f64, target: f64, weight: f64, loss: &mut f64) -> f64 {
        let convert = |value| match self {
            Self::Physical { y, x1, x2 } => physical_derivative(value, y, x1, x2),
            Self::Balanced { prediction, .. } => value * prediction,
        };
        let target = match self {
            Self::Physical { .. } => target,
            Self::Balanced { label, .. } => {
                let f = label.to_f64();
                if f.is_normal() {
                    f * target
                } else {
                    (label * target).to_f64()
                }
            }
        };
        let error = convert(predicted) - target;
        *loss += weight * error * error;
        convert(2. * (weight * error))
    }
}

struct TwinLoss {
    weights: [f64; 3],
    ridge: f64,
    balance: bool,
    delta: Vec<DerivativeUnits>,
    gamma: Vec<DerivativeUnits>,
}

impl SecondOrderTwinNet {
    fn loss_units(
        &self,
        delta: &[Vec<f64>],
        gamma: &[Vec<Vec<f64>>],
        weights: [f64; 3],
        ridge: f64,
        balance: bool,
    ) -> TwinLoss {
        let d = self.input_dim;
        let mut d_units = Vec::with_capacity(d);
        let mut g_units = Vec::with_capacity(d * d);
        for (i, &x1) in self.x_std.iter().enumerate() {
            d_units.push(DerivativeUnits::new(
                self.y_std,
                x1,
                1.,
                delta.iter().map(|z| z[i]),
                balance,
            ));
            for (j, &x2) in self.x_std.iter().enumerate() {
                g_units.push(DerivativeUnits::new(
                    self.y_std,
                    x1,
                    x2,
                    gamma.iter().map(|z| z[i][j]),
                    balance,
                ));
            }
        }
        TwinLoss {
            weights,
            ridge,
            balance,
            delta: d_units,
            gamma: g_units,
        }
    }

    fn validate_shape(&self) -> Result<(), DiscontinuousDmlError> {
        let d = self.input_dim;
        let mut prev = d;
        if network_parameters(d, &self.hidden_dims).is_none()
            || self.hidden_dims.len() != self.weights.len()
            || self.hidden_dims.len() != self.biases.len()
            || self.x_mean.len() != d
            || self.x_std.len() != d
            || self.x_mean.iter().any(|v| !v.is_finite())
            || self.x_std.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !self.y_mean.is_finite()
            || !self.y_std.is_finite()
            || self.y_std <= 0.
        {
            return Err(DiscontinuousDmlError::InvalidNetworkArchitecture(
                "invalid network shape or normalization".into(),
            ));
        }
        for ((&width, layer), bias) in self.hidden_dims.iter().zip(&self.weights).zip(&self.biases)
        {
            if layer.len() != width
                || bias.len() != width
                || layer.iter().any(|row| row.len() != prev)
            {
                return Err(DiscontinuousDmlError::InvalidNetworkArchitecture(
                    "layer shape mismatch".into(),
                ));
            }
            prev = width;
        }
        if self.out_weights.len() != prev {
            return Err(DiscontinuousDmlError::InvalidNetworkArchitecture(
                "output shape mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Initializes a [`SecondOrderTwinNet`] with deterministic Xavier-normal weights.
    pub fn new(
        input_dim: usize,
        hidden_dims: Vec<usize>,
        activation: SmoothActivation,
        seed: u64,
    ) -> Result<Self, DiscontinuousDmlError> {
        if network_parameters(input_dim, &hidden_dims).is_none() {
            return Err(DiscontinuousDmlError::InvalidNetworkArchitecture(
                "invalid or unrepresentable input and hidden dimensions".into(),
            ));
        }
        let rng = PhiloxRng::new(seed);
        const OUTPUT_STREAM: u64 = 999_999;
        let mut extra_stream = 1_u64 << 63;
        let mut weights = Vec::with_capacity(hidden_dims.len());
        let mut biases = Vec::with_capacity(hidden_dims.len());
        let mut prev_dim = input_dim;
        for (layer_idx, &out_dim) in hidden_dims.iter().enumerate() {
            let scale = (2.0 / ((prev_dim + out_dim) as f64)).sqrt();
            let mut w_mat = vec![vec![0.0; prev_dim]; out_dim];
            let mut buf = vec![0.0; prev_dim];
            for (r, row) in w_mat.iter_mut().enumerate() {
                // Keep the original layer streams. Reserve a separate range for
                // rows that would spill into the next layer or the output stream.
                let id = (layer_idx as u64)
                    .saturating_mul(10_000)
                    .saturating_add(r as u64);
                let stream = if r < 10_000 && id != OUTPUT_STREAM && id < (1_u64 << 63) {
                    id
                } else {
                    let stream = extra_stream;
                    extra_stream += 1;
                    stream
                };
                draw_normals(&rng, stream, 0, prev_dim, &mut buf);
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
        draw_normals(&rng, OUTPUT_STREAM, 0, last_dim, &mut out_weights);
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
        network_parameters(self.input_dim, &self.hidden_dims).unwrap_or(0)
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
        self.validate_shape()?;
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
            self.validate_shape()?;
            let d = self.input_dim;
            if x.len() != d || x.iter().any(|v| !v.all_lanes_finite()) {
                return Err(DiscontinuousDmlError::InvalidInput(
                    "input state dimension mismatch or non-finite AD lane".to_string(),
                ));
            }

            let mut a: Vec<T> = (0..d)
                .map(|p| standardized_value(x[p], self.x_mean[p], self.x_std[p]))
                .collect();
            let mut j_mat: Vec<Vec<T>> = Vec::new();
            let mut k_ten: Vec<Vec<Vec<T>>> = Vec::new();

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
                        if j_mat.is_empty() {
                            dz[u] = T::from_f64(w_vu);
                            continue;
                        }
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
                .map(|p| physical_derivative(g_std[p], self.y_std, self.x_std[p], 1.))
                .collect();
            let mut gamma = vec![vec![T::zero(); d]; d];
            for p in 0..d {
                for q in p..d {
                    let g_pq =
                        physical_derivative(h_std[p][q], self.y_std, self.x_std[p], self.x_std[q]);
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

    /// Evaluates the exact tri-objective Differential ML loss in physical units
    /// regardless of the scale balancing used during fitting.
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
        self.validate_shape()?;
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
        let loss = self.loss_units(delta_labels, gamma_labels, [w0, w1, w2], ridge, false);
        self.compute_subset_loss_and_gradients(
            states,
            payoffs,
            delta_labels,
            gamma_labels,
            &indices,
            &loss,
            true,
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
        loss: &TwinLoss,
        compute_gradients: bool,
    ) -> Result<(f64, Vec<f64>), DiscontinuousDmlError> {
        let [w0, w1, w2] = loss.weights;
        let ridge = loss.ridge;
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
        // The input Jacobian is the identity and the input Hessian is zero.
        layer_j.push(Vec::new());
        layer_k.push(Vec::new());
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
        let mut g_std = vec![0.0; d];
        let mut h_std = vec![0.0; d2];

        for &sample_idx in batch_indices {
            let x = &states[sample_idx];
            let y_true = payoffs[sample_idx];
            let z1_true = &delta_labels[sample_idx];
            let z2_true = &gamma_labels[sample_idx];

            // Layer 0 initialization: standardized x, J^(0) = I_d, K^(0) = 0.
            for p in 0..d {
                layer_a[0][p] = standardized_value(x[p], self.x_mean[p], self.x_std[p]);
            }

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
                        if l == 0 {
                            dz_v[u] = w_vu;
                            continue;
                        }
                        let j_u = &j_in[u * d..(u + 1) * d];
                        for p in 0..d {
                            dz_v[p] += w_vu * j_u[p];
                        }
                        let k_u = &k_in[u * d2..(u + 1) * d2];
                        for pq in 0..d2 {
                            ddz_v[pq] += w_vu * k_u[pq];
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
                        for q in p..d {
                            let h = s2 * dz_v[p] * dz_v[q] + s1 * ddz_v[p * d + q];
                            k_v[p * d + q] = h;
                            k_v[q * d + p] = h;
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
            g_std.fill(0.);
            h_std.fill(0.);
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

            let (err_v, value_scale) = if loss.balance {
                (
                    f_std - standardized_value(y_true, self.y_mean, self.y_std),
                    1.,
                )
            } else {
                (self.y_mean + self.y_std * f_std - y_true, self.y_std)
            };
            data_loss += w0 * err_v * err_v;
            let bar_f = 2.0 * (w0 * err_v) * value_scale;

            // Reuse the output buffers for adjoints once each residual is scored.
            let bar_g = &mut g_std;
            for p in 0..d {
                bar_g[p] = loss.delta[p].accumulate(bar_g[p], z1_true[p], w1, &mut data_loss);
            }

            let bar_h = &mut h_std;
            for (pq, &target) in z2_true.iter().flatten().enumerate() {
                bar_h[pq] = loss.gamma[pq].accumulate(bar_h[pq], target, w2, &mut data_loss);
            }
            if !compute_gradients {
                continue;
            }
            for p in 0..d {
                for q in p + 1..d {
                    let mean = bar_h[p * d + q].midpoint(bar_h[q * d + p]);
                    bar_h[p * d + q] = mean;
                    bar_h[q * d + p] = mean;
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
                        if l == 0 {
                            gw_row[u] += g_vu + bdz_v[u];
                            continue;
                        }
                        let j_u = &j_in[u * d..(u + 1) * d];
                        for p in 0..d {
                            g_vu += bdz_v[p] * j_u[p];
                        }
                        let k_u = &k_in[u * d2..(u + 1) * d2];
                        for pq in 0..d2 {
                            g_vu += bddz_v[pq] * k_u[pq];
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
        let penalty = theta.iter().map(|&t| ridge * t * t).sum::<f64>();
        let total_loss = data_loss * inv_b + penalty;
        if !total_loss.is_finite() {
            return Err(DiscontinuousDmlError::InvalidInput(
                "non-finite network loss".into(),
            ));
        }
        if !compute_gradients {
            return Ok((total_loss, Vec::new()));
        }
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

        for (g, &th) in flat_grad.iter_mut().zip(theta.iter()) {
            *g += 2.0 * (ridge * th);
        }
        if flat_grad.iter().any(|v| !v.is_finite()) {
            return Err(DiscontinuousDmlError::InvalidInput(
                "non-finite network gradient".into(),
            ));
        }
        Ok((total_loss, flat_grad))
    }

    /// Trains a [`SecondOrderTwinNet`] using deterministic mini-batch / full-batch Adam
    /// with cosine learning-rate annealing and z-score feature/target scaling.
    /// Constant payoffs use the largest active derivative RMS in normalized
    /// state units as their output scale. Flat targets have an exact constant fit.
    /// Returns the lowest full-sample loss among initialization and completed epochs.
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

        let batch_sz = if config.batch_size == 0 {
            m
        } else {
            config.batch_size.min(m)
        };
        let epochs = config.epochs.max(1);
        if epochs > i32::MAX as usize / m.div_ceil(batch_sz) {
            return Err(DiscontinuousDmlError::InvalidInput(
                "Adam step counter overflow".into(),
            ));
        }
        let mut net = Self::new(
            d,
            config.hidden_dims.clone(),
            config.activation,
            config.seed,
        )?;
        (net.x_mean, net.x_std) = state_mean_and_std(states, d);
        if let Some(scale) = ColumnScale::fit(payoffs.iter().copied()) {
            (net.y_mean, net.y_std) = scale.moments();
        } else {
            net.y_mean = payoffs[0];
            // Equal values at the sample points do not imply zero Greeks.
            let size = derivative_cash_scale(delta_labels, gamma_labels, &net.x_std, config);
            if size.is_zero() {
                net.set_parameters_from_slice(&vec![0.; net.num_parameters()])?;
                return Ok(net);
            }
            net.y_std = size.to_f64();
            net.validate_shape()?;
        }
        let loss = net.loss_units(
            delta_labels,
            gamma_labels,
            [config.w_value, config.w_delta, config.w_gamma],
            config.ridge,
            config.balance_label_scales,
        );
        let evaluate = |model: &Self, indices: &[usize], gradients| {
            model.compute_subset_loss_and_gradients(
                states,
                payoffs,
                delta_labels,
                gamma_labels,
                indices,
                &loss,
                gradients,
            )
        };

        let n_params = net.num_parameters();
        let mut theta = net.flatten_parameters();
        let mut m1 = vec![0.0; n_params];
        let mut m2 = vec![0.0; n_params];
        let beta1 = 0.9_f64;
        let beta2 = 0.999_f64;
        let eps = 1e-8_f64;
        let mut step_t = 0_i32;

        let all: Vec<usize> = (0..m).collect();
        let mut order = all.clone();
        let shuffle_rng = PhiloxRng::new(config.seed.wrapping_add(0x9E37_79B9));

        let mut best_loss = f64::INFINITY;
        let mut best_theta = theta.clone();
        let mut checkpoint = |loss: f64, parameters: &[f64]| {
            if loss < best_loss {
                best_loss = loss;
                best_theta.copy_from_slice(parameters);
            }
        };

        for epoch in 0..epochs {
            let progress = if epochs > 1 {
                (epoch as f64) / ((epochs - 1) as f64)
            } else {
                0.0
            };
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            let lr = config.min_learning_rate
                + (config.learning_rate - config.min_learning_rate) * cosine;

            if batch_sz < m {
                // A shuffled epoch mixes losses from several parameter vectors.
                checkpoint(evaluate(&net, &all, false)?.0, &theta);
                // Deterministic Fisher-Yates shuffle via Philox uniforms.
                for idx in (1..m).rev() {
                    let u = shuffle_rng.uniform4(epoch as u64, idx as u32)[0];
                    let swap_idx = ((u * ((idx + 1) as f64)) as usize).min(idx);
                    order.swap(idx, swap_idx);
                }
            }

            for chunk in order.chunks(batch_sz) {
                step_t += 1;
                let (batch_loss, mut grad) = evaluate(&net, chunk, true)?;
                if batch_sz == m {
                    checkpoint(batch_loss, &theta);
                }

                crate::regression::clip_gradient(&mut grad, 10.0);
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
        }
        checkpoint(evaluate(&net, &all, false)?.0, &theta);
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
    /// Scale Delta residual `i` by its domain scale `s_i` and Gamma residual
    /// `ij` by `s_i s_j`. With `false`, use physical derivative units.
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
        self.basis_jet(x, true)
    }

    fn basis_jet<T: Real>(
        &self,
        x: &[T],
        physical: bool,
    ) -> Result<BasisJet2<T>, DiscontinuousDmlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.input_dim;
            if d == 0
                || x.len() != d
                || self
                    .degree
                    .checked_add(1)
                    .is_none_or(|n| n > isize::MAX as usize / size_of::<T>())
                || self.multi_indices.is_empty()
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
                let u = standardized_value(x[r], self.mean[r], self.scale[r]);
                let (v0, v1, v2) = self.basis.eval_1d_jet2(u, self.degree);
                b0_1d.push(v0);
                b1_1d.push(v1);
                b2_1d.push(v2);
            }

            let mut phi0 = vec![T::zero(); k_len];
            let mut phi1 = vec![vec![T::zero(); k_len]; d];
            let mut phi2 = vec![vec![vec![T::zero(); k_len]; d]; d];
            let unit = |j| if physical { self.scale[j] } else { 1. };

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
                    phi1[j][k] = b1_1d[j][alpha[j]] * prod_other / unit(j);
                    phi2[j][j][k] = b2_1d[j][alpha[j]] * prod_other / unit(j) / unit(j);

                    for l in (j + 1)..d {
                        let mut prod_rem = T::one();
                        for r in 0..d {
                            if r != j && r != l {
                                prod_rem *= b0_1d[r][alpha[r]];
                            }
                        }
                        let cross =
                            b1_1d[j][alpha[j]] * b1_1d[l][alpha[l]] * prod_rem / unit(j) / unit(l);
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
                    let distance = states
                        .iter()
                        .map(|x| (x[j] - mean[j]).abs())
                        .fold(0.0_f64, f64::max);
                    if distance == 0. || !distance.is_finite() {
                        std[j]
                    } else {
                        distance
                    }
                })
                .collect(),
            PolynomialBasisKind::Monomial | PolynomialBasisKind::Hermite => std,
        };

        // Check C(d + degree, degree) before enumerating terms or allocating a dense Gram matrix.
        let k_len =
            crate::regression::dense_polynomial_size(d, config.degree).ok_or_else(|| {
                DiscontinuousDmlError::InvalidInput("polynomial design too large".into())
            })?;
        let total_scalar_constraints = m
            * (usize::from(config.w_value > 0.)
                + if config.w_delta > 0.0 { d } else { 0 }
                + if config.w_gamma > 0.0 {
                    d * (d + 1) / 2
                } else {
                    0
                });
        if config.ridge == 0.0 && total_scalar_constraints < k_len {
            return Err(DiscontinuousDmlError::InsufficientSamples(format!(
                "underdetermined unregularized polynomial system: {total_scalar_constraints} constraints < {k_len} basis terms"
            )));
        }

        let proto = Self {
            input_dim: d,
            degree: config.degree,
            basis: config.basis,
            mean,
            scale,
            multi_indices: crate::regression::enumerate_total_degree(d, config.degree).ok_or_else(
                || DiscontinuousDmlError::InvalidInput("polynomial design too large".into()),
            )?,
            coefficients: Vec::new(),
        };

        let mut gram = DMatrix::<f64>::zeros(k_len, k_len);
        let mut rhs = DVector::<f64>::zeros(k_len);
        let mut wide_rhs = None;
        // A common positive multiplier cannot change the minimizer or rank.
        let weight_unit = config
            .w_value
            .max(config.w_delta)
            .max(config.w_gamma)
            .max(config.ridge);

        // A derivative in normalized coordinates already includes its own
        // domain factors. Transform only its target, before forming products.
        let unit = |j| {
            if config.scale_weights_by_domain {
                proto.scale[j]
            } else {
                1.
            }
        };
        let mut add_row = |row: &[f64], label: f64, weight: f64, s1: f64, s2: f64| {
            let weight = weight / weight_unit;
            if weight == 0. {
                return;
            }
            // Stay in caller order. Promote the partial sums only when a
            // response, product or running sum would lose its range.
            if label != 0. {
                let first = label * s1;
                let target = first * s2 * weight;
                let mut p = 0;
                if wide_rhs.is_none() && first.is_normal() && target.is_normal() {
                    while p < k_len {
                        let term = target * row[p];
                        let next = rhs[p] + term;
                        if !next.is_finite() || (row[p] != 0. && !term.is_normal()) {
                            break;
                        }
                        rhs[p] = next;
                        p += 1;
                    }
                }
                if p < k_len {
                    let extended: &mut Vec<Wide> = wide_rhs
                        .get_or_insert_with(|| rhs.iter().copied().map(Wide::from_f64).collect());
                    let target = Wide::from_f64(label) * s1 * s2 * weight;
                    for j in p..k_len {
                        extended[j] = extended[j] + target * row[j];
                    }
                }
            }
            for p in 0..k_len {
                let wp = weight * row[p];
                for q in p..k_len {
                    gram[(p, q)] += wp * row[q];
                }
            }
        };
        for i in 0..m {
            let (value, delta, gamma) =
                proto.basis_jet(&states[i], !config.scale_weights_by_domain)?;
            add_row(&value, payoffs[i], config.w_value, 1., 1.);
            for j in 0..d {
                add_row(&delta[j], delta_labels[i][j], config.w_delta, unit(j), 1.);
                for l in 0..d {
                    add_row(
                        &gamma[j][l],
                        gamma_labels[i][j][l],
                        config.w_gamma,
                        unit(j),
                        unit(l),
                    );
                }
            }
        }

        let inv_m = 1.0 / (m as f64);
        gram *= inv_m;
        // Average before rounding. Shift only an oversized response so a
        // large intercept does not erase smaller, independent sensitivities.
        let mut shift = 0;
        if let Some(mut extended) = wide_rhs {
            for value in &mut extended {
                *value = *value / (m as f64);
                shift = shift.max(value.exp2 - i64::from(f64::MAX_EXP - 1));
            }
            for (v, term) in rhs.iter_mut().zip(extended) {
                *v = term.scale_exp2(-shift).to_f64();
            }
        } else {
            rhs *= inv_m;
        }
        for p in 0..k_len {
            gram[(p, p)] += config.ridge / weight_unit;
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
            .map(|p| chol.l_dirty()[(p, p)])
            .fold(f64::INFINITY, f64::min);
        let max_l_diag = (0..k_len)
            .map(|p| chol.l_dirty()[(p, p)])
            .fold(0.0_f64, f64::max);
        if !min_l_diag.is_finite() || min_l_diag <= 1e-12 * max_l_diag.max(1.0) {
            return Err(DiscontinuousDmlError::SingularDesignMatrix(
                "tri-objective Cholesky factor is ill-conditioned".to_string(),
            ));
        }

        let coefficients: Vec<_> = chol
            .solve(&rhs)
            .iter()
            .map(|&v| Wide::from_f64(v).scale_exp2(shift).to_f64())
            .collect();
        if coefficients.iter().any(|c| !c.is_finite()) {
            return Err(DiscontinuousDmlError::SingularDesignMatrix(
                "non-finite polynomial solution vector".to_string(),
            ));
        }

        Ok(Self {
            coefficients,
            ..proto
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
            let (phi0, phi1, phi2) = self.basis_jet(x, false)?;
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
                delta[j] = physical_derivative(dj, 1., self.scale[j], 1.);
                for l in j..d {
                    let mut gjl = T::zero();
                    for k in 0..k_len {
                        gjl += phi2[j][l][k] * self.coefficients[k];
                    }
                    let g = physical_derivative(gjl, 1., self.scale[j], self.scale[l]);
                    gamma[j][l] = g;
                    gamma[l][j] = g;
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

fn state_mean_and_std(states: &[Vec<f64>], d: usize) -> (Vec<f64>, Vec<f64>) {
    (0..d)
        .map(|j| {
            // A constant nonzero column still carries the quote's units.
            let x = states[0][j];
            ColumnScale::fit(states.iter().map(|x| x[j]))
                .map_or((x, if x == 0. { 1. } else { x.abs() }), |scale| {
                    scale.moments()
                })
        })
        .unzip()
}
