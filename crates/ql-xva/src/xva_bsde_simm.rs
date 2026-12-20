//! Explicit backward Anticipated BSDE (`ABSDE`) coupled XVA solver, twin-MC regression
//! error certification, dynamic pathwise 6-class ISDA SIMM `MVA` with zero-to-par Jacobian
//! pullback, and EU CRR Art. 105 / EBA RTS prudent valuation `AVA`.

use crate::{SimmBucket, compute_isda_simm, compute_isda_simm_6_risk_classes};
use ql_ad::{Real, TapeScope};
use ql_math::{
    norm_cdf,
    sample_moments::{MonteCarloMoments, SampleError},
};
use ql_mc::PhiloxRng;
use std::fmt;

/// Domain error returned by the Anticipated BSDE XVA, dynamic SIMM MVA, and CRR Art. 105 AVA engines.
#[derive(Clone, Debug, PartialEq)]
pub enum AbsdeSimmXvaError {
    /// Financially or mathematically invalid configuration parameter.
    InvalidInput(String),
    /// Slice or tensor dimension mismatch across paths, time steps, or tenors.
    DimensionMismatch(String),
    /// Rank-deficient or non-positive-definite regression Gram matrix.
    SingularRegressionBasis(String),
    /// Singular or ill-conditioned par-rate Jacobian wrt zero/hazard curve pillars.
    SingularParJacobian(String),
    /// Non-finite (`NaN` or `±Inf`) simulated state, valuation, rate, or sensitivity.
    NonFiniteExposure(String),
}

impl fmt::Display for AbsdeSimmXvaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid XVA input: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "XVA dimension mismatch: {msg}"),
            Self::SingularRegressionBasis(msg) => {
                write!(f, "singular BSDE regression basis: {msg}")
            }
            Self::SingularParJacobian(msg) => write!(f, "singular zero-to-par Jacobian: {msg}"),
            Self::NonFiniteExposure(msg) => write!(f, "non-finite XVA exposure or state: {msg}"),
        }
    }
}

impl std::error::Error for AbsdeSimmXvaError {}

fn ensure_all_finite(slice: &[f64], label: &str) -> Result<(), AbsdeSimmXvaError> {
    if slice.iter().any(|x| !x.is_finite()) {
        return Err(AbsdeSimmXvaError::NonFiniteExposure(format!(
            "{label} contains NaN or infinite values"
        )));
    }
    Ok(())
}

fn ensure_real_slice_finite<T: Real>(slice: &[T], label: &str) -> Result<(), AbsdeSimmXvaError> {
    if slice.iter().any(|x| !x.all_lanes_finite()) {
        return Err(AbsdeSimmXvaError::NonFiniteExposure(format!(
            "{label} contains non-finite scalar or derivative lanes"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Self-contained pure-Rust Cholesky, Hermite polynomial basis, and IRLS solvers
// ---------------------------------------------------------------------------

fn generate_total_degree_multi_indices(
    dim: usize,
    max_degree: usize,
    active_coord: &[bool],
) -> Vec<Vec<usize>> {
    let mut result = Vec::new();
    let mut current = vec![0_usize; dim];
    fn recurse(
        coord: usize,
        dim: usize,
        rem_deg: usize,
        active_coord: &[bool],
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if coord == dim {
            out.push(current.clone());
            return;
        }
        let max_d = if active_coord[coord] { rem_deg } else { 0 };
        for d in 0..=max_d {
            current[coord] = d;
            recurse(coord + 1, dim, rem_deg - d, active_coord, current, out);
        }
        current[coord] = 0;
    }
    recurse(0, dim, max_degree, active_coord, &mut current, &mut result);
    result
}

/// Evaluates orthonormalized probabilists' Hermite polynomials `He_n(z) / sqrt(n!)` for `0..=deg`.
fn eval_normalized_hermite_1d(z: f64, max_deg: usize, out: &mut [f64]) {
    out[0] = 1.0;
    if max_deg == 0 {
        return;
    }
    out[1] = z;
    let mut he_prev2 = 1.0;
    let mut he_prev1 = z;
    let mut fact = 1.0;
    for (n, slot) in out.iter_mut().enumerate().take(max_deg + 1).skip(2) {
        let n_f = n as f64;
        let he_n = z * he_prev1 - (n_f - 1.0) * he_prev2;
        fact *= n_f;
        *slot = he_n / fact.sqrt();
        he_prev2 = he_prev1;
        he_prev1 = he_n;
    }
}

struct StandardizedHermiteBasis {
    means: Vec<f64>,
    stds: Vec<f64>,
    multi_indices: Vec<Vec<usize>>,
    max_degree: usize,
}

impl StandardizedHermiteBasis {
    fn from_states(
        states_slice: &[f64],
        n_paths: usize,
        state_dim: usize,
        max_degree: usize,
    ) -> Self {
        let inv_p = 1.0 / n_paths as f64;
        let mut means = vec![0.0; state_dim];
        let mut stds = vec![0.0; state_dim];
        let mut active = vec![false; state_dim];
        for p in 0..n_paths {
            let row = &states_slice[p * state_dim..(p + 1) * state_dim];
            for j in 0..state_dim {
                means[j] += row[j];
            }
        }
        for m in &mut means {
            *m *= inv_p;
        }
        for p in 0..n_paths {
            let row = &states_slice[p * state_dim..(p + 1) * state_dim];
            for j in 0..state_dim {
                let diff = row[j] - means[j];
                stds[j] += diff * diff;
            }
        }
        for j in 0..state_dim {
            let s = (stds[j] * inv_p).sqrt();
            if s > 1e-12 {
                stds[j] = s;
                active[j] = true;
            } else {
                stds[j] = 1.0;
                active[j] = false;
            }
        }
        let multi_indices = generate_total_degree_multi_indices(state_dim, max_degree, &active);
        Self {
            means,
            stds,
            multi_indices,
            max_degree,
        }
    }

    fn num_basis(&self) -> usize {
        self.multi_indices.len()
    }

    /// Evaluates row-major design matrix `phi` of shape `(n_paths, num_basis)`.
    fn eval_design_matrix(&self, states_slice: &[f64], n_paths: usize) -> Vec<f64> {
        let d = self.means.len();
        let nb = self.num_basis();
        let mut design = vec![0.0; n_paths * nb];
        let mut herm_1d = vec![0.0; (self.max_degree + 1) * d];
        for p in 0..n_paths {
            let row = &states_slice[p * d..(p + 1) * d];
            for j in 0..d {
                let z = (row[j] - self.means[j]) / self.stds[j];
                eval_normalized_hermite_1d(
                    z,
                    self.max_degree,
                    &mut herm_1d[j * (self.max_degree + 1)..(j + 1) * (self.max_degree + 1)],
                );
            }
            let out_row = &mut design[p * nb..(p + 1) * nb];
            for (b, idx) in self.multi_indices.iter().enumerate() {
                let mut prod = 1.0;
                for (j, &deg_j) in idx.iter().enumerate() {
                    if deg_j > 0 {
                        prod *= herm_1d[j * (self.max_degree + 1) + deg_j];
                    }
                }
                out_row[b] = prod;
            }
        }
        design
    }
}

fn cholesky_factorize(a: &[f64], n: usize) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    let mut lower = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for m in 0..j {
                sum -= lower[i * n + m] * lower[j * n + m];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(AbsdeSimmXvaError::SingularRegressionBasis(format!(
                        "non-positive Cholesky pivot {sum:.3e} at basis index {i}"
                    )));
                }
                lower[i * n + i] = sum.sqrt();
            } else {
                lower[i * n + j] = sum / lower[j * n + j];
            }
        }
    }
    Ok(lower)
}

fn cholesky_solve(lower: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = rhs[i];
        for j in 0..i {
            s -= lower[i * n + j] * y[j];
        }
        y[i] = s / lower[i * n + i];
    }
    let mut beta = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= lower[j * n + i] * beta[j];
        }
        beta[i] = s / lower[i * n + i];
    }
    beta
}

fn build_gram_cholesky(
    design: &[f64],
    n_paths: usize,
    nb: usize,
    ridge_lambda: f64,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    let inv_p = 1.0 / n_paths as f64;
    let mut gram = vec![0.0; nb * nb];
    for p in 0..n_paths {
        let phi = &design[p * nb..(p + 1) * nb];
        for i in 0..nb {
            let pi = phi[i];
            for j in 0..=i {
                gram[i * nb + j] += pi * phi[j];
            }
        }
    }
    for i in 0..nb {
        for j in 0..=i {
            let v = gram[i * nb + j] * inv_p;
            gram[i * nb + j] = v;
            gram[j * nb + i] = v;
        }
        if i > 0 {
            gram[i * nb + i] += ridge_lambda;
        }
    }
    cholesky_factorize(&gram, nb)
}

fn project_with_cholesky(
    design: &[f64],
    gram_lower: &[f64],
    targets: &[f64],
    n_paths: usize,
    nb: usize,
) -> Vec<f64> {
    let inv_p = 1.0 / n_paths as f64;
    let mut rhs = vec![0.0; nb];
    for p in 0..n_paths {
        let y = targets[p];
        let phi = &design[p * nb..(p + 1) * nb];
        for b in 0..nb {
            rhs[b] += phi[b] * y;
        }
    }
    for r in &mut rhs {
        *r *= inv_p;
    }
    let beta = cholesky_solve(gram_lower, &rhs, nb);
    eval_linear_model(design, &beta, n_paths, nb)
}

fn eval_linear_model(design: &[f64], beta: &[f64], n_paths: usize, nb: usize) -> Vec<f64> {
    let mut pred = vec![0.0; n_paths];
    for p in 0..n_paths {
        let phi = &design[p * nb..(p + 1) * nb];
        let mut acc = 0.0;
        for b in 0..nb {
            acc += phi[b] * beta[b];
        }
        pred[p] = acc;
    }
    pred
}

fn empirical_quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// IRLS majorization-minimization quantile regression for Huber-smoothed pinball loss
/// `\rho_{\alpha, \epsilon}(u) = 0.5 |u|_\epsilon + (\alpha - 0.5) u`.
fn irls_pinball_quantile_regression(
    design: &[f64],
    losses: &[f64],
    n_paths: usize,
    nb: usize,
    alpha: f64,
    huber_epsilon: f64,
    ridge_lambda: f64,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    let inv_p = 1.0 / n_paths as f64;
    let eps = huber_epsilon.max(1e-12);
    let mut beta = vec![0.0; nb];
    beta[0] = empirical_quantile(losses, alpha);

    let max_iters = if nb == 1 { 8 } else { 18 };
    let mut w_gram = vec![0.0; nb * nb];
    let mut rhs = vec![0.0; nb];

    for _ in 0..max_iters {
        w_gram.fill(0.0);
        rhs.fill(0.0);
        for p in 0..n_paths {
            let phi = &design[p * nb..(p + 1) * nb];
            let mut pred = 0.0;
            for b in 0..nb {
                pred += phi[b] * beta[b];
            }
            let u = losses[p] - pred;
            let w = 0.5 / u.abs().max(eps);
            let r_term = w * losses[p] + (alpha - 0.5);
            for i in 0..nb {
                let pi = phi[i];
                rhs[i] += r_term * pi;
                let w_pi = w * pi;
                for j in 0..=i {
                    w_gram[i * nb + j] += w_pi * phi[j];
                }
            }
        }
        for i in 0..nb {
            rhs[i] *= inv_p;
            for j in 0..=i {
                let v = w_gram[i * nb + j] * inv_p;
                w_gram[i * nb + j] = v;
                w_gram[j * nb + i] = v;
            }
            if i > 0 {
                w_gram[i * nb + i] += ridge_lambda;
            }
        }
        let lower = cholesky_factorize(&w_gram, nb)?;
        let next_beta = cholesky_solve(&lower, &rhs, nb);
        let max_step = beta
            .iter()
            .zip(&next_beta)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        beta = next_beta;
        if max_step <= 1e-9 * (1.0 + beta[0].abs()) {
            break;
        }
    }
    Ok(eval_linear_model(design, &beta, n_paths, nb))
}

/// Fits a standardized probabilists' Hermite ridge regression surface on `(states_train, targets_train)`
/// and evaluates the fitted conditional expectation on `states_eval`.
pub fn fit_hermite_ridge_regression(
    states_train: &[f64],
    targets_train: &[f64],
    states_eval: &[f64],
    state_dim: usize,
    polynomial_degree: usize,
    ridge_lambda: f64,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    if state_dim == 0 || polynomial_degree == 0 || polynomial_degree > 8 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "state_dim must be >= 1 and polynomial_degree in 1..=8".into(),
        ));
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "ridge_lambda must be finite and non-negative".into(),
        ));
    }
    let n_train = targets_train.len();
    if n_train < 2 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "regression requires at least 2 training paths".into(),
        ));
    }
    if states_train.len() != n_train * state_dim || !states_eval.len().is_multiple_of(state_dim) {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "state slice length must be a multiple of state_dim matching target count".into(),
        ));
    }
    let n_eval = states_eval.len() / state_dim;
    if n_eval == 0 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "states_eval must contain at least 1 evaluation path".into(),
        ));
    }
    ensure_all_finite(states_train, "states_train")?;
    ensure_all_finite(targets_train, "targets_train")?;
    ensure_all_finite(states_eval, "states_eval")?;

    let basis =
        StandardizedHermiteBasis::from_states(states_train, n_train, state_dim, polynomial_degree);
    let nb = basis.num_basis();
    let design_train = basis.eval_design_matrix(states_train, n_train);
    let lower = build_gram_cholesky(&design_train, n_train, nb, ridge_lambda)?;

    let inv_p = 1.0 / n_train as f64;
    let mut rhs = vec![0.0; nb];
    for p in 0..n_train {
        let y = targets_train[p];
        let phi = &design_train[p * nb..(p + 1) * nb];
        for b in 0..nb {
            rhs[b] += phi[b] * y;
        }
    }
    for r in &mut rhs {
        *r *= inv_p;
    }
    let beta = cholesky_solve(&lower, &rhs, nb);
    let design_eval = basis.eval_design_matrix(states_eval, n_eval);
    Ok(eval_linear_model(&design_eval, &beta, n_eval, nb))
}

// ---------------------------------------------------------------------------
// Section 1: Abbas-Turki, Crépey & Saadeddine (arXiv:2401.13314) ABSDE XVA Solver
// ---------------------------------------------------------------------------

/// Specification for coupled `CA + KVA` pricing under the Abbas-Turki, Crépey & Saadeddine
/// (`arXiv:2401.13314`) explicit backward Anticipated BSDE (`ABSDE`) framework.
///
/// Array layout convention for `(N + 1)` time grid points (`times.len() == N + 1`) and
/// `P = n_paths` simulated paths:
/// - Scalar cubes (`clean_mtm`, `collateral`, `initial_margin`, `short_rates`,
///   `bank_hazard_rates`, `cpty_hazard_rates`) have length `(N + 1) * P` indexed `[k * P + p]`.
/// - Markovian state cube `states` has length `(N + 1) * P * state_dim` indexed
///   `[(k * P + p) * state_dim + j]`.
#[derive(Clone, Debug, PartialEq)]
pub struct AnticipatedBsdeXvaSpec {
    pub times: Vec<f64>,
    pub n_paths: usize,
    pub state_dim: usize,
    pub states: Vec<f64>,
    pub clean_mtm: Vec<f64>,
    pub collateral: Vec<f64>,
    pub initial_margin: Vec<f64>,
    pub short_rates: Vec<f64>,
    pub bank_hazard_rates: Vec<f64>,
    pub cpty_hazard_rates: Vec<f64>,
    pub bank_lgd: f64,
    pub cpty_lgd: f64,
    pub bilateral_default: bool,
    pub borrowing_spread: f64,
    pub lending_spread: f64,
    pub im_funding_spread: f64,
    pub hurdle_rate: f64,
    pub kva_confidence_alpha: f64,
    pub lookahead_steps_1y: usize,
    pub fungible_capital_offset: bool,
    pub unhedged_clean_fraction: f64,
    pub polynomial_degree: usize,
    pub ridge_lambda: f64,
    pub huber_epsilon: f64,
    pub default_jump_seed: u64,
}

/// Coupled XVA report returned by [`solve_anticipated_bsde_xva`] and [`solve_picard_reference_bsde_xva`].
#[derive(Clone, Debug, PartialEq)]
pub struct AnticipatedBsdeXvaReport {
    pub ca_t0: f64,
    pub kva_t0: f64,
    pub total_xva_t0: f64,
    pub cva_t0: f64,
    pub dva_t0: f64,
    pub fca_t0: f64,
    pub fba_t0: f64,
    pub fva_t0: f64,
    pub mva_t0: f64,
    pub ec_t0: f64,
    pub mean_ca_profile: Vec<f64>,
    pub mean_kva_profile: Vec<f64>,
    pub mean_ec_profile: Vec<f64>,
    pub backward_sweeps: usize,
    pub picard_max_diff_history: Vec<f64>,
}

fn validate_absde_spec(spec: &AnticipatedBsdeXvaSpec) -> Result<(), AbsdeSimmXvaError> {
    let nt = spec.times.len();
    if nt < 2 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "ABSDE time grid must have at least 2 points (N >= 1)".into(),
        ));
    }
    ensure_all_finite(&spec.times, "times")?;
    if spec.times[0] < 0.0 || spec.times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "times must be non-negative and strictly increasing".into(),
        ));
    }
    if spec.n_paths < 2 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "n_paths must be at least 2".into(),
        ));
    }
    if spec.state_dim == 0 || spec.polynomial_degree == 0 || spec.polynomial_degree > 8 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "state_dim must be >= 1 and polynomial_degree in 1..=8".into(),
        ));
    }
    if spec.lookahead_steps_1y == 0 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "lookahead_steps_1y must be >= 1".into(),
        ));
    }
    let expected_scalar = nt
        .checked_mul(spec.n_paths)
        .ok_or_else(|| AbsdeSimmXvaError::DimensionMismatch("grid size overflow".into()))?;
    let expected_states = expected_scalar
        .checked_mul(spec.state_dim)
        .ok_or_else(|| AbsdeSimmXvaError::DimensionMismatch("state cube size overflow".into()))?;

    if spec.states.len() != expected_states {
        return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
            "states length {} != expected {}",
            spec.states.len(),
            expected_states
        )));
    }
    for (slice, name) in [
        (&spec.clean_mtm, "clean_mtm"),
        (&spec.collateral, "collateral"),
        (&spec.initial_margin, "initial_margin"),
        (&spec.short_rates, "short_rates"),
        (&spec.bank_hazard_rates, "bank_hazard_rates"),
        (&spec.cpty_hazard_rates, "cpty_hazard_rates"),
    ] {
        if slice.len() != expected_scalar {
            return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                "{name} length {} != expected {expected_scalar}",
                slice.len()
            )));
        }
        ensure_all_finite(slice, name)?;
    }
    ensure_all_finite(&spec.states, "states")?;

    let scalar_params = [
        spec.bank_lgd,
        spec.cpty_lgd,
        spec.borrowing_spread,
        spec.lending_spread,
        spec.im_funding_spread,
        spec.hurdle_rate,
        spec.kva_confidence_alpha,
        spec.unhedged_clean_fraction,
        spec.ridge_lambda,
        spec.huber_epsilon,
    ];
    ensure_all_finite(&scalar_params, "ABSDE scalar parameters")?;

    if !(0.0..=1.0).contains(&spec.bank_lgd) || !(0.0..=1.0).contains(&spec.cpty_lgd) {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "bank_lgd and cpty_lgd must lie in [0, 1]".into(),
        ));
    }
    if !(0.90..=0.995).contains(&spec.kva_confidence_alpha) {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "kva_confidence_alpha must lie in [0.90, 0.995]".into(),
        ));
    }
    if spec.borrowing_spread < 0.0
        || spec.lending_spread < 0.0
        || spec.im_funding_spread < 0.0
        || spec.hurdle_rate < 0.0
        || spec.ridge_lambda < 0.0
        || spec.huber_epsilon <= 0.0
        || !(0.0..=1.0).contains(&spec.unhedged_clean_fraction)
    {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "funding spreads, hurdle_rate, ridge_lambda must be >= 0, huber_epsilon > 0, and unhedged_clean_fraction in [0, 1]"
                .into(),
        ));
    }
    if spec.initial_margin.iter().any(|&x| x < 0.0)
        || spec.bank_hazard_rates.iter().any(|&x| x < 0.0)
        || spec.cpty_hazard_rates.iter().any(|&x| x < 0.0)
    {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "initial_margin and hazard intensities must be non-negative".into(),
        ));
    }
    Ok(())
}

struct PrecomputedStepRegression {
    design: Vec<f64>,
    gram_lower: Vec<f64>,
    nb: usize,
}

fn precompute_step_regressions(
    spec: &AnticipatedBsdeXvaSpec,
) -> Result<Vec<PrecomputedStepRegression>, AbsdeSimmXvaError> {
    let n_steps = spec.times.len() - 1;
    let p = spec.n_paths;
    let d = spec.state_dim;
    let mut steps = Vec::with_capacity(n_steps);
    for k in 0..n_steps {
        let state_slice = &spec.states[k * p * d..(k + 1) * p * d];
        let basis =
            StandardizedHermiteBasis::from_states(state_slice, p, d, spec.polynomial_degree);
        let nb = basis.num_basis();
        let design = basis.eval_design_matrix(state_slice, p);
        let gram_lower = build_gram_cholesky(&design, p, nb, spec.ridge_lambda)?;
        steps.push(PrecomputedStepRegression {
            design,
            gram_lower,
            nb,
        });
    }
    Ok(steps)
}

#[allow(clippy::too_many_arguments)]
fn compute_lookahead_economic_capital(
    spec: &AnticipatedBsdeXvaSpec,
    step_reg: &PrecomputedStepRegression,
    k: usize,
    ca_grid: &[f64],
    kva_grid: &[f64],
    ca_driver_grid: &[f64],
    rng: &PhiloxRng,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    let n_steps = spec.times.len() - 1;
    let p_count = spec.n_paths;
    let k_hor = (k + spec.lookahead_steps_1y).min(n_steps);

    let mut raw_clean = vec![0.0; p_count];
    let mut raw_xva = vec![0.0; p_count];
    let mut jump_loss = vec![0.0; p_count];

    for p in 0..p_count {
        let mut rf_disc = 1.0;
        let mut risky_disc = 1.0;
        let mut cum_lambda_c = 0.0;
        let mut weighted_lgd_exp = 0.0;
        let mut future_ca_cf = 0.0;

        for j in k..k_hor {
            let dt_j = spec.times[j + 1] - spec.times[j];
            let idx = j * p_count + p;
            let r_j = spec.short_rates[idx];
            let lc_j = spec.cpty_hazard_rates[idx];
            let lb_j = spec.bank_hazard_rates[idx];

            if j > k {
                future_ca_cf += risky_disc * ca_driver_grid[idx];
            }

            let unmargined =
                (spec.clean_mtm[idx] - spec.collateral[idx] - spec.initial_margin[idx]).max(0.0);
            let lam_dt = lc_j * dt_j;
            cum_lambda_c += lam_dt;
            weighted_lgd_exp += risky_disc * lam_dt * spec.cpty_lgd * unmargined;

            rf_disc *= (-r_j * dt_j).exp();
            risky_disc *= (-(r_j + lc_j + lb_j) * dt_j).exp();
        }

        let idx_k = k * p_count + p;
        let idx_hor = k_hor * p_count + p;
        raw_clean[p] = spec.unhedged_clean_fraction
            * (spec.clean_mtm[idx_k] - rf_disc * spec.clean_mtm[idx_hor]);

        let dt_k = spec.times[k + 1] - spec.times[k];
        let d_k = (-(spec.short_rates[idx_k]
            + spec.cpty_hazard_rates[idx_k]
            + spec.bank_hazard_rates[idx_k])
            * dt_k)
            .exp();
        raw_xva[p] =
            risky_disc * ca_grid[idx_hor] + future_ca_cf + d_k * kva_grid[(k + 1) * p_count + p];

        if cum_lambda_c > 1e-14 {
            let p_def = -(-cum_lambda_c).exp_m1();
            let avg_lgd_loss = weighted_lgd_exp / cum_lambda_c;
            let u = norm_cdf(rng.normal4(p as u64, k as u32)[0]);
            let indicator = if u < p_def { 1.0 } else { 0.0 };
            jump_loss[p] = avg_lgd_loss * (indicator - p_def);
        }
    }

    let mean_clean = if spec.unhedged_clean_fraction > 0.0 {
        project_with_cholesky(
            &step_reg.design,
            &step_reg.gram_lower,
            &raw_clean,
            p_count,
            step_reg.nb,
        )
    } else {
        vec![0.0; p_count]
    };
    let mean_xva = project_with_cholesky(
        &step_reg.design,
        &step_reg.gram_lower,
        &raw_xva,
        p_count,
        step_reg.nb,
    );

    let mut losses = vec![0.0; p_count];
    for p in 0..p_count {
        losses[p] = (raw_clean[p] - mean_clean[p]) + (raw_xva[p] - mean_xva[p]) + jump_loss[p];
    }

    let q_hat = irls_pinball_quantile_regression(
        &step_reg.design,
        &losses,
        p_count,
        step_reg.nb,
        spec.kva_confidence_alpha,
        spec.huber_epsilon,
        spec.ridge_lambda,
    )?;

    let tail_scale = 1.0 / (1.0 - spec.kva_confidence_alpha);
    let mut excess = vec![0.0; p_count];
    for p in 0..p_count {
        excess[p] = q_hat[p] + tail_scale * (losses[p] - q_hat[p]).max(0.0);
    }
    let es_hat = project_with_cholesky(
        &step_reg.design,
        &step_reg.gram_lower,
        &excess,
        p_count,
        step_reg.nb,
    );
    Ok(es_hat.into_iter().map(|v| v.max(0.0)).collect())
}

struct BsdeSweepState {
    ca_grid: Vec<f64>,
    kva_grid: Vec<f64>,
    ca_driver_grid: Vec<f64>,
    cva_slice0: Vec<f64>,
    dva_slice0: Vec<f64>,
    fca_slice0: Vec<f64>,
    fba_slice0: Vec<f64>,
    mva_slice0: Vec<f64>,
}

fn build_absde_report(
    nt: usize,
    p_count: usize,
    state: &BsdeSweepState,
    ec_grid: &[f64],
    backward_sweeps: usize,
    picard_max_diff_history: Vec<f64>,
) -> AnticipatedBsdeXvaReport {
    let inv_p = 1.0 / p_count as f64;
    let mean_slice = |grid: &[f64], k: usize| -> f64 {
        grid[k * p_count..(k + 1) * p_count].iter().sum::<f64>() * inv_p
    };
    let mean_ca_profile: Vec<f64> = (0..nt).map(|k| mean_slice(&state.ca_grid, k)).collect();
    let mean_kva_profile: Vec<f64> = (0..nt).map(|k| mean_slice(&state.kva_grid, k)).collect();
    let mean_ec_profile: Vec<f64> = (0..nt).map(|k| mean_slice(ec_grid, k)).collect();

    let ca_t0 = mean_ca_profile[0];
    let kva_t0 = mean_kva_profile[0];
    let ec_t0 = mean_ec_profile[0];
    let cva_t0 = state.cva_slice0.iter().sum::<f64>() * inv_p;
    let dva_t0 = state.dva_slice0.iter().sum::<f64>() * inv_p;
    let fca_t0 = state.fca_slice0.iter().sum::<f64>() * inv_p;
    let fba_t0 = state.fba_slice0.iter().sum::<f64>() * inv_p;
    let mva_t0 = state.mva_slice0.iter().sum::<f64>() * inv_p;
    let fva_t0 = fca_t0 - fba_t0;

    AnticipatedBsdeXvaReport {
        ca_t0,
        kva_t0,
        total_xva_t0: ca_t0 + kva_t0,
        cva_t0,
        dva_t0,
        fca_t0,
        fba_t0,
        fva_t0,
        mva_t0,
        ec_t0,
        mean_ca_profile,
        mean_kva_profile,
        mean_ec_profile,
        backward_sweeps,
        picard_max_diff_history,
    }
}

fn run_bsde_backward_sweep(
    spec: &AnticipatedBsdeXvaSpec,
    step_regs: &[PrecomputedStepRegression],
    rng: &PhiloxRng,
    frozen_prev: Option<(&[f64], &[f64], &[f64])>,
    ec_grid: &mut [f64],
) -> Result<BsdeSweepState, AbsdeSimmXvaError> {
    let nt = spec.times.len();
    let n_steps = nt - 1;
    let p_count = spec.n_paths;

    let mut ca_curr = vec![0.0; nt * p_count];
    let mut kva_curr = vec![0.0; nt * p_count];
    let mut ca_driver_curr = vec![0.0; n_steps * p_count];

    let mut cva_next = vec![0.0; p_count];
    let mut dva_next = vec![0.0; p_count];
    let mut fca_next = vec![0.0; p_count];
    let mut fba_next = vec![0.0; p_count];
    let mut mva_next = vec![0.0; p_count];

    let mut disc_vec = vec![0.0; p_count];
    let mut disc_buf = vec![0.0; p_count];

    for k in (0..n_steps).rev() {
        let dt_k = spec.times[k + 1] - spec.times[k];
        let step_reg = &step_regs[k];

        for (p, disc_p) in disc_vec.iter_mut().enumerate() {
            let idx = k * p_count + p;
            let rate =
                spec.short_rates[idx] + spec.cpty_hazard_rates[idx] + spec.bank_hazard_rates[idx];
            *disc_p = (-rate * dt_k).exp();
        }

        let (ca_look, kva_look, driver_look) = match frozen_prev {
            Some(prev) => prev,
            None => (
                ca_curr.as_slice(),
                kva_curr.as_slice(),
                ca_driver_curr.as_slice(),
            ),
        };
        let ec_k = compute_lookahead_economic_capital(
            spec,
            step_reg,
            k,
            ca_look,
            kva_look,
            driver_look,
            rng,
        )?;
        ec_grid[k * p_count..(k + 1) * p_count].copy_from_slice(&ec_k);

        let mut project_discounted = |slice: &[f64]| -> Vec<f64> {
            for p in 0..p_count {
                disc_buf[p] = disc_vec[p] * slice[p];
            }
            project_with_cholesky(
                &step_reg.design,
                &step_reg.gram_lower,
                &disc_buf,
                p_count,
                step_reg.nb,
            )
        };

        let next_start = (k + 1) * p_count;
        let next_end = next_start + p_count;

        let cont_kva_curr = project_discounted(&kva_curr[next_start..next_end]);
        let cont_kva_prev =
            frozen_prev.map(|(_, kva_prev, _)| project_discounted(&kva_prev[next_start..next_end]));
        let cont_kva_offset = cont_kva_prev.as_deref().unwrap_or(&cont_kva_curr);

        for p in 0..p_count {
            let cap_at_risk = if spec.fungible_capital_offset {
                (ec_k[p] - cont_kva_offset[p]).max(0.0)
            } else {
                ec_k[p]
            };
            kva_curr[k * p_count + p] = cont_kva_curr[p] + spec.hurdle_rate * cap_at_risk * dt_k;
        }

        let cont_ca_curr = project_discounted(&ca_curr[next_start..next_end]);
        let cont_ca_prev =
            frozen_prev.map(|(ca_prev, _, _)| project_discounted(&ca_prev[next_start..next_end]));
        let cont_ca_offset = cont_ca_prev.as_deref().unwrap_or(&cont_ca_curr);

        let mut cva_cur = project_discounted(&cva_next);
        let mut dva_cur = project_discounted(&dva_next);
        let mut fca_cur = project_discounted(&fca_next);
        let mut fba_cur = project_discounted(&fba_next);
        let mut mva_cur = project_discounted(&mva_next);

        let kva_for_reserve = match frozen_prev {
            Some((_, kva_prev, _)) => kva_prev,
            None => &kva_curr,
        };

        for p in 0..p_count {
            let idx = k * p_count + p;
            let net_uncoll = spec.clean_mtm[idx] - spec.collateral[idx];
            let cva_inc = spec.cpty_hazard_rates[idx] * spec.cpty_lgd * net_uncoll.max(0.0) * dt_k;
            let dva_inc = if spec.bilateral_default {
                spec.bank_hazard_rates[idx] * spec.bank_lgd * (-net_uncoll).max(0.0) * dt_k
            } else {
                0.0
            };
            let mva_inc = spec.im_funding_spread * spec.initial_margin[idx] * dt_k;
            let reserve_offset = if spec.fungible_capital_offset {
                cont_ca_offset[p] + kva_for_reserve[idx]
            } else {
                0.0
            };
            let f_req = net_uncoll - reserve_offset;
            let fca_inc = spec.borrowing_spread * f_req.max(0.0) * dt_k;
            let fba_inc = spec.lending_spread * (-f_req).max(0.0) * dt_k;

            let driver_step = cva_inc - dva_inc + fca_inc - fba_inc + mva_inc;
            ca_driver_curr[idx] = driver_step;
            ca_curr[idx] = cont_ca_curr[p] + driver_step;

            cva_cur[p] += cva_inc;
            dva_cur[p] += dva_inc;
            fca_cur[p] += fca_inc;
            fba_cur[p] += fba_inc;
            mva_cur[p] += mva_inc;
        }

        cva_next = cva_cur;
        dva_next = dva_cur;
        fca_next = fca_cur;
        fba_next = fba_cur;
        mva_next = mva_cur;
    }

    Ok(BsdeSweepState {
        ca_grid: ca_curr,
        kva_grid: kva_curr,
        ca_driver_grid: ca_driver_curr,
        cva_slice0: cva_next,
        dva_slice0: dva_next,
        fca_slice0: fca_next,
        fba_slice0: fba_next,
        mva_slice0: mva_next,
    })
}

/// Solves coupled `CA + KVA` in a **single explicit backward sweep** (`backward_sweeps == 1`)
/// following Abbas-Turki, Crépey & Saadeddine (`arXiv:2401.13314`).
pub fn solve_anticipated_bsde_xva(
    spec: &AnticipatedBsdeXvaSpec,
) -> Result<AnticipatedBsdeXvaReport, AbsdeSimmXvaError> {
    validate_absde_spec(spec)?;
    let nt = spec.times.len();
    let p_count = spec.n_paths;
    let step_regs = precompute_step_regressions(spec)?;
    let rng = PhiloxRng::new(spec.default_jump_seed);

    let mut ec_grid = vec![0.0; nt * p_count];
    let state = run_bsde_backward_sweep(spec, &step_regs, &rng, None, &mut ec_grid)?;
    Ok(build_absde_report(
        nt,
        p_count,
        &state,
        &ec_grid,
        1,
        Vec::new(),
    ))
}

/// Reference outer-Picard BSDE solver (`m = 1..=max_picard_iters`) freezing the anticipative
/// lookahead `EC` and contra-liability offsets from iterate `m - 1` across each global grid sweep.
pub fn solve_picard_reference_bsde_xva(
    spec: &AnticipatedBsdeXvaSpec,
    max_picard_iters: usize,
    picard_tol: f64,
) -> Result<AnticipatedBsdeXvaReport, AbsdeSimmXvaError> {
    validate_absde_spec(spec)?;
    if max_picard_iters == 0 || !picard_tol.is_finite() || picard_tol < 0.0 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "max_picard_iters must be >= 1 and picard_tol finite and >= 0".into(),
        ));
    }

    let nt = spec.times.len();
    let n_steps = nt - 1;
    let p_count = spec.n_paths;
    let step_regs = precompute_step_regressions(spec)?;
    let rng = PhiloxRng::new(spec.default_jump_seed);

    let mut state = BsdeSweepState {
        ca_grid: vec![0.0; nt * p_count],
        kva_grid: vec![0.0; nt * p_count],
        ca_driver_grid: vec![0.0; n_steps * p_count],
        cva_slice0: vec![0.0; p_count],
        dva_slice0: vec![0.0; p_count],
        fca_slice0: vec![0.0; p_count],
        fba_slice0: vec![0.0; p_count],
        mva_slice0: vec![0.0; p_count],
    };
    let mut ec_grid = vec![0.0; nt * p_count];
    let mut picard_max_diff_history = Vec::with_capacity(max_picard_iters);
    let mut sweeps = 0_usize;

    for _iter in 0..max_picard_iters {
        sweeps += 1;
        let next = run_bsde_backward_sweep(
            spec,
            &step_regs,
            &rng,
            Some((&state.ca_grid, &state.kva_grid, &state.ca_driver_grid)),
            &mut ec_grid,
        )?;

        let max_ca_diff = next
            .ca_grid
            .iter()
            .zip(&state.ca_grid)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        let max_kva_diff = next
            .kva_grid
            .iter()
            .zip(&state.kva_grid)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        let max_diff = max_ca_diff.max(max_kva_diff);
        picard_max_diff_history.push(max_diff);

        state = next;

        if picard_tol > 0.0 && max_diff <= picard_tol {
            break;
        }
    }

    Ok(build_absde_report(
        nt,
        p_count,
        &state,
        &ec_grid,
        sweeps,
        picard_max_diff_history,
    ))
}

// ---------------------------------------------------------------------------
// Section 2: Twin-Monte-Carlo A Posteriori Regression Error Certificate
// ---------------------------------------------------------------------------

/// Unbiased *a posteriori* `L^2` conditional expectation error certificate computed from
/// twin independent continuation draws `(Y^{(1)}_p, Y^{(2)}_p)` simulated from identical
/// step-`k` Markovian states `X_{p, k}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwinMcRegressionCertificate {
    pub l2_error_squared: f64,
    pub l2_rmse: f64,
    pub standard_error: f64,
    pub conditional_noise_variance: f64,
    pub n_paths: usize,
}

/// Evaluates the unbiased twin-MC `L^2` regression error estimator
/// `\hat{E}^2_k = (1 / P) \sum_{p=0}^{P-1} (\hat{g}_k(X_{p, k}) - Y^{(1)}_p)(\hat{g}_k(X_{p, k}) - Y^{(2)}_p)`
/// and its asymptotic standard error without nested `O(P^2)` Monte Carlo simulation.
pub fn certify_absde_twin_mc_error(
    regressed_values: &[f64],
    y_twin_1: &[f64],
    y_twin_2: &[f64],
) -> Result<TwinMcRegressionCertificate, AbsdeSimmXvaError> {
    let n = regressed_values.len();
    if n < 2 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "twin-MC error certification requires at least 2 paths".into(),
        ));
    }
    if y_twin_1.len() != n || y_twin_2.len() != n {
        return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
            "twin-MC lengths ({}, {}, {}) must all match",
            n,
            y_twin_1.len(),
            y_twin_2.len()
        )));
    }
    ensure_all_finite(regressed_values, "regressed_values")?;
    ensure_all_finite(y_twin_1, "y_twin_1")?;
    ensure_all_finite(y_twin_2, "y_twin_2")?;

    let invalid =
        |e: SampleError| AbsdeSimmXvaError::NonFiniteExposure(format!("twin-MC statistics: {e}"));
    let mut scales = [1.0; 2];
    let [products, noise] = 'retry: loop {
        let mut moments = [MonteCarloMoments::default(); 2];
        for p in 0..n {
            let (g, a, b) = (regressed_values[p], y_twin_1[p], y_twin_2[p]);
            let dy = a - b;
            let terms = [(g - a, g - b), (0.5 * dy, dy)];
            for (i, (x, y)) in terms.into_iter().enumerate() {
                if let Err(e) = moments[i].push((x * scales[i]) * y) {
                    if scales[i] != 1.0 {
                        return Err(invalid(e));
                    }
                    // A product can overflow even when its mean fits. Only
                    // rescale that statistic, since the other may be subnormal.
                    scales[i] = 1.0 / n.next_power_of_two() as f64;
                    continue 'retry;
                }
            }
        }
        break moments;
    };
    let (mean, se) = products.estimate().map_err(invalid)?;
    let l2_error_squared = mean / scales[0];
    let standard_error = se / scales[0];
    let conditional_noise_variance = noise.sample_mean().map_err(invalid)? / scales[1];
    ensure_all_finite(
        &[l2_error_squared, standard_error, conditional_noise_variance],
        "twin-MC statistics",
    )?;

    Ok(TwinMcRegressionCertificate {
        l2_error_squared,
        l2_rmse: l2_error_squared.max(0.0).sqrt(),
        standard_error,
        conditional_noise_variance,
        n_paths: n,
    })
}

// ---------------------------------------------------------------------------
// Section 3: Dynamic Pathwise 6-Class ISDA SIMM MVA & Zero-to-Par Jacobian
// ---------------------------------------------------------------------------

/// CSA variation-margin call symmetry regime.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CsaMarginCallRegime {
    /// Two-way symmetric CSA: counterparty posts VM on positive MTM above `threshold_cpty`,
    /// bank posts VM on negative MTM below `-threshold_bank`.
    BothPay,
    /// Uncollateralized netting set (`VM == 0`).
    NonePay,
    /// One-way CSA in counterparty's favor: bank posts VM on negative MTM, counterparty posts `0`.
    WePay,
    /// One-way CSA in bank's favor: counterparty posts VM on positive MTM, bank posts `0`.
    TheyPay,
}

/// Contractual cashflow treatment inside the Margin Period of Risk (`[t_k - \delta_{MPoR}, t_k]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MporCashflowMode {
    /// Trade cashflows inside `(t_{call}, t_k]` are paid as scheduled while VM is frozen at
    /// `t_{call}`, producing upward exposure spikes after bank-paid coupons.
    ActualDate,
    /// Trade cashflows inside `(t_{call}, t_k]` are unpaid/deferred once margin calls cease
    /// and remain part of the close-out claim at `t_k`.
    StickyDate,
}

/// Pre-factored `K x K` par-rate Jacobian `J_{par/zero} = \partial R_{par} / \partial z`
/// pulling zero-curve or hazard-curve sensitivities back to ISDA SIMM par-instrument buckets
/// via `S_{par} = J_{par/zero}^{-T} S_{zero}` in `O(K^2)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ZeroToParJacobian {
    tenors: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    lu: Vec<Vec<f64>>,
    perm: Vec<usize>,
}

fn piecewise_linear_weights(tenors: &[f64], t: f64) -> Vec<(usize, f64)> {
    let k = tenors.len();
    if k == 1 || t <= tenors[0] {
        return vec![(0, 1.0)];
    }
    if t >= tenors[k - 1] {
        return vec![(k - 1, 1.0)];
    }
    let idx = tenors.partition_point(|&tau| tau < t);
    if (tenors[idx] - t).abs() <= 1e-14 {
        return vec![(idx, 1.0)];
    }
    let lo = idx - 1;
    let hi = idx;
    let span = tenors[hi] - tenors[lo];
    let w_hi = (t - tenors[lo]) / span;
    vec![(lo, 1.0 - w_hi), (hi, w_hi)]
}

fn build_coupon_schedule(maturity: f64, tenors: &[f64], payments_per_year: usize) -> Vec<f64> {
    if payments_per_year == 0 {
        return tenors
            .iter()
            .copied()
            .filter(|&tau| tau <= maturity + 1e-12)
            .collect();
    }
    let dt = 1.0 / payments_per_year as f64;
    let mut dates = Vec::new();
    let mut step = 1_usize;
    while (step as f64) * dt < maturity - 1e-10 {
        dates.push((step as f64) * dt);
        step += 1;
    }
    dates.push(maturity);
    dates
}

fn lu_factorize_partial_pivot(
    matrix: &[Vec<f64>],
) -> Result<(Vec<Vec<f64>>, Vec<usize>), AbsdeSimmXvaError> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|r| r.len() != n) {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "Jacobian must be a non-empty square matrix".into(),
        ));
    }
    let mut inf_norm = 0.0_f64;
    for row in matrix {
        ensure_all_finite(row, "ZeroToParJacobian row")?;
        let row_sum: f64 = row.iter().map(|x| x.abs()).sum();
        inf_norm = inf_norm.max(row_sum);
    }
    if inf_norm <= 1e-15 {
        return Err(AbsdeSimmXvaError::SingularParJacobian(
            "identically zero Jacobian matrix".into(),
        ));
    }
    let pivot_tol = 1e-13 * inf_norm.max(1.0);
    let mut lu = matrix.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();

    for col in 0..n {
        let mut best_row = col;
        let mut best_abs = lu[col][col].abs();
        for (r, lu_row) in lu.iter().enumerate().skip(col + 1) {
            let v = lu_row[col].abs();
            if v > best_abs {
                best_abs = v;
                best_row = r;
            }
        }
        if !best_abs.is_finite() || best_abs <= pivot_tol {
            return Err(AbsdeSimmXvaError::SingularParJacobian(format!(
                "singular pivot {best_abs:.3e} at column {col}"
            )));
        }
        if best_row != col {
            lu.swap(col, best_row);
            perm.swap(col, best_row);
        }
        let piv = lu[col][col];
        for r in (col + 1)..n {
            let factor = lu[r][col] / piv;
            lu[r][col] = factor;
            for c in (col + 1)..n {
                lu[r][c] -= factor * lu[col][c];
            }
        }
    }
    Ok((lu, perm))
}

fn validate_tenors(tenors: &[f64]) -> Result<(), AbsdeSimmXvaError> {
    if tenors.is_empty() {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "tenors must not be empty".into(),
        ));
    }
    ensure_all_finite(tenors, "tenors")?;
    if tenors[0] <= 0.0 || tenors.windows(2).any(|w| w[1] <= w[0]) {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "tenors must be strictly positive and strictly increasing".into(),
        ));
    }
    Ok(())
}

/// Evaluates par swap rates on `tenors` from continuously-compounded `zero_rates` pillars.
pub fn par_swap_rates_from_zero_pillars(
    tenors: &[f64],
    zero_rates: &[f64],
    payments_per_year: usize,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    validate_tenors(tenors)?;
    if zero_rates.len() != tenors.len() {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "zero_rates length must match tenors length".into(),
        ));
    }
    ensure_all_finite(zero_rates, "zero_rates")?;

    let eval_df = |t: f64| -> f64 {
        let weights = piecewise_linear_weights(tenors, t);
        let z: f64 = weights.iter().map(|&(j, w)| w * zero_rates[j]).sum();
        (-z * t).exp()
    };

    let mut par_rates = Vec::with_capacity(tenors.len());
    for &tau_m in tenors {
        let sched = build_coupon_schedule(tau_m, tenors, payments_per_year);
        let mut annuity = 0.0;
        let mut prev = 0.0;
        for &u in &sched {
            annuity += (u - prev) * eval_df(u);
            prev = u;
        }
        let p_end = eval_df(tau_m);
        par_rates.push((1.0 - p_end) / annuity);
    }
    Ok(par_rates)
}

impl ZeroToParJacobian {
    /// Factors a caller-supplied `K x K` Jacobian `J_{par/zero} = \partial R_{par} / \partial z`.
    pub fn from_jacobian_matrix(
        tenors: Vec<f64>,
        jacobian: Vec<Vec<f64>>,
    ) -> Result<Self, AbsdeSimmXvaError> {
        validate_tenors(&tenors)?;
        if jacobian.len() != tenors.len() {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "jacobian row count must match tenors length".into(),
            ));
        }
        let (lu, perm) = lu_factorize_partial_pivot(&jacobian)?;
        Ok(Self {
            tenors,
            jacobian,
            lu,
            perm,
        })
    }

    /// Analytically constructs and LU-factors the par-swap-rate Jacobian wrt continuously
    /// compounded zero-curve pillars `z_0, ..., z_{K-1}` at `tenors`.
    pub fn from_par_swap_zero_pillars(
        tenors: &[f64],
        zero_rates: &[f64],
        payments_per_year: usize,
    ) -> Result<Self, AbsdeSimmXvaError> {
        validate_tenors(tenors)?;
        let k = tenors.len();
        if zero_rates.len() != k {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "zero_rates length must match tenors length".into(),
            ));
        }
        ensure_all_finite(zero_rates, "zero_rates")?;

        let mut jac = vec![vec![0.0; k]; k];
        for (m, &tau_m) in tenors.iter().enumerate() {
            let sched = build_coupon_schedule(tau_m, tenors, payments_per_year);
            let mut annuity = 0.0;
            let mut d_annuity = vec![0.0; k];
            let mut prev = 0.0;

            for &u in &sched {
                let alpha = u - prev;
                let weights = piecewise_linear_weights(tenors, u);
                let z_u: f64 = weights.iter().map(|&(j, w)| w * zero_rates[j]).sum();
                let df_u = (-z_u * u).exp();
                annuity += alpha * df_u;
                for &(j, w) in &weights {
                    d_annuity[j] -= alpha * u * df_u * w;
                }
                prev = u;
            }

            let end_weights = piecewise_linear_weights(tenors, tau_m);
            let z_end: f64 = end_weights.iter().map(|&(j, w)| w * zero_rates[j]).sum();
            let df_end = (-z_end * tau_m).exp();
            let num = 1.0 - df_end;
            let mut d_num = vec![0.0; k];
            for &(j, w) in &end_weights {
                d_num[j] += tau_m * df_end * w;
            }

            let inv_ann2 = 1.0 / (annuity * annuity);
            for j in 0..k {
                jac[m][j] = (d_num[j] * annuity - num * d_annuity[j]) * inv_ann2;
            }
        }
        Self::from_jacobian_matrix(tenors.to_vec(), jac)
    }

    /// Analytically constructs and LU-factors the par-CDS-spread Jacobian wrt piecewise-linear
    /// hazard-rate pillars `h_0, ..., h_{K-1}` given zero-curve pillars `zero_rates` and `lgd`.
    pub fn from_par_cds_hazard_pillars(
        tenors: &[f64],
        zero_rates: &[f64],
        hazard_rates: &[f64],
        lgd: f64,
        payments_per_year: usize,
    ) -> Result<Self, AbsdeSimmXvaError> {
        validate_tenors(tenors)?;
        let k = tenors.len();
        if zero_rates.len() != k || hazard_rates.len() != k {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "zero_rates and hazard_rates lengths must match tenors".into(),
            ));
        }
        ensure_all_finite(zero_rates, "zero_rates")?;
        ensure_all_finite(hazard_rates, "hazard_rates")?;
        if !lgd.is_finite() || lgd <= 0.0 || lgd > 1.0 {
            return Err(AbsdeSimmXvaError::InvalidInput(
                "CDS LGD must lie in (0, 1]".into(),
            ));
        }
        if hazard_rates.iter().any(|&h| h < 0.0) {
            return Err(AbsdeSimmXvaError::InvalidInput(
                "CDS hazard_rates must be non-negative".into(),
            ));
        }

        let mut jac = vec![vec![0.0; k]; k];
        for (m, &tau_m) in tenors.iter().enumerate() {
            let sched = build_coupon_schedule(tau_m, tenors, payments_per_year);
            let mut prot = 0.0;
            let mut d_prot = vec![0.0; k];
            let mut rpv01 = 0.0;
            let mut d_rpv01 = vec![0.0; k];

            let mut prev_u = 0.0;
            let mut prev_surv = 1.0;
            let mut d_prev_surv = vec![0.0; k];

            for &u in &sched {
                let alpha = u - prev_u;
                let weights = piecewise_linear_weights(tenors, u);
                let z_u: f64 = weights.iter().map(|&(j, w)| w * zero_rates[j]).sum();
                let h_u: f64 = weights.iter().map(|&(j, w)| w * hazard_rates[j]).sum();
                let df_u = (-z_u * u).exp();
                let surv_u = (-h_u * u).exp();
                let mut d_surv_u = vec![0.0; k];
                for &(j, w) in &weights {
                    d_surv_u[j] = -u * surv_u * w;
                }

                prot += lgd * df_u * (prev_surv - surv_u);
                rpv01 += alpha * df_u * surv_u;
                for j in 0..k {
                    d_prot[j] += lgd * df_u * (d_prev_surv[j] - d_surv_u[j]);
                    d_rpv01[j] += alpha * df_u * d_surv_u[j];
                }

                prev_u = u;
                prev_surv = surv_u;
                d_prev_surv = d_surv_u;
            }

            let inv_rpv2 = 1.0 / (rpv01 * rpv01);
            for j in 0..k {
                jac[m][j] = (d_prot[j] * rpv01 - prot * d_rpv01[j]) * inv_rpv2;
            }
        }
        Self::from_jacobian_matrix(tenors.to_vec(), jac)
    }

    /// Bootstraps continuously-compounded zero-rate pillars that exactly reprice `par_rates`
    /// via Newton-Raphson using the analytical `ZeroToParJacobian`.
    pub fn bootstrap_zero_rates_from_par_swaps(
        tenors: &[f64],
        par_rates: &[f64],
        payments_per_year: usize,
    ) -> Result<Vec<f64>, AbsdeSimmXvaError> {
        validate_tenors(tenors)?;
        if par_rates.len() != tenors.len() {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "par_rates length must match tenors length".into(),
            ));
        }
        ensure_all_finite(par_rates, "par_rates")?;
        let mut z = par_rates.to_vec();
        let mut r_cur = par_swap_rates_from_zero_pillars(tenors, &z, payments_per_year)?;
        let mut residual = vec![0.0; z.len()];
        let mut max_err = 0.0_f64;
        for i in 0..z.len() {
            residual[i] = r_cur[i] - par_rates[i];
            if !residual[i].is_finite() {
                return Err(AbsdeSimmXvaError::NonFiniteExposure(
                    "bootstrap_zero_rates_from_par_swaps encountered non-finite residual".into(),
                ));
            }
            max_err = max_err.max(residual[i].abs());
        }
        for _ in 0..50 {
            if max_err <= 1e-14 {
                return Ok(z);
            }
            let jac = Self::from_par_swap_zero_pillars(tenors, &z, payments_per_year)?;
            let delta_z = jac.solve_direct(&residual)?;
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..12 {
                let z_try: Vec<f64> = z
                    .iter()
                    .zip(&delta_z)
                    .map(|(&zi, &dz)| zi - alpha * dz)
                    .collect();
                if z_try.iter().any(|x| !x.is_finite()) {
                    alpha *= 0.5;
                    continue;
                }
                if let Ok(r_try) =
                    par_swap_rates_from_zero_pillars(tenors, &z_try, payments_per_year)
                {
                    let mut res_try = vec![0.0; z.len()];
                    let mut err_try = 0.0_f64;
                    let mut all_finite = true;
                    for i in 0..z.len() {
                        res_try[i] = r_try[i] - par_rates[i];
                        if !res_try[i].is_finite() {
                            all_finite = false;
                            break;
                        }
                        err_try = err_try.max(res_try[i].abs());
                    }
                    if all_finite && (err_try < max_err || err_try <= 1e-14) {
                        z = z_try;
                        r_cur = r_try;
                        residual = res_try;
                        max_err = err_try;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                for i in 0..z.len() {
                    z[i] -= alpha * delta_z[i];
                }
                r_cur = par_swap_rates_from_zero_pillars(tenors, &z, payments_per_year)?;
                max_err = 0.0;
                for i in 0..z.len() {
                    residual[i] = r_cur[i] - par_rates[i];
                    if !residual[i].is_finite() {
                        return Err(AbsdeSimmXvaError::NonFiniteExposure(
                            "bootstrap_zero_rates_from_par_swaps diverged to non-finite residual"
                                .into(),
                        ));
                    }
                    max_err = max_err.max(residual[i].abs());
                }
            }
        }
        let _ = r_cur;
        if max_err <= 1e-12 {
            Ok(z)
        } else {
            Err(AbsdeSimmXvaError::InvalidInput(format!(
                "bootstrap_zero_rates_from_par_swaps failed to converge (max residual = {max_err:.3e})"
            )))
        }
    }

    pub fn tenors(&self) -> &[f64] {
        &self.tenors
    }

    pub fn jacobian_matrix(&self) -> &[Vec<f64>] {
        &self.jacobian
    }

    /// Solves `J_{par/zero} x = rhs` using the pre-factored `P J = L U`.
    pub fn solve_direct(&self, rhs: &[f64]) -> Result<Vec<f64>, AbsdeSimmXvaError> {
        let n = self.tenors.len();
        if rhs.len() != n {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "rhs length must match Jacobian dimension".into(),
            ));
        }
        ensure_all_finite(rhs, "rhs")?;
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut s = rhs[self.perm[i]];
            for j in 0..i {
                s -= self.lu[i][j] * y[j];
            }
            y[i] = s;
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for j in (i + 1)..n {
                s -= self.lu[i][j] * x[j];
            }
            x[i] = s / self.lu[i][i];
        }
        Ok(x)
    }

    /// Pulls zero/hazard-curve sensitivities `S_{zero}` back to SIMM par sensitivities
    /// `S_{par} = J_{par/zero}^{-T} S_{zero}` in `O(K^2)`.
    pub fn pullback_zero_to_par(
        &self,
        zero_sensitivities: &[f64],
    ) -> Result<Vec<f64>, AbsdeSimmXvaError> {
        self.pullback_zero_to_par_generic(zero_sensitivities)
    }

    /// Generic `T: Real` (`f64`, `Dual`, `Dual2`) pullback `S_{par} = J_{par/zero}^{-T} S_{zero}`.
    pub fn pullback_zero_to_par_generic<T: Real>(
        &self,
        zero_sensitivities: &[T],
    ) -> Result<Vec<T>, AbsdeSimmXvaError> {
        let n = self.tenors.len();
        if zero_sensitivities.len() != n {
            return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                "zero_sensitivities length {} != Jacobian dimension {n}",
                zero_sensitivities.len()
            )));
        }
        ensure_real_slice_finite(zero_sensitivities, "zero_sensitivities")?;

        // J = P^T L U => J^T = U^T L^T P. Solve U^T y = b, then L^T z = y, then x[perm[i]] = z[i].
        let mut y = vec![T::zero(); n];
        for i in 0..n {
            let mut s = zero_sensitivities[i];
            for m in 0..i {
                s -= y[m] * self.lu[m][i];
            }
            y[i] = s / self.lu[i][i];
        }
        let mut z = vec![T::zero(); n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for m in (i + 1)..n {
                s -= z[m] * self.lu[m][i];
            }
            z[i] = s;
        }
        let mut s_par = vec![T::zero(); n];
        for i in 0..n {
            s_par[self.perm[i]] = z[i];
        }
        Ok(s_par)
    }
}

/// Bucket-level risk-weight, concentration, and intra-bucket correlation parameters within one ISDA SIMM risk class.
#[derive(Clone, Debug, PartialEq)]
pub struct SimmRiskClassBucketSpec {
    pub risk_weights: Vec<f64>,
    pub concentration_threshold: f64,
    pub intra_corr: Vec<Vec<f64>>,
}

/// Risk-class configuration across all buckets of one of the 6 ISDA SIMM v2.6 risk classes.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SimmRiskClassConfig {
    pub buckets: Vec<SimmRiskClassBucketSpec>,
    pub inter_bucket_corr: Vec<Vec<f64>>,
}

impl SimmRiskClassConfig {
    pub fn total_factors(&self) -> usize {
        self.buckets.iter().map(|b| b.risk_weights.len()).sum()
    }

    fn validate(&self, class_name: &str) -> Result<(), AbsdeSimmXvaError> {
        let nb = self.buckets.len();
        if nb == 0 {
            if !self.inter_bucket_corr.is_empty() {
                return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                    "{class_name}: inter_bucket_corr must be empty when buckets is empty"
                )));
            }
            return Ok(());
        }
        if self.inter_bucket_corr.len() != nb
            || self.inter_bucket_corr.iter().any(|r| r.len() != nb)
        {
            return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                "{class_name}: inter_bucket_corr must be {nb}x{nb}"
            )));
        }
        for (i, row) in self.inter_bucket_corr.iter().enumerate() {
            ensure_all_finite(row, class_name)?;
            for (j, &c) in row.iter().enumerate() {
                if c.abs() > 1.0 || (i == j && (c - 1.0).abs() > 1e-12) {
                    return Err(AbsdeSimmXvaError::InvalidInput(format!(
                        "{class_name}: invalid inter-bucket correlation entry ({i}, {j}) = {c}"
                    )));
                }
            }
        }
        crate::frtb::psd_symmetric(&self.inter_bucket_corr, class_name).map_err(|e| {
            AbsdeSimmXvaError::InvalidInput(format!("{class_name}: invalid inter_bucket_corr: {e}"))
        })?;
        for (b_idx, b) in self.buckets.iter().enumerate() {
            let nf = b.risk_weights.len();
            if nf == 0 {
                return Err(AbsdeSimmXvaError::InvalidInput(format!(
                    "{class_name} bucket {b_idx} must have at least 1 factor"
                )));
            }
            ensure_all_finite(&b.risk_weights, class_name)?;
            if b.risk_weights.iter().any(|&w| w < 0.0) {
                return Err(AbsdeSimmXvaError::InvalidInput(format!(
                    "{class_name} bucket {b_idx} has negative risk weight"
                )));
            }
            if !b.concentration_threshold.is_finite() || b.concentration_threshold <= 0.0 {
                return Err(AbsdeSimmXvaError::InvalidInput(format!(
                    "{class_name} bucket {b_idx} concentration_threshold must be > 0"
                )));
            }
            if b.intra_corr.len() != nf || b.intra_corr.iter().any(|r| r.len() != nf) {
                return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                    "{class_name} bucket {b_idx} intra_corr must be {nf}x{nf}"
                )));
            }
            for (i, row) in b.intra_corr.iter().enumerate() {
                ensure_all_finite(row, class_name)?;
                for (j, &c) in row.iter().enumerate() {
                    if c.abs() > 1.0 || (i == j && (c - 1.0).abs() > 1e-12) {
                        return Err(AbsdeSimmXvaError::InvalidInput(format!(
                            "{class_name} bucket {b_idx}: invalid intra_corr ({i}, {j}) = {c}"
                        )));
                    }
                }
            }
            crate::frtb::psd_symmetric(&b.intra_corr, class_name).map_err(|e| {
                AbsdeSimmXvaError::InvalidInput(format!(
                    "{class_name} bucket {b_idx}: invalid intra_corr: {e}"
                ))
            })?;
        }
        Ok(())
    }
}

fn eval_single_class_simm<T: Real>(cfg: &SimmRiskClassConfig, par_sens: &[T]) -> T {
    if cfg.buckets.is_empty() {
        return T::zero();
    }
    let mut offset = 0_usize;
    let mut simm_buckets = Vec::with_capacity(cfg.buckets.len());
    for b in &cfg.buckets {
        let nf = b.risk_weights.len();
        simm_buckets.push(SimmBucket {
            sensitivities: par_sens[offset..offset + nf].to_vec(),
            risk_weights: b.risk_weights.clone(),
            concentration_threshold: b.concentration_threshold,
            intra_corr: b.intra_corr.clone(),
        });
        offset += nf;
    }
    compute_isda_simm(&simm_buckets, &cfg.inter_bucket_corr)
}

/// Pathwise dynamic 6-class ISDA SIMM `MVA` and MPoR exposure specification.
///
/// Risk-class ordering follows ISDA SIMM v2.6 Table 2.2:
/// `[InterestRate, CreditQualifying, CreditNonQualifying, Equity, Commodity, Fx]`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseDynamicSimmMvaSpec {
    pub times: Vec<f64>,
    pub n_paths: usize,
    pub mpor_years: f64,
    pub csa_regime: CsaMarginCallRegime,
    pub mpor_cashflow_mode: MporCashflowMode,
    pub threshold_cpty: f64,
    pub threshold_bank: f64,
    pub mta: f64,
    pub initial_mtm_t0: f64,
    /// Ex-dividend clean netting-set MTM cube of length `times.len() * n_paths` (`[k * P + p]`).
    pub clean_mtm: Vec<f64>,
    /// Net contractual trade cashflows received by the bank in `(t_{k-1}, t_k]` (negative when
    /// the bank pays a coupon), length `times.len() * n_paths` (`[k * P + p]`).
    pub scheduled_cashflows: Vec<f64>,
    pub risk_classes: [SimmRiskClassConfig; 6],
    /// Per-class flattened sensitivities of length `times.len() * n_paths * F_c`
    /// (`[(k * P + p) * F_c + f]`). When a `ZeroToParJacobian` vector is supplied for IR (`0`)
    /// or CreditQualifying (`1`), those sensitivities are zero/hazard pillar deltas that are
    /// pulled back via `J_k^{-T}` to par sensitivities before SIMM aggregation.
    pub class_sensitivities: [Vec<f64>; 6],
    pub ir_zero_to_par_jacobians: Option<Vec<ZeroToParJacobian>>,
    pub credit_q_zero_to_par_jacobians: Option<Vec<ZeroToParJacobian>>,
    pub risk_free_rate: f64,
    pub cpty_hazard_rate: f64,
    pub bank_hazard_rate: f64,
    pub cpty_lgd: f64,
    pub im_funding_spread: f64,
}

/// Dynamic 6-class ISDA SIMM `MVA` and MPoR exposure report.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseDynamicSimmMvaReport {
    pub epe_profile: Vec<f64>,
    pub ene_profile: Vec<f64>,
    pub im_mean_profile: Vec<f64>,
    pub im_quantile_95_profile: Vec<f64>,
    pub class_im_mean_profiles: [Vec<f64>; 6],
    pub cva: f64,
    pub im_mitigated_cva: f64,
    pub mva: f64,
}

fn csa_variation_margin_balance(
    v_call: f64,
    regime: CsaMarginCallRegime,
    threshold_cpty: f64,
    threshold_bank: f64,
    mta: f64,
) -> f64 {
    let cpty_post = if v_call - threshold_cpty > mta {
        v_call - threshold_cpty
    } else {
        0.0
    };
    let bank_post = if -v_call - threshold_bank > mta {
        v_call + threshold_bank
    } else {
        0.0
    };
    match regime {
        CsaMarginCallRegime::NonePay => 0.0,
        CsaMarginCallRegime::TheyPay => cpty_post,
        CsaMarginCallRegime::WePay => bank_post,
        CsaMarginCallRegime::BothPay => {
            if v_call >= 0.0 {
                cpty_post
            } else {
                bank_post
            }
        }
    }
}

const SIMM_CLASS_NAMES: [&str; 6] = [
    "InterestRate",
    "CreditQualifying",
    "CreditNonQualifying",
    "Equity",
    "Commodity",
    "Fx",
];

/// Evaluates dynamic pathwise 6-class ISDA SIMM `MVA`, zero-to-par Jacobian pullback,
/// and collateralized `EPE`/`ENE`/`CVA` across all `CsaMarginCallRegime x MporCashflowMode` conventions.
pub fn compute_pathwise_dynamic_simm_mva(
    spec: &PathwiseDynamicSimmMvaSpec,
) -> Result<PathwiseDynamicSimmMvaReport, AbsdeSimmXvaError> {
    let nt = spec.times.len();
    if nt == 0 || spec.n_paths == 0 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "times and n_paths must be non-empty".into(),
        ));
    }
    ensure_all_finite(&spec.times, "times")?;
    if spec.times[0] <= 0.0 || spec.times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "times must be strictly positive and strictly increasing".into(),
        ));
    }
    let scalar_params = [
        spec.mpor_years,
        spec.threshold_cpty,
        spec.threshold_bank,
        spec.mta,
        spec.initial_mtm_t0,
        spec.risk_free_rate,
        spec.cpty_hazard_rate,
        spec.bank_hazard_rate,
        spec.cpty_lgd,
        spec.im_funding_spread,
    ];
    ensure_all_finite(&scalar_params, "SIMM MVA scalar parameters")?;
    if spec.mpor_years < 0.0
        || spec.threshold_cpty < 0.0
        || spec.threshold_bank < 0.0
        || spec.mta < 0.0
        || spec.cpty_hazard_rate < 0.0
        || spec.bank_hazard_rate < 0.0
        || !(0.0..=1.0).contains(&spec.cpty_lgd)
        || spec.im_funding_spread < 0.0
    {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "MPoR, CSA thresholds/MTA, hazard rates, IM spread must be >= 0 and LGD in [0, 1]"
                .into(),
        ));
    }

    let p_count = spec.n_paths;
    let expected_cube = nt
        .checked_mul(p_count)
        .ok_or_else(|| AbsdeSimmXvaError::DimensionMismatch("cube size overflow".into()))?;
    if spec.clean_mtm.len() != expected_cube || spec.scheduled_cashflows.len() != expected_cube {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "clean_mtm and scheduled_cashflows must have length times.len() * n_paths".into(),
        ));
    }
    ensure_all_finite(&spec.clean_mtm, "clean_mtm")?;
    ensure_all_finite(&spec.scheduled_cashflows, "scheduled_cashflows")?;

    let mut class_factors = [0_usize; 6];
    for c in 0..6 {
        spec.risk_classes[c].validate(SIMM_CLASS_NAMES[c])?;
        let fc = spec.risk_classes[c].total_factors();
        class_factors[c] = fc;
        let expected_sens = expected_cube.checked_mul(fc).ok_or_else(|| {
            AbsdeSimmXvaError::DimensionMismatch("sensitivity size overflow".into())
        })?;
        if spec.class_sensitivities[c].len() != expected_sens {
            return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                "{} sensitivities length {} != expected {}",
                SIMM_CLASS_NAMES[c],
                spec.class_sensitivities[c].len(),
                expected_sens
            )));
        }
        ensure_all_finite(&spec.class_sensitivities[c], SIMM_CLASS_NAMES[c])?;
    }

    if let Some(jacs) = &spec.ir_zero_to_par_jacobians {
        if jacs.len() != nt {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "ir_zero_to_par_jacobians length must equal times.len()".into(),
            ));
        }
        if jacs.iter().any(|j| j.tenors().len() != class_factors[0]) {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "IR ZeroToParJacobian tenor count must equal total InterestRate SIMM factors"
                    .into(),
            ));
        }
    }
    if let Some(jacs) = &spec.credit_q_zero_to_par_jacobians {
        if jacs.len() != nt {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "credit_q_zero_to_par_jacobians length must equal times.len()".into(),
            ));
        }
        if jacs.iter().any(|j| j.tenors().len() != class_factors[1]) {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "CreditQ ZeroToParJacobian tenor count must equal total CreditQualifying SIMM factors"
                    .into(),
            ));
        }
    }

    let inv_p = 1.0 / p_count as f64;
    let mut epe_profile = Vec::with_capacity(nt);
    let mut ene_profile = Vec::with_capacity(nt);
    let mut im_mean_profile = Vec::with_capacity(nt);
    let mut im_quantile_95_profile = Vec::with_capacity(nt);
    let mut class_im_mean_profiles: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(nt));

    let mut cva = 0.0;
    let mut im_mitigated_cva = 0.0;
    let mut mva = 0.0;
    let mut im_slice = vec![0.0; p_count];

    for k in 0..nt {
        let t_k = spec.times[k];
        let prev_t = if k == 0 { 0.0 } else { spec.times[k - 1] };
        let dt = t_k - prev_t;
        let t_call_target = (t_k - spec.mpor_years).max(0.0);

        // Last margin-call index m_call with times[m_call] <= t_k - mpor_years; None means t = 0.
        let call_idx: Option<usize> = if spec.mpor_years <= 1e-14 {
            Some(k)
        } else {
            let pos = spec.times[..=k].partition_point(|&u| u <= t_call_target + 1e-12);
            pos.checked_sub(1)
        };

        let mut epe_sum = 0.0;
        let mut ene_sum = 0.0;
        let mut epe_after_im_sum = 0.0;
        let mut im_sum = 0.0;
        let mut class_sums = [0.0; 6];

        for p in 0..p_count {
            let mut class_margins = [0.0_f64; 6];
            for c in 0..6 {
                let fc = class_factors[c];
                if fc == 0 {
                    continue;
                }
                let base = (k * p_count + p) * fc;
                let raw_sens = &spec.class_sensitivities[c][base..base + fc];
                let par_cow: Vec<f64>;
                let par_sens: &[f64] = if c == 0 {
                    if let Some(jacs) = &spec.ir_zero_to_par_jacobians {
                        par_cow = jacs[k].pullback_zero_to_par(raw_sens)?;
                        &par_cow
                    } else {
                        raw_sens
                    }
                } else if c == 1 {
                    if let Some(jacs) = &spec.credit_q_zero_to_par_jacobians {
                        par_cow = jacs[k].pullback_zero_to_par(raw_sens)?;
                        &par_cow
                    } else {
                        raw_sens
                    }
                } else {
                    raw_sens
                };

                let cm = eval_single_class_simm(&spec.risk_classes[c], par_sens);
                class_margins[c] = cm;
                class_sums[c] += cm;
            }
            let im_pk = compute_isda_simm_6_risk_classes(&class_margins);
            im_slice[p] = im_pk;
            im_sum += im_pk;

            let v_call = match call_idx {
                Some(mc) => spec.clean_mtm[mc * p_count + p],
                None => spec.initial_mtm_t0,
            };
            let vm_bal = csa_variation_margin_balance(
                v_call,
                spec.csa_regime,
                spec.threshold_cpty,
                spec.threshold_bank,
                spec.mta,
            );

            let mut v_closeout = spec.clean_mtm[k * p_count + p];
            if spec.mpor_cashflow_mode == MporCashflowMode::StickyDate {
                let start_cf = call_idx.map_or(0, |mc| mc + 1);
                for m in start_cf..=k {
                    v_closeout += spec.scheduled_cashflows[m * p_count + p];
                }
            }

            let gap = v_closeout - vm_bal;
            let pos_exp = gap.max(0.0);
            let neg_exp = (-gap).max(0.0);
            epe_sum += pos_exp;
            ene_sum += neg_exp;
            epe_after_im_sum += (gap - im_pk).max(0.0);
        }

        let epe_k = epe_sum * inv_p;
        let ene_k = ene_sum * inv_p;
        let epe_im_k = epe_after_im_sum * inv_p;
        let im_mean_k = im_sum * inv_p;

        epe_profile.push(epe_k);
        ene_profile.push(ene_k);
        im_mean_profile.push(im_mean_k);
        im_quantile_95_profile.push(empirical_quantile(&im_slice, 0.95));
        for c in 0..6 {
            class_im_mean_profiles[c].push(class_sums[c] * inv_p);
        }

        let df_joint =
            (-(spec.risk_free_rate + spec.cpty_hazard_rate + spec.bank_hazard_rate) * t_k).exp();
        let dp_cpty = spec.cpty_hazard_rate * df_joint * dt;
        cva += spec.cpty_lgd * epe_k * dp_cpty;
        im_mitigated_cva += spec.cpty_lgd * epe_im_k * dp_cpty;
        mva += spec.im_funding_spread * im_mean_k * df_joint * dt;
    }

    Ok(PathwiseDynamicSimmMvaReport {
        epe_profile,
        ene_profile,
        im_mean_profile,
        im_quantile_95_profile,
        class_im_mean_profiles,
        cva,
        im_mitigated_cva,
        mva,
    })
}

/// Naming alias matching [`compute_pathwise_dynamic_simm_mva`].
pub use self::compute_pathwise_dynamic_simm_mva as compute_dynamic_simm_mva;

/// Generic `T: Real` (`f64`, `Dual`, `Dual2`) 6-class SIMM MVA sensitivity specification.
#[derive(Clone, Debug, PartialEq)]
pub struct SimmMvaSensitivitySpec<T: Real = f64> {
    pub times: Vec<f64>,
    pub risk_classes: [SimmRiskClassConfig; 6],
    /// Per-slice 6-class sensitivities (`slice_sensitivities.len() == times.len()`).
    pub slice_sensitivities: Vec<[Vec<T>; 6]>,
    pub ir_zero_to_par_jacobians: Option<Vec<ZeroToParJacobian>>,
    pub risk_free_rate: T,
    pub cpty_hazard_rate: T,
    pub bank_hazard_rate: T,
    pub im_funding_spread: T,
}

/// Generic `T: Real` 6-class SIMM MVA report preserving first- and second-order AD jets.
#[derive(Clone, Debug, PartialEq)]
pub struct SimmMvaSensitivityReport<T: Real = f64> {
    pub im_profile: Vec<T>,
    pub class_im_profiles: [Vec<T>; 6],
    pub mva: T,
}

/// Evaluates 6-class ISDA SIMM `IM(t_k)` and `MVA` generically over `T: Real`
/// (supporting `f64`, `Dual<N>`, and `Dual2<N>` quote sensitivities).
pub fn compute_simm_mva_from_sensitivities<T: Real>(
    spec: &SimmMvaSensitivitySpec<T>,
) -> Result<SimmMvaSensitivityReport<T>, AbsdeSimmXvaError> {
    TapeScope::rollback_on_err(|| compute_simm_mva_from_sensitivities_inner(spec))
}

fn compute_simm_mva_from_sensitivities_inner<T: Real>(
    spec: &SimmMvaSensitivitySpec<T>,
) -> Result<SimmMvaSensitivityReport<T>, AbsdeSimmXvaError> {
    let nt = spec.times.len();
    if nt == 0 {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "times must not be empty".into(),
        ));
    }
    ensure_all_finite(&spec.times, "times")?;
    if spec.times[0] <= 0.0 || spec.times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "times must be strictly positive and strictly increasing".into(),
        ));
    }
    ensure_real_slice_finite(
        &[
            spec.risk_free_rate,
            spec.cpty_hazard_rate,
            spec.bank_hazard_rate,
            spec.im_funding_spread,
        ],
        "SIMM MVA AD parameters",
    )?;
    if spec.cpty_hazard_rate.val() < 0.0
        || spec.bank_hazard_rate.val() < 0.0
        || spec.im_funding_spread.val() < 0.0
    {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "hazard rates and im_funding_spread must be non-negative".into(),
        ));
    }
    if spec.slice_sensitivities.len() != nt {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "slice_sensitivities length must match times.len()".into(),
        ));
    }

    let mut class_factors = [0_usize; 6];
    for c in 0..6 {
        spec.risk_classes[c].validate(SIMM_CLASS_NAMES[c])?;
        class_factors[c] = spec.risk_classes[c].total_factors();
    }
    if let Some(jacs) = &spec.ir_zero_to_par_jacobians
        && (jacs.len() != nt || jacs.iter().any(|j| j.tenors().len() != class_factors[0]))
    {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "ir_zero_to_par_jacobians dimensions must match times and IR factor count".into(),
        ));
    }

    let mut im_profile = Vec::with_capacity(nt);
    let mut class_im_profiles: [Vec<T>; 6] = std::array::from_fn(|_| Vec::with_capacity(nt));
    let mut mva = T::zero();
    let eff_rate = spec.risk_free_rate + spec.cpty_hazard_rate + spec.bank_hazard_rate;

    for k in 0..nt {
        let t_k = spec.times[k];
        let prev_t = if k == 0 { 0.0 } else { spec.times[k - 1] };
        let dt = t_k - prev_t;

        let mut class_margins = [T::zero(); 6];
        for c in 0..6 {
            let fc = class_factors[c];
            let raw = &spec.slice_sensitivities[k][c];
            if raw.len() != fc {
                return Err(AbsdeSimmXvaError::DimensionMismatch(format!(
                    "slice {k} class {} length {} != {fc}",
                    SIMM_CLASS_NAMES[c],
                    raw.len()
                )));
            }
            ensure_real_slice_finite(raw, SIMM_CLASS_NAMES[c])?;
            if fc == 0 {
                class_im_profiles[c].push(T::zero());
                continue;
            }
            let pulled: Vec<T>;
            let par_sens: &[T] = if c == 0 {
                if let Some(jacs) = &spec.ir_zero_to_par_jacobians {
                    pulled = jacs[k].pullback_zero_to_par_generic(raw)?;
                    &pulled
                } else {
                    raw
                }
            } else {
                raw
            };
            let cm = eval_single_class_simm(&spec.risk_classes[c], par_sens);
            if !cm.all_lanes_finite() {
                return Err(AbsdeSimmXvaError::NonFiniteExposure(format!(
                    "slice {k} class {} margin is non-finite",
                    SIMM_CLASS_NAMES[c]
                )));
            }
            class_margins[c] = cm;
            class_im_profiles[c].push(cm);
        }
        let im_k = compute_isda_simm_6_risk_classes(&class_margins);
        if !im_k.all_lanes_finite() {
            return Err(AbsdeSimmXvaError::NonFiniteExposure(format!(
                "slice {k} SIMM IM is non-finite"
            )));
        }
        im_profile.push(im_k);

        let df_joint = (-eff_rate * t_k).exp();
        mva += spec.im_funding_spread * im_k * df_joint * dt;
        if !mva.all_lanes_finite() {
            return Err(AbsdeSimmXvaError::NonFiniteExposure(format!(
                "slice {k} MVA is non-finite"
            )));
        }
    }

    Ok(SimmMvaSensitivityReport {
        im_profile,
        class_im_profiles,
        mva,
    })
}

// ---------------------------------------------------------------------------
// Section 4: EU CRR Art. 105 / EBA RTS (EU 2016/101) Prudent Valuation AVA
// ---------------------------------------------------------------------------

/// Input specification for EU CRR Article 105 / EBA RTS (`EU 2016/101`) Core Approach
/// Additional Valuation Adjustments (`AVA`) and Model Risk (`AVA_MoRi`).
#[derive(Clone, Debug, PartialEq)]
pub struct PrudentValuationAvaSpec {
    /// Accounting fair value `V_{FV}` of the valuation position or portfolio.
    pub fair_value: f64,
    /// Ensemble of candidate calibrated model valuations `V^{(1)}, ..., V^{(M_{mod})}`
    /// (e.g. Dupire LV, Heston SV, SLV, SABR/ZABR) evaluated at `90%` prudence (`Q_{0.10}`).
    pub candidate_model_valuations: Vec<f64>,
    /// Parameter calibration uncertainty spread at the `90%` confidence interval (`>= 0`).
    pub parameter_calibration_ci_spread: f64,
    /// Market Price Uncertainty (`AVA_MPU`, EBA RTS Art. 9) before diversification (`>= 0`).
    pub ava_mpu: f64,
    /// Close-Out Costs (`AVA_CoC`, EBA RTS Art. 10) before diversification (`>= 0`).
    pub ava_coc: f64,
    /// Unearned Credit Spreads (`AVA_UCS`, EBA RTS Art. 12, `>= 0`).
    pub ava_ucs: f64,
    /// Investing and Funding Costs (`AVA_IFC`, EBA RTS Art. 13, `>= 0`).
    pub ava_ifc: f64,
    /// Concentrated Positions (`AVA_Conc`, EBA RTS Art. 14, `>= 0`).
    pub ava_conc: f64,
    /// Future Administrative Costs (`AVA_FAC`, EBA RTS Art. 15, `>= 0`).
    pub ava_fac: f64,
    /// Early Termination (`AVA_ET`, EBA RTS Art. 16, `>= 0`).
    pub ava_et: f64,
    /// Operational Risk (`AVA_OpRisk`, EBA RTS Art. 17, `>= 0`).
    pub ava_op_risk: f64,
}

/// Category-level and CET1-aggregated prudent valuation `AVA` report under CRR Art. 105.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrudentValuationAvaReport {
    pub model_valuation_p10: f64,
    pub model_ensemble_dispersion_ava: f64,
    pub parameter_calibration_ava: f64,
    pub ava_mpu: f64,
    pub ava_coc: f64,
    pub ava_mori: f64,
    pub ava_ucs: f64,
    pub ava_ifc: f64,
    pub ava_conc: f64,
    pub ava_fac: f64,
    pub ava_et: f64,
    pub ava_op_risk: f64,
    pub diversification_alpha: f64,
    pub diversified_core_ava: f64,
    pub non_diversifiable_ava: f64,
    pub total_cet1_ava_deduction: f64,
    pub prudent_value: f64,
}

/// Computes category-level Additional Valuation Adjustments including `AVA_MoRi` from a
/// model-ensemble valuation distribution at the 90% prudence quantile (`Q_{0.10}`), applying
/// the statutory EBA RTS Art. 9–11 `\alpha = 0.5` aggregation weight on `MPU + CoC + MoRi`
/// and `1.0` on non-diversifiable categories to obtain `total_cet1_ava_deduction`.
pub fn compute_crr_art105_ava_mori(
    spec: &PrudentValuationAvaSpec,
) -> Result<PrudentValuationAvaReport, AbsdeSimmXvaError> {
    if spec.candidate_model_valuations.is_empty() {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "candidate_model_valuations must contain at least 1 valuation".into(),
        ));
    }
    ensure_all_finite(
        &spec.candidate_model_valuations,
        "candidate_model_valuations",
    )?;
    let scalars = [
        spec.fair_value,
        spec.parameter_calibration_ci_spread,
        spec.ava_mpu,
        spec.ava_coc,
        spec.ava_ucs,
        spec.ava_ifc,
        spec.ava_conc,
        spec.ava_fac,
        spec.ava_et,
        spec.ava_op_risk,
    ];
    ensure_all_finite(&scalars, "PrudentValuationAvaSpec parameters")?;

    if [
        spec.parameter_calibration_ci_spread,
        spec.ava_mpu,
        spec.ava_coc,
        spec.ava_ucs,
        spec.ava_ifc,
        spec.ava_conc,
        spec.ava_fac,
        spec.ava_et,
        spec.ava_op_risk,
    ]
    .iter()
    .any(|&x| x < 0.0)
    {
        return Err(AbsdeSimmXvaError::InvalidInput(
            "all category AVAs and calibration CI spreads must be non-negative".into(),
        ));
    }

    let p10 = empirical_quantile(&spec.candidate_model_valuations, 0.10);
    let model_ensemble_dispersion_ava = (spec.fair_value - p10).max(0.0);
    let ava_mori = model_ensemble_dispersion_ava + spec.parameter_calibration_ci_spread;

    let diversification_alpha = 0.5;
    let diversified_core_ava = diversification_alpha * (spec.ava_mpu + spec.ava_coc + ava_mori);
    let non_diversifiable_ava =
        spec.ava_ucs + spec.ava_ifc + spec.ava_conc + spec.ava_fac + spec.ava_et + spec.ava_op_risk;
    let total_cet1_ava_deduction = diversified_core_ava + non_diversifiable_ava;
    let prudent_value = spec.fair_value - total_cet1_ava_deduction;

    Ok(PrudentValuationAvaReport {
        model_valuation_p10: p10,
        model_ensemble_dispersion_ava,
        parameter_calibration_ava: spec.parameter_calibration_ci_spread,
        ava_mpu: spec.ava_mpu,
        ava_coc: spec.ava_coc,
        ava_mori,
        ava_ucs: spec.ava_ucs,
        ava_ifc: spec.ava_ifc,
        ava_conc: spec.ava_conc,
        ava_fac: spec.ava_fac,
        ava_et: spec.ava_et,
        ava_op_risk: spec.ava_op_risk,
        diversification_alpha,
        diversified_core_ava,
        non_diversifiable_ava,
        total_cet1_ava_deduction,
        prudent_value,
    })
}
