//! Explicit backward Anticipated BSDE (`ABSDE`) coupled XVA solver, twin-MC regression
//! error certification, dynamic pathwise 6-class ISDA SIMM `MVA` with zero-to-par Jacobian
//! pullback, and EU CRR Art. 105 / EBA RTS prudent valuation `AVA`.

use crate::cam_amc_cube::{
    CamAmcBasisKind, dense_cholesky_factor, dense_cholesky_solve, eval_poly_1d,
    standardized_feature_moments,
};
use crate::sa_cva::net_sensitivities;
use crate::simm::{exact_dot, margin_cash_product};
use crate::{SimmBucket, compute_isda_simm, compute_isda_simm_6_risk_classes};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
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

struct HermiteAxis {
    column: usize,
    origin: f64,
    scale: f64,
}

impl HermiteAxis {
    fn value(&self, x: f64) -> f64 {
        let shifted = x - self.origin;
        if shifted.is_finite() {
            shifted / self.scale
        } else {
            x / self.scale - self.origin / self.scale
        }
    }
}

struct StandardizedHermiteBasis {
    axes: Vec<HermiteAxis>,
    means: Vec<f64>,
    stds: Vec<f64>,
    multi_indices: Vec<Vec<usize>>,
    max_degree: usize,
}

fn regression_too_large() -> AbsdeSimmXvaError {
    AbsdeSimmXvaError::DimensionMismatch("Hermite regression size overflow".into())
}

fn regression_buffer(n: usize, k: usize) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    let len = n.checked_mul(k).ok_or_else(regression_too_large)?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| regression_too_large())?;
    buffer.resize(len, 0.);
    Ok(buffer)
}

impl StandardizedHermiteBasis {
    fn from_states(
        states: &[f64],
        n: usize,
        dim: usize,
        max_degree: usize,
        ridge: f64,
    ) -> Result<Self, AbsdeSimmXvaError> {
        // Remove constant columns before enumerating terms. Rescale only
        // when squaring the spread would lose information or overflow.
        let mut axes = Vec::new();
        for j in 0..dim {
            let (lo, hi) = states
                .chunks_exact(dim)
                .fold((states[j], states[j]), |(lo, hi), row| {
                    (lo.min(row[j]), hi.max(row[j]))
                });
            if lo == hi {
                continue;
            }
            let peak = hi.abs().max(lo.abs());
            let spread = hi - lo;
            let (origin, scale) = if !spread.is_finite() {
                (0., peak)
            } else if peak > 1e140 || spread <= 1e-10 * (n as f64).sqrt().max(peak) {
                (lo, spread)
            } else {
                (0., 1.)
            };
            axes.push(HermiteAxis {
                column: j,
                origin,
                scale,
            });
        }
        let d = axes.len();
        let (means, stds, active) = standardized_feature_moments(n, d, |p, j| {
            axes[j].value(states[p * dim + axes[j].column])
        });
        // There are C(d + degree, degree) columns including the intercept.
        let nb =
            ql_math::total_degree_basis_size(d, max_degree).ok_or_else(regression_too_large)?;
        if ridge == 0. && nb > n {
            return Err(AbsdeSimmXvaError::SingularRegressionBasis(
                "more basis functions than paths".into(),
            ));
        }
        std::alloc::Layout::array::<f64>(nb.checked_mul(nb).ok_or_else(regression_too_large)?)
            .map_err(|_| regression_too_large())?;
        let multi_indices = ql_math::total_degree_multi_indices(&active, max_degree)
            .ok_or_else(regression_too_large)?;
        Ok(Self {
            axes,
            means,
            stds,
            multi_indices,
            max_degree,
        })
    }

    fn eval_design_matrix(
        &self,
        states: &[f64],
        dim: usize,
    ) -> Result<Vec<f64>, AbsdeSimmXvaError> {
        let nb = self.multi_indices.len();
        let mut design = regression_buffer(states.len() / dim, nb)?;
        let stride = self.max_degree + 1;
        let mut herm = regression_buffer(self.axes.len(), stride)?;
        for (row, out) in states.chunks_exact(dim).zip(design.chunks_exact_mut(nb)) {
            for (j, axis) in self.axes.iter().enumerate() {
                let z = (axis.value(row[axis.column]) - self.means[j]) / self.stds[j];
                eval_poly_1d(
                    z,
                    self.max_degree,
                    CamAmcBasisKind::Hermite,
                    &mut herm[j * stride..(j + 1) * stride],
                );
            }
            for (v, index) in out.iter_mut().zip(&self.multi_indices) {
                *v = 1.;
                for (j, &degree) in index.iter().enumerate() {
                    if degree > 0 {
                        *v *= herm[j * stride + degree];
                    }
                }
            }
        }
        ensure_all_finite(&design, "Hermite design")?;
        Ok(design)
    }
}

fn cholesky_factorize(a: &[f64], n: usize) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    dense_cholesky_factor(a, n, 1e-15).map_err(|(i, sum)| {
        AbsdeSimmXvaError::SingularRegressionBasis(format!(
            "non-positive Cholesky pivot {sum:.3e} at basis index {i}"
        ))
    })
}

fn build_gram_cholesky(
    design: &[f64],
    n_paths: usize,
    nb: usize,
    ridge_lambda: f64,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    let inv_p = 1.0 / n_paths as f64;
    let mut gram = regression_buffer(nb, nb)?;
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

struct PrecomputedStepRegression {
    design: Vec<f64>,
    gram_lower: Vec<f64>,
    nb: usize,
}

impl PrecomputedStepRegression {
    fn new(
        basis: &StandardizedHermiteBasis,
        states: &[f64],
        dim: usize,
        ridge: f64,
    ) -> Result<Self, AbsdeSimmXvaError> {
        let nb = basis.multi_indices.len();
        let design = basis.eval_design_matrix(states, dim)?;
        let gram_lower = build_gram_cholesky(&design, states.len() / dim, nb, ridge)?;
        Ok(Self {
            design,
            gram_lower,
            nb,
        })
    }

    fn project(&self, targets: &[f64]) -> Result<Vec<f64>, AbsdeSimmXvaError> {
        self.predict(targets, &self.design)
    }

    fn predict(&self, targets: &[f64], eval: &[f64]) -> Result<Vec<f64>, AbsdeSimmXvaError> {
        ensure_all_finite(targets, "Hermite response")?;
        let n_eval = eval.len() / self.nb;
        // The intercept is unpenalized. An exactly constant target is in
        // its span, even on a grid with varying state variables.
        if targets.iter().all(|&y| y == targets[0]) {
            return Ok(vec![targets[0]; n_eval]);
        }
        if self.nb == 1 {
            return Ok(vec![checked_path_mean(targets)?; n_eval]);
        }
        let peak = targets.iter().fold(0_f64, |m, y| m.max(y.abs()));
        // Leave headroom for the entire design column, without dividing
        // small responses by an arbitrarily large offsetting cash amount.
        let scale = if peak > 1e140 {
            self.design.iter().fold(1_f64, |m, x| m.max(x.abs())) * targets.len() as f64
        } else if peak < 1e-140 {
            peak
        } else {
            1.
        };
        let mut rhs = vec![0.; self.nb];
        for (row, &y) in self.design.chunks_exact(self.nb).zip(targets) {
            let y = y / scale;
            for (b, &x) in rhs.iter_mut().zip(row) {
                *b += x * y;
            }
        }
        let inv_p = 1. / targets.len() as f64;
        for (j, v) in rhs.iter_mut().enumerate() {
            if v.abs() <= f64::EPSILON.sqrt() * (peak / scale) {
                *v = exact_dot(
                    self.design
                        .chunks_exact(self.nb)
                        .zip(targets)
                        .map(|(row, &y)| (row[j], y / scale)),
                );
            }
            *v *= inv_p;
        }
        let beta = dense_cholesky_solve(&self.gram_lower, &rhs, self.nb);
        let mut values = eval_linear_model(eval, &beta, n_eval, self.nb);
        for v in &mut values {
            *v *= scale;
        }
        ensure_all_finite(&values, "Hermite prediction")?;
        Ok(values)
    }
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
    if sorted[lo] == sorted[hi] {
        return sorted[lo];
    }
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

    let max_iters = 18;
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
        let next_beta = dense_cholesky_solve(&lower, &rhs, nb);
        ensure_all_finite(&next_beta, "quantile coefficients")?;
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
    if n_train.checked_mul(state_dim) != Some(states_train.len())
        || !states_eval.len().is_multiple_of(state_dim)
    {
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

    let basis = StandardizedHermiteBasis::from_states(
        states_train,
        n_train,
        state_dim,
        polynomial_degree,
        ridge_lambda,
    )?;
    let fit = PrecomputedStepRegression::new(&basis, states_train, state_dim, ridge_lambda)?;
    let eval = basis.eval_design_matrix(states_eval, state_dim)?;
    fit.predict(targets_train, &eval)
}

// ---------------------------------------------------------------------------
// Section 1: Abbas-Turki, Crépey, Li and Saadeddine (arXiv:2401.13314) ABSDE XVA Solver
// ---------------------------------------------------------------------------

/// Specification for coupled `CA + KVA` pricing under the Abbas-Turki, Crépey, Li and Saadeddine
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
    /// Nonnegative amount used for IM funding and as protection against
    /// simulated default jumps in economic capital. The CVA/DVA drivers
    /// use clean MTM less the separately supplied collateral balance.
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

fn precompute_step_regressions(
    spec: &AnticipatedBsdeXvaSpec,
) -> Result<Vec<PrecomputedStepRegression>, AbsdeSimmXvaError> {
    let n_steps = spec.times.len() - 1;
    let p = spec.n_paths;
    let d = spec.state_dim;
    let mut steps = Vec::with_capacity(n_steps);
    for k in 0..n_steps {
        let state_slice = &spec.states[k * p * d..(k + 1) * p * d];
        let basis = StandardizedHermiteBasis::from_states(
            state_slice,
            p,
            d,
            spec.polynomial_degree,
            spec.ridge_lambda,
        )?;
        steps.push(PrecomputedStepRegression::new(
            &basis,
            state_slice,
            d,
            spec.ridge_lambda,
        )?);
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
    let k_hor = k.saturating_add(spec.lookahead_steps_1y).min(n_steps);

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
            weighted_lgd_exp +=
                margin_cash_product([risky_disc, lam_dt, spec.cpty_lgd, unmargined]);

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
        raw_xva[p] = net_sensitivities(
            [
                risky_disc * ca_grid[idx_hor],
                future_ca_cf,
                d_k * kva_grid[(k + 1) * p_count + p],
            ]
            .into_iter(),
        );

        if cum_lambda_c > 0. {
            let p_def = -(-cum_lambda_c).exp_m1();
            let u = norm_cdf(rng.normal4(p as u64, k as u32)[0]);
            jump_loss[p] = if u < p_def {
                (weighted_lgd_exp / cum_lambda_c) * (-cum_lambda_c).exp()
            } else {
                -weighted_lgd_exp * (p_def / cum_lambda_c)
            };
        }
    }

    let mean_clean = step_reg.project(&raw_clean)?;
    let mean_xva = step_reg.project(&raw_xva)?;
    let mut losses = vec![0.0; p_count];
    for p in 0..p_count {
        losses[p] = net_sensitivities(
            [
                (raw_clean[p] - mean_clean[p]),
                (raw_xva[p] - mean_xva[p]),
                jump_loss[p],
            ]
            .into_iter(),
        );
    }
    ensure_all_finite(&losses, "anticipated losses")?;
    if losses.iter().all(|&x| x == losses[0]) {
        return Ok(vec![losses[0].max(0.); p_count]);
    }
    if step_reg.nb == 1 {
        // At a constant state the empirical tail is observable directly.
        // Include only the required mass at the quantile atom.
        losses.sort_by(f64::total_cmp);
        let weights = crate::empirical_es_weights(p_count, spec.kva_confidence_alpha)
            .map_err(|e| AbsdeSimmXvaError::InvalidInput(e.to_string()))?;
        let terms: Vec<_> = weights
            .into_iter()
            .zip(losses)
            .filter(|(w, _)| *w != 0.)
            .map(|(w, x)| (ql_ad::ScaledJetCoeff::from_f64(w), [x]))
            .collect();
        let es = ql_ad::sum_products(&terms);
        ensure_all_finite(&[es], "unconditional expected shortfall")?;
        return Ok(vec![es.max(0.); p_count]);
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

    ensure_all_finite(&q_hat, "conditional quantile")?;
    let tail_scale = 1.0 / (1.0 - spec.kva_confidence_alpha);
    let mut excess = vec![0.0; p_count];
    for p in 0..p_count {
        excess[p] = q_hat[p] + tail_scale * (losses[p] - q_hat[p]).max(0.0);
    }
    let es_hat = step_reg.project(&excess)?;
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

fn checked_path_mean(values: &[f64]) -> Result<f64, AbsdeSimmXvaError> {
    let sum = net_sensitivities(values.iter().copied());
    if sum.is_finite() {
        return Ok(sum * (1. / values.len() as f64));
    }
    let invalid = |e: SampleError| AbsdeSimmXvaError::NonFiniteExposure(e.to_string());
    let mut moments = MonteCarloMoments::default();
    for &v in values {
        moments.push(v).map_err(invalid)?;
    }
    moments.sample_mean().map_err(invalid)
}

fn build_absde_report(
    p_count: usize,
    state: &BsdeSweepState,
    ec_grid: &[f64],
    backward_sweeps: usize,
    picard_max_diff_history: Vec<f64>,
) -> Result<AnticipatedBsdeXvaReport, AbsdeSimmXvaError> {
    let profile = |grid: &[f64]| {
        grid.chunks_exact(p_count)
            .map(checked_path_mean)
            .collect::<Result<Vec<_>, _>>()
    };
    let mean_ca_profile = profile(&state.ca_grid)?;
    let mean_kva_profile = profile(&state.kva_grid)?;
    let mean_ec_profile = profile(ec_grid)?;
    let ca_t0 = mean_ca_profile[0];
    let kva_t0 = mean_kva_profile[0];
    let total_xva_t0 = ca_t0 + kva_t0;
    let cva_t0 = checked_path_mean(&state.cva_slice0)?;
    let dva_t0 = checked_path_mean(&state.dva_slice0)?;
    let fca_t0 = checked_path_mean(&state.fca_slice0)?;
    let fba_t0 = checked_path_mean(&state.fba_slice0)?;
    let mva_t0 = checked_path_mean(&state.mva_slice0)?;
    let mut fva_t0 = fca_t0 - fba_t0;
    if fca_t0 != 0. && fva_t0.abs() <= f64::EPSILON.sqrt() * fca_t0.abs() {
        // Gross funding means can each have rounded away the net spread.
        let pairs = state
            .fca_slice0
            .iter()
            .zip(&state.fba_slice0)
            .flat_map(|(&a, &b)| [a, -b]);
        let net = net_sensitivities(pairs);
        if net.is_finite() {
            fva_t0 = net * (1. / p_count as f64);
        }
    }
    ensure_all_finite(&[total_xva_t0, fva_t0], "ABSDE totals")?;
    Ok(AnticipatedBsdeXvaReport {
        ca_t0,
        kva_t0,
        total_xva_t0,
        cva_t0,
        dva_t0,
        fca_t0,
        fba_t0,
        fva_t0,
        mva_t0,
        ec_t0: mean_ec_profile[0],
        mean_ca_profile,
        mean_kva_profile,
        mean_ec_profile,
        backward_sweeps,
        picard_max_diff_history,
    })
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

        ensure_all_finite(&disc_vec, "discount factors")?;
        let mut project_discounted = |slice: &[f64]| {
            for p in 0..p_count {
                disc_buf[p] = disc_vec[p] * slice[p];
            }
            step_reg.project(&disc_buf)
        };

        let next_start = (k + 1) * p_count;
        let next_end = next_start + p_count;

        let cont_kva_curr = project_discounted(&kva_curr[next_start..next_end])?;
        let cont_kva_prev = frozen_prev
            .map(|(_, kva_prev, _)| project_discounted(&kva_prev[next_start..next_end]))
            .transpose()?;
        let cont_kva_offset = cont_kva_prev.as_deref().unwrap_or(&cont_kva_curr);

        for p in 0..p_count {
            let cap_at_risk = if spec.fungible_capital_offset {
                (ec_k[p] - cont_kva_offset[p]).max(0.0)
            } else {
                ec_k[p]
            };
            kva_curr[k * p_count + p] =
                cont_kva_curr[p] + margin_cash_product([spec.hurdle_rate, cap_at_risk, dt_k]);
        }

        let cont_ca_curr = project_discounted(&ca_curr[next_start..next_end])?;
        let cont_ca_prev = frozen_prev
            .map(|(ca_prev, _, _)| project_discounted(&ca_prev[next_start..next_end]))
            .transpose()?;
        let cont_ca_offset = cont_ca_prev.as_deref().unwrap_or(&cont_ca_curr);

        let mut cva_cur = project_discounted(&cva_next)?;
        let mut dva_cur = project_discounted(&dva_next)?;
        let mut fca_cur = project_discounted(&fca_next)?;
        let mut fba_cur = project_discounted(&fba_next)?;
        let mut mva_cur = project_discounted(&mva_next)?;

        let kva_for_reserve = match frozen_prev {
            Some((_, kva_prev, _)) => kva_prev,
            None => &kva_curr,
        };

        for p in 0..p_count {
            let idx = k * p_count + p;
            let net_uncoll = spec.clean_mtm[idx] - spec.collateral[idx];
            let cva_inc = margin_cash_product([
                spec.cpty_hazard_rates[idx],
                spec.cpty_lgd,
                net_uncoll.max(0.),
                dt_k,
            ]);
            let dva_inc = if spec.bilateral_default {
                margin_cash_product([
                    spec.bank_hazard_rates[idx],
                    spec.bank_lgd,
                    (-net_uncoll).max(0.),
                    dt_k,
                ])
            } else {
                0.0
            };
            let mva_inc =
                margin_cash_product([spec.im_funding_spread, spec.initial_margin[idx], dt_k]);
            let reserve_offset = if spec.fungible_capital_offset {
                cont_ca_offset[p] + kva_for_reserve[idx]
            } else {
                0.0
            };
            let f_req = net_uncoll - reserve_offset;
            let fca_inc = margin_cash_product([spec.borrowing_spread, f_req.max(0.), dt_k]);
            let fba_inc = margin_cash_product([spec.lending_spread, (-f_req).max(0.), dt_k]);

            let driver_step =
                net_sensitivities([cva_inc, -dva_inc, fca_inc, -fba_inc, mva_inc].into_iter());
            ca_driver_curr[idx] = driver_step;
            ca_curr[idx] = cont_ca_curr[p] + driver_step;

            cva_cur[p] += cva_inc;
            dva_cur[p] += dva_inc;
            fca_cur[p] += fca_inc;
            fba_cur[p] += fba_inc;
            mva_cur[p] += mva_inc;
            ensure_all_finite(
                &[
                    net_uncoll,
                    f_req,
                    driver_step,
                    ca_curr[idx],
                    kva_curr[idx],
                    cva_cur[p],
                    dva_cur[p],
                    fca_cur[p],
                    fba_cur[p],
                    mva_cur[p],
                ],
                "backward XVA sweep",
            )?;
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
/// following Abbas-Turki, Crépey, Li and Saadeddine (`arXiv:2401.13314`).
/// This variant uses Hermite regression with Huber-smoothed conditional
/// quantiles and exact empirical expected shortfall for a constant state.
/// It discounts continuation values, applies current-step cash rates over
/// the interval, and charges the hurdle rate on current economic capital
/// after any continuation KVA offset. The lookahead loss includes one
/// centered Bernoulli jump with probability derived from integrated hazard.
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
    build_absde_report(p_count, &state, &ec_grid, 1, Vec::new())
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
    let mut picard_max_diff_history = Vec::new();
    if picard_tol == 0.
        && picard_max_diff_history
            .try_reserve_exact(max_picard_iters)
            .is_err()
    {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "Picard history too large".into(),
        ));
    }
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
        ensure_all_finite(&[max_diff], "Picard step")?;
        picard_max_diff_history.push(max_diff);

        state = next;

        if picard_tol > 0.0 && max_diff <= picard_tol {
            break;
        }
    }

    build_absde_report(p_count, &state, &ec_grid, sweeps, picard_max_diff_history)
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
    unit: f64,
    perm: Vec<usize>,
}

fn piecewise_linear_weights(tenors: &[f64], t: f64) -> [(usize, f64); 2] {
    let i = tenors.partition_point(|&tau| tau < t);
    if i == 0 || i == tenors.len() || t == tenors[i] {
        let j = i.min(tenors.len() - 1);
        return [(j, 1.), (j, 0.)];
    }
    let w = (t - tenors[i - 1]) / (tenors[i] - tenors[i - 1]);
    [(i - 1, 1. - w), (i, w)]
}

fn coupon_schedule(
    maturity: f64,
    tenors: &[f64],
    payments_per_year: usize,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    if payments_per_year == 0 {
        return Ok(tenors[..tenors.partition_point(|&tau| tau <= maturity)].to_vec());
    }
    let frequency = payments_per_year as f64;
    let count = (maturity * frequency).ceil();
    let mut dates = Vec::new();
    if count > (1_u64 << f64::MANTISSA_DIGITS) as f64
        || dates.try_reserve_exact(count as usize).is_err()
    {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "coupon schedule too large".into(),
        ));
    }
    for j in 1..count as usize {
        let t = j as f64 / frequency;
        if t < maturity {
            dates.push(t);
        }
    }
    dates.push(maturity);
    Ok(dates)
}

fn pillar_discount(
    tenors: &[f64],
    rates: &[f64],
    t: f64,
) -> Result<(f64, [(usize, f64); 2]), AbsdeSimmXvaError> {
    let weights = piecewise_linear_weights(tenors, t);
    let z: f64 = weights.iter().map(|&(j, w)| w * rates[j]).sum();
    let df = (-z * t).exp();
    if !df.is_finite() || df <= 0. {
        return Err(AbsdeSimmXvaError::NonFiniteExposure(
            "coupon discount factor".into(),
        ));
    }
    Ok((df, weights))
}

// Integrate each linear hat function, flat to the first pillar. A coupon
// can straddle multiple knots or end partway through a hazard interval.
fn integrated_hazard_weights(tenors: &[f64], t: f64, areas: &mut [f64]) {
    areas.fill(0.);
    areas[0] = t.min(tenors[0]);
    for i in 1..tenors.len() {
        if t <= tenors[i - 1] {
            break;
        }
        let span = tenors[i] - tenors[i - 1];
        let dt = t.min(tenors[i]) - tenors[i - 1];
        let right = dt * (0.5 * (dt / span));
        areas[i - 1] += dt - right;
        areas[i] = right;
    }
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
    swap_quotes(tenors, zero_rates, payments_per_year, None)
}

fn swap_quotes(
    tenors: &[f64],
    zero_rates: &[f64],
    payments_per_year: usize,
    mut jacobian: Option<&mut Vec<Vec<f64>>>,
) -> Result<Vec<f64>, AbsdeSimmXvaError> {
    validate_tenors(tenors)?;
    if zero_rates.len() != tenors.len() {
        return Err(AbsdeSimmXvaError::DimensionMismatch(
            "zero_rates length must match tenors length".into(),
        ));
    }
    ensure_all_finite(zero_rates, "zero_rates")?;
    let mut rates = Vec::with_capacity(tenors.len());
    for (m, &maturity) in tenors.iter().enumerate() {
        let mut d_ann = jacobian.is_some().then(|| vec![0.; tenors.len()]);
        let mut ann = 0.;
        let mut prev = 0.;
        for t in coupon_schedule(maturity, tenors, payments_per_year)? {
            let (df, weights) = pillar_discount(tenors, zero_rates, t)?;
            let accrual = (t - prev) * df;
            ann += accrual;
            if let Some(d) = &mut d_ann {
                for (j, w) in weights {
                    d[j] -= t * accrual * w;
                }
            }
            prev = t;
        }
        let log_df = -zero_rates[m] * maturity;
        let rate = if log_df.abs() < f64::MIN_POSITIVE {
            zero_rates[m] * (maturity / ann)
        } else {
            -log_df.exp_m1() / ann
        };
        ensure_all_finite(&[ann, rate], "par swap quote")?;
        rates.push(rate);
        if let (Some(rows), Some(mut d)) = (&mut jacobian, d_ann) {
            for (j, v) in d.iter_mut().enumerate() {
                let d_num = if j == m { maturity * log_df.exp() } else { 0. };
                *v = (d_num - rate * *v) / ann;
            }
            rows.push(d);
        }
    }
    Ok(rates)
}

impl ZeroToParJacobian {
    /// Factors a caller-supplied `K x K` Jacobian `J_{par/zero} = \partial R_{par} / \partial z`.
    pub fn from_jacobian_matrix(
        tenors: Vec<f64>,
        jacobian: Vec<Vec<f64>>,
    ) -> Result<Self, AbsdeSimmXvaError> {
        validate_tenors(&tenors)?;
        let n = tenors.len();
        if jacobian.len() != n || jacobian.iter().any(|row| row.len() != n) {
            return Err(AbsdeSimmXvaError::DimensionMismatch(
                "jacobian dimensions must match tenors length".into(),
            ));
        }
        let mut peak = 0_f64;
        for row in &jacobian {
            ensure_all_finite(row, "ZeroToParJacobian row")?;
            peak = row.iter().fold(peak, |m, x| m.max(x.abs()));
        }
        if peak == 0. {
            return Err(AbsdeSimmXvaError::SingularParJacobian(
                "identically zero Jacobian matrix".into(),
            ));
        }
        let unit = if (1e-140..=1e140).contains(&peak) {
            1.
        } else {
            ql_ad::scalbn_bits(1., ql_ad::frexp_bits(peak).1 - 1)
        };
        let mut lu = jacobian.clone();
        let mut inf_norm = 0_f64;
        for row in &mut lu {
            if unit != 1. {
                for x in row.iter_mut() {
                    *x /= unit;
                }
            }
            inf_norm = inf_norm.max(row.iter().map(|x| x.abs()).sum());
        }
        let pivot_tol = 1e-13 * inf_norm;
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

        Ok(Self {
            tenors,
            jacobian,
            lu,
            unit,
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
        let mut jac = Vec::with_capacity(tenors.len());
        swap_quotes(tenors, zero_rates, payments_per_year, Some(&mut jac))?;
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
            let mut prot = 0.;
            let mut d_prot = vec![0.; k];
            let mut rpv01 = 0.;
            let mut d_rpv01 = vec![0.; k];
            let mut areas = vec![0.; k];
            let mut prev = 0.;
            let mut prev_integral = 0.;
            let mut prev_survival = 1.;
            let mut prev_derivative = vec![0.; k];
            for t in coupon_schedule(tau_m, tenors, payments_per_year)? {
                let (df, _) = pillar_discount(tenors, zero_rates, t)?;
                integrated_hazard_weights(tenors, t, &mut areas);
                let integral: f64 = areas.iter().zip(hazard_rates).map(|(a, h)| a * h).sum();
                ensure_all_finite(&[integral], "cumulative hazard")?;
                let survival = (-integral).exp();
                let accrual = (t - prev) * df;
                prot += lgd * df * prev_survival * -(prev_integral - integral).exp_m1();
                rpv01 += accrual * survival;
                for j in 0..=m {
                    let d_survival = -areas[j] * survival;
                    d_prot[j] += lgd * df * (prev_derivative[j] - d_survival);
                    d_rpv01[j] += accrual * d_survival;
                    prev_derivative[j] = d_survival;
                }
                prev = t;
                prev_integral = integral;
                prev_survival = survival;
            }
            let spread = prot / rpv01;
            ensure_all_finite(&[rpv01, spread], "par CDS quote")?;
            for j in 0..=m {
                jac[m][j] = (d_prot[j] - spread * d_rpv01[j]) / rpv01;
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
            let mut s = rhs[self.perm[i]] / self.unit;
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
        ensure_all_finite(&x, "zero-to-par direct solution")?;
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

        TapeScope::rollback_on_err(|| {
            // J = P^T L U => J^T = U^T L^T P. Solve U^T y = b, then L^T z = y, then x[perm[i]] = z[i].
            let mut y = vec![T::zero(); n];
            for i in 0..n {
                let mut s = if self.unit == 1. {
                    zero_sensitivities[i]
                } else {
                    zero_sensitivities[i] / self.unit
                };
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
            ensure_real_slice_finite(&s_par, "zero-to-par pullback")?;
            Ok(s_par)
        })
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

struct SimmClass<'a, T: Real> {
    buckets: Vec<SimmBucket<T>>,
    correlations: &'a [Vec<f64>],
}

impl<'a, T: Real> SimmClass<'a, T> {
    fn new(cfg: &'a SimmRiskClassConfig) -> Self {
        let buckets = cfg
            .buckets
            .iter()
            .map(|b| SimmBucket {
                sensitivities: vec![T::zero(); b.risk_weights.len()],
                risk_weights: b.risk_weights.clone(),
                concentration_threshold: b.concentration_threshold,
                intra_corr: b.intra_corr.clone(),
            })
            .collect();
        Self {
            buckets,
            correlations: &cfg.inter_bucket_corr,
        }
    }

    fn evaluate(&mut self, par: &[T]) -> T {
        let mut offset = 0;
        for b in &mut self.buckets {
            let end = offset + b.sensitivities.len();
            b.sensitivities.copy_from_slice(&par[offset..end]);
            offset = end;
        }
        compute_isda_simm(&self.buckets, self.correlations)
    }
}

fn total_margin<T: Real>(margins: &[T; 6]) -> Result<T, AbsdeSimmXvaError> {
    let im = compute_isda_simm_6_risk_classes(margins);
    ensure_real_slice_finite(&[im], "six-class margin")?;
    Ok(im)
}

/// Pathwise dynamic 6-class ISDA SIMM `MVA` and MPoR exposure specification.
///
/// Uses caller-supplied bucket parameters and the v2.6 cross-class matrix.
/// CVA and MVA use right-endpoint annual rates, joint survival and discounting.
/// The order is `[InterestRate, CreditQualifying, CreditNonQualifying, Equity, Commodity, Fx]`.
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

fn csa_variation_margin_balance(spec: &PathwiseDynamicSimmMvaSpec, mark: f64, balance: f64) -> f64 {
    use CsaMarginCallRegime::*;
    let target = match spec.csa_regime {
        BothPay | TheyPay if mark > spec.threshold_cpty => mark - spec.threshold_cpty,
        BothPay | WePay if mark < -spec.threshold_bank => mark + spec.threshold_bank,
        _ => 0.,
    };
    if (target - balance).abs() >= spec.mta {
        target
    } else {
        balance
    }
}

// Keep the original accumulation order. If a sum of nonnegative exposures
// overflows, continue with an online mean from the previous partial sum.
#[derive(Clone, Copy, Default)]
struct ExposureSum {
    value: f64,
    online: bool,
}

impl ExposureSum {
    fn push(&mut self, exposure: f64, previous: usize) {
        if self.online {
            self.value += (exposure - self.value) / (previous + 1) as f64;
        } else if (self.value + exposure).is_finite() {
            self.value += exposure;
        } else {
            self.online = true;
            self.value /= previous as f64;
            self.value += (exposure - self.value) / (previous + 1) as f64;
        }
    }

    fn mean(self, inv_p: f64) -> f64 {
        if self.online {
            self.value
        } else {
            self.value * inv_p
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

// A rounded discount can vanish before it multiplies the cash. When
// subnormal or zero, lift spread × IM × dt × exp(-rate × t) jointly.
fn discounted_funding<T: Real>(spread: T, im: T, rate: T, discount: T, t: f64, dt: f64) -> T {
    if discount.val().is_normal() {
        return margin_cash_product([spread, im, discount, T::from_f64(dt)]);
    }
    let w = ql_math::scaled_math::scaled_exp(-ScaledJetCoeff::from_f64(rate.val()) * t) * dt;
    let cash = w * spread.val() * im.val();
    let grad = [w * im.val(), w * spread.val(), -cash * t];
    T::lift_jet2_fn(
        &[spread, im, rate],
        cash.to_f64(),
        |i| grad[i],
        |i, j| {
            if i == 2 || j == 2 {
                -grad[i.min(j)] * t
            } else if i != j {
                w
            } else {
                ScaledJetCoeff::ZERO
            }
        },
    )
}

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
    let mut classes = spec.risk_classes.each_ref().map(SimmClass::new);
    let mut epe_profile = Vec::with_capacity(nt);
    let mut ene_profile = Vec::with_capacity(nt);
    let mut im_mean_profile = Vec::with_capacity(nt);
    let mut im_quantile_95_profile = Vec::with_capacity(nt);
    let mut class_im_mean_profiles: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(nt));

    let mut cva = 0.0;
    let mut im_mitigated_cva = 0.0;
    let mut mva = 0.0;
    let mut im_slice = vec![0.0; p_count];
    let opening_vm = csa_variation_margin_balance(spec, spec.initial_mtm_t0, 0.);
    let mut vm = vec![opening_vm; p_count];
    let mut next_call = 0;
    let eff_rate = net_sensitivities(
        [
            spec.risk_free_rate,
            spec.cpty_hazard_rate,
            spec.bank_hazard_rate,
        ]
        .into_iter(),
    );

    for k in 0..nt {
        let t_k = spec.times[k];
        let prev_t = if k == 0 { 0.0 } else { spec.times[k - 1] };
        let dt = t_k - prev_t;
        // A call exactly at the MPoR cutoff is settled. Apply each call
        // once per path, including any intervening dates on an uneven grid.
        while next_call <= k && t_k - spec.times[next_call] >= spec.mpor_years {
            for (p, balance) in vm.iter_mut().enumerate() {
                let mark = spec.clean_mtm[next_call * p_count + p];
                *balance = csa_variation_margin_balance(spec, mark, *balance);
            }
            next_call += 1;
        }
        let mut epe_sum = ExposureSum::default();
        let mut ene_sum = ExposureSum::default();
        let mut epe_after_im_sum = ExposureSum::default();
        let mut im_sum = ExposureSum::default();
        let mut class_sums = [ExposureSum::default(); 6];

        for p in 0..p_count {
            let mut class_margins = [0.0_f64; 6];
            for c in 0..6 {
                let fc = class_factors[c];
                if fc == 0 {
                    continue;
                }
                let base = (k * p_count + p) * fc;
                let raw_sens = &spec.class_sensitivities[c][base..base + fc];
                let jac = match c {
                    0 => spec.ir_zero_to_par_jacobians.as_ref(),
                    1 => spec.credit_q_zero_to_par_jacobians.as_ref(),
                    _ => None,
                };
                let pulled = jac
                    .map(|j| j[k].pullback_zero_to_par(raw_sens))
                    .transpose()?;
                let par_sens = pulled.as_deref().unwrap_or(raw_sens);
                let cm = classes[c].evaluate(par_sens);
                ensure_all_finite(&[cm], SIMM_CLASS_NAMES[c])?;
                class_margins[c] = cm;
                class_sums[c].push(cm, p);
            }
            let im_pk = total_margin(&class_margins)?;
            im_slice[p] = im_pk;
            let mark = spec.clean_mtm[k * p_count + p];
            let gap = if spec.mpor_cashflow_mode == MporCashflowMode::StickyDate && next_call <= k {
                let flows = (next_call..=k).map(|m| spec.scheduled_cashflows[m * p_count + p]);
                net_sensitivities(std::iter::once(mark).chain(flows).chain([-vm[p]]))
            } else {
                mark - vm[p]
            };
            ensure_all_finite(&[im_pk, gap], "pathwise SIMM and collateral gap")?;
            im_sum.push(im_pk, p);
            epe_sum.push(gap.max(0.), p);
            ene_sum.push((-gap).max(0.), p);
            epe_after_im_sum.push((gap - im_pk).max(0.), p);
        }

        let epe_k = epe_sum.mean(inv_p);
        let ene_k = ene_sum.mean(inv_p);
        let epe_im_k = epe_after_im_sum.mean(inv_p);
        let im_mean_k = im_sum.mean(inv_p);

        epe_profile.push(epe_k);
        ene_profile.push(ene_k);
        im_mean_profile.push(im_mean_k);
        im_quantile_95_profile.push(empirical_quantile(&im_slice, 0.95));
        for c in 0..6 {
            class_im_mean_profiles[c].push(class_sums[c].mean(inv_p));
        }

        let df_joint = (-eff_rate * t_k).exp();
        let hazard_df = spec.cpty_hazard_rate * df_joint;
        let dp_cpty = hazard_df * dt;
        let loss = |epe: f64| {
            if epe == 0. || spec.cpty_lgd == 0. || spec.cpty_hazard_rate == 0. {
                return 0.;
            }
            let exposure = spec.cpty_lgd * epe;
            if df_joint.is_normal()
                && hazard_df.is_normal()
                && dp_cpty.is_normal()
                && exposure.is_normal()
            {
                exposure * dp_cpty
            } else {
                let df =
                    ql_math::scaled_math::scaled_exp(-ScaledJetCoeff::from_f64(eff_rate) * t_k);
                (df * spec.cpty_hazard_rate * dt * spec.cpty_lgd * epe).to_f64()
            }
        };
        cva += loss(epe_k);
        im_mitigated_cva += loss(epe_im_k);
        mva += discounted_funding(
            spec.im_funding_spread,
            im_mean_k,
            eff_rate,
            df_joint,
            t_k,
            dt,
        );
        ensure_all_finite(
            &[df_joint, cva, im_mitigated_cva, mva],
            "pathwise CVA and MVA",
        )?;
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

/// Six-class SIMM sensitivity MVA with the same v2.6 matrix and right-endpoint
/// cash convention as [`PathwiseDynamicSimmMvaSpec`].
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

    let mut classes = spec.risk_classes.each_ref().map(SimmClass::new);
    let mut im_profile = Vec::with_capacity(nt);
    let mut class_im_profiles: [Vec<T>; 6] = std::array::from_fn(|_| Vec::with_capacity(nt));
    let mut mva = T::zero();
    let eff_rate = net_sensitivities(
        [
            spec.risk_free_rate,
            spec.cpty_hazard_rate,
            spec.bank_hazard_rate,
        ]
        .into_iter(),
    );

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
            let cm = classes[c].evaluate(par_sens);
            if !cm.all_lanes_finite() {
                return Err(AbsdeSimmXvaError::NonFiniteExposure(format!(
                    "slice {k} class {} margin is non-finite",
                    SIMM_CLASS_NAMES[c]
                )));
            }
            class_margins[c] = cm;
            class_im_profiles[c].push(cm);
        }
        let im_k = total_margin(&class_margins)?;
        im_profile.push(im_k);

        let df_joint = (-eff_rate * t_k).exp();
        ensure_real_slice_finite(&[df_joint], "joint discount factor")?;
        mva += discounted_funding(spec.im_funding_spread, im_k, eff_rate, df_joint, t_k, dt);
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
    /// Additional model-calibration uncertainty at 90% confidence (nonnegative).
    /// Exclude uncertainty already in the ensemble or captured by market price
    /// uncertainty, including calibration from market-derived parameters.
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

/// Core approach, Annex Method 1 of EU 2016/101 with the post-2020 50% factor
/// for market price uncertainty, close-out costs and model risk. Supply the
/// remaining categories after any applicable adjustments. This model uses
/// the interpolated lower decile of signed values (higher is better for the
/// institution) and a separate calibration spread. The caller must establish
/// that the alternatives support 90% exit-price confidence under Article 11.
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
    let core = spec.ava_mpu + spec.ava_coc + ava_mori;
    let diversified_core_ava = if core.is_finite() {
        (1. - diversification_alpha) * core
    } else {
        spec.ava_mpu.midpoint(spec.ava_coc) + 0.5 * ava_mori
    };
    let non_diversifiable_ava =
        spec.ava_ucs + spec.ava_ifc + spec.ava_conc + spec.ava_fac + spec.ava_et + spec.ava_op_risk;
    let total_cet1_ava_deduction = diversified_core_ava + non_diversifiable_ava;
    let prudent_value = spec.fair_value - total_cet1_ava_deduction;
    ensure_all_finite(
        &[p10, ava_mori, total_cet1_ava_deduction, prudent_value],
        "prudent valuation",
    )?;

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
