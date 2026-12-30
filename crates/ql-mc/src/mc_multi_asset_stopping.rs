//! Multi-asset correlated Longstaff–Schwartz optimal stopping (`MCAmericanBasketEngine`)
//! with two-stage out-of-sample valuation and pathwise frozen-policy `Dual` AD sensitivities,
//! plus multi-asset roofed/floored Asian portfolio performance (`MCPagodaEngine`).

use crate::paths::{PayoffSum, gbm_drift, gbm_step, grid_discount, small_gbm_moves};
use crate::sample_moments::{AntitheticStats, MonteCarloMoments, OrderedSum};
use crate::{
    BridgeOrdering, BridgeUnits, BrownianSequence, Mt19937UniformRng, PhiloxRng,
    SobolBrownianGenerator, SobolFamily,
};
use core::fmt;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real};

/// Errors returned by multi-asset Monte Carlo engines (`MCAmericanBasketEngine`, `MCPagodaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub enum MultiAssetMcError {
    /// Invalid spot, volatility, rate, strike, maturity, or sample configuration.
    InvalidInput(String),
    /// Mismatched vector or correlation matrix dimension.
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    /// Invalid or non-positive-semidefinite correlation matrix.
    InvalidCorrelation(String),
    /// QMC sequence or Brownian bridge error.
    SequenceError(String),
}

impl fmt::Display for MultiAssetMcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid multi-asset MC input: {msg}"),
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidCorrelation(msg) => write!(f, "invalid correlation matrix: {msg}"),
            Self::SequenceError(msg) => write!(f, "QMC/bridge error: {msg}"),
        }
    }
}

impl From<crate::SampleError> for MultiAssetMcError {
    fn from(error: crate::SampleError) -> Self {
        Self::InvalidInput(error.to_string())
    }
}

impl std::error::Error for MultiAssetMcError {}

pub(crate) fn check_dimension(
    expected: usize,
    actual: usize,
    context: &'static str,
) -> Result<(), MultiAssetMcError> {
    if actual != expected {
        return Err(MultiAssetMcError::DimensionMismatch {
            expected,
            actual,
            context,
        });
    }
    Ok(())
}

/// Matrix square-root factorization for correlating independent Brownian increments.
/// Checked basket pricers may change basis near rank loss to preserve small
/// relative-return variances and exactly proportional asset loadings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorrelationRootKind {
    /// Lower-triangular Cholesky root $L L^\top = \Sigma$ when strictly positive definite,
    /// falling back to Spectral salvaging on semidefinite boundary matrices.
    Cholesky,
    /// Symmetric Schur (Jacobi) eigendecomposition root matching QuantLib
    /// `pseudoSqrt(correlation, SalvagingAlgorithm::Spectral)` in `StochasticProcessArray`.
    Spectral,
}

/// Random or quasi-random normal path driver for correlated multi-asset GBM simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiAssetPathDriver {
    /// Counter-based `PhiloxRng` normal generator with optional antithetic pairing.
    Philox { antithetic: bool },
    /// QuantLib `PseudoRandom`: `Mt19937UniformRng` + `inv_norm_cdf_f64` with optional antithetic pairing.
    Mt19937 { antithetic: bool },
    /// Unscrambled Sobol sequence bridged across time via `SobolBrownianGenerator`.
    SobolBridge {
        family: SobolFamily,
        direction_seed: u32,
        ordering: BridgeOrdering,
    },
    /// QuantLib Burley-2020 Owen-scrambled Sobol sequence with Brownian bridge.
    BurleyBridge {
        family: SobolFamily,
        direction_seed: u32,
        scramble_seed: u32,
        ordering: BridgeOrdering,
    },
}

impl Default for MultiAssetPathDriver {
    fn default() -> Self {
        Self::Philox { antithetic: true }
    }
}

/// Polynomial basis family for multi-asset Longstaff–Schwartz continuation regression,
/// matching `QuantLib::LsmBasisSystem::PolynomialType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsmPolynomialKind {
    /// Standard monomials $1, x, x^2, \dots, x^p$.
    Monomial,
    /// Weighted Laguerre polynomials $e^{-x/2} L_k(x)$.
    Laguerre,
    /// Probabilists' Hermite polynomials $He_k(x)$.
    Hermite,
    /// First-kind Chebyshev polynomials $T_k(x)$.
    Chebyshev,
}

/// Multi-asset basket aggregation rule matching QuantLib's `BasketPayoff` subclasses.
#[derive(Clone, Debug, PartialEq)]
pub enum BasketPayoffKind {
    /// Weighted sum $\sum_{i=0}^{d-1} w_i S_i$ (`AverageBasketPayoff`).
    Weighted(Vec<f64>),
    /// Equal-weighted arithmetic average $\frac{1}{d} \sum_{i=0}^{d-1} S_i$.
    EqualWeight,
    /// Two-asset spread $S_0 - S_1$ (`SpreadBasketPayoff`).
    Spread,
    /// Worst-of / minimum asset $\min_{0 \le i < d} S_i$ (`MinBasketPayoff`).
    MinOf,
    /// Best-of / maximum asset $\max_{0 \le i < d} S_i$ (`MaxBasketPayoff`).
    MaxOf,
}

#[inline]
fn jacobi_rotate(
    m: &mut [Vec<f64>],
    rot: f64,
    dil: f64,
    j1: usize,
    k1: usize,
    j2: usize,
    k2: usize,
) {
    let x1 = m[j1][k1];
    let x2 = m[j2][k2];
    m[j1][k1] = x1 - dil * (x2 + x1 * rot);
    m[j2][k2] = x2 + dil * (x1 - x2 * rot);
}

/// Symmetric threshold Jacobi spectral square root matching QuantLib
/// `pseudoSqrt(corr, SalvagingAlgorithm::Spectral)`.
pub fn spectral_pseudo_sqrt(corr: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, MultiAssetMcError> {
    validate_correlation_shape(corr)?;
    let n = corr.len();
    let mut diagonal = vec![0.0; n];
    let mut ev = vec![vec![0.0; n]; n];
    for q in 0..n {
        diagonal[q] = corr[q][q];
        ev[q][q] = 1.0;
    }
    let mut ss = corr.to_vec();
    let mut tmp_diag = diagonal.clone();
    let mut tmp_acc = vec![0.0; n];
    let eps_prec = 1e-15;
    let max_iterations = 100usize;
    let mut ite = 1usize;

    loop {
        let mut sum = 0.0;
        for (a, row) in ss.iter().enumerate().take(n.saturating_sub(1)) {
            for &val in row.iter().take(n).skip(a + 1) {
                sum += val.abs();
            }
        }
        if sum == 0.0 {
            break;
        }
        let threshold = if ite < 5 {
            0.2 * sum / ((n * n) as f64)
        } else {
            0.0
        };

        for j in 0..(n - 1) {
            for k in (j + 1)..n {
                let smll = ss[j][k].abs();
                if ite > 5
                    && smll < eps_prec * diagonal[j].abs()
                    && smll < eps_prec * diagonal[k].abs()
                {
                    ss[j][k] = 0.0;
                } else if ss[j][k].abs() > threshold {
                    let heig = diagonal[k] - diagonal[j];
                    let tang = if smll < eps_prec * heig.abs() {
                        ss[j][k] / heig
                    } else {
                        let beta = 0.5 * heig / ss[j][k];
                        let mut t = 1.0 / (beta.abs() + (1.0 + beta * beta).sqrt());
                        if beta < 0.0 {
                            t = -t;
                        }
                        t
                    };
                    let cosin = 1.0 / (1.0 + tang * tang).sqrt();
                    let sine = tang * cosin;
                    let rho = sine / (1.0 + cosin);
                    let upd = tang * ss[j][k];
                    tmp_acc[j] -= upd;
                    tmp_acc[k] += upd;
                    diagonal[j] -= upd;
                    diagonal[k] += upd;
                    ss[j][k] = 0.0;

                    for l in 0..j {
                        jacobi_rotate(&mut ss, rho, sine, l, j, l, k);
                    }
                    for l in (j + 1)..k {
                        jacobi_rotate(&mut ss, rho, sine, j, l, l, k);
                    }
                    for l in (k + 1)..n {
                        jacobi_rotate(&mut ss, rho, sine, j, l, k, l);
                    }
                    for l in 0..n {
                        jacobi_rotate(&mut ev, rho, sine, l, j, l, k);
                    }
                }
            }
        }
        for k in 0..n {
            tmp_diag[k] += tmp_acc[k];
            diagonal[k] = tmp_diag[k];
            tmp_acc[k] = 0.0;
        }
        ite += 1;
        if ite > max_iterations {
            return Err(MultiAssetMcError::InvalidCorrelation(
                "Jacobi eigendecomposition did not converge".into(),
            ));
        }
    }

    let mut eigen_cols: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|col| {
            let v = (0..n).map(|row| ev[row][col]).collect::<Vec<_>>();
            (diagonal[col], v)
        })
        .collect();
    // Match C++ `std::sort(..., std::greater<>())` on `(eigenvalue, eigenvector)`.
    eigen_cols.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1[0].total_cmp(&a.1[0])));

    let min_ev = eigen_cols.last().map(|x| x.0).unwrap_or(0.0);
    if min_ev < -1e-6 {
        return Err(MultiAssetMcError::InvalidCorrelation(format!(
            "correlation matrix is not positive semidefinite (min eigenvalue {min_ev:.3e})"
        )));
    }

    let max_ev = eigen_cols[0].0.abs().max(1e-30);
    let mut result = vec![vec![0.0; n]; n];
    for (col, (ev_val, vec_col)) in eigen_cols.iter().enumerate() {
        let clamped = if (ev_val / max_ev).abs() < 1e-16 || *ev_val <= 0.0 {
            0.0
        } else {
            *ev_val
        };
        let scale = clamped.sqrt();
        let sign = if vec_col[0] < 0.0 { -1.0 } else { 1.0 };
        for row in 0..n {
            result[row][col] = sign * vec_col[row] * scale;
        }
    }

    // Row-normalize to preserve exact unit variance per asset (`normalizePseudoRoot`).
    for i in 0..n {
        let norm_sq: f64 = result[i].iter().map(|x| x * x).sum();
        if norm_sq > 0.0 {
            let adj = (corr[i][i] / norm_sq).sqrt();
            for val in &mut result[i] {
                *val *= adj;
            }
        }
    }
    Ok(result)
}

fn validate_correlation_shape(corr: &[Vec<f64>]) -> Result<(), MultiAssetMcError> {
    validate_correlation_entries(corr, 1e-10, 1.0 + 1e-12)
}

pub(crate) fn validate_correlation_entries(
    corr: &[Vec<f64>],
    tolerance: f64,
    magnitude_limit: f64,
) -> Result<(), MultiAssetMcError> {
    let n = corr.len();
    if n == 0 {
        return Err(MultiAssetMcError::InvalidCorrelation(
            "empty correlation matrix".into(),
        ));
    }
    // Validate every width before reading the transposed entries below.
    for row in corr {
        check_dimension(n, row.len(), "correlation matrix row")?;
    }
    for (i, row) in corr.iter().enumerate() {
        if !row[i].is_finite() || (row[i] - 1.0).abs() > tolerance {
            return Err(MultiAssetMcError::InvalidCorrelation(format!(
                "diagonal entry ({i},{i}) = {} must be 1.0",
                row[i]
            )));
        }
        for (j, &rij) in row.iter().enumerate() {
            if !rij.is_finite() || rij.abs() > magnitude_limit {
                return Err(MultiAssetMcError::InvalidCorrelation(format!(
                    "entry ({i},{j}) = {rij} outside [-1, 1]"
                )));
            }
            if (rij - corr[j][i]).abs() > tolerance {
                return Err(MultiAssetMcError::InvalidCorrelation(format!(
                    "correlation matrix is not symmetric at ({i},{j})"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn correlation_factor_matrix(
    corr: &[Vec<f64>],
    kind: CorrelationRootKind,
) -> Result<Vec<Vec<f64>>, MultiAssetMcError> {
    validate_correlation_shape(corr)?;
    let n = corr.len();
    if kind == CorrelationRootKind::Cholesky {
        let mut mat = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                mat[(i, j)] = corr[i][j];
            }
        }
        if let Some(chol) = mat.cholesky() {
            let l = chol.l();
            let mut out = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..=i {
                    out[i][j] = l[(i, j)];
                }
            }
            return Ok(out);
        }
    }
    spectral_pseudo_sqrt(corr)
}

// Pricing requires a consistent market even when the requested spectral
// factorization by itself would salvage a small negative eigenvalue.
fn pricing_correlation_root(
    corr: &[Vec<f64>],
    kind: CorrelationRootKind,
) -> Result<Vec<Vec<f64>>, MultiAssetMcError> {
    validate_correlation_shape(corr)?;
    if !ql_math::consistent_correlation_loadings(corr.len(), |i, j| corr[i][j]) {
        return Err(MultiAssetMcError::InvalidCorrelation(
            "inconsistent correlation loadings".into(),
        ));
    }
    if corr
        .iter()
        .enumerate()
        .any(|(i, row)| row[i] != 1. || (0..i).any(|j| row[j] != corr[j][i]))
    {
        // Retain the legacy diagonal and symmetry tolerances.
        return correlation_factor_matrix(corr, kind);
    }
    crate::dated_path_root::factor(corr, kind)
        .map_err(|e| MultiAssetMcError::InvalidCorrelation(e.to_string()))
}

fn fill_polynomials(kind: LsmPolynomialKind, x: f64, row: &mut [f64]) {
    row[0] = 1.;
    if row.len() == 1 {
        return;
    }
    row[1] = x;
    match kind {
        LsmPolynomialKind::Monomial => {
            for i in 2..row.len() {
                row[i] = row[i - 1] * x;
            }
        }
        LsmPolynomialKind::Laguerre => {
            let weight = (-0.5 * x.max(0.)).exp();
            let (mut prev, mut cur) = (1., 1. - x);
            row[1] = weight * cur;
            for (i, y) in row.iter_mut().enumerate().skip(2) {
                let k = i as f64;
                (prev, cur) = (cur, ((2. * k - 1. - x) * cur - (k - 1.) * prev) / k);
                *y = weight * cur;
            }
        }
        LsmPolynomialKind::Hermite => {
            for i in 2..row.len() {
                row[i] = x * row[i - 1] - (i - 1) as f64 * row[i - 2];
            }
        }
        LsmPolynomialKind::Chebyshev => {
            for i in 2..row.len() {
                row[i] = 2. * x * row[i - 1] - row[i - 2];
            }
        }
    }
}

/// Enumerate all $d$-dimensional multi-indices $(\alpha_0, \dots, \alpha_{d-1})$ with total degree
/// $\sum_{i=0}^{d-1} \alpha_i \le \text{max\_degree}$ in graded lexicographic order
/// (matching `QuantLib::LsmBasisSystem::multiPathBasisSystem`).
pub fn enumerate_multi_indices(dim: usize, max_degree: usize) -> Vec<Vec<usize>> {
    let mut result = vec![vec![0usize; dim]];
    let mut start = 0;
    for _ in 0..max_degree {
        let end = result.len();
        if start == end {
            break;
        }
        // Each child has one parent, obtained by decrementing its rightmost
        // nonzero exponent. Emit children in lexicographic order.
        for parent in start..end {
            for axis in (0..dim).rev() {
                let mut child = result[parent].clone();
                child[axis] += 1;
                result.push(child);
                if result[parent][axis] != 0 {
                    break;
                }
            }
        }
        start = end;
    }
    result
}

fn validate_basket_payoff(
    kind: &BasketPayoffKind,
    n_assets: usize,
) -> Result<(), MultiAssetMcError> {
    match kind {
        BasketPayoffKind::Weighted(w) => {
            check_dimension(n_assets, w.len(), "Weighted basket weights")?;
            if w.iter().any(|x| !x.is_finite()) {
                return Err(MultiAssetMcError::InvalidInput(
                    "basket weights must be finite".into(),
                ));
            }
        }
        BasketPayoffKind::Spread => {
            check_dimension(2, n_assets, "Spread basket requires 2 assets")?;
        }
        BasketPayoffKind::EqualWeight | BasketPayoffKind::MinOf | BasketPayoffKind::MaxOf => {}
    }
    Ok(())
}

#[inline]
fn basket_aggregate_ad<T: Real>(kind: &BasketPayoffKind, spots: &[T]) -> T {
    match kind {
        BasketPayoffKind::Weighted(w) => {
            let mut acc = OrderedSum::default();
            for (&s, &wi) in spots.iter().zip(w) {
                if !(s.val() * wi).is_finite() {
                    // Opposing legs can cancel even if a single leg overflows.
                    let terms: Vec<_> = spots
                        .iter()
                        .zip(w)
                        .map(|(&s, &weight)| (ql_ad::ScaledJetCoeff::from_f64(weight), [s]))
                        .collect();
                    return ql_ad::sum_products(&terms);
                }
                acc.add(s * wi);
            }
            acc.value()
        }
        BasketPayoffKind::EqualWeight => {
            let mut acc = PayoffSum::new();
            for &s in spots {
                acc.add(s);
            }
            acc.finish(|total| total / (spots.len() as f64))
        }
        BasketPayoffKind::Spread => spots[0] - spots[1],
        BasketPayoffKind::MinOf => {
            let mut m = spots[0];
            for &s in &spots[1..] {
                m = m.min_val(s);
            }
            m
        }
        BasketPayoffKind::MaxOf => {
            let mut m = spots[0];
            for &s in &spots[1..] {
                m = m.max_val(s);
            }
            m
        }
    }
}

#[inline]
fn check_path_value<T: Real>(value: T) -> Result<(), MultiAssetMcError> {
    if !value.all_lanes_finite() {
        return Err(MultiAssetMcError::InvalidInput(
            "non-finite American basket path".into(),
        ));
    }
    Ok(())
}

#[inline]
fn basket_intrinsic_ad<T: Real>(
    kind: &BasketPayoffKind,
    spots: &[T],
    strike: T,
    is_call: bool,
) -> Result<T, MultiAssetMcError> {
    let agg = basket_aggregate_ad(kind, spots);
    let exercise = if is_call { agg - strike } else { strike - agg };
    check_path_value(exercise)?;
    Ok(exercise.max_val(T::zero()))
}

pub(crate) fn check_basis_size(
    d: usize,
    degree: usize,
    extra: usize,
    maximum: usize,
) -> Result<(), MultiAssetMcError> {
    // Count C(d + degree, degree) before enumerating multi-indices.
    let mut count = 1u128;
    let k = degree.min(d);
    for i in 1..=k {
        count = count.saturating_mul((d.max(degree) as u128) + i as u128) / i as u128;
        if count > maximum as u128 {
            break;
        }
    }
    if count.saturating_add(extra as u128) > maximum as u128 {
        return Err(MultiAssetMcError::InvalidInput(format!(
            "LSMC polynomial basis exceeds {maximum} entries for d={d}, degree={degree}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_frozen_basis(
    d: usize,
    degree: usize,
    scale: f64,
    indices: &[Vec<usize>],
) -> Result<(), MultiAssetMcError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(MultiAssetMcError::InvalidInput(
            "frozen policy state_scale must be finite and positive".into(),
        ));
    }
    if degree
        .checked_add(1)
        .and_then(|stride| d.checked_mul(stride))
        .is_none_or(|len| len > isize::MAX as usize / size_of::<f64>())
    {
        return Err(MultiAssetMcError::InvalidInput(
            "frozen policy basis workspace overflow".into(),
        ));
    }
    for tuple in indices {
        check_dimension(d, tuple.len(), "frozen policy multi_index")?;
        if tuple
            .iter()
            .try_fold(degree, |left, &exp| left.checked_sub(exp))
            .is_none()
        {
            return Err(MultiAssetMcError::InvalidInput(
                "frozen policy multi_index degree exceeds basis_degree".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_coefficients(
    row: &[f64],
    basis_len: usize,
) -> Result<(), MultiAssetMcError> {
    check_dimension(basis_len, row.len(), "frozen policy coeff row")?;
    if row.iter().any(|c| !c.is_finite()) {
        return Err(MultiAssetMcError::InvalidInput(
            "frozen policy coefficients must be finite".into(),
        ));
    }
    Ok(())
}

// Use the same state and correlation reduction for training, valuation and risk.
struct BasketDynamics<T: Real> {
    initial: Vec<T>,
    origins: Vec<T>,
    increments: Vec<(T, T)>,
    strike: T,
}

impl<T: Real> BasketDynamics<T> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        spots: &[T],
        vols: &[T],
        divs: &[T],
        rate: T,
        dt: T,
        steps: usize,
        kind: &BasketPayoffKind,
        strike: T,
    ) -> Self {
        let sqrt_dt = dt.sqrt();
        let increments: Vec<_> = vols
            .iter()
            .zip(divs)
            .map(|(&v, &q)| (gbm_drift(rate, q, v, dt), v * sqrt_dt))
            .collect();
        let mut path = Self {
            initial: spots.to_vec(),
            origins: vec![T::zero(); spots.len()],
            increments,
            strike,
        };
        if !path
            .increments
            .iter()
            .all(|&(d, w)| small_gbm_moves(d.val(), w.val(), steps))
            || path
                .increments
                .iter()
                .all(|&(d, w)| d.val() == 0. && w.val() == 0.)
        {
            return path;
        }

        // Min and max commute with a common shift. Linear baskets allow
        // each asset to carry its own change from the starting spot.
        if matches!(kind, BasketPayoffKind::MinOf | BasketPayoffKind::MaxOf) {
            if spots
                .iter()
                .all(|s| (s.val() - strike.val()).abs() <= 1e-8 * s.val())
            {
                path.origins.fill(strike);
                for x in &mut path.initial {
                    *x -= strike;
                }
                path.strike = T::zero();
            }
        } else {
            let at_zero = basket_aggregate_ad(kind, spots);
            let scale = spots.iter().map(|x| x.val()).fold(0., f64::max);
            if (at_zero.val() - strike.val()).abs() <= 1e-8 * scale {
                path.origins.copy_from_slice(spots);
                path.initial.fill(T::zero());
                path.strike -= at_zero;
            }
        }
        path
    }

    fn advance(
        &self,
        state: &mut [T],
        root: &[Vec<f64>],
        z: &[f64],
    ) -> Result<(), MultiAssetMcError> {
        for (i, s) in state.iter_mut().enumerate() {
            let mut dz = 0.;
            for (&loading, &shock) in root[i].iter().zip(z) {
                dz += loading * shock;
            }
            let (drift, width) = self.increments[i];
            *s = gbm_step(*s, drift + width * dz, self.origins[i]);
            check_path_value(*s)?;
            check_path_value(s.val() + self.origins[i].val())?;
        }
        Ok(())
    }
}

/// Calibrated Longstaff–Schwartz exercise boundary policy for a multi-asset American/Bermudan option.
#[derive(Clone, Debug, PartialEq)]
pub struct AmericanBasketPolicy {
    /// Number of underlying assets $d$.
    pub n_assets: usize,
    /// Number of exercise steps $N$.
    pub n_steps: usize,
    /// Polynomial basis degree $p$.
    pub basis_degree: usize,
    /// Polynomial family used in the multi-asset basis.
    pub polynomial_kind: LsmPolynomialKind,
    /// Whether the intrinsic payoff $g(S_t)$ is appended as an additional basis function.
    pub include_payoff_basis: bool,
    /// Reciprocal absolute strike, or reciprocal maximum spot at zero strike.
    /// The scale is capped at the largest finite positive value.
    pub state_scale: f64,
    /// Multi-index tuples of total degree $\le p$.
    pub multi_indices: Vec<Vec<usize>>,
    /// Per-step continuation regression weights (`coeffs[j]` for $1 \le j < N$; `coeffs[0]` unused).
    pub coeffs: Vec<Vec<f64>>,
    /// Biased in-sample calibration value (diagnostic; out-of-sample valuation eliminates foresight bias).
    pub in_sample_price: f64,
    /// Stage-1 in-sample continuation estimate at $t = 0$ prior to comparing with immediate exercise.
    pub in_sample_continuation: f64,
}

impl AmericanBasketPolicy {
    /// Total number of regression basis functions per exercise step.
    pub fn basis_len(&self) -> usize {
        self.multi_indices.len() + usize::from(self.include_payoff_basis)
    }

    fn validate(&self, d: usize, steps: usize) -> Result<(), MultiAssetMcError> {
        check_dimension(d, self.n_assets, "policy n_assets")?;
        check_dimension(steps, self.n_steps, "policy n_steps")?;
        check_dimension(steps, self.coeffs.len(), "policy coeffs")?;
        if !self.in_sample_price.is_finite() || !self.in_sample_continuation.is_finite() {
            return Err(MultiAssetMcError::InvalidInput(
                "non-finite policy valuation".into(),
            ));
        }
        validate_frozen_basis(d, self.basis_degree, self.state_scale, &self.multi_indices)?;
        // Step zero is unused. Empty later rows mean no continuation regression was fitted.
        for row in self.coeffs.iter().skip(1).filter(|row| !row.is_empty()) {
            validate_coefficients(row, self.basis_len())?;
        }
        Ok(())
    }

    fn workspace(&self) -> Vec<f64> {
        vec![0.; self.basis_len() + self.n_assets * (self.basis_degree + 1)]
    }

    fn eval_basis<'a, T: Real>(
        &self,
        spots: &[T],
        origins: &[T],
        intrinsic: f64,
        scratch: &'a mut [f64],
    ) -> Result<&'a [f64], MultiAssetMcError> {
        let (terms, uni) = scratch.split_at_mut(self.basis_len());
        let stride = self.basis_degree + 1;
        for ((spot, origin), row) in spots.iter().zip(origins).zip(uni.chunks_exact_mut(stride)) {
            fill_polynomials(
                self.polynomial_kind,
                (spot.val() + origin.val()) * self.state_scale,
                row,
            );
        }
        for (term, tuple) in terms.iter_mut().zip(&self.multi_indices) {
            *term = tuple
                .iter()
                .enumerate()
                .map(|(i, &deg)| uni[i * stride + deg])
                .product();
        }
        if self.include_payoff_basis {
            terms[self.multi_indices.len()] = intrinsic * self.state_scale;
        }
        if terms.iter().any(|v| !v.is_finite()) {
            return Err(MultiAssetMcError::InvalidInput(
                "non-finite basket basis".into(),
            ));
        }
        Ok(terms)
    }

    fn exercise<T: Real>(
        &self,
        step: usize,
        spots: &[T],
        origins: &[T],
        intrinsic: f64,
        scratch: &mut [f64],
    ) -> Result<bool, MultiAssetMcError> {
        let beta = &self.coeffs[step];
        if beta.is_empty() || intrinsic <= 0. {
            return Ok(false);
        }
        let terms = self.eval_basis(spots, origins, intrinsic, scratch)?;
        let continuation: f64 = beta.iter().zip(terms).map(|(w, phi)| w * phi).sum();
        check_path_value(continuation)?;
        Ok(intrinsic > continuation)
    }
}

/// Specification for correlated multi-asset Longstaff–Schwartz pricing (`MCAmericanBasketEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct McAmericanBasketSpec {
    /// Initial asset spots $S_{i,0} > 0$ ($i = 0, \dots, d - 1$).
    pub spots: Vec<f64>,
    /// Continuous Black–Scholes volatilities $\sigma_i \ge 0$.
    pub vols: Vec<f64>,
    /// Continuous dividend yields $q_i$.
    pub divs: Vec<f64>,
    /// Risk-free continuously compounded rate $r$.
    pub rate: f64,
    /// Asset correlation matrix $\Sigma \in [-1, 1]^{d \times d}$.
    pub correlation: Vec<Vec<f64>>,
    /// Strike $K$.
    pub strike: f64,
    /// Maturity $T > 0$ (years).
    pub expiry: f64,
    /// `true` for call $(A(S_t) - K)^+$, `false` for put $(K - A(S_t))^+$.
    pub is_call: bool,
    /// Basket payoff aggregation rule (`Weighted`, `EqualWeight`, `Spread`, `MinOf`, `MaxOf`).
    pub payoff_kind: BasketPayoffKind,
    /// Number of discrete exercise steps $N \ge 1$ on `[0, expiry]`.
    pub n_steps: usize,
    /// Number of Stage-1 calibration paths.
    pub n_calibration_paths: usize,
    /// Number of Stage-2 independent out-of-sample valuation paths.
    pub n_valuation_paths: usize,
    /// Total polynomial degree $p$ for the multi-dimensional regression basis.
    pub basis_degree: usize,
    /// Polynomial family (`Monomial` matches QuantLib default).
    pub polynomial_kind: LsmPolynomialKind,
    /// Append intrinsic payoff $g(S_t)$ to the polynomial basis (`true` matches QuantLib `AmericanBasketPathPricer`).
    pub include_payoff_basis: bool,
    /// Correlation matrix square-root convention (`Cholesky` or QuantLib `Spectral`).
    pub correlation_root: CorrelationRootKind,
    /// Random / QMC path generator policy.
    pub driver: MultiAssetPathDriver,
    /// Base seed for Stage-1 calibration (Stage-2 uses an independent stream offset / next QMC ordinal).
    pub seed: u64,
    /// Whether `price_mc_american_basket` should also compute pathwise frozen-policy `Dual` AD Deltas/Vegas/Rho.
    pub compute_greeks: bool,
}

impl McAmericanBasketSpec {
    // At a given date a deterministic asset adds no state. Perfectly
    // duplicated GBMs add no polynomial directions either. Products of
    // weighted Laguerre functions can introduce extra exponential factors.
    fn regression_dimensions(&self) -> usize {
        let mut dims = 0;
        for i in 0..self.vols.len() {
            if self.vols[i] == 0. {
                continue;
            }
            if self.polynomial_kind != LsmPolynomialKind::Laguerre
                && (0..i).any(|j| {
                    self.correlation[i][j] == 1.
                        && self.spots[i] == self.spots[j]
                        && self.vols[i] == self.vols[j]
                        && self.divs[i] == self.divs[j]
                })
            {
                continue;
            }
            dims += 1;
        }
        dims
    }

    fn validate(&self) -> Result<(), MultiAssetMcError> {
        let d = self.spots.len();
        if d == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "at least one asset is required".into(),
            ));
        }
        check_dimension(d, self.vols.len(), "vols")?;
        check_dimension(d, self.divs.len(), "divs")?;
        if self.spots.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(MultiAssetMcError::InvalidInput(
                "spots must be finite and strictly positive".into(),
            ));
        }
        if self.vols.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(MultiAssetMcError::InvalidInput(
                "vols must be finite and non-negative".into(),
            ));
        }
        if self.divs.iter().any(|&q| !q.is_finite())
            || !self.rate.is_finite()
            || !self.strike.is_finite()
            || !self.expiry.is_finite()
            || self.expiry <= 0.0
        {
            return Err(MultiAssetMcError::InvalidInput(
                "rate, divs, strike, and positive expiry must be finite".into(),
            ));
        }
        if self.n_steps == 0 || self.n_calibration_paths < 2 || self.n_valuation_paths == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "n_steps >= 1, n_calibration_paths >= 2, and n_valuation_paths >= 1 required"
                    .into(),
            ));
        }
        validate_basket_payoff(&self.payoff_kind, d)?;
        check_dimension(d, self.correlation.len(), "correlation matrix")?;
        validate_correlation_shape(&self.correlation)
    }
}

/// Generic `Real` AD specification for pathwise frozen-policy valuation (`Dual<N>` / `TapeVar` / `f64`).
#[derive(Clone, Debug)]
pub struct McAmericanBasketAdSpec<T: Real> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub divs: Vec<T>,
    pub rate: T,
    pub strike: T,
    pub expiry: T,
    pub correlation: Vec<Vec<f64>>,
    pub correlation_root: CorrelationRootKind,
    pub is_call: bool,
    pub payoff_kind: BasketPayoffKind,
    pub n_steps: usize,
    pub n_valuation_paths: usize,
    pub driver: MultiAssetPathDriver,
    /// Seed or QMC ordinal offset matching Stage-2 out-of-sample valuation.
    pub valuation_seed: u64,
    /// QMC starting path ordinal (for `SobolBridge` / `BurleyBridge`, set to `n_calibration_paths`).
    pub qmc_skip_paths: u32,
}

/// Result of `price_mc_american_basket` (`MCAmericanBasketEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct McAmericanBasketResult {
    /// Out-of-sample Longstaff–Schwartz lower-bound option value.
    pub price: f64,
    /// Standard error accounting for antithetic pairs. On a single Sobol net
    /// this measures path dispersion only. Independent scrambles are required
    /// to estimate the integration error.
    pub std_error: f64,
    /// Stage-1 in-sample regression value (diagnostic).
    pub in_sample_price: f64,
    /// Fraction of valuation paths exercised with positive payoff.
    pub early_exercise_probability: f64,
    /// Pathwise frozen-policy `Dual` AD Deltas $\partial V / \partial S_{i,0}$ (populated when `compute_greeks` is `true`).
    pub deltas: Vec<f64>,
    /// Pathwise frozen-policy `Dual` AD Vegas $\partial V / \partial \sigma_i$ (populated when `compute_greeks` is `true`).
    pub vegas: Vec<f64>,
    /// Pathwise frozen-policy `Dual` AD Rho $\partial V / \partial r$ (populated when `compute_greeks` is `true`).
    pub rho: f64,
    /// Calibrated continuation policy.
    pub policy: AmericanBasketPolicy,
}

pub(crate) fn checked_path_len(
    n_paths: usize,
    steps: usize,
    factors: usize,
) -> Result<usize, MultiAssetMcError> {
    n_paths
        .checked_mul(steps)
        .and_then(|n| n.checked_mul(factors))
        .filter(|&n| n > 0 && n <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| MultiAssetMcError::InvalidInput("path dimension overflow".into()))
}

impl MultiAssetPathDriver {
    pub(crate) fn checked_qmc_skip(
        self,
        skip: usize,
        count: usize,
    ) -> Result<u32, MultiAssetMcError> {
        if matches!(self, Self::Philox { .. } | Self::Mt19937 { .. }) {
            return Ok(0);
        }
        // u32::MAX is the exhausted cursor, not a drawable ordinal.
        if skip
            .checked_add(count)
            .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err(MultiAssetMcError::SequenceError(
                "QMC path range exhausted".into(),
            ));
        }
        Ok(skip as u32)
    }

    fn path_dimension(self, factors: usize, steps: usize) -> Result<usize, MultiAssetMcError> {
        let total = checked_path_len(1, steps, factors)?;
        match self {
            Self::Philox { .. } if factors.div_ceil(4) * steps - 1 > u32::MAX as usize => Err(
                MultiAssetMcError::InvalidInput("Philox step counter overflow".into()),
            ),
            Self::SobolBridge { .. } | Self::BurleyBridge { .. }
                if total > crate::MAX_SOBOL_DIMENSION =>
            {
                Err(MultiAssetMcError::SequenceError(
                    crate::QmcError::InvalidDimension.to_string(),
                ))
            }
            _ => Ok(total),
        }
    }
}

enum NormalGenerator {
    Philox { rng: PhiloxRng, factors: usize },
    Mt19937(Box<Mt19937UniformRng>),
    QmcBridge(Box<SobolBrownianGenerator>),
}

/// Independent standard-normal increments in time-major order, before sqrt(dt) scaling.
pub(crate) struct NormalPathSource {
    generator: NormalGenerator,
    path_idx: usize,
    dimension: usize,
    cached_base: Option<Vec<f64>>,
}

impl NormalPathSource {
    fn on_uniform_grid(
        driver: MultiAssetPathDriver,
        factors: usize,
        steps: usize,
        expiry: f64,
        seed: u64,
        qmc_skip_paths: u32,
    ) -> Result<Self, MultiAssetMcError> {
        driver.path_dimension(factors, steps)?;
        let times = (1..=steps)
            .map(|k| {
                let numerator = expiry * k as f64;
                if numerator.is_finite() {
                    numerator / steps as f64
                } else {
                    expiry * (k as f64 / steps as f64)
                }
            })
            .collect();
        Self::try_new(driver, factors, times, seed, qmc_skip_paths)
    }

    pub(crate) fn try_new(
        driver: MultiAssetPathDriver,
        factors: usize,
        times: Vec<f64>,
        seed: u64,
        qmc_skip_paths: u32,
    ) -> Result<Self, MultiAssetMcError> {
        let total = driver.path_dimension(factors, times.len())?;
        if times.iter().any(|t| !t.is_finite() || *t <= 0.)
            || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(MultiAssetMcError::InvalidInput("invalid path times".into()));
        }

        let bridge = |ordering, sequence| {
            let mut generator = SobolBrownianGenerator::try_new(
                factors,
                times,
                ordering,
                BridgeUnits::Normalized,
                sequence,
            )
            .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
            if qmc_skip_paths > 0 {
                generator
                    .seek(qmc_skip_paths)
                    .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
            }
            Ok::<_, MultiAssetMcError>((NormalGenerator::QmcBridge(Box::new(generator)), false))
        };
        let (generator, antithetic) = match driver {
            MultiAssetPathDriver::Philox { antithetic } => (
                NormalGenerator::Philox {
                    rng: PhiloxRng::new(seed),
                    factors,
                },
                antithetic,
            ),
            MultiAssetPathDriver::Mt19937 { antithetic } => (
                NormalGenerator::Mt19937(Box::new(Mt19937UniformRng::new(seed))),
                antithetic,
            ),
            MultiAssetPathDriver::SobolBridge {
                family,
                direction_seed,
                ordering,
            } => bridge(
                ordering,
                BrownianSequence::Sobol {
                    family,
                    direction_seed,
                },
            )?,
            MultiAssetPathDriver::BurleyBridge {
                family,
                direction_seed,
                scramble_seed,
                ordering,
            } => bridge(
                ordering,
                BrownianSequence::Burley {
                    family,
                    direction_seed,
                    scramble_seed: scramble_seed.max(1),
                },
            )?,
        };
        Ok(Self {
            generator,
            path_idx: 0,
            dimension: total,
            cached_base: antithetic.then(|| vec![0.0; total]),
        })
    }

    pub(crate) fn is_antithetic(&self) -> bool {
        self.cached_base.is_some()
    }

    pub(crate) fn reseed_burley(&mut self, seed: u32, skip: u32) -> Result<(), MultiAssetMcError> {
        let NormalGenerator::QmcBridge(generator) = &mut self.generator else {
            return Err(MultiAssetMcError::InvalidInput(
                "expected Burley bridge".into(),
            ));
        };
        generator
            .reseed_burley(seed.max(1), skip)
            .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
        self.path_idx = 0;
        Ok(())
    }

    pub(crate) fn next_standard_normals(
        &mut self,
        out: &mut [f64],
    ) -> Result<(), MultiAssetMcError> {
        check_dimension(self.dimension, out.len(), "normal path buffer")?;
        if let Some(base) = &self.cached_base
            && self.path_idx % 2 == 1
        {
            for (dst, &src) in out.iter_mut().zip(base) {
                *dst = -src;
            }
        } else {
            match &mut self.generator {
                NormalGenerator::Philox { rng, factors } => {
                    let stream_id = if self.cached_base.is_some() {
                        self.path_idx / 2
                    } else {
                        self.path_idx
                    };
                    let chunks_per_step = factors.div_ceil(4);
                    for (step, row) in out.chunks_exact_mut(*factors).enumerate() {
                        for (block, chunk) in row.chunks_mut(4).enumerate() {
                            let counter = (step * chunks_per_step + block) as u32;
                            let draws = rng.normal4(stream_id as u64, counter);
                            chunk.copy_from_slice(&draws[..chunk.len()]);
                        }
                    }
                }
                NormalGenerator::Mt19937(rng) => rng.fill_normal(out),
                NormalGenerator::QmcBridge(generator) => {
                    let path = generator
                        .next_path()
                        .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
                    out.copy_from_slice(path);
                }
            }
            if let Some(base) = &mut self.cached_base {
                base.copy_from_slice(out);
            }
        }
        self.path_idx += 1;
        Ok(())
    }
}

pub(crate) fn valuation_seed_for(seed: u64) -> u64 {
    seed.wrapping_add(1_000_003)
}

/// Calibrate the multi-asset Longstaff–Schwartz exercise boundary policy (`Stage 1`).
pub fn calibrate_mc_american_basket_policy(
    spec: &McAmericanBasketSpec,
) -> Result<AmericanBasketPolicy, MultiAssetMcError> {
    spec.validate()?;
    let d = spec.spots.len();
    let n_steps = spec.n_steps;
    let n_cal = spec.n_calibration_paths;
    let dt = spec.expiry / (n_steps as f64);
    let df_step = (-spec.rate * dt).exp();

    spec.driver
        .checked_qmc_skip(n_cal, spec.n_valuation_paths)?;
    let states_len = checked_path_len(n_cal, n_steps, d)?;
    check_basis_size(
        d,
        spec.basis_degree,
        usize::from(spec.include_payoff_basis),
        isize::MAX as usize / size_of::<Vec<usize>>(),
    )?;
    let corr_root = pricing_correlation_root(&spec.correlation, spec.correlation_root)?;
    let mut source =
        NormalPathSource::on_uniform_grid(spec.driver, d, n_steps, spec.expiry, spec.seed, 0)?;

    let dynamics = BasketDynamics::new(
        &spec.spots,
        &spec.vols,
        &spec.divs,
        spec.rate,
        dt,
        n_steps,
        &spec.payoff_kind,
        spec.strike,
    );

    // Store calibration states at steps 1..=n_steps: `states[(p * n_steps + (j - 1)) * d .. + d]`
    let mut states = vec![0.0; states_len];
    let mut z_buf = vec![0.0; n_steps * d];
    let mut cur_s = vec![0.0; d];

    for p in 0..n_cal {
        source.next_standard_normals(&mut z_buf)?;
        cur_s.copy_from_slice(&dynamics.initial);
        for j in 0..n_steps {
            let z_step = &z_buf[j * d..(j + 1) * d];
            let dst = &mut states[(p * n_steps + j) * d..(p * n_steps + j + 1) * d];
            dynamics.advance(&mut cur_s, &corr_root, z_step)?;
            dst.copy_from_slice(&cur_s);
        }
    }

    let reference = if spec.strike == 0. {
        spec.spots.iter().copied().fold(0., f64::max)
    } else {
        spec.strike.abs()
    };
    let state_scale = reference.recip().min(f64::MAX);
    let multi_indices = enumerate_multi_indices(d, spec.basis_degree);
    let mut policy = AmericanBasketPolicy {
        n_assets: d,
        n_steps,
        basis_degree: spec.basis_degree,
        polynomial_kind: spec.polynomial_kind,
        include_payoff_basis: spec.include_payoff_basis,
        state_scale,
        multi_indices,
        coeffs: vec![Vec::new(); n_steps],
        in_sample_price: 0.0,
        in_sample_continuation: 0.0,
    };

    let n_basis = policy.basis_len();
    let dimensions = spec.regression_dimensions();
    let min_rows = if dimensions == d {
        n_basis
    } else {
        // Count the reduced basis while retaining the complete policy layout.
        policy
            .multi_indices
            .iter()
            .filter(|m| m[dimensions..].iter().all(|&e| e == 0))
            .count()
            + usize::from(policy.include_payoff_basis)
    };
    let mut basis_scratch = policy.workspace();
    let mut cashflows: Vec<f64> = (0..n_cal)
        .map(|p| {
            let s_term = &states[(p * n_steps + (n_steps - 1)) * d..(p * n_steps + n_steps) * d];
            basket_intrinsic_ad(&spec.payoff_kind, s_term, dynamics.strike, spec.is_call)
        })
        .collect::<Result<_, _>>()?;

    let mut itm_paths: Vec<(usize, f64)> = Vec::with_capacity(n_cal);
    for j in (1..n_steps).rev() {
        for cf in &mut cashflows {
            *cf *= df_step;
        }
        itm_paths.clear();
        for p in 0..n_cal {
            let s_j = &states[(p * n_steps + (j - 1)) * d..(p * n_steps + j) * d];
            let ex = basket_intrinsic_ad(&spec.payoff_kind, s_j, dynamics.strike, spec.is_call)?;
            if ex > 0.0 {
                itm_paths.push((p, ex));
            }
        }

        if dimensions == 0 && !itm_paths.is_empty() {
            let mut beta = vec![0.; n_basis];
            beta[0] = cashflows[0];
            policy.coeffs[j] = beta;
            if itm_paths[0].1 > cashflows[0] {
                cashflows.fill(itm_paths[0].1);
            }
        } else if itm_paths.len() >= min_rows {
            let m = itm_paths.len();
            let mut design = DMatrix::<f64>::zeros(m, n_basis);
            let mut rhs = DVector::<f64>::zeros(m);
            for (row_idx, &(p, ex)) in itm_paths.iter().enumerate() {
                let s_j = &states[(p * n_steps + (j - 1)) * d..(p * n_steps + j) * d];
                let terms = policy.eval_basis(s_j, &dynamics.origins, ex, &mut basis_scratch)?;
                for (col_idx, &phi) in terms.iter().enumerate() {
                    design[(row_idx, col_idx)] = phi;
                }
                rhs[row_idx] = cashflows[p];
            }
            let (beta, fitted) = crate::amc::fit_continuation(design, rhs)
                .map_err(|e| MultiAssetMcError::InvalidInput(e.into()))?;
            policy.coeffs[j] = beta;
            for (&(p, ex), &cont) in itm_paths.iter().zip(&fitted) {
                if ex > cont {
                    cashflows[p] = ex;
                }
            }
        }
    }

    let mut in_sample = cashflows.iter().sum::<f64>() * df_step / (n_cal as f64);
    if !in_sample.is_finite() {
        // A finite mean need not have a representable undiscounted total.
        let mut moments = MonteCarloMoments::default();
        for &cashflow in &cashflows {
            moments.push(cashflow)?;
        }
        in_sample = moments.sample_mean()? * df_step;
    }
    let immediate = basket_intrinsic_ad(&spec.payoff_kind, &spec.spots, spec.strike, spec.is_call)?;
    policy.in_sample_continuation = in_sample;
    policy.in_sample_price = in_sample.max(immediate);
    policy.validate(d, n_steps)?;
    Ok(policy)
}

/// Evaluate a frozen [`AmericanBasketPolicy`] on independent out-of-sample paths (`Stage 2`),
/// guaranteeing a foresight-bias-free lower bound on the true Snell envelope.
pub fn price_mc_american_basket_with_policy(
    spec: &McAmericanBasketSpec,
    policy: &AmericanBasketPolicy,
) -> Result<McAmericanBasketResult, MultiAssetMcError> {
    spec.validate()?;
    let d = spec.spots.len();
    let n_steps = spec.n_steps;
    policy.validate(d, n_steps)?;
    let qmc_skip = spec
        .driver
        .checked_qmc_skip(spec.n_calibration_paths, spec.n_valuation_paths)?;

    let dt = spec.expiry / (n_steps as f64);
    let corr_root = pricing_correlation_root(&spec.correlation, spec.correlation_root)?;

    let immediate = basket_intrinsic_ad(&spec.payoff_kind, &spec.spots, spec.strike, spec.is_call)?;
    if immediate > 0.0 && immediate >= policy.in_sample_continuation {
        let (deltas, vegas, rho) = if spec.compute_greeks {
            compute_dual_greeks_chunked(spec, policy, qmc_skip)?
        } else {
            (Vec::new(), Vec::new(), 0.0)
        };
        return Ok(McAmericanBasketResult {
            price: immediate,
            std_error: 0.0,
            in_sample_price: policy.in_sample_price,
            early_exercise_probability: 1.0,
            deltas,
            vegas,
            rho,
            policy: policy.clone(),
        });
    }

    let mut source = NormalPathSource::on_uniform_grid(
        spec.driver,
        d,
        n_steps,
        spec.expiry,
        valuation_seed_for(spec.seed),
        qmc_skip,
    )?;
    let antithetic = source.is_antithetic();

    let dynamics = BasketDynamics::new(
        &spec.spots,
        &spec.vols,
        &spec.divs,
        spec.rate,
        dt,
        n_steps,
        &spec.payoff_kind,
        spec.strike,
    );
    let dfs: Vec<f64> = (0..=n_steps)
        .map(|j| grid_discount(spec.rate, dt, j))
        .collect();

    let n_val = spec.n_valuation_paths;
    let mut z_buf = vec![0.0; n_steps * d];
    let mut cur_s = vec![0.0; d];
    let mut basis_scratch = policy.workspace();

    let mut acc = AntitheticStats::new(antithetic);
    let mut exercised_count = 0usize;

    for _ in 0..n_val {
        source.next_standard_normals(&mut z_buf)?;
        cur_s.copy_from_slice(&dynamics.initial);
        let mut path_pv = 0.0;
        let mut exercised = false;

        for j in 1..=n_steps {
            let z_step = &z_buf[(j - 1) * d..j * d];
            dynamics.advance(&mut cur_s, &corr_root, z_step)?;
            let ex = basket_intrinsic_ad(&spec.payoff_kind, &cur_s, dynamics.strike, spec.is_call)?;
            if j == n_steps
                || policy.exercise(j, &cur_s, &dynamics.origins, ex, &mut basis_scratch)?
            {
                path_pv = ex * dfs[j];
                exercised = ex > 0.;
                break;
            }
        }

        acc.push(path_pv)?;
        if exercised {
            exercised_count += 1;
        }
    }
    let (mean, std_error) = acc.finish()?;

    let (deltas, vegas, rho) = if spec.compute_greeks {
        compute_dual_greeks_chunked(spec, policy, qmc_skip)?
    } else {
        (Vec::new(), Vec::new(), 0.0)
    };

    Ok(McAmericanBasketResult {
        price: mean,
        std_error,
        in_sample_price: policy.in_sample_price,
        early_exercise_probability: (exercised_count as f64) / (n_val as f64),
        deltas,
        vegas,
        rho,
        policy: policy.clone(),
    })
}

/// Pathwise AD valuation of a multi-asset American/Bermudan option with a frozen [`AmericanBasketPolicy`].
///
/// By the Danskin / Envelope theorem, early-exercise stopping decisions are evaluated on primal
/// coordinates against `policy`, while discounted exercise cashflows propagate exact AD tangents
/// in `T` (`Dual<N>`, `Dual2<N>`, `TapeVar`, or `f64`).
pub fn price_mc_american_basket_ad<T: Real>(
    spec: &McAmericanBasketAdSpec<T>,
    policy: &AmericanBasketPolicy,
) -> Result<T, MultiAssetMcError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let d = spec.spots.len();
        if d == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "AD spots must be non-empty".into(),
            ));
        }
        check_dimension(d, spec.vols.len(), "AD vols")?;
        check_dimension(d, spec.divs.len(), "AD divs")?;
        check_dimension(d, spec.correlation.len(), "AD correlation")?;
        if spec.n_steps == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "AD n_steps must be positive".into(),
            ));
        }
        policy.validate(d, spec.n_steps)?;
        spec.driver
            .checked_qmc_skip(spec.qmc_skip_paths as usize, spec.n_valuation_paths)?;
        if !spec.rate.all_lanes_finite()
            || !spec.strike.all_lanes_finite()
            || !spec.expiry.all_lanes_finite()
            || spec
                .spots
                .iter()
                .any(|s| !s.all_lanes_finite() || s.val() <= 0.0)
            || spec
                .vols
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
            || spec.divs.iter().any(|q| !q.all_lanes_finite())
        {
            return Err(MultiAssetMcError::InvalidInput(
                "AD spots must be positive, vols non-negative, and all AD lanes finite".into(),
            ));
        }
        validate_basket_payoff(&spec.payoff_kind, d)?;
        let corr_root = pricing_correlation_root(&spec.correlation, spec.correlation_root)?;
        let n_steps = spec.n_steps;
        let expiry_val = spec.expiry.val();
        if expiry_val <= 0.0 || spec.n_valuation_paths == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "AD expiry and n_valuation_paths must be positive".into(),
            ));
        }

        let immediate =
            basket_intrinsic_ad(&spec.payoff_kind, &spec.spots, spec.strike, spec.is_call)?;
        if immediate.val() > 0.0 && immediate.val() >= policy.in_sample_continuation {
            return Ok(immediate);
        }

        let mut source = NormalPathSource::on_uniform_grid(
            spec.driver,
            d,
            n_steps,
            expiry_val,
            spec.valuation_seed,
            spec.qmc_skip_paths,
        )?;

        let dt = spec.expiry / (n_steps as f64);
        let dynamics = BasketDynamics::new(
            &spec.spots,
            &spec.vols,
            &spec.divs,
            spec.rate,
            dt,
            n_steps,
            &spec.payoff_kind,
            spec.strike,
        );
        let dfs: Vec<T> = (0..=n_steps)
            .map(|j| grid_discount(spec.rate, dt, j))
            .collect();

        let mut z_buf = vec![0.0; n_steps * d];
        let mut cur_s = vec![T::zero(); d];
        let mut basis_scratch = policy.workspace();
        let mut total = T::zero();
        let count = spec.n_valuation_paths as f64;
        let mut averaging = false;

        for path in 0..spec.n_valuation_paths {
            source.next_standard_normals(&mut z_buf)?;
            cur_s.copy_from_slice(&dynamics.initial);
            let mut path_pv = T::zero();

            for j in 1..=n_steps {
                let z_step = &z_buf[(j - 1) * d..j * d];
                dynamics.advance(&mut cur_s, &corr_root, z_step)?;
                let ex_ad =
                    basket_intrinsic_ad(&spec.payoff_kind, &cur_s, dynamics.strike, spec.is_call)?;
                if j == n_steps
                    || policy.exercise(
                        j,
                        &cur_s,
                        &dynamics.origins,
                        ex_ad.val(),
                        &mut basis_scratch,
                    )?
                {
                    path_pv = ex_ad * dfs[j];
                    break;
                }
            }

            check_path_value(path_pv)?;
            // Keep the ordered sum until any lane would overflow. Check the
            // primal first to avoid recording an infinite sum on the tape.
            if !averaging {
                if (total.val() + path_pv.val()).is_finite() {
                    let next = total + path_pv;
                    if next.all_lanes_finite() {
                        total = next;
                        continue;
                    }
                }
                total = total / path as f64;
                averaging = true;
            }
            // Once the sum no longer fits, update the mean. Halving before
            // subtraction also protects large derivatives of opposite signs.
            total += (path_pv * 0.5 - total * 0.5) * (2.0 / (path + 1) as f64);
        }

        let out = if averaging { total } else { total / count };
        check_path_value(out)?;
        Ok(out)
    })
}

fn compute_dual_greeks_chunked(
    spec: &McAmericanBasketSpec,
    policy: &AmericanBasketPolicy,
    qmc_skip: u32,
) -> Result<(Vec<f64>, Vec<f64>, f64), MultiAssetMcError> {
    const LANES: usize = 8;
    let d = spec.spots.len();
    let total_params = 2 * d + 1; // spots[0..d], vols[0..d], rate
    let mut grads = vec![0.0; total_params];
    let val_seed = valuation_seed_for(spec.seed);

    for chunk_start in (0..total_params).step_by(LANES) {
        let chunk_end = (chunk_start + LANES).min(total_params);
        let spots_ad: Vec<Dual<LANES>> = (0..d)
            .map(|i| {
                if (chunk_start..chunk_end).contains(&i) {
                    Dual::variable(spec.spots[i], i - chunk_start)
                } else {
                    Dual::from_value(spec.spots[i])
                }
            })
            .collect();
        let vols_ad: Vec<Dual<LANES>> = (0..d)
            .map(|i| {
                let p_idx = d + i;
                if (chunk_start..chunk_end).contains(&p_idx) {
                    Dual::variable(spec.vols[i], p_idx - chunk_start)
                } else {
                    Dual::from_value(spec.vols[i])
                }
            })
            .collect();
        let divs_ad: Vec<Dual<LANES>> = spec.divs.iter().map(|&q| Dual::from_value(q)).collect();
        let rate_idx = 2 * d;
        let rate_ad = if (chunk_start..chunk_end).contains(&rate_idx) {
            Dual::variable(spec.rate, rate_idx - chunk_start)
        } else {
            Dual::from_value(spec.rate)
        };

        let ad_spec = McAmericanBasketAdSpec {
            spots: spots_ad,
            vols: vols_ad,
            divs: divs_ad,
            rate: rate_ad,
            strike: Dual::from_value(spec.strike),
            expiry: Dual::from_value(spec.expiry),
            correlation: spec.correlation.clone(),
            correlation_root: spec.correlation_root,
            is_call: spec.is_call,
            payoff_kind: spec.payoff_kind.clone(),
            n_steps: spec.n_steps,
            n_valuation_paths: spec.n_valuation_paths,
            driver: spec.driver,
            valuation_seed: val_seed,
            qmc_skip_paths: qmc_skip,
        };
        let res = price_mc_american_basket_ad(&ad_spec, policy)?;
        grads[chunk_start..chunk_end].copy_from_slice(&res.d[..(chunk_end - chunk_start)]);
    }

    let deltas = grads[0..d].to_vec();
    let vegas = grads[d..2 * d].to_vec();
    let rho = grads[2 * d];
    Ok((deltas, vegas, rho))
}

/// Two-stage correlated Longstaff–Schwartz pricer (`MCAmericanBasketEngine`):
/// calibrates continuation regressions on `n_calibration_paths` and evaluates an unbiased
/// out-of-sample lower bound (plus optional frozen-policy `Dual` AD Deltas/Vegas/Rho) on `n_valuation_paths`.
pub fn price_mc_american_basket(
    spec: &McAmericanBasketSpec,
) -> Result<McAmericanBasketResult, MultiAssetMcError> {
    let policy = calibrate_mc_american_basket_policy(spec)?;
    price_mc_american_basket_with_policy(spec, &policy)
}

/// Payoff clamping convention for [`PagodaOptionSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PagodaPayoffStyle {
    /// QuantLib `PagodaMultiPathPricer` (`mcpagodaengine.cpp`):
    /// $\text{fraction} \cdot \max(\text{floor},\; \min(\text{roof},\; \sum_{t, i} w_i r_{i, t}))$,
    /// where default weights are $w_i = S_{i, 0} / d$ and `floor = 0.0`.
    QuantLib {
        roof: f64,
        fraction: f64,
        floor: f64,
    },
    /// Normalized capped/floored performance option:
    /// $\text{roof} \cdot \max(\min(\sum_{t, i} w_i r_{i, t},\; 1.0),\; \text{floor})$,
    /// where default weights are $w_i = 1 / d$.
    NormalizedRoofFloor { roof: f64, floor: f64 },
}

/// Specification for multi-asset roofed/floored Asian performance option (`MCPagodaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct PagodaOptionSpec {
    /// Initial asset spots $S_{i, 0} > 0$.
    pub spots: Vec<f64>,
    /// Asset volatilities $\sigma_i \ge 0$.
    pub vols: Vec<f64>,
    /// Asset continuous dividend yields $q_i$.
    pub divs: Vec<f64>,
    /// Risk-free continuously compounded rate $r$.
    pub rate: f64,
    /// Asset correlation matrix $\Sigma \in [-1, 1]^{d \times d}$.
    pub correlation: Vec<Vec<f64>>,
    /// Strictly increasing positive fixing times $0 < t_1 < \dots < t_M$ (discounting uses $t_M$).
    pub fixing_times: Vec<f64>,
    /// Optional explicit portfolio weights $w_i$. When `None`, defaults to $S_{i,0}/d$ for
    /// [`PagodaPayoffStyle::QuantLib`] and $1/d$ for [`PagodaPayoffStyle::NormalizedRoofFloor`].
    pub weights: Option<Vec<f64>>,
    /// Roof/floor/fraction payoff convention.
    pub payoff_style: PagodaPayoffStyle,
    /// Correlation matrix square-root convention (`Spectral` matches QuantLib `StochasticProcessArray`).
    pub correlation_root: CorrelationRootKind,
    /// Random or QMC path generator policy.
    pub driver: MultiAssetPathDriver,
    /// Number of Monte Carlo sample paths.
    pub n_paths: usize,
    /// PRNG / QMC seed.
    pub seed: u64,
}

impl PagodaOptionSpec {
    /// Construct a QuantLib-compatible `PagodaOption` specification (`MCPagodaEngine<PseudoRandom>`).
    #[allow(clippy::too_many_arguments)]
    pub fn quantlib(
        spots: Vec<f64>,
        vols: Vec<f64>,
        divs: Vec<f64>,
        rate: f64,
        correlation: Vec<Vec<f64>>,
        fixing_times: Vec<f64>,
        roof: f64,
        fraction: f64,
        n_paths: usize,
        seed: u64,
    ) -> Self {
        Self {
            spots,
            vols,
            divs,
            rate,
            correlation,
            fixing_times,
            weights: None,
            payoff_style: PagodaPayoffStyle::QuantLib {
                roof,
                fraction,
                floor: 0.0,
            },
            correlation_root: CorrelationRootKind::Spectral,
            driver: MultiAssetPathDriver::Mt19937 { antithetic: false },
            n_paths,
            seed,
        }
    }

    /// Construct a normalized roofed/floored portfolio performance Pagoda specification
    /// paying $\text{roof} \cdot \max(\min(\sum_{t, i} w_i r_{i, t}, 1), \text{floor})$.
    #[allow(clippy::too_many_arguments)]
    pub fn normalized(
        spots: Vec<f64>,
        vols: Vec<f64>,
        divs: Vec<f64>,
        rate: f64,
        correlation: Vec<Vec<f64>>,
        fixing_times: Vec<f64>,
        weights: Vec<f64>,
        roof: f64,
        floor: f64,
        n_paths: usize,
        seed: u64,
    ) -> Self {
        Self {
            spots,
            vols,
            divs,
            rate,
            correlation,
            fixing_times,
            weights: Some(weights),
            payoff_style: PagodaPayoffStyle::NormalizedRoofFloor { roof, floor },
            correlation_root: CorrelationRootKind::Cholesky,
            driver: MultiAssetPathDriver::Philox { antithetic: true },
            n_paths,
            seed,
        }
    }

    fn validate(&self) -> Result<(), MultiAssetMcError> {
        let d = self.spots.len();
        if d == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "Pagoda option requires at least one asset".into(),
            ));
        }
        check_dimension(d, self.vols.len(), "Pagoda vols")?;
        check_dimension(d, self.divs.len(), "Pagoda divs")?;
        if let Some(w) = &self.weights {
            check_dimension(d, w.len(), "Pagoda weights")?;
            if w.iter().any(|x| !x.is_finite()) {
                return Err(MultiAssetMcError::InvalidInput(
                    "Pagoda weights must be finite".into(),
                ));
            }
        }
        if self.spots.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || self.vols.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.divs.iter().any(|&q| !q.is_finite())
            || !self.rate.is_finite()
        {
            return Err(MultiAssetMcError::InvalidInput(
                "Pagoda spots, vols, divs, and rate must be finite with positive spots".into(),
            ));
        }
        if self.fixing_times.is_empty()
            || self
                .fixing_times
                .iter()
                .any(|&t| !t.is_finite() || t <= 0.0)
            || self.fixing_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(MultiAssetMcError::InvalidInput(
                "Pagoda fixing_times must be non-empty, finite, positive, and strictly increasing"
                    .into(),
            ));
        }
        match self.payoff_style {
            PagodaPayoffStyle::QuantLib {
                roof,
                fraction,
                floor,
            } => {
                if !roof.is_finite() || !fraction.is_finite() || !floor.is_finite() || roof < floor
                {
                    return Err(MultiAssetMcError::InvalidInput(
                        "Pagoda roof/fraction/floor must be finite with roof >= floor".into(),
                    ));
                }
            }
            PagodaPayoffStyle::NormalizedRoofFloor { roof, floor } => {
                if !roof.is_finite() || !floor.is_finite() || floor > 1.0 {
                    return Err(MultiAssetMcError::InvalidInput(
                        "Pagoda normalized roof/floor must be finite with floor <= 1.0".into(),
                    ));
                }
            }
        }
        if self.n_paths == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "Pagoda n_paths must be >= 1".into(),
            ));
        }
        validate_correlation_shape(&self.correlation)?;
        check_dimension(d, self.correlation.len(), "Pagoda correlation")?;
        Ok(())
    }
}

/// Result of `price_mc_pagoda_option` (`MCPagodaEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagodaOptionResult {
    /// Discounted Pagoda option NPV.
    pub price: f64,
    /// Monte Carlo standard error. On a single Sobol net this is a
    /// path-dispersion diagnostic as in [`McAmericanBasketResult::std_error`].
    pub std_error: f64,
}

/// Price a multi-asset roofed/floored Asian performance Pagoda option (`MCPagodaEngine`).
pub fn price_mc_pagoda_option(
    spec: &PagodaOptionSpec,
) -> Result<PagodaOptionResult, MultiAssetMcError> {
    spec.validate()?;
    let d = spec.spots.len();
    let m = spec.fixing_times.len();
    spec.driver.checked_qmc_skip(0, spec.n_paths)?;
    let corr_root = pricing_correlation_root(&spec.correlation, spec.correlation_root)?;
    let mut source =
        NormalPathSource::try_new(spec.driver, d, spec.fixing_times.clone(), spec.seed, 0)?;
    let antithetic = source.is_antithetic();

    let weights: Vec<f64> = match &spec.weights {
        Some(w) => w.clone(),
        None => match spec.payoff_style {
            PagodaPayoffStyle::QuantLib { .. } => {
                spec.spots.iter().map(|&s0| s0 / (d as f64)).collect()
            }
            PagodaPayoffStyle::NormalizedRoofFloor { .. } => vec![1.0 / (d as f64); d],
        },
    };

    let mut dts = Vec::with_capacity(m);
    let mut prev_t = 0.0;
    for &t in &spec.fixing_times {
        dts.push(t - prev_t);
        prev_t = t;
    }
    let maturity = *spec.fixing_times.last().expect("non-empty fixing_times");
    let discount = (-spec.rate * maturity).exp();

    let mut step_drifts = vec![vec![0.0; d]; m];
    let mut step_vols = vec![vec![0.0; d]; m];
    for (step, &dt) in dts.iter().enumerate() {
        let sqrt_dt = dt.sqrt();
        for i in 0..d {
            step_drifts[step][i] = gbm_drift(spec.rate, spec.divs[i], spec.vols[i], dt);
            step_vols[step][i] = spec.vols[i] * sqrt_dt;
        }
    }

    let mut z_buf = vec![0.0; m * d];
    let mut acc = AntitheticStats::new(antithetic);

    for _ in 0..spec.n_paths {
        source.next_standard_normals(&mut z_buf)?;
        let mut perf = OrderedSum::default();
        for step in 0..m {
            let z_step = &z_buf[step * d..(step + 1) * d];
            for i in 0..d {
                if weights[i] == 0.0 {
                    continue;
                }
                let mut dz = 0.0;
                for (col, &lij) in corr_root[i].iter().enumerate() {
                    dz += lij * z_step[col];
                }
                let log_return = step_drifts[step][i] + step_vols[step][i] * dz;
                let ret = if log_return.abs() < f64::EPSILON.sqrt() {
                    log_return.exp_m1()
                } else {
                    log_return.exp() - 1.0
                };
                perf.add(weights[i] * ret);
            }
        }
        let perf = perf.value();
        if !perf.is_finite() {
            return Err(MultiAssetMcError::InvalidInput(
                "non-finite Pagoda performance".into(),
            ));
        }
        let path_pv = match spec.payoff_style {
            PagodaPayoffStyle::QuantLib {
                roof,
                fraction,
                floor,
            } => discount * fraction * perf.min(roof).max(floor),
            PagodaPayoffStyle::NormalizedRoofFloor { roof, floor } => {
                discount * roof * perf.min(1.0).max(floor)
            }
        };
        acc.push(path_pv)?;
    }
    let (price, std_error) = acc.finish()?;

    Ok(PagodaOptionResult { price, std_error })
}
