//! Multi-asset correlated Longstaff–Schwartz optimal stopping (`MCAmericanBasketEngine`)
//! with two-stage out-of-sample valuation and pathwise frozen-policy `Dual` AD sensitivities,
//! plus multi-asset roofed/floored Asian portfolio performance (`MCPagodaEngine`).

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

impl std::error::Error for MultiAssetMcError {}

/// Matrix square-root factorization for correlating independent Brownian increments.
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
    let n = corr.len();
    if n == 0 {
        return Err(MultiAssetMcError::InvalidCorrelation(
            "empty correlation matrix".into(),
        ));
    }
    if let Some(row) = corr.iter().find(|row| row.len() != n) {
        return Err(MultiAssetMcError::DimensionMismatch {
            expected: n,
            actual: row.len(),
            context: "correlation matrix row",
        });
    }
    for (i, row) in corr.iter().enumerate() {
        if !row[i].is_finite() || (row[i] - 1.0).abs() > 1e-10 {
            return Err(MultiAssetMcError::InvalidCorrelation(format!(
                "diagonal entry ({i},{i}) = {} must be 1.0",
                row[i]
            )));
        }
        for (j, &rij) in row.iter().enumerate() {
            if !rij.is_finite() || !(-1.0 - 1e-12..=1.0 + 1e-12).contains(&rij) {
                return Err(MultiAssetMcError::InvalidCorrelation(format!(
                    "entry ({i},{j}) = {rij} outside [-1, 1]"
                )));
            }
            if (rij - corr[j][i]).abs() > 1e-10 {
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

#[inline]
fn eval_1d_poly(kind: LsmPolynomialKind, deg: usize, x: f64) -> f64 {
    if deg == 0 {
        return 1.0;
    }
    match kind {
        LsmPolynomialKind::Monomial => {
            let mut p = 1.0;
            for _ in 0..deg {
                p *= x;
            }
            p
        }
        LsmPolynomialKind::Laguerre => {
            let mut l0 = 1.0;
            let mut l1 = 1.0 - x;
            if deg == 1 {
                return (-0.5 * x.max(0.0)).exp() * l1;
            }
            for k in 2..=deg {
                let kf = k as f64;
                let l2 = ((2.0 * kf - 1.0 - x) * l1 - (kf - 1.0) * l0) / kf;
                l0 = l1;
                l1 = l2;
            }
            (-0.5 * x.max(0.0)).exp() * l1
        }
        LsmPolynomialKind::Hermite => {
            let mut h0 = 1.0;
            let mut h1 = x;
            if deg == 1 {
                return h1;
            }
            for k in 2..=deg {
                let h2 = x * h1 - ((k - 1) as f64) * h0;
                h0 = h1;
                h1 = h2;
            }
            h1
        }
        LsmPolynomialKind::Chebyshev => {
            let mut t0 = 1.0;
            let mut t1 = x;
            if deg == 1 {
                return t1;
            }
            for _ in 2..=deg {
                let t2 = 2.0 * x * t1 - t0;
                t0 = t1;
                t1 = t2;
            }
            t1
        }
    }
}

/// Enumerate all $d$-dimensional multi-indices $(\alpha_0, \dots, \alpha_{d-1})$ with total degree
/// $\sum_{i=0}^{d-1} \alpha_i \le \text{max\_degree}$ in graded lexicographic order
/// (matching `QuantLib::LsmBasisSystem::multiPathBasisSystem`).
pub fn enumerate_multi_indices(dim: usize, max_degree: usize) -> Vec<Vec<usize>> {
    let mut result = vec![vec![0usize; dim]];
    let mut current_level = vec![vec![0usize; dim]];
    for _deg in 1..=max_degree {
        let mut next_level = std::collections::BTreeSet::new();
        for i in 0..dim {
            for tup in &current_level {
                let mut next = tup.clone();
                next[i] += 1;
                next_level.insert(next);
            }
        }
        current_level = next_level.into_iter().collect();
        result.extend(current_level.iter().cloned());
    }
    result
}

fn validate_basket_payoff(
    kind: &BasketPayoffKind,
    n_assets: usize,
) -> Result<(), MultiAssetMcError> {
    match kind {
        BasketPayoffKind::Weighted(w) => {
            if w.len() != n_assets {
                return Err(MultiAssetMcError::DimensionMismatch {
                    expected: n_assets,
                    actual: w.len(),
                    context: "Weighted basket weights",
                });
            }
            if w.iter().any(|x| !x.is_finite()) {
                return Err(MultiAssetMcError::InvalidInput(
                    "basket weights must be finite".into(),
                ));
            }
        }
        BasketPayoffKind::Spread => {
            if n_assets != 2 {
                return Err(MultiAssetMcError::DimensionMismatch {
                    expected: 2,
                    actual: n_assets,
                    context: "Spread basket requires 2 assets",
                });
            }
        }
        BasketPayoffKind::EqualWeight | BasketPayoffKind::MinOf | BasketPayoffKind::MaxOf => {}
    }
    Ok(())
}

#[inline]
fn basket_aggregate_ad<T: Real>(kind: &BasketPayoffKind, spots: &[T]) -> T {
    match kind {
        BasketPayoffKind::Weighted(w) => {
            let mut acc = T::zero();
            for (&s, &wi) in spots.iter().zip(w) {
                acc += s * wi;
            }
            acc
        }
        BasketPayoffKind::EqualWeight => {
            let mut acc = T::zero();
            for &s in spots {
                acc += s;
            }
            acc / (spots.len() as f64)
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
fn basket_intrinsic_ad<T: Real>(
    kind: &BasketPayoffKind,
    spots: &[T],
    strike: T,
    is_call: bool,
) -> T {
    let agg = basket_aggregate_ad(kind, spots);
    if is_call {
        (agg - strike).max_val(T::zero())
    } else {
        (strike - agg).max_val(T::zero())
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
    /// State scaling factor (`1 / strike` when `|strike| > 1e-12`, else `1 / max(spots)`),
    /// matching QuantLib `AmericanBasketPathPricer::scalingValue_`.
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

    fn eval_basis(&self, spots: &[f64], intrinsic_val: f64, out: &mut [f64]) {
        // Compute 1D polynomial powers per coordinate once (`d * (p + 1)`), then assemble tuples!
        let d = self.n_assets;
        let p = self.basis_degree;
        let mut uni = vec![1.0; d * (p + 1)];
        for i in 0..d {
            let xi = spots[i] * self.state_scale;
            for deg in 1..=p {
                uni[i * (p + 1) + deg] = eval_1d_poly(self.polynomial_kind, deg, xi);
            }
        }
        for (b_idx, tuple) in self.multi_indices.iter().enumerate() {
            let mut prod = 1.0;
            for (coord, &deg) in tuple.iter().enumerate() {
                prod *= uni[coord * (p + 1) + deg];
            }
            out[b_idx] = prod;
        }
        if self.include_payoff_basis {
            out[self.multi_indices.len()] = intrinsic_val * self.state_scale;
        }
    }

    #[inline]
    fn continuation_value(
        &self,
        step: usize,
        spots: &[f64],
        intrinsic_val: f64,
        scratch: &mut [f64],
    ) -> Option<f64> {
        let beta = self.coeffs.get(step)?.as_slice();
        if beta.is_empty() {
            return None;
        }
        self.eval_basis(spots, intrinsic_val, scratch);
        Some(
            beta.iter()
                .zip(scratch.iter())
                .map(|(w, phi)| w * phi)
                .sum(),
        )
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
    fn validate(&self) -> Result<(), MultiAssetMcError> {
        let d = self.spots.len();
        if d == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "at least one asset is required".into(),
            ));
        }
        if self.vols.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: self.vols.len(),
                context: "vols",
            });
        }
        if self.divs.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: self.divs.len(),
                context: "divs",
            });
        }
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
        validate_correlation_shape(&self.correlation)?;
        if self.correlation.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: self.correlation.len(),
                context: "correlation matrix",
            });
        }
        Ok(())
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
    /// Standard error of the out-of-sample valuation estimator (accounting for antithetic pairs).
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

/// Stream of time-major independent standard-normal path increments `dw_std[step * d + factor]`
/// (each entry $\sim \mathcal{N}(0, 1)$, i.e., before $\sqrt{\Delta t}$ scaling).
pub(crate) enum NormalPathSource {
    Philox {
        rng: PhiloxRng,
        antithetic: bool,
        factors: usize,
        steps: usize,
        path_idx: usize,
        cached_base: Vec<f64>,
    },
    Mt19937 {
        rng: Box<Mt19937UniformRng>,
        antithetic: bool,
        path_idx: usize,
        cached_base: Vec<f64>,
    },
    QmcBridge {
        bridge_gen: SobolBrownianGenerator,
    },
}

impl NormalPathSource {
    pub(crate) fn try_new(
        driver: MultiAssetPathDriver,
        factors: usize,
        times: Vec<f64>,
        seed: u64,
        qmc_skip_paths: u32,
    ) -> Result<Self, MultiAssetMcError> {
        let steps = times.len();
        let total = factors
            .checked_mul(steps)
            .filter(|&n| n > 0 && n <= isize::MAX as usize / std::mem::size_of::<f64>())
            .ok_or_else(|| MultiAssetMcError::InvalidInput("path dimension".into()))?;
        if times.iter().any(|t| !t.is_finite() || *t <= 0.)
            || times.windows(2).any(|w| w[0] >= w[1])
            || matches!(driver, MultiAssetPathDriver::Philox { .. })
                && (factors.div_ceil(4) * steps - 1) > u32::MAX as usize
        {
            return Err(MultiAssetMcError::InvalidInput(
                "invalid path times or generator counter".into(),
            ));
        }

        match driver {
            MultiAssetPathDriver::Philox { antithetic } => Ok(Self::Philox {
                rng: PhiloxRng::new(seed),
                antithetic,
                factors,
                steps,
                path_idx: 0,
                cached_base: vec![0.0; total],
            }),
            MultiAssetPathDriver::Mt19937 { antithetic } => Ok(Self::Mt19937 {
                rng: Box::new(Mt19937UniformRng::new(seed)),
                antithetic,
                path_idx: 0,
                cached_base: vec![0.0; total],
            }),
            MultiAssetPathDriver::SobolBridge {
                family,
                direction_seed,
                ordering,
            } => {
                let mut bridge_gen = SobolBrownianGenerator::try_new(
                    factors,
                    times,
                    ordering,
                    BridgeUnits::Normalized,
                    BrownianSequence::Sobol {
                        family,
                        direction_seed,
                    },
                )
                .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
                if qmc_skip_paths > 0 {
                    bridge_gen
                        .seek(qmc_skip_paths)
                        .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
                }
                Ok(Self::QmcBridge { bridge_gen })
            }
            MultiAssetPathDriver::BurleyBridge {
                family,
                direction_seed,
                scramble_seed,
                ordering,
            } => {
                let eff_scramble = if scramble_seed == 0 { 1 } else { scramble_seed };
                let mut bridge_gen = SobolBrownianGenerator::try_new(
                    factors,
                    times,
                    ordering,
                    BridgeUnits::Normalized,
                    BrownianSequence::Burley {
                        family,
                        direction_seed,
                        scramble_seed: eff_scramble,
                    },
                )
                .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
                if qmc_skip_paths > 0 {
                    bridge_gen
                        .seek(qmc_skip_paths)
                        .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
                }
                Ok(Self::QmcBridge { bridge_gen })
            }
        }
    }

    pub(crate) fn is_antithetic(&self) -> bool {
        match self {
            Self::Philox { antithetic, .. } | Self::Mt19937 { antithetic, .. } => *antithetic,
            Self::QmcBridge { .. } => false,
        }
    }

    pub(crate) fn next_standard_normals(
        &mut self,
        out: &mut [f64],
    ) -> Result<(), MultiAssetMcError> {
        match self {
            Self::Philox {
                rng,
                antithetic,
                factors,
                steps,
                path_idx,
                cached_base,
            } => {
                if *antithetic && *path_idx % 2 == 1 {
                    for (dst, &src) in out.iter_mut().zip(cached_base.iter()) {
                        *dst = -src;
                    }
                    *path_idx += 1;
                    return Ok(());
                }
                let stream_id = if *antithetic {
                    (*path_idx / 2) as u64
                } else {
                    *path_idx as u64
                };
                let chunks_per_step = factors.div_ceil(4);
                for s in 0..*steps {
                    let row = &mut out[s * *factors..(s + 1) * *factors];
                    for c in 0..chunks_per_step {
                        let z4 = rng.normal4(stream_id, (s * chunks_per_step + c) as u32);
                        let base = c * 4;
                        let take = (*factors - base).min(4);
                        row[base..base + take].copy_from_slice(&z4[..take]);
                    }
                }
                if *antithetic {
                    cached_base.copy_from_slice(out);
                }
                *path_idx += 1;
                Ok(())
            }
            Self::Mt19937 {
                rng,
                antithetic,
                path_idx,
                cached_base,
            } => {
                if *antithetic && *path_idx % 2 == 1 {
                    for (dst, &src) in out.iter_mut().zip(cached_base.iter()) {
                        *dst = -src;
                    }
                    *path_idx += 1;
                    return Ok(());
                }
                rng.fill_normal(out);
                if *antithetic {
                    cached_base.copy_from_slice(out);
                }
                *path_idx += 1;
                Ok(())
            }
            Self::QmcBridge { bridge_gen } => {
                let path = bridge_gen
                    .next_path()
                    .map_err(|e| MultiAssetMcError::SequenceError(e.to_string()))?;
                out.copy_from_slice(path);
                Ok(())
            }
        }
    }
}

fn valuation_seed_for(seed: u64) -> u64 {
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
    let sqrt_dt = dt.sqrt();
    let df_step = (-spec.rate * dt).exp();

    let corr_root = correlation_factor_matrix(&spec.correlation, spec.correlation_root)?;
    let times: Vec<f64> = (1..=n_steps)
        .map(|k| spec.expiry * (k as f64) / (n_steps as f64))
        .collect();
    let mut source = NormalPathSource::try_new(spec.driver, d, times, spec.seed, 0)?;

    let drifts: Vec<f64> = (0..d)
        .map(|i| (spec.rate - spec.divs[i] - 0.5 * spec.vols[i] * spec.vols[i]) * dt)
        .collect();
    let vol_sqrt_dts: Vec<f64> = (0..d).map(|i| spec.vols[i] * sqrt_dt).collect();

    // Store calibration states at steps 1..=n_steps: `states[(p * n_steps + (j - 1)) * d .. + d]`
    let mut states = vec![0.0; n_cal * n_steps * d];
    let mut z_buf = vec![0.0; n_steps * d];
    let mut cur_s = vec![0.0; d];

    for p in 0..n_cal {
        source.next_standard_normals(&mut z_buf)?;
        cur_s.copy_from_slice(&spec.spots);
        for j in 0..n_steps {
            let z_step = &z_buf[j * d..(j + 1) * d];
            let dst = &mut states[(p * n_steps + j) * d..(p * n_steps + j + 1) * d];
            for i in 0..d {
                let mut dz = 0.0;
                for (col, &lij) in corr_root[i].iter().enumerate() {
                    dz += lij * z_step[col];
                }
                cur_s[i] *= (drifts[i] + vol_sqrt_dts[i] * dz).exp();
                dst[i] = cur_s[i];
            }
        }
    }

    let state_scale = if spec.strike.abs() > 1e-12 {
        1.0 / spec.strike.abs()
    } else {
        let max_spot = spec.spots.iter().copied().fold(1.0_f64, f64::max);
        1.0 / max_spot
    };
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
    let mut basis_scratch = vec![0.0; n_basis];
    let mut cashflows: Vec<f64> = (0..n_cal)
        .map(|p| {
            let s_term = &states[(p * n_steps + (n_steps - 1)) * d..(p * n_steps + n_steps) * d];
            basket_intrinsic_ad(&spec.payoff_kind, s_term, spec.strike, spec.is_call)
        })
        .collect();

    let mut itm_paths: Vec<(usize, f64)> = Vec::with_capacity(n_cal);
    for j in (1..n_steps).rev() {
        for cf in &mut cashflows {
            *cf *= df_step;
        }
        itm_paths.clear();
        for p in 0..n_cal {
            let s_j = &states[(p * n_steps + (j - 1)) * d..(p * n_steps + j) * d];
            let ex = basket_intrinsic_ad(&spec.payoff_kind, s_j, spec.strike, spec.is_call);
            if ex > 0.0 {
                itm_paths.push((p, ex));
            }
        }

        if itm_paths.len() >= n_basis {
            let m = itm_paths.len();
            let mut design = DMatrix::<f64>::zeros(m, n_basis);
            let mut rhs = DVector::<f64>::zeros(m);
            for (row_idx, &(p, ex)) in itm_paths.iter().enumerate() {
                let s_j = &states[(p * n_steps + (j - 1)) * d..(p * n_steps + j) * d];
                policy.eval_basis(s_j, ex, &mut basis_scratch);
                for (col_idx, &phi) in basis_scratch.iter().enumerate() {
                    design[(row_idx, col_idx)] = phi;
                }
                rhs[row_idx] = cashflows[p];
            }
            if let Ok(beta) = design.clone().svd(true, true).solve(&rhs, 1e-10)
                && beta.iter().all(|w| w.is_finite())
            {
                let fitted = &design * &beta;
                policy.coeffs[j] = beta.iter().copied().collect();
                for (row_idx, &(p, ex)) in itm_paths.iter().enumerate() {
                    if ex > fitted[row_idx] {
                        cashflows[p] = ex;
                    }
                }
            }
        }
    }

    let in_sample = cashflows.iter().sum::<f64>() * df_step / (n_cal as f64);
    let immediate = basket_intrinsic_ad(&spec.payoff_kind, &spec.spots, spec.strike, spec.is_call);
    policy.in_sample_continuation = in_sample;
    policy.in_sample_price = in_sample.max(immediate);
    Ok(policy)
}

struct AntitheticAccumulator {
    antithetic: bool,
    raw_sum: f64,
    raw_count: usize,
    obs_sum: f64,
    obs_sq_sum: f64,
    obs_count: usize,
    pending_pair_first: Option<f64>,
}

impl AntitheticAccumulator {
    fn new(antithetic: bool) -> Self {
        Self {
            antithetic,
            raw_sum: 0.0,
            raw_count: 0,
            obs_sum: 0.0,
            obs_sq_sum: 0.0,
            obs_count: 0,
            pending_pair_first: None,
        }
    }

    #[inline]
    fn record_obs(&mut self, obs: f64) {
        self.obs_sum += obs;
        self.obs_sq_sum += obs * obs;
        self.obs_count += 1;
    }

    #[inline]
    fn push(&mut self, value: f64) {
        self.raw_sum += value;
        self.raw_count += 1;
        if self.antithetic {
            if let Some(prev) = self.pending_pair_first.take() {
                self.record_obs(0.5 * (prev + value));
            } else {
                self.pending_pair_first = Some(value);
            }
        } else {
            self.record_obs(value);
        }
    }

    fn finish(mut self) -> (f64, f64) {
        if let Some(rem) = self.pending_pair_first.take() {
            self.record_obs(rem);
        }
        let mean = self.raw_sum / (self.raw_count as f64);
        let std_error = if self.obs_count > 1 {
            let obs_mean = self.obs_sum / (self.obs_count as f64);
            let sample_var = ((self.obs_sq_sum - (self.obs_count as f64) * obs_mean * obs_mean)
                / ((self.obs_count - 1) as f64))
                .max(0.0);
            (sample_var / (self.obs_count as f64)).sqrt()
        } else {
            0.0
        };
        (mean, std_error)
    }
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
    if policy.n_assets != d || policy.n_steps != n_steps {
        return Err(MultiAssetMcError::DimensionMismatch {
            expected: d,
            actual: policy.n_assets,
            context: "policy n_assets/n_steps",
        });
    }

    let dt = spec.expiry / (n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let corr_root = correlation_factor_matrix(&spec.correlation, spec.correlation_root)?;

    let immediate = basket_intrinsic_ad(&spec.payoff_kind, &spec.spots, spec.strike, spec.is_call);
    if immediate > 0.0 && immediate >= policy.in_sample_continuation {
        let (deltas, vegas, rho) = if spec.compute_greeks {
            compute_dual_greeks_chunked(spec, policy)?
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

    let times: Vec<f64> = (1..=n_steps)
        .map(|k| spec.expiry * (k as f64) / (n_steps as f64))
        .collect();
    let qmc_skip = u32::try_from(spec.n_calibration_paths).unwrap_or(u32::MAX / 2);
    let val_seed = valuation_seed_for(spec.seed);
    let mut source = NormalPathSource::try_new(spec.driver, d, times, val_seed, qmc_skip)?;
    let antithetic = source.is_antithetic();

    let drifts: Vec<f64> = (0..d)
        .map(|i| (spec.rate - spec.divs[i] - 0.5 * spec.vols[i] * spec.vols[i]) * dt)
        .collect();
    let vol_sqrt_dts: Vec<f64> = (0..d).map(|i| spec.vols[i] * sqrt_dt).collect();
    let dfs: Vec<f64> = (0..=n_steps)
        .map(|j| (-spec.rate * (j as f64) * dt).exp())
        .collect();

    let n_val = spec.n_valuation_paths;
    let mut z_buf = vec![0.0; n_steps * d];
    let mut cur_s = vec![0.0; d];
    let mut basis_scratch = vec![0.0; policy.basis_len()];

    let mut acc = AntitheticAccumulator::new(antithetic);
    let mut exercised_count = 0usize;

    for _ in 0..n_val {
        source.next_standard_normals(&mut z_buf)?;
        cur_s.copy_from_slice(&spec.spots);
        let mut path_pv = 0.0;
        let mut exercised = false;

        for j in 1..=n_steps {
            let z_step = &z_buf[(j - 1) * d..j * d];
            for i in 0..d {
                let mut dz = 0.0;
                for (col, &lij) in corr_root[i].iter().enumerate() {
                    dz += lij * z_step[col];
                }
                cur_s[i] *= (drifts[i] + vol_sqrt_dts[i] * dz).exp();
            }
            let ex = basket_intrinsic_ad(&spec.payoff_kind, &cur_s, spec.strike, spec.is_call);
            if j < n_steps && ex > 0.0 {
                if let Some(cont) = policy.continuation_value(j, &cur_s, ex, &mut basis_scratch)
                    && ex > cont
                {
                    path_pv = ex * dfs[j];
                    exercised = true;
                    break;
                }
            } else if j == n_steps {
                path_pv = ex * dfs[n_steps];
                exercised = ex > 0.0;
            }
        }

        acc.push(path_pv);
        if exercised {
            exercised_count += 1;
        }
    }
    let (mean, std_error) = acc.finish();

    let (deltas, vegas, rho) = if spec.compute_greeks {
        compute_dual_greeks_chunked(spec, policy)?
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
        if spec.vols.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: spec.vols.len(),
                context: "AD vols",
            });
        }
        if spec.divs.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: spec.divs.len(),
                context: "AD divs",
            });
        }
        if policy.n_assets != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: policy.n_assets,
                context: "AD policy n_assets",
            });
        }
        if spec.n_steps == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "AD n_steps must be positive".into(),
            ));
        }
        if policy.n_steps != spec.n_steps {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: spec.n_steps,
                actual: policy.n_steps,
                context: "AD policy n_steps",
            });
        }
        if spec.correlation.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: spec.correlation.len(),
                context: "AD correlation",
            });
        }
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
        let corr_root = correlation_factor_matrix(&spec.correlation, spec.correlation_root)?;
        let n_steps = spec.n_steps;
        let expiry_val = spec.expiry.val();
        if expiry_val <= 0.0 || spec.n_valuation_paths == 0 {
            return Err(MultiAssetMcError::InvalidInput(
                "AD expiry and n_valuation_paths must be positive".into(),
            ));
        }

        let immediate =
            basket_intrinsic_ad(&spec.payoff_kind, &spec.spots, spec.strike, spec.is_call);
        if immediate.val() > 0.0 && immediate.val() >= policy.in_sample_continuation {
            if !immediate.all_lanes_finite() {
                return Err(MultiAssetMcError::InvalidInput(
                    "non-finite AD American basket valuation".into(),
                ));
            }
            return Ok(immediate);
        }

        let times: Vec<f64> = (1..=n_steps)
            .map(|k| expiry_val * (k as f64) / (n_steps as f64))
            .collect();
        let mut source = NormalPathSource::try_new(
            spec.driver,
            d,
            times,
            spec.valuation_seed,
            spec.qmc_skip_paths,
        )?;

        let dt = spec.expiry / (n_steps as f64);
        let sqrt_dt = dt.sqrt();
        let drifts: Vec<T> = (0..d)
            .map(|i| (spec.rate - spec.divs[i] - spec.vols[i] * spec.vols[i] * 0.5) * dt)
            .collect();
        let vol_sqrt_dts: Vec<T> = (0..d).map(|i| spec.vols[i] * sqrt_dt).collect();
        let dfs: Vec<T> = (0..=n_steps)
            .map(|j| (-spec.rate * dt * (j as f64)).exp())
            .collect();

        let mut z_buf = vec![0.0; n_steps * d];
        let mut cur_s = vec![T::zero(); d];
        let mut cur_primal = vec![0.0; d];
        let mut basis_scratch = vec![0.0; policy.basis_len()];
        let mut total = T::zero();

        for _ in 0..spec.n_valuation_paths {
            source.next_standard_normals(&mut z_buf)?;
            cur_s.copy_from_slice(&spec.spots);
            let mut path_pv = T::zero();

            for j in 1..=n_steps {
                let z_step = &z_buf[(j - 1) * d..j * d];
                for i in 0..d {
                    let mut dz = 0.0;
                    for (col, &lij) in corr_root[i].iter().enumerate() {
                        dz += lij * z_step[col];
                    }
                    cur_s[i] *= (drifts[i] + vol_sqrt_dts[i] * dz).exp();
                    cur_primal[i] = cur_s[i].val();
                }
                let ex_ad =
                    basket_intrinsic_ad(&spec.payoff_kind, &cur_s, spec.strike, spec.is_call);
                let ex_val = ex_ad.val();
                if j < n_steps && ex_val > 0.0 {
                    if let Some(cont) =
                        policy.continuation_value(j, &cur_primal, ex_val, &mut basis_scratch)
                        && ex_val > cont
                    {
                        path_pv = ex_ad * dfs[j];
                        break;
                    }
                } else if j == n_steps {
                    path_pv = ex_ad * dfs[n_steps];
                }
            }

            total += path_pv;
        }

        let out = total / (spec.n_valuation_paths as f64);
        if !out.all_lanes_finite() {
            return Err(MultiAssetMcError::InvalidInput(
                "non-finite AD American basket valuation".into(),
            ));
        }
        Ok(out)
    })
}

fn compute_dual_greeks_chunked(
    spec: &McAmericanBasketSpec,
    policy: &AmericanBasketPolicy,
) -> Result<(Vec<f64>, Vec<f64>, f64), MultiAssetMcError> {
    const LANES: usize = 8;
    let d = spec.spots.len();
    let total_params = 2 * d + 1; // spots[0..d], vols[0..d], rate
    let mut grads = vec![0.0; total_params];
    let qmc_skip = u32::try_from(spec.n_calibration_paths).unwrap_or(u32::MAX / 2);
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
        if self.vols.len() != d || self.divs.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: self.vols.len(),
                context: "Pagoda vols/divs",
            });
        }
        if let Some(w) = &self.weights {
            if w.len() != d {
                return Err(MultiAssetMcError::DimensionMismatch {
                    expected: d,
                    actual: w.len(),
                    context: "Pagoda weights",
                });
            }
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
        if self.correlation.len() != d {
            return Err(MultiAssetMcError::DimensionMismatch {
                expected: d,
                actual: self.correlation.len(),
                context: "Pagoda correlation",
            });
        }
        Ok(())
    }
}

/// Result of `price_mc_pagoda_option` (`MCPagodaEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagodaOptionResult {
    /// Discounted Pagoda option NPV.
    pub price: f64,
    /// Monte Carlo standard error.
    pub std_error: f64,
}

/// Price a multi-asset roofed/floored Asian performance Pagoda option (`MCPagodaEngine`).
pub fn price_mc_pagoda_option(
    spec: &PagodaOptionSpec,
) -> Result<PagodaOptionResult, MultiAssetMcError> {
    spec.validate()?;
    let d = spec.spots.len();
    let m = spec.fixing_times.len();
    let corr_root = correlation_factor_matrix(&spec.correlation, spec.correlation_root)?;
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
            step_drifts[step][i] =
                (spec.rate - spec.divs[i] - 0.5 * spec.vols[i] * spec.vols[i]) * dt;
            step_vols[step][i] = spec.vols[i] * sqrt_dt;
        }
    }

    let mut z_buf = vec![0.0; m * d];
    let mut acc = AntitheticAccumulator::new(antithetic);

    for _ in 0..spec.n_paths {
        source.next_standard_normals(&mut z_buf)?;
        let mut perf = 0.0;
        for step in 0..m {
            let z_step = &z_buf[step * d..(step + 1) * d];
            for i in 0..d {
                let mut dz = 0.0;
                for (col, &lij) in corr_root[i].iter().enumerate() {
                    dz += lij * z_step[col];
                }
                // S_i(t_k) / S_i(t_{k-1}) - 1.0 = exp(drift + vol * dz) - 1.0
                let ret = (step_drifts[step][i] + step_vols[step][i] * dz).exp() - 1.0;
                perf += weights[i] * ret;
            }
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
        acc.push(path_pv);
    }
    let (price, std_error) = acc.finish();

    Ok(PagodaOptionResult { price, std_error })
}
