//! Multi-asset Volterra cross-impact propagator execution, closed-form non-diagonal
//! Obizhaeva-Wang optimal liquidation, and spectral Guéant-Lehalle-Fernandez-Tapia
//! market making with analytical first- and second-order AD sensitivity lifting.
//!
//! # References
//! - Abi Jaber, E., Neuman, E. & Tuschmann, S. (2024). *Optimal Portfolio Choice with
//!   Cross-Impact Propagators* (`arXiv:2403.10273`).
//! - Ackermann, J., Kruse, T. & Urusov, M. (2025). *Multi-asset optimal trade execution
//!   with stochastic cross-effects: An Obizhaeva-Wang-type framework* (`arXiv:2503.05594`,
//!   Corollary 3.11 & Example 3.12).
//! - Guéant, O., Lehalle, C.-A. & Fernandez-Tapia, J. (2013). *Dealing with the Inventory
//!   Risk: A solution to the market making problem* (`arXiv:1105.3115`).
//! - Huberman, G. & Stanzl, W. (2004). *Price Manipulation and Quasi-Arbitrage*.
//! - Gatheral, J. (2010). *No-Dynamic-Arbitrage and Market Impact*.

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff, TapeScope};
use thiserror::Error;

/// Errors returned by multi-asset propagator execution, closed-form Obizhaeva-Wang
/// liquidation, and spectral GLFT market-making solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PropagatorExecutionError {
    /// Invalid dimensions, horizon, exponent bounds, or parameter domain.
    #[error("invalid propagator or market-making execution input")]
    InvalidInput,
    /// Non-finite (`NaN` or `Inf`) primal or derivative lane encountered in inputs.
    #[error("non-finite parameter encountered in execution specification")]
    NonFiniteParameter,
    /// Symmetrized discrete cross-impact operator fails Huberman-Stanzl / Gatheral
    /// strict positive-definiteness (`lambda_min <= 0`), admitting round-trip price manipulation.
    #[error(
        "cross-impact operator admits price manipulation (min symmetric eigenvalue = {min_symmetric_eigenvalue:.6e} <= 0)"
    )]
    PriceManipulationAdmissible {
        /// Smallest eigenvalue of the symmetrized discrete impact operator.
        min_symmetric_eigenvalue: f64,
    },
    /// Multi-asset resilience matrix fails dissipativity `Gamma * Theta + Theta^T * Gamma >= 0`.
    #[error(
        "cross-impact resilience matrix fails dissipativity condition Gamma*Theta + Theta^T*Gamma >= 0"
    )]
    NonDissipativeCrossImpact,
    /// Dense linear system solve or symmetric tridiagonal eigensolver failed.
    #[error("linear system or eigensolver failed")]
    LinearSolveFailed,
}

/// Matrix-valued causal cross-impact Volterra propagator kernel `G(t - s)` for `t >= s`.
#[derive(Clone, Debug, PartialEq)]
pub enum PropagatorKernelSpec<T: Real = f64> {
    /// Exponential decay kernel `G(tau) = C * exp(-beta * tau)` with `beta >= 0`.
    ExponentialMatrix {
        /// Cross-impact matrix `C` in `R^{d x d}`.
        cross_impact: Vec<Vec<T>>,
        /// Scalar resilience decay rate `beta >= 0`.
        resilience_rate: T,
    },
    /// Singular power-law propagator `G(tau) = C * tau^{-gamma}` with `gamma in (0, 1)`.
    PowerLawFactorized {
        /// Cross-impact matrix `C` in `R^{d x d}`.
        cross_impact_spd: Vec<Vec<T>>,
        /// Power-law decay exponent `gamma in (0, 1)`.
        gamma: T,
    },
    /// Shifted non-singular power-law propagator `G(tau) = C * (tau + delta)^{-gamma}`
    /// with `gamma > 0` and `delta > 0`.
    RegularizedPowerLaw {
        /// Cross-impact matrix `C` in `R^{d x d}`.
        cross_impact_spd: Vec<Vec<T>>,
        /// Power-law decay exponent `gamma > 0`.
        gamma: T,
        /// Positive time-shift regularization `delta > 0`.
        shift_delta: T,
    },
    /// Multi-timescale sum of exponentials `G(tau) = sum_m C_m * exp(-beta_m * tau)`.
    MultiExponentialSum {
        /// Collection of `(C_m, beta_m)` exponential cross-impact modes (`beta_m >= 0`).
        modes: Vec<(Vec<Vec<T>>, T)>,
    },
}

/// Terminal inventory condition at horizon `T`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerminalExecutionTarget<T: Real = f64> {
    /// Exact full liquidation `X_T = 0` (`sum_{k=0}^{N-1} u_k * dt = X_0`) enforced via
    /// KKT Lagrange multiplier `nu` in `R^d`.
    ExactFullLiquidation,
    /// Soft quadratic terminal inventory penalty `rho * X_T^T X_T` (`rho >= 0`).
    SoftTerminalPenalty {
        /// Non-negative terminal penalty weight `rho >= 0`.
        penalty_rho: T,
    },
}

/// Mean-reverting multi-asset Ornstein-Uhlenbeck drift signal
/// `d alpha_t = -kappa_alpha * alpha_t dt + diag(sigma_alpha) dW_t^alpha`
/// driving unaffected asset prices `dS_t^0 = alpha_t dt + dM_t`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrnsteinUhlenbeckAlphaSpec<T: Real = f64> {
    /// Initial drift vector `alpha_0` in `R^d`.
    pub initial_alpha: Vec<T>,
    /// Mean-reversion speed `kappa_alpha >= 0` (`E_0[alpha_t] = exp(-kappa_alpha * t) * alpha_0`).
    pub mean_reversion_rate: T,
    /// Per-asset diffusion volatility `sigma_alpha >= 0` in `R^d`.
    pub alpha_volatility: Vec<T>,
}

/// Specification for the Abi Jaber-Neuman-Tuschmann (`arXiv:2403.10273`) multi-asset
/// Volterra cross-impact execution problem on uniform grid `t_k = k * T / N`.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiAssetPropagatorSpec<T: Real = f64> {
    /// Initial inventory vector `X_0` in `R^d`.
    pub initial_inventory: Vec<T>,
    /// Execution horizon `T > 0`.
    pub horizon: T,
    /// Number of uniform piecewise-constant control intervals `N >= 1`.
    pub num_steps: usize,
    /// Transient cross-impact Volterra kernel specification.
    pub kernel: PropagatorKernelSpec<T>,
    /// Instantaneous temporary slippage matrix `Lambda_temp` in `R^{d x d}`.
    pub temporary_impact: Vec<Vec<T>>,
    /// Running inventory risk aversion scalar `phi >= 0`.
    pub risk_aversion_phi: T,
    /// Asset return covariance matrix `Sigma` in `R^{d x d}`.
    pub covariance: Vec<Vec<T>>,
    /// Exact full liquidation constraint or soft terminal quadratic penalty.
    pub terminal_target: TerminalExecutionTarget<T>,
    /// Optional mean-reverting Ornstein-Uhlenbeck alpha signal.
    pub alpha_signal: Option<OrnsteinUhlenbeckAlphaSpec<T>>,
}

/// Optimal trajectory, alpha feedback decomposition, and cost breakdown for
/// [`solve_multi_asset_propagator_execution`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiAssetPropagatorReport<T: Real = f64> {
    /// Grid timestamps `t_0, t_1, ..., t_N` (`N + 1` points).
    pub times: Vec<T>,
    /// Optimal piecewise-constant liquidation rates `u_0, ..., u_{N-1}` (`N x d`),
    /// where `X_{k+1} = X_k - u_k * dt` and `sum_k u_k * dt = X_0` under exact liquidation.
    pub trading_rates: Vec<Vec<T>>,
    /// Optimal net position velocities `v_k = -u_k` (`N x d`, `dX_t = v_k dt` on `[t_k, t_{k+1})`).
    pub position_velocities: Vec<Vec<T>>,
    /// Per-slice liquidated trade quantities `q_k = u_k * dt` (`N x d`).
    pub trade_quantities: Vec<Vec<T>>,
    /// Inventory trajectory `X_0, X_1, ..., X_N` (`(N + 1) x d`).
    pub inventory_trajectory: Vec<Vec<T>>,
    /// Deterministic baseline liquidation rates `u_k(X_0, alpha_0 = 0)` (`N x d`).
    pub baseline_deterministic_rates: Vec<Vec<T>>,
    /// Dynamic alpha-induced rate tilt `u_k(X_0, alpha_0) - u_k(X_0, 0)` (`N x d`).
    pub alpha_tilt_rates: Vec<Vec<T>>,
    /// Linear feedback gain matrix `K_{v,0} = d v_0^* / d alpha_0 = -d u_0^* / d alpha_0` (`d x d`)
    /// mapping initial alpha `alpha_0` into initial position velocity tilt.
    pub initial_alpha_velocity_gain: Vec<Vec<T>>,
    /// Terminal liquidation KKT Lagrange multiplier `nu^*` in `R^d` when constrained.
    pub terminal_lagrange_multiplier: Option<Vec<T>>,
    /// Expected transient + temporary price impact cost.
    pub expected_impact_cost: T,
    /// Running quadratic inventory risk penalty `int_0^T X_t^T (phi * Sigma) X_t dt`.
    pub expected_risk_cost: T,
    /// Terminal quadratic inventory penalty `rho * X_T^T X_T` (`0` under exact liquidation).
    pub expected_terminal_penalty_cost: T,
    /// Expected conditional alpha drift PnL `int_0^T X_t^T E_0[alpha_t] dt`.
    pub expected_alpha_pnl: T,
    /// Total minimized objective `impact + risk + terminal - alpha_pnl`.
    pub total_objective_cost: T,
    /// Minimum eigenvalue of the symmetrized discrete impact operator `H_impact`.
    pub min_symmetric_impact_eigenvalue: f64,
}

/// Specification for Ackermann, Kruse & Urusov (`arXiv:2503.05594`, Cor. 3.11 & Ex. 3.12)
/// closed-form multi-asset Obizhaeva-Wang optimal liquidation with general non-diagonal
/// matrix resilience `Theta`.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosedFormMultiAssetOwSpec<T: Real = f64> {
    /// Initial inventory vector `X_0` in `R^d` to liquidate over `[0, T]`.
    pub initial_inventory: Vec<T>,
    /// Symmetric strictly positive-definite cross-impact matrix `Gamma` in `R^{d x d}`.
    pub cross_impact_gamma: Vec<Vec<T>>,
    /// General (possibly non-diagonal and asymmetric) resilience matrix `Theta` in `R^{d x d}`
    /// governing `G(t - s) = Gamma * exp(-Theta * (t - s))` (`Gamma * Theta + Theta^T * Gamma >= 0`).
    pub resilience_theta: Vec<Vec<T>>,
    /// Liquidation horizon `T > 0`.
    pub horizon: T,
}

/// Closed-form optimal block jumps, constant interior trading rate, and cost operator
/// for [`solve_closed_form_multi_asset_ow`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClosedFormMultiAssetOwReport<T: Real = f64> {
    /// Initial inventory block jump `Delta X_0 = X_{0^+} - X_{0^-}` at `t = 0`.
    pub initial_block_jump: Vec<T>,
    /// Constant interior trading rate `v^*` on `(0, T)` (`dX_t = v^* dt`).
    pub interior_trading_rate: Vec<T>,
    /// Terminal inventory block jump `Delta X_T = X_T - X_{T^-}` at `t = T`
    /// satisfying `Delta X_0 + T * v^* + Delta X_T = -X_0`.
    pub terminal_block_jump: Vec<T>,
    /// Symmetric effective Obizhaeva-Wang cost matrix `M_OW` such that optimal cost
    /// equals `0.5 * X_0^T M_OW X_0`.
    pub effective_cost_matrix: Vec<Vec<T>>,
    /// Exact continuous-time optimal expected execution cost `0.5 * X_0^T M_OW X_0`.
    pub optimal_expected_cost: T,
    /// Smallest eigenvalue of the dissipativity matrix `Gamma * Theta + Theta^T * Gamma`.
    pub min_dissipativity_eigenvalue: f64,
}

/// Specification for Guéant-Lehalle-Fernandez-Tapia (`arXiv:1105.3115`) spectral
/// CARA market making on bounded inventory grid `q in {-Q, ..., Q}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlftSpectralSpec<T: Real = f64> {
    /// Inventory bound `Q >= 1` (`M = 2Q + 1` states `q = -Q, ..., Q`).
    pub max_inventory_q: usize,
    /// Absolute risk aversion `gamma > 0`.
    pub risk_aversion_gamma: T,
    /// Fundamental asset Brownian volatility `sigma > 0`.
    pub volatility_sigma: T,
    /// Baseline Poisson order-arrival intensity `A > 0` (`Lambda(delta) = A * exp(-k * delta)`).
    pub arrival_baseline_a: T,
    /// Exponential fill-intensity decay parameter `k > 0`.
    pub fill_decay_k: T,
    /// Quoting horizon `T > 0`.
    pub horizon: T,
}

/// Exact spectral Cole-Hopf value vector, reservation values, finite-horizon optimal
/// quotes, and stationary infinite-horizon quotes for [`solve_glft_spectral_market_making`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlftSpectralReport<T: Real = f64> {
    /// Inventory grid `[-Q, -Q + 1, ..., Q]` of length `M = 2Q + 1`.
    pub inventories: Vec<i32>,
    /// Exact Cole-Hopf transformed value vector `v(0) = V exp(-mu * T) V^T 1` (`M`).
    pub cole_hopf_v0: Vec<T>,
    /// Dimensionless reservation values `theta_q(0) = (gamma / k) * ln v_q(0)` (`M`).
    pub reservation_values: Vec<T>,
    /// Indifference price offsets `(1 / k) * ln v_q(0)` (`M`).
    pub indifference_price_offsets: Vec<T>,
    /// Optimal ask half-spreads `delta^a_q(0)` for `q = -Q + 1, ..., Q` (length `2Q`),
    /// corresponding to sell transitions `q -> q - 1`.
    pub ask_half_spreads: Vec<T>,
    /// Optimal bid half-spreads `delta^b_q(0)` for `q = -Q, ..., Q - 1` (length `2Q`),
    /// corresponding to buy transitions `q -> q + 1`.
    pub bid_half_spreads: Vec<T>,
    /// Exact infinite-horizon (`T -> inf`) stationary ask half-spreads `delta^{a,inf}_q`
    /// for `q = -Q + 1, ..., Q` (length `2Q`) from the Perron-Frobenius ground state of `H_GLFT`.
    pub infinite_horizon_ask_half_spreads: Vec<T>,
    /// Exact infinite-horizon (`T -> inf`) stationary bid half-spreads `delta^{b,inf}_q`
    /// for `q = -Q, ..., Q - 1` (length `2Q`) from the Perron-Frobenius ground state of `H_GLFT`.
    pub infinite_horizon_bid_half_spreads: Vec<T>,
    /// GLFT Proposition 4 unbounded-inventory harmonic-oscillator closed-form ask approximation
    /// for `q = -Q + 1, ..., Q` (length `2Q`).
    pub closed_form_asymptotic_ask_half_spreads: Vec<T>,
    /// GLFT Proposition 4 unbounded-inventory harmonic-oscillator closed-form bid approximation
    /// for `q = -Q, ..., Q - 1` (length `2Q`).
    pub closed_form_asymptotic_bid_half_spreads: Vec<T>,
    /// Ascending eigenvalues `mu_0 < mu_1 < ... < mu_{M-1}` of `H_GLFT`.
    pub generator_eigenvalues: Vec<f64>,
}

impl<T: Real> GlftSpectralReport<T> {
    /// Optimal ask half-spread `delta^a_q(0)` at inventory `q` (`None` at `q = -Q` or `|q| > Q`).
    pub fn ask_half_spread_at(&self, q: i32) -> Option<T> {
        let q_max = (self.inventories.len() / 2) as i32;
        if q <= -q_max || q > q_max {
            None
        } else {
            Some(self.ask_half_spreads[(q + q_max - 1) as usize])
        }
    }

    /// Optimal bid half-spread `delta^b_q(0)` at inventory `q` (`None` at `q = +Q` or `|q| > Q`).
    pub fn bid_half_spread_at(&self, q: i32) -> Option<T> {
        let q_max = (self.inventories.len() / 2) as i32;
        if q < -q_max || q >= q_max {
            None
        } else {
            Some(self.bid_half_spreads[(q + q_max) as usize])
        }
    }

    /// Stationary infinite-horizon ask half-spread `delta^{a,inf}_q` at inventory `q`.
    pub fn infinite_horizon_ask_at(&self, q: i32) -> Option<T> {
        let q_max = (self.inventories.len() / 2) as i32;
        if q <= -q_max || q > q_max {
            None
        } else {
            Some(self.infinite_horizon_ask_half_spreads[(q + q_max - 1) as usize])
        }
    }

    /// Stationary infinite-horizon bid half-spread `delta^{b,inf}_q` at inventory `q`.
    pub fn infinite_horizon_bid_at(&self, q: i32) -> Option<T> {
        let q_max = (self.inventories.len() / 2) as i32;
        if q < -q_max || q >= q_max {
            None
        } else {
            Some(self.infinite_horizon_bid_half_spreads[(q + q_max) as usize])
        }
    }
}

// ============================================================================
// Smooth small-argument analytical special functions (AD-safe up to 2nd order)
// ============================================================================

/// Evaluates `phi_1(x) = (1 - exp(-x)) / x = sum_{n=0}^inf (-x)^n / (n + 1)!`.
#[inline]
fn exp_decay_phi1<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let mut coeffs = [0.0_f64; 17];
        let mut coeff = 1.0_f64;
        coeffs[0] = 1.0;
        for (n, slot) in coeffs.iter_mut().enumerate().skip(1) {
            coeff *= -1.0 / (n + 1) as f64;
            *slot = coeff;
        }
        let mut p = T::zero();
        for &c in coeffs.iter().rev() {
            p = p * x + c;
        }
        p
    } else {
        -(-x).exp_m1() / x
    }
}

/// Evaluates `phi_0(x) = (x - 1 + exp(-x)) / x^2 = sum_{n=0}^inf (-x)^n / (n + 2)!`.
#[inline]
fn exp_double_integral_phi0<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let mut coeffs = [0.0_f64; 17];
        let mut coeff = 0.5_f64;
        coeffs[0] = coeff;
        for (n, slot) in coeffs.iter_mut().enumerate().skip(1) {
            coeff *= -1.0 / (n + 2) as f64;
            *slot = coeff;
        }
        let mut p = T::zero();
        for &c in coeffs.iter().rev() {
            p = p * x + c;
        }
        p
    } else {
        (x + (-x).exp_m1()) / (x * x)
    }
}

/// Evaluates `psi_2(x) = int_0^1 u * exp(-x * u) du = (1 - (1 + x) exp(-x)) / x^2
/// = sum_{n=0}^inf (-1)^n (n + 1) / (n + 2)! * x^n`.
#[inline]
fn exp_moment_psi2<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let mut coeffs = [0.0_f64; 17];
        let mut fact = 2.0_f64; // (n + 2)!
        for (n, slot) in coeffs.iter_mut().enumerate() {
            if n > 0 {
                fact *= (n + 2) as f64;
            }
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            *slot = sign * (n + 1) as f64 / fact;
        }
        let mut p = T::zero();
        for &c in coeffs.iter().rev() {
            p = p * x + c;
        }
        p
    } else {
        let emx = (-x).exp();
        (T::one() - (T::one() + x) * emx) / (x * x)
    }
}

/// Exact double antiderivative `F_2(z; delta, gamma) = int_0^z int_0^w (delta + u)^{-gamma} du dw`
/// for `delta > 0, z >= 0, gamma > 0`, smooth across `gamma = 1` and `gamma = 2`.
#[inline]
fn regularized_power_law_f2<T: Real>(z: T, delta: T, gamma: T) -> T {
    if z.val() == 0.0 && !z.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let a = T::one() - gamma;
    let b = T::from_f64(2.0) - gamma;
    if a.val().abs() <= 1e-4 {
        // Near gamma = 1 (a = 1 - gamma ~ 0, b = 1 + a ~ 1):
        let log_ratio = (z / delta).ln_1p();
        let al = a * log_ratio;
        let mut series = T::zero();
        let mut coeffs = [0.0_f64; 15];
        let mut inv_fact = 0.5_f64; // 1 / 2!
        coeffs[0] = inv_fact;
        for (n, slot) in coeffs.iter_mut().enumerate().skip(1) {
            inv_fact /= (n + 2) as f64;
            *slot = inv_fact;
        }
        for &c in coeffs.iter().rev() {
            series = series * al + c;
        }
        let dz = delta + z;
        delta.pow(a) / b * (dz * log_ratio - z + dz * log_ratio * al * series)
    } else if b.val().abs() <= 1e-4 {
        // Near gamma = 2 (b = 2 - gamma ~ 0, a = b - 1 ~ -1):
        let log_ratio = (z / delta).ln_1p();
        let bl = b * log_ratio;
        let mut coeffs = [0.0_f64; 15];
        let mut inv_fact = 1.0_f64;
        coeffs[0] = inv_fact;
        for (n, slot) in coeffs.iter_mut().enumerate().skip(1) {
            inv_fact /= (n + 1) as f64;
            *slot = inv_fact;
        }
        let mut series = T::zero();
        for &c in coeffs.iter().rev() {
            series = series * bl + c;
        }
        delta.pow(b) / a * (log_ratio * series - z / delta)
    } else {
        let dz = delta + z;
        (dz.pow(b) - delta.pow(b)) / (a * b) - delta.pow(a) * z / a
    }
}

// ============================================================================
// Validation & Linear-System IFT Lifting Helpers
// ============================================================================

fn check_matrix_finite_and_square<T: Real>(
    mat: &[Vec<T>],
    d: usize,
) -> Result<(), PropagatorExecutionError> {
    if mat.iter().flatten().any(|x| !x.all_lanes_finite()) {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }
    if mat.len() != d || mat.iter().any(|row| row.len() != d) {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    Ok(())
}

/// Solves a dense linear system `A(theta) Z*(theta) = B(theta)` for multiple right-hand-side
/// columns (`rhs_cols[col][row]`) using a single `f64` LU factorization (`O(M^3)`), then
/// lifts exact first- and second-order sensitivities (`Dual`, `Dual2`, `TapeVar`) via
/// linear-system IFT (`A_0 dot{z} = dot{b} - dot{A} z_0`,
/// `A_0 ddot{z} = ddot{b} - 2 dot{A} dot{z} - ddot{A} z_0`) without running `Dual2` inside LU.
fn solve_linear_system_multi_rhs_ift<T: Real>(
    a: &[Vec<T>],
    rhs_cols: &[Vec<T>],
) -> Result<Vec<Vec<T>>, PropagatorExecutionError> {
    if rhs_cols.is_empty() {
        return Ok(Vec::new());
    }
    let m = a.len();
    if m == 0 || a.iter().any(|row| row.len() != m) || rhs_cols.iter().any(|col| col.len() != m) {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    if a.iter()
        .flatten()
        .chain(rhs_cols.iter().flatten())
        .any(|x| !x.all_lanes_finite())
    {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }

    let mut a0 = DMatrix::<f64>::zeros(m, m);
    let mut a_inf = 0.0_f64;
    for i in 0..m {
        let mut row_sum = 0.0_f64;
        for j in 0..m {
            let v = a[i][j].val();
            a0[(i, j)] = v;
            row_sum += v.abs();
        }
        a_inf = a_inf.max(row_sum);
    }

    let lu = a0.clone().lu();
    let has_ad_a = a.iter().flatten().any(|x| x.has_nonzero_derivative_lanes());
    let any_ad = has_ad_a
        || rhs_cols
            .iter()
            .flatten()
            .any(|x| x.has_nonzero_derivative_lanes());

    let inv_a0 = if any_ad {
        let inv = lu
            .try_inverse()
            .ok_or(PropagatorExecutionError::LinearSolveFailed)?;
        if inv.iter().any(|v| !v.is_finite()) {
            return Err(PropagatorExecutionError::LinearSolveFailed);
        }
        Some(inv)
    } else {
        None
    };

    let mut results = Vec::with_capacity(rhs_cols.len());
    for b in rhs_cols {
        let mut b0 = DVector::<f64>::zeros(m);
        let mut b_inf = 0.0_f64;
        for i in 0..m {
            let v = b[i].val();
            b0[i] = v;
            b_inf = b_inf.max(v.abs());
        }

        let z0 = if b_inf == 0.0 {
            DVector::<f64>::zeros(m)
        } else {
            let sol = lu
                .solve(&b0)
                .ok_or(PropagatorExecutionError::LinearSolveFailed)?;
            if sol.iter().any(|v| !v.is_finite()) {
                return Err(PropagatorExecutionError::LinearSolveFailed);
            }
            let z_inf = sol.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let res = &a0 * &sol - &b0;
            let res_inf = res.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if !res_inf.is_finite() || res_inf > 1e-7 * (a_inf * z_inf + b_inf + 1.0) {
                return Err(PropagatorExecutionError::LinearSolveFailed);
            }
            sol
        };

        let col_has_ad = has_ad_a || b.iter().any(|x| x.has_nonzero_derivative_lanes());
        if !col_has_ad {
            results.push(z0.iter().map(|&v| T::from_f64(v)).collect());
            continue;
        }
        let inv = inv_a0.as_ref().expect("inverse precomputed when any_ad");

        let mut r1_hat = vec![T::zero(); m];
        for i in 0..m {
            let mut acc = b[i];
            for j in 0..m {
                let z0_j = z0[j];
                if z0_j != 0.0 {
                    acc -= a[i][j] * z0_j;
                }
            }
            r1_hat[i] = acc - acc.val();
        }

        let mut delta1 = vec![T::zero(); m];
        for i in 0..m {
            let mut acc = T::zero();
            for k in 0..m {
                let w = inv[(i, k)];
                if w != 0.0 {
                    acc += r1_hat[k] * w;
                }
            }
            delta1[i] = acc;
        }

        if !T::needs_second_order() {
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                let zi = T::from_f64(z0[i]) + delta1[i];
                if !zi.all_lanes_finite() {
                    return Err(PropagatorExecutionError::LinearSolveFailed);
                }
                out.push(zi);
            }
            results.push(out);
            continue;
        }

        let mut r_tot = r1_hat;
        if has_ad_a {
            for k in 0..m {
                let mut cross = T::zero();
                for j in 0..m {
                    let da_kj = a[k][j] - a0[(k, j)];
                    if da_kj.has_nonzero_derivative_lanes()
                        && delta1[j].has_nonzero_derivative_lanes()
                    {
                        cross -= da_kj * delta1[j];
                    }
                }
                r_tot[k] += cross;
            }
        }

        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            let mut corr = T::zero();
            for k in 0..m {
                let w = inv[(i, k)];
                if w != 0.0 {
                    corr += r_tot[k] * w;
                }
            }
            let zi = T::from_f64(z0[i]) + corr;
            if !zi.all_lanes_finite() {
                return Err(PropagatorExecutionError::LinearSolveFailed);
            }
            out.push(zi);
        }
        results.push(out);
    }

    Ok(results)
}

#[inline]
fn solve_linear_system_ift<T: Real>(
    a: &[Vec<T>],
    b: &[T],
) -> Result<Vec<T>, PropagatorExecutionError> {
    let mut cols = solve_linear_system_multi_rhs_ift(a, &[b.to_vec()])?;
    Ok(cols.pop().expect("single RHS solution"))
}

// ============================================================================
// Deliverable 1.2: Multi-Asset Cross-Impact Volterra Propagator (arXiv:2403.10273)
// ============================================================================

fn kernel_dimension_and_validate<T: Real>(
    kernel: &PropagatorKernelSpec<T>,
) -> Result<usize, PropagatorExecutionError> {
    match kernel {
        PropagatorKernelSpec::ExponentialMatrix {
            cross_impact,
            resilience_rate,
        } => {
            if !resilience_rate.all_lanes_finite() {
                return Err(PropagatorExecutionError::NonFiniteParameter);
            }
            let d = cross_impact.len();
            if d == 0 || resilience_rate.val() < 0.0 {
                return Err(PropagatorExecutionError::InvalidInput);
            }
            check_matrix_finite_and_square(cross_impact, d)?;
            Ok(d)
        }
        PropagatorKernelSpec::PowerLawFactorized {
            cross_impact_spd,
            gamma,
        } => {
            if !gamma.all_lanes_finite() {
                return Err(PropagatorExecutionError::NonFiniteParameter);
            }
            let d = cross_impact_spd.len();
            let g = gamma.val();
            if d == 0 || g <= 0.0 || g >= 1.0 {
                return Err(PropagatorExecutionError::InvalidInput);
            }
            check_matrix_finite_and_square(cross_impact_spd, d)?;
            Ok(d)
        }
        PropagatorKernelSpec::RegularizedPowerLaw {
            cross_impact_spd,
            gamma,
            shift_delta,
        } => {
            if !gamma.all_lanes_finite() || !shift_delta.all_lanes_finite() {
                return Err(PropagatorExecutionError::NonFiniteParameter);
            }
            let d = cross_impact_spd.len();
            if d == 0 || gamma.val() <= 0.0 || shift_delta.val() <= 0.0 {
                return Err(PropagatorExecutionError::InvalidInput);
            }
            check_matrix_finite_and_square(cross_impact_spd, d)?;
            Ok(d)
        }
        PropagatorKernelSpec::MultiExponentialSum { modes } => {
            if modes.is_empty() {
                return Err(PropagatorExecutionError::InvalidInput);
            }
            let d = modes[0].0.len();
            if d == 0 {
                return Err(PropagatorExecutionError::InvalidInput);
            }
            for (c_m, beta_m) in modes {
                if !beta_m.all_lanes_finite() {
                    return Err(PropagatorExecutionError::NonFiniteParameter);
                }
                if beta_m.val() < 0.0 {
                    return Err(PropagatorExecutionError::InvalidInput);
                }
                check_matrix_finite_and_square(c_m, d)?;
            }
            Ok(d)
        }
    }
}

/// Computes the exact cell-averaged Nyström causal impact Toeplitz blocks
/// `\bar{G}_m = (1 / dt) * int_{t_m}^{t_{m+1}} int_0^{min(t, dt)} G(t - s) ds dt`
/// for lags `m = 0, 1, ..., num_steps - 1` (`dt = horizon / num_steps`).
pub fn build_nystrom_propagator_blocks<T: Real>(
    kernel: &PropagatorKernelSpec<T>,
    horizon: T,
    num_steps: usize,
) -> Result<Vec<Vec<Vec<T>>>, PropagatorExecutionError> {
    if !horizon.all_lanes_finite() {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }
    if num_steps == 0 || horizon.val() <= 0.0 {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    let d = kernel_dimension_and_validate(kernel)?;
    let dt = horizon / T::from_f64(num_steps as f64);

    let mut blocks = vec![vec![vec![T::zero(); d]; d]; num_steps];

    let accumulate_exp_mode = |blocks: &mut [Vec<Vec<T>>], c_mat: &[Vec<T>], beta: T| {
        let x = beta * dt;
        let w0 = dt * exp_double_integral_phi0(x);
        let phi1 = exp_decay_phi1(x);
        let w_base = dt * phi1 * phi1;
        for r in 0..d {
            for c in 0..d {
                blocks[0][r][c] += c_mat[r][c] * w0;
            }
        }
        for (m, block_m) in blocks.iter_mut().enumerate().skip(1) {
            let decay = (-beta * dt * (m - 1) as f64).exp();
            let wm = w_base * decay;
            for r in 0..d {
                for c in 0..d {
                    block_m[r][c] += c_mat[r][c] * wm;
                }
            }
        }
    };

    match kernel {
        PropagatorKernelSpec::ExponentialMatrix {
            cross_impact,
            resilience_rate,
        } => {
            accumulate_exp_mode(&mut blocks, cross_impact, *resilience_rate);
        }
        PropagatorKernelSpec::MultiExponentialSum { modes } => {
            for (c_m, beta_m) in modes {
                accumulate_exp_mode(&mut blocks, c_m, *beta_m);
            }
        }
        PropagatorKernelSpec::PowerLawFactorized {
            cross_impact_spd,
            gamma,
        } => {
            let g = *gamma;
            let one_m_g = T::one() - g;
            let two_m_g = T::from_f64(2.0) - g;
            let base_scale = dt.pow(one_m_g) / (one_m_g * two_m_g);
            for r in 0..d {
                for c in 0..d {
                    blocks[0][r][c] = cross_impact_spd[r][c] * base_scale;
                }
            }
            for (m, block_m) in blocks.iter_mut().enumerate().skip(1) {
                let mp1 = T::from_f64((m + 1) as f64).pow(two_m_g);
                let m0 = T::from_f64(m as f64).pow(two_m_g);
                let mm1 = if m == 1 {
                    T::zero()
                } else {
                    T::from_f64((m - 1) as f64).pow(two_m_g)
                };
                let wm = base_scale * (mp1 - m0 * 2.0 + mm1);
                for r in 0..d {
                    for c in 0..d {
                        block_m[r][c] = cross_impact_spd[r][c] * wm;
                    }
                }
            }
        }
        PropagatorKernelSpec::RegularizedPowerLaw {
            cross_impact_spd,
            gamma,
            shift_delta,
        } => {
            let g = *gamma;
            let delta = *shift_delta;
            let inv_dt = T::one() / dt;
            // Precompute F_2(k * dt; delta, gamma) for k = 0..=num_steps.
            let mut f2_grid = Vec::with_capacity(num_steps + 1);
            f2_grid.push(T::zero());
            for k in 1..=num_steps {
                f2_grid.push(regularized_power_law_f2(dt * k as f64, delta, g));
            }
            let w0 = f2_grid[1] * inv_dt;
            for r in 0..d {
                for c in 0..d {
                    blocks[0][r][c] = cross_impact_spd[r][c] * w0;
                }
            }
            for m in 1..num_steps {
                let wm = (f2_grid[m + 1] - f2_grid[m] * 2.0 + f2_grid[m - 1]) * inv_dt;
                for r in 0..d {
                    for c in 0..d {
                        blocks[m][r][c] = cross_impact_spd[r][c] * wm;
                    }
                }
            }
        }
    }

    Ok(blocks)
}

fn assemble_symmetrized_impact_f64<T: Real>(
    blocks: &[Vec<Vec<T>>],
    temporary_impact: &[Vec<T>],
    dt_val: f64,
) -> DMatrix<f64> {
    let n = blocks.len();
    let d = temporary_impact.len();
    let nd = n * d;
    let mut h_sym = DMatrix::<f64>::zeros(nd, nd);
    for k in 0..n {
        for j in 0..=k {
            let blk = &blocks[k - j];
            for r in 0..d {
                for c in 0..d {
                    let row = k * d + r;
                    let col = j * d + c;
                    if k == j {
                        let temp_sym =
                            0.5 * (temporary_impact[r][c].val() + temporary_impact[c][r].val());
                        let g0_sym = 0.5 * (blk[r][c].val() + blk[c][r].val());
                        let v = (g0_sym + temp_sym) * dt_val;
                        h_sym[(row, col)] = v;
                    } else {
                        let v = 0.5 * blk[r][c].val() * dt_val;
                        h_sym[(row, col)] += v;
                        h_sym[(col, row)] += v;
                    }
                }
            }
        }
    }
    h_sym
}

/// Huberman-Stanzl / Gatheral no-price-manipulation gate: verifies that the symmetrized
/// `Nd x Nd` discrete impact cost operator
/// `H_impact = 0.5 * dt * (\bar{G} + \bar{G}^T) + diag(Lambda_temp_sym) * dt`
/// is strictly positive definite, returning its smallest eigenvalue `lambda_min > 0` or
/// `Err(PropagatorExecutionError::PriceManipulationAdmissible { min_symmetric_eigenvalue })`.
pub fn verify_no_price_manipulation_spd<T: Real>(
    kernel: &PropagatorKernelSpec<T>,
    temporary_impact: &[Vec<T>],
    horizon: T,
    num_steps: usize,
) -> Result<f64, PropagatorExecutionError> {
    TapeScope::rollback_on_err(|| {
        let d = kernel_dimension_and_validate(kernel)?;
        check_matrix_finite_and_square(temporary_impact, d)?;
        let blocks = build_nystrom_propagator_blocks(kernel, horizon, num_steps)?;
        let dt_val = horizon.val() / num_steps as f64;
        let h_sym = assemble_symmetrized_impact_f64(&blocks, temporary_impact, dt_val);
        let eig = SymmetricEigen::new(h_sym);
        let min_eig = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if !min_eig.is_finite() {
            return Err(PropagatorExecutionError::LinearSolveFailed);
        }
        if min_eig <= 0.0 {
            return Err(PropagatorExecutionError::PriceManipulationAdmissible {
                min_symmetric_eigenvalue: min_eig,
            });
        }
        Ok(min_eig)
    })
}

/// Solves the multi-asset Volterra cross-impact optimal execution problem with optional
/// Ornstein-Uhlenbeck stochastic drift projection and exact first-/second-order IFT AD.
pub fn solve_multi_asset_propagator_execution<T: Real>(
    spec: &MultiAssetPropagatorSpec<T>,
) -> Result<MultiAssetPropagatorReport<T>, PropagatorExecutionError> {
    TapeScope::rollback_on_err(|| solve_multi_asset_propagator_execution_inner(spec))
}

fn solve_multi_asset_propagator_execution_inner<T: Real>(
    spec: &MultiAssetPropagatorSpec<T>,
) -> Result<MultiAssetPropagatorReport<T>, PropagatorExecutionError> {
    if spec.initial_inventory.iter().any(|x| !x.all_lanes_finite())
        || !spec.horizon.all_lanes_finite()
        || !spec.risk_aversion_phi.all_lanes_finite()
    {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }
    if let TerminalExecutionTarget::SoftTerminalPenalty { penalty_rho } = spec.terminal_target
        && !penalty_rho.all_lanes_finite()
    {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }
    if let Some(alpha) = &spec.alpha_signal
        && (!alpha.mean_reversion_rate.all_lanes_finite()
            || alpha.initial_alpha.iter().any(|x| !x.all_lanes_finite())
            || alpha.alpha_volatility.iter().any(|x| !x.all_lanes_finite()))
    {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }

    let d = spec.initial_inventory.len();
    let n = spec.num_steps;
    if d == 0 || n == 0 || spec.horizon.val() <= 0.0 || spec.risk_aversion_phi.val() < 0.0 {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    let d_ker = kernel_dimension_and_validate(&spec.kernel)?;
    if d_ker != d {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    check_matrix_finite_and_square(&spec.temporary_impact, d)?;
    check_matrix_finite_and_square(&spec.covariance, d)?;

    if let TerminalExecutionTarget::SoftTerminalPenalty { penalty_rho } = spec.terminal_target
        && penalty_rho.val() < 0.0
    {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    if let Some(alpha) = &spec.alpha_signal
        && (alpha.initial_alpha.len() != d
            || alpha.alpha_volatility.len() != d
            || alpha.mean_reversion_rate.val() < 0.0
            || alpha.alpha_volatility.iter().any(|v| v.val() < 0.0))
    {
        return Err(PropagatorExecutionError::InvalidInput);
    }

    // Validate running risk matrix Q_risk = 0.5 * phi * (Sigma + Sigma^T) is PSD.
    let phi_val = spec.risk_aversion_phi.val();
    if phi_val > 0.0 {
        let mut q0 = DMatrix::<f64>::zeros(d, d);
        let mut scale = 0.0_f64;
        for r in 0..d {
            for c in 0..d {
                let v = 0.5 * phi_val * (spec.covariance[r][c].val() + spec.covariance[c][r].val());
                q0[(r, c)] = v;
                scale = scale.max(v.abs());
            }
        }
        let min_q = SymmetricEigen::new(q0)
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if min_q < -1e-11 * scale.max(1.0) {
            return Err(PropagatorExecutionError::InvalidInput);
        }
    }

    // Build exact cell-averaged Nyström Toeplitz blocks and verify Huberman-Stanzl SPD gate.
    let blocks = build_nystrom_propagator_blocks(&spec.kernel, spec.horizon, n)?;
    let dt = spec.horizon / T::from_f64(n as f64);
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    let h_sym_f64 = assemble_symmetrized_impact_f64(&blocks, &spec.temporary_impact, dt.val());
    let min_impact_eig = SymmetricEigen::new(h_sym_f64)
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !min_impact_eig.is_finite() {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }
    if min_impact_eig <= 0.0 {
        return Err(PropagatorExecutionError::PriceManipulationAdmissible {
            min_symmetric_eigenvalue: min_impact_eig,
        });
    }

    // Symmetrized Q_risk = 0.5 * phi * (Sigma + Sigma^T) and Lambda_temp_sym in T.
    let half = T::from_f64(0.5);
    let mut q_risk = vec![vec![T::zero(); d]; d];
    let mut temp_sym = vec![vec![T::zero(); d]; d];
    for r in 0..d {
        for c in 0..d {
            q_risk[r][c] =
                half * spec.risk_aversion_phi * (spec.covariance[r][c] + spec.covariance[c][r]);
            temp_sym[r][c] = half * (spec.temporary_impact[r][c] + spec.temporary_impact[c][r]);
        }
    }

    let nd = n * d;
    let is_exact_liquidation = matches!(
        spec.terminal_target,
        TerminalExecutionTarget::ExactFullLiquidation
    );
    let sys_dim = if is_exact_liquidation { nd + d } else { nd };
    let mut kkt = vec![vec![T::zero(); sys_dim]; sys_dim];
    let mut rhs_base = vec![T::zero(); sys_dim];

    // 1. Impact Hessian contribution: M_impact = 0.5 * dt * (\bar{G} + \bar{G}^T) + dt * diag(temp_sym).
    for k in 0..n {
        for j in 0..=k {
            let blk = &blocks[k - j];
            for r in 0..d {
                for c in 0..d {
                    let row = k * d + r;
                    let col = j * d + c;
                    if k == j {
                        let g0_sym = half * (blk[r][c] + blk[c][r]);
                        kkt[row][col] += (g0_sym + temp_sym[r][c]) * dt;
                    } else {
                        let v = half * blk[r][c] * dt;
                        kkt[row][col] += v;
                        kkt[col][row] += v;
                    }
                }
            }
        }
    }

    // 2. Exact piecewise-linear inventory risk contribution: int_0^T X(t)^T Q_risk X(t) dt.
    let q_risk_x0: Vec<T> = (0..d)
        .map(|r| {
            let mut s = T::zero();
            for c in 0..d {
                s += q_risk[r][c] * spec.initial_inventory[c];
            }
            s
        })
        .collect();

    for i in 0..n {
        let lin_weight = dt2 * (n as f64 - i as f64 - 0.5);
        for r in 0..d {
            rhs_base[i * d + r] += q_risk_x0[r] * lin_weight;
        }
        for j in 0..n {
            let tau_ij = if i == j {
                dt3 * (n as f64 - i as f64 - 2.0 / 3.0)
            } else {
                dt3 * (n as f64 - i.max(j) as f64 - 0.5)
            };
            for r in 0..d {
                for c in 0..d {
                    kkt[i * d + r][j * d + c] += q_risk[r][c] * tau_ij;
                }
            }
        }
    }

    // 3. Terminal execution constraint (exact Lagrange multiplier or soft penalty).
    match spec.terminal_target {
        TerminalExecutionTarget::ExactFullLiquidation => {
            for k in 0..n {
                for r in 0..d {
                    kkt[k * d + r][nd + r] = dt;
                    kkt[nd + r][k * d + r] = dt;
                }
            }
            rhs_base[nd..nd + d].copy_from_slice(&spec.initial_inventory);
        }
        TerminalExecutionTarget::SoftTerminalPenalty { penalty_rho } => {
            let rho_dt2 = penalty_rho * dt2;
            let rho_dt = penalty_rho * dt;
            for r in 0..d {
                let rhs_add = rho_dt * spec.initial_inventory[r];
                for i in 0..n {
                    rhs_base[i * d + r] += rhs_add;
                    for j in 0..n {
                        kkt[i * d + r][j * d + r] += rho_dt2;
                    }
                }
            }
        }
    }

    // 4. Solve baseline deterministic KKT system and optional OU forward alpha feedback
    //    together in a single f64 LU factorization, decomposing z_total = z_base + delta_z_alpha
    //    so zero-alpha reduction and odd symmetry in alpha_0 hold free of subtraction rounding.
    let mut alpha_c_weights = vec![T::zero(); n];
    let mut initial_alpha_velocity_gain = vec![vec![T::zero(); d]; d];
    let (z_base, delta_z_alpha) = if let Some(alpha) = &spec.alpha_signal {
        let kappa = alpha.mean_reversion_rate;
        let psi2_kdt = exp_moment_psi2(kappa * dt);
        for (j, slot) in alpha_c_weights.iter_mut().enumerate() {
            let tj = dt * j as f64;
            let tj1 = dt * (j + 1) as f64;
            let rem = spec.horizon - tj1;
            let self_cell = (-kappa * tj).exp() * dt2 * psi2_kdt;
            let future_cells = (-kappa * tj1).exp() * dt * rem * exp_decay_phi1(kappa * rem);
            *slot = self_cell + future_cells;
        }

        let mut rhs_cols = Vec::with_capacity(d + 2);
        rhs_cols.push(rhs_base);
        for col_a in 0..d {
            let mut rhs_unit = vec![T::zero(); sys_dim];
            for j in 0..n {
                rhs_unit[j * d + col_a] = -half * alpha_c_weights[j];
            }
            rhs_cols.push(rhs_unit);
        }
        let mut rhs_delta = vec![T::zero(); sys_dim];
        for j in 0..n {
            let w = half * alpha_c_weights[j];
            for r in 0..d {
                rhs_delta[j * d + r] = -w * alpha.initial_alpha[r];
            }
        }
        rhs_cols.push(rhs_delta);

        let solved = solve_linear_system_multi_rhs_ift(&kkt, &rhs_cols)?;
        for col_a in 0..d {
            let du_col = &solved[1 + col_a];
            for row_a in 0..d {
                initial_alpha_velocity_gain[row_a][col_a] = -du_col[row_a];
            }
        }
        (solved[0].clone(), solved[1 + d].clone())
    } else {
        let z_b = solve_linear_system_ift(&kkt, &rhs_base)?;
        (z_b, vec![T::zero(); sys_dim])
    };

    let z_total: Vec<T> = z_base
        .iter()
        .zip(&delta_z_alpha)
        .map(|(&zb, &dz)| zb + dz)
        .collect();

    // Extract trajectories and exact cost components.
    let mut times = Vec::with_capacity(n + 1);
    for k in 0..=n {
        times.push(dt * k as f64);
    }

    let mut trading_rates = vec![vec![T::zero(); d]; n];
    let mut position_velocities = vec![vec![T::zero(); d]; n];
    let mut trade_quantities = vec![vec![T::zero(); d]; n];
    let mut baseline_deterministic_rates = vec![vec![T::zero(); d]; n];
    let mut alpha_tilt_rates = vec![vec![T::zero(); d]; n];
    let mut inventory_trajectory = Vec::with_capacity(n + 1);
    inventory_trajectory.push(spec.initial_inventory.clone());

    for k in 0..n {
        let mut next_inv = inventory_trajectory[k].clone();
        for r in 0..d {
            let uk = z_total[k * d + r];
            let uk_base = z_base[k * d + r];
            let qk = uk * dt;
            trading_rates[k][r] = uk;
            position_velocities[k][r] = -uk;
            trade_quantities[k][r] = qk;
            baseline_deterministic_rates[k][r] = uk_base;
            alpha_tilt_rates[k][r] = delta_z_alpha[k * d + r];
            next_inv[r] -= qk;
        }
        inventory_trajectory.push(next_inv);
    }

    let terminal_lagrange_multiplier = if is_exact_liquidation {
        Some(z_total[nd..nd + d].to_vec())
    } else {
        None
    };

    // Exact causal impact cost: dt * sum_k u_k^T (sum_{j<=k} \bar{G}_{k-j} u_j + temp_sym u_k).
    let mut expected_impact_cost = T::zero();
    for k in 0..n {
        for r in 0..d {
            let mut avg_impact_r = T::zero();
            for j in 0..=k {
                let blk = &blocks[k - j];
                for c in 0..d {
                    avg_impact_r += blk[r][c] * trading_rates[j][c];
                }
            }
            for c in 0..d {
                avg_impact_r += temp_sym[r][c] * trading_rates[k][c];
            }
            expected_impact_cost += dt * trading_rates[k][r] * avg_impact_r;
        }
    }

    // Exact Simpson quadrature for piecewise-linear X(t) in int_0^T X(t)^T Q_risk X(t) dt.
    let mut expected_risk_cost = T::zero();
    let dt_over_3 = dt / 3.0;
    for k in 0..n {
        let xk = &inventory_trajectory[k];
        let xk1 = &inventory_trajectory[k + 1];
        for r in 0..d {
            for c in 0..d {
                let q_rc = q_risk[r][c];
                let quad =
                    xk[r] * xk[c] + half * (xk[r] * xk1[c] + xk1[r] * xk[c]) + xk1[r] * xk1[c];
                expected_risk_cost += dt_over_3 * q_rc * quad;
            }
        }
    }

    let expected_terminal_penalty_cost = match spec.terminal_target {
        TerminalExecutionTarget::ExactFullLiquidation => T::zero(),
        TerminalExecutionTarget::SoftTerminalPenalty { penalty_rho } => {
            let xt = &inventory_trajectory[n];
            let mut norm_sq = T::zero();
            for &x_r in xt {
                norm_sq += x_r * x_r;
            }
            penalty_rho * norm_sq
        }
    };

    // Exact conditional alpha PnL: int_0^T X(t)^T E_0[alpha_t] dt
    // = X_0^T (int_0^T exp(-kappa t) dt) alpha_0 - sum_j c_j u_j^T alpha_0.
    let expected_alpha_pnl = if let Some(alpha) = &spec.alpha_signal {
        let kappa = alpha.mean_reversion_rate;
        let int_decay = spec.horizon * exp_decay_phi1(kappa * spec.horizon);
        let mut pnl = T::zero();
        for r in 0..d {
            pnl += spec.initial_inventory[r] * alpha.initial_alpha[r] * int_decay;
        }
        for j in 0..n {
            let mut dot_u_alpha = T::zero();
            for r in 0..d {
                dot_u_alpha += trading_rates[j][r] * alpha.initial_alpha[r];
            }
            pnl -= alpha_c_weights[j] * dot_u_alpha;
        }
        pnl
    } else {
        T::zero()
    };

    let total_objective_cost =
        expected_impact_cost + expected_risk_cost + expected_terminal_penalty_cost
            - expected_alpha_pnl;

    let report = MultiAssetPropagatorReport {
        times,
        trading_rates,
        position_velocities,
        trade_quantities,
        inventory_trajectory,
        baseline_deterministic_rates,
        alpha_tilt_rates,
        initial_alpha_velocity_gain,
        terminal_lagrange_multiplier,
        expected_impact_cost,
        expected_risk_cost,
        expected_terminal_penalty_cost,
        expected_alpha_pnl,
        total_objective_cost,
        min_symmetric_impact_eigenvalue: min_impact_eig,
    };
    let all_finite = report.times.iter().all(|x| x.all_lanes_finite())
        && report
            .trading_rates
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .position_velocities
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .trade_quantities
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .inventory_trajectory
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .baseline_deterministic_rates
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .alpha_tilt_rates
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .initial_alpha_velocity_gain
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report
            .terminal_lagrange_multiplier
            .as_ref()
            .is_none_or(|v| v.iter().all(|x| x.all_lanes_finite()))
        && report.expected_impact_cost.all_lanes_finite()
        && report.expected_risk_cost.all_lanes_finite()
        && report.expected_terminal_penalty_cost.all_lanes_finite()
        && report.expected_alpha_pnl.all_lanes_finite()
        && report.total_objective_cost.all_lanes_finite();
    if !all_finite {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }

    Ok(report)
}

// ============================================================================
// Deliverable 1.3: Closed-Form Non-Diagonal Multi-Asset Obizhaeva-Wang (arXiv:2503.05594)
// ============================================================================

/// Solves the Ackermann, Kruse & Urusov (`arXiv:2503.05594`, Cor. 3.11 & Ex. 3.12)
/// continuous-time multi-asset Obizhaeva-Wang optimal liquidation problem in closed form
/// for symmetric SPD cross-impact `Gamma` and general (possibly non-diagonal, asymmetric)
/// matrix resilience `Theta` satisfying `Gamma * Theta + Theta^T * Gamma >= 0`.
pub fn solve_closed_form_multi_asset_ow<T: Real>(
    spec: &ClosedFormMultiAssetOwSpec<T>,
) -> Result<ClosedFormMultiAssetOwReport<T>, PropagatorExecutionError> {
    TapeScope::rollback_on_err(|| solve_closed_form_multi_asset_ow_inner(spec))
}

fn solve_closed_form_multi_asset_ow_inner<T: Real>(
    spec: &ClosedFormMultiAssetOwSpec<T>,
) -> Result<ClosedFormMultiAssetOwReport<T>, PropagatorExecutionError> {
    if spec.initial_inventory.iter().any(|x| !x.all_lanes_finite())
        || !spec.horizon.all_lanes_finite()
    {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }
    let d = spec.initial_inventory.len();
    if d == 0 || spec.horizon.val() <= 0.0 {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    check_matrix_finite_and_square(&spec.cross_impact_gamma, d)?;
    check_matrix_finite_and_square(&spec.resilience_theta, d)?;

    // Validate Gamma is symmetric and strictly positive definite.
    let mut gamma0 = DMatrix::<f64>::zeros(d, d);
    let mut gamma_scale = 0.0_f64;
    for r in 0..d {
        for c in 0..d {
            let v = spec.cross_impact_gamma[r][c].val();
            gamma0[(r, c)] = v;
            gamma_scale = gamma_scale.max(v.abs());
        }
    }
    for r in 0..d {
        for c in (r + 1)..d {
            if (gamma0[(r, c)] - gamma0[(c, r)]).abs() > 1e-10 * gamma_scale.max(1.0) {
                return Err(PropagatorExecutionError::InvalidInput);
            }
        }
    }
    let gamma_sym0 = 0.5 * (&gamma0 + gamma0.transpose());
    let min_gamma_eig = SymmetricEigen::new(gamma_sym0.clone())
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !min_gamma_eig.is_finite() || min_gamma_eig <= 0.0 {
        return Err(PropagatorExecutionError::InvalidInput);
    }

    // Verify dissipativity gate: D_diss = Gamma * Theta + Theta^T * Gamma >= 0.
    let mut theta0 = DMatrix::<f64>::zeros(d, d);
    let mut theta_scale = 0.0_f64;
    for r in 0..d {
        for c in 0..d {
            let v = spec.resilience_theta[r][c].val();
            theta0[(r, c)] = v;
            theta_scale = theta_scale.max(v.abs());
        }
    }
    let gt0 = &gamma_sym0 * &theta0;
    let diss0 = &gt0 + gt0.transpose();
    let diss_sym0 = 0.5 * (&diss0 + diss0.transpose());
    let min_diss_eig = SymmetricEigen::new(diss_sym0)
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !min_diss_eig.is_finite() {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }
    let diss_tol = 1e-12 * (gamma_scale * theta_scale).max(1e-16);
    if min_diss_eig < -diss_tol {
        return Err(PropagatorExecutionError::NonDissipativeCrossImpact);
    }

    // Symmetrize Gamma in AD domain.
    let half = T::from_f64(0.5);
    let mut gamma = vec![vec![T::zero(); d]; d];
    for r in 0..d {
        for c in 0..d {
            gamma[r][c] = half * (spec.cross_impact_gamma[r][c] + spec.cross_impact_gamma[c][r]);
        }
    }
    let theta = &spec.resilience_theta;
    let horizon = spec.horizon;

    // Assemble Gamma * Theta and Theta^T * Gamma in T.
    let mut gt = vec![vec![T::zero(); d]; d];
    let mut ttg = vec![vec![T::zero(); d]; d];
    for r in 0..d {
        for c in 0..d {
            let mut sum_gt = T::zero();
            let mut sum_ttg = T::zero();
            for k in 0..d {
                sum_gt += gamma[r][k] * theta[k][c];
                sum_ttg += theta[k][r] * gamma[k][c];
            }
            gt[r][c] = sum_gt;
            ttg[r][c] = sum_ttg;
        }
    }

    // Check if Gamma * Theta == Theta^T * Gamma (symmetric resilience in Gamma-metric)
    // vs general asymmetric dissipative resilience:
    // - When min_diss_eig > diss_tol (strictly dissipative, symmetric or asymmetric!),
    //   the exact Ackermann-Kruse-Urusov 2d x 2d boundary-block system
    //     [ Gamma*Theta + Theta^T*Gamma,   -Theta^T*Gamma ] [ Delta X_0 ] = [  0   ]
    //     [        T * Theta,                    I_d      ] [    D_T    ]   [ -X_0 ]
    //   has strictly SPD Schur complement S_AKU = Gamma*Theta + Theta^T*Gamma + T * Theta^T*Gamma*Theta,
    //   giving M_OW = Gamma - T * Gamma * Theta * S_AKU^{-1} * Theta^T * Gamma
    //   and Delta X_0 = -S_AKU^{-1} * Theta^T * Gamma * X_0.
    // - In the degenerate boundary case where Theta has zero modes (min_diss_eig <= diss_tol)
    //   and Gamma*Theta == Theta^T*Gamma, (2*I + T*Theta) remains invertible even at Theta = 0.
    let mut max_asym = 0.0_f64;
    for r in 0..d {
        for c in 0..d {
            max_asym = max_asym.max((gt0[(r, c)] - gt0[(c, r)]).abs());
        }
    }
    let use_symmetric_degenerate_branch =
        min_diss_eig <= diss_tol && max_asym <= 1e-11 * (gamma_scale * theta_scale).max(1.0);

    let mut effective_cost_matrix = vec![vec![T::zero(); d]; d];
    let initial_block_jump: Vec<T>;
    let terminal_block_jump: Vec<T>;

    if use_symmetric_degenerate_branch {
        // (2 I_d + T Theta) * W = I_d  =>  Delta X_0 = Delta X_T = -W * X_0,  M_OW = 2 * Gamma * W.
        let mut two_plus_t_theta = vec![vec![T::zero(); d]; d];
        for r in 0..d {
            for c in 0..d {
                two_plus_t_theta[r][c] =
                    theta[r][c] * horizon + if r == c { T::from_f64(2.0) } else { T::zero() };
            }
        }
        let mut w_cols = vec![vec![T::zero(); d]; d];
        for col in 0..d {
            let mut e_col = vec![T::zero(); d];
            e_col[col] = T::one();
            let w_col = solve_linear_system_ift(&two_plus_t_theta, &e_col)?;
            for row in 0..d {
                w_cols[row][col] = w_col[row];
            }
        }
        let mut dx0 = vec![T::zero(); d];
        for r in 0..d {
            let mut s = T::zero();
            for c in 0..d {
                s -= w_cols[r][c] * spec.initial_inventory[c];
            }
            dx0[r] = s;
        }
        for r in 0..d {
            for c in 0..d {
                let mut m_rc = T::zero();
                for k in 0..d {
                    m_rc += gamma[r][k] * w_cols[k][c];
                }
                effective_cost_matrix[r][c] = m_rc * 2.0;
            }
        }
        terminal_block_jump = dx0.clone();
        initial_block_jump = dx0;
    } else {
        // Exact Ackermann-Kruse-Urusov Corollary 3.11 2d x 2d boundary-block linear system
        // solved column-by-column against unit basis vectors of X_0 so we recover both
        // (Delta X_0, D_T) and the exact symmetric cost operator M_OW = -Gamma * (d D_T / d X_0).
        let mut sys_2d = vec![vec![T::zero(); 2 * d]; 2 * d];
        for r in 0..d {
            for c in 0..d {
                sys_2d[r][c] = gt[r][c] + ttg[r][c];
                sys_2d[r][d + c] = -ttg[r][c];
                sys_2d[d + r][c] = horizon * theta[r][c];
            }
            sys_2d[d + r][d + r] = T::one();
        }

        // Solve for each basis vector e_col of X_0 to build M_OW, and solve directly for X_0.
        let mut dt_sensitivity = vec![vec![T::zero(); d]; d];
        for col in 0..d {
            let mut rhs_col = vec![T::zero(); 2 * d];
            rhs_col[d + col] = -T::one();
            let sol_col = solve_linear_system_ift(&sys_2d, &rhs_col)?;
            for row in 0..d {
                dt_sensitivity[row][col] = sol_col[d + row];
            }
        }
        for r in 0..d {
            for c in 0..d {
                let mut m_rc = T::zero();
                for k in 0..d {
                    m_rc -= gamma[r][k] * dt_sensitivity[k][c];
                }
                effective_cost_matrix[r][c] = m_rc;
            }
        }
        // Symmetrize M_OW against tiny rounding asymmetry.
        let raw_m = effective_cost_matrix.clone();
        for r in 0..d {
            for c in 0..d {
                effective_cost_matrix[r][c] = half * (raw_m[r][c] + raw_m[c][r]);
            }
        }

        let mut rhs_x0 = vec![T::zero(); 2 * d];
        for r in 0..d {
            rhs_x0[d + r] = -spec.initial_inventory[r];
        }
        let sol_x0 = solve_linear_system_ift(&sys_2d, &rhs_x0)?;
        initial_block_jump = sol_x0[..d].to_vec();
        let d_terminal = &sol_x0[d..2 * d];
        terminal_block_jump = (0..d)
            .map(|r| d_terminal[r] - initial_block_jump[r])
            .collect();
    }

    // Constant interior trading rate v^* = Theta * Delta X_0 on (0, T).
    let mut interior_trading_rate = vec![T::zero(); d];
    for r in 0..d {
        let mut acc = T::zero();
        for c in 0..d {
            acc += theta[r][c] * initial_block_jump[c];
        }
        interior_trading_rate[r] = acc;
    }

    // Optimal expected cost = 0.5 * X_0^T * M_OW * X_0.
    let mut optimal_expected_cost = T::zero();
    for r in 0..d {
        for c in 0..d {
            optimal_expected_cost +=
                spec.initial_inventory[r] * effective_cost_matrix[r][c] * spec.initial_inventory[c];
        }
    }
    optimal_expected_cost *= half;

    let report = ClosedFormMultiAssetOwReport {
        initial_block_jump,
        interior_trading_rate,
        terminal_block_jump,
        effective_cost_matrix,
        optimal_expected_cost,
        min_dissipativity_eigenvalue: min_diss_eig,
    };
    let all_finite = report
        .initial_block_jump
        .iter()
        .all(|x| x.all_lanes_finite())
        && report
            .interior_trading_rate
            .iter()
            .all(|x| x.all_lanes_finite())
        && report
            .terminal_block_jump
            .iter()
            .all(|x| x.all_lanes_finite())
        && report
            .effective_cost_matrix
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        && report.optimal_expected_cost.all_lanes_finite();
    if !all_finite {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }

    Ok(report)
}

// ============================================================================
// Deliverable 1.4: Spectral Guéant-Lehalle-Fernandez-Tapia Market Making (arXiv:1105.3115)
// ============================================================================

/// Implicit Wilkinson-shift QL eigensolver (`tql2`) for a real symmetric tridiagonal
/// matrix with main diagonal `diag` (`n`) and off-diagonal `off` (`n - 1`), running in
/// `O(n^2)` operations and returning ascending eigenvalues `mu_0 <= ... <= mu_{n-1}`
/// and orthonormal column eigenvectors `V` (`V[row][col]`).
fn symmetric_tridiagonal_eigen(
    diag: &[f64],
    off: &[f64],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), PropagatorExecutionError> {
    let n = diag.len();
    if n == 0 || off.len() + 1 != n {
        return Err(PropagatorExecutionError::InvalidInput);
    }
    let mut d = diag.to_vec();
    let mut e = Vec::with_capacity(n);
    e.extend_from_slice(off);
    e.push(0.0);

    let mut z = vec![vec![0.0_f64; n]; n];
    for (i, row) in z.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = n - 1;
            for idx in l..(n - 1) {
                let scale = d[idx].abs() + d[idx + 1].abs();
                if e[idx].abs() <= f64::EPSILON * scale {
                    m = idx;
                    break;
                }
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 64 {
                return Err(PropagatorExecutionError::LinearSolveFailed);
            }

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            let denom = if g >= 0.0 { g + r } else { g - r };
            g = d[m] - d[l] + e[l] / denom;

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut underflow_abort = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow_abort = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for z_row in &mut z {
                    let f_zk = z_row[i + 1];
                    z_row[i + 1] = s * z_row[i] + c * f_zk;
                    z_row[i] = c * z_row[i] - s * f_zk;
                }
            }
            if underflow_abort {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    if d.iter().any(|x| !x.is_finite()) || z.iter().flatten().any(|x| !x.is_finite()) {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }

    // Sort eigenvalues ascending and canonicalize column sign so sum_r V[r][col] >= 0.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));

    let sorted_d: Vec<f64> = order.iter().map(|&idx| d[idx]).collect();
    let mut sorted_v = vec![vec![0.0_f64; n]; n];
    for (new_col, &old_col) in order.iter().enumerate() {
        let col_sum: f64 = (0..n).map(|r| z[r][old_col]).sum();
        let sign = if col_sum < 0.0 { -1.0 } else { 1.0 };
        for r in 0..n {
            sorted_v[r][new_col] = sign * z[r][old_col];
        }
    }

    Ok((sorted_d, sorted_v))
}

/// First divided difference `g[x, y]` of `g(u) = exp(-u)` without cancellation.
#[inline]
fn exp_neg_div_diff1(x: f64, y: f64) -> f64 {
    let diff = x - y;
    if diff.abs() <= 1e-4 {
        -(-y).exp() * exp_decay_phi1(diff)
    } else {
        ((-x).exp() - (-y).exp()) / diff
    }
}

/// Symmetric second divided difference `g[x, y, z]` of `g(u) = exp(-u)`, free of
/// catastrophic cancellation across coincident or near-coincident eigenvalues.
#[inline]
fn exp_neg_div_diff2(x: f64, y: f64, z: f64) -> f64 {
    let mut pts = [x, y, z];
    pts.sort_by(f64::total_cmp);
    let [x0, x1, x2] = pts;
    if x2 - x0 <= 0.05 {
        let m = (x0 + x1 + x2) / 3.0;
        let dx = x0 - m;
        let dy = x1 - m;
        let dz = x2 - m;
        // Complete homogeneous symmetric polynomials h_r(dx, dy, dz) for r = 0..=14:
        // g[x0, x1, x2] = exp(-m) * sum_{r=0}^inf (-1)^r * h_r(dx, dy, dz) / (r + 2)!.
        let mut a = 1.0_f64;
        let mut b = 1.0_f64;
        let mut c = 1.0_f64;
        let mut inv_fact = 0.5_f64; // 1 / 2!
        let mut sum = inv_fact; // r = 0: h_0 = 1
        for r in 1..=14 {
            a *= dx;
            b = b * dy + a;
            c = c * dz + b;
            inv_fact /= (r + 2) as f64;
            let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * c * inv_fact;
        }
        (-m).exp() * sum
    } else {
        (exp_neg_div_diff1(x1, x2) - exp_neg_div_diff1(x0, x1)) / (x2 - x0)
    }
}

/// Solves Guéant-Lehalle-Fernandez-Tapia (`arXiv:1105.3115`) optimal market making on
/// `q in {-Q, ..., Q}` via exact `O(M^2)` symmetric tridiagonal Cole-Hopf diagonalization
/// and analytical Loewner / Daletskii-Krein / Rayleigh-Schrödinger AD sensitivity lifting.
pub fn solve_glft_spectral_market_making<T: Real>(
    spec: &GlftSpectralSpec<T>,
) -> Result<GlftSpectralReport<T>, PropagatorExecutionError> {
    TapeScope::rollback_on_err(|| solve_glft_spectral_market_making_inner(spec))
}

fn solve_glft_spectral_market_making_inner<T: Real>(
    spec: &GlftSpectralSpec<T>,
) -> Result<GlftSpectralReport<T>, PropagatorExecutionError> {
    let params = [
        spec.risk_aversion_gamma,
        spec.volatility_sigma,
        spec.arrival_baseline_a,
        spec.fill_decay_k,
        spec.horizon,
    ];
    if params.iter().any(|x| !x.all_lanes_finite()) {
        return Err(PropagatorExecutionError::NonFiniteParameter);
    }
    let q_max = spec.max_inventory_q;
    if q_max == 0 || params.iter().any(|x| x.val() <= 0.0) {
        return Err(PropagatorExecutionError::InvalidInput);
    }

    let gamma = spec.risk_aversion_gamma;
    let sigma = spec.volatility_sigma;
    let arrival_a = spec.arrival_baseline_a;
    let k = spec.fill_decay_k;
    let horizon = spec.horizon;

    // Cole-Hopf generator parameters:
    // alpha = 0.5 * k * gamma * sigma^2
    // beta  = A * (1 + gamma / k)^{-(1 + k / gamma)}
    let alpha = T::from_f64(0.5) * k * gamma * sigma * sigma;
    let ratio_gk = gamma / k;
    let log_one_plus_gk = ratio_gk.ln_1p();
    let base_spread_term = log_one_plus_gk / gamma;
    let beta = arrival_a * (-(T::one() + k / gamma) * log_one_plus_gk).exp();

    // Dimensionless scaled parameters tilde_alpha = T * alpha, tilde_beta = T * beta
    // so B(tilde_alpha, tilde_beta) = tilde_alpha * D_quad - tilde_beta * A_off.
    let tilde_alpha = horizon * alpha;
    let tilde_beta = horizon * beta;
    if !alpha.all_lanes_finite()
        || !beta.all_lanes_finite()
        || !base_spread_term.all_lanes_finite()
        || !tilde_alpha.all_lanes_finite()
        || !tilde_beta.all_lanes_finite()
        || beta.val() <= 0.0
    {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }

    let m = 2 * q_max + 1;
    let q_i32 = q_max as i32;
    let inventories: Vec<i32> = (-q_i32..=q_i32).collect();
    let q_sq: Vec<f64> = inventories
        .iter()
        .map(|&q| (q as f64) * (q as f64))
        .collect();

    // Diagonalize H_GLFT = alpha_0 * D_quad - beta_0 * A_off in O(M^2) f64,
    // and enforce exact centrosymmetric parity (V_{M-1-r, j} = +/- V_{r, j})
    // guaranteed by reflection invariance q <-> -q of H_GLFT.
    let alpha0 = alpha.val();
    let beta0 = beta.val();
    let t0 = horizon.val();
    let diag_h: Vec<f64> = q_sq.iter().map(|&q2| alpha0 * q2).collect();
    let off_h = vec![-beta0; m - 1];
    let (mu_eigs, mut v_mat) = symmetric_tridiagonal_eigen(&diag_h, &off_h)?;
    for col in 0..m {
        let mut even_norm2 = 0.0_f64;
        let mut odd_norm2 = 0.0_f64;
        for r in 0..m {
            let vr = v_mat[r][col];
            let v_ref = v_mat[m - 1 - r][col];
            let e_part = 0.5 * (vr + v_ref);
            let o_part = 0.5 * (vr - v_ref);
            even_norm2 += e_part * e_part;
            odd_norm2 += o_part * o_part;
        }
        if even_norm2 >= odd_norm2 {
            let norm = even_norm2.sqrt().max(f64::MIN_POSITIVE);
            let mut sum = 0.0_f64;
            let mut col_vals = vec![0.0_f64; m];
            for r in 0..=q_max {
                let sym = 0.5 * (v_mat[r][col] + v_mat[m - 1 - r][col]) / norm;
                col_vals[r] = sym;
                col_vals[m - 1 - r] = sym;
            }
            for &x in &col_vals {
                sum += x;
            }
            let sign = if sum < 0.0 { -1.0 } else { 1.0 };
            for r in 0..m {
                v_mat[r][col] = sign * col_vals[r];
            }
        } else {
            let norm = odd_norm2.sqrt().max(f64::MIN_POSITIVE);
            for r in 0..q_max {
                let asym = 0.5 * (v_mat[r][col] - v_mat[m - 1 - r][col]) / norm;
                v_mat[r][col] = asym;
                v_mat[m - 1 - r][col] = -asym;
            }
            v_mat[q_max][col] = 0.0;
        }
    }

    // Polish the Perron-Frobenius ground-state eigenvector (col = 0) via one M-matrix
    // tridiagonal inverse-iteration step (H_GLFT - (mu_0 - shift) * I) w = |v_0| so
    // boundary amplitudes remain strictly positive with full relative accuracy for large Q.
    {
        let shift = 1e-12 * (mu_eigs[0].abs() + beta0).max(1.0);
        let mu_shifted = mu_eigs[0] - shift;
        let mut c_prime = vec![0.0_f64; m];
        let mut w = vec![0.0_f64; m];
        let mut denom = (diag_h[0] - mu_shifted).max(f64::MIN_POSITIVE);
        c_prime[0] = -beta0 / denom;
        w[0] = v_mat[0][0].abs().max(f64::MIN_POSITIVE) / denom;
        for i in 1..m {
            denom = (diag_h[i] - mu_shifted + beta0 * c_prime[i - 1]).max(f64::MIN_POSITIVE);
            if i + 1 < m {
                c_prime[i] = -beta0 / denom;
            }
            let rhs_i = v_mat[i][0].abs().max(f64::MIN_POSITIVE);
            w[i] = (rhs_i + beta0 * w[i - 1]) / denom;
        }
        for i in (0..(m - 1)).rev() {
            w[i] -= c_prime[i] * w[i + 1];
        }
        for r in 0..=q_max {
            let sym = 0.5 * (w[r] + w[m - 1 - r]);
            w[r] = sym;
            w[m - 1 - r] = sym;
        }
        let norm = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
        for r in 0..m {
            v_mat[r][0] = w[r] / norm;
        }
        for col in 1..m {
            let dot: f64 = v_mat.iter().map(|row| row[0] * row[col]).sum();
            if dot != 0.0 {
                let mut col_norm2 = 0.0_f64;
                for row in &mut v_mat {
                    row[col] -= dot * row[0];
                    col_norm2 += row[col] * row[col];
                }
                let inv_c = 1.0 / col_norm2.sqrt().max(f64::MIN_POSITIVE);
                for row in &mut v_mat {
                    row[col] *= inv_c;
                }
            }
        }
    }

    // Eigenvalues of B_0 = T_0 * H_GLFT are lambda_i = T_0 * mu_i, with identical V.
    // Factor out lam_min = min_i(mu_i * T_0) so exp(-(lam_i - lam_min)) in (0, 1] never overflows
    // even on long horizons (e.g., 10-minute horizons where -lam_min > 700).
    let lam: Vec<f64> = mu_eigs.iter().map(|&mu| mu * t0).collect();
    if lam.iter().any(|x| !x.is_finite()) {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }
    let lam_min = lam.iter().copied().fold(f64::INFINITY, f64::min);
    let shifted_lam: Vec<f64> = lam.iter().map(|&l| l - lam_min).collect();
    let exp_neg_shifted: Vec<f64> = shifted_lam.iter().map(|&l| (-l).exp()).collect();

    // u = V^T * 1 and s0_f64 = V * diag(exp(-(lam - lam_min))) * u = exp(lam_min) * v(0).
    let mut u_ones = vec![0.0_f64; m];
    for (col, u_c) in u_ones.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for row in &v_mat {
            s += row[col];
        }
        *u_c = s;
    }

    let mut s0_f64 = vec![0.0_f64; m];
    for r in 0..m {
        let mut s = 0.0_f64;
        for i in 0..m {
            s += v_mat[r][i] * exp_neg_shifted[i] * u_ones[i];
        }
        if !s.is_finite() || s <= 0.0 {
            return Err(PropagatorExecutionError::LinearSolveFailed);
        }
        s0_f64[r] = s;
    }

    const MAX_RAW_COLE_HOPF_EXP: f64 = 500.0;
    let scale_exp = -lam_min;
    let raw_scale_safe = scale_exp.abs() <= MAX_RAW_COLE_HOPF_EXP && {
        let sf = scale_exp.exp();
        sf.is_finite() && s0_f64.iter().all(|&s| (s * sf).is_finite() && s * sf > 0.0)
    };

    let need_ad_v0 = T::needs_second_order()
        || tilde_alpha.has_nonzero_derivative_lanes()
        || tilde_beta.has_nonzero_derivative_lanes();

    let (scaled_v0, lam0_term_opt): (Vec<T>, Option<Jet2Term<2>>) = if !need_ad_v0 {
        (s0_f64.iter().map(|&s| T::from_f64(s)).collect(), None)
    } else {
        // Transform basis directions X_1 = D_quad and X_2 = -A_off into eigenbasis:
        // tilde_X_a = V^T * X_a * V (a = 0, 1).
        let mut x1_eig = vec![vec![0.0_f64; m]; m];
        let mut x2_eig = vec![vec![0.0_f64; m]; m];
        for i in 0..m {
            for j in i..m {
                let mut s1 = 0.0_f64;
                for r in 0..m {
                    s1 += v_mat[r][i] * q_sq[r] * v_mat[r][j];
                }
                x1_eig[i][j] = s1;
                x1_eig[j][i] = s1;

                let mut s2 = 0.0_f64;
                for r in 0..(m - 1) {
                    s2 -= v_mat[r][i] * v_mat[r + 1][j] + v_mat[r + 1][i] * v_mat[r][j];
                }
                x2_eig[i][j] = s2;
                x2_eig[j][i] = s2;
            }
        }

        // First-order Loewner matrix for shifted exp: L^{(1)}_{ij} = g[shifted_lam_i, shifted_lam_j].
        let mut l1 = vec![vec![0.0_f64; m]; m];
        for i in 0..m {
            l1[i][i] = -exp_neg_shifted[i];
            for j in (i + 1)..m {
                let v = exp_neg_div_diff1(shifted_lam[i], shifted_lam[j]);
                l1[i][j] = v;
                l1[j][i] = v;
            }
        }

        let apply_d1 = |x_eig: &[Vec<f64>]| -> Vec<f64> {
            let mut w = vec![0.0_f64; m];
            for i in 0..m {
                let mut s = 0.0_f64;
                for j in 0..m {
                    s += l1[i][j] * x_eig[i][j] * u_ones[j];
                }
                w[i] = s;
            }
            let mut out = vec![0.0_f64; m];
            for r in 0..m {
                let mut s = 0.0_f64;
                for i in 0..m {
                    s += v_mat[r][i] * w[i];
                }
                out[r] = s;
            }
            out
        };

        let ds_da = apply_d1(&x1_eig);
        let ds_db = apply_d1(&x2_eig);

        let (d2s_aa, d2s_ab, d2s_bb) = if T::needs_second_order() {
            // Daletskii-Krein second-order divided differences g[shifted_lam_i, shifted_lam_k, shifted_lam_j].
            let apply_d2 = |xa: &[Vec<f64>], xb: &[Vec<f64>]| -> Vec<f64> {
                let mut w = vec![0.0_f64; m];
                for i in 0..m {
                    let mut s_i = 0.0_f64;
                    for j in 0..m {
                        let u_j = u_ones[j];
                        if u_j == 0.0 {
                            continue;
                        }
                        let mut sum_k = 0.0_f64;
                        for k_idx in 0..m {
                            let sym_prod =
                                xa[i][k_idx] * xb[k_idx][j] + xb[i][k_idx] * xa[k_idx][j];
                            if sym_prod != 0.0 {
                                sum_k += exp_neg_div_diff2(
                                    shifted_lam[i],
                                    shifted_lam[k_idx],
                                    shifted_lam[j],
                                ) * sym_prod;
                            }
                        }
                        s_i += sum_k * u_j;
                    }
                    w[i] = s_i;
                }
                let mut out = vec![0.0_f64; m];
                for r in 0..m {
                    let mut s = 0.0_f64;
                    for i in 0..m {
                        s += v_mat[r][i] * w[i];
                    }
                    out[r] = s;
                }
                out
            };
            (
                apply_d2(&x1_eig, &x1_eig),
                apply_d2(&x1_eig, &x2_eig),
                apply_d2(&x2_eig, &x2_eig),
            )
        } else {
            (vec![0.0; m], vec![0.0; m], vec![0.0; m])
        };

        // 1st- and 2nd-order Rayleigh-Schrödinger jet of ground-state eigenvalue
        // lam_0(tilde_alpha, tilde_beta) so ground-state-normalized cole_hopf_v0
        // differentiates exp(lam_0(theta)) * v_q(theta) rather than freezing lam_min.
        let i0 = shifted_lam.iter().position(|&s| s == 0.0).unwrap_or(0);
        let dlam0_da = x1_eig[i0][i0];
        let dlam0_db = x2_eig[i0][i0];
        let (d2lam0_aa, d2lam0_ab, d2lam0_bb) = if T::needs_second_order() {
            let gap_tol = 1e-12 * (1.0 + lam_min.abs());
            let mut haa = 0.0_f64;
            let mut hab = 0.0_f64;
            let mut hbb = 0.0_f64;
            for j in 0..m {
                if j == i0 || shifted_lam[j] <= gap_tol {
                    continue;
                }
                let inv_neg_gap = -1.0 / shifted_lam[j];
                let x1_0j = x1_eig[i0][j];
                let x2_0j = x2_eig[i0][j];
                haa += 2.0 * x1_0j * x1_0j * inv_neg_gap;
                hab += 2.0 * x1_0j * x2_0j * inv_neg_gap;
                hbb += 2.0 * x2_0j * x2_0j * inv_neg_gap;
            }
            (haa, hab, hbb)
        } else {
            (0.0, 0.0, 0.0)
        };
        let lam0_term = Jet2Term {
            grad: [
                ScaledJetCoeff::from_f64(dlam0_da),
                ScaledJetCoeff::from_f64(dlam0_db),
            ],
            hess: [
                [
                    ScaledJetCoeff::from_f64(d2lam0_aa),
                    ScaledJetCoeff::from_f64(d2lam0_ab),
                ],
                [
                    ScaledJetCoeff::from_f64(d2lam0_ab),
                    ScaledJetCoeff::from_f64(d2lam0_bb),
                ],
            ],
        };

        let inputs_2 = [tilde_alpha, tilde_beta];
        let lifted = (0..m)
            .map(|r| {
                let term = Jet2Term {
                    grad: [
                        ScaledJetCoeff::from_f64(ds_da[r]),
                        ScaledJetCoeff::from_f64(ds_db[r]),
                    ],
                    hess: [
                        [
                            ScaledJetCoeff::from_f64(d2s_aa[r]),
                            ScaledJetCoeff::from_f64(d2s_ab[r]),
                        ],
                        [
                            ScaledJetCoeff::from_f64(d2s_ab[r]),
                            ScaledJetCoeff::from_f64(d2s_bb[r]),
                        ],
                    ],
                };
                T::lift_jet2(&inputs_2, s0_f64[r], &term)
            })
            .collect();
        (lifted, Some(lam0_term))
    };

    // Recover exact log Cole-Hopf value ln v_q(0) = -lam_min + ln s_q(0) without overflow,
    // plus unscaled cole_hopf_v0 on short/moderate horizons (falling back to ground-state
    // normalized exp(lam_0(theta)) * v_q(0) using a pure primal predicate so f64 and AD
    // types always share identical primal branches).
    let inv_k = T::one() / k;
    let gamma_over_k = gamma * inv_k;
    let neg_lam_min = T::from_f64(-lam_min);
    let mut reservation_values = Vec::with_capacity(m);
    let mut indifference_price_offsets = Vec::with_capacity(m);
    for &sq in &scaled_v0 {
        let ln_vq = neg_lam_min + sq.ln();
        reservation_values.push(gamma_over_k * ln_vq);
        indifference_price_offsets.push(inv_k * ln_vq);
    }
    let cole_hopf_v0: Vec<T> = if raw_scale_safe {
        let scale_factor = (-lam_min).exp();
        scaled_v0.into_iter().map(|sq| sq * scale_factor).collect()
    } else if let Some(lam0_term) = lam0_term_opt {
        let lam0_ad = T::lift_jet2(&[tilde_alpha, tilde_beta], lam_min, &lam0_term);
        let norm_factor = (lam0_ad - T::from_f64(lam_min)).exp();
        scaled_v0.into_iter().map(|sq| sq * norm_factor).collect()
    } else {
        scaled_v0
    };

    let mut ask_half_spreads = Vec::with_capacity(2 * q_max);
    let mut bid_half_spreads = Vec::with_capacity(2 * q_max);
    for idx in 1..m {
        // idx corresponds to q = -Q + idx in {-Q + 1, ..., Q}: sell transition q -> q - 1.
        ask_half_spreads.push(
            base_spread_term + indifference_price_offsets[idx]
                - indifference_price_offsets[idx - 1],
        );
    }
    for idx in 0..(m - 1) {
        // idx corresponds to q = -Q + idx in {-Q, ..., Q - 1}: buy transition q -> q + 1.
        bid_half_spreads.push(
            base_spread_term + indifference_price_offsets[idx]
                - indifference_price_offsets[idx + 1],
        );
    }

    // Lift ground-state Perron-Frobenius eigenvector psi^{(0)}(rho) of K(rho) = rho * D_quad - A_off
    // where rho = alpha / beta, via 1st- and 2nd-order Rayleigh-Schrödinger perturbation theory.
    let rho = alpha / beta;
    let nu_eigs: Vec<f64> = mu_eigs.iter().map(|&mu| mu / beta0).collect();
    if (1..m).any(|j| nu_eigs[j] - nu_eigs[0] <= 1e-14) {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }
    if v_mat.iter().any(|row| row[0] <= 0.0) {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }

    let need_ad_psi = T::needs_second_order() || rho.has_nonzero_derivative_lanes();
    let psi0_lifted: Vec<T> = if !need_ad_psi {
        (0..m).map(|r| T::from_f64(v_mat[r][0])).collect()
    } else {
        // d_tilde[j][l] = (V^T * D_quad * V)[j][l].
        let mut d_col0 = vec![0.0_f64; m];
        for j in 0..m {
            let mut s = 0.0_f64;
            for r in 0..m {
                s += v_mat[r][j] * q_sq[r] * v_mat[r][0];
            }
            d_col0[j] = s;
        }

        let mut dpsi_drho = vec![0.0_f64; m];
        for j in 1..m {
            let coeff = -d_col0[j] / (nu_eigs[j] - nu_eigs[0]);
            for r in 0..m {
                dpsi_drho[r] += coeff * v_mat[r][j];
            }
        }

        let d2psi_drho2 = if T::needs_second_order() {
            let mut d_mat = vec![vec![0.0_f64; m]; m];
            for j in 0..m {
                for l in j..m {
                    let mut s = 0.0_f64;
                    for r in 0..m {
                        s += v_mat[r][j] * q_sq[r] * v_mat[r][l];
                    }
                    d_mat[j][l] = s;
                    d_mat[l][j] = s;
                }
            }
            let mut out = vec![0.0_f64; m];
            let mut norm_corr = 0.0_f64;
            for j in 1..m {
                let gap_j = nu_eigs[j] - nu_eigs[0];
                norm_corr += (d_col0[j] / gap_j) * (d_col0[j] / gap_j);
                let mut sum_l = 0.0_f64;
                for l in 1..m {
                    sum_l += d_mat[j][l] * d_col0[l] / (gap_j * (nu_eigs[l] - nu_eigs[0]));
                }
                let coeff_j = 2.0 * (sum_l - d_col0[0] * d_col0[j] / (gap_j * gap_j));
                for r in 0..m {
                    out[r] += coeff_j * v_mat[r][j];
                }
            }
            for r in 0..m {
                out[r] -= norm_corr * v_mat[r][0];
            }
            out
        } else {
            vec![0.0; m]
        };

        let rho_input = [rho];
        (0..m)
            .map(|r| {
                let term = Jet2Term {
                    grad: [ScaledJetCoeff::from_f64(dpsi_drho[r])],
                    hess: [[ScaledJetCoeff::from_f64(d2psi_drho2[r])]],
                };
                T::lift_jet2(&rho_input, v_mat[r][0], &term)
            })
            .collect()
    };

    let psi0_offsets: Vec<T> = psi0_lifted.iter().map(|&p| inv_k * p.ln()).collect();
    let mut infinite_horizon_ask_half_spreads = Vec::with_capacity(2 * q_max);
    let mut infinite_horizon_bid_half_spreads = Vec::with_capacity(2 * q_max);
    for idx in 1..m {
        infinite_horizon_ask_half_spreads
            .push(base_spread_term + psi0_offsets[idx] - psi0_offsets[idx - 1]);
    }
    for idx in 0..(m - 1) {
        infinite_horizon_bid_half_spreads
            .push(base_spread_term + psi0_offsets[idx] - psi0_offsets[idx + 1]);
    }

    // GLFT Proposition 4 closed-form unbounded-Q harmonic-oscillator continuum quotes:
    // delta^{a,cf}_q = (1/gamma) ln(1 + gamma/k) + ((1 - 2q) / (2k)) * sqrt(alpha / beta),
    // delta^{b,cf}_q = (1/gamma) ln(1 + gamma/k) + ((1 + 2q) / (2k)) * sqrt(alpha / beta).
    let skew_unit = T::from_f64(0.5) * inv_k * rho.sqrt();
    let mut closed_form_asymptotic_ask_half_spreads = Vec::with_capacity(2 * q_max);
    let mut closed_form_asymptotic_bid_half_spreads = Vec::with_capacity(2 * q_max);
    for &q in &inventories[1..m] {
        closed_form_asymptotic_ask_half_spreads
            .push(base_spread_term + skew_unit * (1.0 - 2.0 * q as f64));
    }
    for &q in &inventories[0..(m - 1)] {
        closed_form_asymptotic_bid_half_spreads
            .push(base_spread_term + skew_unit * (1.0 + 2.0 * q as f64));
    }

    let report = GlftSpectralReport {
        inventories,
        cole_hopf_v0,
        reservation_values,
        indifference_price_offsets,
        ask_half_spreads,
        bid_half_spreads,
        infinite_horizon_ask_half_spreads,
        infinite_horizon_bid_half_spreads,
        closed_form_asymptotic_ask_half_spreads,
        closed_form_asymptotic_bid_half_spreads,
        generator_eigenvalues: mu_eigs,
    };
    let all_finite = report.cole_hopf_v0.iter().all(|x| x.all_lanes_finite())
        && report
            .reservation_values
            .iter()
            .all(|x| x.all_lanes_finite())
        && report
            .indifference_price_offsets
            .iter()
            .all(|x| x.all_lanes_finite())
        && report.ask_half_spreads.iter().all(|x| x.all_lanes_finite())
        && report.bid_half_spreads.iter().all(|x| x.all_lanes_finite())
        && report
            .infinite_horizon_ask_half_spreads
            .iter()
            .all(|x| x.all_lanes_finite())
        && report
            .infinite_horizon_bid_half_spreads
            .iter()
            .all(|x| x.all_lanes_finite())
        && report
            .closed_form_asymptotic_ask_half_spreads
            .iter()
            .all(|x| x.all_lanes_finite())
        && report
            .closed_form_asymptotic_bid_half_spreads
            .iter()
            .all(|x| x.all_lanes_finite());
    if !all_finite {
        return Err(PropagatorExecutionError::LinearSolveFailed);
    }

    Ok(report)
}
