//! Non-parametric joint SPX–VIX calibration via dispersion-constrained martingale
//! optimal transport (MOT) and Schrödinger bridges with implicit-function AD.
//!
//! References:
//! - Guyon (2020), *The Joint S&P 500/VIX Smile Calibration Puzzle Solved*, Risk.
//! - Guyon (2024), *Dispersion-Constrained Martingale Schrödinger Problems and the
//!   Exact Joint S&P 500/VIX Smile Calibration Puzzle*, Finance and Stochastics.

mod bridge_solver;
mod lp_and_discretization;

use crate::bass_lv_and_multiperiod_mot::{
    DiscreteMarginal,
    transport_grid::{GridError, MAX_PATHS, PayoffRange, dense_matrix_fits, martingale_step},
};
use bridge_solver::{
    CellBasisF64, build_log_prior_t, lift_and_assemble_bridge_report, solve_reduced_bridge_core,
};
use lp_and_discretization::certify_lp_on_grid;
use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Real, ScaledJetCoeff, TapeScope, forward_start_gap};
use ql_math::scaled_math::log_ratio;
use thiserror::Error;

pub use lp_and_discretization::{
    build_two_regime_spx_vix_marginals, certify_joint_spx_vix_mot_lp,
    discretize_parametric_spx_vix_marginals,
};

const LOG_UNDERFLOW_CUTOFF: f64 = -700.0;

/// Error type for joint SPX–VIX dispersion-constrained MOT and Schrödinger bridge solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum JointSpxVixMotError {
    #[error("invalid joint SPX-VIX MOT input: {0}")]
    InvalidInput(&'static str),
    #[error("SPX marginals violate martingale mean consistency")]
    MartingaleMeanViolation,
    #[error("SPX marginals violate convex order")]
    ConvexOrderViolation,
    #[error("VIX second moment violates CBOE log-contract identity with SPX marginals")]
    VixLogContractMismatch,
    #[error("no feasible dispersion-constrained martingale coupling exists for joint marginals")]
    InfeasibleJointMarginals,
    #[error("non-finite value or derivative lane encountered")]
    NonFinite,
    #[error("solver did not converge within iteration limit")]
    NotConverged,
    #[error("numerical or LP certification failure: {0}")]
    Numerical(&'static str),
}

// ============================================================================
// Public Data Structures
// ============================================================================

/// Three-slice discrete market marginals for SPX($T_1$), VIX($T_1$), and SPX($T_2 = T_1 + \tau$).
///
/// VIX atoms are in annualized volatility units (e.g. `0.20` for 20% VIX), so the
/// conditional CBOE log-contract dispersion target is $v_j^2$:
/// $$\mathbb{E}\!\left[-\frac{2}{\tau}\ln\frac{S_{T_2}}{F_{1\to 2}(S_{T_1})} \;\middle|\; S_{T_1} = s_1^{(i)}, V_{T_1} = v_j\right] = v_j^2,$$
/// where $F_{1\to 2}(s_1) = s_1 \cdot \text{carry\_factor}$.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixMarginals<T: Real = f64> {
    /// Discrete marginal $\mu_1$ of SPX at $T_1$ (strictly positive, strictly increasing support).
    pub spx_t1: DiscreteMarginal<T>,
    /// Discrete marginal $\mu_V$ of VIX at $T_1$ (non-negative, strictly increasing support).
    pub vix_t1: DiscreteMarginal<T>,
    /// Discrete marginal $\mu_2$ of SPX at $T_2 = T_1 + \tau$ (strictly positive, strictly increasing support).
    pub spx_t2: DiscreteMarginal<T>,
    /// VIX horizon $\tau = T_2 - T_1 > 0$ in years (e.g. `30.0 / 365.0`).
    pub tau: T,
    /// Deterministic forward carry factor $e^{(r - q_{\mathrm{div}})\tau} > 0$ (default `1.0` in forward units).
    pub carry_factor: T,
}

impl<T: Real> JointSpxVixMarginals<T> {
    /// Creates three-slice marginals in forward units (`carry_factor = 1.0`).
    pub fn new(
        spx_t1: DiscreteMarginal<T>,
        vix_t1: DiscreteMarginal<T>,
        spx_t2: DiscreteMarginal<T>,
        tau: T,
    ) -> Self {
        Self {
            spx_t1,
            vix_t1,
            spx_t2,
            tau,
            carry_factor: T::one(),
        }
    }

    /// Sets an explicit forward carry factor $c_{\mathrm{carry}} = e^{(r - q_{\mathrm{div}})\tau} > 0$.
    pub fn with_carry_factor(mut self, carry_factor: T) -> Self {
        self.carry_factor = carry_factor;
        self
    }

    /// Sets the carry factor from continuously compounded risk-free rate and dividend yield.
    pub fn with_rates(mut self, risk_free_rate: T, dividend_yield: T) -> Self {
        self.carry_factor = ((risk_free_rate - dividend_yield) * self.tau).exp();
        self
    }

    /// Forward-adjusted SPX($T_1$) atom $F_{1\to 2}(s_1^{(i)}) = s_1^{(i)} \cdot \text{carry\_factor}$.
    #[inline]
    pub fn forward_spx_t1(&self, i: usize) -> T {
        self.spx_t1.support[i] * self.carry_factor
    }

    /// Market VIX second moment $\mathbb{E}_{\mu_V}[V^2]$.
    pub fn vix_second_moment(&self) -> T {
        self.vix_t1
            .support
            .iter()
            .zip(&self.vix_t1.probabilities)
            .fold(T::zero(), |acc, (&v, &q)| acc + q * v * v)
    }

    /// Implied forward log-contract variance $\frac{2}{\tau}(\mathbb{E}_{\mu_1}[\ln F_{1\to 2}(S_1)] - \mathbb{E}_{\mu_2}[\ln S_2])$.
    pub fn log_contract_implied_vix_sq(&self) -> T {
        forward_log_variance(&self.spx_t1, &self.spx_t2, self.carry_factor, self.tau)
    }

    /// Validates all no-arbitrage and joint SPX–VIX feasibility pre-checks.
    pub fn validate(&self) -> Result<JointSpxVixFeasibilitySummary, JointSpxVixMotError> {
        validate_joint_spx_vix_marginals(self)
    }

    fn to_f64(&self) -> JointSpxVixMarginals<f64> {
        JointSpxVixMarginals {
            spx_t1: DiscreteMarginal {
                support: self.spx_t1.support.iter().map(|v| v.val()).collect(),
                probabilities: self.spx_t1.probabilities.iter().map(|v| v.val()).collect(),
            },
            vix_t1: DiscreteMarginal {
                support: self.vix_t1.support.iter().map(|v| v.val()).collect(),
                probabilities: self.vix_t1.probabilities.iter().map(|v| v.val()).collect(),
            },
            spx_t2: DiscreteMarginal {
                support: self.spx_t2.support.iter().map(|v| v.val()).collect(),
                probabilities: self.spx_t2.probabilities.iter().map(|v| v.val()).collect(),
            },
            tau: self.tau.val(),
            carry_factor: self.carry_factor.val(),
        }
    }

    fn all_lanes_finite(&self) -> bool {
        self.tau.all_lanes_finite()
            && self.carry_factor.all_lanes_finite()
            && self
                .spx_t1
                .support
                .iter()
                .chain(&self.spx_t1.probabilities)
                .chain(&self.vix_t1.support)
                .chain(&self.vix_t1.probabilities)
                .chain(&self.spx_t2.support)
                .chain(&self.spx_t2.probabilities)
                .all(Real::all_lanes_finite)
    }

    fn has_nonzero_derivs(&self) -> bool {
        self.tau.has_nonzero_derivative_lanes()
            || self.carry_factor.has_nonzero_derivative_lanes()
            || self
                .spx_t1
                .support
                .iter()
                .chain(&self.spx_t1.probabilities)
                .chain(&self.vix_t1.support)
                .chain(&self.vix_t1.probabilities)
                .chain(&self.spx_t2.support)
                .chain(&self.spx_t2.probabilities)
                .any(Real::has_nonzero_derivative_lanes)
    }
}

/// Diagnostic summary returned by [`validate_joint_spx_vix_marginals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointSpxVixFeasibilitySummary {
    pub forward_mean_spx_t1: f64,
    pub mean_spx_t2: f64,
    pub martingale_mean_mismatch: f64,
    pub min_spx_call_gap: f64,
    pub vix_second_moment: f64,
    pub log_contract_variance: f64,
    pub log_contract_mismatch: f64,
    pub interior_cells: usize,
    pub boundary_face_cells: usize,
    pub infeasible_cells: usize,
}

/// Reference prior measure $\pi_0$ on $\operatorname{supp}(\mu_1) \times \operatorname{supp}(\mu_V) \times \operatorname{supp}(\mu_2)$.
#[derive(Clone, Debug, PartialEq)]
pub enum JointSpxVixPrior<T: Real = f64> {
    /// Independent product prior $\pi_{0,ijk} = p_i q_j r_k$.
    Product,
    /// Lognormal transition prior $\pi_{0,ijk} \propto p_i q_j K_{\mathrm{LN}}(s_2^{(k)} \mid F_{1\to 2}(s_1^{(i)}), v_j\sqrt{\tau})$.
    LognormalTransition,
    /// User-supplied flattened prior weights in row-major `(i * NV + j) * N2 + k` order
    /// (strictly positive on active feasible triples; normalized to sum to 1 on active triples).
    Custom(Vec<T>),
}

/// Specification for the dispersion-constrained martingale Schrödinger bridge solver.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixBridgeSpec<T: Real = f64> {
    pub marginals: JointSpxVixMarginals<T>,
    pub prior: JointSpxVixPrior<T>,
    /// Positive entropic regularization parameter $\varepsilon > 0$.
    pub epsilon: T,
    pub max_iterations: usize,
    pub tolerance: f64,
}

// Accumulate contracts and weights before rounding a signed cash result.
fn expectation<T: Real>(terms: impl Iterator<Item = (T, T)>) -> T {
    let one = ScaledJetCoeff::from_f64(1.);
    let terms = terms.map(|(w, x)| (one, [w, x])).collect::<Vec<_>>();
    T::sum_products(&terms)
}

fn plan_value<T: Real>(weights: &[T], values: &[T]) -> T {
    expectation(
        weights
            .iter()
            .copied()
            .zip(values.iter().copied())
            .filter(|(w, _)| w.val() > 0. || w.has_nonzero_derivative_lanes()),
    )
}

/// Exact static cash + linear + vanilla call replication of a discrete potential $u(x_0), \dots, u(x_{N-1})$.
///
/// For every grid atom $x_n$:
/// $$u(x_n) = \text{cash} + \text{linear\_weight}\cdot (x_n - x_0) + \sum_m w_m (x_n - K_m)^+.$$
#[derive(Clone, Debug, PartialEq)]
pub struct StaticVanillaPortfolio<T: Real = f64> {
    pub anchor_strike: T,
    pub cash: T,
    pub linear_weight: T,
    pub call_strikes: Vec<T>,
    pub call_weights: Vec<T>,
}

impl<T: Real> StaticVanillaPortfolio<T> {
    /// Builds the exact piecewise-linear vanilla call decomposition on strictly increasing `strikes`.
    pub fn from_nodal_values(strikes: &[T], values: &[T]) -> Self {
        let n = strikes.len();
        debug_assert_eq!(n, values.len());
        if n == 0 {
            return Self {
                anchor_strike: T::zero(),
                cash: T::zero(),
                linear_weight: T::zero(),
                call_strikes: Vec::new(),
                call_weights: Vec::new(),
            };
        }
        let anchor_strike = strikes[0];
        let cash = values[0];
        if n == 1 {
            return Self {
                anchor_strike,
                cash,
                linear_weight: T::zero(),
                call_strikes: Vec::new(),
                call_weights: Vec::new(),
            };
        }
        let mut slopes = strikes
            .windows(2)
            .zip(values.windows(2))
            .map(|(x, y)| (y[1] - y[0]) / (x[1] - x[0]));
        let linear_weight = slopes.next().unwrap();
        let mut previous = linear_weight;
        let call_weights = slopes
            .map(|slope| {
                let weight = slope - previous;
                previous = slope;
                weight
            })
            .collect();
        let call_strikes = strikes[1..n - 1].to_vec();
        Self {
            anchor_strike,
            cash,
            linear_weight,
            call_strikes,
            call_weights,
        }
    }

    /// Evaluates the static vanilla portfolio at underlying level `x`.
    pub fn evaluate(&self, x: T) -> T {
        let fixed = [
            (T::one(), self.cash),
            (self.linear_weight, x),
            (-self.linear_weight, self.anchor_strike),
        ];
        let calls = self
            .call_strikes
            .iter()
            .zip(&self.call_weights)
            .filter(|(k, _)| x.val() >= k.val())
            .flat_map(|(&k, &w)| [(w, x), (-w, k)]);
        expectation(fixed.into_iter().chain(calls))
    }
}

/// Static vanilla portfolios across all three slices: SPX($T_1$), VIX($T_1$), and SPX($T_2$).
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixVanillaPortfolios<T: Real = f64> {
    pub spx_t1: StaticVanillaPortfolio<T>,
    pub vix_t1: StaticVanillaPortfolio<T>,
    pub spx_t2: StaticVanillaPortfolio<T>,
}

/// Semi-static trading strategy $(u_1, u_V, u_2, \Delta_S, \Delta_V)$ for joint SPX–VIX MOT.
///
/// On every discrete triple $(i, j, k)$, the strategy payoff is:
/// $$H(i, j, k) = u_1(i) + u_V(j) + u_2(k)
///   + \Delta_S(i, j)\bigl(s_2^{(k)} - F_{1\to 2}(s_1^{(i)})\bigr)
///   + \Delta_V(i, j)\!\left(-\frac{2}{\tau}\ln\frac{s_2^{(k)}}{F_{1\to 2}(s_1^{(i)})} - v_j^2\right).$$
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixDualHedge<T: Real = f64> {
    pub static_spx_t1: Vec<T>,
    pub static_vix_t1: Vec<T>,
    pub static_spx_t2: Vec<T>,
    /// Dynamic SPX delta $\Delta_S(i, j)$ in row-major `i * n_vix_t1 + j` order.
    pub dynamic_spx_delta: Vec<T>,
    /// Dynamic log-contract / variance hedge $\Delta_V(i, j)$ in row-major `i * n_vix_t1 + j` order.
    pub dynamic_var_hedge: Vec<T>,
    pub n_spx_t1: usize,
    pub n_vix_t1: usize,
    pub n_spx_t2: usize,
}

impl<T: Real> JointSpxVixDualHedge<T> {
    #[inline]
    pub fn delta_s(&self, i: usize, j: usize) -> T {
        self.dynamic_spx_delta[i * self.n_vix_t1 + j]
    }

    #[inline]
    pub fn delta_v(&self, i: usize, j: usize) -> T {
        self.dynamic_var_hedge[i * self.n_vix_t1 + j]
    }

    fn terminal(topo: &JointSpxVixTopology, static_spx_t2: Vec<T>) -> Self {
        Self {
            static_spx_t1: vec![T::zero(); topo.n1],
            static_vix_t1: vec![T::zero(); topo.nv],
            static_spx_t2,
            dynamic_spx_delta: vec![T::zero(); topo.n1 * topo.nv],
            dynamic_var_hedge: vec![T::zero(); topo.n1 * topo.nv],
            n_spx_t1: topo.n1,
            n_vix_t1: topo.nv,
            n_spx_t2: topo.n2,
        }
    }

    /// Evaluates the full semi-static hedge payoff $H(i, j, k)$ on grid triple `(i, j, k)`.
    pub fn evaluate_triple(
        &self,
        marginals: &JointSpxVixMarginals<T>,
        i: usize,
        j: usize,
        k: usize,
    ) -> T {
        let f_i = marginals.forward_spx_t1(i);
        let s2 = marginals.spx_t2.support[k];
        let v = marginals.vix_t1.support[j];
        let cell = i * self.n_vix_t1 + j;
        let delta = self.dynamic_spx_delta[cell];
        let lambda = self.dynamic_var_hedge[cell];
        let statics = [
            self.static_spx_t1[i],
            self.static_vix_t1[j],
            self.static_spx_t2[k],
        ];
        let tau = marginals.tau;
        let ds = s2 - f_i;
        let ret = -log_ratio(s2, f_i) * (T::from_f64(2.) / tau);
        let dv = ret - v * v;
        let spot_leg = delta * ds;
        let sum = statics[0] + statics[1] + statics[2] + spot_leg + lambda * dv;
        let well_scaled = |x: f64| x.is_finite() && x.abs() <= 1024. * sum.val().abs();
        if sum.all_lanes_finite()
            && statics.iter().all(|x| well_scaled(x.val()))
            && well_scaled(spot_leg.val())
            && well_scaled(lambda.val() * ret.val())
            && well_scaled(lambda.val() * v.val() * v.val())
        {
            return sum;
        }
        // In the physical hedge the spot and log-contract terms can be
        // much larger than the payoff. Preserve the unrounded log and
        // multiply each contract by its position in the same contraction.
        let w = ScaledJetCoeff::from_f64;
        let log = if ds.val().abs() <= 0.125 * f_i.val() {
            ql_math::scaled_math::scaled_ln_1p(w(ds.val()) / f_i.val())
        } else {
            ql_math::scaled_math::scaled_ln(w(s2.val()) / f_i.val())
        };
        let gap = log * (-2.) / tau.val() - w(v.val()) * v.val();
        let risk = if dv.has_nonzero_derivative_lanes() {
            dv - dv.val()
        } else {
            T::zero()
        };
        T::sum_products(&[
            (w(1.), [statics[0], T::one()]),
            (w(1.), [statics[1], T::one()]),
            (w(1.), [statics[2], T::one()]),
            (w(1.), [delta, s2]),
            (w(-1.), [delta, f_i]),
            (gap, [lambda, T::one()]),
            (w(1.), [lambda, risk]),
        ])
    }

    /// Market cost of the static vanilla legs $\mathbb{E}_{\mu_1}\[u_1\] + \mathbb{E}_{\mu_V}\[u_V\] + \mathbb{E}_{\mu_2}\[u_2\]$.
    pub fn static_cost(&self, marginals: &JointSpxVixMarginals<T>) -> T {
        let p = marginals
            .spx_t1
            .probabilities
            .iter()
            .chain(&marginals.vix_t1.probabilities)
            .chain(&marginals.spx_t2.probabilities);
        let x = self
            .static_spx_t1
            .iter()
            .chain(&self.static_vix_t1)
            .chain(&self.static_spx_t2);
        expectation(p.copied().zip(x.copied()))
    }

    fn checked_vanilla_portfolios(
        &self,
        marginals: &JointSpxVixMarginals<T>,
        value_scale: f64,
    ) -> Result<JointSpxVixVanillaPortfolios<T>, JointSpxVixMotError> {
        let p = self.vanilla_portfolios(marginals);
        for (leg, grid, values) in [
            (&p.spx_t1, &marginals.spx_t1, &self.static_spx_t1),
            (&p.vix_t1, &marginals.vix_t1, &self.static_vix_t1),
            (&p.spx_t2, &marginals.spx_t2, &self.static_spx_t2),
        ] {
            if !leg.linear_weight.all_lanes_finite()
                || leg.call_weights.iter().any(|w| !w.all_lanes_finite())
            {
                return Err(JointSpxVixMotError::Numerical(
                    "unrepresentable static hedge weights",
                ));
            }
            // Recompose the published slope changes in a single pass.
            let w = ScaledJetCoeff::from_f64;
            let mut value = w(leg.cash.val());
            let mut slope = w(leg.linear_weight.val());
            let scale = values.iter().map(|x| x.val().abs()).fold(0., f64::max);
            for (i, pair) in grid.support.windows(2).enumerate() {
                if i > 0 {
                    slope = slope + w(leg.call_weights[i - 1].val());
                }
                value = value + slope * (w(pair[1].val()) - w(pair[0].val()));
                let target = values[i + 1].val();
                let tol = if target == 0. && value_scale == 0. {
                    scale * 1e-10
                } else {
                    target.abs().max(value_scale.abs()) * 1e-9
                };
                if (value.to_f64() - target).abs() > tol {
                    return Err(JointSpxVixMotError::Numerical(
                        "unrepresentable static hedge values",
                    ));
                }
            }
        }
        Ok(p)
    }

    /// Converts the nodal static potentials into exact cash + linear + vanilla call portfolios.
    pub fn vanilla_portfolios(
        &self,
        marginals: &JointSpxVixMarginals<T>,
    ) -> JointSpxVixVanillaPortfolios<T> {
        JointSpxVixVanillaPortfolios {
            spx_t1: StaticVanillaPortfolio::from_nodal_values(
                &marginals.spx_t1.support,
                &self.static_spx_t1,
            ),
            vix_t1: StaticVanillaPortfolio::from_nodal_values(
                &marginals.vix_t1.support,
                &self.static_vix_t1,
            ),
            spx_t2: StaticVanillaPortfolio::from_nodal_values(
                &marginals.spx_t2.support,
                &self.static_spx_t2,
            ),
        }
    }
}

/// Complete report from solving the dispersion-constrained martingale Schrödinger bridge.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixBridgeReport<T: Real = f64> {
    /// Calibrated joint law $\pi^*_{ijk}$ in row-major `(i * n_vix_t1 + j) * n_spx_t2 + k` order.
    pub coupling: Vec<T>,
    pub n_spx_t1: usize,
    pub n_vix_t1: usize,
    pub n_spx_t2: usize,
    pub dual_hedge: JointSpxVixDualHedge<T>,
    /// Entropic primal/dual optimum $\mathbb{E}^{\pi^*}\[g\] + \varepsilon \mathrm{KL}(\pi^* \parallel \pi_0)$.
    pub objective_value: T,
    /// Unregularized payoff expectation $\mathbb{E}^{\pi^*}\[g\]$ (`0` for untitled bridge).
    pub payoff_expectation: T,
    /// Relative entropy $\mathrm{KL}(\pi^* \parallel \pi_0) \ge 0$.
    pub kl_divergence: T,
    pub max_spx_t1_marginal_error: f64,
    pub max_vix_t1_marginal_error: f64,
    pub max_spx_t2_marginal_error: f64,
    /// Weighted martingale error $\max_{i,j} |\sum_k \pi_{ijk}(s_2^{(k)} - F_{1\to 2}(s_1^{(i)}))|$.
    pub max_spx_martingale_error: f64,
    /// Conditional martingale error $\max_{i,j: \pi_{ij}>0} |\mathbb{E}[S_2 \mid s_1^{(i)}, v_j] - F_{1\to 2}(s_1^{(i)})|$.
    pub max_conditional_spx_martingale_error: f64,
    /// Weighted VIX dispersion error $\max_{i,j} |\sum_k \pi_{ijk}(-\frac{2}{\tau}\ln(s_2^{(k)}/F_{1\to 2}(s_1^{(i)})) - v_j^2)|$.
    pub max_vix_dispersion_error: f64,
    /// Conditional VIX dispersion error $\max_{i,j: \pi_{ij}>0} |\mathbb{E}[-\frac{2}{\tau}\ln(S_2/F_1) \mid s_1^{(i)}, v_j] - v_j^2|$.
    pub max_conditional_vix_dispersion_error: f64,
    /// Smallest singular value of the gauge-pinned reduced KKT Hessian (strictly positive when fully pinned).
    pub reduced_hessian_min_singular_value: f64,
    /// Largest singular value of the gauge-pinned reduced KKT Hessian.
    pub reduced_hessian_max_singular_value: f64,
    pub outer_iterations: usize,
}

impl<T: Real> JointSpxVixBridgeReport<T> {
    #[inline]
    pub fn prob(&self, i: usize, j: usize, k: usize) -> T {
        self.coupling[(i * self.n_vix_t1 + j) * self.n_spx_t2 + k]
    }

    /// Prices an arbitrary joint payoff $g(S_{T_1}, V_{T_1}, S_{T_2})$ under $\pi^*$.
    pub fn price_payoff<F>(&self, marginals: &JointSpxVixMarginals<T>, payoff: F) -> T
    where
        F: Fn(T, T, T) -> T,
    {
        expectation(self.coupling.iter().enumerate().filter_map(|(index, &w)| {
            if w.val() <= 0. && !w.has_nonzero_derivative_lanes() {
                return None;
            }
            let cell = index / self.n_spx_t2;
            let s1 = marginals.spx_t1.support[cell / self.n_vix_t1];
            let v = marginals.vix_t1.support[cell % self.n_vix_t1];
            let s2 = marginals.spx_t2.support[index % self.n_spx_t2];
            Some((w, payoff(s1, v, s2)))
        }))
    }

    /// Prices a built-in [`JointSpxVixPayoff`] under $\pi^*$.
    pub fn price_builtin_payoff(
        &self,
        marginals: &JointSpxVixMarginals<T>,
        payoff: &JointSpxVixPayoff<T>,
    ) -> T {
        self.price_payoff(marginals, |s1, v, s2| {
            eval_builtin_payoff(payoff, marginals.tau, marginals.carry_factor, s1, v, s2)
        })
    }

    /// Repriced undiscounted SPX($T_1$) European call $\mathbb{E}^{\pi^*}[(S_{T_1} - K)^+]$.
    pub fn spx_t1_call_price(&self, marginals: &JointSpxVixMarginals<T>, strike: T) -> T {
        let mut acc = T::zero();
        for (i, &s1) in marginals
            .spx_t1
            .support
            .iter()
            .enumerate()
            .take(self.n_spx_t1)
        {
            let pay = (s1 - strike).max_val(T::zero());
            if pay.val() > 0.0 || pay.has_nonzero_derivative_lanes() {
                let mut mass = T::zero();
                for j in 0..self.n_vix_t1 {
                    let base = (i * self.n_vix_t1 + j) * self.n_spx_t2;
                    for k in 0..self.n_spx_t2 {
                        mass += self.coupling[base + k];
                    }
                }
                acc += mass * pay;
            }
        }
        acc
    }

    /// Repriced undiscounted VIX($T_1$) European call $\mathbb{E}^{\pi^*}[(V_{T_1} - K)^+]$.
    pub fn vix_t1_call_price(&self, marginals: &JointSpxVixMarginals<T>, strike: T) -> T {
        let mut acc = T::zero();
        for (j, &v) in marginals
            .vix_t1
            .support
            .iter()
            .enumerate()
            .take(self.n_vix_t1)
        {
            let pay = (v - strike).max_val(T::zero());
            if pay.val() > 0.0 || pay.has_nonzero_derivative_lanes() {
                let mut mass = T::zero();
                for i in 0..self.n_spx_t1 {
                    let base = (i * self.n_vix_t1 + j) * self.n_spx_t2;
                    for k in 0..self.n_spx_t2 {
                        mass += self.coupling[base + k];
                    }
                }
                acc += mass * pay;
            }
        }
        acc
    }

    /// Repriced undiscounted SPX($T_2$) European call $\mathbb{E}^{\pi^*}[(S_{T_2} - K)^+]$.
    pub fn spx_t2_call_price(&self, marginals: &JointSpxVixMarginals<T>, strike: T) -> T {
        let mut acc = T::zero();
        for k in 0..self.n_spx_t2 {
            let pay = (marginals.spx_t2.support[k] - strike).max_val(T::zero());
            if pay.val() > 0.0 || pay.has_nonzero_derivative_lanes() {
                let mut mass = T::zero();
                for i in 0..self.n_spx_t1 {
                    for j in 0..self.n_vix_t1 {
                        mass += self.coupling[(i * self.n_vix_t1 + j) * self.n_spx_t2 + k];
                    }
                }
                acc += mass * pay;
            }
        }
        acc
    }

    /// Conditional expectation $\mathbb{E}^{\pi^*}[S_{T_2} \mid S_{T_1} = s_1^{(i)}, V_{T_1} = v_j]$,
    /// or `None` when cell `(i, j)` carries zero mass.
    pub fn conditional_spx_mean(
        &self,
        marginals: &JointSpxVixMarginals<T>,
        i: usize,
        j: usize,
    ) -> Option<T> {
        let base = (i * self.n_vix_t1 + j) * self.n_spx_t2;
        let weights = &self.coupling[base..base + self.n_spx_t2];
        if weights.iter().fold(0.0, |a, w| a + w.val()) <= 0.0 {
            return None;
        }
        let mut mass = T::zero();
        let mut num = T::zero();
        for k in 0..self.n_spx_t2 {
            let w = weights[k];
            mass += w;
            num += w * marginals.spx_t2.support[k];
        }
        Some(num / mass)
    }

    /// Conditional CBOE log-contract dispersion
    /// $\mathbb{E}^{\pi^*}[-\frac{2}{\tau}\ln(S_{T_2}/F_{1\to 2}(S_{T_1})) \mid S_{T_1} = s_1^{(i)}, V_{T_1} = v_j]$,
    /// or `None` when cell `(i, j)` carries zero mass.
    pub fn conditional_vix_log_contract_var(
        &self,
        marginals: &JointSpxVixMarginals<T>,
        i: usize,
        j: usize,
    ) -> Option<T> {
        let base = (i * self.n_vix_t1 + j) * self.n_spx_t2;
        let weights = &self.coupling[base..base + self.n_spx_t2];
        if weights.iter().fold(0.0, |a, w| a + w.val()) <= 0.0 {
            return None;
        }
        let f_i = marginals.forward_spx_t1(i);
        let mass = weights.iter().copied().fold(T::zero(), |a, b| a + b);
        let atoms = marginals
            .spx_t2
            .support
            .iter()
            .copied()
            .zip(weights.iter().copied());
        Some(average_log(f_i, atoms, &[]) * (-2.) / mass / marginals.tau)
    }

    /// Implied Pearson correlation $\operatorname{Corr}^{\pi^*}(S_{T_1}, V_{T_1})$.
    pub fn spx_vix_correlation(&self, marginals: &JointSpxVixMarginals<T>) -> T {
        let standardize = |m: &DiscreteMarginal<T>| {
            let active = m
                .support
                .iter()
                .zip(&m.probabilities)
                .filter_map(|(&x, &p)| (p.val() > 0.).then_some(x.val()));
            let lo = active.clone().next()?;
            let width = active.last()? - lo;
            if width <= 0. {
                return None;
            }
            let mut values = m
                .support
                .iter()
                .zip(&m.probabilities)
                .map(|(&x, &p)| {
                    if p.val() > 0. {
                        (x - lo) / width
                    } else {
                        T::zero()
                    }
                })
                .collect::<Vec<_>>();
            let mean = values
                .iter()
                .zip(&m.probabilities)
                .fold(T::zero(), |a, (&x, &p)| a + p * x);
            let mut variance = T::zero();
            for (x, &p) in values.iter_mut().zip(&m.probabilities) {
                *x -= mean;
                variance += p * *x * *x;
            }
            if variance.val() <= 0. {
                return None;
            }
            let sigma = variance.sqrt();
            values.iter_mut().for_each(|x| *x /= sigma);
            Some(values)
        };
        let (Some(s), Some(v)) = (
            standardize(&marginals.spx_t1),
            standardize(&marginals.vix_t1),
        ) else {
            return T::zero();
        };
        let mut correlation = T::zero();
        for (i, &x) in s.iter().enumerate() {
            for (j, &y) in v.iter().enumerate() {
                let base = (i * self.n_vix_t1 + j) * self.n_spx_t2;
                let mass = self.coupling[base..base + self.n_spx_t2]
                    .iter()
                    .copied()
                    .fold(T::zero(), |a, b| a + b);
                correlation += mass * x * y;
            }
        }
        correlation
    }
}

/// Built-in joint SPX–VIX path-dependent payoffs $g(S_{T_1}, V_{T_1}, S_{T_2})$.
#[derive(Clone, Debug, PartialEq)]
pub enum JointSpxVixPayoff<T: Real = f64> {
    /// Forward-start SPX call $\max(S_{T_2} / S_{T_1} - \kappa, 0)$.
    ForwardStartSpxCall { rel_strike: T },
    /// Mid-curve VIX–SPX spread call $\max(w_V V_{T_1} + w_S (S_{T_2}/S_{T_1} - 1) - K, 0)$.
    MidCurveVixSpxSpread {
        vix_weight: T,
        spx_weight: T,
        strike: T,
    },
    /// Conditional forward realized-variance call:
    /// $\mathbf{1}_{S_{T_1} \le B} \max\!\bigl(\frac{1}{\tau}(\ln(S_{T_2}/F_{1\to 2}(S_{T_1})))^2 - K_{\mathrm{var}}, 0\bigr)$
    /// (`spx_threshold = None` gives an unconditional forward realized-variance call).
    ConditionalVarianceCall {
        spx_threshold: Option<T>,
        var_strike: T,
    },
    /// VIX-leveraged forward-start SPX option:
    /// $V_{T_1} \max(S_{T_2}/S_{T_1} - \kappa, 0)$ if `is_call`, else $V_{T_1} \max(\kappa - S_{T_2}/S_{T_1}, 0)$.
    VixLeveragedSpxPayoff { rel_strike: T, is_call: bool },
}

/// Specification for model-free joint SPX–VIX MOT sub-/super-replication bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixMotBoundsSpec<T: Real = f64> {
    pub marginals: JointSpxVixMarginals<T>,
    pub prior: JointSpxVixPrior<T>,
    /// Positive entropic regularization parameter $\varepsilon > 0$.
    pub epsilon: T,
    pub max_iterations: usize,
    pub tolerance: f64,
    /// When `true`, cross-certifies exact zero-regularization primal/dual LP bounds via `microlp`.
    pub certify_lp: bool,
}

/// Exact zero-regularization primal/dual `microlp` LP certification over the full product grid.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixLpCertification {
    pub exact_lower_bound: f64,
    pub exact_upper_bound: f64,
    pub lower_duality_gap: f64,
    pub upper_duality_gap: f64,
    pub max_marginal_error: f64,
    pub max_spx_martingale_error: f64,
    pub max_vix_dispersion_error: f64,
    pub max_sub_replication_violation: f64,
    pub max_super_replication_violation: f64,
    pub lower_hedge: JointSpxVixDualHedge<f64>,
    pub upper_hedge: JointSpxVixDualHedge<f64>,
    pub lower_vanilla_portfolios: JointSpxVixVanillaPortfolios<f64>,
    pub upper_vanilla_portfolios: JointSpxVixVanillaPortfolios<f64>,
}

/// Complete report for joint SPX–VIX entropic MOT bounds, semi-static hedges, and LP certification.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpxVixMotBoundsReport<T: Real = f64> {
    /// Regularized lower objective $\min_{\pi \in \mathcal{M}_{\mathrm{VIX}}} (\mathbb{E}^\pi\[g\] + \varepsilon \mathrm{KL}(\pi \parallel \pi_0))$.
    pub entropic_lower_objective: T,
    /// Regularized upper objective $\max_{\pi \in \mathcal{M}_{\mathrm{VIX}}} (\mathbb{E}^\pi\[g\] - \varepsilon \mathrm{KL}(\pi \parallel \pi_0))$.
    pub entropic_upper_objective: T,
    /// Unregularized payoff expectation under the lower entropic optimal plan $\pi^*_{\mathrm{low}}$.
    pub lower_primal_expectation: T,
    /// Unregularized payoff expectation under the upper entropic optimal plan $\pi^*_{\mathrm{up}}$.
    pub upper_primal_expectation: T,
    pub lower_hedge: JointSpxVixDualHedge<T>,
    pub upper_hedge: JointSpxVixDualHedge<T>,
    pub lower_vanilla_portfolios: JointSpxVixVanillaPortfolios<T>,
    pub upper_vanilla_portfolios: JointSpxVixVanillaPortfolios<T>,
    pub max_marginal_error: f64,
    pub max_spx_martingale_error: f64,
    pub max_vix_dispersion_error: f64,
    pub lp_certification: Option<JointSpxVixLpCertification>,
}

/// Parametric SPX marginal smile specification for discretization helpers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpxSmileSpec {
    /// Lognormal Black-Scholes marginal with flat volatility `vol > 0`.
    FlatVol { expiry: f64, vol: f64 },
    /// Arbitrage-free eSSVI slice with total variance
    /// $w(k) = \frac{1}{2}(\theta + \rho\psi k + \sqrt{(\psi k + \rho\theta)^2 + (1-\rho^2)\theta^2})$.
    Essvi {
        expiry: f64,
        theta: f64,
        rho: f64,
        psi: f64,
    },
}

/// Two-regime (low-vol / high-vol) stochastic-volatility specification for generating
/// exact jointly feasible discrete $(\mu_1, \mu_V, \mu_2)$ test and benchmark triples.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoRegimeSpxVixSpec {
    pub forward_t1: f64,
    pub t1: f64,
    pub tau: f64,
    pub carry_factor: f64,
    /// SPX($T_1$) smile volatility used to build the initial $S_{T_1}$ marginal.
    pub spx_t1_vol: f64,
    /// Number of discrete atoms on SPX($T_1$) ($\ge 3$).
    pub n_spx_t1: usize,
    /// Discrete VIX($T_1$) annualized levels (strictly increasing, $\ge 2$ regimes, e.g. `[0.14, 0.24, 0.36]`).
    pub vix_levels: Vec<f64>,
    /// Spot-vol leverage slope $\beta \le 0$: higher $S_{T_1}$ shifts weight toward lower VIX regimes.
    pub spot_vol_leverage: f64,
    /// Number of discrete atoms on SPX($T_2$) ($\ge 5$).
    pub n_spx_t2: usize,
    /// Half-width in standard deviations for the SPX($T_2$) log-grid (e.g. `4.5`).
    pub spx_t2_z_max: f64,
}

// ============================================================================
// Exact Bregman Log-Contract Basis & Utility Helpers
// ============================================================================

/// Computes the exact nonnegative Bregman CBOE log-contract dispersion
/// $$q(s_2; f_1, \tau) = \frac{2}{\tau}\left(\frac{s_2 - f_1}{f_1} - \ln\frac{s_2}{f_1}\right) \ge 0$$
/// without catastrophic cancellation near $s_2 = f_1$.
///
/// Under any conditional SPX martingale ($\mathbb{E}[s_2 - f_1 \mid s_1, v] = 0$),
/// $\mathbb{E}[q(s_2; f_1, \tau) \mid s_1, v] = \mathbb{E}[-\frac{2}{\tau}\ln(s_2/f_1) \mid s_1, v]$ identically,
/// while removing the linear collinearity with $(s_2 - f_1)$ for $O(1)$ conditioning.
#[inline]
fn bregman_log_contract<T: Real>(s2: T, f1: T, tau: T) -> T {
    let x = (s2 - f1) / f1;
    let base = if x.val().abs() < 1e-3 {
        // x - ln(1 + x) = x^2 * (1/2 - x/3 + x^2/4 - x^3/5 + x^4/6 - x^5/7 + x^6/8)
        let poly = T::from_f64(0.5)
            + x * (T::from_f64(-1.0 / 3.0)
                + x * (T::from_f64(0.25)
                    + x * (T::from_f64(-0.2)
                        + x * (T::from_f64(1.0 / 6.0)
                            + x * (T::from_f64(-1.0 / 7.0) + x * T::from_f64(0.125))))));
        x * x * poly
    } else {
        x - log_ratio(s2, f1)
    };
    base * (T::from_f64(2.0) / tau)
}

// A martingale move of width h has expected log return of order h².
// Keep the linear term as a product so unequal moves balance before
// the division by the common spot rounds.
fn log_parts<T: Real>(spot: T, f: T) -> (ScaledJetCoeff, T, T) {
    if (spot.val() - f.val()).abs() >= 1e-3 * f.val() {
        return (ScaledJetCoeff::ZERO, T::zero(), log_ratio(spot, f));
    }
    let mut diff = spot - f;
    if f.has_nonzero_derivative_lanes() {
        // diff / f = (diff - (diff / f) (f - f₀)) / f₀.
        diff -= (diff / f) * (f - f.val());
    }
    (
        ScaledJetCoeff::from_f64(1.) / f.val(),
        diff,
        bregman_log_contract(spot, f, T::one()) * -0.5,
    )
}

fn dispersion_gap(s: f64, f: f64, tau: f64, v2: f64) -> ScaledJetCoeff {
    let (a, x, r) = log_parts(s, f);
    (a * x + ScaledJetCoeff::from_f64(r)) * -2. / tau - ScaledJetCoeff::from_f64(v2)
}

fn average_log<T: Real>(anchor: T, atoms: impl Iterator<Item = (T, T)>, centers: &[f64]) -> T {
    let one = ScaledJetCoeff::from_f64(1.);
    let mut terms = Vec::new();
    for (spot, weight) in atoms {
        // For each cluster of nearby terminal quotes, subtract its own
        // forward. Add the common log offset in the same wide contraction.
        let i = centers.partition_point(|&x| x < spot.val());
        let nearby = centers[i.saturating_sub(1)..(i + 1).min(centers.len())]
            .iter()
            .copied()
            .min_by(|x, y| (spot.val() - x).abs().total_cmp(&(spot.val() - y).abs()))
            .filter(|&x| (spot.val() - x).abs() < 1e-3 * x);
        let f = if let Some(x) = nearby {
            if x != anchor.val() {
                terms.push((one, [weight, T::from_f64(log_ratio(x, anchor.val()))]));
            }
            T::from_f64(x)
        } else {
            anchor
        };
        let (a, x, r) = log_parts(spot, f);
        if !a.is_zero() {
            terms.push((a, [weight, x]));
        }
        terms.push((one, [weight, r]));
    }
    T::sum_products(&terms)
}

fn forward_log_variance<T: Real>(
    s1: &DiscreteMarginal<T>,
    s2: &DiscreteMarginal<T>,
    carry: T,
    tau: T,
) -> T {
    let first = s1
        .support
        .iter()
        .zip(&s1.probabilities)
        .map(|(&s, &p)| (s * carry, p));
    let centers: Vec<_> = first
        .clone()
        .filter_map(|(f, p)| (p.val() > 0.).then_some(f.val()))
        .collect();
    let anchor = T::from_f64(centers.first().copied().unwrap_or(1.));
    let last = s2
        .support
        .iter()
        .zip(&s2.probabilities)
        .map(|(&s, &p)| (s, -p));
    // Both laws have unit mass. Rounding the masses independently must
    // not inject a term proportional to the logarithm of the spot unit.
    let atoms = first.chain(last);
    let terms = atoms
        .clone()
        .map(|(_, p)| (ScaledJetCoeff::from_f64(1.), [p]))
        .collect::<Vec<_>>();
    let mass = T::sum_products(&terms);
    let mass = if mass.val().abs() <= 8. * f64::EPSILON {
        mass - mass.val()
    } else {
        mass
    };
    (average_log(anchor, atoms, &centers) + mass * anchor.ln()) * 2. / tau
}

#[inline]
fn checked_grid_triples(n1: usize, nv: usize, n2: usize) -> Result<usize, JointSpxVixMotError> {
    let total = n1.checked_mul(nv).and_then(|v| v.checked_mul(n2)).ok_or(
        JointSpxVixMotError::InvalidInput("product grid size overflow"),
    )?;
    if total > MAX_PATHS {
        return Err(JointSpxVixMotError::InvalidInput(
            "discrete product grid exceeds 200,000 triples",
        ));
    }
    Ok(total)
}

#[inline]
fn safe_exp_t<T: Real>(x: T) -> T {
    if x.val() < LOG_UNDERFLOW_CUTOFF {
        T::zero()
    } else {
        x.exp()
    }
}

#[inline]
fn eval_builtin_payoff<T: Real>(
    payoff: &JointSpxVixPayoff<T>,
    tau: T,
    carry_factor: T,
    s1: T,
    v: T,
    s2: T,
) -> T {
    match *payoff {
        JointSpxVixPayoff::ForwardStartSpxCall { rel_strike } => {
            forward_start_gap(s1, s2, rel_strike).max_val(T::zero())
        }
        JointSpxVixPayoff::MidCurveVixSpxSpread {
            vix_weight,
            spx_weight,
            strike,
        } => (vix_weight * v + spx_weight * forward_start_gap(s1, s2, T::one()) - strike)
            .max_val(T::zero()),
        JointSpxVixPayoff::ConditionalVarianceCall {
            spx_threshold,
            var_strike,
        } => {
            if let Some(thresh) = spx_threshold
                && s1.val() > thresh.val()
            {
                return T::zero();
            }
            let log_ret = log_ratio(s2, s1 * carry_factor);
            let realized_var = (log_ret * log_ret) / tau;
            (realized_var - var_strike).max_val(T::zero())
        }
        JointSpxVixPayoff::VixLeveragedSpxPayoff {
            rel_strike,
            is_call,
        } => {
            let gap = forward_start_gap(s1, s2, rel_strike);
            v * (if is_call { gap } else { -gap }).max_val(T::zero())
        }
    }
}

fn validate_builtin_payoff<T: Real>(
    payoff: &JointSpxVixPayoff<T>,
) -> Result<(), JointSpxVixMotError> {
    match *payoff {
        JointSpxVixPayoff::ForwardStartSpxCall { rel_strike } => {
            if !rel_strike.all_lanes_finite() {
                return Err(JointSpxVixMotError::NonFinite);
            }
            if rel_strike.val() < 0.0 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "forward-start relative strike must be nonnegative",
                ));
            }
        }
        JointSpxVixPayoff::MidCurveVixSpxSpread {
            vix_weight,
            spx_weight,
            strike,
        } => {
            if ![vix_weight, spx_weight, strike]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(JointSpxVixMotError::NonFinite);
            }
        }
        JointSpxVixPayoff::ConditionalVarianceCall {
            spx_threshold,
            var_strike,
        } => {
            if !var_strike.all_lanes_finite() {
                return Err(JointSpxVixMotError::NonFinite);
            }
            if var_strike.val() < 0.0 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "variance strike must be nonnegative",
                ));
            }
            if let Some(b) = spx_threshold {
                if !b.all_lanes_finite() {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                if b.val() <= 0.0 {
                    return Err(JointSpxVixMotError::InvalidInput(
                        "SPX corridor threshold must be positive",
                    ));
                }
            }
        }
        JointSpxVixPayoff::VixLeveragedSpxPayoff { rel_strike, .. } => {
            if !rel_strike.all_lanes_finite() {
                return Err(JointSpxVixMotError::NonFinite);
            }
            if rel_strike.val() < 0.0 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "VIX-leveraged SPX relative strike must be nonnegative",
                ));
            }
        }
    }
    Ok(())
}

// ============================================================================
// Feasibility Validation, Cell Classification & Exact Zero-Nullspace Gauge Pinning
// ============================================================================

#[derive(Clone, Debug)]
enum CellKind {
    Infeasible,
    /// Unique 1-point boundary face (e.g. $v_j = 0$ and $f_i = s_2^{(k_0)}$).
    Face1 {
        k0: usize,
    },
    /// Unique 2-point boundary face ($v_j^2 = V_{\min}^2(i)$ or $v_j^2 = V_{\max}^2(i)$).
    Face2 {
        k_lo: usize,
        k_hi: usize,
    },
    /// Strictly interior cell ($V_{\min}^2(i) < v_j^2 < V_{\max}^2(i)$, $|\mathcal{K}_2(i)| \ge 3$).
    Interior {
        /// Index into `interior_cells` vector.
        interior_idx: usize,
        /// Scaling $\sigma_S(i) = \max_{k \in \mathcal{K}} |s_2^{(k)} - f_i|$.
        scale_s: f64,
        /// Scaling $\sigma_V(i, j) = \max_{k \in \mathcal{K}} |q_{i,k} - v_j^2|$.
        scale_v: f64,
    },
}

struct JointSpxVixTopology {
    n1: usize,
    nv: usize,
    n2: usize,
    active_i: Vec<usize>,
    active_j: Vec<usize>,
    active_k: Vec<usize>,
    /// Allowed active $k$ indices per $i \in 0..n1$ (respecting SPX convex-order contacts).
    allowed_k: Vec<Vec<usize>>,
    /// Per-cell classification in row-major `i * nv + j` order.
    cells: Vec<CellKind>,
    /// List of `(i, j)` pairs for all `Interior` cells.
    interior_pairs: Vec<(usize, usize)>,
    /// List of `(i, j)` pairs for all feasible (`Interior`, `Face1`, `Face2`) cells.
    feasible_pairs: Vec<(usize, usize)>,
    /// Maps `(i, j, k)` to free marginal variable indices.
    u1_var: Vec<Option<usize>>,
    uv_var: Vec<Option<usize>>,
    u2_var: Vec<Option<usize>>,
    n_free: usize,
    /// Connected components of the active `(i, j)` bipartite graph for gauge-preserving Sinkhorn shifts.
    /// Each entry is `(i_indices, j_indices, pinned_j)`.
    uv_components: Vec<(Vec<usize>, Vec<usize>, usize)>,
    summary: JointSpxVixFeasibilitySummary,
    x_scale: f64,
    v_var_scale: f64,
    input_prob_mismatch: f64,
    input_mean_mismatch: f64,
    input_vix_mismatch: f64,
}

/// Verifies exact bipartite Hall feasibility via Edmonds–Karp max-flow and returns every
/// forced-zero crossing edge `(a, b)` across a tight Hall cut (`scc[a] != scc[na1 + b]` in the
/// residual directed graph).
fn find_forced_zero_hall_edges(
    p_active: &[f64],
    q_active: &[f64],
    active_edges: &[(usize, usize)],
    input_prob_mismatch: f64,
) -> Result<Vec<(usize, usize)>, JointSpxVixMotError> {
    let (na1, nav) = (p_active.len(), q_active.len());
    let (n_bip, src, snk, n_nodes) = (na1 + nav, na1 + nav, na1 + nav + 1, na1 + nav + 2);
    let (sum_p, sum_q) = (p_active.iter().sum::<f64>(), q_active.iter().sum::<f64>());
    let p_norm: Vec<f64> = p_active.iter().map(|&p| p / sum_p).collect();
    let q_norm: Vec<f64> = q_active.iter().map(|&q| q / sum_q).collect();

    let mut adj: Vec<Vec<(usize, usize, f64, f64)>> = vec![Vec::new(); n_nodes];
    let add_edge = |adj: &mut [Vec<(usize, usize, f64, f64)>], u: usize, v: usize, cap: f64| {
        let (idx, rev, tol) = (adj[u].len(), adj[v].len(), 1e-15 * cap);
        adj[u].push((v, rev, cap, tol));
        adj[v].push((u, idx, 0.0, tol));
        idx
    };
    p_norm.iter().enumerate().for_each(|(a, &pa)| {
        add_edge(&mut adj, src, a, pa);
    });
    q_norm.iter().enumerate().for_each(|(b, &qb)| {
        add_edge(&mut adj, na1 + b, snk, qb);
    });
    let edge_refs: Vec<_> = active_edges
        .iter()
        .map(|&(a, b)| {
            let cap = p_norm[a].min(q_norm[b]);
            (a, b, add_edge(&mut adj, a, na1 + b, cap), cap)
        })
        .collect();

    let (mut total_flow, mut parent) = (0.0_f64, vec![(usize::MAX, 0usize); n_nodes]);
    let mut queue = std::collections::VecDeque::with_capacity(n_nodes);
    for _ in 0..n_nodes.saturating_mul(active_edges.len() + n_nodes).max(64) {
        parent.fill((usize::MAX, 0));
        parent[src] = (src, 0);
        queue.clear();
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            if u == snk {
                break;
            }
            for (ei, &(to, _, cap, tol)) in adj[u].iter().enumerate() {
                if parent[to].0 == usize::MAX && cap > tol {
                    parent[to] = (u, ei);
                    queue.push_back(to);
                }
            }
        }
        if parent[snk].0 == usize::MAX {
            break;
        }
        let (mut push, mut v) = (f64::INFINITY, snk);
        while v != src {
            let (u, ei) = parent[v];
            push = push.min(adj[u][ei].2);
            v = u;
        }
        v = snk;
        while v != src {
            let (u, ei) = parent[v];
            let rev = adj[u][ei].1;
            adj[u][ei].2 -= push;
            adj[v][rev].2 += push;
            v = u;
        }
        total_flow += push;
    }
    if total_flow < 1.0 - (1e-11_f64).max(10.0 * input_prob_mismatch) {
        return Err(JointSpxVixMotError::InfeasibleJointMarginals);
    }

    // Build residual directed graph on active_i U active_j and compute SCCs via iterative Kosaraju.
    let (mut res_adj, mut res_rev) = (vec![Vec::new(); n_bip], vec![Vec::new(); n_bip]);
    for &(a, b, idx, cap) in &edge_refs {
        let jb = na1 + b;
        res_adj[a].push(jb);
        res_rev[jb].push(a);
        let flow_tol = (1e-12 * cap).max((1e-13_f64).min(1e-10 * cap));
        if adj[jb][adj[a][idx].1].2 > flow_tol {
            res_adj[jb].push(a);
            res_rev[a].push(jb);
        }
    }
    let (mut order, mut vis, mut stack) = (
        Vec::with_capacity(n_bip),
        vec![false; n_bip],
        Vec::with_capacity(n_bip),
    );
    for start in 0..n_bip {
        if !vis[start] {
            vis[start] = true;
            stack.push((start, 0usize));
            while let Some((u, idx)) = stack.last_mut() {
                let u_val = *u;
                if *idx < res_adj[u_val].len() {
                    let v = res_adj[u_val][*idx];
                    *idx += 1;
                    if !vis[v] {
                        vis[v] = true;
                        stack.push((v, 0));
                    }
                } else {
                    order.push(u_val);
                    stack.pop();
                }
            }
        }
    }
    let (mut scc, mut comp, mut dfs) = (vec![usize::MAX; n_bip], 0usize, Vec::with_capacity(n_bip));
    for &start in order.iter().rev() {
        if scc[start] == usize::MAX {
            scc[start] = comp;
            dfs.push(start);
            while let Some(u) = dfs.pop() {
                for &v in &res_rev[u] {
                    if scc[v] == usize::MAX {
                        scc[v] = comp;
                        dfs.push(v);
                    }
                }
            }
            comp += 1;
        }
    }
    Ok(edge_refs
        .into_iter()
        .filter(|&(a, b, _, _)| scc[a] != scc[na1 + b])
        .map(|(a, b, _, _)| (a, b))
        .collect())
}

fn active_indices(len: usize, active: &[usize], offset: usize) -> Vec<Option<usize>> {
    let mut out = vec![None; len];
    for (pos, &idx) in active.iter().enumerate() {
        out[idx] = Some(offset + pos);
    }
    out
}

impl JointSpxVixTopology {
    fn build(m: &JointSpxVixMarginals<f64>) -> Result<Self, JointSpxVixMotError> {
        if !m.tau.is_finite() || m.tau <= 0.0 {
            return Err(JointSpxVixMotError::InvalidInput(
                "VIX horizon tau must be finite and positive",
            ));
        }
        if !m.carry_factor.is_finite() || m.carry_factor <= 0.0 {
            return Err(JointSpxVixMotError::InvalidInput(
                "forward carry factor must be finite and positive",
            ));
        }
        let validate_marg = |marg: &DiscreteMarginal<f64>,
                             strictly_pos: bool,
                             min_len: usize,
                             label: &'static str|
         -> Result<(Vec<usize>, f64), JointSpxVixMotError> {
            let n = marg.support.len();
            if n < min_len || marg.probabilities.len() != n {
                return Err(JointSpxVixMotError::InvalidInput(label));
            }
            if marg
                .support
                .iter()
                .chain(&marg.probabilities)
                .any(|v| !v.is_finite())
            {
                return Err(JointSpxVixMotError::NonFinite);
            }
            if marg.support.windows(2).any(|w| w[1] <= w[0]) {
                return Err(JointSpxVixMotError::InvalidInput(
                    "marginal support points must strictly increase",
                ));
            }
            if strictly_pos {
                if marg.support[0] <= 0.0 {
                    return Err(JointSpxVixMotError::InvalidInput(
                        "SPX support points must be strictly positive",
                    ));
                }
            } else if marg.support[0] < 0.0 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "VIX support points must be nonnegative",
                ));
            }
            if marg.probabilities.iter().any(|&p| p < 0.0) {
                return Err(JointSpxVixMotError::InvalidInput(
                    "marginal probabilities must be nonnegative",
                ));
            }
            let sum: f64 = marg.probabilities.iter().sum();
            let pm = (sum - 1.0).abs();
            if pm > 1e-9 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "marginal probabilities must sum to 1",
                ));
            }
            let active: Vec<usize> = (0..n)
                .filter(|&idx| marg.probabilities[idx] > 0.0)
                .collect();
            if active.is_empty() {
                return Err(JointSpxVixMotError::InvalidInput(
                    "marginal must have at least one positive-probability atom",
                ));
            }
            Ok((active, pm))
        };

        let (active_i, pm1) = validate_marg(
            &m.spx_t1,
            true,
            1,
            "SPX(T1) marginal requires >= 1 matching support/probability entries",
        )?;
        let (active_j, pmv) = validate_marg(
            &m.vix_t1,
            false,
            1,
            "VIX(T1) marginal requires >= 1 matching support/probability entries",
        )?;
        let (active_k, pm2) = validate_marg(
            &m.spx_t2,
            true,
            1,
            "SPX(T2) marginal requires >= 1 matching support/probability entries",
        )?;
        let n1 = m.spx_t1.support.len();
        let nv = m.vix_t1.support.len();
        let n2 = m.spx_t2.support.len();
        checked_grid_triples(n1, nv, n2)?;

        let input_prob_mismatch = pm1.max(pmv).max(pm2);
        let fwd1: Vec<f64> = m
            .spx_t1
            .support
            .iter()
            .map(|&s| s * m.carry_factor)
            .collect();
        let mean_f1: f64 = active_i
            .iter()
            .map(|&i| m.spx_t1.probabilities[i] * fwd1[i])
            .sum();
        let mean_s2: f64 = active_k
            .iter()
            .map(|&k| m.spx_t2.probabilities[k] * m.spx_t2.support[k])
            .sum();
        if fwd1.iter().any(|&f| !f.is_finite() || f <= 0.)
            || !mean_f1.is_finite()
            || !mean_s2.is_finite()
        {
            return Err(JointSpxVixMotError::Numerical(
                "unrepresentable SPX forward",
            ));
        }
        let step = martingale_step(
            (&fwd1, &m.spx_t1.probabilities),
            (&m.spx_t2.support, &m.spx_t2.probabilities),
            input_prob_mismatch,
            1e-8,
        )
        .map_err(|error| match error {
            GridError::TooLarge => {
                JointSpxVixMotError::InvalidInput("discrete product grid exceeds 200,000 triples")
            }
            GridError::Mean => JointSpxVixMotError::MartingaleMeanViolation,
            GridError::Order => JointSpxVixMotError::ConvexOrderViolation,
            GridError::Numerical => JointSpxVixMotError::Numerical("martingale grid scaling"),
        })?;
        let martingale_mean_mismatch = (mean_s2 - mean_f1).abs();
        let input_mean_mismatch = step.mean_error;
        let x_scale = step.scale;
        let min_spx_call_gap = step.min_gap;
        let allowed_k = step.edges;

        // Exact CBOE log-contract identity.
        //    E[V^2] == (2/tau) * (E[ln F_{1->2}(S_1)] - E[ln S_2]).
        let vix_second_moment = m.vix_second_moment();
        let log_contract_variance = m.log_contract_implied_vix_sq();
        if !log_contract_variance.is_finite() || !vix_second_moment.is_finite() {
            return Err(JointSpxVixMotError::Numerical(
                "unrepresentable log-contract variance",
            ));
        }
        let log_contract_mismatch = (vix_second_moment - log_contract_variance).abs();
        let v_var_scale = vix_second_moment.abs().max(log_contract_variance.abs());
        if log_contract_mismatch > 1e-8 * v_var_scale {
            return Err(JointSpxVixMotError::VixLogContractMismatch);
        }
        let v_var_scale = if v_var_scale == 0. { 1. } else { v_var_scale };
        let input_vix_mismatch = log_contract_mismatch / v_var_scale;

        // A cell lies inside or on a face of the attainable dispersion hull.
        let mut cells = vec![CellKind::Infeasible; n1 * nv];
        let mut feasible_pairs = Vec::new();
        let (mut min_agg_v2, mut max_agg_v2) = (0., 0.);

        for &i in &active_i {
            let fi = fwd1[i];
            let ks = &allowed_k[i];
            let (v_min_sq, lower_face, v_max_sq, upper_face) = if ks.len() == 1 {
                let k0 = ks[0];
                (0.0, (k0, k0), 0.0, (k0, k0))
            } else {
                let k_first = ks[0];
                let k_last = *ks.last().unwrap();
                let s_first = m.spx_t2.support[k_first];
                let s_last = m.spx_t2.support[k_last];
                let beta = (s_last - fi) / (s_last - s_first);
                let q_first = bregman_log_contract(s_first, fi, m.tau);
                let q_last = bregman_log_contract(s_last, fi, m.tau);
                let vmax = (beta * q_first + (1.0 - beta) * q_last).max(0.0);

                let pos = ks.partition_point(|&k| m.spx_t2.support[k] < fi);
                let (vmin, lface) = if m.spx_t2.support[ks[pos]] == fi {
                    (0., (ks[pos], ks[pos]))
                } else {
                    let km = ks[pos - 1];
                    let kp = ks[pos];
                    let sm = m.spx_t2.support[km];
                    let sp = m.spx_t2.support[kp];
                    let alpha = (sp - fi) / (sp - sm);
                    let qm = bregman_log_contract(sm, fi, m.tau);
                    let qp = bregman_log_contract(sp, fi, m.tau);
                    ((alpha * qm + (1.0 - alpha) * qp).max(0.0), (km, kp))
                };
                (vmin, lface, vmax, (k_first, k_last))
            };
            min_agg_v2 += m.spx_t1.probabilities[i] * v_min_sq;
            max_agg_v2 += m.spx_t1.probabilities[i] * v_max_sq;

            let cell_tol = 1e-11 * v_max_sq;
            let scale_s = ks
                .iter()
                .map(|&k| (m.spx_t2.support[k] - fi).abs())
                .fold(0.0_f64, f64::max);

            for &j in &active_j {
                let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
                let cid = i * nv + j;
                if v2 < v_min_sq - cell_tol || v2 > v_max_sq + cell_tol {
                    continue;
                }
                cells[cid] = if ks.len() == 1 {
                    CellKind::Face1 { k0: ks[0] }
                } else if ks.len() == 2 || v2 >= v_max_sq - cell_tol {
                    let (k_lo, k_hi) = upper_face;
                    CellKind::Face2 { k_lo, k_hi }
                } else if v2 <= v_min_sq + cell_tol {
                    let (k_lo, k_hi) = lower_face;
                    if k_lo == k_hi {
                        CellKind::Face1 { k0: k_lo }
                    } else {
                        CellKind::Face2 { k_lo, k_hi }
                    }
                } else {
                    let scale_v = ks
                        .iter()
                        .map(|&k| (bregman_log_contract(m.spx_t2.support[k], fi, m.tau) - v2).abs())
                        .fold(0., f64::max);
                    CellKind::Interior {
                        interior_idx: 0,
                        scale_s,
                        scale_v,
                    }
                };
                feasible_pairs.push((i, j));
            }
        }

        if vix_second_moment < min_agg_v2 - 1e-8 * v_var_scale
            || vix_second_moment > max_agg_v2 + 1e-8 * v_var_scale
        {
            return Err(JointSpxVixMotError::InfeasibleJointMarginals);
        }
        let na1 = active_i.len();
        let i_to_act = active_indices(n1, &active_i, 0);
        let j_to_act = active_indices(nv, &active_j, na1);
        // Exact bipartite Hall feasibility check and residual-graph pruning of forced-zero cuts.
        let p_active: Vec<f64> = active_i
            .iter()
            .map(|&i| m.spx_t1.probabilities[i])
            .collect();
        let q_active: Vec<f64> = active_j
            .iter()
            .map(|&j| m.vix_t1.probabilities[j])
            .collect();
        let active_edges: Vec<(usize, usize)> = feasible_pairs
            .iter()
            .map(|&(i, j)| (i_to_act[i].unwrap(), j_to_act[j].unwrap() - na1))
            .collect();
        let forced_zero =
            find_forced_zero_hall_edges(&p_active, &q_active, &active_edges, input_prob_mismatch)?;
        for (a, b) in forced_zero {
            cells[active_i[a] * nv + active_j[b]] = CellKind::Infeasible;
        }

        // Index only the surviving cells and verify coverage once.
        let mut interior_pairs = Vec::new();
        let mut i_has_cell = vec![false; n1];
        let mut j_has_cell = vec![false; nv];
        let mut k_reached = vec![false; n2];
        feasible_pairs.retain(|&(i, j)| {
            match &mut cells[i * nv + j] {
                CellKind::Infeasible => return false,
                CellKind::Face1 { k0 } => k_reached[*k0] = true,
                CellKind::Face2 { k_lo, k_hi } => {
                    k_reached[*k_lo] = true;
                    k_reached[*k_hi] = true;
                }
                CellKind::Interior { interior_idx, .. } => {
                    *interior_idx = interior_pairs.len();
                    interior_pairs.push((i, j));
                    for &k in &allowed_k[i] {
                        k_reached[k] = true;
                    }
                }
            }
            i_has_cell[i] = true;
            j_has_cell[j] = true;
            true
        });
        if active_i.iter().any(|&i| !i_has_cell[i])
            || active_j.iter().any(|&j| !j_has_cell[j])
            || active_k.iter().any(|&k| !k_reached[k])
        {
            return Err(JointSpxVixMotError::InfeasibleJointMarginals);
        }

        let summary = JointSpxVixFeasibilitySummary {
            forward_mean_spx_t1: mean_f1,
            mean_spx_t2: mean_s2,
            martingale_mean_mismatch,
            min_spx_call_gap,
            vix_second_moment,
            log_contract_variance,
            log_contract_mismatch,
            interior_cells: interior_pairs.len(),
            boundary_face_cells: feasible_pairs.len() - interior_pairs.len(),
            infeasible_cells: active_i.len() * active_j.len() - feasible_pairs.len(),
        };

        Ok(Self {
            n1,
            nv,
            n2,
            active_i,
            active_j,
            active_k,
            allowed_k,
            cells,
            interior_pairs,
            feasible_pairs,
            u1_var: Vec::new(),
            uv_var: Vec::new(),
            u2_var: Vec::new(),
            n_free: 0,
            uv_components: Vec::new(),
            summary,
            x_scale,
            v_var_scale,
            input_prob_mismatch,
            input_mean_mismatch,
            input_vix_mismatch,
        })
    }

    // A single conditioning node fixes the law exactly. Keep the one-
    // and two-point boundary formulas for their canonical trading delta.
    fn fixed_terminal_law(&self) -> bool {
        self.active_i.len() == 1 && self.active_j.len() == 1 && self.active_k.len() > 2
    }

    // Only the entropic bridge needs a dense gauge projection.
    fn prepare_gauge(&mut self, m: &JointSpxVixMarginals<f64>) -> Result<(), JointSpxVixMotError> {
        let (n1, nv, n2) = (self.n1, self.nv, self.n2);
        let (active_i, active_j, active_k) = (&self.active_i, &self.active_j, &self.active_k);
        let (allowed_k, cells, feasible_pairs) =
            (&self.allowed_k, &self.cells, &self.feasible_pairs);
        let (na1, nav) = (active_i.len(), active_j.len());
        let n_act = na1 + nav + active_k.len();
        if !dense_matrix_fits(n_act) {
            return Err(JointSpxVixMotError::InvalidInput(
                "bridge gauge matrix exceeds 256 MiB",
            ));
        }
        let i_to_act = active_indices(n1, active_i, 0);
        let j_to_act = active_indices(nv, active_j, na1);
        let k_to_act = active_indices(n2, active_k, na1 + nav);
        let mut is_spx_endpoint_k = vec![false; n2];
        for &i in active_i {
            let row = &allowed_k[i];
            is_spx_endpoint_k[row[0]] = true;
            is_spx_endpoint_k[row[row.len() - 1]] = true;
        }

        let mut m_gauge = DMatrix::zeros(n_act, n_act);
        let add_proj =
            |mat: &mut DMatrix<f64>, ri: usize, rj: usize, rks: &[usize], qs: &[Vec<f64>]| {
                let l = rks.len();
                let mut s_row = vec![1.0_f64; l];
                for q in qs {
                    let q_sum: f64 = q.iter().sum();
                    for a in 0..l {
                        s_row[a] -= q[a] * q_sum;
                    }
                }
                let s_tot: f64 = s_row.iter().map(|&x| x * x).sum();
                for &(r, c) in &[(ri, ri), (rj, rj), (ri, rj), (rj, ri)] {
                    mat[(r, c)] += s_tot;
                }
                for a in 0..l {
                    let (rka, sa) = (rks[a], s_row[a]);
                    for &(r, c) in &[(ri, rka), (rka, ri), (rj, rka), (rka, rj)] {
                        mat[(r, c)] += sa;
                    }
                    for b in a..l {
                        let rkb = rks[b];
                        let pab = if a == b { 1.0 } else { 0.0 }
                            - qs.iter().map(|q| q[a] * q[b]).sum::<f64>();
                        mat[(rka, rkb)] += pab;
                        if a != b {
                            mat[(rkb, rka)] += pab;
                        }
                    }
                }
            };

        for &(i, j) in feasible_pairs {
            let (cid, ri, rj, fi) = (
                i * nv + j,
                i_to_act[i].unwrap(),
                j_to_act[j].unwrap(),
                m.forward_spx_t1(i),
            );
            match cells[cid] {
                CellKind::Infeasible => {}
                CellKind::Face1 { k0 } => {
                    add_proj(&mut m_gauge, ri, rj, &[k_to_act[k0].unwrap()], &[])
                }
                CellKind::Face2 { k_lo, k_hi } => {
                    let rks = [k_to_act[k_lo].unwrap(), k_to_act[k_hi].unwrap()];
                    let (d_lo, d_hi) = (m.spx_t2.support[k_lo] - fi, m.spx_t2.support[k_hi] - fi);
                    let norm = d_lo.hypot(d_hi);
                    if norm > 0.0 {
                        add_proj(
                            &mut m_gauge,
                            ri,
                            rj,
                            &rks,
                            &[vec![d_lo / norm, d_hi / norm]],
                        );
                    } else {
                        add_proj(&mut m_gauge, ri, rj, &rks, &[]);
                    }
                }
                CellKind::Interior {
                    scale_s, scale_v, ..
                } => {
                    let ks = &allowed_k[i];
                    let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
                    let rks: Vec<usize> = ks.iter().map(|&k| k_to_act[k].unwrap()).collect();
                    let mut a0: Vec<f64> = ks
                        .iter()
                        .map(|&k| (m.spx_t2.support[k] - fi) / scale_s)
                        .collect();
                    let mut a1: Vec<f64> = ks
                        .iter()
                        .map(|&k| {
                            (bregman_log_contract(m.spx_t2.support[k], fi, m.tau) - v2) / scale_v
                        })
                        .collect();
                    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(2);
                    let n0 = a0.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if n0 > 1e-15 {
                        a0.iter_mut().for_each(|x| *x /= n0);
                        for _ in 0..2 {
                            let dot: f64 = a0.iter().zip(&a1).map(|(x, y)| x * y).sum();
                            a1.iter_mut().zip(&a0).for_each(|(y, &x)| *y -= dot * x);
                        }
                        q_cols.push(a0);
                    }
                    let n1_v = a1.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if n1_v > 1e-15 {
                        a1.iter_mut().for_each(|x| *x /= n1_v);
                        q_cols.push(a1);
                    }
                    add_proj(&mut m_gauge, ri, rj, &rks, &q_cols);
                }
            }
        }

        let eig = SymmetricEigen::new(m_gauge);
        let null_tol = 1e-13 * eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let null_cols: Vec<usize> = (0..n_act)
            .filter(|&c| eig.eigenvalues[c] <= null_tol)
            .collect();
        let d_null = null_cols.len();

        // Deterministic pivot preference: u2 endpoints -> uV (extremes first) -> u2 interior (middle-out) -> u1.
        let mut cand_order = Vec::with_capacity(n_act);
        cand_order.extend(
            active_k
                .iter()
                .filter(|&&k| is_spx_endpoint_k[k])
                .map(|&k| k_to_act[k].unwrap()),
        );
        if nav >= 2 {
            cand_order.push(na1);
            cand_order.push(na1 + nav - 1);
            cand_order.extend((1..nav - 1).map(|p| na1 + p));
        } else if nav == 1 {
            cand_order.push(na1);
        }
        let mid_k = (n2 as isize - 1) / 2;
        let mut u2_int: Vec<(usize, usize)> = active_k
            .iter()
            .copied()
            .filter(|&k| !is_spx_endpoint_k[k])
            .map(|k| (k, k_to_act[k].unwrap()))
            .collect();
        u2_int.sort_by_key(|&(k, _)| ((k as isize - mid_k).abs(), k));
        cand_order.extend(u2_int.into_iter().map(|(_, act)| act));
        cand_order.extend(0..na1);

        let mut pinned_act = vec![false; n_act];
        if d_null > 0 {
            let mut basis: Vec<Vec<f64>> = Vec::with_capacity(d_null);
            while basis.len() < d_null {
                let mut max_norm = 0.0_f64;
                let mut cand_res = Vec::with_capacity(n_act - basis.len());
                for &col in &cand_order {
                    if pinned_act[col] {
                        continue;
                    }
                    let mut v: Vec<f64> = null_cols
                        .iter()
                        .map(|&nc| eig.eigenvectors[(col, nc)])
                        .collect();
                    for _ in 0..2 {
                        for b in &basis {
                            let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                            v.iter_mut().zip(b).for_each(|(x, &y)| *x -= dot * y);
                        }
                    }
                    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    max_norm = max_norm.max(norm);
                    cand_res.push((col, v, norm));
                }
                if max_norm <= 1e-12 {
                    return Err(JointSpxVixMotError::Numerical(
                        "gauge nullspace pivot selection failed",
                    ));
                }
                let thresh = 0.35 * max_norm;
                let (col, mut v, norm) =
                    cand_res.into_iter().find(|(_, _, n)| *n >= thresh).unwrap();
                v.iter_mut().for_each(|x| *x /= norm);
                basis.push(v);
                pinned_act[col] = true;
            }
        }

        // Assign free variable indices for (u_1, u_V, u_2).
        let mut n_free = 0usize;
        let mut assign_vars = |len: usize, act: &[usize], to_act: &[Option<usize>]| {
            let mut out = vec![None; len];
            for &idx in act {
                if !pinned_act[to_act[idx].unwrap()] {
                    out[idx] = Some(n_free);
                    n_free += 1;
                }
            }
            out
        };
        let u1_var = assign_vars(n1, active_i, &i_to_act);
        let uv_var = assign_vars(nv, active_j, &j_to_act);
        let u2_var = assign_vars(n2, active_k, &k_to_act);

        // Record shiftable (i, j) bipartite components (all u_1 free and 1 u_V pinned) for Sinkhorn shifts.
        let (mut adj_i, mut adj_j) = (vec![Vec::new(); n1], vec![Vec::new(); nv]);
        for &(i, j) in feasible_pairs {
            adj_i[i].push(j);
            adj_j[j].push(i);
        }
        let (mut vis_i, mut vis_j, mut uv_components) =
            (vec![false; n1], vec![false; nv], Vec::new());
        for &j_start in active_j {
            if vis_j[j_start] {
                continue;
            }
            let (mut comp_i, mut comp_j, mut stack_i, mut stack_j) =
                (Vec::new(), Vec::new(), Vec::new(), vec![j_start]);
            vis_j[j_start] = true;
            while !stack_j.is_empty() || !stack_i.is_empty() {
                while let Some(j) = stack_j.pop() {
                    comp_j.push(j);
                    for &i in &adj_j[j] {
                        if !vis_i[i] {
                            vis_i[i] = true;
                            stack_i.push(i);
                        }
                    }
                }
                while let Some(i) = stack_i.pop() {
                    comp_i.push(i);
                    for &j in &adj_i[i] {
                        if !vis_j[j] {
                            vis_j[j] = true;
                            stack_j.push(j);
                        }
                    }
                }
            }
            comp_i.sort_unstable();
            comp_j.sort_unstable();
            if comp_i.iter().all(|&i| u1_var[i].is_some()) {
                let pinned_js: Vec<usize> = comp_j
                    .iter()
                    .copied()
                    .filter(|&j| uv_var[j].is_none())
                    .collect();
                if pinned_js.len() == 1 {
                    uv_components.push((comp_i, comp_j, pinned_js[0]));
                }
            }
        }

        self.u1_var = u1_var;
        self.uv_var = uv_var;
        self.u2_var = u2_var;
        self.n_free = n_free;
        self.uv_components = uv_components;
        Ok(())
    }

    fn unpack_u(&self, u_free: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        self.unpack_u_t(u_free)
    }

    fn unpack_u_t<T: Real>(&self, u_free: &[T]) -> (Vec<T>, Vec<T>, Vec<T>) {
        let unpack = |vars: &[Option<usize>]| -> Vec<T> {
            vars.iter()
                .map(|v| v.map_or_else(T::zero, |idx| u_free[idx]))
                .collect()
        };
        (
            unpack(&self.u1_var),
            unpack(&self.uv_var),
            unpack(&self.u2_var),
        )
    }

    fn pack_u(&self, u1: &[f64], uv: &[f64], u2: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_free];
        for (vars, vals) in [(&self.u1_var, u1), (&self.uv_var, uv), (&self.u2_var, u2)] {
            for (v, &x) in vars.iter().zip(vals) {
                if let Some(idx) = *v {
                    out[idx] = x;
                }
            }
        }
        out
    }
}

/// Validates all static and joint SPX–VIX no-arbitrage pre-checks on `marginals`.
pub fn validate_joint_spx_vix_marginals<T: Real>(
    marginals: &JointSpxVixMarginals<T>,
) -> Result<JointSpxVixFeasibilitySummary, JointSpxVixMotError> {
    TapeScope::rollback_on_err(|| {
        if !marginals.all_lanes_finite() {
            return Err(JointSpxVixMotError::NonFinite);
        }
        let m_f64 = marginals.to_f64();
        let topo = JointSpxVixTopology::build(&m_f64)?;
        Ok(topo.summary)
    })
}

// ============================================================================
// Public Schrödinger Bridge Entry Points
// ============================================================================

/// Solves the untitled dispersion-constrained martingale Schrödinger bridge:
/// $$\min_{\pi \in \mathcal{M}_{\mathrm{VIX}}(\mu_1, \mu_V, \mu_2)} \varepsilon\,\mathrm{KL}(\pi \parallel \pi_0)$$
/// with exact 3-slice marginals, exact conditional SPX martingale, exact conditional CBOE VIX
/// log-contract dispersion, explicit zero-nullspace gauge pinning, and SVD-guarded `<T: Real>` IFT AD.
pub fn solve_joint_spx_vix_schrodinger_bridge<T: Real>(
    spec: &JointSpxVixBridgeSpec<T>,
) -> Result<JointSpxVixBridgeReport<T>, JointSpxVixMotError> {
    solve_joint_spx_vix_schrodinger_bridge_with_payoff(spec, |_, _, _| T::zero())
}

/// Solves the payoff-tilted dispersion-constrained martingale Schrödinger bridge:
/// $$\min_{\pi \in \mathcal{M}_{\mathrm{VIX}}(\mu_1, \mu_V, \mu_2)} \left(\mathbb{E}^\pi[g(S_{T_1}, V_{T_1}, S_{T_2})] + \varepsilon\,\mathrm{KL}(\pi \parallel \pi_0)\right)$$
/// with SVD-guarded `<T: Real>` Newton–IFT AD and [`TapeScope::rollback_on_err`].
/// After eliminating inactive states and fixed terminal laws, each dense
/// gauge or Hessian matrix is limited to 256 MiB.
pub fn solve_joint_spx_vix_schrodinger_bridge_with_payoff<T: Real, F>(
    spec: &JointSpxVixBridgeSpec<T>,
    payoff: F,
) -> Result<JointSpxVixBridgeReport<T>, JointSpxVixMotError>
where
    F: Fn(T, T, T) -> T,
{
    TapeScope::rollback_on_err(|| {
        PreparedBridge::new(
            &spec.marginals,
            &spec.prior,
            spec.epsilon,
            spec.max_iterations,
            spec.tolerance,
        )?
        .solve(payoff)
    })
}

// The two optimization directions share support, gauge, prior and static
// constraints. The LP reuses the same grid and checks every padded triple.
struct PreparedBridge<'a, T: Real> {
    marginals: &'a JointSpxVixMarginals<T>,
    primal: JointSpxVixMarginals<f64>,
    topology: JointSpxVixTopology,
    log_prior: Vec<T>,
    prior_primal: Vec<f64>,
    basis: CellBasisF64,
    epsilon: T,
    max_iterations: usize,
    tolerance: f64,
    active: bool,
}

impl<'a, T: Real> PreparedBridge<'a, T> {
    fn new(
        marginals: &'a JointSpxVixMarginals<T>,
        prior: &JointSpxVixPrior<T>,
        epsilon: T,
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<Self, JointSpxVixMotError> {
        if !epsilon.all_lanes_finite()
            || epsilon.val() <= 0.
            || max_iterations == 0
            || !tolerance.is_finite()
            || tolerance <= 0.
        {
            return Err(JointSpxVixMotError::InvalidInput(
                "require finite epsilon > 0, tolerance > 0, and max_iterations > 0",
            ));
        }
        if !marginals.all_lanes_finite() {
            return Err(JointSpxVixMotError::NonFinite);
        }
        let primal = marginals.to_f64();
        let mut topology = JointSpxVixTopology::build(&primal)?;
        let log_prior = build_log_prior_t(&topology, marginals, prior)?;
        let prior_primal = log_prior.iter().map(|x| x.val()).collect();
        if !topology.fixed_terminal_law() {
            topology.prepare_gauge(&primal)?;
        }
        let basis = CellBasisF64::build(&topology, &primal);
        let active = epsilon.has_nonzero_derivative_lanes()
            || marginals.has_nonzero_derivs()
            || matches!(prior, JointSpxVixPrior::Custom(w) if w.iter().any(Real::has_nonzero_derivative_lanes));
        Ok(Self {
            marginals,
            primal,
            topology,
            log_prior,
            prior_primal,
            basis,
            epsilon,
            max_iterations,
            tolerance,
            active,
        })
    }
    fn solve(
        &self,
        payoff: impl Fn(T, T, T) -> T,
    ) -> Result<JointSpxVixBridgeReport<T>, JointSpxVixMotError> {
        let topo = &self.topology;
        let total = topo.n1 * topo.nv * topo.n2;
        let mut range = PayoffRange::new();
        let mut payoff_t = vec![T::zero(); total];
        let mut payoff_f64 = vec![0.0; total];
        for &(i, j) in &topo.feasible_pairs {
            let s1 = self.marginals.spx_t1.support[i];
            let v = self.marginals.vix_t1.support[j];
            let base = (i * topo.nv + j) * topo.n2;
            for &k in &topo.allowed_k[i] {
                let g = payoff(s1, v, self.marginals.spx_t2.support[k]);
                if !g.all_lanes_finite() {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                range.add(g.val());
                payoff_f64[base + k] = g.val();
                payoff_t[base + k] = g;
            }
        }

        let cash = range.cash();
        if cash != 0. {
            for &(i, j) in &topo.feasible_pairs {
                let base = (i * topo.nv + j) * topo.n2;
                for &k in &topo.allowed_k[i] {
                    payoff_t[base + k] -= T::from_f64(cash);
                    payoff_f64[base + k] -= cash;
                }
            }
        }
        let mut report = if topo.fixed_terminal_law() {
            bridge_solver::fixed_terminal_report(
                topo,
                self.marginals,
                &self.log_prior,
                &payoff_t,
                self.epsilon,
            )?
        } else {
            let any_derivs = self.active || payoff_t.iter().any(Real::has_nonzero_derivative_lanes);
            let conv = solve_reduced_bridge_core(
                topo,
                &self.basis,
                &self.primal,
                &self.prior_primal,
                &payoff_f64,
                self.epsilon.val(),
                self.max_iterations,
                self.tolerance,
            )?;
            lift_and_assemble_bridge_report(
                topo,
                self.marginals,
                &self.log_prior,
                &payoff_t,
                self.epsilon,
                &conv,
                any_derivs,
            )?
        };
        if cash != 0. {
            for value in report
                .dual_hedge
                .static_spx_t1
                .iter_mut()
                .chain([&mut report.objective_value, &mut report.payoff_expectation])
            {
                *value += T::from_f64(cash);
                if !value.all_lanes_finite() {
                    return Err(JointSpxVixMotError::NonFinite);
                }
            }
        }
        Ok(report)
    }
}

// ============================================================================
// Public Joint SPX-VIX MOT Bounds Entry Points
// ============================================================================

/// Solves model-free lower and upper bounds $\inf/\sup_{\pi \in \mathcal{M}_{\mathrm{VIX}}} \mathbb{E}^\pi\[g\]$
/// for a built-in [`JointSpxVixPayoff`] via entropic Schrödinger tilting (`<T: Real>` IFT AD)
/// and optional exact `microlp` LP strong-duality cross-certification.
pub fn solve_joint_spx_vix_mot_bounds<T: Real>(
    spec: &JointSpxVixMotBoundsSpec<T>,
    payoff: &JointSpxVixPayoff<T>,
) -> Result<JointSpxVixMotBoundsReport<T>, JointSpxVixMotError> {
    TapeScope::rollback_on_err(|| {
        validate_builtin_payoff(payoff)?;
        let tau = spec.marginals.tau;
        let carry = spec.marginals.carry_factor;
        solve_joint_spx_vix_mot_bounds_with_payoff(spec, |s1, v, s2| {
            eval_builtin_payoff(payoff, tau, carry, s1, v, s2)
        })
    })
}

/// Solves model-free lower and upper bounds $\inf/\sup_{\pi \in \mathcal{M}_{\mathrm{VIX}}} \mathbb{E}^\pi\[g\]$
/// for a custom joint payoff closure `payoff(s1, vix, s2)` with SVD-guarded `<T: Real>` IFT AD
/// and optional exact `microlp` LP cross-certification.
pub fn solve_joint_spx_vix_mot_bounds_with_payoff<T: Real, F>(
    spec: &JointSpxVixMotBoundsSpec<T>,
    payoff: F,
) -> Result<JointSpxVixMotBoundsReport<T>, JointSpxVixMotError>
where
    F: Fn(T, T, T) -> T,
{
    TapeScope::rollback_on_err(|| {
        let bridge = PreparedBridge::new(
            &spec.marginals,
            &spec.prior,
            spec.epsilon,
            spec.max_iterations,
            spec.tolerance,
        )?;
        let low = bridge.solve(&payoff)?;
        let up_neg = bridge.solve(|s, v, y| -payoff(s, v, y))?;
        let mut upper_hedge = up_neg.dual_hedge;
        for value in upper_hedge
            .static_spx_t1
            .iter_mut()
            .chain(&mut upper_hedge.static_vix_t1)
            .chain(&mut upper_hedge.static_spx_t2)
            .chain(&mut upper_hedge.dynamic_spx_delta)
            .chain(&mut upper_hedge.dynamic_var_hedge)
        {
            *value = -*value;
        }
        let lower_vanilla_portfolios = low
            .dual_hedge
            .checked_vanilla_portfolios(&spec.marginals, low.objective_value.val())?;
        let upper_vanilla_portfolios = upper_hedge
            .checked_vanilla_portfolios(&spec.marginals, up_neg.objective_value.val())?;

        let lp_certification = if spec.certify_lp {
            Some(TapeScope::probe(|| {
                certify_lp_on_grid(&bridge.topology, &bridge.primal, |s, v, y| {
                    payoff(T::from_f64(s), T::from_f64(v), T::from_f64(y)).val()
                })
            })?)
        } else {
            None
        };

        let max_marginal_error = low
            .max_spx_t1_marginal_error
            .max(low.max_vix_t1_marginal_error)
            .max(low.max_spx_t2_marginal_error)
            .max(up_neg.max_spx_t1_marginal_error)
            .max(up_neg.max_vix_t1_marginal_error)
            .max(up_neg.max_spx_t2_marginal_error);
        let max_spx_martingale_error = low
            .max_spx_martingale_error
            .max(up_neg.max_spx_martingale_error);
        let max_vix_dispersion_error = low
            .max_vix_dispersion_error
            .max(up_neg.max_vix_dispersion_error);

        Ok(JointSpxVixMotBoundsReport {
            entropic_lower_objective: low.objective_value,
            entropic_upper_objective: -up_neg.objective_value,
            lower_primal_expectation: low.payoff_expectation,
            upper_primal_expectation: -up_neg.payoff_expectation,
            lower_hedge: low.dual_hedge,
            upper_hedge,
            lower_vanilla_portfolios,
            upper_vanilla_portfolios,
            max_marginal_error,
            max_spx_martingale_error,
            max_vix_dispersion_error,
            lp_certification,
        })
    })
}
