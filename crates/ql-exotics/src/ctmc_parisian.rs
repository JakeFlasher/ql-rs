//! Continuous-Time Markov Chain (`CTMC`) Parisian, Two-Sided Double Parisian,
//! and American Parisian option pricing engine.
//!
//! Implements the piecewise-uniform (`PU`) grid design, Lo–Skindilias conservative
//! $M$-matrix generator discretization, excursion Laplace system, fast $O(mn)$
//! tridiagonal $2\times 2$ Schur-complement diffusion reduction, and Abate–Whitt
//! Euler Laplace inversion of Zhang & Li (`arXiv:2107.06605`), together with the
//! conditional American optimal-stopping coupling of Liu, Yang & Zhang
//! (`arXiv:2503.11053`, Theorem 3.1).

use ql_ad::Real;
use ql_instruments::OptionType;
use thiserror::Error;

/// Errors returned by the CTMC Parisian pricing engines.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum CtmcParisianError {
    /// One or more scalar or AD lanes contain `NaN` or `±Infinity`.
    #[error("non-finite parameter in `{field}`")]
    NonFiniteInput {
        /// Name of the invalid input field.
        field: &'static str,
    },
    /// A financial or numerical parameter lies outside its valid domain.
    #[error("invalid `{field}` = {value}: expected {requirement}")]
    InvalidParameter {
        /// Name of the invalid input field.
        field: &'static str,
        /// Observed primal value.
        value: f64,
        /// Domain requirement description.
        requirement: &'static str,
    },
    /// The spatial CTMC grid has fewer than the minimum 16 states.
    #[error("grid_states = {grid_states} must be at least 16")]
    GridTooSmall {
        /// Requested state count.
        grid_states: usize,
    },
    /// The requested solver mode is incompatible with the Markov dynamics.
    #[error("solver mode `{mode}` is incompatible with dynamics `{dynamics}`")]
    IncompatibleSolverMode {
        /// Solver mode name.
        mode: &'static str,
        /// Dynamics variant name.
        dynamics: &'static str,
    },
    /// A row of the CTMC generator violates non-negative off-diagonals or zero row sum.
    #[error(
        "non-conservative generator row {row}: min off-diagonal = {min_off_diag:.3e}, row sum = {row_sum:.3e}"
    )]
    NonConservativeGenerator {
        /// Offending generator row index.
        row: usize,
        /// Minimum off-diagonal entry in that row.
        min_off_diag: f64,
        /// Sum of all entries in that row.
        row_sum: f64,
    },
    /// A complex or real linear solve encountered a singular pivot.
    #[error("singular linear system encountered during CTMC Laplace solve")]
    SingularLinearSystem,
}

/// Underlying 1D Markov or regime-switching dynamics approximated by the CTMC.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CtmcMarkovDynamics<T: Real> {
    /// Geometric Brownian motion $\mathrm{d}S_t = (r - q) S_t\,\mathrm{d}t + \sigma S_t\,\mathrm{d}W_t$.
    BlackScholes {
        /// Constant volatility $\sigma > 0$.
        vol: T,
    },
    /// Constant Elasticity of Variance $\mathrm{d}S_t = (r - q) S_t\,\mathrm{d}t + \alpha S_t^\beta\,\mathrm{d}W_t$.
    Cev {
        /// Scale parameter $\alpha > 0$.
        alpha: T,
        /// Elasticity exponent $\beta \ge 0$ ($\beta = 1$ recovers Black–Scholes).
        beta: T,
    },
    /// Kou double-exponential jump-diffusion in log-spot.
    KouJump {
        /// Diffusion volatility $\sigma > 0$.
        sigma: T,
        /// Poisson jump arrival intensity $\lambda \ge 0$.
        lambda: T,
        /// Upward jump probability $p_{\text{up}} \in [0, 1]$.
        p_up: T,
        /// Upward exponential decay rate $\eta_{\text{up}} > 1$.
        eta_up: T,
        /// Downward exponential decay rate $\eta_{\text{down}} > 0$.
        eta_down: T,
    },
    /// Madan–Carr–Chang pure-jump Variance Gamma process in log-spot.
    VarianceGamma {
        /// Brownian-subordinator volatility $\sigma > 0$.
        sigma: T,
        /// Subordinator drift / skewness $\theta$.
        theta: T,
        /// Gamma variance rate $\nu > 0$ satisfying $1 - \theta\nu - \frac{1}{2}\sigma^2\nu > 0$.
        nu: T,
    },
    /// Two-state continuous-time Markov-modulated Black–Scholes model.
    RegimeSwitchingBs {
        /// Regime volatilities $[\sigma_0, \sigma_1]$ with $\sigma_k > 0$.
        vols: [T; 2],
        /// Transition intensity $q_{01} \ge 0$ from regime `0` to regime `1`.
        q01: T,
        /// Transition intensity $q_{10} \ge 0$ from regime `1` to regime `0`.
        q10: T,
        /// Initial regime index in `{0, 1}`.
        initial_regime: usize,
    },
    /// Cox–Ingersoll–Ross short-rate diffusion $\mathrm{d}r_t = \kappa(\theta - r_t)\,\mathrm{d}t + \sigma\sqrt{r_t}\,\mathrm{d}W_t$
    /// with stochastic short-rate discounting $e^{-\int_0^T (r_{\text{spread}} + r_s)\,\mathrm{d}s}$.
    CirShortRate {
        /// Mean-reversion speed $\kappa > 0$.
        kappa: T,
        /// Long-run mean rate $\theta > 0$.
        theta: T,
        /// Volatility of short rate $\sigma > 0$.
        sigma: T,
    },
}

impl<T: Real> CtmcMarkovDynamics<T> {
    fn is_pure_diffusion(&self) -> bool {
        matches!(
            self,
            Self::BlackScholes { .. } | Self::Cev { .. } | Self::CirShortRate { .. }
        )
    }

    fn is_cir(&self) -> bool {
        matches!(self, Self::CirShortRate { .. })
    }

    fn name(&self) -> &'static str {
        match self {
            Self::BlackScholes { .. } => "BlackScholes",
            Self::Cev { .. } => "Cev",
            Self::KouJump { .. } => "KouJump",
            Self::VarianceGamma { .. } => "VarianceGamma",
            Self::RegimeSwitchingBs { .. } => "RegimeSwitchingBs",
            Self::CirShortRate { .. } => "CirShortRate",
        }
    }
}

/// Single-barrier Parisian excursion direction and knock-in/out style.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtmcParisianSide {
    /// Activated once a continuous excursion strictly below $L$ reaches duration $D$.
    DownAndIn,
    /// Cancelled once a continuous excursion strictly below $L$ reaches duration $D$.
    DownAndOut,
    /// Activated once a continuous excursion strictly above $L$ reaches duration $D$.
    UpAndIn,
    /// Cancelled once a continuous excursion strictly above $L$ reaches duration $D$.
    UpAndOut,
}

impl CtmcParisianSide {
    fn is_down(self) -> bool {
        matches!(self, Self::DownAndIn | Self::DownAndOut)
    }

    fn is_knock_in(self) -> bool {
        matches!(self, Self::DownAndIn | Self::UpAndIn)
    }
}

/// Two-sided Double Parisian knock-in or knock-out style ($\tau_{L, D_1}^- \wedge \tau_{U, D_2}^+$).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtmcDoubleParisianSide {
    /// Activated when either the lower or upper Parisian excursion clock reaches its window.
    KnockIn,
    /// Extinguished when either the lower or upper Parisian excursion clock reaches its window.
    KnockOut,
}

/// Linear-algebra solver strategy for the excursion Laplace system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtmcSolverMode {
    /// Automatically selects `TridiagonalSchur` for pure 1D diffusions and `DenseJumpDiffusion`
    /// for jump-diffusion / pure-jump / regime-switching dynamics.
    Auto,
    /// Full dense Padé matrix exponential $\mathbf{V}(D)$ and complex LU block-excursion solve.
    DenseJumpDiffusion,
    /// $O(mn)$ tridiagonal $2\times 2$ (or $4\times 4$ double-barrier) Schur-complement
    /// reduction with Feng–Linetsky extrapolated $m$-step Thomas resolvent stepping.
    TridiagonalSchur {
        /// Base number of implicit resolvent sub-steps $m \ge 1$ over duration $D$.
        resolvent_steps: usize,
    },
}

/// Abate–Whitt Euler summation configuration for numerical Bromwich Laplace inversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcEulerConfig {
    /// Bromwich contour damping parameter $A$ (typically $15.0\text{--}18.4$).
    pub damping_a: f64,
    /// Binomial Euler averaging order $k_1 \ge 1$.
    pub euler_k1: usize,
    /// Truncation offset $k_2 \ge 1$ prior to Euler averaging (total nodes $1 + k_1 + k_2$).
    pub euler_k2: usize,
}

impl Default for CtmcEulerConfig {
    fn default() -> Self {
        Self {
            damping_a: 16.5,
            euler_k1: 20,
            euler_k2: 20,
        }
    }
}

/// Specification for a single-barrier European Parisian option under a CTMC model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcParisianSpec<T: Real> {
    /// Call or Put terminal payoff.
    pub option_type: OptionType,
    /// Excursion direction and knock-in / knock-out style.
    pub side: CtmcParisianSide,
    /// Initial underlying spot $S_0 > 0$ (or initial short rate $r_0 > 0$ for `CirShortRate`).
    pub spot: T,
    /// Option strike $K > 0$.
    pub strike: T,
    /// Continuous excursion barrier level $L > 0$.
    pub barrier: T,
    /// Cash rebate paid upon Parisian knock-out (zero for standard parity).
    pub rebate: T,
    /// Required consecutive excursion duration $D > 0$.
    pub window_duration: T,
    /// Risk-free discount rate $r$ (or flat spread shift for `CirShortRate`).
    pub rate: T,
    /// Continuous dividend yield $q$ (ignored by `CirShortRate`).
    pub div_yield: T,
    /// Time to maturity $T > 0$.
    pub expiry: T,
    /// Underlying Markov process specification.
    pub dynamics: CtmcMarkovDynamics<T>,
    /// Number of spatial CTMC states per regime ($n \ge 16$).
    pub grid_states: usize,
    /// Excursion linear-system solver mode.
    pub solver_mode: CtmcSolverMode,
    /// Abate–Whitt Euler Laplace inversion parameters.
    pub euler: CtmcEulerConfig,
}

/// Specification for a two-sided Double Parisian option ($\tau_{L, D_1}^- \wedge \tau_{U, D_2}^+$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcDoubleParisianSpec<T: Real> {
    /// Call or Put terminal payoff.
    pub option_type: OptionType,
    /// Double knock-in or double knock-out style.
    pub side: CtmcDoubleParisianSide,
    /// Initial spot $S_0 > 0$ (or short rate $r_0 > 0$).
    pub spot: T,
    /// Option strike $K > 0$.
    pub strike: T,
    /// Lower excursion barrier $L > 0$.
    pub lower_barrier: T,
    /// Upper excursion barrier $U > L$.
    pub upper_barrier: T,
    /// Consecutive excursion duration $D_1 > 0$ required below $L$.
    pub lower_window: T,
    /// Consecutive excursion duration $D_2 > 0$ required above $U$.
    pub upper_window: T,
    /// Cash rebate paid upon double knock-out.
    pub rebate: T,
    /// Risk-free discount rate $r$.
    pub rate: T,
    /// Continuous dividend yield $q$.
    pub div_yield: T,
    /// Time to maturity $T > 0$.
    pub expiry: T,
    /// Underlying Markov process specification.
    pub dynamics: CtmcMarkovDynamics<T>,
    /// Number of spatial CTMC states per regime ($n \ge 16$).
    pub grid_states: usize,
    /// Excursion linear-system solver mode.
    pub solver_mode: CtmcSolverMode,
    /// Abate–Whitt Euler Laplace inversion parameters.
    pub euler: CtmcEulerConfig,
}

/// Specification for a knock-in American Parisian option (Liu, Yang & Zhang `2503.11053`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcAmericanParisianSpec<T: Real> {
    /// Call or Put exercise payoff.
    pub option_type: OptionType,
    /// Knock-in Parisian side (`DownAndIn` or `UpAndIn`).
    pub side: CtmcParisianSide,
    /// Initial underlying spot $S_0 > 0$ (or short rate $r_0 > 0$).
    pub spot: T,
    /// Exercise strike $K > 0$.
    pub strike: T,
    /// Excursion barrier $L > 0$.
    pub barrier: T,
    /// Consecutive excursion duration $D > 0$ required to activate early-exercise rights.
    pub window_duration: T,
    /// Risk-free discount rate $r$.
    pub rate: T,
    /// Continuous dividend yield $q$.
    pub div_yield: T,
    /// Time to maturity $T > 0$.
    pub expiry: T,
    /// Underlying Markov process specification.
    pub dynamics: CtmcMarkovDynamics<T>,
    /// Number of spatial CTMC states per regime ($n \ge 16$).
    pub grid_states: usize,
    /// Number of backward American LCP time steps $M \ge 8$ on $[0, T]$.
    pub exercise_steps: usize,
    /// Excursion linear-system solver mode.
    pub solver_mode: CtmcSolverMode,
    /// Abate–Whitt Euler Laplace inversion parameters.
    pub euler: CtmcEulerConfig,
}

/// Valuation report for European single-barrier and two-sided Parisian CTMC engines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcParisianReport<T: Real> {
    /// Requested Parisian option price (matching `side`).
    pub price: T,
    /// Parisian knock-in option price.
    pub knock_in_price: T,
    /// Parisian knock-out option price (including any knock-out rebate).
    pub knock_out_price: T,
    /// Vanilla European option price under the identical CTMC generator.
    pub ctmc_european_price: T,
    /// Total number of spatial grid states per regime used in the valuation.
    pub grid_states: usize,
    /// Whether the fast $O(mn)$ tridiagonal Schur-complement diffusion solver was used.
    pub used_schur_reduction: bool,
}

/// Valuation report for the American knock-in Parisian CTMC engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcAmericanParisianReport<T: Real> {
    /// American knock-in Parisian option price.
    pub price: T,
    /// Corresponding European knock-in Parisian price on the identical CTMC grid.
    pub european_parisian_price: T,
    /// Vanilla American option price at $t = 0$ on the identical CTMC grid.
    pub vanilla_american_price: T,
    /// Early-exercise premium over the European knock-in Parisian price.
    pub early_exercise_premium: T,
    /// Number of spatial grid states per regime.
    pub grid_states: usize,
    /// Whether the fast $O(mn)$ tridiagonal Schur-complement diffusion solver was used.
    pub used_schur_reduction: bool,
}

// ============================================================================
// Validation helpers
// ============================================================================

fn check_finite<T: Real>(x: T, field: &'static str) -> Result<(), CtmcParisianError> {
    if !x.all_lanes_finite() {
        return Err(CtmcParisianError::NonFiniteInput { field });
    }
    Ok(())
}

fn check_positive<T: Real>(x: T, field: &'static str) -> Result<(), CtmcParisianError> {
    check_finite(x, field)?;
    if x.val() <= 0.0 {
        return Err(CtmcParisianError::InvalidParameter {
            field,
            value: x.val(),
            requirement: "> 0",
        });
    }
    Ok(())
}

fn validate_euler(euler: &CtmcEulerConfig) -> Result<(), CtmcParisianError> {
    if !euler.damping_a.is_finite() {
        return Err(CtmcParisianError::NonFiniteInput { field: "damping_a" });
    }
    if !(2.0..=40.0).contains(&euler.damping_a) {
        return Err(CtmcParisianError::InvalidParameter {
            field: "damping_a",
            value: euler.damping_a,
            requirement: "in [2.0, 40.0]",
        });
    }
    if euler.euler_k1 == 0 || euler.euler_k2 == 0 {
        return Err(CtmcParisianError::InvalidParameter {
            field: "euler_k1/euler_k2",
            value: euler.euler_k1.min(euler.euler_k2) as f64,
            requirement: ">= 1",
        });
    }
    Ok(())
}

fn validate_dynamics<T: Real>(
    dyn_spec: &CtmcMarkovDynamics<T>,
    solver_mode: CtmcSolverMode,
) -> Result<Option<usize>, CtmcParisianError> {
    match *dyn_spec {
        CtmcMarkovDynamics::BlackScholes { vol } => {
            check_positive(vol, "vol")?;
        }
        CtmcMarkovDynamics::Cev { alpha, beta } => {
            check_positive(alpha, "alpha")?;
            check_finite(beta, "beta")?;
            if beta.val() < 0.0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "beta",
                    value: beta.val(),
                    requirement: ">= 0",
                });
            }
        }
        CtmcMarkovDynamics::KouJump {
            sigma,
            lambda,
            p_up,
            eta_up,
            eta_down,
        } => {
            check_positive(sigma, "sigma")?;
            check_finite(lambda, "lambda")?;
            check_finite(p_up, "p_up")?;
            check_finite(eta_up, "eta_up")?;
            check_positive(eta_down, "eta_down")?;
            if lambda.val() < 0.0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "lambda",
                    value: lambda.val(),
                    requirement: ">= 0",
                });
            }
            if !(0.0..=1.0).contains(&p_up.val()) {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "p_up",
                    value: p_up.val(),
                    requirement: "in [0, 1]",
                });
            }
            if eta_up.val() <= 1.0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "eta_up",
                    value: eta_up.val(),
                    requirement: "> 1 (finite exponential jump moment)",
                });
            }
        }
        CtmcMarkovDynamics::VarianceGamma { sigma, theta, nu } => {
            check_positive(sigma, "sigma")?;
            check_finite(theta, "theta")?;
            check_positive(nu, "nu")?;
            let mart = 1.0 - theta.val() * nu.val() - 0.5 * sigma.val() * sigma.val() * nu.val();
            if !mart.is_finite() || mart <= 0.0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "1 - theta*nu - 0.5*sigma^2*nu",
                    value: mart,
                    requirement: "> 0 (finite VG exponential moment)",
                });
            }
        }
        CtmcMarkovDynamics::RegimeSwitchingBs {
            vols,
            q01,
            q10,
            initial_regime,
        } => {
            check_positive(vols[0], "vols[0]")?;
            check_positive(vols[1], "vols[1]")?;
            check_finite(q01, "q01")?;
            check_finite(q10, "q10")?;
            if q01.val() < 0.0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "q01",
                    value: q01.val(),
                    requirement: ">= 0",
                });
            }
            if q10.val() < 0.0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "q10",
                    value: q10.val(),
                    requirement: ">= 0",
                });
            }
            if initial_regime >= 2 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "initial_regime",
                    value: initial_regime as f64,
                    requirement: "in {0, 1}",
                });
            }
        }
        CtmcMarkovDynamics::CirShortRate {
            kappa,
            theta,
            sigma,
        } => {
            check_positive(kappa, "kappa")?;
            check_positive(theta, "theta")?;
            check_positive(sigma, "sigma")?;
        }
    }

    match solver_mode {
        CtmcSolverMode::Auto => {
            if dyn_spec.is_pure_diffusion() {
                Ok(Some(48))
            } else {
                Ok(None)
            }
        }
        CtmcSolverMode::DenseJumpDiffusion => Ok(None),
        CtmcSolverMode::TridiagonalSchur { resolvent_steps } => {
            if !dyn_spec.is_pure_diffusion() {
                return Err(CtmcParisianError::IncompatibleSolverMode {
                    mode: "TridiagonalSchur",
                    dynamics: dyn_spec.name(),
                });
            }
            if resolvent_steps == 0 {
                return Err(CtmcParisianError::InvalidParameter {
                    field: "resolvent_steps",
                    value: 0.0,
                    requirement: ">= 1",
                });
            }
            Ok(Some(resolvent_steps))
        }
    }
}

/// Validates that a dense square CTMC generator matrix $\mathbf{G}$ has non-negative
/// off-diagonal intensities and zero row sums.
pub fn validate_conservative_generator<T: Real>(g: &[Vec<T>]) -> Result<(), CtmcParisianError> {
    let n = g.len();
    for (i, row) in g.iter().enumerate() {
        if row.len() != n {
            return Err(CtmcParisianError::InvalidParameter {
                field: "generator_cols",
                value: row.len() as f64,
                requirement: "square matrix",
            });
        }
        let mut min_off = 0.0_f64;
        let mut sum = 0.0_f64;
        let mut diag_abs = 0.0_f64;
        for (j, &entry) in row.iter().enumerate() {
            if !entry.all_lanes_finite() {
                return Err(CtmcParisianError::NonFiniteInput { field: "generator" });
            }
            let v = entry.val();
            sum += v;
            if i == j {
                diag_abs = v.abs();
            } else if v < min_off {
                min_off = v;
            }
        }
        let tol = 1e-10 * (1.0 + diag_abs);
        if min_off < -1e-12 || sum.abs() > tol {
            return Err(CtmcParisianError::NonConservativeGenerator {
                row: i,
                min_off_diag: min_off,
                row_sum: sum,
            });
        }
    }
    Ok(())
}

// ============================================================================
// Complex scalar over `T: Real` and linear algebra kernels
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Cplx<T: Real> {
    re: T,
    im: T,
}

impl<T: Real> Cplx<T> {
    #[inline]
    fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline]
    fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline]
    fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    fn div(self, rhs: Self) -> Result<Self, CtmcParisianError> {
        let br = rhs.re.val().abs();
        let bi = rhs.im.val().abs();
        if br.max(bi) < 1e-300 {
            return Err(CtmcParisianError::SingularLinearSystem);
        }
        if br >= bi {
            let r = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * r;
            Ok(Self {
                re: (self.re + self.im * r) / den,
                im: (self.im - self.re * r) / den,
            })
        } else {
            let r = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * r;
            Ok(Self {
                re: (self.re * r + self.im) / den,
                im: (self.im * r - self.re) / den,
            })
        }
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.re.exp();
        Self {
            re: e * self.im.cos(),
            im: e * self.im.sin(),
        }
    }

    #[inline]
    fn abs_val(self) -> f64 {
        self.re.val().hypot(self.im.val())
    }
}

/// Pre-factored real tridiagonal solver for repeated $O(n)$ resolvent sweeps.
struct RealTridiagFactor<T: Real> {
    lower: Vec<T>,
    inv_den: Vec<T>,
    c_star: Vec<T>,
}

impl<T: Real> RealTridiagFactor<T> {
    fn factor(lower: &[T], diag: &[T], upper: &[T]) -> Result<Self, CtmcParisianError> {
        let n = diag.len();
        let mut inv_den = vec![T::zero(); n];
        let mut c_star = vec![T::zero(); n.saturating_sub(1)];
        if n == 0 {
            return Ok(Self {
                lower: Vec::new(),
                inv_den,
                c_star,
            });
        }
        if diag[0].val().abs() < 1e-300 {
            return Err(CtmcParisianError::SingularLinearSystem);
        }
        inv_den[0] = T::one() / diag[0];
        if n > 1 {
            c_star[0] = upper[0] * inv_den[0];
        }
        for i in 1..n {
            let den = diag[i] - lower[i - 1] * c_star[i - 1];
            if den.val().abs() < 1e-300 {
                return Err(CtmcParisianError::SingularLinearSystem);
            }
            inv_den[i] = T::one() / den;
            if i + 1 < n {
                c_star[i] = upper[i] * inv_den[i];
            }
        }
        Ok(Self {
            lower: lower.to_vec(),
            inv_den,
            c_star,
        })
    }

    #[inline]
    fn solve_real_in_place(&self, x: &mut [T]) {
        let n = self.inv_den.len();
        if n == 0 {
            return;
        }
        x[0] *= self.inv_den[0];
        for i in 1..n {
            x[i] = (x[i] - self.lower[i - 1] * x[i - 1]) * self.inv_den[i];
        }
        for i in (0..n.saturating_sub(1)).rev() {
            x[i] -= self.c_star[i] * x[i + 1];
        }
    }

    #[inline]
    fn solve_complex_in_place(&self, x: &mut [Cplx<T>]) {
        let n = self.inv_den.len();
        if n == 0 {
            return;
        }
        x[0] = x[0].scale(self.inv_den[0]);
        for i in 1..n {
            x[i] = x[i]
                .sub(x[i - 1].scale(self.lower[i - 1]))
                .scale(self.inv_den[i]);
        }
        for i in (0..n.saturating_sub(1)).rev() {
            x[i] = x[i].sub(x[i + 1].scale(self.c_star[i]));
        }
    }
}

/// Feng–Linetsky 3-level $(m, 2m, 4m)$ extrapolated Thomas resolvent operator
/// approximating $\exp(t \mathbf{A}_{\text{sub}}) \mathbf{b}$ in $O(m n)$ with $O(m^{-3})$ accuracy.
struct TridiagResolventExp<T: Real> {
    m1: usize,
    f1: RealTridiagFactor<T>,
    f2: RealTridiagFactor<T>,
    f4: RealTridiagFactor<T>,
}

impl<T: Real> TridiagResolventExp<T> {
    fn build(
        lower: &[T],
        diag: &[T],
        upper: &[T],
        duration: T,
        base_steps: usize,
    ) -> Result<Self, CtmcParisianError> {
        let n = diag.len();
        let m1 = base_steps.max(4);
        let mk_factor = |steps: usize| -> Result<RealTridiagFactor<T>, CtmcParisianError> {
            let dt = duration / (steps as f64);
            let lo: Vec<T> = lower.iter().map(|&v| -dt * v).collect();
            let dg: Vec<T> = (0..n).map(|i| T::one() - dt * diag[i]).collect();
            let up: Vec<T> = upper.iter().map(|&v| -dt * v).collect();
            RealTridiagFactor::factor(&lo, &dg, &up)
        };
        Ok(Self {
            m1,
            f1: mk_factor(m1)?,
            f2: mk_factor(2 * m1)?,
            f4: mk_factor(4 * m1)?,
        })
    }

    fn apply_real(&self, rhs: &[T]) -> Vec<T> {
        let mut y1 = rhs.to_vec();
        for _ in 0..self.m1 {
            self.f1.solve_real_in_place(&mut y1);
        }
        let mut y2 = rhs.to_vec();
        for _ in 0..(2 * self.m1) {
            self.f2.solve_real_in_place(&mut y2);
        }
        let mut y4 = rhs.to_vec();
        for _ in 0..(4 * self.m1) {
            self.f4.solve_real_in_place(&mut y4);
        }
        (0..rhs.len())
            .map(|i| (y4[i] * 8.0 - y2[i] * 6.0 + y1[i]) / 3.0)
            .collect()
    }

    fn apply_complex(&self, rhs: &[Cplx<T>]) -> Vec<Cplx<T>> {
        let mut y1 = rhs.to_vec();
        for _ in 0..self.m1 {
            self.f1.solve_complex_in_place(&mut y1);
        }
        let mut y2 = rhs.to_vec();
        for _ in 0..(2 * self.m1) {
            self.f2.solve_complex_in_place(&mut y2);
        }
        let mut y4 = rhs.to_vec();
        for _ in 0..(4 * self.m1) {
            self.f4.solve_complex_in_place(&mut y4);
        }
        let inv3 = T::from_f64(1.0 / 3.0);
        (0..rhs.len())
            .map(|i| {
                let re = y4[i].re * 8.0 - y2[i].re * 6.0 + y1[i].re;
                let im = y4[i].im * 8.0 - y2[i].im * 6.0 + y1[i].im;
                Cplx { re, im }.scale(inv3)
            })
            .collect()
    }
}

fn solve_complex_tridiag<T: Real>(
    lower: &[Cplx<T>],
    diag: &[Cplx<T>],
    upper: &[Cplx<T>],
    rhs: &[Cplx<T>],
) -> Result<Vec<Cplx<T>>, CtmcParisianError> {
    let n = diag.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut c_star = vec![Cplx::zero(); n.saturating_sub(1)];
    let mut out = vec![Cplx::zero(); n];
    if n > 1 {
        c_star[0] = upper[0].div(diag[0])?;
    }
    out[0] = rhs[0].div(diag[0])?;
    for i in 1..n {
        let den = diag[i].sub(lower[i - 1].mul(c_star[i - 1]));
        if i + 1 < n {
            c_star[i] = upper[i].div(den)?;
        }
        out[i] = rhs[i].sub(lower[i - 1].mul(out[i - 1])).div(den)?;
    }
    for i in (0..n.saturating_sub(1)).rev() {
        out[i] = out[i].sub(c_star[i].mul(out[i + 1]));
    }
    Ok(out)
}

struct ComplexLu<T: Real> {
    lu: Vec<Cplx<T>>,
    piv: Vec<usize>,
    n: usize,
}

impl<T: Real> ComplexLu<T> {
    fn factor(mut lu: Vec<Cplx<T>>, n: usize) -> Result<Self, CtmcParisianError> {
        let mut piv: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut p = k;
            let mut max_abs = lu[k * n + k].abs_val();
            for i in (k + 1)..n {
                let cand = lu[i * n + k].abs_val();
                if cand > max_abs {
                    max_abs = cand;
                    p = i;
                }
            }
            if max_abs < 1e-300 {
                return Err(CtmcParisianError::SingularLinearSystem);
            }
            if p != k {
                piv.swap(k, p);
                for j in 0..n {
                    lu.swap(k * n + j, p * n + j);
                }
            }
            let piv_val = lu[k * n + k];
            for i in (k + 1)..n {
                let mult = lu[i * n + k].div(piv_val)?;
                lu[i * n + k] = mult;
                if mult.abs_val() > 0.0 {
                    for j in (k + 1)..n {
                        let prod = mult.mul(lu[k * n + j]);
                        lu[i * n + j] = lu[i * n + j].sub(prod);
                    }
                }
            }
        }
        Ok(Self { lu, piv, n })
    }

    fn solve_vec(&self, rhs: &[Cplx<T>]) -> Result<Vec<Cplx<T>>, CtmcParisianError> {
        let n = self.n;
        let mut x: Vec<Cplx<T>> = (0..n).map(|i| rhs[self.piv[i]]).collect();
        for i in 1..n {
            let mut s = x[i];
            let row = i * n;
            for j in 0..i {
                s = s.sub(self.lu[row + j].mul(x[j]));
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            let row = i * n;
            for j in (i + 1)..n {
                s = s.sub(self.lu[row + j].mul(x[j]));
            }
            x[i] = s.div(self.lu[row + i])?;
        }
        Ok(x)
    }
}

struct RealLu<T: Real> {
    lu: Vec<T>,
    piv: Vec<usize>,
    n: usize,
}

impl<T: Real> RealLu<T> {
    fn factor(mut lu: Vec<T>, n: usize) -> Result<Self, CtmcParisianError> {
        let mut piv: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut p = k;
            let mut max_abs = lu[k * n + k].val().abs();
            for i in (k + 1)..n {
                let cand = lu[i * n + k].val().abs();
                if cand > max_abs {
                    max_abs = cand;
                    p = i;
                }
            }
            if max_abs < 1e-300 {
                return Err(CtmcParisianError::SingularLinearSystem);
            }
            if p != k {
                piv.swap(k, p);
                for j in 0..n {
                    lu.swap(k * n + j, p * n + j);
                }
            }
            let inv_piv = T::one() / lu[k * n + k];
            for i in (k + 1)..n {
                let mult = lu[i * n + k] * inv_piv;
                lu[i * n + k] = mult;
                if mult.val() != 0.0 || mult.has_nonzero_derivative_lanes() {
                    for j in (k + 1)..n {
                        let sub = mult * lu[k * n + j];
                        lu[i * n + j] -= sub;
                    }
                }
            }
        }
        Ok(Self { lu, piv, n })
    }

    fn solve_vec(&self, rhs: &[T]) -> Vec<T> {
        let n = self.n;
        let mut x: Vec<T> = (0..n).map(|i| rhs[self.piv[i]]).collect();
        for i in 1..n {
            let mut s = x[i];
            let row = i * n;
            for j in 0..i {
                s -= self.lu[row + j] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            let row = i * n;
            for j in (i + 1)..n {
                s -= self.lu[row + j] * x[j];
            }
            x[i] = s / self.lu[row + i];
        }
        x
    }
}

fn mat_mul_flat<T: Real>(a: &[T], b: &[T], n: usize) -> Vec<T> {
    let mut c = vec![T::zero(); n * n];
    for i in 0..n {
        let row_i = i * n;
        for k in 0..n {
            let aik = a[row_i + k];
            if aik.val() != 0.0 || aik.has_nonzero_derivative_lanes() {
                let row_k = k * n;
                for j in 0..n {
                    c[row_i + j] += aik * b[row_k + j];
                }
            }
        }
    }
    c
}

/// Scaling-and-squaring `[6/6]` Padé matrix exponential $\exp(\mathbf{A})$ over `T: Real`.
fn expm_real_pade6<T: Real>(a: &[T], n: usize) -> Result<Vec<T>, CtmcParisianError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut norm1 = 0.0_f64;
    for j in 0..n {
        let col_sum: f64 = (0..n).map(|i| a[i * n + j].val().abs()).sum();
        if col_sum > norm1 {
            norm1 = col_sum;
        }
    }
    let s = if norm1 > 0.5 {
        (norm1 / 0.5).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 0.5_f64.powi(s as i32);
    let a_s: Vec<T> = a.iter().map(|&v| v * scale).collect();
    let a2 = mat_mul_flat(&a_s, &a_s, n);
    let a4 = mat_mul_flat(&a2, &a2, n);
    let a6 = mat_mul_flat(&a4, &a2, n);

    // Exact [6/6] Padé coefficients b_k = (12 - k)! 6! / (12! k! (6 - k)!)
    const B: [f64; 7] = [
        1.0,
        0.5,
        1.0 / 9.0,
        1.0 / 72.0,
        1.0 / 1008.0,
        1.0 / 30240.0,
        1.0 / 665280.0,
    ];
    let mut v = vec![T::zero(); n * n];
    let mut w = vec![T::zero(); n * n];
    for idx in 0..(n * n) {
        v[idx] = a2[idx] * B[2] + a4[idx] * B[4] + a6[idx] * B[6];
        w[idx] = a2[idx] * B[3] + a4[idx] * B[5];
    }
    for i in 0..n {
        let d = i * n + i;
        v[d] = v[d] + B[0];
        w[d] = w[d] + B[1];
    }
    let u = mat_mul_flat(&a_s, &w, n);
    let lhs: Vec<T> = (0..(n * n)).map(|k| v[k] - u[k]).collect();
    let lu = RealLu::factor(lhs, n)?;
    let mut x = vec![T::zero(); n * n];
    let mut rhs_col = vec![T::zero(); n];
    for j in 0..n {
        for i in 0..n {
            rhs_col[i] = v[i * n + j] + u[i * n + j];
        }
        let col = lu.solve_vec(&rhs_col);
        for i in 0..n {
            x[i * n + j] = col[i];
        }
    }
    for _ in 0..s {
        x = mat_mul_flat(&x, &x, n);
    }
    Ok(x)
}

// ============================================================================
// Piecewise-Uniform (PU) Grids & Smooth Switch-Free Lagrange Interpolation
// ============================================================================

struct PuGrid<T: Real> {
    nodes: Vec<T>,
    idx_barrier: usize,
    is_rate_space: bool,
}

fn characteristic_vol_scale<T: Real>(dyn_spec: &CtmcMarkovDynamics<T>, spot: T, barrier: T) -> f64 {
    match *dyn_spec {
        CtmcMarkovDynamics::BlackScholes { vol } => vol.val(),
        CtmcMarkovDynamics::Cev { alpha, beta } => {
            let b = beta.val() - 1.0;
            let v_s = alpha.val() * spot.val().powf(b);
            let v_b = alpha.val() * barrier.val().powf(b);
            v_s.max(v_b).clamp(0.02, 4.0)
        }
        CtmcMarkovDynamics::KouJump {
            sigma,
            lambda,
            p_up,
            eta_up,
            eta_down,
        } => {
            let j_var = 2.0
                * lambda.val()
                * (p_up.val() / (eta_up.val() * eta_up.val())
                    + (1.0 - p_up.val()) / (eta_down.val() * eta_down.val()));
            (sigma.val() * sigma.val() + j_var).sqrt()
        }
        CtmcMarkovDynamics::VarianceGamma { sigma, theta, nu } => {
            (sigma.val() * sigma.val() + theta.val() * theta.val() * nu.val()).sqrt()
        }
        CtmcMarkovDynamics::RegimeSwitchingBs { vols, .. } => vols[0].val().max(vols[1].val()),
        CtmcMarkovDynamics::CirShortRate { theta, sigma, .. } => {
            sigma.val() * spot.val().max(theta.val()).max(barrier.val()).sqrt()
        }
    }
}

fn build_single_pu_grid<T: Real>(
    spot: T,
    strike: T,
    barrier: T,
    expiry: T,
    dyn_spec: &CtmcMarkovDynamics<T>,
    grid_states: usize,
) -> PuGrid<T> {
    let is_rate = dyn_spec.is_cir();
    let x0 = if is_rate { spot } else { spot.ln() };
    let x_l = if is_rate { barrier } else { barrier.ln() };
    let x_k = if is_rate { strike } else { strike.ln() };

    let sig = characteristic_vol_scale(dyn_spec, spot, barrier);
    let t_sqrt = expiry.val().sqrt().max(0.25);

    let (x_min_f64, x_max_f64) = if is_rate {
        let min_anchor = x0.val().min(x_l.val()).min(x_k.val());
        let max_anchor = x0.val().max(x_l.val()).max(x_k.val());
        let span = (6.0 * sig * t_sqrt).max(0.5 * max_anchor).max(0.04);
        let lo = (0.05 * min_anchor)
            .min((min_anchor - span).max(1e-4))
            .max(1e-5);
        let hi = max_anchor + span + (x_k.val() - x_l.val()).abs();
        // Snap bounds to coarse dyadic steps so FD perturbations never jump boxes
        let lo_snap = ((lo * 1024.0).floor() / 1024.0).max(1e-5);
        let hi_snap = (hi * 16.0).ceil() / 16.0;
        (lo_snap, hi_snap)
    } else {
        let min_anchor = x0.val().min(x_l.val()).min(x_k.val());
        let max_anchor = x0.val().max(x_l.val()).max(x_k.val());
        let half_span = (5.25 * sig * t_sqrt)
            .clamp(0.75, 5.0)
            .max(1.5 * (x_k.val() - x_l.val()).abs() + 0.65);
        let lo_snap = ((min_anchor - half_span) * 4.0).floor() * 0.25;
        let hi_snap = ((max_anchor + half_span) * 4.0).ceil() * 0.25;
        (lo_snap, hi_snap)
    };

    let x_min = T::from_f64(x_min_f64);
    let x_max = T::from_f64(x_max_f64);
    let total_span = x_max_f64 - x_min_f64;
    let sep = (x_k.val() - x_l.val()).abs();
    let nom_h = total_span / (grid_states.saturating_sub(1) as f64);

    // Degenerate K == L (within 0.25 nominal cell): 2-segment grid with x_L on exact node;
    // payoff evaluation uses exact cell-averaging across the kink cell.
    if sep < 0.25 * nom_h {
        let m_tot = grid_states - 1;
        let frac1 = (x_l.val() - x_min_f64) / total_span;
        let n1 = ((m_tot as f64 * frac1).round() as usize).clamp(3, m_tot - 3);
        let n2 = m_tot - n1;
        let h1 = (x_l - x_min) / (n1 as f64);
        let h2 = (x_max - x_l) / (n2 as f64);
        let mut nodes = Vec::with_capacity(grid_states);
        for i in 0..n1 {
            nodes.push(x_min + h1 * (i as f64));
        }
        nodes.push(x_l);
        for i in 1..=n2 {
            nodes.push(x_l + h2 * (i as f64));
        }
        return PuGrid {
            nodes,
            idx_barrier: n1,
            is_rate_space: is_rate,
        };
    }

    if x_l.val() < x_k.val() {
        // Total nodes = n1 + n2 + n3 + 2 == grid_states => n1 + n2 + n3 = grid_states - 2
        let budget = grid_states - 2;
        let w1 = x_l.val() - x_min_f64;
        let w2 = x_k.val() - x_l.val();
        let w3 = x_max_f64 - x_k.val();
        let n2 = ((budget as f64 * (w2 / total_span)).round() as usize)
            .max(1)
            .min(budget.saturating_sub(6));
        let rem = budget - n2;
        let n1 = ((rem as f64 * (w1 / (w1 + w3))).round() as usize).clamp(3, rem - 3);
        let n3 = rem - n1;

        let h1 = (x_l - x_min) / (n1 as f64);
        let h2 = (x_k - x_l) / (n2 as f64 + 0.5);
        let x_k_right = x_l + h2 * ((n2 + 1) as f64); // == x_k + 0.5 * h2
        let h3 = (x_max - x_k_right) / (n3 as f64);

        let mut nodes = Vec::with_capacity(grid_states);
        for i in 0..n1 {
            nodes.push(x_min + h1 * (i as f64));
        }
        nodes.push(x_l);
        for m in 1..=(n2 + 1) {
            nodes.push(x_l + h2 * (m as f64));
        }
        for m in 1..=n3 {
            nodes.push(x_k_right + h3 * (m as f64));
        }
        PuGrid {
            nodes,
            idx_barrier: n1,
            is_rate_space: is_rate,
        }
    } else {
        // x_k < x_l: mirror construction
        let budget = grid_states - 2;
        let w1 = x_k.val() - x_min_f64;
        let w2 = x_l.val() - x_k.val();
        let w3 = x_max_f64 - x_l.val();
        let n2 = ((budget as f64 * (w2 / total_span)).round() as usize)
            .max(1)
            .min(budget.saturating_sub(6));
        let rem = budget - n2;
        let n1 = ((rem as f64 * (w1 / (w1 + w3))).round() as usize).clamp(3, rem - 3);
        let n3 = rem - n1;

        let h2 = (x_l - x_k) / (n2 as f64 + 0.5);
        let x_k_left = x_l - h2 * ((n2 + 1) as f64); // == x_k - 0.5 * h2
        let h1 = (x_k_left - x_min) / (n1 as f64);
        let h3 = (x_max - x_l) / (n3 as f64);

        let mut nodes = Vec::with_capacity(grid_states);
        for i in 0..n1 {
            nodes.push(x_min + h1 * (i as f64));
        }
        for m in (1..=(n2 + 1)).rev() {
            nodes.push(x_l - h2 * (m as f64));
        }
        nodes.push(x_l);
        for m in 1..=n3 {
            nodes.push(x_l + h3 * (m as f64));
        }
        PuGrid {
            nodes,
            idx_barrier: n1 + n2 + 1,
            is_rate_space: is_rate,
        }
    }
}

struct DoublePuGrid<T: Real> {
    nodes: Vec<T>,
    idx_lower: usize,
    idx_upper: usize,
    is_rate_space: bool,
}

fn build_double_pu_grid<T: Real>(
    spot: T,
    strike: T,
    lower_barrier: T,
    upper_barrier: T,
    expiry: T,
    dyn_spec: &CtmcMarkovDynamics<T>,
    grid_states: usize,
) -> DoublePuGrid<T> {
    let is_rate = dyn_spec.is_cir();
    let x0 = if is_rate { spot } else { spot.ln() };
    let x_l = if is_rate {
        lower_barrier
    } else {
        lower_barrier.ln()
    };
    let x_u = if is_rate {
        upper_barrier
    } else {
        upper_barrier.ln()
    };
    let x_k = if is_rate { strike } else { strike.ln() };

    let sig = characteristic_vol_scale(dyn_spec, spot, lower_barrier)
        .max(characteristic_vol_scale(dyn_spec, spot, upper_barrier));
    let t_sqrt = expiry.val().sqrt().max(0.25);

    let (x_min_f64, x_max_f64) = if is_rate {
        let min_a = x0.val().min(x_l.val()).min(x_k.val());
        let max_a = x0.val().max(x_u.val()).max(x_k.val());
        let span = (6.0 * sig * t_sqrt).max(0.5 * max_a).max(0.04);
        let lo = ((0.05 * min_a).min((min_a - span).max(1e-4)).max(1e-5) * 1024.0).floor() / 1024.0;
        let hi = ((max_a + span) * 16.0).ceil() / 16.0;
        (lo.max(1e-5), hi)
    } else {
        let min_a = x0.val().min(x_l.val()).min(x_k.val());
        let max_a = x0.val().max(x_u.val()).max(x_k.val());
        let half_span = (6.5 * sig * t_sqrt)
            .clamp(1.1, 6.0)
            .max(1.2 * (x_u.val() - x_l.val()) + 0.8);
        let lo = ((min_a - half_span) * 4.0).floor() * 0.25;
        let hi = ((max_a + half_span) * 4.0).ceil() * 0.25;
        (lo, hi)
    };

    let x_min = T::from_f64(x_min_f64);
    let x_max = T::from_f64(x_max_f64);
    let total_span = x_max_f64 - x_min_f64;
    let m_tot = grid_states - 1;
    let w1 = x_l.val() - x_min_f64;
    let w2 = x_u.val() - x_l.val();

    let mut n1 = ((m_tot as f64 * (w1 / total_span)).round() as usize).max(3);
    let mut n2 = ((m_tot as f64 * (w2 / total_span)).round() as usize).max(4);
    if n1 + n2 + 3 > m_tot {
        n2 = 4.min(m_tot - 6);
        n1 = ((m_tot - n2 - 3).max(3)).min(m_tot - n2 - 3);
    }
    let n3 = m_tot - n1 - n2;

    let mut nodes = Vec::with_capacity(grid_states);
    let nom_h2 = w2 / (n2 as f64);

    // If strike lies cleanly inside (x_L, x_U), split the middle corridor so x_K sits strictly midway!
    if x_k.val() > x_l.val() + 0.4 * nom_h2 && x_k.val() < x_u.val() - 0.4 * nom_h2 && n2 >= 3 {
        let h1 = (x_l - x_min) / (n1 as f64);
        for i in 0..n1 {
            nodes.push(x_min + h1 * (i as f64));
        }
        nodes.push(x_l);
        // Sub-allocate n2 intervals into m_a + 1 (kink) + m_b = n2
        let mid_budget = n2 - 1;
        let frac = (x_k.val() - x_l.val()) / w2;
        let mut m_a = ((mid_budget as f64 * frac).round() as usize).min(mid_budget - 1);
        if x_k.val() - x_l.val() <= x_u.val() - x_k.val() {
            let h_a = (x_k - x_l) / (m_a as f64 + 0.5);
            let x_k_r = x_l + h_a * ((m_a + 1) as f64);
            let m_b = n2 - (m_a + 1);
            let h_b = (x_u - x_k_r) / (m_b as f64);
            for m in 1..=(m_a + 1) {
                nodes.push(x_l + h_a * (m as f64));
            }
            for m in 1..m_b {
                nodes.push(x_k_r + h_b * (m as f64));
            }
        } else {
            m_a = m_a.max(1);
            let m_b = mid_budget - m_a;
            let h_b = (x_u - x_k) / (m_b as f64 + 0.5);
            let x_k_l = x_u - h_b * ((m_b + 1) as f64);
            let h_a = (x_k_l - x_l) / (m_a as f64);
            for m in 1..=m_a {
                nodes.push(x_l + h_a * (m as f64));
            }
            for m in (1..=(m_b + 1)).rev() {
                nodes.push(x_u - h_b * (m as f64));
            }
        }
        nodes.push(x_u);
        let h3 = (x_max - x_u) / (n3 as f64);
        for i in 1..=n3 {
            nodes.push(x_u + h3 * (i as f64));
        }
    } else {
        let h1 = (x_l - x_min) / (n1 as f64);
        let h2 = (x_u - x_l) / (n2 as f64);
        let h3 = (x_max - x_u) / (n3 as f64);
        for i in 0..n1 {
            nodes.push(x_min + h1 * (i as f64));
        }
        nodes.push(x_l);
        for i in 1..n2 {
            nodes.push(x_l + h2 * (i as f64));
        }
        nodes.push(x_u);
        for i in 1..=n3 {
            nodes.push(x_u + h3 * (i as f64));
        }
    }

    DoublePuGrid {
        nodes,
        idx_lower: n1,
        idx_upper: n1 + n2,
        is_rate_space: is_rate,
    }
}

/// Evaluates nodal terminal payoffs with exact cell-averaging on any cell whose
/// interior strictly contains the strike kink (preserving $C^1$/$C^2$ smoothness
/// and $O(h^2)$ accuracy even when $K = L$ or in double-barrier outer wings).
fn build_payoff_vector<T: Real>(
    nodes: &[T],
    is_rate_space: bool,
    strike: T,
    option_type: OptionType,
) -> Vec<T> {
    let n = nodes.len();
    let x_k = if is_rate_space { strike } else { strike.ln() };
    let mut f = Vec::with_capacity(n);
    for i in 0..n {
        let left_edge = if i == 0 {
            nodes[0]
        } else {
            (nodes[i - 1] + nodes[i]) * 0.5
        };
        let right_edge = if i + 1 == n {
            nodes[n - 1]
        } else {
            (nodes[i] + nodes[i + 1]) * 0.5
        };
        // Check if strike sits strictly inside the interior of Voronoi cell (left_edge, right_edge)
        // away from the cell boundary (note when x_K is midway between nodes, x_K == right_edge!).
        let width_val = (right_edge.val() - left_edge.val()).max(1e-15);
        let dist_left = x_k.val() - left_edge.val();
        let dist_right = right_edge.val() - x_k.val();
        if dist_left > 1e-9 * width_val && dist_right > 1e-9 * width_val {
            // Exact analytical cell average (1 / |I_i|) * int_{left_edge}^{right_edge} payoff(x) dx
            let inv_w = T::one() / (right_edge - left_edge);
            let avg = if is_rate_space {
                if option_type.is_call() {
                    let span = right_edge - x_k;
                    span * span * 0.5 * inv_w
                } else {
                    let span = x_k - left_edge;
                    span * span * 0.5 * inv_w
                }
            } else if option_type.is_call() {
                (right_edge.exp() - strike - strike * (right_edge - x_k)) * inv_w
            } else {
                (strike * (x_k - left_edge) - (strike - left_edge.exp())) * inv_w
            };
            f.push(avg);
        } else {
            let s_i = if is_rate_space {
                nodes[i]
            } else {
                nodes[i].exp()
            };
            let val = if option_type.is_call() {
                if s_i.val() >= strike.val() {
                    s_i - strike
                } else {
                    T::zero()
                }
            } else if strike.val() >= s_i.val() {
                strike - s_i
            } else {
                T::zero()
            };
            f.push(val);
        }
    }
    f
}

/// Computes switch-free 4/5-point Lagrange interpolation weights `(start_idx, weights)`
/// at query coordinate `x_query` so neither grid nodes ($S_0 = L$) nor cell midpoints
/// ($S_0 = K$) sit on a stencil-selection boundary.
fn smooth_lagrange_weights<T: Real>(nodes: &[T], x_query: T) -> (usize, Vec<T>) {
    let n = nodes.len();
    let xv = x_query.val();
    // Locate bracket m such that nodes[m] <= xv <= nodes[m + 1]
    let mut m = 0usize;
    for (i, &node) in nodes.iter().enumerate().take(n.saturating_sub(1)) {
        if xv >= node.val() {
            m = i;
        } else {
            break;
        }
    }
    m = m.min(n - 2);
    let h = (nodes[m + 1].val() - nodes[m].val()).max(1e-15);
    let rel = (xv - nodes[m].val()) / h;

    let (start, len) = if rel < 0.25 {
        // Centered 5-point stencil around node m
        let s = m.saturating_sub(2).min(n.saturating_sub(5));
        (s, 5.min(n))
    } else if rel > 0.75 {
        // Centered 5-point stencil around node m + 1
        let s = (m + 1).saturating_sub(2).min(n.saturating_sub(5));
        (s, 5.min(n))
    } else {
        // Symmetric 4-point stencil around midpoint of [m, m + 1]
        let s = m.saturating_sub(1).min(n.saturating_sub(4));
        (s, 4.min(n))
    };

    let mut weights = Vec::with_capacity(len);
    for a in 0..len {
        let xa = nodes[start + a];
        let mut num = T::one();
        let mut den = T::one();
        for b in 0..len {
            if a != b {
                let xb = nodes[start + b];
                num *= x_query - xb;
                den *= xa - xb;
            }
        }
        weights.push(num / den);
    }
    (start, weights)
}

#[inline]
fn eval_with_weights<T: Real>(values: &[T], start: usize, weights: &[T]) -> T {
    let mut acc = T::zero();
    for (k, &w) in weights.iter().enumerate() {
        acc += w * values[start + k];
    }
    acc
}

// ============================================================================
// Lo-Skindilias Conservative M-Matrix Generator Assembly
// ============================================================================

/// Exponential integral $E_1(x) = \int_x^\infty \frac{e^{-t}}{t}\,\mathrm{d}t$ for $x > 0$.
fn exp_integral_e1<T: Real>(x: T) -> T {
    let xv = x.val();
    if xv <= 1.5 {
        #[allow(clippy::approx_constant)]
        const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
        let mut sum = -T::from_f64(EULER_GAMMA) - x.ln();
        let mut term = T::one();
        for k in 1..=40 {
            let kf = k as f64;
            term = -term * x / kf;
            sum -= term / kf;
        }
        sum
    } else if xv > 650.0 {
        T::zero()
    } else {
        let mut r = T::zero();
        for k in (1..=50).rev() {
            let kf = k as f64;
            r = T::from_f64(kf) / (T::one() + T::from_f64(kf) / (x + r));
        }
        (-x).exp() / (x + r)
    }
}

/// Smooth $\int_0^d z e^{-a z}\,\mathrm{d}z = \frac{1 - (1 + a d)e^{-a d}}{a^2}$ for $a > 0, d \ge 0$.
fn vg_small_var_moment<T: Real>(a: T, d: T) -> T {
    let u = a * d;
    if u.val().abs() < 1e-2 {
        let mut s = T::zero();
        let mut p = T::one();
        let mut fact = 1.0_f64;
        for k in 0..=12 {
            if k > 0 {
                fact *= k as f64;
            }
            let coeff = 1.0 / (((k + 2) as f64) * fact);
            s += p * coeff;
            p = -p * u;
        }
        d * d * s
    } else {
        (T::one() - (T::one() + u) * (-u).exp()) / (a * a)
    }
}

struct TridiagGenerator<T: Real> {
    lower: Vec<T>,
    diag: Vec<T>,
    upper: Vec<T>,
}

impl<T: Real> TridiagGenerator<T> {
    fn to_dense(&self) -> Vec<Vec<T>> {
        let n = self.diag.len();
        let mut g = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            g[i][i] = self.diag[i];
            if i > 0 {
                g[i][i - 1] = self.lower[i - 1];
            }
            if i + 1 < n {
                g[i][i + 1] = self.upper[i];
            }
        }
        g
    }
}

#[inline]
fn lo_skindilias_pair<T: Real>(mu: T, sig2: T, dm: T, dp: T) -> (T, T) {
    let dx = (dm + dp) * 0.5;
    if (sig2 + mu * dm).val() >= 0.0 && (sig2 - mu * dp).val() >= 0.0 {
        let gp = (mu * dm + sig2) / (dp * dx * 2.0);
        let gm = (-mu * dp + sig2) / (dm * dx * 2.0);
        (gm, gp)
    } else {
        let mu_pos = if mu.val() > 0.0 { mu } else { T::zero() };
        let mu_neg = if mu.val() < 0.0 { -mu } else { T::zero() };
        let gp = mu_pos / dp + sig2 / (dp * dx * 2.0);
        let gm = mu_neg / dm + sig2 / (dm * dx * 2.0);
        (gm, gp)
    }
}

fn assemble_pure_diffusion_tridiag<T: Real>(
    nodes: &[T],
    rate: T,
    div_yield: T,
    dyn_spec: &CtmcMarkovDynamics<T>,
) -> TridiagGenerator<T> {
    let n = nodes.len();
    let mut lower = vec![T::zero(); n.saturating_sub(1)];
    let mut diag = vec![T::zero(); n];
    let mut upper = vec![T::zero(); n.saturating_sub(1)];

    for i in 1..n.saturating_sub(1) {
        let xi = nodes[i];
        let dm = xi - nodes[i - 1];
        let dp = nodes[i + 1] - xi;
        let (mu, sig2) = match *dyn_spec {
            CtmcMarkovDynamics::BlackScholes { vol } => {
                let s2 = vol * vol;
                (rate - div_yield - s2 * 0.5, s2)
            }
            CtmcMarkovDynamics::Cev { alpha, beta } => {
                let loc_vol = alpha * ((beta - 1.0) * xi).exp();
                let s2 = loc_vol * loc_vol;
                (rate - div_yield - s2 * 0.5, s2)
            }
            CtmcMarkovDynamics::CirShortRate {
                kappa,
                theta,
                sigma,
            } => (kappa * (theta - xi), sigma * sigma * xi),
            _ => unreachable!(),
        };
        let (gm, gp) = lo_skindilias_pair(mu, sig2, dm, dp);
        lower[i - 1] = gm;
        upper[i] = gp;
        diag[i] = -(gm + gp);
    }

    TridiagGenerator { lower, diag, upper }
}

fn assemble_dense_generator<T: Real>(
    nodes: &[T],
    rate: T,
    div_yield: T,
    dyn_spec: &CtmcMarkovDynamics<T>,
) -> Result<Vec<Vec<T>>, CtmcParisianError> {
    let n = nodes.len();
    match *dyn_spec {
        CtmcMarkovDynamics::BlackScholes { .. }
        | CtmcMarkovDynamics::Cev { .. }
        | CtmcMarkovDynamics::CirShortRate { .. } => {
            let tri = assemble_pure_diffusion_tridiag(nodes, rate, div_yield, dyn_spec);
            let g = tri.to_dense();
            validate_conservative_generator(&g)?;
            Ok(g)
        }
        CtmcMarkovDynamics::RegimeSwitchingBs { vols, q01, q10, .. } => {
            let g0 = assemble_pure_diffusion_tridiag(
                nodes,
                rate,
                div_yield,
                &CtmcMarkovDynamics::BlackScholes { vol: vols[0] },
            );
            let g1 = assemble_pure_diffusion_tridiag(
                nodes,
                rate,
                div_yield,
                &CtmcMarkovDynamics::BlackScholes { vol: vols[1] },
            );
            let mut g = vec![vec![T::zero(); 2 * n]; 2 * n];
            for i in 0..n {
                g[i][i] = g0.diag[i];
                g[n + i][n + i] = g1.diag[i];
                if i > 0 {
                    g[i][i - 1] = g0.lower[i - 1];
                    g[n + i][n + i - 1] = g1.lower[i - 1];
                }
                if i + 1 < n {
                    g[i][i + 1] = g0.upper[i];
                    g[n + i][n + i + 1] = g1.upper[i];
                }
                if i > 0 && i + 1 < n {
                    g[i][i] -= q01;
                    g[i][n + i] += q01;
                    g[n + i][n + i] -= q10;
                    g[n + i][i] += q10;
                }
            }
            validate_conservative_generator(&g)?;
            Ok(g)
        }
        CtmcMarkovDynamics::KouJump {
            sigma,
            lambda,
            p_up,
            eta_up,
            eta_down,
        } => {
            let p_dn = T::one() - p_up;
            let zeta = p_up * eta_up / (eta_up - 1.0) + p_dn * eta_down / (eta_down + 1.0) - 1.0;

            let kou_nu = |a_val: f64, a_t: T, b_val: f64, b_t: T| -> T {
                let mut acc = T::zero();
                if b_val > 0.0 {
                    let lo = if a_val > 0.0 { a_t } else { T::zero() };
                    let exp_hi = if b_val < 500.0 {
                        (-eta_up * b_t).exp()
                    } else {
                        T::zero()
                    };
                    acc += lambda * p_up * ((-eta_up * lo).exp() - exp_hi);
                }
                if a_val < 0.0 {
                    let hi = if b_val < 0.0 { b_t } else { T::zero() };
                    let exp_lo = if a_val > -500.0 {
                        (eta_down * a_t).exp()
                    } else {
                        T::zero()
                    };
                    acc += lambda * p_dn * ((eta_down * hi).exp() - exp_lo);
                }
                acc
            };

            // int_{-1}^{1} z nu(dz)
            let z_trunc_up = lambda
                * p_up
                * (T::one() / eta_up - (T::one() + T::one() / eta_up) * (-eta_up).exp());
            let z_trunc_dn = lambda
                * p_dn
                * (T::one() / eta_down - (T::one() + T::one() / eta_down) * (-eta_down).exp());
            let mu_base =
                rate - div_yield - sigma * sigma * 0.5 - lambda * zeta + (z_trunc_up - z_trunc_dn);

            let mut mid_edges = Vec::with_capacity(n - 1);
            for j in 0..(n - 1) {
                mid_edges.push((nodes[j] + nodes[j + 1]) * 0.5);
            }

            let mut g = vec![vec![T::zero(); n]; n];
            for i in 1..(n - 1) {
                let xi = nodes[i];
                let dm = xi - nodes[i - 1];
                let dp = nodes[i + 1] - xi;
                let dp_s = if (dp * 0.5).val() < 1.0 {
                    dp * 0.5
                } else {
                    T::one()
                };
                let dm_s = if (dm * 0.5).val() < 1.0 {
                    dm * 0.5
                } else {
                    T::one()
                };
                // int_0^d z^2 eta e^{-eta z} dz = eta * int_0^d z^2 e^{-eta z} dz
                // Using vg_small_var_moment: int_0^d z^2 eta e^{-eta z} dz = 2/eta^2 - (d^2*eta + 2*d + 2/eta)*e^{-eta*d} / eta
                let z2_part = |eta: T, d: T| -> T {
                    let u = eta * d;
                    if u.val() < 1e-2 {
                        let u2 = u * u;
                        d * d * u * (T::from_f64(1.0 / 3.0) - u * 0.25 + u2 * 0.1 - u2 * u / 36.0)
                    } else {
                        (T::from_f64(2.0) - (u * u + u * 2.0 + 2.0) * (-u).exp()) / (eta * eta)
                    }
                };
                let bar_sig2 =
                    lambda * (p_up * z2_part(eta_up, dp_s) + p_dn * z2_part(eta_down, dm_s));

                let mut bar_mu = T::zero();
                let mut row_off_sum = T::zero();
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let (a_val, a_t) = if j == 0 {
                        (f64::NEG_INFINITY, T::zero())
                    } else {
                        let e = mid_edges[j - 1] - xi;
                        (e.val(), e)
                    };
                    let (b_val, b_t) = if j + 1 == n {
                        (f64::INFINITY, T::zero())
                    } else {
                        let e = mid_edges[j] - xi;
                        (e.val(), e)
                    };
                    let lam_ij = kou_nu(a_val, a_t, b_val, b_t);
                    g[i][j] = lam_ij;
                    row_off_sum += lam_ij;

                    let ac_val = a_val.max(-1.0);
                    let bc_val = b_val.min(1.0);
                    if bc_val > ac_val {
                        let ac_t = if a_val < -1.0 { -T::one() } else { a_t };
                        let bc_t = if b_val > 1.0 { T::one() } else { b_t };
                        bar_mu += (nodes[j] - xi) * kou_nu(ac_val, ac_t, bc_val, bc_t);
                    }
                }

                let mu_tilde = mu_base - bar_mu;
                let sig2_tilde = sigma * sigma + bar_sig2;
                let (gm, gp) = lo_skindilias_pair(mu_tilde, sig2_tilde, dm, dp);
                g[i][i - 1] += gm;
                g[i][i + 1] += gp;
                row_off_sum += gm + gp;
                g[i][i] = -row_off_sum;
            }
            validate_conservative_generator(&g)?;
            Ok(g)
        }
        CtmcMarkovDynamics::VarianceGamma { sigma, theta, nu } => {
            let sig2 = sigma * sigma;
            let omega = (T::one() - theta * nu - sig2 * nu * 0.5).ln() / nu;
            let rad = (theta * theta + sig2 * 2.0 / nu).sqrt();
            // Positive jump decay M, negative jump decay Gm (G - M = 2*theta / sigma^2)
            let m_pos = (rad - theta) / sig2;
            let g_neg = (rad + theta) / sig2;

            let vg_nu = |a_val: f64, a_t: T, b_val: f64, b_t: T| -> T {
                let mut acc = T::zero();
                if b_val > 0.0 {
                    let lo = if a_val > 0.0 { a_t } else { T::from_f64(1e-15) };
                    let hi_e1 = if b_val.is_finite() {
                        exp_integral_e1(m_pos * b_t)
                    } else {
                        T::zero()
                    };
                    acc += (exp_integral_e1(m_pos * lo) - hi_e1) / nu;
                }
                if a_val < 0.0 {
                    let u_lo = if b_val < 0.0 {
                        -b_t
                    } else {
                        T::from_f64(1e-15)
                    };
                    let u_hi_e1 = if a_val.is_finite() {
                        exp_integral_e1(g_neg * (-a_t))
                    } else {
                        T::zero()
                    };
                    acc += (exp_integral_e1(g_neg * u_lo) - u_hi_e1) / nu;
                }
                acc
            };

            let z_trunc = (T::one() - (-m_pos).exp()) / (nu * m_pos)
                - (T::one() - (-g_neg).exp()) / (nu * g_neg);
            let mu_base = rate - div_yield + omega + z_trunc;

            let mut mid_edges = Vec::with_capacity(n - 1);
            for j in 0..(n - 1) {
                mid_edges.push((nodes[j] + nodes[j + 1]) * 0.5);
            }

            let mut g = vec![vec![T::zero(); n]; n];
            for i in 1..(n - 1) {
                let xi = nodes[i];
                let dm = xi - nodes[i - 1];
                let dp = nodes[i + 1] - xi;
                let dp_s = if (dp * 0.5).val() < 1.0 {
                    dp * 0.5
                } else {
                    T::one()
                };
                let dm_s = if (dm * 0.5).val() < 1.0 {
                    dm * 0.5
                } else {
                    T::one()
                };
                let bar_sig2 =
                    (vg_small_var_moment(m_pos, dp_s) + vg_small_var_moment(g_neg, dm_s)) / nu;

                let mut bar_mu = T::zero();
                let mut row_off_sum = T::zero();
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let (a_val, a_t) = if j == 0 {
                        (f64::NEG_INFINITY, T::zero())
                    } else {
                        let e = mid_edges[j - 1] - xi;
                        (e.val(), e)
                    };
                    let (b_val, b_t) = if j + 1 == n {
                        (f64::INFINITY, T::zero())
                    } else {
                        let e = mid_edges[j] - xi;
                        (e.val(), e)
                    };
                    let lam_ij = vg_nu(a_val, a_t, b_val, b_t);
                    g[i][j] = lam_ij;
                    row_off_sum += lam_ij;

                    let ac_val = a_val.max(-1.0);
                    let bc_val = b_val.min(1.0);
                    if bc_val > ac_val {
                        let ac_t = if a_val < -1.0 { -T::one() } else { a_t };
                        let bc_t = if b_val > 1.0 { T::one() } else { b_t };
                        bar_mu += (nodes[j] - xi) * vg_nu(ac_val, ac_t, bc_val, bc_t);
                    }
                }

                let mu_tilde = mu_base - bar_mu;
                let (gm, gp) = lo_skindilias_pair(mu_tilde, bar_sig2, dm, dp);
                g[i][i - 1] += gm;
                g[i][i + 1] += gp;
                row_off_sum += gm + gp;
                g[i][i] = -row_off_sum;
            }
            validate_conservative_generator(&g)?;
            Ok(g)
        }
    }
}

// ============================================================================
// Abate-Whitt Euler Bromwich Inversion Weights
// ============================================================================

fn euler_nodes_and_weights<T: Real>(expiry: T, euler: &CtmcEulerConfig) -> Vec<(Cplx<T>, T)> {
    let k1 = euler.euler_k1;
    let k2 = euler.euler_k2;
    let total = k1 + k2;
    let a = euler.damping_a;
    let exp_half_a = (0.5 * a).exp();
    let inv_2t = T::one() / (expiry * 2.0);
    let inv_t = T::one() / expiry;

    // Precompute binomial probabilities binom(k1, l) * 2^{-k1}
    let mut binom = vec![0.0_f64; k1 + 1];
    binom[0] = 0.5_f64.powi(k1 as i32);
    for l in 1..=k1 {
        binom[l] = binom[l - 1] * ((k1 - l + 1) as f64) / (l as f64);
    }

    let mut out = Vec::with_capacity(total + 1);
    out.push((
        Cplx {
            re: inv_2t * a,
            im: T::zero(),
        },
        inv_2t * exp_half_a,
    ));

    for j in 1..=total {
        let l_start = j.saturating_sub(k2);
        let tail_sum: f64 = binom[l_start..=k1].iter().sum();
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        let w_j = inv_t * (exp_half_a * sign * tail_sum);
        let q_j = Cplx {
            re: inv_2t * a,
            im: inv_t * (std::f64::consts::PI * (j as f64)),
        };
        out.push((q_j, w_j));
    }
    out
}

// ============================================================================
// Single-Barrier Excursion Solvers (Tridiagonal Schur & Dense Block-LU)
// ============================================================================

/// Discounted operator $\mathbf{A} = \mathbf{G} - r\mathbf{I}$ (or $\mathbf{G} - \mathbf{R} - r\mathbf{I}$ for CIR).
fn build_discounted_tridiag<T: Real>(
    g: &TridiagGenerator<T>,
    nodes: &[T],
    rate: T,
    is_cir: bool,
) -> TridiagGenerator<T> {
    let diag = (0..nodes.len())
        .map(|i| {
            if is_cir {
                g.diag[i] - nodes[i] - rate
            } else {
                g.diag[i] - rate
            }
        })
        .collect();
    TridiagGenerator {
        lower: g.lower.clone(),
        diag,
        upper: g.upper.clone(),
    }
}

fn build_discounted_dense<T: Real>(g: &[Vec<T>], nodes: &[T], rate: T, is_cir: bool) -> Vec<T> {
    let m = g.len();
    let n_spatial = nodes.len();
    let mut a = vec![T::zero(); m * m];
    for i in 0..m {
        for j in 0..m {
            a[i * m + j] = g[i][j];
        }
        let kill = if is_cir {
            nodes[i % n_spatial] + rate
        } else {
            rate
        };
        a[i * m + i] -= kill;
    }
    a
}

type SurfaceTriple<T> = (Vec<T>, Vec<T>, Vec<T>);

#[allow(clippy::too_many_arguments)]
fn solve_single_tridiag_schur<T: Real>(
    a_op: &TridiagGenerator<T>,
    f_payoff: &[T],
    idx_barrier: usize,
    is_down: bool,
    need_rebate: bool,
    window_duration: T,
    expiry: T,
    resolvent_steps: usize,
    euler: &CtmcEulerConfig,
) -> Result<SurfaceTriple<T>, CtmcParisianError> {
    let n = f_payoff.len();
    let eur_exp = TridiagResolventExp::build(
        &a_op.lower,
        &a_op.diag,
        &a_op.upper,
        expiry,
        resolvent_steps.max(16),
    )?;
    let eur_vec = eur_exp.apply_real(f_payoff);

    let f_cplx: Vec<Cplx<T>> = f_payoff.iter().map(|&v| Cplx::from_real(v)).collect();
    let e_ones: Vec<Cplx<T>> = vec![Cplx::one(); n];
    let q_nodes = euler_nodes_and_weights(expiry, euler);

    let mut ki_vec = vec![T::zero(); n];
    let mut reb_vec = vec![T::zero(); n];

    if is_down {
        // Excursion set A = {0 .. idx_barrier - 1}, complement A^c = {idx_barrier .. n - 1}
        let n_a = idx_barrier;
        let n_c = n - idx_barrier;
        let v_exp = TridiagResolventExp::build(
            &a_op.lower[..n_a.saturating_sub(1)],
            &a_op.diag[..n_a],
            &a_op.upper[..n_a.saturating_sub(1)],
            window_duration,
            resolvent_steps,
        )?;
        let v_ones = if need_rebate {
            let ones_r = vec![T::one(); n_a];
            v_exp.apply_real(&ones_r)
        } else {
            Vec::new()
        };

        let lo_full: Vec<Cplx<T>> = a_op.lower.iter().map(|&v| Cplx::from_real(-v)).collect();
        let up_full: Vec<Cplx<T>> = a_op.upper.iter().map(|&v| Cplx::from_real(-v)).collect();

        for (q_j, w_j) in q_nodes {
            let dg_full: Vec<Cplx<T>> = a_op
                .diag
                .iter()
                .map(|&d| Cplx {
                    re: q_j.re - d,
                    im: q_j.im,
                })
                .collect();

            let w_tilde = solve_complex_tridiag(&lo_full, &dg_full, &up_full, &f_cplx)?;

            // u_1^+(q) on A = 0..n_a hitting l^+ = idx_barrier
            let mut rhs_u1 = vec![Cplx::zero(); n_a];
            rhs_u1[n_a - 1] = Cplx::from_real(a_op.upper[n_a - 1]);
            let u1_p = solve_complex_tridiag(
                &lo_full[..n_a.saturating_sub(1)],
                &dg_full[..n_a],
                &up_full[..n_a.saturating_sub(1)],
                &rhs_u1,
            )?;
            let v_u1 = v_exp.apply_complex(&u1_p);
            let exp_neg_qd = q_j.neg().scale(window_duration).exp();
            let u_plus: Vec<Cplx<T>> = (0..n_a)
                .map(|i| u1_p[i].sub(exp_neg_qd.mul(v_u1[i])))
                .collect();

            // u^-(q) on A^c = idx_barrier..n hitting l^- = idx_barrier - 1
            let mut rhs_um = vec![Cplx::zero(); n_c];
            rhs_um[0] = Cplx::from_real(a_op.lower[n_a - 1]);
            let u_minus =
                solve_complex_tridiag(&lo_full[n_a..], &dg_full[n_a..], &up_full[n_a..], &rhs_um)?;

            // Scalar 2x2 Schur determinant: Delta = 1 - u^-(l^+; l^-) * u^+(l^-; l^+)
            let delta = Cplx::one().sub(u_minus[0].mul(u_plus[n_a - 1]));

            let vw = v_exp.apply_complex(&w_tilde[..n_a]);
            let z_vec: Vec<Cplx<T>> = vw.into_iter().map(|v| exp_neg_qd.mul(v)).collect();
            let h_minus = z_vec[n_a - 1].div(delta)?;
            let h_plus = u_minus[0].mul(h_minus);

            for i in 0..n_a {
                let u_i = z_vec[i].add(u_plus[i].mul(h_plus));
                ki_vec[i] += w_j * u_i.re;
            }
            for i in 0..n_c {
                let u_i = u_minus[i].mul(h_minus);
                ki_vec[n_a + i] += w_j * u_i.re;
            }

            if need_rebate {
                let inv_q = Cplx::one().div(q_j)?;
                let factor = exp_neg_qd.mul(inv_q);
                let z_reb_lm = factor.scale(v_ones[n_a - 1]);
                let hm_reb = z_reb_lm.div(delta)?;
                let hp_reb = u_minus[0].mul(hm_reb);
                for i in 0..n_a {
                    let r_i = factor.scale(v_ones[i]).add(u_plus[i].mul(hp_reb));
                    reb_vec[i] += w_j * r_i.re;
                }
                for i in 0..n_c {
                    let r_i = u_minus[i].mul(hm_reb);
                    reb_vec[n_a + i] += w_j * r_i.re;
                }
            }
        }
    } else {
        // Up excursion: A = {idx_barrier + 1 .. n - 1}, complement A^c = {0 .. idx_barrier}
        let c_len = idx_barrier + 1;
        let a_start = idx_barrier + 1;
        let n_a = n - a_start;
        let v_exp = TridiagResolventExp::build(
            &a_op.lower[a_start..],
            &a_op.diag[a_start..],
            &a_op.upper[a_start..],
            window_duration,
            resolvent_steps,
        )?;
        let v_ones = if need_rebate {
            let ones_r = vec![T::one(); n_a];
            v_exp.apply_real(&ones_r)
        } else {
            Vec::new()
        };

        let lo_full: Vec<Cplx<T>> = a_op.lower.iter().map(|&v| Cplx::from_real(-v)).collect();
        let up_full: Vec<Cplx<T>> = a_op.upper.iter().map(|&v| Cplx::from_real(-v)).collect();
        let _ = e_ones;

        for (q_j, w_j) in q_nodes {
            let dg_full: Vec<Cplx<T>> = a_op
                .diag
                .iter()
                .map(|&d| Cplx {
                    re: q_j.re - d,
                    im: q_j.im,
                })
                .collect();

            let w_tilde = solve_complex_tridiag(&lo_full, &dg_full, &up_full, &f_cplx)?;

            // u_1^-(q) on A = a_start..n hitting l^- = idx_barrier
            let mut rhs_u1 = vec![Cplx::zero(); n_a];
            rhs_u1[0] = Cplx::from_real(a_op.lower[idx_barrier]);
            let u1_m = solve_complex_tridiag(
                &lo_full[a_start..],
                &dg_full[a_start..],
                &up_full[a_start..],
                &rhs_u1,
            )?;
            let v_u1 = v_exp.apply_complex(&u1_m);
            let exp_neg_qd = q_j.neg().scale(window_duration).exp();
            let u_exit: Vec<Cplx<T>> = (0..n_a)
                .map(|i| u1_m[i].sub(exp_neg_qd.mul(v_u1[i])))
                .collect();

            // u^+(q) on A^c = 0..=idx_barrier hitting l^+ = a_start
            let mut rhs_up = vec![Cplx::zero(); c_len];
            rhs_up[c_len - 1] = Cplx::from_real(a_op.upper[idx_barrier]);
            let u_entry = solve_complex_tridiag(
                &lo_full[..c_len.saturating_sub(1)],
                &dg_full[..c_len],
                &up_full[..c_len.saturating_sub(1)],
                &rhs_up,
            )?;

            // Scalar 2x2 Schur determinant at (idx_barrier, idx_barrier + 1)
            let delta = Cplx::one().sub(u_entry[c_len - 1].mul(u_exit[0]));

            let vw = v_exp.apply_complex(&w_tilde[a_start..]);
            let z_vec: Vec<Cplx<T>> = vw.into_iter().map(|v| exp_neg_qd.mul(v)).collect();
            let h_plus = z_vec[0].div(delta)?;
            let h_minus = u_entry[c_len - 1].mul(h_plus);

            for i in 0..c_len {
                let u_i = u_entry[i].mul(h_plus);
                ki_vec[i] += w_j * u_i.re;
            }
            for i in 0..n_a {
                let u_i = z_vec[i].add(u_exit[i].mul(h_minus));
                ki_vec[a_start + i] += w_j * u_i.re;
            }

            if need_rebate {
                let inv_q = Cplx::one().div(q_j)?;
                let factor = exp_neg_qd.mul(inv_q);
                let z_reb_lp = factor.scale(v_ones[0]);
                let hp_reb = z_reb_lp.div(delta)?;
                let hm_reb = u_entry[c_len - 1].mul(hp_reb);
                for i in 0..c_len {
                    let r_i = u_entry[i].mul(hp_reb);
                    reb_vec[i] += w_j * r_i.re;
                }
                for i in 0..n_a {
                    let r_i = factor.scale(v_ones[i]).add(u_exit[i].mul(hm_reb));
                    reb_vec[a_start + i] += w_j * r_i.re;
                }
            }
        }
    }

    Ok((eur_vec, ki_vec, reb_vec))
}

#[allow(clippy::too_many_arguments)]
fn solve_single_dense<T: Real>(
    a_flat: &[T],
    m_states: usize,
    f_payoff: &[T],
    in_excursion: &[bool],
    need_rebate: bool,
    window_duration: T,
    expiry: T,
    euler: &CtmcEulerConfig,
) -> Result<SurfaceTriple<T>, CtmcParisianError> {
    // Partition states into excursion index list `exc_idx` and complement `cmp_idx`
    let exc_idx: Vec<usize> = (0..m_states).filter(|&i| in_excursion[i]).collect();
    let cmp_idx: Vec<usize> = (0..m_states).filter(|&i| !in_excursion[i]).collect();
    let n_e = exc_idx.len();
    let n_c = cmp_idx.len();

    // Exact CTMC European value vector exp(A * T) * f
    let a_t: Vec<T> = a_flat.iter().map(|&v| v * expiry).collect();
    let exp_at = expm_real_pade6(&a_t, m_states)?;
    let mut eur_vec = vec![T::zero(); m_states];
    for i in 0..m_states {
        let mut s = T::zero();
        for j in 0..m_states {
            s += exp_at[i * m_states + j] * f_payoff[j];
        }
        eur_vec[i] = s;
    }

    // Precompute real matrix exponential V_{ee} = exp(A_{ee} * D) ONCE outside the Laplace loop!
    let mut a_ee_d = vec![T::zero(); n_e * n_e];
    for (r, &ir) in exc_idx.iter().enumerate() {
        for (c, &ic) in exc_idx.iter().enumerate() {
            a_ee_d[r * n_e + c] = a_flat[ir * m_states + ic] * window_duration;
        }
    }
    let v_ee = expm_real_pade6(&a_ee_d, n_e)?;
    let v_ones: Vec<T> = if need_rebate {
        (0..n_e)
            .map(|r| (0..n_e).fold(T::zero(), |acc, c| acc + v_ee[r * n_e + c]))
            .collect()
    } else {
        Vec::new()
    };

    let f_cplx: Vec<Cplx<T>> = f_payoff.iter().map(|&v| Cplx::from_real(v)).collect();
    let q_nodes = euler_nodes_and_weights(expiry, euler);

    let mut ki_vec = vec![T::zero(); m_states];
    let mut reb_vec = vec![T::zero(); m_states];

    for (q_j, w_j) in q_nodes {
        // 1. Solve (q I - A) w_tilde = f
        let mut q_minus_a = vec![Cplx::zero(); m_states * m_states];
        for i in 0..m_states {
            for j in 0..m_states {
                let neg_a = -a_flat[i * m_states + j];
                q_minus_a[i * m_states + j] = if i == j {
                    Cplx {
                        re: q_j.re + neg_a,
                        im: q_j.im,
                    }
                } else {
                    Cplx::from_real(neg_a)
                };
            }
        }
        let lu_full = ComplexLu::factor(q_minus_a, m_states)?;
        let w_tilde = lu_full.solve_vec(&f_cplx)?;

        // 2. Solve U_{entry}(q) (n_c x n_e): (q I_c - A_{cc}) U_entry = A_{ce}, skipping zero columns
        let mut lhs_cc = vec![Cplx::zero(); n_c * n_c];
        for (r, &ir) in cmp_idx.iter().enumerate() {
            for (c, &ic) in cmp_idx.iter().enumerate() {
                let neg_a = -a_flat[ir * m_states + ic];
                lhs_cc[r * n_c + c] = if r == c {
                    Cplx {
                        re: q_j.re + neg_a,
                        im: q_j.im,
                    }
                } else {
                    Cplx::from_real(neg_a)
                };
            }
        }
        let lu_cc = ComplexLu::factor(lhs_cc, n_c)?;
        let mut u_entry = vec![Cplx::zero(); n_c * n_e];
        let mut col_rhs_c = vec![Cplx::zero(); n_c];
        for (c, &ie) in exc_idx.iter().enumerate() {
            let mut any_nz = false;
            for (r, &ic) in cmp_idx.iter().enumerate() {
                let v = a_flat[ic * m_states + ie];
                if v.val() != 0.0 || v.has_nonzero_derivative_lanes() {
                    any_nz = true;
                }
                col_rhs_c[r] = Cplx::from_real(v);
            }
            if any_nz {
                let ue_col = lu_cc.solve_vec(&col_rhs_c)?;
                for r in 0..n_c {
                    u_entry[r * n_e + c] = ue_col[r];
                }
            }
        }

        // 3. Form M_{ee} = A_{ec} * U_{entry} (n_e x n_e), skipping zero A_{ec} entries
        let mut m_ee = vec![Cplx::zero(); n_e * n_e];
        for (r, &ir) in exc_idx.iter().enumerate() {
            for (k, &ic) in cmp_idx.iter().enumerate() {
                let a_rk = a_flat[ir * m_states + ic];
                if a_rk.val() != 0.0 || a_rk.has_nonzero_derivative_lanes() {
                    let row_m = r * n_e;
                    let row_u = k * n_e;
                    for c in 0..n_e {
                        let u_kc = u_entry[row_u + c];
                        m_ee[row_m + c] = m_ee[row_m + c].add(u_kc.scale(a_rk));
                    }
                }
            }
        }

        // 4. Block Schur complement S_{ee} = I_e - (I_e - e^{-q D} V_{ee})(q I_e - A_{ee})^{-1} M_{ee}
        let mut lhs_ee = vec![Cplx::zero(); n_e * n_e];
        for (r, &ir) in exc_idx.iter().enumerate() {
            for (c, &ic) in exc_idx.iter().enumerate() {
                let neg_a = -a_flat[ir * m_states + ic];
                lhs_ee[r * n_e + c] = if r == c {
                    Cplx {
                        re: q_j.re + neg_a,
                        im: q_j.im,
                    }
                } else {
                    Cplx::from_real(neg_a)
                };
            }
        }
        let lu_ee = ComplexLu::factor(lhs_ee, n_e)?;
        let exp_neg_qd = q_j.neg().scale(window_duration).exp();

        let mut schur_ee = vec![Cplx::zero(); n_e * n_e];
        for d in 0..n_e {
            schur_ee[d * n_e + d] = Cplx::one();
        }
        let mut m_col = vec![Cplx::zero(); n_e];
        for c in 0..n_e {
            let mut any_nz = false;
            for r in 0..n_e {
                let v = m_ee[r * n_e + c];
                if v.re.val() != 0.0
                    || v.im.val() != 0.0
                    || v.re.has_nonzero_derivative_lanes()
                    || v.im.has_nonzero_derivative_lanes()
                {
                    any_nz = true;
                }
                m_col[r] = v;
            }
            if any_nz {
                let w_col = lu_ee.solve_vec(&m_col)?;
                for r in 0..n_e {
                    let mut vw = Cplx::zero();
                    for k in 0..n_e {
                        vw = vw.add(w_col[k].scale(v_ee[r * n_e + k]));
                    }
                    let prod_rc = w_col[r].sub(exp_neg_qd.mul(vw));
                    schur_ee[r * n_e + c] = schur_ee[r * n_e + c].sub(prod_rc);
                }
            }
        }
        let lu_schur = ComplexLu::factor(schur_ee, n_e)?;

        let mut z_e = vec![Cplx::zero(); n_e];
        for r in 0..n_e {
            let mut vw = Cplx::zero();
            for (k, &ik) in exc_idx.iter().enumerate() {
                vw = vw.add(w_tilde[ik].scale(v_ee[r * n_e + k]));
            }
            z_e[r] = exp_neg_qd.mul(vw);
        }
        let u_e = lu_schur.solve_vec(&z_e)?;
        for (r, &ir) in exc_idx.iter().enumerate() {
            ki_vec[ir] += w_j * u_e[r].re;
        }
        for (r, &ic) in cmp_idx.iter().enumerate() {
            let mut uc = Cplx::zero();
            for k in 0..n_e {
                uc = uc.add(u_entry[r * n_e + k].mul(u_e[k]));
            }
            ki_vec[ic] += w_j * uc.re;
        }

        if need_rebate {
            let inv_q = Cplx::one().div(q_j)?;
            let factor = exp_neg_qd.mul(inv_q);
            let z_reb: Vec<Cplx<T>> = (0..n_e).map(|r| factor.scale(v_ones[r])).collect();
            let r_e = lu_schur.solve_vec(&z_reb)?;
            for (r, &ir) in exc_idx.iter().enumerate() {
                reb_vec[ir] += w_j * r_e[r].re;
            }
            for (r, &ic) in cmp_idx.iter().enumerate() {
                let mut rc = Cplx::zero();
                for k in 0..n_e {
                    rc = rc.add(u_entry[r * n_e + k].mul(r_e[k]));
                }
                reb_vec[ic] += w_j * rc.re;
            }
        }
    }

    Ok((eur_vec, ki_vec, reb_vec))
}

// ============================================================================
// Public Entry Points: Single-Barrier, Richardson, Double Parisian & American
// ============================================================================

/// Prices a single-barrier European Parisian option under a 1D or regime-switching CTMC.
pub fn price_ctmc_parisian<T: Real>(
    spec: &CtmcParisianSpec<T>,
) -> Result<CtmcParisianReport<T>, CtmcParisianError> {
    check_positive(spec.spot, "spot")?;
    check_positive(spec.strike, "strike")?;
    check_positive(spec.barrier, "barrier")?;
    check_finite(spec.rebate, "rebate")?;
    check_positive(spec.window_duration, "window_duration")?;
    check_finite(spec.rate, "rate")?;
    check_finite(spec.div_yield, "div_yield")?;
    check_positive(spec.expiry, "expiry")?;
    if spec.grid_states < 16 {
        return Err(CtmcParisianError::GridTooSmall {
            grid_states: spec.grid_states,
        });
    }
    validate_euler(&spec.euler)?;
    let schur_steps = validate_dynamics(&spec.dynamics, spec.solver_mode)?;

    let grid = build_single_pu_grid(
        spec.spot,
        spec.strike,
        spec.barrier,
        spec.expiry,
        &spec.dynamics,
        spec.grid_states,
    );
    let n = grid.nodes.len();
    let f_spatial = build_payoff_vector(
        &grid.nodes,
        grid.is_rate_space,
        spec.strike,
        spec.option_type,
    );
    let x_query = if grid.is_rate_space {
        spec.spot
    } else {
        spec.spot.ln()
    };
    let (w_start, w_lag) = smooth_lagrange_weights(&grid.nodes, x_query);
    let need_rebate = spec.rebate.val() != 0.0 || spec.rebate.has_nonzero_derivative_lanes();

    let (eur_spatial, ki_spatial, reb_spatial, used_schur) = if let Some(m_steps) = schur_steps {
        let g_tri =
            assemble_pure_diffusion_tridiag(&grid.nodes, spec.rate, spec.div_yield, &spec.dynamics);
        validate_conservative_generator(&g_tri.to_dense())?;
        let a_tri =
            build_discounted_tridiag(&g_tri, &grid.nodes, spec.rate, spec.dynamics.is_cir());
        let (eur, ki, reb) = solve_single_tridiag_schur(
            &a_tri,
            &f_spatial,
            grid.idx_barrier,
            spec.side.is_down(),
            need_rebate,
            spec.window_duration,
            spec.expiry,
            m_steps,
            &spec.euler,
        )?;
        (eur, ki, reb, true)
    } else {
        let g_dense =
            assemble_dense_generator(&grid.nodes, spec.rate, spec.div_yield, &spec.dynamics)?;
        let m_tot = g_dense.len();
        let a_flat =
            build_discounted_dense(&g_dense, &grid.nodes, spec.rate, spec.dynamics.is_cir());
        let regimes = m_tot / n;
        let mut f_full = Vec::with_capacity(m_tot);
        let mut in_exc = Vec::with_capacity(m_tot);
        for _ in 0..regimes {
            f_full.extend_from_slice(&f_spatial);
            for i in 0..n {
                in_exc.push(if spec.side.is_down() {
                    i < grid.idx_barrier
                } else {
                    i > grid.idx_barrier
                });
            }
        }
        let (eur_f, ki_f, reb_f) = solve_single_dense(
            &a_flat,
            m_tot,
            &f_full,
            &in_exc,
            need_rebate,
            spec.window_duration,
            spec.expiry,
            &spec.euler,
        )?;
        let init_offset = match spec.dynamics {
            CtmcMarkovDynamics::RegimeSwitchingBs { initial_regime, .. } => initial_regime * n,
            _ => 0,
        };
        (
            eur_f[init_offset..(init_offset + n)].to_vec(),
            ki_f[init_offset..(init_offset + n)].to_vec(),
            reb_f[init_offset..(init_offset + n)].to_vec(),
            false,
        )
    };

    let ctmc_european_price = eval_with_weights(&eur_spatial, w_start, &w_lag);
    let knock_in_price = eval_with_weights(&ki_spatial, w_start, &w_lag);
    let reb_pv = if need_rebate {
        spec.rebate * eval_with_weights(&reb_spatial, w_start, &w_lag)
    } else {
        T::zero()
    };
    let knock_out_price = ctmc_european_price - knock_in_price + reb_pv;
    let price = if spec.side.is_knock_in() {
        knock_in_price
    } else {
        knock_out_price
    };

    Ok(CtmcParisianReport {
        price,
        knock_in_price,
        knock_out_price,
        ctmc_european_price,
        grid_states: n,
        used_schur_reduction: used_schur,
    })
}

fn excursion_mesh_step_f64<T: Real>(spec: &CtmcParisianSpec<T>) -> f64 {
    let grid = build_single_pu_grid(
        spec.spot,
        spec.strike,
        spec.barrier,
        spec.expiry,
        &spec.dynamics,
        spec.grid_states,
    );
    let n = grid.nodes.len();
    if spec.side.is_down() {
        (grid.nodes[1].val() - grid.nodes[0].val()).max(1e-15)
    } else {
        (grid.nodes[n - 1].val() - grid.nodes[n - 2].val()).max(1e-15)
    }
}

/// Prices a single-barrier European Parisian option with two-grid `(n, 2n)` Richardson
/// extrapolation, achieving $O(\delta_n^4)$ spatial accuracy on diffusion/jump-diffusion
/// models and $O(\delta_n^2)$ extrapolated accuracy on pure-jump infinite-activity models.
pub fn price_ctmc_parisian_richardson<T: Real>(
    spec: &CtmcParisianSpec<T>,
) -> Result<CtmcParisianReport<T>, CtmcParisianError> {
    let coarse = price_ctmc_parisian(spec)?;
    let fine_solver = match spec.solver_mode {
        CtmcSolverMode::TridiagonalSchur { resolvent_steps } => CtmcSolverMode::TridiagonalSchur {
            resolvent_steps: resolvent_steps * 2,
        },
        CtmcSolverMode::Auto if spec.dynamics.is_pure_diffusion() => {
            CtmcSolverMode::TridiagonalSchur {
                resolvent_steps: 96,
            }
        }
        other => other,
    };
    let fine_spec = CtmcParisianSpec {
        grid_states: spec.grid_states * 2,
        solver_mode: fine_solver,
        ..*spec
    };
    let fine = price_ctmc_parisian(&fine_spec)?;

    let h_c = excursion_mesh_step_f64(spec);
    let h_f = excursion_mesh_step_f64(&fine_spec);
    let r = (h_c / h_f).max(1.25);
    let r2 = r * r;
    let w_fine = r2 / (r2 - 1.0);
    let w_coarse = 1.0 - w_fine;

    let ctmc_european_price =
        fine.ctmc_european_price * w_fine + coarse.ctmc_european_price * w_coarse;
    let knock_in_price = fine.knock_in_price * w_fine + coarse.knock_in_price * w_coarse;
    let knock_out_price = fine.knock_out_price * w_fine + coarse.knock_out_price * w_coarse;
    let price = if spec.side.is_knock_in() {
        knock_in_price
    } else {
        knock_out_price
    };

    Ok(CtmcParisianReport {
        price,
        knock_in_price,
        knock_out_price,
        ctmc_european_price,
        grid_states: fine.grid_states,
        used_schur_reduction: fine.used_schur_reduction,
    })
}

/// Prices a two-sided Double Parisian option ($\tau_{L, D_1}^- \wedge \tau_{U, D_2}^+$)
/// following Zhang & Li (`arXiv:2107.06605`, Appendix A.1).
pub fn price_ctmc_double_parisian<T: Real>(
    spec: &CtmcDoubleParisianSpec<T>,
) -> Result<CtmcParisianReport<T>, CtmcParisianError> {
    check_positive(spec.spot, "spot")?;
    check_positive(spec.strike, "strike")?;
    check_positive(spec.lower_barrier, "lower_barrier")?;
    check_positive(spec.upper_barrier, "upper_barrier")?;
    if spec.upper_barrier.val() <= spec.lower_barrier.val() {
        return Err(CtmcParisianError::InvalidParameter {
            field: "upper_barrier",
            value: spec.upper_barrier.val(),
            requirement: "> lower_barrier",
        });
    }
    check_positive(spec.lower_window, "lower_window")?;
    check_positive(spec.upper_window, "upper_window")?;
    check_finite(spec.rebate, "rebate")?;
    check_finite(spec.rate, "rate")?;
    check_finite(spec.div_yield, "div_yield")?;
    check_positive(spec.expiry, "expiry")?;
    if spec.grid_states < 16 {
        return Err(CtmcParisianError::GridTooSmall {
            grid_states: spec.grid_states,
        });
    }
    validate_euler(&spec.euler)?;
    let schur_steps = validate_dynamics(&spec.dynamics, spec.solver_mode)?;

    let grid = build_double_pu_grid(
        spec.spot,
        spec.strike,
        spec.lower_barrier,
        spec.upper_barrier,
        spec.expiry,
        &spec.dynamics,
        spec.grid_states,
    );
    let n = grid.nodes.len();
    let f_spatial = build_payoff_vector(
        &grid.nodes,
        grid.is_rate_space,
        spec.strike,
        spec.option_type,
    );
    let x_query = if grid.is_rate_space {
        spec.spot
    } else {
        spec.spot.ln()
    };
    let (w_start, w_lag) = smooth_lagrange_weights(&grid.nodes, x_query);
    let need_rebate = spec.rebate.val() != 0.0 || spec.rebate.has_nonzero_derivative_lanes();

    let (eur_spatial, ki_spatial, reb_spatial, used_schur) = if let Some(m_steps) = schur_steps {
        // Fast O(mn) 4x4 boundary Schur-complement reduction across (l^-, l^+, u^-, u^+)
        let g_tri =
            assemble_pure_diffusion_tridiag(&grid.nodes, spec.rate, spec.div_yield, &spec.dynamics);
        validate_conservative_generator(&g_tri.to_dense())?;
        let a_op = build_discounted_tridiag(&g_tri, &grid.nodes, spec.rate, spec.dynamics.is_cir());
        let eur_exp = TridiagResolventExp::build(
            &a_op.lower,
            &a_op.diag,
            &a_op.upper,
            spec.expiry,
            m_steps.max(16),
        )?;
        let eur_vec = eur_exp.apply_real(&f_spatial);

        // Lower excursion A1 = 0..idx_lower, Corridor Bc = idx_lower..=idx_upper, Upper A2 = (idx_upper+1)..n
        let n1 = grid.idx_lower;
        let c_start = grid.idx_lower;
        let c_len = grid.idx_upper - grid.idx_lower + 1;
        let a2_start = grid.idx_upper + 1;
        let n2 = n - a2_start;

        let v1_exp = TridiagResolventExp::build(
            &a_op.lower[..n1.saturating_sub(1)],
            &a_op.diag[..n1],
            &a_op.upper[..n1.saturating_sub(1)],
            spec.lower_window,
            m_steps,
        )?;
        let v2_exp = TridiagResolventExp::build(
            &a_op.lower[a2_start..],
            &a_op.diag[a2_start..],
            &a_op.upper[a2_start..],
            spec.upper_window,
            m_steps,
        )?;
        let v1_ones = if need_rebate {
            v1_exp.apply_real(&vec![T::one(); n1])
        } else {
            Vec::new()
        };
        let v2_ones = if need_rebate {
            v2_exp.apply_real(&vec![T::one(); n2])
        } else {
            Vec::new()
        };

        let lo_full: Vec<Cplx<T>> = a_op.lower.iter().map(|&v| Cplx::from_real(-v)).collect();
        let up_full: Vec<Cplx<T>> = a_op.upper.iter().map(|&v| Cplx::from_real(-v)).collect();
        let f_cplx: Vec<Cplx<T>> = f_spatial.iter().map(|&v| Cplx::from_real(v)).collect();
        let q_nodes = euler_nodes_and_weights(spec.expiry, &spec.euler);

        let mut ki_vec = vec![T::zero(); n];
        let mut reb_vec = vec![T::zero(); n];

        for (q_j, w_j) in q_nodes {
            let dg_full: Vec<Cplx<T>> = a_op
                .diag
                .iter()
                .map(|&d| Cplx {
                    re: q_j.re - d,
                    im: q_j.im,
                })
                .collect();

            let w_tilde = solve_complex_tridiag(&lo_full, &dg_full, &up_full, &f_cplx)?;
            let ew1 = q_j.neg().scale(spec.lower_window).exp();
            let ew2 = q_j.neg().scale(spec.upper_window).exp();

            // A1 exit hitting l^+ = idx_lower
            let mut r_a1 = vec![Cplx::zero(); n1];
            r_a1[n1 - 1] = Cplx::from_real(a_op.upper[n1 - 1]);
            let u1_a1 = solve_complex_tridiag(
                &lo_full[..n1.saturating_sub(1)],
                &dg_full[..n1],
                &up_full[..n1.saturating_sub(1)],
                &r_a1,
            )?;
            let v_u1_a1 = v1_exp.apply_complex(&u1_a1);
            let u_a1: Vec<Cplx<T>> = (0..n1).map(|i| u1_a1[i].sub(ew1.mul(v_u1_a1[i]))).collect();

            // A2 exit hitting u^- = idx_upper
            let mut r_a2 = vec![Cplx::zero(); n2];
            r_a2[0] = Cplx::from_real(a_op.lower[grid.idx_upper]);
            let u1_a2 = solve_complex_tridiag(
                &lo_full[a2_start..],
                &dg_full[a2_start..],
                &up_full[a2_start..],
                &r_a2,
            )?;
            let v_u1_a2 = v2_exp.apply_complex(&u1_a2);
            let u_a2: Vec<Cplx<T>> = (0..n2).map(|i| u1_a2[i].sub(ew2.mul(v_u1_a2[i]))).collect();

            // Corridor Bc = idx_lower..=idx_upper hitting l^- (idx_lower-1) and u^+ (a2_start)
            let mut r_c_lo = vec![Cplx::zero(); c_len];
            r_c_lo[0] = Cplx::from_real(a_op.lower[n1 - 1]);
            let u_c_lo = solve_complex_tridiag(
                &lo_full[c_start..(c_start + c_len - 1)],
                &dg_full[c_start..(c_start + c_len)],
                &up_full[c_start..(c_start + c_len - 1)],
                &r_c_lo,
            )?;

            let mut r_c_hi = vec![Cplx::zero(); c_len];
            r_c_hi[c_len - 1] = Cplx::from_real(a_op.upper[grid.idx_upper]);
            let u_c_hi = solve_complex_tridiag(
                &lo_full[c_start..(c_start + c_len - 1)],
                &dg_full[c_start..(c_start + c_len)],
                &up_full[c_start..(c_start + c_len - 1)],
                &r_c_hi,
            )?;

            // 4 boundary unknowns: [h(l^-), h(l^+), h(u^-), h(u^+)]
            let mut b4 = vec![Cplx::zero(); 16];
            for d in 0..4 {
                b4[d * 4 + d] = Cplx::one();
            }
            // h(l^-) - u_a1[n1-1] * h(l^+) = z1[n1-1]
            b4[1] = u_a1[n1 - 1].neg();
            // h(l^+) - u_c_lo[0] * h(l^-) - u_c_hi[0] * h(u^+) = 0
            b4[4] = u_c_lo[0].neg();
            b4[7] = u_c_hi[0].neg();
            // h(u^-) - u_c_lo[c_len-1] * h(l^-) - u_c_hi[c_len-1] * h(u^+) = 0
            b4[8] = u_c_lo[c_len - 1].neg();
            b4[11] = u_c_hi[c_len - 1].neg();
            // h(u^+) - u_a2[0] * h(u^-) = z2[0]
            b4[14] = u_a2[0].neg();
            let lu4 = ComplexLu::factor(b4, 4)?;

            let vw1 = v1_exp.apply_complex(&w_tilde[..n1]);
            let vw2 = v2_exp.apply_complex(&w_tilde[a2_start..]);
            let z1: Vec<Cplx<T>> = vw1.into_iter().map(|v| ew1.mul(v)).collect();
            let z2: Vec<Cplx<T>> = vw2.into_iter().map(|v| ew2.mul(v)).collect();
            let h4 = lu4.solve_vec(&[z1[n1 - 1], Cplx::zero(), Cplx::zero(), z2[0]])?;
            let (h_lm, h_lp, h_um, h_up) = (h4[0], h4[1], h4[2], h4[3]);

            for i in 0..n1 {
                ki_vec[i] += w_j * z1[i].add(u_a1[i].mul(h_lp)).re;
            }
            for i in 0..c_len {
                ki_vec[c_start + i] += w_j * u_c_lo[i].mul(h_lm).add(u_c_hi[i].mul(h_up)).re;
            }
            for i in 0..n2 {
                ki_vec[a2_start + i] += w_j * z2[i].add(u_a2[i].mul(h_um)).re;
            }

            if need_rebate {
                let inv_q = Cplx::one().div(q_j)?;
                let f1 = ew1.mul(inv_q);
                let f2 = ew2.mul(inv_q);
                let h4_r = lu4.solve_vec(&[
                    f1.scale(v1_ones[n1 - 1]),
                    Cplx::zero(),
                    Cplx::zero(),
                    f2.scale(v2_ones[0]),
                ])?;
                for i in 0..n1 {
                    reb_vec[i] += w_j * f1.scale(v1_ones[i]).add(u_a1[i].mul(h4_r[1])).re;
                }
                for i in 0..c_len {
                    reb_vec[c_start + i] +=
                        w_j * u_c_lo[i].mul(h4_r[0]).add(u_c_hi[i].mul(h4_r[3])).re;
                }
                for i in 0..n2 {
                    reb_vec[a2_start + i] +=
                        w_j * f2.scale(v2_ones[i]).add(u_a2[i].mul(h4_r[2])).re;
                }
            }
        }

        (eur_vec, ki_vec, reb_vec, true)
    } else {
        // General Dense Multi-Sided Parisian Solver (Zhang & Li Appendix A.1, Eq. A.8)
        let g_dense =
            assemble_dense_generator(&grid.nodes, spec.rate, spec.div_yield, &spec.dynamics)?;
        let m_tot = g_dense.len();
        let a_flat =
            build_discounted_dense(&g_dense, &grid.nodes, spec.rate, spec.dynamics.is_cir());
        let regimes = m_tot / n;
        let mut f_full = Vec::with_capacity(m_tot);
        let mut a1_idx = Vec::new();
        let mut a2_idx = Vec::new();
        let mut bc_idx = Vec::new();
        for r_idx in 0..regimes {
            f_full.extend_from_slice(&f_spatial);
            for i in 0..n {
                let g_i = r_idx * n + i;
                if i < grid.idx_lower {
                    a1_idx.push(g_i);
                } else if i > grid.idx_upper {
                    a2_idx.push(g_i);
                } else {
                    bc_idx.push(g_i);
                }
            }
        }

        let a_t: Vec<T> = a_flat.iter().map(|&v| v * spec.expiry).collect();
        let exp_at = expm_real_pade6(&a_t, m_tot)?;
        let eur_full: Vec<T> = (0..m_tot)
            .map(|i| (0..m_tot).fold(T::zero(), |acc, j| acc + exp_at[i * m_tot + j] * f_full[j]))
            .collect();

        let n1 = a1_idx.len();
        let n2 = a2_idx.len();
        let mut a11_d = vec![T::zero(); n1 * n1];
        for (r, &ir) in a1_idx.iter().enumerate() {
            for (c, &ic) in a1_idx.iter().enumerate() {
                a11_d[r * n1 + c] = a_flat[ir * m_tot + ic] * spec.lower_window;
            }
        }
        let v1 = expm_real_pade6(&a11_d, n1)?;

        let mut a22_d = vec![T::zero(); n2 * n2];
        for (r, &ir) in a2_idx.iter().enumerate() {
            for (c, &ic) in a2_idx.iter().enumerate() {
                a22_d[r * n2 + c] = a_flat[ir * m_tot + ic] * spec.upper_window;
            }
        }
        let v2 = expm_real_pade6(&a22_d, n2)?;

        let f_cplx: Vec<Cplx<T>> = f_full.iter().map(|&v| Cplx::from_real(v)).collect();
        let q_nodes = euler_nodes_and_weights(spec.expiry, &spec.euler);
        let mut ki_full = vec![T::zero(); m_tot];
        let mut reb_full = vec![T::zero(); m_tot];

        let a1_comp: Vec<usize> = (0..m_tot).filter(|i| !a1_idx.contains(i)).collect();
        let a2_comp: Vec<usize> = (0..m_tot).filter(|i| !a2_idx.contains(i)).collect();
        let b_union: Vec<usize> = (0..m_tot).filter(|i| !bc_idx.contains(i)).collect();

        for (q_j, w_j) in q_nodes {
            let mut q_minus_a = vec![Cplx::zero(); m_tot * m_tot];
            for i in 0..m_tot {
                for j in 0..m_tot {
                    let neg_a = -a_flat[i * m_tot + j];
                    q_minus_a[i * m_tot + j] = if i == j {
                        Cplx {
                            re: q_j.re + neg_a,
                            im: q_j.im,
                        }
                    } else {
                        Cplx::from_real(neg_a)
                    };
                }
            }
            let lu_full = ComplexLu::factor(q_minus_a.clone(), m_tot)?;
            let w_tilde = lu_full.solve_vec(&f_cplx)?;

            let ew1 = q_j.neg().scale(spec.lower_window).exp();
            let ew2 = q_j.neg().scale(spec.upper_window).exp();

            // Assemble I - U(q) on m_tot x m_tot
            let mut i_minus_u = vec![Cplx::zero(); m_tot * m_tot];
            for d in 0..m_tot {
                i_minus_u[d * m_tot + d] = Cplx::one();
            }

            // Rows in A1: U_{A1}^-(q, D1) onto columns in A1^c
            let mut lhs1 = vec![Cplx::zero(); n1 * n1];
            for (r, &ir) in a1_idx.iter().enumerate() {
                for (c, &ic) in a1_idx.iter().enumerate() {
                    lhs1[r * n1 + c] = q_minus_a[ir * m_tot + ic];
                }
            }
            let lu1 = ComplexLu::factor(lhs1, n1)?;
            for &jc in &a1_comp {
                let rhs: Vec<Cplx<T>> = a1_idx
                    .iter()
                    .map(|&ir| Cplx::from_real(a_flat[ir * m_tot + jc]))
                    .collect();
                let u1_col = lu1.solve_vec(&rhs)?;
                for (r, &ir) in a1_idx.iter().enumerate() {
                    let mut vu = Cplx::zero();
                    for k in 0..n1 {
                        vu = vu.add(u1_col[k].scale(v1[r * n1 + k]));
                    }
                    i_minus_u[ir * m_tot + jc] = u1_col[r].sub(ew1.mul(vu)).neg();
                }
            }

            // Rows in A2: U_{A2}^-(q, D2) onto columns in A2^c
            let mut lhs2 = vec![Cplx::zero(); n2 * n2];
            for (r, &ir) in a2_idx.iter().enumerate() {
                for (c, &ic) in a2_idx.iter().enumerate() {
                    lhs2[r * n2 + c] = q_minus_a[ir * m_tot + ic];
                }
            }
            let lu2 = ComplexLu::factor(lhs2, n2)?;
            for &jc in &a2_comp {
                let rhs: Vec<Cplx<T>> = a2_idx
                    .iter()
                    .map(|&ir| Cplx::from_real(a_flat[ir * m_tot + jc]))
                    .collect();
                let u1_col = lu2.solve_vec(&rhs)?;
                for (r, &ir) in a2_idx.iter().enumerate() {
                    let mut vu = Cplx::zero();
                    for k in 0..n2 {
                        vu = vu.add(u1_col[k].scale(v2[r * n2 + k]));
                    }
                    i_minus_u[ir * m_tot + jc] = u1_col[r].sub(ew2.mul(vu)).neg();
                }
            }

            // Rows in Bc: U_B^+(q) onto columns in B = A1 U A2
            let nc = bc_idx.len();
            let mut lhsc = vec![Cplx::zero(); nc * nc];
            for (r, &ir) in bc_idx.iter().enumerate() {
                for (c, &ic) in bc_idx.iter().enumerate() {
                    lhsc[r * nc + c] = q_minus_a[ir * m_tot + ic];
                }
            }
            let luc = ComplexLu::factor(lhsc, nc)?;
            for &jb in &b_union {
                let rhs: Vec<Cplx<T>> = bc_idx
                    .iter()
                    .map(|&ir| Cplx::from_real(a_flat[ir * m_tot + jb]))
                    .collect();
                let uc_col = luc.solve_vec(&rhs)?;
                for (r, &ir) in bc_idx.iter().enumerate() {
                    i_minus_u[ir * m_tot + jb] = uc_col[r].neg();
                }
            }

            let lu_h = ComplexLu::factor(i_minus_u, m_tot)?;
            let mut rhs_h = vec![Cplx::zero(); m_tot];
            for (r, &ir) in a1_idx.iter().enumerate() {
                let mut vw = Cplx::zero();
                for (k, &ik) in a1_idx.iter().enumerate() {
                    vw = vw.add(w_tilde[ik].scale(v1[r * n1 + k]));
                }
                rhs_h[ir] = ew1.mul(vw);
            }
            for (r, &ir) in a2_idx.iter().enumerate() {
                let mut vw = Cplx::zero();
                for (k, &ik) in a2_idx.iter().enumerate() {
                    vw = vw.add(w_tilde[ik].scale(v2[r * n2 + k]));
                }
                rhs_h[ir] = ew2.mul(vw);
            }
            let u_sol = lu_h.solve_vec(&rhs_h)?;
            for i in 0..m_tot {
                ki_full[i] += w_j * u_sol[i].re;
            }

            if need_rebate {
                let inv_q = Cplx::one().div(q_j)?;
                let mut rhs_r = vec![Cplx::zero(); m_tot];
                for (r, &ir) in a1_idx.iter().enumerate() {
                    let s = (0..n1).fold(T::zero(), |acc, k| acc + v1[r * n1 + k]);
                    rhs_r[ir] = ew1.mul(inv_q).scale(s);
                }
                for (r, &ir) in a2_idx.iter().enumerate() {
                    let s = (0..n2).fold(T::zero(), |acc, k| acc + v2[r * n2 + k]);
                    rhs_r[ir] = ew2.mul(inv_q).scale(s);
                }
                let r_sol = lu_h.solve_vec(&rhs_r)?;
                for i in 0..m_tot {
                    reb_full[i] += w_j * r_sol[i].re;
                }
            }
        }

        let init_offset = match spec.dynamics {
            CtmcMarkovDynamics::RegimeSwitchingBs { initial_regime, .. } => initial_regime * n,
            _ => 0,
        };
        (
            eur_full[init_offset..(init_offset + n)].to_vec(),
            ki_full[init_offset..(init_offset + n)].to_vec(),
            reb_full[init_offset..(init_offset + n)].to_vec(),
            false,
        )
    };

    let ctmc_european_price = eval_with_weights(&eur_spatial, w_start, &w_lag);
    let knock_in_price = eval_with_weights(&ki_spatial, w_start, &w_lag);
    let reb_pv = if need_rebate {
        spec.rebate * eval_with_weights(&reb_spatial, w_start, &w_lag)
    } else {
        T::zero()
    };
    let knock_out_price = ctmc_european_price - knock_in_price + reb_pv;
    let price = match spec.side {
        CtmcDoubleParisianSide::KnockIn => knock_in_price,
        CtmcDoubleParisianSide::KnockOut => knock_out_price,
    };

    Ok(CtmcParisianReport {
        price,
        knock_in_price,
        knock_out_price,
        ctmc_european_price,
        grid_states: n,
        used_schur_reduction: used_schur,
    })
}

// ============================================================================
// Liu, Yang & Zhang (2025, Theorem 3.1) American Knock-In Parisian Engine
// ============================================================================

/// Exact exponential Filon weights $(w_0(z), w_1(z))$ for $\int_0^1 (1-s, s) e^{-z s}\,\mathrm{d}s$.
fn filon_segment_weights<T: Real>(z: Cplx<T>) -> Result<(Cplx<T>, Cplx<T>), CtmcParisianError> {
    if z.abs_val() < 1e-2 {
        // w_0(z) = 1/2 - z/6 + z^2/24 - z^3/120 + z^4/720
        // w_1(z) = 1/2 - z/3 + z^2/8  - z^3/30  + z^4/144
        let z2 = z.mul(z);
        let z3 = z2.mul(z);
        let z4 = z2.mul(z2);
        let half = Cplx::from_real(T::from_f64(0.5));
        let w0 = half
            .sub(z.scale(T::from_f64(1.0 / 6.0)))
            .add(z2.scale(T::from_f64(1.0 / 24.0)))
            .sub(z3.scale(T::from_f64(1.0 / 120.0)))
            .add(z4.scale(T::from_f64(1.0 / 720.0)));
        let w1 = half
            .sub(z.scale(T::from_f64(1.0 / 3.0)))
            .add(z2.scale(T::from_f64(0.125)))
            .sub(z3.scale(T::from_f64(1.0 / 30.0)))
            .add(z4.scale(T::from_f64(1.0 / 144.0)));
        Ok((w0, w1))
    } else {
        let z2 = z.mul(z);
        let ez = z.neg().exp();
        let w0 = z.sub(Cplx::one()).add(ez).div(z2)?;
        let w1 = Cplx::one().sub(Cplx::one().add(z).mul(ez)).div(z2)?;
        Ok((w0, w1))
    }
}

struct AmericanCallBoundaryGuard {
    enabled: bool,
    spots: Vec<f64>,
    strike: f64,
    rate: f64,
    div_yield: f64,
}

impl AmericanCallBoundaryGuard {
    fn new<T: Real>(
        nodes: &[T],
        is_rate_space: bool,
        option_type: OptionType,
        strike: T,
        rate: T,
        div_yield: T,
    ) -> Self {
        let enabled = !is_rate_space && option_type == OptionType::Call;
        let spots = if enabled {
            nodes.iter().map(|x| x.val().exp()).collect()
        } else {
            Vec::new()
        };
        Self {
            enabled,
            spots,
            strike: strike.val(),
            rate: rate.val(),
            div_yield: div_yield.val(),
        }
    }

    #[inline]
    fn allows_exercise(&self, spatial_idx: usize, u_horizon: f64, f_val: f64) -> bool {
        if f_val <= 0.0 {
            return false;
        }
        if !self.enabled {
            return true;
        }
        // On the untruncated domain, Jensen's inequality bounds European call continuation below
        // by S * exp(-q * u) - K * exp(-r * u); any shortfall when this exceeds S - K is purely
        // an upper-boundary truncation artifact near x_max.
        let jensen_lb = self.spots[spatial_idx] * (-self.div_yield * u_horizon).exp()
            - self.strike * (-self.rate * u_horizon).exp();
        jensen_lb < f_val - 1e-13
    }
}

/// Solves $\min((\mathbf{I} - \Delta u\,\mathbf{A})\mathbf{c}_m - \mathbf{c}_{m-1}, \mathbf{c}_m - \mathbf{f}) = \mathbf{0}$
/// on a tridiagonal $M$-matrix via Howard policy iteration, returning the trajectory
/// of early-exercise premiums $\boldsymbol{\varepsilon}_m = \mathbf{c}_m^{\text{Am}} - \mathbf{c}_m^{\text{Eur}} \ge \mathbf{0}$
/// and terminal vanilla American value $\mathbf{c}_M^{\text{Am}}$.
fn backward_american_eep_tridiag<T: Real>(
    a_op: &TridiagGenerator<T>,
    f_payoff: &[T],
    expiry: T,
    steps: usize,
    guard: &AmericanCallBoundaryGuard,
) -> Result<(Vec<Vec<T>>, Vec<T>), CtmcParisianError> {
    let n = f_payoff.len();
    let du = expiry / (steps as f64);
    let m_lo: Vec<T> = a_op.lower.iter().map(|&v| -du * v).collect();
    let m_dg: Vec<T> = (0..n).map(|i| T::one() - du * a_op.diag[i]).collect();
    let m_up: Vec<T> = a_op.upper.iter().map(|&v| -du * v).collect();
    let eur_factor = RealTridiagFactor::factor(&m_lo, &m_dg, &m_up)?;

    let mut c_eur = f_payoff.to_vec();
    let mut c_am = f_payoff.to_vec();
    let mut eep_slices = Vec::with_capacity(steps + 1);
    eep_slices.push(vec![T::zero(); n]);
    let mut ever_exercised = false;

    for step_idx in 0..steps {
        let u_hor = (step_idx + 1) as f64 * du.val();
        eur_factor.solve_real_in_place(&mut c_eur);

        // Primal Howard policy iteration on M * c - c_prev >= 0, c - f >= 0
        let c_prev = c_am.clone();
        let mut active: Vec<bool> = (0..n)
            .map(|i| {
                let f_v = f_payoff[i].val();
                if !guard.allows_exercise(i, u_hor, f_v) {
                    false
                } else if i == 0 || i + 1 == n {
                    f_v > c_eur[i].val() + 1e-13
                } else {
                    c_prev[i].val() <= f_v
                }
            })
            .collect();

        for _ in 0..16 {
            let mut h_lo = vec![0.0_f64; n.saturating_sub(1)];
            let mut h_dg = vec![1.0_f64; n];
            let mut h_up = vec![0.0_f64; n.saturating_sub(1)];
            let mut h_rhs = vec![0.0_f64; n];
            for i in 0..n {
                if active[i] {
                    h_dg[i] = 1.0;
                    h_rhs[i] = f_payoff[i].val();
                } else {
                    h_dg[i] = m_dg[i].val();
                    if i > 0 {
                        h_lo[i - 1] = m_lo[i - 1].val();
                    }
                    if i + 1 < n {
                        h_up[i] = m_up[i].val();
                    }
                    h_rhs[i] = c_prev[i].val();
                }
            }
            let fac = RealTridiagFactor::factor(&h_lo, &h_dg, &h_up)?;
            let mut cand = h_rhs;
            fac.solve_real_in_place(&mut cand);

            let mut next_active = active.clone();
            for i in 1..(n - 1) {
                let f_v = f_payoff[i].val();
                if !guard.allows_exercise(i, u_hor, f_v) {
                    next_active[i] = false;
                    continue;
                }
                let lhs_res = m_dg[i].val() * cand[i]
                    + m_lo[i - 1].val() * cand[i - 1]
                    + m_up[i].val() * cand[i + 1]
                    - c_prev[i].val();
                let obs_gap = cand[i] - f_v;
                next_active[i] = if active[i] {
                    lhs_res >= -1e-13
                } else {
                    obs_gap < -1e-13
                };
            }
            if next_active == active {
                break;
            }
            active = next_active;
        }

        if active.iter().any(|&b| b) {
            ever_exercised = true;
        }
        if !ever_exercised {
            c_am.clone_from(&c_eur);
            eep_slices.push(vec![T::zero(); n]);
            continue;
        }

        // Exact tangent/Hessian solve in `T: Real` at the converged optimal stopping policy
        let mut t_lo = vec![T::zero(); n.saturating_sub(1)];
        let mut t_dg = vec![T::one(); n];
        let mut t_up = vec![T::zero(); n.saturating_sub(1)];
        let mut t_rhs = vec![T::zero(); n];
        for i in 0..n {
            if active[i] {
                t_dg[i] = T::one();
                t_rhs[i] = f_payoff[i];
            } else {
                t_dg[i] = m_dg[i];
                if i > 0 {
                    t_lo[i - 1] = m_lo[i - 1];
                }
                if i + 1 < n {
                    t_up[i] = m_up[i];
                }
                t_rhs[i] = c_prev[i];
            }
        }
        let t_fac = RealTridiagFactor::factor(&t_lo, &t_dg, &t_up)?;
        t_fac.solve_real_in_place(&mut t_rhs);
        c_am = t_rhs;

        let eep: Vec<T> = (0..n)
            .map(|i| {
                let diff = c_am[i] - c_eur[i];
                if diff.val() > 1e-12 { diff } else { T::zero() }
            })
            .collect();
        eep_slices.push(eep);
    }

    Ok((eep_slices, c_am))
}

fn backward_american_eep_dense<T: Real>(
    a_flat: &[T],
    m_states: usize,
    n_spatial: usize,
    f_full: &[T],
    expiry: T,
    steps: usize,
    guard: &AmericanCallBoundaryGuard,
) -> Result<(Vec<Vec<T>>, Vec<T>), CtmcParisianError> {
    let du = expiry / (steps as f64);
    let mut m_mat = vec![T::zero(); m_states * m_states];
    for i in 0..m_states {
        for j in 0..m_states {
            m_mat[i * m_states + j] = if i == j {
                T::one() - du * a_flat[i * m_states + j]
            } else {
                -du * a_flat[i * m_states + j]
            };
        }
    }
    let eur_lu = RealLu::factor(m_mat.clone(), m_states)?;

    let mut c_eur = f_full.to_vec();
    let mut c_am = f_full.to_vec();
    let mut eep_slices = Vec::with_capacity(steps + 1);
    eep_slices.push(vec![T::zero(); m_states]);
    let mut ever_exercised = false;

    let is_boundary = |idx: usize| -> bool {
        let rem = idx % n_spatial;
        rem == 0 || rem + 1 == n_spatial
    };

    for step_idx in 0..steps {
        let u_hor = (step_idx + 1) as f64 * du.val();
        c_eur = eur_lu.solve_vec(&c_eur);
        let c_prev = c_am.clone();

        let mut active: Vec<bool> = (0..m_states)
            .map(|i| {
                let f_v = f_full[i].val();
                if !guard.allows_exercise(i % n_spatial, u_hor, f_v) {
                    false
                } else if is_boundary(i) {
                    f_v > c_eur[i].val() + 1e-13
                } else {
                    c_prev[i].val() <= f_v
                }
            })
            .collect();

        for _ in 0..16 {
            let mut h_mat = vec![0.0_f64; m_states * m_states];
            let mut h_rhs = vec![0.0_f64; m_states];
            for i in 0..m_states {
                if active[i] {
                    h_mat[i * m_states + i] = 1.0;
                    h_rhs[i] = f_full[i].val();
                } else {
                    for j in 0..m_states {
                        h_mat[i * m_states + j] = m_mat[i * m_states + j].val();
                    }
                    h_rhs[i] = c_prev[i].val();
                }
            }
            let lu_p = RealLu::factor(h_mat, m_states)?;
            let cand = lu_p.solve_vec(&h_rhs);

            let mut next_active = active.clone();
            for i in 0..m_states {
                if is_boundary(i) {
                    continue;
                }
                let f_v = f_full[i].val();
                if !guard.allows_exercise(i % n_spatial, u_hor, f_v) {
                    next_active[i] = false;
                    continue;
                }
                let mut m_cand = 0.0_f64;
                for j in 0..m_states {
                    m_cand += m_mat[i * m_states + j].val() * cand[j];
                }
                let lhs_res = m_cand - c_prev[i].val();
                let obs_gap = cand[i] - f_v;
                next_active[i] = if active[i] {
                    lhs_res >= -1e-13
                } else {
                    obs_gap < -1e-13
                };
            }
            if next_active == active {
                break;
            }
            active = next_active;
        }

        if active.iter().any(|&b| b) {
            ever_exercised = true;
        }
        if !ever_exercised {
            c_am.clone_from(&c_eur);
            eep_slices.push(vec![T::zero(); m_states]);
            continue;
        }

        let mut t_mat = vec![T::zero(); m_states * m_states];
        let mut t_rhs = vec![T::zero(); m_states];
        for i in 0..m_states {
            if active[i] {
                t_mat[i * m_states + i] = T::one();
                t_rhs[i] = f_full[i];
            } else {
                for j in 0..m_states {
                    t_mat[i * m_states + j] = m_mat[i * m_states + j];
                }
                t_rhs[i] = c_prev[i];
            }
        }
        let lu_t = RealLu::factor(t_mat, m_states)?;
        c_am = lu_t.solve_vec(&t_rhs);

        let eep: Vec<T> = (0..m_states)
            .map(|i| {
                let diff = c_am[i] - c_eur[i];
                if diff.val() > 1e-12 { diff } else { T::zero() }
            })
            .collect();
        eep_slices.push(eep);
    }

    Ok((eep_slices, c_am))
}

/// Evaluates $\widetilde{\boldsymbol{\varepsilon}}(q) = \int_0^T e^{-q u}\boldsymbol{\varepsilon}(u)\,\mathrm{d}u + e^{-q T}(q\mathbf{I}-\mathbf{A})^{-1}\boldsymbol{\varepsilon}(T)$.
fn eep_laplace_vector<T: Real>(
    eep_slices: &[Vec<T>],
    q_j: Cplx<T>,
    expiry: T,
    tail_resolvent_eep_t: &[Cplx<T>],
) -> Result<Vec<Cplx<T>>, CtmcParisianError> {
    let steps = eep_slices.len() - 1;
    let m_states = eep_slices[0].len();
    let du = expiry / (steps as f64);
    let z = q_j.scale(du);
    let (w0, w1) = filon_segment_weights(z)?;

    let mut out = vec![Cplx::zero(); m_states];
    let step_decay = z.neg().exp();
    let mut exp_q_um = Cplx::one();

    for m in 1..=steps {
        let g_prev = &eep_slices[m - 1];
        let g_curr = &eep_slices[m];
        let seg_factor = exp_q_um.scale(du);
        let c0 = seg_factor.mul(w0);
        let c1 = seg_factor.mul(w1);
        for i in 0..m_states {
            let term = c0.scale(g_prev[i]).add(c1.scale(g_curr[i]));
            out[i] = out[i].add(term);
        }
        exp_q_um = exp_q_um.mul(step_decay);
    }

    let exp_neg_qt = q_j.neg().scale(expiry).exp();
    for i in 0..m_states {
        out[i] = out[i].add(exp_neg_qt.mul(tail_resolvent_eep_t[i]));
    }
    Ok(out)
}

/// Prices a knock-in American Parisian option by coupling the backward CTMC American
/// LCP early-exercise value $V^{\text{Am}}(T - \tau, X_\tau)$ with the Parisian
/// hitting kernel $\mathbf{H}(q + r)$ (Liu, Yang & Zhang `arXiv:2503.11053`, Theorem 3.1).
pub fn price_ctmc_american_parisian<T: Real>(
    spec: &CtmcAmericanParisianSpec<T>,
) -> Result<CtmcAmericanParisianReport<T>, CtmcParisianError> {
    if !spec.side.is_knock_in() {
        return Err(CtmcParisianError::InvalidParameter {
            field: "side",
            value: -1.0,
            requirement: "DownAndIn or UpAndIn (Theorem 3.1 knock-in decomposition)",
        });
    }
    check_positive(spec.spot, "spot")?;
    check_positive(spec.strike, "strike")?;
    check_positive(spec.barrier, "barrier")?;
    check_positive(spec.window_duration, "window_duration")?;
    check_finite(spec.rate, "rate")?;
    check_finite(spec.div_yield, "div_yield")?;
    check_positive(spec.expiry, "expiry")?;
    if spec.grid_states < 16 {
        return Err(CtmcParisianError::GridTooSmall {
            grid_states: spec.grid_states,
        });
    }
    if spec.exercise_steps < 8 {
        return Err(CtmcParisianError::InvalidParameter {
            field: "exercise_steps",
            value: spec.exercise_steps as f64,
            requirement: ">= 8",
        });
    }
    validate_euler(&spec.euler)?;
    let schur_steps = validate_dynamics(&spec.dynamics, spec.solver_mode)?;

    let grid = build_single_pu_grid(
        spec.spot,
        spec.strike,
        spec.barrier,
        spec.expiry,
        &spec.dynamics,
        spec.grid_states,
    );
    let n = grid.nodes.len();
    let f_spatial = build_payoff_vector(
        &grid.nodes,
        grid.is_rate_space,
        spec.strike,
        spec.option_type,
    );
    let x_query = if grid.is_rate_space {
        spec.spot
    } else {
        spec.spot.ln()
    };
    let (w_start, w_lag) = smooth_lagrange_weights(&grid.nodes, x_query);
    let call_guard = AmericanCallBoundaryGuard::new(
        &grid.nodes,
        grid.is_rate_space,
        spec.option_type,
        spec.strike,
        spec.rate,
        spec.div_yield,
    );

    let (eur_ki_spatial, eep_ki_spatial, van_am_spatial, used_schur) = if let Some(m_steps) =
        schur_steps
    {
        let g_tri =
            assemble_pure_diffusion_tridiag(&grid.nodes, spec.rate, spec.div_yield, &spec.dynamics);
        validate_conservative_generator(&g_tri.to_dense())?;
        let a_op = build_discounted_tridiag(&g_tri, &grid.nodes, spec.rate, spec.dynamics.is_cir());
        let (_, eur_ki, _) = solve_single_tridiag_schur(
            &a_op,
            &f_spatial,
            grid.idx_barrier,
            spec.side.is_down(),
            false,
            spec.window_duration,
            spec.expiry,
            m_steps,
            &spec.euler,
        )?;

        let (eep_slices, van_am) = backward_american_eep_tridiag(
            &a_op,
            &f_spatial,
            spec.expiry,
            spec.exercise_steps,
            &call_guard,
        )?;

        let max_eep = eep_slices
            .last()
            .unwrap()
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.val().abs()));
        let has_eep_ad = eep_slices
            .last()
            .unwrap()
            .iter()
            .any(|v| v.has_nonzero_derivative_lanes());

        let mut eep_ki = vec![T::zero(); n];
        if max_eep > 0.0 || has_eep_ad {
            let eep_t_cplx: Vec<Cplx<T>> = eep_slices
                .last()
                .unwrap()
                .iter()
                .map(|&v| Cplx::from_real(v))
                .collect();
            let lo_full: Vec<Cplx<T>> = a_op.lower.iter().map(|&v| Cplx::from_real(-v)).collect();
            let up_full: Vec<Cplx<T>> = a_op.upper.iter().map(|&v| Cplx::from_real(-v)).collect();
            let q_nodes = euler_nodes_and_weights(spec.expiry, &spec.euler);

            if spec.side.is_down() {
                let n_a = grid.idx_barrier;
                let n_c = n - n_a;
                let v_exp = TridiagResolventExp::build(
                    &a_op.lower[..n_a.saturating_sub(1)],
                    &a_op.diag[..n_a],
                    &a_op.upper[..n_a.saturating_sub(1)],
                    spec.window_duration,
                    m_steps,
                )?;
                for (q_j, w_j) in q_nodes {
                    let dg_full: Vec<Cplx<T>> = a_op
                        .diag
                        .iter()
                        .map(|&d| Cplx {
                            re: q_j.re - d,
                            im: q_j.im,
                        })
                        .collect();
                    let tail_res =
                        solve_complex_tridiag(&lo_full, &dg_full, &up_full, &eep_t_cplx)?;
                    let w_eep = eep_laplace_vector(&eep_slices, q_j, spec.expiry, &tail_res)?;

                    let mut rhs_u1 = vec![Cplx::zero(); n_a];
                    rhs_u1[n_a - 1] = Cplx::from_real(a_op.upper[n_a - 1]);
                    let u1_p = solve_complex_tridiag(
                        &lo_full[..n_a.saturating_sub(1)],
                        &dg_full[..n_a],
                        &up_full[..n_a.saturating_sub(1)],
                        &rhs_u1,
                    )?;
                    let v_u1 = v_exp.apply_complex(&u1_p);
                    let ew = q_j.neg().scale(spec.window_duration).exp();
                    let u_plus: Vec<Cplx<T>> =
                        (0..n_a).map(|i| u1_p[i].sub(ew.mul(v_u1[i]))).collect();

                    let mut rhs_um = vec![Cplx::zero(); n_c];
                    rhs_um[0] = Cplx::from_real(a_op.lower[n_a - 1]);
                    let u_minus = solve_complex_tridiag(
                        &lo_full[n_a..],
                        &dg_full[n_a..],
                        &up_full[n_a..],
                        &rhs_um,
                    )?;

                    let delta = Cplx::one().sub(u_minus[0].mul(u_plus[n_a - 1]));
                    let vw = v_exp.apply_complex(&w_eep[..n_a]);
                    let z_vec: Vec<Cplx<T>> = vw.into_iter().map(|v| ew.mul(v)).collect();
                    let h_minus = z_vec[n_a - 1].div(delta)?;
                    let h_plus = u_minus[0].mul(h_minus);

                    for i in 0..n_a {
                        eep_ki[i] += w_j * z_vec[i].add(u_plus[i].mul(h_plus)).re;
                    }
                    for i in 0..n_c {
                        eep_ki[n_a + i] += w_j * u_minus[i].mul(h_minus).re;
                    }
                }
            } else {
                let c_len = grid.idx_barrier + 1;
                let a_start = grid.idx_barrier + 1;
                let n_a = n - a_start;
                let v_exp = TridiagResolventExp::build(
                    &a_op.lower[a_start..],
                    &a_op.diag[a_start..],
                    &a_op.upper[a_start..],
                    spec.window_duration,
                    m_steps,
                )?;
                for (q_j, w_j) in q_nodes {
                    let dg_full: Vec<Cplx<T>> = a_op
                        .diag
                        .iter()
                        .map(|&d| Cplx {
                            re: q_j.re - d,
                            im: q_j.im,
                        })
                        .collect();
                    let tail_res =
                        solve_complex_tridiag(&lo_full, &dg_full, &up_full, &eep_t_cplx)?;
                    let w_eep = eep_laplace_vector(&eep_slices, q_j, spec.expiry, &tail_res)?;

                    let mut rhs_u1 = vec![Cplx::zero(); n_a];
                    rhs_u1[0] = Cplx::from_real(a_op.lower[grid.idx_barrier]);
                    let u1_m = solve_complex_tridiag(
                        &lo_full[a_start..],
                        &dg_full[a_start..],
                        &up_full[a_start..],
                        &rhs_u1,
                    )?;
                    let v_u1 = v_exp.apply_complex(&u1_m);
                    let ew = q_j.neg().scale(spec.window_duration).exp();
                    let u_exit: Vec<Cplx<T>> =
                        (0..n_a).map(|i| u1_m[i].sub(ew.mul(v_u1[i]))).collect();

                    let mut rhs_up = vec![Cplx::zero(); c_len];
                    rhs_up[c_len - 1] = Cplx::from_real(a_op.upper[grid.idx_barrier]);
                    let u_entry = solve_complex_tridiag(
                        &lo_full[..c_len.saturating_sub(1)],
                        &dg_full[..c_len],
                        &up_full[..c_len.saturating_sub(1)],
                        &rhs_up,
                    )?;

                    let delta = Cplx::one().sub(u_entry[c_len - 1].mul(u_exit[0]));
                    let vw = v_exp.apply_complex(&w_eep[a_start..]);
                    let z_vec: Vec<Cplx<T>> = vw.into_iter().map(|v| ew.mul(v)).collect();
                    let h_plus = z_vec[0].div(delta)?;
                    let h_minus = u_entry[c_len - 1].mul(h_plus);

                    for i in 0..c_len {
                        eep_ki[i] += w_j * u_entry[i].mul(h_plus).re;
                    }
                    for i in 0..n_a {
                        eep_ki[a_start + i] += w_j * z_vec[i].add(u_exit[i].mul(h_minus)).re;
                    }
                }
            }
        }

        (eur_ki, eep_ki, van_am, true)
    } else {
        let g_dense =
            assemble_dense_generator(&grid.nodes, spec.rate, spec.div_yield, &spec.dynamics)?;
        let m_tot = g_dense.len();
        let a_flat =
            build_discounted_dense(&g_dense, &grid.nodes, spec.rate, spec.dynamics.is_cir());
        let regimes = m_tot / n;
        let mut f_full = Vec::with_capacity(m_tot);
        let mut in_exc = Vec::with_capacity(m_tot);
        for _ in 0..regimes {
            f_full.extend_from_slice(&f_spatial);
            for i in 0..n {
                in_exc.push(if spec.side.is_down() {
                    i < grid.idx_barrier
                } else {
                    i > grid.idx_barrier
                });
            }
        }

        let (_, eur_ki_full, _) = solve_single_dense(
            &a_flat,
            m_tot,
            &f_full,
            &in_exc,
            false,
            spec.window_duration,
            spec.expiry,
            &spec.euler,
        )?;

        let (eep_slices, van_am_full) = backward_american_eep_dense(
            &a_flat,
            m_tot,
            n,
            &f_full,
            spec.expiry,
            spec.exercise_steps,
            &call_guard,
        )?;

        let max_eep = eep_slices
            .last()
            .unwrap()
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.val().abs()));
        let has_eep_ad = eep_slices
            .last()
            .unwrap()
            .iter()
            .any(|v| v.has_nonzero_derivative_lanes());

        let mut eep_ki_full = vec![T::zero(); m_tot];
        if max_eep > 0.0 || has_eep_ad {
            let exc_idx: Vec<usize> = (0..m_tot).filter(|&i| in_exc[i]).collect();
            let cmp_idx: Vec<usize> = (0..m_tot).filter(|&i| !in_exc[i]).collect();
            let n_e = exc_idx.len();
            let n_c = cmp_idx.len();

            let mut a_ee_d = vec![T::zero(); n_e * n_e];
            for (r, &ir) in exc_idx.iter().enumerate() {
                for (c, &ic) in exc_idx.iter().enumerate() {
                    a_ee_d[r * n_e + c] = a_flat[ir * m_tot + ic] * spec.window_duration;
                }
            }
            let v_ee = expm_real_pade6(&a_ee_d, n_e)?;
            let eep_t_cplx: Vec<Cplx<T>> = eep_slices
                .last()
                .unwrap()
                .iter()
                .map(|&v| Cplx::from_real(v))
                .collect();
            let q_nodes = euler_nodes_and_weights(spec.expiry, &spec.euler);

            for (q_j, w_j) in q_nodes {
                let mut q_minus_a = vec![Cplx::zero(); m_tot * m_tot];
                for i in 0..m_tot {
                    for j in 0..m_tot {
                        let neg_a = -a_flat[i * m_tot + j];
                        q_minus_a[i * m_tot + j] = if i == j {
                            Cplx {
                                re: q_j.re + neg_a,
                                im: q_j.im,
                            }
                        } else {
                            Cplx::from_real(neg_a)
                        };
                    }
                }
                let lu_full = ComplexLu::factor(q_minus_a.clone(), m_tot)?;
                let tail_res = lu_full.solve_vec(&eep_t_cplx)?;
                let w_eep = eep_laplace_vector(&eep_slices, q_j, spec.expiry, &tail_res)?;

                let mut lhs_ee = vec![Cplx::zero(); n_e * n_e];
                for (r, &ir) in exc_idx.iter().enumerate() {
                    for (c, &ic) in exc_idx.iter().enumerate() {
                        lhs_ee[r * n_e + c] = q_minus_a[ir * m_tot + ic];
                    }
                }
                let lu_ee = ComplexLu::factor(lhs_ee, n_e)?;
                let ew = q_j.neg().scale(spec.window_duration).exp();

                let mut u_exit = vec![Cplx::zero(); n_e * n_c];
                for (c, &ic) in cmp_idx.iter().enumerate() {
                    let col_rhs: Vec<Cplx<T>> = exc_idx
                        .iter()
                        .map(|&ir| Cplx::from_real(a_flat[ir * m_tot + ic]))
                        .collect();
                    let u1_col = lu_ee.solve_vec(&col_rhs)?;
                    for r in 0..n_e {
                        let mut v_u1 = Cplx::zero();
                        for k in 0..n_e {
                            v_u1 = v_u1.add(u1_col[k].scale(v_ee[r * n_e + k]));
                        }
                        u_exit[r * n_c + c] = u1_col[r].sub(ew.mul(v_u1));
                    }
                }

                let mut lhs_cc = vec![Cplx::zero(); n_c * n_c];
                for (r, &ir) in cmp_idx.iter().enumerate() {
                    for (c, &ic) in cmp_idx.iter().enumerate() {
                        lhs_cc[r * n_c + c] = q_minus_a[ir * m_tot + ic];
                    }
                }
                let lu_cc = ComplexLu::factor(lhs_cc, n_c)?;
                let mut u_entry = vec![Cplx::zero(); n_c * n_e];
                for (c, &ie) in exc_idx.iter().enumerate() {
                    let col_rhs_c: Vec<Cplx<T>> = cmp_idx
                        .iter()
                        .map(|&ic| Cplx::from_real(a_flat[ic * m_tot + ie]))
                        .collect();
                    let ue_col = lu_cc.solve_vec(&col_rhs_c)?;
                    for r in 0..n_c {
                        u_entry[r * n_e + c] = ue_col[r];
                    }
                }

                let mut schur_ee = vec![Cplx::zero(); n_e * n_e];
                for r in 0..n_e {
                    for c in 0..n_e {
                        let mut dot = Cplx::zero();
                        for k in 0..n_c {
                            dot = dot.add(u_exit[r * n_c + k].mul(u_entry[k * n_e + c]));
                        }
                        schur_ee[r * n_e + c] = if r == c {
                            Cplx::one().sub(dot)
                        } else {
                            dot.neg()
                        };
                    }
                }
                let lu_schur = ComplexLu::factor(schur_ee, n_e)?;
                let mut z_e = vec![Cplx::zero(); n_e];
                for r in 0..n_e {
                    let mut vw = Cplx::zero();
                    for (k, &ik) in exc_idx.iter().enumerate() {
                        vw = vw.add(w_eep[ik].scale(v_ee[r * n_e + k]));
                    }
                    z_e[r] = ew.mul(vw);
                }
                let u_e = lu_schur.solve_vec(&z_e)?;
                for (r, &ir) in exc_idx.iter().enumerate() {
                    eep_ki_full[ir] += w_j * u_e[r].re;
                }
                for (r, &ic) in cmp_idx.iter().enumerate() {
                    let mut uc = Cplx::zero();
                    for k in 0..n_e {
                        uc = uc.add(u_entry[r * n_e + k].mul(u_e[k]));
                    }
                    eep_ki_full[ic] += w_j * uc.re;
                }
            }
        }

        let init_offset = match spec.dynamics {
            CtmcMarkovDynamics::RegimeSwitchingBs { initial_regime, .. } => initial_regime * n,
            _ => 0,
        };
        (
            eur_ki_full[init_offset..(init_offset + n)].to_vec(),
            eep_ki_full[init_offset..(init_offset + n)].to_vec(),
            van_am_full[init_offset..(init_offset + n)].to_vec(),
            false,
        )
    };

    let european_parisian_price = eval_with_weights(&eur_ki_spatial, w_start, &w_lag);
    let raw_eep = eval_with_weights(&eep_ki_spatial, w_start, &w_lag);
    let early_exercise_premium = if raw_eep.val() > 0.0 || raw_eep.has_nonzero_derivative_lanes() {
        raw_eep.max_val(T::zero())
    } else {
        T::zero()
    };
    let vanilla_american_price = eval_with_weights(&van_am_spatial, w_start, &w_lag);
    let price = european_parisian_price + early_exercise_premium;

    Ok(CtmcAmericanParisianReport {
        price,
        european_parisian_price,
        vanilla_american_price,
        early_exercise_premium,
        grid_states: n,
        used_schur_reduction: used_schur,
    })
}
