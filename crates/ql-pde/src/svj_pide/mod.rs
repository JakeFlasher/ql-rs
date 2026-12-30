//! Generic `<T: Real>` 2D Bates & Kou Double-Exponential Stochastic Volatility with
//! Jumps (SVJ) ADI-PIDE engine featuring:
//!
//! - Exact risk-neutral Merton Gaussian and Kou double-exponential jump operators
//!   with $O(N_x)$ Toivanen (2008) recursive piecewise-exponential sweeps and
//!   analytical wing tails ([`jump_operator`]);
//! - Salmi–Toivanen (2014) Hundsdorfer–Verwer / Modified Craig–Sneyd ADI-PIDE
//!   predictor–corrector with Rannacher startup, M-matrix-safe upwinding, reused
//!   directional Thomas LU factorizations, and pointwise Ikonen–Toivanen American
//!   LCP projection ([`american_and_barriers`]);
//! - 2D SVJ single and double barriers with exact non-local jump-overshoot
//!   `RebateAtHit` / `RebateAtExpiry` integrals and exact `KI + KO == Vanilla`
//!   parity ([`american_and_barriers`]);
//! - Coupled `(y, v; Z)` reset ADI-PIDE solver for Globally Floored/Capped Cliquets,
//!   Reverse Cliquets, and Napoleons (Windcliff–Forsyth–Vetzal 2006) plus a
//!   companion `<T: Real>` Andersen QE + Merton/Kou Jump MC oracle
//!   ([`cliquet_napoleon`]).

pub mod american_and_barriers;
pub mod cliquet_napoleon;
pub mod jump_operator;
mod rollback;

pub use american_and_barriers::*;
pub use cliquet_napoleon::*;
pub use jump_operator::*;

use crate::{AdiScheme, SinhGrid1D};
use ql_ad::Real;
use ql_math::ou_moments::{decay_moment2, decay_ratio};
use ql_math::{Interpolator1D, NaturalCubicSpline};
use ql_models::{BatesDoubleExpModel, BatesParams};
use std::fmt;

/// Typed error contract for the 2D SVJ ADI-PIDE, LCP, barrier, and cliquet solvers.
#[derive(Clone, Debug, PartialEq)]
pub enum SvjPideError {
    InvalidParameters(&'static str),
    InvalidGrid(&'static str),
    WorkCapExceeded { requested: usize, cap: usize },
    NonFiniteResult(&'static str),
    ConvergenceFailure { iterations: usize, residual: f64 },
}

impl fmt::Display for SvjPideError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameters(msg) => write!(f, "invalid SVJ PIDE parameter: {msg}"),
            Self::InvalidGrid(msg) => write!(f, "invalid SVJ PIDE grid: {msg}"),
            Self::WorkCapExceeded { requested, cap } => {
                write!(
                    f,
                    "SVJ PIDE work cap exceeded: requested {requested} > cap {cap}"
                )
            }
            Self::NonFiniteResult(msg) => write!(f, "non-finite SVJ PIDE result: {msg}"),
            Self::ConvergenceFailure {
                iterations,
                residual,
            } => write!(
                f,
                "SVJ PIDE fixed-point failed to converge after {iterations} iterations (residual={residual:.3e})"
            ),
        }
    }
}

impl std::error::Error for SvjPideError {}

/// Compound Poisson log-jump law for 2D SVJ pricing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SvjJumpLaw<T: Real = f64> {
    /// Merton Gaussian log-jumps $J \sim \mathcal{N}(\mu_J, \sigma_J^2)$.
    Merton { mu_j: T, sigma_j: T },
    /// Kou double-exponential log-jumps: upward $\text{Exp}(\eta_{\mathrm{up}})$ with
    /// probability $p_{\mathrm{up}}$ ($\eta_{\mathrm{up}} > 1$), downward
    /// $-\text{Exp}(\eta_{\mathrm{down}})$ with probability $1 - p_{\mathrm{up}}$
    /// ($\eta_{\mathrm{down}} > 0$).
    KouDoubleExp { p_up: T, eta_up: T, eta_down: T },
}

impl<T: Real> SvjJumpLaw<T> {
    pub fn validate(&self) -> Result<(), SvjPideError> {
        match *self {
            Self::Merton { mu_j, sigma_j } => {
                if !mu_j.all_lanes_finite() || !sigma_j.all_lanes_finite() {
                    return Err(SvjPideError::InvalidParameters(
                        "non-finite Merton jump parameters",
                    ));
                }
                if sigma_j.val() < 0.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "Merton sigma_j must be non-negative",
                    ));
                }
                Ok(())
            }
            Self::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            } => {
                if !p_up.all_lanes_finite()
                    || !eta_up.all_lanes_finite()
                    || !eta_down.all_lanes_finite()
                {
                    return Err(SvjPideError::InvalidParameters(
                        "non-finite Kou jump parameters",
                    ));
                }
                if !(0.0..=1.0).contains(&p_up.val()) {
                    return Err(SvjPideError::InvalidParameters(
                        "Kou p_up must lie in [0, 1]",
                    ));
                }
                if eta_up.val() <= 1.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "Kou eta_up must be strictly greater than 1",
                    ));
                }
                if eta_down.val() <= 0.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "Kou eta_down must be strictly positive",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Exact risk-neutral jump compensator $\kappa_J = \mathbb{E}[e^J - 1]$.
    #[inline]
    pub fn jump_compensator(&self) -> T {
        match *self {
            Self::Merton { mu_j, sigma_j } => {
                (mu_j + T::from_f64(0.5) * sigma_j * sigma_j).exp_m1()
            }
            Self::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            } => {
                // Cancellation-free form: p/(eta_up - 1) - (1 - p)/(eta_down + 1).
                p_up / (eta_up - T::one()) - (T::one() - p_up) / (eta_down + T::one())
            }
        }
    }

    /// Second moment $\mathbb{E}[J^2]$ per unit jump intensity (used for domain sizing).
    #[inline]
    pub fn second_moment_f64(&self) -> f64 {
        match *self {
            Self::Merton { mu_j, sigma_j } => {
                let m = mu_j.val();
                let s = sigma_j.val();
                m * m + s * s
            }
            Self::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            } => {
                let p = p_up.val();
                let eu = eta_up.val();
                let ed = eta_down.val();
                2.0 * (p / (eu * eu) + (1.0 - p) / (ed * ed))
            }
        }
    }

    /// Exact lower-tail probability $\mathbb{P}(J \le y)$.
    #[inline]
    pub fn tail_prob_below(&self, y: T) -> T {
        match *self {
            Self::Merton { mu_j, sigma_j } => {
                if sigma_j.val() == 0.0 {
                    if mu_j.val() <= y.val() {
                        T::one()
                    } else {
                        T::zero()
                    }
                } else {
                    ((y - mu_j) / sigma_j).norm_cdf()
                }
            }
            Self::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            } => {
                if y.val() < 0.0 {
                    (T::one() - p_up) * (eta_down * y).exp()
                } else {
                    T::one() - p_up * (-eta_up * y).exp()
                }
            }
        }
    }

    /// Exact upper-tail probability $\mathbb{P}(J \ge y)$.
    #[inline]
    pub fn tail_prob_above(&self, y: T) -> T {
        match *self {
            Self::Merton { mu_j, sigma_j } => {
                if sigma_j.val() == 0.0 {
                    if mu_j.val() >= y.val() {
                        T::one()
                    } else {
                        T::zero()
                    }
                } else {
                    ((mu_j - y) / sigma_j).norm_cdf()
                }
            }
            Self::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            } => {
                if y.val() > 0.0 {
                    p_up * (-eta_up * y).exp()
                } else {
                    T::one() - (T::one() - p_up) * (eta_down * y).exp()
                }
            }
        }
    }
}

/// Deterministic jump arrival intensity $\lambda(t) \ge 0$ in physical time $t \ge 0$.
#[derive(Clone, Debug, PartialEq)]
pub enum SvjJumpIntensity<T: Real = f64> {
    /// Constant intensity $\lambda(t) \equiv \lambda$.
    Constant(T),
    /// Piecewise-constant intensity on `[0, knot_times[0])`, `[knot_times[0], knot_times[1])`, ...
    /// If `intensities.len() == knot_times.len() + 1`, the final entry holds for `t >= knot_times.last()`.
    PiecewiseConstant {
        knot_times: Vec<f64>,
        intensities: Vec<T>,
    },
    /// Exponentially mean-reverting intensity $\lambda(t) = \theta_\lambda + (\lambda_0 - \theta_\lambda) e^{-\kappa_\lambda t}$.
    MeanReverting {
        lambda0: T,
        kappa_lambda: T,
        theta_lambda: T,
    },
}

impl<T: Real> SvjJumpIntensity<T> {
    pub fn validate(&self) -> Result<(), SvjPideError> {
        match self {
            Self::Constant(lam) => {
                if !lam.all_lanes_finite() || lam.val() < 0.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "constant jump intensity must be finite and >= 0",
                    ));
                }
                Ok(())
            }
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => {
                if intensities.is_empty()
                    || !(intensities.len() == knot_times.len()
                        || intensities.len() == knot_times.len() + 1)
                {
                    return Err(SvjPideError::InvalidParameters(
                        "PiecewiseConstant intensity length mismatch with knot_times",
                    ));
                }
                if knot_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                    || knot_times.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(SvjPideError::InvalidParameters(
                        "PiecewiseConstant knot_times must be finite, positive, and strictly increasing",
                    ));
                }
                if intensities
                    .iter()
                    .any(|l| !l.all_lanes_finite() || l.val() < 0.0)
                {
                    return Err(SvjPideError::InvalidParameters(
                        "PiecewiseConstant intensities must be finite and >= 0",
                    ));
                }
                Ok(())
            }
            Self::MeanReverting {
                lambda0,
                kappa_lambda,
                theta_lambda,
            } => {
                if !lambda0.all_lanes_finite()
                    || !kappa_lambda.all_lanes_finite()
                    || !theta_lambda.all_lanes_finite()
                    || lambda0.val() < 0.0
                    || kappa_lambda.val() < 0.0
                    || theta_lambda.val() < 0.0
                {
                    return Err(SvjPideError::InvalidParameters(
                        "MeanReverting intensity requires finite lambda0, kappa_lambda, theta_lambda >= 0",
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub fn is_time_dependent(&self) -> bool {
        !matches!(self, Self::Constant(_))
    }

    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        match self {
            Self::PiecewiseConstant { knot_times, .. } => knot_times,
            Self::Constant(_) | Self::MeanReverting { .. } => &[],
        }
    }

    /// Instantaneous intensity $\lambda(t)$ at physical time $t \ge 0$.
    pub fn at(&self, t: T) -> T {
        let tv = t.val().max(0.0);
        match self {
            Self::Constant(lam) => *lam,
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => {
                let idx = knot_times.partition_point(|&kt| kt <= tv);
                intensities[idx.min(intensities.len() - 1)]
            }
            Self::MeanReverting {
                lambda0,
                kappa_lambda,
                theta_lambda,
            } => {
                if t.val() <= 0.0 {
                    return *lambda0;
                }
                let x = *kappa_lambda * t;
                if x.val() <= 0.5 {
                    *lambda0 + (*lambda0 - *theta_lambda) * (-x).exp_m1()
                } else {
                    *theta_lambda + (*lambda0 - *theta_lambda) * (-x).exp()
                }
            }
        }
    }

    /// Integrated intensity $\int_0^t \lambda(s)\,ds$.
    pub fn integrated_from_zero(&self, t: T) -> T {
        if t.val() <= 0.0 {
            return T::zero();
        }
        match self {
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => piecewise_integral(knot_times, intensities, T::zero(), t, None),
            _ => self.step_average(T::zero(), t) * t,
        }
    }

    /// Exact step-averaged intensity for physical times `0 <= t0 < t1`.
    pub fn step_average(&self, t0: T, t1: T) -> T {
        let dt = t1 - t0;
        if dt.val() <= 0. {
            return self.at(t0);
        }
        match self {
            Self::Constant(l) => *l,
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => piecewise_integral(knot_times, intensities, t0, t1, Some(dt)),
            Self::MeanReverting {
                kappa_lambda,
                theta_lambda,
                ..
            } => {
                let x = *kappa_lambda * dt;
                let start = self.at(t0);
                if x.val() <= 0.5 {
                    start + (*theta_lambda - start) * x * decay_moment2(x)
                } else {
                    *theta_lambda + (start - *theta_lambda) * decay_ratio(x)
                }
            }
        }
    }

    /// Largest intensity encountered before expiry, used for grid sizing.
    pub fn max_primal(&self, expiry: f64) -> f64 {
        match self {
            Self::Constant(l) => l.val(),
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => {
                let active = 1 + knot_times.partition_point(|&t| t < expiry);
                intensities
                    .iter()
                    .take(active)
                    .map(|l| l.val())
                    .fold(0., f64::max)
            }
            Self::MeanReverting {
                lambda0,
                theta_lambda,
                kappa_lambda,
            } => {
                let start = lambda0.val();
                let rise = (theta_lambda.val() - start).max(0.);
                start - rise * (-kappa_lambda.val() * expiry.max(0.)).exp_m1()
            }
        }
    }
}

// Integrate only the requested cells. Differencing two cumulative values
// can erase a low-intensity interval after a much larger earlier jump rate.
fn piecewise_integral<T: Real>(knots: &[f64], rates: &[T], t0: T, t1: T, span: Option<T>) -> T {
    let mut i = knots.partition_point(|&t| t < t0.val());
    let mut start = t0;
    let mut total = T::zero();
    loop {
        let end = knots
            .get(i)
            .copied()
            .filter(|&t| t < t1.val())
            .map(T::from_f64);
        let width = end.unwrap_or(t1) - start;
        let weight = span.map_or(width, |dt| width / dt);
        total += rates[i.min(rates.len() - 1)] * weight;
        let Some(next) = end else { return total };
        i += 1;
        start = next;
    }
}

/// Complete 2D SVJ (Heston stochastic variance + compound Poisson log-spot jumps)
/// model parameters generic over `<T: Real>`.
#[derive(Clone, Debug, PartialEq)]
pub struct SvjPideParams<T: Real = f64> {
    pub spot: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma_v: T,
    pub rho: T,
    pub r: T,
    pub q: T,
    pub intensity: SvjJumpIntensity<T>,
    pub jump_law: SvjJumpLaw<T>,
}

impl<T: Real> SvjPideParams<T> {
    // At a passive point mass J = 0 the jump integral and its reaction
    // cancel exactly. Remove both before scheduling and operator splitting.
    fn for_rollback(&self) -> Result<std::borrow::Cow<'_, Self>, SvjPideError> {
        self.validate()?;
        if let SvjJumpLaw::Merton { mu_j, sigma_j } = self.jump_law
            && [mu_j, sigma_j]
                .iter()
                .all(|x| x.val() == 0. && !x.has_nonzero_derivative_lanes())
        {
            return Ok(std::borrow::Cow::Owned(Self {
                intensity: SvjJumpIntensity::Constant(T::zero()),
                ..*self
            }));
        }
        Ok(std::borrow::Cow::Borrowed(self))
    }

    // Preserve the subnormal mesh guard without treating a positive
    // horizon with finite integrated carry as immediate exercise.
    fn at_expiry(&self, expiry: T) -> bool {
        expiry.val() == 0. || (expiry.val().is_subnormal() && !self.deterministic())
    }

    // An active zero needs the regular solver for its one-sided sensitivities.
    fn deterministic(&self) -> bool {
        let zero = |x: T| x.val() == 0. && !x.has_nonzero_derivative_lanes();
        zero(self.v0)
            && (zero(self.kappa) || zero(self.theta))
            && match &self.intensity {
                SvjJumpIntensity::Constant(l) => zero(*l),
                SvjJumpIntensity::PiecewiseConstant { intensities, .. } => {
                    intensities.iter().copied().all(zero)
                }
                SvjJumpIntensity::MeanReverting {
                    lambda0,
                    kappa_lambda,
                    theta_lambda,
                } => zero(*lambda0) && (zero(*kappa_lambda) || zero(*theta_lambda)),
            }
    }

    /// Construct a Bates (Heston + Merton Gaussian jump) SVJ specification with constant intensity.
    #[allow(clippy::too_many_arguments)]
    pub fn bates(
        spot: T,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
        rho: T,
        r: T,
        q: T,
        lambda: T,
        mu_j: T,
        sigma_j: T,
    ) -> Self {
        Self {
            spot,
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
            r,
            q,
            intensity: SvjJumpIntensity::Constant(lambda),
            jump_law: SvjJumpLaw::Merton { mu_j, sigma_j },
        }
    }

    /// Construct a Kou double-exponential SVJ specification with constant intensity.
    #[allow(clippy::too_many_arguments)]
    pub fn kou_double_exp(
        spot: T,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
        rho: T,
        r: T,
        q: T,
        lambda: T,
        p_up: T,
        eta_up: T,
        eta_down: T,
    ) -> Self {
        Self {
            spot,
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
            r,
            q,
            intensity: SvjJumpIntensity::Constant(lambda),
            jump_law: SvjJumpLaw::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            },
        }
    }

    /// Construct from [`ql_models::BatesParams`].
    pub fn from_bates_params(bates: &BatesParams<T>, spot: T, r: T, q: T) -> Self {
        Self::bates(
            spot,
            bates.heston.v0,
            bates.heston.kappa,
            bates.heston.theta,
            bates.heston.sigma_v,
            bates.heston.rho,
            r,
            q,
            bates.lambda,
            bates.mu_j,
            bates.sigma_j,
        )
    }

    /// Construct from [`ql_models::BatesDoubleExpModel`].
    pub fn from_bates_double_exp_model(
        model: &BatesDoubleExpModel<T>,
        spot: T,
        r: T,
        q: T,
    ) -> Self {
        Self::kou_double_exp(
            spot,
            model.heston.v0,
            model.heston.kappa,
            model.heston.theta,
            model.heston.sigma_v,
            model.heston.rho,
            r,
            q,
            model.lambda,
            model.p_up,
            model.eta_up,
            model.eta_down,
        )
    }

    pub fn validate(&self) -> Result<(), SvjPideError> {
        let scalars = [
            self.spot,
            self.v0,
            self.kappa,
            self.theta,
            self.sigma_v,
            self.rho,
            self.r,
            self.q,
        ];
        if scalars.iter().any(|x| !x.all_lanes_finite()) {
            return Err(SvjPideError::InvalidParameters(
                "non-finite SVJ Heston/market parameter",
            ));
        }
        if self.spot.val() <= 0.0 {
            return Err(SvjPideError::InvalidParameters("spot must be positive"));
        }
        if self.v0.val() < 0.0
            || self.kappa.val() < 0.0
            || self.theta.val() < 0.0
            || self.sigma_v.val() < 0.0
        {
            return Err(SvjPideError::InvalidParameters(
                "v0, kappa, theta, sigma_v must be non-negative",
            ));
        }
        if self.rho.val().abs() > 1.0 {
            return Err(SvjPideError::InvalidParameters(
                "correlation rho must lie in [-1, 1]",
            ));
        }
        self.intensity.validate()?;
        self.jump_law.validate()?;
        Ok(())
    }
}

/// Discrete proportional dividend: at physical ex-dividend time `time` in `(0, T)`,
/// spot drops via $S(t_d^+) = S(t_d^-)(1 - \text{ratio})$, with $0 \le \text{ratio} < 1$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProportionalDividend<T: Real = f64> {
    pub time: f64,
    pub ratio: T,
}

/// Quadrature strategy for the Merton Gaussian jump integral on non-uniform `SinhGrid1D`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MertonQuadratureMode {
    /// Exact piecewise-linear Gaussian cell integration (6-pt Gauss–Legendre on
    /// narrow cells + cancellation-free analytical normal CDF/PDF moments on wider
    /// cells) paired with exact analytical wing tails. Smooth in AD and exact
    /// even on tight barrier corridors.
    #[default]
    AdaptiveCell,
    /// Compatibility name for Gaussian-weighted quadrature on the interior
    /// using mapped Gauss–Legendre nodes and analytical wing tails.
    GaussHermite(usize),
}

/// Configuration for the 2D SVJ ADI-PIDE solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjAdiConfig {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub scheme: AdiScheme,
    /// Implicitness weight $\theta \in [0.5, 1.0]$.
    pub theta: f64,
    /// Number of initial Rannacher implicit Euler half-steps after $\tau = 0$ and discontinuities.
    pub rannacher_steps: usize,
    /// Maximum fixed-point jump / LCP iterations per time step.
    pub max_fixed_point_iters: usize,
    /// Relative fixed-point tolerance for jump & LCP operator-splitting iterations.
    pub fixed_point_tol: f64,
    /// Merton Gaussian quadrature strategy.
    pub merton_quad: MertonQuadratureMode,
    /// Optional explicit log-spot half-width around center (auto-sized from total variance when `None`).
    pub x_half_width: Option<f64>,
    /// `SinhGrid1D` concentration parameter in log-spot.
    pub x_concentration: f64,
    /// `SinhGrid1D` concentration parameter in variance.
    pub v_concentration: f64,
    /// Enable M-matrix-safe first-order upwinding fallback when central stencil violates positivity.
    pub use_upwinding: bool,
}

impl Default for SvjAdiConfig {
    fn default() -> Self {
        Self {
            nx: 81,
            nv: 31,
            nt: 60,
            scheme: AdiScheme::HundsdorferVerwer,
            theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            rannacher_steps: 2,
            max_fixed_point_iters: 16,
            fixed_point_tol: 1e-10,
            merton_quad: MertonQuadratureMode::AdaptiveCell,
            x_half_width: None,
            x_concentration: 0.4,
            v_concentration: 0.05,
            use_upwinding: true,
        }
    }
}

pub(crate) const MAX_SVJ_GRID_NODES: usize = 500_000;
pub(crate) const MAX_SVJ_WORK_UNITS: usize = 250_000_000;

impl SvjAdiConfig {
    pub fn validate(&self) -> Result<(), SvjPideError> {
        self.validate_with_slices(1, 1)
    }

    pub fn validate_with_slices(
        &self,
        n_slices: usize,
        n_periods: usize,
    ) -> Result<(), SvjPideError> {
        if self.nx < 5 || self.nv < 3 || self.nt < 2 {
            return Err(SvjPideError::InvalidGrid(
                "SVJ ADI requires nx >= 5, nv >= 3, nt >= 2",
            ));
        }
        if !self.theta.is_finite() || !(0.5..=1.0).contains(&self.theta) {
            return Err(SvjPideError::InvalidParameters(
                "ADI theta must lie in [0.5, 1.0]",
            ));
        }
        if self.rannacher_steps > 16 {
            return Err(SvjPideError::InvalidParameters(
                "rannacher_steps must be <= 16",
            ));
        }
        if !(1..=200).contains(&self.max_fixed_point_iters) {
            return Err(SvjPideError::InvalidParameters(
                "max_fixed_point_iters must lie in 1..=200",
            ));
        }
        if !self.fixed_point_tol.is_finite() || self.fixed_point_tol <= 0.0 {
            return Err(SvjPideError::InvalidParameters(
                "fixed_point_tol must be positive and finite",
            ));
        }
        if let MertonQuadratureMode::GaussHermite(order) = self.merton_quad
            && !(4..=128).contains(&order)
        {
            return Err(SvjPideError::InvalidParameters(
                "Merton Gauss-Hermite order must lie in 4..=128",
            ));
        }
        if let Some(hw) = self.x_half_width
            && (!hw.is_finite() || hw <= 0.25 || hw > 20.0)
        {
            return Err(SvjPideError::InvalidParameters(
                "x_half_width must lie in (0.25, 20.0]",
            ));
        }
        if !self.x_concentration.is_finite()
            || !(1e-4..=1e4).contains(&self.x_concentration)
            || !self.v_concentration.is_finite()
            || !(1e-4..=1e4).contains(&self.v_concentration)
        {
            return Err(SvjPideError::InvalidParameters(
                "grid concentrations must lie in [1e-4, 1e4]",
            ));
        }
        let nodes = self
            .nx
            .checked_mul(self.nv)
            .ok_or(SvjPideError::WorkCapExceeded {
                requested: usize::MAX,
                cap: MAX_SVJ_GRID_NODES,
            })?;
        if nodes > MAX_SVJ_GRID_NODES {
            return Err(SvjPideError::WorkCapExceeded {
                requested: nodes,
                cap: MAX_SVJ_GRID_NODES,
            });
        }
        let work = nodes
            .checked_mul(self.nt)
            .and_then(|w| w.checked_mul(n_slices.max(1)))
            .and_then(|w| w.checked_mul(n_periods.max(1)))
            .ok_or(SvjPideError::WorkCapExceeded {
                requested: usize::MAX,
                cap: MAX_SVJ_WORK_UNITS,
            })?;
        if work > MAX_SVJ_WORK_UNITS {
            return Err(SvjPideError::WorkCapExceeded {
                requested: work,
                cap: MAX_SVJ_WORK_UNITS,
            });
        }
        Ok(())
    }
}

/// Auto-size log-spot half-width from Heston variance + compound Poisson jump variance,
/// quantized to `0.5` increments so small parameter perturbations for FD checks keep the
/// finite-difference mesh fixed and identical to AD.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_svj_half_width<T: Real>(
    params: &SvjPideParams<T>,
    horizon: f64,
    explicit: Option<f64>,
    min_t: f64,
    min_std: f64,
    kou_num: f64,
    tail_cap: f64,
    min_hw: f64,
    max_hw: f64,
    quant_step: f64,
) -> f64 {
    if let Some(hw) = explicit {
        return hw;
    }
    let t = horizon.max(min_t);
    let mean_v = params.v0.val().max(params.theta.val()).max(0.04);
    let diff_var = mean_v * t * (1.0 + params.sigma_v.val() * t.sqrt());
    let max_lam = params.intensity.max_primal(t);
    let jump_var = max_lam * t * params.jump_law.second_moment_f64();
    let total_std = (diff_var + jump_var).sqrt().max(min_std);
    let tail_extra = if max_lam > 0.0 {
        match params.jump_law {
            SvjJumpLaw::KouDoubleExp {
                eta_up, eta_down, ..
            } => (kou_num / eta_up.val().min(eta_down.val())).min(tail_cap),
            SvjJumpLaw::Merton { mu_j, sigma_j } => {
                (mu_j.val().abs() + 3.0 * sigma_j.val()).min(tail_cap)
            }
        }
    } else {
        0.0
    };
    let raw = (6.0 * total_std + tail_extra).clamp(min_hw, max_hw);
    // Quantize so small FD perturbations stay on the identical spatial mesh.
    ((raw / quant_step).ceil() * quant_step).clamp(min_hw, max_hw)
}

pub(crate) fn compute_log_spot_half_width<T: Real>(
    params: &SvjPideParams<T>,
    horizon: f64,
    explicit: Option<f64>,
) -> f64 {
    compute_svj_half_width(
        params, horizon, explicit, 0.05, 0.15, 5.0, 2.0, 2.5, 6.5, 0.5,
    )
}

/// Verify that a constructed `SinhGrid1D` has finite, strictly increasing nodes.
pub(crate) fn validate_strictly_increasing_grid(
    g: &SinhGrid1D,
    label: &'static str,
) -> Result<(), SvjPideError> {
    if g.nodes.len() < 3 || g.nodes.iter().any(|x| !x.is_finite()) {
        return Err(SvjPideError::InvalidGrid(label));
    }
    if g.nodes.windows(2).any(|w| w[1] <= w[0]) {
        return Err(SvjPideError::InvalidGrid(label));
    }
    Ok(())
}

/// Construct a `SinhGrid1D` variance mesh starting at $v = 0$, quantized so small
/// perturbations in `v0`, `sigma_v`, or `theta` keep the variance mesh fixed.
pub(crate) fn build_variance_grid<T: Real>(
    nv: usize,
    params: &SvjPideParams<T>,
    horizon: f64,
    v_concentration: f64,
) -> Result<SinhGrid1D, SvjPideError> {
    let v_ref = params.v0.val().max(params.theta.val()).max(0.04);
    let raw_focus = if params.v0.val() > 0.1 {
        params.v0.val()
    } else {
        0.04
    };
    let v_focus = if raw_focus <= 0.1 {
        0.04
    } else {
        ((raw_focus * 10.0).round() * 0.1).max(0.1)
    };
    let raw_max = (v_ref * 8.0 + 4.0 * params.sigma_v.val() * (v_ref * horizon.max(0.25)).sqrt())
        .clamp(0.6, 5.0);
    // Quantize v_max to 0.5 steps so FD perturbations stay on the identical v-grid,
    // clamping `raw_max` BEFORE enforcing `v_max >= 4 * v_focus` so large `v0 > 5` stays interior.
    let v_max = ((raw_max * 2.0).ceil() * 0.5).max(v_focus * 4.0).max(1.0);
    let mut grid = SinhGrid1D::new(nv, 0.0, v_max, v_focus, v_concentration);
    grid.nodes[0] = 0.0;
    grid.nodes[nv - 1] = v_max;
    let out = SinhGrid1D::from_nodes(grid.nodes);
    validate_strictly_increasing_grid(&out, "degenerate variance SinhGrid1D")?;
    Ok(out)
}

/// Construct a `SinhGrid1D` on `[x_min, x_max]` guaranteed to hit exact endpoints
/// and optionally exact interior `anchor` (e.g. `y = 0` for Cliquets or `ln(K)`).
pub(crate) fn build_anchored_sinh_grid(
    n: usize,
    x_min: f64,
    x_max: f64,
    focus: f64,
    c: f64,
    exact_anchor: Option<f64>,
) -> Result<SinhGrid1D, SvjPideError> {
    if !x_min.is_finite() || !x_max.is_finite() || x_max <= x_min || n < 3 {
        return Err(SvjPideError::InvalidGrid("invalid log-spot grid bounds"));
    }
    let out = if let Some(anchor) = exact_anchor
        && anchor > x_min
        && anchor < x_max
        && n >= 5
    {
        // Split nodes proportionally across [x_min, anchor] and [anchor, x_max]
        // using identical sinh parameter so smoothness across `anchor` is exact.
        let lo = ((x_min - anchor) / c).asinh();
        let hi = ((x_max - anchor) / c).asinh();
        let frac = (-lo / (hi - lo)).clamp(0.15, 0.85);
        let idx_anchor = ((frac * (n - 1) as f64).round() as usize).clamp(2, n - 3);
        let mut nodes = Vec::with_capacity(n);
        for i in 0..=idx_anchor {
            let s = i as f64 / idx_anchor as f64;
            nodes.push(anchor + c * (lo * (1.0 - s)).sinh());
        }
        nodes[0] = x_min;
        nodes[idx_anchor] = anchor;
        for i in 1..(n - idx_anchor) {
            let s = i as f64 / (n - 1 - idx_anchor) as f64;
            nodes.push(anchor + c * (hi * s).sinh());
        }
        nodes[n - 1] = x_max;
        SinhGrid1D::from_nodes(nodes)
    } else {
        let mut g = SinhGrid1D::new(n, x_min, x_max, focus.clamp(x_min, x_max), c);
        g.nodes[0] = x_min;
        g.nodes[n - 1] = x_max;
        SinhGrid1D::from_nodes(g.nodes)
    };
    validate_strictly_increasing_grid(&out, "degenerate log-spot SinhGrid1D")?;
    Ok(out)
}

/// Boundary-refined grid on a finite double-barrier corridor `[x_min, x_max]`,
/// anchoring `strike_ln` as an exact interior node when strictly inside the corridor.
pub(crate) fn build_double_barrier_grid(
    n: usize,
    x_min: f64,
    x_max: f64,
    strike_ln: Option<f64>,
    x_concentration: f64,
) -> Result<SinhGrid1D, SvjPideError> {
    if !x_min.is_finite() || !x_max.is_finite() || x_max <= x_min || n < 5 {
        return Err(SvjPideError::InvalidGrid("invalid double-barrier corridor"));
    }
    let span = x_max - x_min;
    if let Some(s_ln) = strike_ln
        && s_ln > x_min + 1e-6 * span
        && s_ln < x_max - 1e-6 * span
    {
        // Anchor exact strike node with smooth sinh concentration; keeps both the strike
        // kink exact and barrier boundary cells well resolved across narrow or wide corridors.
        let c_eff = x_concentration.clamp(0.08 * span, 0.65 * span);
        return build_anchored_sinh_grid(n, x_min, x_max, s_ln, c_eff, Some(s_ln));
    }
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let s = i as f64 / (n - 1) as f64;
        // Smooth blend of uniform and Chebyshev cosine clustering near both barriers.
        let mapped = 0.72 * s + 0.28 * 0.5 * (1.0 - (std::f64::consts::PI * s).cos());
        nodes.push(x_min + span * mapped);
    }
    nodes[0] = x_min;
    nodes[n - 1] = x_max;
    let out = SinhGrid1D::from_nodes(nodes);
    validate_strictly_increasing_grid(&out, "degenerate double-barrier grid")?;
    Ok(out)
}

/// Build backward-time step schedule over `[0, expiry]` aligned to mandatory physical
/// calendar event times (dividend dates, piecewise-constant intensity knots), inserting
/// Rannacher implicit half-steps right after $\tau = 0$ and any discontinuity event.
///
/// Backward event anchors are formed as live `<T: Real>` expressions
/// $\tau_{\mathrm{ev}} = T - t_{\mathrm{ev}}$, so perturbing `expiry` stretches ONLY
/// the post-last-event segment $[0, T - t_{\mathrm{last}}]$ ($\partial/\partial T = 1$)
/// while holding fixed calendar pre-event intervals $[0, t_1], \dots, [t_{k-1}, t_k]$
/// invariant ($\partial/\partial T = 0$).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BackwardStep<T: Real> {
    pub tau_start: T,
    pub tau_end: T,
    pub h: T,
    pub is_rannacher: bool,
    /// Index of dividend triggered immediately upon reaching `tau_end` (if any).
    pub post_dividend_idx: Option<usize>,
}

pub(crate) fn build_backward_schedule<T: Real>(
    expiry: T,
    nt: usize,
    rannacher_steps: usize,
    knot_phys_times: &[f64],
    dividend_phys_times: &[(f64, usize)],
    work_per_step: usize,
) -> Result<Vec<BackwardStep<T>>, SvjPideError> {
    let exp_v = expiry.val();
    let mut events: Vec<(f64, Option<usize>)> = Vec::new();
    for &t_ev in knot_phys_times {
        if t_ev > 1e-12 * exp_v && t_ev < exp_v * (1.0 - 1e-12) {
            events.push((t_ev, None));
        }
    }
    for &(t_div, div_idx) in dividend_phys_times {
        if t_div > 1e-12 * exp_v && t_div < exp_v * (1.0 - 1e-12) {
            events.push((t_div, Some(div_idx)));
        }
    }
    // Sort descending by physical calendar time = ascending by backward time tau = T - t_ev.
    events.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Merge coincident calendar events (keeping dividend marker if present).
    let mut merged: Vec<(T, Option<usize>)> = Vec::with_capacity(events.len() + 1);
    for (t_ev, div_opt) in events {
        let tau_ev = expiry - T::from_f64(t_ev);
        if let Some(last) = merged.last_mut()
            && (tau_ev.val() - last.0.val()).abs() <= 1e-11 * exp_v.max(1.0)
        {
            if last.1.is_none() {
                last.1 = div_opt;
            }
            continue;
        }
        merged.push((tau_ev, div_opt));
    }
    merged.push((expiry, None));

    let mut out = Vec::with_capacity(nt + rannacher_steps * (merged.len() + 1));
    let mut prev_tau = T::zero();
    let mut after_discontinuity = true;
    for &(end_tau, div_opt) in &merged {
        let seg_span = end_tau - prev_tau;
        let seg_v = seg_span.val();
        if seg_v <= 0.0 {
            continue;
        }
        let seg_steps = ((seg_v / exp_v * nt as f64).round() as usize).max(1);
        let inv_n = 1.0 / seg_steps as f64;

        let n_ran = if after_discontinuity && rannacher_steps > 0 {
            rannacher_steps.min(2 * seg_steps)
        } else {
            0
        };
        let consumed_full = n_ran.div_ceil(2).min(seg_steps);
        let ran_sub = if consumed_full > 0 && n_ran > 0 {
            consumed_full * 2
        } else {
            0
        };

        let mut cur_s = 0.0_f64;
        let mut cur_tau = prev_tau;
        let half_ds = 0.5 * inv_n;
        for r_idx in 0..ran_sub {
            let is_last = r_idx + 1 == ran_sub && consumed_full == seg_steps;
            let next_s = if is_last { 1.0 } else { cur_s + half_ds };
            let next_tau = if is_last {
                end_tau
            } else {
                prev_tau + seg_span * next_s
            };
            out.push(BackwardStep {
                tau_start: cur_tau,
                tau_end: next_tau,
                h: next_tau - cur_tau,
                is_rannacher: true,
                post_dividend_idx: if is_last { div_opt } else { None },
            });
            cur_s = next_s;
            cur_tau = next_tau;
        }
        for s_idx in consumed_full..seg_steps {
            let is_last = s_idx + 1 == seg_steps;
            let next_s = if is_last { 1.0 } else { cur_s + inv_n };
            let next_tau = if is_last {
                end_tau
            } else {
                prev_tau + seg_span * next_s
            };
            out.push(BackwardStep {
                tau_start: cur_tau,
                tau_end: next_tau,
                h: next_tau - cur_tau,
                is_rannacher: false,
                post_dividend_idx: if is_last { div_opt } else { None },
            });
            cur_s = next_s;
            cur_tau = next_tau;
        }
        prev_tau = end_tau;
        after_discontinuity = div_opt.is_some();
    }

    let realized_work =
        out.len()
            .checked_mul(work_per_step)
            .ok_or(SvjPideError::WorkCapExceeded {
                requested: usize::MAX,
                cap: MAX_SVJ_WORK_UNITS,
            })?;
    if realized_work > MAX_SVJ_WORK_UNITS {
        return Err(SvjPideError::WorkCapExceeded {
            requested: realized_work,
            cap: MAX_SVJ_WORK_UNITS,
        });
    }
    Ok(out)
}

/// 1D M-matrix-safe finite-difference stencil for $\mu u_s + D u_{ss} - c u$ on a
/// non-uniform node with left spacing $h_-$, right spacing $h_+$, and precomputed
/// central weights $(f_-, f_0, f_+; s_-, s_0, s_+)$.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn stencil_1d<T: Real>(
    mu: T,
    diff: T,
    reaction: T,
    hm: f64,
    hp: f64,
    fm: f64,
    fz: f64,
    fp: f64,
    sm: f64,
    sz: f64,
    sp: f64,
    use_upwinding: bool,
) -> (T, T, T) {
    let l_cen = mu * fm + diff * sm;
    let u_cen = mu * fp + diff * sp;
    if use_upwinding && (l_cen.val() < 0.0 || u_cen.val() < 0.0) {
        if mu.val() >= 0.0 {
            let l = diff * sm;
            let u = mu / hp + diff * sp;
            let d = -(l + u) - reaction;
            (l, d, u)
        } else {
            let l = -mu / hm + diff * sm;
            let u = diff * sp;
            let d = -(l + u) - reaction;
            (l, d, u)
        }
    } else {
        let d_cen = mu * fz + diff * sz - reaction;
        (l_cen, d_cen, u_cen)
    }
}

/// Boundary condition mode at the outer $x$-edges ($i = 0$ and $i = N_x - 1$) of a 2D ADI slice.
#[derive(Clone, Copy, Debug)]
pub(crate) enum XBoundaryMode<T: Real> {
    /// Fixed Dirichlet value at $x_0$ and $x_{N_x - 1}$ (vanilla European/American and barriers).
    Dirichlet { low: T, high: T },
    /// Asymptotic zero-Neumann / linear-in-$e^y$ boundary condition for reset Cliquets/Napoleons,
    /// evolving $v$ along the $y$-boundaries (any affine right-wing drift enters `source`).
    AsymptoticReset,
}

/// In-place Thomas LU factorization of a tridiagonal system `(lo, di, tri)`.
fn factor_tridiag_in_place<T: Real>(
    lo: &[T],
    di: &mut [T],
    tri: &mut [T],
    err_msg: &'static str,
) -> Result<(), SvjPideError> {
    let n = di.len();
    let piv0 = di[0];
    if !piv0.all_lanes_finite() || piv0.val().abs() < 1e-15 {
        return Err(SvjPideError::NonFiniteResult(err_msg));
    }
    tri[0] = if n > 1 { tri[0] / piv0 } else { T::zero() };
    for i in 1..n {
        let piv = di[i] - lo[i] * tri[i - 1];
        if !piv.all_lanes_finite() || piv.val().abs() < 1e-15 {
            return Err(SvjPideError::NonFiniteResult(err_msg));
        }
        di[i] = piv;
        tri[i] = if i + 1 < n { tri[i] / piv } else { T::zero() };
    }
    Ok(())
}

struct SvjAdiOps2D<T: Real> {
    nx: usize,
    nv: usize,
    use_upwinding: bool,
    // Precomputed explicit operators (A1 per (i,j), A2 per j).
    a1_lo: Vec<T>,
    a1_di: Vec<T>,
    a1_up: Vec<T>,
    a2_lo: Vec<T>,
    a2_di: Vec<T>,
    a2_up: Vec<T>,
    // Cached Thomas LU factors for (I - z * A1) and (I - z * A2).
    x_lo: Vec<T>,
    x_di: Vec<T>,
    x_tri: Vec<T>,
    v_lo: Vec<T>,
    v_di: Vec<T>,
    v_tri: Vec<T>,
    cached_key: Option<(u64, u64, u64, bool)>,
}

struct SvjAdiScratch2D<T: Real> {
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    y0: Vec<T>,
    rhs1: Vec<T>,
    y1: Vec<T>,
    rhs2: Vec<T>,
    y2: Vec<T>,
    a0_y2: Vec<T>,
    a1_y2: Vec<T>,
    a2_y2: Vec<T>,
    r1: Vec<T>,
    r2: Vec<T>,
    x_b: Vec<T>,
    x_sol: Vec<T>,
}

impl<T: Real> SvjAdiOps2D<T> {
    fn new(nx: usize, nv: usize, use_upwinding: bool) -> Self {
        let n = nx * nv;
        Self {
            nx,
            nv,
            use_upwinding,
            a1_lo: vec![T::zero(); n],
            a1_di: vec![T::zero(); n],
            a1_up: vec![T::zero(); n],
            a2_lo: vec![T::zero(); nv],
            a2_di: vec![T::zero(); nv],
            a2_up: vec![T::zero(); nv],
            x_lo: vec![T::zero(); n],
            x_di: vec![T::one(); n],
            x_tri: vec![T::zero(); n],
            v_lo: vec![T::zero(); nv],
            v_di: vec![T::one(); nv],
            v_tri: vec![T::zero(); nv],
            cached_key: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_step(
        &mut self,
        gx: &SinhGrid1D,
        gv: &SinhGrid1D,
        params: &SvjPideParams<T>,
        kappa_j: T,
        bar_lambda: T,
        h: T,
        th: T,
        is_asymptotic_bc: bool,
        always_rebuild: bool,
    ) -> Result<(), SvjPideError> {
        let key = (
            h.val().to_bits(),
            th.val().to_bits(),
            bar_lambda.val().to_bits(),
            is_asymptotic_bc,
        );
        if !always_rebuild && self.cached_key == Some(key) {
            return Ok(());
        }

        let nx = self.nx;
        let nv = self.nv;
        let half_r = T::from_f64(0.5) * params.r;
        let reaction_x = half_r + bar_lambda;
        let drift_base = params.r - params.q - bar_lambda * kappa_j;
        let half_sv2 = T::from_f64(0.5) * params.sigma_v * params.sigma_v;
        let z = th * h;

        // 1. Build A1 (x-direction) and factor (I - z * A1) for each variance row j.
        for (j, &v_node) in gv.nodes.iter().enumerate().take(nv) {
            let v = T::from_f64(v_node);
            let mu_x = drift_base - T::from_f64(0.5) * v;
            let diff_x = T::from_f64(0.5) * v;

            let row_off = j * nx;
            let edge_a1 = if is_asymptotic_bc { -half_r } else { T::zero() };
            let edge_x_di = if is_asymptotic_bc {
                T::one() + z * half_r
            } else {
                T::one()
            };
            for &edge_i in &[0, nx - 1] {
                let id = edge_i * nv + j;
                self.a1_lo[id] = T::zero();
                self.a1_di[id] = edge_a1;
                self.a1_up[id] = T::zero();
                self.x_lo[row_off + edge_i] = T::zero();
                self.x_di[row_off + edge_i] = edge_x_di;
                self.x_tri[row_off + edge_i] = T::zero();
            }

            for i in 1..nx - 1 {
                let hm = gx.nodes[i] - gx.nodes[i - 1];
                let hp = gx.nodes[i + 1] - gx.nodes[i];
                let (l, d, u) = stencil_1d(
                    mu_x,
                    diff_x,
                    reaction_x,
                    hm,
                    hp,
                    gx.first_minus[i],
                    gx.first_zero[i],
                    gx.first_plus[i],
                    gx.second_minus[i],
                    gx.second_zero[i],
                    gx.second_plus[i],
                    self.use_upwinding,
                );
                let id = i * nv + j;
                self.a1_lo[id] = l;
                self.a1_di[id] = d;
                self.a1_up[id] = u;
                self.x_lo[row_off + i] = -z * l;
                self.x_di[row_off + i] = T::one() - z * d;
                self.x_tri[row_off + i] = -z * u;
            }

            factor_tridiag_in_place(
                &self.x_lo[row_off..row_off + nx],
                &mut self.x_di[row_off..row_off + nx],
                &mut self.x_tri[row_off..row_off + nx],
                "singular x-sweep pivot in SVJ ADI",
            )?;
        }

        // 2. Build A2 (v-direction) and factor (I - z * A2) once across all x rows.
        for j in 0..nv {
            let v = T::from_f64(gv.nodes[j]);
            if j == 0 {
                let dv = gv.nodes[1] - gv.nodes[0];
                let up_coeff = params.kappa * params.theta / dv;
                self.a2_lo[0] = T::zero();
                self.a2_di[0] = -up_coeff - half_r;
                self.a2_up[0] = up_coeff;
            } else if j == nv - 1 {
                // Zero-Neumann in v at v_max (standard Heston far-variance BC).
                self.a2_lo[j] = T::zero();
                self.a2_di[j] = -half_r;
                self.a2_up[j] = T::zero();
            } else {
                let hm = gv.nodes[j] - gv.nodes[j - 1];
                let hp = gv.nodes[j + 1] - gv.nodes[j];
                let mu_v = params.kappa * (params.theta - v);
                let diff_v = half_sv2 * v;
                let (l, d, u) = stencil_1d(
                    mu_v,
                    diff_v,
                    half_r,
                    hm,
                    hp,
                    gv.first_minus[j],
                    gv.first_zero[j],
                    gv.first_plus[j],
                    gv.second_minus[j],
                    gv.second_zero[j],
                    gv.second_plus[j],
                    self.use_upwinding,
                );
                self.a2_lo[j] = l;
                self.a2_di[j] = d;
                self.a2_up[j] = u;
            }
            self.v_lo[j] = -z * self.a2_lo[j];
            self.v_di[j] = T::one() - z * self.a2_di[j];
            self.v_tri[j] = -z * self.a2_up[j];
        }
        factor_tridiag_in_place(
            &self.v_lo,
            &mut self.v_di,
            &mut self.v_tri,
            "singular v-sweep pivot in SVJ ADI",
        )?;

        self.cached_key = Some(key);
        Ok(())
    }

    /// Evaluate explicit split operators `(a0, a1, a2)` applied to `u`.
    #[allow(clippy::too_many_arguments)]
    fn apply_operators(
        &self,
        gx: &SinhGrid1D,
        gv: &SinhGrid1D,
        u: &[T],
        params: &SvjPideParams<T>,
        bc: XBoundaryMode<T>,
        a0: &mut [T],
        a1: &mut [T],
        a2: &mut [T],
    ) {
        let nx = self.nx;
        let nv = self.nv;
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());
        let rho_sv = params.rho * params.sigma_v;

        let (i_start, i_end) = match bc {
            XBoundaryMode::Dirichlet { .. } => (1, nx - 1),
            XBoundaryMode::AsymptoticReset => (0, nx),
        };

        for i in i_start..i_end {
            let is_interior_x = i > 0 && i + 1 < nx;
            let xa = if is_interior_x {
                [gx.first_minus[i], gx.first_zero[i], gx.first_plus[i]]
            } else {
                [0.0; 3]
            };
            for j in 0..nv {
                let id = i * nv + j;
                if is_interior_x {
                    a1[id] = self.a1_lo[id] * u[(i - 1) * nv + j]
                        + self.a1_di[id] * u[id]
                        + self.a1_up[id] * u[(i + 1) * nv + j];
                } else {
                    // Purely linear boundary operator: A1 u = -0.5 * r * u
                    // (any affine right-wing drift enters the explicit `source` vector).
                    a1[id] = self.a1_di[id] * u[id];
                }

                // A2 (v-direction).
                if j == 0 {
                    a2[id] = self.a2_di[0] * u[id] + self.a2_up[0] * u[i * nv + 1];
                } else if j == nv - 1 {
                    a2[id] = self.a2_di[j] * u[id];
                } else {
                    a2[id] = self.a2_lo[j] * u[i * nv + j - 1]
                        + self.a2_di[j] * u[id]
                        + self.a2_up[j] * u[i * nv + j + 1];
                }

                // A0 (mixed cross derivative) strictly on interior.
                if is_interior_x && j > 0 && j + 1 < nv {
                    let cross = rho_sv * gv.nodes[j];
                    let va = [gv.first_minus[j], gv.first_zero[j], gv.first_plus[j]];
                    let mut sum = T::zero();
                    for (di, &wx) in xa.iter().enumerate() {
                        let base = (i + di - 1) * nv + j - 1;
                        for (dj, &wv) in va.iter().enumerate() {
                            sum += u[base + dj] * (wx * wv);
                        }
                    }
                    a0[id] = cross * sum;
                }
            }
        }
    }

    /// Solve $(I - \theta h A_1) \text{out} = \text{rhs}$ using cached Thomas LU factors.
    fn solve_x(
        &self,
        rhs: &[T],
        bc: XBoundaryMode<T>,
        x_b: &mut [T],
        x_sol: &mut [T],
        out: &mut [T],
    ) {
        let nx = self.nx;
        let nv = self.nv;
        for j in 0..nv {
            let row_off = j * nx;
            match bc {
                XBoundaryMode::Dirichlet { low, high } => {
                    x_b[0] = low;
                    x_b[nx - 1] = high;
                    for i in 1..nx - 1 {
                        x_b[i] = rhs[i * nv + j];
                    }
                }
                XBoundaryMode::AsymptoticReset => {
                    for i in 0..nx {
                        x_b[i] = rhs[i * nv + j];
                    }
                }
            }
            x_sol[0] = x_b[0] / self.x_di[row_off];
            for i in 1..nx {
                x_sol[i] =
                    (x_b[i] - self.x_lo[row_off + i] * x_sol[i - 1]) / self.x_di[row_off + i];
            }
            for i in (0..nx - 1).rev() {
                x_sol[i] -= self.x_tri[row_off + i] * x_sol[i + 1];
            }
            for i in 0..nx {
                out[i * nv + j] = x_sol[i];
            }
        }
    }

    /// Solve $(I - \theta h A_2) \text{out} = \text{rhs}$ using cached Thomas LU factors.
    fn solve_v(&self, rhs: &[T], bc: XBoundaryMode<T>, out: &mut [T]) {
        let nx = self.nx;
        let nv = self.nv;
        let (i_start, i_end) = match bc {
            XBoundaryMode::Dirichlet { low, high } => {
                for j in 0..nv {
                    out[j] = low;
                    out[(nx - 1) * nv + j] = high;
                }
                (1, nx - 1)
            }
            XBoundaryMode::AsymptoticReset => (0, nx),
        };
        for i in i_start..i_end {
            let rhs_row = &rhs[i * nv..(i + 1) * nv];
            let row = &mut out[i * nv..(i + 1) * nv];
            row[0] = rhs_row[0] / self.v_di[0];
            for j in 1..nv {
                row[j] = (rhs_row[j] - self.v_lo[j] * row[j - 1]) / self.v_di[j];
            }
            for j in (0..nv - 1).rev() {
                row[j] -= self.v_tri[j] * row[j + 1];
            }
        }
    }
}

/// Reusable 2D `(x, v)` SVJ ADI-PIDE operator and Thomas LU cache.
///
/// Precomputes directional tridiagonal stencils `(A1, A2)` and factors
/// $(I - \theta h A_1)$ and $(I - \theta h A_2)$ ONCE per unique `(h, theta, bar_lambda)`,
/// reusing those exact LU factors across HV/MCS predictor–corrector stages, fixed-point
/// jump/LCP iterations, uniform time steps, and all $N_Z$ Cliquet slices.
pub(crate) struct SvjAdiStepper2D<T: Real> {
    pub(crate) gx: SinhGrid1D,
    pub(crate) gv: SinhGrid1D,
    ops: SvjAdiOps2D<T>,
    scratch: SvjAdiScratch2D<T>,
}

impl<T: Real> SvjAdiStepper2D<T> {
    pub(crate) fn new(gx: SinhGrid1D, gv: SinhGrid1D, use_upwinding: bool) -> Self {
        let nx = gx.nodes.len();
        let nv = gv.nodes.len();
        let n = nx * nv;
        Self {
            gx,
            gv,
            ops: SvjAdiOps2D::new(nx, nv, use_upwinding),
            scratch: SvjAdiScratch2D {
                a0: vec![T::zero(); n],
                a1: vec![T::zero(); n],
                a2: vec![T::zero(); n],
                y0: vec![T::zero(); n],
                rhs1: vec![T::zero(); n],
                y1: vec![T::zero(); n],
                rhs2: vec![T::zero(); n],
                y2: vec![T::zero(); n],
                a0_y2: vec![T::zero(); n],
                a1_y2: vec![T::zero(); n],
                a2_y2: vec![T::zero(); n],
                r1: vec![T::zero(); n],
                r2: vec![T::zero(); n],
                x_b: vec![T::zero(); nx],
                x_sol: vec![T::zero(); nx],
            },
        }
    }

    /// Prepare (or reuse) directional stencil matrices and Thomas LU factorizations
    /// for step size `h`, implicitness `th`, and step-average jump intensity `bar_lambda`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_step(
        &mut self,
        params: &SvjPideParams<T>,
        kappa_j: T,
        bar_lambda: T,
        h: T,
        th: T,
        is_asymptotic_bc: bool,
        always_rebuild: bool,
    ) -> Result<(), SvjPideError> {
        self.ops.prepare_step(
            &self.gx,
            &self.gv,
            params,
            kappa_j,
            bar_lambda,
            h,
            th,
            is_asymptotic_bc,
            always_rebuild,
        )
    }

    /// Precompute explicit `A0 u^n, A1 u^n, A2 u^n` into internal scratch for a time step.
    pub(crate) fn compute_base_operators(
        &mut self,
        u_old: &[T],
        params: &SvjPideParams<T>,
        bc: XBoundaryMode<T>,
    ) {
        self.ops.apply_operators(
            &self.gx,
            &self.gv,
            u_old,
            params,
            bc,
            &mut self.scratch.a0,
            &mut self.scratch.a1,
            &mut self.scratch.a2,
        );
    }

    /// Execute one ADI predictor–corrector pass with explicit source `source` (jump + LCP)
    /// reusing precomputed base operators and cached Thomas LU factors, writing $\tilde{u}$ into `out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adi_pass(
        &mut self,
        u_old: &[T],
        source: &[T],
        params: &SvjPideParams<T>,
        h: T,
        th: T,
        scheme: AdiScheme,
        bc: XBoundaryMode<T>,
        out: &mut [T],
    ) {
        let ops = &self.ops;
        let sc = &mut self.scratch;
        let n = ops.nx * ops.nv;
        let z = th * h;
        for k in 0..n {
            let y0 = u_old[k] + h * (sc.a0[k] + sc.a1[k] + sc.a2[k] + source[k]);
            sc.y0[k] = y0;
            sc.rhs1[k] = y0 - z * sc.a1[k];
        }

        ops.solve_x(&sc.rhs1, bc, &mut sc.x_b, &mut sc.x_sol, &mut sc.y1);
        for k in 0..n {
            sc.rhs2[k] = sc.y1[k] - z * sc.a2[k];
        }
        ops.solve_v(&sc.rhs2, bc, &mut sc.y2);

        match scheme {
            AdiScheme::Douglas => {
                out.copy_from_slice(&sc.y2);
            }
            _ => {
                ops.apply_operators(
                    &self.gx,
                    &self.gv,
                    &sc.y2,
                    params,
                    bc,
                    &mut sc.a0_y2,
                    &mut sc.a1_y2,
                    &mut sc.a2_y2,
                );

                match scheme {
                    AdiScheme::CraigSneyd => {
                        let half_h = h * 0.5;
                        for k in 0..n {
                            let y0_t = sc.y0[k] + half_h * (sc.a0_y2[k] - sc.a0[k]);
                            sc.r1[k] = y0_t - z * sc.a1[k];
                        }
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        let half_minus_th = T::from_f64(0.5) - th;
                        for k in 0..n {
                            let da0 = sc.a0_y2[k] - sc.a0[k];
                            let dl = da0 + (sc.a1_y2[k] - sc.a1[k]) + (sc.a2_y2[k] - sc.a2[k]);
                            let y0_h = sc.y0[k] + z * da0 + half_minus_th * h * dl;
                            sc.r1[k] = y0_h - z * sc.a1[k];
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        let half_h = h * 0.5;
                        for k in 0..n {
                            let dl = (sc.a0_y2[k] - sc.a0[k])
                                + (sc.a1_y2[k] - sc.a1[k])
                                + (sc.a2_y2[k] - sc.a2[k]);
                            let y0_t = sc.y0[k] + half_h * dl;
                            sc.r1[k] = y0_t - z * sc.a1_y2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }

                ops.solve_x(&sc.r1, bc, &mut sc.x_b, &mut sc.x_sol, &mut sc.y1);
                match scheme {
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n {
                            sc.r2[k] = sc.y1[k] - z * sc.a2_y2[k];
                        }
                    }
                    AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n {
                            sc.r2[k] = sc.y1[k] - z * sc.a2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                ops.solve_v(&sc.r2, bc, out);
            }
        }
    }
}

/// 1D $C^2$-continuous natural cubic spline readout preserving smooth `Dual`, `Dual2`,
/// and `TapeVar` first and second derivatives even directly on grid knots.
pub(crate) fn interp_1d_spline<T: Real>(nodes: &[f64], values: &[T], target: T) -> T {
    debug_assert_eq!(nodes.len(), values.len());
    if nodes.len() == 1 {
        return values[0];
    }
    let spline = NaturalCubicSpline::new(nodes.to_vec(), values.to_vec());
    spline.eval(target)
}

/// 2D $C^2$-continuous tensor-product natural cubic spline readout on `(x_nodes, v_nodes)`.
pub(crate) fn interp_2d<T: Real>(
    x_nodes: &[f64],
    v_nodes: &[f64],
    u: &[T],
    x_target: T,
    v_target: T,
) -> T {
    let nx = x_nodes.len();
    let nv = v_nodes.len();
    let mut col_x = vec![T::zero(); nx];
    let mut at_x = Vec::with_capacity(nv);
    for j in 0..nv {
        for i in 0..nx {
            col_x[i] = u[i * nv + j];
        }
        let sp_x = NaturalCubicSpline::new(x_nodes.to_vec(), col_x.clone());
        at_x.push(sp_x.eval(x_target));
    }
    let sp_v = NaturalCubicSpline::new(v_nodes.to_vec(), at_x);
    sp_v.eval(v_target)
}

/// Extrapolation policy outside the knots of a 1D PCHIP monotone cubic interpolator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PchipExtrap {
    Flat,
    Linear,
}

/// Reusable Fritsch–Butland monotone cubic Hermite (PCHIP) interpolator generic over `<T: Real>`.
pub(crate) struct PchipScratch<T: Real> {
    sec: Vec<T>,
    slopes: Vec<T>,
}

impl<T: Real> PchipScratch<T> {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            sec: vec![T::zero(); n.saturating_sub(1)],
            slopes: vec![T::zero(); n],
        }
    }

    pub(crate) fn fit(&mut self, x: &[f64], y: &[T]) {
        let n = x.len();
        debug_assert_eq!(y.len(), n);
        if n <= 1 {
            if n == 1 {
                self.slopes[0] = T::zero();
            }
            return;
        }
        for i in 0..n - 1 {
            self.sec[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }
        if n == 2 {
            self.slopes[0] = self.sec[0];
            self.slopes[1] = self.sec[0];
            return;
        }
        // Interior slopes: Fritsch-Butland weighted harmonic mean (monotone on non-uniform grids).
        for i in 1..n - 1 {
            let d0 = self.sec[i - 1];
            let d1 = self.sec[i];
            if d0.val() * d1.val() <= 0.0 {
                self.slopes[i] = T::zero();
            } else {
                let h0 = x[i] - x[i - 1];
                let h1 = x[i + 1] - x[i];
                let w1 = 2.0 * h1 + h0;
                let w2 = h1 + 2.0 * h0;
                self.slopes[i] = (d0 * d1 * (w1 + w2)) / (d1 * w1 + d0 * w2);
            }
        }
        // Left endpoint slope (non-centered 3-point, clamped for monotonicity).
        let h0 = x[1] - x[0];
        let h1 = x[2] - x[1];
        let d_left = (self.sec[0] * (2.0 * h0 + h1) - self.sec[1] * h0) / (h0 + h1);
        self.slopes[0] = clamp_endpoint_slope(d_left, self.sec[0], self.sec[1]);

        // Right endpoint slope.
        let hn_2 = x[n - 2] - x[n - 3];
        let hn_1 = x[n - 1] - x[n - 2];
        let d_right =
            (self.sec[n - 2] * (2.0 * hn_1 + hn_2) - self.sec[n - 3] * hn_1) / (hn_2 + hn_1);
        self.slopes[n - 1] = clamp_endpoint_slope(d_right, self.sec[n - 2], self.sec[n - 3]);
    }

    #[inline]
    pub(crate) fn eval(
        &self,
        x: &[f64],
        y: &[T],
        z: T,
        left_extrap: PchipExtrap,
        right_extrap: PchipExtrap,
    ) -> T {
        let n = x.len();
        if n == 1 {
            return y[0];
        }
        let zv = z.val();
        if zv <= x[0] {
            return match left_extrap {
                PchipExtrap::Flat => y[0],
                PchipExtrap::Linear => y[0] + self.slopes[0] * (z - x[0]),
            };
        }
        if zv >= x[n - 1] {
            return match right_extrap {
                PchipExtrap::Flat => y[n - 1],
                PchipExtrap::Linear => y[n - 1] + self.slopes[n - 1] * (z - x[n - 1]),
            };
        }
        let i = x.partition_point(|&nd| nd <= zv).clamp(1, n - 1) - 1;
        let h = x[i + 1] - x[i];
        let t = (z - x[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = T::from_f64(2.0) * t3 - T::from_f64(3.0) * t2 + T::one();
        let h10 = t3 - T::from_f64(2.0) * t2 + t;
        let h01 = -T::from_f64(2.0) * t3 + T::from_f64(3.0) * t2;
        let h11 = t3 - t2;
        h00 * y[i] + h10 * (self.slopes[i] * h) + h01 * y[i + 1] + h11 * (self.slopes[i + 1] * h)
    }
}

#[inline]
fn clamp_endpoint_slope<T: Real>(d: T, sec0: T, sec1: T) -> T {
    if d.val() * sec0.val() <= 0.0 {
        T::zero()
    } else if sec0.val() * sec1.val() <= 0.0 && d.val().abs() > 3.0 * sec0.val().abs() {
        sec0 * 3.0
    } else {
        d
    }
}
