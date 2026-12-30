//! Dual Riesz B-Spline Frame Projection (`PROJ`, `BPROJ`, `APROJ`) and `CTMC-PROJ`
//! Stochastic-Volatility Asian Option Pricing.
//!
//! References for the projection methods
//! - Kirkby (2015), *Efficient Option Pricing by Frame Duality with the Fast Fourier Transform*,
//!   SIAM J. Financial Math. 6(1), 713–747 (`Linear` $p=1$ and `Cubic` $p=3$ Riesz B-spline projection).
//! - Kirkby (2017), [Robust barrier option pricing by frame projection under
//!   exponential Lévy dynamics](https://doi.org/10.1080/1350486X.2017.1384701) (`BPROJ`
//!   barrier-aligned stretched grid, $O(M\Gamma K\log K)$ circulant Toeplitz FFT, and 4th-order
//!   one-sided boundary split quadrature).
//! - Kirkby (2016), *An Efficient Transform Method for Asian Option Pricing*, SIAM J. Financial
//!   Math. 7(1), 845–892 (`APROJ` arithmetic Asian recursion with Benhamou center shifting and
//!   5-point Gauss-Legendre cubic B-spline quadrature).
//! - Kirkby & Nguyen (2020), [Efficient Asian option pricing under regime switching jump
//!   diffusions and stochastic volatility models](https://doi.org/10.1007/s10436-020-00366-0)
//!   (`CTMC-PROJ` with a finite variance grid and per-frequency matrix exponentials).

use crate::fft::radix2_fft_in_place;
use crate::time_changed_and_sato::{Cx, PricingExponent};
use crate::{KouJumpDiffusion, LevyModel, MertonJumpDiffusion};
use ql_ad::Real;
use ql_instruments::OptionType;

/// 5-point Gauss-Legendre nodes mapped onto $[0, 1]$.
pub(crate) const GL5_UNIT_NODES: [f64; 5] = [
    0.046_910_077_030_668_004,
    0.230_765_344_947_158_45,
    0.5,
    0.769_234_655_052_841_5,
    0.953_089_922_969_332,
];

/// 5-point Gauss-Legendre weights mapped onto $[0, 1]$ (summing to $1$).
pub(crate) const GL5_UNIT_WEIGHTS: [f64; 5] = [
    0.118_463_442_528_094_54,
    0.239_314_335_249_683_24,
    0.284_444_444_444_444_44,
    0.239_314_335_249_683_24,
    0.118_463_442_528_094_54,
];

/// Errors returned by `PROJ`, `BPROJ`, `APROJ`, and `CTMC-PROJ` pricing routines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LevyProjError {
    /// Invalid contract, grid, or numerical request parameter.
    InvalidInput(&'static str),
    /// Invalid Lévy or stochastic-volatility model domain or missing exponential moment.
    InvalidModel(&'static str),
    /// Non-finite intermediate transform, singular linear solve, or numerical breakdown.
    NumericalFailure(&'static str),
}

impl From<&'static str> for LevyProjError {
    fn from(msg: &'static str) -> Self {
        Self::InvalidModel(msg)
    }
}

impl std::fmt::Display for LevyProjError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid PROJ input: {msg}"),
            Self::InvalidModel(msg) => write!(f, "invalid PROJ model: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "PROJ numerical failure: {msg}"),
        }
    }
}

impl std::error::Error for LevyProjError {}

/// Pure Black-Scholes-Merton Gaussian log-return process implementing [`LevyModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlackScholesLevy<T: Real = f64> {
    /// Diffusion volatility $\sigma \ge 0$.
    pub sigma: T,
}

impl<T: Real> BlackScholesLevy<T> {
    /// Validate finite non-negative volatility.
    pub fn validate_martingale_domain(&self) -> Result<(), &'static str> {
        if !self.sigma.all_lanes_finite() || self.sigma.val() < 0.0 {
            return Err("Black-Scholes Levy requires finite sigma >= 0");
        }
        Ok(())
    }
}

impl<T: Real> LevyModel<T> for BlackScholesLevy<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        Ok(Some(beta.is_finite()))
    }

    fn gaussian_diffusion_vol(&self) -> Option<T> {
        Some(self.sigma)
    }

    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid Black-Scholes Levy volatility");
        -self.sigma * self.sigma * 0.5
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        let loading = self.sigma * u;
        (-loading * 0.5 * loading, T::zero())
    }

    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let z =
            crate::diffusion_exponent(self.sigma, crate::time_changed_and_sato::Cx::new(beta, u));
        (z.re, z.im)
    }

    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T) {
        let variance = T::sum_products(&[(
            ql_ad::ScaledJetCoeff::from_f64(1.),
            [self.sigma, self.sigma, expiry],
        )]);
        (
            (rate - div_yield) * expiry - variance * 0.5,
            variance,
            T::zero(),
        )
    }
}

/// Riesz B-spline generator order used in dual frame projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjSplineOrder {
    /// Piece-wise linear hat B-spline ($p = 1$, $O(\Delta x^2)$ local / $O(\Delta x^4)$ weak).
    Linear,
    /// Centered cubic B-spline ($p = 3$, $O(\Delta x^4)$ local / $O(\Delta x^8)$ smooth weak).
    Cubic,
}

/// Barrier / occupation region orientation relative to the barrier level $H$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjBarrierSide {
    /// Breach / occupation region is $\{S_t \le H\}$ (log-spot $X_t \le \ln(H/S_0)$).
    Down,
    /// Breach / occupation region is $\{S_t \ge H\}$ (log-spot $X_t \ge \ln(H/S_0)$).
    Up,
}

/// Discrete occupation-time and excursion contract payoffs priced by `BPROJ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OccupationContractKind<T: Real = f64> {
    /// Linetsky (1999) proportional step option discounting terminal payoff by $\exp(-\rho_S \tau_B)$.
    ProportionalStep {
        /// Occupation damping rate $\rho_S \ge 0$ per unit time spent in the breach region.
        step_rate: T,
    },
    /// Fader knock-in paying $\frac{1}{M}\sum_{m=1}^M \mathbf{1}_{\{S_{t_m} \in B\}} g(S_T)$.
    FadeIn,
    /// Fader knock-out paying $\left(1 - \frac{1}{M}\sum_{m=1}^M \mathbf{1}_{\{S_{t_m} \in B\}}\right) g(S_T)$.
    FadeOut,
    /// Resetting Parisian option triggered when consecutive breach count reaches `max_breach_steps`.
    ResettingParisian {
        /// Consecutive monitoring breaches $\Gamma \ge 1$ required to trigger barrier event.
        max_breach_steps: usize,
    },
    /// Cumulative Parasian option triggered when cumulative breach count reaches `max_breach_steps`.
    CumulativeParasian {
        /// Total monitoring breaches $\Gamma \ge 1$ required to trigger barrier event.
        max_breach_steps: usize,
    },
}

/// Mass and exponential-martingale conservation diagnostics of a projected B-spline density.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjConservationDiagnostics<T: Real = f64> {
    /// $|\Delta x \sum_{j=0}^{K-1} \beta_j - 1|$.
    pub prob_mass_error: T,
    /// Relative exponential-martingale conservation error $|\widetilde{\mathbb{E}}[e^X]/\mathbb{E}[e^X] - 1|$.
    pub martingale_mean_error: T,
    /// Spatial B-spline knot spacing $\Delta x = 1/a$.
    pub grid_spacing: T,
    /// Number of B-spline basis elements $K = 2^P$.
    pub basis_size: usize,
}

impl<T: Real> ProjConservationDiagnostics<T> {
    fn checked(self) -> Result<Self, LevyProjError> {
        if !self.prob_mass_error.all_lanes_finite()
            || !self.martingale_mean_error.all_lanes_finite()
            || !self.grid_spacing.all_lanes_finite()
        {
            return Err(LevyProjError::NumericalFailure(
                "non-finite projection diagnostics",
            ));
        }
        Ok(self)
    }
}

/// Projected transition density in the centered B-spline basis on $x_j = x_{\min} + j \Delta x$.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedLevyDensity<T: Real = f64> {
    /// Leftmost B-spline knot $x_{\min}$.
    pub x_min: T,
    /// Uniform grid spacing $\Delta x$.
    pub grid_spacing: T,
    /// Dual projection coefficients $\beta_0, \dots, \beta_{K-1}$ such that $\tilde{f}(x) = \sum_j \beta_j \varphi^{(p)}((x - x_j)/\Delta x)$.
    pub dual_coeffs: Vec<T>,
    /// Certified conservation errors.
    pub diagnostics: ProjConservationDiagnostics<T>,
}

impl<T: Real> ProjectedLevyDensity<T> {
    /// Evaluate the projected B-spline density $\tilde{f}(x)$ at log-return point `x`.
    pub fn evaluate(&self, x: T, order: ProjSplineOrder) -> T {
        let u_origin = (x - self.x_min) / self.grid_spacing;
        if u_origin.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let center = u_origin.val().floor();
        let radius = match order {
            ProjSplineOrder::Linear => 2.,
            ProjSplineOrder::Cubic => 3.,
        };
        // Saturate to the finite knot range after applying the offsets.
        let lo = (center - radius) as usize;
        let hi = (center + radius + 1.) as usize;
        let mut sum = T::zero();
        for (j, &coeff) in self.dual_coeffs.iter().enumerate().take(hi).skip(lo) {
            let y = u_origin - T::from_f64(j as f64);
            sum += coeff * eval_primal_bspline(y, order);
        }
        sum
    }
}

/// Specification for unified occupation-time `BPROJ` pricing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjOccupationSpec<T: Real = f64> {
    /// Spot price $S_0 > 0$.
    pub spot: T,
    /// Strike price $K > 0$.
    pub strike: T,
    /// Barrier level $H > 0$.
    pub barrier: T,
    /// Continuously compounded risk-free rate $r$.
    pub rate: T,
    /// Continuously compounded dividend / convenience yield $q$.
    pub div_yield: T,
    /// Time to maturity $T > 0$.
    pub expiry: T,
    /// Call or Put terminal payoff type.
    pub option_type: OptionType,
    /// Breach side (`Down` for $S_t \le H$, `Up` for $S_t \ge H$).
    pub barrier_side: ProjBarrierSide,
    /// Occupation or Parisian contract payoff structure.
    pub contract_kind: OccupationContractKind<T>,
    /// For `ResettingParisian` and `CumulativeParasian`, `true` prices Knock-In and `false` prices Knock-Out.
    pub knock_in: bool,
    /// Number of discrete monitoring dates $M \ge 1$ ($t_m = m T / M$).
    pub monitoring_dates: usize,
    /// Dyadic basis exponent $P \in 5..=16$ ($K = 2^P$ basis splines, $N = 2K$ FFT size).
    pub grid_power: usize,
    /// Primal/dual B-spline order (`Linear` or `Cubic`).
    pub spline_order: ProjSplineOrder,
}

/// Valuation report for `BPROJ` occupation-time derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjOccupationReport<T: Real = f64> {
    /// Present value of the occupation-time derivative.
    pub price: T,
    /// Single-step transition kernel conservation diagnostics.
    pub diagnostics: ProjConservationDiagnostics<T>,
}

/// Specification for discrete-monitoring arithmetic Asian option pricing via `APROJ` / `CTMC-PROJ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjAsianSpec<T: Real = f64> {
    /// Spot price $S_0 > 0$.
    pub spot: T,
    /// Fixed strike $K > 0$.
    pub strike: T,
    /// Continuously compounded risk-free rate $r$.
    pub rate: T,
    /// Continuously compounded dividend yield $q$.
    pub div_yield: T,
    /// Time to maturity $T > 0$.
    pub expiry: T,
    /// Call or Put payoff type.
    pub option_type: OptionType,
    /// Number of future monitoring intervals $M \ge 1$ ($\Delta t = T / M$).
    pub monitoring_dates: usize,
    /// Dyadic basis exponent $P \in 5..=16$ ($K = 2^P$ cubic B-splines).
    pub grid_power: usize,
    /// If `true`, averages $M + 1$ fixings $(S_0, S_{t_1}, \dots, S_{t_M})$ (Kirkby 2016 convention);
    /// if `false`, averages $M$ future fixings $(S_{t_1}, \dots, S_{t_M})$.
    pub include_spot_in_average: bool,
}

/// Valuation report for `APROJ` and `CTMC-PROJ` Asian options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjAsianReport<T: Real = f64> {
    /// Present value of the Asian option.
    pub price: T,
    /// Terminal log-sum density mass and risk-neutral Asian forward conservation diagnostics.
    pub diagnostics: ProjConservationDiagnostics<T>,
}

/// Independent jump specification for Bates / jump-stochastic-volatility `CTMC-PROJ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SvJumpComponent<T: Real = f64> {
    /// Pure Heston stochastic volatility without jumps.
    None,
    /// Bates (1996) Gaussian log-jump component $J \sim \mathcal{N}(\mu_J, \delta_J^2)$ with rate $\lambda_J$.
    Merton {
        /// Poisson jump arrival intensity $\lambda_J \ge 0$.
        lambda_j: T,
        /// Mean log-jump size $\mu_J$.
        mu_j: T,
        /// Log-jump standard deviation $\delta_J \ge 0$.
        delta_j: T,
    },
    /// Stochastic-volatility Kou double-exponential log-jump component.
    Kou {
        /// Poisson jump arrival intensity $\lambda_J \ge 0$.
        lambda_j: T,
        /// Upward jump probability $p \in [0, 1]$.
        p_up: T,
        /// Upward exponential decay rate $\eta_1 > 1$.
        eta1: T,
        /// Downward exponential decay rate $\eta_2 > 0$.
        eta2: T,
    },
}

/// Heston (1993) and Bates (1996) jump-stochastic-volatility parameters for `CTMC-PROJ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcSvHestonBatesParams<T: Real = f64> {
    /// Initial instantaneous variance $v_0 > 0$.
    pub v0: T,
    /// CIR mean-reversion speed $\kappa > 0$.
    pub kappa: T,
    /// Long-run variance level $\theta > 0$.
    pub theta: T,
    /// Volatility of variance $\xi \ge 0$.
    pub xi: T,
    /// Spot-variance Brownian correlation $\rho \in (-1, 1)$.
    pub rho: T,
    /// Optional Merton or Kou jump overlay.
    pub jumps: SvJumpComponent<T>,
    /// Number of discrete CIR variance states $m_0 \in 5..=256$.
    pub variance_states: usize,
}

impl<T: Real> CtmcSvHestonBatesParams<T> {
    /// Construct pure Heston stochastic-volatility parameters.
    pub fn heston(v0: T, kappa: T, theta: T, xi: T, rho: T, variance_states: usize) -> Self {
        Self {
            v0,
            kappa,
            theta,
            xi,
            rho,
            jumps: SvJumpComponent::None,
            variance_states,
        }
    }

    /// Construct Bates (Heston + Merton Gaussian jumps) parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn bates_merton(
        v0: T,
        kappa: T,
        theta: T,
        xi: T,
        rho: T,
        lambda_j: T,
        mu_j: T,
        delta_j: T,
        variance_states: usize,
    ) -> Self {
        Self {
            v0,
            kappa,
            theta,
            xi,
            rho,
            jumps: SvJumpComponent::Merton {
                lambda_j,
                mu_j,
                delta_j,
            },
            variance_states,
        }
    }

    /// Construct Heston + Kou double-exponential jump-SV parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn bates_kou(
        v0: T,
        kappa: T,
        theta: T,
        xi: T,
        rho: T,
        lambda_j: T,
        p_up: T,
        eta1: T,
        eta2: T,
        variance_states: usize,
    ) -> Self {
        Self {
            v0,
            kappa,
            theta,
            xi,
            rho,
            jumps: SvJumpComponent::Kou {
                lambda_j,
                p_up,
                eta1,
                eta2,
            },
            variance_states,
        }
    }
}

// ============================================================================
// Self-contained generic complex matrix ops, LU & Padé [6/6] expm (over Cx<T>)
// ============================================================================

fn cplx_mat_mul<T: Real>(a: &[Cx<T>], b: &[Cx<T>], m: usize) -> Vec<Cx<T>> {
    let mut out = vec![Cx::zero(); m * m];
    for i in 0..m {
        let row_i = i * m;
        for k in 0..m {
            let aik = a[row_i + k];
            if aik.re.val() == 0.0
                && aik.im.val() == 0.0
                && !aik.re.has_nonzero_derivative_lanes()
                && !aik.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            let row_k = k * m;
            for j in 0..m {
                let bkj = b[row_k + j];
                out[row_i + j] = out[row_i + j].add(aik.mul(bkj));
            }
        }
    }
    out
}

/// Solve $Q X = P$ for $m \times m$ complex matrices using Gaussian elimination with partial pivoting.
fn cplx_solve_multi_rhs<T: Real>(
    q_in: &[Cx<T>],
    p_in: &[Cx<T>],
    m: usize,
) -> Result<Vec<Cx<T>>, LevyProjError> {
    let mut a = q_in.to_vec();
    let mut x = p_in.to_vec();
    for col in 0..m {
        let mut pivot_row = col;
        let mut best_mag = a[col * m + col].abs_val();
        for r in (col + 1)..m {
            let mag = a[r * m + col].abs_val();
            if mag > best_mag {
                best_mag = mag;
                pivot_row = r;
            }
        }
        if !best_mag.is_finite() || best_mag < 1e-14 {
            return Err(LevyProjError::NumericalFailure(
                "singular matrix in Pade complex LU solve",
            ));
        }
        if pivot_row != col {
            for j in 0..m {
                a.swap(col * m + j, pivot_row * m + j);
                x.swap(col * m + j, pivot_row * m + j);
            }
        }
        let piv = a[col * m + col];
        for r in (col + 1)..m {
            let factor = a[r * m + col].div(piv);
            a[r * m + col] = Cx::zero();
            if factor.re.val() == 0.0
                && factor.im.val() == 0.0
                && !factor.re.has_nonzero_derivative_lanes()
                && !factor.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            for j in (col + 1)..m {
                let prod = factor.mul(a[col * m + j]);
                a[r * m + j] = a[r * m + j].sub(prod);
            }
            for j in 0..m {
                let prod = factor.mul(x[col * m + j]);
                x[r * m + j] = x[r * m + j].sub(prod);
            }
        }
    }
    for col in (0..m).rev() {
        let piv = a[col * m + col];
        for k in (col + 1)..m {
            let aik = a[col * m + k];
            if aik.re.val() == 0.0
                && aik.im.val() == 0.0
                && !aik.re.has_nonzero_derivative_lanes()
                && !aik.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            for j in 0..m {
                let prod = aik.mul(x[k * m + j]);
                x[col * m + j] = x[col * m + j].sub(prod);
            }
        }
        for j in 0..m {
            x[col * m + j] = x[col * m + j].div(piv);
        }
    }
    Ok(x)
}

/// Scaling-and-squaring diagonal `[6/6]` Padé matrix exponential $\exp(A)$ over `Cx<T>`.
pub(crate) fn cplx_mat_exp<T: Real>(a: &[Cx<T>], m: usize) -> Result<Vec<Cx<T>>, LevyProjError> {
    let mut norm1 = 0.0_f64;
    for j in 0..m {
        let mut col_sum = 0.0_f64;
        for i in 0..m {
            let entry = a[i * m + j];
            if !entry.all_lanes_finite() {
                return Err(LevyProjError::NumericalFailure(
                    "non-finite entry in CTMC matrix exponential",
                ));
            }
            let mag = entry.abs_val();
            if !mag.is_finite() {
                return Err(LevyProjError::NumericalFailure(
                    "non-finite entry in CTMC matrix exponential",
                ));
            }
            col_sum += mag;
        }
        norm1 = norm1.max(col_sum);
    }
    let s = if norm1 <= 0.5 {
        0usize
    } else {
        (norm1 / 0.5).log2().ceil().max(0.0) as usize
    };
    if s > 64 {
        return Err(LevyProjError::NumericalFailure(
            "excessive matrix norm in CTMC matrix exponential",
        ));
    }
    let scale = 0.5_f64.powi(s as i32);
    let c: Vec<Cx<T>> = a
        .iter()
        .map(|z| Cx::new(z.re * scale, z.im * scale))
        .collect();
    let c2 = cplx_mat_mul(&c, &c, m);
    let c4 = cplx_mat_mul(&c2, &c2, m);
    let c6 = cplx_mat_mul(&c4, &c2, m);

    const B: [f64; 7] = [
        1.0,
        0.5,
        5.0 / 44.0,
        1.0 / 66.0,
        1.0 / 792.0,
        1.0 / 15_840.0,
        1.0 / 665_280.0,
    ];
    let mut u_even = vec![Cx::zero(); m * m];
    let mut inner_odd = vec![Cx::zero(); m * m];
    for idx in 0..(m * m) {
        u_even[idx] = Cx::new(
            c2[idx].re * B[2] + c4[idx].re * B[4] + c6[idx].re * B[6],
            c2[idx].im * B[2] + c4[idx].im * B[4] + c6[idx].im * B[6],
        );
        inner_odd[idx] = Cx::new(
            c2[idx].re * B[3] + c4[idx].re * B[5],
            c2[idx].im * B[3] + c4[idx].im * B[5],
        );
    }
    for d in 0..m {
        u_even[d * m + d].re += T::from_f64(B[0]);
        inner_odd[d * m + d].re += T::from_f64(B[1]);
    }
    let u_odd = cplx_mat_mul(&c, &inner_odd, m);
    let mut p6 = vec![Cx::zero(); m * m];
    let mut q6 = vec![Cx::zero(); m * m];
    for idx in 0..(m * m) {
        p6[idx] = u_even[idx].add(u_odd[idx]);
        q6[idx] = u_even[idx].sub(u_odd[idx]);
    }
    let mut r = cplx_solve_multi_rhs(&q6, &p6, m)?;
    for _ in 0..s {
        r = cplx_mat_mul(&r, &r, m);
    }
    Ok(r)
}

// ============================================================================
// Dual Riesz B-Spline Kernel & Density Projection
// ============================================================================

/// Smooth $\operatorname{sinc}(u) = \sin(u)/u$ with degree-8 Taylor series near $u = 0$.
#[inline]
fn sinc_smooth<T: Real>(u: T) -> T {
    if u.val().abs() < 1e-2 {
        let u2 = u * u;
        let u4 = u2 * u2;
        let u6 = u4 * u2;
        let u8 = u4 * u4;
        T::one() - u2 * (1.0 / 6.0) + u4 * (1.0 / 120.0) - u6 * (1.0 / 5_040.0)
            + u8 * (1.0 / 362_880.0)
    } else {
        u.sin() / u
    }
}

/// Smooth $\operatorname{sinh}(u)/u$ with degree-8 Taylor series near $u = 0$.
#[inline]
fn sinhc_smooth<T: Real>(u: T) -> T {
    if u.val().abs() < 1e-2 {
        let u2 = u * u;
        let u4 = u2 * u2;
        let u6 = u4 * u2;
        let u8 = u4 * u4;
        T::one()
            + u2 * (1.0 / 6.0)
            + u4 * (1.0 / 120.0)
            + u6 * (1.0 / 5_040.0)
            + u8 * (1.0 / 362_880.0)
    } else {
        u.sinh() / u
    }
}

/// Overflow- and cancellation-safe $\ln(1 + e^z)$ preserving all `Dual2` jets.
#[inline]
pub(crate) fn softplus<T: Real>(z: T) -> T {
    if z.val() > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

/// Cancellation-safe $\operatorname{asinh}(x) = \ln(x + \sqrt{x^2 + 1})$.
#[inline]
pub(crate) fn asinh_smooth<T: Real>(x: T) -> T {
    let root = (x * x + T::one()).sqrt();
    if x.val() >= 0.0 {
        (x + root).ln()
    } else {
        -((-x + root).ln())
    }
}

/// Evaluate centered primal B-spline $\varphi^{(p)}(y)$ at $y$.
#[inline]
pub(crate) fn eval_primal_bspline<T: Real>(y: T, order: ProjSplineOrder) -> T {
    let ay = if y.val() >= 0.0 { y } else { -y };
    match order {
        ProjSplineOrder::Linear => {
            if ay.val() >= 1.0 {
                T::zero()
            } else {
                T::one() - ay
            }
        }
        ProjSplineOrder::Cubic => {
            if ay.val() >= 2.0 {
                T::zero()
            } else if ay.val() >= 1.0 {
                let d = T::from_f64(2.0) - ay;
                d * d * d * (1.0 / 6.0)
            } else {
                T::from_f64(2.0 / 3.0) - ay * ay + ay * ay * ay * 0.5
            }
        }
    }
}

/// Fourier transform $\zeta_p(\xi) = \widehat{\widetilde{\varphi}}^{[p]}(\xi)$ of the Riesz dual
/// B-spline generator at dimensionless frequency $\xi = \omega / a = \omega \Delta x$, normalized
/// so $\zeta_p(0) = 1$, with an explicit Taylor guard for $|\omega / a| < 10^{-4}$.
#[inline]
pub(crate) fn dual_bspline_symbol<T: Real>(xi: T, order: ProjSplineOrder) -> T {
    if xi.val().abs() < 1e-4 {
        let xi2 = xi * xi;
        let xi4 = xi2 * xi2;
        let xi6 = xi4 * xi2;
        return match order {
            // 3 * sinc^2(xi/2) / (2 + cos(xi)) = 1 + xi^2/12 + xi^4/360 + xi^6/15120 + ...
            ProjSplineOrder::Linear => {
                T::one() + xi2 * (1.0 / 12.0) + xi4 * (1.0 / 360.0) + xi6 * (1.0 / 15_120.0)
            }
            // 2520 * sinc^4(xi/2) / (1208 + 1191 cos(xi) + 120 cos(2xi) + cos(3xi))
            // = 1 + xi^2/6 + xi^4/72 + 13*xi^6/15120 + ...
            ProjSplineOrder::Cubic => {
                T::one() + xi2 * (1.0 / 6.0) + xi4 * (1.0 / 72.0) + xi6 * (13.0 / 15_120.0)
            }
        };
    }
    let s = sinc_smooth(xi * 0.5);
    match order {
        ProjSplineOrder::Linear => {
            let s2 = s * s;
            (s2 * 3.0) / (T::from_f64(2.0) + xi.cos())
        }
        ProjSplineOrder::Cubic => {
            let s2 = s * s;
            let s4 = s2 * s2;
            let denom = T::from_f64(1208.0)
                + xi.cos() * 1191.0
                + (xi * 2.0).cos() * 120.0
                + (xi * 3.0).cos();
            (s4 * 2520.0) / denom
        }
    }
}

/// Exact exponential moment $\Upsilon_p(\Delta x) = \int_{-\infty}^\infty e^{u\Delta x} \varphi^{(p)}(u)\,du$.
#[inline]
pub(crate) fn bspline_exp_moment<T: Real>(dx: T, order: ProjSplineOrder) -> T {
    let sh = sinhc_smooth(dx * 0.5);
    let sh2 = sh * sh;
    match order {
        ProjSplineOrder::Linear => sh2,
        ProjSplineOrder::Cubic => sh2 * sh2,
    }
}

fn validate_grid_power(grid_power: usize) -> Result<usize, LevyProjError> {
    if !(5..=16).contains(&grid_power) {
        return Err(LevyProjError::InvalidInput("grid_power must be in 5..=16"));
    }
    Ok(1usize << grid_power)
}

fn validate_levy_model<T: Real, M: LevyModel<T>>(model: &M) -> Result<T, LevyProjError> {
    match model.exponential_moment_is_finite(1.0) {
        Ok(Some(false)) => {
            return Err(LevyProjError::InvalidModel(
                "Levy process lacks finite first exponential stock moment",
            ));
        }
        Ok(_) => {}
        Err(msg) => return Err(LevyProjError::InvalidModel(msg)),
    }
    let comp = model.pricing_compensator();
    if !comp.all_lanes_finite() {
        return Err(LevyProjError::InvalidModel(
            "non-finite Levy martingale compensator",
        ));
    }
    Ok(comp)
}

pub(crate) fn cumulant_half_width<T: Real>(c1: T, c2: T, c4: T) -> Result<T, LevyProjError> {
    if !c1.all_lanes_finite() || !c2.all_lanes_finite() || !c4.all_lanes_finite() || c2.val() < 0.0
    {
        return Err(LevyProjError::InvalidModel("invalid Levy cumulants"));
    }
    let abs_c4 = if c4.val() >= 0.0 { c4 } else { -c4 };
    let has_c4 = abs_c4.val() > 1e-20;
    let sqrt_abs_c4 = if has_c4 { abs_c4.sqrt() } else { T::zero() };
    let gauss_kurt = (c2 + sqrt_abs_c4).sqrt() * 14.0;
    let ell_j = if c2.val() > 1e-16 && has_c4 {
        (abs_c4 / c2).sqrt()
    } else {
        T::zero()
    };
    let semi_heavy = c2.sqrt() * 11.0 + ell_j * 22.0;
    let best = if gauss_kurt.val() >= semi_heavy.val() {
        gauss_kurt
    } else {
        semi_heavy
    };
    Ok(if best.val() >= 1e-3 {
        best
    } else {
        T::from_f64(1e-3)
    })
}

/// Project characteristic-function samples $\phi_X(\omega_k)$ ($k = 0, \dots, 2K-1$) onto $K$ B-spline
/// knots $x_j = x_{\min} + j \Delta x$.
pub(crate) fn project_from_cf_samples<T: Real>(
    cf_samples: &[(T, T)],
    x_min: T,
    dx: T,
    order: ProjSplineOrder,
    expected_exp_x: T,
) -> Result<(Vec<T>, ProjConservationDiagnostics<T>), LevyProjError> {
    if !x_min.all_lanes_finite()
        || !dx.all_lanes_finite()
        || dx.val() <= 0.
        || !expected_exp_x.all_lanes_finite()
        || expected_exp_x.val() <= 0.
    {
        return Err(LevyProjError::NumericalFailure(
            "unrepresentable projection grid or expected exponential moment",
        ));
    }
    let n = cf_samples.len();
    let k_basis = n / 2;
    let d_omega = T::from_f64(std::f64::consts::TAU / n as f64) / dx;
    let mut fft_buf = vec![(T::zero(), T::zero()); n];
    for (idx, &(phi_re, phi_im)) in cf_samples.iter().enumerate() {
        let omega = d_omega * idx as f64;
        let xi = omega * dx;
        let zeta = dual_bspline_symbol(xi, order);
        let trap_w = if idx == 0 { 0.5 } else { 1.0 };
        let phase = -x_min * omega;
        let (c, s) = (phase.cos(), phase.sin());
        let shifted_re = phi_re * c - phi_im * s;
        let shifted_im = phi_re * s + phi_im * c;
        let scale = zeta * trap_w;
        fft_buf[idx] = (shifted_re * scale, shifted_im * scale);
    }
    radix2_fft_in_place(&mut fft_buf, false);
    let c_prefactor = T::one() / (dx * k_basis as f64);
    let mut betas = Vec::with_capacity(k_basis);
    let mut mass_sum = T::zero();
    let mut exp_sum = T::zero();
    for (j, &(re, _)) in fft_buf.iter().take(k_basis).enumerate() {
        let beta_j = re * c_prefactor;
        if !beta_j.all_lanes_finite() {
            return Err(LevyProjError::NumericalFailure(
                "non-finite dual B-spline coefficient",
            ));
        }
        let x_j = x_min + dx * j as f64;
        mass_sum += beta_j;
        if x_j.val() <= 680.0 {
            exp_sum += beta_j * x_j.exp();
        }
        betas.push(beta_j);
    }
    let prob_mass = dx * mass_sum;
    let prob_mass_error = (prob_mass - T::one()).abs();
    let proj_exp_moment = dx * bspline_exp_moment(dx, order) * exp_sum;
    let martingale_mean_error = (proj_exp_moment / expected_exp_x - T::one()).abs();
    Ok((
        betas,
        ProjConservationDiagnostics {
            prob_mass_error,
            martingale_mean_error,
            grid_spacing: dx,
            basis_size: k_basis,
        }
        .checked()?,
    ))
}

/// Project the transition density of $\Delta X = \ln(S_{\Delta t}/S_0)$ over horizon `dt` onto
/// a dual Riesz B-spline basis (`Linear` $p = 1$ or `Cubic` $p = 3$).
pub fn project_levy_transition_density<T: Real, M: LevyModel<T>>(
    model: &M,
    rate: T,
    div_yield: T,
    dt: T,
    grid_power: usize,
    spline_order: ProjSplineOrder,
) -> Result<ProjectedLevyDensity<T>, LevyProjError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_grid_power(grid_power)?;
        if !rate.all_lanes_finite()
            || !div_yield.all_lanes_finite()
            || !dt.all_lanes_finite()
            || dt.val() <= 0.0
        {
            return Err(LevyProjError::InvalidInput(
                "rate and div_yield must be finite and dt > 0",
            ));
        }
        let comp = validate_levy_model(model)?;
        let (c1, c2, c4) = model.cumulants(rate, div_yield, dt);
        if !c1.all_lanes_finite() || !c2.all_lanes_finite() || !c4.all_lanes_finite() {
            return Err(LevyProjError::InvalidModel("invalid Levy cumulants"));
        }
        let alpha = centered_projection_width(c1, c2, c4, 0.)?;
        if c2.val() <= 1e-18 {
            return Err(LevyProjError::InvalidModel(
                "transition density requires strictly positive variance over dt",
            ));
        }
        let dx = (alpha * 2.0) / k_basis as f64;
        let x_min = c1 - dx * (k_basis as f64 * 0.5);
        let n_fft = 2 * k_basis;
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
        let drift = rate - div_yield + comp;
        let mut cf_samples = Vec::with_capacity(n_fft);
        for idx in 0..n_fft {
            let omega = d_omega * idx as f64;
            let (re_psi, im_psi) = model.pricing_exponent(omega, T::zero());
            let amp = (re_psi * dt).exp();
            let ph = (im_psi + omega * drift) * dt;
            if !amp.all_lanes_finite() || !ph.all_lanes_finite() {
                return Err(LevyProjError::NumericalFailure(
                    "non-finite Levy characteristic function sample",
                ));
            }
            cf_samples.push((amp * ph.cos(), amp * ph.sin()));
        }
        let expected_exp_x = ((rate - div_yield) * dt).exp();
        let (dual_coeffs, diagnostics) =
            project_from_cf_samples(&cf_samples, x_min, dx, spline_order, expected_exp_x)?;
        Ok(ProjectedLevyDensity {
            x_min,
            grid_spacing: dx,
            dual_coeffs,
            diagnostics,
        })
    })
}

// ============================================================================
// Payoff & One-Sided 4th-Order Continuation Quadrature (BPROJ)
// ============================================================================

/// Integrate $(A e^{x_j + u\Delta x} - K_{\text{eff}})_+$ (or Put) against $\varphi^{(p)}(u)$
/// restricted to $u \in [u_{\text{clip\_lo}}, u_{\text{clip\_hi}}]$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bspline_clipped_vanilla_inner_product<T: Real>(
    spot_scale: T,
    strike_eff: T,
    x_j: T,
    dx: T,
    option_type: OptionType,
    u_clip_lo: T,
    u_clip_hi: T,
    order: ProjSplineOrder,
) -> T {
    let support: &[(f64, f64)] = match order {
        ProjSplineOrder::Linear => &[(-1.0, 0.0), (0.0, 1.0)],
        ProjSplineOrder::Cubic => &[(-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)],
    };
    let u_k = (ql_math::scaled_math::log_ratio(strike_eff, spot_scale) - x_j) / dx;
    let (itm_lo, itm_hi) = if option_type.is_call() {
        (u_k, T::from_f64(4.0))
    } else {
        (T::from_f64(-4.0), u_k)
    };
    let lo_bound = if u_clip_lo.val() >= itm_lo.val() {
        u_clip_lo
    } else {
        itm_lo
    };
    let hi_bound = if u_clip_hi.val() <= itm_hi.val() {
        u_clip_hi
    } else {
        itm_hi
    };
    if hi_bound.val() <= lo_bound.val() {
        return T::zero();
    }
    let sign = if option_type.is_call() { 1.0 } else { -1.0 };
    let mut total = T::zero();
    for &(seg_a, seg_b) in support {
        let a_t = T::from_f64(seg_a);
        let b_t = T::from_f64(seg_b);
        let a = if lo_bound.val() >= seg_a {
            lo_bound
        } else {
            a_t
        };
        let b = if hi_bound.val() <= seg_b {
            hi_bound
        } else {
            b_t
        };
        if b.val() <= a.val() {
            continue;
        }
        let span = b - a;
        let mut cell_sum = T::zero();
        for q in 0..5 {
            let u = a + span * GL5_UNIT_NODES[q];
            let distance = (u - u_k) * dx;
            let payoff = if distance.val() > 1. {
                spot_scale * (x_j + u * dx).exp() - strike_eff
            } else {
                strike_eff * distance.exp_m1() * sign
            };
            cell_sum += payoff * eval_primal_bspline(u, order) * GL5_UNIT_WEIGHTS[q];
        }
        total += span * cell_sum;
    }
    total
}

/// Precomputed $4 \times M$ cell-quadrature weights $W_{d, r}^{(\text{shift})} = \int_0^1 \varphi^{(3)}(d + s)\ell_r(s)\,ds$
/// for $d \in \{-2, -1, 0, 1\}$ (`j = k - d`) and $M$-node degree-$(M - 1)$ Lagrange basis $\ell_r$ starting at `m0 = k + shift`.
/// For $M \le 6$, $\deg(\varphi^{(3)} \ell_r) \le 3 + 5 = 8 \le 9$, so 5-point Gauss-Legendre is exact to machine precision.
fn cubic_cell_quadrature_table<const M: usize>(shift: isize) -> [[f64; M]; 4] {
    let nodes: [f64; M] = core::array::from_fn(|r| (shift + r as isize) as f64);
    let mut table = [[0.0_f64; M]; 4];
    let d_vals = [-2isize, -1, 0, 1];
    for (d_idx, &d) in d_vals.iter().enumerate() {
        for r in 0..M {
            let mut integral = 0.0_f64;
            for q in 0..5 {
                let s = GL5_UNIT_NODES[q];
                let mut lagrange = 1.0_f64;
                for m in 0..M {
                    if m != r {
                        lagrange *= (s - nodes[m]) / (nodes[r] - nodes[m]);
                    }
                }
                let phi = eval_primal_bspline::<f64>(d as f64 + s, ProjSplineOrder::Cubic);
                integral += GL5_UNIT_WEIGHTS[q] * phi * lagrange;
            }
            table[d_idx][r] = integral;
        }
    }
    table
}

/// Compute one-sided B-spline inner products $\theta_j = \frac{1}{\Delta x}\int_{x_{r_{\min}}}^{x_{r_{\max}}} V(y)\varphi^{(p)}((y-x_j)/\Delta x)\,dy$
/// using strictly interior/one-sided stencils within `values[0..=(r_max - r_min)]` so jumps at `r_min` or `r_max` are never crossed.
pub(crate) fn accumulate_onesided_continuation_quadrature<T: Real>(
    region_values: &[T],
    r_min: usize,
    k_basis: usize,
    order: ProjSplineOrder,
    theta_out: &mut [T],
) {
    let n_nodes = region_values.len();
    if n_nodes < 2 {
        return;
    }
    let n_cells = n_nodes - 1;
    match order {
        ProjSplineOrder::Linear => {
            for c in 0..n_cells {
                let k = r_min + c;
                let v0 = region_values[c];
                let v1 = region_values[c + 1];
                if k < k_basis {
                    theta_out[k] += v0 * (1.0 / 3.0) + v1 * (1.0 / 6.0);
                }
                if k + 1 < k_basis {
                    theta_out[k + 1] += v0 * (1.0 / 6.0) + v1 * (1.0 / 3.0);
                }
            }
        }
        ProjSplineOrder::Cubic => {
            if n_nodes < 4 {
                accumulate_onesided_continuation_quadrature(
                    region_values,
                    r_min,
                    k_basis,
                    ProjSplineOrder::Linear,
                    theta_out,
                );
                return;
            }
            let d_vals = [-2isize, -1, 0, 1];
            if n_nodes < 6 {
                let w_left = cubic_cell_quadrature_table::<4>(0);
                let w_mid = cubic_cell_quadrature_table::<4>(-1);
                let w_right = cubic_cell_quadrature_table::<4>(-2);
                for c in 0..n_cells {
                    let (m0_local, w_table) = if c == 0 {
                        (0usize, &w_left)
                    } else if c + 1 == n_cells {
                        (n_nodes - 4, &w_right)
                    } else {
                        (c - 1, &w_mid)
                    };
                    let v = &region_values[m0_local..(m0_local + 4)];
                    let k = (r_min + c) as isize;
                    for (d_idx, &d) in d_vals.iter().enumerate() {
                        let j_signed = k - d;
                        if j_signed >= 0 && (j_signed as usize) < k_basis {
                            let row = &w_table[d_idx];
                            theta_out[j_signed as usize] +=
                                v[0] * row[0] + v[1] * row[1] + v[2] * row[2] + v[3] * row[3];
                        }
                    }
                }
                return;
            }
            let w0 = cubic_cell_quadrature_table::<6>(0);
            let w1 = cubic_cell_quadrature_table::<6>(-1);
            let w2 = cubic_cell_quadrature_table::<6>(-2);
            let w3 = cubic_cell_quadrature_table::<6>(-3);
            let w4 = cubic_cell_quadrature_table::<6>(-4);
            for c in 0..n_cells {
                let (m0_local, w_table) = if c == 0 {
                    (0usize, &w0)
                } else if c == 1 {
                    (0usize, &w1)
                } else if c + 1 == n_cells {
                    (n_nodes - 6, &w4)
                } else if c + 2 == n_cells {
                    (n_nodes - 6, &w3)
                } else {
                    (c - 2, &w2)
                };
                let v = &region_values[m0_local..(m0_local + 6)];
                let k = (r_min + c) as isize;
                for (d_idx, &d) in d_vals.iter().enumerate() {
                    let j_signed = k - d;
                    if j_signed >= 0 && (j_signed as usize) < k_basis {
                        let row = &w_table[d_idx];
                        theta_out[j_signed as usize] += v[0] * row[0]
                            + v[1] * row[1]
                            + v[2] * row[2]
                            + v[3] * row[3]
                            + v[4] * row[4]
                            + v[5] * row[5];
                    }
                }
            }
        }
    }
}

/// Direct $O(K^2)$ Toeplitz cross-correlation $C_i = \sum_{j=0}^{K-1} \bar{\beta}_{j - i + K/2} \theta_j$.
/// Provided alongside [`apply_proj_toeplitz_fft`] to verify exact algebraic equivalence.
pub fn apply_proj_toeplitz_direct<T: Real>(bar_beta: &[T], theta: &[T]) -> Vec<T> {
    let k_basis = bar_beta.len();
    debug_assert_eq!(theta.len(), k_basis);
    let half = k_basis / 2;
    let mut out = vec![T::zero(); k_basis];
    for (i, slot) in out.iter_mut().enumerate() {
        let j_min = i.saturating_sub(half);
        let j_max = (i + (k_basis - half)).min(k_basis);
        let mut acc = T::zero();
        for (j, &th_j) in theta.iter().enumerate().take(j_max).skip(j_min) {
            let q = j + half - i;
            acc += bar_beta[q] * th_j;
        }
        *slot = acc;
    }
    out
}

// Pricing grids are radix-2. The standalone operator accepts arbitrary
// kernel lengths and still returns its documented length-2K symbol.
fn toeplitz_transform<T: Real>(values: &mut [(T, T)], inverse: bool) {
    let n = values.len();
    if n.is_power_of_two() {
        radix2_fft_in_place(values, inverse);
    } else if n != 0 {
        let sign = if inverse { -1. } else { 1. };
        crate::fft::chirp_z_in_place(values, sign * std::f64::consts::TAU / n as f64);
        if inverse {
            for (re, im) in values {
                *re = *re / n as f64;
                *im = *im / n as f64;
            }
        }
    }
}

/// Precompute the length-$2K$ circulant FFT symbol $\widehat{A} = \mathcal{F}_{2K}(A)$ of Toeplitz kernel `bar_beta`.
pub fn build_proj_toeplitz_circulant_symbol<T: Real>(bar_beta: &[T]) -> Vec<(T, T)> {
    if bar_beta.is_empty() {
        return Vec::new();
    }
    let k_basis = bar_beta.len();
    let half = k_basis / 2;
    let n_fft = 2 * k_basis;
    let mut a = vec![(T::zero(), T::zero()); n_fft];
    for m in 0..=half {
        a[m].0 = bar_beta[half - m];
    }
    for d in 1..k_basis - half {
        a[n_fft - d].0 = bar_beta[half + d];
    }
    toeplitz_transform(&mut a, false);
    a
}

/// Apply the $K \times K$ Toeplitz transition operator in $O(K \log K)$ using length-$2K$ circulant FFT.
pub fn apply_proj_toeplitz_fft<T: Real>(circulant_hat: &[(T, T)], theta: &[T]) -> Vec<T> {
    let k_basis = theta.len();
    let n_fft = 2 * k_basis;
    debug_assert_eq!(circulant_hat.len(), n_fft);
    let mut buf = vec![(T::zero(), T::zero()); n_fft];
    for (j, &th) in theta.iter().enumerate() {
        buf[j].0 = th;
    }
    toeplitz_transform(&mut buf, false);
    for (b, &h) in buf.iter_mut().zip(circulant_hat.iter()) {
        let p = Cx::new(b.0, b.1).mul(Cx::new(h.0, h.1));
        *b = (p.re, p.im);
    }
    toeplitz_transform(&mut buf, true);
    buf.into_iter().take(k_basis).map(|(re, _)| re).collect()
}

/// Price discrete occupation-time, step, fader, Parisian, and Parasian options via `BPROJ`.
/// On wide grids roll a bounded call residual and carry the discounted
/// forward separately. Its coefficient is the payoff weight when every
/// remaining observation lies above the barrier.
pub fn price_proj_occupation<T: Real, M: LevyModel<T>>(
    model: &M,
    spec: &ProjOccupationSpec<T>,
) -> Result<ProjOccupationReport<T>, LevyProjError> {
    price_proj_occupation_impl(model, spec, false)
}

/// Reference `BPROJ` valuation using direct $O(K^2)$ Toeplitz sums instead of circulant FFT.
pub fn price_proj_occupation_direct_toeplitz<T: Real, M: LevyModel<T>>(
    model: &M,
    spec: &ProjOccupationSpec<T>,
) -> Result<ProjOccupationReport<T>, LevyProjError> {
    price_proj_occupation_impl(model, spec, true)
}

fn price_proj_occupation_impl<T: Real, M: LevyModel<T>>(
    model: &M,
    spec: &ProjOccupationSpec<T>,
    use_direct_toeplitz: bool,
) -> Result<ProjOccupationReport<T>, LevyProjError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_grid_power(spec.grid_power)?;
        if [
            spec.spot,
            spec.strike,
            spec.barrier,
            spec.rate,
            spec.div_yield,
            spec.expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.barrier.val() <= 0.0
            || spec.expiry.val() <= 0.0
        {
            return Err(LevyProjError::InvalidInput(
                "spot, strike, barrier, and expiry must be finite and strictly positive",
            ));
        }
        if spec.monitoring_dates == 0 || spec.monitoring_dates > 100_000 {
            return Err(LevyProjError::InvalidInput(
                "monitoring_dates must be in 1..=100000",
            ));
        }
        match spec.contract_kind {
            OccupationContractKind::ProportionalStep { step_rate } => {
                if !step_rate.all_lanes_finite() || step_rate.val() < 0.0 {
                    return Err(LevyProjError::InvalidInput(
                        "ProportionalStep step_rate must be finite and >= 0",
                    ));
                }
            }
            OccupationContractKind::ResettingParisian { max_breach_steps }
            | OccupationContractKind::CumulativeParasian { max_breach_steps } => {
                if max_breach_steps == 0 {
                    return Err(LevyProjError::InvalidInput("max_breach_steps must be >= 1"));
                }
            }
            OccupationContractKind::FadeIn | OccupationContractKind::FadeOut => {}
        }

        let comp = validate_levy_model(model)?;
        let m_steps = spec.monitoring_dates;
        let dt = spec.expiry / m_steps as f64;
        let h = ql_math::scaled_math::log_ratio(spec.barrier, spec.spot);
        let log_k = ql_math::scaled_math::log_ratio(spec.strike, spec.spot);
        let gaussian = model.gaussian_diffusion_vol().is_some();
        let limit = -0.25 * f64::EPSILON.ln();
        // A remote upper barrier or strike can itself magnify roundoff.
        // Gaussian increments are invariant under the stock-measure
        // change with reflection, reversing all barrier events.
        let reflect = spec.option_type.is_call() && gaussian && h.val().max(log_k.val()) > limit;
        let (scale, strike, side, rate, div, option, h) = if reflect {
            let reversed = match spec.barrier_side {
                ProjBarrierSide::Down => ProjBarrierSide::Up,
                ProjBarrierSide::Up => ProjBarrierSide::Down,
            };
            (
                spec.strike,
                spec.spot,
                reversed,
                spec.div_yield,
                spec.rate,
                OptionType::Put,
                -h,
            )
        } else {
            (
                spec.spot,
                spec.strike,
                spec.barrier_side,
                spec.rate,
                spec.div_yield,
                spec.option_type,
                h,
            )
        };
        let (c1, c2, c4) = model.cumulants(rate, div, spec.expiry);
        let (m1, m2, m4) = model.cumulants(rate, div, dt);
        if m2.val() <= 0. {
            return Err(LevyProjError::InvalidModel(
                "BPROJ requires strictly positive variance",
            ));
        }
        let width = centered_projection_width(c1, c2, c4, 0.6)? + c1.abs();
        let short = centered_projection_width(m1, m2, m4, 0.6)? + m1.abs();
        let phys_alpha = width
            .max_val(short)
            .max_val(h.abs() * 2.2)
            .max_val(log_k.abs() * 2.2);
        let nominal_dx = phys_alpha * (2.3 / k_basis as f64);
        let n0 = k_basis / 2;
        let distance = (h.val().abs() / nominal_dx.val()).floor() as usize;
        let dx = if (1..=k_basis / 3).contains(&distance) {
            h.abs() / distance as f64
        } else {
            nominal_dx
        };
        // If a remote contract level or carry spans the one-step Gaussian
        // spread in less than a grid cell, use log returns relative to the
        // forward. This also moves the barrier at every observation time.
        let moving = gaussian
            && (dx.val() > m2.val().sqrt() || h.val().abs().max(log_k.val().abs()) > limit);
        let (scale, strike, rate, div, dx) = if moving {
            let width = c2.sqrt() * 14. + c2 * 0.5;
            (
                crate::fft::discount(div, spec.expiry)(scale),
                crate::fft::discount(rate, spec.expiry)(strike),
                T::zero(),
                T::zero(),
                width * (2.3 / k_basis as f64),
            )
        } else {
            (scale, strike, rate, div, dx)
        };
        let barrier = |step: usize| {
            if !moving {
                return h;
            }
            let carry = (spec.rate - spec.div_yield) * (dt * step as f64);
            let gap = crate::cos::forward_log_ratio(spec.spot, spec.barrier, carry);
            if reflect { gap } else { -gap }
        };
        let cap_radius = ((k_basis * 3) / 8).max(4).min(n0 - 1);

        // Project single-step transition kernel on lag grid z_q = (q - K/2) * dx.
        let z_min = -dx * (n0 as f64);
        let n_fft = 2 * k_basis;
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
        let mut cf_samples = Vec::with_capacity(n_fft);
        for idx in 0..n_fft {
            let u = d_omega * idx as f64;
            let (re, im) = model.pricing_exponent(u, T::zero());
            let amp = (re * dt).exp();
            let phase = (im + u * (rate - div + comp)) * dt;
            cf_samples.push((amp * phase.cos(), amp * phase.sin()));
        }
        let (betas, diagnostics) = project_from_cf_samples(
            &cf_samples,
            z_min,
            dx,
            spec.spline_order,
            ((rate - div) * dt).exp(),
        )?;
        let damp = dx * (-rate * dt).exp();
        let bar_beta: Vec<T> = betas.iter().map(|&b| b * damp).collect();
        let circulant_hat = if use_direct_toeplitz {
            Vec::new()
        } else {
            build_proj_toeplitz_circulant_symbol(&bar_beta)
        };
        let propagate = |theta: &[T]| -> Vec<T> {
            let mut raw = if use_direct_toeplitz {
                apply_proj_toeplitz_direct(&bar_beta, theta)
            } else {
                apply_proj_toeplitz_fft(&circulant_hat, theta)
            };
            for (j, slot) in raw.iter_mut().enumerate() {
                if j.abs_diff(n0) > cap_radius {
                    *slot = T::zero();
                }
            }
            raw
        };

        // Use the bounded residual if exponentiating the outer call
        // wing would consume at least a quarter of the significand.
        let parity_call = option.is_call() && dx.val() * (cap_radius + 2) as f64 > limit;
        let parity = if parity_call {
            crate::fft::discount(div, spec.expiry)(scale)
                - crate::fft::discount(rate, spec.expiry)(strike)
        } else {
            T::zero()
        };
        let high_breaches = matches!(side, ProjBarrierSide::Up);
        let mut theta_left_m = vec![T::zero(); k_basis];
        let mut theta_right_m = vec![T::zero(); k_basis];
        let h = barrier(m_steps);
        let neg_big = T::from_f64(-8.0);
        let pos_big = T::from_f64(8.0);
        for j in n0 - cap_radius..=n0 + cap_radius {
            let x_j = dx * ((j as isize - n0 as isize) as f64);
            let u_h = (h - x_j) / dx;
            let coefficient = |option, lo, hi| {
                bspline_clipped_vanilla_inner_product(
                    scale,
                    strike,
                    x_j,
                    dx,
                    option,
                    lo,
                    hi,
                    spec.spline_order,
                )
            };
            theta_left_m[j] = coefficient(option, neg_big, u_h);
            theta_right_m[j] = if parity_call {
                coefficient(OptionType::Put, neg_big, pos_big) - theta_left_m[j]
            } else {
                coefficient(option, u_h, pos_big)
            };
        }

        let split_quadrature =
            |step: usize, v_breach: &[T], v_safe: &[T], breach_minus_safe: T| -> Vec<T> {
                let h = barrier(step) / dx;
                let mut theta = vec![T::zero(); k_basis];
                // After subtracting the right-hand forward from both branches,
                // only the difference in continuation weights on the left remains.
                if parity_call
                    && (breach_minus_safe.val() != 0.
                        || breach_minus_safe.has_nonzero_derivative_lanes())
                {
                    let w = if high_breaches {
                        -breach_minus_safe
                    } else {
                        breach_minus_safe
                    };
                    let remaining = dt * (m_steps - step) as f64;
                    let s = crate::fft::discount(div, remaining)(scale);
                    let k = crate::fft::discount(rate, remaining)(strike);
                    let moment = bspline_exp_moment(dx, spec.spline_order);
                    for (j, slot) in theta
                        .iter_mut()
                        .enumerate()
                        .take(n0 + cap_radius + 1)
                        .skip(n0 - cap_radius)
                    {
                        let pos = (j as isize - n0 as isize) as f64;
                        let edge = h - T::from_f64(pos);
                        if edge.val() <= -2. {
                            break;
                        }
                        let x = dx * pos;
                        let clipped = |option| {
                            bspline_clipped_vanilla_inner_product(
                                s,
                                k,
                                x,
                                dx,
                                option,
                                neg_big,
                                edge,
                                spec.spline_order,
                            )
                        };
                        *slot = w * if edge.val() >= 2. {
                            s * x.exp() * moment - k
                        } else {
                            clipped(OptionType::Call) - clipped(OptionType::Put)
                        };
                    }
                }
                let (left, right) = match side {
                    ProjBarrierSide::Down => (v_breach, v_safe),
                    ProjBarrierSide::Up => (v_safe, v_breach),
                };
                let index = n0 as f64 + h.val();
                if index < 3. || index > (k_basis - 4) as f64 {
                    let values = if index < 3. { right } else { left };
                    accumulate_onesided_continuation_quadrature(
                        values,
                        0,
                        k_basis,
                        spec.spline_order,
                        &mut theta,
                    );
                    return theta;
                }
                let n_split = index.round() as usize;
                let delta_h = h - ((n_split as isize - n0 as isize) as f64);
                let (v_left, v_right) = (&left[..=n_split], &right[n_split..]);

                accumulate_onesided_continuation_quadrature(
                    v_left,
                    0,
                    k_basis,
                    spec.spline_order,
                    &mut theta,
                );
                accumulate_onesided_continuation_quadrature(
                    v_right,
                    n_split,
                    k_basis,
                    spec.spline_order,
                    &mut theta,
                );
                if delta_h.val() != 0. || delta_h.has_nonzero_derivative_lanes() {
                    let radius: usize = match spec.spline_order {
                        ProjSplineOrder::Linear => 2,
                        ProjSplineOrder::Cubic => 3,
                    };
                    let j_lo = n_split.saturating_sub(radius);
                    let j_hi = (n_split + radius).min(k_basis - 1);
                    let mut u_q = [T::zero(); 5];
                    let mut diff_w = [T::zero(); 5];
                    for q in 0..5 {
                        let u = delta_h * GL5_UNIT_NODES[q];
                        u_q[q] = u;
                        let (vl, vr) = match spec.spline_order {
                            ProjSplineOrder::Linear => {
                                let l0 = v_left[n_split - 1];
                                let l1 = v_left[n_split];
                                let r0 = v_right[0];
                                let r1 = v_right[1];
                                (l1 + u * (l1 - l0), r0 + u * (r1 - r0))
                            }
                            ProjSplineOrder::Cubic => {
                                let l0 = v_left[n_split - 3];
                                let l1 = v_left[n_split - 2];
                                let l2 = v_left[n_split - 1];
                                let l3 = v_left[n_split];
                                let u1 = u + T::one();
                                let u2 = u + T::from_f64(2.0);
                                let u3 = u + T::from_f64(3.0);
                                let vl = l0 * (u * u1 * u2 * (-1.0 / 6.0))
                                    + l1 * (u * u1 * u3 * 0.5)
                                    + l2 * (u * u2 * u3 * (-0.5))
                                    + l3 * (u1 * u2 * u3 * (1.0 / 6.0));
                                let r0 = v_right[0];
                                let r1 = v_right[1];
                                let r2 = v_right[2];
                                let r3 = v_right[3];
                                let m1 = u - T::one();
                                let m2 = u - T::from_f64(2.0);
                                let m3 = u - T::from_f64(3.0);
                                let vr = r0 * (m1 * m2 * m3 * (-1.0 / 6.0))
                                    + r1 * (u * m2 * m3 * 0.5)
                                    + r2 * (u * m1 * m3 * (-0.5))
                                    + r3 * (u * m1 * m2 * (1.0 / 6.0));
                                (vl, vr)
                            }
                        };
                        diff_w[q] = (vl - vr) * (delta_h * GL5_UNIT_WEIGHTS[q]);
                    }
                    for (j, slot) in theta.iter_mut().enumerate().take(j_hi + 1).skip(j_lo) {
                        let d = T::from_f64((j as isize - n_split as isize) as f64);
                        let mut corr = T::zero();
                        for q in 0..5 {
                            corr += diff_w[q] * eval_primal_bspline(u_q[q] - d, spec.spline_order);
                        }
                        *slot += corr;
                    }
                }
                theta
            };

        let (theta_breach_m, theta_safe_m) = match side {
            ProjBarrierSide::Down => (&theta_left_m, &theta_right_m),
            ProjBarrierSide::Up => (&theta_right_m, &theta_left_m),
        };

        let price = match spec.contract_kind {
            OccupationContractKind::ProportionalStep { step_rate } => {
                let gamma = (-step_rate * dt).exp();
                let mut theta_m = vec![T::zero(); k_basis];
                for j in 0..k_basis {
                    theta_m[j] = theta_breach_m[j] * gamma + theta_safe_m[j];
                }
                let mut v = propagate(&theta_m);
                let mut high_weight = if high_breaches { gamma } else { T::one() };
                for step in (1..m_steps).rev() {
                    let v_damped: Vec<T> = v.iter().map(|&val| val * gamma).collect();
                    let theta =
                        split_quadrature(step, &v_damped, &v, high_weight * (gamma - T::one()));
                    if high_breaches {
                        high_weight *= gamma;
                    }
                    v = propagate(&theta);
                }
                v[n0] + high_weight * parity
            }
            OccupationContractKind::FadeIn | OccupationContractKind::FadeOut => {
                let is_fade_in = matches!(spec.contract_kind, OccupationContractKind::FadeIn);
                let inv_m = 1.0 / m_steps as f64;
                let mut theta_van_m = vec![T::zero(); k_basis];
                let mut theta_fader_m = vec![T::zero(); k_basis];
                for j in 0..k_basis {
                    theta_van_m[j] = theta_breach_m[j] + theta_safe_m[j];
                    theta_fader_m[j] = if is_fade_in {
                        theta_breach_m[j] * inv_m
                    } else {
                        theta_safe_m[j] * inv_m
                    };
                }
                let mut v_van = propagate(&theta_van_m);
                let mut v_fader = propagate(&theta_fader_m);
                for step in (1..m_steps).rev() {
                    let mut u_active = Vec::with_capacity(k_basis);
                    for j in 0..k_basis {
                        u_active.push(v_fader[j] + v_van[j] * inv_m);
                    }
                    let theta_f = if is_fade_in {
                        split_quadrature(step, &u_active, &v_fader, T::from_f64(inv_m))
                    } else {
                        split_quadrature(step, &v_fader, &u_active, T::from_f64(-inv_m))
                    };
                    v_fader = propagate(&theta_f);
                    if step > 1 {
                        let theta_v = split_quadrature(step, &v_van, &v_van, T::zero());
                        v_van = propagate(&theta_v);
                    }
                }
                v_fader[n0]
                    + if is_fade_in == high_breaches {
                        parity
                    } else {
                        T::zero()
                    }
            }
            OccupationContractKind::ResettingParisian { max_breach_steps }
            | OccupationContractKind::CumulativeParasian { max_breach_steps } => {
                let is_resetting = matches!(
                    spec.contract_kind,
                    OccupationContractKind::ResettingParisian { .. }
                );
                let gamma_cap = max_breach_steps;
                if gamma_cap > m_steps {
                    // Impossible to accumulate max_breach_steps breaches in m_steps dates.
                    if spec.knock_in {
                        T::zero()
                    } else {
                        let mut theta_van_m = vec![T::zero(); k_basis];
                        for j in 0..k_basis {
                            theta_van_m[j] = theta_breach_m[j] + theta_safe_m[j];
                        }
                        let mut v_van = propagate(&theta_van_m);
                        for step in (1..m_steps).rev() {
                            let theta_v = split_quadrature(step, &v_van, &v_van, T::zero());
                            v_van = propagate(&theta_v);
                        }
                        v_van[n0] + parity
                    }
                } else {
                    let mut theta_van_m = vec![T::zero(); k_basis];
                    for j in 0..k_basis {
                        theta_van_m[j] = theta_breach_m[j] + theta_safe_m[j];
                    }
                    let mut v_van = propagate(&theta_van_m);
                    let v_boundary_m1 = if spec.knock_in {
                        propagate(theta_breach_m)
                    } else {
                        propagate(theta_safe_m)
                    };
                    let zero_vec = vec![T::zero(); k_basis];
                    let mut states: Vec<Vec<T>> = (0..gamma_cap)
                        .map(|c| {
                            if c + 1 == gamma_cap {
                                v_boundary_m1.clone()
                            } else if spec.knock_in {
                                zero_vec.clone()
                            } else {
                                v_van.clone()
                            }
                        })
                        .collect();

                    let weight = |count: usize, remaining: usize| {
                        let triggered =
                            count == gamma_cap || high_breaches && count + remaining >= gamma_cap;
                        if triggered == spec.knock_in {
                            T::one()
                        } else {
                            T::zero()
                        }
                    };
                    for step in (1..m_steps).rev() {
                        let absorbed = if spec.knock_in { &v_van } else { &zero_vec };
                        let mut next_states = Vec::with_capacity(gamma_cap);
                        for c in 0..gamma_cap {
                            let on_breach = if c + 1 == gamma_cap {
                                absorbed
                            } else {
                                &states[c + 1]
                            };
                            let on_safe = if is_resetting { &states[0] } else { &states[c] };
                            let gap = weight(c + 1, m_steps - step)
                                - weight(if is_resetting { 0 } else { c }, m_steps - step);
                            let theta_c = split_quadrature(step, on_breach, on_safe, gap);
                            next_states.push(propagate(&theta_c));
                        }
                        states = next_states;
                        if spec.knock_in && step > 1 {
                            let theta_v = split_quadrature(step, &v_van, &v_van, T::zero());
                            v_van = propagate(&theta_v);
                        }
                    }
                    states[0][n0] + weight(0, m_steps) * parity
                }
            }
        };

        if !price.all_lanes_finite() {
            return Err(LevyProjError::NumericalFailure(
                "non-finite BPROJ option price",
            ));
        }
        Ok(ProjOccupationReport { price, diagnostics })
    })
}

// ============================================================================
// APROJ Arithmetic & Geometric Asian Option Engines (Kirkby 2016)
// ============================================================================

/// Precomputed $5 \times 4$ cubic B-spline evaluations $\varphi^{(3)}(s_q - r)$ at `GL5_UNIT_NODES`
/// for local basis offsets $r \in \{-1, 0, 1, 2\}$.
pub(crate) fn gl5_cubic_basis_weights() -> [[f64; 4]; 5] {
    let mut out = [[0.0_f64; 4]; 5];
    let r_vals = [-1.0_f64, 0.0, 1.0, 2.0];
    for q in 0..5 {
        let s = GL5_UNIT_NODES[q];
        for (r_idx, &r) in r_vals.iter().enumerate() {
            out[q][r_idx] =
                GL5_UNIT_WEIGHTS[q] * eval_primal_bspline::<f64>(s - r, ProjSplineOrder::Cubic);
        }
    }
    out
}

/// Evaluate 5-point Gauss-Legendre cell-quadrature masses $\rho_p = \Delta x \, v_q \tilde{f}(z_{n, q})$
/// and quadrature coordinates $z_{n, q}$ across the full support $n \in -2..=K$ ($5(K + 3)$ nodes).
pub(crate) fn build_gl5_spline_quadrature_nodes_and_masses<T: Real, B: AsRef<[T]>>(
    x_min: T,
    dx: T,
    state_betas: &[B],
    k_basis: usize,
) -> (Vec<T>, Vec<Vec<T>>) {
    let gl_phi = gl5_cubic_basis_weights();
    let n_cells = k_basis + 3; // cells n = -2, -1, 0, ..., K
    let total_pts = 5 * n_cells;
    let mut z_pts = Vec::with_capacity(total_pts);
    for cell_idx in 0..n_cells {
        let n_signed = cell_idx as isize - 2;
        let z_base = x_min + dx * n_signed as f64;
        for &node in &GL5_UNIT_NODES {
            z_pts.push(z_base + dx * node);
        }
    }
    let r_offsets = [-1isize, 0, 1, 2];
    let mut masses = vec![vec![T::zero(); total_pts]; state_betas.len()];
    for (s_idx, betas_ref) in state_betas.iter().enumerate() {
        let betas = betas_ref.as_ref();
        let row = &mut masses[s_idx];
        for cell_idx in 0..n_cells {
            let n_signed = cell_idx as isize - 2;
            let mut local_b = [T::zero(); 4];
            for (r_i, &r_off) in r_offsets.iter().enumerate() {
                let j = n_signed + r_off;
                if j >= 0 && (j as usize) < k_basis {
                    local_b[r_i] = betas[j as usize];
                }
            }
            let base_p = 5 * cell_idx;
            for q in 0..5 {
                let w = &gl_phi[q];
                row[base_p + q] = dx
                    * (local_b[0] * w[0]
                        + local_b[1] * w[1]
                        + local_b[2] * w[2]
                        + local_b[3] * w[3]);
            }
        }
    }
    (z_pts, masses)
}

/// Evaluate phase-shifted log-sum characteristic functions
/// $\widetilde{\phi}_{Y \mid s}(\omega_\ell) = \sum_p \rho_{s, p} \exp(i \omega_\ell (\ln(1 + e^{z_p}) - x_{\text{shift}}))$
/// for $\ell = 0, \dots, N-1$ across all states $s$.
fn evaluate_shifted_logsum_cf<T: Real>(
    z_pts: &[T],
    masses: &[Vec<T>],
    x_shift: T,
    d_omega: T,
    n_fft: usize,
) -> Vec<Vec<(T, T)>> {
    let n_states = masses.len();
    let mut phi = vec![vec![(T::zero(), T::zero()); n_fft]; n_states];
    let mut phases = vec![(T::zero(), T::zero()); n_fft];
    for (p, &z_p) in z_pts.iter().enumerate() {
        let mut max_abs = 0.0_f64;
        let mut has_ad = false;
        for state_mass in masses {
            let m = state_mass[p];
            max_abs = max_abs.max(m.val().abs());
            has_ad |= m.has_nonzero_derivative_lanes();
        }
        if max_abs < 1e-18 && !has_ad {
            continue;
        }
        let y_shifted = softplus(z_p) - x_shift;
        let delta = d_omega * y_shifted;
        let d_cos = delta.cos();
        let d_sin = delta.sin();
        let mut ph_re = T::one();
        let mut ph_im = T::zero();
        for (ell, phase_slot) in phases.iter_mut().enumerate() {
            if ell != 0 {
                if ell % 64 == 0 {
                    let ang = delta * ell as f64;
                    ph_re = ang.cos();
                    ph_im = ang.sin();
                } else {
                    let next_re = ph_re * d_cos - ph_im * d_sin;
                    ph_im = ph_re * d_sin + ph_im * d_cos;
                    ph_re = next_re;
                }
            }
            *phase_slot = (ph_re, ph_im);
        }
        for (phi_s, state_mass) in phi.iter_mut().zip(masses.iter()) {
            let w = state_mass[p];
            if w.val().abs() < 1e-18 && !w.has_nonzero_derivative_lanes() {
                continue;
            }
            for (slot, &(pr, pi)) in phi_s.iter_mut().zip(phases.iter()) {
                slot.0 += w * pr;
                slot.1 += w * pi;
            }
        }
    }
    phi
}

fn validate_asian_spec<T: Real>(spec: &ProjAsianSpec<T>) -> Result<usize, LevyProjError> {
    let k_basis = validate_grid_power(spec.grid_power)?;
    if [
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.expiry,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || spec.spot.val() <= 0.0
        || spec.strike.val() <= 0.0
        || spec.expiry.val() <= 0.0
    {
        return Err(LevyProjError::InvalidInput(
            "Asian spot, strike, and expiry must be finite and strictly positive",
        ));
    }
    if spec.monitoring_dates == 0 || spec.monitoring_dates > 100_000 {
        return Err(LevyProjError::InvalidInput(
            "monitoring_dates must be in 1..=100000",
        ));
    }
    Ok(k_basis)
}

// A fixed floor on log grid width can erase an entire narrow Gaussian payoff.
pub(crate) fn centered_projection_width<T: Real>(
    c1: T,
    c2: T,
    c4: T,
    floor: f64,
) -> Result<T, LevyProjError> {
    let width = cumulant_half_width(c1, c2, c4)?;
    if c4.val() == 0. && c2.val() > 0. {
        Ok(c2.sqrt() * 14.)
    } else {
        Ok(width.max_val(T::from_f64(floor)))
    }
}

// Integrate a bounded put as in Kirkby's APROJ. For Gaussian calls
// E[(S exp(X)-K)+] = E[(S F-K exp(X)/F)+], F = E[exp(X)], by a
// stock-measure shift and reflection. This avoids large-strike cancellation.
pub(crate) struct ProjectedPut<T: Real> {
    scale: T,
    strike: T,
    shift: T,
    pub(crate) parity: T,
}

impl<T: Real> ProjectedPut<T> {
    pub(crate) fn new(
        scale: T,
        strike: T,
        option_type: OptionType,
        expected_exp: T,
        gaussian: bool,
        right_edge: f64,
    ) -> Self {
        let forward = scale * expected_exp;
        if option_type.is_call() && strike.val() > forward.val() {
            if gaussian {
                return Self {
                    scale: strike,
                    strike: forward,
                    shift: expected_exp.ln(),
                    parity: T::zero(),
                };
            }
            if ql_math::scaled_math::log_ratio(strike.val(), scale.val()) > right_edge {
                return Self {
                    scale,
                    strike: T::zero(),
                    shift: T::zero(),
                    parity: T::zero(),
                };
            }
        }
        let parity = if option_type.is_call() {
            forward - strike
        } else {
            T::zero()
        };
        Self {
            scale,
            strike,
            shift: T::zero(),
            parity,
        }
    }

    pub(crate) fn coefficient(&self, x: T, dx: T) -> T {
        if self.strike.val() <= 0. {
            return T::zero();
        }
        bspline_clipped_vanilla_inner_product(
            self.scale,
            self.strike,
            x - self.shift,
            dx,
            OptionType::Put,
            T::from_f64(-8.),
            T::from_f64(8.),
            ProjSplineOrder::Cubic,
        )
    }

    pub(crate) fn integrate(&self, betas: &[T], x_min: T, dx: T) -> T {
        let mut sum = T::zero();
        if self.strike.val() > 0. {
            for (j, &beta) in betas.iter().enumerate() {
                sum += beta * self.coefficient(x_min + dx * j as f64, dx);
            }
        }
        self.parity + dx * sum
    }
}

fn discounted_asian_payoff<T: Real>(
    spec: &ProjAsianSpec<T>,
    payoff: T,
) -> Result<T, LevyProjError> {
    let price = crate::fft::discount(spec.rate, spec.expiry)(payoff);
    if !price.all_lanes_finite() {
        return Err(LevyProjError::NumericalFailure(
            "non-finite projected Asian option price",
        ));
    }
    Ok(price)
}

pub(crate) fn finish_arithmetic_projection<T: Real>(
    betas: &[T],
    x_min: T,
    dx: T,
    spec: &ProjAsianSpec<T>,
    diagnostics: Option<ProjConservationDiagnostics<T>>,
    gaussian: bool,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    let dates = spec.monitoring_dates;
    let carry = (spec.rate - spec.div_yield) * (spec.expiry / dates as f64);
    let mut expected = T::zero();
    for m in 1..=dates {
        expected += (carry * m as f64).exp();
    }
    let (scale, strike) = if spec.include_spot_in_average {
        let scale = spec.spot / (dates + 1) as f64;
        (scale, spec.strike - scale)
    } else {
        (spec.spot / dates as f64, spec.strike)
    };
    let payoff = ProjectedPut::new(
        scale,
        strike,
        spec.option_type,
        expected,
        gaussian && dates == 1,
        x_min.val() + dx.val() * (betas.len() + 1) as f64,
    )
    .integrate(betas, x_min, dx);
    let price = discounted_asian_payoff(spec, payoff)?;
    let diagnostics = diagnostics
        .unwrap_or_else(|| compute_asian_conservation_diagnostics(betas, x_min, dx, expected))
        .checked()?;
    Ok(ProjAsianReport { price, diagnostics })
}

/// Price a discretely monitored arithmetic Asian option under any [`LevyModel`] via Kirkby's
/// (2016) `APROJ` recursion with Benhamou log-sum center shifting and 5-point Gauss-Legendre
/// cubic B-spline quadrature.
pub fn price_aproj_arithmetic_asian<T: Real, M: LevyModel<T>>(
    model: &M,
    spec: &ProjAsianSpec<T>,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_asian_spec(spec)?;
        let comp = validate_levy_model(model)?;
        let m_dates = spec.monitoring_dates;
        let dt = spec.expiry / m_dates as f64;
        let (c1_t, c2_t, c4_t) = model.cumulants(spec.rate, spec.div_yield, spec.expiry);
        let (c1_dt, c2_dt, c4_dt) = model.cumulants(spec.rate, spec.div_yield, dt);
        if c2_dt.val() <= 1e-18 {
            return Err(LevyProjError::InvalidModel(
                "APROJ requires strictly positive variance per monitoring interval",
            ));
        }
        let alpha_t = centered_projection_width(c1_t, c2_t, c4_t, 0.6)?;
        let alpha_dt = centered_projection_width(c1_dt, c2_dt, c4_dt, 0.6)?;
        let alpha = alpha_t.max_val(alpha_dt);
        let drift = spec.rate - spec.div_yield + comp;
        let gaussian = model.gaussian_diffusion_vol().is_some();
        project_independent_asian(
            spec,
            k_basis,
            alpha,
            gaussian,
            |i, d_omega: T, phi: &mut [(T, T)]| {
                if i == m_dates - 1 {
                    for (ell, slot) in phi.iter_mut().enumerate() {
                        let omega = d_omega * ell as f64;
                        let (re, im) = model.pricing_exponent(omega, T::zero());
                        let amp = (re * dt).exp();
                        let ph = (im + omega * drift) * dt;
                        *slot = (amp * ph.cos(), amp * ph.sin());
                    }
                }
                Ok(c1_dt)
            },
        )
    })
}

// The Benhamou recursion starts with the last increment. Earlier intervals
// need their own characteristic functions when volatility is deterministic
// but time-varying.
fn project_independent_asian<T: Real>(
    spec: &ProjAsianSpec<T>,
    k_basis: usize,
    alpha: T,
    gaussian: bool,
    mut increment: impl FnMut(usize, T, &mut [(T, T)]) -> Result<T, LevyProjError>,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    let m_dates = spec.monitoring_dates;
    let dt = spec.expiry / m_dates as f64;
    let dx = (alpha * 2.) / k_basis as f64;
    let half_span = dx * (k_basis as f64 * 0.5);
    let n_fft = 2 * k_basis;
    let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
    let mut phi_dx = vec![(T::zero(), T::zero()); n_fft];
    let mut zeta_weights = Vec::with_capacity(n_fft);
    for ell in 0..n_fft {
        let omega = d_omega * ell as f64;
        let trap_w = if ell == 0 { 0.5 } else { 1. };
        zeta_weights.push(dual_bspline_symbol(omega * dx, ProjSplineOrder::Cubic) * trap_w);
    }
    let mut x_center = increment(m_dates - 1, d_omega, &mut phi_dx)?;
    let mut x_min = x_center - half_span;
    let expected_sum_1 = ((spec.rate - spec.div_yield) * dt).exp();
    let (mut betas, diagnostics) =
        project_from_cf_samples(&phi_dx, x_min, dx, ProjSplineOrder::Cubic, expected_sum_1)?;

    let c_prefactor = T::one() / (dx * k_basis as f64);
    for i in (0..m_dates - 1).rev() {
        let next_center = increment(i, d_omega, &mut phi_dx)? + softplus(x_center);
        let next_x_min = next_center - half_span;
        let state_slice = [betas];
        let (z_pts, masses) =
            build_gl5_spline_quadrature_nodes_and_masses(x_min, dx, &state_slice, k_basis);
        // Evaluate exp(-i * omega * (next_x_min - 0)) * phi_{Y_{m-1}}(omega) directly without phase cancellation:
        let phi_y_shifted = evaluate_shifted_logsum_cf(&z_pts, &masses, next_x_min, d_omega, n_fft);
        let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
        for ell in 0..n_fft {
            let prod = Cx::new(phi_dx[ell].0, phi_dx[ell].1)
                .mul(Cx::new(phi_y_shifted[0][ell].0, phi_y_shifted[0][ell].1))
                .scale(zeta_weights[ell]);
            // Note phi_y_shifted already includes exp(-i * omega * next_x_min).
            fft_buf[ell] = (prod.re, prod.im);
        }
        radix2_fft_in_place(&mut fft_buf, false);
        betas = fft_buf
            .iter()
            .take(k_basis)
            .map(|&(re, _)| re * c_prefactor)
            .collect();
        x_center = next_center;
        x_min = next_x_min;
    }

    finish_arithmetic_projection(
        &betas,
        x_min,
        dx,
        spec,
        (m_dates == 1).then_some(diagnostics),
        gaussian,
    )
}

fn compute_asian_conservation_diagnostics<T: Real>(
    betas: &[T],
    x_min: T,
    dx: T,
    exact_e_sum: T,
) -> ProjConservationDiagnostics<T> {
    let mut mass_sum = T::zero();
    let mut exp_sum = T::zero();
    for (j, &b_j) in betas.iter().enumerate() {
        let z_j = x_min + dx * j as f64;
        mass_sum += b_j;
        if z_j.val() <= 680.0 {
            exp_sum += b_j * z_j.exp();
        }
    }
    let prob_mass_error = (dx * mass_sum - T::one()).abs();
    let proj_e_sum = dx * bspline_exp_moment(dx, ProjSplineOrder::Cubic) * exp_sum;
    let martingale_mean_error = (proj_e_sum / exact_e_sum - T::one()).abs();
    ProjConservationDiagnostics {
        prob_mass_error,
        martingale_mean_error,
        grid_spacing: dx,
        basis_size: betas.len(),
    }
}

/// Price the exact discrete-monitoring **geometric** Asian counterpart under any [`LevyModel`]
/// via `PROJ` projection of $\ln(G_T / S_0) = \sum_{m=1}^M w_m R_m$.
pub fn price_proj_geometric_asian<T: Real, M: LevyModel<T>>(
    model: &M,
    spec: &ProjAsianSpec<T>,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_asian_spec(spec)?;
        let comp = validate_levy_model(model)?;
        let m_dates = spec.monitoring_dates;
        let dt = spec.expiry / m_dates as f64;
        let denom = if spec.include_spot_in_average {
            (m_dates + 1) as f64
        } else {
            m_dates as f64
        };
        let (c1_dt, c2_dt, c4_dt) = model.cumulants(spec.rate, spec.div_yield, dt);
        if !c1_dt.all_lanes_finite() || !c2_dt.all_lanes_finite() || !c4_dt.all_lanes_finite() {
            return Err(LevyProjError::InvalidModel("invalid Levy cumulants"));
        }
        if c2_dt.val() <= 1e-18 {
            return Err(LevyProjError::InvalidModel(
                "geometric Asian PROJ requires positive variance",
            ));
        }
        let mut w1_sum = 0.0_f64;
        let mut w2_sum = 0.0_f64;
        let mut w4_sum = 0.0_f64;
        for m in 1..=m_dates {
            let w = (m_dates + 1 - m) as f64 / denom;
            w1_sum += w;
            w2_sum += w * w;
            w4_sum += w * w * w * w;
        }
        let c1_g = c1_dt * w1_sum;
        let c2_g = c2_dt * w2_sum;
        let c4_g = c4_dt * w4_sum;
        let alpha = centered_projection_width(c1_g, c2_g, c4_g, 0.4)?;
        let dx = (alpha * 2.0) / k_basis as f64;
        let x_min = c1_g - dx * (k_basis as f64 * 0.5);
        let n_fft = 2 * k_basis;
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
        let drift = spec.rate - spec.div_yield + comp;

        let mut cf_samples = Vec::with_capacity(n_fft);
        for ell in 0..n_fft {
            let omega = d_omega * ell as f64;
            let mut sum_re = T::zero();
            let mut sum_im = T::zero();
            for m in 1..=m_dates {
                let w_omega = omega * ((m_dates + 1 - m) as f64 / denom);
                let (re_psi, im_psi) = model.pricing_exponent(w_omega, T::zero());
                sum_re += re_psi * dt;
                sum_im += (im_psi + w_omega * drift) * dt;
            }
            let amp = sum_re.exp();
            cf_samples.push((amp * sum_im.cos(), amp * sum_im.sin()));
        }
        // Exact E[exp(ln(G_T/S_0))] evaluated from characteristic exponent at u = -i:
        let mut log_e_g = T::zero();
        for m in 1..=m_dates {
            let beta_m = T::from_f64((m_dates + 1 - m) as f64 / denom);
            let (re_shift, _) = model.pricing_exponent(T::zero(), beta_m);
            log_e_g += (drift * beta_m + re_shift) * dt;
        }
        let expected_exp_g = log_e_g.exp();
        let (betas, diagnostics) = project_from_cf_samples(
            &cf_samples,
            x_min,
            dx,
            ProjSplineOrder::Cubic,
            expected_exp_g,
        )?;

        let payoff = ProjectedPut::new(
            spec.spot,
            spec.strike,
            spec.option_type,
            expected_exp_g,
            model.gaussian_diffusion_vol().is_some(),
            x_min.val() + dx.val() * (betas.len() + 1) as f64,
        )
        .integrate(&betas, x_min, dx);
        let price = discounted_asian_payoff(spec, payoff)?;
        Ok(ProjAsianReport { price, diagnostics })
    })
}

// ============================================================================
// CTMC-PROJ Heston & Bates Jump-SV Arithmetic Asian Engine (Kirkby and Nguyen 2020)
// ============================================================================

enum SvJumpLevy<T: Real> {
    None,
    Merton(MertonJumpDiffusion<T>),
    Kou(KouJumpDiffusion<T>),
}

impl<T: Real> SvJumpComponent<T> {
    fn as_levy(&self) -> SvJumpLevy<T> {
        match *self {
            Self::None => SvJumpLevy::None,
            Self::Merton {
                lambda_j,
                mu_j,
                delta_j,
            } => SvJumpLevy::Merton(MertonJumpDiffusion {
                sigma: T::zero(),
                lambda_j,
                mu_j,
                delta_j,
            }),
            Self::Kou {
                lambda_j,
                p_up,
                eta1,
                eta2,
            } => SvJumpLevy::Kou(KouJumpDiffusion {
                sigma: T::zero(),
                lambda_j,
                p_up,
                eta1,
                eta2,
            }),
        }
    }
}

fn levy_jump_moments<T: Real, M: LevyModel<T>>(model: &M) -> (T, T, T, T) {
    let comp = model.pricing_compensator();
    let (c1, c2, c4) = model.cumulants(T::zero(), T::zero(), T::one());
    (comp, c1, c2, c4)
}

fn validate_sv_params<T: Real>(
    sv: &CtmcSvHestonBatesParams<T>,
) -> Result<SvJumpLevy<T>, LevyProjError> {
    if [sv.v0, sv.kappa, sv.theta, sv.xi, sv.rho]
        .iter()
        .any(|x| !x.all_lanes_finite())
    {
        return Err(LevyProjError::InvalidModel(
            "CTMC-PROJ SV parameters must be finite",
        ));
    }
    if sv.v0.val() <= 0.0
        || sv.kappa.val() <= 0.0
        || sv.theta.val() <= 0.0
        || sv.xi.val() < 0.0
        || sv.rho.val() <= -1.0
        || sv.rho.val() >= 1.0
    {
        return Err(LevyProjError::InvalidModel(
            "CTMC-PROJ requires v0 > 0, kappa > 0, theta > 0, xi >= 0, and |rho| < 1",
        ));
    }
    if !(5..=256).contains(&sv.variance_states) {
        return Err(LevyProjError::InvalidInput(
            "variance_states must be in 5..=256",
        ));
    }
    let jump_levy = sv.jumps.as_levy();
    match &jump_levy {
        SvJumpLevy::None => {}
        SvJumpLevy::Merton(m) => m
            .validate_martingale_domain()
            .map_err(|_| LevyProjError::InvalidModel("invalid Bates Merton jump parameters"))?,
        SvJumpLevy::Kou(k) => k.validate_martingale_domain().map_err(|_| {
            LevyProjError::InvalidModel(
                "invalid Bates Kou jump parameters (requires eta1 > 1, eta2 > 0, 0 <= p <= 1)",
            )
        })?,
    }
    Ok(jump_levy)
}

fn sv_jump_compensator_and_cumulants<T: Real>(jumps: &SvJumpLevy<T>) -> (T, T, T, T) {
    match jumps {
        SvJumpLevy::None => (T::zero(), T::zero(), T::zero(), T::zero()),
        SvJumpLevy::Merton(m) => levy_jump_moments(m),
        SvJumpLevy::Kou(k) => levy_jump_moments(k),
    }
}

fn sv_jump_char_exponent<T: Real>(jumps: &SvJumpLevy<T>, u: T) -> (T, T) {
    match jumps {
        SvJumpLevy::None => (T::zero(), T::zero()),
        SvJumpLevy::Merton(m) => m.pricing_exponent(u, T::zero()),
        SvJumpLevy::Kou(k) => k.pricing_exponent(u, T::zero()),
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CirCtmcFloorMode {
    /// Quadratic drift floor away from the zero-drift central state.
    CenteredQuadratic,
    /// Smooth double-max variance floor `max(sig2, hp*mu, -hm*mu)` with local Péclet scale.
    SmoothMax,
}

/// Construct Kirkby's non-uniform `sinh` CIR variance grid snapped so `v_grid[s0] == v0`
/// identically in `T: Real`, together with the conservative Lo-Skindilias $M$-matrix $\mathbf{Q}$
/// and zero-row-sum cross-derivative stencil `corr_dv` scaled by `corr_scale`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_cir_sinh_ctmc_operators<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    xi: T,
    corr_scale: T,
    expiry: T,
    variance_states: usize,
    floor_mode: CirCtmcFloorMode,
) -> (Vec<T>, usize, Vec<T>, Vec<T>) {
    let m0 = variance_states;
    let v_mid = (v0 + theta) * 0.5;
    let dv = v0 - theta;
    // Globally C^infinity analytic gap & floor with O(v_mid) analyticity radius:
    let reg_gap = (dv * dv + v_mid * v_mid).sqrt();
    let v_hi_ref = v_mid + reg_gap * 0.25;
    let spread = xi * (v_hi_ref * expiry).sqrt() + reg_gap * 0.5;
    let floor_v = (v0 * theta / v_mid) * 0.02;
    let cand_min = v_mid - spread * 3.0;
    let min_diff = cand_min - floor_v;
    let v_min = (cand_min + floor_v + (min_diff * min_diff + floor_v * floor_v).sqrt()) * 0.5;
    let v_max = v_hi_ref + spread * 4.0;
    let c_sinh = (v_max - v_min) * 0.35;
    let d1 = asinh_smooth((v_min - v0) / c_sinh);
    let d2 = asinh_smooth((v_max - v0) / c_sinh);
    let s0 = (m0 / 2).clamp(1, m0 - 2);

    let mut v_grid = Vec::with_capacity(m0);
    for s in 0..m0 {
        if s == s0 {
            v_grid.push(v0);
        } else if s < s0 {
            let u = d1 * ((s0 - s) as f64 / s0 as f64);
            v_grid.push(v0 + c_sinh * u.sinh());
        } else {
            let u = d2 * ((s - s0) as f64 / (m0 - 1 - s0) as f64);
            v_grid.push(v0 + c_sinh * u.sinh());
        }
    }

    let mut q = vec![T::zero(); m0 * m0];
    // Left boundary s = 0 (reflecting/upwind inward drift mu_0 = kappa * (theta - v_0) > 0):
    let mu_0 = kappa * (theta - v_grid[0]);
    if mu_0.val() > 0.0 {
        let q01 = mu_0 / (v_grid[1] - v_grid[0]);
        q[1] = q01;
        q[0] = -q01;
    }
    // Right boundary s = m0 - 1 (inward drift mu_{m0-1} = kappa * (theta - v_{m0-1}) < 0):
    let last = m0 - 1;
    let mu_last = kappa * (theta - v_grid[last]);
    if mu_last.val() < 0.0 {
        let q_in = (-mu_last) / (v_grid[last] - v_grid[last - 1]);
        q[last * m0 + last - 1] = q_in;
        q[last * m0 + last] = -q_in;
    }
    // Interior C^infinity smooth Lo-Skindilias conservative rows: exact CIR first moment at every
    // state, strictly nonnegative off-diagonals, and zero Péclet-regime switching kinks for Dual2.
    let xi2 = xi * xi;
    for s in 1..last {
        let h_minus = v_grid[s] - v_grid[s - 1];
        let h_plus = v_grid[s + 1] - v_grid[s];
        let h_sum = h_minus + h_plus;
        let mu = kappa * (theta - v_grid[s]);
        let sig2 = xi2 * v_grid[s];
        let pm = h_plus * mu;
        let mm = h_minus * mu;
        let sig2_eff = match floor_mode {
            // The normalized process starts at the drift equilibrium.
            // Exact zero here prevents adding variance even when xi=0.
            CirCtmcFloorMode::CenteredQuadratic if s == s0 => sig2,
            CirCtmcFloorMode::CenteredQuadratic => {
                (sig2 + (sig2 * sig2 + (pm * pm + mm * mm) * 4.0 + T::from_f64(1e-20)).sqrt()) * 0.5
            }
            CirCtmcFloorMode::SmoothMax => {
                let eps = (sig2 + v_mid * v_mid * 1e-4) * 1e-3 + T::from_f64(1e-14);
                let d_req = pm + mm;
                let req = (pm - mm + (d_req * d_req + eps * eps).sqrt()) * 0.5;
                let d_eff = sig2 - req;
                (sig2 + req + (d_eff * d_eff + eps * eps).sqrt()) * 0.5
            }
        };
        let q_down = (sig2_eff - pm) / (h_minus * h_sum);
        let q_up = (sig2_eff + mm) / (h_plus * h_sum);
        q[s * m0 + (s - 1)] = q_down;
        q[s * m0 + (s + 1)] = q_up;
        q[s * m0 + s] = -(q_down + q_up);
    }

    let mut corr_dv = vec![T::zero(); m0 * m0];
    let c0 = corr_scale * v_grid[0] / (v_grid[1] - v_grid[0]);
    corr_dv[0] = -c0;
    corr_dv[1] = c0;
    let c_last = corr_scale * v_grid[last] / (v_grid[last] - v_grid[last - 1]);
    corr_dv[last * m0 + last - 1] = -c_last;
    corr_dv[last * m0 + last] = c_last;
    for s in 1..last {
        let hm = v_grid[s] - v_grid[s - 1];
        let hp = v_grid[s + 1] - v_grid[s];
        let hsum = hm + hp;
        let scale = corr_scale * v_grid[s];
        let d_lo = -scale * hp / (hm * hsum);
        let d_hi = scale * hm / (hp * hsum);
        corr_dv[s * m0 + (s - 1)] = d_lo;
        corr_dv[s * m0 + (s + 1)] = d_hi;
        corr_dv[s * m0 + s] = -(d_lo + d_hi);
    }
    (v_grid, s0, q, corr_dv)
}

// A fixed log-width floor would produce a price jump at xi=0 for
// narrow diffusions. Size the SV grid in standard-deviation units.
pub(crate) fn sv_projection_width<T: Real>(
    center: T,
    variance: T,
    c4: T,
) -> Result<T, LevyProjError> {
    if variance.val() <= 0. || !variance.all_lanes_finite() {
        return Err(LevyProjError::InvalidModel("invalid integrated variance"));
    }
    let kurtosis = c4 / variance / variance;
    Ok(cumulant_half_width(center, T::one(), kurtosis)? * variance.sqrt())
}

// With xi=0 each interval has deterministic integrated variance. No
// variance-state discretization is needed, including under jump overlays.
fn deterministic_asian<T: Real>(
    sv: &CtmcSvHestonBatesParams<T>,
    spec: &ProjAsianSpec<T>,
    jumps: &SvJumpLevy<T>,
    k_basis: usize,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    use ql_math::ou_moments::mean_reverting_average;
    let (omega, c1, var, c4) = sv_jump_compensator_and_cumulants(jumps);
    let t = spec.expiry;
    let dt = t / spec.monitoring_dates as f64;
    let carry = spec.rate - spec.div_yield;
    let avg = mean_reverting_average(sv.v0, sv.theta, sv.kappa * t);
    let alpha = sv_projection_width((carry + c1 - avg * 0.5) * t, (avg + var) * t, c4 * t)?;
    let drift = carry + omega;
    let gaussian = match jumps {
        SvJumpLevy::None => true,
        SvJumpLevy::Merton(m) => m.gaussian_diffusion_vol().is_some(),
        SvJumpLevy::Kou(k) => k.gaussian_diffusion_vol().is_some(),
    };
    project_independent_asian(spec, k_basis, alpha, gaussian, |i, d_omega, phi| {
        let elapsed = sv.kappa * dt * i as f64;
        let initial = sv.v0 * (-elapsed).exp() - sv.theta * (-elapsed).exp_m1();
        let v = mean_reverting_average(initial, sv.theta, sv.kappa * dt);
        for (ell, slot) in phi.iter_mut().enumerate() {
            let u = d_omega * ell as f64;
            let (re, im) = sv_jump_char_exponent(jumps, u);
            let amp = ((re - u * (u * v) * 0.5) * dt).exp();
            let phase = (im + u * (drift - v * 0.5)) * dt;
            *slot = (amp * phase.cos(), amp * phase.sin());
        }
        Ok((carry + c1 - v * 0.5) * dt)
    })
}

// A single observation needs only the terminal law. Reuse the affine
// transform to retain leverage risk even as volatility of variance vanishes.
fn single_fixing_sv<T: Real>(
    sv: &CtmcSvHestonBatesParams<T>,
    spec: &ProjAsianSpec<T>,
    jumps: &SvJumpLevy<T>,
    k_basis: usize,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    let heston = crate::TimeChangedLevy::heston(sv.v0, sv.kappa, sv.theta, sv.xi, sv.rho);
    let t = spec.expiry;
    let (a, b, _, d) = heston
        .cumulants(spec.rate, spec.div_yield, t)
        .map_err(|_| LevyProjError::NumericalFailure("invalid Heston cumulants"))?;
    let (omega, c1, var, c4) = sv_jump_compensator_and_cumulants(jumps);
    let center = a + c1 * t;
    let alpha = sv_projection_width(center, b + var * t, d + c4 * t)?;
    let drift = spec.rate - spec.div_yield + omega;
    project_independent_asian(spec, k_basis, alpha, false, |_, d_omega, phi| {
        for (ell, slot) in phi.iter_mut().enumerate() {
            let u = d_omega * ell as f64;
            let (a, b) = heston
                .riccati_ab_shifted_unchecked(u, T::zero(), t, T::zero())
                .map_err(|_| LevyProjError::NumericalFailure("invalid Heston transform"))?;
            let (re, im) = sv_jump_char_exponent(jumps, u);
            let jump = Cx::new(re, im + u * drift).scale(t);
            let z = a.add(b.scale(sv.v0)).add(jump).exp();
            *slot = (z.re, z.im);
        }
        Ok(center)
    })
}

/// Price a discretely monitored arithmetic Asian option under Heston or Bates.
/// One fixing uses the terminal characteristic function. At zero volatility of
/// variance, integrate the deterministic variance for each fixing interval.
/// Multiple stochastic fixings and their leverage sensitivities use `CTMC-PROJ`.
pub fn price_ctmc_proj_sv_arithmetic_asian<T: Real>(
    sv: &CtmcSvHestonBatesParams<T>,
    spec: &ProjAsianSpec<T>,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_asian_spec(spec)?;
        let jump_levy = validate_sv_params(sv)?;

        let report = if sv.xi.val() == 0. && !sv.xi.has_nonzero_derivative_lanes() {
            deterministic_asian(sv, spec, &jump_levy, k_basis)?
        } else if spec.monitoring_dates == 1 {
            single_fixing_sv(sv, spec, &jump_levy, k_basis)?
        } else {
            ctmc_asian(sv, spec, &jump_levy, k_basis)?
        };
        if report.price.val() < 0. {
            return Err(LevyProjError::NumericalFailure(
                "negative CTMC-PROJ price at requested resolution",
            ));
        }
        Ok(report)
    })
}

fn ctmc_asian<T: Real>(
    sv: &CtmcSvHestonBatesParams<T>,
    spec: &ProjAsianSpec<T>,
    jump_levy: &SvJumpLevy<T>,
    k_basis: usize,
) -> Result<ProjAsianReport<T>, LevyProjError> {
    let m_dates = spec.monitoring_dates;
    let dt = spec.expiry / m_dates as f64;
    let (omega_j, c1_j, var_j, c4_j) = sv_jump_compensator_and_cumulants(jump_levy);

    use ql_math::ou_moments::mean_reverting_average;
    let avg_v_t = mean_reverting_average(sv.v0, sv.theta, sv.kappa * spec.expiry);
    let drift = spec.rate - spec.div_yield + c1_j;
    let heston = crate::TimeChangedLevy::heston(sv.v0, sv.kappa, sv.theta, sv.xi, sv.rho);
    let (a, b, _, d) = heston
        .cumulants(spec.rate, spec.div_yield, spec.expiry)
        .map_err(|_| LevyProjError::NumericalFailure("invalid Heston cumulants"))?;
    let alpha = sv_projection_width(
        a + c1_j * spec.expiry,
        b + var_j * spec.expiry,
        d + c4_j * spec.expiry,
    )?;
    let dx = (alpha * 2.0) / k_basis as f64;
    let half_span = dx * (k_basis as f64 * 0.5);

    // With m(t) = E[V_t], Z_t = V_t/m(t) starts at one and has drift
    // kappa * theta * (1-Z) / m and variance rate xi^2 * Z / m. Thus
    // all fixing intervals share one conservative generator in scaled
    // variance time. The cross rate remains rho * xi * Z.
    let gap = sv.v0 - sv.theta;
    let flat = gap.val() == 0. && !gap.has_nonzero_derivative_lanes();
    let (v_grid, s0, q_mat, corr_dv) = build_cir_sinh_ctmc_operators(
        T::one(),
        sv.kappa * sv.theta / avg_v_t,
        T::one(),
        sv.xi / avg_v_t.sqrt(),
        sv.rho * sv.xi,
        spec.expiry,
        sv.variance_states,
        CirCtmcFloorMode::CenteredQuadratic,
    );
    let m0 = sv.variance_states;
    let n_fft = 2 * k_basis;
    let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
    let zeta_weights: Vec<T> = (0..n_fft)
        .map(|ell| {
            let w = if ell == 0 { 0.5 } else { 1. };
            dual_bspline_symbol(d_omega * ell as f64 * dx, ProjSplineOrder::Cubic) * w
        })
        .collect();
    let transition = |index: usize, mats: &mut Vec<Vec<Cx<T>>>| -> Result<T, LevyProjError> {
        let x = sv.kappa * dt;
        let t0 = x * index as f64;
        let initial = sv.v0 * (-t0).exp() - sv.theta * (-t0).exp_m1();
        let avg = mean_reverting_average(initial, sv.theta, x);
        let split = if flat {
            None
        } else {
            // The interval clock is avg_v_t * integral 1/m(t) dt.
            let clock = if x.val() < 0.5 {
                use ql_math::ou_moments::{decay_ratio, log_ratio};
                let y = sv.theta / initial * x.exp_m1();
                avg_v_t / initial * dt * decay_ratio(-x) * log_ratio(y)
            } else {
                let log =
                    ql_math::scaled_math::log_ratio(sv.theta, initial) + x + (-(-x).exp_m1()).ln();
                avg_v_t / sv.theta * (softplus(log) / sv.kappa)
            };
            let at = |f: f64| initial * (-x * f).exp() - sv.theta * (-x * f).exp_m1();
            // The two Magnus stages integrate a rate f as h*mean(f)/2
            // minus/plus h^2*f'(mid)/6. Splitting by the ratio of positive
            // rates at 1/6 and 5/6 gives these weights through order three.
            let a = at(1. / 6.);
            let b = at(5. / 6.);
            Some((a / (a + b), b / (a + b), clock))
        };
        mats.clear();
        let min = v_grid[0] * avg;
        for ell in 0..n_fft {
            let u = d_omega * ell as f64;
            let (re, im) = sv_jump_char_exponent(jump_levy, u);
            let diffusion = Cx::new(-u * u * 0.5, -u * 0.5);
            let baseline = diffusion
                .scale(min)
                .add(Cx::new(re, im + u * (spec.rate - spec.div_yield + omega_j)))
                .scale(dt)
                .exp();
            let stage = |var: T, ds: T, h: T| {
                let mut generator = vec![Cx::zero(); m0 * m0];
                for r in 0..m0 {
                    for c in 0..m0 {
                        let k = r * m0 + c;
                        generator[k] = Cx::new(q_mat[k] * ds, corr_dv[k] * (u * h));
                    }
                    let delta = diffusion.scale((v_grid[r] - v_grid[0]) * var);
                    let j = r * m0 + r;
                    generator[j] = generator[j].add(delta);
                }
                cplx_mat_exp(&generator, m0)
            };
            let mut p = if let Some((a, b, clock)) = split {
                let half = dt * 0.5;
                let early = stage(avg * dt * a, clock * b, half)?;
                let late = stage(avg * dt * b, clock * a, half)?;
                cplx_mat_mul(&early, &late, m0)
            } else {
                stage(avg * dt, dt, dt)?
            };
            for e in &mut p {
                *e = e.mul(baseline);
            }
            mats.push(p);
        }
        Ok((drift - avg * 0.5) * dt)
    };
    let mut p_mats = Vec::with_capacity(n_fft);
    let mut c1_dt = transition(m_dates - 1, &mut p_mats)?;

    // Step m = 1 (backward from t_M to t_{M-1}): phi_{W_{M-1} | s}(omega) = sum_{s'} P_{s, s'}(omega).
    let mut x_center = c1_dt;
    let mut x_min = x_center - half_span;
    let c_prefactor = T::one() / (dx * k_basis as f64);
    let mut state_betas = Vec::with_capacity(m0);

    for s in 0..m0 {
        let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
        for ell in 0..n_fft {
            let p_ell = &p_mats[ell];
            let mut row_sum = Cx::zero();
            for c in 0..m0 {
                row_sum = row_sum.add(p_ell[s * m0 + c]);
            }
            let omega = d_omega * ell as f64;
            let ph = -x_min * omega;
            let shift = Cx::new(ph.cos(), ph.sin());
            let val = row_sum.mul(shift).scale(zeta_weights[ell]);
            fft_buf[ell] = (val.re, val.im);
        }
        radix2_fft_in_place(&mut fft_buf, false);
        state_betas.push(
            fft_buf
                .iter()
                .take(k_basis)
                .map(|&(re, _)| re * c_prefactor)
                .collect::<Vec<T>>(),
        );
    }

    let mut final_betas_s0 = Vec::new();
    for m in 2..=m_dates {
        if !flat {
            c1_dt = transition(m_dates - m, &mut p_mats)?;
        }
        let next_center = c1_dt + softplus(x_center);
        let next_x_min = next_center - half_span;
        let (z_pts, masses) =
            build_gl5_spline_quadrature_nodes_and_masses(x_min, dx, &state_betas, k_basis);
        let phi_y_shifted = evaluate_shifted_logsum_cf(&z_pts, &masses, next_x_min, d_omega, n_fft);

        if m == m_dates {
            let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
            for ell in 0..n_fft {
                let p_ell = &p_mats[ell];
                let mut acc = Cx::zero();
                for c in 0..m0 {
                    let py = phi_y_shifted[c][ell];
                    acc = acc.add(p_ell[s0 * m0 + c].mul(Cx::new(py.0, py.1)));
                }
                let val = acc.scale(zeta_weights[ell]);
                fft_buf[ell] = (val.re, val.im);
            }
            radix2_fft_in_place(&mut fft_buf, false);
            final_betas_s0 = fft_buf
                .iter()
                .take(k_basis)
                .map(|&(re, _)| re * c_prefactor)
                .collect();
        } else {
            let mut next_state_betas = Vec::with_capacity(m0);
            for s in 0..m0 {
                let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
                for ell in 0..n_fft {
                    let p_ell = &p_mats[ell];
                    let mut acc = Cx::zero();
                    for c in 0..m0 {
                        let py = phi_y_shifted[c][ell];
                        acc = acc.add(p_ell[s * m0 + c].mul(Cx::new(py.0, py.1)));
                    }
                    let val = acc.scale(zeta_weights[ell]);
                    fft_buf[ell] = (val.re, val.im);
                }
                radix2_fft_in_place(&mut fft_buf, false);
                next_state_betas.push(
                    fft_buf
                        .iter()
                        .take(k_basis)
                        .map(|&(re, _)| re * c_prefactor)
                        .collect::<Vec<T>>(),
                );
            }
            state_betas = next_state_betas;
        }
        x_center = next_center;
        x_min = next_x_min;
    }

    finish_arithmetic_projection(&final_betas_s0, x_min, dx, spec, None, false)
}
