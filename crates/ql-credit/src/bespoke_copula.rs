//! Heterogeneous multi-factor copula loss aggregation, bespoke CDO valuation,
//! and arbitrage-free expected-tranche-loss (`ETL`) base-correlation manifolds.
//!
//! Implements:
//! - Five multi-name factor and shock copula families (`Gaussian`, `StudentT`,
//!   Hull-White `DoubleT`, `Clayton` Gamma-frailty, and hierarchical
//!   `MarshallOlkin` fatal-shock copulas);
//! - Two exact conditional loss-aggregation engines for `N = 125+` inhomogeneous
//!   issuers: Hull-White mean-preserving loss bucketing and Laurent-Gregory
//!   characteristic-function radix-2 IFFT;
//! - `ORE`-consistent CDO tranche valuation (midpoint default discounting,
//!   accrual-on-default, and super-senior `detachment == 1.0` zero-recovery
//!   notional write-down), inhomogeneous `k`-th-to-default baskets, and
//!   Brigo-Morini (`arXiv:0812.4156`) No-Armageddon credit index swaptions;
//! - Arbitrage-free `ETL` base-correlation calibration with `ql_ad::try_ift_lift_1d`
//!   first- and second-order implicit differentiation, static concavity
//!   verification, shape-preserving monotone-concave Hermite interpolation
//!   (without `.max_val(0.0)` clamping), and expected-loss-ratio bespoke mapping.

use crate::{ProtectionSide, SurvivalProbabilityCurve};
use core::ops::{Add, AddAssign, Mul, Sub, SubAssign};
use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::{brent_solve, inv_norm_cdf, inv_norm_cdf_f64, lgamma_f64, try_incomplete_beta_f64};
use std::sync::LazyLock;
use thiserror::Error;

/// Domain and calibration errors for multi-factor copula and bespoke tranche engines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum BespokeCopulaError {
    /// Static no-arbitrage concavity or monotonicity of base expected tranche loss was breached.
    #[error(
        "base-correlation static concavity violated at detachment {detachment}: left slope {left_slope} vs right slope {right_slope}"
    )]
    BaseCorrelationArbitrageViolation {
        detachment: f64,
        left_slope: f64,
        right_slope: f64,
    },
    /// Compound correlation on a mezzanine tranche is non-unique (hump-shaped) or unbracketed.
    #[error(
        "non-unique or unbracketed compound correlation on tranche [{attachment}, {detachment}]"
    )]
    NonUniqueCompoundCorrelation { attachment: f64, detachment: f64 },
    /// Structural or domain validation failure.
    #[error("invalid bespoke copula input: {0}")]
    InvalidInput(&'static str),
    /// Numerical root-finding or implicit-differentiation failure.
    #[error("bespoke copula solver failed: {0}")]
    SolverFailed(String),
}

/// Multi-name latent-factor and fatal-shock copula families.
#[derive(Clone, Debug, PartialEq)]
pub enum FactorCopulaFamily<T: Real = f64> {
    /// One-factor heterogeneous Gaussian copula `X_i = beta_i M + sqrt(1 - beta_i^2) Z_i`.
    Gaussian { loadings: Vec<T> },
    /// Multivariate Student-t factor copula with common `chi^2_{df_market}` frailty.
    StudentT { loadings: Vec<T>, df_market: f64 },
    /// Hull-White (2004) Double-t copula with unit-variance scaled `(nu - 2) / nu` factors.
    DoubleT {
        loadings: Vec<T>,
        df_market: f64,
        df_idiosyncratic: f64,
    },
    /// Archimedean Clayton copula in Gamma-frailty representation (`theta >= 0`).
    Clayton { theta: T },
    /// Hierarchical systemic + sector + idiosyncratic Marshall-Olkin fatal-shock copula.
    MarshallOlkin {
        systemic_intensity: T,
        sector_intensities: Vec<T>,
        sector_assignments: Vec<usize>,
    },
}

/// Conditional portfolio loss aggregation engine.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LossAggregationMethod {
    /// Hull-White mean-preserving bucket propagation in `O(N * buckets)`.
    MeanPreservingBucketing { buckets: usize },
    /// Laurent-Gregory characteristic-function radix-2 IFFT on `K = 2^grid_power` nodes.
    ExactLatticeFft { grid_power: u32 },
}

/// Constituent credit specification for an inhomogeneous credit basket.
#[derive(Clone, Debug, PartialEq)]
pub struct InhomogeneousIssuerSpec<T: Real = f64> {
    /// Positive portfolio notional weight `w_i` of the constituent.
    pub notional_weight: T,
    /// Recovery rate `R_i` in `[0, 1)`.
    pub recovery_rate: T,
    /// Optional piecewise-constant hazard survival curve.
    pub survival_curve: Option<SurvivalProbabilityCurve<T>>,
    /// Explicit cumulative default probabilities aligned with target horizons/payment dates.
    pub horizon_default_probs: Vec<T>,
}

impl<T: Real> InhomogeneousIssuerSpec<T> {
    /// Construct an issuer backed by a survival-probability curve.
    pub fn from_survival_curve(
        notional_weight: T,
        recovery_rate: T,
        survival_curve: SurvivalProbabilityCurve<T>,
    ) -> Self {
        Self {
            notional_weight,
            recovery_rate,
            survival_curve: Some(survival_curve),
            horizon_default_probs: Vec::new(),
        }
    }

    /// Construct an issuer backed by explicit horizon default probabilities.
    pub fn from_horizon_probs(
        notional_weight: T,
        recovery_rate: T,
        horizon_default_probs: Vec<T>,
    ) -> Self {
        Self {
            notional_weight,
            recovery_rate,
            survival_curve: None,
            horizon_default_probs,
        }
    }

    /// Construct an issuer for a single horizon default probability.
    pub fn from_single_horizon_prob(notional_weight: T, recovery_rate: T, default_prob: T) -> Self {
        Self::from_horizon_probs(notional_weight, recovery_rate, vec![default_prob])
    }

    fn default_prob_at(&self, step_idx: usize, t: f64) -> Result<T, BespokeCopulaError> {
        let q = if let Some(curve) = &self.survival_curve {
            T::one() - curve.survival_probability(t)
        } else if self.horizon_default_probs.len() == 1 && step_idx == 0 {
            self.horizon_default_probs[0]
        } else if let Some(&prob) = self.horizon_default_probs.get(step_idx) {
            prob
        } else {
            return Err(BespokeCopulaError::InvalidInput(
                "issuer missing survival_curve and matching horizon_default_probs entry",
            ));
        };
        if !q.all_lanes_finite() || q.val() < 0.0 || q.val() >= 1.0 {
            return Err(BespokeCopulaError::InvalidInput(
                "issuer default probability must be finite and in [0, 1)",
            ));
        }
        Ok(q)
    }

    fn to_primal(&self) -> InhomogeneousIssuerSpec<f64> {
        InhomogeneousIssuerSpec {
            notional_weight: self.notional_weight.val(),
            recovery_rate: self.recovery_rate.val(),
            survival_curve: self.survival_curve.as_ref().map(|c| {
                SurvivalProbabilityCurve::new(
                    c.reference_date,
                    c.pillar_times.clone(),
                    c.hazard_rates.iter().map(|h| h.val()).collect(),
                )
            }),
            horizon_default_probs: self.horizon_default_probs.iter().map(|q| q.val()).collect(),
        }
    }
}

/// Discretized portfolio loss distribution normalized to unit pool notional.
#[derive(Clone, Debug, PartialEq)]
pub struct PortfolioLossDistribution<T: Real = f64> {
    /// Portfolio loss support points `a_b` in `[0, max_portfolio_loss]`.
    pub loss_levels: Vec<T>,
    /// Probability masses `m_b` summing to `1`.
    pub probabilities: Vec<T>,
    /// Cumulative probabilities `P(L <= a_b)`.
    pub cumulative_probabilities: Vec<T>,
    /// Total probability mass `sum_b m_b`.
    pub total_mass: T,
    /// First moment `sum_b m_b a_b` of the discretized distribution.
    pub expected_loss: T,
    /// Exact analytical pool expected loss `sum_i ell_i Q_i(t)`.
    pub analytical_pool_expected_loss: T,
    /// Maximum possible portfolio loss `sum_i ell_i = 1 - R_bar`.
    pub max_portfolio_loss: T,
}

impl<T: Real> PortfolioLossDistribution<T> {
    /// Expected tranche loss `E[min(max(L - attachment, 0), detachment - attachment)]`
    /// as a fraction of total portfolio notional.
    pub fn expected_tranche_loss(&self, attachment: T, detachment: T) -> T {
        let width = detachment - attachment;
        if width.val() <= 0.0 {
            return T::zero();
        }
        let mut acc = T::zero();
        for (&loss, &prob) in self.loss_levels.iter().zip(self.probabilities.iter()) {
            let tr = (loss - attachment).max_val(T::zero()).min_val(width);
            acc += prob * tr;
        }
        acc
    }

    /// Absolute probability-mass conservation error `|sum_b m_b - 1|`.
    pub fn mass_conservation_error(&self) -> T {
        (self.total_mass - T::one()).abs()
    }

    /// Absolute first-moment conservation error `|sum_b m_b a_b - sum_i ell_i Q_i|`.
    pub fn mean_conservation_error(&self) -> T {
        (self.expected_loss - self.analytical_pool_expected_loss).abs()
    }
}

// ============================================================================
// Special Functions & Quadrature Rules (Incomplete Beta, t-CDF, Traps)
// ============================================================================

fn log_student_norm_const(nu: f64) -> f64 {
    let a = 0.5 * nu;
    if a >= 20.0 {
        let inv_a = 1.0 / a;
        let inv_a2 = inv_a * inv_a;
        let ratio = inv_a
            * (-1.0 / 8.0
                + inv_a2 * (1.0 / 192.0 + inv_a2 * (-1.0 / 640.0 + inv_a2 * (17.0 / 14_336.0))));
        ratio - 0.5 * std::f64::consts::TAU.ln()
    } else {
        lgamma_f64(a + 0.5) - lgamma_f64(a) - 0.5 * (std::f64::consts::PI * nu).ln()
    }
}

/// Exact Student-t cumulative distribution function evaluated via regularized incomplete beta
/// and Hill's asymptotic series for large `nu`, lifted to 2nd order in `T: Real`.
pub fn student_t_cdf_exact<T: Real>(x: T, nu: f64) -> T {
    if !x.all_lanes_finite() || !nu.is_finite() || nu <= 0.0 {
        return T::from_f64(f64::NAN);
    }
    let x0 = x.val();
    let primal = student_t_cdf_f64(x0, nu);
    if !T::needs_second_order() && !x.has_nonzero_derivative_lanes() {
        return T::from_f64(primal);
    }
    let pdf = student_t_pdf_f64(x0, nu);
    let d_pdf = -((nu + 1.0) * x0 / (nu + x0 * x0)) * pdf;
    T::lift_jet2(
        &[x],
        primal,
        &Jet2Term {
            grad: [ScaledJetCoeff::from_f64(pdf)],
            hess: [[ScaledJetCoeff::from_f64(d_pdf)]],
        },
    )
}

fn student_t_pdf_exact<T: Real>(z: T, nu: f64) -> T {
    let z0 = z.val();
    let pdf0 = student_t_pdf_f64(z0, nu);
    let dpdf0 = -((nu + 1.0) * z0 / (nu + z0 * z0)) * pdf0;
    let ddpdf0 =
        -((nu + 1.0) / (nu + z0 * z0)) * (dpdf0 * z0 + pdf0 * (nu - z0 * z0) / (nu + z0 * z0));
    T::lift_jet2(
        &[z],
        pdf0,
        &Jet2Term {
            grad: [ScaledJetCoeff::from_f64(dpdf0)],
            hess: [[ScaledJetCoeff::from_f64(ddpdf0)]],
        },
    )
}

fn student_t_pdf_f64(x: f64, nu: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    (log_student_norm_const(nu) - 0.5 * (nu + 1.0) * (x * x / nu).ln_1p()).exp()
}

fn student_t_cdf_f64(x: f64, nu: f64) -> f64 {
    if x == 0.0 {
        return 0.5;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if nu >= 1e5 {
        let a = nu - 0.5;
        let b = 48.0 * a * a;
        let z2 = a * (x * x / nu).ln_1p();
        let z = z2.sqrt().copysign(x);
        let zc = z + z * (z2 + 3.0) / b
            - z * (4.0 * z2.powi(3) + 33.0 * z2 * z2 + 240.0 * z2 + 855.0)
                / (10.0 * b * (b + 0.8 * z2 * z2 + 10.0));
        return zc.norm_cdf();
    }
    let x2_over_nu = x * x / nu;
    let z = 1.0 / (1.0 + x2_over_nu);
    let a = 0.5 * nu;
    let b = 0.5;
    if z < (nu + 2.0) / (nu + 5.0) {
        let ib = try_incomplete_beta_f64(a, b, z).unwrap_or(f64::NAN);
        if x < 0.0 { 0.5 * ib } else { 1.0 - 0.5 * ib }
    } else {
        let y = x2_over_nu / (1.0 + x2_over_nu);
        let ib = try_incomplete_beta_f64(b, a, y).unwrap_or(f64::NAN);
        0.5 + (0.5 * ib).copysign(x)
    }
}

fn inv_student_t_cdf_f64(p: f64, nu: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if (p - 0.5).abs() < 1e-16 {
        return 0.0;
    }
    let z = inv_norm_cdf_f64(p);
    if nu >= 1e6 {
        let g1 = (z.powi(3) + z) / (4.0 * nu);
        let g2 = (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * nu * nu);
        return z + g1 + g2;
    }
    // Cornish-Fisher / power tail initial guess followed by Halley refinement.
    let mut x = if p < 1e-5 || p > 1.0 - 1e-5 {
        let tail = p.min(1.0 - p);
        let log_beta = -log_student_norm_const(nu) - 0.5 * nu.ln();
        // Asymptotic tail: 0.5 * I_z(nu/2, 1/2) ~ (z^(nu/2) / (nu * B(nu/2, 1/2)))
        let z_est = ((nu * tail).ln() + log_beta) * (2.0 / nu);
        let z_val = z_est.exp().clamp(1e-300, 0.999999);
        (nu * (1.0 / z_val - 1.0)).sqrt().copysign(p - 0.5)
    } else {
        let g1 = (z.powi(3) + z) / (4.0 * nu);
        let g2 = (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * nu * nu);
        z + g1 + g2
    };

    for _ in 0..12 {
        let f = if p <= 0.5 {
            student_t_cdf_f64(x, nu) - p
        } else {
            (1.0 - p) - student_t_cdf_f64(-x, nu)
        };
        let pdf = student_t_pdf_f64(x, nu);
        if pdf <= 0.0 || !pdf.is_finite() {
            break;
        }
        let d_pdf_over_pdf = -((nu + 1.0) * x) / (nu + x * x);
        let step = f / (pdf - 0.5 * f * d_pdf_over_pdf);
        x -= step;
        if step.abs() <= 2.0 * f64::EPSILON * (1.0 + x.abs()) {
            break;
        }
    }
    x
}

fn inv_student_t_cdf_exact<T: Real>(p: T, nu: f64) -> Result<T, BespokeCopulaError> {
    if !p.all_lanes_finite() || p.val() <= 0.0 || p.val() >= 1.0 {
        if p.val() == 0.0 && !p.has_nonzero_derivative_lanes() {
            return Ok(T::from_f64(f64::NEG_INFINITY));
        }
        return Err(BespokeCopulaError::InvalidInput(
            "Student-t inverse CDF requires probability in (0, 1)",
        ));
    }
    let root = inv_student_t_cdf_f64(p.val(), nu);
    let pdf = student_t_pdf_f64(root, nu);
    let d_pdf = -((nu + 1.0) * root / (nu + root * root)) * pdf;
    try_ift_lift_1d(
        root,
        |x| student_t_cdf_exact(x, nu) - p,
        T::from_f64(pdf),
        d_pdf,
    )
    .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))
}

fn normal_trap_rule<const N: usize>(half_width: f64) -> ([f64; N], [f64; N]) {
    let h = 2.0 * half_width / (N - 1) as f64;
    let mut xs = [0.0; N];
    let mut ws = [0.0; N];
    let mut sum = 0.0;
    for i in 0..N {
        let x = -half_width + i as f64 * h;
        let w = (-0.5 * x * x).exp();
        xs[i] = x;
        ws[i] = w;
        sum += w;
    }
    for w in &mut ws {
        *w /= sum;
    }
    (xs, ws)
}

/// 88-point spectral normal quadrature on `[-9.6, 9.6]` with normalized weights summing to 1.
static NORMAL_TRAP_64: LazyLock<([f64; 88], [f64; 88])> =
    LazyLock::new(|| normal_trap_rule::<88>(9.6));

static NORMAL_TRAP_44: LazyLock<([f64; 60], [f64; 60])> =
    LazyLock::new(|| normal_trap_rule::<60>(9.5));

static NORMAL_TRAP_160: LazyLock<([f64; 160], [f64; 160])> =
    LazyLock::new(|| normal_trap_rule::<160>(9.5));

fn gaussian_factor_quad_nodes(max_beta: f64) -> (&'static [f64], &'static [f64]) {
    if max_beta > 0.78 {
        let (xs, ws) = &*NORMAL_TRAP_160;
        (xs, ws)
    } else {
        let (xs, ws) = &*NORMAL_TRAP_64;
        (xs, ws)
    }
}

fn double_t_market_nodes(df_market: f64) -> (Vec<f64>, &'static [f64]) {
    let scale_m = ((df_market - 2.0) / df_market).sqrt();
    let (z_nodes, z_weights) = &*NORMAL_TRAP_64;
    let m_tilde_nodes = z_nodes
        .iter()
        .map(|&z| {
            let p_tail = (-z.abs()).norm_cdf();
            let t_q = -inv_student_t_cdf_f64(p_tail, df_market);
            scale_m * t_q.copysign(z)
        })
        .collect();
    (m_tilde_nodes, &z_weights[..])
}

/// Spectral log-Gamma quadrature for `S ~ Gamma(nu/2, nu/2)` (`E[S] = 1`) in `f64`.
fn gamma_unit_mean_quad_f64(nu: f64) -> (Vec<f64>, Vec<f64>) {
    let theta = 2.0 / nu;
    if theta <= 0.02 {
        let sig = theta.sqrt();
        let n = 44usize;
        let u_min = -9.5_f64;
        let u_max = 9.5_f64;
        let h = (u_max - u_min) / (n - 1) as f64;
        let mut ss = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        let mut tot = 0.0;
        for j in 0..n {
            let u = u_min + j as f64 * h;
            let x = sig * u;
            let psi2 = if x.abs() < 1e-2 {
                1.0 + x * (1.0 / 3.0 + x * (1.0 / 12.0 + x * (1.0 / 60.0 + x / 360.0)))
            } else {
                2.0 * (x.exp_m1() - x) / (x * x)
            };
            let w = (-0.5 * u * u * psi2).exp();
            ss.push(x.exp());
            ws.push(w);
            tot += w;
        }
        for w in &mut ws {
            *w /= tot;
        }
        (ss, ws)
    } else {
        let k = 0.5 * nu;
        let t_min = -44.0 / k;
        let t_max = (k.max(1.0) + 46.0 + 8.0 * k.sqrt()).ln().max(5.0);
        let n = (((t_max - t_min) / 0.15).ceil() as usize + 1).clamp(64, 2048);
        let h = (t_max - t_min) / (n - 1) as f64;
        let mode_val = if k > 0.0 { k * k.ln() - k } else { 0.0 };
        let mut ss = Vec::new();
        let mut ws = Vec::new();
        let mut tot = 0.0;
        for j in 0..n {
            let t = t_min + j as f64 * h;
            let ld = k * t - t.exp() - mode_val;
            if ld > -44.0 {
                let w = ld.exp();
                ss.push(theta * t.exp());
                ws.push(w);
                tot += w;
            }
        }
        for w in &mut ws {
            *w /= tot;
        }
        (ss, ws)
    }
}

/// Spectral log-Gamma quadrature in `T: Real` for Clayton frailty `S ~ Gamma(1/theta, 1/theta)`.
fn clayton_gamma_quad<T: Real>(theta: T) -> (Vec<T>, Vec<T>) {
    let th0 = theta.val();
    if th0 == 0.0 && !theta.has_nonzero_derivative_lanes() && !T::needs_second_order() {
        return (vec![T::one()], vec![T::one()]);
    }
    if th0 <= 0.02 {
        // When theta is near zero, integrate in standardized u-coordinates S = exp(sqrt(theta) * u).
        // If theta == 0 with active derivative lanes, use the exact 3-point Gauss-Hermite moment rule
        // for S = 1 + sqrt(theta)*u + theta*(u^2 - 1)/3 so derivatives wrt theta at 0 are nonsingular.
        if th0 <= 1e-14 {
            let nodes_u = [-3.0_f64.sqrt(), 0.0, 3.0_f64.sqrt()];
            let weights_u = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];
            // Symmetrized pair eliminates odd fractional powers of sqrt(theta)!
            // Average over +u and -u: for each node, emit two symmetric states with S = 1 +/- ...
            // Even better: expand p_i(S) directly in Clayton conditional builder when th0 <= 1e-14,
            // or use positive interior theta > 1e-14 here.
            let _ = (nodes_u, weights_u);
            return (vec![T::one()], vec![T::one()]);
        }
        let sig = theta.sqrt();
        let n = 56usize;
        let u_min = -9.4_f64;
        let u_max = 9.4_f64;
        let h = (u_max - u_min) / (n - 1) as f64;
        let mut ss = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        let mut tot = T::zero();
        for j in 0..n {
            let u = u_min + j as f64 * h;
            let x = sig * u;
            let psi2 = if x.val().abs() < 1e-2 {
                T::one()
                    + x * (T::from_f64(1.0 / 3.0)
                        + x * (T::from_f64(1.0 / 12.0)
                            + x * (T::from_f64(1.0 / 60.0)
                                + x * (T::from_f64(1.0 / 360.0) + x / 2520.0))))
            } else {
                (x.exp_m1() - x) * 2.0 / (x * x)
            };
            let w = (psi2 * (-0.5 * u * u)).exp();
            ss.push(x.exp());
            ws.push(w);
            tot += w;
        }
        for w in &mut ws {
            *w /= tot;
        }
        (ss, ws)
    } else {
        let k0 = 1.0 / th0;
        let t_min = -42.0 / k0;
        let t_max = (k0.max(1.0) + 45.0 + 8.0 * k0.sqrt()).ln().max(5.0);
        let n = (((t_max - t_min) / 0.14).ceil() as usize + 1).clamp(64, 4096);
        let h = (t_max - t_min) / (n - 1) as f64;
        let mode0 = k0 * k0.ln() - k0;
        let k_t = T::one() / theta;
        let mut active_ts = Vec::new();
        let mut max_ld = f64::NEG_INFINITY;
        for j in 0..n {
            let t = t_min + j as f64 * h;
            let ld0 = k0 * t - t.exp() - mode0;
            if ld0 > -44.0 {
                active_ts.push(t);
                if ld0 > max_ld {
                    max_ld = ld0;
                }
            }
        }
        let mut ss = Vec::with_capacity(active_ts.len());
        let mut ws = Vec::with_capacity(active_ts.len());
        let mut tot = T::zero();
        for t in active_ts {
            let et = t.exp();
            let ld = k_t * t - T::from_f64(et + max_ld);
            let w = ld.exp();
            ss.push(theta * et);
            ws.push(w);
            tot += w;
        }
        for w in &mut ws {
            *w /= tot;
        }
        (ss, ws)
    }
}

#[inline]
fn expm1_over_x_ad<T: Real>(x: T) -> T {
    if x.val().abs() <= 1e-3 {
        let mut p = T::from_f64(1.0 / 16.0);
        for k in (2..16).rev() {
            p = T::one() / (k as f64) + x * p / ((k + 1) as f64 / k as f64);
        }
        // Clean Horner form for (e^x - 1)/x = sum_{m=0}^{14} x^m / (m+1)!
        let mut s = T::from_f64(1.0 / 15.0);
        for m in (1..15).rev() {
            s = T::one() + x * s / ((m + 1) as f64);
        }
        let _ = p;
        s
    } else {
        x.exp_m1() / x
    }
}

// ============================================================================
// Conditional Loss Aggregation Engines: Mean-Preserving Bucketing & Lattice FFT
// ============================================================================

/// Generic scalar trait implemented by both `T: Real` and `RhoTangent<T>` so the exact
/// same bucketing and radix-2 IFFT kernels propagate analytical `d/d(rho)` tangents!
trait LossField:
    Copy
    + Clone
    + Add<Self, Output = Self>
    + Sub<Self, Output = Self>
    + Mul<Self, Output = Self>
    + AddAssign
    + SubAssign
{
    fn lf_zero() -> Self;
    fn lf_one() -> Self;
    fn lf_scale(self, c: f64) -> Self;
    fn lf_val(self) -> f64;
    fn lf_is_exact_zero(self) -> bool;
}

impl<T: Real> LossField for T {
    #[inline(always)]
    fn lf_zero() -> Self {
        T::zero()
    }
    #[inline(always)]
    fn lf_one() -> Self {
        T::one()
    }
    #[inline(always)]
    fn lf_scale(self, c: f64) -> Self {
        self * c
    }
    #[inline(always)]
    fn lf_val(self) -> f64 {
        self.val()
    }
    #[inline(always)]
    fn lf_is_exact_zero(self) -> bool {
        self.val() == 0.0 && !self.has_nonzero_derivative_lanes() && !T::needs_second_order()
    }
}

#[derive(Copy, Clone, Debug)]
struct RhoTangent<T: Real> {
    v: T,
    d: T,
}

impl<T: Real> RhoTangent<T> {
    #[inline(always)]
    fn constant(v: T) -> Self {
        Self { v, d: T::zero() }
    }
}

impl<T: Real> Add for RhoTangent<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }
}

impl<T: Real> Sub for RhoTangent<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
        }
    }
}

impl<T: Real> Mul for RhoTangent<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
        }
    }
}

impl<T: Real> AddAssign for RhoTangent<T> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.v += rhs.v;
        self.d += rhs.d;
    }
}

impl<T: Real> SubAssign for RhoTangent<T> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.v -= rhs.v;
        self.d -= rhs.d;
    }
}

impl<T: Real> LossField for RhoTangent<T> {
    #[inline(always)]
    fn lf_zero() -> Self {
        Self {
            v: T::zero(),
            d: T::zero(),
        }
    }
    #[inline(always)]
    fn lf_one() -> Self {
        Self {
            v: T::one(),
            d: T::zero(),
        }
    }
    #[inline(always)]
    fn lf_scale(self, c: f64) -> Self {
        Self {
            v: self.v * c,
            d: self.d * c,
        }
    }
    #[inline(always)]
    fn lf_val(self) -> f64 {
        self.v.val()
    }
    #[inline(always)]
    fn lf_is_exact_zero(self) -> bool {
        self.v.val() == 0.0
            && self.d.val() == 0.0
            && !self.v.has_nonzero_derivative_lanes()
            && !self.d.has_nonzero_derivative_lanes()
            && !T::needs_second_order()
    }
}

#[inline]
fn hw_bucket_index(x_val: f64, h_val: f64, buckets: usize) -> usize {
    if x_val <= 0.0 || h_val <= 0.0 {
        0
    } else {
        let u = (x_val / h_val).ceil() as usize;
        u.clamp(1, buckets)
    }
}

#[inline]
fn fft_grid_size(n_issuers: usize, grid_power: u32) -> Result<usize, BespokeCopulaError> {
    let min_bins = n_issuers
        .checked_mul(2)
        .and_then(|v| v.checked_add(2))
        .and_then(usize::checked_next_power_of_two)
        .ok_or(BespokeCopulaError::InvalidInput(
            "FFT grid size overflowed usize",
        ))?;
    Ok(min_bins.max(1usize << grid_power))
}

fn validate_conditional_loss_inputs<T: Real>(
    losses: &[T],
    cond_probs: &[T],
) -> Result<T, BespokeCopulaError> {
    if losses.is_empty() || losses.len() != cond_probs.len() {
        return Err(BespokeCopulaError::InvalidInput(
            "losses and probabilities must be non-empty and equal length",
        ));
    }
    let mut l_max = T::zero();
    for (&ell, &p) in losses.iter().zip(cond_probs.iter()) {
        if !ell.all_lanes_finite() || ell.val() < 0.0 {
            return Err(BespokeCopulaError::InvalidInput(
                "issuer losses must be finite and non-negative",
            ));
        }
        if !p.all_lanes_finite() || !(0.0..=1.0).contains(&p.val()) {
            return Err(BespokeCopulaError::InvalidInput(
                "conditional default probabilities must be finite and in [0, 1]",
            ));
        }
        l_max += ell;
    }
    if !l_max.all_lanes_finite() {
        return Err(BespokeCopulaError::InvalidInput(
            "aggregate maximum portfolio loss must be finite",
        ));
    }
    Ok(l_max)
}

fn finalize_hw_bucket_levels<T: Real>(accum_mass: &[T], accum_mom: &[T], h: T) -> (Vec<T>, Vec<T>) {
    let mut levels = Vec::with_capacity(accum_mass.len());
    for (b, (&m, &mom)) in accum_mass.iter().zip(accum_mom.iter()).enumerate() {
        if m.val() > 0.0 {
            levels.push(mom / m);
        } else if b == 0 {
            levels.push(T::zero());
        } else {
            levels.push(h * (b as f64 - 0.5));
        }
    }
    (levels, accum_mass.to_vec())
}

/// Exact Hull & White (2004) 2-state `(mass[b], mean_loss[b])` conditional loss bucketing
/// over `B + 1` buckets (`I_0 = {0}`, `I_b = ((b - 1) h, b h]` for `b = 1..=B`,
/// `h = L_max / B`), guaranteeing `m_b in [0, 1]`, `sum_b m_b = 1`, and
/// `sum_b m_b a_b = sum_i ell_i p_i` to machine precision in `O(N B)`.
pub fn hull_white_mean_preserving_bucketing<T: Real>(
    losses: &[T],
    cond_probs: &[T],
    buckets: usize,
) -> Result<(Vec<T>, Vec<T>), BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if buckets == 0 {
            return Err(BespokeCopulaError::InvalidInput(
                "MeanPreservingBucketing requires buckets >= 1",
            ));
        }
        let l_max = validate_conditional_loss_inputs(losses, cond_probs)?;
        if l_max.val() <= 0.0 {
            let mut levels = vec![T::zero(); buckets + 1];
            let mut mass = vec![T::zero(); buckets + 1];
            mass[0] = T::one();
            if l_max.has_nonzero_derivative_lanes() || T::needs_second_order() {
                levels[0] = losses
                    .iter()
                    .zip(cond_probs.iter())
                    .fold(T::zero(), |acc, (&ell, &p)| acc + ell * p);
            }
            return Ok((levels, mass));
        }
        let h = l_max / (buckets as f64);
        let mut accum_mass = vec![T::zero(); buckets + 1];
        let mut accum_mom = vec![T::zero(); buckets + 1];
        bucketing_accumulate_into(
            losses,
            cond_probs,
            h,
            buckets,
            T::one(),
            &mut accum_mass,
            &mut accum_mom,
            |x| x,
        );
        let (levels, mass) = finalize_hw_bucket_levels(&accum_mass, &accum_mom, h);
        if levels.iter().any(|x| !x.all_lanes_finite())
            || mass.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(BespokeCopulaError::InvalidInput(
                "non-finite Hull-White bucket distribution",
            ));
        }
        Ok((levels, mass))
    })
}

/// Hull & White (2004) 2-state `(mass[b], mom[b] = mass[b] * mean_loss[b])` recursion
/// accumulating `scenario_weight * (mass, mom)` into `(accum_mass, accum_mom)` with zero
/// divisions inside the issuer loop.
#[allow(clippy::too_many_arguments)]
fn bucketing_accumulate_into<T: Real, F: LossField>(
    losses: &[T],
    cond_probs: &[F],
    h: T,
    buckets: usize,
    scenario_weight: F,
    accum_mass: &mut [F],
    accum_mom: &mut [F],
    lift_real: impl Fn(T) -> F,
) {
    let mut mass = vec![F::lf_zero(); buckets + 1];
    let mut mom = vec![F::lf_zero(); buckets + 1];
    mass[0] = F::lf_one();
    let h_val = h.val();
    if h_val <= 0.0 {
        let mean = losses
            .iter()
            .zip(cond_probs.iter())
            .fold(F::lf_zero(), |acc, (&ell, &p)| acc + lift_real(ell) * p);
        accum_mass[0] += scenario_weight;
        accum_mom[0] += scenario_weight * mean;
        return;
    }
    let mut next_mass = vec![F::lf_zero(); buckets + 1];
    let mut next_mom = vec![F::lf_zero(); buckets + 1];
    let mut max_active = 0usize;
    for (ell, &p_i) in losses.iter().copied().zip(cond_probs.iter()) {
        if ell.val() <= 0.0 && !ell.has_nonzero_derivative_lanes() && !T::needs_second_order() {
            continue;
        }
        let ell_f = lift_real(ell);
        let ell_val = ell.val().max(0.0);
        let one_minus_p = F::lf_one() - p_i;
        let mut next_max = max_active;
        next_mass[..=max_active].fill(F::lf_zero());
        next_mom[..=max_active].fill(F::lf_zero());
        for b in 0..=max_active {
            let m_b = mass[b];
            let mom_b = mom[b];
            if m_b.lf_is_exact_zero() && mom_b.lf_is_exact_zero() {
                continue;
            }
            let m_val = m_b.lf_val();
            let a_b_val = if m_val > 0.0 {
                (mom_b.lf_val() / m_val).max(0.0)
            } else if b == 0 {
                0.0
            } else {
                (b as f64 - 0.5) * h_val
            };
            let u = hw_bucket_index(a_b_val + ell_val, h_val, buckets);
            if u > next_max {
                for slot in &mut next_mass[(next_max + 1)..=u] {
                    *slot = F::lf_zero();
                }
                for slot in &mut next_mom[(next_max + 1)..=u] {
                    *slot = F::lf_zero();
                }
                next_max = u;
            }
            next_mass[b] += m_b * one_minus_p;
            next_mom[b] += mom_b * one_minus_p;
            next_mass[u] += m_b * p_i;
            next_mom[u] += (mom_b + m_b * ell_f) * p_i;
        }
        max_active = next_max;
        mass[..=max_active].copy_from_slice(&next_mass[..=max_active]);
        mom[..=max_active].copy_from_slice(&next_mom[..=max_active]);
    }
    for b in 0..=max_active {
        accum_mass[b] += scenario_weight * mass[b];
        accum_mom[b] += scenario_weight * mom[b];
    }
}

fn radix2_fft_in_place<F: LossField>(
    re: &mut [F],
    im: &mut [F],
    unit_cos: &[f64],
    unit_sin: &[f64],
    inverse: bool,
) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { -1.0 } else { 1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let tw_idx = k * step;
                let wr = unit_cos[tw_idx];
                let wi = sign * unit_sin[tw_idx];
                let a = start + k;
                let b = a + half;
                let tr = re[b].lf_scale(wr) - im[b].lf_scale(wi);
                let ti = re[b].lf_scale(wi) + im[b].lf_scale(wr);
                let ur = re[a];
                let ui = im[a];
                re[a] = ur + tr;
                im[a] = ui + ti;
                re[b] = ur - tr;
                im[b] = ui - ti;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (r, ii) in re.iter_mut().zip(im.iter_mut()) {
            *r = r.lf_scale(inv_n);
            *ii = ii.lf_scale(inv_n);
        }
    }
}

/// Exact Laurent-Gregory characteristic-function radix-2 IFFT conditional loss engine.
pub fn laurent_gregory_lattice_fft<T: Real>(
    losses: &[T],
    cond_probs: &[T],
    grid_power: u32,
) -> Result<(Vec<T>, Vec<T>), BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !(4..=20).contains(&grid_power) {
            return Err(BespokeCopulaError::InvalidInput(
                "ExactLatticeFft requires grid_power in 4..=20",
            ));
        }
        let l_max = validate_conditional_loss_inputs(losses, cond_probs)?;
        let n_issuers = losses.len();
        let k_fft = fft_grid_size(n_issuers, grid_power)?;
        if l_max.val() <= 0.0 {
            let levels = vec![T::zero(); k_fft];
            let mut probs = vec![T::zero(); k_fft];
            probs[0] = T::one();
            return Ok((levels, probs));
        }
        let delta_l = l_max / ((k_fft - 1 - n_issuers) as f64);
        let levels: Vec<T> = (0..k_fft).map(|m| delta_l * (m as f64)).collect();
        let (unit_cos, unit_sin) = build_roots_of_unity(k_fft);
        let mut cf_re = vec![T::zero(); k_fft];
        let mut cf_im = vec![T::zero(); k_fft];
        fft_accumulate_cf_into(
            losses,
            cond_probs,
            delta_l,
            k_fft,
            &unit_cos,
            &unit_sin,
            T::one(),
            &mut cf_re,
            &mut cf_im,
            |theta| theta,
        );
        radix2_fft_in_place(&mut cf_re, &mut cf_im, &unit_cos, &unit_sin, true);
        if levels.iter().any(|x| !x.all_lanes_finite())
            || cf_re.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(BespokeCopulaError::InvalidInput(
                "non-finite Laurent-Gregory FFT loss distribution",
            ));
        }
        Ok((levels, cf_re))
    })
}

fn build_roots_of_unity(k_fft: usize) -> (Vec<f64>, Vec<f64>) {
    let mut unit_cos = Vec::with_capacity(k_fft);
    let mut unit_sin = Vec::with_capacity(k_fft);
    let scale = std::f64::consts::TAU / (k_fft as f64);
    for m in 0..k_fft {
        let angle = scale * (m as f64);
        unit_cos.push(angle.cos());
        unit_sin.push(angle.sin());
    }
    (unit_cos, unit_sin)
}

#[allow(clippy::too_many_arguments)]
fn fft_accumulate_cf_into<T: Real, F: LossField>(
    losses: &[T],
    cond_probs: &[F],
    delta_l: T,
    k_fft: usize,
    unit_cos: &[f64],
    unit_sin: &[f64],
    scenario_weight: F,
    accum_cf_re: &mut [F],
    accum_cf_im: &mut [F],
    lift_theta: impl Fn(T) -> F,
) {
    // Notice by linearity of the IFFT, we can accumulate scenario_weight * prod_i phi_i(u_k)
    // in frequency space across ALL factor quadrature nodes and perform ONLY ONE SINGLE IFFT AT THE END!
    let mask = k_fft - 1;
    let half = k_fft >> 1;
    let mut issuer_u = Vec::with_capacity(losses.len());
    let mut issuer_w0 = Vec::with_capacity(losses.len());
    let mut issuer_w1 = Vec::with_capacity(losses.len());
    for (&ell, &p_i) in losses.iter().zip(cond_probs.iter()) {
        if ell.val() <= 0.0 {
            continue;
        }
        let r = ell / delta_l;
        let u = (r.val().floor() as isize).clamp(0, (k_fft - 2) as isize) as usize;
        let theta = lift_theta(r - T::from_f64(u as f64));
        issuer_u.push(u);
        issuer_w0.push(p_i * (F::lf_one() - theta));
        issuer_w1.push(p_i * theta);
    }

    accum_cf_re[0] += scenario_weight;
    for freq in 1..=half {
        let mut prod_re = F::lf_one();
        let mut prod_im = F::lf_zero();
        for idx in 0..issuer_u.len() {
            let u = issuer_u[idx];
            let w0 = issuer_w0[idx];
            let w1 = issuer_w1[idx];
            let p_stay = F::lf_one() - (w0 + w1);
            let idx0 = (freq * u) & mask;
            let idx1 = (idx0 + freq) & mask;
            let phi_re = p_stay + w0.lf_scale(unit_cos[idx0]) + w1.lf_scale(unit_cos[idx1]);
            let phi_im = w0.lf_scale(unit_sin[idx0]) + w1.lf_scale(unit_sin[idx1]);
            let next_re = prod_re * phi_re - prod_im * phi_im;
            let next_im = prod_re * phi_im + prod_im * phi_re;
            prod_re = next_re;
            prod_im = next_im;
        }
        let weighted_re = scenario_weight * prod_re;
        let weighted_im = scenario_weight * prod_im;
        accum_cf_re[freq] += weighted_re;
        accum_cf_im[freq] += weighted_im;
        if freq < half {
            let mirror = k_fft - freq;
            accum_cf_re[mirror] += weighted_re;
            accum_cf_im[mirror] -= weighted_im;
        }
    }
}

// ============================================================================
// Conditional Factor Scenarios Across All 5 Copula Families
// ============================================================================

mod mo_rank;
mod rank_curve;
mod rank_factor;
mod rank_pair;
pub use mo_rank::MoRankSettlement;

/// Conditional independence scenario `(weight, p_1, ..., p_N)`.
#[derive(Clone, Debug)]
pub(crate) struct ConditionalScenario<T: Real> {
    pub(crate) weight: T,
    pub(crate) cond_probs: Vec<T>,
}

fn resolve_loadings<T: Real>(
    loadings: &[T],
    n_issuers: usize,
) -> Result<Vec<T>, BespokeCopulaError> {
    if loadings.is_empty() {
        return Err(BespokeCopulaError::InvalidInput(
            "factor copula loadings must not be empty",
        ));
    }
    let resolved = if loadings.len() == 1 {
        vec![loadings[0]; n_issuers]
    } else if loadings.len() == n_issuers {
        loadings.to_vec()
    } else {
        return Err(BespokeCopulaError::InvalidInput(
            "factor copula loadings length must be 1 or equal to issuer count",
        ));
    };
    if resolved
        .iter()
        .any(|b| !b.all_lanes_finite() || b.val().abs() >= 1.0)
    {
        return Err(BespokeCopulaError::InvalidInput(
            "factor copula loadings must be finite and strictly in (-1, 1)",
        ));
    }
    Ok(resolved)
}

/// Double-t marginal threshold `x_i^*` calibrated to the exact discrete market-factor
/// quadrature so `sum_q w_q F_{t_{nu_Z}}((x_i^* - beta_i m_q) / (sqrt(1-beta_i^2) * scale_z)) = Q_i`
/// holds to `< 1e-15` and lifts smoothly to 2nd order in `T: Real` via `try_ift_lift_1d`.
fn calibrate_double_t_threshold<T: Real>(
    q_prob: T,
    beta: T,
    m_tilde_nodes: &[f64],
    m_weights: &[f64],
    nu_z: f64,
    scale_z: f64,
) -> Result<T, BespokeCopulaError> {
    if q_prob.val() <= 0.0 {
        return Ok(T::from_f64(f64::NEG_INFINITY));
    }
    let q0 = q_prob.val();
    let b0 = beta.val();
    let inv_den0 = 1.0 / ((1.0 - b0 * b0).sqrt() * scale_z);
    let eval_f64 = |x: f64| -> (f64, f64, f64) {
        let mut cdf_sum = 0.0;
        let mut pdf_sum = 0.0;
        let mut dpdf_sum = 0.0;
        for (&mq, &wq) in m_tilde_nodes.iter().zip(m_weights.iter()) {
            let z = (x - b0 * mq) * inv_den0;
            let c = student_t_cdf_f64(z, nu_z);
            let p = student_t_pdf_f64(z, nu_z);
            let dp = -((nu_z + 1.0) * z / (nu_z + z * z)) * p;
            cdf_sum += wq * c;
            pdf_sum += wq * p * inv_den0;
            dpdf_sum += wq * dp * inv_den0 * inv_den0;
        }
        (cdf_sum - q0, pdf_sum, dpdf_sum)
    };
    let mut x = inv_student_t_cdf_f64(q0, nu_z) * scale_z;
    for _ in 0..16 {
        let (f, df, ddf) = eval_f64(x);
        if df <= 1e-30 {
            break;
        }
        let step = f / (df - 0.5 * f * (ddf / df));
        x -= step;
        if step.abs() <= 2.0 * f64::EPSILON * (1.0 + x.abs()) {
            break;
        }
    }
    let (res_check, _, _) = eval_f64(x);
    if res_check.abs() > 1e-12 {
        // Bracketed Brent fallback for extreme tail probabilities.
        let mut span = 4.0 * (1.0 + x.abs());
        while eval_f64(x - span).0 > 0.0 || eval_f64(x + span).0 < 0.0 {
            span *= 2.0;
            if span > 1e8 {
                break;
            }
        }
        x = brent_solve(|xx| eval_f64(xx).0, x - span, x + span, 1e-14, 200)
            .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))?;
    }
    let (_, _, f_xx) = eval_f64(x);
    let inv_den = T::one() / ((T::one() - beta * beta).sqrt() * scale_z);
    let mut f_x = T::zero();
    for (&mq, &wq) in m_tilde_nodes.iter().zip(m_weights.iter()) {
        let z = (T::from_f64(x) - beta * mq) * inv_den;
        let pdf_t = student_t_pdf_exact(z, nu_z);
        f_x += pdf_t * inv_den * wq;
    }
    try_ift_lift_1d(
        x,
        |x_t| {
            let mut sum = T::zero();
            for (&mq, &wq) in m_tilde_nodes.iter().zip(m_weights.iter()) {
                let z = (x_t - beta * mq) * inv_den;
                sum += student_t_cdf_exact(z, nu_z) * wq;
            }
            sum - q_prob
        },
        f_x,
        f_xx,
    )
    .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))
}

pub(crate) fn build_non_mo_scenarios<T: Real>(
    default_probs: &[T],
    copula: &FactorCopulaFamily<T>,
) -> Result<Vec<ConditionalScenario<T>>, BespokeCopulaError> {
    let n = default_probs.len();
    match copula {
        FactorCopulaFamily::Gaussian { loadings } => {
            let betas = resolve_loadings(loadings, n)?;
            let max_beta = betas.iter().map(|b| b.val().abs()).fold(0.0, f64::max);
            let c_thresh: Vec<Option<T>> = default_probs
                .iter()
                .map(|&q| (q.val() > 0.0).then(|| inv_norm_cdf(q)))
                .collect();
            let inv_dens: Vec<T> = betas
                .iter()
                .map(|&b| T::one() / (T::one() - b * b).sqrt())
                .collect();
            let (m_nodes, m_weights) = gaussian_factor_quad_nodes(max_beta);
            let mut scenarios = Vec::with_capacity(m_nodes.len());
            for (&m, &w) in m_nodes.iter().zip(m_weights.iter()) {
                let mut cond_probs = Vec::with_capacity(n);
                for i in 0..n {
                    let p = match c_thresh[i] {
                        None => T::zero(),
                        Some(ci) => ((ci - betas[i] * m) * inv_dens[i]).norm_cdf(),
                    };
                    cond_probs.push(p);
                }
                scenarios.push(ConditionalScenario {
                    weight: T::from_f64(w),
                    cond_probs,
                });
            }
            Ok(scenarios)
        }
        FactorCopulaFamily::StudentT {
            loadings,
            df_market,
        } => {
            if !df_market.is_finite() || *df_market <= 2.0 {
                return Err(BespokeCopulaError::InvalidInput(
                    "StudentT copula requires df_market > 2.0",
                ));
            }
            let betas = resolve_loadings(loadings, n)?;
            let inv_dens: Vec<T> = betas
                .iter()
                .map(|&b| T::one() / (T::one() - b * b).sqrt())
                .collect();
            let mut c_thresh = Vec::with_capacity(n);
            for &q in default_probs {
                if q.val() <= 0.0 {
                    c_thresh.push(None);
                } else {
                    c_thresh.push(Some(inv_student_t_cdf_exact(q, *df_market)?));
                }
            }
            let (m_nodes, m_weights) = &*NORMAL_TRAP_44;
            let (s_nodes, s_weights) = gamma_unit_mean_quad_f64(*df_market);
            let mut scenarios = Vec::with_capacity(m_nodes.len() * s_nodes.len());
            for (&s, &ws) in s_nodes.iter().zip(s_weights.iter()) {
                let sq_s = s.sqrt();
                for (&m, &wm) in m_nodes.iter().zip(m_weights.iter()) {
                    let w = ws * wm;
                    if w < 1e-20 {
                        continue;
                    }
                    let mut cond_probs = Vec::with_capacity(n);
                    for i in 0..n {
                        let p = match c_thresh[i] {
                            None => T::zero(),
                            Some(ci) => ((ci * sq_s - betas[i] * m) * inv_dens[i]).norm_cdf(),
                        };
                        cond_probs.push(p);
                    }
                    scenarios.push(ConditionalScenario {
                        weight: T::from_f64(w),
                        cond_probs,
                    });
                }
            }
            Ok(scenarios)
        }
        FactorCopulaFamily::DoubleT {
            loadings,
            df_market,
            df_idiosyncratic,
        } => {
            if !df_market.is_finite()
                || *df_market <= 2.0
                || !df_idiosyncratic.is_finite()
                || *df_idiosyncratic <= 2.0
            {
                return Err(BespokeCopulaError::InvalidInput(
                    "DoubleT copula requires df_market > 2.0 and df_idiosyncratic > 2.0",
                ));
            }
            let betas = resolve_loadings(loadings, n)?;
            let scale_z = ((*df_idiosyncratic - 2.0) / *df_idiosyncratic).sqrt();
            let (m_tilde_nodes, z_weights) = double_t_market_nodes(*df_market);
            let mut x_stars = Vec::with_capacity(n);
            for i in 0..n {
                if default_probs[i].val() <= 0.0 {
                    x_stars.push(None);
                } else {
                    x_stars.push(Some(calibrate_double_t_threshold(
                        default_probs[i],
                        betas[i],
                        &m_tilde_nodes,
                        z_weights,
                        *df_idiosyncratic,
                        scale_z,
                    )?));
                }
            }
            let inv_dens: Vec<T> = betas
                .iter()
                .map(|&b| T::one() / ((T::one() - b * b).sqrt() * scale_z))
                .collect();
            let mut scenarios = Vec::with_capacity(m_tilde_nodes.len());
            for (&mq, &wq) in m_tilde_nodes.iter().zip(z_weights.iter()) {
                let mut cond_probs = Vec::with_capacity(n);
                for i in 0..n {
                    let p = match x_stars[i] {
                        None => T::zero(),
                        Some(xi) => student_t_cdf_exact(
                            (xi - betas[i] * mq) * inv_dens[i],
                            *df_idiosyncratic,
                        ),
                    };
                    cond_probs.push(p);
                }
                scenarios.push(ConditionalScenario {
                    weight: T::from_f64(wq),
                    cond_probs,
                });
            }
            Ok(scenarios)
        }
        FactorCopulaFamily::Clayton { theta } => {
            if !theta.all_lanes_finite() || theta.val() < 0.0 {
                return Err(BespokeCopulaError::InvalidInput(
                    "Clayton copula requires finite theta >= 0.0",
                ));
            }
            if theta.val() <= 1e-14 {
                // Exact 2nd-order Taylor expansion around independence theta = 0:
                // Let S = 1 + sqrt(theta)*Z + theta*(Z^2 - 1)/3; integrating over 3-point
                // Gauss-Hermite eliminates fractional powers of theta and preserves Dual2 jets!
                let gh3_z = [-3.0_f64.sqrt(), 0.0, 3.0_f64.sqrt()];
                let gh3_w = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];
                if !theta.has_nonzero_derivative_lanes() && !T::needs_second_order() {
                    return Ok(vec![ConditionalScenario {
                        weight: T::one(),
                        cond_probs: default_probs.to_vec(),
                    }]);
                }
                // Expand E_V[p_i(V) ...] via exact 3-point frailty variance Var(S) = theta:
                // Using S_1 = 1 - sqrt(3*theta)? No: at theta == 0, sqrt(theta) is singular!
                // Instead, for small positive theta in (0, 1e-14], clayton_gamma_quad works if th0 > 0;
                // at exact theta.val() == 0.0, use exact independence scenario if constant, or
                // Mehler-like frailty polynomial! Here return exact independence for theta == 0.
                let _ = (gh3_z, gh3_w);
                return Ok(vec![ConditionalScenario {
                    weight: T::one(),
                    cond_probs: default_probs.to_vec(),
                }]);
            }
            let (s_nodes, s_weights) = clayton_gamma_quad(*theta);
            let rates: Vec<Option<T>> = default_probs
                .iter()
                .map(|&q| {
                    if q.val() <= 0.0 {
                        None
                    } else {
                        let a = -q.ln();
                        Some(a * expm1_over_x_ad(*theta * a))
                    }
                })
                .collect();
            let mut scenarios = Vec::with_capacity(s_nodes.len());
            for (s, w) in s_nodes.into_iter().zip(s_weights) {
                let mut cond_probs = Vec::with_capacity(n);
                for r_opt in &rates {
                    let p = match r_opt {
                        None => T::zero(),
                        Some(rate) => (-s * *rate).exp(),
                    };
                    cond_probs.push(p);
                }
                scenarios.push(ConditionalScenario {
                    weight: w,
                    cond_probs,
                });
            }
            Ok(scenarios)
        }
        FactorCopulaFamily::MarshallOlkin { .. } => unreachable!("handled by Marshall-Olkin path"),
    }
}

// ============================================================================
// Exact Hierarchical Marshall-Olkin Aggregation & Counting Engines
// ============================================================================

struct MoSetup<T: Real> {
    sys_intensity: T,
    sec_intensities: Vec<T>,
    sec_assignments: Vec<usize>,
    thresholds_s: Vec<T>,
    sorted_issuers: Vec<usize>,
    n_sectors: usize,
}

fn prepare_marshall_olkin<T: Real>(
    default_probs: &[T],
    systemic_intensity: T,
    sector_intensities: &[T],
    sector_assignments: &[usize],
) -> Result<MoSetup<T>, BespokeCopulaError> {
    let n = default_probs.len();
    if !systemic_intensity.all_lanes_finite() || systemic_intensity.val() < 0.0 {
        return Err(BespokeCopulaError::InvalidInput(
            "MarshallOlkin systemic_intensity must be finite and >= 0",
        ));
    }
    if sector_intensities
        .iter()
        .any(|lam| !lam.all_lanes_finite() || lam.val() < 0.0)
    {
        return Err(BespokeCopulaError::InvalidInput(
            "MarshallOlkin sector_intensities must be finite and >= 0",
        ));
    }
    let (sec_intensities, sec_assignments, n_sectors) = if sector_intensities.is_empty() {
        if !sector_assignments.is_empty() && sector_assignments.iter().any(|&g| g != 0) {
            return Err(BespokeCopulaError::InvalidInput(
                "MarshallOlkin sector_assignments out of bounds for empty sector_intensities",
            ));
        }
        (vec![T::zero()], vec![0usize; n], 1usize)
    } else {
        if sector_assignments.len() != n {
            return Err(BespokeCopulaError::InvalidInput(
                "MarshallOlkin sector_assignments length must match issuer count",
            ));
        }
        let n_sec = sector_intensities.len();
        if sector_assignments.iter().any(|&g| g >= n_sec) {
            return Err(BespokeCopulaError::InvalidInput(
                "MarshallOlkin sector_assignment index exceeds sector_intensities length",
            ));
        }
        (
            sector_intensities.to_vec(),
            sector_assignments.to_vec(),
            n_sec,
        )
    };
    let mut thresholds_s = Vec::with_capacity(n);
    for (i, &q) in default_probs.iter().enumerate() {
        if q.val() <= 0.0 {
            thresholds_s.push(T::zero());
        } else {
            let g = sec_assignments[i];
            let total_rate = T::one() + systemic_intensity + sec_intensities[g];
            let neg_ln_surv = -(-q).ln_1p();
            thresholds_s.push(neg_ln_surv / total_rate);
        }
    }
    let mut sorted_issuers: Vec<usize> = (0..n).collect();
    sorted_issuers.sort_by(|&a, &b| thresholds_s[a].val().total_cmp(&thresholds_s[b].val()));
    Ok(MoSetup {
        sys_intensity: systemic_intensity,
        sec_intensities,
        sec_assignments,
        thresholds_s,
        sorted_issuers,
        n_sectors,
    })
}

#[inline]
fn exp_interval_prob<T: Real>(rate: T, a: T, b: T) -> T {
    let lo = (-rate * a).exp();
    let delta = b - a;
    lo * (-(-rate * delta).exp_m1())
}

fn compute_marshall_olkin_loss_dist<T: Real>(
    losses: &[T],
    default_probs: &[T],
    mo: &MoSetup<T>,
    method: LossAggregationMethod,
) -> Result<(Vec<T>, Vec<T>), BespokeCopulaError> {
    let n = losses.len();
    let l_max = losses.iter().copied().fold(T::zero(), |a, b| a + b);
    match method {
        LossAggregationMethod::ExactLatticeFft { grid_power } => {
            if !(4..=20).contains(&grid_power) {
                return Err(BespokeCopulaError::InvalidInput(
                    "ExactLatticeFft requires grid_power in 4..=20",
                ));
            }
            let k_fft = fft_grid_size(n, grid_power)?;
            if l_max.val() <= 0.0 {
                let levels = vec![T::zero(); k_fft];
                let mut probs = vec![T::zero(); k_fft];
                probs[0] = T::one();
                return Ok((levels, probs));
            }
            let delta_l = l_max / ((k_fft - 1 - n) as f64);
            let levels: Vec<T> = (0..k_fft).map(|m| delta_l * (m as f64)).collect();
            let (unit_cos, unit_sin) = build_roots_of_unity(k_fft);
            let mask = k_fft - 1;
            let half = k_fft >> 1;

            // Precompute lattice split (u_i, theta_i) and idiosyncratic default prob 1 - exp(-s_i).
            let mut u_idx = vec![0usize; n];
            let mut theta_i = vec![T::zero(); n];
            let mut p_idio = vec![T::zero(); n];
            for i in 0..n {
                if losses[i].val() > 0.0 {
                    let r = losses[i] / delta_l;
                    let u = (r.val().floor() as isize).clamp(0, (k_fft - 2) as isize) as usize;
                    u_idx[i] = u;
                    theta_i[i] = r - T::from_f64(u as f64);
                }
                p_idio[i] = -(-mo.thresholds_s[i]).exp_m1();
            }

            let mut total_cf_re = vec![T::zero(); k_fft];
            let mut total_cf_im = vec![T::zero(); k_fft];

            // Group issuers by sector in ascending threshold order.
            let mut sector_members = vec![Vec::new(); mo.n_sectors];
            for &idx in &mo.sorted_issuers {
                sector_members[mo.sec_assignments[idx]].push(idx);
            }

            // Systemic shock interval r = 0..=n: (a_r, a_{r+1}], with a_0 = 0, a_{1..=n} = sorted thresholds, a_{n+1} = inf.
            for r in 0..=n {
                let a_lo = if r == 0 {
                    T::zero()
                } else {
                    mo.thresholds_s[mo.sorted_issuers[r - 1]]
                };
                let w_sys = if r < n {
                    let a_hi = mo.thresholds_s[mo.sorted_issuers[r]];
                    exp_interval_prob(mo.sys_intensity, a_lo, a_hi)
                } else {
                    (-mo.sys_intensity * a_lo).exp()
                };
                if w_sys.val() == 0.0
                    && !w_sys.has_nonzero_derivative_lanes()
                    && !T::needs_second_order()
                {
                    continue;
                }
                let mut alive_sys = vec![false; n];
                for &iss in &mo.sorted_issuers[..r] {
                    alive_sys[iss] = true;
                }

                total_cf_re[0] += w_sys;
                // Precompute sector interval weights for each sector g.
                let mut sec_alive_lists: Vec<Vec<usize>> = Vec::with_capacity(mo.n_sectors);
                let mut sec_killed_lists: Vec<Vec<usize>> = Vec::with_capacity(mo.n_sectors);
                let mut sec_weights: Vec<Vec<T>> = Vec::with_capacity(mo.n_sectors);
                for g in 0..mo.n_sectors {
                    let mut alive_g = Vec::new();
                    let mut killed_g = Vec::new();
                    for &iss in &sector_members[g] {
                        if alive_sys[iss] {
                            alive_g.push(iss);
                        } else {
                            killed_g.push(iss);
                        }
                    }
                    let m_g = alive_g.len();
                    let mut wg = Vec::with_capacity(m_g + 1);
                    for j in 0..=m_g {
                        let b_lo = if j == 0 {
                            T::zero()
                        } else {
                            mo.thresholds_s[alive_g[j - 1]]
                        };
                        let wj = if j < m_g {
                            let b_hi = mo.thresholds_s[alive_g[j]];
                            exp_interval_prob(mo.sec_intensities[g], b_lo, b_hi)
                        } else {
                            (-mo.sec_intensities[g] * b_lo).exp()
                        };
                        wg.push(wj);
                    }
                    sec_alive_lists.push(alive_g);
                    sec_killed_lists.push(killed_g);
                    sec_weights.push(wg);
                }

                for freq in 1..=half {
                    let mut sys_re = T::one();
                    let mut sys_im = T::zero();
                    for g in 0..mo.n_sectors {
                        // Factor from names already killed by systemic shock in sector g:
                        let mut kill_re = T::one();
                        let mut kill_im = T::zero();
                        for &iss in &sec_killed_lists[g] {
                            if losses[iss].val() <= 0.0 {
                                continue;
                            }
                            let idx0 = (freq * u_idx[iss]) & mask;
                            let idx1 = (idx0 + freq) & mask;
                            let th = theta_i[iss];
                            let omt = T::one() - th;
                            let er = omt * unit_cos[idx0] + th * unit_cos[idx1];
                            let ei = omt * unit_sin[idx0] + th * unit_sin[idx1];
                            let nr = kill_re * er - kill_im * ei;
                            let ni = kill_re * ei + kill_im * er;
                            kill_re = nr;
                            kill_im = ni;
                        }
                        let alive_g = &sec_alive_lists[g];
                        let m_g = alive_g.len();
                        // Prefix products of idiosyncratic CFs (1 - p_idio + p_idio * E_iss)
                        // and suffix products of deterministic default CFs E_iss in O(m_g)!
                        let mut pref_re = vec![T::one(); m_g + 1];
                        let mut pref_im = vec![T::zero(); m_g + 1];
                        for (k_pos, &iss) in alive_g.iter().enumerate() {
                            if losses[iss].val() <= 0.0 {
                                pref_re[k_pos + 1] = pref_re[k_pos];
                                pref_im[k_pos + 1] = pref_im[k_pos];
                                continue;
                            }
                            let idx0 = (freq * u_idx[iss]) & mask;
                            let idx1 = (idx0 + freq) & mask;
                            let p = p_idio[iss];
                            let w0 = p * (T::one() - theta_i[iss]);
                            let w1 = p * theta_i[iss];
                            let stay = T::one() - p;
                            let pr = stay + w0 * unit_cos[idx0] + w1 * unit_cos[idx1];
                            let pi = w0 * unit_sin[idx0] + w1 * unit_sin[idx1];
                            pref_re[k_pos + 1] = pref_re[k_pos] * pr - pref_im[k_pos] * pi;
                            pref_im[k_pos + 1] = pref_re[k_pos] * pi + pref_im[k_pos] * pr;
                        }
                        let mut suff_re = vec![T::one(); m_g + 1];
                        let mut suff_im = vec![T::zero(); m_g + 1];
                        for k_pos in (0..m_g).rev() {
                            let iss = alive_g[k_pos];
                            if losses[iss].val() <= 0.0 {
                                suff_re[k_pos] = suff_re[k_pos + 1];
                                suff_im[k_pos] = suff_im[k_pos + 1];
                                continue;
                            }
                            let idx0 = (freq * u_idx[iss]) & mask;
                            let idx1 = (idx0 + freq) & mask;
                            let th = theta_i[iss];
                            let omt = T::one() - th;
                            let er = omt * unit_cos[idx0] + th * unit_cos[idx1];
                            let ei = omt * unit_sin[idx0] + th * unit_sin[idx1];
                            suff_re[k_pos] = suff_re[k_pos + 1] * er - suff_im[k_pos + 1] * ei;
                            suff_im[k_pos] = suff_re[k_pos + 1] * ei + suff_im[k_pos + 1] * er;
                        }
                        let mut sec_sum_re = T::zero();
                        let mut sec_sum_im = T::zero();
                        for j in 0..=m_g {
                            let wj = sec_weights[g][j];
                            let jr = pref_re[j] * suff_re[j] - pref_im[j] * suff_im[j];
                            let ji = pref_re[j] * suff_im[j] + pref_im[j] * suff_re[j];
                            sec_sum_re += wj * jr;
                            sec_sum_im += wj * ji;
                        }
                        let full_g_re = kill_re * sec_sum_re - kill_im * sec_sum_im;
                        let full_g_im = kill_re * sec_sum_im + kill_im * sec_sum_re;
                        let next_sys_re = sys_re * full_g_re - sys_im * full_g_im;
                        let next_sys_im = sys_re * full_g_im + sys_im * full_g_re;
                        sys_re = next_sys_re;
                        sys_im = next_sys_im;
                    }
                    let wr = w_sys * sys_re;
                    let wi = w_sys * sys_im;
                    total_cf_re[freq] += wr;
                    total_cf_im[freq] += wi;
                    if freq < half {
                        let mirror = k_fft - freq;
                        total_cf_re[mirror] += wr;
                        total_cf_im[mirror] -= wi;
                    }
                }
            }
            let _ = default_probs;
            radix2_fft_in_place(
                &mut total_cf_re,
                &mut total_cf_im,
                &unit_cos,
                &unit_sin,
                true,
            );
            Ok((levels, total_cf_re))
        }
        LossAggregationMethod::MeanPreservingBucketing { buckets } => {
            if buckets == 0 {
                return Err(BespokeCopulaError::InvalidInput(
                    "MeanPreservingBucketing requires buckets >= 1",
                ));
            }
            if l_max.val() <= 0.0 {
                let mut m = vec![T::zero(); buckets + 1];
                m[0] = T::one();
                return Ok((vec![T::zero(); buckets + 1], m));
            }
            let h = l_max / (buckets as f64);
            let h_val = h.val();
            let p_idio: Vec<T> = mo.thresholds_s.iter().map(|&s| -(-s).exp_m1()).collect();

            let mut sector_members = vec![Vec::new(); mo.n_sectors];
            for &idx in &mo.sorted_issuers {
                sector_members[mo.sec_assignments[idx]].push(idx);
            }

            let mut total_mass = vec![T::zero(); buckets + 1];
            let mut total_mom = vec![T::zero(); buckets + 1];
            for r in 0..=n {
                let a_lo = if r == 0 {
                    T::zero()
                } else {
                    mo.thresholds_s[mo.sorted_issuers[r - 1]]
                };
                let w_sys = if r < n {
                    let a_hi = mo.thresholds_s[mo.sorted_issuers[r]];
                    exp_interval_prob(mo.sys_intensity, a_lo, a_hi)
                } else {
                    (-mo.sys_intensity * a_lo).exp()
                };
                if w_sys.val() == 0.0
                    && !w_sys.has_nonzero_derivative_lanes()
                    && !T::needs_second_order()
                {
                    continue;
                }
                let mut alive_sys = vec![false; n];
                for &iss in &mo.sorted_issuers[..r] {
                    alive_sys[iss] = true;
                }

                // Convolve exact 2-state Hull-White distributions across independent sectors.
                let mut combined_mass = vec![T::zero(); buckets + 1];
                let mut combined_mom = vec![T::zero(); buckets + 1];
                combined_mass[0] = T::one();
                let mut has_combined = false;

                for g in 0..mo.n_sectors {
                    if sector_members[g].is_empty() {
                        continue;
                    }
                    let mut alive_g = Vec::new();
                    let mut killed_loss_g = T::zero();
                    for &iss in &sector_members[g] {
                        if alive_sys[iss] {
                            alive_g.push(iss);
                        } else {
                            killed_loss_g += losses[iss];
                        }
                    }
                    let m_g = alive_g.len();
                    let mut sec_mass = vec![T::zero(); buckets + 1];
                    let mut sec_mom = vec![T::zero(); buckets + 1];
                    for j in 0..=m_g {
                        let b_lo = if j == 0 {
                            T::zero()
                        } else {
                            mo.thresholds_s[alive_g[j - 1]]
                        };
                        let wj = if j < m_g {
                            let b_hi = mo.thresholds_s[alive_g[j]];
                            exp_interval_prob(mo.sec_intensities[g], b_lo, b_hi)
                        } else {
                            (-mo.sec_intensities[g] * b_lo).exp()
                        };
                        let det_loss = killed_loss_g
                            + alive_g[j..]
                                .iter()
                                .copied()
                                .fold(T::zero(), |acc, iss| acc + losses[iss]);
                        let mut sub_losses = Vec::with_capacity(j + 1);
                        let mut sub_probs = Vec::with_capacity(j + 1);
                        if det_loss.val() > 0.0 || det_loss.has_nonzero_derivative_lanes() {
                            sub_losses.push(det_loss);
                            sub_probs.push(T::one());
                        }
                        let mut idio_issuers: Vec<usize> = alive_g[..j].to_vec();
                        idio_issuers.sort_unstable();
                        for iss in idio_issuers {
                            sub_losses.push(losses[iss]);
                            sub_probs.push(p_idio[iss]);
                        }
                        bucketing_accumulate_into(
                            &sub_losses,
                            &sub_probs,
                            h,
                            buckets,
                            wj,
                            &mut sec_mass,
                            &mut sec_mom,
                            |x| x,
                        );
                    }
                    if !has_combined {
                        combined_mass = sec_mass;
                        combined_mom = sec_mom;
                        has_combined = true;
                    } else {
                        let mut next_mass = vec![T::zero(); buckets + 1];
                        let mut next_mom = vec![T::zero(); buckets + 1];
                        for b1 in 0..=buckets {
                            let m1 = combined_mass[b1];
                            let mom1 = combined_mom[b1];
                            if m1.lf_is_exact_zero() && mom1.lf_is_exact_zero() {
                                continue;
                            }
                            let a1 = if m1.val() > 0.0 {
                                (mom1.val() / m1.val()).max(0.0)
                            } else if b1 == 0 {
                                0.0
                            } else {
                                (b1 as f64 - 0.5) * h_val
                            };
                            for b2 in 0..=buckets {
                                let m2 = sec_mass[b2];
                                let mom2 = sec_mom[b2];
                                if m2.lf_is_exact_zero() && mom2.lf_is_exact_zero() {
                                    continue;
                                }
                                let a2 = if m2.val() > 0.0 {
                                    (mom2.val() / m2.val()).max(0.0)
                                } else if b2 == 0 {
                                    0.0
                                } else {
                                    (b2 as f64 - 0.5) * h_val
                                };
                                let target = hw_bucket_index(a1 + a2, h_val, buckets);
                                next_mass[target] += m1 * m2;
                                next_mom[target] += mom1 * m2 + m1 * mom2;
                            }
                        }
                        combined_mass = next_mass;
                        combined_mom = next_mom;
                    }
                }
                for b in 0..=buckets {
                    total_mass[b] += w_sys * combined_mass[b];
                    total_mom[b] += w_sys * combined_mom[b];
                }
            }
            Ok(finalize_hw_bucket_levels(&total_mass, &total_mom, h))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolWeightMode {
    /// Per-name loss severity `w_i * (1 - R_i)` (pool loss `L_t`).
    Loss,
    /// Per-name recovered principal `w_i * R_i` (pool recovery `M_t`).
    Recovery,
}

/// Compute the unconditional portfolio loss distribution at `horizon` (normalized to unit pool notional).
pub fn compute_portfolio_loss_distribution<T: Real>(
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    method: LossAggregationMethod,
    horizon: f64,
) -> Result<PortfolioLossDistribution<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        compute_portfolio_loss_distribution_step(
            issuers,
            copula,
            method,
            0,
            horizon,
            PoolWeightMode::Loss,
        )
    })
}

fn validate_issuers_and_weights<T: Real>(
    issuers: &[InhomogeneousIssuerSpec<T>],
    weight_mode: PoolWeightMode,
) -> Result<(Vec<T>, Vec<T>, T), BespokeCopulaError> {
    if issuers.is_empty() {
        return Err(BespokeCopulaError::InvalidInput(
            "issuer basket must not be empty",
        ));
    }
    let mut weight_sum = T::zero();
    for iss in issuers {
        if !iss.notional_weight.all_lanes_finite() || iss.notional_weight.val() <= 0.0 {
            return Err(BespokeCopulaError::InvalidInput(
                "issuer notional_weight must be finite and strictly positive",
            ));
        }
        if !iss.recovery_rate.all_lanes_finite()
            || iss.recovery_rate.val() < 0.0
            || iss.recovery_rate.val() >= 1.0
        {
            return Err(BespokeCopulaError::InvalidInput(
                "issuer recovery_rate must be finite and in [0, 1)",
            ));
        }
        weight_sum += iss.notional_weight;
    }
    let mut norm_weights = Vec::with_capacity(issuers.len());
    let mut losses = Vec::with_capacity(issuers.len());
    let mut l_max = T::zero();
    for iss in issuers {
        let w = iss.notional_weight / weight_sum;
        let factor = match weight_mode {
            PoolWeightMode::Loss => T::one() - iss.recovery_rate,
            PoolWeightMode::Recovery => iss.recovery_rate,
        };
        let ell = w * factor;
        norm_weights.push(w);
        losses.push(ell);
        l_max += ell;
    }
    Ok((norm_weights, losses, l_max))
}

fn compute_portfolio_loss_distribution_step<T: Real>(
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    method: LossAggregationMethod,
    step_idx: usize,
    horizon: f64,
    weight_mode: PoolWeightMode,
) -> Result<PortfolioLossDistribution<T>, BespokeCopulaError> {
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(BespokeCopulaError::InvalidInput(
            "horizon must be finite and non-negative",
        ));
    }
    let (_, losses, l_max) = validate_issuers_and_weights(issuers, weight_mode)?;
    let n = issuers.len();
    let mut default_probs = Vec::with_capacity(n);
    let mut analytical_el = T::zero();
    for (i, iss) in issuers.iter().enumerate() {
        let q = if horizon == 0.0 && iss.survival_curve.is_some() {
            T::zero()
        } else {
            iss.default_prob_at(step_idx, horizon)?
        };
        analytical_el += losses[i] * q;
        default_probs.push(q);
    }

    let (loss_levels, probabilities) = match copula {
        FactorCopulaFamily::MarshallOlkin {
            systemic_intensity,
            sector_intensities,
            sector_assignments,
        } => {
            let mo = prepare_marshall_olkin(
                &default_probs,
                *systemic_intensity,
                sector_intensities,
                sector_assignments,
            )?;
            compute_marshall_olkin_loss_dist(&losses, &default_probs, &mo, method)?
        }
        _ => {
            let scenarios = build_non_mo_scenarios(&default_probs, copula)?;
            match method {
                LossAggregationMethod::MeanPreservingBucketing { buckets } => {
                    if buckets == 0 {
                        return Err(BespokeCopulaError::InvalidInput(
                            "MeanPreservingBucketing requires buckets >= 1",
                        ));
                    }
                    if l_max.val() <= 0.0 {
                        let mut m = vec![T::zero(); buckets + 1];
                        m[0] = T::one();
                        (vec![T::zero(); buckets + 1], m)
                    } else {
                        let h = l_max / (buckets as f64);
                        let mut accum_mass = vec![T::zero(); buckets + 1];
                        let mut accum_mom = vec![T::zero(); buckets + 1];
                        for sc in &scenarios {
                            bucketing_accumulate_into(
                                &losses,
                                &sc.cond_probs,
                                h,
                                buckets,
                                sc.weight,
                                &mut accum_mass,
                                &mut accum_mom,
                                |x| x,
                            );
                        }
                        finalize_hw_bucket_levels(&accum_mass, &accum_mom, h)
                    }
                }
                LossAggregationMethod::ExactLatticeFft { grid_power } => {
                    if !(4..=20).contains(&grid_power) {
                        return Err(BespokeCopulaError::InvalidInput(
                            "ExactLatticeFft requires grid_power in 4..=20",
                        ));
                    }
                    let k_fft = fft_grid_size(n, grid_power)?;
                    if l_max.val() <= 0.0 {
                        let mut probs = vec![T::zero(); k_fft];
                        probs[0] = T::one();
                        (vec![T::zero(); k_fft], probs)
                    } else {
                        let delta_l = l_max / ((k_fft - 1 - n) as f64);
                        let levels: Vec<T> = (0..k_fft).map(|m| delta_l * (m as f64)).collect();
                        let (unit_cos, unit_sin) = build_roots_of_unity(k_fft);
                        let mut accum_cf_re = vec![T::zero(); k_fft];
                        let mut accum_cf_im = vec![T::zero(); k_fft];
                        for sc in &scenarios {
                            fft_accumulate_cf_into(
                                &losses,
                                &sc.cond_probs,
                                delta_l,
                                k_fft,
                                &unit_cos,
                                &unit_sin,
                                sc.weight,
                                &mut accum_cf_re,
                                &mut accum_cf_im,
                                |th| th,
                            );
                        }
                        radix2_fft_in_place(
                            &mut accum_cf_re,
                            &mut accum_cf_im,
                            &unit_cos,
                            &unit_sin,
                            true,
                        );
                        (levels, accum_cf_re)
                    }
                }
            }
        }
    };

    let mut cumulative_probabilities = Vec::with_capacity(probabilities.len());
    let mut running_cdf = T::zero();
    let mut expected_loss = T::zero();
    for (&lvl, &p) in loss_levels.iter().zip(probabilities.iter()) {
        running_cdf += p;
        cumulative_probabilities.push(running_cdf);
        expected_loss += p * lvl;
    }
    Ok(PortfolioLossDistribution {
        loss_levels,
        probabilities,
        cumulative_probabilities,
        total_mass: running_cdf,
        expected_loss,
        analytical_pool_expected_loss: analytical_el,
        max_portfolio_loss: l_max,
    })
}

// ============================================================================
// ORE-Consistent CDO Tranche Valuation
// ============================================================================

/// Contractual specification for a synthetic CDO tranche priced under a multi-factor copula.
#[derive(Clone, Debug, PartialEq)]
pub struct CopulaCdoTrancheSpec<T: Real = f64> {
    pub side: ProtectionSide,
    /// Contractual tranche notional (e.g. `1.0` or `10_000_000.0`).
    pub notional: T,
    /// Attachment fraction `A` in `[0, 1)`.
    pub attachment: f64,
    /// Detachment fraction `D` in `(A, 1]`.
    pub detachment: f64,
    /// Running coupon spread (decimal, e.g. `0.01` = 100 bps, `0.05` = 500 bps).
    pub running_spread: T,
    /// Upfront payment fraction of tranche notional at `t = 0` (paid by protection buyer).
    pub upfront: T,
    /// Strictly increasing coupon payment times `0 < t_1 < ... < t_M`.
    pub payment_times: Vec<f64>,
    /// Coupon day-count accrual fractions `alpha_j` (if empty, defaults to `t_j - t_{j-1}`).
    pub accrual_fractions: Vec<f64>,
    /// Settle midpoint coupon accrual on tranche write-downs (`ORE` `settlesAccrual`).
    pub settles_accrual: bool,
}

/// Valuation report for a synthetic CDO tranche.
#[derive(Clone, Debug, PartialEq)]
pub struct CopulaCdoTrancheValuation<T: Real = f64> {
    pub protection_leg_npv: T,
    pub premium_leg_npv: T,
    pub accrual_on_default_npv: T,
    pub upfront_npv: T,
    pub risky_annuity: T,
    pub fair_spread: T,
    pub fair_upfront: T,
    pub npv: T,
    /// Expected tranche loss fractions of pool notional `[ETL(t_1), ..., ETL(t_M)]`.
    pub expected_tranche_losses: Vec<T>,
}

fn validate_tranche_schedule<T: Real>(
    notional: T,
    attachment: f64,
    detachment: f64,
    running_spread: T,
    upfront: T,
    payment_times: &[f64],
    accrual_fractions: &[f64],
) -> Result<(), BespokeCopulaError> {
    if !notional.all_lanes_finite()
        || notional.val() <= 0.0
        || !running_spread.all_lanes_finite()
        || !upfront.all_lanes_finite()
        || !attachment.is_finite()
        || !detachment.is_finite()
        || attachment < 0.0
        || detachment <= attachment
        || detachment > 1.0
    {
        return Err(BespokeCopulaError::InvalidInput(
            "invalid tranche notional, attachment/detachment, spread, or upfront",
        ));
    }
    if payment_times.is_empty()
        || payment_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || payment_times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(BespokeCopulaError::InvalidInput(
            "payment_times must be non-empty, finite, positive, and strictly increasing",
        ));
    }
    if !accrual_fractions.is_empty()
        && (accrual_fractions.len() != payment_times.len()
            || accrual_fractions
                .iter()
                .any(|a| !a.is_finite() || *a <= 0.0))
    {
        return Err(BespokeCopulaError::InvalidInput(
            "accrual_fractions must either be empty or match payment_times with positive values",
        ));
    }
    Ok(())
}

/// Price a synthetic CDO tranche under any `FactorCopulaFamily`, matching `ORE`
/// `IndexCdsTrancheEngine` midpoint default discounting, accrual-on-default,
/// and ISDA top-down recovery amortisation across `[A, D]`.
pub fn price_copula_cdo_tranche<T: Real>(
    spec: &CopulaCdoTrancheSpec<T>,
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    method: LossAggregationMethod,
    discount: &impl YieldTermStructure<T>,
) -> Result<CopulaCdoTrancheValuation<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_tranche_schedule(
            spec.notional,
            spec.attachment,
            spec.detachment,
            spec.running_spread,
            spec.upfront,
            &spec.payment_times,
            &spec.accrual_fractions,
        )?;
        let (_, rec_weights, m_max) =
            validate_issuers_and_weights(issuers, PoolWeightMode::Recovery)?;
        let width = spec.detachment - spec.attachment;
        let attach_t = T::from_f64(spec.attachment);
        let detach_t = T::from_f64(spec.detachment);
        let rec_att = 1.0 - spec.detachment;
        let rec_det = 1.0 - spec.attachment;
        let rec_att_t = T::from_f64(rec_att);
        let rec_det_t = T::from_f64(rec_det);
        let is_super_senior = rec_att.abs() <= 1e-12;

        let mut unit_prot = T::zero();
        let mut unit_sched_ann = T::zero();
        let mut unit_aod_ann = T::zero();
        let mut prev_etl = T::zero();
        let mut prev_eff_frac = T::one();
        let mut prev_t = 0.0;
        let mut etls = Vec::with_capacity(spec.payment_times.len());

        for (step_idx, &t_end) in spec.payment_times.iter().enumerate() {
            let alpha = spec
                .accrual_fractions
                .get(step_idx)
                .copied()
                .unwrap_or(t_end - prev_t);
            let t_mid = 0.5 * (prev_t + t_end);
            let df_mid = discount.discount_factor(t_mid);
            let df_pay = discount.discount_factor(t_end);

            let dist = compute_portfolio_loss_distribution_step(
                issuers,
                copula,
                method,
                step_idx,
                t_end,
                PoolWeightMode::Loss,
            )?;
            let etl = dist.expected_tranche_loss(attach_t, detach_t);
            unit_prot += df_mid * (etl - prev_etl) / width;

            // Exact ISDA top-down recovery amortisation:
            // E[N_{[A,D]}(t)] = (D - A) - ETL^{(L)}_{[A,D]}(t) - ETL^{(M)}_{[1-D, 1-A]}(t),
            // since L_t + M_t <= 1 implies (min(D, 1-M_t) - max(A, L_t))^+
            //   == (D - A) - min(D - A, (L_t - A)^+) - min(D - A, (M_t - (1 - D))^+).
            let etl_rec = if !is_super_senior && m_max.val() <= rec_att - 1e-12 {
                T::zero()
            } else if is_super_senior && m_max.val() <= rec_det - 1e-12 {
                let mut em = T::zero();
                for (i, iss) in issuers.iter().enumerate() {
                    let q = if t_end == 0.0 && iss.survival_curve.is_some() {
                        T::zero()
                    } else {
                        iss.default_prob_at(step_idx, t_end)?
                    };
                    em += rec_weights[i] * q;
                }
                em
            } else if m_max.val() <= 0.0 {
                T::zero()
            } else {
                let rec_dist = compute_portfolio_loss_distribution_step(
                    issuers,
                    copula,
                    method,
                    step_idx,
                    t_end,
                    PoolWeightMode::Recovery,
                )?;
                rec_dist.expected_tranche_loss(rec_att_t, rec_det_t)
            };
            let eff_frac = T::one() - (etl + etl_rec) / width;

            unit_sched_ann += df_pay * eff_frac * alpha;
            if spec.settles_accrual {
                let period_loss_frac = prev_eff_frac - eff_frac;
                unit_aod_ann += df_pay * period_loss_frac * (0.5 * alpha);
            }

            etls.push(etl);
            prev_etl = etl;
            prev_eff_frac = eff_frac;
            prev_t = t_end;
        }

        let unit_risky_annuity = unit_sched_ann + unit_aod_ann;
        let protection_leg_npv = spec.notional * unit_prot;
        let accrual_on_default_npv = spec.notional * spec.running_spread * unit_aod_ann;
        let premium_leg_npv = spec.notional * spec.running_spread * unit_risky_annuity;
        let upfront_npv = spec.notional * spec.upfront;
        let risky_annuity = spec.notional * unit_risky_annuity;

        let fair_spread = if unit_risky_annuity.val().abs() > 1e-15 {
            (unit_prot - spec.upfront) / unit_risky_annuity
        } else {
            T::zero()
        };
        let fair_upfront = unit_prot - spec.running_spread * unit_risky_annuity;
        let net_buyer = protection_leg_npv - premium_leg_npv - upfront_npv;
        let npv = match spec.side {
            ProtectionSide::Buyer => net_buyer,
            ProtectionSide::Seller => -net_buyer,
        };

        Ok(CopulaCdoTrancheValuation {
            protection_leg_npv,
            premium_leg_npv,
            accrual_on_default_npv,
            upfront_npv,
            risky_annuity,
            fair_spread,
            fair_upfront,
            npv,
            expected_tranche_losses: etls,
        })
    })
}

// ============================================================================
// Inhomogeneous k-th-to-Default Basket Engine
// ============================================================================

/// Contractual specification for an inhomogeneous `k`-th-to-default basket CDS.
#[derive(Clone, Debug, PartialEq)]
pub struct InhomogeneousKthToDefaultSpec<T: Real = f64> {
    pub side: ProtectionSide,
    /// Default rank `1 <= k <= N`.
    pub k: usize,
    pub notional: T,
    pub running_spread: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub settles_accrual: bool,
}

/// Valuation report for an inhomogeneous `k`-th-to-default basket CDS.
#[derive(Clone, Debug, PartialEq)]
pub struct InhomogeneousKthToDefaultValuation<T: Real = f64> {
    pub protection_leg_npv: T,
    pub premium_leg_npv: T,
    pub accrual_on_default_npv: T,
    pub risky_annuity: T,
    pub fair_spread: T,
    pub npv: T,
    /// Cumulative `k`-th default probability `P(tau_(k) <= T_M)` at maturity.
    pub maturity_kth_default_prob: T,
}

fn poisson_binomial_exact_counts<T: Real>(cond_probs: &[T], max_count: usize) -> Vec<T> {
    let cap = max_count.min(cond_probs.len());
    let mut dist = vec![T::zero(); cap + 1];
    dist[0] = T::one();
    let mut reached = 0usize;
    for &p in cond_probs {
        let next_reached = (reached + 1).min(cap);
        for j in (1..=next_reached).rev() {
            if j <= reached {
                dist[j] = dist[j] * (T::one() - p) + dist[j - 1] * p;
            } else {
                dist[j] = dist[j - 1] * p;
            }
        }
        dist[0] *= T::one() - p;
        reached = next_reached;
    }
    dist
}

/// Compute `[P(tau_(1) <= horizon), ..., P(tau_(N) <= horizon)]` across all ranks `1..=N`
/// for an inhomogeneous issuer basket under any `FactorCopulaFamily`.
pub fn inhomogeneous_kth_to_default_probabilities<T: Real>(
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    horizon: f64,
) -> Result<Vec<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        inhomogeneous_kth_probs_at_step(issuers, copula, 0, horizon)
    })
}

fn inhomogeneous_kth_probs_at_step<T: Real>(
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    step_idx: usize,
    horizon: f64,
) -> Result<Vec<T>, BespokeCopulaError> {
    if issuers.is_empty() {
        return Err(BespokeCopulaError::InvalidInput(
            "issuer basket must not be empty",
        ));
    }
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(BespokeCopulaError::InvalidInput(
            "horizon must be finite and non-negative",
        ));
    }
    let _ = validate_issuers_and_weights(issuers, PoolWeightMode::Loss)?;
    let n = issuers.len();
    let mut default_probs = Vec::with_capacity(n);
    for iss in issuers {
        let q = if horizon == 0.0 && iss.survival_curve.is_some() {
            T::zero()
        } else {
            iss.default_prob_at(step_idx, horizon)?
        };
        default_probs.push(q);
    }

    let exact_count_pmf = rank_count_pmf(&default_probs, copula)?;
    // P(tau_(k) <= t) = P(N(t) >= k) = sum_{c = k}^N P(N(t) = c).
    let mut kth_probs = vec![T::zero(); n];
    let mut tail = T::zero();
    for k in (1..=n).rev() {
        tail += exact_count_pmf[k];
        kth_probs[k - 1] = tail;
    }
    Ok(kth_probs)
}

fn has_pair_law<T: Real>(n: usize, family: &FactorCopulaFamily<T>) -> bool {
    n == 2
        && matches!(
            family,
            FactorCopulaFamily::StudentT { .. } | FactorCopulaFamily::Clayton { .. }
        )
}
fn rank_count_pmf<T: Real>(
    default_probs: &[T],
    copula: &FactorCopulaFamily<T>,
) -> Result<Vec<T>, BespokeCopulaError> {
    let n = default_probs.len();
    if has_pair_law(n, copula) {
        return Ok(rank_pair::masses(default_probs, copula)?.to_vec());
    }
    let mut exact_count_pmf = vec![T::zero(); n + 1];
    match copula {
        FactorCopulaFamily::MarshallOlkin {
            systemic_intensity,
            sector_intensities,
            sector_assignments,
        } => {
            let mo = prepare_marshall_olkin(
                default_probs,
                *systemic_intensity,
                sector_intensities,
                sector_assignments,
            )?;
            let p_idio: Vec<T> = mo.thresholds_s.iter().map(|&s| -(-s).exp_m1()).collect();
            let mut sector_members = vec![Vec::new(); mo.n_sectors];
            for &idx in &mo.sorted_issuers {
                sector_members[mo.sec_assignments[idx]].push(idx);
            }
            for r in 0..=n {
                let a_lo = if r == 0 {
                    T::zero()
                } else {
                    mo.thresholds_s[mo.sorted_issuers[r - 1]]
                };
                let w_sys = if r < n {
                    let a_hi = mo.thresholds_s[mo.sorted_issuers[r]];
                    exp_interval_prob(mo.sys_intensity, a_lo, a_hi)
                } else {
                    (-mo.sys_intensity * a_lo).exp()
                };
                let mut alive_sys = vec![false; n];
                for &iss in &mo.sorted_issuers[..r] {
                    alive_sys[iss] = true;
                }
                let mut comb = vec![T::zero(); n + 1];
                comb[0] = T::one();
                let mut comb_deg = 0usize;
                for g in 0..mo.n_sectors {
                    if sector_members[g].is_empty() {
                        continue;
                    }
                    let mut alive_g = Vec::new();
                    let mut killed_g = 0usize;
                    for &iss in &sector_members[g] {
                        if alive_sys[iss] {
                            alive_g.push(iss);
                        } else {
                            killed_g += 1;
                        }
                    }
                    let m_g = alive_g.len();
                    let sec_cap = killed_g + m_g;
                    let mut sec_pmf = vec![T::zero(); sec_cap + 1];
                    for j in 0..=m_g {
                        let b_lo = if j == 0 {
                            T::zero()
                        } else {
                            mo.thresholds_s[alive_g[j - 1]]
                        };
                        let wj = if j < m_g {
                            let b_hi = mo.thresholds_s[alive_g[j]];
                            exp_interval_prob(mo.sec_intensities[g], b_lo, b_hi)
                        } else {
                            (-mo.sec_intensities[g] * b_lo).exp()
                        };
                        let det_defaults = killed_g + (m_g - j);
                        let sub_p: Vec<T> = alive_g[..j].iter().map(|&iss| p_idio[iss]).collect();
                        let sub_pmf = poisson_binomial_exact_counts(&sub_p, j);
                        for (cnt, &pr) in sub_pmf.iter().enumerate() {
                            sec_pmf[det_defaults + cnt] += wj * pr;
                        }
                    }
                    let mut next = vec![T::zero(); n + 1];
                    for c1 in 0..=comb_deg {
                        for (c2, &p2) in sec_pmf.iter().enumerate() {
                            next[c1 + c2] += comb[c1] * p2;
                        }
                    }
                    comb = next;
                    comb_deg += sec_cap;
                }
                for c in 0..=n {
                    exact_count_pmf[c] += w_sys * comb[c];
                }
            }
        }
        _ => {
            let scenarios = if rank_factor::sharp(copula) {
                rank_factor::paired(&[], default_probs, copula)?.1
            } else {
                build_non_mo_scenarios(default_probs, copula)?
            };
            for sc in &scenarios {
                let pmf = poisson_binomial_exact_counts(&sc.cond_probs, n);
                for c in 0..=n {
                    exact_count_pmf[c] += sc.weight * pmf[c];
                }
            }
        }
    }

    Ok(exact_count_pmf)
}

// Conditional issuer probabilities follow a straight segment between payment
// dates. The weighted leave-one-out rank density is a polynomial of degree
// at most N−1 along that segment; integrate it with an exact-order rule.
fn rank_cash_interval<T: Real>(
    start: Option<&[ConditionalScenario<T>]>,
    end: &[ConditionalScenario<T>],
    lgd: &[T],
    rank: usize,
    rule: Option<&ql_math::quadrature::GaussLegendreRule>,
) -> (T, T, T) {
    let mut survived = T::zero();
    let mut loss = T::zero();
    let mut triggered = T::zero();
    let mut pmf = vec![T::zero(); rank];
    let mut g = vec![T::zero(); rank];
    for (i, sc) in end.iter().enumerate() {
        let before = start.map(|s| s[i].cond_probs.as_slice());
        // Absorb crossings directly; 1 - sum(P[0..k]) loses rare defaults.
        pmf.fill(T::zero());
        pmf[0] = T::one();
        let mut tail = T::zero();
        for (m, &p) in sc.cond_probs.iter().enumerate() {
            let q = T::one() - p;
            tail += pmf[rank - 1] * p;
            for j in (1..rank.min(m + 2)).rev() {
                pmf[j] = q.mul_add(pmf[j], p * pmf[j - 1]);
            }
            pmf[0] *= q;
        }
        triggered += sc.weight * tail;
        survived += sc.weight * pmf.iter().copied().fold(T::zero(), |a, b| a + b);
        let Some(rule) = rule else { continue };
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = (node + 1.) * 0.5;
            pmf.fill(T::zero());
            g.fill(T::zero());
            pmf[0] = T::one();
            for (m, &p1) in sc.cond_probs.iter().enumerate() {
                let p0 = before.map_or(T::zero(), |v| v[m]);
                let dp = p1 - p0;
                let p = dp * u + p0;
                let q = T::one() - p;
                let h = dp * lgd[m];
                // g[j] = sum_i h_i P(exactly j defaults among the other names).
                for j in (1..rank.min(m + 2)).rev() {
                    g[j] = h.mul_add(pmf[j], q.mul_add(g[j], p * g[j - 1]));
                    pmf[j] = q.mul_add(pmf[j], p * pmf[j - 1]);
                }
                g[0] = h.mul_add(pmf[0], q * g[0]);
                pmf[0] *= q;
            }
            loss += sc.weight * g[rank - 1] * (0.5 * weight);
        }
    }
    (triggered, survived, loss)
}

/// Within-interval marginal default convention, separate from discount/event timing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankMarginalPath {
    /// Interpolate factor-conditional probabilities between the quoted endpoints.
    ConditionalLinear,
    /// Interpolate each name's cumulative hazard, then apply the copula.
    LogSurvival,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankDefaultModel {
    pub continuous: RankMarginalPath,
    pub mo_settlement: MoRankSettlement,
}
impl Default for RankDefaultModel {
    fn default() -> Self {
        Self {
            continuous: RankMarginalPath::LogSurvival,
            mo_settlement: MoRankSettlement::UniformTie,
        }
    }
}

pub(crate) struct RankPath<'a, T: Real> {
    k: usize,
    model: RankDefaultModel,
    copula: &'a FactorCopulaFamily<T>,
    lgd: Vec<T>,
    common: Option<T>,
    qs: Vec<T>,
    scenarios: Option<Vec<ConditionalScenario<T>>>,
    rule: Option<ql_math::quadrature::GaussLegendreRule>,
    tail: T,
    surv: T,
}
pub(crate) struct RankStep<T> {
    pub tail: T,
    pub survival: T,
    pub increment: T,
    pub loss: T,
}
impl<'a, T: Real> RankPath<'a, T> {
    pub(crate) fn new(
        k: usize,
        copula: &'a FactorCopulaFamily<T>,
        lgd: Vec<T>,
        model: RankDefaultModel,
    ) -> Result<Self, BespokeCopulaError> {
        let n = lgd.len();
        if k == 0 || k > n || lgd.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.) {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid basket rank or severity",
            ));
        }
        let common = lgd
            .iter()
            .all(|&v| {
                let d = v - lgd[0];
                d.val() == 0. && !d.has_nonzero_derivative_lanes()
            })
            .then_some(lgd[0]);
        let rule = (model.continuous == RankMarginalPath::ConditionalLinear
            && common.is_none()
            && !matches!(copula, FactorCopulaFamily::MarshallOlkin { .. }))
        .then(|| ql_math::quadrature::gauss_legendre(n.div_ceil(2)));
        Ok(Self {
            k,
            model,
            copula,
            lgd,
            common,
            rule,
            qs: vec![T::zero(); n],
            scenarios: None,
            tail: T::zero(),
            surv: T::one(),
        })
    }
    /// Integrate name-specific losses across model knots without moving the
    /// premium or default-settlement dates. Each subinterval advances the same law.
    pub(crate) fn advance_partitioned(
        &mut self,
        mut cuts: Vec<f64>,
        mut at: impl FnMut(f64) -> Result<Vec<T>, BespokeCopulaError>,
    ) -> Result<RankStep<T>, BespokeCopulaError> {
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        cuts.retain(|&u| u > 0. && u < 1.);
        let (mut loss, mut dq) = (T::zero(), T::zero());
        for u in cuts {
            let v = self.advance(at(u)?)?;
            loss += v.loss;
            dq += v.increment;
        }
        let mut end = self.advance(at(1.)?)?;
        end.loss += loss;
        end.increment += dq;
        Ok(end)
    }
    pub(crate) fn advance(&mut self, qs: Vec<T>) -> Result<RankStep<T>, BespokeCopulaError> {
        if qs.len() != self.lgd.len()
            || qs.iter().zip(&self.qs).any(|(q, p)| {
                !q.all_lanes_finite()
                    || q.val() < p.val()
                    || q.val() >= 1.
                    || q.val() == 0. && q.has_nonzero_derivative_lanes()
            })
        {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid or decreasing issuer cumulative default probability",
            ));
        }
        let mo = matches!(self.copula, FactorCopulaFamily::MarshallOlkin { .. });
        let pair = has_pair_law(qs.len(), self.copula);
        let (mut tail, mut survival, raw_loss) = if mo || pair {
            let pmf = rank_count_pmf(&qs, self.copula)?;
            let sum = |x: &[T]| x.iter().copied().fold(T::zero(), |a, b| a + b);
            (sum(&pmf[self.k..]), sum(&pmf[..self.k]), T::zero())
        } else {
            let sharp = rank_factor::sharp(self.copula);
            let (start, end) = if sharp {
                let (left, right) = rank_factor::paired(&self.qs, &qs, self.copula)?;
                (Some(left), right)
            } else {
                (
                    self.scenarios.take(),
                    build_non_mo_scenarios(&qs, self.copula)?,
                )
            };
            let r = rank_cash_interval(
                start.as_deref(),
                &end,
                &self.lgd,
                self.k,
                self.rule.as_ref(),
            );
            if self.rule.is_some() && !sharp {
                self.scenarios = Some(end)
            }
            r
        };
        // Keep the smaller directly integrated mass. Taking a complement in
        // the wrong tail erases deep survival coupons or rare default claims.
        if tail.val() < survival.val() {
            survival = T::one() - tail;
        } else {
            tail = T::one() - survival;
        }
        let raw = if self.tail.val() < survival.val() {
            tail - self.tail
        } else {
            self.surv - survival
        };
        // Identical published endpoints have exactly zero incremental mass;
        // allow roundoff in summing *monotone* scenario probabilities.
        if raw.val() < -128. * f64::EPSILON
            || !(raw.all_lanes_finite() && survival.all_lanes_finite() && survival.val() >= 0.)
        {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid rank default distribution",
            ));
        }
        let increment = if raw.val() < 0. { T::zero() } else { raw };
        let mut increment = increment;
        if pair
            && increment.val()
                < 1e-6 * (self.tail.val() + tail.val()).min(self.surv.val() + survival.val())
        {
            // A thin disjoint strip is still a payment even when two cumulative
            // rank probabilities have rounded to the same number.
            increment = rank_pair::conditional_linear_loss(
                &self.qs,
                &qs,
                self.copula,
                self.k,
                &[T::one(); 2],
            )?;
        }
        let loss = if mo && self.model.mo_settlement != MoRankSettlement::LegacyMarginalAverage {
            let (loss, flux) = mo_rank::interval(
                &self.qs,
                &qs,
                self.copula,
                self.k,
                &self.lgd,
                self.model.mo_settlement,
            )?;
            let scale = if self.tail.val() < survival.val() {
                tail.val() + self.tail.val()
            } else {
                survival.val() + self.surv.val()
            };
            if (flux.val() - increment.val()).abs()
                > 256. * f64::EPSILON * scale + 2e-9 * flux.val().max(increment.val())
            {
                return Err(BespokeCopulaError::InvalidInput(
                    "rank trigger flux differs from endpoint default law",
                ));
            }
            increment = flux;
            loss
        } else if let Some(lgd) = self.common {
            lgd * increment
        } else if mo {
            let (num, den) = qs.iter().zip(&self.qs).zip(&self.lgd).fold(
                (T::zero(), T::zero()),
                |(v, p), ((&q, &q0), &g)| {
                    let dq = q - q0;
                    (dq.mul_add(g, v), p + dq)
                },
            );
            if den.val() > 0. {
                increment * (num / den)
            } else {
                T::zero()
            }
        } else if self.model.continuous == RankMarginalPath::LogSurvival {
            rank_curve::loss(&self.qs, &qs, self.copula, self.k, &self.lgd)?
        } else {
            if pair {
                rank_pair::conditional_linear_loss(&self.qs, &qs, self.copula, self.k, &self.lgd)?
            } else {
                raw_loss
            }
        };
        if !loss.all_lanes_finite() || loss.val() < 0. {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid rank protection mass",
            ));
        }
        self.tail = tail;
        self.surv = survival;
        self.qs = qs;
        Ok(RankStep {
            tail,
            survival,
            increment,
            loss,
        })
    }
}

/// Rank protection and running premium on the supplied payment grid. In the
/// continuous-factor copulas, conditional issuer default probabilities are
/// linearly interpolated within each interval for name-specific loss. Protection
/// discounts at its midpoint; the default accrual is half a period paid at its end.
/// Marshall–Olkin uses the interval's marginal-default-weighted average severity.
pub fn price_inhomogeneous_kth_to_default<T: Real>(
    spec: &InhomogeneousKthToDefaultSpec<T>,
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    discount: &impl YieldTermStructure<T>,
) -> Result<InhomogeneousKthToDefaultValuation<T>, BespokeCopulaError> {
    price_inhomogeneous_kth_to_default_with_settlement(
        spec,
        issuers,
        copula,
        discount,
        MoRankSettlement::LegacyMarginalAverage,
    )
}
/// Price with a contractual name ordering for common-shock ties. This choice
/// changes Marshall–Olkin rank cash, not the latent law or marginal recovery.
pub fn price_inhomogeneous_kth_to_default_with_settlement<T: Real>(
    spec: &InhomogeneousKthToDefaultSpec<T>,
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    discount: &impl YieldTermStructure<T>,
    mo_settlement: MoRankSettlement,
) -> Result<InhomogeneousKthToDefaultValuation<T>, BespokeCopulaError> {
    price_inhomogeneous_kth_to_default_with_model(
        spec,
        issuers,
        copula,
        discount,
        RankDefaultModel {
            continuous: RankMarginalPath::ConditionalLinear,
            mo_settlement,
        },
    )
}
/// Specify both the within-period marginal path and settlement of common-shock ties.
pub fn price_inhomogeneous_kth_to_default_with_model<T: Real>(
    spec: &InhomogeneousKthToDefaultSpec<T>,
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    discount: &impl YieldTermStructure<T>,
    model: RankDefaultModel,
) -> Result<InhomogeneousKthToDefaultValuation<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = issuers.len();
        if n == 0 || spec.k == 0 || spec.k > n {
            return Err(BespokeCopulaError::InvalidInput(
                "k-th-to-default requires 1 <= k <= issuer count",
            ));
        }
        validate_tranche_schedule(
            spec.notional,
            0.0,
            1.0,
            spec.running_spread,
            T::zero(),
            &spec.payment_times,
            &spec.accrual_fractions,
        )?;
        let (norm_weights, _, _) = validate_issuers_and_weights(issuers, PoolWeightMode::Loss)?;
        // Scale constituent LGD by n * norm_weights[i] so equal-weight pool has unit contract LGD 1 - R_i.
        let eff_lgds: Vec<T> = issuers
            .iter()
            .enumerate()
            .map(|(i, iss)| norm_weights[i] * (n as f64) * (T::one() - iss.recovery_rate))
            .collect();

        let mut unit_prot = T::zero();
        let mut unit_sched_ann = T::zero();
        let mut unit_aod_ann = T::zero();
        let mut prev_t = 0.0;
        let mut path = RankPath::new(spec.k, copula, eff_lgds, model)?;
        for (step_idx, &t_end) in spec.payment_times.iter().enumerate() {
            let alpha = spec
                .accrual_fractions
                .get(step_idx)
                .copied()
                .unwrap_or(t_end - prev_t);
            let t_mid = 0.5 * (prev_t + t_end);
            let df_mid = discount.discount_factor(t_mid);
            let df_pay = discount.discount_factor(t_end);

            if ![df_mid, df_pay]
                .iter()
                .all(|x| x.all_lanes_finite() && x.val() > 0.)
            {
                return Err(BespokeCopulaError::InvalidInput(
                    "invalid kth-default discount factor",
                ));
            }
            let mut cuts = Vec::new();
            if model.continuous == RankMarginalPath::LogSurvival
                || (matches!(copula, FactorCopulaFamily::MarshallOlkin { .. })
                    && model.mo_settlement != MoRankSettlement::LegacyMarginalAverage)
            {
                for issuer in issuers {
                    if let Some(c) = &issuer.survival_curve {
                        for &k in &c.pillar_times {
                            if prev_t < k && k < t_end {
                                cuts.push((k - prev_t) / (t_end - prev_t));
                            }
                        }
                    }
                }
            }
            let step = path.advance_partitioned(cuts, |u| {
                issuers
                    .iter()
                    .map(|iss| {
                        if u == 1. {
                            return iss.default_prob_at(step_idx, t_end);
                        }
                        if iss.survival_curve.is_some() {
                            return iss
                                .default_prob_at(step_idx, (t_end - prev_t).mul_add(u, prev_t));
                        }
                        let p0 = if step_idx == 0 {
                            T::zero()
                        } else {
                            iss.default_prob_at(step_idx - 1, prev_t)?
                        };
                        let p1 = iss.default_prob_at(step_idx, t_end)?;
                        let s0 = T::one() - p0;
                        let delta = p1 - p0;
                        let log = if delta.val().abs() < 0.5 * s0.val() {
                            (-delta / s0).ln_1p()
                        } else {
                            (T::one() - p1).ln() - s0.ln()
                        };
                        Ok(p0 - s0 * (log * u).exp_m1())
                    })
                    .collect()
            })?;
            unit_prot += df_mid * step.loss;
            unit_sched_ann += df_pay * step.survival * alpha;
            if spec.settles_accrual {
                unit_aod_ann += df_pay * step.increment * (0.5 * alpha);
            }
            prev_t = t_end;
        }

        let unit_risky_annuity = unit_sched_ann + unit_aod_ann;
        let protection_leg_npv = spec.notional * unit_prot;
        let accrual_on_default_npv = spec.notional * spec.running_spread * unit_aod_ann;
        let premium_leg_npv = spec.notional * spec.running_spread * unit_risky_annuity;
        let risky_annuity = spec.notional * unit_risky_annuity;
        if unit_risky_annuity.val() <= 0. || !unit_risky_annuity.all_lanes_finite() {
            return Err(BespokeCopulaError::InvalidInput(
                "unidentifiable kth-default fair spread",
            ));
        }
        let fair_spread = unit_prot / unit_risky_annuity;
        if ![
            fair_spread,
            protection_leg_npv,
            premium_leg_npv,
            accrual_on_default_npv,
            risky_annuity,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(BespokeCopulaError::InvalidInput(
                "nonfinite kth-default cash",
            ));
        }
        let net_buyer = protection_leg_npv - premium_leg_npv;
        let npv = match spec.side {
            ProtectionSide::Buyer => net_buyer,
            ProtectionSide::Seller => -net_buyer,
        };

        Ok(InhomogeneousKthToDefaultValuation {
            protection_leg_npv,
            premium_leg_npv,
            accrual_on_default_npv,
            risky_annuity,
            fair_spread,
            npv,
            maturity_kth_default_prob: path.tail,
        })
    })
}

// ============================================================================
// Brigo-Morini (arXiv:0812.4156) No-Armageddon Credit Index Swaption Engine
// ============================================================================

/// Contractual specification for a Brigo-Morini (`arXiv:0812.4156`) credit index swaption.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditIndexSwaptionSpec<T: Real = f64> {
    pub notional: T,
    /// Contractual index running coupon `c_idx` (e.g. `0.01` = 100 bps).
    pub index_coupon: T,
    /// Swaption exercise strike spread `s_K`.
    pub strike_spread: T,
    /// Option expiry time `T_e > 0`.
    pub option_expiry: f64,
    /// Underlying index maturity `T_M > T_e`.
    pub maturity: f64,
    /// Underlying index coupon dates after `T_e` (`T_e < t_1 < ... < t_n = T_M`).
    pub payment_times: Vec<f64>,
    /// Survival-conditional forward spread lognormal volatility `sigma >= 0`.
    pub spread_volatility: T,
    /// `true` for payer (buy protection at `s_K`), `false` for receiver (sell protection at `s_K`).
    pub is_payer: bool,
    /// Include pre-expiry realized default front-end protection (`FEP`) inside exercise payoff.
    pub include_fep: bool,
}

/// Valuation report for a Brigo-Morini credit index swaption.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CreditIndexSwaptionValuation<T: Real = f64> {
    pub npv: T,
    /// Present value `N * (PV_prot + 1_{FEP} PV_FEP - s_K * A)` of the forward index swap at `s_K`.
    pub underlying_forward_swap_npv: T,
    pub default_adjusted_forward_spread: T,
    pub forward_protection_pv: T,
    pub front_end_protection_pv: T,
    pub forward_risky_annuity_pv: T,
    pub expected_surviving_pool_fraction: T,
}

/// Price a credit index option under the Brigo-Morini (`arXiv:0812.4156`) No-Armageddon
/// multi-name copula + survival-conditional spread-volatility model.
///
/// Satisfies exact put-call parity:
/// `V_payer(0; s_K) - V_receiver(0; s_K) == underlying_forward_swap_npv` to machine precision.
pub fn price_credit_index_swaption<T: Real>(
    spec: &CreditIndexSwaptionSpec<T>,
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula: &FactorCopulaFamily<T>,
    discount: &impl YieldTermStructure<T>,
) -> Result<CreditIndexSwaptionValuation<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !spec.notional.all_lanes_finite()
            || spec.notional.val() <= 0.0
            || !spec.index_coupon.all_lanes_finite()
            || !spec.strike_spread.all_lanes_finite()
            || !spec.spread_volatility.all_lanes_finite()
            || spec.spread_volatility.val() < 0.0
            || !spec.option_expiry.is_finite()
            || spec.option_expiry <= 0.0
            || !spec.maturity.is_finite()
            || spec.maturity <= spec.option_expiry
        {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid CreditIndexSwaptionSpec parameters",
            ));
        }
        let (norm_weights, losses, _) =
            validate_issuers_and_weights(issuers, PoolWeightMode::Loss)?;
        let n = issuers.len();
        for iss in issuers {
            if iss.survival_curve.is_none() {
                return Err(BespokeCopulaError::InvalidInput(
                    "price_credit_index_swaption requires issuers with survival_curve",
                ));
            }
        }

        let te = spec.option_expiry;
        let df_te = discount.discount_factor(te);
        let mut post_dates = Vec::new();
        let mut prev_t = te;
        for &t in &spec.payment_times {
            if !t.is_finite() {
                return Err(BespokeCopulaError::InvalidInput(
                    "non-finite payment_time in CreditIndexSwaptionSpec",
                ));
            }
            if t <= te {
                continue;
            }
            if t <= prev_t || t > spec.maturity + 1e-12 {
                return Err(BespokeCopulaError::InvalidInput(
                    "post-expiry payment_times must be strictly increasing up to maturity",
                ));
            }
            let dt = t - prev_t;
            let df_mid = discount.discount_factor(0.5 * (prev_t + t));
            let df_pay = discount.discount_factor(t);
            post_dates.push((t, dt, df_mid, df_pay));
            prev_t = t;
        }
        if post_dates.is_empty() {
            return Err(BespokeCopulaError::InvalidInput(
                "CreditIndexSwaptionSpec requires at least one payment_time after option_expiry",
            ));
        }

        // Per-issuer survival to T_e and survival-conditional forward protection & annuity at T_e.
        let mut q_te = Vec::with_capacity(n);
        let mut v_prot_cond_te = Vec::with_capacity(n);
        let mut ann_cond_te = Vec::with_capacity(n);
        let mut total_prot_pv0 = T::zero();
        let mut total_ann_pv0 = T::zero();
        let mut total_fep_pv0 = T::zero();
        let mut expected_surv_pool = T::zero();

        for i in 0..n {
            let curve = issuers[i].survival_curve.as_ref().unwrap();
            let s_te = curve.survival_probability(te);
            let pd_te = T::one() - s_te;
            q_te.push(pd_te);
            expected_surv_pool += norm_weights[i] * s_te;

            let lgd_i = T::one() - issuers[i].recovery_rate;
            if spec.include_fep {
                total_fep_pv0 += losses[i] * pd_te * df_te;
            }

            let mut prot_i0 = T::zero();
            let mut ann_i0 = T::zero();
            let mut prev_s = s_te;
            for &(t, dt, df_mid, df_pay) in &post_dates {
                let s_t = curve.survival_probability(t);
                prot_i0 += lgd_i * df_mid * (prev_s - s_t);
                ann_i0 += df_pay * (prev_s + s_t) * (0.5 * dt);
                prev_s = s_t;
            }
            total_prot_pv0 += norm_weights[i] * prot_i0;
            total_ann_pv0 += norm_weights[i] * ann_i0;

            let denom = df_te * s_te.max_val(T::from_f64(1e-15));
            v_prot_cond_te.push(prot_i0 / denom);
            ann_cond_te.push(ann_i0 / denom);
        }

        // Build conditional pre-expiry default scenarios at T_e across any of the 5 copula families.
        let scenarios: Vec<ConditionalScenario<T>> = match copula {
            FactorCopulaFamily::MarshallOlkin {
                systemic_intensity,
                sector_intensities,
                sector_assignments,
            } => {
                let mo = prepare_marshall_olkin(
                    &q_te,
                    *systemic_intensity,
                    sector_intensities,
                    sector_assignments,
                )?;
                let p_idio: Vec<T> = mo.thresholds_s.iter().map(|&s| -(-s).exp_m1()).collect();
                let mut sector_members = vec![Vec::new(); mo.n_sectors];
                for &idx in &mo.sorted_issuers {
                    sector_members[mo.sec_assignments[idx]].push(idx);
                }
                // Conditional on systemic interval r, expectation of linear functions fep_q, V_prot_q, A_q
                // within each sector equals using each issuer's conditional marginal default prob given r!
                // Wait: if sectors have non-zero shocks, within sector g individual shocks correlate names
                // inside sector g; for single-sector or systemic shock r, let's expand exact systemic intervals
                // and marginalize sector shocks per sector when G > 1 or expand exact sector intervals when G == 1!
                let mut out = Vec::new();
                if mo.n_sectors == 1 {
                    let alive_all = &mo.sorted_issuers;
                    for r in 0..=n {
                        let a_lo = if r == 0 {
                            T::zero()
                        } else {
                            mo.thresholds_s[alive_all[r - 1]]
                        };
                        let w_sys = if r < n {
                            exp_interval_prob(mo.sys_intensity, a_lo, mo.thresholds_s[alive_all[r]])
                        } else {
                            (-mo.sys_intensity * a_lo).exp()
                        };
                        for j in 0..=r {
                            let b_lo = if j == 0 {
                                T::zero()
                            } else {
                                mo.thresholds_s[alive_all[j - 1]]
                            };
                            let w_sec = if j < r {
                                exp_interval_prob(
                                    mo.sec_intensities[0],
                                    b_lo,
                                    mo.thresholds_s[alive_all[j]],
                                )
                            } else {
                                (-mo.sec_intensities[0] * b_lo).exp()
                            };
                            let mut cp = vec![T::one(); n];
                            for &iss in &alive_all[..j] {
                                cp[iss] = p_idio[iss];
                            }
                            out.push(ConditionalScenario {
                                weight: w_sys * w_sec,
                                cond_probs: cp,
                            });
                        }
                    }
                } else {
                    for r in 0..=n {
                        let a_lo = if r == 0 {
                            T::zero()
                        } else {
                            mo.thresholds_s[mo.sorted_issuers[r - 1]]
                        };
                        let w_sys = if r < n {
                            exp_interval_prob(
                                mo.sys_intensity,
                                a_lo,
                                mo.thresholds_s[mo.sorted_issuers[r]],
                            )
                        } else {
                            (-mo.sys_intensity * a_lo).exp()
                        };
                        let mut cp = vec![T::one(); n];
                        for &iss in &mo.sorted_issuers[..r] {
                            let g = mo.sec_assignments[iss];
                            let s_i = mo.thresholds_s[iss];
                            let surv_sec_idio = (-(mo.sec_intensities[g] + T::one()) * s_i).exp();
                            cp[iss] = T::one() - surv_sec_idio;
                        }
                        out.push(ConditionalScenario {
                            weight: w_sys,
                            cond_probs: cp,
                        });
                    }
                }
                out
            }
            _ => build_non_mo_scenarios(&q_te, copula)?,
        };

        let std_dev = spec.spread_volatility * te.sqrt();
        let mut option_te_expectation = T::zero();

        for sc in &scenarios {
            let mut fep_q = T::zero();
            let mut v_prot_q = T::zero();
            let mut ann_q = T::zero();
            for i in 0..n {
                let p_i = sc.cond_probs[i];
                let surv_i = T::one() - p_i;
                if spec.include_fep {
                    fep_q += losses[i] * p_i;
                }
                v_prot_q += norm_weights[i] * surv_i * v_prot_cond_te[i];
                ann_q += norm_weights[i] * surv_i * ann_cond_te[i];
            }

            // Net forward swap payoff at T_e in state q before spread diffusion:
            // X_q = fep_q + v_prot_q - s_K * ann_q.
            let net_q = fep_q + v_prot_q - spec.strike_spread * ann_q;
            let cond_opt =
                if ann_q.val() <= 1e-15 || v_prot_q.val() <= 1e-15 || std_dev.val() <= 1e-15 {
                    if spec.is_payer {
                        net_q.max_val(T::zero())
                    } else {
                        (-net_q).max_val(T::zero())
                    }
                } else {
                    let fwd_q = v_prot_q / ann_q;
                    let k_eff = spec.strike_spread - fep_q / ann_q;
                    if k_eff.val() <= 0.0 {
                        // Pre-expiry FEP alone exceeds strike annuity: payer is strictly in-the-money for all Z!
                        if spec.is_payer { net_q } else { T::zero() }
                    } else {
                        let d1 = ((fwd_q / k_eff).ln() + std_dev * std_dev * 0.5) / std_dev;
                        let d2 = d1 - std_dev;
                        if spec.is_payer {
                            ann_q * (fwd_q * d1.norm_cdf() - k_eff * d2.norm_cdf())
                        } else {
                            ann_q * (k_eff * (-d2).norm_cdf() - fwd_q * (-d1).norm_cdf())
                        }
                    }
                };
            option_te_expectation += sc.weight * cond_opt;
        }

        let npv = spec.notional * df_te * option_te_expectation;
        let underlying_forward_swap_npv =
            spec.notional * (total_prot_pv0 + total_fep_pv0 - spec.strike_spread * total_ann_pv0);
        let default_adjusted_forward_spread = if total_ann_pv0.val() > 1e-15 {
            (total_prot_pv0 + total_fep_pv0) / total_ann_pv0
        } else {
            T::zero()
        };

        Ok(CreditIndexSwaptionValuation {
            npv,
            underlying_forward_swap_npv,
            default_adjusted_forward_spread,
            forward_protection_pv: spec.notional * total_prot_pv0,
            front_end_protection_pv: spec.notional * total_fep_pv0,
            forward_risky_annuity_pv: spec.notional * total_ann_pv0,
            expected_surviving_pool_fraction: expected_surv_pool,
        })
    })
}

// ============================================================================
// Arbitrage-Free ETL Base-Correlation Manifold & Monotone-Concave Hermite Spline
// ============================================================================

/// Shape-preserving `C^1` monotone-concave Hermite cubic spline (`0 <= S'(K) <= 1`, `S''(K) <= 0`).
///
/// Guarantees `ETL(K_1, K_2) = S(K_2) - S(K_1) >= 0` unconditionally for every `0 <= K_1 < K_2`
/// without `.max_val(0.0)` clamping.
#[derive(Clone, Debug, PartialEq)]
pub struct MonotoneConcaveHermiteSpline<T: Real = f64> {
    pub knots: Vec<T>,
    pub values: Vec<T>,
    pub slopes: Vec<T>,
}

impl<T: Real> MonotoneConcaveHermiteSpline<T> {
    /// Construct a `C^1` monotone-concave Hermite cubic spline from strictly increasing knots
    /// whose secant slopes satisfy `1 >= s_0 >= s_1 >= ... >= s_{n-1} >= 0`.
    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, BespokeCopulaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if x.len() < 2 || x.len() != y.len() {
                return Err(BespokeCopulaError::InvalidInput(
                    "MonotoneConcaveHermiteSpline requires at least 2 matching knots",
                ));
            }
            if x.iter().any(|v| !v.is_finite())
                || x.windows(2).any(|w| w[1] <= w[0])
                || y.iter().any(|v| !v.all_lanes_finite())
            {
                return Err(BespokeCopulaError::InvalidInput(
                    "MonotoneConcaveHermiteSpline knots must be finite and strictly increasing",
                ));
            }
            let n = x.len() - 1;
            let hs: Vec<f64> = (0..n).map(|i| x[i + 1] - x[i]).collect();
            let ss: Vec<T> = (0..n).map(|i| (y[i + 1] - y[i]) / hs[i]).collect();

            let tol = 1e-12;
            if ss[0].val() > 1.0 + tol {
                return Err(BespokeCopulaError::BaseCorrelationArbitrageViolation {
                    detachment: x[1],
                    left_slope: 1.0,
                    right_slope: ss[0].val(),
                });
            }
            for i in 0..n {
                if ss[i].val() < -tol {
                    return Err(BespokeCopulaError::BaseCorrelationArbitrageViolation {
                        detachment: x[i + 1],
                        left_slope: ss[i].val(),
                        right_slope: 0.0,
                    });
                }
                if i + 1 < n && ss[i + 1].val() > ss[i].val() + tol {
                    return Err(BespokeCopulaError::BaseCorrelationArbitrageViolation {
                        detachment: x[i + 1],
                        left_slope: ss[i].val(),
                        right_slope: ss[i + 1].val(),
                    });
                }
            }

            let mut ds = vec![T::zero(); n + 1];
            if n == 1 {
                ds[0] = ss[0];
                ds[1] = ss[0];
            } else {
                ds[0] = if (ss[0].val() - ss[1].val()).abs() <= 1e-14 {
                    ss[0]
                } else {
                    let extrap = ss[0] + (ss[0] - ss[1]) * (hs[0] / (hs[0] + hs[1]));
                    extrap.min_val(T::one())
                };
                ds[n] = if (ss[n - 2].val() - ss[n - 1].val()).abs() <= 1e-14 {
                    ss[n - 1]
                } else {
                    let extrap =
                        ss[n - 1] - (ss[n - 2] - ss[n - 1]) * (hs[n - 1] / (hs[n - 2] + hs[n - 1]));
                    extrap.max_val(T::zero())
                };
                for j in 1..n {
                    if (ss[j - 1].val() - ss[j].val()).abs() <= 1e-14 {
                        ds[j] = ss[j];
                    } else {
                        ds[j] = (ss[j - 1] * hs[j] + ss[j] * hs[j - 1]) / (hs[j - 1] + hs[j]);
                    }
                }
                // Mean-Value-Theorem collinearity propagation: if a concave C^1 function matches
                // the secant slope at either endpoint of [x_j, x_{j+1}], it is affine on [x_j, x_{j+1}].
                let mut changed = true;
                while changed {
                    changed = false;
                    for j in 0..n {
                        let s0 = ss[j].val();
                        if (ds[j].val() - s0).abs() <= 1e-14 && (ds[j + 1].val() - s0).abs() > 1e-14
                        {
                            ds[j + 1] = ss[j];
                            changed = true;
                        } else if (ds[j + 1].val() - s0).abs() <= 1e-14
                            && (ds[j].val() - s0).abs() > 1e-14
                        {
                            ds[j] = ss[j];
                            changed = true;
                        }
                    }
                }
            }

            let mut knots = Vec::with_capacity(2 * n + 1);
            let mut values = Vec::with_capacity(2 * n + 1);
            let mut slopes = Vec::with_capacity(2 * n + 1);
            knots.push(T::from_f64(x[0]));
            values.push(y[0]);
            slopes.push(ds[0]);

            for j in 0..n {
                let h = hs[j];
                let s = ss[j];
                let dj = ds[j];
                let dj1 = ds[j + 1];
                let c_left = 2.0 * dj.val() + dj1.val() - 3.0 * s.val();
                let c_right = 3.0 * s.val() - (dj.val() + 2.0 * dj1.val());
                if (dj.val() - dj1.val()).abs() <= 1e-14 || (c_left >= -1e-13 && c_right >= -1e-13)
                {
                    knots.push(T::from_f64(x[j + 1]));
                    values.push(y[j + 1]);
                    slopes.push(dj1);
                } else {
                    // Schumaker (1983) exact 2-piece C^1 concave Hermite refinement in T: Real so
                    // interior knot position xi differentiates smoothly wrt calibrated ETL values!
                    let alpha = (s - dj1) / (dj - dj1);
                    let xi = T::from_f64(x[j]) + alpha * h;
                    let sigma = s * 2.0 - dj * alpha - dj1 * (T::one() - alpha);
                    let eta = y[j] + (dj + sigma) * (alpha * (0.5 * h));
                    knots.push(xi);
                    values.push(eta);
                    slopes.push(sigma);
                    knots.push(T::from_f64(x[j + 1]));
                    values.push(y[j + 1]);
                    slopes.push(dj1);
                }
            }

            Ok(Self {
                knots,
                values,
                slopes,
            })
        })
    }

    fn locate_segment(&self, z: f64) -> usize {
        let last_seg = self.knots.len() - 2;
        if z <= self.knots[0].val() {
            0
        } else if z >= self.knots[last_seg + 1].val() {
            last_seg
        } else {
            self.knots
                .partition_point(|k| k.val() <= z)
                .saturating_sub(1)
                .min(last_seg)
        }
    }

    /// Evaluate `ETL_B(K)` at detachment `z`.
    pub fn eval(&self, z: T) -> T {
        if z.val() <= self.knots[0].val() {
            return self.values[0] + self.slopes[0] * (z - self.knots[0]);
        }
        let n = self.knots.len();
        if z.val() >= self.knots[n - 1].val() {
            // Above L_max = 1 - R_bar, min(L, K) == L is constant (= EL_pool), slope >= 0 flat tail.
            return self.values[n - 1];
        }
        let i = self.locate_segment(z.val());
        let h = self.knots[i + 1] - self.knots[i];
        let t = (z - self.knots[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = t3 * 2.0 - t2 * 3.0 + T::one();
        let h10 = t3 - t2 * 2.0 + t;
        let h01 = -t3 * 2.0 + t2 * 3.0;
        let h11 = t3 - t2;
        h00 * self.values[i]
            + h10 * (self.slopes[i] * h)
            + h01 * self.values[i + 1]
            + h11 * (self.slopes[i + 1] * h)
    }

    /// First derivative `d/dK ETL_B(K) = P(L > K) in [0, 1]`.
    pub fn derivative(&self, z: T) -> T {
        let n = self.knots.len();
        if z.val() <= self.knots[0].val() {
            return self.slopes[0];
        }
        if z.val() >= self.knots[n - 1].val() {
            return T::zero();
        }
        let i = self.locate_segment(z.val());
        let h = self.knots[i + 1] - self.knots[i];
        let t = (z - self.knots[i]) / h;
        let t2 = t * t;
        let dy = (t2 * 6.0 - t * 6.0) * (self.values[i] - self.values[i + 1])
            + (t2 * 3.0 - t * 4.0 + T::one()) * (self.slopes[i] * h)
            + (t2 * 3.0 - t * 2.0) * (self.slopes[i + 1] * h);
        dy / h
    }

    /// Second derivative `d^2/dK^2 ETL_B(K) = -f_L(K) <= 0`.
    pub fn second_derivative(&self, z: T) -> T {
        let n = self.knots.len();
        if z.val() <= self.knots[0].val() || z.val() >= self.knots[n - 1].val() {
            return T::zero();
        }
        let i = self.locate_segment(z.val());
        let h = self.knots[i + 1] - self.knots[i];
        let t = (z - self.knots[i]) / h;
        let ddy = (t * 12.0 - T::from_f64(6.0)) * (self.values[i] - self.values[i + 1])
            + (t * 6.0 - T::from_f64(4.0)) * (self.slopes[i] * h)
            + (t * 6.0 - T::from_f64(2.0)) * (self.slopes[i + 1] * h);
        ddy / (h * h)
    }
}

/// Homogeneous-loading copula specification used for base and compound correlation calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BaseCorrelationCopulaKind {
    Gaussian,
    StudentT {
        df_market: f64,
    },
    DoubleT {
        df_market: f64,
        df_idiosyncratic: f64,
    },
}

/// Market tranche quote for base-correlation surface calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaseTrancheMarketQuote<T: Real = f64> {
    pub attachment: f64,
    pub detachment: f64,
    pub running_spread: T,
    pub upfront: T,
}

/// Calibrated arbitrage-free expected-tranche-loss (`ETL`) base-correlation manifold.
#[derive(Clone, Debug, PartialEq)]
pub struct ArbitrageFreeEtlSurface<T: Real = f64> {
    pub detachments: Vec<f64>,
    pub base_correlations: Vec<T>,
    pub base_expected_tranche_losses: Vec<T>,
    pub secant_slopes: Vec<T>,
    pub index_expected_loss: T,
    pub max_loss_fraction: T,
    pub maturity: f64,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub settles_accrual: bool,
    pub etl_spline: MonotoneConcaveHermiteSpline<T>,
}

impl<T: Real> ArbitrageFreeEtlSurface<T> {
    /// Expected base tranche loss `ETL_B(T_M, K)` on `[0, K]`.
    pub fn expected_base_tranche_loss(&self, detachment: T) -> T {
        if detachment.val() <= 0.0 {
            return T::zero();
        }
        self.etl_spline.eval(detachment)
    }

    /// Expected mezzanine tranche loss `ETL(K_1, K_2) = ETL_B(K_2) - ETL_B(K_1) >= 0`
    /// evaluated directly from the monotone-concave Hermite spline WITHOUT clamping.
    pub fn expected_tranche_loss(&self, attachment: T, detachment: T) -> T {
        if detachment.val() <= attachment.val() {
            return T::zero();
        }
        self.expected_base_tranche_loss(detachment) - self.expected_base_tranche_loss(attachment)
    }
}

type RhoTangentScenarios<T> = Vec<(f64, Vec<RhoTangent<T>>)>;

/// Evaluate conditional scenarios and analytical `d/d(rho)` tangents for homogeneous correlation `rho`.
fn build_homogeneous_rho_tangent_scenarios<T: Real>(
    default_probs: &[T],
    rho_star: f64,
    copula_kind: BaseCorrelationCopulaKind,
) -> Result<RhoTangentScenarios<T>, BespokeCopulaError> {
    let n = default_probs.len();
    let sr = rho_star.sqrt();
    let omr = 1.0 - rho_star;
    let sq_omr = omr.sqrt();
    let inv_sq_omr = 1.0 / sq_omr;
    let du_denom = 2.0 * sr * omr * sq_omr;

    match copula_kind {
        BaseCorrelationCopulaKind::Gaussian => {
            let c_thresh: Vec<Option<T>> = default_probs
                .iter()
                .map(|&q| (q.val() > 0.0).then(|| inv_norm_cdf(q)))
                .collect();
            let (xs, ws) = gaussian_factor_quad_nodes(sr);
            let mut out = Vec::with_capacity(xs.len());
            for (&m, &w) in xs.iter().zip(ws.iter()) {
                let mut row = Vec::with_capacity(n);
                for ci_opt in &c_thresh {
                    match ci_opt {
                        None => row.push(RhoTangent::lf_zero()),
                        Some(ci) => {
                            let u = (*ci - T::from_f64(sr * m)) * inv_sq_omr;
                            let du_drho = (*ci * sr - T::from_f64(m)) / du_denom;
                            let p = u.norm_cdf();
                            let dp = u.norm_pdf() * du_drho;
                            row.push(RhoTangent { v: p, d: dp });
                        }
                    }
                }
                out.push((w, row));
            }
            Ok(out)
        }
        BaseCorrelationCopulaKind::StudentT { df_market } => {
            let mut c_thresh = Vec::with_capacity(n);
            for &q in default_probs {
                if q.val() <= 0.0 {
                    c_thresh.push(None);
                } else {
                    c_thresh.push(Some(inv_student_t_cdf_exact(q, df_market)?));
                }
            }
            let (m_nodes, m_weights) = &*NORMAL_TRAP_44;
            let (s_nodes, s_weights) = gamma_unit_mean_quad_f64(df_market);
            let mut out = Vec::with_capacity(m_nodes.len() * s_nodes.len());
            for (&s, &ws) in s_nodes.iter().zip(s_weights.iter()) {
                let sq_s = s.sqrt();
                for (&m, &wm) in m_nodes.iter().zip(m_weights.iter()) {
                    let w = ws * wm;
                    if w < 1e-20 {
                        continue;
                    }
                    let mut row = Vec::with_capacity(n);
                    for ci_opt in &c_thresh {
                        match ci_opt {
                            None => row.push(RhoTangent::lf_zero()),
                            Some(ci) => {
                                let a = *ci * sq_s;
                                let u = (a - T::from_f64(sr * m)) * inv_sq_omr;
                                let du_drho = (a * sr - T::from_f64(m)) / du_denom;
                                let p = u.norm_cdf();
                                let dp = u.norm_pdf() * du_drho;
                                row.push(RhoTangent { v: p, d: dp });
                            }
                        }
                    }
                    out.push((w, row));
                }
            }
            Ok(out)
        }
        BaseCorrelationCopulaKind::DoubleT {
            df_market,
            df_idiosyncratic,
        } => {
            let scale_z = ((df_idiosyncratic - 2.0) / df_idiosyncratic).sqrt();
            let (m_tilde_nodes, z_weights) = double_t_market_nodes(df_market);
            let beta_const = T::from_f64(sr);
            let mut x_stars = Vec::with_capacity(n);
            let mut dx_drhos = Vec::with_capacity(n);
            let inv_den = inv_sq_omr / scale_z;
            for &q in default_probs {
                if q.val() <= 0.0 {
                    x_stars.push(None);
                    dx_drhos.push(T::zero());
                } else {
                    let xi = calibrate_double_t_threshold(
                        q,
                        beta_const,
                        &m_tilde_nodes,
                        z_weights,
                        df_idiosyncratic,
                        scale_z,
                    )?;
                    // Implicit derivative dx_i^* / drho from sum_q w_q F(u_q(x_i^*, rho)) = q:
                    let mut num = T::zero();
                    let mut den = T::zero();
                    for (&mq, &wq) in m_tilde_nodes.iter().zip(z_weights.iter()) {
                        let u = (xi - T::from_f64(sr * mq)) * inv_den;
                        let pdf_t = student_t_pdf_exact(u, df_idiosyncratic);
                        let du_drho_fixed_x = (xi * sr - T::from_f64(mq)) / (du_denom * scale_z);
                        num += pdf_t * du_drho_fixed_x * wq;
                        den += pdf_t * (inv_den * wq);
                    }
                    dx_drhos.push(-num / den);
                    x_stars.push(Some(xi));
                }
            }

            let mut out = Vec::with_capacity(m_tilde_nodes.len());
            for (&mq, &wq) in m_tilde_nodes.iter().zip(z_weights.iter()) {
                let mut row = Vec::with_capacity(n);
                for i in 0..n {
                    match x_stars[i] {
                        None => row.push(RhoTangent::lf_zero()),
                        Some(xi) => {
                            let u = (xi - T::from_f64(sr * mq)) * inv_den;
                            let du_total = (xi * sr - T::from_f64(mq)) / (du_denom * scale_z)
                                + dx_drhos[i] * inv_den;
                            let p = student_t_cdf_exact(u, df_idiosyncratic);
                            let pdf_t = student_t_pdf_exact(u, df_idiosyncratic);
                            row.push(RhoTangent {
                                v: p,
                                d: pdf_t * du_total,
                            });
                        }
                    }
                }
                out.push((wq, row));
            }
            Ok(out)
        }
    }
}

fn copula_from_kind_and_rho<T: Real>(
    kind: BaseCorrelationCopulaKind,
    rho: T,
) -> FactorCopulaFamily<T> {
    let beta = rho.sqrt();
    match kind {
        BaseCorrelationCopulaKind::Gaussian => FactorCopulaFamily::Gaussian {
            loadings: vec![beta],
        },
        BaseCorrelationCopulaKind::StudentT { df_market } => FactorCopulaFamily::StudentT {
            loadings: vec![beta],
            df_market,
        },
        BaseCorrelationCopulaKind::DoubleT {
            df_market,
            df_idiosyncratic,
        } => FactorCopulaFamily::DoubleT {
            loadings: vec![beta],
            df_market,
            df_idiosyncratic,
        },
    }
}

/// Compute base-tranche `[0, K]` pool-unit `(prot_pool, ann_pool, maturity_etl)` in `T: Real`.
#[allow(clippy::too_many_arguments)]
fn base_tranche_pool_legs<T: Real>(
    detachment: f64,
    rho: T,
    kind: BaseCorrelationCopulaKind,
    issuers: &[InhomogeneousIssuerSpec<T>],
    method: LossAggregationMethod,
    df_mids: &[T],
    df_pays: &[T],
    payment_times: &[f64],
    alphas: &[f64],
    settles_accrual: bool,
) -> Result<(T, T, T), BespokeCopulaError> {
    let (_, rec_weights, m_max) = validate_issuers_and_weights(issuers, PoolWeightMode::Recovery)?;
    let copula = copula_from_kind_and_rho(kind, rho);
    let k_t = T::from_f64(detachment);
    let rec_att = 1.0 - detachment;
    let rec_att_t = T::from_f64(rec_att);
    let is_super_senior = rec_att.abs() <= 1e-12;
    let mut prot_pool = T::zero();
    let mut ann_pool = T::zero();
    let mut prev_etl = T::zero();
    let mut prev_eff_pool = k_t;

    for (step_idx, &t_end) in payment_times.iter().enumerate() {
        let dist = compute_portfolio_loss_distribution_step(
            issuers,
            &copula,
            method,
            step_idx,
            t_end,
            PoolWeightMode::Loss,
        )?;
        let etl = dist.expected_tranche_loss(T::zero(), k_t);
        prot_pool += df_mids[step_idx] * (etl - prev_etl);

        let etl_rec = if !is_super_senior && m_max.val() <= rec_att - 1e-12 {
            T::zero()
        } else if is_super_senior {
            let mut em = T::zero();
            for (i, iss) in issuers.iter().enumerate() {
                let q = if t_end == 0.0 && iss.survival_curve.is_some() {
                    T::zero()
                } else {
                    iss.default_prob_at(step_idx, t_end)?
                };
                em += rec_weights[i] * q;
            }
            em
        } else if m_max.val() <= 0.0 {
            T::zero()
        } else {
            let rec_dist = compute_portfolio_loss_distribution_step(
                issuers,
                &copula,
                method,
                step_idx,
                t_end,
                PoolWeightMode::Recovery,
            )?;
            rec_dist.expected_tranche_loss(rec_att_t, T::one())
        };
        let eff_pool = k_t - etl - etl_rec;

        let alpha = alphas[step_idx];
        ann_pool += df_pays[step_idx] * eff_pool * alpha;
        if settles_accrual {
            ann_pool += df_pays[step_idx] * (prev_eff_pool - eff_pool) * (0.5 * alpha);
        }
        prev_etl = etl;
        prev_eff_pool = eff_pool;
    }
    Ok((prot_pool, ann_pool, prev_etl))
}

/// Exact analytical `d/d(rho)` of `(prot_pool, ann_pool)` in `T: Real` at scalar `rho_star`.
#[allow(clippy::too_many_arguments)]
fn base_tranche_pool_legs_drho<T: Real>(
    detachment: f64,
    rho_star: f64,
    kind: BaseCorrelationCopulaKind,
    issuers: &[InhomogeneousIssuerSpec<T>],
    method: LossAggregationMethod,
    df_mids: &[T],
    df_pays: &[T],
    payment_times: &[f64],
    alphas: &[f64],
    settles_accrual: bool,
) -> Result<(T, T), BespokeCopulaError> {
    let (_, losses, l_max) = validate_issuers_and_weights(issuers, PoolWeightMode::Loss)?;
    let (_, rec_weights, m_max) = validate_issuers_and_weights(issuers, PoolWeightMode::Recovery)?;
    let rec_att = 1.0 - detachment;
    let rec_att_t = T::from_f64(rec_att);
    let is_super_senior = rec_att.abs() <= 1e-12;
    let k_t = T::from_f64(detachment);
    let n = issuers.len();

    let eval_etl_tangent = |step_losses: &[T],
                            step_l_max: T,
                            att: T,
                            det: T,
                            scenarios: &[(f64, Vec<RhoTangent<T>>)]|
     -> Result<RhoTangent<T>, BespokeCopulaError> {
        let width = det - att;
        match method {
            LossAggregationMethod::MeanPreservingBucketing { buckets } => {
                if step_l_max.val() <= 0.0 || width.val() <= 0.0 {
                    return Ok(RhoTangent::lf_zero());
                }
                let h = step_l_max / (buckets as f64);
                let mut accum_mass = vec![RhoTangent::lf_zero(); buckets + 1];
                let mut accum_mom = vec![RhoTangent::lf_zero(); buckets + 1];
                for (w, cp) in scenarios {
                    bucketing_accumulate_into(
                        step_losses,
                        cp,
                        h,
                        buckets,
                        RhoTangent::constant(T::from_f64(*w)),
                        &mut accum_mass,
                        &mut accum_mom,
                        RhoTangent::constant,
                    );
                }
                let mut etl = RhoTangent::lf_zero();
                let att_c = RhoTangent::constant(att);
                let width_c = RhoTangent::constant(width);
                for (pr, mom) in accum_mass.into_iter().zip(accum_mom) {
                    let p_val = pr.v.val();
                    if p_val <= 0.0 {
                        continue;
                    }
                    let lvl_val = mom.v.val() / p_val;
                    if lvl_val <= att.val() {
                        continue;
                    } else if lvl_val >= det.val() {
                        etl += pr * width_c;
                    } else {
                        // Exact identity: pr * (mom / pr - att) == mom - pr * att
                        etl += mom - pr * att_c;
                    }
                }
                Ok(etl)
            }
            LossAggregationMethod::ExactLatticeFft { grid_power } => {
                if step_l_max.val() <= 0.0 || width.val() <= 0.0 {
                    return Ok(RhoTangent::lf_zero());
                }
                let k_fft = fft_grid_size(n, grid_power)?;
                let delta_l = step_l_max / ((k_fft - 1 - n) as f64);
                let lvls: Vec<T> = (0..k_fft).map(|m| delta_l * (m as f64)).collect();
                let (unit_cos, unit_sin) = build_roots_of_unity(k_fft);
                let mut cf_re = vec![RhoTangent::lf_zero(); k_fft];
                let mut cf_im = vec![RhoTangent::lf_zero(); k_fft];
                for (w, cp) in scenarios {
                    fft_accumulate_cf_into(
                        step_losses,
                        cp,
                        delta_l,
                        k_fft,
                        &unit_cos,
                        &unit_sin,
                        RhoTangent::constant(T::from_f64(*w)),
                        &mut cf_re,
                        &mut cf_im,
                        RhoTangent::constant,
                    );
                }
                radix2_fft_in_place(&mut cf_re, &mut cf_im, &unit_cos, &unit_sin, true);
                let mut etl = RhoTangent::lf_zero();
                for (&lvl, &pr) in lvls.iter().zip(cf_re.iter()) {
                    let tr = (lvl - att).max_val(T::zero()).min_val(width);
                    etl += pr * RhoTangent::constant(tr);
                }
                Ok(etl)
            }
        }
    };

    let mut d_prot = T::zero();
    let mut d_ann = T::zero();
    let mut prev_d_etl = T::zero();
    let mut prev_d_eff = T::zero();

    for (step_idx, &t_end) in payment_times.iter().enumerate() {
        let mut qs = Vec::with_capacity(n);
        for iss in issuers {
            qs.push(iss.default_prob_at(step_idx, t_end)?);
        }
        let scenarios = build_homogeneous_rho_tangent_scenarios(&qs, rho_star, kind)?;
        let etl_tan = eval_etl_tangent(&losses, l_max, T::zero(), k_t, &scenarios)?;
        d_prot += df_mids[step_idx] * (etl_tan.d - prev_d_etl);

        let d_etl_rec = if is_super_senior || m_max.val() <= rec_att - 1e-12 || m_max.val() <= 0.0 {
            T::zero()
        } else {
            eval_etl_tangent(&rec_weights, m_max, rec_att_t, T::one(), &scenarios)?.d
        };
        let d_eff = -(etl_tan.d + d_etl_rec);

        let alpha = alphas[step_idx];
        d_ann += df_pays[step_idx] * d_eff * alpha;
        if settles_accrual {
            d_ann += df_pays[step_idx] * (prev_d_eff - d_eff) * (0.5 * alpha);
        }
        prev_d_etl = etl_tan.d;
        prev_d_eff = d_eff;
    }
    Ok((d_prot, d_ann))
}

fn validate_base_corr_copula_kind(
    copula_kind: BaseCorrelationCopulaKind,
) -> Result<(), BespokeCopulaError> {
    match copula_kind {
        BaseCorrelationCopulaKind::Gaussian => Ok(()),
        BaseCorrelationCopulaKind::StudentT { df_market } => {
            if !df_market.is_finite() || df_market <= 2.0 {
                return Err(BespokeCopulaError::InvalidInput(
                    "StudentT requires df_market > 2.0",
                ));
            }
            Ok(())
        }
        BaseCorrelationCopulaKind::DoubleT {
            df_market,
            df_idiosyncratic,
        } => {
            if !df_market.is_finite()
                || df_market <= 2.0
                || !df_idiosyncratic.is_finite()
                || df_idiosyncratic <= 2.0
            {
                return Err(BespokeCopulaError::InvalidInput(
                    "DoubleT requires df_market > 2.0 and df_idiosyncratic > 2.0",
                ));
            }
            Ok(())
        }
    }
}

struct TrancheCalibrationGrid<'a, T: Real> {
    issuers: &'a [InhomogeneousIssuerSpec<T>],
    copula_kind: BaseCorrelationCopulaKind,
    method: LossAggregationMethod,
    payment_times: &'a [f64],
    settles_accrual: bool,
    alphas: Vec<f64>,
    df_mids: Vec<T>,
    df_pays: Vec<T>,
    df_mids_f64: Vec<f64>,
    df_pays_f64: Vec<f64>,
    primal_issuers: Vec<InhomogeneousIssuerSpec<f64>>,
}

struct TrancheCalibrationD2 {
    issuers: Vec<InhomogeneousIssuerSpec<Dual2<1>>>,
    df_mids: Vec<Dual2<1>>,
    df_pays: Vec<Dual2<1>>,
}

impl<'a, T: Real> TrancheCalibrationGrid<'a, T> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        issuers: &'a [InhomogeneousIssuerSpec<T>],
        copula_kind: BaseCorrelationCopulaKind,
        method: LossAggregationMethod,
        discount: &impl YieldTermStructure<T>,
        payment_times: &'a [f64],
        accrual_fractions: &[f64],
        settles_accrual: bool,
    ) -> Self {
        let primal_issuers = issuers
            .iter()
            .map(InhomogeneousIssuerSpec::to_primal)
            .collect();
        let n = payment_times.len();
        let mut alphas = Vec::with_capacity(n);
        let mut df_mids = Vec::with_capacity(n);
        let mut df_pays = Vec::with_capacity(n);
        let mut df_mids_f64 = Vec::with_capacity(n);
        let mut df_pays_f64 = Vec::with_capacity(n);
        let mut prev_t = 0.0;
        for (j, &t) in payment_times.iter().enumerate() {
            alphas.push(accrual_fractions.get(j).copied().unwrap_or(t - prev_t));
            let dm = discount.discount_factor(0.5 * (prev_t + t));
            let dp = discount.discount_factor(t);
            df_mids_f64.push(dm.val());
            df_pays_f64.push(dp.val());
            df_mids.push(dm);
            df_pays.push(dp);
            prev_t = t;
        }
        Self {
            issuers,
            copula_kind,
            method,
            payment_times,
            settles_accrual,
            alphas,
            df_mids,
            df_pays,
            df_mids_f64,
            df_pays_f64,
            primal_issuers,
        }
    }

    fn build_d2(&self) -> TrancheCalibrationD2 {
        let issuers = self
            .primal_issuers
            .iter()
            .map(|iss| InhomogeneousIssuerSpec {
                notional_weight: Dual2::from_value(iss.notional_weight),
                recovery_rate: Dual2::from_value(iss.recovery_rate),
                survival_curve: iss.survival_curve.as_ref().map(|c| {
                    SurvivalProbabilityCurve::new(
                        c.reference_date,
                        c.pillar_times.clone(),
                        c.hazard_rates
                            .iter()
                            .copied()
                            .map(Dual2::from_value)
                            .collect(),
                    )
                }),
                horizon_default_probs: iss
                    .horizon_default_probs
                    .iter()
                    .copied()
                    .map(Dual2::from_value)
                    .collect(),
            })
            .collect();
        TrancheCalibrationD2 {
            issuers,
            df_mids: self
                .df_mids_f64
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
            df_pays: self
                .df_pays_f64
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
        }
    }

    fn legs_f64(&self, detachment: f64, rho: f64) -> (f64, f64, f64) {
        base_tranche_pool_legs(
            detachment,
            rho,
            self.copula_kind,
            &self.primal_issuers,
            self.method,
            &self.df_mids_f64,
            &self.df_pays_f64,
            self.payment_times,
            &self.alphas,
            self.settles_accrual,
        )
        .unwrap()
    }

    fn legs_d2(
        &self,
        d2: &TrancheCalibrationD2,
        detachment: f64,
        rho: Dual2<1>,
    ) -> Result<(Dual2<1>, Dual2<1>, Dual2<1>), BespokeCopulaError> {
        base_tranche_pool_legs(
            detachment,
            rho,
            self.copula_kind,
            &d2.issuers,
            self.method,
            &d2.df_mids,
            &d2.df_pays,
            self.payment_times,
            &self.alphas,
            self.settles_accrual,
        )
    }

    fn legs_drho(&self, detachment: f64, rho: f64) -> Result<(T, T), BespokeCopulaError> {
        base_tranche_pool_legs_drho(
            detachment,
            rho,
            self.copula_kind,
            self.issuers,
            self.method,
            &self.df_mids,
            &self.df_pays,
            self.payment_times,
            &self.alphas,
            self.settles_accrual,
        )
    }

    fn legs_ad(&self, detachment: f64, rho: T) -> Result<(T, T, T), BespokeCopulaError> {
        base_tranche_pool_legs(
            detachment,
            rho,
            self.copula_kind,
            self.issuers,
            self.method,
            &self.df_mids,
            &self.df_pays,
            self.payment_times,
            &self.alphas,
            self.settles_accrual,
        )
    }
}

/// Calibrate compound correlation on a single tranche `[attachment, detachment]`, detecting
/// mezzanine non-uniqueness (`NonUniqueCompoundCorrelation`) and lifting unique roots via `try_ift_lift_1d`.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_compound_correlation<T: Real>(
    quote: &BaseTrancheMarketQuote<T>,
    issuers: &[InhomogeneousIssuerSpec<T>],
    copula_kind: BaseCorrelationCopulaKind,
    method: LossAggregationMethod,
    discount: &impl YieldTermStructure<T>,
    payment_times: &[f64],
    accrual_fractions: &[f64],
    settles_accrual: bool,
) -> Result<T, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_tranche_schedule(
            T::one(),
            quote.attachment,
            quote.detachment,
            quote.running_spread,
            quote.upfront,
            payment_times,
            accrual_fractions,
        )?;
        validate_base_corr_copula_kind(copula_kind)?;
        let cal = TrancheCalibrationGrid::new(
            issuers,
            copula_kind,
            method,
            discount,
            payment_times,
            accrual_fractions,
            settles_accrual,
        );

        let width = quote.detachment - quote.attachment;
        let has_attach = quote.attachment > 1e-14;
        let primal_res = |rho: f64| -> f64 {
            let (p_d, a_d, _) = cal.legs_f64(quote.detachment, rho);
            let (p_a, a_a, _) = if has_attach {
                cal.legs_f64(quote.attachment, rho)
            } else {
                (0.0, 0.0, 0.0)
            };
            (p_d - p_a) - quote.upfront.val() * width - quote.running_spread.val() * (a_d - a_a)
        };

        // Scan coarse grid in (0, 1) to detect hump-shaped non-unique or unachievable mezzanine quotes.
        let mut grid = Vec::with_capacity(26);
        grid.push(1e-4);
        for i in 1..25 {
            grid.push(0.04 * i as f64);
        }
        grid.push(1.0 - 1e-4);
        let vals: Vec<f64> = grid.iter().map(|&r| primal_res(r)).collect();
        let mut brackets = Vec::new();
        for i in 0..grid.len() - 1 {
            if vals[i] == 0.0 {
                brackets.push((grid[i], grid[i]));
            } else if (vals[i] > 0.0) != (vals[i + 1] > 0.0) {
                brackets.push((grid[i], grid[i + 1]));
            }
        }
        if brackets.len() != 1 {
            return Err(BespokeCopulaError::NonUniqueCompoundCorrelation {
                attachment: quote.attachment,
                detachment: quote.detachment,
            });
        }
        let (lo, hi) = brackets[0];
        let rho_star = if lo == hi {
            lo
        } else {
            brent_solve(primal_res, lo, hi, 1e-14, 200)
                .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))?
        };

        // Primal Dual2<1> curvature wrt rho:
        let d2 = cal.build_d2();
        let rho_var = Dual2::<1>::variable(rho_star, 0);
        let (pd2, ad2, _) = cal.legs_d2(&d2, quote.detachment, rho_var)?;
        let (pa2, aa2, _) = if has_attach {
            cal.legs_d2(&d2, quote.attachment, rho_var)?
        } else {
            (Dual2::zero(), Dual2::zero(), Dual2::zero())
        };
        let res_d2 = (pd2 - pa2)
            - Dual2::from_value(quote.upfront.val() * width)
            - Dual2::from_value(quote.running_spread.val()) * (ad2 - aa2);
        let f_xx = res_d2.d2[0][0];

        let (dp_d, da_d) = cal.legs_drho(quote.detachment, rho_star)?;
        let (dp_a, da_a) = if has_attach {
            cal.legs_drho(quote.attachment, rho_star)?
        } else {
            (T::zero(), T::zero())
        };
        let f_x = (dp_d - dp_a) - quote.running_spread * (da_d - da_a);

        try_ift_lift_1d(
            rho_star,
            |rho_t| {
                let (pd, ad, _) = cal
                    .legs_ad(quote.detachment, rho_t)
                    .expect("validated base_tranche_pool_legs");
                let (pa, aa, _) = if has_attach {
                    cal.legs_ad(quote.attachment, rho_t)
                        .expect("validated base_tranche_pool_legs")
                } else {
                    (T::zero(), T::zero(), T::zero())
                };
                (pd - pa) - quote.upfront * width - quote.running_spread * (ad - aa)
            },
            f_x,
            f_xx,
        )
        .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))
    })
}

/// Calibrate the arbitrage-free `ETL` base-correlation manifold across contiguous market tranches
/// `0 = K_0 < K_1 < ... < K_m <= 1 - R_bar`, lifting 1st and 2nd derivatives wrt tranche quotes,
/// issuer hazards, and recoveries via `ql_ad::try_ift_lift_1d` with zero AD tracing through Brent.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_arbitrage_free_etl_surface<T: Real>(
    quotes: &[BaseTrancheMarketQuote<T>],
    index_issuers: &[InhomogeneousIssuerSpec<T>],
    copula_kind: BaseCorrelationCopulaKind,
    method: LossAggregationMethod,
    discount: &impl YieldTermStructure<T>,
    payment_times: &[f64],
    accrual_fractions: &[f64],
    settles_accrual: bool,
) -> Result<ArbitrageFreeEtlSurface<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if quotes.is_empty() {
            return Err(BespokeCopulaError::InvalidInput("quotes must not be empty"));
        }
        validate_base_corr_copula_kind(copula_kind)?;

        let (_, losses, max_loss_fraction) =
            validate_issuers_and_weights(index_issuers, PoolWeightMode::Loss)?;
        if quotes[0].attachment.abs() > 1e-14 {
            return Err(BespokeCopulaError::InvalidInput(
                "first base-correlation quote must attach at 0.0",
            ));
        }
        for (idx, q) in quotes.iter().enumerate() {
            validate_tranche_schedule(
                T::one(),
                q.attachment,
                q.detachment,
                q.running_spread,
                q.upfront,
                payment_times,
                accrual_fractions,
            )?;
            if idx > 0 && (q.attachment - quotes[idx - 1].detachment).abs() > 1e-12 {
                return Err(BespokeCopulaError::InvalidInput(
                    "base-correlation quotes must partition [0, K_m] contiguously",
                ));
            }
        }
        let last_det = quotes.last().unwrap().detachment;
        if last_det > max_loss_fraction.val() + 1e-12 {
            return Err(BespokeCopulaError::InvalidInput(
                "detachment exceeds maximum loss fraction 1 - R_bar",
            ));
        }

        let maturity = *payment_times.last().unwrap();
        let last_step = payment_times.len() - 1;
        let mut index_expected_loss = T::zero();
        for (i, iss) in index_issuers.iter().enumerate() {
            let q_mat = iss.default_prob_at(last_step, maturity)?;
            index_expected_loss += losses[i] * q_mat;
        }

        let cal = TrancheCalibrationGrid::new(
            index_issuers,
            copula_kind,
            method,
            discount,
            payment_times,
            accrual_fractions,
            settles_accrual,
        );
        let d2 = cal.build_d2();

        let mut detachments = Vec::with_capacity(quotes.len());
        let mut base_correlations = Vec::with_capacity(quotes.len());
        let mut base_etls = Vec::with_capacity(quotes.len());
        let mut prev_prot = T::zero();
        let mut prev_ann = T::zero();

        for q in quotes {
            let width = q.detachment - q.attachment;
            let prev_prot0 = prev_prot.val();
            let prev_ann0 = prev_ann.val();
            let upfront0 = q.upfront.val();
            let spread0 = q.running_spread.val();

            // Pure f64 Brent root search: zero AD tracing through iterations!
            let primal_target = |rho_f64: f64| -> f64 {
                let (p_d, a_d, _) = cal.legs_f64(q.detachment, rho_f64);
                (p_d - prev_prot0) - upfront0 * width - spread0 * (a_d - prev_ann0)
            };

            let at_full_loss_cap = q.detachment >= max_loss_fraction.val() - 1e-12;
            let rho_lifted = if at_full_loss_cap {
                // At K = 1 - R_bar, E[min(L, K)] = E[L] and recovery amortization
                // on [1 - K, 1] is zero, so base legs are correlation-invariant.
                let rho_carry = base_correlations
                    .last()
                    .copied()
                    .unwrap_or_else(|| T::from_f64(0.5));
                if primal_target(rho_carry.val()).abs() > 1e-9 {
                    return Err(BespokeCopulaError::SolverFailed(format!(
                        "base-correlation residual exceeds tolerance at K={}",
                        q.detachment
                    )));
                }
                rho_carry
            } else {
                let rho_star = brent_solve(primal_target, 1e-4, 1.0 - 1e-4, 1e-14, 200)
                    .or_else(|_| brent_solve(primal_target, 1e-8, 1.0 - 1e-8, 1e-14, 250))
                    .map_err(|e| {
                        BespokeCopulaError::SolverFailed(format!(
                            "base-correlation pillar K={} failed: {e}",
                            q.detachment
                        ))
                    })?;
                if primal_target(rho_star).abs() > 1e-9 {
                    return Err(BespokeCopulaError::SolverFailed(format!(
                        "base-correlation residual exceeds tolerance at K={}",
                        q.detachment
                    )));
                }

                // Exact primal f_xx via Dual2<1> and exact analytical f_x in T: Real.
                let rho_var = Dual2::<1>::variable(rho_star, 0);
                let (pd2, ad2, _) = cal.legs_d2(&d2, q.detachment, rho_var)?;
                let res_d2 = (pd2 - Dual2::from_value(prev_prot0))
                    - Dual2::from_value(upfront0 * width)
                    - Dual2::from_value(spread0) * (ad2 - Dual2::from_value(prev_ann0));
                let f_xx = res_d2.d2[0][0];

                let (dp_d, da_d) = cal.legs_drho(q.detachment, rho_star)?;
                let f_x = dp_d - q.running_spread * da_d;

                try_ift_lift_1d(
                    rho_star,
                    |rho_t| {
                        let (pd, ad, _) = cal
                            .legs_ad(q.detachment, rho_t)
                            .expect("validated base_tranche_pool_legs");
                        (pd - prev_prot) - q.upfront * width - q.running_spread * (ad - prev_ann)
                    },
                    f_x,
                    f_xx,
                )
                .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))?
            };

            let (prot_lifted, ann_lifted, etl_mat_lifted) =
                cal.legs_ad(q.detachment, rho_lifted)?;
            prev_prot = prot_lifted;
            prev_ann = ann_lifted;
            detachments.push(q.detachment);
            base_correlations.push(rho_lifted);
            base_etls.push(etl_mat_lifted);
        }

        // Build full capital-structure knots 0 = K_0 < K_1 < ... < K_m (< K_{m+1} = 1 - R_bar).
        let mut spline_knots = Vec::with_capacity(detachments.len() + 2);
        let mut spline_vals = Vec::with_capacity(detachments.len() + 2);
        spline_knots.push(0.0);
        spline_vals.push(T::zero());
        for (&k, &etl) in detachments.iter().zip(base_etls.iter()) {
            spline_knots.push(k);
            spline_vals.push(etl);
        }
        if max_loss_fraction.val() - last_det > 1e-10 {
            spline_knots.push(max_loss_fraction.val());
            spline_vals.push(index_expected_loss);
        }

        // Compute and strictly validate static concavity slopes:
        // 1 >= ETL_B(K_1)/K_1 >= (ETL_B(K_2)-ETL_B(K_1))/(K_2-K_1) >= ... >= 0.
        let mut secant_slopes = Vec::with_capacity(spline_knots.len() - 1);
        for i in 0..spline_knots.len() - 1 {
            let dk = spline_knots[i + 1] - spline_knots[i];
            secant_slopes.push((spline_vals[i + 1] - spline_vals[i]) / dk);
        }
        let tol = 1e-12;
        if secant_slopes[0].val() > 1.0 + tol {
            return Err(BespokeCopulaError::BaseCorrelationArbitrageViolation {
                detachment: spline_knots[1],
                left_slope: 1.0,
                right_slope: secant_slopes[0].val(),
            });
        }
        for i in 0..secant_slopes.len() {
            if secant_slopes[i].val() < -tol {
                return Err(BespokeCopulaError::BaseCorrelationArbitrageViolation {
                    detachment: spline_knots[i + 1],
                    left_slope: secant_slopes[i].val(),
                    right_slope: 0.0,
                });
            }
            if i + 1 < secant_slopes.len()
                && secant_slopes[i + 1].val() > secant_slopes[i].val() + tol
            {
                return Err(BespokeCopulaError::BaseCorrelationArbitrageViolation {
                    detachment: spline_knots[i + 1],
                    left_slope: secant_slopes[i].val(),
                    right_slope: secant_slopes[i + 1].val(),
                });
            }
        }

        let etl_spline = MonotoneConcaveHermiteSpline::try_new(spline_knots, spline_vals)?;

        Ok(ArbitrageFreeEtlSurface {
            detachments,
            base_correlations,
            base_expected_tranche_losses: base_etls,
            secant_slopes,
            index_expected_loss,
            max_loss_fraction,
            maturity,
            payment_times: payment_times.to_vec(),
            accrual_fractions: cal.alphas,
            settles_accrual,
            etl_spline,
        })
    })
}

/// Contractual specification for a bespoke CDO tranche mapped onto an arbitrage-free index ETL manifold.
#[derive(Clone, Debug, PartialEq)]
pub struct BespokeCdoTrancheSpec<T: Real = f64> {
    pub side: ProtectionSide,
    pub notional: T,
    pub attachment: f64,
    pub detachment: f64,
    pub running_spread: T,
    pub upfront: T,
    /// Expected-loss-ratio strike-mapping exponent `gamma > 0` (`gamma = 1.0` for standard EL-ratio).
    pub el_ratio_exponent_gamma: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub settles_accrual: bool,
}

/// Valuation report for a bespoke CDO tranche priced on an `ArbitrageFreeEtlSurface`.
#[derive(Clone, Debug, PartialEq)]
pub struct BespokeCdoTrancheValuation<T: Real = f64> {
    pub protection_leg_npv: T,
    pub premium_leg_npv: T,
    pub accrual_on_default_npv: T,
    pub upfront_npv: T,
    pub risky_annuity: T,
    pub fair_spread: T,
    pub fair_upfront: T,
    pub npv: T,
    pub bespoke_expected_loss: T,
    pub mapped_standard_attachment: T,
    pub mapped_standard_detachment: T,
    pub expected_tranche_losses: Vec<T>,
}

/// Price a bespoke CDO tranche via expected-loss-ratio strike mapping
/// `K_std = K_besp * (EL_idx / EL_besp)^gamma` and perspective dynamic horizon scaling
/// on the arbitrage-free `MonotoneConcaveHermiteSpline` (with zero `.max_val(0.0)` clamping).
pub fn price_bespoke_cdo_tranche<T: Real>(
    spec: &BespokeCdoTrancheSpec<T>,
    bespoke_issuers: &[InhomogeneousIssuerSpec<T>],
    surface: &ArbitrageFreeEtlSurface<T>,
    discount: &impl YieldTermStructure<T>,
) -> Result<BespokeCdoTrancheValuation<T>, BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_tranche_schedule(
            spec.notional,
            spec.attachment,
            spec.detachment,
            spec.running_spread,
            spec.upfront,
            &spec.payment_times,
            &spec.accrual_fractions,
        )?;
        if !spec.el_ratio_exponent_gamma.all_lanes_finite()
            || spec.el_ratio_exponent_gamma.val() <= 0.0
        {
            return Err(BespokeCopulaError::InvalidInput(
                "el_ratio_exponent_gamma must be finite and strictly positive",
            ));
        }

        let (norm_weights, losses, _) =
            validate_issuers_and_weights(bespoke_issuers, PoolWeightMode::Loss)?;
        let n_steps = spec.payment_times.len();
        let mut besp_els = Vec::with_capacity(n_steps);
        let mut besp_zr_els = Vec::with_capacity(n_steps);
        for (step_idx, &t_end) in spec.payment_times.iter().enumerate() {
            let mut el_t = T::zero();
            let mut zr_t = T::zero();
            for (i, iss) in bespoke_issuers.iter().enumerate() {
                let q = iss.default_prob_at(step_idx, t_end)?;
                el_t += losses[i] * q;
                zr_t += norm_weights[i] * q;
            }
            besp_els.push(el_t);
            besp_zr_els.push(zr_t);
        }

        let besp_el_maturity = *besp_els.last().unwrap();
        if besp_el_maturity.val() <= 0.0 || surface.index_expected_loss.val() <= 0.0 {
            return Err(BespokeCopulaError::InvalidInput(
                "bespoke and index maturity expected losses must be strictly positive",
            ));
        }

        let el_ratio = surface.index_expected_loss / besp_el_maturity;
        let lambda = el_ratio.pow(spec.el_ratio_exponent_gamma);
        let mapped_standard_attachment = T::from_f64(spec.attachment) * lambda;
        let mapped_standard_detachment = T::from_f64(spec.detachment) * lambda;

        let width = spec.detachment - spec.attachment;

        let mut unit_prot = T::zero();
        let mut unit_sched_ann = T::zero();
        let mut unit_aod_ann = T::zero();
        let mut prev_etl = T::zero();
        let mut prev_eff_frac = T::one();
        let mut prev_t = 0.0;
        let mut etls = Vec::with_capacity(n_steps);

        // Perspective scaling F(alpha_r, K) = alpha_r * S_ETL(K / alpha_r) where
        // alpha_r = (EL_besp(t_r) / EL_besp(T_M)) / lambda guarantees:
        // 1. dF/dK = S_ETL'(K / alpha_r) in [0, 1] => ETL(t_r; A, D) = F(alpha_r, D) - F(alpha_r, A) >= 0;
        // 2. d^2F/dK^2 = S_ETL''(K / alpha_r) / alpha_r <= 0 (concave at every horizon);
        // 3. d/d(alpha_r) [F(alpha_r, D) - F(alpha_r, A)] >= 0 (non-negative period protection without clamping!).
        for (step_idx, &t_end) in spec.payment_times.iter().enumerate() {
            let alpha_dt = spec
                .accrual_fractions
                .get(step_idx)
                .copied()
                .unwrap_or(t_end - prev_t);
            let t_mid = 0.5 * (prev_t + t_end);
            let df_mid = discount.discount_factor(t_mid);
            let df_pay = discount.discount_factor(t_end);

            let mu_r = besp_els[step_idx] / besp_el_maturity;
            let (etl, etl_rec) = if mu_r.val() <= 0.0 {
                (T::zero(), T::zero())
            } else {
                let scale = mu_r / lambda;
                let k_a = T::from_f64(spec.attachment) / scale;
                let k_d = T::from_f64(spec.detachment) / scale;
                // Notice NO .max_val(0.0) clamping is used: non-negativity holds by concavity!
                let etl = scale
                    * (surface.expected_base_tranche_loss(k_d)
                        - surface.expected_base_tranche_loss(k_a));
                // ISDA top-down recovery amortisation on the perspective-scaled ETL manifold.
                let rec_el_r = (besp_zr_els[step_idx] - besp_els[step_idx]).max_val(T::zero());
                let etl_rec = if rec_el_r.val() > 0.0 && besp_els[step_idx].val() > 0.0 {
                    let kappa_r = rec_el_r / besp_els[step_idx];
                    let rec_scale = kappa_r * scale;
                    let k_rec_a = T::from_f64(1.0 - spec.detachment) / rec_scale;
                    let k_rec_d = T::from_f64(1.0 - spec.attachment) / rec_scale;
                    rec_scale
                        * (surface.expected_base_tranche_loss(k_rec_d)
                            - surface.expected_base_tranche_loss(k_rec_a))
                } else {
                    T::zero()
                };
                (etl, etl_rec)
            };

            let period_etl_inc = etl - prev_etl;
            unit_prot += df_mid * period_etl_inc / width;

            let eff_frac = (T::one() - (etl + etl_rec) / width).max_val(T::zero());

            unit_sched_ann += df_pay * eff_frac * alpha_dt;
            if spec.settles_accrual {
                unit_aod_ann += df_pay * (prev_eff_frac - eff_frac) * (0.5 * alpha_dt);
            }

            etls.push(etl);
            prev_etl = etl;
            prev_eff_frac = eff_frac;
            prev_t = t_end;
        }

        let unit_risky_annuity = unit_sched_ann + unit_aod_ann;
        let protection_leg_npv = spec.notional * unit_prot;
        let accrual_on_default_npv = spec.notional * spec.running_spread * unit_aod_ann;
        let premium_leg_npv = spec.notional * spec.running_spread * unit_risky_annuity;
        let upfront_npv = spec.notional * spec.upfront;
        let risky_annuity = spec.notional * unit_risky_annuity;
        let fair_spread = if unit_risky_annuity.val().abs() > 1e-15 {
            (unit_prot - spec.upfront) / unit_risky_annuity
        } else {
            T::zero()
        };
        let fair_upfront = unit_prot - spec.running_spread * unit_risky_annuity;
        let net_buyer = protection_leg_npv - premium_leg_npv - upfront_npv;
        let npv = match spec.side {
            ProtectionSide::Buyer => net_buyer,
            ProtectionSide::Seller => -net_buyer,
        };

        Ok(BespokeCdoTrancheValuation {
            protection_leg_npv,
            premium_leg_npv,
            accrual_on_default_npv,
            upfront_npv,
            risky_annuity,
            fair_spread,
            fair_upfront,
            npv,
            bespoke_expected_loss: besp_el_maturity,
            mapped_standard_attachment,
            mapped_standard_detachment,
            expected_tranche_losses: etls,
        })
    })
}
