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
//! - Arbitrage-free `ETL` base-correlation calibration with implicit
//!   differentiation of the pool cashflows, static concavity
//!   verification, shape-preserving monotone-concave Hermite interpolation
//!   (without `.max_val(0.0)` clamping), and expected-loss-ratio bespoke mapping.

use crate::{ProtectionSide, SurvivalProbabilityCurve};
use ql_ad::{Dual, Real, ScaledJetCoeff, try_ift_lift_1d_fallible, try_ift_lift_1d_iterated};
use ql_curves::YieldTermStructure;
use ql_math::{brent_solve, inv_norm_cdf};
use std::borrow::Cow;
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

    pub(crate) fn default_prob_at(&self, step_idx: usize, t: f64) -> Result<T, BespokeCopulaError> {
        let q = if let Some(curve) = &self.survival_curve {
            curve
                .validate_nodes()
                .map_err(|_| BespokeCopulaError::InvalidInput("invalid issuer survival curve"))?;
            curve.default_probability(0.0, t)
        } else if let Some(&prob) = self.horizon_default_probs.get(step_idx) {
            if step_idx > 0 && prob.val() < self.horizon_default_probs[step_idx - 1].val() {
                return Err(BespokeCopulaError::InvalidInput(
                    "cumulative issuer default probabilities must be nondecreasing",
                ));
            }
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

    fn detached<U: Real>(&self) -> InhomogeneousIssuerSpec<U> {
        let c = |x: &T| U::from_f64(x.val());
        InhomogeneousIssuerSpec {
            notional_weight: c(&self.notional_weight),
            recovery_rate: c(&self.recovery_rate),
            survival_curve: self.survival_curve.as_ref().map(|curve| {
                SurvivalProbabilityCurve::new(
                    curve.reference_date,
                    curve.pillar_times.clone(),
                    curve.hazard_rates.iter().map(c).collect(),
                )
            }),
            horizon_default_probs: self.horizon_default_probs.iter().map(c).collect(),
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

/// Standard Student cumulative probability and derivatives, or NaN on invalid inputs.
pub fn student_t_cdf_exact<T: Real>(x: T, nu: f64) -> T {
    ql_math::student_t_cdf(x, nu).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

fn student_t_pdf_f64(x: f64, nu: f64) -> f64 {
    if x.is_infinite() {
        0.
    } else {
        ql_math::student_t_pdf(x, nu).unwrap_or(f64::NAN)
    }
}

fn inv_student_t_cdf_f64(p: f64, nu: f64) -> f64 {
    if p <= 0. {
        f64::NEG_INFINITY
    } else if p >= 1. {
        f64::INFINITY
    } else {
        ql_math::student_t_quantile(p, nu).unwrap_or(f64::NAN)
    }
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
    ql_math::student_t_quantile(p, nu).map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))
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

pub(crate) fn gaussian_factor_quad_nodes(max_beta: f64) -> (&'static [f64], &'static [f64]) {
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
    if th0 <= 0.02 {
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
        // Clean Horner form for (e^x - 1)/x = sum_{m=0}^{14} x^m / (m+1)!
        let mut s = T::from_f64(1.0 / 15.0);
        for m in (1..15).rev() {
            s = T::one() + x * s / ((m + 1) as f64);
        }
        s
    } else {
        x.exp_m1() / x
    }
}

// ============================================================================
// Conditional Loss Aggregation Engines: Mean-Preserving Bucketing & Lattice FFT
// ============================================================================

fn inactive_bucket<T: Real>(mass: T, moment: T) -> bool {
    !T::needs_second_order()
        && crate::affine_default_cash::passive_zero(mass)
        && crate::affine_default_cash::passive_zero(moment)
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

fn validate_buckets<T>(buckets: usize) -> Result<(), BespokeCopulaError> {
    if buckets == 0
        || buckets
            .checked_add(1)
            .is_none_or(|n| std::alloc::Layout::array::<T>(n).is_err())
    {
        return Err(BespokeCopulaError::InvalidInput(
            "invalid Hull-White bucket count",
        ));
    }
    Ok(())
}

fn bucket_vec<F: Real>(len: usize) -> Result<Vec<F>, BespokeCopulaError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| BespokeCopulaError::InvalidInput("cannot allocate credit loss grid"))?;
    values.resize(len, F::zero());
    Ok(values)
}

fn collapsed_loss_grid<T: Real>(
    size: usize,
    losses: &[T],
    probabilities: &[T],
) -> Result<(Vec<T>, Vec<T>), BespokeCopulaError> {
    let mut levels = bucket_vec(size)?;
    let mut mass = bucket_vec(size)?;
    // At zero exposure the entire first-order loss is in this atom.
    levels[0] = losses
        .iter()
        .zip(probabilities)
        .fold(T::zero(), |s, (&l, &p)| s + l * p);
    mass[0] = T::one();
    Ok((levels, mass))
}

#[inline]
fn fft_grid_size(n_issuers: usize, grid_power: u32) -> Result<usize, BespokeCopulaError> {
    if !(4..=20).contains(&grid_power) {
        return Err(BespokeCopulaError::InvalidInput(
            "ExactLatticeFft requires grid_power in 4..=20",
        ));
    }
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

fn finalize_hw_bucket_levels<T: Real>(mass: Vec<T>, mut levels: Vec<T>, h: T) -> (Vec<T>, Vec<T>) {
    for (b, (&m, level)) in mass.iter().zip(&mut levels).enumerate() {
        *level = if m.val() > 0.0 {
            *level / m
        } else if b == 0 {
            T::zero()
        } else {
            h * (b as f64 - 0.5)
        };
    }
    (levels, mass)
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
        validate_buckets::<T>(buckets)?;
        let l_max = validate_conditional_loss_inputs(losses, cond_probs)?;
        if l_max.val() <= 0.0 {
            return collapsed_loss_grid(buckets + 1, losses, cond_probs);
        }
        let h = l_max / (buckets as f64);
        let mut workspace = BucketWorkspace::new(buckets)?;
        let mut accum_mass = bucket_vec(buckets + 1)?;
        let mut accum_mom = bucket_vec(buckets + 1)?;
        workspace.accumulate(
            losses,
            cond_probs,
            h,
            T::one(),
            &mut accum_mass,
            &mut accum_mom,
        );
        let (levels, mass) = finalize_hw_bucket_levels(accum_mass, accum_mom, h);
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

struct BucketWorkspace<F> {
    mass: Vec<F>,
    mom: Vec<F>,
    next_mass: Vec<F>,
    next_mom: Vec<F>,
}

impl<F: Real> BucketWorkspace<F> {
    fn new(buckets: usize) -> Result<Self, BespokeCopulaError> {
        Ok(Self {
            mass: bucket_vec(buckets + 1)?,
            mom: bucket_vec(buckets + 1)?,
            next_mass: bucket_vec(buckets + 1)?,
            next_mom: bucket_vec(buckets + 1)?,
        })
    }

    /// Hull & White (2004) 2-state `(mass[b], mom[b] = mass[b] * mean_loss[b])` recursion
    /// accumulating `scenario_weight * (mass, mom)` into `(accum_mass, accum_mom)` with zero
    /// divisions inside the issuer loop.
    fn accumulate(
        &mut self,
        losses: &[F],
        cond_probs: &[F],
        h: F,
        scenario_weight: F,
        accum_mass: &mut [F],
        accum_mom: &mut [F],
    ) {
        let Self {
            mass,
            mom,
            next_mass,
            next_mom,
        } = self;
        let buckets = mass.len() - 1;
        mass[0] = F::one();
        mom[0] = F::zero();
        let h_val = h.val();
        if h_val <= 0.0 {
            let mean = losses
                .iter()
                .zip(cond_probs.iter())
                .fold(F::zero(), |acc, (&ell, &p)| acc + ell * p);
            accum_mass[0] += scenario_weight;
            accum_mom[0] += scenario_weight * mean;
            return;
        }
        let mut max_active = 0usize;
        for (ell, &p_i) in losses.iter().copied().zip(cond_probs.iter()) {
            if ell.val() <= 0.0 && !ell.has_nonzero_derivative_lanes() && !F::needs_second_order() {
                continue;
            }
            let ell_val = ell.val().max(0.0);
            let one_minus_p = F::one() - p_i;
            let mut next_max = max_active;
            next_mass[..=max_active].fill(F::zero());
            next_mom[..=max_active].fill(F::zero());
            for b in 0..=max_active {
                let m_b = mass[b];
                let mom_b = mom[b];
                if inactive_bucket(m_b, mom_b) {
                    continue;
                }
                let m_val = m_b.val();
                let a_b_val = if m_val > 0.0 {
                    (mom_b.val() / m_val).max(0.0)
                } else if b == 0 {
                    0.0
                } else {
                    (b as f64 - 0.5) * h_val
                };
                let u = hw_bucket_index(a_b_val + ell_val, h_val, buckets);
                if u > next_max {
                    next_mass[next_max + 1..=u].fill(F::zero());
                    next_mom[next_max + 1..=u].fill(F::zero());
                    next_max = u;
                }
                next_mass[b] += m_b * one_minus_p;
                next_mom[b] += mom_b * one_minus_p;
                next_mass[u] += m_b * p_i;
                next_mom[u] += (mom_b + m_b * ell) * p_i;
            }
            max_active = next_max;
            std::mem::swap(mass, next_mass);
            std::mem::swap(mom, next_mom);
        }
        for b in 0..=max_active {
            accum_mass[b] += scenario_weight * mass[b];
            accum_mom[b] += scenario_weight * mom[b];
        }
    }
}

// Store phi - 1. In a rare-default portfolio the change in the real
// component of phi can be much smaller than one ulp of its unit atom.
#[derive(Clone, Copy)]
struct CenteredCf<F> {
    re: F,
    im: F,
}

impl<F: Real> CenteredCf<F> {
    fn zero() -> Self {
        Self {
            re: F::zero(),
            im: F::zero(),
        }
    }

    fn split(freq: usize, bin: usize, lower: F, upper: F, cos: &[f64], sin: &[f64]) -> Self {
        let mask = cos.len() - 1;
        let a = freq.wrapping_mul(bin) & mask;
        let b = (a + freq) & mask;
        Self {
            re: lower * (cos[a] - 1.0) + upper * (cos[b] - 1.0),
            im: lower * sin[a] + upper * sin[b],
        }
    }

    fn weighted(self, weight: F) -> Self {
        Self {
            re: self.re * weight,
            im: self.im * weight,
        }
    }

    // (1+a)(1+b)-1 = a(1+b)+b.
    fn product(self, b: Self) -> Self {
        let real = F::one() + b.re;
        Self {
            re: self.re * real - self.im * b.im + b.re,
            im: self.im * real + self.re * b.im + b.im,
        }
    }

    fn accumulate(self, freq: usize, re: &mut [F], im: &mut [F]) {
        re[freq] += self.re;
        im[freq] += self.im;
        let mirror = re.len() - freq;
        if mirror != freq {
            re[mirror] += self.re;
            im[mirror] -= self.im;
        }
    }
}

fn invert_centered_cf<F: Real>(re: &mut [F], im: &mut [F], unit_cos: &[f64], unit_sin: &[f64]) {
    // At frequency zero the centered transform vanishes. Use this slot
    // for the quadrature mass and restore it at loss zero after inversion.
    let mass = std::mem::replace(&mut re[0], F::zero());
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
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let tw_idx = k * step;
                let wr = unit_cos[tw_idx];
                let wi = -unit_sin[tw_idx];
                let a = start + k;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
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
    for r in re.iter_mut() {
        *r = *r * (1.0 / n as f64);
    }
    re[0] += mass;
}

/// Exact Laurent-Gregory characteristic-function radix-2 IFFT conditional loss engine.
pub fn laurent_gregory_lattice_fft<T: Real>(
    losses: &[T],
    cond_probs: &[T],
    grid_power: u32,
) -> Result<(Vec<T>, Vec<T>), BespokeCopulaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let l_max = validate_conditional_loss_inputs(losses, cond_probs)?;
        let n_issuers = losses.len();
        let k_fft = fft_grid_size(n_issuers, grid_power)?;
        if l_max.val() <= 0.0 {
            return collapsed_loss_grid(k_fft, losses, cond_probs);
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
        );
        invert_centered_cf(&mut cf_re, &mut cf_im, &unit_cos, &unit_sin);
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
fn fft_accumulate_cf_into<F: Real>(
    losses: &[F],
    cond_probs: &[F],
    delta_l: F,
    k_fft: usize,
    unit_cos: &[f64],
    unit_sin: &[f64],
    scenario_weight: F,
    accum_cf_re: &mut [F],
    accum_cf_im: &mut [F],
) {
    // Linearity permits one inverse transform across all scenarios.
    let mut splits = Vec::with_capacity(losses.len());
    for (&ell, &p_i) in losses.iter().zip(cond_probs.iter()) {
        if ell.val() == 0.0 && !ell.has_nonzero_derivative_lanes() {
            continue;
        }
        let r = ell / delta_l;
        let u = (r.val().floor() as isize).clamp(0, (k_fft - 2) as isize) as usize;
        let theta = r - F::from_f64(u as f64);
        splits.push((u, p_i * (F::one() - theta), p_i * theta));
    }
    accum_cf_re[0] += scenario_weight;
    for freq in 1..=k_fft / 2 {
        let mut cf = CenteredCf::zero();
        for &(bin, lower, upper) in &splits {
            cf = cf.product(CenteredCf::split(
                freq, bin, lower, upper, unit_cos, unit_sin,
            ));
        }
        cf.weighted(scenario_weight)
            .accumulate(freq, accum_cf_re, accum_cf_im);
    }
}

// ============================================================================
// Conditional Factor Scenarios Across All 5 Copula Families
// ============================================================================

mod mo_rank;
mod rank_curve;
mod rank_factor;
pub(crate) use rank_factor::split_normal_nodes;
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
/// holds on the same nodes used to compute the conditional default probabilities.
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
            let c = student_t_cdf_exact(z, nu_z);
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
    let slope = eval_f64(x).1;
    let inv_den = T::one() / ((T::one() - beta * beta).sqrt() * scale_z);
    try_ift_lift_1d_iterated(x, slope, |x_t| {
        let mut sum = T::zero();
        for (&mq, &wq) in m_tilde_nodes.iter().zip(m_weights.iter()) {
            let z = (x_t - beta * mq) * inv_den;
            sum += student_t_cdf_exact(z, nu_z) * wq;
        }
        sum - q_prob
    })
    .map_err(|e| BespokeCopulaError::SolverFailed(e.to_string()))
}

// The split Student-t rule can have thousands of market nodes per
// frailty node. One-date prices consume these rows as they are generated.
fn visit_scenarios<T: Real>(
    qs: &[T],
    copula: &FactorCopulaFamily<T>,
    mut visit: impl FnMut(ConditionalScenario<T>),
) -> Result<(), BespokeCopulaError> {
    if matches!(
        copula,
        FactorCopulaFamily::StudentT { .. } | FactorCopulaFamily::Gaussian { .. }
    ) {
        rank_factor::visit_normal(&[], qs, copula, rank_factor::sharp(copula), |_, sc| {
            visit(sc)
        })
    } else {
        for sc in build_non_mo_scenarios(qs, copula)? {
            visit(sc);
        }
        Ok(())
    }
}

pub(crate) fn build_non_mo_scenarios<T: Real>(
    default_probs: &[T],
    copula: &FactorCopulaFamily<T>,
) -> Result<Vec<ConditionalScenario<T>>, BespokeCopulaError> {
    if rank_factor::sharp(copula) {
        Ok(rank_factor::paired(&[], default_probs, copula, true)?.1)
    } else {
        build_fixed_scenarios(default_probs, copula)
    }
}

fn build_fixed_scenarios<T: Real>(
    default_probs: &[T],
    copula: &FactorCopulaFamily<T>,
) -> Result<Vec<ConditionalScenario<T>>, BespokeCopulaError> {
    let n = default_probs.len();
    match copula {
        FactorCopulaFamily::Gaussian { .. } | FactorCopulaFamily::StudentT { .. } => {
            Ok(rank_factor::paired(&[], default_probs, copula, false)?.1)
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
                // The Gamma-mixture quadrature uses the independence limit here.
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

// Operational clocks for one issuer. Keep the integrated intensity of each
// driver rather than reconstructing it from a rounded private time.
#[derive(Clone, Copy)]
struct MoMarks<T: Real> {
    hazard: T,
    private: T,
    sector: T,
    system: T,
}

impl<T: Real> MoMarks<T> {
    fn new(hazard: T, system: T, sector: T) -> Result<Self, BespokeCopulaError> {
        let total = T::one() + system + sector;
        if !total.all_lanes_finite() {
            return Err(BespokeCopulaError::InvalidInput(
                "nonfinite Marshall-Olkin total intensity",
            ));
        }
        if hazard.val() == 0. && !hazard.has_nonzero_derivative_lanes() {
            return Ok(Self {
                hazard,
                private: T::zero(),
                sector: T::zero(),
                system: T::zero(),
            });
        }
        let private = hazard / total;
        let mark = |rate: T, other: T| {
            // Differentiate the small remaining share directly when one
            // shock dominates. The product rate × private then hides its risk.
            if rate.val() > 1024. * (1. + other.val()) {
                hazard - ql_math::scaled_math::mul_ratio(hazard, T::one() + other, total)
            } else if private.val().is_normal() && total.val() < 1e100 {
                rate * private
            } else {
                ql_math::scaled_math::mul_ratio(hazard, rate, total)
            }
        };
        Ok(Self {
            hazard,
            private,
            sector: mark(sector, system),
            system: mark(system, sector),
        })
    }

    fn advance(self, dx: Self, u: T) -> Self {
        Self {
            hazard: self.hazard + u * dx.hazard,
            private: self.private + u * dx.private,
            sector: self.sector + u * dx.sector,
            system: self.system + u * dx.system,
        }
    }
}

// Each sector is a subsequence of the common clock order. At systemic
// cut r its first members survive and the remaining members default.
struct MoLayout {
    order: Vec<usize>,
    pos: Vec<usize>,
    sectors: Vec<Vec<usize>>,
}
impl MoLayout {
    fn new(order: Vec<usize>, groups: &[usize], n_sectors: usize) -> Self {
        let mut pos = vec![0; order.len()];
        let mut sectors = vec![vec![]; n_sectors];
        for (j, &i) in order.iter().enumerate() {
            pos[i] = j;
            sectors[groups[i]].push(i);
        }
        Self {
            order,
            pos,
            sectors,
        }
    }
    fn split(&self, cut: usize) -> impl Iterator<Item = (&[usize], &[usize])> {
        self.sectors
            .iter()
            .map(move |row| row.split_at(row.partition_point(|&i| self.pos[i] < cut)))
    }
}

struct MoSetup<T: Real> {
    sys_intensity: T,
    sec_intensities: Vec<T>,
    sec_assignments: Vec<usize>,
    marks: Vec<MoMarks<T>>,
    layout: MoLayout,
}

impl<T: Real> MoSetup<T> {
    fn clocks(&self, i: usize, hazard: T) -> Result<MoMarks<T>, BespokeCopulaError> {
        MoMarks::new(
            hazard,
            self.sys_intensity,
            self.sec_intensities[self.sec_assignments[i]],
        )
    }

    fn system_band(&self, cut: usize) -> T {
        shock_band(&self.layout.order, cut, |i| self.marks[i].system)
    }

    fn sector_band(&self, names: &[usize], cut: usize) -> T {
        shock_band(names, cut, |i| self.marks[i].sector)
    }
}

fn shock_band<T: Real>(names: &[usize], cut: usize, clock: impl Fn(usize) -> T) -> T {
    let start = if cut == 0 {
        T::zero()
    } else {
        clock(names[cut - 1])
    };
    if cut == names.len() {
        (-start).exp()
    } else {
        exp_interval_prob(start, clock(names[cut]))
    }
}

fn prepare_marshall_olkin<T: Real>(
    default_probs: &[T],
    systemic_intensity: T,
    sector_intensities: &[T],
    sector_assignments: &[usize],
) -> Result<MoSetup<T>, BespokeCopulaError> {
    prepare_mo_clocks(
        default_probs,
        systemic_intensity,
        sector_intensities,
        sector_assignments,
        |q| {
            if q.val() <= 0.0 {
                T::zero()
            } else {
                -(-q).ln_1p()
            }
        },
    )
}

fn prepare_mo_clocks<T: Real>(
    inputs: &[T],
    systemic_intensity: T,
    sector_intensities: &[T],
    sector_assignments: &[usize],
    hazard: impl Fn(T) -> T,
) -> Result<MoSetup<T>, BespokeCopulaError> {
    let n = inputs.len();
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
    let mut marks = Vec::with_capacity(n);
    for (i, &value) in inputs.iter().enumerate() {
        marks.push(MoMarks::new(
            hazard(value),
            systemic_intensity,
            sec_intensities[sec_assignments[i]],
        )?);
    }
    let mut sorted_issuers: Vec<usize> = (0..n).collect();
    sorted_issuers.sort_by(|&i, &j| {
        let (a, b) = (marks[i], marks[j]);
        a.private
            .val()
            .total_cmp(&b.private.val())
            .then_with(|| a.system.val().total_cmp(&b.system.val()))
            .then_with(|| a.sector.val().total_cmp(&b.sector.val()))
    });
    Ok(MoSetup {
        sys_intensity: systemic_intensity,
        sec_intensities,
        layout: MoLayout::new(sorted_issuers, &sec_assignments, n_sectors),
        sec_assignments,
        marks,
    })
}

#[inline]
fn exp_interval_prob<T: Real>(a: T, b: T) -> T {
    (-a).exp() * (-(a - b).exp_m1())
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
            let k_fft = fft_grid_size(n, grid_power)?;
            if l_max.val() <= 0.0 {
                return collapsed_loss_grid(k_fft, losses, default_probs);
            }
            let delta_l = l_max / ((k_fft - 1 - n) as f64);
            let levels: Vec<T> = (0..k_fft).map(|m| delta_l * (m as f64)).collect();
            let (unit_cos, unit_sin) = build_roots_of_unity(k_fft);
            let mut suffix = vec![CenteredCf::zero(); n + 1];

            // Precompute lattice split (u_i, theta_i) and idiosyncratic default prob 1 - exp(-s_i).
            let mut u_idx = vec![0usize; n];
            let mut theta_i = vec![T::zero(); n];
            let mut p_idio = vec![T::zero(); n];
            for i in 0..n {
                if losses[i].val() > 0.0 || losses[i].has_nonzero_derivative_lanes() {
                    let r = losses[i] / delta_l;
                    let u = (r.val().floor() as isize).clamp(0, (k_fft - 2) as isize) as usize;
                    u_idx[i] = u;
                    theta_i[i] = r - T::from_f64(u as f64);
                }
                p_idio[i] = -(-mo.marks[i].private).exp_m1();
            }

            let mut total_cf_re = vec![T::zero(); k_fft];
            let mut total_cf_im = vec![T::zero(); k_fft];

            // Systemic shock interval r = 0..=n: (a_r, a_{r+1}], with a_0 = 0, a_{1..=n} = sorted thresholds, a_{n+1} = inf.
            for r in 0..=n {
                let w_sys = mo.system_band(r);
                if w_sys.val() == 0.0
                    && !w_sys.has_nonzero_derivative_lanes()
                    && !T::needs_second_order()
                {
                    continue;
                }

                total_cf_re[0] += w_sys;
                let sectors: Vec<_> = mo
                    .layout
                    .split(r)
                    .map(|(alive, killed)| {
                        let weights: Vec<_> = (0..=alive.len())
                            .map(|j| mo.sector_band(alive, j))
                            .collect();
                        (alive, killed, weights)
                    })
                    .collect();

                for freq in 1..=k_fft / 2 {
                    let default_cf = |i: usize| {
                        CenteredCf::split(
                            freq,
                            u_idx[i],
                            T::one() - theta_i[i],
                            theta_i[i],
                            &unit_cos,
                            &unit_sin,
                        )
                    };
                    let mut system = CenteredCf::zero();
                    for (alive, killed, weights) in &sectors {
                        let killed = killed
                            .iter()
                            .fold(CenteredCf::zero(), |cf, &i| cf.product(default_cf(i)));
                        // Sector interval j leaves a prefix of independent
                        // idiosyncratic names and a suffix of certain defaults.
                        suffix[alive.len()] = CenteredCf::zero();
                        for (j, &i) in alive.iter().enumerate().rev() {
                            suffix[j] = suffix[j + 1].product(default_cf(i));
                        }
                        let mut prefix = CenteredCf::zero();
                        let mut sector = CenteredCf::zero();
                        for (j, &weight) in weights.iter().enumerate() {
                            let term = prefix.product(suffix[j]).weighted(weight);
                            sector.re += term.re;
                            sector.im += term.im;
                            if let Some(&i) = alive.get(j) {
                                prefix = prefix.product(default_cf(i).weighted(p_idio[i]));
                            }
                        }
                        system = system.product(killed.product(sector));
                    }
                    system
                        .weighted(w_sys)
                        .accumulate(freq, &mut total_cf_re, &mut total_cf_im);
                }
            }
            invert_centered_cf(&mut total_cf_re, &mut total_cf_im, &unit_cos, &unit_sin);
            Ok((levels, total_cf_re))
        }
        LossAggregationMethod::MeanPreservingBucketing { buckets } => {
            validate_buckets::<T>(buckets)?;
            if l_max.val() <= 0.0 {
                return collapsed_loss_grid(buckets + 1, losses, default_probs);
            }
            let h = l_max / (buckets as f64);
            let h_val = h.val();
            let p_idio: Vec<T> = mo.marks.iter().map(|m| -(-m.private).exp_m1()).collect();

            let mut workspace = BucketWorkspace::new(buckets)?;
            let mut total_mass = bucket_vec(buckets + 1)?;
            let mut total_mom = bucket_vec(buckets + 1)?;
            for r in 0..=n {
                let w_sys = mo.system_band(r);
                if w_sys.val() == 0.0
                    && !w_sys.has_nonzero_derivative_lanes()
                    && !T::needs_second_order()
                {
                    continue;
                }

                // Convolve exact 2-state Hull-White distributions across independent sectors.
                let mut combined_mass = bucket_vec(buckets + 1)?;
                let mut combined_mom = bucket_vec(buckets + 1)?;
                combined_mass[0] = T::one();
                let mut has_combined = false;

                for (alive_g, killed) in mo.layout.split(r) {
                    if alive_g.is_empty() && killed.is_empty() {
                        continue;
                    }
                    let killed_loss_g = killed.iter().fold(T::zero(), |sum, &i| sum + losses[i]);
                    let m_g = alive_g.len();
                    let mut sec_mass = bucket_vec(buckets + 1)?;
                    let mut sec_mom = bucket_vec(buckets + 1)?;
                    for j in 0..=m_g {
                        let wj = mo.sector_band(alive_g, j);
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
                        workspace.accumulate(
                            &sub_losses,
                            &sub_probs,
                            h,
                            wj,
                            &mut sec_mass,
                            &mut sec_mom,
                        );
                    }
                    if !has_combined {
                        combined_mass = sec_mass;
                        combined_mom = sec_mom;
                        has_combined = true;
                    } else {
                        let mut next_mass = bucket_vec(buckets + 1)?;
                        let mut next_mom = bucket_vec(buckets + 1)?;
                        for b1 in 0..=buckets {
                            let m1 = combined_mass[b1];
                            let mom1 = combined_mom[b1];
                            if inactive_bucket(m1, mom1) {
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
                                if inactive_bucket(m2, mom2) {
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
            Ok(finalize_hw_bucket_levels(total_mass, total_mom, h))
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
    if !weight_sum.all_lanes_finite() {
        return Err(BespokeCopulaError::InvalidInput(
            "nonfinite issuer weight sum",
        ));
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
        let q = iss.default_prob_at(step_idx, horizon)?;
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
            if l_max.val() <= 0.0 {
                // Even a collapsed recovery grid requires a valid factor law.
                visit_scenarios(&default_probs, copula, |_| {})?;
            }
            match method {
                LossAggregationMethod::MeanPreservingBucketing { buckets } => {
                    validate_buckets::<T>(buckets)?;
                    if l_max.val() <= 0.0 {
                        collapsed_loss_grid(buckets + 1, &losses, &default_probs)?
                    } else {
                        let h = l_max / (buckets as f64);
                        let mut workspace = BucketWorkspace::new(buckets)?;
                        let mut accum_mass = bucket_vec(buckets + 1)?;
                        let mut accum_mom = bucket_vec(buckets + 1)?;
                        visit_scenarios(&default_probs, copula, |sc| {
                            workspace.accumulate(
                                &losses,
                                &sc.cond_probs,
                                h,
                                sc.weight,
                                &mut accum_mass,
                                &mut accum_mom,
                            );
                        })?;
                        finalize_hw_bucket_levels(accum_mass, accum_mom, h)
                    }
                }
                LossAggregationMethod::ExactLatticeFft { grid_power } => {
                    let k_fft = fft_grid_size(n, grid_power)?;
                    if l_max.val() <= 0.0 {
                        collapsed_loss_grid(k_fft, &losses, &default_probs)?
                    } else {
                        let delta_l = l_max / ((k_fft - 1 - n) as f64);
                        let levels: Vec<T> = (0..k_fft).map(|m| delta_l * (m as f64)).collect();
                        let (unit_cos, unit_sin) = build_roots_of_unity(k_fft);
                        let mut accum_cf_re = vec![T::zero(); k_fft];
                        let mut accum_cf_im = vec![T::zero(); k_fft];
                        visit_scenarios(&default_probs, copula, |sc| {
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
                            );
                        })?;
                        invert_centered_cf(
                            &mut accum_cf_re,
                            &mut accum_cf_im,
                            &unit_cos,
                            &unit_sin,
                        );
                        (levels, accum_cf_re)
                    }
                }
            }
        }
    };

    let mut cumulative_probabilities = bucket_vec(probabilities.len())?;
    let mut running_cdf = T::zero();
    let mut expected_loss = T::zero();
    for ((&lvl, &p), cdf) in loss_levels
        .iter()
        .zip(&probabilities)
        .zip(&mut cumulative_probabilities)
    {
        running_cdf += p;
        *cdf = running_cdf;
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

fn credit_discount<T: Real>(
    discount: &impl YieldTermStructure<T>,
    t: f64,
) -> Result<T, BespokeCopulaError> {
    let df = discount.discount_factor(t);
    if df.all_lanes_finite() && df.val() > 0.0 {
        Ok(df)
    } else {
        Err(BespokeCopulaError::InvalidInput(
            "invalid credit discount factor",
        ))
    }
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

fn credit_legs<T: Real>(
    side: ProtectionSide,
    notional: T,
    spread: T,
    upfront: T,
    [protection, annuity, accrued]: [T; 3],
    expected_tranche_losses: Vec<T>,
) -> Result<CopulaCdoTrancheValuation<T>, BespokeCopulaError> {
    let one = ScaledJetCoeff::from_f64(1.);
    let premium = |x| T::sum_products(&[(one, [notional, spread, x])]);
    let protection_leg_npv = notional * protection;
    let premium_leg_npv = premium(annuity);
    let accrual_on_default_npv = premium(accrued);
    let upfront_npv = notional * upfront;
    let risky_annuity = notional * annuity;
    let fair_spread = if annuity.val() != 0. {
        (protection - upfront) / annuity
    } else {
        T::zero()
    };
    let fair_upfront = T::sum_products(&[(one, [protection, T::one()]), (-one, [spread, annuity])]);
    let buyer = T::sum_products(&[
        (one, [protection_leg_npv]),
        (-one, [premium_leg_npv]),
        (-one, [upfront_npv]),
    ]);
    let npv = match side {
        ProtectionSide::Buyer => buyer,
        ProtectionSide::Seller => -buyer,
    };
    if [
        protection_leg_npv,
        premium_leg_npv,
        accrual_on_default_npv,
        upfront_npv,
        risky_annuity,
        fair_spread,
        fair_upfront,
        npv,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(BespokeCopulaError::InvalidInput("nonfinite credit cash"));
    }
    Ok(CopulaCdoTrancheValuation {
        protection_leg_npv,
        premium_leg_npv,
        accrual_on_default_npv,
        upfront_npv,
        risky_annuity,
        fair_spread,
        fair_upfront,
        npv,
        expected_tranche_losses,
    })
}

/// Price a synthetic tranche with ORE midpoint default discounting and
/// coupon-date accrual settlement. The fee balance includes top-down recovery
/// amortisation across `[A, D]`, extending ORE's unit-detachment treatment.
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
        let mut prev_written = T::zero();
        let mut prev_t = 0.0;
        let mut etls = Vec::with_capacity(spec.payment_times.len());

        for (step_idx, &t_end) in spec.payment_times.iter().enumerate() {
            let alpha = spec
                .accrual_fractions
                .get(step_idx)
                .copied()
                .unwrap_or(t_end - prev_t);
            let df_mid = credit_discount(discount, t_end.midpoint(prev_t))?;
            let df_pay = credit_discount(discount, t_end)?;

            let dist = compute_portfolio_loss_distribution_step(
                issuers,
                copula,
                method,
                step_idx,
                t_end,
                PoolWeightMode::Loss,
            )?;
            let etl = dist.expected_tranche_loss(attach_t, detach_t);
            unit_prot += df_mid * ((etl - prev_etl) / width);

            // Exact ISDA top-down recovery amortisation:
            // E[N_{[A,D]}(t)] = (D - A) - ETL^{(L)}_{[A,D]}(t) - ETL^{(M)}_{[1-D, 1-A]}(t),
            // since L_t + M_t <= 1 implies (min(D, 1-M_t) - max(A, L_t))^+
            //   == (D - A) - min(D - A, (L_t - A)^+) - min(D - A, (M_t - (1 - D))^+).
            let etl_rec = if !is_super_senior && m_max.val() <= rec_att - 1e-12 {
                T::zero()
            } else if is_super_senior && m_max.val() <= rec_det - 1e-12 {
                let mut em = T::zero();
                for (i, iss) in issuers.iter().enumerate() {
                    let q = iss.default_prob_at(step_idx, t_end)?;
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
            let written = (etl + etl_rec) / width;
            let eff_frac = T::one() - written;

            unit_sched_ann += df_pay * eff_frac * alpha;
            if spec.settles_accrual {
                let period_loss_frac = written - prev_written;
                unit_aod_ann += df_pay * period_loss_frac * (0.5 * alpha);
            }

            etls.push(etl);
            prev_etl = etl;
            prev_written = written;
            prev_t = t_end;
        }

        credit_legs(
            spec.side,
            spec.notional,
            spec.running_spread,
            spec.upfront,
            [unit_prot, unit_sched_ann + unit_aod_ann, unit_aod_ann],
            etls,
        )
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
        let q = iss.default_prob_at(step_idx, horizon)?;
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
// If every marginal is subnormal, products of two default probabilities
// cannot affect a binary64 cash amount except at a rounding midpoint. A
// single shock reaches rank k up to its kth-largest exposure. Round those
// cumulative amounts once and keep the derivatives of the full law.
fn subnormal_rank_masses<T: Real>(mo: &MoSetup<T>, pmf: &mut [T]) {
    let n = mo.marks.len();
    let w = ScaledJetCoeff::from_f64;
    let sys = w(mo.sys_intensity.val());
    let mut drivers = vec![vec![]; mo.sec_intensities.len() + 1];
    let mut tails = vec![ScaledJetCoeff::ZERO; n];
    for (i, m) in mo.marks.iter().enumerate() {
        let g = mo.sec_assignments[i];
        let sec = w(mo.sec_intensities[g].val());
        let x = w(m.hazard.val()) / (w(1.) + sys + sec);
        tails[0] = tails[0] + x;
        drivers[0].push(x * sys);
        drivers[g + 1].push(x * sec);
    }
    for mut marks in drivers {
        marks.sort_by(|x, y| (*y - *x).hi.total_cmp(&0.));
        for (sum, m) in tails.iter_mut().zip(marks) {
            *sum = *sum + m;
        }
    }
    let mut tail = 0.;
    let unit = f64::from_bits(1);
    for (mass, total) in pmf[1..].iter_mut().zip(tails).rev() {
        let v = total.to_f64();
        // At exactly half a unit, -log(1-q) >= q+q²/2 and each
        // contributing q >= one unit put the union strictly above half.
        let v = if v == 0. && total * 2. == w(unit) {
            unit
        } else {
            v
        };
        *mass = (*mass - mass.val()) + (v - tail);
        tail = v;
    }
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
            let p_idio: Vec<T> = mo.marks.iter().map(|m| -(-m.private).exp_m1()).collect();
            for r in 0..=n {
                let w_sys = mo.system_band(r);
                let mut comb = vec![T::zero(); n + 1];
                comb[0] = T::one();
                let mut comb_deg = 0usize;
                for (alive_g, killed) in mo.layout.split(r) {
                    if alive_g.is_empty() && killed.is_empty() {
                        continue;
                    }
                    let killed_g = killed.len();
                    let m_g = alive_g.len();
                    let sec_cap = killed_g + m_g;
                    let mut sec_pmf = vec![T::zero(); sec_cap + 1];
                    for j in 0..=m_g {
                        let wj = mo.sector_band(alive_g, j);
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
            if !mo.marks.is_empty()
                && mo.marks.iter().all(|m| m.hazard.val() < f64::MIN_POSITIVE)
                && mo.marks.iter().any(|m| m.hazard.val() > 0.)
            {
                subnormal_rank_masses(&mo, &mut exact_count_pmf);
            }
        }
        _ => {
            visit_scenarios(default_probs, copula, |sc| {
                let pmf = poisson_binomial_exact_counts(&sc.cond_probs, n);
                for c in 0..=n {
                    exact_count_pmf[c] += sc.weight * pmf[c];
                }
            })?;
        }
    }

    Ok(exact_count_pmf)
}

// Keep both sides of each Bernoulli event when the curve can supply
// them directly. A rounded unit default probability can still have
// material survival when multiplied by the basket face.
pub(crate) fn rank_probabilities<T: Real>(
    pmf: &mut [T],
    points: impl Iterator<Item = (T, T)>,
) -> (T, T) {
    pmf.fill(T::zero());
    pmf[0] = T::one();
    let rank = pmf.len();
    let mut tail = T::zero();
    for (m, (p, q)) in points.enumerate() {
        tail += pmf[rank - 1] * p;
        for j in (1..rank.min(m + 2)).rev() {
            pmf[j] = q.mul_add(pmf[j], p * pmf[j - 1]);
        }
        pmf[0] *= q;
    }
    (tail, pmf.iter().copied().fold(T::zero(), |a, b| a + b))
}

// g[j] = sum_i h_i P(exactly j defaults among the other names).
pub(crate) fn rank_density<T: Real>(
    pmf: &mut [T],
    g: &mut [T],
    points: impl Iterator<Item = (T, T, T)>,
) -> T {
    let rank = pmf.len();
    pmf.fill(T::zero());
    g.fill(T::zero());
    pmf[0] = T::one();
    for (m, (p, q, h)) in points.enumerate() {
        for j in (1..rank.min(m + 2)).rev() {
            g[j] = h.mul_add(pmf[j], q.mul_add(g[j], p * g[j - 1]));
            pmf[j] = q.mul_add(pmf[j], p * pmf[j - 1]);
        }
        g[0] = h.mul_add(pmf[0], q * g[0]);
        pmf[0] *= q;
    }
    g[rank - 1]
}

// Conditional issuer probabilities follow a straight segment between payment
// dates. The weighted leave-one-out rank density is a polynomial of degree
// at most N−1 along that segment; integrate it with an exact-order rule.
pub(crate) fn rank_cash_interval<T: Real>(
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
        let points = sc.cond_probs.iter().map(|&p| (p, T::one() - p));
        let (tail, alive) = rank_probabilities(&mut pmf, points);
        triggered += sc.weight * tail;
        survived += sc.weight * alive;
        let Some(rule) = rule else { continue };
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = (node + 1.) * 0.5;
            let points = sc.cond_probs.iter().enumerate().map(|(m, &p1)| {
                let p0 = before.map_or(T::zero(), |v| v[m]);
                let dp = p1 - p0;
                let p = dp * u + p0;
                (p, T::one() - p, dp * lgd[m])
            });
            loss += sc.weight * rank_density(&mut pmf, &mut g, points) * (0.5 * weight);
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
            .all(|v| v.same_value_and_risk(&lgd[0]))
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
                let (left, right) = rank_factor::paired(&self.qs, &qs, self.copula, true)?;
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
            // Two rounded endpoint masses and one independently rounded
            // flux can differ by up to two units at subnormal precision.
            let rounding = if flux.val().max(increment.val()) < f64::MIN_POSITIVE {
                f64::from_bits(2)
            } else {
                0.
            };
            if (flux.val() - increment.val()).abs()
                > 256. * f64::EPSILON * scale + 2e-9 * flux.val().max(increment.val()) + rounding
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
            let df_mid = credit_discount(discount, t_end.midpoint(prev_t))?;
            let df_pay = credit_discount(discount, t_end)?;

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

        let annuity = unit_sched_ann + unit_aod_ann;
        if annuity.val() <= 0. || !annuity.all_lanes_finite() {
            return Err(BespokeCopulaError::InvalidInput(
                "unidentifiable kth-default fair spread",
            ));
        }
        let legs = credit_legs(
            spec.side,
            spec.notional,
            spec.running_spread,
            T::zero(),
            [unit_prot, annuity, unit_aod_ann],
            Vec::new(),
        )?;
        Ok(InhomogeneousKthToDefaultValuation {
            protection_leg_npv: legs.protection_leg_npv,
            premium_leg_npv: legs.premium_leg_npv,
            accrual_on_default_npv: legs.accrual_on_default_npv,
            risky_annuity: legs.risky_annuity,
            fair_spread: legs.fair_spread,
            npv: legs.npv,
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
    /// Contractual running coupon. The strike is already quoted in spread units.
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
    /// Equation (21) spread on surviving states. Zero is the legacy report
    /// value when the pool is extinguished and no spread is defined.
    pub default_adjusted_forward_spread: T,
    pub forward_protection_pv: T,
    pub front_end_protection_pv: T,
    pub forward_risky_annuity_pv: T,
    pub expected_surviving_pool_fraction: T,
}

// The last-to-default event needs only one coefficient of the count law.
// In each systemic interval, all names with lower clocks must have defaulted
// through sector or individual shocks. Maintain the sector prefixes in order.
fn mo_last_default<T: Real>(mo: &MoSetup<T>, survival: &[T]) -> (T, T) {
    let mut prior = vec![T::zero(); mo.sec_intensities.len()];
    let mut shock = vec![T::zero(); mo.sec_intensities.len()];
    let mut idio = vec![T::one(); mo.sec_intensities.len()];
    let mut joint = vec![T::one(); mo.sec_intensities.len()];
    let mut all = T::zero();
    let mut any_alive = T::zero();
    let mut last = T::zero();
    for &i in &mo.layout.order {
        let g = mo.sec_assignments[i];
        let m = mo.marks[i];
        let others = joint
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != g)
            .fold(T::one(), |p, (_, v)| p * *v);
        all += exp_interval_prob(last, m.system) * joint[g] * others;
        // If i is the first survivor, all earlier names in its sector
        // must have defaulted idiosyncratically.
        any_alive += survival[i] * idio[g] * others;
        shock[g] += exp_interval_prob(prior[g], m.sector) * idio[g];
        idio[g] *= -(-m.private).exp_m1();
        joint[g] = shock[g] + (-m.sector).exp() * idio[g];
        prior[g] = m.sector;
        last = m.system;
    }
    all += joint.into_iter().fold((-last).exp(), |a, b| a * b);
    (all, any_alive)
}

// Return both the all-default mass and its complement without subtracting
// near-certain probabilities. Symmetric factors can use the smaller marginal
// tail by reversing that issuer's loading and its default indicator.
fn index_default_mass<T: Real>(
    probs: &[T],
    survival: &[T],
    hazards: &[T],
    family: &FactorCopulaFamily<T>,
) -> Result<(T, T), BespokeCopulaError> {
    let n = probs.len();
    let mut factors = family.clone();
    let loadings = match &mut factors {
        FactorCopulaFamily::MarshallOlkin {
            systemic_intensity,
            sector_intensities,
            sector_assignments,
        } => {
            let setup = prepare_mo_clocks(
                hazards,
                *systemic_intensity,
                sector_intensities,
                sector_assignments,
                |h| h,
            )?;
            return if n == 1 {
                Ok((probs[0], survival[0]))
            } else {
                Ok(mo_last_default(&setup, survival))
            };
        }
        FactorCopulaFamily::Clayton { theta } => {
            return rank_pair::clayton_joint(probs, survival, *theta);
        }
        FactorCopulaFamily::Gaussian { loadings }
        | FactorCopulaFamily::StudentT { loadings, .. }
        | FactorCopulaFamily::DoubleT { loadings, .. } => loadings,
    };
    if has_pair_law(n, family) && probs.iter().all(|p| p.val() > 0.0 && p.val() < 1.0) {
        let [none, one, both] = rank_pair::masses(probs, family)?;
        return Ok((both, none + one));
    }
    *loadings = resolve_loadings(loadings, n)?;
    let flipped = |i: usize| probs[i].val() > survival[i].val();
    let mut tails = probs.to_vec();
    for i in 0..n {
        if flipped(i) {
            loadings[i] = -loadings[i];
            tails[i] = survival[i];
        }
    }
    let mut all = T::zero();
    let mut any = T::zero();
    visit_scenarios(&tails, &factors, |sc| {
        let mut joint = T::one();
        let mut alive = T::zero();
        for (i, p) in sc.cond_probs.into_iter().enumerate() {
            let (default, survive) = if flipped(i) {
                (T::one() - p, p)
            } else {
                (p, T::one() - p)
            };
            alive += joint * survive;
            joint *= default;
        }
        all += sc.weight * joint;
        any += sc.weight * alive;
    })?;
    if n == 1 {
        Ok((probs[0], survival[0]))
    } else {
        Ok((all, any))
    }
}

/// Price a credit index option under the Brigo-Morini (`arXiv:0812.4156`) No-Armageddon
/// multi-name copula and survival-conditional spread model, equations (21)
/// and (25). All-default front-end protection is paid at expiry to the payer
/// only. Its value is excluded from the lognormal spread.
///
/// Satisfies exact put-call parity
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
        let te = spec.option_expiry;
        let df_te = credit_discount(discount, te)?;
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
            let df_mid = credit_discount(discount, prev_t.midpoint(t))?;
            let df_pay = credit_discount(discount, t)?;
            post_dates.push((prev_t, t, dt, df_mid, df_pay));
            prev_t = t;
        }
        if post_dates.is_empty() || (prev_t - spec.maturity).abs() > 1e-12 {
            return Err(BespokeCopulaError::InvalidInput(
                "CreditIndexSwaptionSpec needs a final payment at maturity",
            ));
        }

        let mut q_te = Vec::with_capacity(n);
        let mut survival = Vec::with_capacity(n);
        let mut hazards = Vec::with_capacity(n);
        let mut protection = T::zero();
        let mut annuity = T::zero();
        let mut surviving = T::zero();
        for (i, iss) in issuers.iter().enumerate() {
            let curve = iss
                .survival_curve
                .as_ref()
                .ok_or(BespokeCopulaError::InvalidInput(
                    "price_credit_index_swaption requires issuers with survival_curve",
                ))?;
            curve
                .validate_nodes()
                .map_err(|_| BespokeCopulaError::InvalidInput("invalid issuer survival curve"))?;
            let h = curve.integrated_hazard(0.0, te);
            if !h.all_lanes_finite() {
                return Err(BespokeCopulaError::InvalidInput(
                    "invalid integrated hazard",
                ));
            }
            let s_te = (-h).exp();
            hazards.push(h);
            q_te.push(-(-h).exp_m1());
            survival.push(s_te);
            surviving += norm_weights[i] * s_te;
            let mut prev_s = s_te;
            let mut prot_i = T::zero();
            let mut ann_i = T::zero();
            let lgd = T::one() - iss.recovery_rate;
            for &(start, t, dt, df_mid, df_pay) in &post_dates {
                let s_t = curve.survival_probability(t);
                let mass = prev_s * curve.conditional_default_probability(start, t);
                prot_i += lgd * df_mid * mass;
                ann_i += df_pay * (prev_s + s_t) * (0.5 * dt);
                prev_s = s_t;
            }
            protection += norm_weights[i] * prot_i;
            annuity += norm_weights[i] * ann_i;
        }

        let (all, any_alive) = index_default_mass(&q_te, &survival, &hazards, copula)?;
        if ![all, any_alive]
            .iter()
            .all(|p| p.all_lanes_finite() && p.val() >= 0.0)
            || ((all + any_alive).val() - 1.0).abs() > 5e-10
        {
            return Err(BespokeCopulaError::SolverFailed(
                "invalid last-default mass".into(),
            ));
        }
        let mut fep = T::zero();
        let mut all_fep = T::zero();
        let mut live_fep = T::zero();
        if spec.include_fep {
            for i in 0..n {
                fep += losses[i] * q_te[i] * df_te;
                if all.val() <= 0.5 {
                    all_fep += losses[i] * all * df_te;
                    live_fep += losses[i] * (q_te[i] - all) * df_te;
                } else {
                    live_fep += losses[i] * (any_alive - survival[i]) * df_te;
                }
            }
            if all.val() > 0.5 {
                all_fep = fep - live_fep;
            }
        }
        let (spread, option) = if annuity.val() > 0.0 {
            let forward = (protection + live_fep) / annuity;
            let black = crate::cds_option::black_spread_payoff(
                forward,
                spec.strike_spread,
                annuity,
                spec.spread_volatility,
                T::from_f64(te),
                spec.is_payer,
            );
            (forward, black)
        } else if annuity.val() == 0.0 && surviving.val() == 0.0 {
            (T::zero(), T::zero())
        } else {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid surviving risky annuity",
            ));
        };
        let report = CreditIndexSwaptionValuation {
            npv: spec.notional
                * (if spec.is_payer {
                    option + all_fep
                } else {
                    option
                }),
            underlying_forward_swap_npv: spec.notional
                * (protection + fep - spec.strike_spread * annuity),
            default_adjusted_forward_spread: spread,
            forward_protection_pv: spec.notional * protection,
            front_end_protection_pv: spec.notional * fep,
            forward_risky_annuity_pv: spec.notional * annuity,
            expected_surviving_pool_fraction: surviving,
        };
        if ![
            report.npv,
            report.underlying_forward_swap_npv,
            spread,
            report.forward_protection_pv,
            report.front_end_protection_pv,
            report.forward_risky_annuity_pv,
            surviving,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || spread.val() < 0.0
            || report.npv.val() < 0.0
        {
            return Err(BespokeCopulaError::SolverFailed(
                "invalid index swaption valuation".into(),
            ));
        }
        Ok(report)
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

    fn has_shape(&self) -> bool {
        self.knots.len() >= 2
            && self.knots.len() == self.values.len()
            && self.knots.len() == self.slopes.len()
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
        if !self.has_shape() {
            return T::from_f64(f64::NAN);
        }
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
        if !self.has_shape() {
            return T::from_f64(f64::NAN);
        }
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
        if !self.has_shape() {
            return T::from_f64(f64::NAN);
        }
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

impl<T: Real> BaseTrancheMarketQuote<T> {
    fn detached<U: Real>(self) -> BaseTrancheMarketQuote<U> {
        BaseTrancheMarketQuote {
            attachment: self.attachment,
            detachment: self.detachment,
            running_spread: U::from_f64(self.running_spread.val()),
            upfront: U::from_f64(self.upfront.val()),
        }
    }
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
        self.scaled_loss(attachment, detachment, T::one())
    }

    // Difference of the perspective-scaled cubics in contractual strike units.
    // Factoring out the width keeps adjacent strikes distinct after mapping.
    fn scaled_loss(&self, attachment: T, detachment: T, scale: T) -> T {
        if detachment.val() <= attachment.val() {
            return T::zero();
        }
        let spline = &self.etl_spline;
        if !spline.has_shape() || !scale.all_lanes_finite() || scale.val() <= 0. {
            return T::from_f64(f64::NAN);
        }
        if attachment.val() <= 0.0 || attachment.val() <= spline.knots[0].val() * scale.val() {
            return scale
                * (self.expected_base_tranche_loss(detachment / scale)
                    - self.expected_base_tranche_loss(attachment / scale));
        }

        let start = spline
            .knots
            .partition_point(|k| k.val() * scale.val() <= attachment.val())
            .saturating_sub(1);
        let mut a = attachment;
        let mut etl = T::zero();
        for i in start..spline.knots.len() - 1 {
            let x = spline.knots[i] * scale;
            let y = spline.knots[i + 1] * scale;
            let last = detachment.val() < y.val();
            let d = if last { detachment } else { y };
            let h = spline.knots[i + 1] - spline.knots[i];
            let slope = (spline.values[i + 1] - spline.values[i]) / h;
            // Expand about the nearer endpoint, including flat right tails.
            let (left, right) = (spline.slopes[i], spline.slopes[i + 1]);
            let (u, v, m, n) = if (a - x).val() <= (y - d).val() {
                (a - x, d - x, left, right)
            } else {
                (y - d, y - a, right, left)
            };
            let (u, v) = (u / (h * scale), v / (h * scale));
            let quad = slope * 3. - m * 2. - n;
            let cubic = m + n - slope * 2.;
            etl += (d - a) * (m + quad * (u + v) + cubic * (u * u + u * v + v * v));
            if last {
                break;
            }
            a = y;
        }
        etl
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
    issuers: Cow<'a, [InhomogeneousIssuerSpec<T>]>,
    copula_kind: BaseCorrelationCopulaKind,
    method: LossAggregationMethod,
    payment_times: &'a [f64],
    settles_accrual: bool,
    alphas: Vec<f64>,
    df_mids: Vec<T>,
    df_pays: Vec<T>,
}

impl<'a, T: Real> TrancheCalibrationGrid<'a, T> {
    fn new(
        issuers: &'a [InhomogeneousIssuerSpec<T>],
        copula_kind: BaseCorrelationCopulaKind,
        method: LossAggregationMethod,
        discount: &impl YieldTermStructure<T>,
        payment_times: &'a [f64],
        accrual_fractions: &[f64],
        settles_accrual: bool,
    ) -> Result<Self, BespokeCopulaError> {
        for issuer in issuers {
            if let Some(curve) = &issuer.survival_curve {
                curve.validate_nodes().map_err(|_| {
                    BespokeCopulaError::InvalidInput("invalid issuer survival curve")
                })?;
            }
        }
        let n = payment_times.len();
        let mut alphas = Vec::with_capacity(n);
        let mut df_mids = Vec::with_capacity(n);
        let mut df_pays = Vec::with_capacity(n);
        let mut prev_t = 0.0;
        for (j, &t) in payment_times.iter().enumerate() {
            alphas.push(accrual_fractions.get(j).copied().unwrap_or(t - prev_t));
            df_mids.push(credit_discount(discount, t.midpoint(prev_t))?);
            df_pays.push(credit_discount(discount, t)?);
            prev_t = t;
        }
        Ok(Self {
            issuers: Cow::Borrowed(issuers),
            copula_kind,
            method,
            payment_times,
            settles_accrual,
            alphas,
            df_mids,
            df_pays,
        })
    }

    fn detached<U: Real>(&self) -> TrancheCalibrationGrid<'a, U> {
        let c = |x: &T| U::from_f64(x.val());
        TrancheCalibrationGrid {
            issuers: Cow::Owned(
                self.issuers
                    .iter()
                    .map(InhomogeneousIssuerSpec::detached)
                    .collect(),
            ),
            copula_kind: self.copula_kind,
            method: self.method,
            payment_times: self.payment_times,
            settles_accrual: self.settles_accrual,
            alphas: self.alphas.clone(),
            df_mids: self.df_mids.iter().map(c).collect(),
            df_pays: self.df_pays.iter().map(c).collect(),
        }
    }

    // Base tranche protection, annuity and terminal ETL in pool units.
    fn legs(&self, detachment: f64, rho: T) -> Result<[T; 3], BespokeCopulaError> {
        let issuers = self.issuers.as_ref();
        let (_, rec_weights, m_max) =
            validate_issuers_and_weights(issuers, PoolWeightMode::Recovery)?;
        let copula = copula_from_kind_and_rho(self.copula_kind, rho);
        let k_t = T::from_f64(detachment);
        let rec_att = 1.0 - detachment;
        let rec_att_t = T::from_f64(rec_att);
        let is_super_senior = rec_att.abs() <= 1e-12;
        let mut prot_pool = T::zero();
        let mut ann_pool = T::zero();
        let mut prev_etl = T::zero();
        let mut prev_written = T::zero();

        for (step_idx, &t_end) in self.payment_times.iter().enumerate() {
            let dist = compute_portfolio_loss_distribution_step(
                issuers,
                &copula,
                self.method,
                step_idx,
                t_end,
                PoolWeightMode::Loss,
            )?;
            let etl = dist.expected_tranche_loss(T::zero(), k_t);
            prot_pool += self.df_mids[step_idx] * (etl - prev_etl);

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
                    self.method,
                    step_idx,
                    t_end,
                    PoolWeightMode::Recovery,
                )?;
                rec_dist.expected_tranche_loss(rec_att_t, T::one())
            };
            let written = etl + etl_rec;
            let eff_pool = k_t - written;

            let alpha = self.alphas[step_idx];
            ann_pool += self.df_pays[step_idx] * eff_pool * alpha;
            if self.settles_accrual {
                ann_pool += self.df_pays[step_idx] * (written - prev_written) * (0.5 * alpha);
            }
            prev_etl = etl;
            prev_written = written;
        }
        Ok([prot_pool, ann_pool, prev_etl])
    }

    // Compound quotes price both legs at rho. Base quotes keep the previous
    // pillar's legs at their calibrated correlation, including their risk.
    fn residual(
        &self,
        quote: BaseTrancheMarketQuote<T>,
        rho: T,
        previous: Option<(T, T)>,
    ) -> Result<(T, [T; 3]), BespokeCopulaError> {
        let upper = self.legs(quote.detachment, rho)?;
        let [pd, ad, _] = upper;
        let (pa, aa) = match previous {
            Some(legs) => legs,
            None if quote.attachment > 1e-14 => {
                let [p, a, _] = self.legs(quote.attachment, rho)?;
                (p, a)
            }
            None => (T::zero(), T::zero()),
        };
        let width = quote.detachment - quote.attachment;
        let v = (pd - pa) - quote.upfront * width - quote.running_spread * (ad - aa);
        v.all_lanes_finite()
            .then_some((v, upper))
            .ok_or_else(|| BespokeCopulaError::SolverFailed("nonfinite tranche residual".into()))
    }

    fn lift_correlation(
        &self,
        slope_grid: &TrancheCalibrationGrid<'_, Dual<1>>,
        quote: BaseTrancheMarketQuote<T>,
        root: f64,
        previous: Option<(T, T)>,
    ) -> Result<(T, [T; 3]), BespokeCopulaError> {
        let fixed = previous.map(|(p, a)| (Dual::from_value(p.val()), Dual::from_value(a.val())));
        let (residual, slopes) =
            slope_grid.residual(quote.detached(), Dual::variable(root, 0), fixed)?;
        let slope = residual.d[0];
        if slope == 0. {
            return Err(BespokeCopulaError::SolverFailed(
                "singular correlation slope".into(),
            ));
        }
        let root = root - residual.val / slope;
        let mut last_rho = T::from_f64(root);
        let mut upper = [T::zero(); 3];
        let rho = try_ift_lift_1d_fallible(
            root,
            slope,
            |candidate| {
                let (error, legs) = self.residual(quote, candidate, previous)?;
                last_rho = candidate;
                upper = legs;
                Ok(error - error.val())
            },
            |e| BespokeCopulaError::SolverFailed(e.to_string()),
        )?;
        // The last correction starts at the highest retained order. Only
        // the scalar leg slopes contribute, so no additional pool valuation
        // needs to be recorded on the tape for the next pillar.
        if previous.is_some() {
            let change = rho - last_rho;
            for (leg, d) in upper.iter_mut().zip(slopes) {
                *leg += change * d.d[0];
            }
        }
        Ok((rho, upper))
    }
}

fn solve_correlation(
    target: impl Fn(f64) -> Result<f64, BespokeCopulaError>,
    lo: f64,
    hi: f64,
    iterations: usize,
) -> Result<f64, BespokeCopulaError> {
    ql_math::try_brent_solve(target, lo, hi, 1e-14, iterations, |e| {
        BespokeCopulaError::SolverFailed(e.to_string())
    })
}

/// Calibrate compound correlation on a single tranche `[attachment, detachment]`, detecting
/// mezzanine non-uniqueness (`NonUniqueCompoundCorrelation`) and implicitly differentiating unique roots.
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
        )?;

        let primal = cal.detached::<f64>();
        let primal_res = |rho| primal.residual(quote.detached(), rho, None).map(|p| p.0);

        // Scan coarse grid in (0, 1) to detect hump-shaped non-unique or unachievable mezzanine quotes.
        let mut grid = Vec::with_capacity(26);
        grid.push(1e-4);
        for i in 1..25 {
            grid.push(0.04 * i as f64);
        }
        grid.push(1.0 - 1e-4);
        let vals = grid
            .iter()
            .copied()
            .map(primal_res)
            .collect::<Result<Vec<_>, _>>()?;
        let mut brackets = Vec::new();
        for i in 0..grid.len() {
            if vals[i] == 0.0 {
                brackets.push((grid[i], grid[i]));
            } else if i > 0
                && vals[i - 1] != 0.0
                && vals[i].is_sign_positive() != vals[i - 1].is_sign_positive()
            {
                brackets.push((grid[i - 1], grid[i]));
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
            solve_correlation(primal_res, lo, hi, 200)?
        };

        cal.lift_correlation(&cal.detached(), *quote, rho_star, None)
            .map(|p| p.0)
    })
}

/// Calibrate the arbitrage-free `ETL` base-correlation manifold across contiguous market tranches
/// `0 = K_0 < K_1 < ... < K_m <= 1 - R_bar`. Differentiate the calibrated legs with respect to
/// tranche quotes, issuer hazards and recoveries, keeping Brent iterations off the tape.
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
        )?;
        let primal = cal.detached::<f64>();
        let slopes = cal.detached::<Dual<1>>();

        let mut detachments = Vec::with_capacity(quotes.len());
        let mut base_correlations = Vec::with_capacity(quotes.len());
        let mut base_etls = Vec::with_capacity(quotes.len());
        let mut prev_prot = T::zero();
        let mut prev_ann = T::zero();

        for q in quotes {
            let fixed = Some((prev_prot.val(), prev_ann.val()));
            let primal_target = |rho| primal.residual(q.detached(), rho, fixed).map(|p| p.0);

            let at_full_loss_cap = q.detachment >= max_loss_fraction.val() - 1e-12;
            let (rho_lifted, [prot_lifted, ann_lifted, etl_mat_lifted]) = if at_full_loss_cap {
                // At K = 1 - R_bar, E[min(L, K)] = E[L] and recovery amortization
                // on [1 - K, 1] is zero, so base legs are correlation-invariant.
                let rho_carry = base_correlations
                    .last()
                    .copied()
                    .unwrap_or_else(|| T::from_f64(0.5));
                if primal_target(rho_carry.val())?.abs() > 1e-9 {
                    return Err(BespokeCopulaError::SolverFailed(format!(
                        "base-correlation residual exceeds tolerance at K={}",
                        q.detachment
                    )));
                }
                (rho_carry, cal.legs(q.detachment, rho_carry)?)
            } else {
                let rho_star = solve_correlation(primal_target, 1e-4, 1.0 - 1e-4, 200).or_else(
                    |e| match e {
                        BespokeCopulaError::SolverFailed(_) => {
                            solve_correlation(primal_target, 1e-8, 1.0 - 1e-8, 250)
                        }
                        other => Err(other),
                    },
                )?;
                if primal_target(rho_star)?.abs() > 1e-9 {
                    return Err(BespokeCopulaError::SolverFailed(format!(
                        "base-correlation residual exceeds tolerance at K={}",
                        q.detachment
                    )));
                }

                cal.lift_correlation(&slopes, *q, rho_star, Some((prev_prot, prev_ann)))?
            };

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

        let spline = &surface.etl_spline;
        if !spline.has_shape()
            || spline.knots.windows(2).any(|p| p[0].val() >= p[1].val())
            || spline
                .knots
                .iter()
                .chain(&spline.values)
                .chain(&spline.slopes)
                .any(|x| !x.all_lanes_finite())
        {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid expected loss spline",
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
        if lambda.val() <= 0.0 || !lambda.all_lanes_finite() {
            return Err(BespokeCopulaError::InvalidInput(
                "invalid strike mapping scale",
            ));
        }
        let mapped_standard_attachment = T::from_f64(spec.attachment) * lambda;
        let mapped_standard_detachment = T::from_f64(spec.detachment) * lambda;

        let width = spec.detachment - spec.attachment;

        let mut unit_prot = T::zero();
        let mut unit_sched_ann = T::zero();
        let mut unit_aod_ann = T::zero();
        let mut prev_etl = T::zero();
        let mut prev_written = T::zero();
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
            let df_mid = credit_discount(discount, t_end.midpoint(prev_t))?;
            let df_pay = credit_discount(discount, t_end)?;

            let mu_r = besp_els[step_idx] / besp_el_maturity;
            let (etl, etl_rec) = if mu_r.val() <= 0.0 {
                (T::zero(), T::zero())
            } else {
                let scale = mu_r / lambda;
                let etl = surface.scaled_loss(
                    T::from_f64(spec.attachment),
                    T::from_f64(spec.detachment),
                    scale,
                );
                // ISDA top-down recovery amortisation on the perspective-scaled ETL manifold.
                let rec_el_r = (besp_zr_els[step_idx] - besp_els[step_idx]).max_val(T::zero());
                let etl_rec = if rec_el_r.val() > 0.0 && besp_els[step_idx].val() > 0.0 {
                    let kappa_r = rec_el_r / besp_els[step_idx];
                    let rec_scale = kappa_r * scale;
                    surface.scaled_loss(
                        T::from_f64(1.0 - spec.detachment),
                        T::from_f64(1.0 - spec.attachment),
                        rec_scale,
                    )
                } else {
                    T::zero()
                };
                (etl, etl_rec)
            };

            if !etl.all_lanes_finite() || !etl_rec.all_lanes_finite() {
                return Err(BespokeCopulaError::InvalidInput(
                    "nonfinite projected tranche loss",
                ));
            }
            let period_etl_inc = etl - prev_etl;
            unit_prot += df_mid * (period_etl_inc / width);

            let written = ((etl + etl_rec) / width).min_val(T::one());
            let eff_frac = T::one() - written;

            unit_sched_ann += df_pay * eff_frac * alpha_dt;
            if spec.settles_accrual {
                unit_aod_ann += df_pay * (written - prev_written) * (0.5 * alpha_dt);
            }

            etls.push(etl);
            prev_etl = etl;
            prev_written = written;
            prev_t = t_end;
        }

        let legs = credit_legs(
            spec.side,
            spec.notional,
            spec.running_spread,
            spec.upfront,
            [unit_prot, unit_sched_ann + unit_aod_ann, unit_aod_ann],
            etls,
        )?;
        Ok(BespokeCdoTrancheValuation {
            protection_leg_npv: legs.protection_leg_npv,
            premium_leg_npv: legs.premium_leg_npv,
            accrual_on_default_npv: legs.accrual_on_default_npv,
            upfront_npv: legs.upfront_npv,
            risky_annuity: legs.risky_annuity,
            fair_spread: legs.fair_spread,
            fair_upfront: legs.fair_upfront,
            npv: legs.npv,
            bespoke_expected_loss: besp_el_maturity,
            mapped_standard_attachment,
            mapped_standard_detachment,
            expected_tranche_losses: legs.expected_tranche_losses,
        })
    })
}
