//! Kienitz–Lawson–Swayne Shifted-SABR 1D PDE Density and Carr–Madan Static-Arbitrage Checkers.
//!
//! - [`KlsSabrPdeDensity`]: Conservative 1D effective-forward Fokker–Planck PDE solver for shifted
//!   SABR ($\beta \in [0, 1]$, $\nu \ge 0$, $|\rho| < 1$, $F_0 + s > 0$) with absorbing boundaries
//!   $(P_L, P_R)$ at $[F_{\min}, F_{\max}]$ ($F_{\min} \ge -s$), Rannacher Euler startup, and
//!   two-stage $L$-stable Lawson–Swayne DIRK time stepping ($\theta = 1 - \sqrt{2}/2$).
//! - [`CarrMadanMarginalProbability`] & [`CarrMadanSurface`]: Static call-spread, butterfly, and
//!   calendar-spread arbitrage diagnostics following Carr & Madan (2005) and ORE.

use crate::bachelier::{bachelier_price, lift_bachelier_otm_vol};
use crate::black::{black76_with_difference, implied_black_with_difference};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::{decay_ratio, log_ratio as ln1prel};
use thiserror::Error;

const LAWSON_SWAYNE_THETA: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
const LAWSON_SWAYNE_C2: f64 = std::f64::consts::SQRT_2 + 1.0;
const LAWSON_SWAYNE_C1: f64 = -std::f64::consts::SQRT_2;
const LOG_DOMAIN_CAP: f64 = 25.0;
const CARR_MADAN_TOL: f64 = 1e-10;

// Part 1: Kienitz–Lawson–Swayne Shifted-SABR PDE Density
// ============================================================================

/// Error returned by [`KlsSabrPdeDensity`] construction and implied-volatility inversion.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum KlsSabrError {
    #[error("invalid KLS SABR parameters: {0}")]
    InvalidInput(&'static str),
    #[error("implied volatility inversion failed")]
    ImpliedVolFailed,
}

/// Parameters for the Kienitz–Lawson–Swayne shifted-SABR PDE density model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlsSabrParams<T: Real = f64> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
    pub shift: T,
}

impl<T: Real> KlsSabrParams<T> {
    /// Validates domain constraints without recording any AD tape operations.
    pub fn validate(&self) -> Result<(), KlsSabrError> {
        let fields = [
            self.forward,
            self.expiry,
            self.alpha,
            self.beta,
            self.rho,
            self.nu,
            self.shift,
        ];
        if !fields.iter().all(Real::all_lanes_finite) {
            return Err(KlsSabrError::InvalidInput(
                "all KLS SABR parameters and derivative lanes must be finite",
            ));
        }
        if !(self.forward.val() + self.shift.val()).is_finite()
            || self.forward.val() + self.shift.val() <= 0.0
        {
            return Err(KlsSabrError::InvalidInput(
                "shifted forward (forward + shift) must be strictly positive",
            ));
        }
        if self.expiry.val() <= 0.0 || self.alpha.val() <= 0.0 {
            return Err(KlsSabrError::InvalidInput(
                "expiry and alpha must be strictly positive",
            ));
        }
        if !(0.0..=1.0).contains(&self.beta.val()) {
            return Err(KlsSabrError::InvalidInput("beta must lie in [0, 1]"));
        }
        if self.rho.val().abs() >= 1.0 || self.nu.val() < 0.0 {
            return Err(KlsSabrError::InvalidInput(
                "rho must lie in (-1, 1) and nu must be non-negative",
            ));
        }
        Ok(())
    }
}

/// Spatial and temporal discretization configuration for [`KlsSabrPdeDensity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlsSabrGridConfig {
    /// Total $z$-grid count including 2 boundary ghost slots (interior cells $= z_{\text{steps}} - 2$, default `102`).
    pub z_steps: usize,
    /// Number of two-stage Lawson–Swayne time steps after 4 Rannacher Euler substeps (default `40`).
    pub t_steps: usize,
    /// Half-width of the initial $z$-domain in standard deviations (default `5.0`).
    pub n_std_dev: f64,
}

impl Default for KlsSabrGridConfig {
    fn default() -> Self {
        Self {
            z_steps: 102,
            t_steps: 40,
            n_std_dev: 5.0,
        }
    }
}

impl KlsSabrGridConfig {
    pub fn validate(&self) -> Result<(), KlsSabrError> {
        if self.z_steps < 5
            || self.t_steps == 0
            || self.z_steps.checked_mul(self.t_steps).is_none()
            || std::alloc::Layout::array::<f64>(self.z_steps).is_err()
            || !self.n_std_dev.is_finite()
            || self.n_std_dev <= 0.0
        {
            return Err(KlsSabrError::InvalidInput(
                "grid requires z_steps >= 5, t_steps >= 1, and finite n_std_dev > 0",
            ));
        }
        Ok(())
    }
}

#[inline]
fn y_of_f_raw<T: Real>(params: &KlsSabrParams<T>, f: T) -> T {
    let (f0_s, f_s, omb) = (
        params.forward + params.shift,
        f + params.shift,
        T::one() - params.beta,
    );
    if f_s.val() <= 0.0 {
        if omb.val() <= 0.0 {
            return T::from_f64(f64::NEG_INFINITY);
        }
        return -f0_s.pow(omb) / omb;
    }
    (f - params.forward) * crate::sabr::inverse_cev_chord(f_s, f0_s, params.beta)
}

#[inline]
fn f_of_y_raw<T: Real>(params: &KlsSabrParams<T>, y: T) -> T {
    let (f0_s, omb) = (params.forward + params.shift, T::one() - params.beta);
    let v = y / f0_s.pow(omb);
    let a = omb * v;
    if a.val() <= -1.0 {
        return -params.shift;
    }
    let u = v * ln1prel(a);
    if u.val().abs() < 0.5 {
        params.forward + f0_s * u.exp_m1()
    } else {
        f0_s * u.exp() - params.shift
    }
}

#[inline]
fn z_of_y_raw<T: Real>(params: &KlsSabrParams<T>, y: T) -> T {
    if !y.val().is_finite() {
        return y;
    }
    let y_over_alpha = y / params.alpha;
    y_over_alpha / crate::sabr::normal_sabr_z_over_chi(params.nu * y_over_alpha, -params.rho)
}

#[inline]
fn y_of_z_raw<T: Real>(params: &KlsSabrParams<T>, z: T) -> T {
    let w = params.nu * z;
    // Factor out (1-exp(-|w|))/|w| so sinh and cosh never cancel
    // when the correlation approaches the opposite endpoint.
    let (u, rho) = if w.val() < 0. {
        (-w, -params.rho)
    } else {
        (w, params.rho)
    };
    params.alpha * z * decay_ratio(u) * (T::one() + (T::one() + rho) * u.exp_m1() * 0.5)
}

#[inline]
fn gamma_of_f_raw<T: Real>(params: &KlsSabrParams<T>, f: T, f0_s: T, f0_s_pow_bm1: T) -> T {
    let r = (f - params.forward) / f0_s;
    let u = if r.val().abs() <= 0.5 {
        r.ln_1p()
    } else {
        ql_math::scaled_math::log_ratio(f + params.shift, f0_s)
    };
    let u_over_r = if r.val().abs() <= 0.05 {
        ln1prel(r)
    } else {
        u / r
    };
    params.beta * f0_s_pow_bm1 * u_over_r * decay_ratio(-params.beta * u)
}

// The two grids use the same Hagan diffusion. Each node represents a
// probability mass with two outgoing rates and a common drift exponent.
pub(super) struct SabrNode<T> {
    left: T,
    right: T,
    drift: T,
}

impl<T: Real> KlsSabrParams<T> {
    pub(super) fn node(
        &self,
        f: T,
        y: Option<T>,
        width: T,
        dl: T,
        dr: T,
    ) -> Result<SabrNode<T>, &'static str> {
        let shifted = self.forward + self.shift;
        let y = y.unwrap_or_else(|| y_of_f_raw(self, f));
        let g = gamma_of_f_raw(self, f, shifted, shifted.pow(self.beta - T::one()));
        // Form rates in mesh units before squaring. This keeps a change
        // of numeraire scale out of the variance and mesh-width products.
        let power = (f + self.shift).pow(self.beta);
        let a = self.alpha * power;
        let z = (self.rho * self.alpha + self.nu * y) * power;
        let common = (a / width) * (T::one() - self.rho) * (T::one() + self.rho);
        let independent = z / width;
        let rate = |h: T| (common * (a / h) + independent * (z / h)) * 0.5;
        let (left, right) = (rate(dl), rate(dr));
        let drift = self.rho * self.nu * self.alpha * g * self.expiry;
        if ![left, right, drift].iter().all(Real::all_lanes_finite)
            || left.val() <= 0.
            || right.val() <= 0.
        {
            return Err("invalid SABR diffusion or mesh spacing");
        }
        Ok(SabrNode { left, right, drift })
    }
}

// Solve for cell masses on either grid. At the two ends the outgoing flux
// is absorbed at the boundary, with the same weights as the interior solve.
pub(super) fn advance_sabr<T: Real>(
    nodes: &[SabrNode<T>],
    initial: usize,
    expiry: T,
    steps: usize,
    drift_cap: f64,
) -> Result<(Vec<T>, T, T), &'static str> {
    let n = nodes.len();
    let mut q = vec![T::zero(); n];
    q[initial] = T::one();
    let mut stage = vec![T::zero(); n];
    let mut next = vec![T::zero(); n];
    let mut weights = vec![(T::zero(), T::zero()); n];
    let mut solve = |dt: T, fraction: f64, rhs: &[T], out: &mut [T]| {
        // Thomas elimination of a conservative generator. Carry both
        // r/pivot and 1-r/pivot directly to avoid subtracting stiff rates.
        let (mut eliminated, mut remaining) = (T::zero(), T::one());
        let mut right = T::zero();
        for (i, node) in nodes.iter().enumerate() {
            let exponent = (node.drift * fraction)
                .max_val(T::from_f64(-drift_cap))
                .min_val(T::from_f64(drift_cap));
            let h = dt * exponent.exp();
            let left = node.left * h;
            right = node.right * h;
            let residual = T::one() + left * remaining;
            let inv = T::one() / (residual + right);
            out[i] = if i == 0 {
                rhs[i]
            } else {
                rhs[i] + eliminated * out[i - 1]
            };
            weights[i] = (left, inv);
            eliminated = right * inv;
            remaining = residual * inv;
        }
        out[n - 1] *= weights[n - 1].1;
        for i in (0..n - 1).rev() {
            out[i] = (out[i] + weights[i + 1].0 * out[i + 1]) * weights[i].1;
        }
        (weights[0].0 * out[0], right * out[n - 1])
    };

    let unit = 1. / (steps as f64 + 1.);
    let dt = expiry * unit;
    if !dt.all_lanes_finite() || dt.val() <= 0. {
        return Err("SABR time step is unrepresentable");
    }
    let (mut pl, mut pr) = (T::zero(), T::zero());
    for i in 1..=4 {
        let (l, r) = solve(dt * 0.25, unit * (i as f64 * 0.25), &q, &mut next);
        pl += l;
        pr += r;
        std::mem::swap(&mut q, &mut next);
    }
    let h = dt * LAWSON_SWAYNE_THETA;
    for i in 1..=steps {
        let t = i as f64;
        // A stiff step may violate positivity under extrapolation. Redo
        // that step with backward Euler instead of clipping the final law.
        let trial = TapeScope::rollback_on_err(|| {
            let (l1, r1) = solve(h, (t + LAWSON_SWAYNE_THETA) * unit, &q, &mut stage);
            let (l2, r2) = solve(h, (t + 2. * LAWSON_SWAYNE_THETA) * unit, &stage, &mut next);
            for (p, &p1) in next.iter_mut().zip(&stage) {
                *p = *p * LAWSON_SWAYNE_C2 + p1 * LAWSON_SWAYNE_C1;
                if p.val() < 0. {
                    return Err(());
                }
            }
            Ok((l1 + l2 * LAWSON_SWAYNE_C2, r1 + r2 * LAWSON_SWAYNE_C2))
        });
        let (l, r) = trial.unwrap_or_else(|()| solve(dt, (t + 1.) * unit, &q, &mut next));
        pl += l;
        pr += r;
        std::mem::swap(&mut q, &mut next);
    }
    if !q
        .iter()
        .chain([&pl, &pr])
        .all(|x| x.all_lanes_finite() && x.val() >= 0.)
    {
        return Err("invalid SABR probability");
    }
    Ok((q, pl, pr))
}

/// Kienitz–Lawson–Swayne 1D effective-forward PDE density for shifted SABR.
///
/// Guarantees $Q_j \ge 0$, $P_L, P_R \ge 0$, unit mass $\sum_j Q_j + P_L + P_R = 1$,
/// discrete martingale expectation $\sum_j F_j Q_j + F_{\min} P_L + F_{\max} P_R = F_0$,
/// and exact discrete put-call parity across positive and shifted-negative strikes.
#[derive(Debug, Clone)]
pub struct KlsSabrPdeDensity<T: Real = f64> {
    params: KlsSabrParams<T>,
    config: KlsSabrGridConfig,
    z_min: T,
    z_max: T,
    z_step: T,
    f_min: T,
    f_max: T,
    grid_strikes: Vec<T>,
    cell_edges: Vec<T>,
    prob_masses: Vec<T>,
    p_left: T,
    p_right: T,
    cdf_edges: Vec<T>,
    survival_edges: Vec<T>,
    total_prob: T,
    num_forward: T,
}

impl<T: Real> KlsSabrPdeDensity<T> {
    /// Builds a KLS shifted-SABR PDE density with default [`KlsSabrGridConfig`].
    pub fn new(params: KlsSabrParams<T>) -> Result<Self, KlsSabrError> {
        Self::try_new(params, KlsSabrGridConfig::default())
    }

    /// Builds a KLS shifted-SABR PDE density, rolling back active `ArenaTape` ops on `Err`.
    pub fn try_new(
        params: KlsSabrParams<T>,
        config: KlsSabrGridConfig,
    ) -> Result<Self, KlsSabrError> {
        TapeScope::rollback_on_err(|| Self::try_new_inner(params, config))
    }

    fn try_new_inner(
        params: KlsSabrParams<T>,
        config: KlsSabrGridConfig,
    ) -> Result<Self, KlsSabrError> {
        params.validate()?;
        config.validate()?;

        if std::alloc::Layout::array::<SabrNode<T>>(config.z_steps).is_err() {
            return Err(KlsSabrError::InvalidInput("SABR grid size overflow"));
        }
        let m = config.z_steps - 2;
        let f0_s = params.forward + params.shift;
        let z_sym = params.expiry.sqrt() * config.n_std_dev;

        // 1. Construct z-domain respecting F_min >= -s and guarding exponential overflow/underflow.
        let at_log_bound = |log: f64| {
            let omb = T::one() - params.beta;
            let y = f0_s.pow(omb) * log * decay_ratio(-omb * log);
            z_of_y_raw(&params, y)
        };
        let z_floor = if params.beta.val() <= 0.95 {
            z_of_y_raw(&params, y_of_f_raw(&params, -params.shift))
        } else {
            at_log_bound(-LOG_DOMAIN_CAP)
        };
        let lower_clamped = z_floor.val() > -z_sym.val();
        let z_min = if lower_clamped { z_floor } else { -z_sym };
        let z_cap = at_log_bound(LOG_DOMAIN_CAP);
        let z_max_init = if z_cap.val() < z_sym.val() {
            z_cap
        } else {
            z_sym
        };
        if !(z_min.val() < 0.0 && z_max_init.val() > 0.0) {
            return Err(KlsSabrError::InvalidInput(
                "degenerate z-domain around forward",
            ));
        }

        // Align interior cell center k0 identically onto z = 0 (F_{k0} = F_0).
        let h0_val = (z_max_init.val() - z_min.val()) / (m as f64);
        let mut z_centers = Vec::with_capacity(m);
        let (k0, z_step, z_max) = if -z_min.val() >= 0.5 * h0_val {
            let mut k0 = ((-z_min.val() / h0_val) - 0.5)
                .round()
                .clamp(0.0, (m - 1) as f64) as usize;
            if z_min.val() + (m as f64) * (-z_min.val() / (k0 as f64 + 0.5)) > z_cap.val() {
                k0 = ((-z_min.val() / h0_val) - 0.5)
                    .ceil()
                    .clamp(0.0, (m - 1) as f64) as usize;
            }
            let h = -z_min / (k0 as f64 + 0.5);
            for k in 0..m {
                z_centers.push(if k == k0 {
                    T::zero()
                } else {
                    z_min + h * (k as f64 + 0.5)
                });
            }
            (k0, h, z_min + h * (m as f64))
        } else {
            let h = z_max_init / (m as f64 - 0.5);
            z_centers.push(T::zero());
            for k in 1..m {
                z_centers.push(h * (k as f64));
            }
            (0usize, h, z_max_init)
        };

        // 2. Map z-grid to strictly increasing F-grid and dual cell edges.
        let f_min = if params.beta.val() <= 0.95 && lower_clamped {
            -params.shift
        } else {
            f_of_y_raw(&params, y_of_z_raw(&params, z_min))
        };
        let f_max = f_of_y_raw(&params, y_of_z_raw(&params, z_max));

        let mut y_int = Vec::with_capacity(m);
        let mut f_int = Vec::with_capacity(m);
        for (k, &zk) in z_centers.iter().enumerate() {
            if k == k0 {
                y_int.push(T::zero());
                f_int.push(params.forward);
            } else {
                let yk = y_of_z_raw(&params, zk);
                y_int.push(yk);
                f_int.push(f_of_y_raw(&params, yk));
            }
        }
        if !f_min.all_lanes_finite()
            || !f_max.all_lanes_finite()
            || f_int[0].val() <= f_min.val()
            || f_max.val() <= f_int[m - 1].val()
            || f_int
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() + params.shift.val() <= 0.0)
            || f_int.windows(2).any(|w| w[1].val() <= w[0].val())
        {
            return Err(KlsSabrError::InvalidInput(
                "grid collapsed or became non-finite",
            ));
        }

        let mut cell_edges = Vec::with_capacity(m + 1);
        cell_edges.push(f_min);
        cell_edges.extend(f_int.windows(2).map(|p| p[0] + (p[1] - p[0]) * 0.5));
        cell_edges.push(f_max);

        let mut nodes = Vec::with_capacity(m);
        for k in 0..m {
            let f = f_int[k];
            if !(cell_edges[k].val() < f.val() && f.val() < cell_edges[k + 1].val()) {
                return Err(KlsSabrError::InvalidInput("SABR cell collapsed"));
            }
            let width = cell_edges[k + 1] - cell_edges[k];
            let dl = f - if k == 0 { f_min } else { f_int[k - 1] };
            let dr = if k + 1 == m { f_max } else { f_int[k + 1] } - f;
            let mut node = params
                .node(f, Some(y_int[k]), width, dl, dr)
                .map_err(KlsSabrError::InvalidInput)?;
            // KLS limits the full-horizon exponent before stepping.
            node.drift = node
                .drift
                .max_val(T::from_f64(-50.))
                .min_val(T::from_f64(50.));
            nodes.push(node);
        }
        let (q, p_left, p_right) = advance_sabr(&nodes, k0, params.expiry, config.t_steps, 50.)
            .map_err(KlsSabrError::InvalidInput)?;

        // Accumulate inwards up to the largest mass, including the two
        // atoms. Rounding in total mass cannot then erase a small tail.
        let split = std::iter::once(&p_left)
            .chain(&q)
            .chain([&p_right])
            .enumerate()
            .max_by(|a, b| a.1.val().total_cmp(&b.1.val()))
            .unwrap()
            .0;
        let mut cdf_edges = Vec::with_capacity(split);
        let mut cum = p_left;
        let mut num_forward = f_min * p_left + f_max * p_right;
        for k in 0..m {
            if k < split {
                cdf_edges.push(cum);
            }
            cum += q[k];
            num_forward += f_int[k] * q[k];
        }
        let total_prob = cum + p_right;
        let mut survival_edges = Vec::with_capacity(m + 1 - split);
        if split > m {
            cdf_edges.push(cum);
        } else {
            let mut tail = p_right;
            survival_edges.push(tail);
            for &mass in q[split..].iter().rev() {
                tail += mass;
                survival_edges.push(tail);
            }
        }
        if !p_left.all_lanes_finite()
            || !p_right.all_lanes_finite()
            || !total_prob.all_lanes_finite()
            || !survival_edges.iter().all(Real::all_lanes_finite)
            || !num_forward.all_lanes_finite()
            || (total_prob.val() - 1.).abs() > 1e-10
            || (num_forward.val() - params.forward.val()).abs()
                > 1e-10 * f0_s.val().max(params.shift.val().abs())
        {
            return Err(KlsSabrError::InvalidInput(
                "SABR density failed probability or forward conservation",
            ));
        }

        Ok(Self {
            params,
            config,
            z_min,
            z_max,
            z_step,
            f_min,
            f_max,
            grid_strikes: f_int,
            cell_edges,
            prob_masses: q,
            p_left,
            p_right,
            cdf_edges,
            survival_edges,
            total_prob,
            num_forward,
        })
    }

    pub fn params(&self) -> &KlsSabrParams<T> {
        &self.params
    }
    pub fn grid_config(&self) -> KlsSabrGridConfig {
        self.config
    }
    pub fn z_min(&self) -> T {
        self.z_min
    }
    pub fn z_max(&self) -> T {
        self.z_max
    }
    pub fn z_step(&self) -> T {
        self.z_step
    }
    pub fn f_min(&self) -> T {
        self.f_min
    }
    pub fn f_max(&self) -> T {
        self.f_max
    }
    pub fn grid_strikes(&self) -> &[T] {
        &self.grid_strikes
    }
    pub fn probability_masses(&self) -> &[T] {
        &self.prob_masses
    }
    pub fn boundary_probs(&self) -> (T, T) {
        (self.p_left, self.p_right)
    }
    pub fn total_probability(&self) -> T {
        self.total_prob
    }
    pub fn numerical_forward(&self) -> T {
        self.num_forward
    }
    pub fn y_of_f(&self, f: T) -> T {
        y_of_f_raw(&self.params, f)
    }
    pub fn f_of_y(&self, y: T) -> T {
        f_of_y_raw(&self.params, y)
    }
    pub fn z_of_y(&self, y: T) -> T {
        z_of_y_raw(&self.params, y)
    }
    pub fn y_of_z(&self, z: T) -> T {
        y_of_z_raw(&self.params, z)
    }
    pub fn z_of_f(&self, f: T) -> T {
        self.z_of_y(self.y_of_f(f))
    }
    pub fn f_of_z(&self, z: T) -> T {
        self.f_of_y(self.y_of_z(z))
    }

    #[inline]
    fn locate_cell(&self, strike_val: f64) -> usize {
        self.cell_edges
            .partition_point(|e| e.val() <= strike_val)
            .saturating_sub(1)
            .min(self.grid_strikes.len() - 1)
    }

    /// Returns `(density(K), upper_tail_mass, partial_call, partial_put)` inside cell `k`
    /// using a moment-exact non-negative linear density (or two-half uniform fallback if
    /// centroid $\mu \notin [1/3, 2/3]$) matching cell mass $Q_k$ and centroid $F_k$ identically.
    fn cell_moments(&self, k: usize, strike: T) -> (T, T, T, T) {
        let (a, b, fk, qk) = (
            self.cell_edges[k],
            self.cell_edges[k + 1],
            self.grid_strikes[k],
            self.prob_masses[k],
        );
        let h = b - a;
        let mu = (fk - a) / h;

        if mu.val() >= 1.0 / 3.0 && mu.val() <= 2.0 / 3.0 {
            let alpha = mu * 6.0 - 3.0;
            let (p0, p1) = (T::one() - alpha, T::one() + alpha);
            let (u, v) = ((strike - a) / h, (b - strike) / h);
            let pu = p0 * v + p1 * u;
            (
                (qk / h) * pu,
                qk * v * (pu + p1) * 0.5,
                (qk * h) * (v * v) * (pu / 6.0 + p1 / 3.0),
                (qk * h) * (u * u) * (p0 / 3.0 + pu / 6.0),
            )
        } else {
            let (left_len, right_len) = (fk - a, b - fk);
            let (q_left, q_right) = ((T::one() - mu) * qk, mu * qk);
            if strike.val() <= fk.val() {
                let (rem_l, span_l) = (fk - strike, strike - a);
                (
                    q_left / left_len,
                    q_left * (rem_l / left_len) + q_right,
                    q_left * (rem_l / left_len) * rem_l * 0.5 + q_right * (rem_l + right_len * 0.5),
                    q_left * (span_l / left_len) * span_l * 0.5,
                )
            } else {
                let (rem_r, span_r) = (b - strike, strike - fk);
                (
                    q_right / right_len,
                    q_right * (rem_r / right_len),
                    q_right * (rem_r / right_len) * rem_r * 0.5,
                    q_left * (span_r + left_len * 0.5)
                        + q_right * (span_r / right_len) * span_r * 0.5,
                )
            }
        }
    }

    /// Continuous interior risk-neutral probability density $q(K) \ge 0$ for $K \in (F_{\min}, F_{\max})$.
    pub fn density(&self, strike: T) -> T {
        if strike.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if strike.val() <= self.f_min.val() || strike.val() >= self.f_max.val() {
            return T::zero();
        }
        self.cell_moments(self.locate_cell(strike.val()), strike)
            .0
            .max_val(T::zero())
    }

    /// Discounted European call price $D \cdot \mathbb{E}[(F_T - K)_+]$.
    /// At either endpoint the right strike derivative equals minus the strict digital call.
    pub fn call_price(&self, strike: T, discount: T) -> T {
        if strike.val().is_nan() || discount.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let undisc = if strike.val() < self.f_min.val() {
            self.num_forward - strike * self.total_prob
        } else if strike.val() >= self.f_max.val() {
            T::zero()
        } else {
            let k = self.locate_cell(strike.val());
            let mut sum = self.cell_moments(k, strike).2 + (self.f_max - strike) * self.p_right;
            for (&fj, &qj) in self.grid_strikes[(k + 1)..]
                .iter()
                .zip(&self.prob_masses[(k + 1)..])
            {
                sum += (fj - strike) * qj;
            }
            sum
        };
        discount * undisc
    }

    /// Discounted European put price $D \cdot \mathbb{E}[(K - F_T)_+]$.
    /// At either endpoint the right strike derivative includes any probability mass there.
    pub fn put_price(&self, strike: T, discount: T) -> T {
        if strike.val().is_nan() || discount.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let undisc = if strike.val() < self.f_min.val() {
            T::zero()
        } else if strike.val() >= self.f_max.val() {
            strike * self.total_prob - self.num_forward
        } else {
            let k = self.locate_cell(strike.val());
            let mut sum = (strike - self.f_min) * self.p_left + self.cell_moments(k, strike).3;
            for (&fj, &qj) in self.grid_strikes[..k].iter().zip(&self.prob_masses[..k]) {
                sum += (strike - fj) * qj;
            }
            sum
        };
        discount * undisc
    }

    /// Discounted cash-or-nothing digital call price $D \cdot \mathbb{P}(F_T > K)$.
    pub fn digital_call_price(&self, strike: T, discount: T) -> T {
        if strike.val().is_nan() || discount.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let undisc = if strike.val() < self.f_min.val() {
            self.total_prob
        } else if strike.val() == self.f_min.val() {
            self.prob_masses
                .iter()
                .fold(self.p_right, |sum, &x| sum + x)
        } else if strike.val() >= self.f_max.val() {
            T::zero()
        } else {
            let k = self.locate_cell(strike.val());
            let mut sum = self.cell_moments(k, strike).1 + self.p_right;
            for &qj in &self.prob_masses[(k + 1)..] {
                sum += qj;
            }
            sum
        };
        discount * undisc
    }

    fn otm_undiscounted(&self, strike: T) -> (T, bool, T) {
        let fwd = self.num_forward;
        let is_call = strike.val() >= fwd.val();
        let otm = if is_call {
            self.call_price(strike, T::one())
        } else {
            self.put_price(strike, T::one())
        };
        (fwd, is_call, otm)
    }

    /// Implied shifted Black-76 lognormal volatility at strike $K > -s$, with IFT AD lifting.
    pub fn implied_shifted_black_vol(&self, strike: T) -> Result<T, KlsSabrError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(KlsSabrError::InvalidInput("strike must be finite"));
            }
            let (fwd, is_call, otm) = self.otm_undiscounted(strike);
            let k_shifted = strike + self.params.shift;
            if !k_shifted.all_lanes_finite() || k_shifted.val() <= 0.0 {
                return Err(KlsSabrError::InvalidInput(
                    "shifted strike (strike + shift) must be strictly positive",
                ));
            }
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            implied_black_with_difference(
                fwd + self.params.shift,
                k_shifted,
                fwd - strike,
                self.params.expiry,
                otm,
                is_call,
            )
            .map_err(|_| KlsSabrError::ImpliedVolFailed)
        })
    }

    /// Implied Bachelier normal volatility at any finite strike $K$, with IFT AD lifting.
    pub fn implied_bachelier_vol(&self, strike: T) -> Result<T, KlsSabrError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(KlsSabrError::InvalidInput("strike must be finite"));
            }
            let (fwd, is_call, otm) = self.otm_undiscounted(strike);
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_bachelier_otm_vol(fwd, strike, self.params.expiry, otm, is_call, 0)
                .map_err(|_| KlsSabrError::ImpliedVolFailed)
        })
    }

    /// Monotone inverse cumulative distribution function $F^{-1}(p)$ for $p \in [0, 1]$.
    pub fn inverse_cdf(&self, prob: T) -> T {
        if prob.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let m = self.grid_strikes.len();
        if prob.val() <= self.p_left.val() {
            return self.f_min;
        }
        if 1. - prob.val() <= self.p_right.val() {
            return self.f_max;
        }
        let lo = self.cdf_edges.last().copied().unwrap_or(T::zero());
        let hi = self.survival_edges.last().copied().unwrap_or(T::zero());
        let surv = T::one() - prob;
        let right = surv.val() <= hi.val();
        let (k, w) = if prob.val() > lo.val() && !right {
            // Use one interpolation throughout the joining cell. Switching
            // at p=1/2 inside a cell could create a non-monotone quantile.
            if self.cdf_edges.is_empty() {
                return self.f_min;
            }
            if self.survival_edges.is_empty() {
                return self.f_max;
            }
            (self.cdf_edges.len() - 1, (prob - lo) / (T::one() - lo - hi))
        } else {
            let (target, edges) = if right {
                (surv, &self.survival_edges)
            } else {
                (prob, &self.cdf_edges)
            };
            let idx = edges.partition_point(|c| c.val() < target.val()) - 1;
            let k = if right { m - 1 - idx } else { idx };
            (k, (target - edges[idx]) / self.prob_masses[k])
        };
        let w = w.max_val(T::zero()).min_val(T::one());
        let (a, b, fk) = (
            self.cell_edges[k],
            self.cell_edges[k + 1],
            self.grid_strikes[k],
        );
        let mu = (fk - a) / (b - a);
        let linear = (1. / 3. ..=2. / 3.).contains(&mu.val());
        let (a, b, mu) = if right {
            (b, a, T::one() - mu)
        } else {
            (a, b, mu)
        };
        if linear {
            let alpha = mu * 6.0 - 3.0;
            let p0 = T::one() - alpha;
            let denom = p0 + (p0 * p0 + alpha * w * 4.0).max_val(T::zero()).sqrt();
            let u = if denom.val() > 0.0 {
                (w * 2.0) / denom
            } else {
                w.sqrt()
            };
            a + (b - a) * u
        } else {
            let w_left = T::one() - mu;
            if w.val() <= w_left.val() {
                a + (fk - a) * (w / w_left)
            } else {
                fk + (b - fk) * ((w - w_left) / mu)
            }
        }
    }
}

// ============================================================================
// Part 2: Carr–Madan Static-Arbitrage Checkers
// ============================================================================

/// Error returned by [`CarrMadanMarginalProbability`] and [`CarrMadanSurface`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum CarrMadanError {
    #[error("invalid Carr-Madan inputs: {0}")]
    InvalidInput(&'static str),
}

fn finite_carr<T: Real>(value: T) -> Result<T, CarrMadanError> {
    if value.all_lanes_finite() {
        Ok(value)
    } else {
        Err(CarrMadanError::InvalidInput("non-finite Carr-Madan result"))
    }
}

/// Volatility quoting convention for Carr–Madan arbitrage checking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarrMadanVolQuoteKind {
    /// Shifted Black-76 lognormal volatility with displacement `shift`.
    ShiftedLognormal { shift: f64 },
    /// Bachelier normal volatility supporting unrestricted positive or negative strikes.
    Normal,
}

impl CarrMadanVolQuoteKind {
    pub const fn lognormal() -> Self {
        Self::ShiftedLognormal { shift: 0.0 }
    }
    pub const fn shifted_lognormal(shift: f64) -> Self {
        Self::ShiftedLognormal { shift }
    }
    pub const fn normal() -> Self {
        Self::Normal
    }
    pub fn shift(self) -> f64 {
        match self {
            Self::ShiftedLognormal { shift } => shift,
            Self::Normal => 0.0,
        }
    }
}

/// Single-maturity Carr–Madan (2005) static-arbitrage diagnostic and discrete risk-neutral density.
#[derive(Debug, Clone, PartialEq)]
pub struct CarrMadanMarginalProbability<T: Real = f64> {
    strikes: Vec<T>,
    forward: T,
    expiry: T,
    call_prices: Vec<T>,
    vol_kind: CarrMadanVolQuoteKind,
    slopes: Vec<T>,
    call_spread_arbitrage: Vec<bool>,
    butterfly_arbitrage: Vec<bool>,
    density: Vec<T>,
    arbitrage_free: bool,
}

impl<T: Real> CarrMadanMarginalProbability<T> {
    /// Evaluates Carr–Madan static-arbitrage conditions from undiscounted European call prices.
    pub fn from_call_prices(
        strikes: Vec<T>,
        forward: T,
        expiry: T,
        call_prices: Vec<T>,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !forward.all_lanes_finite() || !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "forward and expiry must be finite with expiry > 0",
                ));
            }
            if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = vol_kind
                && (!(forward.val() + shift).is_finite() || forward.val() + shift <= 0.0)
            {
                return Err(CarrMadanError::InvalidInput(
                    "shift must be finite with forward + shift > 0",
                ));
            }
            let m = strikes.len();
            if m < 2 || call_prices.len() != m {
                return Err(CarrMadanError::InvalidInput(
                    "at least two matching strikes and call prices are required",
                ));
            }
            for i in 0..m {
                if !strikes[i].all_lanes_finite() || !call_prices[i].all_lanes_finite() {
                    return Err(CarrMadanError::InvalidInput(
                        "all strikes and call prices must be finite",
                    ));
                }
                if i > 0 && strikes[i].val() <= strikes[i - 1].val() {
                    return Err(CarrMadanError::InvalidInput(
                        "strikes must be strictly increasing",
                    ));
                }
                if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = vol_kind
                    && (!(strikes[i].val() + shift).is_finite() || strikes[i].val() + shift < 0.)
                {
                    return Err(CarrMadanError::InvalidInput(
                        "all shifted strikes (K + shift) must be non-negative",
                    ));
                }
            }

            let slopes: Vec<T> = (1..m)
                .map(|j| (call_prices[j] - call_prices[j - 1]) / (strikes[j] - strikes[j - 1]))
                .collect();
            let mut call_spread_arbitrage = vec![false; m];
            let mut butterfly_arbitrage = vec![false; m];
            let mut arbitrage_free = true;

            // 1. Cash bounds are independent of spread tolerances.
            let fwd_v = forward.val();
            let scale = (fwd_v + vol_kind.shift()).abs();
            for i in 0..m {
                let intrinsic = (fwd_v - strikes[i].val()).max(0.0);
                if call_prices[i].val() < intrinsic * (1. - CARR_MADAN_TOL)
                    || (vol_kind != CarrMadanVolQuoteKind::Normal
                        && call_prices[i].val() - scale > CARR_MADAN_TOL * scale)
                {
                    call_spread_arbitrage[i] = true;
                    arbitrage_free = false;
                }
            }

            // 2. Shifted-lognormal anchor at (-shift, F + shift).
            if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = vol_kind {
                let k0_s = strikes[0].val() + shift;
                if k0_s > 0. {
                    let d_left = if k0_s < 0.5 * scale {
                        (call_prices[0].val() - (fwd_v - strikes[0].val())) / k0_s - 1.
                    } else {
                        (call_prices[0].val() - scale) / k0_s
                    };
                    if !(-1.0 - CARR_MADAN_TOL..=CARR_MADAN_TOL).contains(&d_left) {
                        call_spread_arbitrage[0] = true;
                        arbitrage_free = false;
                    }
                    if slopes[0].val() < d_left - CARR_MADAN_TOL {
                        butterfly_arbitrage[0] = true;
                        butterfly_arbitrage[1] = true;
                        arbitrage_free = false;
                    }
                } else if (call_prices[0].val() - (fwd_v + shift)).abs() > CARR_MADAN_TOL * scale {
                    call_spread_arbitrage[0] = true;
                    arbitrage_free = false;
                }
            }

            // 3. Call-spread monotonicity (-1 <= d_j <= 0) and butterfly convexity (d_j >= d_{j-1}).
            for (idx, d) in slopes.iter().enumerate() {
                // A zero-cost vertical spread forces zero mass above its
                // lower strike, so a flat positive tail is inconsistent.
                let flat_call = call_prices[idx].val() > 0.
                    && call_prices[idx].val() == call_prices[idx + 1].val();
                let flat_put = vol_kind == CarrMadanVolQuoteKind::Normal
                    && d.val() == -1.
                    && call_prices[idx].val()
                        > (fwd_v - strikes[idx].val()).max(0.) * (1. + CARR_MADAN_TOL);
                if !(-1.0 - CARR_MADAN_TOL..=CARR_MADAN_TOL).contains(&d.val())
                    || flat_call
                    || flat_put
                {
                    call_spread_arbitrage[idx] = true;
                    call_spread_arbitrage[idx + 1] = true;
                    arbitrage_free = false;
                }
            }
            for j in 1..slopes.len() {
                if slopes[j].val() < slopes[j - 1].val() - CARR_MADAN_TOL {
                    butterfly_arbitrage[j - 1] = true;
                    butterfly_arbitrage[j] = true;
                    butterfly_arbitrage[j + 1] = true;
                    arbitrage_free = false;
                }
            }

            // 4. Discrete risk-neutral probabilities summing identically to 1.
            let mut density = Vec::with_capacity(m);
            density.push(T::one() + slopes[0]);
            for j in 1..(m - 1) {
                density.push(slopes[j] - slopes[j - 1]);
            }
            density.push(-slopes[m - 2]);
            if !density.iter().chain(&slopes).all(Real::all_lanes_finite) {
                return Err(CarrMadanError::InvalidInput(
                    "non-finite spread or butterfly",
                ));
            }

            Ok(Self {
                strikes,
                forward,
                expiry,
                call_prices,
                vol_kind,
                slopes,
                call_spread_arbitrage,
                butterfly_arbitrage,
                density,
                arbitrage_free,
            })
        })
    }

    /// Evaluates Carr–Madan static-arbitrage conditions from implied volatilities.
    pub fn from_implied_vols(
        strikes: Vec<T>,
        forward: T,
        expiry: T,
        implied_vols: &[T],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !forward.all_lanes_finite() || !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "forward and expiry must be finite with expiry > 0",
                ));
            }
            if strikes.len() < 2 || implied_vols.len() != strikes.len() {
                return Err(CarrMadanError::InvalidInput(
                    "at least two matching strikes and implied vols are required",
                ));
            }
            if implied_vols
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
            {
                return Err(CarrMadanError::InvalidInput(
                    "all implied vols must be finite and non-negative",
                ));
            }
            let call_prices = match vol_kind {
                CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                    if !(forward.val() + shift).is_finite() || forward.val() + shift <= 0.0 {
                        return Err(CarrMadanError::InvalidInput(
                            "shift must be finite with forward + shift > 0",
                        ));
                    }
                    let f_s = forward + shift;
                    strikes
                        .iter()
                        .zip(implied_vols)
                        .map(|(&k, &v)| {
                            if !k.all_lanes_finite()
                                || !(k.val() + shift).is_finite()
                                || k.val() + shift < 0.
                            {
                                return Err(CarrMadanError::InvalidInput(
                                    "all shifted strikes must be non-negative",
                                ));
                            }
                            let k_s = k + shift;
                            Ok(if k_s.val() == 0.0 {
                                f_s
                            } else {
                                black76_with_difference(f_s, k_s, forward - k, v, expiry, true)
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?
                }
                CarrMadanVolQuoteKind::Normal => strikes
                    .iter()
                    .zip(implied_vols)
                    .map(|(&k, &v)| {
                        if !k.all_lanes_finite() {
                            return Err(CarrMadanError::InvalidInput("all strikes must be finite"));
                        }
                        Ok(bachelier_price(forward, k, v, expiry, T::one(), true))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            };
            Self::from_call_prices(strikes, forward, expiry, call_prices, vol_kind)
        })
    }

    pub fn strikes(&self) -> &[T] {
        &self.strikes
    }
    pub fn forward(&self) -> T {
        self.forward
    }
    pub fn expiry(&self) -> T {
        self.expiry
    }
    pub fn call_prices(&self) -> &[T] {
        &self.call_prices
    }
    pub fn vol_kind(&self) -> CarrMadanVolQuoteKind {
        self.vol_kind
    }
    pub fn slopes(&self) -> &[T] {
        &self.slopes
    }
    pub fn arbitrage_free(&self) -> bool {
        self.arbitrage_free
    }
    pub fn call_spread_arbitrage(&self) -> &[bool] {
        &self.call_spread_arbitrage
    }
    pub fn butterfly_arbitrage(&self) -> &[bool] {
        &self.butterfly_arbitrage
    }
    pub fn density(&self) -> &[T] {
        &self.density
    }

    /// Evaluates the arbitrage-consistent piecewise-linear undiscounted call price $C(K)$ on this slice.
    pub fn call_price(&self, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = self.vol_kind
                && (!(strike.val() + shift).is_finite() || strike.val() + shift < 0.)
            {
                return Err(CarrMadanError::InvalidInput(
                    "shifted strike (K + shift) must be non-negative",
                ));
            }
            let m = self.strikes.len();
            let kv = strike.val();
            let price = if kv < self.strikes[0].val() {
                match self.vol_kind {
                    CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                        let f_s = self.forward + shift;
                        let k0_s = self.strikes[0] + shift;
                        let k_s = strike + shift;
                        if k0_s.val() < 0.5 * f_s.val() {
                            let time_value = self.call_prices[0] - (self.forward - self.strikes[0]);
                            self.forward - strike + time_value * (k_s / k0_s)
                        } else {
                            let weight = (self.strikes[0] - strike) / k0_s;
                            self.call_prices[0] + (f_s - self.call_prices[0]) * weight
                        }
                    }
                    CarrMadanVolQuoteKind::Normal => {
                        // Extend the first segment until the put reaches zero.
                        let line =
                            self.call_prices[0] + self.slopes[0] * (strike - self.strikes[0]);
                        line.max_val(self.forward - strike)
                    }
                }
            } else if kv > self.strikes[m - 1].val() {
                let extrap =
                    self.call_prices[m - 1] + self.slopes[m - 2] * (strike - self.strikes[m - 1]);
                extrap.max_val(T::zero())
            } else {
                let idx = self
                    .strikes
                    .partition_point(|x| x.val() <= kv)
                    .saturating_sub(1)
                    .min(m - 2);
                // Anchor at the nearer knot so a small right premium
                // survives even when the previous call is much larger.
                let anchor = if kv - self.strikes[idx].val() <= self.strikes[idx + 1].val() - kv {
                    idx
                } else {
                    idx + 1
                };
                self.call_prices[anchor] + self.slopes[idx] * (strike - self.strikes[anchor])
            };
            finite_carr(price)
        })
    }

    /// Evaluates the implied volatility on this slice at `strike` via exact IFT AD lifting.
    pub fn implied_vol(&self, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            let call = self.call_price(strike)?;
            invert_carr_madan_vol(self.forward, strike, self.expiry, call, self.vol_kind)
        })
    }

    /// Evaluates the discrete strike convexity $C_{KK}(K) = \partial^2 C / \partial K^2$
    /// interpolated across interior Carr–Madan density knots.
    pub fn strike_convexity(&self, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            let m = self.strikes.len();
            if m < 3 {
                return Err(CarrMadanError::InvalidInput(
                    "strike_convexity requires at least 3 strikes per slice",
                ));
            }
            let knot_ckk = |j: usize| -> T {
                (self.density[j] * 2.0) / (self.strikes[j + 1] - self.strikes[j - 1])
            };
            let kv = strike.val();
            if m == 3 || kv <= self.strikes[1].val() {
                return finite_carr(knot_ckk(1));
            }
            if kv >= self.strikes[m - 2].val() {
                return finite_carr(knot_ckk(m - 2));
            }
            let idx = self.strikes[1..=(m - 2)]
                .partition_point(|x| x.val() <= kv)
                .saturating_sub(1)
                .min(m - 4)
                + 1;
            let c0 = knot_ckk(idx);
            let c1 = knot_ckk(idx + 1);
            let w = (strike - self.strikes[idx]) / (self.strikes[idx + 1] - self.strikes[idx]);
            finite_carr(c0 + w * (c1 - c0))
        })
    }

    /// Compact summary matching ORE's `arbitrageAsString` (`.` none, `1` call-spread, `2` butterfly, `3` both).
    pub fn arbitrage_summary(&self) -> String {
        self.call_spread_arbitrage
            .iter()
            .zip(&self.butterfly_arbitrage)
            .map(|(&cs, &bf)| arbitrage_code_char(cs, bf, false))
            .collect()
    }
}

#[inline]
fn arbitrage_code_char(call_spread: bool, butterfly: bool, calendar: bool) -> char {
    let code = u8::from(call_spread) + 2 * u8::from(butterfly) + 4 * u8::from(calendar);
    if code == 0 {
        '.'
    } else {
        (b'0' + code) as char
    }
}

#[inline]
fn moneyness_to_strike<T: Real>(moneyness: T, forward: T, vol_kind: CarrMadanVolQuoteKind) -> T {
    match vol_kind {
        CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
            if (moneyness.val() - 1.).abs() <= 0.5 {
                (moneyness - 1.).mul_add(forward + shift, forward)
            } else {
                moneyness * (forward + shift) - shift
            }
        }
        CarrMadanVolQuoteKind::Normal => forward + moneyness,
    }
}

// Transport the cash strike on its forward-moneyness ray. Keep the
// unshifted spread: a large displacement can round K+s and F+s together.
fn strike_on_ray<T: Real>(strike: T, fwd: T, target: T, kind: CarrMadanVolQuoteKind) -> T {
    let move_f = target - fwd;
    let gap = strike - fwd;
    match kind {
        CarrMadanVolQuoteKind::Normal => {
            if move_f.val().abs() < gap.val().abs() {
                strike + move_f
            } else {
                target + gap
            }
        }
        CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
            let den = fwd + shift;
            if move_f.val().abs() <= 0.25 * den.val() && move_f.val().abs() <= gap.val().abs() {
                move_f.mul_add((strike + shift) / den, strike)
            } else if gap.val().abs() <= 0.5 * den.val() {
                (gap / den).mul_add(target + shift, target)
            } else {
                (strike + shift) / den * (target + shift) - shift
            }
        }
    }
}

fn invert_carr_madan_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    call: T,
    vol_kind: CarrMadanVolQuoteKind,
) -> Result<T, CarrMadanError> {
    let (is_call, otm) = if strike.val() >= forward.val() {
        (true, call)
    } else {
        (false, call - (forward - strike))
    };
    if !otm.all_lanes_finite() || otm.val() < -8. * f64::EPSILON * call.val().abs() {
        return Err(CarrMadanError::InvalidInput(
            "call outside implied volatility bounds",
        ));
    }
    match vol_kind {
        CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
            let f_s = forward + shift;
            let k_s = strike + shift;
            if f_s.val() <= 0.0 || k_s.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "shifted forward and strike must be strictly positive for implied vol",
                ));
            }
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            implied_black_with_difference(f_s, k_s, forward - strike, expiry, otm, is_call)
                .map_err(|_| CarrMadanError::InvalidInput("implied volatility inversion failed"))
        }
        CarrMadanVolQuoteKind::Normal => {
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_bachelier_otm_vol(forward, strike, expiry, otm, is_call, 0)
                .map_err(|_| CarrMadanError::InvalidInput("implied volatility inversion failed"))
        }
    }
}

// Calendar flags are primal diagnostics. Return the contributing knot
// indices with the interpolated quote, without recording trial prices.
fn linear_interp_call<T: Real>(
    slice: &CarrMadanMarginalProbability<T>,
    k: f64,
) -> Option<(f64, usize, usize)> {
    let strikes = &slice.strikes;
    let j = strikes.partition_point(|x| x.val() < k);
    if j < strikes.len() && k == strikes[j].val() {
        return Some((slice.call_prices[j].val(), j, j));
    }
    if j == 0 || j == strikes.len() {
        return None;
    }
    let i = j - 1;
    let w = (k - strikes[i].val()) / (strikes[j].val() - strikes[i].val());
    let c = slice.call_prices[i].val() * (1. - w) + slice.call_prices[j].val() * w;
    Some((c, i, j))
}

/// Multi-maturity Carr–Madan (2005) static-arbitrage surface checker and generic `<T: Real>`
/// call-price / implied-volatility / Dupire local-volatility evaluator.
///
/// Runs [`CarrMadanMarginalProbability`] on every maturity slice $T_0 < \dots < T_{n-1}$ and
/// checks calendar-spread monotonicity along forward-moneyness rays $m = (K + s)/(F(T) + s)$
/// ($C(T_k, K(m))/(F(T_k) + s)$ non-decreasing in $T_k$) or $m = K - F(T)$ for normal quotes.
#[derive(Debug, Clone, PartialEq)]
pub struct CarrMadanSurface<T: Real = f64> {
    expiries: Vec<T>,
    forwards: Vec<T>,
    vol_kind: CarrMadanVolQuoteKind,
    slices: Vec<CarrMadanMarginalProbability<T>>,
    calendar_arbitrage_flags: Vec<Vec<bool>>,
    has_calendar_arbitrage: bool,
    surface_arbitrage_free: bool,
}

impl<T: Real> CarrMadanSurface<T> {
    /// Checks a surface given strictly increasing expiries, forwards, a common strike grid,
    /// and undiscounted call matrix `call_prices[expiry_idx][strike_idx]`.
    pub fn from_call_prices(
        expiries: Vec<T>,
        forwards: Vec<T>,
        strikes: Vec<T>,
        call_prices: Vec<Vec<T>>,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::build(
                expiries,
                forwards,
                vol_kind,
                false,
                call_prices.len(),
                |k, f, t| {
                    CarrMadanMarginalProbability::from_call_prices(
                        strikes.clone(),
                        f,
                        t,
                        call_prices[k].clone(),
                        vol_kind,
                    )
                },
            )
        })
    }

    /// Checks a surface given strictly increasing expiries, forwards, a common strike grid,
    /// and implied volatility matrix `implied_vols[expiry_idx][strike_idx]`.
    pub fn from_implied_vols(
        expiries: Vec<T>,
        forwards: Vec<T>,
        strikes: Vec<T>,
        implied_vols: &[Vec<T>],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::build(
                expiries,
                forwards,
                vol_kind,
                false,
                implied_vols.len(),
                |k, f, t| {
                    CarrMadanMarginalProbability::from_implied_vols(
                        strikes.clone(),
                        f,
                        t,
                        &implied_vols[k],
                        vol_kind,
                    )
                },
            )
        })
    }

    /// Checks a surface on forward-moneyness rays $m_0 < \dots < m_{p-1}$ with undiscounted call prices.
    pub fn from_moneyness_call_prices(
        expiries: Vec<T>,
        forwards: Vec<T>,
        moneyness: Vec<T>,
        call_prices: Vec<Vec<T>>,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::validate_moneyness(&moneyness, vol_kind)?;
            Self::build(
                expiries,
                forwards,
                vol_kind,
                true,
                call_prices.len(),
                |k, f, t| {
                    let strikes = Self::moneyness_to_strikes(&moneyness, f, vol_kind);
                    CarrMadanMarginalProbability::from_call_prices(
                        strikes,
                        f,
                        t,
                        call_prices[k].clone(),
                        vol_kind,
                    )
                },
            )
        })
    }

    /// Checks a surface on forward-moneyness rays $m_0 < \dots < m_{p-1}$ with implied volatilities.
    pub fn from_moneyness_implied_vols(
        expiries: Vec<T>,
        forwards: Vec<T>,
        moneyness: Vec<T>,
        implied_vols: &[Vec<T>],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::validate_moneyness(&moneyness, vol_kind)?;
            Self::build(
                expiries,
                forwards,
                vol_kind,
                true,
                implied_vols.len(),
                |k, f, t| {
                    let strikes = Self::moneyness_to_strikes(&moneyness, f, vol_kind);
                    CarrMadanMarginalProbability::from_implied_vols(
                        strikes,
                        f,
                        t,
                        &implied_vols[k],
                        vol_kind,
                    )
                },
            )
        })
    }

    fn validate_moneyness(
        moneyness: &[T],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<(), CarrMadanError> {
        if moneyness.len() < 2
            || moneyness.iter().any(|m| !m.all_lanes_finite())
            || moneyness.windows(2).any(|w| w[1].val() <= w[0].val())
            || (matches!(vol_kind, CarrMadanVolQuoteKind::ShiftedLognormal { .. })
                && moneyness[0].val() < 0.0)
        {
            return Err(CarrMadanError::InvalidInput(
                "moneyness must have >= 2 strictly increasing finite points (non-negative for shifted lognormal)",
            ));
        }
        Ok(())
    }

    fn moneyness_to_strikes(
        moneyness: &[T],
        forward: T,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Vec<T> {
        moneyness
            .iter()
            .map(|&m| moneyness_to_strike(m, forward, vol_kind))
            .collect()
    }

    fn build<F>(
        expiries: Vec<T>,
        forwards: Vec<T>,
        vol_kind: CarrMadanVolQuoteKind,
        moneyness_aligned: bool,
        n_rows: usize,
        mut make_slice: F,
    ) -> Result<Self, CarrMadanError>
    where
        F: FnMut(usize, T, T) -> Result<CarrMadanMarginalProbability<T>, CarrMadanError>,
    {
        if expiries.is_empty() || forwards.len() != expiries.len() || n_rows != expiries.len() {
            return Err(CarrMadanError::InvalidInput(
                "expiries, forwards, and matrix rows must be non-empty and match",
            ));
        }
        if expiries
            .iter()
            .any(|t| !t.all_lanes_finite() || t.val() <= 0.0)
            || expiries.windows(2).any(|w| w[1].val() <= w[0].val())
        {
            return Err(CarrMadanError::InvalidInput(
                "expiries must be finite, positive, and strictly increasing",
            ));
        }
        let mut slices = Vec::with_capacity(expiries.len());
        for k in 0..expiries.len() {
            slices.push(make_slice(k, forwards[k], expiries[k])?);
        }

        let mut calendar_arbitrage_flags: Vec<Vec<bool>> = slices
            .iter()
            .map(|s| vec![false; s.strikes().len()])
            .collect();
        let mut has_calendar_arbitrage = false;
        for k in 0..slices.len() - 1 {
            let aligned = moneyness_aligned || forwards[k].val() == forwards[k + 1].val();
            let scale = |row: usize| match vol_kind {
                CarrMadanVolQuoteKind::ShiftedLognormal { shift } => forwards[row].val() + shift,
                CarrMadanVolQuoteKind::Normal => 1.,
            };
            // The difference between two linear interpolants can reach its
            // minimum at a knot of either slice in their common ray range.
            for (a, b) in [(k, k + 1), (k + 1, k)] {
                if aligned && a > b {
                    break;
                }
                let sa = &slices[a];
                let sb = &slices[b];
                for (i, &price) in sa.call_prices.iter().enumerate() {
                    let (other, left, right) = if aligned {
                        (sb.call_prices[i].val(), i, i)
                    } else {
                        let strike = strike_on_ray(
                            sa.strikes[i].val(),
                            forwards[a].val(),
                            forwards[b].val(),
                            vol_kind,
                        );
                        let Some(pair) = linear_interp_call(sb, strike) else {
                            continue;
                        };
                        pair
                    };
                    let ca = finite_carr(price.val() / scale(a))?;
                    let cb = finite_carr(other / scale(b))?;
                    let (early, late) = if a < b { (ca, cb) } else { (cb, ca) };
                    let tol = CARR_MADAN_TOL
                        * match vol_kind {
                            CarrMadanVolQuoteKind::Normal => early.abs().max(late.abs()),
                            CarrMadanVolQuoteKind::ShiftedLognormal { .. } => 1.,
                        };
                    if late < early - tol {
                        calendar_arbitrage_flags[a][i] = true;
                        calendar_arbitrage_flags[b][left] = true;
                        calendar_arbitrage_flags[b][right] = true;
                        has_calendar_arbitrage = true;
                    }
                }
            }
        }
        let surface_arbitrage_free = !has_calendar_arbitrage
            && slices
                .iter()
                .all(CarrMadanMarginalProbability::arbitrage_free);

        Ok(Self {
            expiries,
            forwards,
            vol_kind,
            slices,
            calendar_arbitrage_flags,
            has_calendar_arbitrage,
            surface_arbitrage_free,
        })
    }

    pub fn expiries(&self) -> &[T] {
        &self.expiries
    }
    pub fn forwards(&self) -> &[T] {
        &self.forwards
    }
    pub fn vol_kind(&self) -> CarrMadanVolQuoteKind {
        self.vol_kind
    }
    pub fn slices(&self) -> &[CarrMadanMarginalProbability<T>] {
        &self.slices
    }
    pub fn call_spread_arbitrage_flags(&self) -> Vec<&[bool]> {
        self.slices
            .iter()
            .map(CarrMadanMarginalProbability::call_spread_arbitrage)
            .collect()
    }
    pub fn butterfly_arbitrage_flags(&self) -> Vec<&[bool]> {
        self.slices
            .iter()
            .map(CarrMadanMarginalProbability::butterfly_arbitrage)
            .collect()
    }
    pub fn calendar_arbitrage_flags(&self) -> &[Vec<bool>] {
        &self.calendar_arbitrage_flags
    }
    pub fn has_calendar_arbitrage(&self) -> bool {
        self.has_calendar_arbitrage
    }
    pub fn surface_arbitrage_free(&self) -> bool {
        self.surface_arbitrage_free
    }

    /// Interpolates the forward $F(T)$ linearly across surface maturities (flat outside the grid).
    pub fn forward(&self, expiry: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "expiry must be finite and strictly positive",
                ));
            }
            let n = self.expiries.len();
            let tv = expiry.val();
            if n == 1 || tv <= self.expiries[0].val() {
                return Ok(self.forwards[0]);
            }
            if tv >= self.expiries[n - 1].val() {
                return Ok(self.forwards[n - 1]);
            }
            let k = self
                .expiries
                .partition_point(|t| t.val() <= tv)
                .saturating_sub(1)
                .min(n - 2);
            let w = (expiry - self.expiries[k]) / (self.expiries[k + 1] - self.expiries[k]);
            finite_carr(self.forwards[k] + w * (self.forwards[k + 1] - self.forwards[k]))
        })
    }

    fn slice_norm_call(
        slice: &CarrMadanMarginalProbability<T>,
        forward: T,
        strike: T,
    ) -> Result<T, CarrMadanError> {
        let k = strike_on_ray(strike, forward, slice.forward, slice.vol_kind);
        let call = slice.call_price(k)?;
        match slice.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { shift } => Ok(call / (slice.forward + shift)),
            CarrMadanVolQuoteKind::Normal => Ok(call),
        }
    }

    fn slice_norm_convexity(
        slice: &CarrMadanMarginalProbability<T>,
        forward: T,
        strike: T,
    ) -> Result<T, CarrMadanError> {
        let k = strike_on_ray(strike, forward, slice.forward, slice.vol_kind);
        let ckk = slice.strike_convexity(k)?;
        match slice.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { shift } => Ok((slice.forward + shift) * ckk),
            CarrMadanVolQuoteKind::Normal => Ok(ckk),
        }
    }

    fn moneyness_and_denom(&self, fwd: T, strike: T) -> Result<(T, T), CarrMadanError> {
        match self.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                if (!(strike.val() + shift).is_finite() || strike.val() + shift < 0.)
                    || fwd.val() + shift <= 0.0
                {
                    return Err(CarrMadanError::InvalidInput(
                        "shifted forward > 0 and shifted strike >= 0 required",
                    ));
                }
                let denom = fwd + shift;
                Ok(((strike + shift) / denom, denom))
            }
            CarrMadanVolQuoteKind::Normal => Ok((strike - fwd, T::one())),
        }
    }

    /// Evaluates the undiscounted European call price $C(T, K)$ via calendar-consistent
    /// interpolation along forward-moneyness rays. Outside `[expiries[0], expiries[n - 1]]`,
    /// uses static Carr–Madan call-mixture extrapolation (`T < T_0` linearly mixes intrinsic and
    /// slice `0`; `T > T_{n-1}` clamps normalized call value to the last slice).
    pub fn call_price(&self, expiry: T, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            let fwd = self.forward(expiry)?;
            let (_, denom) = self.moneyness_and_denom(fwd, strike)?;
            let n = self.expiries.len();
            let tv = expiry.val();
            let c_norm = if tv <= self.expiries[0].val() {
                let c0 = Self::slice_norm_call(&self.slices[0], fwd, strike)?;
                let intr = (fwd - strike).max_val(T::zero()) / denom;
                let w = expiry / self.expiries[0];
                intr + w * (c0 - intr)
            } else if tv >= self.expiries[n - 1].val() {
                Self::slice_norm_call(&self.slices[n - 1], fwd, strike)?
            } else {
                let k = self
                    .expiries
                    .partition_point(|t| t.val() <= tv)
                    .saturating_sub(1)
                    .min(n - 2);
                let c0 = Self::slice_norm_call(&self.slices[k], fwd, strike)?;
                let c1 = Self::slice_norm_call(&self.slices[k + 1], fwd, strike)?;
                let w = (expiry - self.expiries[k]) / (self.expiries[k + 1] - self.expiries[k]);
                c0 + w * (c1 - c0)
            };
            finite_carr(denom * c_norm)
        })
    }

    /// Evaluates the implied volatility at `(expiry, strike)` via exact IFT AD lifting.
    pub fn implied_vol(&self, expiry: T, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            let fwd = self.forward(expiry)?;
            let call = self.call_price(expiry, strike)?;
            invert_carr_madan_vol(fwd, strike, expiry, call, self.vol_kind)
        })
    }

    /// Evaluates Dupire local volatility $\sigma_{\text{loc}}(T, K)$ in forward-moneyness coordinates:
    /// $\sigma_{\text{loc}}^2 = \frac{2\,\partial_T \tilde{c}(T, m)}{m^2\,\partial_{mm}\tilde{c}(T, m)}$
    /// for shifted lognormal quotes and $\sigma_{\text{loc}, N}^2 = \frac{2\,\partial_T \tilde{c}(T, m)}{\partial_{mm}\tilde{c}(T, m)}$
    /// for normal quotes.
    pub fn local_vol(&self, expiry: T, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            let fwd = self.forward(expiry)?;
            let n = self.expiries.len();
            let tv = expiry.val();
            if tv > self.expiries[n - 1].val() {
                return Err(CarrMadanError::InvalidInput(
                    "local_vol expiry exceeds surface maximum expiry",
                ));
            }
            let (m, denom) = self.moneyness_and_denom(fwd, strike)?;
            if matches!(
                self.vol_kind,
                CarrMadanVolQuoteKind::ShiftedLognormal { .. }
            ) && m.val() <= 0.0
            {
                return Err(CarrMadanError::InvalidInput(
                    "shifted strike (K + shift) must be strictly positive for local_vol",
                ));
            }
            let (dt_c, dmm_c) = if n == 1 || tv < self.expiries[0].val() {
                // Under flat short-end implied volatility sigma_0(m) on (0, T_0),
                // evaluate d_T c_norm(T_0, m) analytically from the first slice's
                // implied volatility and pair with unscaled slice-0 convexity dmm0.
                // This avoids O(T^{-1/2}) short-end divergence and recovers exact
                // flat-vol Dupire local volatility for T < T_0 and single-slice surfaces.
                let t0 = self.expiries[0];
                let sigma0 = self.slices[0].implied_vol(strike)?;
                let sqrt_t0 = t0.sqrt();
                let st0 = sigma0 * sqrt_t0;
                let dmm0 = Self::slice_norm_convexity(&self.slices[0], fwd, strike)?;
                if st0.val() <= 0.0 {
                    (T::zero(), dmm0)
                } else {
                    let dt_c = match self.vol_kind {
                        CarrMadanVolQuoteKind::ShiftedLognormal { .. } => {
                            let log_m = if (m.val() - 1.).abs() < 0.5 {
                                ((strike - fwd) / denom).ln_1p()
                            } else {
                                m.ln()
                            };
                            let d2 = -log_m / st0 - st0 * 0.5;
                            let phi = ql_math::norm_pdf(d2);
                            (sigma0 * m * phi) / (sqrt_t0 * 2.0)
                        }
                        CarrMadanVolQuoteKind::Normal => {
                            let d = (-m) / st0;
                            let phi = ql_math::norm_pdf(d);
                            (sigma0 * phi) / (sqrt_t0 * 2.0)
                        }
                    };
                    (dt_c, dmm0)
                }
            } else {
                let k = self
                    .expiries
                    .partition_point(|t| t.val() <= tv)
                    .saturating_sub(1)
                    .min(n - 2);
                let c0 = Self::slice_norm_call(&self.slices[k], fwd, strike)?;
                let c1 = Self::slice_norm_call(&self.slices[k + 1], fwd, strike)?;
                let dt_c = (c1 - c0) / (self.expiries[k + 1] - self.expiries[k]);
                let dmm0 = Self::slice_norm_convexity(&self.slices[k], fwd, strike)?;
                let dmm1 = Self::slice_norm_convexity(&self.slices[k + 1], fwd, strike)?;
                let w = (expiry - self.expiries[k]) / (self.expiries[k + 1] - self.expiries[k]);
                (dt_c, dmm0 + w * (dmm1 - dmm0))
            };
            if !dt_c.all_lanes_finite() || !dmm_c.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("non-finite Dupire inputs"));
            }
            if dt_c.val() < 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "negative calendar derivative in local_vol",
                ));
            }
            if dmm_c.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "non-positive strike convexity in local_vol",
                ));
            }
            if dt_c.val() == 0.0 && !dt_c.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let root = dt_c.sqrt() * std::f64::consts::SQRT_2 / dmm_c.sqrt();
            let loc_vol = match self.vol_kind {
                CarrMadanVolQuoteKind::ShiftedLognormal { .. } => root / m,
                CarrMadanVolQuoteKind::Normal => root,
            };
            if !loc_vol.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput(
                    "non-finite local volatility encountered",
                ));
            }
            Ok(loc_vol)
        })
    }

    /// Multi-line summary matching ORE's `arbitrageAsString` (1=call-spread, 2=butterfly, 4=calendar).
    pub fn arbitrage_summary(&self) -> String {
        let mut out = String::new();
        for (slice, cal_row) in self.slices.iter().zip(&self.calendar_arbitrage_flags) {
            for ((&cs, &bf), &cal) in slice
                .call_spread_arbitrage()
                .iter()
                .zip(slice.butterfly_arbitrage())
                .zip(cal_row)
            {
                out.push(arbitrage_code_char(cs, bf, cal));
            }
            out.push('\n');
        }
        out
    }
}
