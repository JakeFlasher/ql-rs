//! FX local-stochastic-volatility, exact-fixing TARF and cross-smile tools.
//!
//! Each time slice holds normalized, moment-matched cell masses. TARF pricing
//! integrates the leverage-weighted variance of these slices.

use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::ou_moments::{decay_ratio, exponential_b, mean_reverting_weights};
use ql_math::quadrature::gauss_legendre;
use ql_math::{GaussianQuadratureRule, norm_cdf, norm_pdf, probabilist_gauss_hermite};
use ql_vol::{black76_price, black76_with_difference};
use std::sync::LazyLock;
use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum FxLsvTarfError {
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    #[error("calibration failed: {0}")]
    CalibrationFailed(&'static str),
    #[error("non-finite output")]
    NonFiniteOutput,
}

/// The log-forward and variance grids each require at least two points.
/// Calibration stores `nt + 1` slices, including time zero.
#[derive(Clone, Debug, PartialEq)]
pub struct FxLsvFokkerPlanckConfig {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub v_max: f64,
    pub regularization: f64,
    pub qmc_paths: usize,
    pub seed: u64,
}

impl Default for FxLsvFokkerPlanckConfig {
    fn default() -> Self {
        Self {
            nx: 41,
            nv: 15,
            nt: 24,
            x_min: -4.0,
            x_max: 4.0,
            v_max: 1.0,
            regularization: 1e-10,
            qmc_paths: 256,
            seed: 7,
        }
    }
}

/// Heston-SLV parameters used by the self-contained FP calibrator.  Rates are
/// continuously compounded and `leverage` is a multiplicative Dupire scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxHestonSlvParams<T: Real = f64> {
    pub spot: T,
    pub variance: T,
    pub kappa: T,
    pub theta: T,
    pub vol_of_vol: T,
    pub rho: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub maturity: T,
    pub leverage: T,
}

impl<T: Real> Default for FxHestonSlvParams<T> {
    fn default() -> Self {
        Self {
            spot: T::from_f64(1.0),
            variance: T::from_f64(0.04),
            kappa: T::from_f64(1.2),
            theta: T::from_f64(0.04),
            vol_of_vol: T::from_f64(0.4),
            rho: T::from_f64(-0.5),
            domestic_rate: T::from_f64(0.02),
            foreign_rate: T::from_f64(0.01),
            maturity: T::from_f64(1.0),
            leverage: T::from_f64(1.0),
        }
    }
}

/// Calibrated cell-mass density and leverage surface.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedFxLsvSurface<T: Real = f64> {
    pub times: Vec<f64>,
    pub x_grid: Vec<f64>,
    pub variance_grid: Vec<f64>,
    /// Probability masses in time-major, x-major, variance-minor order.
    pub density: Vec<T>,
    pub leverage: Vec<T>,
    pub forward: Vec<T>,
    pub params: FxHestonSlvParams<T>,
}

impl<T: Real> CalibratedFxLsvSurface<T> {
    pub fn nx(&self) -> usize {
        self.x_grid.len()
    }
    pub fn nv(&self) -> usize {
        self.variance_grid.len()
    }
    fn index(&self, time: usize, x: usize, v: usize) -> Option<usize> {
        if time >= self.times.len() || x >= self.nx() || v >= self.nv() {
            return None;
        }
        time.checked_mul(self.nx())?
            .checked_add(x)?
            .checked_mul(self.nv())?
            .checked_add(v)
    }
    pub fn mass_at(&self, time: usize, x: usize, v: usize) -> Option<T> {
        self.density.get(self.index(time, x, v)?).copied()
    }
    pub fn leverage_at(&self, time: usize, x: usize, v: usize) -> Option<T> {
        self.leverage.get(self.index(time, x, v)?).copied()
    }
    /// Sum the cell masses for a complete slice. Requires `time < self.times.len()`.
    pub fn total_mass(&self, time: usize) -> T {
        let n = self.nx() * self.nv();
        self.density[time * n..(time + 1) * n]
            .iter()
            .copied()
            .fold(T::zero(), |a, b| a + b)
    }
}

fn grid_size<T>(nx: usize, nv: usize, slices: usize) -> Result<(usize, usize), FxLsvTarfError> {
    const INVALID: FxLsvTarfError = FxLsvTarfError::InvalidInput("invalid LSV grid dimensions");
    if nx < 2 || nv < 2 || slices == 0 {
        return Err(INVALID);
    }
    let cells = nx.checked_mul(nv).ok_or(INVALID)?;
    let nodes = cells.checked_mul(slices).ok_or(INVALID)?;
    if nodes > isize::MAX as usize / size_of::<T>().max(size_of::<f64>()) {
        return Err(INVALID);
    }
    Ok((cells, nodes))
}

fn validate_params<T: Real>(p: &FxHestonSlvParams<T>) -> Result<(), FxLsvTarfError> {
    let params = [
        p.spot,
        p.variance,
        p.kappa,
        p.theta,
        p.vol_of_vol,
        p.rho,
        p.domestic_rate,
        p.foreign_rate,
        p.maturity,
        p.leverage,
    ];
    if params.iter().any(|x| !x.all_lanes_finite()) {
        return Err(FxLsvTarfError::InvalidInput(
            "non-finite Heston-SLV parameter",
        ));
    }
    if p.spot.val() <= 0.0
        || p.variance.val() < 0.0
        || p.kappa.val() <= 0.0
        || p.theta.val() < 0.0
        || p.vol_of_vol.val() < 0.0
        || p.maturity.val() <= 0.0
        || p.leverage.val() <= 0.0
        || p.rho.val().abs() >= 1.0
    {
        return Err(FxLsvTarfError::InvalidInput("Heston-SLV domain"));
    }
    Ok(())
}

/// Build a mass-conservative forward surface.  The nodal density is a
/// Gaussian/CIR moment-matched approximation. A deterministic variance within
/// the grid is represented by its two neighboring cells. The conditional
/// moment at each log-forward node is regularized towards the CIR mean.
pub fn try_calibrate_fx_lsv_fokker_planck<T: Real>(
    cfg: &FxLsvFokkerPlanckConfig,
    params: &FxHestonSlvParams<T>,
) -> Result<CalibratedFxLsvSurface<T>, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
        validate_params(params)?;
        if cfg.nt < 1
            || !cfg.x_min.is_finite()
            || !cfg.x_max.is_finite()
            || !cfg.v_max.is_finite()
            || !cfg.regularization.is_finite()
            || cfg.x_min >= cfg.x_max
            || cfg.v_max <= 0.0
            || cfg.regularization <= 0.0
        {
            return Err(FxLsvTarfError::InvalidInput("invalid FP grid"));
        }
        let nx = cfg.nx;
        let nv = cfg.nv;
        let nt = cfg.nt;
        let slices = nt
            .checked_add(1)
            .ok_or(FxLsvTarfError::InvalidInput("invalid FP grid"))?;
        let (cells, nodes) = grid_size::<T>(nx, nv, slices)?;
        let dx = (cfg.x_max - cfg.x_min) / (nx - 1) as f64;
        let dv = cfg.v_max / (nv - 1) as f64;
        if !dx.is_finite() || dx <= 0.0 || dv <= 0.0 {
            return Err(FxLsvTarfError::InvalidInput("invalid FP grid spacing"));
        }
        let x_grid = (0..nx)
            .map(|i| cfg.x_min + i as f64 * dx)
            .collect::<Vec<_>>();
        let v_grid = (0..nv).map(|j| j as f64 * dv).collect::<Vec<_>>();
        if [x_grid.as_slice(), v_grid.as_slice()]
            .iter()
            .any(|g| g.windows(2).any(|p| p[1] <= p[0] || !p[1].is_finite()))
        {
            return Err(FxLsvTarfError::InvalidInput("invalid FP grid spacing"));
        }
        let mut times = Vec::with_capacity(slices);
        let mut density = vec![T::zero(); nodes];
        let mut leverage = vec![T::zero(); nodes];
        let mut forward = vec![T::zero(); slices];
        let mut log_w = vec![T::zero(); cells];
        let reg = T::from_f64(cfg.regularization);
        let x_floor = T::from_f64(dx * dx * 0.25 + cfg.regularization);
        let v_floor = T::from_f64(dv * dv * 0.25 + cfg.regularization);
        let lev_sq = params.leverage * params.leverage;
        let v0 = params.variance;
        let theta = params.theta;
        let xi2 = params.vol_of_vol * params.vol_of_vol;
        for k in 0..=nt {
            let frac = k as f64 / nt as f64;
            let t = params.maturity * T::from_f64(frac);
            times.push(t.val());
            let kt = params.kappa * t;
            let exp_kt = (-kt).exp();
            let (dr, drift_weight) = mean_reverting_weights(kt);
            let one_minus_exp = -(-kt).exp_m1();
            let mean_v = v0 * exp_kt + theta * one_minus_exp;
            let int_var_heston = t * (v0 * dr + theta * drift_weight);
            let int_var_x = lev_sq * int_var_heston;
            let mean_x = -T::from_f64(0.5) * int_var_x;
            // Include one cell's variance floor so the t=0 Dirac mass and narrow
            // slices stay smoothly normalized in <T: Real> without underflow.
            let var_x = int_var_x + x_floor;
            let cir_var_v = xi2 * t * dr * (v0 * exp_kt + theta * one_minus_exp * T::from_f64(0.5));
            let var_v = cir_var_v + v_floor;
            let cov_xv = params.rho
                * params.leverage
                * params.vol_of_vol
                * (theta * t * dr + (v0 - theta) * t * exp_kt);
            let beta_vx = cov_xv / var_x;
            let var_v_cond = (var_v - cov_xv * beta_vx).max_val(v_floor);
            let mut max_lw = f64::NEG_INFINITY;
            for i in 0..nx {
                let dx_i = T::from_f64(x_grid[i]) - mean_x;
                let mu_v = mean_v + beta_vx * dx_i;
                let term_x = dx_i * dx_i / var_x;
                for j in 0..nv {
                    let dv_ij = T::from_f64(v_grid[j]) - mu_v;
                    let lw = -T::from_f64(0.5) * (term_x + dv_ij * dv_ij / var_v_cond);
                    max_lw = max_lw.max(lw.val());
                    log_w[i * nv + j] = lw;
                }
            }
            if !max_lw.is_finite() {
                return Err(FxLsvTarfError::CalibrationFailed("density normalization"));
            }
            let shift = T::from_f64(max_lw);
            let mut mass = T::zero();
            for idx in 0..cells {
                let w = (log_w[idx] - shift).exp();
                density[k * cells + idx] = w;
                mass += w;
            }
            if !(mass.val() > 0.0 && mass.all_lanes_finite()) {
                return Err(FxLsvTarfError::CalibrationFailed("density normalization"));
            }
            let inv_mass = T::one() / mass;
            for idx in 0..cells {
                density[k * cells + idx] *= inv_mass;
            }
            // A deterministic CIR variance is a point mass. Spread it
            // between neighboring nodes, preserving its mean and the
            // absorbing zero boundary before applying regularization.
            let fixed = k == 0 || mean_v.val() == 0. || params.vol_of_vol.val() == 0.;
            let bracket = (fixed && mean_v.val() <= v_grid[nv - 1]).then(|| {
                let j = v_grid
                    .partition_point(|&v| v <= mean_v.val())
                    .saturating_sub(1)
                    .min(nv - 2);
                let w = (mean_v - v_grid[j]) / (v_grid[j + 1] - v_grid[j]);
                (j, w)
            });
            let slice = k * cells..(k + 1) * cells;
            for (row, lev) in density[slice.clone()]
                .chunks_exact_mut(nv)
                .zip(leverage[slice].chunks_exact_mut(nv))
            {
                let p_x = row.iter().fold(T::zero(), |sum, &p| sum + p);
                if let Some((j, w)) = bracket {
                    row.fill(T::zero());
                    row[j] = p_x * (T::one() - w);
                    row[j + 1] = p_x * w;
                    lev.fill(params.leverage);
                } else {
                    // Regularize the conditional variance while retaining
                    // the target CIR mean in Gyöngy's leverage ratio.
                    let pv_x = row
                        .iter()
                        .zip(&v_grid)
                        .fold(T::zero(), |sum, (&p, &v)| sum + p * v);
                    let mass = p_x + reg;
                    let cond_v = pv_x / mass + mean_v * (reg / mass);
                    let lev_i = if cond_v.val() > 0.0 {
                        params.leverage * (mean_v.sqrt() / cond_v.sqrt())
                    } else {
                        params.leverage
                    };
                    lev.fill(lev_i);
                }
            }
            let carry = (params.domestic_rate - params.foreign_rate) * t;
            forward[k] = crate::black_delta::forward_level(params.spot, carry);
        }
        if density.iter().any(|x| !x.all_lanes_finite())
            || leverage.iter().any(|x| !x.all_lanes_finite())
            || forward
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() <= 0.)
        {
            return Err(FxLsvTarfError::NonFiniteOutput);
        }
        Ok(CalibratedFxLsvSurface {
            times,
            x_grid,
            variance_grid: v_grid,
            density,
            leverage,
            forward,
            params: *params,
        })
    })
}

pub fn calibrate_fx_lsv_fokker_planck<T: Real>(
    cfg: &FxLsvFokkerPlanckConfig,
    params: &FxHestonSlvParams<T>,
) -> Result<CalibratedFxLsvSurface<T>, FxLsvTarfError> {
    try_calibrate_fx_lsv_fokker_planck(cfg, params)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetRedemptionStyle {
    FullCoupon,
    ExactCap,
    ZeroKnockout,
}

/// Exact-fixing TARF schedule. `fixing_times` and `settlement_times` are in
/// years from today; a missing settlement vector means same-day settlement.
#[derive(Clone, Debug, PartialEq)]
pub struct FxExactTarfScheduleSpec<T: Real = f64> {
    pub notional: T,
    pub spot: T,
    pub strike: T,
    pub target_cap: T,
    pub downside_leverage: T,
    pub fixing_times: Vec<f64>,
    pub settlement_times: Vec<f64>,
    pub domestic_rate: T,
    pub foreign_rate: T,
    /// Fallback annualized volatility used by [`try_price_fx_lsv_tarf_pde`] only
    /// when the calibrated `surface` has identically zero LSV variance across
    /// all slices; otherwise pricing uses the surface's integrated LSV variance.
    pub volatility: T,
    pub knockout_barrier: Option<T>,
    pub redemption_style: TargetRedemptionStyle,
    pub smoothing_eps: f64,
}

impl<T: Real> Default for FxExactTarfScheduleSpec<T>
where
    T: Default,
{
    fn default() -> Self {
        Self {
            notional: T::from_f64(1.0),
            spot: T::from_f64(1.0),
            strike: T::from_f64(1.0),
            target_cap: T::from_f64(0.1),
            downside_leverage: T::from_f64(1.0),
            fixing_times: vec![1.0],
            settlement_times: vec![1.0],
            domestic_rate: T::zero(),
            foreign_rate: T::zero(),
            volatility: T::from_f64(0.2),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FxExactTarfReport<T: Real = f64> {
    pub npv: T,
    pub expected_knockout_time: T,
    pub expected_accumulated_profit: T,
    pub delta: T,
    pub gamma: T,
    pub target_reached_probability: T,
    pub mass_error: T,
}

/// Generic second-order univariate jet over `<T: Real>` for exact spot delta/gamma
/// propagation that preserves all outer AD lanes (`f64`, `Dual`, `Dual2`, `TapeVar`).
#[derive(Clone, Copy)]
struct Jet2<T: Real> {
    v: T,
    d1: T,
    d2: T,
}

impl<T: Real> Jet2<T> {
    #[inline]
    fn constant(v: T) -> Self {
        Self {
            v,
            d1: T::zero(),
            d2: T::zero(),
        }
    }

    #[inline]
    fn variable(v: T) -> Self {
        Self {
            v,
            d1: T::one(),
            d2: T::zero(),
        }
    }

    #[inline]
    fn zero() -> Self {
        Self::constant(T::zero())
    }

    #[inline]
    fn one() -> Self {
        Self::constant(T::one())
    }

    #[inline]
    fn scale(self, c: f64) -> Self {
        let s = T::from_f64(c);
        Self {
            v: self.v * s,
            d1: self.d1 * s,
            d2: self.d2 * s,
        }
    }

    #[inline]
    fn mul_scalar(self, c: T) -> Self {
        Self {
            v: self.v * c,
            d1: self.d1 * c,
            d2: self.d2 * c,
        }
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            d1: e * self.d1,
            d2: e * (self.d2 + self.d1 * self.d1),
        }
    }

    #[inline]
    fn ln(self) -> Self {
        let inv = T::one() / self.v;
        let d1 = self.d1 * inv;
        let d2 = self.d2 * inv - d1 * d1;
        Self {
            v: self.v.ln(),
            d1,
            d2,
        }
    }

    fn exp_m1(self) -> Self {
        Self {
            v: self.v.exp_m1(),
            ..self.exp()
        }
    }
    fn ln_1p(self) -> Self {
        let d = self.v + 1.;
        let d1 = self.d1 / d;
        Self {
            v: self.v.ln_1p(),
            d1,
            d2: self.d2 / d - d1 * d1,
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        let two_s = s * T::from_f64(2.0);
        let d1 = self.d1 / two_s;
        let d2 = (self.d2 - d1 * d1 * T::from_f64(2.0)) / two_s;
        Self { v: s, d1, d2 }
    }

    #[inline]
    fn norm_cdf(self) -> Self {
        if self.v.val().abs() > 40. {
            return Self::constant(norm_cdf(self.v));
        }
        let p = norm_pdf(self.v);
        Self {
            v: norm_cdf(self.v),
            d1: p * self.d1,
            d2: p * (self.d2 - self.v * self.d1 * self.d1),
        }
    }

    #[inline]
    fn norm_pdf(self) -> Self {
        if self.v.val().abs() > 40. {
            return Self::zero();
        }
        let p = norm_pdf(self.v);
        Self {
            v: p,
            d1: -p * self.v * self.d1,
            d2: p * ((self.v * self.v - T::one()) * self.d1 * self.d1 - self.v * self.d2),
        }
    }

    #[inline]
    fn smooth_pos(self, eps: f64) -> Self {
        let xv = self.v.val();
        let scale = xv.abs().max(1.0);
        if eps <= 0.0 || eps < SMOOTH_EPS_EXACT_MIN * scale {
            return if xv > 0.0 {
                self
            } else if xv < 0.0 {
                Self::zero()
            } else {
                self.scale(0.5)
            };
        }
        let c = xv.abs().max(eps);
        let inv_c = 1.0 / c;
        let xs = self.scale(inv_c);
        let es = eps * inv_c;
        let es2 = Self::constant(T::from_f64(es * es));
        let rs = (xs * xs + es2).sqrt();
        if xv >= 0.0 {
            (xs + rs).scale(0.5 * c)
        } else {
            (es2 / (rs - xs).scale(2.0)).scale(c)
        }
    }

    #[inline]
    fn smooth_heaviside_left_c2(self, threshold: Self, half_width: f64) -> Self {
        let diff = self - threshold;
        let dv = diff.v.val();
        if dv >= 0.0 {
            return Self::one();
        }
        let scale = self.v.val().abs().max(threshold.v.val().abs()).max(1.0);
        if half_width <= 0.0 || half_width < SMOOTH_EPS_EXACT_MIN * scale || dv * 0.5 <= -half_width
        {
            return Self::zero();
        }
        let u = diff.scale(1.0 / half_width) + Self::one();
        if u.v.val() <= -1.0 {
            Self::zero()
        } else if u.v.val() >= 1.0 {
            Self::one()
        } else {
            let u2 = u * u;
            let u3 = u2 * u;
            let u5 = u3 * u2;
            Self::constant(T::from_f64(0.5)) + u.scale(15.0 / 16.0) - u3.scale(5.0 / 8.0)
                + u5.scale(3.0 / 16.0)
        }
    }
}

impl<T: Real> std::ops::Add for Jet2<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d1: self.d1 + rhs.d1,
            d2: self.d2 + rhs.d2,
        }
    }
}

impl<T: Real> std::ops::Sub for Jet2<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d1: self.d1 - rhs.d1,
            d2: self.d2 - rhs.d2,
        }
    }
}

impl<T: Real> std::ops::Neg for Jet2<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d1: -self.d1,
            d2: -self.d2,
        }
    }
}

impl<T: Real> std::ops::Mul for Jet2<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d1: self.d1 * rhs.v + self.v * rhs.d1,
            d2: self.d2 * rhs.v + self.d1 * rhs.d1 * T::from_f64(2.0) + self.v * rhs.d2,
        }
    }
}

impl<T: Real> std::ops::Div for Jet2<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.v / rhs.v;
        let q1 = (self.d1 - q * rhs.d1) / rhs.v;
        let q2 = (self.d2 - q1 * rhs.d1 * 2. - q * rhs.d2) / rhs.v;
        Self {
            v: q,
            d1: q1,
            d2: q2,
        }
    }
}

const SMOOTH_EPS_EXACT_MIN: f64 = 1e-50;
const TARF_Z_CUTOFF: f64 = 8.0;
const TARF_MAX_GL_PANEL: f64 = 4.0;
const TARF_DP_NX_MIN: usize = 65;
const TARF_DP_NU: usize = 33;

static GH16: LazyLock<GaussianQuadratureRule> = LazyLock::new(|| {
    probabilist_gauss_hermite(16).expect("fixed 16-point probabilist Gauss-Hermite rule")
});

#[inline]
fn cdf_diff_t<T: Real>(lo: Option<T>, hi: Option<T>) -> T {
    match (lo, hi) {
        (None, None) => T::one(),
        (None, Some(h)) => norm_cdf(h),
        (Some(l), None) => norm_cdf(-l),
        (Some(l), Some(h)) if h.val() <= l.val() => T::zero(),
        (Some(l), Some(h)) if l.val() + h.val() > 0.0 => norm_cdf(-l) - norm_cdf(-h),
        (Some(l), Some(h)) => norm_cdf(h) - norm_cdf(l),
    }
}

#[inline]
fn cdf_diff_jet2<T: Real>(lo: Option<Jet2<T>>, hi: Option<Jet2<T>>) -> Jet2<T> {
    match (lo, hi) {
        (None, None) => Jet2::one(),
        (None, Some(h)) => h.norm_cdf(),
        (Some(l), None) => (-l).norm_cdf(),
        (Some(l), Some(h)) if h.v.val() <= l.v.val() => Jet2::zero(),
        (Some(l), Some(h)) if l.v.val() + h.v.val() > 0.0 => (-l).norm_cdf() - (-h).norm_cdf(),
        (Some(l), Some(h)) => h.norm_cdf() - l.norm_cdf(),
    }
}

// Probability and E[(S/K-1) 1{lo < log(S/K) < hi}]. In narrow
// intervals integrate the excess directly, avoiding a subtraction of cash legs.
fn small_log_moments<T: Real>(
    mean: Jet2<T>,
    sig: T,
    lo: Option<Jet2<T>>,
    hi: Option<Jet2<T>>,
) -> Option<(Jet2<T>, Jet2<T>)> {
    if let (Some(a), Some(b)) = (lo, hi)
        && b.v.val() - a.v.val() <= 0.1 * sig.val()
    {
        let w = b - a;
        let gl = gauss_legendre(8);
        let mut p = Jet2::zero();
        let mut gain = Jet2::zero();
        for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
            let y = a + w.scale(0.5 * (node + 1.));
            let z = (y - mean) / Jet2::constant(sig);
            let d = z.norm_pdf().scale(0.5 * weight);
            p = p + d;
            gain = gain + d * y.exp_m1();
        }
        let scaled = w / Jet2::constant(sig);
        return Some((p * scaled, gain * scaled));
    }
    if sig.val() > 1e-4 {
        return None;
    }
    let to_z = |y| (y - mean) / Jet2::constant(sig);
    let (a, b) = (lo.map(to_z), hi.map(to_z));
    let p = cdf_diff_jet2(a, b);
    // Difference between the share and cash measures over a short shift.
    // Midpoint integration with the normal-density curvature correction.
    let shifted_pdf = |z: Option<Jet2<T>>| {
        let Some(z) = z else {
            return Jet2::zero();
        };
        if z.v.val().abs() > 40. {
            return Jet2::zero();
        }
        let u = z - Jet2::constant(sig * 0.5);
        u.norm_pdf() * (Jet2::one() + (u * u - Jet2::one()).mul_scalar(sig * sig / 24.))
    };
    let shift = (shifted_pdf(a) - shifted_pdf(b)).mul_scalar(sig);
    let excess = (mean + Jet2::constant(sig * sig * 0.5)).exp_m1();
    Some((p, excess * p + (excess + Jet2::one()) * shift))
}

#[inline]
pub(super) fn lognormal_moments_t<T: Real>(
    mean: T,
    sig: T,
    lo: Option<T>,
    hi: Option<T>,
) -> (T, T) {
    if lo.zip(hi).is_some_and(|(a, b)| b.val() <= a.val()) {
        return (T::zero(), T::zero());
    }
    if let Some((p, x)) = small_log_moments(
        Jet2::constant(mean),
        sig,
        lo.map(Jet2::constant),
        hi.map(Jet2::constant),
    ) {
        return (p.v, x.v);
    }
    let inv_s = T::one() / sig;
    let sig_sq = sig * sig;
    let prob = cdf_diff_t(
        lo.map(|v| (v - mean) * inv_s),
        hi.map(|v| (v - mean) * inv_s),
    );
    let mean_shift = mean + sig_sq;
    let exp_s = (mean + sig_sq * T::from_f64(0.5)).exp()
        * cdf_diff_t(
            lo.map(|v| (v - mean_shift) * inv_s),
            hi.map(|v| (v - mean_shift) * inv_s),
        );
    (prob, exp_s - prob)
}

#[inline]
fn lognormal_moments_jet2<T: Real>(
    mean: Jet2<T>,
    sig: T,
    lo: Option<Jet2<T>>,
    hi: Option<Jet2<T>>,
) -> (Jet2<T>, Jet2<T>) {
    if lo.zip(hi).is_some_and(|(a, b)| b.v.val() <= a.v.val()) {
        return (Jet2::zero(), Jet2::zero());
    }
    if let Some(result) = small_log_moments(mean, sig, lo, hi) {
        return result;
    }
    let inv_s = T::one() / sig;
    let sig_sq = sig * sig;
    let prob = cdf_diff_jet2(
        lo.map(|v| (v - mean).mul_scalar(inv_s)),
        hi.map(|v| (v - mean).mul_scalar(inv_s)),
    );
    let mean_shift = mean + Jet2::constant(sig_sq);
    let fwd_scale = (mean + Jet2::constant(sig_sq * T::from_f64(0.5))).exp();
    let exp_s = fwd_scale
        * cdf_diff_jet2(
            lo.map(|v| (v - mean_shift).mul_scalar(inv_s)),
            hi.map(|v| (v - mean_shift).mul_scalar(inv_s)),
        );
    (prob, exp_s - prob)
}

#[derive(Clone, Copy)]
struct FixingCut<T: Real> {
    strike: T,
    gap: T,
    d2: T,
}

struct LognormalFixing<T: Real> {
    spot: T,
    carry: T,
    forward: T,
    sigma: T,
}

impl<T: Real> LognormalFixing<T> {
    fn new(spot: T, carry: T, sigma: T) -> Self {
        Self {
            spot,
            carry,
            forward: spot * carry,
            sigma,
        }
    }
    fn cut(&self, base: T, extra: T) -> FixingCut<T> {
        let strike = base + extra;
        let gap = (self.forward - base) - extra;
        let log = if gap.val().abs() <= 0.5 * strike.val() {
            (gap / strike).ln_1p()
        } else {
            ql_math::scaled_math::log_ratio(self.forward, strike)
        };
        FixingCut {
            strike,
            gap,
            d2: log / self.sigma - self.sigma * 0.5,
        }
    }
    fn option(&self, cut: FixingCut<T>, call: bool) -> Jet2<T> {
        let v = black76_with_difference(
            self.forward,
            cut.strike,
            cut.gap,
            self.sigma,
            T::one(),
            call,
        );
        let d1 = cut.d2 + self.sigma;
        let sign = if call { 1. } else { -1. };
        let delta = norm_cdf(d1 * sign) * (self.carry * sign);
        let gamma = self.carry * norm_pdf(d1) / self.sigma / self.spot;
        Jet2 {
            v,
            d1: delta,
            d2: gamma,
        }
    }
    fn digital(&self, cut: FixingCut<T>, above: bool, cash: T) -> Jet2<T> {
        let sign = if above { 1. } else { -1. };
        let v = norm_cdf(cut.d2 * sign) * cash;
        if cut.d2.val().abs() > 40. {
            return Jet2::constant(v);
        }
        let d1 = norm_pdf(cut.d2) * sign * cash / self.sigma / self.spot;
        let d2 = -d1 * (cut.d2 / self.sigma + 1.) / self.spot;
        Jet2 { v, d1, d2 }
    }
    fn between(&self, u: FixingCut<T>, b: Option<FixingCut<T>>, cash: T) -> Jet2<T> {
        match b {
            Some(b) if b.strike.val() <= u.strike.val() => Jet2::zero(),
            Some(b) if u.d2.val() > 0. => {
                self.digital(b, false, cash) - self.digital(u, false, cash)
            }
            Some(b) => self.digital(u, true, cash) - self.digital(b, true, cash),
            None => self.digital(u, true, cash),
        }
    }

    // Receive the gain between K and U, then its cap U-K up to the barrier.
    // Taking the barrier at U gives the zero-knockout payoff.
    fn bounded_gain(
        &self,
        k: FixingCut<T>,
        u: FixingCut<T>,
        width: T,
        barrier: Option<FixingCut<T>>,
    ) -> Jet2<T> {
        let rel = width / k.strike;
        if rel.val() <= 0.05 && rel.val() <= self.sigma.val() * 0.1 {
            // The interval is narrow even in standard deviations. Integrate
            // against its lognormal density before K + width rounds to K.
            let mut out = self.between(u, barrier, width);
            let gl = gauss_legendre(8);
            for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
                let x = (node + 1.) * 0.5;
                let z = k.d2 - (rel * x).ln_1p() / self.sigma;
                if z.val().abs() > 40. {
                    continue;
                }
                let value = (rel / self.sigma) / (rel * x + 1.)
                    * norm_pdf(z)
                    * (width * (x * weight * 0.5));
                let slope = value / self.sigma / self.spot;
                out.v += value;
                out.d1 -= slope * z;
                out.d2 += slope * (z * (z + self.sigma) - 1.) / self.sigma / self.spot;
            }
            return out;
        }
        // On the ITM side put parity removes the common forward.
        if self.forward.val() > u.strike.val() {
            let below = barrier
                .map(|b| self.digital(b, false, width))
                .unwrap_or_else(|| Jet2::constant(width));
            self.option(k, false) - self.option(u, false) + below
        } else {
            let above = barrier
                .map(|b| self.digital(b, true, width))
                .unwrap_or_else(Jet2::zero);
            self.option(k, true) - self.option(u, true) - above
        }
    }
}

fn integrated_lsv_variance<T: Real>(times: &[T], slice_vars: &[T], tm: f64) -> T {
    if tm <= 0.0 {
        return T::zero();
    }
    let tm_t = T::from_f64(tm);
    let mut w = T::zero();
    if times[0].val() > 0.0 {
        if tm <= times[0].val() {
            return slice_vars[0] * tm_t;
        }
        w += slice_vars[0] * times[0];
    }
    for k in 0..(times.len() - 1) {
        let t0 = times[k];
        let t1 = times[k + 1];
        if tm <= t0.val() {
            break;
        }
        if t1.val() <= t0.val() {
            continue;
        }
        if tm > t1.val() {
            w += (slice_vars[k] + slice_vars[k + 1]) * (t1 - t0) * T::from_f64(0.5);
        } else {
            let dt = tm_t - t0;
            let frac = dt / (t1 - t0);
            let v_end = slice_vars[k] + (slice_vars[k + 1] - slice_vars[k]) * frac;
            w += (slice_vars[k] + v_end) * dt * T::from_f64(0.5);
            return w;
        }
    }
    let t_last = *times.last().unwrap();
    if tm > t_last.val() {
        w += *slice_vars.last().unwrap() * (tm_t - t_last);
    }
    w
}

struct Spline1D {
    n: usize,
    h: f64,
    cp: Vec<f64>,
}

enum XLoc<T: Copy> {
    Left {
        dy: T,
    },
    Right {
        dy: T,
    },
    Interior {
        i: usize,
        w_sp: [T; 4],
        w_hm: [T; 4],
    },
}

type XLocJet2<T> = XLoc<Jet2<T>>;

fn same_nonzero_sign(a: f64, b: f64) -> bool {
    a > 0. && b > 0. || a < 0. && b < 0.
}

#[inline]
fn pchip_slope_t<T: Real>(fm: T, f0: T, fp: T, hl: f64, hr: f64) -> T {
    let sl = (f0 - fm) * T::from_f64(1.0 / hl);
    let sr = (fp - f0) * T::from_f64(1.0 / hr);
    if !same_nonzero_sign(sl.val(), sr.val()) {
        return T::zero();
    }
    let (a, b, ha, hb) = if sl.val().abs() <= sr.val().abs() {
        (sl, sr, hl, hr)
    } else {
        (sr, sl, hr, hl)
    };
    let w = (2. * hb + ha) / (3. * (ha + hb));
    a / ((a / b) * (1. - w) + w)
}

#[inline]
fn pchip_slope_jet2<T: Real>(fm: Jet2<T>, f0: Jet2<T>, fp: Jet2<T>, hl: f64, hr: f64) -> Jet2<T> {
    let sl = (f0 - fm).scale(1.0 / hl);
    let sr = (fp - f0).scale(1.0 / hr);
    if !same_nonzero_sign(sl.v.val(), sr.v.val()) {
        return Jet2::zero();
    }
    let (a, b, ha, hb) = if sl.v.val().abs() <= sr.v.val().abs() {
        (sl, sr, hl, hr)
    } else {
        (sr, sl, hr, hl)
    };
    let w = (2. * hb + ha) / (3. * (ha + hb));
    a / ((a / b).scale(1. - w) + Jet2::constant(T::from_f64(w)))
}

#[inline]
fn hyman_slope_t<T: Real>(vm2: T, vm1: T, v0: T, vp1: T, vp2: T, h: f64) -> T {
    let inv_h = T::from_f64(1.0 / h);
    let sl = (v0 - vm1) * inv_h;
    let sr = (vp1 - v0) * inv_h;
    if !same_nonzero_sign(sl.val(), sr.val()) {
        return T::zero();
    }
    let d4 = ((vp1 - vm1) * T::from_f64(8.0) - (vp2 - vm2)) * T::from_f64(1.0 / (12.0 * h));
    if sl.val() > 0.0 {
        if d4.val() <= 0.0 {
            T::zero()
        } else {
            let cap = T::from_f64(3.0) * if sl.val() < sr.val() { sl } else { sr };
            if d4.val() > cap.val() { cap } else { d4 }
        }
    } else if d4.val() >= 0.0 {
        T::zero()
    } else {
        let floor = T::from_f64(3.0) * if sl.val() > sr.val() { sl } else { sr };
        if d4.val() < floor.val() { floor } else { d4 }
    }
}

#[inline]
fn hyman_slope_jet2<T: Real>(
    vm2: Jet2<T>,
    vm1: Jet2<T>,
    v0: Jet2<T>,
    vp1: Jet2<T>,
    vp2: Jet2<T>,
    h: f64,
) -> Jet2<T> {
    let sl = (v0 - vm1).scale(1.0 / h);
    let sr = (vp1 - v0).scale(1.0 / h);
    if !same_nonzero_sign(sl.v.val(), sr.v.val()) {
        return Jet2::zero();
    }
    let d4 = ((vp1 - vm1).scale(8.0) - (vp2 - vm2)).scale(1.0 / (12.0 * h));
    if sl.v.val() > 0.0 {
        if d4.v.val() <= 0.0 {
            Jet2::zero()
        } else {
            let cap = (if sl.v.val() < sr.v.val() { sl } else { sr }).scale(3.0);
            if d4.v.val() > cap.v.val() { cap } else { d4 }
        }
    } else if d4.v.val() >= 0.0 {
        Jet2::zero()
    } else {
        let floor = (if sl.v.val() > sr.v.val() { sl } else { sr }).scale(3.0);
        if d4.v.val() < floor.v.val() {
            floor
        } else {
            d4
        }
    }
}

fn compute_uniform_monotone_slopes<T: Real>(h: f64, v: &[T], out: &mut [T]) {
    let n = v.len();
    if n < 2 {
        if n == 1 {
            out[0] = T::zero();
        }
        return;
    }
    let inv_h = T::from_f64(1.0 / h);
    out[0] = (v[1] - v[0]) * inv_h;
    out[n - 1] = (v[n - 1] - v[n - 2]) * inv_h;
    if n > 2 {
        out[1] = pchip_slope_t(v[0], v[1], v[2], h, h);
        out[n - 2] = pchip_slope_t(v[n - 3], v[n - 2], v[n - 1], h, h);
    }
    for k in 2..(n.saturating_sub(2)) {
        out[k] = hyman_slope_t(v[k - 2], v[k - 1], v[k], v[k + 1], v[k + 2], h);
    }
}

impl Spline1D {
    fn new(n: usize, h: f64) -> Self {
        let mut cp = Vec::with_capacity(n - 2);
        let mut prev = 0.;
        for _ in 1..n - 1 {
            prev = 1. / (4. - prev);
            cp.push(prev);
        }
        Self { n, h, cp }
    }

    // Uniform natural cubic. Solve for h times the second derivative
    // so the evaluation weights never have to square a short mesh step.
    fn solve_m<T: Real>(&self, v: &[T], out: &mut [T]) {
        out[0] = T::zero();
        out[self.n - 1] = T::zero();
        let inv = 1. / self.h;
        for (k, &c) in self.cp.iter().enumerate() {
            let i = k + 1;
            let rhs = ((v[i + 1] - v[i]) * inv - (v[i] - v[i - 1]) * inv) * 6.;
            out[i] = (rhs - out[i - 1]) * c;
        }
        for k in (0..self.cp.len() - 1).rev() {
            out[k + 1] -= out[k + 2] * self.cp[k];
        }
    }

    fn compute_pchip_slopes<T: Real>(&self, v: &[T], out: &mut [T]) {
        compute_uniform_monotone_slopes(self.h, v, out);
    }

    #[inline]
    fn locate<T: Real>(&self, org: f64, y: T) -> XLoc<T> {
        let s = y - T::from_f64(org);
        let last = self.n - 1;
        let sv = s.val();
        if sv <= 0.0 {
            XLoc::Left { dy: s }
        } else if sv >= last as f64 * self.h {
            XLoc::Right {
                dy: s - T::from_f64(last as f64 * self.h),
            }
        } else {
            let i = ((sv / self.h) as usize).min(last - 1);
            let hi = self.h;
            let b = (s - T::from_f64(i as f64 * self.h)) * T::from_f64(1.0 / hi);
            let a = T::one() - b;
            let b2 = b * b;
            let b3 = b2 * b;
            let c = T::from_f64(hi / 6.0);
            let w_sp = [a, b, (a * a * a - a) * c, (b3 - b) * c];
            let h01 = T::from_f64(3.0) * b2 - T::from_f64(2.0) * b3;
            let h00 = T::one() - h01;
            let h10 = (b3 - T::from_f64(2.0) * b2 + b) * T::from_f64(hi);
            let h11 = (b3 - b2) * T::from_f64(hi);
            XLoc::Interior {
                i,
                w_sp,
                w_hm: [h00, h01, h10, h11],
            }
        }
    }

    #[inline]
    fn locate_jet2<T: Real>(&self, org: f64, y: Jet2<T>) -> XLocJet2<T> {
        let s = y - Jet2::constant(T::from_f64(org));
        let last = self.n - 1;
        let sv = s.v.val();
        if sv <= 0.0 {
            XLocJet2::Left { dy: s }
        } else if sv >= last as f64 * self.h {
            XLocJet2::Right {
                dy: s - Jet2::constant(T::from_f64(last as f64 * self.h)),
            }
        } else {
            let i = ((sv / self.h) as usize).min(last - 1);
            let hi = self.h;
            let b = (s - Jet2::constant(T::from_f64(i as f64 * self.h))).scale(1.0 / hi);
            let a = Jet2::one() - b;
            let b2 = b * b;
            let b3 = b2 * b;
            let c = hi / 6.0;
            let w_sp = [a, b, (a * a * a - a).scale(c), (b3 - b).scale(c)];
            let h01 = b2.scale(3.0) - b3.scale(2.0);
            let h00 = Jet2::one() - h01;
            let h10 = (b3 - b2.scale(2.0) + b).scale(hi);
            let h11 = (b3 - b2).scale(hi);
            XLocJet2::Interior {
                i,
                w_sp,
                w_hm: [h00, h01, h10, h11],
            }
        }
    }
}

struct Hermite1D {
    offs: Vec<f64>,
    h: Vec<f64>,
}

impl Hermite1D {
    fn new(offs: Vec<f64>) -> Self {
        let h: Vec<f64> = offs.windows(2).map(|w| w[1] - w[0]).collect();
        Self { offs, h }
    }

    fn compute_slopes<T: Real>(&self, v: &[T], out: &mut [T]) {
        let n = v.len();
        if n < 2 {
            if n == 1 {
                out[0] = T::zero();
            }
            return;
        }
        out[0] = (v[1] - v[0]) * T::from_f64(1.0 / self.h[0]);
        out[n - 1] = (v[n - 1] - v[n - 2]) * T::from_f64(1.0 / self.h[n - 2]);
        for k in 1..(n - 1) {
            out[k] = pchip_slope_t(v[k - 1], v[k], v[k + 1], self.h[k - 1], self.h[k]);
        }
    }

    #[inline]
    fn weights<T: Real>(&self, s: T) -> (usize, [T; 4]) {
        let last = self.offs.len() - 1;
        let sv = s.val();
        if sv <= self.offs[0] {
            return (0, [T::one(), T::zero(), T::zero(), T::zero()]);
        }
        if sv >= self.offs[last] {
            return (last - 1, [T::zero(), T::one(), T::zero(), T::zero()]);
        }
        let i = self
            .offs
            .partition_point(|&o| o <= sv)
            .saturating_sub(1)
            .min(last - 1);
        let hi = self.h[i];
        let t = (s - T::from_f64(self.offs[i])) * T::from_f64(1.0 / hi);
        let t2 = t * t;
        let t3 = t2 * t;
        let two = T::from_f64(2.0);
        let three = T::from_f64(3.0);
        let h00 = two * t3 - three * t2 + T::one();
        let h01 = three * t2 - two * t3;
        let h10 = (t3 - two * t2 + t) * T::from_f64(hi);
        let h11 = (t3 - t2) * T::from_f64(hi);
        (i, [h00, h01, h10, h11])
    }

    #[inline]
    fn weights_jet2<T: Real>(&self, s: Jet2<T>) -> (usize, [Jet2<T>; 4]) {
        let last = self.offs.len() - 1;
        let sv = s.v.val();
        if sv <= self.offs[0] {
            return (0, [Jet2::one(), Jet2::zero(), Jet2::zero(), Jet2::zero()]);
        }
        if sv >= self.offs[last] {
            return (
                last - 1,
                [Jet2::zero(), Jet2::one(), Jet2::zero(), Jet2::zero()],
            );
        }
        let i = self
            .offs
            .partition_point(|&o| o <= sv)
            .saturating_sub(1)
            .min(last - 1);
        let hi = self.h[i];
        let t = (s - Jet2::constant(T::from_f64(self.offs[i]))).scale(1.0 / hi);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = t3.scale(2.0) - t2.scale(3.0) + Jet2::one();
        let h01 = t2.scale(3.0) - t3.scale(2.0);
        let h10 = (t3 - t2.scale(2.0) + t).scale(hi);
        let h11 = (t3 - t2).scale(hi);
        (i, [h00, h01, h10, h11])
    }
}

struct SurfaceGrid<T: Real> {
    vals: Vec<T>,
    mx: Vec<T>,
    mu: Vec<T>,
    mxu: Vec<T>,
    exp_left: bool,
    exp_right: bool,
    monotone_x: bool,
}

impl<T: Real> SurfaceGrid<T> {
    fn build(
        xg: &Spline1D,
        ug: Option<&Hermite1D>,
        vals: Vec<T>,
        nu: usize,
        exp_left: bool,
        exp_right: bool,
        monotone_x: bool,
    ) -> Self {
        let nx = xg.n;
        let mut mx = vec![T::zero(); nx * nu];
        let mut col_v = vec![T::zero(); nx];
        let mut col_m = vec![T::zero(); nx];
        for k in 0..nu {
            for i in 0..nx {
                col_v[i] = vals[i * nu + k];
            }
            if monotone_x {
                xg.compute_pchip_slopes(&col_v, &mut col_m);
            } else {
                xg.solve_m(&col_v, &mut col_m);
            }
            for i in 0..nx {
                mx[i * nu + k] = col_m[i];
            }
        }
        let (mu, mxu) = if let Some(u_sp) = ug {
            let mut du = vec![T::zero(); nx * nu];
            for i in 0..nx {
                let row = i * nu;
                u_sp.compute_slopes(&vals[row..row + nu], &mut du[row..row + nu]);
            }
            if monotone_x {
                (du, Vec::new())
            } else {
                let mut mxu = vec![T::zero(); nx * nu];
                for k in 0..nu {
                    for i in 0..nx {
                        col_v[i] = du[i * nu + k];
                    }
                    xg.solve_m(&col_v, &mut col_m);
                    for i in 0..nx {
                        mxu[i * nu + k] = col_m[i];
                    }
                }
                (du, mxu)
            }
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            vals,
            mx,
            mu,
            mxu,
            exp_left,
            exp_right,
            monotone_x,
        }
    }

    #[inline]
    fn eval_1d(&self, xg: &Spline1D, loc: &XLoc<T>, k: usize, nu: usize) -> T {
        match *loc {
            XLoc::Interior { i, w_sp, w_hm } => {
                let w = if self.monotone_x { w_hm } else { w_sp };
                let r0 = i * nu + k;
                let r1 = (i + 1) * nu + k;
                w[0] * self.vals[r0]
                    + w[1] * self.vals[r1]
                    + w[2] * self.mx[r0]
                    + w[3] * self.mx[r1]
            }
            XLoc::Left { dy } => {
                let vb = self.vals[k];
                if !self.exp_left {
                    return vb;
                }
                let sl = if self.monotone_x {
                    self.mx[k]
                } else {
                    let h0 = xg.h;
                    (self.vals[nu + k] - vb) * T::from_f64(1.0 / h0)
                        - self.mx[nu + k] * T::from_f64(1. / 6.0)
                };
                vb + sl * dy.exp_m1()
            }
            XLoc::Right { dy } => {
                let l = xg.n - 1;
                let vb = self.vals[l * nu + k];
                if !self.exp_right {
                    return vb;
                }
                let sl = if self.monotone_x {
                    self.mx[l * nu + k]
                } else {
                    let hl = xg.h;
                    (vb - self.vals[(l - 1) * nu + k]) * T::from_f64(1.0 / hl)
                        + self.mx[(l - 1) * nu + k] * T::from_f64(1. / 6.0)
                };
                vb + sl * dy.exp_m1()
            }
        }
    }

    #[inline]
    fn val_u(&self, row: usize, ku: usize, wu: &[T; 4], nu: usize) -> T {
        let idx = row * nu + ku;
        wu[0] * self.vals[idx]
            + wu[1] * self.vals[idx + 1]
            + wu[2] * self.mu[idx]
            + wu[3] * self.mu[idx + 1]
    }

    #[inline]
    fn row_u(&self, row: usize, ku: usize, wu: &[T; 4], nu: usize) -> (T, T) {
        let idx = row * nu + ku;
        let v = wu[0] * self.vals[idx]
            + wu[1] * self.vals[idx + 1]
            + wu[2] * self.mu[idx]
            + wu[3] * self.mu[idx + 1];
        let m = wu[0] * self.mx[idx]
            + wu[1] * self.mx[idx + 1]
            + wu[2] * self.mxu[idx]
            + wu[3] * self.mxu[idx + 1];
        (v, m)
    }

    #[inline]
    fn eval_2d(&self, xg: &Spline1D, loc: &XLoc<T>, ku: usize, wu: &[T; 4], nu: usize) -> T {
        if self.monotone_x {
            let nx = xg.n;
            return match *loc {
                XLoc::Interior { i, w_hm, .. } => {
                    let h = xg.h;
                    let v0 = self.val_u(i, ku, wu, nu);
                    let v1 = self.val_u(i + 1, ku, wu, nu);
                    let vm1 = if i >= 1 {
                        self.val_u(i - 1, ku, wu, nu)
                    } else {
                        v0
                    };
                    let vp2 = if i + 2 < nx {
                        self.val_u(i + 2, ku, wu, nu)
                    } else {
                        v1
                    };
                    let d0 = if i == 0 {
                        (v1 - v0) * T::from_f64(1.0 / h)
                    } else if i == 1 || i + 2 >= nx {
                        pchip_slope_t(vm1, v0, v1, h, h)
                    } else {
                        let vm2 = self.val_u(i - 2, ku, wu, nu);
                        hyman_slope_t(vm2, vm1, v0, v1, vp2, h)
                    };
                    let d1 = if i + 1 == nx - 1 {
                        (v1 - v0) * T::from_f64(1.0 / h)
                    } else if i == 0 || i + 3 >= nx {
                        pchip_slope_t(v0, v1, vp2, h, h)
                    } else {
                        let vp3 = self.val_u(i + 3, ku, wu, nu);
                        hyman_slope_t(vm1, v0, v1, vp2, vp3, h)
                    };
                    w_hm[0] * v0 + w_hm[1] * v1 + w_hm[2] * d0 + w_hm[3] * d1
                }
                XLoc::Left { dy } => {
                    let vb = self.val_u(0, ku, wu, nu);
                    if !self.exp_left {
                        return vb;
                    }
                    let v1 = self.val_u(1, ku, wu, nu);
                    let sl = (v1 - vb) * T::from_f64(1.0 / xg.h);
                    vb + sl * dy.exp_m1()
                }
                XLoc::Right { dy } => {
                    let l = nx - 1;
                    let vb = self.val_u(l, ku, wu, nu);
                    if !self.exp_right {
                        return vb;
                    }
                    let vp = self.val_u(l - 1, ku, wu, nu);
                    let sl = (vb - vp) * T::from_f64(1.0 / xg.h);
                    vb + sl * dy.exp_m1()
                }
            };
        }
        match *loc {
            XLoc::Interior { i, w_sp, .. } => {
                let (v0, m0) = self.row_u(i, ku, wu, nu);
                let (v1, m1) = self.row_u(i + 1, ku, wu, nu);
                w_sp[0] * v0 + w_sp[1] * v1 + w_sp[2] * m0 + w_sp[3] * m1
            }
            XLoc::Left { dy } => {
                let (vb, _) = self.row_u(0, ku, wu, nu);
                if !self.exp_left {
                    return vb;
                }
                let (v1, m1) = self.row_u(1, ku, wu, nu);
                let h0 = xg.h;
                let sl = (v1 - vb) * T::from_f64(1.0 / h0) - m1 * T::from_f64(1. / 6.0);
                vb + sl * dy.exp_m1()
            }
            XLoc::Right { dy } => {
                let l = xg.n - 1;
                let (vb, _) = self.row_u(l, ku, wu, nu);
                if !self.exp_right {
                    return vb;
                }
                let (vp, mp) = self.row_u(l - 1, ku, wu, nu);
                let hl = xg.h;
                let sl = (vb - vp) * T::from_f64(1.0 / hl) + mp * T::from_f64(1. / 6.0);
                vb + sl * dy.exp_m1()
            }
        }
    }

    #[inline]
    fn eval_1d_jet2(&self, xg: &Spline1D, loc: &XLocJet2<T>, k: usize, nu: usize) -> Jet2<T> {
        match *loc {
            XLocJet2::Interior { i, w_sp, w_hm } => {
                let w = if self.monotone_x { w_hm } else { w_sp };
                let r0 = i * nu + k;
                let r1 = (i + 1) * nu + k;
                w[0].mul_scalar(self.vals[r0])
                    + w[1].mul_scalar(self.vals[r1])
                    + w[2].mul_scalar(self.mx[r0])
                    + w[3].mul_scalar(self.mx[r1])
            }
            XLocJet2::Left { dy } => {
                let vb = Jet2::constant(self.vals[k]);
                if !self.exp_left {
                    return vb;
                }
                let sl = if self.monotone_x {
                    self.mx[k]
                } else {
                    let h0 = xg.h;
                    (self.vals[nu + k] - self.vals[k]) * T::from_f64(1.0 / h0)
                        - self.mx[nu + k] * T::from_f64(1. / 6.0)
                };
                vb + dy.exp_m1().mul_scalar(sl)
            }
            XLocJet2::Right { dy } => {
                let l = xg.n - 1;
                let vb = Jet2::constant(self.vals[l * nu + k]);
                if !self.exp_right {
                    return vb;
                }
                let sl = if self.monotone_x {
                    self.mx[l * nu + k]
                } else {
                    let hl = xg.h;
                    (self.vals[l * nu + k] - self.vals[(l - 1) * nu + k]) * T::from_f64(1.0 / hl)
                        + self.mx[(l - 1) * nu + k] * T::from_f64(1. / 6.0)
                };
                vb + dy.exp_m1().mul_scalar(sl)
            }
        }
    }

    #[inline]
    fn val_u_jet2(&self, row: usize, ku: usize, wu: &[Jet2<T>; 4], nu: usize) -> Jet2<T> {
        let idx = row * nu + ku;
        wu[0].mul_scalar(self.vals[idx])
            + wu[1].mul_scalar(self.vals[idx + 1])
            + wu[2].mul_scalar(self.mu[idx])
            + wu[3].mul_scalar(self.mu[idx + 1])
    }

    #[inline]
    fn row_u_jet2(
        &self,
        row: usize,
        ku: usize,
        wu: &[Jet2<T>; 4],
        nu: usize,
    ) -> (Jet2<T>, Jet2<T>) {
        let idx = row * nu + ku;
        let v = wu[0].mul_scalar(self.vals[idx])
            + wu[1].mul_scalar(self.vals[idx + 1])
            + wu[2].mul_scalar(self.mu[idx])
            + wu[3].mul_scalar(self.mu[idx + 1]);
        let m = wu[0].mul_scalar(self.mx[idx])
            + wu[1].mul_scalar(self.mx[idx + 1])
            + wu[2].mul_scalar(self.mxu[idx])
            + wu[3].mul_scalar(self.mxu[idx + 1]);
        (v, m)
    }

    #[inline]
    fn eval_2d_jet2(
        &self,
        xg: &Spline1D,
        loc: &XLocJet2<T>,
        ku: usize,
        wu: &[Jet2<T>; 4],
        nu: usize,
    ) -> Jet2<T> {
        if self.monotone_x {
            let nx = xg.n;
            return match *loc {
                XLocJet2::Interior { i, w_hm, .. } => {
                    let h = xg.h;
                    let v0 = self.val_u_jet2(i, ku, wu, nu);
                    let v1 = self.val_u_jet2(i + 1, ku, wu, nu);
                    let vm1 = if i >= 1 {
                        self.val_u_jet2(i - 1, ku, wu, nu)
                    } else {
                        v0
                    };
                    let vp2 = if i + 2 < nx {
                        self.val_u_jet2(i + 2, ku, wu, nu)
                    } else {
                        v1
                    };
                    let d0 = if i == 0 {
                        (v1 - v0).scale(1.0 / h)
                    } else if i == 1 || i + 2 >= nx {
                        pchip_slope_jet2(vm1, v0, v1, h, h)
                    } else {
                        let vm2 = self.val_u_jet2(i - 2, ku, wu, nu);
                        hyman_slope_jet2(vm2, vm1, v0, v1, vp2, h)
                    };
                    let d1 = if i + 1 == nx - 1 {
                        (v1 - v0).scale(1.0 / h)
                    } else if i == 0 || i + 3 >= nx {
                        pchip_slope_jet2(v0, v1, vp2, h, h)
                    } else {
                        let vp3 = self.val_u_jet2(i + 3, ku, wu, nu);
                        hyman_slope_jet2(vm1, v0, v1, vp2, vp3, h)
                    };
                    w_hm[0] * v0 + w_hm[1] * v1 + w_hm[2] * d0 + w_hm[3] * d1
                }
                XLocJet2::Left { dy } => {
                    let vb = self.val_u_jet2(0, ku, wu, nu);
                    if !self.exp_left {
                        return vb;
                    }
                    let v1 = self.val_u_jet2(1, ku, wu, nu);
                    let sl = (v1 - vb).scale(1.0 / xg.h);
                    vb + sl * dy.exp_m1()
                }
                XLocJet2::Right { dy } => {
                    let l = nx - 1;
                    let vb = self.val_u_jet2(l, ku, wu, nu);
                    if !self.exp_right {
                        return vb;
                    }
                    let vp = self.val_u_jet2(l - 1, ku, wu, nu);
                    let sl = (vb - vp).scale(1.0 / xg.h);
                    vb + sl * dy.exp_m1()
                }
            };
        }
        match *loc {
            XLocJet2::Interior { i, w_sp, .. } => {
                let (v0, m0) = self.row_u_jet2(i, ku, wu, nu);
                let (v1, m1) = self.row_u_jet2(i + 1, ku, wu, nu);
                w_sp[0] * v0 + w_sp[1] * v1 + w_sp[2] * m0 + w_sp[3] * m1
            }
            XLocJet2::Left { dy } => {
                let (vb, _) = self.row_u_jet2(0, ku, wu, nu);
                if !self.exp_left {
                    return vb;
                }
                let (v1, m1) = self.row_u_jet2(1, ku, wu, nu);
                let h0 = xg.h;
                let sl = (v1 - vb).scale(1.0 / h0) - m1.scale(1. / 6.0);
                vb + sl * dy.exp_m1()
            }
            XLocJet2::Right { dy } => {
                let l = xg.n - 1;
                let (vb, _) = self.row_u_jet2(l, ku, wu, nu);
                if !self.exp_right {
                    return vb;
                }
                let (vp, mp) = self.row_u_jet2(l - 1, ku, wu, nu);
                let hl = xg.h;
                let sl = (vb - vp).scale(1.0 / hl) + mp.scale(1. / 6.0);
                vb + sl * dy.exp_m1()
            }
        }
    }
}

fn quad_integrate_4<T: Real>(
    mean: T,
    sig: T,
    lo: Option<T>,
    hi: Option<T>,
    mut f: impl FnMut(T) -> [T; 4],
) -> [T; 4] {
    let inv_s = T::one() / sig;
    let zl = lo.map(|v| (v - mean) * inv_s);
    let zh = hi.map(|v| (v - mean) * inv_s);
    if zl.is_some_and(|z| z.val() >= TARF_Z_CUTOFF) || zh.is_some_and(|z| z.val() <= -TARF_Z_CUTOFF)
    {
        return [T::zero(); 4];
    }
    let za_o = zl.filter(|z| z.val() > -TARF_Z_CUTOFF);
    let zb_o = zh.filter(|z| z.val() < TARF_Z_CUTOFF);
    if za_o.is_none() && zb_o.is_none() {
        let mut out = [T::zero(); 4];
        for (&z, &w) in GH16.nodes().iter().zip(GH16.weights()) {
            let vals = f(mean + sig * T::from_f64(z));
            let wt = T::from_f64(w);
            for c in 0..4 {
                out[c] += vals[c] * wt;
            }
        }
        return out;
    }
    let za = za_o.unwrap_or(T::from_f64(-TARF_Z_CUTOFF));
    let zb = zb_o.unwrap_or(T::from_f64(TARF_Z_CUTOFF));
    let width = zb.val() - za.val();
    if width <= 0.0 {
        return [T::zero(); 4];
    }
    let gl = gauss_legendre(16);
    let ns = (width / TARF_MAX_GL_PANEL).ceil().clamp(1.0, 4.0) as usize;
    let dz = (zb - za) * T::from_f64(1.0 / ns as f64);
    let half = dz * T::from_f64(0.5);
    let mut sum = [T::zero(); 4];
    for s in 0..ns {
        let mid = za + dz * T::from_f64(s as f64) + half;
        for (&xi, &wi) in gl.nodes().iter().zip(gl.weights()) {
            let z = mid + half * T::from_f64(xi);
            let wt = norm_pdf(z) * T::from_f64(wi);
            let vals = f(mean + sig * z);
            for c in 0..4 {
                sum[c] += vals[c] * wt;
            }
        }
    }
    for item in &mut sum {
        *item *= half;
    }
    sum
}

fn quad_integrate_jet2<T: Real>(
    mean: Jet2<T>,
    sig: T,
    lo: Option<Jet2<T>>,
    hi: Option<Jet2<T>>,
    mut f: impl FnMut(Jet2<T>) -> Jet2<T>,
) -> Jet2<T> {
    let inv_s = T::one() / sig;
    let zl = lo.map(|v| (v - mean).mul_scalar(inv_s));
    let zh = hi.map(|v| (v - mean).mul_scalar(inv_s));
    if zl.is_some_and(|z| z.v.val() >= TARF_Z_CUTOFF)
        || zh.is_some_and(|z| z.v.val() <= -TARF_Z_CUTOFF)
    {
        return Jet2::zero();
    }
    let za_o = zl.filter(|z| z.v.val() > -TARF_Z_CUTOFF);
    let zb_o = zh.filter(|z| z.v.val() < TARF_Z_CUTOFF);
    if za_o.is_none() && zb_o.is_none() {
        let mut out = Jet2::zero();
        for (&z, &w) in GH16.nodes().iter().zip(GH16.weights()) {
            out = out + f(mean + Jet2::constant(sig * T::from_f64(z))).scale(w);
        }
        return out;
    }
    let za = za_o.unwrap_or(Jet2::constant(T::from_f64(-TARF_Z_CUTOFF)));
    let zb = zb_o.unwrap_or(Jet2::constant(T::from_f64(TARF_Z_CUTOFF)));
    let width = zb.v.val() - za.v.val();
    if width <= 0.0 {
        return Jet2::zero();
    }
    let gl = gauss_legendre(16);
    let ns = (width / TARF_MAX_GL_PANEL).ceil().clamp(1.0, 4.0) as usize;
    let dz = (zb - za).scale(1.0 / ns as f64);
    let half = dz.scale(0.5);
    let mut sum = Jet2::zero();
    for s in 0..ns {
        let mid = za + dz.scale(s as f64) + half;
        for (&xi, &wi) in gl.nodes().iter().zip(gl.weights()) {
            let z = mid + half.scale(xi);
            let wt = z.norm_pdf().scale(wi);
            sum = sum + f(mean + z.mul_scalar(sig)) * wt;
        }
    }
    sum * half
}

fn quad_integrate_split_4<T: Real>(
    mean: T,
    sig: T,
    lo: Option<T>,
    hi: Option<T>,
    splits: &[T],
    mut f: impl FnMut(T) -> [T; 4],
) -> [T; 4] {
    if splits.is_empty() {
        return quad_integrate_4(mean, sig, lo, hi, f);
    }
    let mut out = [T::zero(); 4];
    let mut cur_lo = lo;
    for &sp in splits {
        let panel = quad_integrate_4(mean, sig, cur_lo, Some(sp), &mut f);
        for c in 0..4 {
            out[c] += panel[c];
        }
        cur_lo = Some(sp);
    }
    let panel = quad_integrate_4(mean, sig, cur_lo, hi, &mut f);
    for c in 0..4 {
        out[c] += panel[c];
    }
    out
}

fn quad_integrate_split_jet2<T: Real>(
    mean: Jet2<T>,
    sig: T,
    lo: Option<Jet2<T>>,
    hi: Option<Jet2<T>>,
    splits: &[Jet2<T>],
    mut f: impl FnMut(Jet2<T>) -> Jet2<T>,
) -> Jet2<T> {
    if splits.is_empty() {
        return quad_integrate_jet2(mean, sig, lo, hi, f);
    }
    let mut out = Jet2::zero();
    let mut cur_lo = lo;
    for &sp in splits {
        out = out + quad_integrate_jet2(mean, sig, cur_lo, Some(sp), &mut f);
        cur_lo = Some(sp);
    }
    out + quad_integrate_jet2(mean, sig, cur_lo, hi, &mut f)
}

struct TarfStep<T: Real> {
    t_m: f64,
    mu: T,
    sig: T,
    total_sig: T,
    df: T,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AccrualMode {
    Unreachable,
    ZeroCap,
    Active,
}

struct TarfRawOut<T: Real> {
    pv: Jet2<T>,
    acc: T,
    reach: T,
    ko: T,
}

fn price_single_fixing_tarf<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    step: &TarfStep<T>,
) -> TarfRawOut<T> {
    let (tm, sigma, df) = (step.t_m, step.sig, step.df);
    let carry = ((spec.domestic_rate - spec.foreign_rate) * tm).exp();
    let f = LognormalFixing::new(spec.spot, carry, sigma);
    let k = f.cut(spec.strike, T::zero());
    let u = f.cut(spec.strike, spec.target_cap);
    let barrier = spec.knockout_barrier.map(|b| f.cut(b, T::zero()));
    let p_bar = barrier.map(|b| norm_cdf(b.d2)).unwrap_or_else(T::zero);
    let (gain, loss, reach) = if let Some(b) = barrier
        && b.strike.val() <= spec.strike.val()
    {
        (
            Jet2::zero(),
            f.option(b, false) + f.digital(b, false, spec.strike - b.strike),
            T::zero(),
        )
    } else {
        let reached = f.between(u, barrier, T::one()).v;
        let gain = match barrier {
            Some(b)
                if b.strike.val() <= u.strike.val()
                    || spec.redemption_style == TargetRedemptionStyle::FullCoupon =>
            {
                f.bounded_gain(k, b, b.strike - spec.strike, Some(b))
            }
            _ => match spec.redemption_style {
                TargetRedemptionStyle::FullCoupon => f.option(k, true),
                TargetRedemptionStyle::ExactCap => f.bounded_gain(k, u, spec.target_cap, barrier),
                TargetRedemptionStyle::ZeroKnockout => {
                    f.bounded_gain(k, u, spec.target_cap, Some(u))
                }
            },
        };
        (gain, f.option(k, false), reached)
    };
    TarfRawOut {
        pv: (gain - loss.mul_scalar(spec.downside_leverage)).mul_scalar(df),
        acc: gain.v,
        reach,
        ko: (p_bar + reach) * tm,
    }
}

fn price_deterministic_tarf<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    steps: &[TarfStep<T>],
) -> TarfRawOut<T> {
    let spot_j = Jet2::variable(spec.spot);
    let fixings = steps.iter().map(|step| {
        let carry = ((spec.domestic_rate - spec.foreign_rate) * step.t_m).exp();
        (spot_j.mul_scalar(carry), step.df, step.t_m)
    });
    deterministic_tarf_prefix(spec, fixings, None).0
}

// Before the first random fixing, use the same cash coupons and spot jets as
// the fully deterministic contract. Only the continuation needs a grid coordinate.
fn deterministic_tarf_prefix<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    fixings: impl Iterator<Item = (Jet2<T>, T, f64)>,
    continuation: Option<AccrualMode>,
) -> (TarfRawOut<T>, Jet2<T>, Jet2<T>) {
    let strike = Jet2::constant(spec.strike);
    let target = Jet2::constant(spec.target_cap);
    let eps = spec.smoothing_eps;
    let exact = eps < SMOOTH_EPS_EXACT_MIN;
    let single = spec.fixing_times.len() == 1;
    let uncapped = continuation == Some(AccrualMode::Unreachable);
    let mut out = TarfRawOut {
        pv: Jet2::zero(),
        acc: T::zero(),
        reach: T::zero(),
        ko: T::zero(),
    };
    let mut accrued = Jet2::zero();
    let mut rounding = 0.0;
    let mut alive = Jet2::one();

    for (fwd, df, tm) in fixings {
        let p_bar = spec
            .knockout_barrier
            .map(|b| fwd.smooth_heaviside_left_c2(Jet2::constant(b), eps))
            .unwrap_or_else(Jet2::zero);
        let surv_bar = Jet2::one() - p_bar;
        let x = fwd - strike;
        let gain = x.smooth_pos(eps);
        let loss = (-x).smooth_pos(eps).mul_scalar(spec.downside_leverage) * surv_bar;
        let mut prior = accrued;
        prior.v = prior.v + rounding;
        let mut room = target - prior;
        if !single && room.v.val() <= 0.0 {
            room = Jet2::zero();
        }
        let reached = if exact {
            let post = crate::tarf::accrue_gain(&mut accrued.v, &mut rounding, gain.v);
            accrued.d1 += gain.d1;
            accrued.d2 += gain.d2;
            post >= target.v.val()
        } else {
            accrued = accrued + gain;
            false
        };
        let h_cap = if uncapped {
            Jet2::zero()
        } else if exact && target.v.val() > 0. {
            if reached { Jet2::one() } else { Jet2::zero() }
        } else {
            fwd.smooth_heaviside_left_c2(strike + room, eps)
        };
        let surv_cap = Jet2::one() - h_cap;
        let p_cap = h_cap * surv_bar;
        let coupon = match spec.redemption_style {
            _ if uncapped => gain * surv_bar,
            TargetRedemptionStyle::FullCoupon => gain * surv_bar,
            TargetRedemptionStyle::ExactCap if room.v.val() > 0.0 => {
                (surv_cap * gain + h_cap * room) * surv_bar
            }
            // A one-date zero cap keeps its right-hand target sensitivity.
            TargetRedemptionStyle::ExactCap if single => h_cap * target * surv_bar,
            TargetRedemptionStyle::ZeroKnockout if continuation != Some(AccrualMode::ZeroCap) => {
                gain * surv_cap * surv_bar
            }
            _ => Jet2::zero(),
        };
        out.pv = out.pv + (alive * (coupon - loss)).mul_scalar(df);
        out.acc += alive.v * coupon.v;
        out.reach += alive.v * p_cap.v;
        out.ko += alive.v * (p_bar.v + p_cap.v) * T::from_f64(tm);
        alive = if continuation.is_some() {
            alive * (surv_bar * surv_cap)
        } else {
            alive * surv_bar * surv_cap
        };
    }
    accrued.v = accrued.v + rounding;
    (out, accrued, alive)
}

fn price_uncapped_strip_tarf<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    steps: &[TarfStep<T>],
) -> TarfRawOut<T> {
    let spot_j = Jet2::variable(spec.spot);
    let strike_j = Jet2::constant(spec.strike);
    let downside_j = Jet2::constant(spec.downside_leverage);
    let eps = spec.smoothing_eps;
    let mut pv = Jet2::zero();
    let mut acc = T::zero();
    for step in steps {
        let carry = ((spec.domestic_rate - spec.foreign_rate) * step.t_m).exp();
        let df = step.df;
        let fwd = spot_j.mul_scalar(carry);
        let (call_k, put_k) = if step.total_sig.val() <= 0.0 {
            (
                (fwd - strike_j).smooth_pos(eps),
                (strike_j - fwd).smooth_pos(eps),
            )
        } else {
            let fixing = LognormalFixing::new(spec.spot, carry, step.total_sig);
            let cut = fixing.cut(spec.strike, T::zero());
            (fixing.option(cut, true), fixing.option(cut, false))
        };
        pv = pv + (call_k - put_k * downside_j).mul_scalar(df);
        acc += call_k.v;
    }
    TarfRawOut {
        pv,
        acc,
        reach: T::zero(),
        ko: T::zero(),
    }
}

#[inline]
fn eval_4_1d<T: Real>(
    grids: &[SurfaceGrid<T>; 4],
    xg: &Spline1D,
    x_lo: f64,
    y: T,
    k: usize,
    nu: usize,
) -> [T; 4] {
    let loc = xg.locate(x_lo, y);
    [
        grids[0].eval_1d(xg, &loc, k, nu),
        grids[1].eval_1d(xg, &loc, k, nu),
        grids[2].eval_1d(xg, &loc, k, nu),
        grids[3].eval_1d(xg, &loc, k, nu),
    ]
}

#[inline]
fn eval_4_2d<T: Real>(
    grids: &[SurfaceGrid<T>; 4],
    xg: &Spline1D,
    ug: &Hermite1D,
    x_lo: f64,
    y: T,
    u: T,
    nu: usize,
) -> [T; 4] {
    let loc = xg.locate(x_lo, y);
    let (ku, wu) = ug.weights(u);
    [
        grids[0].eval_2d(xg, &loc, ku, &wu, nu),
        grids[1].eval_2d(xg, &loc, ku, &wu, nu),
        grids[2].eval_2d(xg, &loc, ku, &wu, nu),
        grids[3].eval_2d(xg, &loc, ku, &wu, nu),
    ]
}

struct NextSlice<'a, T: Real> {
    x_lo: f64,
    xg: &'a Spline1D,
    ug: Option<&'a Hermite1D>,
    nu: usize,
    grids: &'a [SurfaceGrid<T>; 4],
}

struct NextPvSlice<'a, T: Real> {
    x_lo: f64,
    xg: &'a Spline1D,
    ug: Option<&'a Hermite1D>,
    nu: usize,
    pv: &'a SurfaceGrid<T>,
}

#[allow(clippy::too_many_arguments)]
fn det_chain_breakpoints_t<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    det_steps: &[TarfStep<T>],
    eff_mode: AccrualMode,
    y_k: T,
    y_b: Option<T>,
    include_self_gain: bool,
    rem_base: T,
    lo: Option<T>,
    hi: Option<T>,
) -> Vec<T> {
    if det_steps.is_empty() {
        return Vec::new();
    }
    det_chain_breakpoints_jet2(
        spec,
        det_steps,
        eff_mode,
        Jet2::constant(y_k),
        y_b.map(Jet2::constant),
        include_self_gain,
        Jet2::constant(rem_base),
        lo.map(Jet2::constant),
        hi.map(Jet2::constant),
    )
    .into_iter()
    .map(|p| p.v)
    .collect()
}

#[allow(clippy::too_many_arguments)]
fn det_chain_breakpoints_jet2<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    det_steps: &[TarfStep<T>],
    eff_mode: AccrualMode,
    y_k: Jet2<T>,
    y_b: Option<Jet2<T>>,
    include_self_gain: bool,
    rem_base: Jet2<T>,
    lo: Option<Jet2<T>>,
    hi: Option<Jet2<T>>,
) -> Vec<Jet2<T>> {
    if det_steps.is_empty() {
        return Vec::new();
    }
    let strike_j = Jet2::constant(spec.strike);
    let mut y_alive_max = hi;
    let mut pts = Vec::new();
    let mut cum_mu = T::zero();
    let mut cs = Vec::with_capacity(det_steps.len() + 1);
    if include_self_gain {
        cs.push(T::zero());
    }
    for step in det_steps {
        cum_mu += step.mu;
        cs.push(cum_mu.exp_m1());
        let cum_mu_j = Jet2::constant(cum_mu);
        if let Some(yb) = y_b {
            let y_b_j = yb - cum_mu_j;
            if lo.is_some_and(|l| y_b_j.v.val() <= l.v.val()) {
                break;
            }
            if y_alive_max.is_none_or(|h| y_b_j.v.val() < h.v.val()) {
                pts.push(y_b_j);
                y_alive_max = Some(y_b_j);
            }
        }
        let y_k_j = y_k - cum_mu_j;
        if lo.is_none_or(|l| y_k_j.v.val() > l.v.val())
            && y_alive_max.is_none_or(|h| y_k_j.v.val() < h.v.val())
        {
            pts.push(y_k_j);
        }
        match eff_mode {
            AccrualMode::Unreachable => {}
            AccrualMode::ZeroCap => {
                if lo.is_some_and(|l| y_k_j.v.val() <= l.v.val()) {
                    break;
                }
                if y_alive_max.is_none_or(|h| y_k_j.v.val() < h.v.val()) {
                    y_alive_max = Some(y_k_j);
                }
            }
            AccrualMode::Active => {
                let mut sorted_c = cs.clone();
                sorted_c.sort_by(|a, b| b.val().total_cmp(&a.val()));
                let mut sum_c = T::zero();
                let mut y_cap_j = Jet2::zero();
                for r in 0..sorted_c.len() {
                    sum_c += sorted_c[r];
                    let count = (r + 1) as f64;
                    let shift = (rem_base / strike_j - Jet2::constant(sum_c))
                        / Jet2::constant(sum_c + count);
                    let fits = r + 1 == sorted_c.len()
                        || shift.v.val() <= -sorted_c[r + 1].val() / (1. + sorted_c[r + 1].val());
                    if fits {
                        y_cap_j = shift.ln_1p();
                        break;
                    }
                }
                if lo.is_some_and(|l| y_cap_j.v.val() <= l.v.val()) {
                    break;
                }
                if y_alive_max.is_none_or(|h| y_cap_j.v.val() < h.v.val()) {
                    pts.push(y_cap_j);
                    y_alive_max = Some(y_cap_j);
                }
            }
        }
    }
    pts.sort_by(|a, b| a.v.val().total_cmp(&b.v.val()));
    let mut dedup = Vec::with_capacity(pts.len());
    for p in pts {
        let pv = p.v.val();
        if lo.is_some_and(|l| pv <= l.v.val()) || hi.is_some_and(|h| pv >= h.v.val()) {
            continue;
        }
        if dedup
            .last()
            .is_some_and(|prev: &Jet2<T>| pv == prev.v.val())
        {
            continue;
        }
        dedup.push(p);
    }
    dedup
}

#[allow(clippy::too_many_arguments)]
fn eval_det_chain_t<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    det_steps: &[TarfStep<T>],
    mode: AccrualMode,
    inv_cap: T,
    next: Option<&NextSlice<'_, T>>,
    y: T,
    u_in: T,
    k_opt: Option<usize>,
) -> [T; 4] {
    let mut cur_y = y;
    let mut cur_u = u_in;
    let mut cash = u_in.val() * spec.target_cap.val();
    let mut rounding = 0.;
    let mut u_unchanged = k_opt.is_some();
    let mut pv = T::zero();
    let mut acc = T::zero();
    let mut reach = T::zero();
    let mut ko = T::zero();
    let mut alive = true;
    for step in det_steps {
        cur_y += step.mu;
        let g = cur_y.exp_m1() * spec.strike;
        if spec
            .knockout_barrier
            .is_some_and(|b| g.val() >= b.val() - spec.strike.val())
        {
            ko += T::from_f64(step.t_m);
            alive = false;
            break;
        }
        if g.val() < 0. {
            pv += spec.downside_leverage * g * step.df;
        } else {
            match mode {
                AccrualMode::Unreachable => {
                    pv += g * step.df;
                    acc += g;
                }
                AccrualMode::ZeroCap => {
                    let coupon = match spec.redemption_style {
                        TargetRedemptionStyle::FullCoupon => g,
                        TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                            T::zero()
                        }
                    };
                    pv += coupon * step.df;
                    acc += coupon;
                    reach = T::one();
                    ko = T::from_f64(step.t_m);
                    alive = false;
                    break;
                }
                AccrualMode::Active => {
                    let rem = spec.target_cap * (T::one() - cur_u);
                    if crate::tarf::accrue_gain(&mut cash, &mut rounding, g.val())
                        >= spec.target_cap.val()
                    {
                        let coupon = match spec.redemption_style {
                            TargetRedemptionStyle::FullCoupon => g,
                            TargetRedemptionStyle::ExactCap => rem,
                            TargetRedemptionStyle::ZeroKnockout => T::zero(),
                        };
                        pv += coupon * step.df;
                        acc += coupon;
                        reach = T::one();
                        ko = T::from_f64(step.t_m);
                        alive = false;
                        break;
                    }
                    pv += g * step.df;
                    acc += g;
                    cur_u += g * inv_cap;
                    u_unchanged = false;
                }
            }
        }
    }
    if alive && let Some(ns) = next {
        let cont = match mode {
            AccrualMode::Active => {
                if u_unchanged {
                    eval_4_1d(ns.grids, ns.xg, ns.x_lo, cur_y, k_opt.unwrap(), ns.nu)
                } else {
                    eval_4_2d(
                        ns.grids,
                        ns.xg,
                        ns.ug.unwrap(),
                        ns.x_lo,
                        cur_y,
                        cur_u,
                        ns.nu,
                    )
                }
            }
            AccrualMode::Unreachable | AccrualMode::ZeroCap => {
                eval_4_1d(ns.grids, ns.xg, ns.x_lo, cur_y, 0, 1)
            }
        };
        pv += cont[0];
        acc += cont[1];
        reach += cont[2];
        ko += cont[3];
    }
    [pv, acc, reach, ko]
}

#[allow(clippy::too_many_arguments)]
fn eval_det_chain_pv_jet2<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    det_steps: &[TarfStep<T>],
    mode: AccrualMode,
    inv_cap: T,
    next: Option<&NextPvSlice<'_, T>>,
    y: Jet2<T>,
    u_in: Jet2<T>,
    u_is_zero_knot: bool,
) -> Jet2<T> {
    let strike_j = Jet2::constant(spec.strike);
    let mut cur_y = y;
    let mut cur_u = u_in;
    let mut cash = u_in.v.val() * spec.target_cap.val();
    let mut rounding = 0.;
    let mut u_unchanged = u_is_zero_knot;
    let mut pv = Jet2::zero();
    let mut alive = true;
    for step in det_steps {
        cur_y = cur_y + Jet2::constant(step.mu);
        let g = cur_y.exp_m1() * strike_j;
        if spec
            .knockout_barrier
            .is_some_and(|b| g.v.val() >= b.val() - spec.strike.val())
        {
            alive = false;
            break;
        }
        if g.v.val() < 0. {
            pv = pv + g.mul_scalar(spec.downside_leverage * step.df);
        } else {
            match mode {
                AccrualMode::Unreachable => {
                    pv = pv + g.mul_scalar(step.df);
                }
                AccrualMode::ZeroCap => {
                    let coupon = match spec.redemption_style {
                        TargetRedemptionStyle::FullCoupon => g,
                        TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                            Jet2::zero()
                        }
                    };
                    pv = pv + coupon.mul_scalar(step.df);
                    alive = false;
                    break;
                }
                AccrualMode::Active => {
                    let rem = (Jet2::one() - cur_u).mul_scalar(spec.target_cap);
                    if crate::tarf::accrue_gain(&mut cash, &mut rounding, g.v.val())
                        >= spec.target_cap.val()
                    {
                        let coupon = match spec.redemption_style {
                            TargetRedemptionStyle::FullCoupon => g,
                            TargetRedemptionStyle::ExactCap => rem,
                            TargetRedemptionStyle::ZeroKnockout => Jet2::zero(),
                        };
                        pv = pv + coupon.mul_scalar(step.df);
                        alive = false;
                        break;
                    }
                    pv = pv + g.mul_scalar(step.df);
                    cur_u = cur_u + g.mul_scalar(inv_cap);
                    u_unchanged = false;
                }
            }
        }
    }
    if alive && let Some(ns) = next {
        let loc = ns.xg.locate_jet2(ns.x_lo, cur_y);
        let cont = match mode {
            AccrualMode::Active => {
                if u_unchanged {
                    ns.pv.eval_1d_jet2(ns.xg, &loc, 0, ns.nu)
                } else {
                    let (ku, wu) = ns.ug.unwrap().weights_jet2(cur_u);
                    ns.pv.eval_2d_jet2(ns.xg, &loc, ku, &wu, ns.nu)
                }
            }
            AccrualMode::Unreachable | AccrualMode::ZeroCap => {
                ns.pv.eval_1d_jet2(ns.xg, &loc, 0, 1)
            }
        };
        pv = pv + cont;
    }
    pv
}

#[allow(clippy::too_many_arguments)]
fn eval_dp_step_t<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    step: &TarfStep<T>,
    det_tail: &[TarfStep<T>],
    mode: AccrualMode,
    inv_cap: T,
    y_k: T,
    y_b: Option<T>,
    y_lo: T,
    next: Option<&NextSlice<'_, T>>,
    x: T,
    u_in: T,
    k_opt: Option<usize>,
) -> [T; 4] {
    let mean = x + step.mu;
    let strike = spec.strike;
    let lev = spec.downside_leverage;
    let sig = step.sig;
    let has_cont = !det_tail.is_empty() || next.is_some();

    let (_, es_loss) = lognormal_moments_t(mean, sig, None, Some(y_lo));
    let loss_pay = -lev * (strike * es_loss);
    let p_bar = y_b
        .map(|yb| cdf_diff_t(Some((yb - mean) / sig), None))
        .unwrap_or(T::zero());

    let at_cap = mode == AccrualMode::Active && u_in.val() >= 1.0;
    let rem_base = if mode == AccrualMode::Active && !at_cap {
        spec.target_cap * (T::one() - u_in)
    } else {
        T::zero()
    };

    let cont_loss = if has_cont {
        let eff_mode = if at_cap { AccrualMode::ZeroCap } else { mode };
        let splits = det_chain_breakpoints_t(
            spec,
            det_tail,
            eff_mode,
            y_k,
            y_b,
            false,
            rem_base,
            None,
            Some(y_lo),
        );
        quad_integrate_split_4(mean, sig, None, Some(y_lo), &splits, |y| {
            eval_det_chain_t(spec, det_tail, mode, inv_cap, next, y, u_in, k_opt)
        })
    } else {
        [T::zero(); 4]
    };

    // Gains below the upper cutoff survive. The next interval redeems
    // under the contractual final-coupon rule. The spot barrier acts first.
    let cap = (rem_base / strike).ln_1p();
    let redeem = mode != AccrualMode::Unreachable && y_b.is_none_or(|b| b.val() > cap.val());
    let upper = if redeem { Some(cap) } else { y_b };
    let (p_cap, cap_pay) = if redeem {
        let (p, e) = lognormal_moments_t(mean, sig, Some(cap), y_b);
        let value = match spec.redemption_style {
            TargetRedemptionStyle::FullCoupon => e * strike,
            TargetRedemptionStyle::ExactCap => rem_base * p,
            TargetRedemptionStyle::ZeroKnockout => T::zero(),
        };
        (p, value)
    } else {
        (T::zero(), T::zero())
    };
    let (_, gain) = lognormal_moments_t(mean, sig, Some(y_k), upper);
    let coupon = gain * strike + cap_pay;
    let cont_gain = if has_cont && upper.is_none_or(|hi| hi.val() > 0.) {
        let splits = det_chain_breakpoints_t(
            spec,
            det_tail,
            mode,
            y_k,
            y_b,
            true,
            rem_base,
            Some(y_k),
            upper,
        );
        quad_integrate_split_4(mean, sig, Some(y_k), upper, &splits, |y| {
            let (u, k) = if mode == AccrualMode::Unreachable {
                (T::zero(), Some(0))
            } else {
                (u_in + y.exp_m1() * strike * inv_cap, None)
            };
            eval_det_chain_t(spec, det_tail, mode, inv_cap, next, y, u, k)
        })
    } else {
        [T::zero(); 4]
    };
    [
        (coupon - loss_pay) * step.df + cont_loss[0] + cont_gain[0],
        coupon + cont_loss[1] + cont_gain[1],
        p_cap + cont_loss[2] + cont_gain[2],
        (p_bar + p_cap) * T::from_f64(step.t_m) + cont_loss[3] + cont_gain[3],
    ]
}

#[allow(clippy::too_many_arguments)]
fn eval_dp_step0_pv_jet2<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    step: &TarfStep<T>,
    det_tail: &[TarfStep<T>],
    mode: AccrualMode,
    inv_cap: T,
    y_k: T,
    y_b: Option<T>,
    y_lo: T,
    next: Option<&NextPvSlice<'_, T>>,
    x_in: Jet2<T>,
    u_in: Jet2<T>,
    u_is_zero_knot: bool,
) -> Jet2<T> {
    let mean = x_in + Jet2::constant(step.mu);
    let strike_j = Jet2::constant(spec.strike);
    let lev = spec.downside_leverage;
    let sig = step.sig;
    let y_k_j = Jet2::constant(y_k);
    let y_b_j = y_b.map(Jet2::constant);
    let y_lo_j = Jet2::constant(y_lo);
    let has_cont = !det_tail.is_empty() || next.is_some();

    let (_, es_loss) = lognormal_moments_jet2(mean, sig, None, Some(y_lo_j));
    let loss_pay = (-es_loss).mul_scalar(spec.strike).mul_scalar(lev);

    let at_cap = mode == AccrualMode::Active && u_in.v.val() >= 1.0;
    let rem_base = if mode == AccrualMode::Active && !at_cap {
        (Jet2::one() - u_in).mul_scalar(spec.target_cap)
    } else {
        Jet2::zero()
    };

    let cont_loss = if has_cont {
        let eff_mode = if at_cap { AccrualMode::ZeroCap } else { mode };
        let splits = det_chain_breakpoints_jet2(
            spec,
            det_tail,
            eff_mode,
            y_k_j,
            y_b_j,
            false,
            rem_base,
            None,
            Some(y_lo_j),
        );
        quad_integrate_split_jet2(mean, sig, None, Some(y_lo_j), &splits, |y| {
            eval_det_chain_pv_jet2(spec, det_tail, mode, inv_cap, next, y, u_in, u_is_zero_knot)
        })
    } else {
        Jet2::zero()
    };

    let cap = (rem_base / strike_j).ln_1p();
    let redeem = mode != AccrualMode::Unreachable && y_b.is_none_or(|b| b.val() > cap.v.val());
    let upper = if redeem { Some(cap) } else { y_b_j };
    let cap_pay = if redeem {
        let (p, e) = lognormal_moments_jet2(mean, sig, Some(cap), y_b_j);
        match spec.redemption_style {
            TargetRedemptionStyle::FullCoupon => e.mul_scalar(spec.strike),
            TargetRedemptionStyle::ExactCap => rem_base * p,
            TargetRedemptionStyle::ZeroKnockout => Jet2::zero(),
        }
    } else {
        Jet2::zero()
    };
    let (_, gain) = lognormal_moments_jet2(mean, sig, Some(y_k_j), upper);
    let coupon = gain.mul_scalar(spec.strike) + cap_pay;
    let cont_gain = if has_cont && upper.is_none_or(|hi| hi.v.val() > 0.) {
        let splits = det_chain_breakpoints_jet2(
            spec,
            det_tail,
            mode,
            y_k_j,
            y_b_j,
            true,
            rem_base,
            Some(y_k_j),
            upper,
        );
        quad_integrate_split_jet2(mean, sig, Some(y_k_j), upper, &splits, |y| {
            let (u, k) = if mode == AccrualMode::Unreachable {
                (Jet2::zero(), true)
            } else {
                (
                    u_in + y.exp_m1().mul_scalar(spec.strike).mul_scalar(inv_cap),
                    false,
                )
            };
            eval_det_chain_pv_jet2(spec, det_tail, mode, inv_cap, next, y, u, k)
        })
    } else {
        Jet2::zero()
    };
    (coupon - loss_pay).mul_scalar(step.df) + cont_loss + cont_gain
}

fn build_slice_x_grid(center: f64, sig_scale: f64) -> (f64, Spline1D) {
    let half_w = (8.5 * sig_scale).max(128. * f64::EPSILON * center.abs());
    let target_dx = (2.0 * half_w) / (TARF_DP_NX_MIN - 1) as f64;
    let dx = 2.0_f64.powf(target_dx.log2().floor());
    let k_lo = ((center - half_w) / dx).floor();
    let k_hi = ((center + half_w) / dx).ceil();
    let n_steps = ((k_hi - k_lo) as usize).max(TARF_DP_NX_MIN - 1);
    let x_lo = k_lo * dx;
    (x_lo, Spline1D::new(n_steps + 1, dx))
}

fn price_tarf_schedule<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    steps: &[TarfStep<T>],
) -> TarfRawOut<T> {
    let m_fix = steps.len();
    let mut cm = 0.;
    let mut max_cm = 0f64;
    let mut cm_list = Vec::with_capacity(m_fix);
    let mut pos_steps = Vec::with_capacity(m_fix);
    for (m, step) in steps.iter().enumerate() {
        cm += step.mu.val();
        max_cm = max_cm.max(cm);
        cm_list.push(cm);
        if step.sig.val() > 0. {
            pos_steps.push(m);
        }
    }
    if pos_steps.is_empty() {
        return price_deterministic_tarf(spec, steps);
    }
    if m_fix == 1 {
        return price_single_fixing_tarf(spec, &steps[0]);
    }

    let log_spot = ql_math::scaled_math::log_ratio(spec.spot, spec.strike);
    let ln_s0 = log_spot.val();
    let sig_tot = steps[m_fix - 1].total_sig.val();
    let extreme = spec.strike.val() * (ln_s0 + max_cm + 12. * sig_tot).exp_m1();
    let max_single_gain = spec
        .knockout_barrier
        .map(|b| b.val() - spec.strike.val())
        .unwrap_or(f64::INFINITY)
        .min(extreme)
        .max(0.);
    let cap_unreachable = spec.target_cap.val() > 0.0
        && max_single_gain * (m_fix as f64) < spec.target_cap.val() * 0.95;

    if cap_unreachable && spec.knockout_barrier.is_none() {
        return price_uncapped_strip_tarf(spec, steps);
    }

    let mode = if cap_unreachable {
        AccrualMode::Unreachable
    } else if spec.target_cap.val() <= 0.0 {
        AccrualMode::ZeroCap
    } else {
        AccrualMode::Active
    };

    let (nu, ug_opt, u_nodes) = match mode {
        AccrualMode::Active => {
            let nu = TARF_DP_NU;
            let mut uo: Vec<f64> = (0..nu)
                .map(|k| (std::f64::consts::FRAC_PI_2 * (k as f64 / (nu - 1) as f64)).sin())
                .collect();
            uo[0] = 0.0;
            uo[nu - 1] = 1.0;
            let sp = Hermite1D::new(uo.clone());
            (nu, Some(sp), uo)
        }
        AccrualMode::Unreachable => (1, None, vec![0.0]),
        AccrualMode::ZeroCap => (1, None, vec![1.0]),
    };

    let inv_cap = if mode == AccrualMode::Active {
        T::one() / spec.target_cap
    } else {
        T::zero()
    };
    let y_k = T::zero();
    let y_b = spec
        .knockout_barrier
        .map(|b| ql_math::scaled_math::log_ratio(b, spec.strike));
    let y_lo = match y_b {
        Some(yb) if yb.val() < y_k.val() => yb,
        _ => y_k,
    };
    let exp_right_payoff = spec.knockout_barrier.is_none()
        && spec.redemption_style == TargetRedemptionStyle::FullCoupon;

    let mut next_state: Option<(f64, Spline1D, [SurfaceGrid<T>; 4])> = None;
    for r in (1..pos_steps.len()).rev() {
        let m = pos_steps[r];
        let det_end = if r + 1 < pos_steps.len() {
            pos_steps[r + 1]
        } else {
            m_fix
        };
        let det_tail = &steps[m + 1..det_end];
        let sig_prev = steps[m - 1].total_sig.val();
        let (x_lo_cur, xg_cur) = build_slice_x_grid(ln_s0 + cm_list[m - 1], sig_prev);
        let nx = xg_cur.n;
        let next_slice = next_state.as_ref().map(|(xl, xg, g)| NextSlice {
            x_lo: *xl,
            xg,
            ug: ug_opt.as_ref(),
            nu,
            grids: g,
        });
        let mut cur = core::array::from_fn::<Vec<T>, 4, _>(|_| vec![T::zero(); nx * nu]);
        for i in 0..nx {
            let x = T::from_f64(x_lo_cur + i as f64 * xg_cur.h);
            for (k, &u_k) in u_nodes.iter().enumerate() {
                let res = eval_dp_step_t(
                    spec,
                    &steps[m],
                    det_tail,
                    mode,
                    inv_cap,
                    y_k,
                    y_b,
                    y_lo,
                    next_slice.as_ref(),
                    x,
                    T::from_f64(u_k),
                    Some(k),
                );
                let idx = i * nu + k;
                for c in 0..4 {
                    cur[c][idx] = res[c];
                }
            }
        }
        let [v_pv, v_acc, v_reach, v_ko] = cur;
        let dx = xg_cur.h;
        let pchip_payoff = steps[m].sig.val() < 1.5 * dx;
        let grids = [
            SurfaceGrid::build(
                &xg_cur,
                ug_opt.as_ref(),
                v_pv,
                nu,
                true,
                exp_right_payoff,
                pchip_payoff,
            ),
            SurfaceGrid::build(
                &xg_cur,
                ug_opt.as_ref(),
                v_acc,
                nu,
                false,
                exp_right_payoff,
                pchip_payoff,
            ),
            SurfaceGrid::build(&xg_cur, ug_opt.as_ref(), v_reach, nu, false, false, true),
            SurfaceGrid::build(&xg_cur, ug_opt.as_ref(), v_ko, nu, false, false, true),
        ];
        next_state = Some((x_lo_cur, xg_cur, grids));
    }

    let p0 = pos_steps[0];
    let det_end_0 = if pos_steps.len() > 1 {
        pos_steps[1]
    } else {
        m_fix
    };
    let det_tail_0 = &steps[p0 + 1..det_end_0];

    // Bound the spot-jet direction for very small widths. The true gamma
    // remains representable when the square of a standardized jet does not.
    let scale = if sig_tot < 1e-100 { sig_tot } else { 1. };
    let mut spot = Jet2 {
        d1: T::from_f64(scale),
        ..Jet2::variable(spec.spot)
    };
    let mut x_j = Jet2 {
        v: log_spot,
        ..spot.ln()
    };
    let prefix = steps[..p0].iter().map(|step| {
        spot = spot.mul_scalar(step.mu.exp());
        x_j = x_j + Jet2::constant(step.mu);
        (spot, step.df, step.t_m)
    });
    let (mut out, acc_track_j, alive_j) = deterministic_tarf_prefix(spec, prefix, Some(mode));

    if alive_j.v.val() > 0.0 {
        let next_slice_0 = next_state.as_ref().map(|(xl, xg, g)| NextSlice {
            x_lo: *xl,
            xg,
            ug: ug_opt.as_ref(),
            nu,
            grids: g,
        });
        let next_pv_0 = next_state.as_ref().map(|(xl, xg, g)| NextPvSlice {
            x_lo: *xl,
            xg,
            ug: ug_opt.as_ref(),
            nu,
            pv: &g[0],
        });
        let (u0_t, k0_opt) = if p0 == 0 {
            (T::from_f64(u_nodes[0]), Some(0))
        } else if mode == AccrualMode::Active {
            ((acc_track_j.v * inv_cap).min_val(T::one()), None)
        } else {
            (T::from_f64(u_nodes[0]), Some(0))
        };
        let u0_j = if p0 == 0 {
            Jet2::constant(T::from_f64(u_nodes[0]))
        } else if mode == AccrualMode::Active {
            let ur = acc_track_j.mul_scalar(inv_cap);
            if ur.v.val() >= 1.0 { Jet2::one() } else { ur }
        } else {
            Jet2::constant(T::from_f64(u_nodes[0]))
        };
        let out_t = eval_dp_step_t(
            spec,
            &steps[p0],
            det_tail_0,
            mode,
            inv_cap,
            y_k,
            y_b,
            y_lo,
            next_slice_0.as_ref(),
            x_j.v,
            u0_t,
            k0_opt,
        );
        let cont_pv_j = eval_dp_step0_pv_jet2(
            spec,
            &steps[p0],
            det_tail_0,
            mode,
            inv_cap,
            y_k,
            y_b,
            y_lo,
            next_pv_0.as_ref(),
            x_j,
            u0_j,
            p0 == 0,
        );
        out.pv = out.pv + alive_j * cont_pv_j;
        out.acc += alive_j.v * out_t[1];
        out.reach += alive_j.v * out_t[2];
        out.ko += alive_j.v * out_t[3];
    }
    if scale != 1. {
        out.pv.d1 = out.pv.d1 / scale;
        out.pv.d2 = out.pv.d2 / scale / scale;
    }
    out
}

/// Price an exact-fixing FX TARF using the calibrated LSV surface (`density`,
/// `leverage`, `variance_grid`) for integrated local-stochastic variance at each
/// fixing date (falling back to `spec.volatility` only when all surface slices
/// have zero variance), evaluating truncated lognormal expectations for
/// single-fixing TARFs and 2D `(log-moneyness, accumulated-profit)` backward Markov
/// dynamic programming for multi-fixing TARFs. The spot derivatives follow
/// the same quadrature and interpolation as the price. Discontinuous
/// payments require a resolved grid near their cash thresholds.
pub fn try_price_fx_lsv_tarf_pde<T: Real>(
    surface: &CalibratedFxLsvSurface<T>,
    spec: &FxExactTarfScheduleSpec<T>,
) -> Result<FxExactTarfReport<T>, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
        let nx = surface.nx();
        let nv = surface.nv();
        let nt_slices = surface.times.len();
        let (cells, nodes) = grid_size::<T>(nx, nv, nt_slices)?;
        if surface.density.len() < nodes
            || surface.leverage.len() < nodes
            || !surface.params.maturity.all_lanes_finite()
            || surface.times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || surface.times.windows(2).any(|w| w[1] < w[0])
            || surface
                .variance_grid
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(FxLsvTarfError::InvalidInput("empty LSV surface"));
        }
        if spec.fixing_times.is_empty()
            || spec
                .fixing_times
                .iter()
                .any(|&tm| !tm.is_finite() || tm < 0.0)
            || spec.fixing_times.windows(2).any(|w| w[1] < w[0])
        {
            return Err(FxLsvTarfError::InvalidInput("fixing schedule"));
        }
        if spec.settlement_times.iter().any(|&ts| !ts.is_finite()) {
            return Err(FxLsvTarfError::InvalidInput("settlement schedule"));
        }
        let mut settlement_times = Vec::with_capacity(spec.fixing_times.len());
        for (m, &tm) in spec.fixing_times.iter().enumerate() {
            let tm_settle = spec.settlement_times.get(m).copied().unwrap_or(tm);
            if !tm_settle.is_finite() || tm_settle < tm {
                return Err(FxLsvTarfError::InvalidInput("settlement schedule"));
            }
            settlement_times.push(tm_settle);
        }
        if !spec.notional.all_lanes_finite()
            || !spec.spot.all_lanes_finite()
            || !spec.strike.all_lanes_finite()
            || !spec.target_cap.all_lanes_finite()
            || !spec.downside_leverage.all_lanes_finite()
            || !spec.domestic_rate.all_lanes_finite()
            || !spec.foreign_rate.all_lanes_finite()
            || !spec.volatility.all_lanes_finite()
            || spec
                .knockout_barrier
                .is_some_and(|b| !b.all_lanes_finite() || b.val() <= 0.0)
            || spec.notional.val() < 0.0
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.target_cap.val() < 0.0
            || spec.downside_leverage.val() < 0.0
            || spec.volatility.val() < 0.0
            || !spec.smoothing_eps.is_finite()
            || spec.smoothing_eps < 0.0
        {
            return Err(FxLsvTarfError::InvalidInput("TARF domain"));
        }

        // Compute density- and leverage-weighted instantaneous LSV variance at each slice.
        let mut slice_vars = Vec::with_capacity(nt_slices);
        let mut last_mass = T::zero();
        for k in 0..nt_slices {
            let base = k * cells;
            let mut mass_k = T::zero();
            let mut slv_var_num = T::zero();
            for i in 0..nx {
                let row = base + i * nv;
                for (j, &v_val) in surface.variance_grid.iter().enumerate() {
                    let p = surface.density[row + j];
                    let l = surface.leverage[row + j];
                    if !p.all_lanes_finite()
                        || !l.all_lanes_finite()
                        || p.val() < 0.0
                        || l.val() < 0.0
                    {
                        return Err(FxLsvTarfError::InvalidInput("invalid LSV surface"));
                    }
                    mass_k += p;
                    slv_var_num += p * l * l * T::from_f64(v_val);
                }
            }
            if !(mass_k.val() > 0.0 && mass_k.all_lanes_finite()) {
                return Err(FxLsvTarfError::InvalidInput("zero-mass LSV surface"));
            }
            let variance = slv_var_num / mass_k;
            if !variance.all_lanes_finite() {
                return Err(FxLsvTarfError::NonFiniteOutput);
            }
            slice_vars.push(variance.max_val(T::zero()));
            last_mass = mass_k;
        }

        // Reconstruct live <T: Real> slice times so maturity AD lanes flow into integrated variance.
        let t_end = *surface.times.last().unwrap();
        let mat_val = surface.params.maturity.val();
        let live_times: Vec<T> = if t_end > 0.0 && mat_val > 0.0 {
            let scale = if (t_end - mat_val).abs() <= 1e-12 * t_end.max(mat_val) {
                t_end
            } else {
                mat_val
            };
            surface
                .times
                .iter()
                .map(|&tk| surface.params.maturity * T::from_f64(tk / scale))
                .collect()
        } else {
            surface.times.iter().map(|&tk| T::from_f64(tk)).collect()
        };

        let use_spec_vol_fallback =
            slice_vars.iter().all(|v| v.val() <= 0.0) && spec.volatility.val() > 0.0;
        let mut steps = Vec::with_capacity(spec.fixing_times.len());
        let mut prev_w = T::zero();
        let mut prev_t = 0.;
        let positive_root = |v: T| if v.val() > 0. { v.sqrt() } else { T::zero() };
        for (&t_m, &ts) in spec.fixing_times.iter().zip(&settlement_times) {
            let dt = t_m - prev_t;
            let (dw, sig, total_sig) = if use_spec_vol_fallback {
                // A positive width can survive even if its square underflows.
                let sig = spec.volatility * dt.sqrt();
                (sig * sig, sig, spec.volatility * t_m.sqrt())
            } else {
                let w = integrated_lsv_variance(&live_times, &slice_vars, t_m);
                let dw = if w.val() > prev_w.val() {
                    let dw = w - prev_w;
                    prev_w = w;
                    dw
                } else {
                    T::zero()
                };
                (dw, positive_root(dw), positive_root(w))
            };
            let mu = (spec.domestic_rate - spec.foreign_rate) * dt - dw * 0.5;
            let df = (-spec.domestic_rate * ts).exp();
            if !sig.all_lanes_finite()
                || !total_sig.all_lanes_finite()
                || !df.all_lanes_finite()
                || (!mu.all_lanes_finite() && spec.fixing_times.len() > 1)
            {
                return Err(FxLsvTarfError::NonFiniteOutput);
            }
            steps.push(TarfStep {
                t_m,
                mu,
                sig,
                total_sig,
                df,
            });
            prev_t = t_m;
        }

        // A power-of-two unit preserves cash ties while keeping the
        // intermediate probability derivatives and spot gamma in range.
        let unit = ql_ad::scalbn_bits(1., ql_ad::frexp_bits(spec.spot.val()).1 - 1);
        let raw = if !(1e-40..=1e40).contains(&spec.spot.val())
            && (spec.strike.val() / unit).is_normal()
            && (spec.target_cap.val() == 0. || (spec.target_cap.val() / unit).is_normal())
            && (spec.smoothing_eps / unit).is_finite()
            && spec
                .knockout_barrier
                .is_none_or(|b| (b.val() / unit).is_normal())
        {
            let scaled = FxExactTarfScheduleSpec {
                spot: spec.spot / unit,
                strike: spec.strike / unit,
                target_cap: spec.target_cap / unit,
                knockout_barrier: spec.knockout_barrier.map(|b| b / unit),
                smoothing_eps: spec.smoothing_eps / unit,
                ..spec.clone()
            };
            let mut out = price_tarf_schedule(&scaled, &steps);
            out.pv.v = out.pv.v * unit;
            out.pv.d2 = out.pv.d2 / unit;
            out.acc = out.acc * unit;
            out
        } else {
            price_tarf_schedule(spec, &steps)
        };

        let mass_error = last_mass - T::one();
        let npv = spec.notional * raw.pv.v;
        let delta = spec.notional * raw.pv.d1;
        let gamma = spec.notional * raw.pv.d2;
        let expected_knockout_time = raw.ko;
        let expected_accumulated_profit = raw.acc;
        let target_reached_probability = raw.reach;
        if ![
            npv,
            expected_knockout_time,
            expected_accumulated_profit,
            delta,
            gamma,
            target_reached_probability,
            mass_error,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(FxLsvTarfError::NonFiniteOutput);
        }
        Ok(FxExactTarfReport {
            npv,
            expected_knockout_time,
            expected_accumulated_profit,
            delta,
            gamma,
            target_reached_probability,
            mass_error,
        })
    })
}

pub fn price_fx_lsv_tarf_pde<T: Real>(
    surface: &CalibratedFxLsvSurface<T>,
    spec: &FxExactTarfScheduleSpec<T>,
) -> Result<FxExactTarfReport<T>, FxLsvTarfError> {
    try_price_fx_lsv_tarf_pde(surface, spec)
}

#[derive(Clone, Debug, PartialEq)]
pub struct FxTriangularSmileSpec<T: Real = f64> {
    pub spot_a_u: T,
    pub spot_b_u: T,
    pub volatility_a_u: T,
    pub volatility_b_u: T,
    pub correlation: T,
    pub maturity: T,
    pub discount_factor_u: T,
    pub strikes: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FxTriangularSmileReport<T: Real = f64> {
    pub forward_a_b: T,
    pub effective_volatility: T,
    pub call_prices: Vec<T>,
    pub implied_volatilities: Vec<T>,
    /// First-strike put-call residual, C + DF K − (P + DF F).
    pub parity_error: T,
}

pub fn try_synthesize_fx_triangular_cross_smile<T: Real>(
    spec: &FxTriangularSmileSpec<T>,
) -> Result<FxTriangularSmileReport<T>, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
        if !spec.spot_a_u.all_lanes_finite()
            || !spec.spot_b_u.all_lanes_finite()
            || !spec.volatility_a_u.all_lanes_finite()
            || !spec.volatility_b_u.all_lanes_finite()
            || !spec.correlation.all_lanes_finite()
            || !spec.maturity.all_lanes_finite()
            || !spec.discount_factor_u.all_lanes_finite()
            || spec.spot_a_u.val() <= 0.0
            || spec.spot_b_u.val() <= 0.0
            || spec.volatility_a_u.val() < 0.0
            || spec.volatility_b_u.val() < 0.0
            || spec.maturity.val() <= 0.0
            || spec.correlation.val().abs() >= 1.0
            || spec.discount_factor_u.val() <= 0.0
            || spec.strikes.is_empty()
            || spec
                .strikes
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
        {
            return Err(FxLsvTarfError::InvalidInput("triangular smile domain"));
        }
        let f = spec.spot_a_u / spec.spot_b_u;
        let vol = ql_math::correlated_difference_std_dev(
            spec.volatility_a_u,
            spec.volatility_b_u,
            spec.correlation,
        );
        let calls = spec
            .strikes
            .iter()
            .copied()
            .map(|k| black76_price(f, k, vol, spec.maturity, spec.discount_factor_u, true))
            .collect::<Vec<_>>();
        if vol.val() <= 0.0 && spec.strikes.iter().any(|k| k.val() != f.val()) {
            return Err(FxLsvTarfError::CalibrationFailed("implied volatility IFT"));
        }
        let iv = vec![vol; calls.len()];
        let k = spec.strikes[0];
        let df = spec.discount_factor_u;
        let put = black76_price(f, k, vol, spec.maturity, df, false);
        let parity = (calls[0] + df * k) - (put + df * f);
        if !f.all_lanes_finite()
            || !vol.all_lanes_finite()
            || !parity.all_lanes_finite()
            || calls.iter().any(|x| !x.all_lanes_finite())
            || iv.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(FxLsvTarfError::NonFiniteOutput);
        }
        Ok(FxTriangularSmileReport {
            forward_a_b: f,
            effective_volatility: vol,
            call_prices: calls,
            implied_volatilities: iv,
            parity_error: parity,
        })
    })
}
pub fn synthesize_fx_triangular_cross_smile<T: Real>(
    spec: &FxTriangularSmileSpec<T>,
) -> Result<FxTriangularSmileReport<T>, FxLsvTarfError> {
    try_synthesize_fx_triangular_cross_smile(spec)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NdfSettlementLagSpec<T: Real = f64> {
    pub delivery_forward: T,
    pub fixing_time: T,
    pub settlement_time: T,
    pub spot_volatility: T,
    pub domestic_volatility: T,
    pub foreign_volatility: T,
    pub domestic_mean_reversion: T,
    pub foreign_mean_reversion: T,
    pub correlation_spot_domestic: T,
    pub correlation_spot_foreign: T,
    pub correlation_domestic_foreign: T,
    pub inverse_usd_settlement: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NdfLagConvexityReport<T: Real = f64> {
    pub lag_forward: T,
    pub convexity_factor: T,
    pub smile_shift: T,
    pub settlement_lag: T,
}

pub fn try_ndf_lag_convexity_forward<T: Real>(
    s: &NdfSettlementLagSpec<T>,
) -> Result<NdfLagConvexityReport<T>, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
        let sd = s.correlation_spot_domestic.val();
        let sf = s.correlation_spot_foreign.val();
        let df = s.correlation_domestic_foreign.val();
        let determinant = (1.0 - sd * sd) * (1.0 - sf * sf) - (df - sd * sf).powi(2);
        if !s.delivery_forward.all_lanes_finite()
            || !s.fixing_time.all_lanes_finite()
            || !s.settlement_time.all_lanes_finite()
            || !s.spot_volatility.all_lanes_finite()
            || !s.domestic_volatility.all_lanes_finite()
            || !s.foreign_volatility.all_lanes_finite()
            || !s.domestic_mean_reversion.all_lanes_finite()
            || !s.foreign_mean_reversion.all_lanes_finite()
            || !s.correlation_spot_domestic.all_lanes_finite()
            || !s.correlation_spot_foreign.all_lanes_finite()
            || !s.correlation_domestic_foreign.all_lanes_finite()
            || s.delivery_forward.val() <= 0.0
            || s.fixing_time.val() < 0.0
            || s.settlement_time.val() < s.fixing_time.val()
            || s.spot_volatility.val() < 0.0
            || s.domestic_volatility.val() < 0.0
            || s.foreign_volatility.val() < 0.0
            || s.domestic_mean_reversion.val() < 0.0
            || s.foreign_mean_reversion.val() < 0.0
            || sd.abs() > 1.0
            || sf.abs() > 1.0
            || df.abs() > 1.0
            || determinant < -16.0 * f64::EPSILON
        {
            return Err(FxLsvTarfError::InvalidInput("NDF lag domain"));
        }
        let lag = s.settlement_time - s.fixing_time;
        let t = s.fixing_time;
        let log_factor = if s.inverse_usd_settlement {
            // Foreign (USD) T_s-forward measure adjustment for inverse-settled NDF:
            // K_inv = 1 / E^{Q_f^{T_s}}[1 / S(T_f)].
            let bf = lag * decay_ratio(s.foreign_mean_reversion * lag);
            let xf = s.foreign_mean_reversion * t;
            let bf01 = t * decay_ratio(xf);
            // Scale the OU integral to [0, 1] so fixing-time derivatives remain active.
            let fd_int = exponential_b(xf, s.domestic_mean_reversion * t, 1.0) * t * t;
            let bracket = -s.correlation_spot_foreign * s.spot_volatility * bf01
                + T::from_f64(0.5) * s.foreign_volatility * bf01 * bf01
                - s.correlation_domestic_foreign * s.domestic_volatility * fd_int;
            s.foreign_volatility * bf * bracket
        } else {
            let bd = lag * decay_ratio(s.domestic_mean_reversion * lag);
            let xd = s.domestic_mean_reversion * t;
            let bd01 = t * decay_ratio(xd);
            // Scale the OU integral to [0, 1] so the fixing-time derivatives remain active.
            let df_int = exponential_b(xd, s.foreign_mean_reversion * t, 1.0) * t * t;
            let bracket = s.correlation_spot_domestic * s.spot_volatility * bd01
                + T::from_f64(0.5) * s.domestic_volatility * bd01 * bd01
                - s.correlation_domestic_foreign * s.foreign_volatility * df_int;
            -s.domestic_volatility * bd * bracket
        };
        let factor = log_factor.exp();
        let lag_forward = s.delivery_forward * factor;
        let smile_shift = log_factor.exp_m1();
        if ![lag_forward, factor, smile_shift, lag]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(FxLsvTarfError::NonFiniteOutput);
        }
        Ok(NdfLagConvexityReport {
            lag_forward,
            convexity_factor: factor,
            smile_shift,
            settlement_lag: lag,
        })
    })
}
pub fn ndf_lag_convexity_forward<T: Real>(
    s: &NdfSettlementLagSpec<T>,
) -> Result<NdfLagConvexityReport<T>, FxLsvTarfError> {
    try_ndf_lag_convexity_forward(s)
}

/// Differentiable Black-76 implied volatility lift at a converged scalar root `x_star`.
pub fn lift_black_vol<T: Real>(x_star: f64, residual: T, slope: T) -> Result<T, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
        if !x_star.is_finite() || !residual.all_lanes_finite() || !slope.all_lanes_finite() {
            return Err(FxLsvTarfError::InvalidInput("non-finite Black vol lift"));
        }
        try_ift_lift_1d(x_star, |_| residual, slope, 0.0)
            .map_err(|_| FxLsvTarfError::CalibrationFailed("implied volatility IFT"))
    })
}
