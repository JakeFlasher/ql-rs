//! FX local-stochastic-volatility, exact-fixing TARF and cross-smile tools.
//!
//! Each time slice holds normalized, moment-matched cell masses. TARF pricing
//! integrates the leverage-weighted variance of these slices.

use ql_ad::{Jet2Term, Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d};
use ql_math::ou_moments::{decay_ratio, exponential_b};
use ql_math::quadrature::gauss_legendre;
use ql_math::{
    GaussianQuadratureRule, erf, norm_cdf, norm_pdf, normal_mills_ratio, probabilist_gauss_hermite,
    scaled_normal_mills_drop,
};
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
/// Gaussian/CIR moment-matched approximation; the conservative normalization
/// and leverage ratio are exact for the discrete grid.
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
            let dr = decay_ratio(kt);
            let mean_v = theta + (v0 - theta) * exp_kt;
            let int_var_heston = theta * t + (v0 - theta) * t * dr;
            let int_var_x = lev_sq * int_var_heston;
            let mean_x = -T::from_f64(0.5) * int_var_x;
            // Include one cell's variance floor so the t=0 Dirac mass and narrow
            // slices stay smoothly normalized in <T: Real> without underflow.
            let var_x = int_var_x + x_floor;
            let cir_var_v =
                xi2 * t * dr * (v0 * exp_kt + theta * (T::one() - exp_kt) * T::from_f64(0.5));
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
            // Gyongy leverage calibrated from the discrete conditional variance at each x-node.
            for i in 0..nx {
                let row_base = k * cells + i * nv;
                let mut p_x = T::zero();
                let mut pv_x = T::zero();
                for (j, &v_val) in v_grid.iter().enumerate() {
                    let p = density[row_base + j];
                    p_x += p;
                    pv_x += p * T::from_f64(v_val);
                }
                let cond_v = (pv_x + reg * mean_v) / (p_x + reg);
                let lev_i = params.leverage * ((mean_v + reg) / (cond_v + reg)).sqrt();
                for j in 0..nv {
                    leverage[row_base + j] = lev_i;
                }
            }
            forward[k] = params.spot * ((params.domestic_rate - params.foreign_rate) * t).exp();
        }
        if density.iter().any(|x| !x.all_lanes_finite())
            || leverage.iter().any(|x| !x.all_lanes_finite())
            || forward.iter().any(|x| !x.all_lanes_finite())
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
        let p = norm_pdf(self.v);
        Self {
            v: norm_cdf(self.v),
            d1: p * self.d1,
            d2: p * (self.d2 - self.v * self.d1 * self.d1),
        }
    }

    #[inline]
    fn norm_pdf(self) -> Self {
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
        let inv = T::one() / rhs.v;
        let q = self.v * inv;
        let q1 = (self.d1 - q * rhs.d1) * inv;
        let q2 = (self.d2 - q1 * rhs.d1 * T::from_f64(2.0) - q * rhs.d2) * inv;
        Self {
            v: q,
            d1: q1,
            d2: q2,
        }
    }
}

const TARF_VAR_ZERO_TOL: f64 = 1e-24;
const TARF_SIG_ZERO_TOL: f64 = 1e-12;
const SMOOTH_EPS_EXACT_MIN: f64 = 1e-50;
const TARF_Z_CUTOFF: f64 = 8.0;
const TARF_MAX_GL_PANEL: f64 = 4.0;
const TARF_DP_NX_MIN: usize = 65;
const TARF_DP_NU: usize = 33;

static GH16: LazyLock<GaussianQuadratureRule> = LazyLock::new(|| {
    probabilist_gauss_hermite(16).expect("fixed 16-point probabilist Gauss-Hermite rule")
});

#[inline]
fn smooth_pos_t<T: Real>(x: T, eps: f64) -> T {
    let xv = x.val();
    let scale = xv.abs().max(1.0);
    if eps <= 0.0 || eps < SMOOTH_EPS_EXACT_MIN * scale {
        return if xv > 0.0 {
            x
        } else if xv < 0.0 {
            T::zero()
        } else {
            x * T::from_f64(0.5)
        };
    }
    let c = xv.abs().max(eps);
    let inv_c = 1.0 / c;
    let xs = x * T::from_f64(inv_c);
    let es = eps * inv_c;
    let es2 = T::from_f64(es * es);
    let rs = (xs * xs + es2).sqrt();
    if xv >= 0.0 {
        (xs + rs) * T::from_f64(0.5 * c)
    } else {
        (es2 / ((rs - xs) * T::from_f64(2.0))) * T::from_f64(c)
    }
}

#[inline]
fn smooth_heaviside_left_c2_t<T: Real>(x: T, threshold: T, half_width: f64) -> T {
    let diff = x - threshold;
    let dv = diff.val();
    if dv >= 0.0 {
        return T::one();
    }
    let scale = x.val().abs().max(threshold.val().abs()).max(1.0);
    if half_width <= 0.0 || half_width < SMOOTH_EPS_EXACT_MIN * scale || dv * 0.5 <= -half_width {
        return T::zero();
    }
    let u = diff * T::from_f64(1.0 / half_width) + T::one();
    if u.val() <= -1.0 {
        T::zero()
    } else if u.val() >= 1.0 {
        T::one()
    } else {
        let u2 = u * u;
        let u3 = u2 * u;
        let u5 = u3 * u2;
        T::from_f64(0.5) + u * T::from_f64(15.0 / 16.0) - u3 * T::from_f64(5.0 / 8.0)
            + u5 * T::from_f64(3.0 / 16.0)
    }
}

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

#[inline]
fn lognormal_moments_t<T: Real>(mean: T, sig: T, lo: Option<T>, hi: Option<T>) -> (T, T) {
    if lo.zip(hi).is_some_and(|(a, b)| b.val() <= a.val()) {
        return (T::zero(), T::zero());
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
    (prob, exp_s)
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
    (prob, exp_s)
}

#[inline]
fn jet_call_prob<T: Real>(
    fwd: Jet2<T>,
    level: Jet2<T>,
    sigma_t: Jet2<T>,
    half_w: Jet2<T>,
) -> (Jet2<T>, Jet2<T>) {
    let d1_val = ((fwd.v.val() / level.v.val()).ln() + half_w.v.val()) / sigma_t.v.val();
    let d2_val = d1_val - sigma_t.v.val();
    if d1_val > 40.0 && d2_val > 40.0 {
        return (fwd - level, Jet2::one());
    }
    if d1_val < -40.0 && d2_val < -40.0 {
        return (Jet2::zero(), Jet2::zero());
    }
    let d1 = ((fwd / level).ln() + half_w) / sigma_t;
    let d2 = d1 - sigma_t;
    let n2 = d2.norm_cdf();
    (fwd * d1.norm_cdf() - level * n2, n2)
}

#[inline]
fn jet_put_prob<T: Real>(
    fwd: Jet2<T>,
    level: Jet2<T>,
    sigma_t: Jet2<T>,
    half_w: Jet2<T>,
) -> (Jet2<T>, Jet2<T>) {
    let d1_val = ((fwd.v.val() / level.v.val()).ln() + half_w.v.val()) / sigma_t.v.val();
    let d2_val = d1_val - sigma_t.v.val();
    if d1_val > 40.0 && d2_val > 40.0 {
        return (Jet2::zero(), Jet2::zero());
    }
    if d1_val < -40.0 && d2_val < -40.0 {
        return (level - fwd, Jet2::one());
    }
    let d1 = ((fwd / level).ln() + half_w) / sigma_t;
    let d2 = d1 - sigma_t;
    let n_m2 = (-d2).norm_cdf();
    (level * n_m2 - fwd * (-d1).norm_cdf(), n_m2)
}

#[inline]
fn jet_prob_between<T: Real>(
    fwd: Jet2<T>,
    lower: Jet2<T>,
    upper: Jet2<T>,
    sigma_t: Jet2<T>,
    half_w: Jet2<T>,
) -> Jet2<T> {
    if upper.v.val() <= lower.v.val() {
        return Jet2::zero();
    }
    let z_lo = ((lower / fwd).ln() + half_w) / sigma_t;
    let z_hi = ((upper / fwd).ln() + half_w) / sigma_t;
    cdf_diff_jet2(Some(z_lo), Some(z_hi))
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
    offs: Vec<f64>,
    h: Vec<f64>,
    cp: Vec<f64>,
    id: Vec<f64>,
}

enum XLoc<T: Real> {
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

enum XLocJet2<T: Real> {
    Left {
        dy: Jet2<T>,
    },
    Right {
        dy: Jet2<T>,
    },
    Interior {
        i: usize,
        w_sp: [Jet2<T>; 4],
        w_hm: [Jet2<T>; 4],
    },
}

#[inline]
fn pchip_slope_t<T: Real>(fm: T, f0: T, fp: T, hl: f64, hr: f64) -> T {
    let sl = (f0 - fm) * T::from_f64(1.0 / hl);
    let sr = (fp - f0) * T::from_f64(1.0 / hr);
    if sl.val() * sr.val() <= 0.0 {
        return T::zero();
    }
    let w1 = T::from_f64(2.0 * hr + hl);
    let w2 = T::from_f64(hr + 2.0 * hl);
    let den = w1 * sr + w2 * sl;
    if den.val().abs() <= 1e-140 {
        T::zero()
    } else {
        (T::from_f64(3.0 * (hl + hr)) * sl * sr) / den
    }
}

#[inline]
fn pchip_slope_jet2<T: Real>(fm: Jet2<T>, f0: Jet2<T>, fp: Jet2<T>, hl: f64, hr: f64) -> Jet2<T> {
    let sl = (f0 - fm).scale(1.0 / hl);
    let sr = (fp - f0).scale(1.0 / hr);
    if sl.v.val() * sr.v.val() <= 0.0 {
        return Jet2::zero();
    }
    let den = sr.scale(2.0 * hr + hl) + sl.scale(hr + 2.0 * hl);
    if den.v.val().abs() <= 1e-140 {
        Jet2::zero()
    } else {
        (sl * sr).scale(3.0 * (hl + hr)) / den
    }
}

#[inline]
fn hyman_slope_t<T: Real>(vm2: T, vm1: T, v0: T, vp1: T, vp2: T, h: f64) -> T {
    let inv_h = T::from_f64(1.0 / h);
    let sl = (v0 - vm1) * inv_h;
    let sr = (vp1 - v0) * inv_h;
    if sl.val() * sr.val() <= 0.0 {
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
    if sl.v.val() * sr.v.val() <= 0.0 {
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
    fn new(offs: Vec<f64>) -> Self {
        let h: Vec<f64> = offs.windows(2).map(|w| w[1] - w[0]).collect();
        let m = offs.len().saturating_sub(2);
        let mut cp = vec![0.0; m];
        let mut id = vec![0.0; m];
        for k in 0..m {
            let b = 2.0 * (h[k] + h[k + 1]);
            id[k] = 1.0 / if k == 0 { b } else { b - h[k] * cp[k - 1] };
            if k + 1 < m {
                cp[k] = h[k + 1] * id[k];
            }
        }
        Self { offs, h, cp, id }
    }

    fn solve_m<T: Real>(&self, v: &[T], out: &mut [T]) {
        let n = self.offs.len();
        out[0] = T::zero();
        out[n - 1] = T::zero();
        let m = n.saturating_sub(2);
        for k in 0..m {
            let i = k + 1;
            let rhs = ((v[i + 1] - v[i]) * T::from_f64(1.0 / self.h[i])
                - (v[i] - v[i - 1]) * T::from_f64(1.0 / self.h[i - 1]))
                * T::from_f64(6.0);
            let num = if k == 0 {
                rhs
            } else {
                rhs - out[i - 1] * T::from_f64(self.h[i - 1])
            };
            out[i] = num * T::from_f64(self.id[k]);
        }
        for k in (0..m.saturating_sub(1)).rev() {
            let delta = out[k + 2] * T::from_f64(self.cp[k]);
            out[k + 1] -= delta;
        }
    }

    fn compute_pchip_slopes<T: Real>(&self, v: &[T], out: &mut [T]) {
        compute_uniform_monotone_slopes(self.h[0], v, out);
    }

    #[inline]
    fn locate<T: Real>(&self, org: f64, y: T) -> XLoc<T> {
        let s = y - T::from_f64(org);
        let last = self.offs.len() - 1;
        let sv = s.val();
        if sv <= self.offs[0] {
            XLoc::Left {
                dy: s - T::from_f64(self.offs[0]),
            }
        } else if sv >= self.offs[last] {
            XLoc::Right {
                dy: s - T::from_f64(self.offs[last]),
            }
        } else {
            let i = self
                .offs
                .partition_point(|&o| o <= sv)
                .saturating_sub(1)
                .min(last - 1);
            let hi = self.h[i];
            let b = (s - T::from_f64(self.offs[i])) * T::from_f64(1.0 / hi);
            let a = T::one() - b;
            let b2 = b * b;
            let b3 = b2 * b;
            let c = T::from_f64(hi * hi / 6.0);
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
        let last = self.offs.len() - 1;
        let sv = s.v.val();
        if sv <= self.offs[0] {
            XLocJet2::Left {
                dy: s - Jet2::constant(T::from_f64(self.offs[0])),
            }
        } else if sv >= self.offs[last] {
            XLocJet2::Right {
                dy: s - Jet2::constant(T::from_f64(self.offs[last])),
            }
        } else {
            let i = self
                .offs
                .partition_point(|&o| o <= sv)
                .saturating_sub(1)
                .min(last - 1);
            let hi = self.h[i];
            let b = (s - Jet2::constant(T::from_f64(self.offs[i]))).scale(1.0 / hi);
            let a = Jet2::one() - b;
            let b2 = b * b;
            let b3 = b2 * b;
            let c = hi * hi / 6.0;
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
        let nx = xg.offs.len();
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
                    let h0 = xg.h[0];
                    (self.vals[nu + k] - vb) * T::from_f64(1.0 / h0)
                        - self.mx[nu + k] * T::from_f64(h0 / 6.0)
                };
                vb + sl * (dy.exp() - T::one())
            }
            XLoc::Right { dy } => {
                let l = xg.offs.len() - 1;
                let vb = self.vals[l * nu + k];
                if !self.exp_right {
                    return vb;
                }
                let sl = if self.monotone_x {
                    self.mx[l * nu + k]
                } else {
                    let hl = xg.h[l - 1];
                    (vb - self.vals[(l - 1) * nu + k]) * T::from_f64(1.0 / hl)
                        + self.mx[(l - 1) * nu + k] * T::from_f64(hl / 6.0)
                };
                vb + sl * (dy.exp() - T::one())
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
            let nx = xg.offs.len();
            return match *loc {
                XLoc::Interior { i, w_hm, .. } => {
                    let h = xg.h[0];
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
                    let sl = (v1 - vb) * T::from_f64(1.0 / xg.h[0]);
                    vb + sl * (dy.exp() - T::one())
                }
                XLoc::Right { dy } => {
                    let l = nx - 1;
                    let vb = self.val_u(l, ku, wu, nu);
                    if !self.exp_right {
                        return vb;
                    }
                    let vp = self.val_u(l - 1, ku, wu, nu);
                    let sl = (vb - vp) * T::from_f64(1.0 / xg.h[l - 1]);
                    vb + sl * (dy.exp() - T::one())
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
                let h0 = xg.h[0];
                let sl = (v1 - vb) * T::from_f64(1.0 / h0) - m1 * T::from_f64(h0 / 6.0);
                vb + sl * (dy.exp() - T::one())
            }
            XLoc::Right { dy } => {
                let l = xg.offs.len() - 1;
                let (vb, _) = self.row_u(l, ku, wu, nu);
                if !self.exp_right {
                    return vb;
                }
                let (vp, mp) = self.row_u(l - 1, ku, wu, nu);
                let hl = xg.h[l - 1];
                let sl = (vb - vp) * T::from_f64(1.0 / hl) + mp * T::from_f64(hl / 6.0);
                vb + sl * (dy.exp() - T::one())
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
                    let h0 = xg.h[0];
                    (self.vals[nu + k] - self.vals[k]) * T::from_f64(1.0 / h0)
                        - self.mx[nu + k] * T::from_f64(h0 / 6.0)
                };
                vb + (dy.exp() - Jet2::one()).mul_scalar(sl)
            }
            XLocJet2::Right { dy } => {
                let l = xg.offs.len() - 1;
                let vb = Jet2::constant(self.vals[l * nu + k]);
                if !self.exp_right {
                    return vb;
                }
                let sl = if self.monotone_x {
                    self.mx[l * nu + k]
                } else {
                    let hl = xg.h[l - 1];
                    (self.vals[l * nu + k] - self.vals[(l - 1) * nu + k]) * T::from_f64(1.0 / hl)
                        + self.mx[(l - 1) * nu + k] * T::from_f64(hl / 6.0)
                };
                vb + (dy.exp() - Jet2::one()).mul_scalar(sl)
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
            let nx = xg.offs.len();
            return match *loc {
                XLocJet2::Interior { i, w_hm, .. } => {
                    let h = xg.h[0];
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
                    let sl = (v1 - vb).scale(1.0 / xg.h[0]);
                    vb + sl * (dy.exp() - Jet2::one())
                }
                XLocJet2::Right { dy } => {
                    let l = nx - 1;
                    let vb = self.val_u_jet2(l, ku, wu, nu);
                    if !self.exp_right {
                        return vb;
                    }
                    let vp = self.val_u_jet2(l - 1, ku, wu, nu);
                    let sl = (vb - vp).scale(1.0 / xg.h[l - 1]);
                    vb + sl * (dy.exp() - Jet2::one())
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
                let h0 = xg.h[0];
                let sl = (v1 - vb).scale(1.0 / h0) - m1.scale(h0 / 6.0);
                vb + sl * (dy.exp() - Jet2::one())
            }
            XLocJet2::Right { dy } => {
                let l = xg.offs.len() - 1;
                let (vb, _) = self.row_u_jet2(l, ku, wu, nu);
                if !self.exp_right {
                    return vb;
                }
                let (vp, mp) = self.row_u_jet2(l - 1, ku, wu, nu);
                let hl = xg.h[l - 1];
                let sl = (vb - vp).scale(1.0 / hl) + mp.scale(hl / 6.0);
                vb + sl * (dy.exp() - Jet2::one())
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
    tm: f64,
    tm_settle: f64,
    w1: T,
) -> TarfRawOut<T> {
    let spot_j = Jet2::variable(spec.spot);
    let strike_j = Jet2::constant(spec.strike);
    let cap_j = Jet2::constant(spec.target_cap);
    let downside_j = Jet2::constant(spec.downside_leverage);
    let barrier_j = spec.knockout_barrier.map(Jet2::constant);
    let carry = ((spec.domestic_rate - spec.foreign_rate) * T::from_f64(tm)).exp();
    let df = (-spec.domestic_rate * T::from_f64(tm_settle)).exp();
    let fwd = spot_j.mul_scalar(carry);
    let cap_level = strike_j + cap_j;

    let (gain, loss, p_ko_bar, p_ko_cap) = if w1.val() <= TARF_VAR_ZERO_TOL {
        let eps = spec.smoothing_eps;
        let p_bar = barrier_j
            .map(|b| fwd.smooth_heaviside_left_c2(b, eps))
            .unwrap_or_else(Jet2::zero);
        let surv_bar = Jet2::one() - p_bar;
        let raw_gain = (fwd - strike_j).smooth_pos(eps);
        let raw_loss = (strike_j - fwd).smooth_pos(eps) * downside_j;
        let h_cap = fwd.smooth_heaviside_left_c2(cap_level, eps);
        let gain = match spec.redemption_style {
            TargetRedemptionStyle::FullCoupon => raw_gain * surv_bar,
            TargetRedemptionStyle::ExactCap => {
                if cap_j.v.val() <= 0.0 {
                    h_cap * cap_j * surv_bar
                } else {
                    ((Jet2::one() - h_cap) * raw_gain + h_cap * cap_j) * surv_bar
                }
            }
            TargetRedemptionStyle::ZeroKnockout => raw_gain * (Jet2::one() - h_cap) * surv_bar,
        };
        let loss = raw_loss * surv_bar;
        let p_cap = h_cap * surv_bar;
        (gain, loss, p_bar, p_cap)
    } else {
        let sigma_t = Jet2::constant(w1.sqrt());
        let half_w = Jet2::constant(w1 * T::from_f64(0.5));
        match barrier_j {
            None => {
                let (call_k, _) = jet_call_prob(fwd, strike_j, sigma_t, half_w);
                let (put_k, _) = jet_put_prob(fwd, strike_j, sigma_t, half_w);
                let (call_cap, p_cap) = jet_call_prob(fwd, cap_level, sigma_t, half_w);
                let gain = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => call_k,
                    TargetRedemptionStyle::ExactCap => call_k - call_cap,
                    TargetRedemptionStyle::ZeroKnockout => call_k - call_cap - cap_j * p_cap,
                };
                (gain, put_k * downside_j, Jet2::zero(), p_cap)
            }
            Some(b) if b.v.val() <= strike_j.v.val() => {
                let (put_b, p_lt_b) = jet_put_prob(fwd, b, sigma_t, half_w);
                let (_, p_ge_b) = jet_call_prob(fwd, b, sigma_t, half_w);
                let loss = (put_b + (strike_j - b) * p_lt_b) * downside_j;
                (Jet2::zero(), loss, p_ge_b, Jet2::zero())
            }
            Some(b) => {
                let (call_k, _) = jet_call_prob(fwd, strike_j, sigma_t, half_w);
                let (put_k, _) = jet_put_prob(fwd, strike_j, sigma_t, half_w);
                let (call_b, p_ge_b) = jet_call_prob(fwd, b, sigma_t, half_w);
                let loss = put_k * downside_j;
                if b.v.val() <= cap_level.v.val() {
                    let gain = call_k - call_b - (b - strike_j) * p_ge_b;
                    (gain, loss, p_ge_b, Jet2::zero())
                } else {
                    let (call_u, p_ge_u) = jet_call_prob(fwd, cap_level, sigma_t, half_w);
                    let gain = match spec.redemption_style {
                        TargetRedemptionStyle::FullCoupon => {
                            call_k - call_b - (b - strike_j) * p_ge_b
                        }
                        TargetRedemptionStyle::ExactCap => call_k - call_u - cap_j * p_ge_b,
                        TargetRedemptionStyle::ZeroKnockout => call_k - call_u - cap_j * p_ge_u,
                    };
                    let p_ko_cap = jet_prob_between(fwd, cap_level, b, sigma_t, half_w);
                    (gain, loss, p_ge_b, p_ko_cap)
                }
            }
        }
    };

    TarfRawOut {
        pv: (gain - loss).mul_scalar(df),
        acc: gain.v,
        reach: p_ko_cap.v,
        ko: (p_ko_bar.v + p_ko_cap.v) * T::from_f64(tm),
    }
}

fn price_deterministic_tarf<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    settlement_times: &[f64],
) -> TarfRawOut<T> {
    let spot_j = Jet2::variable(spec.spot);
    let strike_j = Jet2::constant(spec.strike);
    let target_cap_j = Jet2::constant(spec.target_cap);
    let downside_j = Jet2::constant(spec.downside_leverage);
    let barrier_j = spec.knockout_barrier.map(Jet2::constant);
    let eps = spec.smoothing_eps;

    let mut pv = Jet2::zero();
    let mut acc_out = Jet2::zero();
    let mut acc_track = Jet2::zero();
    let mut reach = Jet2::zero();
    let mut ko = Jet2::zero();
    let mut alive = Jet2::one();

    for (&tm, &ts) in spec.fixing_times.iter().zip(settlement_times.iter()) {
        let carry = ((spec.domestic_rate - spec.foreign_rate) * T::from_f64(tm)).exp();
        let df = (-spec.domestic_rate * T::from_f64(ts)).exp();
        let fwd = spot_j.mul_scalar(carry);
        let rem_raw = target_cap_j - acc_track;
        let room = if rem_raw.v.val() <= 0.0 {
            Jet2::zero()
        } else {
            rem_raw
        };
        let cap_level = strike_j + room;
        let p_bar = barrier_j
            .map(|b| fwd.smooth_heaviside_left_c2(b, eps))
            .unwrap_or_else(Jet2::zero);
        let surv_bar = Jet2::one() - p_bar;
        let h_cap = fwd.smooth_heaviside_left_c2(cap_level, eps);
        let p_cap = h_cap * surv_bar;
        let raw_gain = (fwd - strike_j).smooth_pos(eps);
        let gain_cap = if rem_raw.v.val() <= 0.0 {
            Jet2::zero()
        } else {
            ((Jet2::one() - h_cap) * raw_gain + h_cap * room) * surv_bar
        };
        let coupon = match spec.redemption_style {
            TargetRedemptionStyle::FullCoupon => raw_gain * surv_bar,
            TargetRedemptionStyle::ExactCap => gain_cap,
            TargetRedemptionStyle::ZeroKnockout => raw_gain * (Jet2::one() - h_cap) * surv_bar,
        };
        let loss = (strike_j - fwd).smooth_pos(eps) * downside_j * surv_bar;
        pv = pv + (alive * (coupon - loss)).mul_scalar(df);
        acc_out = acc_out + alive * coupon;
        acc_track = acc_track + raw_gain;
        reach = reach + alive * p_cap;
        ko = ko + (alive * (p_bar + p_cap)).scale(tm);
        alive = alive * surv_bar * (Jet2::one() - h_cap);
    }

    TarfRawOut {
        pv,
        acc: acc_out.v,
        reach: reach.v,
        ko: ko.v,
    }
}

fn price_uncapped_strip_tarf<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    settlement_times: &[f64],
    cum_vars: &[T],
) -> TarfRawOut<T> {
    let spot_j = Jet2::variable(spec.spot);
    let strike_j = Jet2::constant(spec.strike);
    let downside_j = Jet2::constant(spec.downside_leverage);
    let eps = spec.smoothing_eps;
    let mut pv = Jet2::zero();
    let mut acc = T::zero();
    for ((&tm, &ts), &wm) in spec
        .fixing_times
        .iter()
        .zip(settlement_times.iter())
        .zip(cum_vars.iter())
    {
        let carry = ((spec.domestic_rate - spec.foreign_rate) * T::from_f64(tm)).exp();
        let df = (-spec.domestic_rate * T::from_f64(ts)).exp();
        let fwd = spot_j.mul_scalar(carry);
        let (call_k, put_k) = if wm.val() <= TARF_VAR_ZERO_TOL {
            (
                (fwd - strike_j).smooth_pos(eps),
                (strike_j - fwd).smooth_pos(eps),
            )
        } else {
            let sigma_t = Jet2::constant(wm.sqrt());
            let half_w = Jet2::constant(wm * T::from_f64(0.5));
            (
                jet_call_prob(fwd, strike_j, sigma_t, half_w).0,
                jet_put_prob(fwd, strike_j, sigma_t, half_w).0,
            )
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
    let mut y_alive_max = hi;
    let mut pts = Vec::new();
    let mut cum_mu = T::zero();
    let mut cs = Vec::with_capacity(det_steps.len() + 1);
    if include_self_gain {
        cs.push(T::one());
    }
    for step in det_steps {
        cum_mu += step.mu;
        cs.push(cum_mu.exp());
        if let Some(yb) = y_b {
            let y_b_j = yb - cum_mu;
            if lo.is_some_and(|l| y_b_j.val() <= l.val()) {
                break;
            }
            if y_alive_max.is_none_or(|h| y_b_j.val() < h.val()) {
                pts.push(y_b_j);
                y_alive_max = Some(y_b_j);
            }
        }
        let y_k_j = y_k - cum_mu;
        if lo.is_none_or(|l| y_k_j.val() > l.val())
            && y_alive_max.is_none_or(|h| y_k_j.val() < h.val())
        {
            pts.push(y_k_j);
        }
        match eff_mode {
            AccrualMode::Unreachable => {}
            AccrualMode::ZeroCap => {
                if lo.is_some_and(|l| y_k_j.val() <= l.val()) {
                    break;
                }
                if y_alive_max.is_none_or(|h| y_k_j.val() < h.val()) {
                    y_alive_max = Some(y_k_j);
                }
            }
            AccrualMode::Active => {
                let mut sorted_c = cs.clone();
                sorted_c.sort_by(|a, b| b.val().total_cmp(&a.val()));
                let mut sum_c = T::zero();
                let mut y_cap_j = T::zero();
                for r in 0..sorted_c.len() {
                    sum_c += sorted_c[r];
                    let count = T::from_f64((r + 1) as f64);
                    let s_star = (rem_base + count * spec.strike) / sum_c;
                    let fits = r + 1 == sorted_c.len()
                        || s_star.val() <= spec.strike.val() / sorted_c[r + 1].val();
                    if fits {
                        y_cap_j = s_star.ln();
                        break;
                    }
                }
                if lo.is_some_and(|l| y_cap_j.val() <= l.val()) {
                    break;
                }
                if y_alive_max.is_none_or(|h| y_cap_j.val() < h.val()) {
                    pts.push(y_cap_j);
                    y_alive_max = Some(y_cap_j);
                }
            }
        }
    }
    pts.sort_by(|a, b| a.val().total_cmp(&b.val()));
    let mut dedup = Vec::with_capacity(pts.len());
    for p in pts {
        let pv = p.val();
        if lo.is_some_and(|l| pv <= l.val() + 1e-13) || hi.is_some_and(|h| pv >= h.val() - 1e-13) {
            continue;
        }
        if dedup
            .last()
            .is_some_and(|prev: &T| (pv - prev.val()).abs() <= 1e-13)
        {
            continue;
        }
        dedup.push(p);
    }
    dedup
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
        cs.push(T::one());
    }
    for step in det_steps {
        cum_mu += step.mu;
        cs.push(cum_mu.exp());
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
                    let s_star =
                        (rem_base + strike_j.scale((r + 1) as f64)).mul_scalar(T::one() / sum_c);
                    let fits = r + 1 == sorted_c.len()
                        || s_star.v.val() <= spec.strike.val() / sorted_c[r + 1].val();
                    if fits {
                        y_cap_j = s_star.ln();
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
        if lo.is_some_and(|l| pv <= l.v.val() + 1e-13)
            || hi.is_some_and(|h| pv >= h.v.val() - 1e-13)
        {
            continue;
        }
        if dedup
            .last()
            .is_some_and(|prev: &Jet2<T>| (pv - prev.v.val()).abs() <= 1e-13)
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
    let mut u_unchanged = k_opt.is_some();
    let mut pv = T::zero();
    let mut acc = T::zero();
    let mut reach = T::zero();
    let mut ko = T::zero();
    let mut alive = true;
    for step in det_steps {
        cur_y += step.mu;
        let s = cur_y.exp();
        if spec.knockout_barrier.is_some_and(|b| s.val() >= b.val()) {
            ko += T::from_f64(step.t_m);
            alive = false;
            break;
        }
        if s.val() < spec.strike.val() {
            pv -= spec.downside_leverage * (spec.strike - s) * step.df;
        } else {
            let g = s - spec.strike;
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
                    if g.val() >= rem.val() {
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
    let mut u_unchanged = u_is_zero_knot;
    let mut pv = Jet2::zero();
    let mut alive = true;
    for step in det_steps {
        cur_y = cur_y + Jet2::constant(step.mu);
        let s = cur_y.exp();
        if spec.knockout_barrier.is_some_and(|b| s.v.val() >= b.val()) {
            alive = false;
            break;
        }
        if s.v.val() < spec.strike.val() {
            pv = pv - (strike_j - s).mul_scalar(spec.downside_leverage * step.df);
        } else {
            let g = s - strike_j;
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
                    if g.v.val() >= rem.v.val() {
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

    let (p_loss, es_loss) = lognormal_moments_t(mean, sig, None, Some(y_lo));
    let loss_pay = lev * (strike * p_loss - es_loss);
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

    let (coupon, p_cap, cont_gain) = if y_b.is_some_and(|yb| yb.val() <= y_k.val()) {
        (T::zero(), T::zero(), [T::zero(); 4])
    } else {
        match mode {
            AccrualMode::Unreachable => {
                let (p_g, es_g) = lognormal_moments_t(mean, sig, Some(y_k), y_b);
                let c_gain = if has_cont {
                    let splits = det_chain_breakpoints_t(
                        spec,
                        det_tail,
                        AccrualMode::Unreachable,
                        y_k,
                        y_b,
                        true,
                        T::zero(),
                        Some(y_k),
                        y_b,
                    );
                    quad_integrate_split_4(mean, sig, Some(y_k), y_b, &splits, |y| {
                        eval_det_chain_t(
                            spec,
                            det_tail,
                            AccrualMode::Unreachable,
                            inv_cap,
                            next,
                            y,
                            T::zero(),
                            Some(0),
                        )
                    })
                } else {
                    [T::zero(); 4]
                };
                (es_g - strike * p_g, T::zero(), c_gain)
            }
            AccrualMode::ZeroCap => {
                let (p_cap, es_cap) = lognormal_moments_t(mean, sig, Some(y_k), y_b);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => es_cap - strike * p_cap,
                    TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                        T::zero()
                    }
                };
                (c, p_cap, [T::zero(); 4])
            }
            AccrualMode::Active if at_cap => {
                let (p_cap, es_cap) = lognormal_moments_t(mean, sig, Some(y_k), y_b);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => es_cap - strike * p_cap,
                    TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                        T::zero()
                    }
                };
                (c, p_cap, [T::zero(); 4])
            }
            AccrualMode::Active => {
                let y_cap = (strike + rem_base).ln();
                if y_b.is_some_and(|yb| yb.val() <= y_cap.val()) {
                    let (p_g, es_g) = lognormal_moments_t(mean, sig, Some(y_k), y_b);
                    let c_gain = if has_cont {
                        let splits = det_chain_breakpoints_t(
                            spec,
                            det_tail,
                            AccrualMode::Active,
                            y_k,
                            y_b,
                            true,
                            rem_base,
                            Some(y_k),
                            y_b,
                        );
                        quad_integrate_split_4(mean, sig, Some(y_k), y_b, &splits, |y| {
                            let u_next = u_in + (y.exp() - strike) * inv_cap;
                            eval_det_chain_t(spec, det_tail, mode, inv_cap, next, y, u_next, None)
                        })
                    } else {
                        [T::zero(); 4]
                    };
                    (es_g - strike * p_g, T::zero(), c_gain)
                } else {
                    let (p_g, es_g) = lognormal_moments_t(mean, sig, Some(y_k), Some(y_cap));
                    let (p_cap, es_cap) = lognormal_moments_t(mean, sig, Some(y_cap), y_b);
                    let gain_surv = es_g - strike * p_g;
                    let gain_cap = match spec.redemption_style {
                        TargetRedemptionStyle::FullCoupon => es_cap - strike * p_cap,
                        TargetRedemptionStyle::ExactCap => rem_base * p_cap,
                        TargetRedemptionStyle::ZeroKnockout => T::zero(),
                    };
                    let c_gain = if has_cont {
                        let splits = det_chain_breakpoints_t(
                            spec,
                            det_tail,
                            AccrualMode::Active,
                            y_k,
                            y_b,
                            true,
                            rem_base,
                            Some(y_k),
                            Some(y_cap),
                        );
                        quad_integrate_split_4(mean, sig, Some(y_k), Some(y_cap), &splits, |y| {
                            let u_next = u_in + (y.exp() - strike) * inv_cap;
                            eval_det_chain_t(spec, det_tail, mode, inv_cap, next, y, u_next, None)
                        })
                    } else {
                        [T::zero(); 4]
                    };
                    (gain_surv + gain_cap, p_cap, c_gain)
                }
            }
        }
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

    let (p_loss, es_loss) = lognormal_moments_jet2(mean, sig, None, Some(y_lo_j));
    let loss_pay = (p_loss.mul_scalar(spec.strike) - es_loss).mul_scalar(lev);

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

    let (coupon, cont_gain) = if y_b.is_some_and(|yb| yb.val() <= y_k.val()) {
        (Jet2::zero(), Jet2::zero())
    } else {
        match mode {
            AccrualMode::Unreachable => {
                let (p_g, es_g) = lognormal_moments_jet2(mean, sig, Some(y_k_j), y_b_j);
                let c_gain = if has_cont {
                    let splits = det_chain_breakpoints_jet2(
                        spec,
                        det_tail,
                        AccrualMode::Unreachable,
                        y_k_j,
                        y_b_j,
                        true,
                        Jet2::zero(),
                        Some(y_k_j),
                        y_b_j,
                    );
                    quad_integrate_split_jet2(mean, sig, Some(y_k_j), y_b_j, &splits, |y| {
                        eval_det_chain_pv_jet2(
                            spec,
                            det_tail,
                            AccrualMode::Unreachable,
                            inv_cap,
                            next,
                            y,
                            Jet2::zero(),
                            true,
                        )
                    })
                } else {
                    Jet2::zero()
                };
                (es_g - p_g.mul_scalar(spec.strike), c_gain)
            }
            AccrualMode::ZeroCap => {
                let (p_cap, es_cap) = lognormal_moments_jet2(mean, sig, Some(y_k_j), y_b_j);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => es_cap - p_cap.mul_scalar(spec.strike),
                    TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                        Jet2::zero()
                    }
                };
                (c, Jet2::zero())
            }
            AccrualMode::Active if at_cap => {
                let (p_cap, es_cap) = lognormal_moments_jet2(mean, sig, Some(y_k_j), y_b_j);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => es_cap - p_cap.mul_scalar(spec.strike),
                    TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                        Jet2::zero()
                    }
                };
                (c, Jet2::zero())
            }
            AccrualMode::Active => {
                let y_cap = (strike_j + rem_base).ln();
                if y_b.is_some_and(|yb| yb.val() <= y_cap.v.val()) {
                    let (p_g, es_g) = lognormal_moments_jet2(mean, sig, Some(y_k_j), y_b_j);
                    let c_gain = if has_cont {
                        let splits = det_chain_breakpoints_jet2(
                            spec,
                            det_tail,
                            AccrualMode::Active,
                            y_k_j,
                            y_b_j,
                            true,
                            rem_base,
                            Some(y_k_j),
                            y_b_j,
                        );
                        quad_integrate_split_jet2(mean, sig, Some(y_k_j), y_b_j, &splits, |y| {
                            let u_next = u_in + (y.exp() - strike_j).mul_scalar(inv_cap);
                            eval_det_chain_pv_jet2(
                                spec, det_tail, mode, inv_cap, next, y, u_next, false,
                            )
                        })
                    } else {
                        Jet2::zero()
                    };
                    (es_g - p_g.mul_scalar(spec.strike), c_gain)
                } else {
                    let (p_g, es_g) = lognormal_moments_jet2(mean, sig, Some(y_k_j), Some(y_cap));
                    let (p_cap, es_cap) = lognormal_moments_jet2(mean, sig, Some(y_cap), y_b_j);
                    let gain_surv = es_g - p_g.mul_scalar(spec.strike);
                    let gain_cap = match spec.redemption_style {
                        TargetRedemptionStyle::FullCoupon => es_cap - p_cap.mul_scalar(spec.strike),
                        TargetRedemptionStyle::ExactCap => p_cap * rem_base,
                        TargetRedemptionStyle::ZeroKnockout => Jet2::zero(),
                    };
                    let c_gain = if has_cont {
                        let splits = det_chain_breakpoints_jet2(
                            spec,
                            det_tail,
                            AccrualMode::Active,
                            y_k_j,
                            y_b_j,
                            true,
                            rem_base,
                            Some(y_k_j),
                            Some(y_cap),
                        );
                        quad_integrate_split_jet2(
                            mean,
                            sig,
                            Some(y_k_j),
                            Some(y_cap),
                            &splits,
                            |y| {
                                let u_next = u_in + (y.exp() - strike_j).mul_scalar(inv_cap);
                                eval_det_chain_pv_jet2(
                                    spec, det_tail, mode, inv_cap, next, y, u_next, false,
                                )
                            },
                        )
                    } else {
                        Jet2::zero()
                    };
                    (gain_surv + gain_cap, c_gain)
                }
            }
        }
    };

    (coupon - loss_pay).mul_scalar(step.df) + cont_loss + cont_gain
}

fn build_slice_x_grid(center: f64, sig_scale: f64) -> (f64, Spline1D) {
    let half_w = (8.5 * sig_scale).max(1e-10 * center.abs().max(1.0));
    let target_dx = (2.0 * half_w) / (TARF_DP_NX_MIN - 1) as f64;
    let dx = 2.0_f64.powf(target_dx.log2().floor()).max(1e-12);
    let k_lo = ((center - half_w) / dx).floor();
    let k_hi = ((center + half_w) / dx).ceil();
    let n_steps = ((k_hi - k_lo) as usize).max(TARF_DP_NX_MIN - 1);
    let x_lo = k_lo * dx;
    let x_offs: Vec<f64> = (0..=n_steps).map(|i| i as f64 * dx).collect();
    (x_lo, Spline1D::new(x_offs))
}

fn price_multi_fixing_tarf_dp<T: Real>(
    spec: &FxExactTarfScheduleSpec<T>,
    settlement_times: &[f64],
    cum_vars: &[T],
    step_vars: &[T],
) -> TarfRawOut<T> {
    let m_fix = spec.fixing_times.len();
    let mut steps = Vec::with_capacity(m_fix);
    let mut cm_list = Vec::with_capacity(m_fix);
    let mut cum_var_list = Vec::with_capacity(m_fix);
    let mut total_var = 0.0_f64;
    let mut cm = 0.0_f64;
    let mut max_cm = 0.0_f64;
    for m in 0..m_fix {
        let t_m = spec.fixing_times[m];
        let t_prev = if m == 0 {
            0.0
        } else {
            spec.fixing_times[m - 1]
        };
        let dt = t_m - t_prev;
        let dw = step_vars[m];
        total_var += dw.val().max(0.0);
        let sig = if dw.val() <= TARF_VAR_ZERO_TOL {
            T::zero()
        } else {
            dw.sqrt()
        };
        let mu = (spec.domestic_rate - spec.foreign_rate) * T::from_f64(dt) - dw * T::from_f64(0.5);
        let df = (-spec.domestic_rate * T::from_f64(settlement_times[m])).exp();
        cm += mu.val();
        max_cm = max_cm.max(cm);
        cm_list.push(cm);
        cum_var_list.push(total_var);
        steps.push(TarfStep { t_m, mu, sig, df });
    }

    let pos_steps: Vec<usize> = (0..m_fix)
        .filter(|&m| steps[m].sig.val() > TARF_SIG_ZERO_TOL)
        .collect();
    if total_var <= TARF_VAR_ZERO_TOL || pos_steps.is_empty() {
        return price_deterministic_tarf(spec, settlement_times);
    }

    let ln_s0 = spec.spot.val().ln();
    let sig_tot = total_var.sqrt();
    let s_extreme = (ln_s0 + max_cm + 12.0 * sig_tot).exp();
    let max_single_gain = match spec.knockout_barrier {
        Some(b) => (b.val().min(s_extreme) - spec.strike.val()).max(0.0),
        None => (s_extreme - spec.strike.val()).max(0.0),
    };
    let cap_unreachable = spec.target_cap.val() > 0.0
        && max_single_gain * (m_fix as f64) < spec.target_cap.val() * 0.95;

    if cap_unreachable && spec.knockout_barrier.is_none() {
        return price_uncapped_strip_tarf(spec, settlement_times, cum_vars);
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
    let y_k = spec.strike.ln();
    let y_b = spec.knockout_barrier.map(Real::ln);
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
        let sig_prev = cum_var_list[m - 1].sqrt();
        let (x_lo_cur, xg_cur) = build_slice_x_grid(ln_s0 + cm_list[m - 1], sig_prev);
        let nx = xg_cur.offs.len();
        let next_slice = next_state.as_ref().map(|(xl, xg, g)| NextSlice {
            x_lo: *xl,
            xg,
            ug: ug_opt.as_ref(),
            nu,
            grids: g,
        });
        let mut cur = core::array::from_fn::<Vec<T>, 4, _>(|_| vec![T::zero(); nx * nu]);
        for (i, &x_off) in xg_cur.offs.iter().enumerate() {
            let x = T::from_f64(x_lo_cur + x_off);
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
        let dx = xg_cur.h[0];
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

    let strike_j = Jet2::constant(spec.strike);
    let target_cap_j = Jet2::constant(spec.target_cap);
    let barrier_j = spec.knockout_barrier.map(Jet2::constant);
    let eps = spec.smoothing_eps;

    let mut s_t = spec.spot;
    let mut s_j = Jet2::variable(spec.spot);
    let mut x_t = spec.spot.ln();
    let mut x_j = s_j.ln();
    let mut acc_track_t = T::zero();
    let mut acc_track_j = Jet2::zero();
    let mut pv_j = Jet2::zero();
    let mut acc_out = T::zero();
    let mut reach = T::zero();
    let mut ko = T::zero();
    let mut alive_t = T::one();
    let mut alive_j = Jet2::one();

    for step in &steps[0..p0] {
        let carry = step.mu.exp();
        s_t *= carry;
        s_j = s_j.mul_scalar(carry);
        x_t += step.mu;
        x_j = x_j + Jet2::constant(step.mu);

        let p_bar_t = spec
            .knockout_barrier
            .map(|b| smooth_heaviside_left_c2_t(s_t, b, eps))
            .unwrap_or(T::zero());
        let p_bar_j = barrier_j
            .map(|b| s_j.smooth_heaviside_left_c2(b, eps))
            .unwrap_or_else(Jet2::zero);
        let surv_bar_t = T::one() - p_bar_t;
        let surv_bar_j = Jet2::one() - p_bar_j;

        let raw_gain_t = smooth_pos_t(s_t - spec.strike, eps);
        let raw_gain_j = (s_j - strike_j).smooth_pos(eps);
        let loss_j = (strike_j - s_j)
            .smooth_pos(eps)
            .mul_scalar(spec.downside_leverage)
            * surv_bar_j;

        let (coupon_t, p_cap_t, surv_step_t) = match mode {
            AccrualMode::Unreachable => (raw_gain_t * surv_bar_t, T::zero(), surv_bar_t),
            AccrualMode::ZeroCap => {
                let h_cap = smooth_heaviside_left_c2_t(s_t, spec.strike, eps);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => raw_gain_t * surv_bar_t,
                    TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                        T::zero()
                    }
                };
                (c, h_cap * surv_bar_t, surv_bar_t * (T::one() - h_cap))
            }
            AccrualMode::Active => {
                let rem_raw = spec.target_cap - acc_track_t;
                let rem = if rem_raw.val() <= 0.0 {
                    T::zero()
                } else {
                    rem_raw
                };
                let cap_lvl = spec.strike + rem;
                let h_cap = smooth_heaviside_left_c2_t(s_t, cap_lvl, eps);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => raw_gain_t * surv_bar_t,
                    TargetRedemptionStyle::ExactCap => {
                        if rem_raw.val() <= 0.0 {
                            T::zero()
                        } else {
                            ((T::one() - h_cap) * raw_gain_t + h_cap * rem) * surv_bar_t
                        }
                    }
                    TargetRedemptionStyle::ZeroKnockout => {
                        raw_gain_t * (T::one() - h_cap) * surv_bar_t
                    }
                };
                (c, h_cap * surv_bar_t, surv_bar_t * (T::one() - h_cap))
            }
        };

        let (coupon_j, surv_step_j) = match mode {
            AccrualMode::Unreachable => (raw_gain_j * surv_bar_j, surv_bar_j),
            AccrualMode::ZeroCap => {
                let h_cap = s_j.smooth_heaviside_left_c2(strike_j, eps);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => raw_gain_j * surv_bar_j,
                    TargetRedemptionStyle::ExactCap | TargetRedemptionStyle::ZeroKnockout => {
                        Jet2::zero()
                    }
                };
                (c, surv_bar_j * (Jet2::one() - h_cap))
            }
            AccrualMode::Active => {
                let rem_raw = target_cap_j - acc_track_j;
                let rem = if rem_raw.v.val() <= 0.0 {
                    Jet2::zero()
                } else {
                    rem_raw
                };
                let cap_lvl = strike_j + rem;
                let h_cap = s_j.smooth_heaviside_left_c2(cap_lvl, eps);
                let c = match spec.redemption_style {
                    TargetRedemptionStyle::FullCoupon => raw_gain_j * surv_bar_j,
                    TargetRedemptionStyle::ExactCap => {
                        if rem_raw.v.val() <= 0.0 {
                            Jet2::zero()
                        } else {
                            ((Jet2::one() - h_cap) * raw_gain_j + h_cap * rem) * surv_bar_j
                        }
                    }
                    TargetRedemptionStyle::ZeroKnockout => {
                        raw_gain_j * (Jet2::one() - h_cap) * surv_bar_j
                    }
                };
                (c, surv_bar_j * (Jet2::one() - h_cap))
            }
        };

        pv_j = pv_j + (alive_j * (coupon_j - loss_j)).mul_scalar(step.df);
        acc_out += alive_t * coupon_t;
        reach += alive_t * p_cap_t;
        ko += alive_t * (p_bar_t + p_cap_t) * T::from_f64(step.t_m);
        acc_track_t += raw_gain_t;
        acc_track_j = acc_track_j + raw_gain_j;
        alive_t *= surv_step_t;
        alive_j = alive_j * surv_step_j;
    }

    if alive_t.val() > 0.0 {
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
            ((acc_track_t * inv_cap).min_val(T::one()), None)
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
            x_t,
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
        pv_j = pv_j + alive_j * cont_pv_j;
        acc_out += alive_t * out_t[1];
        reach += alive_t * out_t[2];
        ko += alive_t * out_t[3];
    }

    TarfRawOut {
        pv: pv_j,
        acc: acc_out,
        reach,
        ko,
    }
}

/// Price an exact-fixing FX TARF using the calibrated LSV surface (`density`,
/// `leverage`, `variance_grid`) for integrated local-stochastic variance at each
/// fixing date (falling back to `spec.volatility` only when all surface slices
/// have zero variance), evaluating exact truncated lognormal expectations for
/// single-fixing TARFs and 2D `(log-spot, accumulated-profit)` backward Markov
/// dynamic programming for multi-fixing TARFs, with exact spot `delta` and
/// `gamma` through the full schedule.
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
                    if !p.all_lanes_finite() || !l.all_lanes_finite() || p.val() < 0.0 {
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
        let mut cum_vars = Vec::with_capacity(spec.fixing_times.len());
        let mut step_vars = Vec::with_capacity(spec.fixing_times.len());
        let mut prev_w = T::zero();
        for &tm in &spec.fixing_times {
            let w_m = if use_spec_vol_fallback {
                spec.volatility * spec.volatility * T::from_f64(tm)
            } else {
                integrated_lsv_variance(&live_times, &slice_vars, tm)
            };
            let dw = w_m - prev_w;
            if dw.val() > 0.0 {
                step_vars.push(dw);
                prev_w = w_m;
            } else {
                step_vars.push(T::zero());
            }
            cum_vars.push(w_m);
        }

        let raw = if spec.fixing_times.len() == 1 {
            price_single_fixing_tarf(spec, spec.fixing_times[0], settlement_times[0], cum_vars[0])
        } else {
            price_multi_fixing_tarf_dp(spec, &settlement_times, &cum_vars, &step_vars)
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
    pub parity_error: T,
}

fn black_call_jet<T: Real>(f: T, k: T, vt: T, df: T, d1_val: f64, d2_val: f64) -> T {
    let w = ScaledJetCoeff::from_f64;
    let f0 = f.val();
    let k0 = k.val();
    let vt0 = vt.val();
    let df0 = df.val();
    let f_sc = w(f0);
    let k_sc = w(k0);
    let vt_sc = w(vt0);
    let df_sc = w(df0);
    let half_ln_tau = 0.5 * std::f64::consts::TAU.ln();
    let pdf_scaled = |d: f64| -> ScaledJetCoeff {
        if d.abs() < 37.0 {
            w(norm_pdf(d))
        } else {
            ScaledJetCoeff::from_log_product(1.0, -0.5 * d * d - half_ln_tau)
        }
    };
    let vega_sc = if d1_val.abs() <= d2_val.abs() {
        f_sc * pdf_scaled(d1_val)
    } else {
        k_sc * pdf_scaled(d2_val)
    };
    let phi_d1_sc = if d1_val > 37.0 {
        w(1.0)
    } else if d1_val >= -37.0 {
        w(norm_cdf(d1_val))
    } else {
        (vega_sc * w(normal_mills_ratio(-d1_val))) / f_sc
    };
    let phi_d2_sc = if d2_val > 37.0 {
        w(1.0)
    } else if d2_val >= -37.0 {
        w(norm_cdf(d2_val))
    } else {
        (vega_sc * w(normal_mills_ratio(-d2_val))) / k_sc
    };
    let c_sc = if d1_val <= 0.0 {
        vega_sc * scaled_normal_mills_drop(-d1_val, vt0)
    } else if d2_val >= 0.0 {
        w(f0 - k0) + vega_sc * scaled_normal_mills_drop(d2_val, vt0)
    } else if d1_val > 10.0 {
        let k_phi2_sc = if d2_val < -10.0 {
            vega_sc * w(normal_mills_ratio(-d2_val))
        } else {
            k_sc * w(norm_cdf(d2_val))
        };
        f_sc - (vega_sc * w(normal_mills_ratio(d1_val)) + k_phi2_sc)
    } else if d2_val < -10.0 {
        f_sc * w(norm_cdf(d1_val)) - vega_sc * w(normal_mills_ratio(-d2_val))
    } else {
        let diff_cdf = 0.5
            * (erf(d1_val * std::f64::consts::FRAC_1_SQRT_2)
                + erf(-d2_val * std::f64::consts::FRAC_1_SQRT_2));
        w(f0 - k0) * w(norm_cdf(d2_val)) + f_sc * w(diff_cdf)
    };
    let value = (df_sc * c_sc).to_f64();
    let mut term = Jet2Term::<4>::zero();
    term.grad = [
        df_sc * phi_d1_sc,
        -(df_sc * phi_d2_sc),
        df_sc * vega_sc,
        c_sc,
    ];
    if T::needs_second_order() {
        let df_vega_over_vt = (df_sc * vega_sc) / vt_sc;
        let c_ff = df_vega_over_vt / (f_sc * f_sc);
        let c_kk = df_vega_over_vt / (k_sc * k_sc);
        let c_fk = -(df_vega_over_vt / (f_sc * k_sc));
        let c_fv = -(df_vega_over_vt * d2_val) / f_sc;
        let c_kv = (df_vega_over_vt * d1_val) / k_sc;
        let c_vv = (df_vega_over_vt * d1_val) * d2_val;
        term.hess = [
            [c_ff, c_fk, c_fv, phi_d1_sc],
            [c_fk, c_kk, c_kv, -phi_d2_sc],
            [c_fv, c_kv, c_vv, vega_sc],
            [phi_d1_sc, -phi_d2_sc, vega_sc, ScaledJetCoeff::ZERO],
        ];
    }
    T::lift_jet2(&[f, k, vt, df], value, &term)
}

fn black_call<T: Real>(f: T, k: T, vol: T, t: T, df: T) -> T {
    if vol.val() <= 0.0 || t.val() <= 0.0 {
        return df * (f - k).max_val(T::zero());
    }
    let vt_val = vol.val() * t.val().sqrt();
    if !vt_val.is_finite() {
        return df * f;
    }
    if vt_val <= 0.0 {
        return df * (f - k).max_val(T::zero());
    }
    let f0 = f.val();
    let k0 = k.val();
    let ratio = f0 / k0;
    let log_fk = if (0.5..=2.0).contains(&ratio) {
        ((f0 - k0) / k0).ln_1p()
    } else if ratio.is_normal() {
        ratio.ln()
    } else {
        f0.ln() - k0.ln()
    };
    let d1_val = log_fk / vt_val + 0.5 * vt_val;
    let d2_val = log_fk / vt_val - 0.5 * vt_val;
    if d1_val > 70.0 && d2_val > 70.0 {
        return df * (f - k);
    }
    if d1_val < -70.0 && d2_val < -70.0 {
        return T::zero();
    }
    if d1_val > 70.0 && d2_val < -70.0 {
        return df * f;
    }
    if vt_val <= 1e-4
        && (1e-75..=1e75).contains(&f0)
        && (1e-75..=1e75).contains(&k0)
        && ((f0 - k0) / k0).abs() <= 1e-4
    {
        return ql_vol::black76_price(f, k, vol * t.sqrt(), T::one(), df, true);
    }
    black_call_jet(f, k, vol * t.sqrt(), df, d1_val, d2_val)
}

fn cross_effective_vol<T: Real>(a: T, b: T, rho: T) -> T {
    let a0 = a.val();
    let b0 = b.val();
    let s = a0.abs().max(b0.abs());
    if s <= 0.0 {
        return T::zero();
    }
    let rho0 = rho.val();
    let ua = a0 / s;
    let ub = b0 / s;
    let q0 = if rho0 > 0.0 {
        let diff = ua - ub;
        diff * diff + 2.0 * (1.0 - rho0) * ua * ub
    } else {
        ua * ua + ub * ub - 2.0 * rho0 * ua * ub
    };
    if q0 <= 0.0 {
        return T::zero();
    }
    let r0 = q0.sqrt();
    let v0 = s * r0;
    if v0 <= 0.0 {
        return T::zero();
    }
    let ga = if rho0 > 0.0 {
        ((ua - ub) + (1.0 - rho0) * ub) / r0
    } else {
        (ua - rho0 * ub) / r0
    };
    let gb = if rho0 > 0.0 {
        ((ub - ua) + (1.0 - rho0) * ua) / r0
    } else {
        (ub - rho0 * ua) / r0
    };
    let grho = -(s * (ua * ub / r0));
    let da = a - T::from_f64(a0);
    let db = b - T::from_f64(b0);
    let drho = rho - T::from_f64(rho0);
    let lin = T::from_f64(v0) + da * ga + db * gb + drho * grho;
    if !T::needs_second_order() {
        return lin;
    }
    let one_m_rho2 = (1.0 - rho0) * (1.0 + rho0);
    let w = db * ua - da * ub;
    let q_ab = (w * w) * (0.5 * one_m_rho2 / q0) / v0;
    let q_ar = (da * drho) * (-(ub * ub * gb / q0));
    let q_br = (db * drho) * (-(ua * ua * ga / q0));
    let q_rr = (drho * drho) * (-0.5 * s * (ua * ub) * (ua * ub) / (q0 * r0));
    lin + q_ab + q_ar + q_br + q_rr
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
        let vol = cross_effective_vol(spec.volatility_a_u, spec.volatility_b_u, spec.correlation);
        let calls = spec
            .strikes
            .iter()
            .copied()
            .map(|k| black_call(f, k, vol, spec.maturity, spec.discount_factor_u))
            .collect::<Vec<_>>();
        if vol.val() <= 0.0 && spec.strikes.iter().any(|k| k.val() != f.val()) {
            return Err(FxLsvTarfError::CalibrationFailed("implied volatility IFT"));
        }
        let iv = vec![vol; calls.len()];
        let parity = calls.first().copied().unwrap_or(T::zero())
            - black_call(
                f,
                spec.strikes[0],
                vol,
                spec.maturity,
                spec.discount_factor_u,
            );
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
        let factor = if s.inverse_usd_settlement {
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
            (s.foreign_volatility * bf * bracket).exp()
        } else {
            let bd = lag * decay_ratio(s.domestic_mean_reversion * lag);
            let xd = s.domestic_mean_reversion * t;
            let bd01 = t * decay_ratio(xd);
            // Scale the OU integral to [0, 1] so the fixing-time derivatives remain active.
            let df_int = exponential_b(xd, s.foreign_mean_reversion * t, 1.0) * t * t;
            let bracket = s.correlation_spot_domestic * s.spot_volatility * bd01
                + T::from_f64(0.5) * s.domestic_volatility * bd01 * bd01
                - s.correlation_domestic_foreign * s.foreign_volatility * df_int;
            (-s.domestic_volatility * bd * bracket).exp()
        };
        let lag_forward = s.delivery_forward * factor;
        let smile_shift = factor - T::one();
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
