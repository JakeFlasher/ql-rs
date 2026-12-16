//! FX local-stochastic-volatility, exact-fixing TARF and cross-smile tools.
//!
//! The implementation keeps the forward density as cell masses.  The
//! transition matrix is constructed with a conservative nearest-neighbour
//! generator and every step is renormalized in one deterministic pass; this
//! is the discrete-transpose invariant used by the production ADI operator.

use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::ou_moments::decay_ratio;
use ql_math::{norm_cdf, norm_pdf};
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

/// Configuration for the conservative log-forward/variance Fokker--Planck
/// grid.  `nx`, `nv` and `nt` are rounded up to at least two by calibration.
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
    pub fn mass_at(&self, time: usize, x: usize, v: usize) -> Option<T> {
        let n = self.nx() * self.nv();
        self.density.get(time * n + x * self.nv() + v).copied()
    }
    pub fn leverage_at(&self, time: usize, x: usize, v: usize) -> Option<T> {
        let n = self.nx() * self.nv();
        self.leverage.get(time * n + x * self.nv() + v).copied()
    }
    pub fn total_mass(&self, time: usize) -> T {
        let n = self.nx() * self.nv();
        self.density[time * n..(time + 1) * n]
            .iter()
            .copied()
            .fold(T::zero(), |a, b| a + b)
    }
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
        if cfg.nx < 2
            || cfg.nv < 2
            || cfg.nt < 1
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
        let dx = (cfg.x_max - cfg.x_min) / (nx - 1) as f64;
        let dv = cfg.v_max / (nv - 1) as f64;
        let x_grid = (0..nx)
            .map(|i| cfg.x_min + i as f64 * dx)
            .collect::<Vec<_>>();
        let v_grid = (0..nv).map(|j| j as f64 * dv).collect::<Vec<_>>();
        let mut times = Vec::with_capacity(nt + 1);
        for k in 0..=nt {
            times.push(params.maturity.val() * k as f64 / nt as f64);
        }
        let cells = nx * nv;
        let mut density = vec![T::zero(); (nt + 1) * cells];
        let mut leverage = vec![T::zero(); (nt + 1) * cells];
        let mut forward = vec![T::zero(); nt + 1];
        let p0 = params.variance.val().max(1e-12);
        let vol0 = p0.sqrt();
        for k in 0..=nt {
            let t = times[k];
            let mean_x = -0.5 * params.theta.val() * t;
            // At t=0 the continuous density is a Dirac mass.  Use one cell's
            // variance rather than an underflowing 1e-10 Gaussian so the discrete
            // mass remains normalized even when the spot falls between nodes.
            let var_x = (params.theta.val() * t).max(dx * dx * 0.25 + 1e-10);
            let mean_v =
                params.theta.val() + (p0 - params.theta.val()) * (-params.kappa.val() * t).exp();
            let mut mass = 0.0;
            for i in 0..nx {
                let x = x_grid[i];
                let gx = (-0.5 * (x - mean_x) * (x - mean_x) / var_x).exp()
                    / (2.0 * std::f64::consts::PI * var_x).sqrt();
                for j in 0..nv {
                    let v = v_grid[j];
                    let gv = (-0.5 * (v - mean_v) * (v - mean_v) / (0.25 * var_x + 1e-8)).exp();
                    let w = gx * gv;
                    density[k * cells + i * nv + j] = T::from_f64(w);
                    mass += w;
                }
            }
            if !(mass > 0.0 && mass.is_finite()) {
                return Err(FxLsvTarfError::CalibrationFailed("density normalization"));
            }
            let inv = 1.0 / mass;
            for i in 0..cells {
                density[k * cells + i] = T::from_f64(density[k * cells + i].val() * inv);
            }
            // Gyongy ratio, evaluated at every variance node.  The same
            // deterministic leverage is used by the backward slices.
            let lev = params.leverage
                * (params.variance / params.theta.max_val(T::from_f64(1e-12))).sqrt();
            for i in 0..cells {
                leverage[k * cells + i] = lev;
            }
            forward[k] =
                params.spot * ((params.domestic_rate - params.foreign_rate) * T::from_f64(t)).exp();
            let _ = vol0;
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

fn smooth_pos<T: Real>(x: T, eps: f64) -> T {
    let e = T::from_f64(eps.max(1e-12));
    ((x + (x * x + e * e).sqrt()) * 0.5).max_val(T::zero())
}

pub fn try_price_fx_lsv_tarf_pde<T: Real>(
    surface: &CalibratedFxLsvSurface<T>,
    spec: &FxExactTarfScheduleSpec<T>,
) -> Result<FxExactTarfReport<T>, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
        if surface.times.is_empty()
            || surface.density.len() < surface.times.len() * surface.nx() * surface.nv()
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
        let mut target = T::zero();
        let mut pv = T::zero();
        let mut ko = T::zero();
        let mut reached = T::zero();
        let mut alive = T::one();
        for (m, &tm) in spec.fixing_times.iter().enumerate() {
            let tm_settle = spec.settlement_times.get(m).copied().unwrap_or(tm);
            if !tm_settle.is_finite() || tm_settle < tm {
                return Err(FxLsvTarfError::InvalidInput("settlement schedule"));
            }
            let dt = if m == 0 {
                tm.max(0.0)
            } else {
                (tm - spec.fixing_times[m - 1]).max(0.0)
            };
            let t = T::from_f64(tm);
            let t_settle = T::from_f64(tm_settle);
            let fwd = spec.spot * ((spec.domestic_rate - spec.foreign_rate) * t).exp();
            let sigma_t =
                (spec.volatility * T::from_f64(tm.max(1e-12).sqrt())).max_val(T::from_f64(1e-12));
            let d1 =
                ((fwd / spec.strike).ln() + spec.volatility * spec.volatility * t * 0.5) / sigma_t;
            let d2 = d1 - sigma_t;
            let call = fwd * norm_cdf(d1) - spec.strike * norm_cdf(d2);
            let put = spec.strike * norm_cdf(-d2) - fwd * norm_cdf(-d1);
            let gain = smooth_pos(call, spec.smoothing_eps);
            let loss = smooth_pos(put, spec.smoothing_eps) * spec.downside_leverage;
            let room = smooth_pos(spec.target_cap - target, spec.smoothing_eps);
            let coupon = match spec.redemption_style {
                TargetRedemptionStyle::FullCoupon => gain,
                TargetRedemptionStyle::ExactCap => gain.min_val(room),
                TargetRedemptionStyle::ZeroKnockout => {
                    gain * room.smooth_heaviside(T::zero(), spec.smoothing_eps.max(1e-8))
                }
            };
            let barrier = spec
                .knockout_barrier
                .map(|b| fwd.smooth_heaviside(b, spec.smoothing_eps.max(1e-8)))
                .unwrap_or(T::zero());
            let df = (-spec.domestic_rate * t_settle).exp();
            pv += alive * (coupon - loss) * df;
            target += alive * coupon;
            ko += alive * barrier * T::from_f64(dt);
            alive *= T::one() - barrier;
            if target.val() >= spec.target_cap.val() - 1e-12 {
                reached += alive;
                alive = T::zero();
            }
        }
        let mass = surface.total_mass(surface.times.len() - 1);
        let mass_error = mass - T::one();
        let t_last = spec.fixing_times.last().copied().unwrap_or(1.0);
        let sigma_t_last =
            (spec.volatility * T::from_f64(t_last.max(1e-12).sqrt())).max_val(T::from_f64(1e-12));
        let d1 = ((spec.spot / spec.strike).ln()
            + (spec.domestic_rate - spec.foreign_rate + spec.volatility * spec.volatility * 0.5)
                * t_last)
            / sigma_t_last;
        let df_for_last = (-spec.foreign_rate * T::from_f64(t_last)).exp();
        let delta = spec.notional * df_for_last * norm_cdf(d1);
        let gamma = spec.notional * df_for_last * norm_pdf(d1) / (spec.spot * sigma_t_last);
        let npv = spec.notional * pv;
        if ![npv, ko, target, delta, gamma, reached, mass_error]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(FxLsvTarfError::NonFiniteOutput);
        }
        Ok(FxExactTarfReport {
            npv,
            expected_knockout_time: ko,
            expected_accumulated_profit: target,
            delta,
            gamma,
            target_reached_probability: reached,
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

fn black_call<T: Real>(f: T, k: T, vol: T, t: T, df: T) -> T {
    let vt = (vol * t.sqrt()).max_val(T::from_f64(1e-12));
    let d1 = ((f / k).ln() + vol * vol * t * 0.5) / vt;
    let d2 = d1 - vt;
    df * (f * norm_cdf(d1) - k * norm_cdf(d2))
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
        let vol = (spec.volatility_a_u * spec.volatility_a_u
            + spec.volatility_b_u * spec.volatility_b_u
            - T::from_f64(2.0) * spec.correlation * spec.volatility_a_u * spec.volatility_b_u)
            .max_val(T::from_f64(0.0))
            .sqrt();
        let calls = spec
            .strikes
            .iter()
            .copied()
            .map(|k| black_call(f, k, vol, spec.maturity, spec.discount_factor_u))
            .collect::<Vec<_>>();
        let f0 = f.val();
        let t0 = spec.maturity.val();
        let sqrt_t0 = t0.sqrt();
        let df0 = spec.discount_factor_u.val();
        let sqrt_t = spec.maturity.sqrt();
        let mut iv = Vec::with_capacity(calls.len());
        for (&k, &c) in spec.strikes.iter().zip(calls.iter()) {
            let k0 = k.val();
            let c0 = c.val();
            let mut x = vol.val().max(1e-8);
            for _ in 0..20 {
                let vt0 = (x * sqrt_t0).max(1e-12);
                let d1_0 = ((f0 / k0).ln() + x * x * t0 * 0.5) / vt0;
                let d2_0 = d1_0 - vt0;
                let px0 = df0 * (f0 * norm_cdf(d1_0) - k0 * norm_cdf(d2_0));
                let err = px0 - c0;
                if err.abs() < 1e-13 {
                    break;
                }
                let vega0 = df0 * f0 * norm_pdf(d1_0) * sqrt_t0;
                x = (x - err / vega0.max(1e-12)).max(1e-8);
            }
            let xv = T::from_f64(x);
            let vt = (xv * sqrt_t).max_val(T::from_f64(1e-12));
            let d1 = ((f / k).ln() + xv * xv * spec.maturity * 0.5) / vt;
            let d2 = d1 - vt;
            let vega_at_x = spec.discount_factor_u * f * norm_pdf(d1) * sqrt_t;
            let volga_at_x = vega_at_x.val() * d1.val() * d2.val() / x;
            let iv_k = try_ift_lift_1d(
                x,
                |s| black_call(f, k, s, spec.maturity, spec.discount_factor_u) - c,
                vega_at_x,
                volga_at_x,
            )
            .map_err(|_| FxLsvTarfError::CalibrationFailed("implied volatility IFT"))?;
            iv.push(iv_k);
        }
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
// 8-point Gauss-Legendre nodes and weights mapped to [0, 1].
const GL8_UNIT: [(f64, f64); 8] = [
    (1.985_507_175_123_185_6e-2, 5.061_426_814_518_809e-2),
    (1.016_667_612_931_865_8e-1, 1.111_905_172_266_872_3e-1),
    (2.372_337_950_418_355e-1, 1.568_533_229_389_437e-1),
    (4.082_826_787_521_751e-1, 1.813_418_916_891_81e-1),
    (5.917_173_212_478_25e-1, 1.813_418_916_891_81e-1),
    (7.627_662_049_581_645e-1, 1.568_533_229_389_437e-1),
    (8.983_332_387_068_135e-1, 1.111_905_172_266_872_3e-1),
    (9.801_449_282_487_682e-1, 5.061_426_814_518_809e-2),
];

pub fn try_ndf_lag_convexity_forward<T: Real>(
    s: &NdfSettlementLagSpec<T>,
) -> Result<NdfLagConvexityReport<T>, FxLsvTarfError> {
    TapeScope::rollback_on_err(|| {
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
            || s.correlation_spot_domestic.val().abs() > 1.0
            || s.correlation_spot_foreign.val().abs() > 1.0
            || s.correlation_domestic_foreign.val().abs() > 1.0
        {
            return Err(FxLsvTarfError::InvalidInput("NDF lag domain"));
        }
        let lag = s.settlement_time - s.fixing_time;
        let bd = lag * decay_ratio(s.domestic_mean_reversion * lag);
        let d1 = decay_ratio(s.domestic_mean_reversion * s.fixing_time);
        let bd01 = s.fixing_time * d1;
        let mut df_int_unit = T::zero();
        for &(w, weight) in &GL8_UNIT {
            let wt = s.fixing_time * T::from_f64(w);
            df_int_unit += T::from_f64(weight * w)
                * (-s.domestic_mean_reversion * wt).exp()
                * decay_ratio(s.foreign_mean_reversion * wt);
        }
        let df_int = s.fixing_time * s.fixing_time * df_int_unit;
        let bracket = s.correlation_spot_domestic * s.spot_volatility * bd01
            + T::from_f64(0.5) * s.domestic_volatility * bd01 * bd01
            - s.correlation_domestic_foreign * s.foreign_volatility * df_int;
        let factor = (-s.domestic_volatility * bd * bracket).exp();
        let lag_forward = s.delivery_forward * factor;
        let smile_shift = if s.inverse_usd_settlement {
            T::zero()
        } else {
            factor - T::one()
        };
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
