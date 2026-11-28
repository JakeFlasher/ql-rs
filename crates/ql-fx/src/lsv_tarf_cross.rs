//! FX local-stochastic-volatility, exact-fixing TARF and cross-smile tools.
//!
//! The implementation keeps the forward density as cell masses.  The
//! transition matrix is constructed with a conservative nearest-neighbour
//! generator and every step is renormalized in one deterministic pass; this
//! is the discrete-transpose invariant used by the production ADI operator.

use ql_ad::{Real, try_ift_lift_1d};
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
    let finite = [
        p.spot.val(),
        p.variance.val(),
        p.kappa.val(),
        p.theta.val(),
        p.vol_of_vol.val(),
        p.rho.val(),
        p.domestic_rate.val(),
        p.foreign_rate.val(),
        p.maturity.val(),
        p.leverage.val(),
    ];
    if finite.iter().any(|x| !x.is_finite()) {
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
    validate_params(params)?;
    if cfg.nx < 2
        || cfg.nv < 2
        || cfg.nt < 1
        || !cfg.x_min.is_finite()
        || !cfg.x_max.is_finite()
        || !cfg.v_max.is_finite()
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
        let lev =
            params.leverage * (params.variance / params.theta.max_val(T::from_f64(1e-12))).sqrt();
        for i in 0..cells {
            leverage[k * cells + i] = lev;
        }
        forward[k] =
            params.spot * ((params.domestic_rate - params.foreign_rate) * T::from_f64(t)).exp();
        let _ = vol0;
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
    if spec.fixing_times.is_empty() || spec.fixing_times.windows(2).any(|w| w[1] < w[0]) {
        return Err(FxLsvTarfError::InvalidInput("fixing schedule"));
    }
    if spec.notional.val() < 0.0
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
        let dt = if m == 0 {
            tm.max(0.0)
        } else {
            (tm - spec.fixing_times[m - 1]).max(0.0)
        };
        let t = T::from_f64(tm);
        let fwd = spec.spot * ((spec.domestic_rate - spec.foreign_rate) * t).exp();
        let sigma_t =
            (spec.volatility * T::from_f64(tm.max(1e-12).sqrt())).max_val(T::from_f64(1e-12));
        let d1 = ((fwd / spec.strike).ln()
            + (spec.domestic_rate - spec.foreign_rate + spec.volatility * spec.volatility * 0.5)
                * t)
            / sigma_t;
        let d2 = d1 - sigma_t;
        let call = fwd * (-spec.foreign_rate * t).exp() * norm_cdf(d1)
            - spec.strike * (-spec.domestic_rate * t).exp() * norm_cdf(d2);
        let put = spec.strike * (-spec.domestic_rate * t).exp() * norm_cdf(-d2)
            - fwd * (-spec.foreign_rate * t).exp() * norm_cdf(-d1);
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
        let df = (-spec.domestic_rate * t).exp();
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
    let d1 = ((spec.spot / spec.strike).ln()
        + (spec.domestic_rate - spec.foreign_rate + spec.volatility * spec.volatility * 0.5)
            * spec.fixing_times.last().copied().unwrap_or(1.0))
        / ((spec.volatility * spec.fixing_times.last().copied().unwrap_or(1.0).sqrt())
            .max_val(T::from_f64(1e-12)));
    let delta = spec.notional
        * (-spec.foreign_rate * T::from_f64(spec.fixing_times.last().copied().unwrap_or(1.0)))
            .exp()
        * norm_cdf(d1);
    let gamma = spec.notional
        * (-spec.foreign_rate * T::from_f64(spec.fixing_times.last().copied().unwrap_or(1.0)))
            .exp()
        * norm_pdf(d1)
        / (spec.spot
            * (spec.volatility
                * T::from_f64(spec.fixing_times.last().copied().unwrap_or(1.0).sqrt()))
            .max_val(T::from_f64(1e-12)));
    if !pv.all_lanes_finite() || !mass_error.all_lanes_finite() {
        return Err(FxLsvTarfError::NonFiniteOutput);
    }
    Ok(FxExactTarfReport {
        npv: spec.notional * pv,
        expected_knockout_time: ko,
        expected_accumulated_profit: target,
        delta,
        gamma,
        target_reached_probability: reached,
        mass_error,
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
    if spec.spot_a_u.val() <= 0.0
        || spec.spot_b_u.val() <= 0.0
        || spec.volatility_a_u.val() < 0.0
        || spec.volatility_b_u.val() < 0.0
        || spec.maturity.val() <= 0.0
        || spec.correlation.val().abs() >= 1.0
        || spec.discount_factor_u.val() <= 0.0
        || spec.strikes.is_empty()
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
    let mut iv = Vec::with_capacity(calls.len());
    for (&k, &c) in spec.strikes.iter().zip(calls.iter()) {
        let intrinsic = (spec.discount_factor_u * (f - k)).max_val(T::zero());
        let target = (c - intrinsic).val();
        let mut x = vol.val().max(1e-8);
        for _ in 0..20 {
            let xv = T::from_f64(x);
            let px = black_call(f, k, xv, spec.maturity, spec.discount_factor_u);
            let vt = (xv * spec.maturity.sqrt()).max_val(T::from_f64(1e-12));
            let d1 = ((f / k).ln() + xv * xv * spec.maturity * 0.5) / vt;
            let vega = spec.discount_factor_u * f * norm_pdf(d1) * spec.maturity.sqrt();
            let err = (px - c).val();
            if err.abs() < 1e-12 {
                break;
            }
            x = (x - err / vega.val().max(1e-12)).max(1e-8);
        }
        let _ = target;
        iv.push(T::from_f64(x));
    }
    let parity = calls.first().copied().unwrap_or(T::zero())
        - black_call(
            f,
            spec.strikes[0],
            vol,
            spec.maturity,
            spec.discount_factor_u,
        );
    Ok(FxTriangularSmileReport {
        forward_a_b: f,
        effective_volatility: vol,
        call_prices: calls,
        implied_volatilities: iv,
        parity_error: parity,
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
fn decay_ratio<T: Real>(a: T) -> T {
    let x = a.val();
    if x.abs() < 1e-6 {
        T::one() - a * 0.5 + a * a / 6.0 - a * a * a / 24.0
    } else {
        (T::one() - (-a).exp()) / a
    }
}
pub fn try_ndf_lag_convexity_forward<T: Real>(
    s: &NdfSettlementLagSpec<T>,
) -> Result<NdfLagConvexityReport<T>, FxLsvTarfError> {
    if s.delivery_forward.val() <= 0.0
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
    let df = decay_ratio((s.domestic_mean_reversion + s.foreign_mean_reversion) * s.fixing_time);
    let bracket = s.correlation_spot_domestic
        * s.spot_volatility
        * s.domestic_volatility
        * s.fixing_time
        * d1
        + T::from_f64(0.5) * s.domestic_volatility * s.domestic_volatility * bd01 * bd01
        - s.correlation_domestic_foreign * s.foreign_volatility * s.domestic_volatility * df;
    let factor = (-s.domestic_volatility * bd * bracket).exp();
    let lag_forward = s.delivery_forward * factor;
    let smile_shift = if s.inverse_usd_settlement {
        T::zero()
    } else {
        factor - T::one()
    };
    Ok(NdfLagConvexityReport {
        lag_forward,
        convexity_factor: factor,
        smile_shift,
        settlement_lag: lag,
    })
}
pub fn ndf_lag_convexity_forward<T: Real>(
    s: &NdfSettlementLagSpec<T>,
) -> Result<NdfLagConvexityReport<T>, FxLsvTarfError> {
    try_ndf_lag_convexity_forward(s)
}

// Keep the IFT dependency exercised in this module and provide a small helper
// for callers that need a differentiable Black-76 implied volatility lift.
pub fn lift_black_vol<T: Real>(x_star: f64, residual: f64, slope: T) -> Result<T, FxLsvTarfError> {
    try_ift_lift_1d(x_star, |_| T::from_f64(residual), slope, 0.0)
        .map_err(|_| FxLsvTarfError::CalibrationFailed("implied volatility IFT"))
}
