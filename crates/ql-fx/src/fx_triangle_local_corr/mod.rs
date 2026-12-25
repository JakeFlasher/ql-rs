//! 3-Currency FX Triangle Local-Correlation & Dual-Currency Exotic Engine.
//!
//! Implements the exact cross-measure FX triangle formulation (Langnau 2010;
//! Austing 2014 Ch. 9–11; Guyon 2013/2016) over a common domestic numeraire
//! $C_0$ (e.g. `JPY`), base currency $C_1$ (`EUR`), and pivot currency $C_2$
//! (`USD`) with discount curves $P_0, P_1, P_2$:
//!
//! - Under $\mathbb{Q}_0$, $X_t = S_{1,0}(t)$ (`EURJPY`) and $Y_t = S_{2,0}(t)$
//!   (`USDJPY`) evolve in centered log-forward coordinates
//!   $(x_t, y_t) = (\ln(X_t / F_X(t)), \ln(Y_t / F_Y(t)))$ with Dupire local
//!   volatilities $\tilde\sigma_X(t, x), \tilde\sigma_Y(t, y)$ and cross-rate
//!   local correlation $d\langle W^X, W^Y \rangle_t = \rho_{\mathrm{loc}}(t, z_t)\,dt$,
//!   where $Z_t = X_t / Y_t$ (`EURUSD`) and $z_t = x_t - y_t = \ln(Z_t / F_Z(t))$.
//! - Exact Radon–Nikodym density $\left.\frac{d\mathbb{Q}_2}{d\mathbb{Q}_0}\right|_{\mathcal{F}_t} = e^{y_t}$
//!   links cross-pair valuation under $\mathbb{Q}_2$ to Margrabe exchange payoffs
//!   under $\mathbb{Q}_0$, yielding an explicit Gyöngy local-correlation projection
//!   coupled to a conservative, exact-martingale 2D Hundsdorfer–Verwer ADI
//!   Fokker–Planck PDE.
//! - Provides generic `<T: Real>` (`f64`, `Dual`, `Dual2`, `TapeVar`) forward FP
//!   calibration, backward 2D HV-ADI exotic pricing, closed-form flat-smile
//!   benchmarks (Margrabe, Stulz rainbow, quanto cross, corridor digital),
//!   8-lane `F64x8` / `PhiloxRng` antithetic Monte Carlo with intra-step
//!   Brownian-bridge barrier survival, and 9-pillar 3-pair cross-vega and
//!   correlation-skew sensitivities with `TapeScope::rollback_on_err` throughout.

pub mod calibration;
pub mod exotic_adi;
pub mod mc_and_risk;

pub use calibration::*;
pub use exotic_adi::*;
pub use mc_and_risk::*;

use crate::fx_slv_tarf_adi::{FxVannaVolgaDupireSurface, try_gatheral_dupire_local_vol};
use crate::sabr_fx_smile::{SabrFxDeltaSmileSection, try_sabr_lognormal_vol};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use thiserror::Error;

/// Hundsdorfer–Verwer 2D L-stable ADI splitting parameter $\theta = 1 - \frac{\sqrt{2}}{2}$.
pub const FX_TRIANGLE_HV_THETA: f64 = 1.0 - 0.5 * std::f64::consts::SQRT_2;

/// Default smooth local-correlation ceiling $\rho_{\max} = 0.995$.
pub const FX_TRIANGLE_DEFAULT_RHO_MAX: f64 = 0.995;

/// Hard upper bound on 2D PDE grid cells (`nx * ny`) enforced prior to allocation.
pub const MAX_TRIANGLE_GRID_CELLS: usize = 250_000;

/// Hard upper bound on PDE time steps enforced prior to allocation.
pub const MAX_TRIANGLE_TIME_STEPS: usize = 10_000;

/// Hard upper bound on Monte Carlo paths enforced prior to simulation.
pub const MAX_TRIANGLE_MC_PATHS: usize = 50_000_000;

/// Hard upper bound on Monte Carlo time steps enforced prior to simulation.
pub const MAX_TRIANGLE_MC_STEPS: usize = 10_000;

/// Typed errors returned by the 3-currency FX triangle local-correlation engine.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum FxTriangleError {
    #[error("invalid FX triangle input: {0}")]
    InvalidInput(&'static str),
    #[error("FX triangle local-vol evaluation failed: {0}")]
    LocalVolFailed(&'static str),
    #[error("FX triangle Fokker-Planck calibration failed: {0}")]
    CalibrationFailed(&'static str),
    #[error("FX triangle implied-volatility inversion failed: {0}")]
    ImpliedVolFailed(&'static str),
    #[error("non-finite FX triangle output")]
    NonFiniteOutput,
}

// =============================================================================
// Currency Triangle Discount Curves & Market Specification
// =============================================================================

/// Discount-factor curve for a single currency in the FX triangle ($P_0$, $P_1$, or $P_2$).
#[derive(Clone, Debug, PartialEq)]
pub enum FxTriangleDiscountCurve<T: Real = f64> {
    /// Continuously compounded flat rate: $P(t) = e^{-r t}$.
    FlatRate(T),
    /// Log-linearly interpolated discount factors on strictly increasing `times` with `times[0] == 0.0`.
    DiscountTable { times: Vec<f64>, dfs: Vec<T> },
}

impl<T: Real> FxTriangleDiscountCurve<T> {
    /// Construct a flat continuously compounded discount curve.
    pub fn try_flat(rate: T) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if !rate.all_lanes_finite() {
                return Err(FxTriangleError::InvalidInput(
                    "discount rate must have finite AD lanes",
                ));
            }
            Ok(Self::FlatRate(rate))
        })
    }

    /// Construct a validated log-linear discount-factor table.
    pub fn try_table(times: Vec<f64>, dfs: Vec<T>) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            let curve = Self::DiscountTable { times, dfs };
            curve.validate()?;
            Ok(curve)
        })
    }

    /// Sample any [`YieldTermStructure`] onto strictly increasing `sample_times` (auto-prepending `0.0` if absent).
    pub fn try_from_term_structure(
        curve: &impl YieldTermStructure<T>,
        sample_times: &[f64],
    ) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if sample_times.is_empty()
                || sample_times.iter().any(|t| !t.is_finite() || *t < 0.0)
                || !sample_times.windows(2).all(|w| w[1] > w[0])
            {
                return Err(FxTriangleError::InvalidInput(
                    "sample_times must be non-empty, non-negative, finite, and strictly increasing",
                ));
            }
            let mut times = Vec::with_capacity(sample_times.len() + 1);
            let mut dfs = Vec::with_capacity(sample_times.len() + 1);
            if sample_times[0] > 1e-14 {
                times.push(0.0);
                dfs.push(T::one());
            }
            for &t in sample_times {
                times.push(t);
                dfs.push(if t == 0.0 {
                    T::one()
                } else {
                    curve.discount_factor(t)
                });
            }
            Self::try_table(times, dfs)
        })
    }

    pub fn validate(&self) -> Result<(), FxTriangleError> {
        match self {
            Self::FlatRate(r) => {
                if !r.all_lanes_finite() {
                    return Err(FxTriangleError::InvalidInput("non-finite discount rate"));
                }
                Ok(())
            }
            Self::DiscountTable { times, dfs } => {
                if times.len() < 2 || times.len() != dfs.len() {
                    return Err(FxTriangleError::InvalidInput(
                        "discount table requires at least 2 matching (time, df) entries",
                    ));
                }
                if !times[0].is_finite() || times[0].abs() > 1e-14 {
                    return Err(FxTriangleError::InvalidInput(
                        "discount table must start at time 0.0",
                    ));
                }
                if !times.iter().all(|t| t.is_finite()) || !times.windows(2).all(|w| w[1] > w[0]) {
                    return Err(FxTriangleError::InvalidInput(
                        "discount table times must be finite and strictly increasing",
                    ));
                }
                if dfs.iter().any(|d| !d.all_lanes_finite() || d.val() <= 0.0) {
                    return Err(FxTriangleError::InvalidInput(
                        "discount factors must be finite and strictly positive",
                    ));
                }
                if (dfs[0].val() - 1.0).abs() > 1e-12 {
                    return Err(FxTriangleError::InvalidInput(
                        "discount factor at t = 0 must equal 1.0",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Evaluate discount factor $P(t)$ at $t \ge 0$ via exact exponential or log-linear interpolation.
    pub fn discount_factor(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::one();
        }
        match self {
            Self::FlatRate(r) => (-*r * t).exp(),
            Self::DiscountTable { times, dfs } => {
                let n = times.len();
                if t >= times[n - 1] {
                    let dt = times[n - 1] - times[n - 2];
                    let f_end = -(dfs[n - 1] / dfs[n - 2]).ln() / dt;
                    return dfs[n - 1] * (-f_end * (t - times[n - 1])).exp();
                }
                let hi = times.partition_point(|&ti| ti < t).clamp(1, n - 1);
                let lo = hi - 1;
                let w = (t - times[lo]) / (times[hi] - times[lo]);
                let log_df = dfs[lo].ln() * (1.0 - w) + dfs[hi].ln() * w;
                log_df.exp()
            }
        }
    }

    /// Convert to primal `f64` curve.
    pub fn to_primal(&self) -> FxTriangleDiscountCurve<f64> {
        match self {
            Self::FlatRate(r) => FxTriangleDiscountCurve::FlatRate(r.val()),
            Self::DiscountTable { times, dfs } => FxTriangleDiscountCurve::DiscountTable {
                times: times.clone(),
                dfs: dfs.iter().map(|d| d.val()).collect(),
            },
        }
    }
}

/// 3-currency FX triangle market specification over common domestic numeraire $C_0$,
/// base currency $C_1$, and pivot currency $C_2$.
///
/// Convention:
/// - $X_t = S_{1,0}(t)$ (`EURJPY`: units of $C_0$ per $1\,C_1$),
/// - $Y_t = S_{2,0}(t)$ (`USDJPY`: units of $C_0$ per $1\,C_2$),
/// - $Z_t = S_{1,2}(t) = X_t / Y_t$ (`EURUSD`: units of $C_2$ per $1\,C_1$).
#[derive(Clone, Debug, PartialEq)]
pub struct FxTriangleMarket<T: Real = f64> {
    pub spot_x: T,
    pub spot_y: T,
    pub curve_c0_dom: FxTriangleDiscountCurve<T>,
    pub curve_c1_base: FxTriangleDiscountCurve<T>,
    pub curve_c2_pivot: FxTriangleDiscountCurve<T>,
}

impl<T: Real> FxTriangleMarket<T> {
    /// Construct a validated FX triangle market from flat continuously compounded rates $(r_0, r_1, r_2)$.
    pub fn try_from_flat_rates(
        spot_x: T,
        spot_y: T,
        r0_dom: T,
        r1_base: T,
        r2_pivot: T,
    ) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            let market = Self {
                spot_x,
                spot_y,
                curve_c0_dom: FxTriangleDiscountCurve::try_flat(r0_dom)?,
                curve_c1_base: FxTriangleDiscountCurve::try_flat(r1_base)?,
                curve_c2_pivot: FxTriangleDiscountCurve::try_flat(r2_pivot)?,
            };
            market.validate()?;
            Ok(market)
        })
    }

    /// Construct a validated FX triangle market from explicit discount curves $(P_0, P_1, P_2)$.
    pub fn try_from_curves(
        spot_x: T,
        spot_y: T,
        curve_c0_dom: FxTriangleDiscountCurve<T>,
        curve_c1_base: FxTriangleDiscountCurve<T>,
        curve_c2_pivot: FxTriangleDiscountCurve<T>,
    ) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            let market = Self {
                spot_x,
                spot_y,
                curve_c0_dom,
                curve_c1_base,
                curve_c2_pivot,
            };
            market.validate()?;
            Ok(market)
        })
    }

    /// Construct from three [`YieldTermStructure`] curves sampled on `knot_times`.
    pub fn try_from_yield_curves(
        spot_x: T,
        spot_y: T,
        p0_dom: &impl YieldTermStructure<T>,
        p1_base: &impl YieldTermStructure<T>,
        p2_pivot: &impl YieldTermStructure<T>,
        knot_times: &[f64],
    ) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            Self::try_from_curves(
                spot_x,
                spot_y,
                FxTriangleDiscountCurve::try_from_term_structure(p0_dom, knot_times)?,
                FxTriangleDiscountCurve::try_from_term_structure(p1_base, knot_times)?,
                FxTriangleDiscountCurve::try_from_term_structure(p2_pivot, knot_times)?,
            )
        })
    }

    pub fn validate(&self) -> Result<(), FxTriangleError> {
        if !self.spot_x.all_lanes_finite()
            || !self.spot_y.all_lanes_finite()
            || self.spot_x.val() <= 0.0
            || self.spot_y.val() <= 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "triangle FX spots spot_x and spot_y must be finite and strictly positive",
            ));
        }
        self.curve_c0_dom.validate()?;
        self.curve_c1_base.validate()?;
        self.curve_c2_pivot.validate()?;
        Ok(())
    }

    /// No-arbitrage cross spot $Z_0 = X_0 / Y_0$.
    #[inline]
    pub fn spot_z(&self) -> T {
        self.spot_x / self.spot_y
    }

    /// Domestic discount factor $P_0(t)$.
    #[inline]
    pub fn df_c0(&self, t: f64) -> T {
        self.curve_c0_dom.discount_factor(t)
    }

    /// Base currency discount factor $P_1(t)$.
    #[inline]
    pub fn df_c1(&self, t: f64) -> T {
        self.curve_c1_base.discount_factor(t)
    }

    /// Pivot currency discount factor $P_2(t)$.
    #[inline]
    pub fn df_c2(&self, t: f64) -> T {
        self.curve_c2_pivot.discount_factor(t)
    }

    /// Forward exchange rate $F_X(t) = X_0 P_1(t) / P_0(t)$.
    #[inline]
    pub fn forward_x(&self, t: f64) -> T {
        self.spot_x * (self.df_c1(t) / self.df_c0(t))
    }

    /// Forward exchange rate $F_Y(t) = Y_0 P_2(t) / P_0(t)$.
    #[inline]
    pub fn forward_y(&self, t: f64) -> T {
        self.spot_y * (self.df_c2(t) / self.df_c0(t))
    }

    /// Exact cross forward rate $F_Z(t) = F_X(t) / F_Y(t) = Z_0 P_1(t) / P_2(t)$.
    #[inline]
    pub fn forward_z(&self, t: f64) -> T {
        self.spot_z() * (self.df_c1(t) / self.df_c2(t))
    }

    /// Extract primal `f64` market.
    pub fn to_primal(&self) -> FxTriangleMarket<f64> {
        FxTriangleMarket {
            spot_x: self.spot_x.val(),
            spot_y: self.spot_y.val(),
            curve_c0_dom: self.curve_c0_dom.to_primal(),
            curve_c1_base: self.curve_c1_base.to_primal(),
            curve_c2_pivot: self.curve_c2_pivot.to_primal(),
        }
    }
}

// =============================================================================
// Local-Volatility Surface Trait & Adapters (VV Dupire, SABR Dupire, Flat, Custom)
// =============================================================================

/// Generic `<T: Real>` Dupire local-volatility oracle $\tilde\sigma(t, x)$ in
/// centered log-forward coordinates $x = \ln(S / F(t))$.
pub trait FxTriangleLocalVol<T: Real> {
    /// Evaluate Dupire local volatility at time `t >= 0`, log-forward moneyness `x = ln(S / F(t))`,
    /// and pair forward `forward = F(t)`.
    fn local_vol_at_log_forward(
        &self,
        t: f64,
        log_forward: T,
        forward: T,
    ) -> Result<T, FxTriangleError>;
}

/// Constant flat local-volatility surface $\tilde\sigma(t, x) \equiv \sigma$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantFxLocalVol<T: Real = f64> {
    pub vol: T,
}

impl<T: Real> ConstantFxLocalVol<T> {
    pub fn try_new(vol: T) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if !vol.all_lanes_finite() || vol.val() <= 0.0 {
                return Err(FxTriangleError::InvalidInput(
                    "constant local vol must be finite and strictly positive",
                ));
            }
            Ok(Self { vol })
        })
    }
}

impl<T: Real> FxTriangleLocalVol<T> for ConstantFxLocalVol<T> {
    fn local_vol_at_log_forward(
        &self,
        t: f64,
        log_forward: T,
        forward: T,
    ) -> Result<T, FxTriangleError> {
        if !t.is_finite()
            || t < 0.0
            || !log_forward.all_lanes_finite()
            || !forward.all_lanes_finite()
            || forward.val() <= 0.0
            || !self.vol.all_lanes_finite()
            || self.vol.val() <= 0.0
        {
            return Err(FxTriangleError::LocalVolFailed(
                "invalid arguments for constant local vol",
            ));
        }
        Ok(self.vol)
    }
}

impl<T: Real, F> FxTriangleLocalVol<T> for F
where
    F: Fn(f64, T, T) -> Result<T, FxTriangleError>,
{
    fn local_vol_at_log_forward(
        &self,
        t: f64,
        log_forward: T,
        forward: T,
    ) -> Result<T, FxTriangleError> {
        self(t, log_forward, forward)
    }
}

impl<T: Real> FxTriangleLocalVol<T> for FxVannaVolgaDupireSurface<T> {
    fn local_vol_at_log_forward(
        &self,
        t: f64,
        log_forward: T,
        forward: T,
    ) -> Result<T, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !log_forward.all_lanes_finite()
                || !forward.all_lanes_finite()
                || forward.val() <= 0.0
            {
                return Err(FxTriangleError::LocalVolFailed(
                    "invalid arguments for Vanna-Volga Dupire surface",
                ));
            }
            let t_eff = t.max(1e-3);
            let self_fwd = self.spot * ((self.r_dom - self.r_for) * t_eff).exp();
            let spot_level = self_fwd * log_forward.exp();
            self.dupire_local_vol(t_eff, spot_level)
                .map_err(|_| FxTriangleError::LocalVolFailed("Vanna-Volga Dupire query failed"))
        })
    }
}

/// Evaluate smooth $C^2$ wing-damped SABR lognormal implied volatility on `[2.2, 3.2] * sig * sqrt(t)`.
fn sabr_section_damped_iv<T: Real>(
    section: &SabrFxDeltaSmileSection<T>,
    t: f64,
    y: T,
) -> Result<T, FxTriangleError> {
    let fwd_t = section.spot * ((section.r_dom - section.r_for) * t).exp();
    let atm_vol = try_sabr_lognormal_vol(fwd_t, fwd_t, T::from_f64(t), &section.params)
        .map_err(|_| FxTriangleError::LocalVolFailed("SABR ATM vol query failed"))?;
    let sig_st = atm_vol * t.sqrt();
    let (y_in, y_cap) = (sig_st * 2.2, sig_st * 3.2);
    let abs_y = y.abs();
    let y_eff = if abs_y.val() <= y_in.val() {
        y
    } else {
        let span = (y_cap - y_in).max_val(T::from_f64(1e-6));
        let mag = y_in + span * ((abs_y - y_in) / span).tanh();
        if y.val() >= 0.0 { mag } else { -mag }
    };
    let vol = try_sabr_lognormal_vol(fwd_t * y_eff.exp(), fwd_t, T::from_f64(t), &section.params)
        .map_err(|_| FxTriangleError::LocalVolFailed("SABR wing vol query failed"))?
        .max_val(T::from_f64(1e-4));
    Ok(vol)
}

/// Evaluate Gatheral Dupire local volatility by centered finite differences of an implied-vol oracle `eval_iv(t, y)`.
fn gatheral_fd_dupire_local_vol<T: Real>(
    t: f64,
    log_forward: T,
    eval_iv: impl Fn(f64, T) -> Result<T, FxTriangleError>,
) -> Result<T, FxTriangleError> {
    let t_eff = t.max(1e-3);
    let iv0 = eval_iv(t_eff, log_forward)?;
    let dy = (0.04 * iv0.val() * t_eff.sqrt()).clamp(5e-3, 0.08);
    let w0 = iv0 * iv0 * t_eff;
    let ivp = eval_iv(t_eff, log_forward + dy)?;
    let ivm = eval_iv(t_eff, log_forward - dy)?;
    let wp = ivp * ivp * t_eff;
    let wm = ivm * ivm * t_eff;
    let dw_dy = (wp - wm) / (2.0 * dy);
    let d2w_dy2 = (wp - w0 * 2.0 + wm) / (dy * dy);
    let dt = (0.2 * t_eff).min(5e-3);
    let dw_dt = if t_eff > 1.5e-3 {
        let iv_tp = eval_iv(t_eff + dt, log_forward)?;
        let iv_tm = eval_iv(t_eff - dt, log_forward)?;
        (iv_tp * iv_tp * (t_eff + dt) - iv_tm * iv_tm * (t_eff - dt)) / (2.0 * dt)
    } else {
        let iv_tp = eval_iv(t_eff + dt, log_forward)?;
        (iv_tp * iv_tp * (t_eff + dt) - w0) / dt
    };
    try_gatheral_dupire_local_vol(t_eff, log_forward, w0, dw_dt, dw_dy, d2w_dy2)
        .map_err(|_| FxTriangleError::LocalVolFailed("Gatheral SABR Dupire failed"))
}

/// Smooth $C^2$ wing-damped Gatheral Dupire local-vol evaluation for a [`SabrFxDeltaSmileSection`].
fn sabr_section_dupire_at_log_forward<T: Real>(
    section: &SabrFxDeltaSmileSection<T>,
    t: f64,
    log_forward: T,
) -> Result<T, FxTriangleError> {
    if !t.is_finite() || t < 0.0 || !log_forward.all_lanes_finite() {
        return Err(FxTriangleError::LocalVolFailed(
            "invalid arguments for SABR Dupire surface",
        ));
    }
    gatheral_fd_dupire_local_vol(t, log_forward, |tt, y| {
        sabr_section_damped_iv(section, tt, y)
    })
}

impl<T: Real> FxTriangleLocalVol<T> for SabrFxDeltaSmileSection<T> {
    fn local_vol_at_log_forward(
        &self,
        t: f64,
        log_forward: T,
        forward: T,
    ) -> Result<T, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if !forward.all_lanes_finite() || forward.val() <= 0.0 {
                return Err(FxTriangleError::LocalVolFailed(
                    "forward must be finite and positive",
                ));
            }
            sabr_section_dupire_at_log_forward(self, t, log_forward)
        })
    }
}

/// Multi-tenor SABR Dupire local-volatility surface wrapping one or more
/// [`SabrFxDeltaSmileSection`] slices ordered by strictly increasing expiry.
#[derive(Clone, Debug)]
pub struct SabrFxDupireSurface<T: Real = f64> {
    sections: Vec<SabrFxDeltaSmileSection<T>>,
}

impl<T: Real> SabrFxDupireSurface<T> {
    pub fn try_from_section(section: SabrFxDeltaSmileSection<T>) -> Result<Self, FxTriangleError> {
        Self::try_from_sections(vec![section])
    }

    pub fn try_from_sections(
        sections: Vec<SabrFxDeltaSmileSection<T>>,
    ) -> Result<Self, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if sections.is_empty() {
                return Err(FxTriangleError::InvalidInput(
                    "SabrFxDupireSurface requires at least one SABR smile section",
                ));
            }
            for (idx, s) in sections.iter().enumerate() {
                if ![s.spot, s.r_dom, s.r_for, s.expiry]
                    .iter()
                    .all(|v| v.all_lanes_finite())
                    || s.spot.val() <= 0.0
                    || s.expiry.val() <= 0.0
                    || s.params.validate().is_err()
                {
                    return Err(FxTriangleError::InvalidInput(
                        "invalid SABR FX smile section in SabrFxDupireSurface",
                    ));
                }
                if idx > 0 && s.expiry.val() <= sections[idx - 1].expiry.val() {
                    return Err(FxTriangleError::InvalidInput(
                        "SABR smile sections must have strictly increasing expiries",
                    ));
                }
            }
            Ok(Self { sections })
        })
    }

    /// Total variance $w(t, y) = t\,\sigma_{\mathrm{impl}}^2(t, y)$ linearly interpolated
    /// across section expiries in log-moneyness $y = \ln(K / F(t))$.
    pub fn implied_vol_at_log_forward(&self, t: f64, y: T) -> Result<T, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !y.all_lanes_finite() {
                return Err(FxTriangleError::InvalidInput(
                    "invalid (t, y) for SabrFxDupireSurface",
                ));
            }
            let t_eff = t.max(1e-3);
            let m = self.sections.len();
            if m == 1 || t_eff <= self.sections[0].expiry.val() {
                return sabr_section_damped_iv(&self.sections[0], t_eff, y);
            }
            if t_eff >= self.sections[m - 1].expiry.val() {
                return sabr_section_damped_iv(&self.sections[m - 1], t_eff, y);
            }
            let hi = self
                .sections
                .partition_point(|s| s.expiry.val() < t_eff)
                .clamp(1, m - 1);
            let (s0, s1) = (&self.sections[hi - 1], &self.sections[hi]);
            let (t0, t1) = (s0.expiry.val(), s1.expiry.val());
            let alpha = (t_eff - t0) / (t1 - t0);
            let v0 = sabr_section_damped_iv(s0, t0, y)?;
            let v1 = sabr_section_damped_iv(s1, t1, y)?;
            let w = v0 * v0 * t0 + (v1 * v1 * t1 - v0 * v0 * t0) * alpha;
            if w.val() <= 0.0 || !w.all_lanes_finite() {
                return Err(FxTriangleError::LocalVolFailed(
                    "negative interpolated SABR total variance",
                ));
            }
            Ok((w / t_eff).sqrt())
        })
    }
}

impl<T: Real> FxTriangleLocalVol<T> for SabrFxDupireSurface<T> {
    fn local_vol_at_log_forward(
        &self,
        t: f64,
        log_forward: T,
        forward: T,
    ) -> Result<T, FxTriangleError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !log_forward.all_lanes_finite()
                || !forward.all_lanes_finite()
                || forward.val() <= 0.0
            {
                return Err(FxTriangleError::LocalVolFailed(
                    "invalid arguments for SabrFxDupireSurface",
                ));
            }
            if self.sections.len() == 1 {
                return sabr_section_dupire_at_log_forward(&self.sections[0], t, log_forward);
            }
            gatheral_fd_dupire_local_vol(t, log_forward, |tt, y| {
                self.implied_vol_at_log_forward(tt, y)
            })
        })
    }
}

// =============================================================================
// Shared Numerical Primitives: C^2 Clamp, Grids, Operators & 2D HV-ADI Solver
// =============================================================================

/// Exact $C^2$ correlation clamp mapping $\mathbb{R} \to (-\rho_{\max}, \rho_{\max})$:
/// exact identity on $[-a, a]$ where $a = \rho_{\max} - \delta$ ($\delta = \min(0.04, 0.1\,\rho_{\max})$),
/// and smooth $\tanh$ saturation for $|r| > a$ with continuous value, 1st, and 2nd derivatives at $\pm a$.
///
/// If `rho_max` is non-finite or non-positive (or underflows `delta`), returns `(0, rho_raw != 0)`.
#[inline]
pub fn smooth_clamp_correlation<T: Real>(rho_raw: T, rho_max: f64) -> (T, bool) {
    let delta = 0.04_f64.min(0.1 * rho_max);
    if !(rho_max.is_finite() && rho_max > 0.0 && delta > 0.0) {
        return (T::zero(), rho_raw.val() != 0.0);
    }
    let inner = rho_max - delta;
    let rv = rho_raw.val();
    if rv > inner {
        let u = (rho_raw - inner) / delta;
        (T::from_f64(inner) + u.tanh() * delta, true)
    } else if rv < -inner {
        let u = (-rho_raw - inner) / delta;
        (-(T::from_f64(inner) + u.tanh() * delta), true)
    } else {
        (rho_raw, false)
    }
}

/// Checked cell/step allocation guard rejecting oversized or overflowing grids prior to allocation.
pub(crate) fn checked_grid_cells<T>(
    nx: usize,
    ny: usize,
    max_cells: usize,
) -> Result<usize, FxTriangleError> {
    let total = nx
        .checked_mul(ny)
        .ok_or(FxTriangleError::InvalidInput("2D grid dimensions overflow"))?;
    if total == 0 || total > max_cells {
        return Err(FxTriangleError::InvalidInput(
            "2D grid cell count exceeds MAX_TRIANGLE_GRID_CELLS",
        ));
    }
    std::alloc::Layout::array::<T>(total).map_err(|_| {
        FxTriangleError::InvalidInput("2D grid dimensions exceed memory layout limits")
    })?;
    Ok(total)
}

/// Symmetric Sinh grid in `[-half_width, +half_width]` with exact `0.0` center when `n` is odd.
pub(crate) fn symmetric_sinh_grid(n: usize, half_width: f64, scale: f64) -> Vec<f64> {
    let c = scale.max(1e-4 * half_width);
    let xi_max = (half_width / c).asinh();
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let s = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
        let x = if 2 * i == n - 1 {
            0.0
        } else {
            c * (s * xi_max).sinh()
        };
        nodes.push(x);
    }
    nodes[0] = -half_width;
    nodes[n - 1] = half_width;
    nodes
}

/// Asymmetric Sinh grid on `[x_min, x_max]` concentrated around `focus`.
pub(crate) fn asymmetric_sinh_grid(
    n: usize,
    x_min: f64,
    x_max: f64,
    focus: f64,
    scale: f64,
) -> Vec<f64> {
    let c = scale.max(1e-4 * (x_max - x_min));
    let f = focus.clamp(x_min, x_max);
    let xi_lo = ((x_min - f) / c).asinh();
    let xi_hi = ((x_max - f) / c).asinh();
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let alpha = i as f64 / (n - 1) as f64;
        let xi = xi_lo + alpha * (xi_hi - xi_lo);
        nodes.push(f + c * xi.sinh());
    }
    nodes[0] = x_min;
    nodes[n - 1] = x_max;
    nodes
}

/// Dual finite-volume cell widths on a strictly increasing 1D node grid.
pub(crate) fn dual_cell_widths(nodes: &[f64]) -> Vec<f64> {
    let n = nodes.len();
    let mut widths = vec![0.0; n];
    if n < 2 {
        if n == 1 {
            widths[0] = 1.0;
        }
        return widths;
    }
    widths[0] = 0.5 * (nodes[1] - nodes[0]);
    for i in 1..n - 1 {
        widths[i] = 0.5 * (nodes[i + 1] - nodes[i - 1]);
    }
    widths[n - 1] = 0.5 * (nodes[n - 1] - nodes[n - 2]);
    widths
}

/// Smooth $(e^a - 1) / a$ without cancellation near $a = 0$.
#[inline]
pub(crate) fn expm1_over_x<T: Real>(a: T) -> T {
    if a.val().abs() < 1e-4 {
        let a2 = a * a;
        T::one() + a * 0.5 + a2 / 6.0 + (a2 * a) / 24.0 + (a2 * a2) / 120.0
    } else {
        a.exp_m1() / a
    }
}

/// Precomputed 2nd-order central 1st-derivative stencil weights $(\alpha_i^-, \alpha_i^0, \alpha_i^+)$
/// on a nonuniform 1D grid (zero on boundary nodes `0` and `n - 1`).
pub(crate) fn central_first_deriv_weights(nodes: &[f64]) -> Vec<[f64; 3]> {
    let n = nodes.len();
    let mut w = vec![[0.0; 3]; n];
    for i in 1..n.saturating_sub(1) {
        let hm = nodes[i] - nodes[i - 1];
        let hp = nodes[i + 1] - nodes[i];
        let sum = hm + hp;
        w[i] = [-hp / (hm * sum), (hp - hm) / (hm * hp), hm / (hp * sum)];
    }
    w
}

/// Exact martingale-preserving 1D backward diffusion weights $(c_i^-, c_i^+)$ for
/// $L u = -\frac{1}{2} D u' + \frac{1}{2} D u''$ satisfying $(L \mathbf{1})_i = 0$,
/// $(L e^x)_i = 0$ identically, $O(h^2)$ spatial accuracy, and unconditional $c_i^\pm \ge 0$.
#[inline]
pub(crate) fn martingale_backward_stencil<T: Real>(h_minus: f64, h_plus: f64, diff: T) -> (T, T) {
    let wm = h_plus.exp_m1();
    let wp = -(-h_minus).exp_m1();
    let den = h_minus * h_minus * wm + h_plus * h_plus * wp;
    let inv_den = 1.0 / den;
    (diff * (wm * inv_den), diff * (wp * inv_den))
}

/// Exponentially fitted M-matrix 1D backward stencil $(c_i^-, c_i^+)$ for general
/// convection-diffusion $L u = \mu u' + \frac{1}{2} D u''$ on nonuniform grids.
/// Reduces identically to [`martingale_backward_stencil`] when $\mu = -\frac{1}{2} D$.
#[inline]
pub(crate) fn exp_fitted_backward_stencil<T: Real>(
    h_minus: f64,
    h_plus: f64,
    drift: T,
    diff: T,
) -> (T, T) {
    let dv = diff.val();
    let h_max = h_minus.max(h_plus);
    if dv <= 1e-18 * (drift.val().abs() * h_max).max(1.0) {
        return if drift.val() >= 0.0 {
            (T::zero(), drift / h_plus)
        } else {
            (-drift / h_minus, T::zero())
        };
    }
    let lambda = -(drift * 2.0) / diff;
    let pe = lambda.val() * h_max;
    if pe > 40.0 {
        return (-drift / h_minus, T::zero());
    }
    if pe < -40.0 {
        return (T::zero(), drift / h_plus);
    }
    let wm = expm1_over_x(lambda * h_plus) * h_plus;
    let wp = expm1_over_x(-lambda * h_minus) * h_minus;
    let den = wm * (h_minus * h_minus) + wp * (h_plus * h_plus);
    (diff * wm / den, diff * wp / den)
}

#[derive(Clone, Debug)]
pub(crate) struct TridiagOp1D<T: Real> {
    pub(crate) lower: Vec<T>,
    pub(crate) diag: Vec<T>,
    pub(crate) upper: Vec<T>,
}

impl<T: Real> TridiagOp1D<T> {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            lower: vec![T::zero(); n],
            diag: vec![T::zero(); n],
            upper: vec![T::zero(); n],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.lower.fill(T::zero());
        self.diag.fill(T::zero());
        self.upper.fill(T::zero());
    }

    pub(crate) fn apply_into(&self, u: &[T], out: &mut [T]) {
        let n = self.diag.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out[0] = self.diag[0] * u[0];
            return;
        }
        out[0] = self.diag[0] * u[0] + self.upper[0] * u[1];
        for i in 1..n - 1 {
            out[i] = self.lower[i] * u[i - 1] + self.diag[i] * u[i] + self.upper[i] * u[i + 1];
        }
        out[n - 1] = self.lower[n - 1] * u[n - 2] + self.diag[n - 1] * u[n - 1];
    }

    /// Solve $(I - s A) x = \mathrm{rhs}$ via Thomas elimination.
    pub(crate) fn solve_implicit(&self, rhs: &[T], s: f64, out: &mut [T], c_scratch: &mut [T]) {
        let n = self.diag.len();
        if n == 0 {
            return;
        }
        let d0 = T::one() - self.diag[0] * s;
        c_scratch[0] = if n > 1 {
            (-self.upper[0] * s) / d0
        } else {
            T::zero()
        };
        out[0] = rhs[0] / d0;
        for i in 1..n {
            let a_i = -self.lower[i] * s;
            let b_i = T::one() - self.diag[i] * s;
            let c_i = if i + 1 < n {
                -self.upper[i] * s
            } else {
                T::zero()
            };
            let den = b_i - a_i * c_scratch[i - 1];
            c_scratch[i] = c_i / den;
            out[i] = (rhs[i] - a_i * out[i - 1]) / den;
        }
        for i in (0..n.saturating_sub(1)).rev() {
            out[i] -= c_scratch[i] * out[i + 1];
        }
    }
}

pub(crate) trait AdiOps2D<T: Real> {
    fn apply(&mut self, is_corr: bool, u: &[T], a0: &mut [T], a1: &mut [T], a2: &mut [T]);
    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64);
    fn sweep_2(&mut self, rhs: &[T], out: &mut [T], s: f64);
}

/// Reusable workspace for 2D Douglas (Rannacher) / Hundsdorfer–Verwer ADI steps.
pub(crate) struct AdiWorkspace2D<T: Real> {
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    a0_y2: Vec<T>,
    a1_y2: Vec<T>,
    a2_y2: Vec<T>,
    y0: Vec<T>,
    tmp: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
}

impl<T: Real> AdiWorkspace2D<T> {
    pub(crate) fn new(n2: usize) -> Self {
        Self {
            a0: vec![T::zero(); n2],
            a1: vec![T::zero(); n2],
            a2: vec![T::zero(); n2],
            a0_y2: vec![T::zero(); n2],
            a1_y2: vec![T::zero(); n2],
            a2_y2: vec![T::zero(); n2],
            y0: vec![T::zero(); n2],
            tmp: vec![T::zero(); n2],
            y1: vec![T::zero(); n2],
            y2: vec![T::zero(); n2],
        }
    }

    fn predictor(&mut self, u: &[T], h: f64, th_h: f64, ops: &mut impl AdiOps2D<T>) {
        ops.apply(false, u, &mut self.a0, &mut self.a1, &mut self.a2);
        for k in 0..u.len() {
            self.y0[k] = u[k] + (self.a0[k] + self.a1[k] + self.a2[k]) * h;
            self.tmp[k] = self.y0[k] - self.a1[k] * th_h;
        }
        ops.sweep_1(&self.tmp, &mut self.y1, th_h);
        for k in 0..u.len() {
            self.tmp[k] = self.y1[k] - self.a2[k] * th_h;
        }
        ops.sweep_2(&self.tmp, &mut self.y2, th_h);
    }

    fn corrector(
        &mut self,
        u_out: &mut [T],
        h: f64,
        th_h: f64,
        is_rannacher: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        if is_rannacher {
            u_out.copy_from_slice(&self.y2);
            return;
        }
        ops.apply(
            true,
            &self.y2,
            &mut self.a0_y2,
            &mut self.a1_y2,
            &mut self.a2_y2,
        );
        for k in 0..u_out.len() {
            let dl = (self.a0_y2[k] - self.a0[k])
                + (self.a1_y2[k] - self.a1[k])
                + (self.a2_y2[k] - self.a2[k]);
            self.tmp[k] = self.y0[k] + dl * (0.5 * h) - self.a1_y2[k] * th_h;
        }
        ops.sweep_1(&self.tmp, &mut self.y1, th_h);
        for k in 0..u_out.len() {
            self.tmp[k] = self.y1[k] - self.a2_y2[k] * th_h;
        }
        ops.sweep_2(&self.tmp, u_out, th_h);
    }

    pub(crate) fn step_into(
        &mut self,
        u_in: &[T],
        u_out: &mut [T],
        h: f64,
        theta: f64,
        is_rannacher: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        let th_h = if is_rannacher { h } else { theta * h };
        self.predictor(u_in, h, th_h, ops);
        self.corrector(u_out, h, th_h, is_rannacher, ops);
    }

    pub(crate) fn step_in_place(
        &mut self,
        u: &mut [T],
        h: f64,
        theta: f64,
        is_rannacher: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        let th_h = if is_rannacher { h } else { theta * h };
        self.predictor(u, h, th_h, ops);
        self.corrector(u, h, th_h, is_rannacher, ops);
    }
}

/// Build strictly increasing time knots `(time, is_obs)` spanning `[0.0, expiry]`, tagging
/// discrete barrier observation dates prior to sorting and deduplicating via `last.1 |= is_obs`.
pub(crate) fn build_time_knots(
    expiry: f64,
    base_steps: usize,
    discrete_times: &[f64],
) -> Vec<(f64, bool)> {
    let mut raw = Vec::with_capacity(base_steps + discrete_times.len() + 2);
    raw.push((0.0, false));
    for m in 1..base_steps {
        raw.push((expiry * (m as f64 / base_steps as f64), false));
    }
    for &td in discrete_times {
        raw.push((td.min(expiry), true));
    }
    raw.push((expiry, false));
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));

    let tol = 1e-12 * expiry;
    let mut unique: Vec<(f64, bool)> = Vec::with_capacity(raw.len());
    for (t, is_obs) in raw {
        if let Some(last) = unique.last_mut()
            && t - last.0 <= tol
        {
            last.1 |= is_obs;
        } else {
            unique.push((t, is_obs));
        }
    }
    if let Some(first) = unique.first_mut() {
        first.0 = 0.0;
    }
    if let Some(last) = unique.last_mut() {
        last.0 = expiry;
    }
    unique
}

/// Linear interpolation index and weight on a strictly increasing 1D `f64` grid with flat clamping.
#[inline]
pub(crate) fn linear_bracket(nodes: &[f64], x: f64) -> (usize, f64) {
    let n = nodes.len();
    if n <= 1 || x <= nodes[0] {
        return (0, 0.0);
    }
    if x >= nodes[n - 1] {
        return (n - 2, 1.0);
    }
    let hi = nodes.partition_point(|&nd| nd < x).clamp(1, n - 1);
    let lo = hi - 1;
    let w = (x - nodes[lo]) / (nodes[hi] - nodes[lo]);
    (lo, w)
}

/// Linear interpolation index and live `<T: Real>` weight on a strictly increasing 1D `f64` grid with flat clamping.
#[inline]
pub(crate) fn linear_bracket_real<T: Real>(nodes: &[f64], x: T) -> (usize, T) {
    let n = nodes.len();
    let xv = x.val();
    if n <= 1 || xv <= nodes[0] {
        return (0, T::zero());
    }
    if xv >= nodes[n - 1] {
        return (n - 2, T::one());
    }
    let hi = nodes.partition_point(|&nd| nd < xv).clamp(1, n - 1);
    let lo = hi - 1;
    (lo, (x - nodes[lo]) / (nodes[hi] - nodes[lo]))
}

/// Checked `<T: Real>` Black-76 implied volatility inversion lifted through [`ql_ad::try_ift_lift_1d`].
pub fn try_implied_black_vol_ift<T: Real>(
    forward: T,
    strike: T,
    expiry: f64,
    undiscounted_price: T,
    is_call: bool,
) -> Result<T, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![forward, strike, undiscounted_price]
                .iter()
                .all(|v| v.all_lanes_finite())
            || forward.val() <= 0.0
            || strike.val() <= 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid inputs for Black-76 implied volatility inversion",
            ));
        }
        let (f0, k0, p0) = (forward.val(), strike.val(), undiscounted_price.val());
        let intrinsic = if is_call {
            (f0 - k0).max(0.0)
        } else {
            (k0 - f0).max(0.0)
        };
        let upper = if is_call { f0 } else { k0 };
        if p0 <= intrinsic + 1e-15 * upper || p0 >= upper * (1.0 - 1e-15) {
            return Err(FxTriangleError::ImpliedVolFailed(
                "option price violates Black-76 no-arbitrage bounds",
            ));
        }
        let mut sigma = ql_vol::implied_black_vol(f0, k0, expiry, p0, is_call)
            .map_err(|_| FxTriangleError::ImpliedVolFailed("primal Black-76 inversion failed"))?;
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(FxTriangleError::ImpliedVolFailed(
                "non-positive primal Black-76 implied volatility",
            ));
        }
        // Two safeguarded Newton polish iterations for machine-precision primal root.
        let sq = expiry.sqrt();
        let rel_spread = (f0 - k0) / k0;
        let use_ln_1p = rel_spread.abs() <= 1e-4;
        let log_fk = if use_ln_1p {
            rel_spread.ln_1p()
        } else {
            (f0 / k0).ln()
        };
        let vega_floor = 1e-14 * f0 * sq;
        for _ in 0..2 {
            let err = ql_vol::black76_undiscounted(f0, k0, sigma, expiry, is_call) - p0;
            let d1 = (log_fk + 0.5 * sigma * sigma * expiry) / (sigma * sq);
            let vega = f0 * d1.norm_pdf() * sq;
            if vega <= vega_floor {
                break;
            }
            let next = sigma - err / vega;
            if next.is_finite() && next > 0.0 {
                let next_err =
                    (ql_vol::black76_undiscounted(f0, k0, next, expiry, is_call) - p0).abs();
                if next_err <= err.abs() {
                    sigma = next;
                }
            }
        }
        let final_err = (ql_vol::black76_undiscounted(f0, k0, sigma, expiry, is_call) - p0).abs();
        if !final_err.is_finite() || final_err > 1e-8 * upper {
            return Err(FxTriangleError::ImpliedVolFailed(
                "Black-76 implied volatility residual exceeds tolerance",
            ));
        }
        let s = T::from_f64(sigma);
        let t_real = T::from_f64(expiry);
        let sq_real = t_real.sqrt();
        let log_fk_real = if use_ln_1p {
            ((forward - strike) / strike).ln_1p()
        } else {
            (forward / strike).ln()
        };
        let d1 = (log_fk_real + s * s * t_real * 0.5) / (s * sq_real);
        let d2 = d1 - s * sq_real;
        let vega = forward * d1.norm_pdf() * sq_real;
        if !vega.all_lanes_finite() || vega.val() <= vega_floor {
            return Err(FxTriangleError::ImpliedVolFailed(
                "near-zero Black-76 vega prevents stable IFT lift",
            ));
        }
        let volga = (vega * d1 * d2 / s).val();
        let lifted = ql_ad::try_ift_lift_1d(
            sigma,
            |v| {
                ql_vol::black76_undiscounted(forward, strike, v, t_real, is_call)
                    - undiscounted_price
            },
            vega,
            volga,
        )
        .map_err(|_| FxTriangleError::ImpliedVolFailed("IFT lift failed for implied vol"))?;
        if !lifted.all_lanes_finite() || lifted.val() <= 0.0 {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(lifted)
    })
}
