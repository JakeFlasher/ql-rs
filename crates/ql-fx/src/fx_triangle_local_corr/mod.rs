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

pub(crate) use crate::fx_slv_tarf_adi::{AdiOps2D, AdiWorkspace2D, TridiagOp1D, dual_cell_widths};
use crate::fx_slv_tarf_adi::{
    FxSlvAdiError, FxVannaVolgaDupireSurface, checked_grid_cells as slv_checked_grid_cells,
    gatheral_fd_dupire_with_w0,
};
use crate::sabr_fx_smile::{SabrFxDeltaSmileSection, SabrFxSmileParams, try_sabr_lognormal_vol};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::scaled_math::log_ratio;
use thiserror::Error;

/// Modified Hundsdorfer ADI splitting parameter $\theta = 1 - \frac{\sqrt{2}}{2}$.
pub const FX_TRIANGLE_HV_THETA: f64 = 1.0 - 0.5 * std::f64::consts::SQRT_2;

/// Default smooth local-correlation ceiling $\rho_{\max} = 0.995$.
pub const FX_TRIANGLE_DEFAULT_RHO_MAX: f64 = 0.995;

const MIN_FIXED_HALF_WIDTH: f64 = 0.05;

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
            if sample_times[0] > 0. {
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
                if times[0] != 0. {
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
                if dfs[0].val() != 1. {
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
                let hi = times.partition_point(|&ti| ti < t).clamp(1, n - 1);
                if t == times[hi] {
                    return dfs[hi];
                }
                if t > times[hi] {
                    let dt = times[hi] - times[hi - 1];
                    let change = ql_math::scaled_math::mul_ratio(
                        log_ratio(dfs[hi], dfs[hi - 1]),
                        T::from_f64(t - times[hi]),
                        T::from_f64(dt),
                    );
                    return if change.val().abs() < 0.5 {
                        dfs[hi] * change.exp()
                    } else {
                        (dfs[hi].ln() + change).exp()
                    };
                }
                let lo = hi - 1;
                let w = (t - times[lo]) / (times[hi] - times[lo]);
                let log_df = dfs[lo].ln() * (1.0 - w) + dfs[hi].ln() * w;
                log_df.exp()
            }
        }
    }

    fn large_flat_carry(&self, foreign: &Self, t: f64) -> Option<T> {
        if let (Self::FlatRate(rd), Self::FlatRate(rf)) = (self, foreign)
            && rd.val().abs().max(rf.val().abs()) * t > 700.
        {
            // Equal large rates cancel before either discount factor underflows.
            Some(if (rd.val() - rf.val()).is_finite() {
                (*rd - *rf) * t
            } else {
                *rd * t - *rf * t
            })
        } else {
            None
        }
    }

    fn forward(&self, spot: T, foreign: &Self, t: f64) -> T {
        if let Some(carry) = self.large_flat_carry(foreign, t) {
            return if carry.val().abs() < 700. {
                spot * carry.exp()
            } else {
                (spot.ln() + carry).exp()
            };
        }
        crate::fx_forward_rate(spot, self.discount_factor(t), foreign.discount_factor(t))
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
        self.curve_c0_dom
            .forward(self.spot_x, &self.curve_c1_base, t)
    }

    /// Forward exchange rate $F_Y(t) = Y_0 P_2(t) / P_0(t)$.
    #[inline]
    pub fn forward_y(&self, t: f64) -> T {
        self.curve_c0_dom
            .forward(self.spot_y, &self.curve_c2_pivot, t)
    }

    /// Exact cross forward rate $F_Z(t) = F_X(t) / F_Y(t) = Z_0 P_1(t) / P_2(t)$.
    #[inline]
    pub fn forward_z(&self, t: f64) -> T {
        if (self.spot_x.val() / self.spot_y.val()).is_normal() {
            return self
                .curve_c2_pivot
                .forward(self.spot_z(), &self.curve_c1_base, t);
        }
        // The spot ratio and the two discount factors can simultaneously
        // leave the representable range while the cross forward stays finite.
        if let Some(carry) = self.curve_c2_pivot.large_flat_carry(&self.curve_c1_base, t) {
            return (log_ratio(self.spot_x, self.spot_y) + carry).exp();
        }
        let (p1, p2) = (self.df_c1(t), self.df_c2(t));
        // The two ratios can overflow in opposite directions. Contract
        // derivatives before rounding the combined forward to scalar units.
        // Both denominator increments have zero primal, so their two
        // geometric series terminate exactly at the requested AD order.
        let dy = self.spot_y - self.spot_y.val();
        let dp = p2 - p2.val();
        let mut terms = Vec::new();
        let mut c = ql_ad::ScaledJetCoeff::from_f64(1.) / self.spot_y.val() / p2.val();
        for i in 0..=T::derivative_order() {
            let mut product = vec![self.spot_x, p1];
            product.resize(2 + i, dy);
            let mut coeff = c;
            for _ in i..=T::derivative_order() {
                terms.push((coeff, product.clone()));
                product.push(dp);
                coeff = -coeff / p2.val();
            }
            c = -c / self.spot_y.val();
        }
        T::sum_product_terms(&terms)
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
    t: T,
    y: T,
) -> Result<T, FxTriangleError> {
    let fwd_t = section.spot * ((section.r_dom - section.r_for) * t).exp();
    let atm_vol = try_sabr_lognormal_vol(fwd_t, fwd_t, t, &section.params)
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
    try_sabr_lognormal_vol(fwd_t * y_eff.exp(), fwd_t, t, &section.params)
        .map_err(|_| FxTriangleError::LocalVolFailed("SABR wing vol query failed"))
}

/// Evaluate Gatheral Dupire local volatility by centered finite differences of an implied-vol oracle `eval_iv(t, y)`.
fn gatheral_fd_dupire_local_vol<T: Real>(
    t: f64,
    log_forward: T,
    eval_iv: impl Fn(f64, T) -> Result<T, FxTriangleError>,
) -> Result<T, FxTriangleError> {
    let t_eff = if t == 0. { 1e-3 } else { t };
    let iv0 = eval_iv(t_eff, log_forward)?;
    let dy = (0.04 * iv0.val() * t_eff.sqrt()).clamp(5e-3, 0.08);
    let w0 = iv0 * iv0 * t_eff;
    gatheral_fd_dupire_with_w0(t_eff, log_forward, w0, dy, |tt, yy| {
        let iv = eval_iv(tt, yy)
            .map_err(|_| FxSlvAdiError::CalibrationFailed("SABR Dupire IV query failed"))?;
        Ok(iv * iv * tt)
    })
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
        sabr_section_damped_iv(section, T::from_f64(tt), y)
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
            // Validate calendar total-variance monotonicity w(t_k, y) >= w(t_{k-1}, y) - 1e-12
            // across ATM and a log-moneyness probe grid (evaluated in primal f64 for zero tape ops).
            const CALENDAR_PROBES: [f64; 11] =
                [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0];
            let to_primal_section = |s: &SabrFxDeltaSmileSection<T>| SabrFxDeltaSmileSection {
                spot: s.spot.val(),
                r_dom: s.r_dom.val(),
                r_for: s.r_for.val(),
                expiry: s.expiry.val(),
                params: SabrFxSmileParams {
                    alpha: s.params.alpha.val(),
                    beta: s.params.beta.val(),
                    rho: s.params.rho.val(),
                    nu: s.params.nu.val(),
                },
                delta_convention: s.delta_convention,
            };
            for pair in sections.windows(2) {
                let s_prev = to_primal_section(&pair[0]);
                let s_curr = to_primal_section(&pair[1]);
                let (t_prev, t_curr) = (s_prev.expiry, s_curr.expiry);
                let v_prev_atm = sabr_section_damped_iv(&s_prev, t_prev, 0.0).map_err(|_| {
                    FxTriangleError::InvalidInput("failed to evaluate prior SABR section ATM vol")
                })?;
                let v_curr_atm = sabr_section_damped_iv(&s_curr, t_curr, 0.0).map_err(|_| {
                    FxTriangleError::InvalidInput("failed to evaluate SABR section ATM vol")
                })?;
                let sig_scale = (v_prev_atm * t_prev.sqrt())
                    .max(v_curr_atm * t_curr.sqrt())
                    .max(1e-3);
                for p in CALENDAR_PROBES {
                    let y = p * sig_scale;
                    let v_prev = sabr_section_damped_iv(&s_prev, t_prev, y).map_err(|_| {
                        FxTriangleError::InvalidInput("failed to evaluate prior SABR section vol")
                    })?;
                    let v_curr = sabr_section_damped_iv(&s_curr, t_curr, y).map_err(|_| {
                        FxTriangleError::InvalidInput("failed to evaluate SABR section vol")
                    })?;
                    let w_prev = v_prev * v_prev * t_prev;
                    let w_curr = v_curr * v_curr * t_curr;
                    if !w_prev.is_finite() || !w_curr.is_finite() || w_curr < w_prev - 1e-12 {
                        return Err(FxTriangleError::InvalidInput(
                            "SABR smile sections violate calendar total-variance monotonicity",
                        ));
                    }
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
            let m = self.sections.len();
            let t_real = T::from_f64(t);
            if m == 1 || t <= self.sections[0].expiry.val() {
                return sabr_section_damped_iv(&self.sections[0], t_real, y);
            }
            if t >= self.sections[m - 1].expiry.val() {
                return sabr_section_damped_iv(&self.sections[m - 1], t_real, y);
            }
            let hi = self.sections.partition_point(|s| s.expiry.val() < t);
            let (s0, s1) = (&self.sections[hi - 1], &self.sections[hi]);
            let (t0, t1) = (s0.expiry, s1.expiry);
            let alpha = (t_real - t0) / (t1 - t0);
            let v0 = sabr_section_damped_iv(s0, t0, y)?;
            let v1 = sabr_section_damped_iv(s1, t1, y)?;
            let w0 = v0 * v0 * t0;
            let w = w0 + (v1 * v1 * t1 - w0) * alpha;
            if w.val() <= 0.0 || !w.all_lanes_finite() {
                return Err(FxTriangleError::LocalVolFailed(
                    "negative interpolated SABR total variance",
                ));
            }
            Ok((w / t).sqrt())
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
            if self.sections.len() == 1 || t == 0. {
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
    let total = slv_checked_grid_cells::<T>(&[nx, ny]).map_err(|_| {
        FxTriangleError::InvalidInput("2D grid dimensions overflow or exceed layout limits")
    })?;
    if total == 0 || total > max_cells {
        return Err(FxTriangleError::InvalidInput(
            "2D grid cell count exceeds MAX_TRIANGLE_GRID_CELLS",
        ));
    }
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

// Use dimensionless coordinates on a narrow axis. In particular, avoid
// squaring the physical node spacing before dividing an option gamma.
fn axis_unit(nodes: &[f64]) -> f64 {
    let width = (-nodes[0]).max(nodes[nodes.len() - 1]);
    if width * width > f64::MIN_POSITIVE.sqrt() {
        1.
    } else {
        width
    }
}

/// Precomputed 2nd-order central 1st-derivative stencil weights $(\alpha_i^-, \alpha_i^0, \alpha_i^+)$
/// on a nonuniform 1D grid (zero on boundary nodes `0` and `n - 1`).
pub(crate) fn central_first_deriv_weights(nodes: &[f64]) -> Vec<[f64; 3]> {
    let n = nodes.len();
    let mut w = vec![[0.0; 3]; n];
    let unit = axis_unit(nodes);
    for i in 1..n.saturating_sub(1) {
        let hm = (nodes[i] - nodes[i - 1]) / unit;
        let hp = (nodes[i + 1] - nodes[i]) / unit;
        let sum = hm + hp;
        w[i] = [-hp / (hm * sum), (hp - hm) / (hm * hp), hm / (hp * sum)];
    }
    w
}

/// Exact martingale-preserving 1D backward diffusion weights $(c_i^-, c_i^+)$ for
/// $L u = -\frac{1}{2} D u' + \frac{1}{2} D u''$ satisfying $(L \mathbf{1})_i = 0$,
/// $(L e^x)_i = 0$ identically, $O(h^2)$ spatial accuracy, and unconditional $c_i^\pm \ge 0$.
#[inline]
pub(crate) fn martingale_backward_stencil<T: Real>(h_minus: f64, h_plus: f64, sigma: T) -> (T, T) {
    let unit = h_minus.max(h_plus);
    let wm = h_plus.exp_m1() / unit;
    let wp = -(-h_minus).exp_m1() / unit;
    let (h_minus, h_plus, sigma) = (h_minus / unit, h_plus / unit, sigma / unit);
    let diff = sigma * sigma;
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
    if dv == 0. || drift.val().abs() * h_max > 20. * dv {
        return if drift.val() >= 0.0 {
            (T::zero(), drift / h_plus)
        } else {
            (-drift / h_minus, T::zero())
        };
    }
    let lambda = -(drift * 2.0) / diff;
    let wm = expm1_over_x(lambda * h_plus) * h_plus;
    let wp = expm1_over_x(-lambda * h_minus) * h_minus;
    let den = wm * (h_minus * h_minus) + wp * (h_plus * h_plus);
    (diff * wm / den, diff * wp / den)
}

/// A discrete barrier adds observation times. A continuous one requires
/// constant log-forward drift between knots, for both ADI and the MC bridge.
pub(crate) fn build_time_knots<T: Real>(
    market: &FxTriangleMarket<T>,
    expiry: f64,
    base_steps: usize,
    payoff: &FxTrianglePayoff<T>,
    max_steps: usize,
) -> Result<Vec<(f64, bool)>, FxTriangleError> {
    let overflow = FxTriangleError::InvalidInput("triangle time step count exceeds cap");
    let mut knots: Vec<(f64, bool)> = Vec::with_capacity(base_steps + 1);
    let discrete_times = match payoff {
        FxTrianglePayoff::CrossPairKnockOut {
            monitoring: TriangleBarrierMonitoring::Discrete { times },
            ..
        } => times.as_slice(),
        FxTrianglePayoff::CrossPairKnockOut {
            monitoring: TriangleBarrierMonitoring::Continuous,
            ..
        } => {
            for curve in [&market.curve_c0_dom, &market.curve_c2_pivot] {
                if let FxTriangleDiscountCurve::DiscountTable { times, .. } = curve {
                    let end = times.partition_point(|&t| t < expiry);
                    if end > max_steps {
                        return Err(overflow);
                    }
                    knots.extend(times[1..end].iter().map(|&t| (t, false)));
                }
            }
            &[]
        }
        _ => &[],
    };
    let mut regular = (0..=base_steps)
        .map(|i| expiry * (i as f64 / base_steps as f64))
        .peekable();
    if !knots.is_empty() {
        knots.extend(regular.map(|t| (t, false)));
        knots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        knots.dedup();
        return if knots.len() <= max_steps + 1 {
            Ok(knots)
        } else {
            Err(overflow)
        };
    }
    let mut observations = discrete_times.iter().map(|t| t.min(expiry)).peekable();
    let tol = 1e-12 * expiry;
    while let Some(&next) = regular.peek() {
        let is_obs = observations.peek().is_some_and(|&td| td <= next);
        let t = if is_obs {
            observations.next().unwrap()
        } else {
            regular.next().unwrap()
        };
        if let Some(last) = knots.last_mut()
            && t - last.0 <= tol
        {
            last.1 |= is_obs;
        } else {
            knots.push((t, is_obs));
            if knots.len() > max_steps + 1 {
                return Err(overflow);
            }
        }
    }
    if let Some(last) = knots.last_mut() {
        last.0 = expiry;
    }
    Ok(knots)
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

// Keep the full exponent range until the final cash amount is known.
fn cash_product<T: Real>(a: T, b: T, c: T) -> T {
    if (a.val() * b.val()).is_normal() {
        a * b * c
    } else {
        T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), [a, b, c])])
    }
}

// Keep the centered shock until the strike has been subtracted. Near
// zero, exp(x) rounds off more than half of the relative move’s bits.
#[derive(Clone, Copy)]
struct TerminalLeg<T> {
    base: T,
    log_move: f64,
    value: T,
}

impl<T: Real> TerminalLeg<T> {
    fn new(base: T, log_move: f64) -> Self {
        Self {
            base,
            log_move,
            value: base * log_move.exp(),
        }
    }

    fn gap(self, k: T) -> T {
        if self.log_move.abs() < f64::EPSILON.sqrt() {
            (self.base - k) + self.base * self.log_move.exp_m1()
        } else {
            self.value - k
        }
    }

    fn scaled_gap(self, w: T, k: T) -> T {
        if self.log_move.abs() < f64::EPSILON.sqrt() {
            self.weighted(w, self, T::zero(), k)
        } else {
            w * self.value - k
        }
    }

    // Compute a X + b Y − K. Preserve the small return separately,
    // including the difference of two nearly identical shocks.
    fn weighted(self, a: T, y: Self, b: T, k: T) -> T {
        use ql_ad::ScaledJetCoeff as Coeff;
        let small = |v: f64| v.abs() < f64::EPSILON.sqrt();
        let delta = self.log_move - y.log_move;
        if !small(self.log_move) && !small(y.log_move) && !small(delta) {
            return a * self.value + b * y.value - k;
        }
        let one = Coeff::from_f64(1.);
        let parts = |r: f64| {
            if small(r) {
                (one, Coeff::from_f64(r.exp_m1()))
            } else {
                (Coeff::from_f64(r.exp()), Coeff::ZERO)
            }
        };
        let ((c, dx), (d, dy)) = if small(delta) && !small(y.log_move) {
            let h = Coeff::from_f64(y.log_move.exp());
            ((h, h * delta.exp_m1()), (h, Coeff::ZERO))
        } else {
            (parts(self.log_move), parts(y.log_move))
        };
        T::sum_products(&[
            (c, [a, self.base]),
            (d, [b, y.base]),
            (-one, [k, T::one()]),
            (dx, [a, self.base]),
            (dy, [b, y.base]),
        ])
    }
}

fn intrinsic<T: Real>(gap: T, call: bool) -> T {
    if call {
        gap.max_val(T::zero())
    } else {
        (-gap).max_val(T::zero())
    }
}

/// Black-76 inversion via [`ql_vol::implied_black_vol`] with an additional
/// stability check on vega per unit of forward and square root of time.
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
        // An arbitrarily small ATM premium can still have full normalized
        // vega. Judge conditioning using that vega after the strict bounds.
        if p0 <= intrinsic || p0 >= upper {
            return Err(FxTriangleError::ImpliedVolFailed(
                "option price violates Black-76 no-arbitrage bounds",
            ));
        }
        let lifted = ql_vol::implied_black_vol(
            forward,
            strike,
            T::from_f64(expiry),
            undiscounted_price,
            is_call,
        )
        .map_err(|_| FxTriangleError::ImpliedVolFailed("Black-76 inversion failed"))?;
        let sigma = lifted.val();
        if !lifted.all_lanes_finite() || sigma <= 0.0 {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        let width = sigma * expiry.sqrt();
        let d1 = log_ratio(f0, k0) / width + 0.5 * width;
        if d1.norm_pdf() <= 1e-14 {
            return Err(FxTriangleError::ImpliedVolFailed(
                "near-zero Black-76 vega prevents stable IFT lift",
            ));
        }
        let final_err = (ql_vol::black76_undiscounted(f0, k0, sigma, expiry, is_call) - p0).abs();
        if !final_err.is_finite() || final_err > 1e-8 * p0 {
            return Err(FxTriangleError::ImpliedVolFailed(
                "Black-76 implied volatility residual exceeds tolerance",
            ));
        }
        Ok(lifted)
    })
}
