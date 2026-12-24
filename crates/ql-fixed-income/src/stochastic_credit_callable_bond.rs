//! 2-Factor Correlated Rate–Credit (`LGM1F + Shifted CIR++` SSRD) Defaultable
//! Callable / Putable / Make-Whole Bond Engine, IFT-Differentiable OAS Solver,
//! Exact Analytical Zero-Correlation Oracle, and Correlated Alfonsi-CIR /
//! Andersen-QE Monte Carlo Pricer.
//!
//! Under $\mathbb{Q}$, $(x_t, y_t)$ evolves as:
//! - Short rate (`LGM1F` / 1F Hull–White): $r(t, x_t) = \varphi(t) + x_t$,
//!   $dx_t = -\kappa_r x_t\,dt + \sigma_r(t)\,dW_t^r$, $x_0 = 0$, fitted to the input
//!   risk-free [`YieldTermStructure`].
//! - Default intensity (shifted `CIR++`): $\lambda(t, y_t) = \psi(t) + y_t$,
//!   $dy_t = \kappa_\lambda(\theta_\lambda - y_t)\,dt + \sigma_\lambda\sqrt{y_t}\,dW_t^\lambda$,
//!   $y_0 \ge 0$, $\mathrm{Corr}(dW_t^r, dW_t^\lambda) = \rho_{r,\lambda} \in (-1, 1)$.
//!
//! Generic over `<T: Real>` (`f64`, `Dual`, `Dual2`, `TapeVar`) with
//! [`TapeScope::rollback_on_err`] and 1st-/2nd-order IFT lifting via [`ql_ad::try_ift_lift_1d`].

use crate::dated_bond_trs_and_repo::BondCreditCurve;
use crate::lgm_callable_and_bond_basket::{
    LgmCallPutPriceQuote, LgmCallableBondCallPutEvent, LgmCallableBondCoupon, LgmCallableBondSpec,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual2, Real, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_math::sample_moments::AntitheticStats;
use ql_math::{CirRiccatiError, PhiloxRng, brent_solve, cir_riccati, norm_cdf};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

// --- Error Type & Scalar / AD Helpers ---

/// Errors returned by the 2-factor SSRD callable bond engine, OAS solver,
/// analytical oracle, and correlated Monte Carlo pricer.
#[derive(Debug, Error)]
pub enum StochasticCreditBondError {
    #[error("invalid model, bond, grid, curve, or solver input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid bond, valuation, exercise, or curve dates: {0}")]
    InvalidDates(&'static str),
    #[error("non-finite, singular, or out-of-range numerical quantity: {0}")]
    Numerical(&'static str),
    #[error("survival-curve calibration failed: {0}")]
    CalibrationFailed(&'static str),
    #[error("OAS root solve or IFT lift failed: {0}")]
    OasSolveFailed(&'static str),
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Math(#[from] ql_math::MathError),
    #[error(transparent)]
    CirRiccati(#[from] CirRiccatiError),
}

use StochasticCreditBondError::{
    CalibrationFailed as CalErr, InvalidDates as BadDate, InvalidInput as BadIn, Numerical as Num,
    OasSolveFailed as OasErr,
};
type Res<T> = Result<T, StochasticCreditBondError>;

macro_rules! ensure {
    ($c:expr, $e:expr) => {{
        let ok: bool = $c;
        if !ok {
            return Err($e);
        }
    }};
}

#[inline]
fn fin<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}
#[inline]
fn fin_pos<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}
#[inline]
fn fin_nonneg<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}
#[inline]
fn freeze_vec<T: Real, U: Real>(xs: &[T]) -> Vec<U> {
    xs.iter().map(|v| U::from_f64(v.val())).collect()
}
const MAX_PDE_NX: usize = 2_048;
const MAX_PDE_NY: usize = 2_048;
const MAX_STEPS_PER_YEAR: usize = 2_048;
const MAX_TIME_STEPS: usize = 65_536;
const MAX_PDE_WORK: usize = 64_000_000;
const MAX_MC_PATHS: usize = 10_000_000;
const MAX_MC_WORK: usize = 500_000_000;

#[inline]
fn nonneg_yf(dc: &DayCounter, a: Date, b: Date) -> Res<f64> {
    ensure!(b >= a, BadDate("target precedes reference"));
    if a == b {
        return Ok(0.0);
    }
    let t = dc.year_fraction(a, b, None, None);
    ensure!(t.is_finite() && t >= 0.0, BadDate("invalid year fraction"));
    Ok(t)
}
#[inline]
fn signed_yf(dc: &DayCounter, a: Date, b: Date) -> Res<f64> {
    if a == b {
        return Ok(0.0);
    }
    let t = dc.year_fraction(a, b, None, None);
    ensure!(t.is_finite(), BadDate("non-finite year fraction"));
    Ok(t)
}
#[inline]
fn smax<T: Real>(a: T, b: T, eps: Option<f64>) -> T {
    match eps {
        Some(e) if e > 0.0 => crate::smooth_max(a, b, T::from_f64(e * e)),
        _ => a.max_val(b),
    }
}
#[inline]
fn smin<T: Real>(a: T, b: T, eps: Option<f64>) -> T {
    match eps {
        Some(e) if e > 0.0 => crate::smooth_min(a, b, T::from_f64(e * e)),
        _ => a.min_val(b),
    }
}
#[inline]
fn apply_opt_jet<T: Real>(v: T, vs: T, k: T, eps: Option<f64>, is_put: bool) -> (T, T) {
    let sgn = if is_put { 1.0 } else { -1.0 };
    if let Some(e) = eps.filter(|&e| e > 0.0) {
        let d = v - k;
        let r = (d * d + e * e).sqrt();
        (
            (v + k + r * sgn) * 0.5,
            vs * ((T::one() + (d / r) * sgn) * 0.5),
        )
    } else if sgn * (v.val() - k.val()) >= 0.0 {
        (v, vs)
    } else {
        (k, T::zero())
    }
}

/// Smooth Il'in / Scharfetter–Gummel effective diffusivity `2 D_eff = b (a/b) / tanh(a/b)`
/// (`b = 2 D >= 0`, `a = mu * h_max`), unconditionally M-matrix-safe and 2nd-order in the interior.
#[inline]
fn ilin_two_d_eff<T: Real>(b: T, a: T) -> T {
    let aa = if a.val() >= 0.0 { a } else { -a };
    let (bv, av) = (b.val(), aa.val());
    if bv <= 1e-30 {
        return if av > 0.0 { aa } else { b };
    }
    let rv = av / bv;
    if rv <= 0.5 {
        let z2 = (aa / b) * (aa / b);
        b * (T::one()
            + z2 * (T::from_f64(1.0 / 3.0)
                + z2 * (T::from_f64(-1.0 / 45.0)
                    + z2 * (T::from_f64(2.0 / 945.0) - z2 * (1.0 / 4725.0)))))
    } else if rv <= 20.0 {
        let e = (-(aa / b) * 2.0).exp();
        aa * (T::one() + e) / (T::one() - e)
    } else {
        aa
    }
}

fn cubic_lagrange_stencil<T: Real>(nodes: &[f64], z: T) -> ([usize; 4], [T; 4]) {
    let s = nodes
        .partition_point(|&v| v < z.val())
        .saturating_sub(2)
        .min(nodes.len() - 4);
    let idx = [s, s + 1, s + 2, s + 3];
    let mut w = [T::one(); 4];
    for m in 0..4 {
        let (mut num, mut den) = (T::one(), 1.0);
        for r in 0..4 {
            if r != m {
                num *= z - nodes[idx[r]];
                den *= nodes[idx[m]] - nodes[idx[r]];
            }
        }
        w[m] = num / den;
    }
    (idx, w)
}

// --- 2-Factor Correlated SSRD Model (LGM1F + Shifted CIR++) ---

/// 2-Factor Correlated Rate–Credit SSRD model (`LGM1F` / 1F Hull–White short rate +
/// shifted `CIR++` default intensity with Brownian correlation $\rho_{r,\lambda} \in (-1, 1)$).
#[derive(Clone, Debug, PartialEq)]
pub struct SsrdRateCreditModel<T: Real = f64> {
    pub kappa_r: T,
    pub rate_vol_times: Vec<f64>,
    pub rate_vols: Vec<T>,
    pub kappa_lambda: T,
    pub theta_lambda: T,
    pub sigma_lambda: T,
    pub y0: T,
    pub rho: T,
}

impl<T: Real> SsrdRateCreditModel<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new_constant(
        kappa_r: T,
        sigma_r: T,
        kappa_lambda: T,
        theta_lambda: T,
        sigma_lambda: T,
        y0: T,
        rho: T,
    ) -> Res<Self> {
        Self::new_piecewise_rate_vol(
            kappa_r,
            Vec::new(),
            vec![sigma_r],
            kappa_lambda,
            theta_lambda,
            sigma_lambda,
            y0,
            rho,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_piecewise_rate_vol(
        kappa_r: T,
        rate_vol_times: Vec<f64>,
        rate_vols: Vec<T>,
        kappa_lambda: T,
        theta_lambda: T,
        sigma_lambda: T,
        y0: T,
        rho: T,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let m = Self {
                kappa_r,
                rate_vol_times,
                rate_vols,
                kappa_lambda,
                theta_lambda,
                sigma_lambda,
                y0,
                rho,
            };
            m.validate()?;
            Ok(m)
        })
    }

    pub fn validate(&self) -> Res<()> {
        let nonneg = [
            self.kappa_r,
            self.kappa_lambda,
            self.theta_lambda,
            self.sigma_lambda,
            self.y0,
        ];
        let ok = nonneg.into_iter().all(fin_nonneg)
            && fin(self.rho)
            && self.rho.val() > -1.0
            && self.rho.val() < 1.0
            && self
                .rate_vol_times
                .iter()
                .all(|t| t.is_finite() && *t > 0.0)
            && self.rate_vol_times.windows(2).all(|w| w[1] > w[0])
            && self.rate_vols.len() == self.rate_vol_times.len() + 1
            && self.rate_vols.iter().all(|&s| fin_nonneg(s));
        ensure!(ok, BadIn("invalid SSRD rate/credit/correlation parameters"));
        Ok(())
    }

    fn freeze_to<U: Real>(&self) -> SsrdRateCreditModel<U> {
        let f = |x: T| U::from_f64(x.val());
        SsrdRateCreditModel {
            kappa_r: f(self.kappa_r),
            rate_vol_times: self.rate_vol_times.clone(),
            rate_vols: freeze_vec(&self.rate_vols),
            kappa_lambda: f(self.kappa_lambda),
            theta_lambda: f(self.theta_lambda),
            sigma_lambda: f(self.sigma_lambda),
            y0: f(self.y0),
            rho: f(self.rho),
        }
    }

    #[inline]
    pub fn sigma_r_at(&self, t: f64) -> T {
        let i = self
            .rate_vol_times
            .partition_point(|&k| k <= t)
            .min(self.rate_vols.len() - 1);
        self.rate_vols[i]
    }

    #[inline]
    pub fn b_r(&self, t: f64, maturity: f64) -> T {
        let tau = (maturity - t).max(0.0);
        if tau <= 0.0 {
            T::zero()
        } else {
            decay_ratio(self.kappa_r * tau) * tau
        }
    }

    /// Exact Hull–White moments `(v_x(t), M_x(t), half_V_x(0, t))` at sorted `times`.
    fn rate_moments_on_grid(&self, times: &[f64]) -> Res<(Vec<T>, Vec<T>, Vec<T>)> {
        let [mut vx, mut mx, mut hv] = std::array::from_fn(|_| Vec::with_capacity(times.len()));
        let (mut cur_t, mut cv, mut cm, mut chv, kr) =
            (0.0, T::zero(), T::zero(), T::zero(), self.kappa_r);
        for &target in times {
            let mut seg = cur_t;
            while seg < target - 1e-14 {
                let idx = self
                    .rate_vol_times
                    .partition_point(|&k| k <= seg + 1e-14)
                    .min(self.rate_vols.len() - 1);
                let next = self
                    .rate_vol_times
                    .get(idx)
                    .map_or(target, |&k| k.min(target));
                let d = next - seg;
                if d > 0.0 {
                    let (e1, e2, b) = (
                        (-kr * d).exp(),
                        (-kr * (2.0 * d)).exp(),
                        decay_ratio(kr * d) * d,
                    );
                    let s2 = self.rate_vols[idx] * self.rate_vols[idx];
                    chv += b * cm
                        + (b * b) * cv * 0.5
                        + s2 * integrated_decay_square(kr * d) * (0.5 * d * d * d);
                    cm = e1 * (cm + b * cv) + s2 * (b * b) * 0.5;
                    cv = e2 * cv + s2 * (decay_ratio(kr * (2.0 * d)) * d);
                }
                seg = next;
            }
            cur_t = target;
            ensure!(
                fin(cv) && fin(cm) && fin(chv),
                Num("non-finite Hull-White moments")
            );
            vx.push(cv);
            mx.push(cm);
            hv.push(chv);
        }
        Ok((vx, mx, hv))
    }

    #[inline]
    fn rf_zcb_from_moments(&self, t: (f64, f64), p0: (T, T), mom: (T, T), x: T) -> T {
        if t.1 <= t.0 + 1e-14 {
            return T::one();
        }
        let b = self.b_r(t.0, t.1);
        (p0.1 / p0.0) * (-b * (x + mom.1) - (b * b) * mom.0 * 0.5).exp()
    }

    fn cir_integrated_shift_at(&self, t: f64, q: T) -> Res<T> {
        let ric = cir_riccati(self.kappa_lambda, self.sigma_lambda, T::from_f64(t))?;
        let psi = -q.ln() - self.y0 * ric.b - self.kappa_lambda * self.theta_lambda * ric.integral;
        ensure!(fin(psi), Num("non-finite CIR++ shift"));
        Ok(psi)
    }

    /// Exact closed-form integrated CIR++ shift $\Psi_{\mathrm{CIR++}}(t_k) = \int_0^{t_k} \psi(s)\,ds$
    /// via [`ql_math::cir_riccati`] (exact at $\rho_{r,\lambda} = 0$).
    pub fn cir_zero_correlation_integrated_shift(
        &self,
        credit_curve: &BondCreditCurve<T>,
        as_of: Date,
        times: &[f64],
    ) -> Res<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            validate_credit_curve(credit_curve)?;
            ensure!(
                times.iter().all(|t| t.is_finite() && *t >= 0.0),
                BadIn("invalid times")
            );
            let (cr_ref, cr_dc) = credit_meta(credit_curve);
            let t0 = nonneg_yf(cr_dc, cr_ref, as_of)?;
            let q0 = eval_survival_at_time(Some(credit_curve), t0, T::one(), 0.0)?;
            times
                .iter()
                .map(|&t| {
                    let q = eval_survival_at_time(Some(credit_curve), t0, q0, t)?;
                    self.cir_integrated_shift_at(t, q)
                })
                .collect()
        })
    }
}

// --- Recovery, Calibration, Configuration, and Bond / Option Specifications ---

/// Default recovery convention for the 2-factor SSRD bond engine and MC oracle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StochasticCreditRecoveryMode {
    /// Fractional Recovery of Par (FRP): $R \cdot N(t)$ at default.
    #[default]
    RecoveryOfPar,
    /// Fractional Recovery of Treasury (FRT): $R \cdot P_{\mathrm{rf}}^{\text{bond}}(t, x_t)$ at default.
    RecoveryOfTreasury,
    /// Recovery of Market Value (RMV, Duffie–Singleton): effective discount rate $r + s + (1 - R)\lambda$.
    RecoveryOfMarketValue,
}

/// Method for calibrating the deterministic CIR++ intensity shift $\psi(t)$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurvivalCalibrationMode {
    /// Exact discrete adjoint 2D Forward Fokker–Planck calibration matching
    /// $P_d(0, T_k) = P_{\mathrm{rf}}(0, T_k) Q_{\mathrm{mkt}}(0, T_k)$ to machine precision.
    #[default]
    ForwardFokkerPlanck,
    /// Closed-form `CIR++` Riccati shift via [`ql_math::cir_riccati`] (requires `rho == 0`).
    CirRiccati,
}

/// Numerical configuration for [`StochasticCreditCallableBondEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticCreditPdeConfig {
    pub nx: usize,
    pub ny: usize,
    pub steps_per_year: usize,
    pub x_std_devs: f64,
    pub y_std_devs: f64,
    pub x_stretch: f64,
    pub y_stretch: f64,
    /// Hundsdorfer–Verwer parameter $\theta \in [0.5, 1.0]$ (default $\frac{1}{2} + \frac{\sqrt{3}}{6}$).
    pub hv_theta: f64,
    pub rannacher_steps: usize,
    pub recovery_mode: StochasticCreditRecoveryMode,
    pub calibration_mode: SurvivalCalibrationMode,
    pub smooth_exercise_eps: Option<f64>,
    pub oas_rate_bump_bps: f64,
    pub credit_bump_bps: f64,
    /// When `true`, reject calibrations where the deterministic CIR++ shift $\bar{\psi}_k$
    /// drops below $-10^{-12}$ (preventing negative local intensities $\lambda(t, y) < 0$ near $y = 0$).
    pub enforce_nonnegative_intensity: bool,
}

impl Default for StochasticCreditPdeConfig {
    fn default() -> Self {
        Self {
            nx: 41,
            ny: 35,
            steps_per_year: 24,
            x_std_devs: 6.0,
            y_std_devs: 7.5,
            x_stretch: 2.0,
            y_stretch: 3.5,
            hv_theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            rannacher_steps: 2,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
            calibration_mode: SurvivalCalibrationMode::ForwardFokkerPlanck,
            smooth_exercise_eps: None,
            oas_rate_bump_bps: 1.0,
            credit_bump_bps: 1.0,
            enforce_nonnegative_intensity: false,
        }
    }
}

impl StochasticCreditPdeConfig {
    fn validate(&self) -> Res<()> {
        let p = |x: f64| x.is_finite() && x > 0.0;
        let ok = self.nx >= 9
            && self.nx <= MAX_PDE_NX
            && self.ny >= 9
            && self.ny <= MAX_PDE_NY
            && self.steps_per_year >= 2
            && self.steps_per_year <= MAX_STEPS_PER_YEAR
            && [
                self.x_std_devs,
                self.y_std_devs,
                self.x_stretch,
                self.y_stretch,
                self.oas_rate_bump_bps,
                self.credit_bump_bps,
            ]
            .into_iter()
            .all(p)
            && self.hv_theta.is_finite()
            && (0.5..=1.0).contains(&self.hv_theta)
            && self.rannacher_steps <= 16
            && self
                .smooth_exercise_eps
                .is_none_or(|e| e.is_finite() && e >= 0.0)
            && self
                .nx
                .checked_mul(self.ny)
                .is_some_and(|n| n <= MAX_PDE_WORK);
        ensure!(ok, BadIn("invalid StochasticCreditPdeConfig"));
        Ok(())
    }
}

/// Embedded Bermudan (`start_date == end_date`) or American (`start_date < end_date`)
/// Call, Put, or state-dependent Treasury+spread Make-Whole Call right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StochasticCreditCallPutEvent<T: Real = f64> {
    Call {
        start_date: Date,
        end_date: Date,
        strike: LgmCallPutPriceQuote<T>,
    },
    Put {
        start_date: Date,
        end_date: Date,
        strike: LgmCallPutPriceQuote<T>,
    },
    MakeWholeCall {
        start_date: Date,
        end_date: Date,
        make_whole_spread: T,
        par_floor: LgmCallPutPriceQuote<T>,
    },
}

impl<T: Real> StochasticCreditCallPutEvent<T> {
    pub fn bermudan_call(d: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::american_call(d, d, strike)
    }
    pub fn american_call(s: Date, e: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::Call {
            start_date: s,
            end_date: e,
            strike,
        }
    }
    pub fn bermudan_put(d: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::american_put(d, d, strike)
    }
    pub fn american_put(s: Date, e: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::Put {
            start_date: s,
            end_date: e,
            strike,
        }
    }
    pub fn bermudan_make_whole_call(d: Date, s: T, f: LgmCallPutPriceQuote<T>) -> Self {
        Self::american_make_whole_call(d, d, s, f)
    }
    pub fn american_make_whole_call(s: Date, e: Date, mw: T, f: LgmCallPutPriceQuote<T>) -> Self {
        Self::MakeWholeCall {
            start_date: s,
            end_date: e,
            make_whole_spread: mw,
            par_floor: f,
        }
    }
    fn dates(&self) -> (Date, Date) {
        match *self {
            Self::Call {
                start_date: s,
                end_date: e,
                ..
            }
            | Self::Put {
                start_date: s,
                end_date: e,
                ..
            }
            | Self::MakeWholeCall {
                start_date: s,
                end_date: e,
                ..
            } => (s, e),
        }
    }
}

/// Fixed-coupon defaultable callable / putable / Make-Whole bond specification.
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticCreditCallableBondSpec<T: Real = f64> {
    pub coupons: Vec<LgmCallableBondCoupon<T>>,
    pub redemption_date: Date,
    pub redemption_amount: T,
    pub notional: T,
    pub coupon_dc: DayCounter,
    pub events: Vec<StochasticCreditCallPutEvent<T>>,
}

impl<T: Real> StochasticCreditCallableBondSpec<T> {
    /// Validates all public bond, coupon, and call/put/make-whole event fields.
    pub fn validate(&self) -> Res<()> {
        use StochasticCreditCallPutEvent::*;
        TapeScope::rollback_on_err(|| {
            ensure!(
                fin_pos(self.notional) && fin_nonneg(self.redemption_amount),
                BadIn("invalid notional")
            );
            for c in &self.coupons {
                let d_ok = c.accrual_start < c.accrual_end
                    && c.payment_date >= c.accrual_end
                    && c.payment_date <= self.redemption_date;
                ensure!(d_ok, BadDate("invalid coupon dates"));
                ensure!(
                    fin_nonneg(c.amount) && fin_pos(c.notional),
                    BadIn("invalid coupon terms")
                );
            }
            for ev in &self.events {
                let (s, e) = ev.dates();
                ensure!(
                    s <= e && e <= self.redemption_date,
                    BadDate("invalid exercise dates")
                );
                let ok = match *ev {
                    Call { strike, .. } | Put { strike, .. } => fin_nonneg(strike.value()),
                    MakeWholeCall {
                        make_whole_spread: m,
                        par_floor: f,
                        ..
                    } => fin_nonneg(m) && fin_nonneg(f.value()),
                };
                ensure!(ok, BadIn("invalid exercise strike or make-whole spread"));
            }
            Ok(())
        })
    }

    pub fn new(
        coupons: Vec<LgmCallableBondCoupon<T>>,
        redemption_date: Date,
        redemption_amount: T,
        notional: T,
        coupon_dc: DayCounter,
        events: Vec<StochasticCreditCallPutEvent<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let spec = Self {
                coupons,
                redemption_date,
                redemption_amount,
                notional,
                coupon_dc,
                events,
            };
            spec.validate()?;
            Ok(spec)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_fixed_schedule(
        effective_date: Date,
        maturity_date: Date,
        notional: T,
        coupon_rate: T,
        frequency: Frequency,
        calendar: Arc<BitsetCalendar>,
        bdc: BusinessDayConvention,
        coupon_dc: DayCounter,
        events: Vec<StochasticCreditCallPutEvent<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                effective_date < maturity_date,
                BadDate("effective >= maturity")
            );
            let ok = fin_pos(notional)
                && fin_nonneg(coupon_rate)
                && !matches!(frequency, Frequency::Once | Frequency::NoFrequency);
            ensure!(ok, BadIn("invalid fixed schedule terms"));
            let sched = ScheduleBuilder::new(
                effective_date,
                maturity_date,
                Period::from(frequency),
                calendar,
            )
            .convention(bdc)
            .termination_convention(bdc)
            .rule(DateGenerationRule::Backward)
            .try_build()?;
            let ds = sched.dates();
            ensure!(ds.len() >= 2, BadDate("schedule requires >= 2 dates"));
            let mut coupons = Vec::with_capacity(ds.len() - 1);
            for w in ds.windows(2) {
                let tau = coupon_dc.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
                ensure!(
                    tau.is_finite() && tau > 0.0,
                    BadDate("non-positive accrual")
                );
                coupons.push(LgmCallableBondCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date: w[1],
                    amount: notional * coupon_rate * tau,
                    notional,
                });
            }
            Self::new(
                coupons,
                *ds.last().unwrap(),
                notional,
                notional,
                coupon_dc,
                events,
            )
        })
    }

    pub fn from_lgm_spec(spec: &LgmCallableBondSpec<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let events = spec
                .call_put_events
                .iter()
                .map(|e: &LgmCallableBondCallPutEvent<T>| {
                    if e.is_call {
                        StochasticCreditCallPutEvent::american_call(
                            e.start_date,
                            e.end_date,
                            e.strike,
                        )
                    } else {
                        StochasticCreditCallPutEvent::american_put(
                            e.start_date,
                            e.end_date,
                            e.strike,
                        )
                    }
                })
                .collect();
            Self::new(
                spec.coupons.clone(),
                spec.redemption_date,
                spec.redemption_amount,
                spec.notional,
                spec.coupon_dc.clone(),
                events,
            )
        })
    }

    pub fn accrued_interest_at(&self, date: Date) -> Res<T> {
        TapeScope::rollback_on_err(|| accrued_at_fractional_day(self, date.days() as f64))
    }
}

/// Standalone European call or put option on a non-callable defaultable bond
/// (knocked out with zero recovery on issuer default before `expiry_date`).
#[derive(Clone, Debug, PartialEq)]
pub struct EuropeanRiskyBondOptionSpec<T: Real = f64> {
    pub bond: StochasticCreditCallableBondSpec<T>,
    pub expiry_date: Date,
    pub strike: LgmCallPutPriceQuote<T>,
    pub is_call: bool,
}

impl<T: Real> EuropeanRiskyBondOptionSpec<T> {
    /// Validates all public European bond option fields and underlying bond specification.
    pub fn validate(&self) -> Res<()> {
        TapeScope::rollback_on_err(|| {
            self.bond.validate()?;
            ensure!(
                self.bond.events.is_empty(),
                BadIn("option underlying must be non-callable")
            );
            ensure!(
                self.expiry_date < self.bond.redemption_date,
                BadDate("expiry >= redemption")
            );
            ensure!(
                fin_nonneg(self.strike.value()),
                BadIn("invalid option strike")
            );
            Ok(())
        })
    }

    pub fn new(
        bond: StochasticCreditCallableBondSpec<T>,
        expiry_date: Date,
        strike: LgmCallPutPriceQuote<T>,
        is_call: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let spec = Self {
                bond,
                expiry_date,
                strike,
                is_call,
            };
            spec.validate()?;
            Ok(spec)
        })
    }
}

/// Valuation output returned by [`StochasticCreditCallableBondEngine::price`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticCreditBondValuation<T: Real = f64> {
    pub dirty_npv: T,
    pub clean_npv: T,
    pub accrued_interest: T,
    pub straight_bond_dirty_npv: T,
    pub embedded_option_value: T,
    pub call_option_value: T,
    pub put_option_value: T,
    pub max_survival_calibration_error: f64,
    /// Minimum calibrated deterministic CIR++ shift $\min_k \bar{\psi}_k$ (`0.0` if credit-free).
    /// Values significantly below `0.0` indicate local negative hazard intensities near $y = 0$.
    pub min_intensity_shift: f64,
}

impl<T: Real> StochasticCreditBondValuation<T> {
    fn straight(dirty_npv: T, accrued_interest: T) -> Self {
        let z = T::zero();
        Self {
            dirty_npv,
            clean_npv: dirty_npv - accrued_interest,
            accrued_interest,
            straight_bond_dirty_npv: dirty_npv,
            embedded_option_value: z,
            call_option_value: z,
            put_option_value: z,
            max_survival_calibration_error: 0.0,
            min_intensity_shift: 0.0,
        }
    }
}

/// OAS and risk analytics report returned by [`solve_stochastic_credit_bond_oas`].
///
/// Note on credit risk convention: `cs01`, `credit_spread_duration`, and
/// `credit_spread_convexity` are evaluated by bumping the calibrated hazard-rate shift
/// $\psi(t)$ by `±credit_bump_bps` (hazard-rate sensitivity HR01, approximately
/// $(1 - R)\,\mathrm{DV01}$ under Recovery of Market Value / Par).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticCreditBondOasReport<T: Real = f64> {
    pub oas: T,
    pub dirty_npv: T,
    pub clean_npv: T,
    pub accrued_interest: T,
    pub straight_bond_dirty_npv: T,
    pub embedded_option_value: T,
    pub call_option_value: T,
    pub put_option_value: T,
    pub oad: T,
    pub oac: T,
    /// Hazard-rate 1bp dollar sensitivity (`±credit_bump_bps` shift on $\psi(t)$).
    pub cs01: T,
    /// Hazard-rate duration (`-(V(+dh) - V(-dh)) / (2 dh V)` on $\psi(t)$).
    pub credit_spread_duration: T,
    /// Hazard-rate convexity on $\psi(t)$.
    pub credit_spread_convexity: T,
    pub repricing_error: f64,
}

// --- Credit Curve, Anchor & Accrued Helpers ---

fn credit_meta<T: Real>(cc: &BondCreditCurve<T>) -> (Date, &DayCounter) {
    use BondCreditCurve::*;
    match cc {
        FlatHazardRate {
            reference_date: r,
            day_counter: d,
            ..
        }
        | PiecewiseHazardRate {
            reference_date: r,
            day_counter: d,
            ..
        }
        | SurvivalProbabilities {
            reference_date: r,
            day_counter: d,
            ..
        } => (*r, d),
    }
}

fn validate_credit_curve<T: Real>(cc: &BondCreditCurve<T>) -> Res<()> {
    use BondCreditCurve::*;
    cc.validate().map_err(|_| BadIn("invalid credit curve"))?;
    let ok_t = |ts: &[f64]| {
        !ts.is_empty()
            && ts.iter().all(|t| t.is_finite() && *t > 0.0)
            && ts.windows(2).all(|w| w[1] > w[0])
    };
    let ok = match cc {
        FlatHazardRate { hazard_rate: h, .. } => fin_nonneg(*h),
        PiecewiseHazardRate {
            times: t,
            hazard_rates: h,
            ..
        } => ok_t(t) && t.len() == h.len() && h.iter().all(|&x| fin_nonneg(x)),
        SurvivalProbabilities {
            times: t,
            survival_probs: s,
            ..
        } => {
            ok_t(t)
                && t.len() == s.len()
                && s.iter().all(|&x| fin_pos(x) && x.val() <= 1.0)
                && s.windows(2).all(|w| w[1].val() <= w[0].val())
        }
    };
    ensure!(
        ok,
        BadIn("invalid credit curve or non-monotone survival probabilities")
    );
    Ok(())
}

fn credit_curve_knots<T: Real>(
    cc: Option<&BondCreditCurve<T>>,
    t_asof: f64,
    t_cr_red: f64,
    t_curve_red: f64,
) -> Vec<f64> {
    use BondCreditCurve::*;
    let scale = if t_cr_red > 1e-12 && t_curve_red > 1e-12 {
        t_curve_red / t_cr_red
    } else {
        1.0
    };
    match cc {
        Some(PiecewiseHazardRate { times, .. } | SurvivalProbabilities { times, .. }) => times
            .iter()
            .map(|&t| (t - t_asof) * scale)
            .filter(|&tr| tr > 1e-11 && tr < t_curve_red - 1e-11)
            .collect(),
        _ => Vec::new(),
    }
}

fn credit_time_rel_at_day<T: Real>(
    credit: Option<&BondCreditCurve<T>>,
    t_cr_asof: f64,
    day: f64,
) -> Res<f64> {
    let Some(cc) = credit else {
        return Ok(0.0);
    };
    let (cr_ref, cr_dc) = credit_meta(cc);
    let d_lo = day.floor();
    let frac = day - d_lo;
    let d0 = Date::from_days(d_lo as i32);
    let t0 = signed_yf(cr_dc, cr_ref, d0)?;
    let t_abs = if frac <= 1e-12 {
        t0
    } else {
        let t1 = signed_yf(cr_dc, cr_ref, Date::from_days(d0.days() + 1))?;
        t0 + (t1 - t0) * frac
    };
    Ok((t_abs - t_cr_asof).max(0.0))
}

fn resolve_curve_anchors<T: Real, C: YieldTermStructure<T> + ?Sized>(
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
) -> Res<(f64, T, f64, T)> {
    let t_ref = nonneg_yf(curve_dc, reference_curve.reference_date(), as_of)?;
    let df_ref = if t_ref == 0.0 {
        T::one()
    } else {
        reference_curve.discount_factor(t_ref)
    };
    ensure!(fin_pos(df_ref), Num("non-positive df_asof"));
    let (t_cr, q_cr) = if let Some(cc) = credit_curve {
        validate_credit_curve(cc)?;
        let (cr_ref, cr_dc) = credit_meta(cc);
        let t0 = nonneg_yf(cr_dc, cr_ref, as_of)?;
        (t0, eval_survival_at_time(Some(cc), t0, T::one(), 0.0)?)
    } else {
        (0.0, T::one())
    };
    Ok((t_ref, df_ref, t_cr, q_cr))
}

fn eval_curve_df_rel<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    t_asof: f64,
    df_asof: T,
    t_rel: f64,
) -> Res<T> {
    let t = t_asof + t_rel;
    ensure!(t.is_finite() && t >= 0.0, BadDate("negative curve time"));
    let df = if t == 0.0 {
        T::one()
    } else {
        curve.discount_factor(t)
    };
    let rel = df / df_asof;
    ensure!(fin_pos(df) && fin_pos(rel), Num("non-positive DF"));
    Ok(rel)
}

fn eval_survival_at_time<T: Real>(
    credit: Option<&BondCreditCurve<T>>,
    t_asof: f64,
    q_asof: T,
    t_rel: f64,
) -> Res<T> {
    use BondCreditCurve::*;
    let Some(cc) = credit else {
        return Ok(T::one());
    };
    let t = t_asof + t_rel;
    ensure!(t.is_finite() && t >= 0.0, BadDate("negative credit time"));
    let q = match cc {
        FlatHazardRate { hazard_rate: h, .. } => (-(*h) * t).exp(),
        PiecewiseHazardRate {
            times,
            hazard_rates,
            ..
        } => {
            let (mut cum, mut prev) = (T::zero(), 0.0);
            for (&ti, &hi) in times.iter().zip(hazard_rates) {
                let dt = t.min(ti) - prev;
                if dt > 0.0 {
                    cum += hi * dt;
                    prev = t.min(ti);
                }
            }
            if t > prev {
                cum += *hazard_rates.last().ok_or(BadIn("empty hazard"))? * (t - prev);
            }
            (-cum).exp()
        }
        SurvivalProbabilities { .. } if t == 0.0 => T::one(),
        SurvivalProbabilities {
            times: ts,
            survival_probs: sp,
            ..
        } => {
            let n = ts.len();
            let (t0, t1, l0, l1) = if t <= ts[0] || n == 1 {
                (0.0, ts[0], T::zero(), sp[0].ln())
            } else {
                let i = ts.partition_point(|&x| x <= t).saturating_sub(1).min(n - 2);
                (ts[i], ts[i + 1], sp[i].ln(), sp[i + 1].ln())
            };
            (l0 + (l1 - l0) * ((t - t0) / (t1 - t0))).exp()
        }
    };
    let rel = q / q_asof;
    ensure!(
        fin_pos(rel) && rel.val() <= 1.0 + 1e-12,
        Num("invalid survival probability")
    );
    Ok(rel)
}

fn notional_for_time<T: Real>(windows: &[(f64, f64, f64, T)], default_notl: T, t: f64) -> T {
    windows
        .iter()
        .find(|&&(ts, te, _, _)| t >= ts - 1e-11 && t < te - 1e-11)
        .or_else(|| {
            windows
                .iter()
                .find(|&&(_, te, tp, _)| t >= te - 1e-11 && t < tp - 1e-11)
        })
        .map_or(default_notl, |&(_, _, _, n)| n)
}

fn accrued_at_fractional_day<T: Real>(
    bond: &StochasticCreditCallableBondSpec<T>,
    day_f: f64,
) -> Res<T> {
    if day_f >= (bond.redemption_date.days() as f64) - 1e-9 {
        return Ok(T::zero());
    }
    let mut acc = T::zero();
    for c in &bond.coupons {
        let (s, e, p) = (c.accrual_start, c.accrual_end, c.payment_date);
        let (sd, ed, pd) = (s.days() as f64, e.days() as f64, p.days() as f64);
        if day_f > sd + 1e-9 && day_f < ed - 1e-9 {
            let full = bond.coupon_dc.year_fraction(s, e, Some(s), Some(e));
            ensure!(
                full.is_finite() && full > 0.0,
                BadDate("invalid accrued dc")
            );
            let n_lo = (day_f.floor() as i32).clamp(s.days(), e.days() - 1);
            let frac = (day_f - n_lo as f64).clamp(0.0, 1.0);
            let yf = |d: i32| {
                if d <= s.days() {
                    0.0
                } else if d >= e.days() {
                    full
                } else {
                    bond.coupon_dc
                        .year_fraction(s, Date::from_days(d), Some(s), Some(e))
                }
            };
            let p0 = yf(n_lo);
            let part = if frac <= 1e-12 {
                p0
            } else {
                p0 + frac * (yf(n_lo + 1) - p0)
            };
            ensure!(
                part.is_finite() && part >= 0.0,
                BadDate("invalid accrued dc")
            );
            acc += c.amount * (part / full);
        } else if day_f >= ed - 1e-9 && day_f < pd - 1e-9 {
            acc += c.amount;
        }
    }
    Ok(acc)
}

// --- Unit Stretched Sinh Grids, Live-Scaled M-Matrix Operators & HV-ADI Solvers ---

#[derive(Clone, Debug)]
struct UnitSinhGrid1D {
    nodes: Vec<f64>,
    d1: Vec<[f64; 3]>,
    h: Vec<[f64; 2]>,
}

impl UnitSinhGrid1D {
    fn build(n: usize, stretch: f64, symmetric: bool) -> Res<Self> {
        let (inv, den) = (1.0 / stretch.sinh(), (n - 1) as f64);
        let nodes: Vec<f64> = (0..n)
            .map(|i| {
                let u = if symmetric {
                    2.0 * i as f64 / den - 1.0
                } else {
                    i as f64 / den
                };
                (stretch * u).sinh() * inv
            })
            .collect();
        let ok = n >= 4
            && nodes
                .windows(2)
                .all(|w| w[1] > w[0] && w[1].is_finite() && w[0].is_finite());
        ensure!(ok, Num("invalid unit grid"));
        let (mut d1, mut h) = (vec![[0.0; 3]; n], vec![[0.0; 2]; n]);
        for i in 1..n - 1 {
            let (hm, hp) = (nodes[i] - nodes[i - 1], nodes[i + 1] - nodes[i]);
            let s = hm + hp;
            h[i] = [hm, hp];
            d1[i] = [-hp / (hm * s), (hp - hm) / (hm * hp), hm / (hp * s)];
        }
        (h[0][1], h[n - 1][0]) = (nodes[1] - nodes[0], nodes[n - 1] - nodes[n - 2]);
        Ok(Self { nodes, d1, h })
    }
}

#[derive(Clone)]
struct TridiagOp<T: Real> {
    lo: Vec<T>,
    di: Vec<T>,
    up: Vec<T>,
}

#[inline]
fn ilin_interior<T: Real>(h: [f64; 2], scale: T, inv_s2: T, mu: T, two_d: T, kill: T) -> (T, T, T) {
    let (hm, hp, s) = (h[0], h[1], h[0] + h[1]);
    let td = ilin_two_d_eff(two_d, mu * scale * hm.max(hp));
    let l = (td - mu * scale * hp) * inv_s2 / (hm * s);
    let u = (td + mu * scale * hm) * inv_s2 / (hp * s);
    (l, -(l + u) - kill, u)
}

impl<T: Real> TridiagOp<T> {
    fn build_x(gx: &UnitSinhGrid1D, xs: T, kr: T, sr: T) -> Self {
        let n = gx.nodes.len();
        let (mut lo, mut di, mut up) = (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
        let (td0, inv_s2) = (sr * sr, T::one() / (xs * xs));
        let u0 = kr * (-gx.nodes[0] / gx.h[0][1]);
        (up[0], di[0]) = (u0, -u0 - xs * gx.nodes[0]);
        let ln = kr * (gx.nodes[n - 1] / gx.h[n - 1][0]);
        (lo[n - 1], di[n - 1]) = (ln, -ln - xs * gx.nodes[n - 1]);
        for i in 1..n - 1 {
            let x = xs * gx.nodes[i];
            (lo[i], di[i], up[i]) = ilin_interior(gx.h[i], xs, inv_s2, -kr * x, td0, x);
        }
        Self { lo, di, up }
    }

    fn build_y(gy: &UnitSinhGrid1D, ys: T, kl: T, tl: T, sl: T, gamma: T) -> Self {
        let n = gy.nodes.len();
        let (mut lo, mut di, mut up) = (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
        let (s2, inv_s) = (sl * sl, T::one() / ys);
        let inv_s2 = inv_s * inv_s;
        let u0 = (kl * tl) * inv_s / gy.h[0][1];
        (up[0], di[0]) = (u0, -u0);
        let yn = ys * gy.nodes[n - 1];
        let mu_n = kl * (tl - yn);
        if mu_n.val() <= 0.0 {
            let ln = (-mu_n) * inv_s / gy.h[n - 1][0];
            (lo[n - 1], di[n - 1]) = (ln, -ln - gamma * yn);
        } else {
            di[n - 1] = -gamma * yn;
        }
        for j in 1..n - 1 {
            let y = ys * gy.nodes[j];
            (lo[j], di[j], up[j]) =
                ilin_interior(gy.h[j], ys, inv_s2, kl * (tl - y), s2 * y, gamma * y);
        }
        Self { lo, di, up }
    }
}

struct TridiagFactor<T: Real> {
    n: usize,
    lo: Vec<T>,
    inv_piv: Vec<T>,
    c_prime: Vec<T>,
}

impl<T: Real> TridiagFactor<T> {
    fn factorize(op: &TridiagOp<T>, factor: T, tpose: bool) -> Res<Self> {
        let n = op.di.len();
        let (mut lo, mut inv_piv, mut c_prime) =
            (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
        let d0 = T::one() - factor * op.di[0];
        ensure!(
            fin(d0) && d0.val().abs() > 1e-30,
            Num("singular tridiagonal pivot")
        );
        inv_piv[0] = T::one() / d0;
        if n > 1 {
            c_prime[0] = (-factor * if tpose { op.lo[1] } else { op.up[0] }) * inv_piv[0];
        }
        for i in 1..n {
            lo[i] = -factor * if tpose { op.up[i - 1] } else { op.lo[i] };
            let piv = (T::one() - factor * op.di[i]) - lo[i] * c_prime[i - 1];
            ensure!(
                fin(piv) && piv.val().abs() > 1e-30,
                Num("singular tridiagonal pivot")
            );
            inv_piv[i] = T::one() / piv;
            if i + 1 < n {
                c_prime[i] = (-factor * if tpose { op.lo[i + 1] } else { op.up[i] }) * inv_piv[i];
            }
        }
        Ok(Self {
            n,
            lo,
            inv_piv,
            c_prime,
        })
    }

    fn pair(ax: &TridiagOp<T>, ay: &TridiagOp<T>, fac: T, tpose: bool) -> Res<(Self, Self)> {
        Ok((
            Self::factorize(ax, fac, tpose)?,
            Self::factorize(ay, fac, tpose)?,
        ))
    }

    #[inline]
    fn solve_axis(&self, rhs: &[T], out: &mut [T], base: usize, stride: usize) {
        out[base] = rhs[base] * self.inv_piv[0];
        for i in 1..self.n {
            let idx = base + i * stride;
            out[idx] = (rhs[idx] - self.lo[i] * out[idx - stride]) * self.inv_piv[i];
        }
        for i in (0..self.n - 1).rev() {
            let idx = base + i * stride;
            out[idx] -= self.c_prime[i] * out[idx + stride];
        }
    }
}

struct AdiWorkspace<T: Real> {
    a: [Vec<T>; 3],
    y: [Vec<T>; 3],
    b: [Vec<T>; 3],
    rhs: Vec<T>,
}

impl<T: Real> AdiWorkspace<T> {
    fn new(nx: usize, ny: usize) -> Self {
        let z = || vec![T::zero(); nx * ny];
        Self {
            a: [z(), z(), z()],
            y: [z(), z(), z()],
            b: [z(), z(), z()],
            rhs: z(),
        }
    }
}

struct StepOps<'a, T: Real>(
    &'a UnitSinhGrid1D,
    &'a UnitSinhGrid1D,
    &'a [f64],
    &'a TridiagOp<T>,
    &'a TridiagOp<T>,
    T,
);

fn apply_tridiag_2d<T: Real, const TPOSE: bool, const ALONG_Y: bool>(
    v: &[T],
    op: &TridiagOp<T>,
    nx: usize,
    ny: usize,
    out: &mut [T],
) {
    if TPOSE {
        out.fill(T::zero());
    }
    let (outer, inner, o_str, i_str) = if ALONG_Y {
        (nx, ny, ny, 1)
    } else {
        (ny, nx, 1, ny)
    };
    for o in 0..outer {
        let base = o * o_str;
        for k in 0..inner {
            let idx = base + k * i_str;
            if TPOSE {
                let w = v[idx];
                out[idx] += op.di[k] * w;
                if k > 0 {
                    out[idx - i_str] += op.lo[k] * w;
                }
                if k + 1 < inner {
                    out[idx + i_str] += op.up[k] * w;
                }
            } else {
                let mut a = op.di[k] * v[idx];
                if k > 0 {
                    a += op.lo[k] * v[idx - i_str];
                }
                if k + 1 < inner {
                    a += op.up[k] * v[idx + i_str];
                }
                out[idx] = a;
            }
        }
    }
}

impl<T: Real> StepOps<'_, T> {
    fn dims(&self) -> (usize, usize) {
        (self.0.nodes.len(), self.1.nodes.len())
    }

    fn apply_a0<const TPOSE: bool>(&self, v: &[T], out: &mut [T]) {
        let (nx, ny) = self.dims();
        out.fill(T::zero());
        if self.5.val() == 0.0 && !self.5.has_nonzero_derivative_lanes() {
            return;
        }
        for i in 1..nx - 1 {
            let ([xm, x0, xp], rm, r0, rp) = (self.0.d1[i], (i - 1) * ny, i * ny, (i + 1) * ny);
            for j in 1..ny - 1 {
                let ([ym, y0, yp], c0) = (self.1.d1[j], self.5 * self.2[j]);
                if TPOSE {
                    let cw = c0 * v[r0 + j];
                    for (jj, wj) in [(j - 1, ym), (j, y0), (j + 1, yp)] {
                        let c = cw * wj;
                        out[rm + jj] += c * xm;
                        out[r0 + jj] += c * x0;
                        out[rp + jj] += c * xp;
                    }
                } else {
                    let djm = v[rm + j - 1] * xm + v[r0 + j - 1] * x0 + v[rp + j - 1] * xp;
                    let dj0 = v[rm + j] * xm + v[r0 + j] * x0 + v[rp + j] * xp;
                    let djp = v[rm + j + 1] * xm + v[r0 + j + 1] * x0 + v[rp + j + 1] * xp;
                    out[r0 + j] = c0 * (djm * ym + dj0 * y0 + djp * yp);
                }
            }
        }
    }

    fn solve_xy(
        &self,
        b: (&TridiagFactor<T>, &TridiagFactor<T>),
        rhs1: &[T],
        a2: &[T],
        th_h: f64,
        tmp: (&mut [T], &mut [T]),
        out: &mut [T],
    ) {
        let (nx, ny) = self.dims();
        for j in 0..ny {
            b.0.solve_axis(rhs1, tmp.0, j, ny);
        }
        for k in 0..nx * ny {
            tmp.1[k] = tmp.0[k] - a2[k] * th_h;
        }
        for i in 0..nx {
            b.1.solve_axis(tmp.1, out, i * ny, 1);
        }
    }

    fn solve_xy_t(
        &self,
        bt: (&TridiagFactor<T>, &TridiagFactor<T>),
        src: &[T],
        y2: &mut [T],
        y1: &mut [T],
    ) {
        let (nx, ny) = self.dims();
        for i in 0..nx {
            bt.1.solve_axis(src, y2, i * ny, 1);
        }
        for j in 0..ny {
            bt.0.solve_axis(y2, y1, j, ny);
        }
    }

    fn hv_backward(
        &self,
        u: &mut [T],
        b: (&TridiagFactor<T>, &TridiagFactor<T>),
        h: f64,
        theta: f64,
        g: (Option<&[T]>, Option<&[T]>),
        ws: &mut AdiWorkspace<T>,
    ) {
        let (nx, ny) = self.dims();
        let (n, th_h, half_h) = (nx * ny, theta * h, 0.5 * h);
        self.apply_a0::<false>(u, &mut ws.a[0]);
        apply_tridiag_2d::<T, false, false>(u, self.3, nx, ny, &mut ws.a[1]);
        apply_tridiag_2d::<T, false, true>(u, self.4, nx, ny, &mut ws.a[2]);
        for k in 0..n {
            ws.y[0][k] =
                u[k] + (ws.a[0][k] + ws.a[1][k] + ws.a[2][k] + g.0.map_or(T::zero(), |s| s[k])) * h;
            ws.rhs[k] = ws.y[0][k] - ws.a[1][k] * th_h;
        }
        let [_, y1, y2] = &mut ws.y;
        self.solve_xy(b, &ws.rhs, &ws.a[2], th_h, (y1, &mut ws.b[0]), y2);
        self.apply_a0::<false>(&ws.y[2], &mut ws.b[0]);
        apply_tridiag_2d::<T, false, false>(&ws.y[2], self.3, nx, ny, &mut ws.b[1]);
        apply_tridiag_2d::<T, false, true>(&ws.y[2], self.4, nx, ny, &mut ws.b[2]);
        for k in 0..n {
            let dg = g.0.zip(g.1).map_or(T::zero(), |(s0, s1)| s1[k] - s0[k]);
            let dl = (ws.b[0][k] - ws.a[0][k])
                + (ws.b[1][k] - ws.a[1][k])
                + (ws.b[2][k] - ws.a[2][k])
                + dg;
            ws.rhs[k] = (ws.y[0][k] + dl * half_h) - ws.b[1][k] * th_h;
        }
        self.solve_xy(b, &ws.rhs, &ws.b[2], th_h, (&mut ws.y[1], &mut ws.a[0]), u);
    }

    fn douglas_rannacher(
        &self,
        u: &mut [T],
        b: (&TridiagFactor<T>, &TridiagFactor<T>),
        h: f64,
        g_mid: Option<&[T]>,
        ws: &mut AdiWorkspace<T>,
    ) {
        let (nx, ny) = self.dims();
        self.apply_a0::<false>(u, &mut ws.a[0]);
        apply_tridiag_2d::<T, false, true>(u, self.4, nx, ny, &mut ws.a[2]);
        for k in 0..nx * ny {
            ws.rhs[k] = u[k] + (ws.a[0][k] + ws.a[2][k] + g_mid.map_or(T::zero(), |s| s[k])) * h;
        }
        self.solve_xy(b, &ws.rhs, &ws.a[2], h, (&mut ws.y[1], &mut ws.b[0]), u);
    }

    fn hv_adjoint_forward(
        &self,
        p: &mut [T],
        bt: (&TridiagFactor<T>, &TridiagFactor<T>),
        h: f64,
        theta: f64,
        ws: &mut AdiWorkspace<T>,
    ) {
        let (nx, ny) = self.dims();
        let (n, th_h, half_h) = (nx * ny, theta * h, 0.5 * h);
        let [y0, y1, y2] = &mut ws.y;
        self.solve_xy_t(bt, p, y2, y1);
        apply_tridiag_2d::<T, true, true>(y2, self.4, nx, ny, &mut ws.b[2]);
        self.apply_a0::<true>(y1, &mut ws.a[0]);
        apply_tridiag_2d::<T, true, false>(y1, self.3, nx, ny, &mut ws.a[1]);
        apply_tridiag_2d::<T, true, true>(y1, self.4, nx, ny, &mut ws.a[2]);
        for k in 0..n {
            let at = ws.a[0][k] + ws.a[1][k] + ws.a[2][k];
            (ws.rhs[k], p[k], y0[k]) = (
                at * half_h - (ws.a[1][k] + ws.b[2][k]) * th_h,
                -at * half_h,
                y1[k],
            );
        }
        self.solve_xy_t(bt, &ws.rhs, y2, y1);
        apply_tridiag_2d::<T, true, true>(y2, self.4, nx, ny, &mut ws.b[2]);
        apply_tridiag_2d::<T, true, false>(y1, self.3, nx, ny, &mut ws.b[1]);
        for k in 0..n {
            y0[k] += y1[k];
            p[k] -= (ws.b[2][k] + ws.b[1][k]) * th_h;
        }
        self.apply_a0::<true>(y0, &mut ws.a[0]);
        apply_tridiag_2d::<T, true, false>(y0, self.3, nx, ny, &mut ws.a[1]);
        apply_tridiag_2d::<T, true, true>(y0, self.4, nx, ny, &mut ws.a[2]);
        for k in 0..n {
            p[k] += y0[k] + (ws.a[0][k] + ws.a[1][k] + ws.a[2][k]) * h;
        }
    }
}

fn hv_1d_x_adjoint_step<T: Real>(
    q: &mut [T],
    ax: &TridiagOp<T>,
    b1_t: &TridiagFactor<T>,
    h: f64,
    theta: f64,
) {
    let (n, th_h, half_h) = (ax.di.len(), theta * h, 0.5 * h);
    let [mut w, mut at, mut y1, mut y0] = std::array::from_fn(|_| vec![T::zero(); n]);
    b1_t.solve_axis(q, &mut w, 0, 1);
    apply_tridiag_2d::<T, true, false>(&w, ax, n, 1, &mut at);
    for i in 0..n {
        (y1[i], q[i], y0[i]) = (at[i] * (half_h - th_h), -at[i] * half_h, w[i]);
    }
    b1_t.solve_axis(&y1, &mut w, 0, 1);
    apply_tridiag_2d::<T, true, false>(&w, ax, n, 1, &mut at);
    for i in 0..n {
        y0[i] += w[i];
        q[i] -= at[i] * th_h;
    }
    apply_tridiag_2d::<T, true, false>(&y0, ax, n, 1, &mut at);
    for i in 0..n {
        q[i] += y0[i] + at[i] * h;
    }
}

// --- Pre-Resolved Bond Grid & Calibrated 2D Model Context ---

#[derive(Clone, Copy)]
struct MwTerm<T: Real> {
    spread: T,
    floor_d: T,
    rf_after: T,
    shift: T,
    w_ex: T,
}

impl<T: Real> MwTerm<T> {
    fn freeze_to<U: Real>(&self) -> MwTerm<U> {
        let f = |x: T| U::from_f64(x.val());
        MwTerm {
            spread: f(self.spread),
            floor_d: f(self.floor_d),
            rf_after: f(self.rf_after),
            shift: f(self.shift),
            w_ex: f(self.w_ex),
        }
    }
}

#[derive(Clone)]
struct K0ExerciseStep<T: Real> {
    call: Option<T>,
    put: Option<T>,
    mw: Vec<MwTerm<T>>,
    /// For `RecoveryOfTreasury` on collapsed future `ex_d > as_of` (`m > 1`),
    /// pre-exercise default recovery scale `recovery_rate * (1 - q_ex)` applied to `P_rf(0, x) + frt_rf_after`.
    frt_rec_scale: T,
    frt_rf_after: T,
}

impl<T: Real> K0ExerciseStep<T> {
    fn freeze_to<U: Real>(&self) -> K0ExerciseStep<U> {
        let f = |x: T| U::from_f64(x.val());
        K0ExerciseStep {
            call: self.call.map(f),
            put: self.put.map(f),
            mw: self.mw.iter().map(MwTerm::freeze_to).collect(),
            frt_rec_scale: f(self.frt_rec_scale),
            frt_rf_after: f(self.frt_rf_after),
        }
    }
}

#[derive(Clone)]
struct ResolvedSsrdBondGrid<T: Real> {
    times: Vec<f64>,
    p_ref_grid: Vec<T>,
    q_surv_grid: Vec<T>,
    cf_at_grid: Vec<T>,
    cf_indices: Vec<usize>,
    redemption_amount: T,
    terminal_cash: T,
    /// Credit-weighted $t = 0^+$ cashflows entitled by `c.payment_date > as_of`
    /// whose `curve_dc` year fraction collapses to $\le 10^{-11}$ (e.g. `Thirty360` 30th -> 31st).
    immediate_cash: T,
    /// Per-date collapsed-time coupons `(payment_date, raw_amount, weighted_amount)`.
    immediate_coupons: Vec<(Date, T, T)>,
    /// Credit-weighted redemption (+ FRP recovery if any) when `t_red <= 1e-11` (`m == 1`).
    m1_redemption_cash: T,
    /// Ordered per-date collapsed exercise steps at $k = 0$ (both `m == 1` and `m > 1`).
    k0_collapsed_steps: Vec<K0ExerciseStep<T>>,
    notional_at_grid: Vec<T>,
    call_at_grid: Vec<Option<T>>,
    put_at_grid: Vec<Option<T>>,
    mw_at_grid: Vec<Vec<MwTerm<T>>>,
    accrued_as_of: T,
    has_calls: bool,
    has_puts: bool,
    has_credit: bool,
    smooth_eps: Option<f64>,
}

impl<T: Real> ResolvedSsrdBondGrid<T> {
    fn matured() -> Self {
        let (z, o) = (T::zero(), T::one());
        Self {
            times: vec![0.0],
            p_ref_grid: vec![o],
            q_surv_grid: vec![o],
            cf_at_grid: vec![z],
            cf_indices: Vec::new(),
            redemption_amount: z,
            terminal_cash: z,
            immediate_cash: z,
            immediate_coupons: Vec::new(),
            m1_redemption_cash: z,
            k0_collapsed_steps: Vec::new(),
            notional_at_grid: vec![z],
            call_at_grid: vec![None],
            put_at_grid: vec![None],
            mw_at_grid: vec![Vec::new()],
            accrued_as_of: z,
            has_calls: false,
            has_puts: false,
            has_credit: false,
            smooth_eps: None,
        }
    }

    fn freeze_to<U: Real>(&self) -> ResolvedSsrdBondGrid<U> {
        let f = |x: T| U::from_f64(x.val());
        ResolvedSsrdBondGrid {
            times: self.times.clone(),
            p_ref_grid: freeze_vec(&self.p_ref_grid),
            q_surv_grid: freeze_vec(&self.q_surv_grid),
            cf_at_grid: freeze_vec(&self.cf_at_grid),
            cf_indices: self.cf_indices.clone(),
            redemption_amount: f(self.redemption_amount),
            terminal_cash: f(self.terminal_cash),
            immediate_cash: f(self.immediate_cash),
            immediate_coupons: self
                .immediate_coupons
                .iter()
                .map(|&(d, raw, w)| (d, f(raw), f(w)))
                .collect(),
            m1_redemption_cash: f(self.m1_redemption_cash),
            k0_collapsed_steps: self
                .k0_collapsed_steps
                .iter()
                .map(K0ExerciseStep::freeze_to)
                .collect(),
            notional_at_grid: freeze_vec(&self.notional_at_grid),
            call_at_grid: self.call_at_grid.iter().map(|o| o.map(f)).collect(),
            put_at_grid: self.put_at_grid.iter().map(|o| o.map(f)).collect(),
            mw_at_grid: self
                .mw_at_grid
                .iter()
                .map(|v| v.iter().map(MwTerm::freeze_to).collect())
                .collect(),
            accrued_as_of: f(self.accrued_as_of),
            has_calls: self.has_calls,
            has_puts: self.has_puts,
            has_credit: self.has_credit,
            smooth_eps: self.smooth_eps,
        }
    }

    fn immediate_cash_after(&self, cutoff: Date) -> T {
        self.immediate_coupons
            .iter()
            .filter(|&&(d, _, _)| d > cutoff)
            .fold(T::zero(), |acc, &(_, _, w)| acc + w)
    }

    fn european_option_payoff_at_m1(
        &self,
        option: &EuropeanRiskyBondOptionSpec<T>,
        as_of: Date,
    ) -> Res<T> {
        if as_of >= option.bond.redemption_date {
            return Ok(T::zero());
        }
        let v_bond = self.m1_redemption_cash + self.immediate_cash_after(option.expiry_date);
        let strike_d = option
            .strike
            .to_dirty(option.bond.accrued_interest_at(option.expiry_date)?);
        let raw = if option.is_call {
            v_bond - strike_d
        } else {
            strike_d - v_bond
        };
        Ok(smax(raw, T::zero(), self.smooth_eps))
    }

    fn filtered_events(&self, keep_calls: bool, keep_puts: bool) -> Self {
        let m = self.times.len();
        let mut out = self.clone();
        if !keep_calls {
            out.call_at_grid = vec![None; m];
            out.mw_at_grid = vec![Vec::new(); m];
            for step in &mut out.k0_collapsed_steps {
                step.call = None;
                step.mw.clear();
            }
            out.has_calls = false;
        }
        if !keep_puts {
            out.put_at_grid = vec![None; m];
            for step in &mut out.k0_collapsed_steps {
                step.put = None;
            }
            out.has_puts = false;
        }
        if m <= 1 {
            let mut v = self.cf_at_grid[0];
            for step in out.k0_collapsed_steps.iter().rev() {
                if let Some(put) = step.put {
                    v = smax(v, put, self.smooth_eps);
                }
                if let Some(call) = step.call {
                    v = smin(v, call, self.smooth_eps);
                }
            }
            out.terminal_cash = v;
        } else {
            let mut p = self.redemption_amount;
            if let Some(put) = out.put_at_grid[m - 1] {
                p = smax(p, put, self.smooth_eps);
            }
            if let Some(call) = out.call_at_grid[m - 1] {
                p = smin(p, call, self.smooth_eps);
            }
            out.terminal_cash = (self.cf_at_grid[m - 1] - self.redemption_amount) + p;
        }
        out
    }

    fn expiry_index(&self, t_exp: f64) -> Res<usize> {
        let k = nearest_grid_idx(&self.times, t_exp);
        ensure!(
            (self.times[k] - t_exp).abs() <= 1e-9,
            BadDate("expiry not on grid")
        );
        Ok(k)
    }

    fn rannacher_mask(&self) -> Vec<bool> {
        let m = self.times.len();
        let ex = |k: usize| {
            self.call_at_grid[k].is_some()
                || self.put_at_grid[k].is_some()
                || !self.mw_at_grid[k].is_empty()
        };
        (0..m.saturating_sub(1))
            .map(|k| ex(k + 1) && (k + 2 >= m || !ex(k + 2)))
            .collect()
    }
}

fn nearest_grid_idx(times: &[f64], target: f64) -> usize {
    let (m, p) = (times.len(), times.partition_point(|&x| x < target));
    if p == 0 {
        0
    } else if p >= m || (times[p - 1] - target).abs() <= (times[p] - target).abs() {
        p - 1
    } else {
        p
    }
}

fn recovery_gamma_and_src<T: Real>(
    mode: StochasticCreditRecoveryMode,
    rec: T,
    has_credit: bool,
) -> (T, bool) {
    if !has_credit {
        return (T::zero(), false);
    }
    match mode {
        StochasticCreditRecoveryMode::RecoveryOfMarketValue => (T::one() - rec, false),
        _ => (
            T::one(),
            rec.val() != 0.0 || rec.has_nonzero_derivative_lanes(),
        ),
    }
}

fn collapsed_cf_weight<T: Real>(q: T, recovery_rate: T, mode: StochasticCreditRecoveryMode) -> T {
    use StochasticCreditRecoveryMode as Rm;
    match mode {
        Rm::RecoveryOfPar => q,
        Rm::RecoveryOfTreasury => q + recovery_rate * (T::one() - q),
        Rm::RecoveryOfMarketValue => {
            let gamma = T::one() - recovery_rate;
            if (gamma.val() == 0.0 && !gamma.has_nonzero_derivative_lanes())
                || ((q.val() - 1.0).abs() <= 1e-15 && !q.has_nonzero_derivative_lanes())
            {
                T::one()
            } else {
                q.pow(gamma)
            }
        }
    }
}

struct GridBuildOpts<'a, T: Real>(
    usize,
    &'a [Date],
    &'a [f64],
    Option<f64>,
    Option<f64>,
    T,
    StochasticCreditRecoveryMode,
);

/// Computes an exact primal upper bound on `x_scale` over `[0, t_red]` so time-grid
/// construction guarantees the M-matrix stability bound $\max(\theta_{\mathrm{HV}}, 1) \Delta t\, x_{\mathrm{scale}} \le 0.5 < 1$.
fn max_dt_for_m_matrix<T: Real>(
    model: &SsrdRateCreditModel<T>,
    config: &StochasticCreditPdeConfig,
    t_red: f64,
) -> Res<Option<f64>> {
    if t_red <= 1e-11 {
        return Ok(None);
    }
    let mut probe = vec![0.0, t_red];
    for &kt in &model.rate_vol_times {
        if kt > 1e-11 && kt < t_red - 1e-11 {
            probe.push(kt);
        }
    }
    probe.sort_by(f64::total_cmp);
    probe.dedup_by(|b, a| (*b - *a).abs() <= 1e-11);
    let (vx_p, _, _) = model.freeze_to::<f64>().rate_moments_on_grid(&probe)?;
    let vx_max = vx_p.into_iter().fold(0.0_f64, f64::max);
    let x_scale = if vx_max > 1e-12 {
        (vx_max.sqrt() * config.x_std_devs).max(0.05)
    } else {
        0.05
    };
    Ok(Some(0.5 / (config.hv_theta.max(1.0) * x_scale)))
}

#[allow(clippy::too_many_arguments)]
fn build_k0_collapsed_steps<T: Real>(
    bond: &StochasticCreditCallableBondSpec<T>,
    as_of: Date,
    cand_dates: &[Date],
    immediate_coupons: &[(Date, T, T)],
    credit_curve: Option<&BondCreditCurve<T>>,
    t_cr: f64,
    q_cr: T,
    recovery_rate: T,
    recovery_mode: StochasticCreditRecoveryMode,
    redemption_at_k0: Option<T>,
    eps: Option<f64>,
) -> Res<(Vec<K0ExerciseStep<T>>, bool, bool)> {
    use StochasticCreditCallPutEvent::*;
    let (mut steps, mut has_calls, mut has_puts) = (Vec::new(), false, false);
    for &ex_d in cand_dates {
        let (mut paid_before, mut rf_after) = (T::zero(), T::zero());
        for &(d, raw, w) in immediate_coupons {
            if d <= ex_d {
                paid_before += w;
            } else {
                rf_after += raw;
            }
        }
        let (w_ex, rec_ex, frt_rec_scale) = if ex_d == as_of || credit_curve.is_none() {
            (T::one(), T::zero(), T::zero())
        } else {
            let t_cr_ex = credit_time_rel_at_day(credit_curve, t_cr, ex_d.days() as f64)?;
            let q_ex = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_ex)?;
            match recovery_mode {
                StochasticCreditRecoveryMode::RecoveryOfPar => (
                    q_ex,
                    recovery_rate * bond.notional * (T::one() - q_ex),
                    T::zero(),
                ),
                StochasticCreditRecoveryMode::RecoveryOfTreasury => {
                    let scale = recovery_rate * (T::one() - q_ex);
                    if let Some(red_amt) = redemption_at_k0 {
                        (q_ex, scale * (red_amt + rf_after), T::zero())
                    } else {
                        (q_ex, T::zero(), scale)
                    }
                }
                StochasticCreditRecoveryMode::RecoveryOfMarketValue => (
                    collapsed_cf_weight(q_ex, recovery_rate, recovery_mode),
                    T::zero(),
                    T::zero(),
                ),
            }
        };
        let shift = paid_before + rec_ex;
        let acc_d = bond.accrued_interest_at(ex_d)?;
        let (mut call_d, mut put_d, mut mw_d) = (None::<T>, None::<T>, Vec::new());
        for ev in &bond.events {
            let (s_d, e_d) = ev.dates();
            if ex_d < s_d || ex_d > e_d {
                continue;
            }
            match *ev {
                Call { strike, .. } => {
                    let dk = shift + w_ex * strike.to_dirty(acc_d);
                    call_d = Some(call_d.map_or(dk, |p| smin(p, dk, eps)));
                }
                Put { strike, .. } => {
                    let dk = shift + w_ex * strike.to_dirty(acc_d);
                    put_d = Some(put_d.map_or(dk, |p| smax(p, dk, eps)));
                }
                MakeWholeCall {
                    make_whole_spread: spread,
                    par_floor,
                    ..
                } => {
                    let fd = par_floor.to_dirty(acc_d);
                    if let Some(red_amt) = redemption_at_k0 {
                        let k_d = if ex_d < bond.redemption_date {
                            smax(fd, red_amt + rf_after, eps)
                        } else {
                            fd
                        };
                        let k_cum = shift + w_ex * k_d;
                        call_d = Some(call_d.map_or(k_cum, |p| smin(p, k_cum, eps)));
                    } else {
                        mw_d.push(MwTerm {
                            spread,
                            floor_d: fd,
                            rf_after,
                            shift,
                            w_ex,
                        });
                    }
                }
            }
        }
        if let (Some(p), Some(c)) = (put_d, call_d) {
            ensure!(
                p.val() <= c.val() + 1e-12,
                BadIn("put strike > call strike")
            );
        }
        if call_d.is_some() || put_d.is_some() || !mw_d.is_empty() {
            has_calls |= call_d.is_some() || !mw_d.is_empty();
            has_puts |= put_d.is_some();
            steps.push(K0ExerciseStep {
                call: call_d,
                put: put_d,
                mw: mw_d,
                frt_rec_scale,
                frt_rf_after: rf_after,
            });
        }
    }
    Ok((steps, has_calls, has_puts))
}

fn build_resolved_ssrd_grid<T: Real, C: YieldTermStructure<T> + ?Sized>(
    bond: &StochasticCreditCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
    opts: GridBuildOpts<'_, T>,
) -> Res<ResolvedSsrdBondGrid<T>> {
    use StochasticCreditCallPutEvent::*;
    bond.validate()?;
    let (recovery_rate, recovery_mode) = (opts.5, opts.6);
    ensure!(
        fin_nonneg(recovery_rate) && recovery_rate.val() <= 1.0,
        BadIn("invalid recovery/OAS")
    );
    let (t_ref, df_ref, t_cr, q_cr) =
        resolve_curve_anchors(as_of, reference_curve, curve_dc, credit_curve)?;
    let t_rel = |d: Date| -> Res<f64> { signed_yf(curve_dc, as_of, d) };
    if as_of >= bond.redemption_date {
        return Ok(ResolvedSsrdBondGrid::matured());
    }
    let accrued_as_of = bond.accrued_interest_at(as_of)?;
    let t_red = t_rel(bond.redemption_date)?.max(0.0);

    // Date-entitled future bond whose curve_dc year fraction collapses to <= 1e-11
    // (e.g. Thirty360 30th -> 31st, Act365NoLeap Feb 28 -> Feb 29, Business252 Sat -> Sun):
    // retain credit-survival/recovery-weighted redemption + entitled coupons + active exercise.
    if t_red <= 1e-11 {
        let t_cr_red =
            credit_time_rel_at_day(credit_curve, t_cr, bond.redemption_date.days() as f64)?;
        let q_red = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_red)?;
        let frp_rec = if credit_curve.is_some()
            && recovery_mode == StochasticCreditRecoveryMode::RecoveryOfPar
        {
            recovery_rate * bond.notional * (T::one() - q_red)
        } else {
            T::zero()
        };
        let m1_redemption_cash = bond.redemption_amount
            * collapsed_cf_weight(q_red, recovery_rate, recovery_mode)
            + frp_rec;
        let mut immediate_coupons = Vec::new();
        let mut imm_sum = T::zero();
        for c in &bond.coupons {
            if c.payment_date > as_of {
                let t_cr_p =
                    credit_time_rel_at_day(credit_curve, t_cr, c.payment_date.days() as f64)?;
                let q_p = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_p)?;
                let w_amt = c.amount * collapsed_cf_weight(q_p, recovery_rate, recovery_mode);
                immediate_coupons.push((c.payment_date, c.amount, w_amt));
                imm_sum += w_amt;
            }
        }
        let straight_terminal = m1_redemption_cash + imm_sum;
        let eps = opts.3;
        let mut cand_dates = vec![as_of, bond.redemption_date];
        for &(d, _, _) in &immediate_coupons {
            cand_dates.push(d);
        }
        for ev in &bond.events {
            let (s_d, e_d) = ev.dates();
            if e_d >= as_of {
                cand_dates.push(s_d.max(as_of).min(bond.redemption_date));
                cand_dates.push(e_d.max(as_of).min(bond.redemption_date));
            }
        }
        cand_dates.sort();
        cand_dates.dedup();
        let (k0_collapsed_steps, has_calls, has_puts) = build_k0_collapsed_steps(
            bond,
            as_of,
            &cand_dates,
            &immediate_coupons,
            credit_curve,
            t_cr,
            q_cr,
            recovery_rate,
            recovery_mode,
            Some(bond.redemption_amount),
            eps,
        )?;
        let mut terminal_cash = straight_terminal;
        for step in k0_collapsed_steps.iter().rev() {
            if let Some(put) = step.put {
                terminal_cash = smax(terminal_cash, put, eps);
            }
            if let Some(call) = step.call {
                terminal_cash = smin(terminal_cash, call, eps);
            }
        }
        return Ok(ResolvedSsrdBondGrid {
            times: vec![0.0],
            p_ref_grid: vec![T::one()],
            q_surv_grid: vec![T::one()],
            cf_at_grid: vec![straight_terminal],
            cf_indices: Vec::new(),
            redemption_amount: bond.redemption_amount,
            terminal_cash,
            immediate_cash: T::zero(),
            immediate_coupons,
            m1_redemption_cash,
            k0_collapsed_steps,
            notional_at_grid: vec![bond.notional],
            call_at_grid: vec![None],
            put_at_grid: vec![None],
            mw_at_grid: vec![Vec::new()],
            accrued_as_of,
            has_calls,
            has_puts,
            has_credit: credit_curve.is_some(),
            smooth_eps: eps,
        });
    }

    let (d0_ref, d1_ref) = (as_of.days() as f64, bond.redemption_date.days() as f64);
    // 1. Collect exact Date anchors first so non-date knots interpolate piecewise-linearly
    //    between adjacent date anchors and days[k] stays strictly monotone across coupons.
    let mut date_anchors: Vec<(f64, f64)> = vec![(0.0, d0_ref), (t_red, d1_ref)];
    for &d in opts.1 {
        if d > as_of && d < bond.redemption_date {
            let td = t_rel(d)?.clamp(0.0, t_red);
            if td > 1e-11 && td < t_red - 1e-11 {
                date_anchors.push((td, d.days() as f64));
            }
        }
    }

    let mut cwin = Vec::with_capacity(bond.coupons.len());
    let mut cpay = Vec::with_capacity(bond.coupons.len());
    for c in &bond.coupons {
        let (ts, te, tp) = (
            t_rel(c.accrual_start)?,
            t_rel(c.accrual_end)?,
            t_rel(c.payment_date)?,
        );
        cwin.push((ts, te, tp, c.notional));
        cpay.push((c.payment_date, tp, c.amount));
        if c.payment_date > as_of && tp > 1e-11 {
            date_anchors.push((tp.min(t_red), c.payment_date.days() as f64));
        }
        if c.payment_date > c.accrual_end && c.accrual_end > as_of && te > 1e-11 {
            date_anchors.push((te.min(t_red), c.accrual_end.days() as f64));
        }
    }

    let mut evs = Vec::new();
    for ev in &bond.events {
        let (s_d, e_d) = ev.dates();
        if e_d < as_of {
            continue;
        }
        let (sd, ed) = (s_d.max(as_of), e_d.max(as_of));
        let (ts, te) = (t_rel(sd)?.clamp(0.0, t_red), t_rel(ed)?.clamp(0.0, t_red));
        date_anchors.extend([(ts, sd.days() as f64), (te, ed.days() as f64)]);
        evs.push((ts, te, *ev));
    }

    date_anchors.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    date_anchors.dedup_by(|b, a| (b.0 - a.0).abs() <= 1e-11);

    let interp_day = |kt: f64| -> f64 {
        let idx = date_anchors.partition_point(|&(t, _)| t <= kt);
        if idx == 0 {
            date_anchors[0].1
        } else if idx >= date_anchors.len() {
            date_anchors[date_anchors.len() - 1].1
        } else {
            let (t0, d0) = date_anchors[idx - 1];
            let (t1, d1) = date_anchors[idx];
            if t1 - t0 <= 1e-12 {
                d0
            } else {
                d0 + (d1 - d0) * ((kt - t0) / (t1 - t0))
            }
        }
    };

    let mut raw: Vec<(f64, f64, bool)> = date_anchors.iter().map(|&(t, d)| (t, d, true)).collect();
    let t_cr_red = credit_time_rel_at_day(credit_curve, t_cr, d1_ref)?;
    for kt in opts
        .2
        .iter()
        .copied()
        .chain(credit_curve_knots(credit_curve, t_cr, t_cr_red, t_red))
    {
        if kt > 1e-11 && kt < t_red - 1e-11 {
            raw.push((kt, interp_day(kt), false));
        }
    }

    raw.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.2.cmp(&a.2)));
    raw.dedup_by(|b, a| {
        let dup = (b.0 - a.0).abs() <= 1e-11;
        if dup && !a.2 && b.2 {
            (a.1, a.2) = (b.1, true);
        }
        dup
    });

    let (mut times, mut days) = (vec![raw[0].0], vec![raw[0].1]);
    for w in raw.windows(2) {
        let dt = w[1].0 - w[0].0;
        if dt > 1e-11 {
            let n_sub_cfg = (dt * opts.0 as f64).ceil() as usize;
            let n_sub_m = opts.4.map_or(1, |md| (dt / md).ceil() as usize);
            let n_sub = n_sub_cfg.max(n_sub_m).max(1);
            ensure!(
                times.len().saturating_add(n_sub) <= MAX_TIME_STEPS,
                BadIn("time grid exceeds maximum step cap")
            );
            for j in 1..n_sub {
                let a = (j as f64) / (n_sub as f64);
                times.push(w[0].0 + dt * a);
                days.push(w[0].1 + (w[1].1 - w[0].1) * a);
            }
        }
        ensure!(
            times.len() < MAX_TIME_STEPS,
            BadIn("time grid exceeds maximum step cap")
        );
        times.push(w[1].0);
        days.push(w[1].1);
    }

    let m = times.len();
    let (mut p_ref_grid, mut q_surv_grid) = (Vec::with_capacity(m), Vec::with_capacity(m));
    for (&t, &day) in times.iter().zip(&days) {
        p_ref_grid.push(eval_curve_df_rel(reference_curve, t_ref, df_ref, t)?);
        let t_cr_k = credit_time_rel_at_day(credit_curve, t_cr, day)?;
        q_surv_grid.push(eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_k)?);
    }

    let mut cf_at_grid = vec![T::zero(); m];
    let mut immediate_cash = T::zero();
    let mut immediate_coupons = Vec::new();
    cf_at_grid[nearest_grid_idx(&times, t_red)] += bond.redemption_amount;
    for &(pay_date, tp, amt) in &cpay {
        if pay_date > as_of {
            if tp > 1e-11 {
                cf_at_grid[nearest_grid_idx(&times, tp.min(t_red))] += amt;
            } else {
                let t_cr_p = credit_time_rel_at_day(credit_curve, t_cr, pay_date.days() as f64)?;
                let q_p = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_p)?;
                let w_amt = amt * collapsed_cf_weight(q_p, recovery_rate, recovery_mode);
                immediate_cash += w_amt;
                immediate_coupons.push((pay_date, amt, w_amt));
            }
        }
    }
    let cf_indices = (1..m)
        .filter(|&k| cf_at_grid[k].val() != 0.0 || cf_at_grid[k].has_nonzero_derivative_lanes())
        .collect();
    let notional_at_grid = times
        .iter()
        .map(|&t| notional_for_time(&cwin, bond.notional, t))
        .collect();

    let mut k0_cand_dates = vec![as_of];
    for &(d, _, _) in &immediate_coupons {
        k0_cand_dates.push(d);
    }
    for &(ts, _te, ev) in &evs {
        if ts <= 1e-11 {
            let (s_d, e_d) = ev.dates();
            let sd = s_d.max(as_of);
            let ed = e_d.max(as_of);
            if t_rel(sd)? <= 1e-11 {
                k0_cand_dates.push(sd);
            }
            if t_rel(ed)? <= 1e-11 {
                k0_cand_dates.push(ed);
            }
        }
    }
    k0_cand_dates.sort();
    k0_cand_dates.dedup();
    let eps = opts.3;
    let (k0_collapsed_steps, mut has_calls, mut has_puts) = build_k0_collapsed_steps(
        bond,
        as_of,
        &k0_cand_dates,
        &immediate_coupons,
        credit_curve,
        t_cr,
        q_cr,
        recovery_rate,
        recovery_mode,
        None,
        eps,
    )?;

    let (mut call_at_grid, mut put_at_grid, mut mw_at_grid) =
        (vec![None; m], vec![None; m], vec![Vec::new(); m]);
    for &(ts, te, ev) in &evs {
        let amer = te > ts + 1e-11;
        for (k, &t) in times.iter().enumerate().skip(1) {
            let active = if amer {
                t >= ts - 1e-11 && t <= te + 1e-11
            } else {
                (t - ts).abs() <= 1e-11
            };
            if !active {
                continue;
            }
            let acc = accrued_at_fractional_day(bond, days[k])?;
            match ev {
                Call { strike, .. } => {
                    let dk = strike.to_dirty(acc);
                    call_at_grid[k] = Some(call_at_grid[k].map_or(dk, |p| smin(p, dk, eps)));
                    has_calls |= k < m - 1;
                }
                Put { strike, .. } => {
                    let dk = strike.to_dirty(acc);
                    put_at_grid[k] = Some(put_at_grid[k].map_or(dk, |p| smax(p, dk, eps)));
                    has_puts |= k < m - 1;
                }
                MakeWholeCall {
                    make_whole_spread: spread,
                    par_floor,
                    ..
                } => {
                    let fd = par_floor.to_dirty(acc);
                    if k < m - 1 {
                        mw_at_grid[k].push(MwTerm {
                            spread,
                            floor_d: fd,
                            rf_after: T::zero(),
                            shift: T::zero(),
                            w_ex: T::one(),
                        });
                        has_calls = true;
                    } else {
                        call_at_grid[k] = Some(call_at_grid[k].map_or(fd, |p| smin(p, fd, eps)));
                    }
                }
            }
        }
    }

    let mut principal = bond.redemption_amount;
    if let Some(put) = put_at_grid[m - 1] {
        principal = smax(principal, put, eps);
        has_puts = true;
    }
    if let Some(call) = call_at_grid[m - 1] {
        ensure!(
            put_at_grid[m - 1].is_none_or(|p| p.val() <= call.val() + 1e-12),
            BadIn("put strike > call strike")
        );
        principal = smin(principal, call, eps);
        has_calls = true;
    }
    let terminal_cash = (cf_at_grid[m - 1] - bond.redemption_amount) + principal;

    Ok(ResolvedSsrdBondGrid {
        times,
        p_ref_grid,
        q_surv_grid,
        cf_at_grid,
        cf_indices,
        redemption_amount: bond.redemption_amount,
        terminal_cash,
        immediate_cash,
        immediate_coupons,
        m1_redemption_cash: T::zero(),
        k0_collapsed_steps,
        notional_at_grid,
        call_at_grid,
        put_at_grid,
        mw_at_grid,
        accrued_as_of,
        has_calls,
        has_puts,
        has_credit: credit_curve.is_some(),
        smooth_eps: eps,
    })
}

#[derive(Clone)]
struct CalibratedSsrdPde<T: Real> {
    gx: UnitSinhGrid1D,
    gy: UnitSinhGrid1D,
    sqrt_y_unit: Vec<f64>,
    x_scale: T,
    y_scale: T,
    ox: ([usize; 4], [T; 4]),
    oy: ([usize; 4], [T; 4]),
    vx_grid: Vec<T>,
    mx_grid: Vec<T>,
    phi_bar: Vec<T>,
    psi_bar: Vec<T>,
    max_survival_calibration_error: f64,
    min_intensity_shift: f64,
}

impl<T: Real> CalibratedSsrdPde<T> {
    fn freeze_to<U: Real>(&self) -> CalibratedSsrdPde<U> {
        let f = |x: T| U::from_f64(x.val());
        CalibratedSsrdPde {
            gx: self.gx.clone(),
            gy: self.gy.clone(),
            sqrt_y_unit: self.sqrt_y_unit.clone(),
            x_scale: f(self.x_scale),
            y_scale: f(self.y_scale),
            ox: (self.ox.0, self.ox.1.map(f)),
            oy: (self.oy.0, self.oy.1.map(f)),
            vx_grid: freeze_vec(&self.vx_grid),
            mx_grid: freeze_vec(&self.mx_grid),
            phi_bar: freeze_vec(&self.phi_bar),
            psi_bar: freeze_vec(&self.psi_bar),
            max_survival_calibration_error: self.max_survival_calibration_error,
            min_intensity_shift: self.min_intensity_shift,
        }
    }

    #[inline]
    fn eval_at_origin(&self, u: &[T]) -> T {
        let ny = self.gy.nodes.len();
        let mut acc = T::zero();
        for a in 0..4 {
            let (row, wx) = (self.ox.0[a] * ny, self.ox.1[a]);
            for b in 0..4 {
                acc += u[row + self.oy.0[b]] * (wx * self.oy.1[b]);
            }
        }
        acc
    }

    fn shifted(&self, d_phi: f64, d_psi: f64) -> Self {
        let mut out = self.clone();
        if d_phi != 0.0 {
            let d = T::from_f64(d_phi);
            for p in &mut out.phi_bar {
                *p += d;
            }
        }
        if d_psi != 0.0 {
            let d = T::from_f64(d_psi);
            for p in &mut out.psi_bar {
                *p += d;
            }
        }
        out
    }
}

fn cir_variance_t<T: Real>(y0: T, kappa: T, theta: T, sigma: T, t: f64) -> T {
    if t <= 0.0 || (sigma.val() <= 0.0 && !sigma.has_nonzero_derivative_lanes()) {
        return T::zero();
    }
    let (dr, e, s2) = (decay_ratio(kappa * t), (-kappa * t).exp(), sigma * sigma);
    y0 * s2 * e * (dr * t) + theta * s2 * kappa * (dr * dr) * (0.5 * t * t)
}

fn calibrate_ssrd_pde<T: Real>(
    model: &SsrdRateCreditModel<T>,
    grid: &ResolvedSsrdBondGrid<T>,
    config: &StochasticCreditPdeConfig,
) -> Res<CalibratedSsrdPde<T>> {
    model.validate()?;
    config.validate()?;
    if config.calibration_mode == SurvivalCalibrationMode::CirRiccati {
        ensure!(
            model.rho.val() == 0.0 && !model.rho.has_nonzero_derivative_lanes(),
            BadIn("CirRiccati requires rho == 0")
        );
    }

    let m = grid.times.len();
    ensure!(
        m <= MAX_TIME_STEPS
            && config
                .nx
                .checked_mul(config.ny)
                .and_then(|n| n.checked_mul(m.max(1)))
                .is_some_and(|w| w <= MAX_PDE_WORK),
        BadIn("PDE space-time work exceeds safety cap")
    );
    let (vx_grid, mx_grid, half_vx_int) = model.rate_moments_on_grid(&grid.times)?;
    let t_max = *grid.times.last().unwrap_or(&0.0);
    let max_by_val = |a: &T, b: &T| a.val().total_cmp(&b.val());

    let vx_max = vx_grid
        .iter()
        .copied()
        .max_by(max_by_val)
        .unwrap_or_else(T::zero);
    let x_scale = if vx_max.val() > 1e-12 {
        let c = vx_max.sqrt() * config.x_std_devs;
        if c.val() > 0.05 { c } else { T::from_f64(0.05) }
    } else {
        T::from_f64(0.05)
    };
    let vy_peak = [0.25 * t_max, 0.5 * t_max, t_max]
        .into_iter()
        .map(|t| {
            cir_variance_t(
                model.y0,
                model.kappa_lambda,
                model.theta_lambda,
                model.sigma_lambda,
                t,
            )
        })
        .max_by(max_by_val)
        .unwrap_or_else(T::zero);
    let base_y = if model.y0.val() >= model.theta_lambda.val() {
        model.y0
    } else {
        model.theta_lambda
    };
    let y_cand = if vy_peak.val() > 1e-18 {
        base_y + vy_peak.sqrt() * config.y_std_devs
    } else {
        base_y
    };
    let y_scale = [
        y_cand,
        model.y0 * 4.0,
        model.theta_lambda * 4.0,
        T::from_f64(0.25),
    ]
    .into_iter()
    .max_by(max_by_val)
    .unwrap();

    let gx = UnitSinhGrid1D::build(config.nx, config.x_stretch, true)?;
    let gy = UnitSinhGrid1D::build(config.ny, config.y_stretch, false)?;
    let sqrt_y_unit: Vec<f64> = gy.nodes.iter().map(|&y| y.max(0.0).sqrt()).collect();
    let ox = cubic_lagrange_stencil(&gx.nodes, T::zero());
    let oy = cubic_lagrange_stencil(&gy.nodes, model.y0 / y_scale);
    let (nx, ny) = (gx.nodes.len(), gy.nodes.len());

    let (mut phi_bar, mut psi_bar) = (
        Vec::with_capacity(m.saturating_sub(1)),
        Vec::with_capacity(m.saturating_sub(1)),
    );
    let mut max_cal_err = 0.0_f64;

    if m > 1 {
        let inv_cs = T::one() / (x_scale * y_scale.sqrt());
        match config.calibration_mode {
            SurvivalCalibrationMode::CirRiccati => {
                let mut prev = T::zero();
                for k in 0..m - 1 {
                    let dt = grid.times[k + 1] - grid.times[k];
                    ensure!(dt > 0.0, BadDate("non-increasing time grid"));
                    phi_bar.push(
                        (-(grid.p_ref_grid[k + 1] / grid.p_ref_grid[k]).ln()
                            + (half_vx_int[k + 1] - half_vx_int[k]))
                            / dt,
                    );
                    let psi_int = if grid.has_credit {
                        model.cir_integrated_shift_at(grid.times[k + 1], grid.q_surv_grid[k + 1])?
                    } else {
                        T::zero()
                    };
                    psi_bar.push((psi_int - prev) / dt);
                    prev = psi_int;
                }
            }
            SurvivalCalibrationMode::ForwardFokkerPlanck => {
                let (mut q_x, mut p_2d) = (vec![T::zero(); nx], vec![T::zero(); nx * ny]);
                for a in 0..4 {
                    q_x[ox.0[a]] += ox.1[a];
                    for b in 0..4 {
                        p_2d[ox.0[a] * ny + oy.0[b]] += ox.1[a] * oy.1[b];
                    }
                }
                let ay = TridiagOp::build_y(
                    &gy,
                    y_scale,
                    model.kappa_lambda,
                    model.theta_lambda,
                    model.sigma_lambda,
                    T::one(),
                );
                let (mut prev_ax, mut prev_aj, mut ws) =
                    (T::one(), T::one(), AdiWorkspace::<T>::new(nx, ny));
                for k in 0..m - 1 {
                    let (t0, t1) = (grid.times[k], grid.times[k + 1]);
                    let dt = t1 - t0;
                    ensure!(dt > 0.0, BadDate("non-increasing time grid"));
                    let sig_r = model.sigma_r_at(0.5 * (t0 + t1));
                    let ax = TridiagOp::build_x(&gx, x_scale, model.kappa_r, sig_r);
                    let fac = T::from_f64(config.hv_theta * dt);
                    let b1_t = TridiagFactor::factorize(&ax, fac, true)?;
                    hv_1d_x_adjoint_step(&mut q_x, &ax, &b1_t, dt, config.hv_theta);
                    let ax_sum = q_x.iter().copied().fold(T::zero(), |a, v| a + v);
                    ensure!(
                        fin_pos(ax_sum),
                        CalErr("non-positive 1D risk-free Green sum")
                    );
                    let df_rf = grid.p_ref_grid[k + 1] / grid.p_ref_grid[k];
                    let phi_k = (-df_rf.ln() + (ax_sum / prev_ax).ln()) / dt;
                    ensure!(fin(phi_k), CalErr("non-finite phi calibration"));
                    phi_bar.push(phi_k);
                    prev_ax = ax_sum;

                    if !grid.has_credit {
                        psi_bar.push(T::zero());
                        continue;
                    }
                    let b2_t = TridiagFactor::factorize(&ay, fac, true)?;
                    let ops = StepOps(
                        &gx,
                        &gy,
                        &sqrt_y_unit,
                        &ax,
                        &ay,
                        model.rho * sig_r * model.sigma_lambda * inv_cs,
                    );
                    ops.hv_adjoint_forward(&mut p_2d, (&b1_t, &b2_t), dt, config.hv_theta, &mut ws);
                    let a_joint = p_2d.iter().copied().fold(T::zero(), |a, v| a + v);
                    ensure!(fin_pos(a_joint), CalErr("non-positive 2D FP survival sum"));
                    let tgt = df_rf * (grid.q_surv_grid[k + 1] / grid.q_surv_grid[k]);
                    let psi_k = (-tgt.ln() + (a_joint / prev_aj).ln()) / dt - phi_k;
                    ensure!(fin(psi_k), CalErr("non-finite psi calibration"));
                    psi_bar.push(psi_k);
                    let df = (-(phi_k.val() + psi_k.val()) * dt).exp();
                    max_cal_err = max_cal_err
                        .max((df * (a_joint.val() / prev_aj.val()) / tgt.val() - 1.0).abs());
                    prev_aj = a_joint;
                }
            }
        }
    }

    let min_intensity_shift = if grid.has_credit && !psi_bar.is_empty() {
        psi_bar
            .iter()
            .map(|p| p.val())
            .fold(f64::INFINITY, f64::min)
    } else {
        0.0
    };
    if config.enforce_nonnegative_intensity && grid.has_credit {
        ensure!(
            min_intensity_shift >= -1e-12,
            CalErr("negative CIR++ intensity shift violates non-negative hazard")
        );
    }

    Ok(CalibratedSsrdPde {
        gx,
        gy,
        sqrt_y_unit,
        x_scale,
        y_scale,
        ox,
        oy,
        vx_grid,
        mx_grid,
        phi_bar,
        psi_bar,
        max_survival_calibration_error: max_cal_err,
        min_intensity_shift,
    })
}

// --- Backward 2D HV-ADI Pricer Context (Bond, Tangent dV/ds, & European Option) ---

struct RollbackSpec<'a, T: Real>((usize, usize), T, T, (bool, bool, bool, bool), &'a [bool]);

struct PdeContext<'a, T: Real>(
    &'a SsrdRateCreditModel<T>,
    &'a CalibratedSsrdPde<T>,
    &'a StochasticCreditPdeConfig,
    T,
);

impl<T: Real> PdeContext<'_, T> {
    fn eval_rf_bond_x(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        ke: usize,
        first_cf: usize,
        spread: T,
        out: &mut [T],
    ) {
        let (te, p0e, vxe, mxe) = (
            grid.times[ke],
            grid.p_ref_grid[ke],
            self.1.vx_grid[ke],
            self.1.mx_grid[ke],
        );
        out.fill(T::zero());
        for &j in &grid.cf_indices {
            if j < first_cf {
                continue;
            }
            let tj = grid.times[j];
            let sp = if spread.val() == 0.0 && !spread.has_nonzero_derivative_lanes() {
                T::one()
            } else {
                (-spread * (tj - te).max(0.0)).exp()
            };
            let b = self.0.b_r(te, tj);
            let (bxs, base, drift) = (
                b * self.1.x_scale,
                (grid.p_ref_grid[j] / p0e) * sp * grid.cf_at_grid[j],
                -b * mxe - (b * b) * vxe * 0.5,
            );
            for (i, &xh) in self.1.gx.nodes.iter().enumerate() {
                out[i] += base * (-bxs * xh + drift).exp();
            }
        }
    }

    fn fill_source(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        k: usize,
        exp_ck: T,
        rf: (&mut [T], &mut [T]),
        g: (&mut [T], &mut [T]),
    ) {
        use StochasticCreditRecoveryMode as Rm;
        let (nx, ny, psi_k, ys) = (
            self.1.gx.nodes.len(),
            self.1.gy.nodes.len(),
            self.1.psi_bar[k],
            self.1.y_scale,
        );
        match self.2.recovery_mode {
            Rm::RecoveryOfPar => {
                rf.0.fill(grid.notional_at_grid[k]);
                rf.1.fill(grid.notional_at_grid[k]);
            }
            Rm::RecoveryOfTreasury => {
                self.eval_rf_bond_x(grid, k + 1, k + 1, T::zero(), rf.0);
                self.eval_rf_bond_x(grid, k, k + 1, T::zero(), rf.1);
            }
            Rm::RecoveryOfMarketValue => return,
        }
        for i in 0..nx {
            let (r0, r1) = (self.3 * rf.0[i], self.3 * rf.1[i] * exp_ck);
            for j in 0..ny {
                let lam = psi_k + ys * self.1.gy.nodes[j];
                (g.0[i * ny + j], g.1[i * ny + j]) = (lam * r0, lam * r1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_exercise_step(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        k: usize,
        put_k: Option<T>,
        call_k: Option<T>,
        mw_terms: &[MwTerm<T>],
        frt_rec: (T, T),
        u: &mut [T],
        mut du: Option<&mut [T]>,
        rf_0: &mut [T],
        mw_k: &mut [T],
        call_eff: &mut [T],
    ) -> Res<()> {
        let has_mw = !mw_terms.is_empty();
        if put_k.is_none() && call_k.is_none() && !has_mw {
            return Ok(());
        }
        let (nx, ny, eps, has_call) = (
            self.1.gx.nodes.len(),
            self.1.gy.nodes.len(),
            self.2.smooth_exercise_eps,
            call_k.is_some() || has_mw,
        );
        let (frt_rec_scale, frt_rf_after) = frt_rec;
        let has_frt = frt_rec_scale.val() != 0.0 || frt_rec_scale.has_nonzero_derivative_lanes();
        if has_frt {
            self.eval_rf_bond_x(grid, k, k + 1, T::zero(), rf_0);
            for v in rf_0.iter_mut() {
                *v = frt_rec_scale * (*v + frt_rf_after);
            }
        }
        if has_call {
            if let Some(ck) = call_k {
                call_eff.fill(ck);
            }
            for (mwi, &mw) in mw_terms.iter().enumerate() {
                self.eval_rf_bond_x(grid, k, k + 1, mw.spread, mw_k);
                for i in 0..nx {
                    let s_i = mw.shift + mw.w_ex * smax(mw.floor_d, mw_k[i] + mw.rf_after, eps);
                    call_eff[i] = if call_k.is_some() || mwi > 0 {
                        smin(call_eff[i], s_i, eps)
                    } else {
                        s_i
                    };
                }
            }
        }
        if let Some(pk) = put_k
            && has_call
        {
            ensure!(
                call_eff.iter().all(|c| pk.val() <= c.val() + 1e-12),
                BadIn("put strike > effective call strike")
            );
        }
        for (i, &ck_val) in call_eff.iter().enumerate() {
            let off_i = if has_frt { rf_0[i] } else { T::zero() };
            let (row, pk_i, ck_i) = (
                i * ny,
                put_k.map(|pk| pk + off_i),
                has_call.then_some(ck_val + off_i),
            );
            if let Some(du_s) = du.as_deref_mut() {
                for j in 0..ny {
                    let (mut v, mut vs) = (u[row + j], du_s[row + j]);
                    if let Some(pk) = pk_i {
                        (v, vs) = apply_opt_jet(v, vs, pk, eps, true);
                    }
                    if let Some(ck) = ck_i {
                        (v, vs) = apply_opt_jet(v, vs, ck, eps, false);
                    }
                    (u[row + j], du_s[row + j]) = (v, vs);
                }
            } else {
                for j in 0..ny {
                    let mut v = u[row + j];
                    if let Some(pk) = pk_i {
                        v = smax(v, pk, eps);
                    }
                    if let Some(ck) = ck_i {
                        v = smin(v, ck, eps);
                    }
                    u[row + j] = v;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_exercise_at(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        k: usize,
        u: &mut [T],
        mut du: Option<&mut [T]>,
        rf_0: &mut [T],
        mw_k: &mut [T],
        call_eff: &mut [T],
    ) -> Res<()> {
        if k == 0 {
            for step in grid.k0_collapsed_steps.iter().rev() {
                self.apply_exercise_step(
                    grid,
                    0,
                    step.put,
                    step.call,
                    &step.mw,
                    (step.frt_rec_scale, step.frt_rf_after),
                    u,
                    du.as_deref_mut(),
                    rf_0,
                    mw_k,
                    call_eff,
                )?;
            }
            return Ok(());
        }
        self.apply_exercise_step(
            grid,
            k,
            grid.put_at_grid[k],
            grid.call_at_grid[k],
            &grid.mw_at_grid[k],
            (T::zero(), T::zero()),
            u,
            du,
            rf_0,
            mw_k,
            call_eff,
        )
    }

    fn rollback_range(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        u: &mut [T],
        mut du: Option<&mut [T]>,
        rs: &RollbackSpec<'_, T>,
    ) -> Res<()> {
        let (nx, ny) = (self.1.gx.nodes.len(), self.1.gy.nodes.len());
        let (n, cds, (has, apply_ev, add_cf, add_imm0)) = (nx * ny, du.is_some(), rs.3);
        let ay = TridiagOp::build_y(
            &self.1.gy,
            self.1.y_scale,
            self.0.kappa_lambda,
            self.0.theta_lambda,
            self.0.sigma_lambda,
            rs.2,
        );
        let inv_cs = T::one() / (self.1.x_scale * self.1.y_scale.sqrt());
        let mut ws = AdiWorkspace::<T>::new(nx, ny);
        let z = |on: bool| if on { vec![T::zero(); n] } else { Vec::new() };
        let [mut g0, mut g1, mut gm] = std::array::from_fn(|_| z(has));
        let [mut dg0, mut dg1, mut dgm] = std::array::from_fn(|_| z(has && cds));
        let [mut rf_r, mut rf_l, mut mw_k, mut call_eff] =
            std::array::from_fn(|_| vec![T::zero(); nx]);

        for k in (rs.0.1..rs.0.0).rev() {
            let (t0, t1) = (grid.times[k], grid.times[k + 1]);
            let dt = t1 - t0;
            let sig_r = self.0.sigma_r_at(0.5 * (t0 + t1));
            let ax = TridiagOp::build_x(&self.1.gx, self.1.x_scale, self.0.kappa_r, sig_r);
            let ops = StepOps(
                &self.1.gx,
                &self.1.gy,
                &self.1.sqrt_y_unit,
                &ax,
                &ay,
                self.0.rho * sig_r * self.0.sigma_lambda * inv_cs,
            );
            let c_k = self.1.phi_bar[k] + rs.1 + rs.2 * self.1.psi_bar[k];
            let (exp_ck, inv_exp_ck) = ((c_k * dt).exp(), (-c_k * dt).exp());
            if has {
                self.fill_source(grid, k, exp_ck, (&mut rf_r, &mut rf_l), (&mut g0, &mut g1));
            }
            if rs.4.get(k).copied().unwrap_or(false) && self.2.rannacher_steps > 0 {
                let nr = self.2.rannacher_steps;
                let h_sub = dt / (nr as f64);
                let (b1, b2) = TridiagFactor::pair(&ax, &ay, T::from_f64(h_sub), false)?;
                for q in 0..nr {
                    let a = ((q as f64) + 0.5) / (nr as f64);
                    let tm = a * dt;
                    if has {
                        let em = (c_k * tm).exp();
                        for idx in 0..n {
                            let v = (g0[idx] * (1.0 - a) + (g1[idx] * inv_exp_ck) * a) * em;
                            gm[idx] = v;
                            if cds {
                                dgm[idx] = v * tm;
                            }
                        }
                    }
                    ops.douglas_rannacher(
                        u,
                        (&b1, &b2),
                        h_sub,
                        has.then_some(gm.as_slice()),
                        &mut ws,
                    );
                    if let Some(du_s) = du.as_deref_mut() {
                        ops.douglas_rannacher(
                            du_s,
                            (&b1, &b2),
                            h_sub,
                            has.then_some(dgm.as_slice()),
                            &mut ws,
                        );
                    }
                }
            } else {
                let (b1, b2) =
                    TridiagFactor::pair(&ax, &ay, T::from_f64(self.2.hv_theta * dt), false)?;
                let g = (has.then_some(g0.as_slice()), has.then_some(g1.as_slice()));
                ops.hv_backward(u, (&b1, &b2), dt, self.2.hv_theta, g, &mut ws);
                if let Some(du_s) = du.as_deref_mut() {
                    if has {
                        for idx in 0..n {
                            dg1[idx] = g1[idx] * dt;
                        }
                        dg0.fill(T::zero());
                    }
                    let dg = (has.then_some(dg0.as_slice()), has.then_some(dg1.as_slice()));
                    ops.hv_backward(du_s, (&b1, &b2), dt, self.2.hv_theta, dg, &mut ws);
                }
            }
            if let Some(du_s) = du.as_deref_mut() {
                for idx in 0..n {
                    let vn = u[idx] * inv_exp_ck;
                    (u[idx], du_s[idx]) = (vn, du_s[idx] * inv_exp_ck - vn * dt);
                }
            } else {
                for v in u.iter_mut() {
                    *v *= inv_exp_ck;
                }
            }
            if add_imm0
                && k == 0
                && (grid.immediate_cash.val() != 0.0
                    || grid.immediate_cash.has_nonzero_derivative_lanes())
            {
                let imm = grid.immediate_cash;
                for v in u.iter_mut() {
                    *v += imm;
                }
            }
            if apply_ev {
                self.apply_exercise_at(
                    grid,
                    k,
                    u,
                    du.as_deref_mut(),
                    &mut rf_l,
                    &mut mw_k,
                    &mut call_eff,
                )?;
            }
            if add_cf
                && k > rs.0.1
                && k > 0
                && (grid.cf_at_grid[k].val() != 0.0
                    || grid.cf_at_grid[k].has_nonzero_derivative_lanes())
            {
                let cf_k = grid.cf_at_grid[k];
                for v in u.iter_mut() {
                    *v += cf_k;
                }
            }
        }
        Ok(())
    }

    fn solve_bond(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        oas: T,
        compute_ds: bool,
        ran: &[bool],
    ) -> Res<(T, T)> {
        ensure!(
            fin_nonneg(self.3) && self.3.val() <= 1.0 && fin(oas),
            BadIn("invalid recovery/OAS")
        );
        let m = grid.times.len();
        if m <= 1 {
            return Ok((grid.terminal_cash, T::zero()));
        }
        let n = self.1.gx.nodes.len() * self.1.gy.nodes.len();
        let (gamma, has_src) =
            recovery_gamma_and_src(self.2.recovery_mode, self.3, grid.has_credit);
        let (mut u, mut du) = (
            vec![grid.terminal_cash; n],
            if compute_ds {
                vec![T::zero(); n]
            } else {
                Vec::new()
            },
        );
        let rs = RollbackSpec((m - 1, 0), oas, gamma, (has_src, true, true, true), ran);
        self.rollback_range(grid, &mut u, compute_ds.then_some(du.as_mut_slice()), &rs)?;
        let (dirty, d_ds) = (
            self.1.eval_at_origin(&u),
            if compute_ds {
                self.1.eval_at_origin(&du)
            } else {
                T::zero()
            },
        );
        ensure!(
            fin(dirty) && (!compute_ds || fin(d_ds)),
            Num("non-finite 2D PDE valuation")
        );
        Ok((dirty, d_ds))
    }

    fn price_valuation(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        oas: T,
    ) -> Res<StochasticCreditBondValuation<T>> {
        let ran = grid.rannacher_mask();
        let dirty_npv = self.solve_bond(grid, oas, false, &ran)?.0;
        let eval_f = |kc, kp| -> Res<T> {
            Ok(self
                .solve_bond(&grid.filtered_events(kc, kp), oas, false, &ran)?
                .0)
        };
        let straight = if grid.has_calls || grid.has_puts {
            eval_f(false, false)?
        } else {
            dirty_npv
        };
        let call_val = match (grid.has_calls, grid.has_puts) {
            (false, _) => T::zero(),
            (true, false) => straight - dirty_npv,
            (true, true) => straight - eval_f(true, false)?,
        };
        let put_val = match (grid.has_calls, grid.has_puts) {
            (_, false) => T::zero(),
            (false, true) => dirty_npv - straight,
            (true, true) => eval_f(false, true)? - straight,
        };
        let (clean_npv, embedded_option_value) =
            (dirty_npv - grid.accrued_as_of, dirty_npv - straight);
        let vals = [
            dirty_npv,
            clean_npv,
            straight,
            embedded_option_value,
            call_val,
            put_val,
        ];
        ensure!(vals.into_iter().all(fin), Num("non-finite valuation"));
        Ok(StochasticCreditBondValuation {
            dirty_npv,
            clean_npv,
            accrued_interest: grid.accrued_as_of,
            straight_bond_dirty_npv: straight,
            embedded_option_value,
            call_option_value: call_val,
            put_option_value: put_val,
            max_survival_calibration_error: self.1.max_survival_calibration_error,
            min_intensity_shift: self.1.min_intensity_shift,
        })
    }
}

// --- Public Engine & Analytical Zero-Correlation Oracle ---

/// 2-Factor Correlated SSRD (`LGM1F + Shifted CIR++`) Callable / Putable / Make-Whole Bond Engine.
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticCreditCallableBondEngine<T: Real = f64> {
    pub model: SsrdRateCreditModel<T>,
    pub config: StochasticCreditPdeConfig,
}

impl<T: Real> StochasticCreditCallableBondEngine<T> {
    pub fn new(model: SsrdRateCreditModel<T>, config: StochasticCreditPdeConfig) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            config.validate()?;
            Ok(Self { model, config })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare<C: YieldTermStructure<T> + ?Sized>(
        &self,
        bond: &StochasticCreditCallableBondSpec<T>,
        as_of: Date,
        reference_curve: &C,
        curve_dc: &DayCounter,
        credit_curve: Option<&BondCreditCurve<T>>,
        recovery_rate: T,
        extra_dates: &[Date],
    ) -> Res<(ResolvedSsrdBondGrid<T>, CalibratedSsrdPde<T>)> {
        self.model.validate()?;
        self.config.validate()?;
        let t_red = if as_of >= bond.redemption_date {
            0.0
        } else {
            signed_yf(curve_dc, as_of, bond.redemption_date)?.max(0.0)
        };
        let max_dt = max_dt_for_m_matrix(&self.model, &self.config, t_red)?;
        let opts = GridBuildOpts(
            self.config.steps_per_year,
            extra_dates,
            &self.model.rate_vol_times,
            self.config.smooth_exercise_eps,
            max_dt,
            recovery_rate,
            self.config.recovery_mode,
        );
        let grid =
            build_resolved_ssrd_grid(bond, as_of, reference_curve, curve_dc, credit_curve, opts)?;
        let cal = calibrate_ssrd_pde(&self.model, &grid, &self.config)?;
        Ok((grid, cal))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<C: YieldTermStructure<T> + ?Sized>(
        &self,
        bond: &StochasticCreditCallableBondSpec<T>,
        as_of: Date,
        reference_curve: &C,
        curve_dc: &DayCounter,
        oas_spread: T,
        credit_curve: Option<&BondCreditCurve<T>>,
        recovery_rate: T,
    ) -> Res<StochasticCreditBondValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let (grid, cal) = self.prepare(
                bond,
                as_of,
                reference_curve,
                curve_dc,
                credit_curve,
                recovery_rate,
                &[],
            )?;
            PdeContext(&self.model, &cal, &self.config, recovery_rate)
                .price_valuation(&grid, oas_spread)
        })
    }

    /// Price a standalone European call or put option on a non-callable defaultable bond
    /// (knocked out with zero recovery on issuer default before `expiry_date`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_european_option<C: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &EuropeanRiskyBondOptionSpec<T>,
        as_of: Date,
        reference_curve: &C,
        curve_dc: &DayCounter,
        oas_spread: T,
        credit_curve: Option<&BondCreditCurve<T>>,
        recovery_rate: T,
    ) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            option.validate()?;
            ensure!(
                fin_nonneg(recovery_rate) && recovery_rate.val() <= 1.0 && fin(oas_spread),
                BadIn("invalid recovery/OAS")
            );
            let t_exp = nonneg_yf(curve_dc, as_of, option.expiry_date)?;
            let extra = [option.expiry_date];
            let (grid, cal) = self.prepare(
                &option.bond,
                as_of,
                reference_curve,
                curve_dc,
                credit_curve,
                recovery_rate,
                &extra,
            )?;
            let m = grid.times.len();
            if m <= 1 {
                return grid.european_option_payoff_at_m1(option, as_of);
            }
            let k_exp = grid.expiry_index(t_exp)?;
            let strike_d = option
                .strike
                .to_dirty(option.bond.accrued_interest_at(option.expiry_date)?);
            let ctx = PdeContext(&self.model, &cal, &self.config, recovery_rate);
            let (gamma, has_src) =
                recovery_gamma_and_src(self.config.recovery_mode, recovery_rate, grid.has_credit);
            let mut u = vec![grid.terminal_cash; cal.gx.nodes.len() * cal.gy.nodes.len()];
            let no_ran = vec![false; m - 1];
            let leg1 = RollbackSpec(
                (m - 1, k_exp),
                oas_spread,
                gamma,
                (has_src, false, true, false),
                &no_ran,
            );
            ctx.rollback_range(&grid, &mut u, None, &leg1)?;
            let val = if k_exp == 0 {
                // At expiry (zero Leg-2 steps): evaluate smooth bond value at origin before the
                // payoff kink, including only collapsed-time coupons strictly after `expiry_date`.
                let v_bond = cal.eval_at_origin(&u) + grid.immediate_cash_after(option.expiry_date);
                let raw = if option.is_call {
                    v_bond - strike_d
                } else {
                    strike_d - v_bond
                };
                smax(raw, T::zero(), self.config.smooth_exercise_eps)
            } else {
                for v in &mut u {
                    let raw = if option.is_call {
                        *v - strike_d
                    } else {
                        strike_d - *v
                    };
                    *v = smax(raw, T::zero(), self.config.smooth_exercise_eps);
                }
                let mut opt_ran = vec![false; m - 1];
                opt_ran[k_exp - 1] = true;
                let leg2_g = if grid.has_credit { T::one() } else { T::zero() };
                let leg2 = RollbackSpec(
                    (k_exp, 0),
                    oas_spread,
                    leg2_g,
                    (false, false, false, false),
                    &opt_ran,
                );
                ctx.rollback_range(&grid, &mut u, None, &leg2)?;
                cal.eval_at_origin(&u)
            };
            ensure!(fin(val), Num("non-finite European risky bond option price"));
            Ok(val)
        })
    }
}

const GL8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
    (-0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// Exact closed-form `LGM1F x CIR++` analytical valuation for a non-callable defaultable bond
/// at $\rho_{r,\lambda} = 0$ across FRP, FRT, and RMV (reusing [`ql_math::cir_riccati`]).
#[allow(clippy::too_many_arguments)]
pub fn price_stochastic_credit_bond_analytical_zero_corr<
    T: Real,
    C: YieldTermStructure<T> + ?Sized,
>(
    model: &SsrdRateCreditModel<T>,
    bond: &StochasticCreditCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    oas_spread: T,
    credit_curve: Option<&BondCreditCurve<T>>,
    recovery_rate: T,
    recovery_mode: StochasticCreditRecoveryMode,
) -> Res<StochasticCreditBondValuation<T>> {
    use StochasticCreditRecoveryMode as Rm;
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        bond.validate()?;
        ensure!(
            bond.events.is_empty(),
            BadIn("analytical pricer requires non-callable bond")
        );
        ensure!(
            model.rho.val() == 0.0 && !model.rho.has_nonzero_derivative_lanes(),
            BadIn("analytical pricer requires rho == 0")
        );
        ensure!(
            fin_nonneg(recovery_rate) && recovery_rate.val() <= 1.0 && fin(oas_spread),
            BadIn("invalid recovery/OAS")
        );

        let (t_ref, df_ref, t_cr, q_cr) =
            resolve_curve_anchors(as_of, reference_curve, curve_dc, credit_curve)?;
        if as_of >= bond.redemption_date {
            return Ok(StochasticCreditBondValuation::straight(
                T::zero(),
                T::zero(),
            ));
        }
        let accrued = bond.accrued_interest_at(as_of)?;
        let t_red = signed_yf(curve_dc, as_of, bond.redemption_date)?.max(0.0);
        let t_cr_red =
            credit_time_rel_at_day(credit_curve, t_cr, bond.redemption_date.days() as f64)?;
        let cr_ratio = if t_red > 1e-12 && t_cr_red > 1e-12 {
            t_cr_red / t_red
        } else {
            1.0
        };

        let mut cfs = vec![(t_red, t_cr_red, bond.redemption_amount)];
        let mut knots = vec![0.0, t_red];
        knots.extend(credit_curve_knots(credit_curve, t_cr, t_cr_red, t_red));
        knots.extend(
            reference_curve
                .integration_knots()
                .iter()
                .map(|&k| k - t_ref)
                .filter(|&tr| tr > 1e-11 && tr < t_red - 1e-11),
        );
        let mut cwin = Vec::with_capacity(bond.coupons.len());
        for c in &bond.coupons {
            let (ts, te, tp) = (
                signed_yf(curve_dc, as_of, c.accrual_start)?,
                signed_yf(curve_dc, as_of, c.accrual_end)?,
                signed_yf(curve_dc, as_of, c.payment_date)?,
            );
            cwin.push((ts, te, tp, c.notional));
            if c.payment_date > as_of {
                let tp_pos = tp.max(0.0);
                let t_cr_p =
                    credit_time_rel_at_day(credit_curve, t_cr, c.payment_date.days() as f64)?;
                cfs.push((tp_pos, t_cr_p, c.amount));
                if tp_pos > 1e-11 {
                    knots.push(tp_pos);
                }
            }
            if c.accrual_end > as_of && te > 1e-11 && te < t_red - 1e-11 {
                knots.push(te);
            }
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|b, a| (*b - *a).abs() <= 1e-11);
        let mut segs = Vec::with_capacity(knots.len() * 2);
        for w in knots.windows(2) {
            let dt = w[1] - w[0];
            if dt <= 1e-12 {
                continue;
            }
            let n_sub = ((dt / 0.5).ceil() as usize).max(1);
            for j in 0..n_sub {
                segs.push((
                    w[0] + dt * j as f64 / n_sub as f64,
                    w[0] + dt * (j + 1) as f64 / n_sub as f64,
                ));
            }
        }

        let mut dirty = T::zero();
        let live_rec = recovery_rate.val() != 0.0 || recovery_rate.has_nonzero_derivative_lanes();
        if recovery_mode == Rm::RecoveryOfMarketValue {
            let gamma = T::one() - recovery_rate;
            let sig_t = if gamma.val() <= 0.0 {
                T::zero()
            } else {
                gamma.sqrt() * model.sigma_lambda
            };
            let gamma_at_zero_d2 = gamma.val() <= 0.0
                && gamma.has_nonzero_derivative_lanes()
                && T::needs_second_order();
            let skip_g = gamma.val() == 0.0 && !gamma.has_nonzero_derivative_lanes();
            let skip_c = skip_g
                || credit_curve.is_none()
                || (model.sigma_lambda.val() == 0.0
                    && !model.sigma_lambda.has_nonzero_derivative_lanes());
            for &(tj, t_cr_j, cf) in &cfs {
                let p_rf = eval_curve_df_rel(reference_curve, t_ref, df_ref, tj)?;
                let q = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_j)?;
                let q_pow = if skip_g
                    || ((q.val() - 1.0).abs() <= 1e-15 && !q.has_nonzero_derivative_lanes())
                {
                    T::one()
                } else {
                    q.pow(gamma)
                };
                let conv = if skip_c || tj <= 1e-12 {
                    T::one()
                } else {
                    let r1 = cir_riccati(model.kappa_lambda, model.sigma_lambda, T::from_f64(tj))?;
                    let (r2_b, r2_int) = if gamma_at_zero_d2 {
                        // cir_riccati is even in sigma -> smooth in tilde_sigma^2 = gamma * sigma_lambda^2.
                        // Include 0.5 * d^2/dsigma^2|_{sigma=0} * (gamma * sigma_lambda^2) so Dual2
                        // recovers exact d^2 P / dR^2 and mixed R-partials at R = 1.0.
                        let r2_0 = cir_riccati(model.kappa_lambda, T::zero(), T::from_f64(tj))?;
                        let r2_d2 = cir_riccati(
                            Dual2::<1>::from_value(model.kappa_lambda.val()),
                            Dual2::<1>::variable(0.0, 0),
                            Dual2::from_value(tj),
                        )?;
                        let g_s2 = gamma * model.sigma_lambda * model.sigma_lambda;
                        (
                            r2_0.b + g_s2 * (0.5 * r2_d2.b.d2[0][0]),
                            r2_0.integral + g_s2 * (0.5 * r2_d2.integral.d2[0][0]),
                        )
                    } else {
                        let r2 = cir_riccati(model.kappa_lambda, sig_t, T::from_f64(tj))?;
                        (r2.b, r2.integral)
                    };
                    (gamma
                        * (model.y0 * (r1.b - r2_b)
                            + model.kappa_lambda * model.theta_lambda * (r1.integral - r2_int)))
                        .exp()
                };
                dirty += cf * p_rf * (-oas_spread * tj).exp() * q_pow * conv;
            }
        } else {
            for &(tj, t_cr_j, cf) in &cfs {
                let p_rf = eval_curve_df_rel(reference_curve, t_ref, df_ref, tj)?;
                let q = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_j)?;
                dirty += cf * p_rf * (-oas_spread * tj).exp() * q;
            }
            if live_rec && credit_curve.is_some() {
                if recovery_mode == Rm::RecoveryOfPar {
                    if segs.is_empty() {
                        let q_red = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_red)?;
                        dirty += recovery_rate * bond.notional * (T::one() - q_red);
                    }
                    for &(a, b) in &segs {
                        let (qa, qb, dt) = (
                            eval_survival_at_time(credit_curve, t_cr, q_cr, a * cr_ratio)?,
                            eval_survival_at_time(credit_curve, t_cr, q_cr, b * cr_ratio)?,
                            b - a,
                        );
                        let h = -(qb / qa).ln() / dt;
                        if h.val() <= 0.0 && !h.has_nonzero_derivative_lanes() {
                            continue;
                        }
                        let (half, mid, mut acc) = (0.5 * dt, 0.5 * (a + b), T::zero());
                        for &(gx, gw) in &GL8 {
                            let t = mid + half * gx;
                            let df = eval_curve_df_rel(reference_curve, t_ref, df_ref, t)?;
                            acc +=
                                df * (-oas_spread * t).exp() * (h * qa * (-h * (t - a)).exp()) * gw;
                        }
                        dirty += recovery_rate
                            * notional_for_time(&cwin, bond.notional, mid)
                            * acc
                            * half;
                    }
                } else {
                    let frt_seg = |a: f64, b: f64| -> Res<T> {
                        let (qa, qb, dt) = (
                            eval_survival_at_time(credit_curve, t_cr, q_cr, a * cr_ratio)?,
                            eval_survival_at_time(credit_curve, t_cr, q_cr, b * cr_ratio)?,
                            b - a,
                        );
                        let h = -(qb / qa).ln() / dt;
                        Ok(h * qa
                            * (-oas_spread * a).exp()
                            * (decay_ratio((oas_spread + h) * dt) * dt))
                    };
                    let mut seg_c = Vec::with_capacity(segs.len());
                    for &(a, b) in &segs {
                        seg_c.push((a, b, frt_seg(a, b)?));
                    }
                    for &(tj, t_cr_j, cf) in &cfs {
                        let p_rf = eval_curve_df_rel(reference_curve, t_ref, df_ref, tj)?;
                        let mut def_int = T::zero();
                        if tj <= 1e-11 {
                            let q = eval_survival_at_time(credit_curve, t_cr, q_cr, t_cr_j)?;
                            def_int = T::one() - q;
                        } else {
                            for &(a, b, c) in &seg_c {
                                if b <= tj + 1e-11 {
                                    def_int += c;
                                } else if a < tj - 1e-11 {
                                    def_int += frt_seg(a, tj)?;
                                }
                            }
                        }
                        dirty += cf * p_rf * recovery_rate * def_int;
                    }
                }
            }
        }
        let clean = dirty - accrued;
        ensure!(fin(dirty) && fin(clean), Num("non-finite analytical price"));
        Ok(StochasticCreditBondValuation::straight(dirty, accrued))
    })
}

// --- IFT-Differentiable OAS Solver & Risk Analytics ---

fn shift_rate_grid<T: Real>(
    grid: &ResolvedSsrdBondGrid<T>,
    delta_r: f64,
) -> ResolvedSsrdBondGrid<T> {
    let mut g2 = grid.clone();
    for (p, &t) in g2.p_ref_grid.iter_mut().zip(&g2.times) {
        *p *= T::from_f64((-delta_r * t).exp());
    }
    g2
}

fn frozen_solve_s<T: Real, U: Real>(
    ctx: &PdeContext<'_, T>,
    grid: &ResolvedSsrdBondGrid<T>,
    spread: U,
    ran: &[bool],
) -> Res<U> {
    let (m, g, c) = (
        ctx.0.freeze_to::<U>(),
        grid.freeze_to::<U>(),
        ctx.1.freeze_to::<U>(),
    );
    Ok(PdeContext(&m, &c, ctx.2, U::from_f64(ctx.3.val()))
        .solve_bond(&g, spread, false, ran)?
        .0)
}

/// Solve for the Option-Adjusted Spread (`OAS`) matching `target_price` (`Clean` or `Dirty`)
/// via bracketed Brent + Newton polish + exact 1st-/2nd-order IFT lifting ([`ql_ad::try_ift_lift_1d`]),
/// returning `OAD`, `OAC`, `CS01`, credit-spread duration/convexity, and embedded call/put values.
#[allow(clippy::too_many_arguments)]
pub fn solve_stochastic_credit_bond_oas<T: Real, C: YieldTermStructure<T> + ?Sized>(
    engine: &StochasticCreditCallableBondEngine<T>,
    bond: &StochasticCreditCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
    recovery_rate: T,
    target_price: LgmCallPutPriceQuote<T>,
    spread_bracket: (f64, f64),
) -> Res<StochasticCreditBondOasReport<T>> {
    TapeScope::rollback_on_err(|| {
        let (lo, hi) = spread_bracket;
        let ok_in = lo.is_finite()
            && hi.is_finite()
            && lo < hi
            && fin(target_price.value())
            && fin_nonneg(recovery_rate)
            && recovery_rate.val() <= 1.0;
        ensure!(
            ok_in,
            BadIn("invalid OAS bracket, target price, or recovery rate")
        );
        let (grid_t, cal_t) = engine.prepare(
            bond,
            as_of,
            reference_curve,
            curve_dc,
            credit_curve,
            recovery_rate,
            &[],
        )?;
        ensure!(
            grid_t.times.len() > 1,
            BadIn("bond has no future cashflows")
        );
        let target_dirty_t = target_price.to_dirty(grid_t.accrued_as_of);
        ensure!(
            fin_pos(target_dirty_t),
            BadIn("target dirty price must be positive")
        );

        let ran = grid_t.rannacher_mask();
        let (m_f, g_f, c_f) = (
            engine.model.freeze_to::<f64>(),
            grid_t.freeze_to::<f64>(),
            cal_t.freeze_to::<f64>(),
        );
        let (rec_f, tgt_f) = (recovery_rate.val(), target_dirty_t.val());
        let ctx_f = PdeContext(&m_f, &c_f, &engine.config, rec_f);
        let eval_f = |s: f64| -> Res<f64> { Ok(ctx_f.solve_bond(&g_f, s, false, &ran)?.0) };
        let (f_lo, f_hi) = (eval_f(lo)? - tgt_f, eval_f(hi)? - tgt_f);
        ensure!(
            !(f_lo == 0.0 && f_hi == 0.0),
            OasErr("flat OAS objective on bracket")
        );
        ensure!(f_lo * f_hi <= 0.0, OasErr("target price not bracketed"));

        let mut s_star = if f_lo == 0.0 {
            lo
        } else if f_hi == 0.0 {
            hi
        } else {
            let mut err = None;
            let root = brent_solve(
                |s| {
                    if s == lo {
                        f_lo
                    } else if s == hi {
                        f_hi
                    } else {
                        eval_f(s).map_or_else(
                            |e| {
                                err = Some(e);
                                f64::NAN
                            },
                            |v| v - tgt_f,
                        )
                    }
                },
                lo,
                hi,
                4.0 * f64::EPSILON,
                128,
            )?;
            if let Some(e) = err {
                return Err(e);
            }
            root
        };

        let (mut best_s, mut best_abs_res, mut best_slope) = (s_star, f64::INFINITY, 0.0);
        for iter in 0..4 {
            let (v, slope) = ctx_f.solve_bond(&g_f, s_star, true, &ran)?;
            ensure!(
                slope.is_finite() && slope.abs() > 1e-16 * tgt_f.max(1.0),
                OasErr("singular OAS slope")
            );
            let resid = v - tgt_f;
            if resid.abs() < best_abs_res {
                (best_s, best_abs_res, best_slope) = (s_star, resid.abs(), slope);
            }
            let cand = s_star - resid / slope;
            if iter == 3
                || resid.abs() <= 4.0 * f64::EPSILON * tgt_f.max(1.0)
                || !(lo..=hi).contains(&cand)
            {
                break;
            }
            s_star = cand;
        }
        s_star = best_s;
        let dp_ds_f = best_slope;

        let ctx_t = PdeContext(&engine.model, &cal_t, &engine.config, recovery_rate);
        let need_d2 = T::needs_second_order();
        let (val_t, dp_ds_t) = ctx_t.solve_bond(&grid_t, T::from_f64(s_star), need_d2, &ran)?;
        let (f_x, f_ss) = if need_d2 {
            (
                dp_ds_t,
                frozen_solve_s(&ctx_t, &grid_t, Dual2::<1>::variable(s_star, 0), &ran)?.d2[0][0],
            )
        } else {
            (T::from_f64(dp_ds_f), 0.0)
        };

        let oas =
            try_ift_lift_1d(s_star, |_| val_t - target_dirty_t, f_x, f_ss).map_err(
                |e| match e {
                    ql_ad::AdError::SingularJacobian => OasErr("singular OAS Jacobian"),
                    ql_ad::AdError::NonFiniteJacobian => Num("non-finite lifted OAS"),
                },
            )?;
        ensure!(fin(oas), Num("non-finite lifted OAS"));

        let rep = ctx_t.price_valuation(&grid_t, oas)?;
        let repricing_error = (rep.dirty_npv.val() - tgt_f).abs();
        ensure!(
            repricing_error <= 1e-9 * tgt_f.max(1.0),
            OasErr("OAS repricing residual exceeded tolerance")
        );

        let (v0, dr, dh) = (
            rep.dirty_npv,
            engine.config.oas_rate_bump_bps * 1e-4,
            engine.config.credit_bump_bps * 1e-4,
        );
        let bump = |g: &ResolvedSsrdBondGrid<T>, dp, ds| -> Res<T> {
            let cs = cal_t.shifted(dp, ds);
            Ok(
                PdeContext(&engine.model, &cs, &engine.config, recovery_rate)
                    .solve_bond(g, oas, false, &ran)?
                    .0,
            )
        };
        let (v_ru, v_rd) = (
            bump(&shift_rate_grid(&grid_t, dr), dr, 0.0)?,
            bump(&shift_rate_grid(&grid_t, -dr), -dr, 0.0)?,
        );
        let (v_hu, v_hd) = (bump(&grid_t, 0.0, dh)?, bump(&grid_t, 0.0, -dh)?);
        let (oad, oac) = (
            (v_rd - v_ru) / (v0 * (2.0 * dr)),
            ((v_ru - v0) + (v_rd - v0)) / (v0 * (dr * dr)),
        );
        let credit_spread_duration = (v_hd - v_hu) / (v0 * (2.0 * dh));
        let credit_spread_convexity = ((v_hu - v0) + (v_hd - v0)) / (v0 * (dh * dh));
        let cs01 = v0 * credit_spread_duration * 1e-4;
        ensure!(
            [
                oad,
                oac,
                cs01,
                credit_spread_duration,
                credit_spread_convexity
            ]
            .into_iter()
            .all(fin),
            Num("non-finite OAS risk metrics")
        );

        Ok(StochasticCreditBondOasReport {
            oas,
            dirty_npv: rep.dirty_npv,
            clean_npv: rep.clean_npv,
            accrued_interest: rep.accrued_interest,
            straight_bond_dirty_npv: rep.straight_bond_dirty_npv,
            embedded_option_value: rep.embedded_option_value,
            call_option_value: rep.call_option_value,
            put_option_value: rep.put_option_value,
            oad,
            oac,
            cs01,
            credit_spread_duration,
            credit_spread_convexity,
            repricing_error,
        })
    })
}

// --- Companion Correlated Alfonsi-CIR / Andersen-QE + Exact-OU Monte Carlo Oracle ---

/// Positivity-preserving CIR stepping scheme for the correlated MC oracle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CirMcScheme {
    /// Andersen (2008) Quadratic-Exponential coupled directly to $Z^\lambda$.
    #[default]
    AndersenQe,
    /// Alfonsi (2005) drift-implicit Milstein square-root scheme when $4\kappa_\lambda\theta_\lambda \ge \sigma_\lambda^2$,
    /// falling back automatically to Andersen QE when violated.
    AlfonsiImplicit,
}

/// Configuration for [`price_stochastic_credit_bond_mc`] and [`price_stochastic_credit_bond_option_mc`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticCreditMcConfig {
    pub num_paths: usize,
    pub steps_per_year: usize,
    pub seed: u64,
    pub recovery_mode: StochasticCreditRecoveryMode,
    pub cir_scheme: CirMcScheme,
    pub calibration_pde_config: StochasticCreditPdeConfig,
}

impl Default for StochasticCreditMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 50_000,
            steps_per_year: 24,
            seed: 42,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
            cir_scheme: CirMcScheme::AndersenQe,
            calibration_pde_config: StochasticCreditPdeConfig::default(),
        }
    }
}

impl StochasticCreditMcConfig {
    fn validate(&self) -> Res<()> {
        ensure!(
            self.num_paths >= 16
                && self.num_paths <= MAX_MC_PATHS
                && self.steps_per_year >= 2
                && self.steps_per_year <= MAX_STEPS_PER_YEAR,
            BadIn("invalid MC config")
        );
        self.calibration_pde_config.validate()
    }
}

/// Monte Carlo valuation output returned by [`price_stochastic_credit_bond_mc`] and
/// [`price_stochastic_credit_bond_option_mc`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StochasticCreditMcValuation {
    pub dirty_npv: f64,
    pub clean_npv: f64,
    pub accrued_interest: f64,
    pub standard_error: f64,
    pub num_paths: usize,
}

#[inline]
fn cir_step(m: &SsrdRateCreditModel<f64>, y: f64, dt: f64, z_lam: f64, scheme: CirMcScheme) -> f64 {
    let (yp, kl, tl, sl) = (y.max(0.0), m.kappa_lambda, m.theta_lambda, m.sigma_lambda);
    if sl <= 0.0 {
        return (tl + (yp - tl) * (-kl * dt).exp()).max(0.0);
    }
    let s2 = sl * sl;
    if scheme == CirMcScheme::AlfonsiImplicit && 4.0 * kl * tl >= s2 {
        let (aq, bt) = (
            1.0 + 0.5 * kl * dt,
            yp.sqrt() + 0.5 * sl * dt.sqrt() * z_lam,
        );
        let zn = (bt
            + (bt * bt + 0.5 * aq * (4.0 * kl * tl - s2) * dt)
                .max(0.0)
                .sqrt())
            / (2.0 * aq);
        return (zn * zn).max(0.0);
    }
    let (e, dr) = ((-kl * dt).exp(), decay_ratio(kl * dt));
    let mean = (tl + (yp - tl) * e).max(0.0);
    let s2_c = yp * s2 * e * dt * dr + 0.5 * tl * s2 * kl * (dt * dr) * (dt * dr);
    if mean <= 1e-18 || s2_c <= 1e-30 {
        return mean;
    }
    let psi = s2_c / (mean * mean);
    if psi <= 1.5 {
        let ip = 2.0 / psi;
        let b2 = (ip - 1.0 + (ip * (ip - 1.0)).max(0.0).sqrt()).max(0.0);
        (mean / (1.0 + b2)) * (b2.sqrt() + z_lam).powi(2)
    } else {
        let (p, u) = (
            (psi - 1.0) / (psi + 1.0),
            norm_cdf(z_lam).clamp(1e-15, 1.0 - 1e-15),
        );
        if u <= p {
            0.0
        } else {
            (((1.0 - p) / (1.0 - u)).ln() * mean / (1.0 - p)).max(0.0)
        }
    }
}

struct McRunner<'a> {
    model: &'a SsrdRateCreditModel<f64>,
    grid: &'a ResolvedSsrdBondGrid<f64>,
    cfg: &'a StochasticCreditMcConfig,
    // [dt, decay, b_r, sd_x, cov_to_z, sd_bridge, phi_dt, psi_dt]
    steps: Vec<[f64; 8]>,
    vx: Vec<f64>,
    mx: Vec<f64>,
    rho_p: f64,
    rec: f64,
}

impl<'a> McRunner<'a> {
    fn build(
        model: &'a SsrdRateCreditModel<f64>,
        grid: &'a ResolvedSsrdBondGrid<f64>,
        oas: f64,
        rec: f64,
        cfg: &'a StochasticCreditMcConfig,
    ) -> Res<Self> {
        let m = grid.times.len();
        let (vx, mx, hv) = model.rate_moments_on_grid(&grid.times)?;
        let psi_bar = if !grid.has_credit {
            vec![0.0; m - 1]
        } else if model.rho == 0.0 {
            let (mut psi, mut prev) = (Vec::with_capacity(m - 1), 0.0);
            for k in 0..m - 1 {
                let pi =
                    model.cir_integrated_shift_at(grid.times[k + 1], grid.q_surv_grid[k + 1])?;
                psi.push((pi - prev) / (grid.times[k + 1] - grid.times[k]));
                prev = pi;
            }
            psi
        } else {
            let mut cal_cfg = cfg.calibration_pde_config;
            cal_cfg.calibration_mode = SurvivalCalibrationMode::ForwardFokkerPlanck;
            calibrate_ssrd_pde(model, grid, &cal_cfg)?.psi_bar
        };
        let kr = model.kappa_r;
        let steps = (0..m - 1)
            .map(|k| {
                let (t0, t1) = (grid.times[k], grid.times[k + 1]);
                let dt = t1 - t0;
                let s2 = model.sigma_r_at(0.5 * (t0 + t1)).powi(2);
                let b_r = decay_ratio(kr * dt) * dt;
                let sd_x = (s2 * decay_ratio(2.0 * kr * dt) * dt).max(0.0).sqrt();
                let var_i = s2 * integrated_decay_square(kr * dt) * (dt * dt * dt);
                let (c, sb) = if sd_x > 1e-18 {
                    let c = (0.5 * s2 * b_r * b_r) / sd_x;
                    (c, (var_i - c * c).max(0.0).sqrt())
                } else {
                    (0.0, 0.0)
                };
                let phi_dt = -(grid.p_ref_grid[k + 1] / grid.p_ref_grid[k]).ln()
                    + (hv[k + 1] - hv[k])
                    + oas * dt;
                [
                    dt,
                    (-kr * dt).exp(),
                    b_r,
                    sd_x,
                    c,
                    sb,
                    phi_dt,
                    psi_bar[k] * dt,
                ]
            })
            .collect();
        Ok(Self {
            model,
            grid,
            cfg,
            steps,
            vx,
            mx,
            rho_p: (1.0 - model.rho * model.rho).sqrt(),
            rec,
        })
    }

    #[inline]
    fn step_state(
        &self,
        st: &[f64; 8],
        x: f64,
        y: f64,
        z: [f64; 4],
        sign: f64,
    ) -> (f64, f64, f64, f64) {
        let z_lam = sign * z[0];
        let z_r = self.model.rho * z_lam + self.rho_p * (sign * z[1]);
        let x_n = st[1] * x + st[3] * z_r;
        let y_n = cir_step(self.model, y, st[0], z_lam, self.cfg.cir_scheme);
        let dr_s = st[6] + st[2] * x + st[4] * z_r + st[5] * (sign * z[2]);
        let dl_s = if self.grid.has_credit {
            st[7] + 0.5 * (y + y_n) * st[0]
        } else {
            0.0
        };
        (x_n, y_n, dr_s, dl_s)
    }

    #[inline]
    fn step_pv(&self, k: usize, xs: (f64, f64), ints: (f64, f64), ds: (f64, f64, f64, f64)) -> f64 {
        use StochasticCreditRecoveryMode as Rm;
        let (x, x_n, ir, il, dp, dn, sp, sn) = (xs.0, xs.1, ints.0, ints.1, ds.0, ds.1, ds.2, ds.3);
        let cf = self.grid.cf_at_grid[k + 1];
        if !self.grid.has_credit {
            return if cf != 0.0 { cf * dn } else { 0.0 };
        }
        if self.cfg.recovery_mode == Rm::RecoveryOfMarketValue {
            return if cf != 0.0 {
                cf * (-ir - (1.0 - self.rec) * il).exp()
            } else {
                0.0
            };
        }
        let mut acc = if cf != 0.0 { cf * dn * sn } else { 0.0 };
        if self.rec > 0.0 {
            if self.cfg.recovery_mode == Rm::RecoveryOfPar {
                acc += self.rec * self.grid.notional_at_grid[k] * 0.5 * (dp + dn) * (sp - sn);
            } else {
                let rf = |ke: usize, xv: f64| -> f64 {
                    let (te, p0e, mom) = (
                        self.grid.times[ke],
                        self.grid.p_ref_grid[ke],
                        (self.vx[ke], self.mx[ke]),
                    );
                    self.grid
                        .cf_indices
                        .iter()
                        .filter(|&&j| j > k)
                        .map(|&j| {
                            self.grid.cf_at_grid[j]
                                * self.model.rf_zcb_from_moments(
                                    (te, self.grid.times[j]),
                                    (p0e, self.grid.p_ref_grid[j]),
                                    mom,
                                    xv,
                                )
                        })
                        .sum()
                };
                acc += self.rec * 0.5 * (dp * rf(k, x) + dn * rf(k + 1, x_n)) * (sp - sn);
            }
        }
        acc
    }

    fn sim_split_path(
        &self,
        rng: &PhiloxRng,
        pid: u64,
        sign: f64,
        k_exp: usize,
    ) -> (f64, f64, f64, f64) {
        let (mut x, mut y, mut ir, mut il, mut w_exp, mut xe, mut ye) =
            (0.0, self.model.y0, 0.0, 0.0, 1.0, 0.0, self.model.y0);
        let (mut irr, mut ilr, mut drp, mut srp, mut y_cont) = (0.0, 0.0, 1.0, 1.0, 0.0);
        for (k, st) in self.steps.iter().enumerate() {
            let (x_n, y_n, dr_s, dl_s) =
                self.step_state(st, x, y, rng.normal4(pid, k as u32), sign);
            if k < k_exp {
                (ir, il) = (ir + dr_s, il + dl_s);
                if k + 1 == k_exp {
                    (w_exp, xe, ye) = ((-ir - il).exp(), x_n, y_n);
                }
            } else {
                (irr, ilr) = (irr + dr_s, ilr + dl_s);
                let (dn, sn) = ((-irr).exp(), (-ilr).exp());
                y_cont += self.step_pv(k, (x, x_n), (irr, ilr), (drp, dn, srp, sn));
                (drp, srp) = (dn, sn);
            }
            (x, y) = (x_n, y_n);
        }
        (w_exp, xe, ye, y_cont)
    }
}

fn mc_antithetic_estimate(
    num_paths: usize,
    mut eval: impl FnMut(u64, f64) -> f64,
) -> Res<(f64, f64)> {
    let odd = !num_paths.is_multiple_of(2);
    let mut stats = AntitheticStats::new(odd);
    let push = |s: &mut AntitheticStats, v: f64| s.push(v).map_err(|_| Num("non-finite MC payoff"));
    for p in 0..num_paths.div_ceil(2) {
        let pos = eval(p as u64, 1.0);
        if p < num_paths / 2 {
            let neg = eval(p as u64, -1.0);
            if !odd {
                push(&mut stats, 0.5 * (pos + neg))?;
            } else {
                push(&mut stats, pos)?;
                push(&mut stats, neg)?;
            }
        } else {
            push(&mut stats, pos)?;
        }
    }
    stats.finish().map_err(|_| Num("non-finite MC estimate"))
}

struct McMarket<'a, C: YieldTermStructure<f64> + ?Sized>(
    Date,
    &'a C,
    &'a DayCounter,
    Option<&'a BondCreditCurve<f64>>,
    f64,
    f64,
);

fn mc_prepare<C: YieldTermStructure<f64> + ?Sized>(
    model: &SsrdRateCreditModel<f64>,
    bond: &StochasticCreditCallableBondSpec<f64>,
    m: &McMarket<'_, C>,
    config: &StochasticCreditMcConfig,
    extra_dates: &[Date],
) -> Res<ResolvedSsrdBondGrid<f64>> {
    model.validate()?;
    bond.validate()?;
    config.validate()?;
    ensure!(
        bond.events.is_empty(),
        BadIn("MC pricer requires non-callable underlying")
    );
    ensure!(
        m.5.is_finite() && (0.0..=1.0).contains(&m.5) && m.4.is_finite(),
        BadIn("invalid recovery/OAS")
    );
    let t_red = if m.0 >= bond.redemption_date {
        0.0
    } else {
        signed_yf(m.2, m.0, bond.redemption_date)?.max(0.0)
    };
    let max_dt = max_dt_for_m_matrix(model, &config.calibration_pde_config, t_red)?;
    let opts = GridBuildOpts(
        config.steps_per_year,
        extra_dates,
        &model.rate_vol_times,
        None,
        max_dt,
        m.5,
        config.recovery_mode,
    );
    let grid = build_resolved_ssrd_grid(bond, m.0, m.1, m.2, m.3, opts)?;
    ensure!(
        config
            .num_paths
            .checked_mul(grid.times.len().max(1))
            .is_some_and(|w| w <= MAX_MC_WORK),
        BadIn("MC path-step work exceeds safety cap")
    );
    Ok(grid)
}

/// Price a non-callable defaultable bond (FRP, FRT, or RMV) via correlated Alfonsi-CIR /
/// Andersen-QE + Exact-OU Monte Carlo with antithetic variates and Rao–Blackwellized default integration.
#[allow(clippy::too_many_arguments)]
pub fn price_stochastic_credit_bond_mc<C: YieldTermStructure<f64> + ?Sized>(
    model: &SsrdRateCreditModel<f64>,
    bond: &StochasticCreditCallableBondSpec<f64>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    oas_spread: f64,
    credit_curve: Option<&BondCreditCurve<f64>>,
    recovery_rate: f64,
    config: &StochasticCreditMcConfig,
) -> Res<StochasticCreditMcValuation> {
    let mkt = McMarket(
        as_of,
        reference_curve,
        curve_dc,
        credit_curve,
        oas_spread,
        recovery_rate,
    );
    let grid = mc_prepare(model, bond, &mkt, config, &[])?;
    if grid.times.len() <= 1 {
        let dirty_npv = grid.terminal_cash;
        return Ok(StochasticCreditMcValuation {
            dirty_npv,
            clean_npv: dirty_npv - grid.accrued_as_of,
            accrued_interest: grid.accrued_as_of,
            standard_error: 0.0,
            num_paths: config.num_paths,
        });
    }
    let runner = McRunner::build(model, &grid, oas_spread, recovery_rate, config)?;
    let rng = PhiloxRng::new(config.seed);
    let (mc_mean, standard_error) = mc_antithetic_estimate(config.num_paths, |pid, sign| {
        runner.sim_split_path(&rng, pid, sign, 0).3
    })?;
    let dirty_npv = mc_mean + grid.immediate_cash;
    Ok(StochasticCreditMcValuation {
        dirty_npv,
        clean_npv: dirty_npv - grid.accrued_as_of,
        accrued_interest: grid.accrued_as_of,
        standard_error,
        num_paths: config.num_paths,
    })
}

#[inline]
fn poly3_basis(x: f64, y: f64) -> [f64; 10] {
    let (x2, y2) = (x * x, y * y);
    [1.0, x, y, x2, x * y, y2, x2 * x, x2 * y, x * y2, y2 * y]
}

fn fit_poly3_regression(samples: &[(f64, f64, f64)]) -> Res<([f64; 4], [f64; 10])> {
    let inv_n = 1.0 / (samples.len() as f64);
    let (sx, sy) = samples
        .iter()
        .fold((0.0, 0.0), |(a, b), &(x, y, _)| (a + x, b + y));
    let (mx, my) = (sx * inv_n, sy * inv_n);
    let (vx, vy) = samples.iter().fold((0.0, 0.0), |(a, b), &(x, y, _)| {
        (a + (x - mx).powi(2), b + (y - my).powi(2))
    });
    let (sdx, sdy) = ((vx * inv_n).sqrt().max(1e-8), (vy * inv_n).sqrt().max(1e-8));
    let (mut ata, mut atb) = (DMatrix::<f64>::zeros(10, 10), DVector::<f64>::zeros(10));
    for &(xi, yi, yc) in samples {
        let b = poly3_basis((xi - mx) / sdx, (yi - my) / sdy);
        for r in 0..10 {
            atb[r] += b[r] * yc;
            for c in r..10 {
                ata[(r, c)] += b[r] * b[c];
            }
        }
    }
    for r in 0..10 {
        for c in 0..r {
            ata[(r, c)] = ata[(c, r)];
        }
        ata[(r, r)] += 1e-12;
    }
    let sol = ata
        .svd(true, true)
        .solve(&atb, 1e-12)
        .map_err(|_| Num("regression SVD failed"))?;
    Ok(([mx, my, sdx, sdy], std::array::from_fn(|i| sol[i])))
}

/// Price a standalone European call or put option on a non-callable defaultable bond
/// across $\rho_{r,\lambda} \in (-1, 1)$ via correlated Alfonsi-CIR / Andersen-QE + Exact-OU
/// Monte Carlo with independent out-of-sample degree-3 polynomial exercise regression.
#[allow(clippy::too_many_arguments)]
pub fn price_stochastic_credit_bond_option_mc<C: YieldTermStructure<f64> + ?Sized>(
    model: &SsrdRateCreditModel<f64>,
    option: &EuropeanRiskyBondOptionSpec<f64>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    oas_spread: f64,
    credit_curve: Option<&BondCreditCurve<f64>>,
    recovery_rate: f64,
    config: &StochasticCreditMcConfig,
) -> Res<StochasticCreditMcValuation> {
    option.validate()?;
    let t_exp = nonneg_yf(curve_dc, as_of, option.expiry_date)?;
    let extra = [option.expiry_date];
    let mkt = McMarket(
        as_of,
        reference_curve,
        curve_dc,
        credit_curve,
        oas_spread,
        recovery_rate,
    );
    let grid = mc_prepare(model, &option.bond, &mkt, config, &extra)?;
    if grid.times.len() <= 1 {
        let payoff = grid.european_option_payoff_at_m1(option, as_of)?;
        return Ok(StochasticCreditMcValuation {
            dirty_npv: payoff,
            clean_npv: payoff,
            accrued_interest: 0.0,
            standard_error: 0.0,
            num_paths: config.num_paths,
        });
    }
    let k_exp = grid.expiry_index(t_exp)?;
    let strike_d = option
        .strike
        .to_dirty(option.bond.accrued_interest_at(option.expiry_date)?);
    let runner = McRunner::build(model, &grid, oas_spread, recovery_rate, config)?;
    if k_exp == 0 {
        let price_rng = PhiloxRng::new(config.seed);
        let (mc_bond, se) = mc_antithetic_estimate(config.num_paths, |pid, sign| {
            runner.sim_split_path(&price_rng, pid, sign, 0).3
        })?;
        let bond_val = mc_bond + grid.immediate_cash_after(option.expiry_date);
        let payoff = if option.is_call {
            (bond_val - strike_d).max(0.0)
        } else {
            (strike_d - bond_val).max(0.0)
        };
        return Ok(StochasticCreditMcValuation {
            dirty_npv: payoff,
            clean_npv: payoff,
            accrued_interest: 0.0,
            standard_error: se,
            num_paths: config.num_paths,
        });
    }

    let n_train = (config.num_paths / 4).max(8_192);
    let train_rng = PhiloxRng::new(config.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut tr = Vec::with_capacity(n_train);
    for p in 0..n_train.div_ceil(2) {
        let (_, x1, y1, yc1) = runner.sim_split_path(&train_rng, p as u64, 1.0, k_exp);
        tr.push((x1, y1, yc1));
        if tr.len() < n_train {
            let (_, x2, y2, yc2) = runner.sim_split_path(&train_rng, p as u64, -1.0, k_exp);
            tr.push((x2, y2, yc2));
        }
    }
    let ([mx_s, my_s, sdx, sdy], beta) = fit_poly3_regression(&tr)?;
    let price_rng = PhiloxRng::new(config.seed);
    let sgn = if option.is_call { 1.0 } else { -1.0 };
    let (price, se) = mc_antithetic_estimate(config.num_paths, |pid, sign| {
        let (w_exp, xe, ye, yc) = runner.sim_split_path(&price_rng, pid, sign, k_exp);
        let b = poly3_basis((xe - mx_s) / sdx, (ye - my_s) / sdy);
        let b_hat: f64 = (0..10).map(|i| beta[i] * b[i]).sum();
        if sgn * (b_hat - strike_d) > 0.0 {
            w_exp * sgn * (yc - strike_d)
        } else {
            0.0
        }
    })?;
    Ok(StochasticCreditMcValuation {
        dirty_npv: price,
        clean_npv: price,
        accrued_interest: 0.0,
        standard_error: se,
        num_paths: config.num_paths,
    })
}
