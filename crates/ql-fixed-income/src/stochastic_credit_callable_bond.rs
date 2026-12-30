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
//! [`TapeScope::rollback_on_err`] and implicit differentiation via [`ql_instruments::try_lift_cashflow_rate`].

use crate::callable_bond::exercise_bound;
use crate::dated_bond_trs_and_repo::BondCreditCurve;
use crate::lgm_callable_and_bond_basket::{
    GridPoint, LgmCallPutPriceQuote, LgmCallableBondCallPutEvent, LgmCallableBondCoupon,
    LgmCallableBondError, LgmCallableBondSpec, accrued_at_fractional_day, eval_curve_df_rel,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual2, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_math::sample_moments::AntitheticStats;
use ql_math::{CirRiccatiError, PhiloxRng, cir_riccati, norm_cdf, try_brent_solve};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, TimeError};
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
const OPTION_TOLERANCE: f64 = 1e-10;
const MAX_MC_PATHS: usize = 10_000_000;
const MAX_MC_WORK: usize = 500_000_000;

#[inline]
fn nonneg_yf(dc: &DayCounter, a: Date, b: Date) -> Res<f64> {
    ensure!(b >= a, BadDate("target precedes reference"));
    let t = ql_curves::curve_time(dc, a, b);
    ensure!(t.is_finite() && t >= 0.0, BadDate("invalid year fraction"));
    Ok(t)
}

fn lgm_error(error: LgmCallableBondError) -> StochasticCreditBondError {
    use LgmCallableBondError as L;
    match error {
        L::InvalidInput(m) => BadIn(m),
        L::InvalidDates(m) => BadDate(m),
        L::Numerical(m) => Num(m),
        L::SpreadSolveFailed(m) => OasErr(m),
        L::Time(e) => e.into(),
        L::Math(e) => e.into(),
    }
}

#[inline]
fn smax<T: Real>(a: T, b: T, eps: Option<f64>) -> T {
    exercise_bound(a, b, 1., eps.unwrap_or(0.)).0
}
#[inline]
fn smin<T: Real>(a: T, b: T, eps: Option<f64>) -> T {
    exercise_bound(a, b, -1., eps.unwrap_or(0.)).0
}
#[inline]
fn apply_opt_jet<T: Real>(v: T, vs: T, k: T, eps: Option<f64>, is_put: bool) -> (T, T) {
    let sign = if is_put { 1. } else { -1. };
    let (price, weight) = exercise_bound(v, k, sign, eps.unwrap_or(0.));
    (price, vs * weight)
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

#[derive(Clone, Copy, PartialEq)]
enum SpatialScheme {
    Centered,
    Directional,
}

fn origin_stencil<T: Real>(nodes: &[f64], z: T, scheme: SpatialScheme) -> ([usize; 4], [T; 4]) {
    if scheme == SpatialScheme::Directional {
        // The retry must not extrapolate a nonnegative option through zero.
        let i = nodes
            .partition_point(|&v| v < z.val())
            .saturating_sub(1)
            .min(nodes.len() - 2);
        let w = (z - nodes[i]) / (nodes[i + 1] - nodes[i]);
        return ([i, i + 1, i, i], [T::one() - w, w, T::zero(), T::zero()]);
    }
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
            return p0.1 / p0.0;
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
            let (cr_ref, cr_dc) = credit_curve.meta();
            let t0 = nonneg_yf(cr_dc, cr_ref, as_of)?;
            let q0 = survival(Some(credit_curve), t0, T::one())?;
            times
                .iter()
                .map(|&t| {
                    let q = survival(Some(credit_curve), t0 + t, q0)?;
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
            let fixed = LgmCallableBondSpec::from_fixed_schedule(
                effective_date,
                maturity_date,
                notional,
                coupon_rate,
                frequency,
                calendar,
                bdc,
                coupon_dc,
                Vec::new(),
            )
            .map_err(lgm_error)?;
            Self::new(
                fixed.coupons,
                fixed.redemption_date,
                fixed.redemption_amount,
                notional,
                fixed.coupon_dc,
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
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            accrued_at_fractional_day(
                &self.coupons,
                self.redemption_date,
                &self.coupon_dc,
                date.days() as f64,
            )
            .map_err(lgm_error)
        })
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
    fn option_bounds_hold(&self, face: T, signed_expiry: bool) -> bool {
        // An inactive right must retain the plain bond's grid and risk.
        if signed_expiry && self.embedded_option_value.val() != 0. {
            return false;
        }
        self.call_option_value
            .val()
            .min(self.put_option_value.val())
            >= -OPTION_TOLERANCE * face.val()
    }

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

fn validate_credit_curve<T: Real>(cc: &BondCreditCurve<T>) -> Res<()> {
    cc.validate().map_err(|_| BadIn("invalid credit curve"))
}

fn survival<T: Real>(credit: Option<&BondCreditCurve<T>>, time: f64, q_asof: T) -> Res<T> {
    let Some(cc) = credit else {
        return Ok(T::one());
    };
    let rel = cc
        .survival_at_time(time)
        .map_err(|_| Num("invalid survival probability"))?
        / q_asof;
    ensure!(
        fin_pos(rel) && rel.val() <= 1.0 + 1e-12,
        Num("invalid survival probability")
    );
    Ok(rel)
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
    SpatialScheme,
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
        if self.6 == SpatialScheme::Directional {
            // Pair opposite quadrant differences along the correlation sign.
            // Scatter the same seven-point weights for the calibration adjoint.
            let positive = self.5.val() >= 0.0;
            let scale = if positive { self.5 } else { -self.5 };
            for i in 1..nx - 1 {
                for j in 1..ny - 1 {
                    let center = i * ny + j;
                    for dx in 0..=1 {
                        let dy = if positive { dx } else { 1 - dx };
                        let (ii, jj) = (i + 2 * dx - 1, j + 2 * dy - 1);
                        let w = scale * (0.5 * self.2[j] / (self.0.h[i][dx] * self.1.h[j][dy]));
                        let (corner, across, up) = (ii * ny + jj, ii * ny + j, i * ny + jj);
                        if TPOSE {
                            let mass = v[center] * w;
                            out[corner] += mass;
                            out[across] -= mass;
                            out[up] -= mass;
                            out[center] += mass;
                        } else {
                            out[center] += ((v[corner] - v[across]) - (v[up] - v[center])) * w;
                        }
                    }
                }
            }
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
        ws: &mut AdiWorkspace<T>,
    ) {
        let (nx, ny) = self.dims();
        self.apply_a0::<false>(u, &mut ws.a[0]);
        apply_tridiag_2d::<T, false, true>(u, self.4, nx, ny, &mut ws.a[2]);
        for k in 0..nx * ny {
            ws.rhs[k] = u[k] + (ws.a[0][k] + ws.a[2][k]) * h;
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
}

impl<T: Real> MwTerm<T> {
    fn freeze_to<U: Real>(&self) -> MwTerm<U> {
        let f = |x: T| U::from_f64(x.val());
        MwTerm {
            spread: f(self.spread),
            floor_d: f(self.floor_d),
        }
    }
}

#[derive(Clone)]
struct ResolvedSsrdBondGrid<T: Real> {
    single_expiry: Option<usize>,
    times: Vec<f64>,
    days: Vec<f64>,
    p_ref_grid: Vec<T>,
    q_surv_grid: Vec<T>,
    cf_at_grid: Vec<T>,
    cf_indices: Vec<usize>,
    redemption_amount: T,
    terminal_cash: T,
    terminal_coupons: T,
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
            single_expiry: None,
            times: vec![0.0],
            days: vec![0.0],
            p_ref_grid: vec![o],
            q_surv_grid: vec![o],
            cf_at_grid: vec![z],
            cf_indices: Vec::new(),
            redemption_amount: z,
            terminal_cash: z,
            terminal_coupons: z,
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
            single_expiry: self.single_expiry,
            times: self.times.clone(),
            days: self.days.clone(),
            p_ref_grid: freeze_vec(&self.p_ref_grid),
            q_surv_grid: freeze_vec(&self.q_surv_grid),
            cf_at_grid: freeze_vec(&self.cf_at_grid),
            cf_indices: self.cf_indices.clone(),
            redemption_amount: f(self.redemption_amount),
            terminal_cash: f(self.terminal_cash),
            terminal_coupons: f(self.terminal_coupons),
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

    fn filtered_events(&self, keep_calls: bool, keep_puts: bool) -> Self {
        let m = self.times.len();
        let mut out = self.clone();
        if !keep_calls {
            out.call_at_grid = vec![None; m];
            out.mw_at_grid = vec![Vec::new(); m];
            out.has_calls = false;
        }
        if !keep_puts {
            out.put_at_grid = vec![None; m];
            out.has_puts = false;
        }
        let mut p = self.redemption_amount;
        if let Some(put) = out.put_at_grid[m - 1] {
            p = smax(p, put, self.smooth_eps);
        }
        if let Some(call) = out.call_at_grid[m - 1] {
            p = smin(p, call, self.smooth_eps);
        }
        out.terminal_cash = self.terminal_coupons + p;
        out
    }

    fn expiry_index(&self, date: Date) -> Res<usize> {
        self.days
            .binary_search_by(|day| day.total_cmp(&f64::from(date.days())))
            .map_err(|_| BadDate("expiry not on grid"))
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

#[derive(Default)]
struct GridBuildOpts<'a> {
    steps_per_year: usize,
    extra_dates: &'a [Date],
    rate_knots: &'a [f64],
    discount_knots: &'a [f64],
    smooth_eps: Option<f64>,
    max_dt: Option<f64>,
}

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

// Keep dated cashflows and decisions in calendar order. A day-count plateau
// can stop the model clock while the credit or reference curve still moves.
fn market_grid<T: Real, C: YieldTermStructure<T> + ?Sized>(
    bond: &StochasticCreditCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
    opts: &GridBuildOpts<'_>,
) -> Res<(Vec<GridPoint>, T, T)> {
    if let Some(cc) = credit_curve {
        validate_credit_curve(cc)?;
    }
    let point = |d| {
        GridPoint::from_date(
            d,
            as_of,
            reference_curve.reference_date(),
            curve_dc,
            credit_curve,
        )
        .map_err(lgm_error)
    };
    let origin = point(as_of)?;
    let df_asof =
        eval_curve_df_rel(reference_curve, T::one(), origin.discount).map_err(lgm_error)?;
    let q_asof = survival(credit_curve, origin.credit, T::one())?;
    let mut points = vec![origin];
    if bond.redemption_date <= as_of {
        return Ok((points, df_asof, q_asof));
    }
    let mut dates = vec![bond.redemption_date];
    dates.extend_from_slice(opts.extra_dates);
    for c in &bond.coupons {
        if c.payment_date > as_of {
            dates.extend([c.accrual_start, c.accrual_end, c.payment_date]);
        }
    }
    for ev in &bond.events {
        let (s, e) = ev.dates();
        dates.extend([s, e]);
    }
    dates.sort_unstable();
    dates.dedup();

    let credit_knots = match credit_curve {
        Some(
            BondCreditCurve::PiecewiseHazardRate { times, .. }
            | BondCreditCurve::SurvivalProbabilities { times, .. },
        ) => times.as_slice(),
        _ => &[],
    };
    let mut left = origin;
    let mut fractions = Vec::new();
    for date in dates.into_iter().filter(|&d| d > as_of) {
        let right = point(date)?;
        fractions.clear();
        // Locate market knots on their native clock, within adjacent dated anchors.
        for (start, end, knots) in [
            (left.model, right.model, opts.rate_knots),
            (left.discount, right.discount, opts.discount_knots),
            (left.credit, right.credit, credit_knots),
        ] {
            ensure!(end >= start, BadDate("decreasing curve time"));
            let lo = knots.partition_point(|t| *t <= start + 1e-11);
            let hi = knots.partition_point(|t| *t < end - 1e-11);
            if hi > lo {
                fractions.extend(knots[lo..hi].iter().map(|t| (t - start) / (end - start)));
            }
        }
        fractions.sort_by(f64::total_cmp);
        fractions.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);
        for f in fractions.iter().copied().chain([1.0]) {
            let next = if f == 1. {
                right
            } else {
                left.interpolate(right, f)
            };
            let prev = *points.last().unwrap();
            let dt = next.model - prev.model;
            let steps = ((dt * opts.steps_per_year as f64).ceil() as usize)
                .max(opts.max_dt.map_or(1, |limit| (dt / limit).ceil() as usize))
                .max(1);
            ensure!(
                points.len().saturating_add(steps) <= MAX_TIME_STEPS,
                BadIn("time grid exceeds maximum step cap")
            );
            for j in 1..steps {
                points.push(prev.interpolate(next, j as f64 / steps as f64));
            }
            points.push(next);
        }
        left = right;
    }
    Ok((points, df_asof, q_asof))
}

fn build_resolved_ssrd_grid<T: Real, C: YieldTermStructure<T> + ?Sized>(
    bond: &StochasticCreditCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
    opts: GridBuildOpts<'_>,
) -> Res<ResolvedSsrdBondGrid<T>> {
    use StochasticCreditCallPutEvent::*;
    bond.validate()?;
    let (points, df_asof, q_asof) =
        market_grid(bond, as_of, reference_curve, curve_dc, credit_curve, &opts)?;
    if points.len() <= 1 {
        return Ok(ResolvedSsrdBondGrid::matured());
    }
    let accrued_as_of = bond.accrued_interest_at(as_of)?;
    let m = points.len();
    let mut p_ref_grid = Vec::with_capacity(m);
    let mut q_surv_grid = Vec::with_capacity(m);
    for p in &points {
        p_ref_grid
            .push(eval_curve_df_rel(reference_curve, df_asof, p.discount).map_err(lgm_error)?);
        q_surv_grid.push(survival(credit_curve, p.credit, q_asof)?);
    }
    let index = |d: Date| points.partition_point(|p| p.day < f64::from(d.days()));
    let mut cf_at_grid = vec![T::zero(); m];
    for c in &bond.coupons {
        if c.payment_date > as_of {
            cf_at_grid[index(c.payment_date)] += c.amount;
        }
    }
    let terminal_coupons = cf_at_grid[m - 1];
    cf_at_grid[m - 1] += bond.redemption_amount;
    let cf_indices = (1..m)
        .filter(|&k| cf_at_grid[k].val() != 0.0 || cf_at_grid[k].has_nonzero_derivative_lanes())
        .collect();
    let notional_at_grid = points
        .iter()
        .map(|p| p.notional(&bond.coupons, bond.notional))
        .collect();

    let eps = opts.smooth_eps;
    let (mut has_calls, mut has_puts) = (false, false);
    let (mut call_at_grid, mut put_at_grid, mut mw_at_grid) =
        (vec![None; m], vec![None; m], vec![Vec::new(); m]);
    for &ev in &bond.events {
        let (start, end) = ev.dates();
        if end < as_of {
            continue;
        }
        for k in index(start.max(as_of))..=index(end) {
            let acc = accrued_at_fractional_day(
                &bond.coupons,
                bond.redemption_date,
                &bond.coupon_dc,
                points[k].day,
            )
            .map_err(lgm_error)?;
            match ev {
                Call { strike, .. } => {
                    let dk = strike.to_dirty(acc);
                    call_at_grid[k] = Some(call_at_grid[k].map_or(dk, |p| smin(p, dk, eps)));
                    has_calls = true;
                }
                Put { strike, .. } => {
                    let dk = strike.to_dirty(acc);
                    put_at_grid[k] = Some(put_at_grid[k].map_or(dk, |p| smax(p, dk, eps)));
                    has_puts = true;
                }
                MakeWholeCall {
                    make_whole_spread: spread,
                    par_floor,
                    ..
                } => {
                    let floor_d = par_floor.to_dirty(acc);
                    if k < m - 1 {
                        mw_at_grid[k].push(MwTerm { spread, floor_d });
                    } else {
                        call_at_grid[k] =
                            Some(call_at_grid[k].map_or(floor_d, |p| smin(p, floor_d, eps)));
                    }
                    has_calls = true;
                }
            }
        }
    }
    let mut principal = bond.redemption_amount;
    if let Some(put) = put_at_grid[m - 1] {
        principal = smax(principal, put, eps);
    }
    if let Some(call) = call_at_grid[m - 1] {
        ensure!(
            put_at_grid[m - 1].is_none_or(|p| p.val() <= call.val()),
            BadIn("put strike > call strike")
        );
        principal = smin(principal, call, eps);
    }

    // Count resolved decisions. A fixed call at or below every make-whole
    // floor on the same day already determines the hard exercise strike.
    let single_expiry = match opts.extra_dates {
        [expiry] => Some(index(*expiry)),
        [] if has_calls != has_puts => {
            let mut dates = (0..m).filter(|&k| {
                call_at_grid[k].is_some() || put_at_grid[k].is_some() || !mw_at_grid[k].is_empty()
            });
            dates.next().filter(|&k| {
                dates.next().is_none()
                    && (mw_at_grid[k].is_empty()
                        || (eps.unwrap_or(0.) == 0.
                            && call_at_grid[k].is_some_and(|strike| {
                                mw_at_grid[k]
                                    .iter()
                                    .all(|mw| strike.val() <= mw.floor_d.val())
                            })))
            })
        }
        _ => None,
    }
    .filter(|&k| k > 0 && k < m - 1);

    Ok(ResolvedSsrdBondGrid {
        single_expiry,
        times: points.iter().map(|p| p.model).collect(),
        days: points.iter().map(|p| p.day).collect(),
        p_ref_grid,
        q_surv_grid,
        cf_at_grid,
        cf_indices,
        redemption_amount: bond.redemption_amount,
        terminal_cash: terminal_coupons + principal,
        terminal_coupons,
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
    signed_expiry: bool,
    scheme: SpatialScheme,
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
            signed_expiry: self.signed_expiry,
            scheme: self.scheme,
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

    // Dampen the residual after removing the option's affine secant over
    // the origin stencil. Opposite rights have the same residual, so the
    // calibrated HV scheme prices the forward in put-call parity.
    fn option_secant(
        &self,
        u: &[T],
        du: Option<&[T]>,
        k: T,
        is_call: bool,
    ) -> Option<([T; 2], [T; 2])> {
        let ny = self.gy.nodes.len();
        let mut lo = self.ox.0[0] * ny + self.oy.0[0];
        let mut hi = lo;
        for i in self.ox.0 {
            for j in self.oy.0 {
                let idx = i * ny + j;
                if u[idx].val() < u[lo].val() {
                    lo = idx;
                }
                if u[idx].val() > u[hi].val() {
                    hi = idx;
                }
            }
        }
        let (a, b) = if is_call { (lo, hi) } else { (hi, lo) };
        let side = if is_call { 1. } else { -1. };
        if (u[b].val() - k.val()) * side <= 0. {
            return None;
        }
        if (u[a].val() - k.val()) * side >= 0. {
            return Some(([T::one(), k], [T::zero(); 2]));
        }
        let width = u[b] - u[a];
        let w = (u[b] - k) / width;
        let (dw, da) = du.map_or((T::zero(), T::zero()), |d| {
            (((T::one() - w) * d[b] + w * d[a]) / width, d[a])
        });
        Some(([w, u[a]], [dw, da]))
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
    scheme: SpatialScheme,
) -> Res<CalibratedSsrdPde<T>> {
    let mut signed_expiry = false;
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
    let ox = origin_stencil(&gx.nodes, T::zero(), scheme);
    let oy = origin_stencil(&gy.nodes, model.y0 / y_scale, scheme);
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
                    let psi_int = if grid.has_credit {
                        model.cir_integrated_shift_at(grid.times[k + 1], grid.q_surv_grid[k + 1])?
                    } else {
                        T::zero()
                    };
                    if dt == 0. {
                        phi_bar.push(T::zero());
                        psi_bar.push(T::zero());
                    } else {
                        phi_bar.push(
                            (-(grid.p_ref_grid[k + 1] / grid.p_ref_grid[k]).ln()
                                + (half_vx_int[k + 1] - half_vx_int[k]))
                                / dt,
                        );
                        psi_bar.push((psi_int - prev) / dt);
                    }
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
                    if dt == 0. {
                        phi_bar.push(T::zero());
                        psi_bar.push(T::zero());
                        continue;
                    }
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
                        scheme,
                    );
                    ops.hv_adjoint_forward(&mut p_2d, (&b1_t, &b2_t), dt, config.hv_theta, &mut ws);
                    let a_joint = p_2d.iter().copied().fold(T::zero(), |a, v| a + v);
                    ensure!(fin_pos(a_joint), CalErr("non-positive 2D FP survival sum"));
                    // Select the mesh from the discounted state prices at exercise.
                    // A sign test on each option alone can reverse strike ordering.
                    if scheme == SpatialScheme::Centered && grid.single_expiry == Some(k + 1) {
                        signed_expiry = p_2d
                            .iter()
                            .any(|w| w.val() < -OPTION_TOLERANCE * a_joint.val());
                    }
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

    let min_intensity_shift = psi_bar
        .iter()
        .zip(grid.times.windows(2))
        .filter(|(_, pair)| pair[1] > pair[0])
        .map(|(p, _)| p.val())
        .reduce(f64::min)
        .unwrap_or(0.);
    if config.enforce_nonnegative_intensity && grid.has_credit {
        ensure!(
            min_intensity_shift >= -1e-12,
            CalErr("negative CIR++ intensity shift violates non-negative hazard")
        );
    }

    Ok(CalibratedSsrdPde {
        signed_expiry,
        scheme,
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

struct RollbackSpec<'a, T: Real>((usize, usize), T, T, (bool, bool, bool), &'a [bool]);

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

    fn apply_exercise_at(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        k: usize,
        u: &mut [T],
        mut du: Option<&mut [T]>,
        mw_k: &mut [T],
        call_eff: &mut [T],
    ) -> Res<()> {
        let (put_k, call_k, mw_terms) = (
            grid.put_at_grid[k],
            grid.call_at_grid[k],
            &grid.mw_at_grid[k],
        );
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
        if has_call {
            if let Some(ck) = call_k {
                call_eff.fill(ck);
            }
            for (mwi, &mw) in mw_terms.iter().enumerate() {
                self.eval_rf_bond_x(grid, k, k + 1, mw.spread, mw_k);
                for i in 0..nx {
                    let s_i = smax(mw.floor_d, mw_k[i], eps);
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
                call_eff.iter().all(|c| pk.val() <= c.val()),
                BadIn("put strike > effective call strike")
            );
        }
        for (i, &ck_val) in call_eff.iter().enumerate() {
            let (row, pk_i, ck_i) = (i * ny, put_k, has_call.then_some(ck_val));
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

    fn rollback_range(
        &self,
        grid: &ResolvedSsrdBondGrid<T>,
        u: &mut [T],
        mut du: Option<&mut [T]>,
        rs: &RollbackSpec<'_, T>,
        initial_jump: Option<Vec<T>>,
    ) -> Res<()> {
        let (nx, ny) = (self.1.gx.nodes.len(), self.1.gy.nodes.len());
        let (n, cds, (has, apply_ev, add_cf)) = (nx * ny, du.is_some(), rs.3);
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
        let [mut g0, mut g1] = std::array::from_fn(|_| z(has));
        let [mut dg0, mut dg1] = std::array::from_fn(|_| z(has && cds));
        let [mut rf_r, mut rf_l, mut mw_k, mut call_eff] =
            std::array::from_fn(|_| vec![T::zero(); nx]);

        let damp = apply_ev && self.2.rannacher_steps > 0 && rs.4.iter().any(|&v| v);
        let mut has_jump = initial_jump.is_some();
        let mut jump = initial_jump.unwrap_or_else(|| z(damp));
        let mut djump = z(damp && cds);
        for k in (rs.0.1..rs.0.0).rev() {
            let (t0, t1) = (grid.times[k], grid.times[k + 1]);
            let dt = t1 - t0;
            if dt == 0. {
                // No diffusion or OAS time passes. Apply the market curve ratios
                // directly and include any recovery before processing date k.
                let df = grid.p_ref_grid[k + 1] / grid.p_ref_grid[k];
                let q = grid.q_surv_grid[k + 1] / grid.q_surv_grid[k];
                let factor = df * q.pow(rs.2);
                for v in u.iter_mut() {
                    *v *= factor;
                }
                if let Some(du_s) = du.as_deref_mut() {
                    for v in du_s {
                        *v *= factor;
                    }
                }
                if has {
                    if self.2.recovery_mode == StochasticCreditRecoveryMode::RecoveryOfTreasury {
                        self.eval_rf_bond_x(grid, k, k + 1, T::zero(), &mut rf_l);
                    } else {
                        rf_l.fill(grid.notional_at_grid[k] * (T::one() + df) * 0.5);
                    }
                    let recovery = self.3 * (T::one() - q);
                    for (row, &base) in u.chunks_exact_mut(ny).zip(&rf_l) {
                        let amount = recovery * base;
                        for v in row {
                            *v += amount;
                        }
                    }
                }
            } else {
                let sig_r = self.0.sigma_r_at(0.5 * (t0 + t1));
                let ax = TridiagOp::build_x(&self.1.gx, self.1.x_scale, self.0.kappa_r, sig_r);
                let ops = StepOps(
                    &self.1.gx,
                    &self.1.gy,
                    &self.1.sqrt_y_unit,
                    &ax,
                    &ay,
                    self.0.rho * sig_r * self.0.sigma_lambda * inv_cs,
                    self.1.scheme,
                );
                let c_k = self.1.phi_bar[k] + rs.1 + rs.2 * self.1.psi_bar[k];
                let (exp_ck, inv_exp_ck) = ((c_k * dt).exp(), (-c_k * dt).exp());
                if has {
                    self.fill_source(grid, k, exp_ck, (&mut rf_r, &mut rf_l), (&mut g0, &mut g1));
                }
                let damp_whole = !has_jump && !apply_ev && rs.4[k] && self.2.rannacher_steps > 0;
                if has_jump || damp_whole {
                    let nr = self.2.rannacher_steps;
                    let h_sub = dt / nr as f64;
                    let (b1, b2) = TridiagFactor::pair(&ax, &ay, T::from_f64(h_sub), false)?;
                    for _ in 0..nr {
                        let j = if has_jump { &mut jump[..] } else { &mut *u };
                        ops.douglas_rannacher(j, (&b1, &b2), h_sub, &mut ws);
                        if cds {
                            ops.douglas_rannacher(&mut djump, (&b1, &b2), h_sub, &mut ws);
                        }
                    }
                }
                if !damp_whole {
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
                if has_jump {
                    for (v, dv) in u.iter_mut().zip(&jump) {
                        *v += *dv;
                    }
                    if let Some(du_s) = du.as_deref_mut() {
                        for (v, dv) in du_s.iter_mut().zip(&djump) {
                            *v += *dv;
                        }
                    }
                    has_jump = false;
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
            }
            if damp && k > 0 && rs.4[k - 1] && grid.times[k - 1] < grid.times[k] {
                jump.copy_from_slice(u);
                if let Some(du_s) = du.as_deref() {
                    djump.copy_from_slice(du_s);
                }
                self.apply_exercise_at(
                    grid,
                    k,
                    &mut jump,
                    cds.then_some(&mut djump[..]),
                    &mut mw_k,
                    &mut call_eff,
                )?;
                if jump.iter().all(|v| v.val() == jump[0].val()) {
                    u.copy_from_slice(&jump);
                    if let Some(du_s) = du.as_deref_mut() {
                        du_s.copy_from_slice(&djump);
                    }
                } else {
                    if grid.single_expiry == Some(k)
                        && let Some(strike) = grid.call_at_grid[k].or(grid.put_at_grid[k])
                        && let Some(([w, anchor], [dw, da])) =
                            self.1
                                .option_secant(u, du.as_deref(), strike, grid.has_calls)
                    {
                        let hold = T::one() - w;
                        if let Some(ds) = du.as_deref_mut() {
                            for (d, &v) in ds.iter_mut().zip(u.iter()) {
                                *d = hold * *d - dw * (v - anchor) + w * da;
                            }
                        }
                        for v in u.iter_mut() {
                            *v = hold * *v + w * anchor;
                        }
                    }
                    for (v, &base) in jump.iter_mut().zip(u.iter()) {
                        *v -= base;
                    }
                    if let Some(du_s) = du.as_deref() {
                        for (v, &base) in djump.iter_mut().zip(du_s) {
                            *v -= base;
                        }
                    }
                    has_jump = true;
                }
            } else if apply_ev {
                self.apply_exercise_at(grid, k, u, du.as_deref_mut(), &mut mw_k, &mut call_eff)?;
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
        let rs = RollbackSpec((m - 1, 0), oas, gamma, (has_src, true, true), ran);
        self.rollback_range(
            grid,
            &mut u,
            compute_ds.then_some(du.as_mut_slice()),
            &rs,
            None,
        )?;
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
        scheme: SpatialScheme,
    ) -> Res<(ResolvedSsrdBondGrid<T>, CalibratedSsrdPde<T>)> {
        self.model.validate()?;
        self.config.validate()?;
        let t_red = if as_of >= bond.redemption_date {
            0.0
        } else {
            nonneg_yf(curve_dc, as_of, bond.redemption_date)?
        };
        let max_dt = max_dt_for_m_matrix(&self.model, &self.config, t_red)?;
        ensure!(
            fin_nonneg(recovery_rate) && recovery_rate.val() <= 1.0,
            BadIn("invalid recovery/OAS")
        );
        let opts = GridBuildOpts {
            steps_per_year: self.config.steps_per_year,
            extra_dates,
            rate_knots: &self.model.rate_vol_times,
            smooth_eps: self.config.smooth_exercise_eps,
            max_dt,
            ..Default::default()
        };
        let grid =
            build_resolved_ssrd_grid(bond, as_of, reference_curve, curve_dc, credit_curve, opts)?;
        let cal = calibrate_ssrd_pde(&self.model, &grid, &self.config, scheme)?;
        Ok((grid, cal))
    }

    // Signed mixed differences and cubic interpolation can undershoot a far wing.
    // Retry once, discarding the failed tape and preserving the full input contract.
    fn with_option_bounds<R>(
        &self,
        evaluate: impl Fn(&Self, SpatialScheme) -> Res<Option<R>>,
    ) -> Res<R> {
        let trial = |engine: &Self, scheme| {
            TapeScope::rollback_on_err(|| evaluate(engine, scheme).map_err(Some)?.ok_or(None))
        };
        match trial(self, SpatialScheme::Centered) {
            Ok(report) => Ok(report),
            Err(Some(e)) => Err(e),
            Err(None) => {
                let mut refined = self.clone();
                let standard = StochasticCreditPdeConfig::default();
                refined.config.nx = (2 * self.config.nx - 1).clamp(standard.nx, MAX_PDE_NX);
                refined.config.ny = (2 * self.config.ny - 1).clamp(standard.ny, MAX_PDE_NY);
                refined.config.steps_per_year = (2 * self.config.steps_per_year)
                    .clamp(standard.steps_per_year, MAX_STEPS_PER_YEAR);
                trial(&refined, SpatialScheme::Directional)
                    .map_err(|e| e.unwrap_or(Num("negative option value on refined mesh")))
            }
        }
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
        self.with_option_bounds(|engine, scheme| {
            let (grid, cal) = engine.prepare(
                bond,
                as_of,
                reference_curve,
                curve_dc,
                credit_curve,
                recovery_rate,
                &[],
                scheme,
            )?;
            let rep = PdeContext(&engine.model, &cal, &engine.config, recovery_rate)
                .price_valuation(&grid, oas_spread)?;
            Ok(rep
                .option_bounds_hold(bond.notional, cal.signed_expiry)
                .then_some(rep))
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
        self.with_option_bounds(|engine, scheme| {
            option.validate()?;
            ensure!(
                fin_nonneg(recovery_rate) && recovery_rate.val() <= 1.0 && fin(oas_spread),
                BadIn("invalid recovery/OAS")
            );
            ensure!(
                option.expiry_date >= as_of,
                BadDate("expiry precedes valuation")
            );
            let extra = [option.expiry_date];
            let (grid, cal) = engine.prepare(
                &option.bond,
                as_of,
                reference_curve,
                curve_dc,
                credit_curve,
                recovery_rate,
                &extra,
                scheme,
            )?;
            if cal.signed_expiry {
                return Ok(None);
            }
            let m = grid.times.len();
            let k_exp = grid.expiry_index(option.expiry_date)?;
            let strike_d = option
                .strike
                .to_dirty(option.bond.accrued_interest_at(option.expiry_date)?);
            let ctx = PdeContext(&engine.model, &cal, &engine.config, recovery_rate);
            let (gamma, has_src) =
                recovery_gamma_and_src(engine.config.recovery_mode, recovery_rate, grid.has_credit);
            let mut u = vec![grid.terminal_cash; cal.gx.nodes.len() * cal.gy.nodes.len()];
            let no_ran = vec![false; m - 1];
            let leg1 = RollbackSpec(
                (m - 1, k_exp),
                oas_spread,
                gamma,
                (has_src, false, true),
                &no_ran,
            );
            ctx.rollback_range(&grid, &mut u, None, &leg1, None)?;
            let val = if grid.times[k_exp] == 0. {
                // No state uncertainty before expiry. Evaluate the kink once at
                // the origin, then knock out both legs before the exercise date.
                let v_bond = cal.eval_at_origin(&u);
                let raw = if option.is_call {
                    v_bond - strike_d
                } else {
                    strike_d - v_bond
                };
                grid.p_ref_grid[k_exp]
                    * grid.q_surv_grid[k_exp]
                    * smax(raw, T::zero(), engine.config.smooth_exercise_eps)
            } else {
                let secant = if engine.config.rannacher_steps > 0
                    && grid.times[k_exp - 1] < grid.times[k_exp]
                {
                    cal.option_secant(&u, None, strike_d, option.is_call)
                } else {
                    None
                };
                let mut initial_jump = secant.map(|_| Vec::with_capacity(u.len()));
                let difference = |v: T, k: T| if option.is_call { v - k } else { k - v };
                for v in &mut u {
                    let payoff = smax(
                        difference(*v, strike_d),
                        T::zero(),
                        engine.config.smooth_exercise_eps,
                    );
                    if let (Some(([w, anchor], _)), Some(j)) = (secant, initial_jump.as_mut()) {
                        *v = difference(*v, anchor) * w;
                        j.push(payoff - *v);
                    } else {
                        *v = payoff;
                    }
                }
                let mut opt_ran = vec![false; m - 1];
                opt_ran[k_exp - 1] = true;
                let leg2_g = if grid.has_credit { T::one() } else { T::zero() };
                let leg2 = RollbackSpec(
                    (k_exp, 0),
                    oas_spread,
                    leg2_g,
                    (false, false, false),
                    &opt_ran,
                );
                ctx.rollback_range(&grid, &mut u, None, &leg2, initial_jump)?;
                cal.eval_at_origin(&u)
            };
            ensure!(fin(val), Num("non-finite European risky bond option price"));
            Ok((val.val() >= -OPTION_TOLERANCE * option.bond.notional.val()).then_some(val))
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

/// Zero-correlation `LGM1F x CIR++` valuation for a non-callable defaultable bond
/// across FRP, FRT, and RMV. FRP integrates the dated recovery leg by Gauss-Legendre quadrature.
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

        let opts = GridBuildOpts {
            steps_per_year: 2,
            discount_knots: reference_curve.integration_knots(),
            ..Default::default()
        };
        let (points, df_ref, q_ref) =
            market_grid(bond, as_of, reference_curve, curve_dc, credit_curve, &opts)?;
        if points.len() <= 1 {
            return Ok(StochasticCreditBondValuation::straight(
                T::zero(),
                T::zero(),
            ));
        }
        let accrued = bond.accrued_interest_at(as_of)?;
        let discount = |p: GridPoint| {
            eval_curve_df_rel(reference_curve, df_ref, p.discount).map_err(lgm_error)
        };
        let mut cfs = vec![(points.len() - 1, bond.redemption_amount)];
        for c in &bond.coupons {
            if c.payment_date > as_of {
                let idx = points.partition_point(|p| p.day < f64::from(c.payment_date.days()));
                cfs.push((idx, c.amount));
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
            for &(k, cf) in &cfs {
                let tj = points[k].model;
                let p_rf = discount(points[k])?;
                let q = survival(credit_curve, points[k].credit, q_ref)?;
                let q_pow = if skip_g { T::one() } else { q.pow(gamma) };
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
            for &(k, cf) in &cfs {
                let p = points[k];
                let q = survival(credit_curve, p.credit, q_ref)?;
                dirty += cf * discount(p)? * (-oas_spread * p.model).exp() * q;
            }
            if live_rec && credit_curve.is_some() {
                let mut qa = T::one();
                let mut frt = vec![
                    T::zero();
                    if recovery_mode == Rm::RecoveryOfTreasury {
                        points.len()
                    } else {
                        0
                    }
                ];
                for (i, pair) in points.windows(2).enumerate() {
                    let (a, b) = (pair[0], pair[1]);
                    let qb = survival(credit_curve, b.credit, q_ref)?;
                    // Parameterize the default integral by fraction of this
                    // date interval, even if its model duration is zero.
                    let h = -(qb / qa).ln();
                    if recovery_mode == Rm::RecoveryOfTreasury {
                        let decay = decay_ratio(h + oas_spread * (b.model - a.model));
                        frt[i + 1] = frt[i] + qa * h * (-oas_spread * a.model).exp() * decay;
                    } else if h.val() > 0. || h.has_nonzero_derivative_lanes() {
                        // Resolve a concentrated default density within the GL8 panels.
                        let panels = ((h.val() / 2.).ceil() as usize).max(1);
                        let mut acc = T::zero();
                        for j in 0..panels {
                            for &(gx, gw) in &GL8 {
                                let f = (j as f64 + 0.5 * (1. + gx)) / (panels as f64);
                                let p = a.interpolate(b, f);
                                acc += discount(p)? * (-oas_spread * p.model - h * f).exp() * gw;
                            }
                        }
                        dirty += recovery_rate
                            * a.notional(&bond.coupons, bond.notional)
                            * qa
                            * h
                            * (acc * (0.5 / panels as f64));
                    }
                    qa = qb;
                }
                if !frt.is_empty() {
                    for &(k, cf) in &cfs {
                        dirty += cf * discount(points[k])? * recovery_rate * frt[k];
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
/// via bracketed Brent, Newton polishing and implicit differentiation,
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
    engine.with_option_bounds(|engine, scheme| {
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
            scheme,
        )?;
        ensure!(
            grid_t.times.last().is_some_and(|&t| t > 0.),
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
        if f_lo != 0. && f_hi != 0. && f_lo.signum() == f_hi.signum() {
            // A quote from price() can lie just outside the coarse bracket
            // when an endpoint has triggered the option-bound retry.
            if scheme == SpatialScheme::Centered && (g_f.has_calls || g_f.has_puts) {
                for s in [lo, hi] {
                    if !ctx_f
                        .price_valuation(&g_f, s)?
                        .option_bounds_hold(bond.notional.val(), c_f.signed_expiry)
                    {
                        return Ok(None);
                    }
                }
            }
            return Err(OasErr("target price not bracketed"));
        }

        let mut s_star = try_brent_solve(
            |s| {
                if s == lo {
                    Ok(f_lo)
                } else if s == hi {
                    Ok(f_hi)
                } else {
                    eval_f(s).map(|v| v - tgt_f)
                }
            },
            lo,
            hi,
            4. * f64::EPSILON,
            128,
            StochasticCreditBondError::Math,
        )?;

        let (mut best_s, mut best_abs_res, mut best_slope) = (s_star, f64::INFINITY, 0.0);
        for iter in 0..4 {
            let (v, slope) = ctx_f.solve_bond(&g_f, s_star, true, &ran)?;
            ensure!(
                slope.is_finite() && slope.abs() / tgt_f > 1e-16,
                OasErr("singular OAS slope")
            );
            let resid = v - tgt_f;
            if resid.abs() < best_abs_res {
                (best_s, best_abs_res, best_slope) = (s_star, resid.abs(), slope);
            }
            let cand = s_star - resid / slope;
            if iter == 3 || resid.abs() / tgt_f <= 4.0 * f64::EPSILON || !(lo..=hi).contains(&cand)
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

        let oas = ql_instruments::try_lift_cashflow_rate(
            s_star,
            || (val_t - target_dirty_t) / tgt_f,
            f_x / tgt_f,
            f_ss / tgt_f,
            |s| Ok((ctx_t.solve_bond(&grid_t, s, false, &ran)?.0 - target_dirty_t) / tgt_f),
            |e| match e {
                ql_ad::AdError::SingularJacobian => OasErr("singular OAS Jacobian"),
                ql_ad::AdError::NonFiniteJacobian => Num("non-finite lifted OAS"),
            },
        )?;
        ensure!(fin(oas), Num("non-finite lifted OAS"));

        let rep = ctx_t.price_valuation(&grid_t, oas)?;
        let repricing_error = (rep.dirty_npv.val() - tgt_f).abs();
        ensure!(
            repricing_error / tgt_f <= 1e-9,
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

        let quote = StochasticCreditBondOasReport {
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
        };
        Ok(rep
            .option_bounds_hold(bond.notional, cal_t.signed_expiry)
            .then_some(quote))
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
                let dt = grid.times[k + 1] - grid.times[k];
                psi.push(if dt > 0. { (pi - prev) / dt } else { 0. });
                prev = pi;
            }
            psi
        } else {
            let mut cal_cfg = cfg.calibration_pde_config;
            cal_cfg.calibration_mode = SurvivalCalibrationMode::ForwardFokkerPlanck;
            calibrate_ssrd_pde(model, grid, &cal_cfg, SpatialScheme::Centered)?.psi_bar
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
                    if dt > 0. {
                        psi_bar[k] * dt
                    } else {
                        -(grid.q_surv_grid[k + 1] / grid.q_surv_grid[k]).ln()
                    },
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
        let mut draw = 0_u32;
        for (k, st) in self.steps.iter().enumerate() {
            let (x_n, y_n, dr_s, dl_s) = if st[0] == 0. {
                (x, y, st[6], st[7])
            } else {
                let state = self.step_state(st, x, y, rng.normal4(pid, draw), sign);
                draw += 1;
                state
            };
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
        nonneg_yf(m.2, m.0, bond.redemption_date)?
    };
    let max_dt = max_dt_for_m_matrix(model, &config.calibration_pde_config, t_red)?;
    let opts = GridBuildOpts {
        steps_per_year: config.steps_per_year,
        extra_dates,
        rate_knots: &model.rate_vol_times,
        max_dt,
        ..Default::default()
    };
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
    let dirty_npv = mc_mean;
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
    ensure!(
        option.expiry_date >= as_of,
        BadDate("expiry precedes valuation")
    );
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
    let k_exp = grid.expiry_index(option.expiry_date)?;
    let strike_d = option
        .strike
        .to_dirty(option.bond.accrued_interest_at(option.expiry_date)?);
    let runner = McRunner::build(model, &grid, oas_spread, recovery_rate, config)?;
    if grid.times[k_exp] == 0. {
        let price_rng = PhiloxRng::new(config.seed);
        let (mc_bond, se) = mc_antithetic_estimate(config.num_paths, |pid, sign| {
            runner.sim_split_path(&price_rng, pid, sign, k_exp).3
        })?;
        let expiry_weight = grid.p_ref_grid[k_exp] * grid.q_surv_grid[k_exp];
        let bond_val = mc_bond;
        let payoff = if option.is_call {
            (bond_val - strike_d).max(0.0)
        } else {
            (strike_d - bond_val).max(0.0)
        };
        let payoff = payoff * expiry_weight;
        ensure!(payoff.is_finite(), Num("non-finite option price"));
        return Ok(StochasticCreditMcValuation {
            dirty_npv: payoff,
            clean_npv: payoff,
            accrued_interest: 0.0,
            standard_error: se * expiry_weight,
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
