//! Exact Affine Stochastic-Volatility Jarrow–Yildirim (`SV-JY`) Hybrid Inflation–Rates Engine.
//!
//! Implements the 4-driver affine stochastic-volatility Jarrow–Yildirim model under the nominal
//! risk-neutral measure $\mathbb{Q}_n$ (Kruse 2011; Mercurio & Moreni 2006/2009;
//! Singor–Grzelak–Oosterlee 2013):
//!
//! - $dV_t = \kappa_v(\theta_v - V_t)\,dt + \xi_v\sqrt{V_t}\,dW_t^V$, $V_0 = v_0 > 0$
//! - $dx_n = (y_n - \kappa_n x_n)\,dt + \sigma_n(t)\sqrt{V_t}\,dW_t^n$, $dy_n = (\sigma_n(t)^2 V_t - 2\kappa_n y_n)\,dt$
//! - $dx_r = (y_r - \rho_{rI}\sigma_r(t)\sigma_I(t)V_t - \kappa_r x_r)\,dt + \sigma_r(t)\sqrt{V_t}\,dW_t^r$, $dy_r = (\sigma_r(t)^2 V_t - 2\kappa_r y_r)\,dt$
//! - $dy_I = (x_n - x_r - \frac{1}{2}\sigma_I(t)^2 V_t)\,dt + \sigma_I(t)\sqrt{V_t}\,dW_t^I$, $I(t) = I_{\mathrm{fwd}}(0, t)e^{y_I(t)}$
//!
//! Features:
//! - Exact pathwise nominal/real bonds $P_k(t, T)$ with dated seasonality & CPI lag support.
//! - Branch-cut-free 4th-order commutator-free Albrecher–Mayer–Schoutens (CF4-AMS) scalar complex
//!   Riccati solver for ZC CPI, forward-starting YoY, and European ZCIIS swaption characteristic
//!   functions with removable-singularity handling as $\xi_v \to 0^+$.
//! - Dual-method Fang–Oosterlee COS and Lewis (2001) Fourier pricers for ZC CPI caps/floors,
//!   TIPS/OATi deflation floors, YoY caplets/floorlets, and European ZCIIS swaptions.
//! - Equilibrated Levenberg–Marquardt + SVD-guarded [`ql_ad::IftSystemSensitivity`] joint smile calibration
//!   of piecewise $\sigma_I(t_k)$ and $(\kappa_v, \xi_v, \rho_{IV})$.
//! - 2D/3D Hundsdorfer–Verwer ADI PDE rollback (`<T: Real>`) with Rannacher damping and 1D-IFT
//!   OAS/OAD/OAC, plus positivity-preserving 6-state Smooth-QE MC and 2-pass out-of-sample LSMC
//!   in [`adi_and_mc`].

use crate::{
    CpiObservation, DatedCpiCouponError, DatedCpiError, DatedSeasonalityError,
    DatedYoyCapFloorError, DatedYoyError, DatedZciisError, Jy3fError, Jy3fParams,
    MonthlyCpiHistory, MonthlyCpiIndex, MonthlyZeroCurve, MonthlyZeroError, cpi_month_offset,
    cpi_month_start, observation_is_fixed,
};
use nalgebra::{Matrix3, Matrix4};
use ql_ad::{AdError, Dual2, Real, TapeScope};
use ql_curves::DatedCashflowError;
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;
use ql_time::{Date, DayCounter, TimeError};
use std::ops::{Add, Div, Mul, Neg, Sub};
use thiserror::Error;

pub mod adi_and_mc;
pub use adi_and_mc::*;

pub mod calibration;
pub use calibration::*;

pub mod mc_lsmc;

/// Typed error contract for the exact affine SV-JY inflation–rates engine.
#[derive(Debug, Error)]
pub enum SvJyInflationError {
    #[error("invalid SV-JY parameters, volatility schedule, or trade inputs: {0}")]
    InvalidParameters(&'static str),
    #[error("4x4 SV-JY correlation matrix is not positive semidefinite")]
    NonPsdCorrelation,
    #[error("invalid valuation, observation, exercise, or payment dates")]
    InvalidDates,
    #[error("invalid HV-ADI PDE grid or Monte Carlo configuration: {0}")]
    InvalidGridConfig(&'static str),
    #[error("invalid SV-JY calibration quote or configuration: {0}")]
    InvalidCalibration(&'static str),
    #[error("SV-JY smile calibration failed to converge: {0}")]
    CalibrationFailed(&'static str),
    #[error("singular or ill-conditioned Jacobian during SV-JY IFT sensitivity lift")]
    SingularJacobian,
    #[error("non-finite numerical valuation encountered: {0}")]
    NumericalFailure(&'static str),
    #[error("1D OAS root solve failed to bracket or converge")]
    OasSolveFailed,
    #[error(transparent)]
    Ad(#[from] AdError),
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Seasonality(#[from] DatedSeasonalityError),
    #[error(transparent)]
    Zciis(#[from] DatedZciisError),
    #[error(transparent)]
    YoyCapFloor(#[from] DatedYoyCapFloorError),
    #[error(transparent)]
    YoyObs(#[from] DatedYoyError),
    #[error(transparent)]
    CpiCoupon(#[from] DatedCpiCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Jy3f(#[from] Jy3fError),
}

pub type SvJyResult<T> = Result<T, SvJyInflationError>;

#[inline]
pub(crate) fn ensure(cond: bool, err: SvJyInflationError) -> SvJyResult<()> {
    if cond { Ok(()) } else { Err(err) }
}

#[inline]
pub(crate) fn all_finite<T: Real>(xs: &[T]) -> bool {
    xs.iter().all(|x| x.all_lanes_finite())
}

#[inline]
pub(crate) fn pos_finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}

#[inline]
pub(crate) fn nonneg_finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}

#[inline]
pub(crate) fn g_factor<T: Real>(kappa: T, tau: f64) -> T {
    if tau <= 0.0 {
        T::zero()
    } else {
        decay_ratio(kappa * tau) * tau
    }
}

/// Piecewise-constant factor volatility schedule $\sigma_k(t)$ on breakpoints `step_times`.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyFactorVol<T: Real = f64> {
    pub step_times: Vec<f64>,
    pub sigmas: Vec<T>,
}

impl<T: Real> SvJyFactorVol<T> {
    pub fn constant(sigma: T) -> Self {
        Self {
            step_times: Vec::new(),
            sigmas: vec![sigma],
        }
    }

    pub fn piecewise(step_times: Vec<f64>, sigmas: Vec<T>) -> Self {
        Self { step_times, sigmas }
    }

    pub fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SvJyFactorVol<U> {
        SvJyFactorVol {
            step_times: self.step_times.clone(),
            sigmas: self.sigmas.iter().copied().map(&mut f).collect(),
        }
    }

    pub fn validate(&self) -> SvJyResult<()> {
        ensure(
            self.sigmas.len() == self.step_times.len() + 1,
            SvJyInflationError::InvalidParameters("sigmas.len() must equal step_times.len() + 1"),
        )?;
        for (i, &t) in self.step_times.iter().enumerate() {
            ensure(
                t.is_finite() && t > 0.0 && (i == 0 || t > self.step_times[i - 1]),
                SvJyInflationError::InvalidParameters("step_times must be strictly increasing > 0"),
            )?;
        }
        ensure(
            self.sigmas.iter().all(|&s| nonneg_finite(s)),
            SvJyInflationError::InvalidParameters("factor volatilities must be finite and >= 0"),
        )?;
        Ok(())
    }

    #[inline]
    pub fn at(&self, t: f64) -> T {
        let idx = self.step_times.partition_point(|&ts| ts <= t);
        self.sigmas[idx.min(self.sigmas.len() - 1)]
    }
}

/// 4x4 correlation structure on $(W^n, W^r, W^I, W^V)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyCorrelation<T: Real = f64> {
    pub rho_nr: T,
    pub rho_ni: T,
    pub rho_nv: T,
    pub rho_ri: T,
    pub rho_rv: T,
    pub rho_iv: T,
}

impl<T: Real> SvJyCorrelation<T> {
    pub fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SvJyCorrelation<U> {
        SvJyCorrelation {
            rho_nr: f(self.rho_nr),
            rho_ni: f(self.rho_ni),
            rho_nv: f(self.rho_nv),
            rho_ri: f(self.rho_ri),
            rho_rv: f(self.rho_rv),
            rho_iv: f(self.rho_iv),
        }
    }

    pub fn matrix(&self) -> [[T; 4]; 4] {
        let one = T::one();
        [
            [one, self.rho_nr, self.rho_ni, self.rho_nv],
            [self.rho_nr, one, self.rho_ri, self.rho_rv],
            [self.rho_ni, self.rho_ri, one, self.rho_iv],
            [self.rho_nv, self.rho_rv, self.rho_iv, one],
        ]
    }

    pub fn validate(&self) -> SvJyResult<()> {
        let rs = [
            self.rho_nr,
            self.rho_ni,
            self.rho_nv,
            self.rho_ri,
            self.rho_rv,
            self.rho_iv,
        ];
        ensure(
            all_finite(&rs) && rs.iter().all(|r| r.val().abs() <= 1.0),
            SvJyInflationError::NonPsdCorrelation,
        )?;
        let (nr, ni, nv, ri, rv, iv) = (
            self.rho_nr.val(),
            self.rho_ni.val(),
            self.rho_nv.val(),
            self.rho_ri.val(),
            self.rho_rv.val(),
            self.rho_iv.val(),
        );
        let mat = Matrix4::new(
            1.0, nr, ni, nv, nr, 1.0, ri, rv, ni, ri, 1.0, iv, nv, rv, iv, 1.0,
        );
        let eigs = mat.symmetric_eigenvalues();
        ensure(
            eigs.iter()
                .all(|&e| e.is_finite() && e >= -64.0 * f64::EPSILON),
            SvJyInflationError::NonPsdCorrelation,
        )?;
        Ok(())
    }

    /// Conditional 3x3 Cholesky factor $L_{3|V}$ of $\mathrm{Cov}(W^n, W^r, W^I \mid W^V)$.
    pub fn conditional_cholesky_3x3(&self) -> [[T; 3]; 3] {
        let c = [
            [
                T::one() - self.rho_nv * self.rho_nv,
                self.rho_nr - self.rho_nv * self.rho_rv,
                self.rho_ni - self.rho_nv * self.rho_iv,
            ],
            [
                self.rho_nr - self.rho_nv * self.rho_rv,
                T::one() - self.rho_rv * self.rho_rv,
                self.rho_ri - self.rho_rv * self.rho_iv,
            ],
            [
                self.rho_ni - self.rho_nv * self.rho_iv,
                self.rho_ri - self.rho_rv * self.rho_iv,
                T::one() - self.rho_iv * self.rho_iv,
            ],
        ];
        cholesky_3x3_psd(c)
    }

    /// Exact strict-PD interval $(\rho_{IV}^{\min}, \rho_{IV}^{\max})$ holding all other 5 correlations fixed.
    pub fn admissible_rho_iv_bounds(&self) -> SvJyResult<(f64, f64)> {
        let (nr, ni, ri, nv, rv) = (
            self.rho_nr.val(),
            self.rho_ni.val(),
            self.rho_ri.val(),
            self.rho_nv.val(),
            self.rho_rv.val(),
        );
        let c3 = Matrix3::new(1.0, nr, ni, nr, 1.0, ri, ni, ri, 1.0);
        let eigs = c3.symmetric_eigenvalues();
        ensure(
            eigs.iter().all(|&e| e.is_finite() && e > 1e-10),
            SvJyInflationError::NonPsdCorrelation,
        )?;
        let inv = c3
            .try_inverse()
            .ok_or(SvJyInflationError::NonPsdCorrelation)?;
        let a = inv[(2, 2)];
        let b = inv[(0, 2)] * nv + inv[(1, 2)] * rv;
        let c = inv[(0, 0)] * nv * nv + 2.0 * inv[(0, 1)] * nv * rv + inv[(1, 1)] * rv * rv - 1.0;
        let disc = b * b - a * c;
        ensure(
            a > 0.0 && disc.is_finite() && disc > 1e-10,
            SvJyInflationError::NonPsdCorrelation,
        )?;
        let root = disc.sqrt();
        let lo = ((-b - root) / a).clamp(-1.0, 1.0);
        let hi = ((-b + root) / a).clamp(-1.0, 1.0);
        ensure(hi - lo > 1e-6, SvJyInflationError::NonPsdCorrelation)?;
        Ok((lo, hi))
    }
}

pub(crate) fn cholesky_3x3_psd<T: Real>(cov: [[T; 3]; 3]) -> [[T; 3]; 3] {
    let mut l = [[T::zero(); 3]; 3];
    if cov[0][0].val() > 64.0 * f64::EPSILON {
        l[0][0] = cov[0][0].sqrt();
        l[1][0] = cov[1][0] / l[0][0];
        l[2][0] = cov[2][0] / l[0][0];
    }
    let s11 = cov[1][1] - l[1][0] * l[1][0];
    if s11.val() > 64.0 * f64::EPSILON * cov[1][1].val().max(1.0) {
        l[1][1] = s11.sqrt();
        l[2][1] = (cov[2][1] - l[2][0] * l[1][0]) / l[1][1];
    }
    let s22 = cov[2][2] - l[2][0] * l[2][0] - l[2][1] * l[2][1];
    if s22.val() > 64.0 * f64::EPSILON * cov[2][2].val().max(1.0) {
        l[2][2] = s22.sqrt();
    }
    l
}

/// Complete parameter set for the exact affine 4-driver SV-JY inflation–rates model.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyParams<T: Real = f64> {
    pub reference_date: Date,
    pub clock: DayCounter,
    pub kappa_n: T,
    pub kappa_r: T,
    pub sigma_n: SvJyFactorVol<T>,
    pub sigma_r: SvJyFactorVol<T>,
    pub sigma_i: SvJyFactorVol<T>,
    pub kappa_v: T,
    pub theta_v: T,
    pub xi_v: T,
    pub v0: T,
    pub corr: SvJyCorrelation<T>,
}

impl<T: Real> SvJyParams<T> {
    /// Construct a continuous-time SV-JY parameter set anchored at an arbitrary default date.
    #[allow(clippy::too_many_arguments)]
    pub fn continuous(
        kappa_n: T,
        kappa_r: T,
        sigma_n: SvJyFactorVol<T>,
        sigma_r: SvJyFactorVol<T>,
        sigma_i: SvJyFactorVol<T>,
        kappa_v: T,
        theta_v: T,
        xi_v: T,
        v0: T,
        corr: SvJyCorrelation<T>,
    ) -> Self {
        Self {
            reference_date: Date::from_ymd(2025, 1, 1).expect("valid default date"),
            clock: DayCounter::Act365Fixed,
            kappa_n,
            kappa_r,
            sigma_n,
            sigma_r,
            sigma_i,
            kappa_v,
            theta_v,
            xi_v,
            v0,
            corr,
        }
    }

    /// Construct SV-JY parameters from a dated 3F Gaussian [`Jy3fParams`] plus CIR variance parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_jy3f(
        jy: &Jy3fParams<T>,
        kappa_v: T,
        theta_v: T,
        xi_v: T,
        v0: T,
        rho_nv: T,
        rho_rv: T,
        rho_iv: T,
    ) -> SvJyResult<Self> {
        let to_vol = |dates: &[Date], sigmas: &[T]| -> SvJyResult<SvJyFactorVol<T>> {
            let mut times = Vec::with_capacity(dates.len());
            for &d in dates {
                let t = jy.clock.year_fraction(jy.reference_date, d, None, None);
                ensure(
                    d > jy.reference_date && t.is_finite() && t > 0.0,
                    SvJyInflationError::InvalidDates,
                )?;
                times.push(t);
            }
            Ok(SvJyFactorVol::piecewise(times, sigmas.to_vec()))
        };
        Ok(Self {
            reference_date: jy.reference_date,
            clock: jy.clock.clone(),
            kappa_n: jy.a_nom,
            kappa_r: jy.a_real,
            sigma_n: to_vol(&jy.sigma_nom.step_dates, &jy.sigma_nom.sigmas)?,
            sigma_r: to_vol(&jy.sigma_real.step_dates, &jy.sigma_real.sigmas)?,
            sigma_i: to_vol(&jy.sigma_cpi.step_dates, &jy.sigma_cpi.sigmas)?,
            kappa_v,
            theta_v,
            xi_v,
            v0,
            corr: SvJyCorrelation {
                rho_nr: jy.rho_nom_real,
                rho_ni: jy.rho_nom_cpi,
                rho_nv,
                rho_ri: jy.rho_real_cpi,
                rho_rv,
                rho_iv,
            },
        })
    }

    pub fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SvJyParams<U> {
        SvJyParams {
            reference_date: self.reference_date,
            clock: self.clock.clone(),
            kappa_n: f(self.kappa_n),
            kappa_r: f(self.kappa_r),
            sigma_n: self.sigma_n.map_scalars(&mut f),
            sigma_r: self.sigma_r.map_scalars(&mut f),
            sigma_i: self.sigma_i.map_scalars(&mut f),
            kappa_v: f(self.kappa_v),
            theta_v: f(self.theta_v),
            xi_v: f(self.xi_v),
            v0: f(self.v0),
            corr: self.corr.map_scalars(&mut f),
        }
    }
}

/// Validated exact affine 4-driver Stochastic-Volatility Jarrow–Yildirim (`SV-JY`) model.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyModel<T: Real = f64> {
    params: SvJyParams<T>,
    merged_breakpoints: Vec<f64>,
}

impl<T: Real> SvJyModel<T> {
    pub fn new(params: SvJyParams<T>) -> SvJyResult<Self> {
        TapeScope::rollback_on_err(|| {
            ensure(
                all_finite(&[
                    params.kappa_n,
                    params.kappa_r,
                    params.kappa_v,
                    params.theta_v,
                    params.xi_v,
                    params.v0,
                ]),
                SvJyInflationError::InvalidParameters("non-finite SV-JY scalar parameter"),
            )?;
            ensure(
                nonneg_finite(params.kappa_v)
                    && pos_finite(params.theta_v)
                    && nonneg_finite(params.xi_v)
                    && pos_finite(params.v0),
                SvJyInflationError::InvalidParameters(
                    "require kappa_v >= 0, theta_v > 0, xi_v >= 0, v0 > 0",
                ),
            )?;
            params.sigma_n.validate()?;
            params.sigma_r.validate()?;
            params.sigma_i.validate()?;
            params.corr.validate()?;
            let mut merged = Vec::with_capacity(
                params.sigma_n.step_times.len()
                    + params.sigma_r.step_times.len()
                    + params.sigma_i.step_times.len(),
            );
            merged.extend_from_slice(&params.sigma_n.step_times);
            merged.extend_from_slice(&params.sigma_r.step_times);
            merged.extend_from_slice(&params.sigma_i.step_times);
            merged.sort_by(f64::total_cmp);
            merged.dedup_by(|a, b| (*a - *b).abs() <= 1e-14);
            Ok(Self {
                params,
                merged_breakpoints: merged,
            })
        })
    }

    pub fn params(&self) -> &SvJyParams<T> {
        &self.params
    }

    pub fn merged_breakpoints(&self) -> &[f64] {
        &self.merged_breakpoints
    }

    pub fn map_scalars<U: Real>(&self, f: impl FnMut(T) -> U) -> SvJyModel<U> {
        SvJyModel {
            params: self.params.map_scalars(f),
            merged_breakpoints: self.merged_breakpoints.clone(),
        }
    }

    #[inline]
    pub fn g_nom(&self, t: f64, maturity: f64) -> T {
        g_factor(self.params.kappa_n, maturity - t)
    }

    #[inline]
    pub fn g_real(&self, t: f64, maturity: f64) -> T {
        g_factor(self.params.kappa_r, maturity - t)
    }

    /// Exact pathwise nominal zero-coupon bond $P_n(t, T) = \frac{P_n(0,T)}{P_n(0,t)}\exp(-G_n x_n - \frac{1}{2}G_n^2 y_n)$.
    pub fn nominal_bond_price(
        &self,
        t: f64,
        maturity: f64,
        p0_t: T,
        p0_maturity: T,
        x_n: T,
        y_n: T,
    ) -> SvJyResult<T> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t.is_finite() && maturity.is_finite() && t >= 0.0 && maturity >= t,
                SvJyInflationError::InvalidDates,
            )?;
            ensure(
                pos_finite(p0_t) && pos_finite(p0_maturity) && all_finite(&[x_n, y_n]),
                SvJyInflationError::InvalidParameters("invalid nominal bond inputs"),
            )?;
            let gn = self.g_nom(t, maturity);
            let price = (p0_maturity / p0_t) * (-gn * x_n - gn * gn * y_n * 0.5).exp();
            ensure(
                pos_finite(price),
                SvJyInflationError::NumericalFailure("non-positive nominal bond price"),
            )?;
            Ok(price)
        })
    }

    /// Exact pathwise real zero-coupon bond $P_r(t, T) = \frac{P_r(0,T)}{P_r(0,t)}\exp(-G_r x_r - \frac{1}{2}G_r^2 y_r)$.
    pub fn real_bond_price(
        &self,
        t: f64,
        maturity: f64,
        pr0_t: T,
        pr0_maturity: T,
        x_r: T,
        y_r: T,
    ) -> SvJyResult<T> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t.is_finite() && maturity.is_finite() && t >= 0.0 && maturity >= t,
                SvJyInflationError::InvalidDates,
            )?;
            ensure(
                pos_finite(pr0_t) && pos_finite(pr0_maturity) && all_finite(&[x_r, y_r]),
                SvJyInflationError::InvalidParameters("invalid real bond inputs"),
            )?;
            let gr = self.g_real(t, maturity);
            let price = (pr0_maturity / pr0_t) * (-gr * x_r - gr * gr * y_r * 0.5).exp();
            ensure(
                pos_finite(price),
                SvJyInflationError::NumericalFailure("non-positive real bond price"),
            )?;
            Ok(price)
        })
    }

    /// Exact CPI level $I(t) = I_{\mathrm{fwd}}(0, t) e^{y_I(t)}$.
    #[inline]
    pub fn cpi_level(&self, i_fwd_0_t: T, y_i: T) -> T {
        i_fwd_0_t * y_i.exp()
    }

    /// Exact Fisher no-arbitrage real discount factor $P_r(0, t) = P_n(0, t) I_{\mathrm{fwd}}(0, t) / I_0$.
    #[inline]
    pub fn real_discount_factor(&self, p_n_0_t: T, i_fwd_0_t: T, i_0: T) -> T {
        p_n_0_t * i_fwd_0_t / i_0
    }

    /// Expected variance $\mathbb{E}^{\mathbb{Q}_n}\[V_t\] = \theta_v + (v_0 - \theta_v) e^{-\kappa_v t}$.
    #[inline]
    pub fn expected_variance(&self, t: f64) -> T {
        let p = &self.params;
        if t <= 0.0 {
            p.v0
        } else {
            p.theta_v + (p.v0 - p.theta_v) * (-p.kappa_v * t).exp()
        }
    }

    /// Deterministic mean Cheyette convexity $\bar{y}_k(t) = \int_0^t e^{-2\kappa_k(t-s)}\sigma_k(s)^2\mathbb{E}[V_s]\,ds$.
    pub(crate) fn mean_cheyette_y(&self, is_nom: bool, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let p = &self.params;
        let kappa = if is_nom { p.kappa_n } else { p.kappa_r };
        let vol = if is_nom { &p.sigma_n } else { &p.sigma_r };
        let mut pts = vec![0.0];
        for &bp in &vol.step_times {
            if bp > 0.0 && bp < t {
                pts.push(bp);
            }
        }
        pts.push(t);
        let mut acc = T::zero();
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let dt = b - a;
            if dt <= 0.0 {
                continue;
            }
            let s = vol.at(0.5 * (a + b));
            let s2 = s * s;
            let k2 = kappa * 2.0;
            // Integral of e^{-2k(t-u)} * (theta_v + (v0 - theta_v) e^{-kv u}) du over [a, b].
            let i1 = (-k2 * (t - b)).exp() * decay_ratio(k2 * dt) * dt;
            let diff = k2 - p.kappa_v;
            let i2 = (-k2 * (t - b) - p.kappa_v * b).exp() * decay_ratio(diff * dt) * dt;
            acc += s2 * (p.theta_v * i1 + (p.v0 - p.theta_v) * i2);
        }
        acc
    }

    /// Instantaneous forward-CPI volatility $\sigma_F(t)$ and correlation $\rho_{FV}(t)$ for
    /// $F_I(t, T_m) = \frac{I(t)P_r(t,T_m)}{I_{\mathrm{base}}P_n(t,T_m)}$ under $\mathbb{Q}_n^{T_m}$.
    pub(crate) fn forward_cpi_diffusion(&self, t: f64, t_maturity: f64) -> (T, T, T) {
        let p = &self.params;
        let sn = p.sigma_n.at(t);
        let sr = p.sigma_r.at(t);
        let si = p.sigma_i.at(t);
        let gn = self.g_nom(t, t_maturity);
        let gr = self.g_real(t, t_maturity);
        let (an, ar) = (sn * gn, sr * gr);
        let var = an * an + ar * ar + si * si - an * ar * p.corr.rho_nr * 2.0
            + an * si * p.corr.rho_ni * 2.0
            - ar * si * p.corr.rho_ri * 2.0;
        let var_clamped = if var.val() <= 0.0 { T::zero() } else { var };
        let cov_fv = an * p.corr.rho_nv - ar * p.corr.rho_rv + si * p.corr.rho_iv;
        let kappa_v_tilde = p.kappa_v + p.corr.rho_nv * p.xi_v * an;
        (var_clamped, cov_fv, kappa_v_tilde)
    }

    #[inline]
    pub(crate) fn yf(&self, d: Date) -> f64 {
        self.params
            .clock
            .year_fraction(self.params.reference_date, d, None, None)
    }

    pub(crate) fn curve_lag_months(
        &self,
        zero_curve: &MonthlyZeroCurve<impl Real>,
    ) -> SvJyResult<i32> {
        let (b, r) = (
            zero_curve.terms().base_month,
            cpi_month_start(self.params.reference_date)?,
        );
        i32::try_from(
            (i64::from(r.year()) - i64::from(b.year())) * 12
                + (i64::from(r.month()) - i64::from(b.month())),
        )
        .map_err(|_| SvJyInflationError::InvalidDates)
    }

    pub(crate) fn month_sim_time(
        &self,
        month: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        lag_months: i32,
        payment_date: Date,
    ) -> SvJyResult<f64> {
        ensure(
            as_of == self.params.reference_date,
            SvJyInflationError::InvalidDates,
        )?;
        let m = cpi_month_start(month)?;
        if index.historical_level(m, as_of, history)?.is_some() {
            return Ok(0.0);
        }
        let sim_d = cpi_month_offset(m, lag_months)?.min(payment_date);
        let (t_pay, raw) = (self.yf(payment_date), self.yf(sim_d).max(0.0));
        ensure(
            t_pay.is_finite() && t_pay >= 0.0 && raw.is_finite(),
            SvJyInflationError::InvalidDates,
        )?;
        Ok(raw.min(t_pay))
    }

    pub(crate) fn obs_sim_time(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        lag_months: i32,
        payment_date: Date,
    ) -> SvJyResult<f64> {
        if observation_is_fixed(obs, index, as_of, history)? {
            return Ok(0.0);
        }
        let t1 = self.month_sim_time(
            obs.first_month(),
            index,
            as_of,
            history,
            lag_months,
            payment_date,
        )?;
        match obs.second_month() {
            None => Ok(t1),
            Some((m2, w)) => {
                let t2 =
                    self.month_sim_time(m2, index, as_of, history, lag_months, payment_date)?;
                Ok((1.0 - w) * t1 + w * t2)
            }
        }
    }
}

// ============================================================================
// Generic AD-Safe Complex Arithmetic & Exact CF4-AMS Scalar Riccati Solver
// ============================================================================

/// Complex scalar over any `ql_ad::Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyComplex<T: Real = f64> {
    pub re: T,
    pub im: T,
}

impl<T: Real> SvJyComplex<T> {
    #[inline]
    pub fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }
    #[inline]
    pub fn from_f64(re: f64, im: f64) -> Self {
        Self {
            re: T::from_f64(re),
            im: T::from_f64(im),
        }
    }
    #[inline]
    pub fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }
    #[inline]
    pub fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }
    #[inline]
    pub fn all_lanes_finite(self) -> bool {
        self.re.all_lanes_finite() && self.im.all_lanes_finite()
    }
    #[inline]
    pub fn abs_val(self) -> f64 {
        self.re.val().hypot(self.im.val())
    }
    #[inline]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    pub fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    pub fn scale_f64(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    pub fn exp(self) -> Self {
        let er = self.re.exp();
        Self {
            re: er * self.im.cos(),
            im: er * self.im.sin(),
        }
    }
    #[inline]
    pub fn ln(self) -> Self {
        let r = self.norm_sq().sqrt();
        Self {
            re: r.ln(),
            im: atan2_real(self.im, self.re),
        }
    }
    /// Principal right-half-plane square root with $\operatorname{Re}(\sqrt{z}) \ge 0$.
    pub fn sqrt_rhp(self) -> Self {
        let (a0, b0) = (self.re.val(), self.im.val());
        if a0 == 0.0 && b0 == 0.0 {
            return Self::zero();
        }
        let r = self.norm_sq().sqrt();
        if a0 >= 0.0 {
            let u = ((r + self.re) * 0.5).sqrt();
            let v = self.im / (u * 2.0);
            Self { re: u, im: v }
        } else {
            let mag_v = ((r - self.re) * 0.5).sqrt();
            let v = if b0 >= 0.0 { mag_v } else { -mag_v };
            let u = self.im / (v * 2.0);
            Self { re: u, im: v }
        }
    }

    /// Entire function $\phi_1(z) = (1 - e^{-z}) / z$ using Horner Maclaurin for $|z| \le 0.2$.
    pub fn phi1(self) -> Self {
        const INV_FACT: [f64; 16] = [
            1.0,
            1.0 / 2.0,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5_040.0,
            1.0 / 40_320.0,
            1.0 / 362_880.0,
            1.0 / 3_628_800.0,
            1.0 / 39_916_800.0,
            1.0 / 479_001_600.0,
            1.0 / 6_227_020_800.0,
            1.0 / 87_178_291_200.0,
            1.0 / 1_307_674_368_000.0,
            1.0 / 20_922_789_888_000.0,
        ];
        if self.abs_val() <= 0.2 {
            let nz = self.neg();
            let mut sum = Self::zero();
            for &c in INV_FACT.iter().rev() {
                sum = sum.mul(nz);
                sum.re += T::from_f64(c);
            }
            sum
        } else {
            let e = self.neg().exp();
            Self::one().sub(e).div(self)
        }
    }

    /// Analytic ratio $\ln(1 + z) / z$ using Taylor series for $|z| \le 0.15$.
    pub fn log1p_ratio(self) -> Self {
        if self.abs_val() <= 0.15 {
            let mut sum = Self::zero();
            for k in (1..=26).rev() {
                let c = if k % 2 == 1 {
                    1.0 / (k as f64)
                } else {
                    -1.0 / (k as f64)
                };
                sum = sum.mul(self);
                sum.re += T::from_f64(c);
            }
            sum
        } else {
            Self::one().add(self).ln().div(self)
        }
    }
}

impl<T: Real> Add for SvJyComplex<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<T: Real> Sub for SvJyComplex<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<T: Real> Neg for SvJyComplex<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<T: Real> Mul for SvJyComplex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<T: Real> Div for SvJyComplex<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Smith-style scaling using primal f64 magnitude for overflow safety.
        let (cr, ci) = (rhs.re.val().abs(), rhs.im.val().abs());
        if cr >= ci {
            let ratio = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * ratio;
            Self {
                re: (self.re + self.im * ratio) / den,
                im: (self.im - self.re * ratio) / den,
            }
        } else {
            let ratio = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * ratio;
            Self {
                re: (self.re * ratio + self.im) / den,
                im: (self.im * ratio - self.re) / den,
            }
        }
    }
}

/// Configuration for the CF4-AMS Riccati ODE integrator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyRiccatiConfig {
    /// Target sub-steps per year when $\sigma_n > 0$ or $\sigma_r > 0$ (default `12`).
    pub steps_per_year: usize,
    /// Minimum steps per smooth segment (default `2` when rate vol > 0, `1` when pure SV-CPI).
    pub min_steps_per_segment: usize,
}

impl Default for SvJyRiccatiConfig {
    fn default() -> Self {
        Self {
            steps_per_year: 4,
            min_steps_per_segment: 2,
        }
    }
}

/// Output of the affine SV-JY Riccati transform:
/// $\mathbb{E}_0^{\mathbb{Q}_n^{T_{\mathrm{pay}}}}[\exp(w X)] = \exp(\psi_0 + \psi_V v_0)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyRiccatiResult<T: Real = f64> {
    pub psi_0: SvJyComplex<T>,
    pub psi_v: SvJyComplex<T>,
    pub log_transform: SvJyComplex<T>,
    pub transform: SvJyComplex<T>,
}

/// Evaluate instantaneous Riccati coefficients $(A(t; w), B(t; w))$ at time $t \in [0, t_{\mathrm{end}}]$.
///
/// Covers:
/// - ZC CPI ($t_1 = 0, t_2 = T, t_{\mathrm{pay}} \ge T, t_{\mathrm{end}} = T$),
/// - YoY forward ratio ($0 < t_1 < t_2 \le t_{\mathrm{pay}}, t_{\mathrm{end}} = t_2$),
/// - European ZCIIS swaption ($t_1 = 0, t_2 = T_m, t_{\mathrm{pay}} = T_m, t_{\mathrm{end}} = T_e \le T_m$),
/// - Real bond forward expectation for YYIIS ($w = 1, t_1 = T_j, t_2 = T_{j+1}, t_{\mathrm{pay}} = T_{j+1}, t_{\mathrm{end}} = T_j$).
#[allow(clippy::too_many_arguments)]
fn riccati_coeffs_at<T: Real>(
    model: &SvJyModel<T>,
    t: f64,
    t1: f64,
    t2: f64,
    t_pay: f64,
    in_second_interval: bool,
    w: SvJyComplex<T>,
) -> (SvJyComplex<T>, SvJyComplex<T>) {
    let p = model.params();
    let sn = p.sigma_n.at(t);
    let sr = p.sigma_r.at(t);
    let si = p.sigma_i.at(t);

    let gn_2 = model.g_nom(t, t2);
    let gn_1 = if in_second_interval {
        T::zero()
    } else {
        model.g_nom(t, t1)
    };
    let gr_2 = model.g_real(t, t2);
    let gr_1 = if in_second_interval {
        T::zero()
    } else {
        model.g_real(t, t1)
    };
    let gp = model.g_nom(t, t_pay);

    let dgn = gn_2 - gn_1;
    let dgr = gr_2 - gr_1;
    let psi_i = if in_second_interval {
        w
    } else {
        SvJyComplex::zero()
    };
    let psi_xn = w.scale(dgn);
    let psi_yn = w.scale((gn_2 * gn_2 - gn_1 * gn_1) * 0.5);
    let psi_xr = w.scale(-dgr);
    let psi_yr = w.scale(-(gr_2 * gr_2 - gr_1 * gr_1) * 0.5);

    let half_xn2 = psi_xn.mul(psi_xn).scale_f64(0.5);
    let half_xr2 = psi_xr.mul(psi_xr).scale_f64(0.5);
    let half_i2 = psi_i.mul(psi_i).scale_f64(0.5);

    let term_n = psi_yn.sub(psi_xn.scale(gp)).add(half_xn2).scale(sn * sn);
    let term_r = psi_yr.add(half_xr2).scale(sr * sr);
    let term_i = half_i2.sub(psi_i.scale_f64(0.5)).scale(si * si);
    let term_nr = psi_xn
        .mul(psi_xr)
        .sub(psi_xr.scale(gp))
        .scale(p.corr.rho_nr * sn * sr);
    let term_ni = psi_xn
        .mul(psi_i)
        .sub(psi_i.scale(gp))
        .scale(p.corr.rho_ni * sn * si);
    let term_ri = psi_xr.mul(psi_i).sub(psi_xr).scale(p.corr.rho_ri * sr * si);

    let a_coeff = term_n
        .add(term_r)
        .add(term_i)
        .add(term_nr)
        .add(term_ni)
        .add(term_ri);

    let xn_minus_gp = SvJyComplex::new(psi_xn.re - gp, psi_xn.im);
    let b_shift = xn_minus_gp
        .scale(p.corr.rho_nv * sn)
        .add(psi_xr.scale(p.corr.rho_rv * sr))
        .add(psi_i.scale(p.corr.rho_iv * si))
        .scale(p.xi_v);
    let b_coeff = SvJyComplex::new(b_shift.re - p.kappa_v, b_shift.im);
    (a_coeff, b_coeff)
}

/// Exact Albrecher–Mayer–Schoutens (AMS) Riccati semigroup step over length `h`
/// for $\psi'(\tau) = A + B\psi + C\psi^2$ ($C = \frac{1}{2}\xi_v^2 \ge 0$), returning
/// $(\psi(h), \int_0^h \psi(\tau)\,d\tau)$ without branch cuts and smooth as $C \to 0^+$ and $D \to 0$.
fn riccati_const_step<T: Real>(
    psi0: SvJyComplex<T>,
    a: SvJyComplex<T>,
    b: SvJyComplex<T>,
    c_real: T,
    h: f64,
) -> SvJyResult<(SvJyComplex<T>, SvJyComplex<T>)> {
    if h <= 0.0 {
        return Ok((psi0, SvJyComplex::zero()));
    }
    let c_val = c_real.val();
    let d_sq = b.mul(b).sub(a.scale(c_real * 4.0));
    let d_norm = d_sq.abs_val().sqrt();
    let b_norm = b.abs_val();
    let c_psi_norm = c_val * psi0.abs_val();
    let rate = d_norm.max(b_norm).max(c_psi_norm);

    // Analytic Taylor series near D = 0, B = 0, or tiny step (avoids conical sqrt singularity in Dual2).
    if rate * h <= 0.16 {
        let mut coeffs = [SvJyComplex::zero(); 18];
        coeffs[0] = psi0;
        let mut sum_psi = psi0;
        let mut sum_int = psi0.scale_f64(h);
        let mut h_pow = h;
        for n in 0..17 {
            let mut sq = SvJyComplex::zero();
            for j in 0..=n {
                sq = sq.add(coeffs[j].mul(coeffs[n - j]));
            }
            let rhs = if n == 0 {
                a.add(b.mul(coeffs[0])).add(sq.scale(c_real))
            } else {
                b.mul(coeffs[n]).add(sq.scale(c_real))
            };
            let cn1 = rhs.scale_f64(1.0 / ((n + 1) as f64));
            coeffs[n + 1] = cn1;
            sum_psi = sum_psi.add(cn1.scale_f64(h_pow));
            h_pow *= h;
            sum_int = sum_int.add(cn1.scale_f64(h_pow / ((n + 2) as f64)));
        }
        return Ok((sum_psi, sum_int));
    }

    // Even power series in z = (D*h/2)^2 avoids the conical sqrt_rhp(0) singularity when
    // D -> 0 while |B|*h > 0.16 (e.g. w = 1 with B^2 = 4 A C), preserving smooth Dual/Dual2 AD.
    if d_norm * h <= 0.08 {
        const COSH_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 2.0,
            1.0 / 24.0,
            1.0 / 720.0,
            1.0 / 40_320.0,
            1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
            1.0 / 87_178_291_200.0,
        ];
        const SINHC_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 6.0,
            1.0 / 120.0,
            1.0 / 5_040.0,
            1.0 / 362_880.0,
            1.0 / 39_916_800.0,
            1.0 / 6_227_020_800.0,
            1.0 / 1_307_674_368_000.0,
        ];
        ensure(
            c_val > 1e-24,
            SvJyInflationError::NumericalFailure("degenerate Riccati step with vanishing xi_v"),
        )?;
        let z = d_sq.scale_f64(0.25 * h * h);
        let mut c0 = SvJyComplex::zero();
        for &ck in COSH_COEFFS.iter().rev() {
            c0 = c0.mul(z);
            c0.re += T::from_f64(ck);
        }
        let mut sh0 = SvJyComplex::zero();
        for &sk in SINHC_COEFFS.iter().rev() {
            sh0 = sh0.mul(z);
            sh0.re += T::from_f64(sk);
        }
        let s = sh0.scale_f64(h);
        let half_b_s = b.scale_f64(0.5).mul(s);
        let p_even = c0.add(half_b_s).mul(psi0).add(a.mul(s));
        let q_even = c0.sub(half_b_s).sub(s.mul(psi0).scale(c_real));
        ensure(
            q_even.abs_val() > 1e-30 && p_even.all_lanes_finite() && q_even.all_lanes_finite(),
            SvJyInflationError::NumericalFailure("Riccati denominator underflow/pole"),
        )?;
        let psi_next = p_even.div(q_even);
        let integral = b
            .scale_f64(-0.5 * h)
            .sub(q_even.ln())
            .scale(T::one() / c_real);
        ensure(
            psi_next.all_lanes_finite() && integral.all_lanes_finite(),
            SvJyInflationError::NumericalFailure("non-finite Riccati step"),
        )?;
        return Ok((psi_next, integral));
    }

    let d = d_sq.sqrt_rhp();
    let dh = d.scale_f64(h);
    let e = dh.neg().exp();
    let c_plus = SvJyComplex::one().add(e).scale_f64(0.5);
    let s = dh.phi1().scale_f64(h);
    let half_b_s = b.scale_f64(0.5).mul(s);
    let p_tilde = c_plus.add(half_b_s).mul(psi0).add(a.mul(s));

    let d_minus_b = d.sub(b);
    let no_cancel = d_minus_b.abs_val() >= 0.4 * (d.abs_val() + b_norm);
    let (q_tilde, integral) = if no_cancel {
        // Singularity-free AMS form: factors C = xi_v^2/2 out identically (exact at xi_v = 0!).
        let r1 = a.scale_f64(-2.0).div(d_minus_b);
        let eta = r1.add(psi0).mul(s).neg();
        let c_eta = eta.scale(c_real);
        let qt = SvJyComplex::one().add(c_eta);
        let integ = r1.scale_f64(-h).sub(eta.mul(c_eta.log1p_ratio()));
        (qt, integ)
    } else {
        // Re(B) > 0 with D ~ B => xi_v > 0 strictly; use direct overflow-free AMS form.
        ensure(
            c_val > 1e-24,
            SvJyInflationError::NumericalFailure("degenerate Riccati step with vanishing xi_v"),
        )?;
        let qt = c_plus.sub(half_b_s).sub(s.mul(psi0).scale(c_real));
        let integ = b
            .add(d)
            .scale_f64(-0.5 * h)
            .sub(qt.ln())
            .scale(T::one() / c_real);
        (qt, integ)
    };

    ensure(
        q_tilde.abs_val() > 1e-30 && p_tilde.all_lanes_finite() && q_tilde.all_lanes_finite(),
        SvJyInflationError::NumericalFailure("Riccati denominator underflow/pole"),
    )?;
    let psi_next = p_tilde.div(q_tilde);
    ensure(
        psi_next.all_lanes_finite() && integral.all_lanes_finite(),
        SvJyInflationError::NumericalFailure("non-finite Riccati step"),
    )?;
    Ok((psi_next, integral))
}

/// Integrate the SV-JY Riccati ODE backward from `t_end` down to `t_start` using the
/// 4th-order Commutator-Free Magnus AMS propagator (CF4-AMS).
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_sv_jy_riccati_window<T: Real>(
    model: &SvJyModel<T>,
    t_start: f64,
    t_end: f64,
    t1: f64,
    t2: f64,
    t_pay: f64,
    w: SvJyComplex<T>,
    cfg: SvJyRiccatiConfig,
) -> SvJyResult<SvJyRiccatiResult<T>> {
    ensure(
        t_start.is_finite()
            && t_end.is_finite()
            && t1.is_finite()
            && t2.is_finite()
            && t_pay.is_finite()
            && t_start >= 0.0
            && t_end >= t_start
            && t1 >= 0.0
            && t2 >= t1
            && t2 + 1e-12 >= t_end
            && t_pay + 1e-12 >= t2
            && w.all_lanes_finite(),
        SvJyInflationError::InvalidDates,
    )?;
    if t_end <= t_start {
        return Ok(SvJyRiccatiResult {
            psi_0: SvJyComplex::zero(),
            psi_v: SvJyComplex::zero(),
            log_transform: SvJyComplex::zero(),
            transform: SvJyComplex::one(),
        });
    }
    let p = model.params();
    let c_real = p.xi_v * p.xi_v * 0.5;
    let t_pay_eff = t_pay.max(t2);

    let pure_cpi_vol = p
        .sigma_n
        .sigmas
        .iter()
        .all(|s| s.val() == 0.0 && !s.has_nonzero_derivative_lanes())
        && p.sigma_r
            .sigmas
            .iter()
            .all(|s| s.val() == 0.0 && !s.has_nonzero_derivative_lanes());

    // Split exactly at t1 and all volatility breakpoints inside (t_start, t_end).
    let mut knots = vec![t_start, t_end];
    if t1 > t_start + 1e-14 && t1 < t_end - 1e-14 {
        knots.push(t1);
    }
    for &bp in model.merged_breakpoints() {
        if bp > t_start + 1e-14 && bp < t_end - 1e-14 {
            knots.push(bp);
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-14);

    // CF4 Gauss-Legendre-2 constants:
    // c1 = 1/2 - sqrt(3)/6, c2 = 1/2 + sqrt(3)/6
    // alpha1 = 1/2 + sqrt(3)/3, alpha2 = 1/2 - sqrt(3)/3
    const SQRT3_OVER_6: f64 = 0.288_675_134_594_812_87;
    const SQRT3_OVER_3: f64 = 0.577_350_269_189_625_7;
    const ALPHA1: f64 = 0.5 + SQRT3_OVER_3;
    const ALPHA2: f64 = 0.5 - SQRT3_OVER_3;

    let mut psi_v = SvJyComplex::zero();
    let mut int_psi_v = SvJyComplex::zero();

    // Backward march from t_end to t_start (tau = t_end - t increases).
    for seg in knots.windows(2).rev() {
        let (ta, tb) = (seg[0], seg[1]);
        let seg_len = tb - ta;
        if seg_len <= 1e-15 {
            continue;
        }
        let in_second = 0.5 * (ta + tb) >= t1;
        let n_sub = if pure_cpi_vol {
            1usize
        } else {
            ((seg_len * cfg.steps_per_year.max(1) as f64).ceil() as usize)
                .max(cfg.min_steps_per_segment.max(1))
        };
        let h = seg_len / (n_sub as f64);

        for k in 0..n_sub {
            // Backward sub-interval [t_right - h, t_right], tau in [0, h] goes from t_right -> t_left.
            let t_right = tb - (k as f64) * h;
            if pure_cpi_vol {
                let (a_c, b_c) =
                    riccati_coeffs_at(model, t_right - 0.5 * h, t1, t2, t_pay_eff, in_second, w);
                let (next_psi, step_int) = riccati_const_step(psi_v, a_c, b_c, c_real, h)?;
                psi_v = next_psi;
                int_psi_v = int_psi_v.add(step_int);
            } else {
                // tau_1 = (0.5 - sqrt(3)/6) h => t_1 = t_right - tau_1
                // tau_2 = (0.5 + sqrt(3)/6) h => t_2 = t_right - tau_2
                let t_gl1 = t_right - (0.5 - SQRT3_OVER_6) * h;
                let t_gl2 = t_right - (0.5 + SQRT3_OVER_6) * h;
                let (a1, b1) = riccati_coeffs_at(model, t_gl1, t1, t2, t_pay_eff, in_second, w);
                let (a2, b2) = riccati_coeffs_at(model, t_gl2, t1, t2, t_pay_eff, in_second, w);
                let a_eff1 = a1.scale_f64(ALPHA1).add(a2.scale_f64(ALPHA2));
                let b_eff1 = b1.scale_f64(ALPHA1).add(b2.scale_f64(ALPHA2));
                let a_eff2 = a1.scale_f64(ALPHA2).add(a2.scale_f64(ALPHA1));
                let b_eff2 = b1.scale_f64(ALPHA2).add(b2.scale_f64(ALPHA1));

                let (psi_mid, int1) = riccati_const_step(psi_v, a_eff1, b_eff1, c_real, 0.5 * h)?;
                let (psi_end, int2) = riccati_const_step(psi_mid, a_eff2, b_eff2, c_real, 0.5 * h)?;
                psi_v = psi_end;
                int_psi_v = int_psi_v.add(int1).add(int2);
            }
        }
    }

    let psi_0 = int_psi_v.scale(p.kappa_v * p.theta_v);
    let log_transform = psi_0.add(psi_v.scale(p.v0));
    let transform = log_transform.exp();
    ensure(
        log_transform.all_lanes_finite() && transform.all_lanes_finite(),
        SvJyInflationError::NumericalFailure("non-finite SV-JY characteristic function"),
    )?;
    Ok(SvJyRiccatiResult {
        psi_0,
        psi_v,
        log_transform,
        transform,
    })
}

impl<T: Real> SvJyModel<T> {
    /// Dimensionless normalized characteristic function
    /// $\widetilde{\phi}_{T_1, T_2}^{T_{\mathrm{pay}}}(u) = \mathbb{E}_0^{\mathbb{Q}_n^{T_{\mathrm{pay}}}}[\exp(i u (y_I(T_2) - y_I(T_1)))]$.
    ///
    /// - For ZC CPI: set `t1 = 0.0`, `t2 = T`, `t_pay >= T`.
    /// - For forward-starting YoY: set `0.0 < t1 < t2 <= t_pay`.
    pub fn normalized_characteristic_function(
        &self,
        t1: f64,
        t2: f64,
        t_pay: f64,
        u: SvJyComplex<T>,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<SvJyRiccatiResult<T>> {
        TapeScope::rollback_on_err(|| {
            // w = i * u = (-u.im, u.re)
            let w = SvJyComplex::new(-u.im, u.re);
            integrate_sv_jy_riccati_window(self, 0.0, t2, t1, t2, t_pay, w, cfg)
        })
    }

    /// Full characteristic function
    /// $\phi_{T_1, T_2}^{T_{\mathrm{pay}}}(u) = \mathbb{E}_0^{\mathbb{Q}_n^{T_{\mathrm{pay}}}}[\exp(i u \ln(I(T_2)/I(T_1)))]$
    /// given deterministic forward ratio $R_0 = I_{\mathrm{fwd}}(0, T_2) / I_{\mathrm{fwd}}(0, T_1)$.
    ///
    /// At $T_1 = 0, T_2 = T_{\mathrm{pay}} = T$ and $u = -i$, satisfies the exact martingale identity
    /// $\phi_{0,T}^T(-i) = I_{\mathrm{fwd}}(0, T) / I_0$.
    pub fn characteristic_function(
        &self,
        t1: f64,
        t2: f64,
        t_pay: f64,
        forward_ratio: T,
        u: SvJyComplex<T>,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<SvJyComplex<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                pos_finite(forward_ratio),
                SvJyInflationError::InvalidParameters("forward_ratio must be positive and finite"),
            )?;
            let norm = self.normalized_characteristic_function(t1, t2, t_pay, u, cfg)?;
            let w = SvJyComplex::new(-u.im, u.re);
            let shift = w.scale(forward_ratio.ln());
            let total = norm.log_transform.add(shift).exp();
            ensure(
                total.all_lanes_finite(),
                SvJyInflationError::NumericalFailure("non-finite shifted characteristic function"),
            )?;
            Ok(total)
        })
    }

    /// Exact normalized characteristic function of the forward CPI ratio $F_I(T_e, T_m)$ at
    /// option expiry $T_e \le T_m$ under the $T_m$-forward measure $\mathbb{Q}_n^{T_m}$:
    /// $\widetilde{\phi}_{\mathrm{swpt}}(u) = \mathbb{E}_0^{\mathbb{Q}_n^{T_m}}[\exp(i u \ln(F_I(T_e, T_m)/F_I(0, T_m)))]$.
    pub fn zciis_swaption_characteristic_function(
        &self,
        t_expiry: f64,
        t_maturity: f64,
        u: SvJyComplex<T>,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<SvJyRiccatiResult<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t_expiry.is_finite()
                    && t_maturity.is_finite()
                    && t_expiry >= 0.0
                    && t_maturity >= t_expiry,
                SvJyInflationError::InvalidDates,
            )?;
            let w = SvJyComplex::new(-u.im, u.re);
            integrate_sv_jy_riccati_window(self, 0.0, t_expiry, 0.0, t_maturity, t_maturity, w, cfg)
        })
    }

    /// Exact SV-JY convexity + payment-lag adjusted forward ratio
    /// $\mathbb{E}_0^{\mathbb{Q}_n^{T_{\mathrm{pay}}}}[I(T_2)/I(T_1)] = R_0 \widetilde{\phi}_{T_1,T_2}^{T_{\mathrm{pay}}}(-i)$.
    pub fn adjusted_forward_ratio(
        &self,
        t1: f64,
        t2: f64,
        t_pay: f64,
        raw_forward_ratio: T,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<T> {
        TapeScope::rollback_on_err(|| {
            ensure(
                pos_finite(raw_forward_ratio),
                SvJyInflationError::InvalidParameters("raw_forward_ratio must be > 0"),
            )?;
            if t2 <= t1 {
                return Ok(raw_forward_ratio);
            }
            let res = integrate_sv_jy_riccati_window(
                self,
                0.0,
                t2,
                t1,
                t2,
                t_pay,
                SvJyComplex::one(),
                cfg,
            )?;
            let adj = raw_forward_ratio * res.log_transform.re.exp();
            ensure(
                pos_finite(adj),
                SvJyInflationError::NumericalFailure("non-positive adjusted forward ratio"),
            )?;
            Ok(adj)
        })
    }

    /// Exact first two cumulants $(\mathbb{E}[X], \mathrm{Var}(X))$ of the normalized log-return
    /// via a single primal `Dual2<1>` Riccati evaluation at $w = 0$.
    pub(crate) fn primal_cumulants(
        &self,
        t_end: f64,
        t1: f64,
        t2: f64,
        t_pay: f64,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<(f64, f64)> {
        let m_d2 = self.map_scalars(|x| Dual2::<1>::from_value(x.val()));
        let w = SvJyComplex::new(Dual2::<1>::variable(0.0, 0), Dual2::from_value(0.0));
        let res = integrate_sv_jy_riccati_window(&m_d2, 0.0, t_end, t1, t2, t_pay, w, cfg)?;
        let c1 = res.log_transform.re.d1[0];
        let c2 = res.log_transform.re.d2[0][0].max(0.0);
        ensure(
            c1.is_finite() && c2.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite cumulants"),
        )?;
        Ok((c1, c2))
    }
}

// ============================================================================
// Dual-Method Fourier Option Pricers: Fang–Oosterlee COS & Lewis (2001)
// ============================================================================

/// Fourier inversion method for closed-form affine SV-JY option pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvJyFourierMethod {
    Cos,
    Lewis,
}

/// Configuration for the Fang–Oosterlee COS and Lewis (2001) Fourier pricers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyFourierConfig {
    pub method: SvJyFourierMethod,
    pub cos_terms: usize,
    pub cos_truncation_l: f64,
    pub lewis_gl_order: usize,
    pub riccati: SvJyRiccatiConfig,
}

impl Default for SvJyFourierConfig {
    fn default() -> Self {
        Self {
            method: SvJyFourierMethod::Cos,
            cos_terms: 256,
            cos_truncation_l: 12.0,
            lewis_gl_order: 32,
            riccati: SvJyRiccatiConfig::default(),
        }
    }
}

impl SvJyFourierConfig {
    pub fn cos(terms: usize, truncation_l: f64) -> Self {
        Self {
            method: SvJyFourierMethod::Cos,
            cos_terms: terms,
            cos_truncation_l: truncation_l,
            ..Self::default()
        }
    }

    pub fn lewis(gl_order: usize) -> Self {
        Self {
            method: SvJyFourierMethod::Lewis,
            lewis_gl_order: gl_order,
            ..Self::default()
        }
    }

    fn validate(&self) -> SvJyResult<()> {
        ensure(
            self.cos_terms >= 16
                && self.cos_terms <= 8_192
                && self.cos_truncation_l.is_finite()
                && self.cos_truncation_l >= 4.0
                && self.cos_truncation_l <= 40.0
                && self.lewis_gl_order >= 8
                && self.lewis_gl_order <= 256,
            SvJyInflationError::InvalidParameters("invalid Fourier quadrature configuration"),
        )
    }
}

/// Undiscounted ratio option pricing $\mathbb{E}^{\mathbb{Q}_n^{T_{\mathrm{pay}}}}[\max(\pm(R - K_R), 0)]$
/// for any affine window $(t_{\mathrm{end}}, t_1, t_2, t_{\mathrm{pay}})$ using COS or Lewis.
#[allow(clippy::too_many_arguments)]
pub(crate) fn price_ratio_option_fourier_inner<T: Real>(
    model: &SvJyModel<T>,
    t_end: f64,
    t1: f64,
    t2: f64,
    t_pay: f64,
    ref_ratio: T,
    strike_ratio: T,
    is_call: bool,
    cfg: SvJyFourierConfig,
) -> SvJyResult<(T, T)> {
    cfg.validate()?;
    ensure(
        pos_finite(ref_ratio) && strike_ratio.all_lanes_finite(),
        SvJyInflationError::InvalidParameters("invalid ratio or strike"),
    )?;
    let f_adj = if t_end <= 0.0 {
        ref_ratio
    } else {
        let r1 = integrate_sv_jy_riccati_window(
            model,
            0.0,
            t_end,
            t1,
            t2,
            t_pay,
            SvJyComplex::one(),
            cfg.riccati,
        )?;
        ref_ratio * r1.log_transform.re.exp()
    };
    if strike_ratio.val() <= 0.0 {
        let val = if is_call {
            f_adj - strike_ratio
        } else {
            T::zero()
        };
        return Ok((f_adj, val));
    }
    if t_end <= 0.0 {
        let diff = if is_call {
            f_adj - strike_ratio
        } else {
            strike_ratio - f_adj
        };
        return Ok((f_adj, diff.max_val(T::zero())));
    }

    let (c1, c2) = model.primal_cumulants(t_end, t1, t2, t_pay, cfg.riccati)?;
    if c2 <= 1e-20 {
        let diff = if is_call {
            f_adj - strike_ratio
        } else {
            strike_ratio - f_adj
        };
        return Ok((f_adj, diff.max_val(T::zero())));
    }
    let sigma_eff = c2.sqrt();
    let x0 = (ref_ratio / strike_ratio).ln();
    let x0_v = x0.val();

    let undisc = match cfg.method {
        SvJyFourierMethod::Cos => {
            let p = model.params();
            let vov_inflate = 1.0 + p.xi_v.val() / (2.0 * p.kappa_v.val().max(0.25)).sqrt();
            let half_w = cfg.cos_truncation_l * vov_inflate.min(4.0) * sigma_eff;
            let mu_y = x0_v + c1;
            let a = (mu_y - half_w).min(-0.5 * half_w);
            let b = (mu_y + half_w).max(0.5 * half_w);
            let width = b - a;
            let extra_scale = (width / (2.0 * half_w)).round().clamp(1.0, 4.0) as usize;
            let n_terms = (cfg.cos_terms * extra_scale).min(2048);

            let mut put_sum = T::zero();
            let inv_w = 1.0 / width;
            let ea = a.exp();
            for k in 0..n_terms {
                let omega = (k as f64) * std::f64::consts::PI * inv_w;
                let uk_put = if k == 0 {
                    2.0 * inv_w * (-a - (1.0 - ea))
                } else {
                    let arg0 = -omega * a; // omega * (0 - a)
                    let (s0, c0) = arg0.sin_cos();
                    let psi_k = s0 / omega;
                    let chi_k = (c0 - ea + omega * s0) / (1.0 + omega * omega);
                    2.0 * inv_w * (psi_k - chi_k)
                };
                let cf = if k == 0 {
                    SvJyComplex::one()
                } else {
                    integrate_sv_jy_riccati_window(
                        model,
                        0.0,
                        t_end,
                        t1,
                        t2,
                        t_pay,
                        SvJyComplex::from_f64(0.0, omega),
                        cfg.riccati,
                    )?
                    .transform
                };
                let phase = (x0 - a) * omega;
                let re_term = cf.re * phase.cos() - cf.im * phase.sin();
                let weight = if k == 0 { 0.5 * uk_put } else { uk_put };
                put_sum += re_term * weight;
            }
            let put_px = (strike_ratio * put_sum).max_val(T::zero());
            if is_call {
                (put_px + (f_adj - strike_ratio)).max_val(T::zero())
            } else {
                put_px
            }
        }
        SvJyFourierMethod::Lewis => {
            let rule = gauss_legendre(cfg.lewis_gl_order);
            let (gl_x, gl_w) = (rule.nodes(), rule.weights());
            let u_scale = (1.0 / sigma_eff).clamp(1.0, 2_000.0);
            let mut cuts = vec![
                0.0,
                0.25 * u_scale,
                1.0 * u_scale,
                3.0 * u_scale,
                8.0 * u_scale,
                20.0 * u_scale,
            ];
            if u_scale > 8.0 {
                cuts.push(0.5);
                cuts.push(2.0);
                cuts.sort_by(f64::total_cmp);
                cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            }
            let mut integral = T::zero();
            for panel in cuts.windows(2) {
                let (ua, ub) = (panel[0], panel[1]);
                let half = 0.5 * (ub - ua);
                let mid = 0.5 * (ua + ub);
                let mut panel_max = 0.0_f64;
                for (&gx, &gw) in gl_x.iter().zip(gl_w.iter()) {
                    let u = mid + half * gx;
                    // Evaluate tilde_phi(u - i/2) => w = i*(u - i/2) = 0.5 + i*u.
                    let w_arg = SvJyComplex::from_f64(0.5, u);
                    let cf = integrate_sv_jy_riccati_window(
                        model,
                        0.0,
                        t_end,
                        t1,
                        t2,
                        t_pay,
                        w_arg,
                        cfg.riccati,
                    )?
                    .transform;
                    let phase = x0 * u;
                    let re_term = cf.re * phase.cos() - cf.im * phase.sin();
                    let denom = u * u + 0.25;
                    let contrib = re_term * (half * gw / denom);
                    panel_max = panel_max.max(cf.abs_val() / denom);
                    integral += contrib;
                }
                if ub >= 3.0 * u_scale && panel_max < 1e-16 {
                    break;
                }
            }
            let covered =
                (ref_ratio * strike_ratio).sqrt() * integral * std::f64::consts::FRAC_1_PI;
            let raw = if is_call {
                f_adj - covered
            } else {
                strike_ratio - covered
            };
            raw.max_val(T::zero())
        }
    };

    ensure(
        all_finite(&[f_adj, undisc]),
        SvJyInflationError::NumericalFailure("non-finite Fourier option price"),
    )?;
    Ok((f_adj, undisc))
}

/// Valuation report for a single Fourier-priced ZC CPI, YoY, or European ZCIIS option.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyOptionValuation<T: Real = f64> {
    pub npv: T,
    pub undiscounted_option: T,
    pub adjusted_forward_ratio: T,
    pub strike_ratio: T,
}

impl<T: Real> SvJyModel<T> {
    /// Price a ZC CPI cap (`is_call = true`) or floor (`is_call = false`), including
    /// TIPS/OATi 0% deflation floors (`strike_ratio = 1.0, is_call = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_zc_cpi_option(
        &self,
        notional: T,
        discount_factor: T,
        t_obs: f64,
        t_pay: f64,
        forward_cpi_ratio: T,
        strike_ratio: T,
        is_call: bool,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<SvJyOptionValuation<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                pos_finite(notional) && pos_finite(discount_factor),
                SvJyInflationError::InvalidParameters("notional and discount_factor must be > 0"),
            )?;
            let (adj_fwd, undisc) = price_ratio_option_fourier_inner(
                self,
                t_obs,
                0.0,
                t_obs,
                t_pay,
                forward_cpi_ratio,
                strike_ratio,
                is_call,
                cfg,
            )?;
            Ok(SvJyOptionValuation {
                npv: notional * discount_factor * undisc,
                undiscounted_option: undisc,
                adjusted_forward_ratio: adj_fwd,
                strike_ratio,
            })
        })
    }

    /// Price a TIPS / OATi 0% deflation floor $N P_n(0, T_{\mathrm{pay}})\mathbb{E}[(K_{\mathrm{floor}} - I(T)/I_{\mathrm{base}})^+]$.
    #[allow(clippy::too_many_arguments)]
    pub fn price_deflation_floor(
        &self,
        notional: T,
        discount_factor: T,
        t_obs: f64,
        t_pay: f64,
        forward_cpi_ratio: T,
        floor_ratio: T,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<SvJyOptionValuation<T>> {
        self.price_zc_cpi_option(
            notional,
            discount_factor,
            t_obs,
            t_pay,
            forward_cpi_ratio,
            floor_ratio,
            false,
            cfg,
        )
    }

    /// Price a forward-starting Year-on-Year caplet (`is_cap = true`) or floorlet (`is_cap = false`)
    /// paying $N \tau \max(\pm(I(T_2)/I(T_1) - 1 - k), 0)$ at $T_{\mathrm{pay}} \ge T_2$.
    #[allow(clippy::too_many_arguments)]
    pub fn price_yoy_optionlet(
        &self,
        notional: T,
        accrual_fraction: f64,
        discount_factor: T,
        t1: f64,
        t2: f64,
        t_pay: f64,
        raw_forward_ratio: T,
        strike_rate: T,
        is_cap: bool,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<SvJyOptionValuation<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                pos_finite(notional)
                    && pos_finite(discount_factor)
                    && accrual_fraction.is_finite()
                    && accrual_fraction > 0.0
                    && strike_rate.all_lanes_finite(),
                SvJyInflationError::InvalidParameters("invalid YoY optionlet inputs"),
            )?;
            let strike_ratio = T::one() + strike_rate;
            let (adj_fwd, undisc) = price_ratio_option_fourier_inner(
                self,
                t2,
                t1,
                t2,
                t_pay,
                raw_forward_ratio,
                strike_ratio,
                is_cap,
                cfg,
            )?;
            Ok(SvJyOptionValuation {
                npv: notional * discount_factor * (undisc * accrual_fraction),
                undiscounted_option: undisc,
                adjusted_forward_ratio: adj_fwd,
                strike_ratio,
            })
        })
    }

    /// Price a European ZCIIS swaption expiring at $T_e \le T_m$ on a spot-base ZCIIS maturing
    /// at $T_m$ with fixed growth factor $K_R = (1 + k)^{T_m}$ (`is_payer = true` receives inflation).
    #[allow(clippy::too_many_arguments)]
    pub fn price_european_zciis_swaption(
        &self,
        notional: T,
        discount_factor_tm: T,
        t_expiry: f64,
        t_maturity: f64,
        forward_cpi_ratio_tm: T,
        strike_ratio: T,
        is_payer: bool,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<SvJyOptionValuation<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                pos_finite(notional)
                    && pos_finite(discount_factor_tm)
                    && t_expiry.is_finite()
                    && t_maturity.is_finite()
                    && t_expiry >= 0.0
                    && t_maturity >= t_expiry,
                SvJyInflationError::InvalidParameters("invalid European ZCIIS swaption inputs"),
            )?;
            let (adj_fwd, undisc) = price_ratio_option_fourier_inner(
                self,
                t_expiry,
                0.0,
                t_maturity,
                t_maturity,
                forward_cpi_ratio_tm,
                strike_ratio,
                is_payer,
                cfg,
            )?;
            Ok(SvJyOptionValuation {
                npv: notional * discount_factor_tm * undisc,
                undiscounted_option: undisc,
                adjusted_forward_ratio: adj_fwd,
                strike_ratio,
            })
        })
    }
}

fn atan2_real<T: Real>(y: T, x: T) -> T {
    let (xv, yv) = (x.val(), y.val());
    if xv == 0.0 && yv == 0.0 {
        return T::zero();
    }
    if xv.abs() >= yv.abs() {
        let base = (y / x).atan();
        if xv > 0.0 {
            base
        } else if yv >= 0.0 {
            base + std::f64::consts::PI
        } else {
            base - std::f64::consts::PI
        }
    } else if yv > 0.0 {
        T::from_f64(std::f64::consts::FRAC_PI_2) - (x / y).atan()
    } else {
        T::from_f64(-std::f64::consts::FRAC_PI_2) - (x / y).atan()
    }
}
