//! Dated 3-Factor Jarrow-Yildirim (2001) Inflation Engine (`n_t`, `r_t`, `ln I_t`),
//! exact piecewise-constant Gaussian moments and step transitions, dated inflation pricers,
//! [`CpiCouponPricer`], floored-inflation bonds (TIPS/OATi), dated LPI swaps (analytical
//! collared-ratio and exact 3F Gaussian transition MC), and sequential `\sigma_{I,k}` CPI
//! option calibration with multivariate IFT sensitivity lifting.

use crate::cpi_vol_surface::{CpiVolSurfaceError, project_cpi_month_with_seasonality};
use crate::{
    CappedFlooredYoyCoupon, CappedFlooredYoyCouponValue, CpiCouponBase, CpiCouponPricer,
    CpiForwardBase, CpiInterpolation, CpiLegRedemption, CpiObservation, CpiOptionProjection,
    CpiRatioStrike, DatedCappedFlooredYoyLeg, DatedCappedFlooredYoyLegValue, DatedCpiCouponError,
    DatedCpiError, DatedCpiLeg, DatedCpiLegTerms, DatedCpiLegValue, DatedCpiOption,
    DatedCpiOptionError, DatedCpiOptionValue, DatedForwardCpiCapFloor,
    DatedForwardCpiCapFloorValue, DatedMultiplicativeSeasonality, DatedSeasonalityError,
    DatedYoyCapFloor, DatedYoyCapFloorError, DatedYoyCapFloorValue, DatedYoyError,
    DatedYoyOptionletValue, DatedYoyStrike, DatedYoySwap, DatedYoySwapError, DatedYoySwapValue,
    DatedZciis, DatedZciisError, DatedZciisValue, ForwardCpiCapFloorError,
    ForwardCpiLifecycleRegime, ForwardCpiProjection, InflationSwapSide, JarrowYildirimParams,
    MonthlyCpiHistory, MonthlyCpiIndex, MonthlyZeroCurve, MonthlyZeroError, PrimalYieldCurve,
    YoyHistory, YoyObservation, YoySwapIndex, cpi_month_offset, cpi_month_start,
    lift_multivariate_ift_knots, observation_is_fixed,
};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FrozenDiscount, SwapPayment, SwapValuationDates,
    YieldTermStructure,
};
use ql_math::ou_moments::{decay_moment2, decay_ratio, exponential_b, integrated_b_product};
use ql_math::{PhiloxRng, brent_solve};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use ql_vol::{
    OptionletError, OptionletModel, TwoAssetIntegration, TwoAssetLaw, TwoAssetModel,
    black::black76_with_difference,
};
use std::collections::VecDeque;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Jy3fError {
    #[error("invalid 3F Jarrow-Yildirim parameters, volatility schedule, or trade inputs")]
    InvalidParameters,
    #[error("3F Jarrow-Yildirim correlation matrix is not positive semidefinite")]
    NonPsdCorrelation,
    #[error("invalid valuation, observation, or payment dates")]
    InvalidDates,
    #[error("invalid CPI calibration instrument or market quote")]
    InvalidQuote,
    #[error("unattainable variance (calendar arbitrage) at pillar {pillar_index} ({maturity})")]
    CalendarArbitrage { pillar_index: usize, maturity: Date },
    #[error("3F JY sigma_I calibration failed at pillar {pillar_index} ({maturity})")]
    CalibrationFailed { pillar_index: usize, maturity: Date },
    #[error("singular Jacobian during 3F JY implicit-function sensitivity lift")]
    SingularJacobian,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Seasonality(#[from] DatedSeasonalityError),
    #[error(transparent)]
    Zciis(#[from] DatedZciisError),
    #[error(transparent)]
    SpotOption(#[from] DatedCpiOptionError),
    #[error(transparent)]
    ForwardOption(#[from] ForwardCpiCapFloorError),
    #[error(transparent)]
    CpiCoupon(#[from] DatedCpiCouponError),
    #[error(transparent)]
    YoyCapFloor(#[from] DatedYoyCapFloorError),
    #[error(transparent)]
    YoySwap(#[from] DatedYoySwapError),
    #[error(transparent)]
    YoyObs(#[from] DatedYoyError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

/// Market snapshot shared by dated 3F Jarrow-Yildirim pricers and calibration.
#[derive(Clone, Copy)]
pub struct Jy3fMarket<'a, T: Real, D: YieldTermStructure<T> + ?Sized> {
    pub as_of: Date,
    pub zero_curve: &'a MonthlyZeroCurve<T>,
    pub seasonality: Option<&'a DatedMultiplicativeSeasonality>,
    pub discount: &'a D,
    pub discount_clock: &'a DayCounter,
    pub dates: SwapValuationDates,
}

/// Piecewise-constant volatility term structure for a single JY factor.
#[derive(Clone, Debug)]
pub struct Jy3fFactorVol<T: Real = f64> {
    pub step_dates: Vec<Date>,
    pub sigmas: Vec<T>,
}

impl<T: Real> Jy3fFactorVol<T> {
    pub fn constant(sigma: T) -> Self {
        Self {
            step_dates: Vec::new(),
            sigmas: vec![sigma],
        }
    }
    pub fn piecewise(step_dates: Vec<Date>, sigmas: Vec<T>) -> Self {
        Self { step_dates, sigmas }
    }
    fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> Jy3fFactorVol<U> {
        Jy3fFactorVol {
            step_dates: self.step_dates.clone(),
            sigmas: self.sigmas.iter().copied().map(&mut f).collect(),
        }
    }
}

/// Parameters defining a dated 3-factor Jarrow-Yildirim inflation model.
#[derive(Clone, Debug)]
pub struct Jy3fParams<T: Real = f64> {
    pub reference_date: Date,
    pub clock: DayCounter,
    pub a_nom: T,
    pub a_real: T,
    pub sigma_nom: Jy3fFactorVol<T>,
    pub sigma_real: Jy3fFactorVol<T>,
    pub sigma_cpi: Jy3fFactorVol<T>,
    pub rho_nom_real: T,
    pub rho_nom_cpi: T,
    pub rho_real_cpi: T,
}

impl<T: Real> Jy3fParams<T> {
    pub fn from_constant(ref_date: Date, clock: DayCounter, p: JarrowYildirimParams<T>) -> Self {
        Self {
            reference_date: ref_date,
            clock,
            a_nom: p.a_nom,
            a_real: p.a_real,
            sigma_nom: Jy3fFactorVol::constant(p.sigma_nom),
            sigma_real: Jy3fFactorVol::constant(p.sigma_real),
            sigma_cpi: Jy3fFactorVol::constant(p.sigma_cpi),
            rho_nom_real: p.rho_nom_real,
            rho_nom_cpi: p.rho_nom_cpi,
            rho_real_cpi: p.rho_real_cpi,
        }
    }
    fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> Jy3fParams<U> {
        Jy3fParams {
            reference_date: self.reference_date,
            clock: self.clock.clone(),
            a_nom: f(self.a_nom),
            a_real: f(self.a_real),
            sigma_nom: self.sigma_nom.map_scalars(&mut f),
            sigma_real: self.sigma_real.map_scalars(&mut f),
            sigma_cpi: self.sigma_cpi.map_scalars(&mut f),
            rho_nom_real: f(self.rho_nom_real),
            rho_nom_cpi: f(self.rho_nom_cpi),
            rho_real_cpi: f(self.rho_real_cpi),
        }
    }
}

#[derive(Clone, Debug)]
struct CompiledFactorVol<T: Real> {
    step_dates: Vec<Date>,
    step_times: Vec<f64>,
    sigmas: Vec<T>,
}

impl<T: Real> CompiledFactorVol<T> {
    fn build(ref_d: Date, clock: &DayCounter, vol: Jy3fFactorVol<T>) -> Result<Self, Jy3fError> {
        let mut step_times = Vec::with_capacity(vol.step_dates.len());
        for (i, &d) in vol.step_dates.iter().enumerate() {
            let t = clock.year_fraction(ref_d, d, None, None);
            let ok = d > ref_d
                && t.is_finite()
                && t > 0.0
                && (i == 0 || (d > vol.step_dates[i - 1] && t > step_times[i - 1]));
            ensure(ok, Jy3fError::InvalidParameters)?;
            step_times.push(t);
        }
        let ok_s = vol.sigmas.len() == step_times.len() + 1
            && vol
                .sigmas
                .iter()
                .all(|s| s.all_lanes_finite() && s.val() >= 0.0);
        ensure(ok_s, Jy3fError::InvalidParameters)?;
        Ok(Self {
            step_dates: vol.step_dates,
            step_times,
            sigmas: vol.sigmas,
        })
    }
    #[inline]
    fn at(&self, mid: f64) -> T {
        self.sigmas[self.step_times.partition_point(|&ts| ts <= mid)]
    }
}

/// Exact 3F Gaussian transition for `(x_n, x_r, y_I)` with `y_I(t) = ln(I(t) / I_0(t))`:
/// `X(t_end) = a_3x3 * X(t_start) + mean_3 + chol_3x3 * Z`, `Z ~ N(0, I_3)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jy3fStepTransition<T: Real = f64> {
    pub a_3x3: [[T; 3]; 3],
    pub mean_3: [T; 3],
    pub cov_3x3: [[T; 3]; 3],
    pub chol_3x3: [[T; 3]; 3],
}

impl<T: Real> Jy3fStepTransition<T> {
    #[inline]
    pub fn advance(&self, state: [T; 3], z: [f64; 3]) -> [T; 3] {
        self.advance_real(state, z.map(T::from_f64))
    }
    #[inline]
    pub fn advance_real(&self, state: [T; 3], z: [T; 3]) -> [T; 3] {
        std::array::from_fn(|i| {
            let mut acc = self.mean_3[i];
            for j in 0..3 {
                acc = self.a_3x3[i][j].mul_add(state[j], acc);
                if j <= i {
                    acc = self.chol_3x3[i][j].mul_add(z[j], acc);
                }
            }
            acc
        })
    }
}

/// Exact forward-ratio moments for $R = I(T_2) / I(T_1)$ under $\mathbb{Q}_n^{T_{\text{pay}}}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jy3fForwardRatioMoments<T: Real = f64> {
    pub adjusted_forward_ratio: T,
    pub log_ratio_variance: T,
    pub jy_convexity: T,
    pub payment_lag_adjustment: T,
    pub total_log_convexity: T,
}

/// Calibration target for [`DatedJy3fModel::calibrate_cpi_capfloors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Jy3fCpiMarketQuote<T = f64> {
    Premium(T),
    TotalVariance(T),
}

impl<T: Real> Jy3fCpiMarketQuote<T> {
    fn map<U: Real>(self, mut f: impl FnMut(T) -> U) -> Jy3fCpiMarketQuote<U> {
        match self {
            Self::Premium(x) => Jy3fCpiMarketQuote::Premium(f(x)),
            Self::TotalVariance(x) => Jy3fCpiMarketQuote::TotalVariance(f(x)),
        }
    }
}

/// Single CPI cap/floor calibration pillar `(option, market_quote)`.
#[derive(Clone, Debug)]
pub struct Jy3fCpiCalibrationInstrument<T: Real = f64> {
    pub option: DatedCpiOption<T>,
    pub quote: Jy3fCpiMarketQuote<T>,
}

#[inline]
fn ensure(cond: bool, err: Jy3fError) -> Result<(), Jy3fError> {
    if cond { Ok(()) } else { Err(err) }
}
#[inline]
fn all_finite<T: Real>(xs: &[T]) -> bool {
    xs.iter().all(|x| x.all_lanes_finite())
}
#[inline]
fn pos_finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}
#[inline]
fn check_finite<T: Real>(v: T) -> Result<T, Jy3fError> {
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(Jy3fError::InvalidParameters)
}
#[inline]
fn check_pos<T: Real>(v: T) -> Result<T, Jy3fError> {
    pos_finite(v)
        .then_some(v)
        .ok_or(Jy3fError::InvalidParameters)
}
#[inline]
fn check_ordered(t0: f64, t1: f64) -> Result<(), Jy3fError> {
    ensure(
        t0.is_finite() && t1.is_finite() && t0 >= 0.0 && t1 >= t0,
        Jy3fError::InvalidDates,
    )
}
#[inline]
fn pop_month<T>(q: &mut VecDeque<(Date, T)>, m: Date) -> Result<T, Jy3fError> {
    let (e, v) = q.pop_front().ok_or(Jy3fError::InvalidDates)?;
    (e == m).then_some(v).ok_or(Jy3fError::InvalidDates)
}
#[inline]
fn black_or_intrinsic<T: Real>(fwd: T, strike: T, var: T, is_call: bool) -> T {
    let diff = fwd - strike;
    if strike.val() <= 0.0 {
        if is_call { diff } else { T::zero() }
    } else if var.val() <= 0.0 {
        (if is_call { diff } else { -diff }).max_val(T::zero())
    } else {
        black76_with_difference(fwd, strike, diff, var.sqrt(), T::one(), is_call)
    }
}
#[inline]
fn hw_b<T: Real>(a: T, tau: f64) -> T {
    if tau <= 0.0 {
        T::zero()
    } else {
        decay_ratio(a * tau) * tau
    }
}
#[inline]
fn int_exp<T: Real>(alpha: T, t_exp: f64, a: f64, b: f64) -> T {
    let dt = b - a;
    if dt <= 0.0 {
        T::zero()
    } else {
        (-alpha * (t_exp - b)).exp() * decay_ratio(alpha * dt) * dt
    }
}
#[inline]
fn int_exp_exp<T: Real>(alpha: T, beta: T, t1: f64, t2: f64, a: f64, b: f64) -> T {
    let dt = b - a;
    if dt <= 0.0 {
        T::zero()
    } else {
        (-alpha * (t1 - b) - beta * (t2 - b)).exp() * decay_ratio((alpha + beta) * dt) * dt
    }
}
#[inline]
fn int_b<T: Real>(alpha: T, t_target: f64, a: f64, b: f64) -> T {
    let dt = b - a;
    if dt <= 0.0 {
        T::zero()
    } else {
        decay_moment2(alpha * dt) * (dt * dt)
            + hw_b(alpha, t_target - b) * decay_ratio(alpha * dt) * dt
    }
}
#[inline]
fn int_exp_b<T: Real>(alpha: T, beta: T, t_exp: f64, t_b: f64, a: f64, b: f64) -> T {
    let dt = b - a;
    if dt <= 0.0 {
        T::zero()
    } else {
        (-alpha * (t_exp - b)).exp()
            * (exponential_b(alpha, beta, dt)
                + hw_b(beta, t_b - b) * decay_ratio((alpha + beta) * dt) * dt)
    }
}
#[inline]
fn int_b_b<T: Real>(alpha: T, beta: T, t1: f64, t2: f64, a: f64, b: f64) -> T {
    let dt = b - a;
    if dt <= 0.0 {
        return T::zero();
    }
    let (d1, d2) = (hw_b(alpha, t1 - b), hw_b(beta, t2 - b));
    integrated_b_product(alpha, beta, dt)
        + d1 * exponential_b(alpha, beta, dt)
        + d2 * exponential_b(beta, alpha, dt)
        + d1 * d2 * decay_ratio((alpha + beta) * dt) * dt
}
#[inline]
fn safe_sqrt_nonneg<T: Real>(var: T) -> T {
    if var.val() <= 0.0 {
        T::zero()
    } else {
        var.sqrt()
    }
}
#[inline]
fn clamp_nonneg<T: Real>(v: T) -> T {
    if v.val() < 0.0 { T::zero() } else { v }
}

fn cholesky_3x3_psd<T: Real>(cov: [[T; 3]; 3]) -> [[T; 3]; 3] {
    let mut l = [[T::zero(); 3]; 3];
    if cov[0][0].val() > 0.0 {
        l[0][0] = cov[0][0].sqrt();
        l[1][0] = cov[1][0] / l[0][0];
        l[2][0] = cov[2][0] / l[0][0];
    }
    let s11 = cov[1][1] - l[1][0] * l[1][0];
    if s11.val() > 64.0 * f64::EPSILON * cov[1][1].val().max(0.0) && s11.val() > 0.0 {
        l[1][1] = s11.sqrt();
        l[2][1] = (cov[2][1] - l[2][0] * l[1][0]) / l[1][1];
    }
    let s22 = cov[2][2] - l[2][0] * l[2][0] - l[2][1] * l[2][1];
    if s22.val() > 64.0 * f64::EPSILON * cov[2][2].val().max(0.0) && s22.val() > 0.0 {
        l[2][2] = s22.sqrt();
    }
    l
}

fn project_cpi<T: Real>(
    zc: &MonthlyZeroCurve<T>,
    seas: Option<&DatedMultiplicativeSeasonality>,
    m: Date,
) -> Result<T, Jy3fError> {
    project_cpi_month_with_seasonality(zc, seas, m).map_err(|e| match e {
        CpiVolSurfaceError::ZeroCurve(z) => Jy3fError::ZeroCurve(z),
        CpiVolSurfaceError::Seasonality(s) => Jy3fError::Seasonality(s),
        _ => Jy3fError::InvalidParameters,
    })
}

/// Dated 3-Factor Jarrow-Yildirim (2001) inflation model under $\mathbb{Q}_n$:
///
/// - $dx_n = -a_n x_n\,dt + \sigma_n(t)\,dW_t^n$
/// - $dx_r = (-\rho_{rI}\sigma_r(t)\sigma_I(t) - a_r x_r)\,dt + \sigma_r(t)\,dW_t^r$
/// - $d\ln \tilde{I}_t = (n_t - r_t - \frac{1}{2}\sigma_I(t)^2)\,dt + \sigma_I(t)\,dW_t^I$
///
/// All sub-interval integrals use $C^\infty$-smooth `ql_math::ou_moments` across $a_n = 0$ and $a_r = 0$.
#[derive(Clone, Debug)]
pub struct DatedJy3fModel<T: Real = f64> {
    reference_date: Date,
    clock: DayCounter,
    a_nom: T,
    a_real: T,
    sigma_nom: CompiledFactorVol<T>,
    sigma_real: CompiledFactorVol<T>,
    sigma_cpi: CompiledFactorVol<T>,
    rho_nr: T,
    rho_ni: T,
    rho_ri: T,
    merged_breakpoints: Vec<f64>,
}

impl<T: Real> DatedJy3fModel<T> {
    pub fn new(p: Jy3fParams<T>) -> Result<Self, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                all_finite(&[
                    p.a_nom,
                    p.a_real,
                    p.rho_nom_real,
                    p.rho_nom_cpi,
                    p.rho_real_cpi,
                ]),
                Jy3fError::InvalidParameters,
            )?;
            let (r_nr, r_ni, r_ri) = (
                p.rho_nom_real.val(),
                p.rho_nom_cpi.val(),
                p.rho_real_cpi.val(),
            );
            let det = 1.0 + 2.0 * r_nr * r_ni * r_ri - r_nr * r_nr - r_ni * r_ni - r_ri * r_ri;
            ensure(
                r_nr.abs() <= 1.0
                    && r_ni.abs() <= 1.0
                    && r_ri.abs() <= 1.0
                    && det.is_finite()
                    && det >= -64.0 * f64::EPSILON,
                Jy3fError::NonPsdCorrelation,
            )?;
            let sigma_nom = CompiledFactorVol::build(p.reference_date, &p.clock, p.sigma_nom)?;
            let sigma_real = CompiledFactorVol::build(p.reference_date, &p.clock, p.sigma_real)?;
            let sigma_cpi = CompiledFactorVol::build(p.reference_date, &p.clock, p.sigma_cpi)?;
            let mut merged = [
                sigma_nom.step_times.as_slice(),
                sigma_real.step_times.as_slice(),
                sigma_cpi.step_times.as_slice(),
            ]
            .concat();
            merged.sort_by(f64::total_cmp);
            merged.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);
            Ok(Self {
                reference_date: p.reference_date,
                clock: p.clock,
                a_nom: p.a_nom,
                a_real: p.a_real,
                sigma_nom,
                sigma_real,
                sigma_cpi,
                rho_nr: p.rho_nom_real,
                rho_ni: p.rho_nom_cpi,
                rho_ri: p.rho_real_cpi,
                merged_breakpoints: merged,
            })
        })
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }
    pub fn clock(&self) -> &DayCounter {
        &self.clock
    }
    pub fn a_nom(&self) -> T {
        self.a_nom
    }
    pub fn a_real(&self) -> T {
        self.a_real
    }
    pub fn sigma_nom_step_dates(&self) -> &[Date] {
        &self.sigma_nom.step_dates
    }
    pub fn sigma_nom_values(&self) -> &[T] {
        &self.sigma_nom.sigmas
    }
    pub fn sigma_real_step_dates(&self) -> &[Date] {
        &self.sigma_real.step_dates
    }
    pub fn sigma_real_values(&self) -> &[T] {
        &self.sigma_real.sigmas
    }
    pub fn sigma_cpi_step_dates(&self) -> &[Date] {
        &self.sigma_cpi.step_dates
    }
    pub fn sigma_cpi_values(&self) -> &[T] {
        &self.sigma_cpi.sigmas
    }
    pub fn rho_nom_real(&self) -> T {
        self.rho_nr
    }
    pub fn rho_nom_cpi(&self) -> T {
        self.rho_ni
    }
    pub fn rho_real_cpi(&self) -> T {
        self.rho_ri
    }
    pub fn merged_breakpoints(&self) -> &[f64] {
        &self.merged_breakpoints
    }
    pub fn correlation_matrix(&self) -> [[T; 3]; 3] {
        [
            [T::one(), self.rho_nr, self.rho_ni],
            [self.rho_nr, T::one(), self.rho_ri],
            [self.rho_ni, self.rho_ri, T::one()],
        ]
    }
    pub fn b_nom(&self, t0: f64, t1: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t0, t1)?;
            check_finite(hw_b(self.a_nom, t1 - t0))
        })
    }
    pub fn b_real(&self, t0: f64, t1: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t0, t1)?;
            check_finite(hw_b(self.a_real, t1 - t0))
        })
    }

    #[inline]
    fn yf(&self, d: Date) -> f64 {
        self.clock.year_fraction(self.reference_date, d, None, None)
    }

    fn for_each_sub(&self, t0: f64, t1: f64, mut f: impl FnMut(f64, f64, T, T, T)) {
        if t1 <= t0 {
            return;
        }
        let mut a = t0;
        for &bp in &self.merged_breakpoints {
            if bp <= a {
                continue;
            }
            if bp >= t1 {
                break;
            }
            let m = 0.5 * (a + bp);
            f(
                a,
                bp,
                self.sigma_nom.at(m),
                self.sigma_real.at(m),
                self.sigma_cpi.at(m),
            );
            a = bp;
        }
        if t1 > a {
            let m = 0.5 * (a + t1);
            f(
                a,
                t1,
                self.sigma_nom.at(m),
                self.sigma_real.at(m),
                self.sigma_cpi.at(m),
            );
        }
    }

    /// Single-pass 3F innovation covariance `(c00, c11, c01, c02, c12, c22)` on `[t0, t1]`.
    fn interval_cov6(&self, t0: f64, t1: f64) -> [T; 6] {
        let mut c = [T::zero(); 6];
        let (an, ar) = (self.a_nom, self.a_real);
        self.for_each_sub(t0, t1, |a, b, sn, sr, si| {
            let (sn2, sr2, sn_sr, sn_si, sr_si) = (sn * sn, sr * sr, sn * sr, sn * si, sr * si);
            c[0] += sn2 * int_exp_exp(an, an, t1, t1, a, b);
            c[1] += sr2 * int_exp_exp(ar, ar, t1, t1, a, b);
            c[2] += self.rho_nr * sn_sr * int_exp_exp(an, ar, t1, t1, a, b);
            c[3] += sn2 * int_exp_b(an, an, t1, t1, a, b)
                - self.rho_nr * sn_sr * int_exp_b(an, ar, t1, t1, a, b)
                + self.rho_ni * sn_si * int_exp(an, t1, a, b);
            c[4] += self.rho_nr * sn_sr * int_exp_b(ar, an, t1, t1, a, b)
                - sr2 * int_exp_b(ar, ar, t1, t1, a, b)
                + self.rho_ri * sr_si * int_exp(ar, t1, a, b);
            c[5] += sn2 * int_b_b(an, an, t1, t1, a, b)
                + sr2 * int_b_b(ar, ar, t1, t1, a, b)
                + si * si * (b - a)
                - self.rho_nr * sn_sr * int_b_b(an, ar, t1, t1, a, b) * 2.0
                + self.rho_ni * sn_si * int_b(an, t1, a, b) * 2.0
                - self.rho_ri * sr_si * int_b(ar, t1, a, b) * 2.0;
        });
        c[5] = clamp_nonneg(c[5]);
        c
    }

    fn v_rate_int(&self, is_nom: bool, t0: f64, t1: f64, include_post: bool) -> T {
        if t1 <= t0 {
            return T::zero();
        }
        let alpha = if is_nom { self.a_nom } else { self.a_real };
        let mut acc = T::zero();
        if t0 > 0.0 {
            let b_step = hw_b(alpha, t1 - t0);
            let (mut vx, mut cxi) = (T::zero(), T::zero());
            self.for_each_sub(0.0, t0, |a, b, sn, sr, _| {
                let s2 = if is_nom { sn * sn } else { sr * sr };
                vx += s2 * int_exp_exp(alpha, alpha, t0, t0, a, b);
                cxi += s2 * int_exp_b(alpha, alpha, t0, t0, a, b);
            });
            acc += b_step * b_step * vx + b_step * cxi * 2.0;
        }
        if include_post {
            self.for_each_sub(t0, t1, |a, b, sn, sr, _| {
                let s2 = if is_nom { sn * sn } else { sr * sr };
                acc += s2 * int_b_b(alpha, alpha, t1, t1, a, b);
            });
        }
        acc
    }

    /// Exact 3F Gaussian transition `(A_3x3, mean_3, cov_3x3, chol_3x3)` for `(x_n, x_r, y_I)`
    /// from `t_start` to `t_end` under $\mathbb{Q}_n$.
    pub fn step_transition(
        &self,
        t_start: f64,
        t_end: f64,
    ) -> Result<Jy3fStepTransition<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t_start, t_end)?;
            let dt = t_end - t_start;
            if dt <= 0.0 {
                return Ok(Jy3fStepTransition {
                    a_3x3: [
                        [T::one(), T::zero(), T::zero()],
                        [T::zero(), T::one(), T::zero()],
                        [T::zero(), T::zero(), T::one()],
                    ],
                    mean_3: [T::zero(); 3],
                    cov_3x3: [[T::zero(); 3]; 3],
                    chol_3x3: [[T::zero(); 3]; 3],
                });
            }
            let a_3x3 = [
                [(-self.a_nom * dt).exp(), T::zero(), T::zero()],
                [T::zero(), (-self.a_real * dt).exp(), T::zero()],
                [hw_b(self.a_nom, dt), -hw_b(self.a_real, dt), T::one()],
            ];
            let (mut mu_r, mut quanto_i, mut int_si2) = (T::zero(), T::zero(), T::zero());
            self.for_each_sub(t_start, t_end, |a, b, _, sr, si| {
                let rs = self.rho_ri * sr * si;
                mu_r -= rs * int_exp(self.a_real, t_end, a, b);
                quanto_i += rs * int_b(self.a_real, t_end, a, b);
                int_si2 += si * si * (b - a);
            });
            let mean_3 = [
                T::zero(),
                mu_r,
                (self.v_rate_int(true, t_start, t_end, true)
                    - self.v_rate_int(false, t_start, t_end, true)
                    - int_si2)
                    * 0.5
                    + quanto_i,
            ];
            let c = self.interval_cov6(t_start, t_end);
            let cov_3x3 = [[c[0], c[2], c[3]], [c[2], c[1], c[4]], [c[3], c[4], c[5]]];
            let chol_3x3 = cholesky_3x3_psd(cov_3x3);
            let ok = a_3x3
                .iter()
                .flatten()
                .chain(&mean_3)
                .chain(cov_3x3.iter().flatten())
                .chain(chol_3x3.iter().flatten())
                .all(|x| x.all_lanes_finite());
            ensure(ok, Jy3fError::InvalidParameters)?;
            Ok(Jy3fStepTransition {
                a_3x3,
                mean_3,
                cov_3x3,
                chol_3x3,
            })
        })
    }

    /// Exact 3F Gaussian transition from `t_start` to `t_end` under $\mathbb{Q}_n^{T_{\text{measure}}}$.
    pub fn forward_measure_step_transition(
        &self,
        t_start: f64,
        t_end: f64,
        t_measure: f64,
    ) -> Result<Jy3fStepTransition<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t_measure.is_finite() && t_measure + 1e-12 >= t_end,
                Jy3fError::InvalidDates,
            )?;
            let eff = t_measure.max(t_end);
            let mut tr = self.step_transition(t_start, t_end)?;
            if t_end <= t_start {
                return Ok(tr);
            }
            let (mut dn, mut dr, mut di) = (T::zero(), T::zero(), T::zero());
            self.for_each_sub(t_start, t_end, |a, b, sn, sr, si| {
                dn -= sn * sn * int_exp_b(self.a_nom, self.a_nom, t_end, eff, a, b);
                dr -= self.rho_nr * sn * sr * int_exp_b(self.a_real, self.a_nom, t_end, eff, a, b);
                di -= sn * sn * int_b_b(self.a_nom, self.a_nom, eff, t_end, a, b)
                    - self.rho_nr * sn * sr * int_b_b(self.a_nom, self.a_real, eff, t_end, a, b)
                    + self.rho_ni * sn * si * int_b(self.a_nom, eff, a, b);
            });
            tr.mean_3[0] += dn;
            tr.mean_3[1] += dr;
            tr.mean_3[2] += di;
            ensure(all_finite(&tr.mean_3), Jy3fError::InvalidParameters)?;
            Ok(tr)
        })
    }

    /// Exact spot-CPI log-variance $\Sigma_I^2(t_{\text{start}}, T_{\text{obs}})$.
    pub fn cpi_log_variance(&self, t_start: f64, t_obs: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t_start, t_obs)?;
            check_finite(self.interval_cov6(t_start, t_obs)[5])
        })
    }

    /// Exact payment-lag log-drift $C_{\text{pay}}(t_{\text{start}}, T_{\text{obs}}, T_{\text{pay}})$.
    pub fn cpi_payment_lag_log_drift(
        &self,
        t_start: f64,
        t_obs: f64,
        t_pay: f64,
    ) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t_start, t_obs)?;
            ensure(
                t_pay.is_finite() && t_pay + 1e-12 >= t_obs,
                Jy3fError::InvalidDates,
            )?;
            if t_pay <= t_obs || t_obs <= t_start {
                return Ok(T::zero());
            }
            check_finite(-hw_b(self.a_nom, t_pay - t_obs) * self.interval_cov6(t_start, t_obs)[3])
        })
    }

    /// Payment-measure expectation $\mathbb{E}_0^{\mathbb{Q}_n^{T_{\text{pay}}}}[I(T_{\text{obs}})]$.
    pub fn cpi_forward_under_payment_measure(
        &self,
        t_obs: f64,
        t_pay: f64,
        i0_obs: T,
    ) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_pos(i0_obs)?;
            check_pos(i0_obs * self.cpi_payment_lag_log_drift(0.0, t_obs, t_pay)?.exp())
        })
    }

    /// Exact forward-ratio YoY log-variance $V_{\text{YoY}}(T_1, T_2)$.
    pub fn yoy_variance(&self, t_start: f64, t_end: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t_start, t_end)?;
            if t_end <= t_start {
                return Ok(T::zero());
            }
            let (bn, br) = (
                hw_b(self.a_nom, t_end - t_start),
                hw_b(self.a_real, t_end - t_start),
            );
            let v_pre = if t_start > 0.0 {
                let c0 = self.interval_cov6(0.0, t_start);
                bn * bn * c0[0] + br * br * c0[1] - bn * br * c0[2] * 2.0
            } else {
                T::zero()
            };
            check_finite(clamp_nonneg(v_pre + self.interval_cov6(t_start, t_end)[5]))
        })
    }

    /// Exact JY YoY convexity $C_{\text{JY}}(0; T_1, T_2)$ under $\mathbb{Q}_n^{T_2}$.
    pub fn yoy_convexity(&self, t_start: f64, t_end: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t_start, t_end)?;
            if t_start <= 0.0 || t_end <= t_start {
                return Ok(T::zero());
            }
            check_finite(hw_b(self.a_real, t_end - t_start) * self.interval_cov6(0.0, t_start)[4])
        })
    }

    /// Exact payment-lag ratio adjustment $C_{\text{pay,ratio}}(0; T_1, T_2, T_{\text{pay}})$.
    pub fn yoy_payment_lag_log_adjustment(
        &self,
        t_start: f64,
        t_end: f64,
        t_pay: f64,
    ) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t_start, t_end)?;
            ensure(
                t_pay.is_finite() && t_pay + 1e-12 >= t_end,
                Jy3fError::InvalidDates,
            )?;
            if t_pay <= t_end || t_end <= t_start {
                return Ok(T::zero());
            }
            let dt = t_end - t_start;
            let cov_pre = if t_start > 0.0 {
                let c0 = self.interval_cov6(0.0, t_start);
                (-self.a_nom * dt).exp()
                    * (hw_b(self.a_nom, dt) * c0[0] - hw_b(self.a_real, dt) * c0[2])
            } else {
                T::zero()
            };
            check_finite(
                -hw_b(self.a_nom, t_pay - t_end)
                    * (cov_pre + self.interval_cov6(t_start, t_end)[3]),
            )
        })
    }

    /// Combined forward-ratio moments for $R = I(T_2) / I(T_1)$ under $\mathbb{Q}_n^{T_{\text{pay}}}$.
    pub fn forward_ratio_moments(
        &self,
        t_start: f64,
        t_end: f64,
        t_pay: f64,
        i0_start: T,
        i0_end: T,
    ) -> Result<Jy3fForwardRatioMoments<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_pos(i0_start)?;
            check_pos(i0_end)?;
            let log_ratio_variance = self.yoy_variance(t_start, t_end)?;
            let jy_convexity = self.yoy_convexity(t_start, t_end)?;
            let payment_lag_adjustment =
                self.yoy_payment_lag_log_adjustment(t_start, t_end, t_pay)?;
            let total_log_convexity = jy_convexity + payment_lag_adjustment;
            let adjusted_forward_ratio =
                check_pos((i0_end / i0_start) * total_log_convexity.exp())?;
            ensure(
                all_finite(&[
                    log_ratio_variance,
                    jy_convexity,
                    payment_lag_adjustment,
                    total_log_convexity,
                ]),
                Jy3fError::InvalidParameters,
            )?;
            Ok(Jy3fForwardRatioMoments {
                adjusted_forward_ratio,
                log_ratio_variance,
                jy_convexity,
                payment_lag_adjustment,
                total_log_convexity,
            })
        })
    }

    /// Exact inter-month log-covariance
    /// $\text{Cov}(\ln I(t_1), \ln I(t_2)) = \frac{1}{2}(\Sigma_I^2(0, t_1) + \Sigma_I^2(0, t_2) - V_{\text{YoY}}(t_{\min}, t_{\max}))$.
    pub fn cpi_log_covariance(&self, t1: f64, t2: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t1.is_finite() && t2.is_finite() && t1 >= 0.0 && t2 >= 0.0,
                Jy3fError::InvalidDates,
            )?;
            let (ta, tb) = (t1.min(t2), t1.max(t2));
            if ta <= 0.0 {
                return Ok(T::zero());
            }
            if (tb - ta).abs() <= 1e-15 {
                return self.cpi_log_variance(0.0, ta);
            }
            check_finite(
                (self.interval_cov6(0.0, ta)[5] + self.interval_cov6(0.0, tb)[5]
                    - self.yoy_variance(ta, tb)?)
                    * 0.5,
            )
        })
    }

    /// Exact inter-month log-correlation $\text{Corr}(\ln I(t_1), \ln I(t_2))$.
    pub fn cpi_log_correlation(&self, t1: f64, t2: f64) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t1.is_finite() && t2.is_finite() && t1 >= 0.0 && t2 >= 0.0,
                Jy3fError::InvalidDates,
            )?;
            let (ta, tb) = (t1.min(t2), t1.max(t2));
            let (v1, v2) = (
                self.interval_cov6(0.0, ta)[5],
                self.interval_cov6(0.0, tb)[5],
            );
            if v1.val() <= 0.0 || v2.val() <= 0.0 {
                return Ok(T::zero());
            }
            if (tb - ta).abs() <= 1e-15 {
                return Ok(T::one());
            }
            let vy = self.yoy_variance(ta, tb)?;
            if vy.val() <= 0.0 && !vy.has_nonzero_derivative_lanes() {
                return Ok(T::one());
            }
            let raw = check_finite(((v1 + v2 - vy) * 0.5) / (v1.sqrt() * v2.sqrt()))?;
            if raw.val() > 1.0 && raw.val() <= 1.0 + 1e-12 {
                Ok(T::one())
            } else if raw.val() < -1.0 && raw.val() >= -1.0 - 1e-12 {
                Ok(-T::one())
            } else {
                ensure(raw.val().abs() <= 1.0, Jy3fError::InvalidParameters)?;
                Ok(raw)
            }
        })
    }

    /// Conditional nominal zero-coupon bond $P_n(t, T; x_n(t))$.
    pub fn nominal_discount_bond<D: YieldTermStructure<T> + ?Sized>(
        &self,
        t: f64,
        t_maturity: f64,
        discount: &D,
        x_n: T,
    ) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            check_ordered(t, t_maturity)?;
            ensure(x_n.all_lanes_finite(), Jy3fError::InvalidDates)?;
            if (t_maturity - t).abs() <= 1e-15 {
                return Ok(T::one());
            }
            let (p0_t, p0_m) = (
                discount.discount_factor(t),
                discount.discount_factor(t_maturity),
            );
            ensure(
                pos_finite(p0_t) && pos_finite(p0_m),
                Jy3fError::InvalidDates,
            )?;
            check_pos(
                (p0_m / p0_t)
                    * (-hw_b(self.a_nom, t_maturity - t) * x_n
                        - self.v_rate_int(true, t, t_maturity, false) * 0.5)
                        .exp(),
            )
        })
    }

    /// Radon-Nikodym weight $\frac{P_n(0, T_{\text{term}})}{P_n(0, t) P_n(t, T_{\text{term}}; x_n(t))}$.
    pub fn terminal_measure_rn_weight(
        &self,
        t: f64,
        t_terminal: f64,
        x_n: T,
    ) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                t.is_finite()
                    && t_terminal.is_finite()
                    && t >= 0.0
                    && t_terminal + 1e-12 >= t
                    && x_n.all_lanes_finite(),
                Jy3fError::InvalidDates,
            )?;
            let eff = t_terminal.max(t);
            if (eff - t).abs() <= 1e-15 {
                return Ok(T::one());
            }
            check_pos(
                (hw_b(self.a_nom, eff - t) * x_n + self.v_rate_int(true, t, eff, false) * 0.5)
                    .exp(),
            )
        })
    }

    pub fn curve_lag_months(
        &self,
        zero_curve: &MonthlyZeroCurve<impl Real>,
    ) -> Result<i32, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            let (b, r) = (
                zero_curve.terms().base_month,
                cpi_month_start(self.reference_date)?,
            );
            i32::try_from(
                (i64::from(r.year()) - i64::from(b.year())) * 12
                    + (i64::from(r.month()) - i64::from(b.month())),
            )
            .map_err(|_| Jy3fError::InvalidDates)
        })
    }

    /// Map CPI fixing month `month` to `(simulation_date, t_m)` (`t_m = 0` for published prints).
    pub fn month_simulation_date_and_time(
        &self,
        month: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        curve_lag_months: i32,
        payment_date: Date,
    ) -> Result<(Date, f64), Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(as_of == self.reference_date, Jy3fError::InvalidDates)?;
            let m = cpi_month_start(month)?;
            if index.historical_level(m, as_of, history)?.is_some() {
                return Ok((as_of, 0.0));
            }
            let sim_d = cpi_month_offset(m, curve_lag_months)?.min(payment_date);
            let (t_pay, raw) = (self.yf(payment_date), self.yf(sim_d).max(0.0));
            ensure(
                t_pay.is_finite() && t_pay >= 0.0 && raw.is_finite(),
                Jy3fError::InvalidDates,
            )?;
            Ok((sim_d, raw.min(t_pay)))
        })
    }

    /// Effective continuous simulation time of a [`CpiObservation`] (`Flat` or `Linear`).
    pub fn observation_model_time(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        curve_lag_months: i32,
        payment_date: Date,
    ) -> Result<f64, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(as_of == self.reference_date, Jy3fError::InvalidDates)?;
            if observation_is_fixed(obs, index, as_of, history)? {
                return Ok(0.0);
            }
            let (_, t1) = self.month_simulation_date_and_time(
                obs.first_month(),
                index,
                as_of,
                history,
                curve_lag_months,
                payment_date,
            )?;
            match obs.second_month() {
                None => Ok(t1),
                Some((m2, w)) => {
                    let (_, t2) = self.month_simulation_date_and_time(
                        m2,
                        index,
                        as_of,
                        history,
                        curve_lag_months,
                        payment_date,
                    )?;
                    Ok((1.0 - w) * t1 + w * t2)
                }
            }
        })
    }

    /// Payment-measure expectation $\mathbb{E}_0^{\mathbb{Q}_n^{T_{\text{pay}}}}[I^{\text{obs}}]$.
    pub fn observation_forward_under_pay_measure<D: YieldTermStructure<T> + ?Sized>(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        curve_lag_months: i32,
        payment_date: Date,
    ) -> Result<T, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(market.as_of == self.reference_date, Jy3fError::InvalidDates)?;
            let t_pay = self.yf(payment_date);
            ensure(t_pay.is_finite() && t_pay >= 0.0, Jy3fError::InvalidDates)?;
            let eval_m = |m: Date| -> Result<T, Jy3fError> {
                if let Some(h) = index.historical_level(m, market.as_of, history)? {
                    return check_pos(T::from_f64(h));
                }
                let i0 = project_cpi(market.zero_curve, market.seasonality, m)?;
                let (_, tm) = self.month_simulation_date_and_time(
                    m,
                    index,
                    market.as_of,
                    history,
                    curve_lag_months,
                    payment_date,
                )?;
                self.cpi_forward_under_payment_measure(tm, t_pay.max(tm), i0)
            };
            let a = eval_m(obs.first_month())?;
            let out = match obs.second_month() {
                None => a,
                Some((m2, w)) => (eval_m(m2)? - a).mul_add(T::from_f64(w), a),
            };
            check_pos(out)
        })
    }

    fn sigma_cpi_branch_start(&self, t_prev: f64, t_curr: f64) -> f64 {
        let a_quad = t_curr - t_prev;
        if a_quad <= 0.0 {
            return 0.0;
        }
        let mut b_lin = 0.0;
        self.for_each_sub(t_prev, t_curr, |a, b, sn, sr, _| {
            b_lin += self.rho_ni.val() * sn.val() * int_b(self.a_nom.val(), t_curr, a, b)
                - self.rho_ri.val() * sr.val() * int_b(self.a_real.val(), t_curr, a, b);
        });
        (-b_lin / a_quad).max(0.0)
    }

    /// Sequential bootstrap of piecewise-constant $\sigma_{I,k}$ across increasing CPI
    /// cap/floor maturities (`Flat` and `Linear`), replacing `base.sigma_cpi`, rejecting
    /// calendar arbitrage, and lifting `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) sensitivities
    /// via `lift_multivariate_ift_knots`.
    pub fn calibrate_cpi_capfloors<D: YieldTermStructure<T> + ?Sized>(
        mut base: Jy3fParams<T>,
        instruments: &[Jy3fCpiCalibrationInstrument<T>],
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<Self, Jy3fError> {
        base.sigma_cpi = Jy3fFactorVol::constant(T::zero());
        TapeScope::rollback_on_err(|| calibrate_cpi(base, instruments, history, market))
    }
}

struct CalEnv<'a, U: Real, D: YieldTermStructure<U> + ?Sized> {
    base: Jy3fParams<U>,
    step_dates: &'a [Date],
    var_times: &'a [f64],
    options: Vec<DatedCpiOption<U>>,
    quotes: Vec<Jy3fCpiMarketQuote<U>>,
    zc: MonthlyZeroCurve<U>,
    history: &'a MonthlyCpiHistory,
    seas: Option<&'a DatedMultiplicativeSeasonality>,
    disc: &'a D,
    dc: &'a DayCounter,
    dates: SwapValuationDates,
}

impl<'a, U: Real, D: YieldTermStructure<U> + ?Sized> CalEnv<'a, U, D> {
    fn from_cast<T: Real, D0: YieldTermStructure<T> + ?Sized>(
        base: &Jy3fParams<T>,
        (step_dates, var_times): (&'a [Date], &'a [f64]),
        insts: &[Jy3fCpiCalibrationInstrument<T>],
        history: &'a MonthlyCpiHistory,
        mkt: &Jy3fMarket<'a, T, D0>,
        disc: &'a D,
        mut cast: impl FnMut(T) -> U,
    ) -> Result<Self, Jy3fError> {
        Ok(Self {
            base: base.map_scalars(&mut cast),
            step_dates,
            var_times,
            options: insts
                .iter()
                .map(|i| i.option.map_values(&mut cast))
                .collect(),
            quotes: insts.iter().map(|i| i.quote.map(&mut cast)).collect(),
            zc: MonthlyZeroCurve::new_with_seasonality(
                mkt.zero_curve.terms().clone(),
                mkt.zero_curve.dates().to_vec(),
                mkt.zero_curve
                    .rates()
                    .iter()
                    .copied()
                    .map(&mut cast)
                    .collect(),
                mkt.zero_curve.dated_seasonality().cloned(),
            )?,
            history,
            seas: mkt.seasonality,
            disc,
            dc: mkt.discount_clock,
            dates: mkt.dates,
        })
    }
    fn build(&self, sigmas: &[U]) -> Result<DatedJy3fModel<U>, Jy3fError> {
        let mut p = self.base.clone();
        p.sigma_cpi = Jy3fFactorVol::piecewise(self.step_dates.to_vec(), sigmas.to_vec());
        DatedJy3fModel::new(p)
    }
    fn res(&self, sigmas: &[U], k: usize) -> Result<U, Jy3fError> {
        let m = self.build(sigmas)?;
        let mkt = Jy3fMarket {
            as_of: self.base.reference_date,
            zero_curve: &self.zc,
            seasonality: self.seas,
            discount: self.disc,
            discount_clock: self.dc,
            dates: self.dates,
        };
        match self.quotes[k] {
            Jy3fCpiMarketQuote::Premium(target) => Ok(AnalyticJy3fEngine::new(&m)
                .price_cpi_option(&self.options[k], self.history, &mkt)?
                .npv
                - target),
            Jy3fCpiMarketQuote::TotalVariance(tv) => {
                Ok(m.cpi_log_variance(0.0, self.var_times[k])? - tv)
            }
        }
    }
}

fn calibrate_cpi<T: Real, D: YieldTermStructure<T> + ?Sized>(
    base: Jy3fParams<T>,
    insts: &[Jy3fCpiCalibrationInstrument<T>],
    history: &MonthlyCpiHistory,
    mkt: &Jy3fMarket<'_, T, D>,
) -> Result<DatedJy3fModel<T>, Jy3fError> {
    let ref_d = base.reference_date;
    ensure(
        !insts.is_empty()
            && mkt.as_of == ref_d
            && mkt.zero_curve.terms().reference_date == ref_d
            && mkt.dates.valid(ref_d, mkt.discount.reference_date()),
        Jy3fError::InvalidParameters,
    )?;
    let init_model = DatedJy3fModel::new(base.clone())?;
    let curve_lag = init_model.curve_lag_months(mkt.zero_curve)?;
    let m = insts.len();
    let (mut p_dates, mut p_times, mut var_times) = (
        Vec::with_capacity(m),
        Vec::with_capacity(m),
        Vec::with_capacity(m),
    );
    for (idx, inst) in insts.iter().enumerate() {
        let ok_q = match inst.quote {
            Jy3fCpiMarketQuote::Premium(q) => q.all_lanes_finite() && q.val() >= 0.0,
            Jy3fCpiMarketQuote::TotalVariance(v) => pos_finite(v),
        };
        let t_pay = base
            .clock
            .year_fraction(ref_d, inst.option.payment(), None, None);
        let obs = inst.option.observation();
        ensure(
            mkt.dates.entitled(inst.option.payment())
                && ok_q
                && t_pay.is_finite()
                && t_pay > 0.0
                && !observation_is_fixed(obs, inst.option.index(), ref_d, history)?,
            Jy3fError::InvalidQuote,
        )?;
        let sim_d = cpi_month_offset(obs.latest_month(), curve_lag)?.min(inst.option.payment());
        let t_obs = base.clock.year_fraction(ref_d, sim_d, None, None);
        let t_var = init_model.observation_model_time(
            obs,
            inst.option.index(),
            ref_d,
            history,
            curve_lag,
            inst.option.payment(),
        )?;
        ensure(
            sim_d > ref_d
                && t_obs.is_finite()
                && t_obs > 0.0
                && t_var.is_finite()
                && t_var > 0.0
                && (idx == 0
                    || (sim_d > p_dates[idx - 1]
                        && t_obs > p_times[idx - 1]
                        && (!matches!(inst.quote, Jy3fCpiMarketQuote::TotalVariance(_))
                            || t_var > p_times[idx - 1]))),
            Jy3fError::InvalidDates,
        )?;
        p_dates.push(sim_d);
        p_times.push(t_obs);
        var_times.push(t_var);
    }
    let step_dates = if m > 1 {
        p_dates[..m - 1].to_vec()
    } else {
        Vec::new()
    };
    let p_disc = PrimalYieldCurve::new(mkt.discount);
    let p_env = CalEnv::from_cast(
        &base,
        (&step_dates, &var_times),
        insts,
        history,
        mkt,
        &p_disc,
        |x| x.val(),
    )?;
    let d_disc = FrozenDiscount(&p_disc);
    let d_env = CalEnv::from_cast(
        &base,
        (&step_dates, &var_times),
        insts,
        history,
        mkt,
        &d_disc,
        |x| Dual::<1>::from_value(x.val()),
    )?;

    let mut sigmas = vec![0.0_f64; m];
    let base_m = p_env.build(&sigmas)?;
    const PROBE_DELTAS: [f64; 19] = [
        1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0,
        16.0, 32.0, 64.0,
    ];
    for k in 0..m {
        let (mat, t_prev) = (p_dates[k], if k == 0 { 0.0 } else { p_times[k - 1] });
        let scale = match p_env.quotes[k] {
            Jy3fCpiMarketQuote::Premium(q) => q.abs().max(p_env.options[k].notional()).max(1e-6),
            Jy3fCpiMarketQuote::TotalVariance(v) => v.abs().max(1e-6),
        };
        let arb_tol = 256.0 * f64::EPSILON * scale;
        let target_t = match p_env.quotes[k] {
            Jy3fCpiMarketQuote::TotalVariance(_) => var_times[k],
            Jy3fCpiMarketQuote::Premium(_) => p_times[k],
        };
        let s_min = base_m.sigma_cpi_branch_start(t_prev, target_t);
        sigmas[k] = s_min;
        let r_lo = p_env.res(&sigmas, k)?;
        let (mut lo, mut hi, mut solved_directly) = (s_min, s_min, false);
        if r_lo < -arb_tol {
            hi = (s_min + 0.02).max(s_min * 2.0);
            loop {
                sigmas[k] = hi;
                if p_env.res(&sigmas, k)? >= 0.0 {
                    break;
                }
                lo = hi;
                hi *= 2.0;
                ensure(
                    hi <= 64.0 && hi.is_finite(),
                    Jy3fError::CalibrationFailed {
                        pillar_index: k,
                        maturity: mat,
                    },
                )?;
            }
        } else if r_lo.abs() <= arb_tol && s_min > 0.0 {
            solved_directly = true;
        } else {
            let mut prev_s = s_min;
            let mut prev_r = r_lo;
            let mut rising: Option<(f64, f64)> = None;
            let mut falling: Option<(f64, f64)> = None;
            for dp in PROBE_DELTAS {
                let s = (s_min + dp).min(64.0);
                if s <= prev_s {
                    continue;
                }
                sigmas[k] = s;
                let r = p_env.res(&sigmas, k)?;
                if prev_r <= 0.0 && r >= 0.0 && (prev_s > s_min || prev_r < 0.0) {
                    rising = Some((prev_s, s));
                    break;
                }
                if falling.is_none() && prev_r >= 0.0 && r <= 0.0 {
                    falling = Some((prev_s, s));
                }
                prev_s = s;
                prev_r = r;
                if s >= 64.0 {
                    break;
                }
            }
            if let Some((a, b)) = rising.or(falling) {
                lo = a;
                hi = b;
            } else if r_lo.abs() <= arb_tol {
                return Err(Jy3fError::CalibrationFailed {
                    pillar_index: k,
                    maturity: mat,
                });
            } else {
                return Err(Jy3fError::CalendarArbitrage {
                    pillar_index: k,
                    maturity: mat,
                });
            }
        }

        let mut root = if solved_directly {
            s_min
        } else {
            brent_solve(
                |s| {
                    let mut tr = sigmas.clone();
                    tr[k] = s;
                    p_env.res(&tr, k).unwrap_or(f64::NAN)
                },
                lo,
                hi,
                1e-15,
                200,
            )
            .map_err(|_| Jy3fError::CalibrationFailed {
                pillar_index: k,
                maturity: mat,
            })?
        };

        let mut dtrial: Vec<Dual<1>> = sigmas.iter().copied().map(Dual::from_value).collect();
        for _ in 0..4 {
            dtrial[k] = Dual::variable(root, 0);
            let jet = d_env.res(&dtrial, k)?;
            if !jet.all_lanes_finite() || jet.val == 0.0 || jet.d[0].abs() <= 1e-24 {
                break;
            }
            let cand = root - jet.val / jet.d[0];
            if !cand.is_finite()
                || (!solved_directly && (cand <= lo || cand >= hi))
                || cand <= 0.0
                || cand == root
            {
                break;
            }
            sigmas[k] = cand;
            if p_env
                .res(&sigmas, k)
                .is_ok_and(|e| e.is_finite() && e.abs() < jet.val.abs())
            {
                root = cand;
            } else {
                break;
            }
        }
        ensure(
            root > 0.0 && root.is_finite(),
            Jy3fError::CalibrationFailed {
                pillar_index: k,
                maturity: mat,
            },
        )?;
        sigmas[k] = root;
    }

    let mut j_mat = nalgebra::DMatrix::<f64>::zeros(m, m);
    let base_d: Vec<Dual<1>> = sigmas.iter().copied().map(Dual::from_value).collect();
    for col in 0..m {
        let mut seeded = base_d.clone();
        seeded[col] = Dual::variable(sigmas[col], 0);
        for row in col..m {
            let jet = d_env.res(&seeded, row)?;
            ensure(jet.all_lanes_finite(), Jy3fError::SingularJacobian)?;
            j_mat[(row, col)] = jet.d[0];
        }
    }
    let mut inv_j = nalgebra::DMatrix::<f64>::zeros(m, m);
    for col in 0..m {
        for row in col..m {
            let diag = j_mat[(row, row)];
            let scale = match p_env.quotes[row] {
                Jy3fCpiMarketQuote::Premium(q) => {
                    q.abs().max(p_env.options[row].notional()).max(1e-6)
                }
                Jy3fCpiMarketQuote::TotalVariance(v) => v.abs().max(1e-6),
            };
            let row_inf = (0..=row)
                .map(|c| j_mat[(row, c)].abs())
                .fold(0.0_f64, f64::max);
            ensure(
                diag.is_finite() && diag.abs() > 64.0 * f64::EPSILON * scale.max(row_inf),
                Jy3fError::SingularJacobian,
            )?;
            let rhs = if row == col { 1.0 } else { 0.0 }
                - (col..row)
                    .map(|p| j_mat[(row, p)] * inv_j[(p, col)])
                    .sum::<f64>();
            inv_j[(row, col)] = rhs / diag;
        }
    }
    ensure(
        inv_j.iter().all(|x| x.is_finite()),
        Jy3fError::SingularJacobian,
    )?;

    lift_multivariate_ift_knots(
        &sigmas,
        &inv_j,
        || Jy3fError::SingularJacobian,
        |sigmas_t| {
            let mut p = base.clone();
            p.sigma_cpi = Jy3fFactorVol::piecewise(step_dates.clone(), sigmas_t.to_vec());
            DatedJy3fModel::new(p)
        },
        |model_t, k| {
            let (res, scale) = match insts[k].quote {
                Jy3fCpiMarketQuote::Premium(target) => (
                    AnalyticJy3fEngine::new(model_t)
                        .price_cpi_option(&insts[k].option, history, mkt)?
                        .npv
                        - target,
                    target
                        .val()
                        .abs()
                        .max(insts[k].option.notional().val())
                        .max(1e-6),
                ),
                Jy3fCpiMarketQuote::TotalVariance(tv) => (
                    model_t.cpi_log_variance(0.0, var_times[k])? - tv,
                    tv.val().abs().max(1e-6),
                ),
            };
            Ok((res, 1e-11 * (1.0 + scale)))
        },
    )
}

/// 3F Jarrow-Yildirim [`CpiCouponPricer`] wired directly into [`DatedCpiLeg`].
///
/// Use [`Self::with_payment_date`] with `adjust_spot_payment_lag = true` to include
/// payment-lag convexity drift for standalone `SpotBase` coupon pricing; [`Self::new`]
/// assumes zero payment lag beyond the observation date.
#[derive(Clone, Debug)]
pub struct JyCpiCouponPricer<'a, T: Real = f64> {
    model: &'a DatedJy3fModel<T>,
    curve_lag_months: i32,
    payment_date: Option<Date>,
    adjust_spot_payment_lag: bool,
}

impl<'a, T: Real> JyCpiCouponPricer<'a, T> {
    pub fn new(model: &'a DatedJy3fModel<T>, curve_lag_months: i32) -> Self {
        Self {
            model,
            curve_lag_months,
            payment_date: None,
            adjust_spot_payment_lag: false,
        }
    }
    pub fn with_payment_date(
        model: &'a DatedJy3fModel<T>,
        curve_lag_months: i32,
        payment_date: Date,
        adjust_spot_payment_lag: bool,
    ) -> Self {
        Self {
            model,
            curve_lag_months,
            payment_date: Some(payment_date),
            adjust_spot_payment_lag,
        }
    }
    fn sim_time(&self, vol_date: Date) -> Result<f64, DatedCpiCouponError> {
        let mut d = vol_date.add_months(self.curve_lag_months, false);
        if let Some(pay) = self.payment_date {
            d = d.min(pay);
        }
        let t = self.model.yf(d).max(0.0);
        t.is_finite()
            .then_some(t)
            .ok_or(DatedCpiCouponError::InvalidDates)
    }
    fn pay_time(&self, fallback: f64) -> Result<f64, DatedCpiCouponError> {
        match self.payment_date {
            None => Ok(fallback),
            Some(pay) => {
                let tp = self.model.yf(pay);
                (tp.is_finite() && tp >= 0.0)
                    .then(|| tp.max(fallback))
                    .ok_or(DatedCpiCouponError::InvalidDates)
            }
        }
    }
}

impl<T: Real> CpiCouponPricer<T> for JyCpiCouponPricer<'_, T> {
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if !pos_finite(raw_forward_ratio) || !ratio_strike.all_lanes_finite() {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            if regime == ForwardCpiLifecycleRegime::Historical {
                return Ok((
                    raw_forward_ratio,
                    black_or_intrinsic(raw_forward_ratio, ratio_strike, T::zero(), is_call),
                    T::zero(),
                ));
            }
            let t_end = self.sim_time(vol_end_date)?;
            let t_pay = self.pay_time(t_end)?;
            let (adj_ratio, var) = match (regime, vol_start_date) {
                (ForwardCpiLifecycleRegime::ForwardStarting, Some(vs)) => {
                    let m = self
                        .model
                        .forward_ratio_moments(
                            self.sim_time(vs)?.min(t_end),
                            t_end,
                            t_pay,
                            T::one(),
                            raw_forward_ratio,
                        )
                        .map_err(|_| DatedCpiCouponError::InvalidValue)?;
                    (m.adjusted_forward_ratio, m.log_ratio_variance)
                }
                _ => {
                    let var = self
                        .model
                        .cpi_log_variance(0.0, t_end)
                        .map_err(|_| DatedCpiCouponError::InvalidValue)?;
                    let adj = if self.adjust_spot_payment_lag {
                        raw_forward_ratio
                            * self
                                .model
                                .cpi_payment_lag_log_drift(0.0, t_end, t_pay)
                                .map_err(|_| DatedCpiCouponError::InvalidValue)?
                                .exp()
                    } else {
                        raw_forward_ratio
                    };
                    (adj, var)
                }
            };
            let opt = black_or_intrinsic(adj_ratio, ratio_strike, var, is_call);
            all_finite(&[adj_ratio, opt, var])
                .then_some((adj_ratio, opt, var))
                .ok_or(DatedCpiCouponError::InvalidValue)
        })
    }
}

/// Terminal principal deflation floor terms for a TIPS / OATi [`DatedFlooredInflationBond`].
#[derive(Clone, Debug)]
pub struct Jy3fPrincipalFloorSpec<T: Real = f64> {
    pub start_date: Date,
    pub maturity_date: Date,
    pub payment_date: Date,
    pub accrual_clock: DayCounter,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub base: CpiCouponBase<T>,
    pub notional: T,
    pub floor_ratio: T,
}

/// Dated floored-inflation bond (TIPS / OATi) combining [`DatedCpiLeg`] (`CpiLegRedemption::Full`)
/// with a terminal principal deflation floor $N \max(K_{\text{floor}} - I(T_N)/I_{\text{base}}, 0)$.
#[derive(Clone, Debug)]
pub struct DatedFlooredInflationBond<T: Real = f64> {
    leg: DatedCpiLeg<T>,
    floor: Jy3fPrincipalFloorSpec<T>,
}

/// Decomposition satisfying `floored_bond_npv == vanilla_bond_npv + deflation_floor_npv`.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFlooredInflationBondValue<T: Real = f64> {
    pub coupon_npv: T,
    pub vanilla_principal_npv: T,
    pub vanilla_bond_npv: T,
    pub deflation_floor_npv: T,
    pub floored_bond_npv: T,
    pub principal_floor_option_rate: T,
    pub leg_value: DatedCpiLegValue<T>,
}

impl<T: Real> DatedFlooredInflationBond<T> {
    pub fn from_schedule(
        schedule: &Schedule,
        terms: DatedCpiLegTerms<'_, T>,
        principal_floor_ratio: T,
    ) -> Result<Self, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                terms.redemption == CpiLegRedemption::Full
                    && pos_finite(principal_floor_ratio)
                    && schedule.dates().len() >= 2
                    && !terms.notionals.is_empty(),
                Jy3fError::InvalidParameters,
            )?;
            let dates = schedule.dates();
            let (start_date, maturity_date) = (dates[0], *dates.last().unwrap());
            let payment_date = terms.payment.pay(maturity_date)?;
            let notional = terms
                .notionals
                .get(dates.len() - 1)
                .copied()
                .unwrap_or_else(|| *terms.notionals.last().unwrap());
            let base = match terms.base {
                CpiCouponBase::PeriodReset => CpiCouponBase::ContractBaseDate(start_date),
                x => x,
            };
            let floor = Jy3fPrincipalFloorSpec {
                start_date,
                maturity_date,
                payment_date,
                accrual_clock: terms.day_counter.clone(),
                lag_months: terms.observation_lag_months,
                interpolation: terms.interpolation,
                base,
                notional,
                floor_ratio: principal_floor_ratio,
            };
            Ok(Self {
                leg: DatedCpiLeg::from_schedule(schedule, terms)?,
                floor,
            })
        })
    }

    pub fn from_leg_and_floor(
        leg: DatedCpiLeg<T>,
        floor: Jy3fPrincipalFloorSpec<T>,
    ) -> Result<Self, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            ensure(
                floor.start_date < floor.maturity_date
                    && floor.payment_date > floor.start_date
                    && pos_finite(floor.notional)
                    && pos_finite(floor.floor_ratio),
                Jy3fError::InvalidParameters,
            )?;
            let p = leg.principal_flow().ok_or(Jy3fError::InvalidParameters)?;
            let end_obs = CpiObservation::resolve(
                floor.maturity_date,
                floor.lag_months,
                floor.interpolation,
            )?;
            let floor_start_obs = match floor.base {
                CpiCouponBase::FixedBase(b) => {
                    ensure(pos_finite(b), Jy3fError::InvalidParameters)?;
                    None
                }
                CpiCouponBase::ContractBaseDate(d) => Some(CpiObservation::resolve(
                    d,
                    floor.lag_months,
                    floor.interpolation,
                )?),
                CpiCouponBase::FixingBaseDate(d) => {
                    Some(CpiObservation::resolve(d, 0, floor.interpolation)?)
                }
                CpiCouponBase::PeriodReset => Some(CpiObservation::resolve(
                    floor.start_date,
                    floor.lag_months,
                    floor.interpolation,
                )?),
            };
            let base_ok = match (p.base, floor.base) {
                (CpiCouponBase::FixedBase(pb), CpiCouponBase::FixedBase(fb)) => {
                    (pb.val() - fb.val()).abs() <= 1e-12 * pb.val().max(1.0)
                }
                _ => p.start_obs.is_some() && p.start_obs == floor_start_obs,
            };
            ensure(
                !p.growth_only
                    && p.payment_date == floor.payment_date
                    && p.end_obs == end_obs
                    && (p.notional.val() - floor.notional.val()).abs()
                        <= 1e-12 * p.notional.val().max(1.0)
                    && base_ok
                    && end_obs.latest_month()
                        <= leg.index().availability_month(floor.payment_date)?,
                Jy3fError::InvalidParameters,
            )?;
            Ok(Self { leg, floor })
        })
    }

    pub fn leg(&self) -> &DatedCpiLeg<T> {
        &self.leg
    }
    pub fn principal_floor(&self) -> &Jy3fPrincipalFloorSpec<T> {
        &self.floor
    }
}

/// Payout structure of a [`DatedLpiSwap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatedLpiSwapKind {
    ZeroCoupon,
    PeriodicCompounded,
}

pub struct DatedLpiSwapTerms<'a, T: Real = f64> {
    pub index: MonthlyCpiIndex,
    pub side: InflationSwapSide,
    pub kind: DatedLpiSwapKind,
    pub notional: T,
    pub tenor: Period,
    pub day_counter: DayCounter,
    pub lpi_payment: SwapPayment<'a>,
    pub fixed_payment: SwapPayment<'a>,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub floor_rate: T,
    pub cap_rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedLpiPeriod {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub lpi_payment: Date,
    pub fixed_payment: Date,
    pub accrual_fraction: f64,
    pub cumulative_years: f64,
    pub start_observation: CpiObservation,
    pub end_observation: CpiObservation,
}

/// Dated Limited Price Indexation (LPI) swap on $L_k = L_{k-1}\mathrm{clamp}(I(T_k)/I(T_{k-1}), 1+f, 1+c)$.
#[derive(Clone, Debug)]
pub struct DatedLpiSwap<T: Real = f64> {
    index: MonthlyCpiIndex,
    side: InflationSwapSide,
    kind: DatedLpiSwapKind,
    notional: T,
    floor_rate: T,
    cap_rate: T,
    interpolation: CpiInterpolation,
    periods: Vec<DatedLpiPeriod>,
    total_years: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedLpiSwapValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub lpi_leg_npv: T,
    pub fair_fixed_rate: Option<T>,
    pub expected_lpi_indices: Vec<T>,
}

/// Configuration for exact 3F Gaussian transition Monte Carlo pricing via [`PhiloxRng`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jy3fMcConfig {
    pub num_paths: usize,
    pub seed: u64,
    pub antithetic: bool,
}

impl Default for Jy3fMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 16_384,
            seed: 0x4A59_3346_4C50_4901,
            antithetic: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedLpiSwapMcValue<T: Real = f64> {
    pub value: DatedLpiSwapValue<T>,
    pub npv_std_error: f64,
    pub effective_paths: usize,
}

impl<T: Real> DatedLpiSwap<T> {
    pub fn from_schedule(
        schedule: &Schedule,
        t: DatedLpiSwapTerms<'_, T>,
    ) -> Result<Self, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            let dates = schedule.dates();
            ensure(
                dates.len() >= 2
                    && pos_finite(t.notional)
                    && all_finite(&[t.floor_rate, t.cap_rate])
                    && t.floor_rate.val() > -1.0
                    && t.cap_rate.val() >= t.floor_rate.val(),
                Jy3fError::InvalidParameters,
            )?;
            let (d0, dm) = (dates[0], *dates.last().unwrap());
            let total_years = t.day_counter.year_fraction(d0, dm, None, None);
            ensure(
                total_years.is_finite() && total_years > 0.0,
                Jy3fError::InvalidParameters,
            )?;
            let refs = schedule.floating_coupon_reference_periods(t.tenor, schedule.convention)?;
            let mut periods = Vec::with_capacity(refs.len());
            let mut prev_obs =
                CpiObservation::resolve(d0, t.observation_lag_months, t.interpolation)?;
            for (w, (ra, rb)) in dates.windows(2).zip(refs) {
                let (start, end) = (w[0], w[1]);
                let (lpi_pay, fix_pay) = (t.lpi_payment.pay(end)?, t.fixed_payment.pay(end)?);
                let tau = t.day_counter.year_fraction(start, end, Some(ra), Some(rb));
                let cum_y = t.day_counter.year_fraction(d0, end, None, None);
                let end_obs =
                    CpiObservation::resolve(end, t.observation_lag_months, t.interpolation)?;
                ensure(
                    start < end
                        && lpi_pay > start
                        && fix_pay > start
                        && tau.is_finite()
                        && tau > 0.0
                        && cum_y.is_finite()
                        && cum_y > 0.0
                        && end_obs.latest_month() <= t.index.availability_month(lpi_pay)?,
                    Jy3fError::InvalidParameters,
                )?;
                periods.push(DatedLpiPeriod {
                    accrual_start: start,
                    accrual_end: end,
                    lpi_payment: lpi_pay,
                    fixed_payment: fix_pay,
                    accrual_fraction: tau,
                    cumulative_years: cum_y,
                    start_observation: prev_obs,
                    end_observation: end_obs,
                });
                prev_obs = end_obs;
            }
            Ok(Self {
                index: t.index,
                side: t.side,
                kind: t.kind,
                notional: t.notional,
                floor_rate: t.floor_rate,
                cap_rate: t.cap_rate,
                interpolation: t.interpolation,
                periods,
                total_years,
            })
        })
    }

    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn side(&self) -> InflationSwapSide {
        self.side
    }
    pub fn kind(&self) -> DatedLpiSwapKind {
        self.kind
    }
    pub fn notional(&self) -> T {
        self.notional
    }
    pub fn floor_rate(&self) -> T {
        self.floor_rate
    }
    pub fn cap_rate(&self) -> T {
        self.cap_rate
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn periods(&self) -> &[DatedLpiPeriod] {
        &self.periods
    }
    pub fn total_years(&self) -> f64 {
        self.total_years
    }

    #[inline]
    fn cap_date_for(&self, p: DatedLpiPeriod) -> Date {
        match self.kind {
            DatedLpiSwapKind::ZeroCoupon => self.periods.last().unwrap().lpi_payment,
            DatedLpiSwapKind::PeriodicCompounded => p.lpi_payment,
        }
    }
}

/// Unified analytical & exact 3F Gaussian transition MC pricing engine under [`DatedJy3fModel`].
#[derive(Clone, Copy, Debug)]
pub struct AnalyticJy3fEngine<'a, T: Real = f64> {
    model: &'a DatedJy3fModel<T>,
}

impl<'a, T: Real> AnalyticJy3fEngine<'a, T> {
    pub fn new(model: &'a DatedJy3fModel<T>) -> Self {
        Self { model }
    }
    pub fn model(&self) -> &'a DatedJy3fModel<T> {
        self.model
    }

    fn ctx<'b, D: YieldTermStructure<T> + ?Sized>(
        &'b self,
        mkt: &'b Jy3fMarket<'b, T, D>,
    ) -> Result<Ctx<'b, T, D>, Jy3fError> {
        ensure(
            mkt.as_of == self.model.reference_date()
                && mkt.zero_curve.terms().reference_date == mkt.as_of
                && mkt.dates.valid(mkt.as_of, mkt.discount.reference_date()),
            Jy3fError::InvalidDates,
        )?;
        Ok(Ctx {
            model: self.model,
            mkt,
            lag: self.model.curve_lag_months(mkt.zero_curve)?,
        })
    }

    /// Price [`DatedZciis`]: exact curve parity at zero payment lag + exact payment-lag adjustment.
    pub fn price_zciis<D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedZciis,
        inflation_payment: Date,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        fixed_rate: T,
    ) -> Result<DatedZciisValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            self.ctx(market)?
                .price_zciis(swap, inflation_payment, history, fixed_rate)
        })
    }

    /// Closed-form 3F JY pricing of [`DatedYoySwap`].
    pub fn price_yoy_swap<D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedYoySwap,
        history: YoyHistory<'_>,
        market: &Jy3fMarket<'_, T, D>,
        fixed_rate: T,
        spread: T,
    ) -> Result<DatedYoySwapValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            self.ctx(market)?
                .price_yoy_swap(swap, history, fixed_rate, spread)
        })
    }

    /// Closed-form 3F JY unit-displaced Black76 pricing of [`DatedYoyCapFloor`].
    pub fn price_yoy_capfloor<D: YieldTermStructure<T> + ?Sized>(
        &self,
        capfloor: &DatedYoyCapFloor<T>,
        history: YoyHistory<'_>,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<DatedYoyCapFloorValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| self.ctx(market)?.price_yoy_capfloor(capfloor, history))
    }

    /// Closed-form 3F JY pricing of a single [`CappedFlooredYoyCoupon`].
    pub fn price_capped_floored_yoy_coupon<D: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &CappedFlooredYoyCoupon<T>,
        index: &YoySwapIndex,
        history: YoyHistory<'_>,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<CappedFlooredYoyCouponValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            let c = self.ctx(market)?;
            c.price_yoy_coupon(&c.disc()?, coupon, index, history)
        })
    }

    /// Closed-form 3F JY pricing of [`DatedCappedFlooredYoyLeg`].
    pub fn price_capped_floored_yoy_leg<D: YieldTermStructure<T> + ?Sized>(
        &self,
        leg: &DatedCappedFlooredYoyLeg<T>,
        history: YoyHistory<'_>,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<DatedCappedFlooredYoyLegValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| self.ctx(market)?.price_yoy_leg(leg, history))
    }

    /// Price spot-base [`DatedCpiOption`] under the 3F JY model.
    pub fn price_cpi_option<D: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedCpiOption<T>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<DatedCpiOptionValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| self.ctx(market)?.price_cpi_option(option, history))
    }

    /// Price [`DatedForwardCpiCapFloor`] across `Historical`, `SpotBase`, and `ForwardStarting`.
    pub fn price_forward_cpi_option<D: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedForwardCpiCapFloor<T>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<DatedForwardCpiCapFloorValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| self.ctx(market)?.price_forward_cpi(option, history))
    }

    /// Price [`DatedCpiLeg`] using [`JyCpiCouponPricer`] with per-coupon payment-measure forwards.
    pub fn price_cpi_leg<D: YieldTermStructure<T> + ?Sized>(
        &self,
        leg: &DatedCpiLeg<T>,
        principal_payment_date: Option<Date>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<DatedCpiLegValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            self.ctx(market)?
                .price_cpi_leg(leg, principal_payment_date, history)
        })
    }

    /// Price [`DatedFlooredInflationBond`] (TIPS / OATi) with exact decomposition
    /// `floored_bond_npv == vanilla_bond_npv + deflation_floor_npv`.
    pub fn price_floored_inflation_bond<D: YieldTermStructure<T> + ?Sized>(
        &self,
        bond: &DatedFlooredInflationBond<T>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
    ) -> Result<DatedFlooredInflationBondValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| self.ctx(market)?.price_floored_bond(bond, history))
    }

    /// Analytical 3F JY collared-ratio approximation for [`DatedLpiSwap`], converging to [`DatedZciis`]
    /// in the wide-collar limit.
    pub fn price_lpi_swap_analytic<D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedLpiSwap<T>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        fixed_rate: T,
    ) -> Result<DatedLpiSwapValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            self.ctx(market)?
                .price_lpi_analytic(swap, history, fixed_rate)
        })
    }

    /// Exact 3F Gaussian transition Monte Carlo pricer for [`DatedLpiSwap`] using
    /// [`PhiloxRng`] with antithetic variates and `<T: Real>` pathwise AD support.
    pub fn price_lpi_swap_mc<D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedLpiSwap<T>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        fixed_rate: T,
        mc: Jy3fMcConfig,
    ) -> Result<DatedLpiSwapMcValue<T>, Jy3fError> {
        TapeScope::rollback_on_err(|| {
            self.ctx(market)?
                .price_lpi_mc(swap, history, fixed_rate, mc)
        })
    }
}

struct Ctx<'a, T: Real, D: YieldTermStructure<T> + ?Sized> {
    model: &'a DatedJy3fModel<T>,
    mkt: &'a Jy3fMarket<'a, T, D>,
    lag: i32,
}

impl<'a, T: Real, D: YieldTermStructure<T> + ?Sized> Ctx<'a, T, D> {
    #[inline]
    fn yf(&self, d: Date) -> f64 {
        self.model.yf(d)
    }
    #[inline]
    fn project(&self, m: Date) -> Result<T, Jy3fError> {
        project_cpi(self.mkt.zero_curve, self.mkt.seasonality, m)
    }
    #[inline]
    fn disc(&self) -> Result<CashflowDiscount<'_, T, D>, Jy3fError> {
        Ok(CashflowDiscount::new(
            self.mkt.discount,
            self.mkt.discount_clock,
            self.mkt.dates.npv_date,
        )?)
    }
    #[inline]
    fn month_time(
        &self,
        m: Date,
        idx: &MonthlyCpiIndex,
        h: &MonthlyCpiHistory,
        pay: Date,
    ) -> Result<(Date, f64), Jy3fError> {
        self.model
            .month_simulation_date_and_time(m, idx, self.mkt.as_of, h, self.lag, pay)
    }
    #[inline]
    fn obs_time(
        &self,
        obs: CpiObservation,
        idx: &MonthlyCpiIndex,
        h: &MonthlyCpiHistory,
        pay: Date,
    ) -> Result<f64, Jy3fError> {
        self.model
            .observation_model_time(obs, idx, self.mkt.as_of, h, self.lag, pay)
    }
    #[inline]
    fn cpi_fwd_pay(
        &self,
        m: Date,
        idx: &MonthlyCpiIndex,
        h: &MonthlyCpiHistory,
        pay: Date,
        t_pay: f64,
    ) -> Result<T, Jy3fError> {
        let (_, tm) = self.month_time(m, idx, h, pay)?;
        self.model
            .cpi_forward_under_payment_measure(tm, t_pay.max(tm), self.project(m)?)
    }

    fn price_zciis(
        &self,
        swap: &DatedZciis,
        pay_d: Date,
        history: &MonthlyCpiHistory,
        fixed_rate: T,
    ) -> Result<DatedZciisValue<T>, Jy3fError> {
        ensure(
            pay_d == swap.inflation_payment()
                && swap.end_observation().latest_month()
                    <= swap.index().availability_month(pay_d)?,
            Jy3fError::InvalidDates,
        )?;
        let t_pay = self.yf(pay_d);
        ensure(t_pay.is_finite(), Jy3fError::InvalidDates)?;
        swap.price_with_inflation_ratio(
            self.mkt.as_of,
            self.mkt.discount,
            self.mkt.discount_clock,
            self.mkt.dates,
            fixed_rate,
            || {
                let start_cpi = self.model.observation_forward_under_pay_measure(
                    swap.start_observation(),
                    swap.index(),
                    history,
                    self.mkt,
                    self.lag,
                    pay_d,
                )?;
                let end_cpi = self.model.observation_forward_under_pay_measure(
                    swap.end_observation(),
                    swap.index(),
                    history,
                    self.mkt,
                    self.lag,
                    pay_d,
                )?;
                let ratio = if observation_is_fixed(
                    swap.start_observation(),
                    swap.index(),
                    self.mkt.as_of,
                    history,
                )? {
                    end_cpi / start_cpi
                } else {
                    let forecast = |m: Date| self.project(m);
                    let start_raw = swap.start_observation().level(
                        swap.index(),
                        self.mkt.as_of,
                        history,
                        &forecast,
                    )?;
                    let end_raw = swap.end_observation().level(
                        swap.index(),
                        self.mkt.as_of,
                        history,
                        &forecast,
                    )?;
                    let ts =
                        self.obs_time(swap.start_observation(), swap.index(), history, pay_d)?;
                    let te = self.obs_time(swap.end_observation(), swap.index(), history, pay_d)?;
                    self.model
                        .forward_ratio_moments(ts.min(te), te, t_pay.max(te), start_raw, end_raw)?
                        .adjusted_forward_ratio
                };
                Ok((start_cpi, end_cpi, ratio))
            },
        )
    }

    fn month_yoy_moments(
        &self,
        month: Date,
        pay_d: Date,
        cpi_h: Option<&MonthlyCpiHistory>,
        idx: &MonthlyCpiIndex,
    ) -> Result<(T, T, f64, f64), Jy3fError> {
        let t_pay = self.yf(pay_d);
        ensure(t_pay.is_finite() && t_pay >= 0.0, Jy3fError::InvalidDates)?;
        let m_curr = cpi_month_start(month)?;
        let m_prev = cpi_month_offset(m_curr, -12)?;
        if cpi_h.is_none() && m_prev < self.mkt.zero_curve.terms().base_month {
            return Err(DatedYoyError::MissingCpiProjection(m_prev).into());
        }
        let resolve = |m: Date| -> Result<(T, f64), Jy3fError> {
            if let Some(h) = cpi_h
                && let Some(v) = idx.historical_level(m, self.mkt.as_of, h)?
            {
                return Ok((T::from_f64(v), 0.0));
            }
            let tm = self
                .yf(cpi_month_offset(m, self.lag)?.min(pay_d))
                .max(0.0)
                .min(t_pay);
            ensure(tm.is_finite(), Jy3fError::InvalidDates)?;
            Ok((self.project(m)?, tm))
        };
        let ((i1, t1), (i2, t2)) = (resolve(m_prev)?, resolve(m_curr)?);
        if t2 <= 0.0 {
            return Ok(((i2 - i1) / i1, T::zero(), 0.0, 0.0));
        }
        let t1_eff = t1.min(t2);
        let m = self
            .model
            .forward_ratio_moments(t1_eff, t2, t_pay, i1, i2)?;
        Ok((
            m.adjusted_forward_ratio - T::one(),
            m.log_ratio_variance,
            t1_eff,
            t2,
        ))
    }

    fn resolve_yoy_month(
        &self,
        month: Date,
        pay_d: Date,
        hist: YoyHistory<'_>,
    ) -> Result<(T, T, f64, f64), Jy3fError> {
        match hist {
            YoyHistory::Quoted(qh) => {
                if let Some(r) = qh.historical_rate(month, self.mkt.as_of)? {
                    return Ok((T::from_f64(r), T::zero(), 0.0, 0.0));
                }
                self.month_yoy_moments(month, pay_d, None, qh.index())
            }
            YoyHistory::Ratio(ch) => {
                let idx = ch.index();
                if let Some(a) = idx.historical_level(month, self.mkt.as_of, ch)? {
                    let prior = cpi_month_offset(month, -12)?;
                    let b = idx
                        .historical_level(prior, self.mkt.as_of, ch)?
                        .ok_or(DatedYoyError::Cpi(DatedCpiError::MissingFixing(prior)))?;
                    return Ok((T::from_f64((a - b) / b), T::zero(), 0.0, 0.0));
                }
                self.month_yoy_moments(month, pay_d, Some(ch), idx)
            }
        }
    }

    fn yoy_cpi_forecast(
        &self,
        m: Date,
        pay_d: Date,
        cpi_h: Option<&MonthlyCpiHistory>,
        idx: &MonthlyCpiIndex,
    ) -> Result<T, Jy3fError> {
        match cpi_h {
            Some(h) => self.cpi_fwd_pay(m, idx, h, pay_d, self.yf(pay_d)),
            None => self.project(m),
        }
    }

    fn resolve_yoy_obs(
        &self,
        obs: YoyObservation,
        pay_d: Date,
        hist: YoyHistory<'_>,
    ) -> Result<(T, T, f64, bool), Jy3fError> {
        let cpi_h = match hist {
            YoyHistory::Ratio(h) => Some(h),
            YoyHistory::Quoted(_) => None,
        };
        let idx = hist.index();
        let used = std::cell::Cell::new(false);
        let rate = obs.rate_with_cpi_forecast(
            self.mkt.as_of,
            hist,
            |m| {
                used.set(true);
                Ok::<T, Jy3fError>(self.month_yoy_moments(m, pay_d, cpi_h, idx)?.0)
            },
            |m| {
                used.set(true);
                self.yoy_cpi_forecast(m, pay_d, cpi_h, idx)
            },
        )?;
        if !used.get() {
            return Ok((rate, T::zero(), 0.0, true));
        }
        let m1 = obs.first_month();
        let (r1, v1, t1a, t1b) = self.resolve_yoy_month(m1, pay_d, hist)?;
        let (var, exp) = match cpi_month_offset(m1, 1)
            .ok()
            .filter(|&m2| obs.latest_month() == m2)
        {
            None => (v1, t1b),
            Some(m2) => {
                let (_, mo, day) = obs.contract_date().ymd();
                let w = f64::from(day.saturating_sub(1))
                    / f64::from(ql_time::days_in_month(obs.contract_date().year(), mo));
                let (r2, v2, t2a, t2b) = self.resolve_yoy_month(m2, pay_d, hist)?;
                let cov12 = if v1.val() <= 0.0 || v2.val() <= 0.0 {
                    T::zero()
                } else {
                    self.model.cpi_log_covariance(t1b, t2b)?
                        - self.model.cpi_log_covariance(t1b, t2a)?
                        - self.model.cpi_log_covariance(t1a, t2b)?
                        + self.model.cpi_log_covariance(t1a, t2a)?
                };
                let (a, b) = ((T::one() + r1) * (1.0 - w), (T::one() + r2) * w);
                let tot = a + b;
                let num =
                    a * a * v1.exp_m1() + (a * b * 2.0) * cov12.exp_m1() + b * b * v2.exp_m1();
                let v = clamp_nonneg((num / (tot * tot)).ln_1p());
                (v, (1.0 - w) * t1b + w * t2b)
            }
        };
        Ok((rate, var, exp, false))
    }

    fn unit_yoy_opt(
        fwd: T,
        var: T,
        is_fixed: bool,
        gearing: T,
        spread: T,
        strike: T,
        is_cap: bool,
    ) -> Result<T, Jy3fError> {
        if is_fixed || (var.val() == 0.0 && !var.has_nonzero_derivative_lanes()) {
            let cpn = gearing.mul_add(fwd, spread);
            return Ok((if is_cap { cpn - strike } else { strike - cpn }).max_val(T::zero()));
        }
        let k_eff = check_finite((strike - spread) / gearing)?;
        let is_call = is_cap == (gearing.val() > 0.0);
        if (T::one() + k_eff).val() <= 0.0 {
            return Ok(gearing.abs() * if is_call { fwd - k_eff } else { T::zero() });
        }
        Ok(gearing.abs()
            * OptionletModel::ShiftedLognormal { shift: T::one() }.unit_price(
                fwd,
                k_eff,
                1.0,
                safe_sqrt_nonneg(var),
                is_call,
            )?)
    }

    fn price_yoy_swap(
        &self,
        swap: &DatedYoySwap,
        history: YoyHistory<'_>,
        fixed_rate: T,
        spread: T,
    ) -> Result<DatedYoySwapValue<T>, Jy3fError> {
        let cpi_h = match history {
            YoyHistory::Ratio(h) => Some(h),
            YoyHistory::Quoted(_) => None,
        };
        let idx = history.index();
        let (mut yoy_q, mut cpi_q) = (VecDeque::new(), VecDeque::new());
        for cpn in swap.yoy_leg() {
            if !self.mkt.dates.entitled(cpn.payment_date) {
                continue;
            }
            let _ = cpn.observation.rate_with_cpi_forecast(
                self.mkt.as_of,
                history,
                |m| {
                    let r = self.month_yoy_moments(m, cpn.payment_date, cpi_h, idx)?.0;
                    yoy_q.push_back((m, r));
                    Ok::<T, Jy3fError>(r)
                },
                |m| {
                    let l = self.yoy_cpi_forecast(m, cpn.payment_date, cpi_h, idx)?;
                    cpi_q.push_back((m, l));
                    Ok::<T, Jy3fError>(l)
                },
            )?;
        }
        let mut cpi_replay = |m: Date| pop_month(&mut cpi_q, m);
        swap.price(
            self.mkt.as_of,
            history,
            self.mkt.discount,
            self.mkt.discount_clock,
            self.mkt.dates,
            fixed_rate,
            spread,
            |m| pop_month(&mut yoy_q, m),
            Some(&mut cpi_replay),
        )
    }

    fn price_yoy_capfloor(
        &self,
        capfloor: &DatedYoyCapFloor<T>,
        history: YoyHistory<'_>,
    ) -> Result<DatedYoyCapFloorValue<T>, Jy3fError> {
        if !capfloor.index().accepts(history) {
            return Err(DatedYoyCapFloorError::InvalidTerms.into());
        }
        let disc = self.disc()?;
        let (mut npv, mut ya, mut proj) = (T::zero(), T::zero(), T::zero());
        let mut out = Vec::with_capacity(capfloor.optionlets().len());
        for r in capfloor.optionlets() {
            if !self.mkt.dates.entitled(r.payment_date) {
                out.push(DatedYoyOptionletValue {
                    forward: None,
                    is_fixed: false,
                    expiry: 0.0,
                    npv: T::zero(),
                });
                continue;
            }
            let scale = disc.at(r.payment_date)? * (r.accrual_fraction * r.notional);
            let (fwd, var, expiry, is_fixed) =
                self.resolve_yoy_obs(r.observation, r.payment_date, history)?;
            ya += scale;
            proj = fwd.mul_add(scale, proj);
            let unit = match r.strikes {
                DatedYoyStrike::Cap(k) => {
                    Self::unit_yoy_opt(fwd, var, is_fixed, r.gearing, r.spread, k, true)?
                }
                DatedYoyStrike::Floor(k) => {
                    Self::unit_yoy_opt(fwd, var, is_fixed, r.gearing, r.spread, k, false)?
                }
                DatedYoyStrike::Collar { cap, floor } => {
                    Self::unit_yoy_opt(fwd, var, is_fixed, r.gearing, r.spread, cap, true)?
                        - Self::unit_yoy_opt(fwd, var, is_fixed, r.gearing, r.spread, floor, false)?
                }
            };
            let pv = unit * scale;
            npv += pv;
            ensure(all_finite(&[pv, npv]), Jy3fError::InvalidParameters)?;
            out.push(DatedYoyOptionletValue {
                forward: Some(fwd),
                is_fixed,
                expiry,
                npv: pv,
            });
        }
        let atm = (ya.val() > 0.0).then(|| proj / ya);
        ensure(
            ya.all_lanes_finite() && atm.is_none_or(|v| v.all_lanes_finite()),
            Jy3fError::InvalidParameters,
        )?;
        Ok(DatedYoyCapFloorValue {
            npv,
            yoy_annuity: ya,
            atm_yoy_swap_rate: atm,
            optionlets: out,
        })
    }

    fn price_yoy_coupon(
        &self,
        disc: &CashflowDiscount<'_, T, D>,
        c: &CappedFlooredYoyCoupon<T>,
        index: &YoySwapIndex,
        history: YoyHistory<'_>,
    ) -> Result<CappedFlooredYoyCouponValue<T>, Jy3fError> {
        ensure(
            c.accrual_fraction.is_finite()
                && c.accrual_fraction > 0.0
                && pos_finite(c.notional)
                && c.gearing.all_lanes_finite()
                && c.gearing.val() != 0.0
                && c.spread.all_lanes_finite()
                && c.cap.is_none_or(|k| k.all_lanes_finite())
                && c.floor.is_none_or(|k| k.all_lanes_finite())
                && match (c.floor, c.cap) {
                    (Some(f), Some(k)) => f.val() <= k.val(),
                    _ => true,
                },
            Jy3fError::InvalidParameters,
        )?;
        if !self.mkt.dates.entitled(c.payment_date) {
            return Ok(CappedFlooredYoyCouponValue {
                index_fixing: None,
                vanilla_rate: None,
                effective_rate: None,
                is_fixed: false,
                npv: T::zero(),
            });
        }
        if !index.accepts(history) {
            return Err(DatedYoyCapFloorError::InvalidTerms.into());
        }
        let (fwd, var, _, is_fixed) =
            self.resolve_yoy_obs(c.observation, c.payment_date, history)?;
        let van = c.gearing.mul_add(fwd, c.spread);
        let flr = c.floor.map_or(Ok(T::zero()), |k| {
            Self::unit_yoy_opt(fwd, var, is_fixed, c.gearing, c.spread, k, false)
        })?;
        let cap = c.cap.map_or(Ok(T::zero()), |k| {
            Self::unit_yoy_opt(fwd, var, is_fixed, c.gearing, c.spread, k, true)
        })?;
        let eff = van + flr - cap;
        let npv = eff * (disc.at(c.payment_date)? * (c.accrual_fraction * c.notional));
        ensure(all_finite(&[van, eff, npv]), Jy3fError::InvalidParameters)?;
        Ok(CappedFlooredYoyCouponValue {
            index_fixing: Some(fwd),
            vanilla_rate: Some(van),
            effective_rate: Some(eff),
            is_fixed,
            npv,
        })
    }

    fn price_yoy_leg(
        &self,
        leg: &DatedCappedFlooredYoyLeg<T>,
        history: YoyHistory<'_>,
    ) -> Result<DatedCappedFlooredYoyLegValue<T>, Jy3fError> {
        let disc = self.disc()?;
        let (mut npv, mut van_npv) = (T::zero(), T::zero());
        let mut out = Vec::with_capacity(leg.coupons().len());
        for c in leg.coupons() {
            let v = self.price_yoy_coupon(&disc, c, leg.index(), history)?;
            if let Some(van) = v.vanilla_rate {
                van_npv += van * (disc.at(c.payment_date)? * (c.accrual_fraction * c.notional));
            }
            npv += v.npv;
            out.push(v);
        }
        ensure(all_finite(&[npv, van_npv]), Jy3fError::InvalidParameters)?;
        Ok(DatedCappedFlooredYoyLegValue {
            npv,
            vanilla_npv: van_npv,
            coupons: out,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_spot_obs(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        history: &MonthlyCpiHistory,
        pay_d: Date,
        base: T,
        gross_strike: T,
        log_strike: T,
        is_cap: bool,
    ) -> Result<(T, T, T, T), Jy3fError> {
        let t_pay = self.yf(pay_d);
        ensure(t_pay.is_finite() && t_pay >= 0.0, Jy3fError::InvalidDates)?;
        let eval_m = |m: Date| -> Result<(T, f64, T, bool), Jy3fError> {
            if let Some(h) = index.historical_level(m, self.mkt.as_of, history)? {
                return Ok((T::from_f64(h), 0.0, T::zero(), true));
            }
            let (_, tm) = self.month_time(m, index, history, pay_d)?;
            let fwd = self.model.cpi_forward_under_payment_measure(
                tm,
                t_pay.max(tm),
                self.project(m)?,
            )?;
            Ok((fwd, tm, self.model.cpi_log_variance(0.0, tm)?, false))
        };

        let (f1, t1, v1, fix1) = eval_m(obs.first_month())?;
        let Some((m2, w)) = obs.second_month() else {
            let r = f1 / base;
            return Ok((
                r,
                v1,
                black_or_intrinsic(r, gross_strike, if fix1 { T::zero() } else { v1 }, is_cap),
                f1,
            ));
        };

        let (f2, t2, v2, fix2) = eval_m(m2)?;
        let fwd_end = f1 * (1.0 - w) + f2 * w;
        let f_ratio = fwd_end / base;
        let (live1, live2) = (!fix1 && v1.val() > 0.0, !fix2 && v2.val() > 0.0);
        if !live1 && !live2 {
            return Ok((
                f_ratio,
                T::zero(),
                black_or_intrinsic(f_ratio, gross_strike, T::zero(), is_cap),
                fwd_end,
            ));
        }
        if !live1 || !live2 {
            let (fixed_p, stoch_f, v_act) = if !live1 {
                ((f1 * (1.0 - w)) / base, (f2 * w) / base, v2)
            } else {
                ((f2 * w) / base, (f1 * (1.0 - w)) / base, v1)
            };
            let opt = black_or_intrinsic(stoch_f, gross_strike - fixed_p, v_act, is_cap);
            let m2_mom =
                fixed_p * fixed_p + fixed_p * stoch_f * 2.0 + stoch_f * stoch_f * v_act.exp();
            return Ok((
                f_ratio,
                clamp_nonneg((m2_mom / (f_ratio * f_ratio)).ln()),
                opt,
                fwd_end,
            ));
        }

        let vy = self.model.yoy_variance(t1.min(t2), t1.max(t2))?;
        if (t2 - t1).abs() <= 1e-15 || vy.val() <= 0.0 {
            return Ok((
                f_ratio,
                v1,
                black_or_intrinsic(f_ratio, gross_strike, v1, is_cap),
                fwd_end,
            ));
        }

        let (cov12, corr) = (
            self.model.cpi_log_covariance(t1, t2)?,
            self.model.cpi_log_correlation(t1, t2)?,
        );
        let m2_mom = (f1 * (1.0 - w)) * (f1 * (1.0 - w)) * v1.exp()
            + (f1 * f2) * (2.0 * (1.0 - w) * w) * cov12.exp()
            + (f2 * w) * (f2 * w) * v2.exp();
        let eff_var = clamp_nonneg((m2_mom / (fwd_end * fwd_end)).ln());
        if gross_strike.val() <= 0.0 {
            let opt = if is_cap {
                f_ratio - gross_strike
            } else {
                T::zero()
            };
            return Ok((f_ratio, eff_var, opt, fwd_end));
        }
        let net = log_strike.val().abs() < 0.5
            && (f1.val() - base.val()).abs() < 0.5 * base.val()
            && (f2.val() - base.val()).abs() < 0.5 * base.val();
        let law = TwoAssetLaw {
            means: [f1, f2].map(|v| if net { (v - base) / base } else { v / base }),
            annual_vols: [v1.sqrt(), v2.sqrt()],
            weights: [T::from_f64(1.0 - w), T::from_f64(w)],
            spread: T::zero(),
            expiry: 1.0,
            correlation: if corr.val().abs() >= 1.0 {
                T::from_f64(corr.val().signum())
            } else {
                corr
            },
            model: TwoAssetModel::ShiftedLognormal {
                shifts: [if net { T::one() } else { T::zero() }; 2],
            },
        };
        let p = law
            .price(
                if net {
                    log_strike.exp_m1()
                } else {
                    gross_strike
                },
                is_cap,
                false,
                TwoAssetIntegration::default(),
            )
            .map_err(DatedCpiOptionError::from)?;
        Ok((f_ratio, eff_var, p.option_rate, fwd_end))
    }

    fn price_cpi_option(
        &self,
        option: &DatedCpiOption<T>,
        history: &MonthlyCpiHistory,
    ) -> Result<DatedCpiOptionValue<T>, Jy3fError> {
        if !self.mkt.dates.entitled(option.payment()) {
            return Ok(DatedCpiOptionValue {
                projection: None,
                npv: T::zero(),
            });
        }
        let base = option.known_base(self.mkt.as_of, history)?;
        let log_k = option.annual_strike().ln_1p() * option.years();
        let gross_strike = check_pos(log_k.exp())?;
        let (_, _, option_rate, forward_cpi) = self.price_spot_obs(
            option.observation(),
            option.index(),
            history,
            option.payment(),
            base,
            gross_strike,
            log_k,
            option.is_cap(),
        )?;
        let cash = option.notional() * option_rate;
        let npv = self.disc()?.at(option.payment())? * cash;
        ensure(
            all_finite(&[base, forward_cpi, gross_strike, option_rate, cash, npv]),
            Jy3fError::InvalidParameters,
        )?;
        Ok(DatedCpiOptionValue {
            projection: Some(CpiOptionProjection {
                base,
                forward_cpi,
                gross_strike,
                option_rate,
                cash,
            }),
            npv,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_ratio_capfloor_obs(
        &self,
        index: &MonthlyCpiIndex,
        start_base: CpiForwardBase<T>,
        start_obs: Option<CpiObservation>,
        end_obs: CpiObservation,
        payment: Date,
        gross_strike: T,
        log_k: T,
        notional: T,
        is_cap: bool,
        history: &MonthlyCpiHistory,
    ) -> Result<DatedForwardCpiCapFloorValue<T>, Jy3fError> {
        let s_fixed = match (start_base, start_obs) {
            (CpiForwardBase::ExplicitBase(_), _) => true,
            (CpiForwardBase::ObservedStart, Some(obs)) => {
                observation_is_fixed(obs, index, self.mkt.as_of, history)?
            }
            _ => return Err(Jy3fError::InvalidParameters),
        };
        let e_fixed = observation_is_fixed(end_obs, index, self.mkt.as_of, history)?;
        let regime = if s_fixed && e_fixed {
            ForwardCpiLifecycleRegime::Historical
        } else if s_fixed {
            ForwardCpiLifecycleRegime::SpotBase
        } else {
            ForwardCpiLifecycleRegime::ForwardStarting
        };
        if !self.mkt.dates.entitled(payment) {
            return Ok(DatedForwardCpiCapFloorValue {
                regime,
                projection: None,
                npv: T::zero(),
            });
        }
        let t_pay = self.yf(payment);
        ensure(
            pos_finite(gross_strike) && t_pay.is_finite() && t_pay >= 0.0,
            Jy3fError::InvalidParameters,
        )?;
        let forecast = |m: Date| self.project(m);
        let start_cpi = match (start_base, start_obs) {
            (CpiForwardBase::ExplicitBase(b), _) => b,
            (CpiForwardBase::ObservedStart, Some(obs)) => {
                obs.level(index, self.mkt.as_of, history, &forecast)?
            }
            _ => unreachable!(),
        };
        let end_raw = end_obs.level(index, self.mkt.as_of, history, &forecast)?;
        let (forward_ratio, total_variance, option_rate, end_cpi) = match regime {
            ForwardCpiLifecycleRegime::Historical => {
                let r = end_raw / start_cpi;
                (
                    r,
                    T::zero(),
                    black_or_intrinsic(r, gross_strike, T::zero(), is_cap),
                    end_raw,
                )
            }
            ForwardCpiLifecycleRegime::SpotBase => self.price_spot_obs(
                end_obs,
                index,
                history,
                payment,
                start_cpi,
                gross_strike,
                log_k,
                is_cap,
            )?,
            ForwardCpiLifecycleRegime::ForwardStarting => {
                let s_obs = start_obs.ok_or(Jy3fError::InvalidDates)?;
                let ts = self.obs_time(s_obs, index, history, payment)?;
                let te = self.obs_time(end_obs, index, history, payment)?;
                let m = self.model.forward_ratio_moments(
                    ts.min(te),
                    te,
                    t_pay.max(te),
                    start_cpi,
                    end_raw,
                )?;
                let opt = black_or_intrinsic(
                    m.adjusted_forward_ratio,
                    gross_strike,
                    m.log_ratio_variance,
                    is_cap,
                );
                (m.adjusted_forward_ratio, m.log_ratio_variance, opt, end_raw)
            }
        };
        let cash = notional * option_rate;
        let npv = self.disc()?.at(payment)? * cash;
        ensure(
            all_finite(&[
                start_cpi,
                end_cpi,
                forward_ratio,
                gross_strike,
                total_variance,
                option_rate,
                cash,
                npv,
            ]),
            Jy3fError::InvalidParameters,
        )?;
        Ok(DatedForwardCpiCapFloorValue {
            regime,
            projection: Some(ForwardCpiProjection {
                start_cpi,
                end_cpi,
                forward_ratio,
                gross_strike,
                total_variance,
                option_rate,
                cash,
            }),
            npv,
        })
    }

    fn price_forward_cpi(
        &self,
        option: &DatedForwardCpiCapFloor<T>,
        history: &MonthlyCpiHistory,
    ) -> Result<DatedForwardCpiCapFloorValue<T>, Jy3fError> {
        let (gross_strike, log_k) = match option.strike() {
            CpiRatioStrike::AnnualRate(r) => {
                let lk = r.ln_1p() * option.years();
                (lk.exp(), lk)
            }
            CpiRatioStrike::DirectRatio(g) => (g, g.ln()),
        };
        self.price_ratio_capfloor_obs(
            option.index(),
            option.base(),
            option.start_observation(),
            option.end_observation(),
            option.payment(),
            gross_strike,
            log_k,
            option.notional(),
            option.is_cap(),
            history,
        )
    }

    fn expected_ratio_for_obs(
        &self,
        idx: &MonthlyCpiIndex,
        base: CpiCouponBase<T>,
        start_obs: Option<CpiObservation>,
        end_obs: CpiObservation,
        pay_d: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<T, Jy3fError> {
        let t_pay = self.yf(pay_d);
        ensure(t_pay.is_finite() && t_pay >= 0.0, Jy3fError::InvalidDates)?;
        let forecast = |m: Date| self.project(m);
        let s_fixed = match (base, start_obs) {
            (CpiCouponBase::FixedBase(_), _) => true,
            (_, Some(obs)) => observation_is_fixed(obs, idx, self.mkt.as_of, history)?,
            _ => return Err(Jy3fError::InvalidParameters),
        };
        if s_fixed {
            let base_cpi = match (base, start_obs) {
                (CpiCouponBase::FixedBase(b), _) => b,
                (_, Some(obs)) => obs.level(idx, self.mkt.as_of, history, &forecast)?,
                _ => unreachable!(),
            };
            let end_cpi = self.model.observation_forward_under_pay_measure(
                end_obs, idx, history, self.mkt, self.lag, pay_d,
            )?;
            return check_pos(end_cpi / base_cpi);
        }
        let s_obs = start_obs.ok_or(Jy3fError::InvalidDates)?;
        let start_raw = s_obs.level(idx, self.mkt.as_of, history, &forecast)?;
        let end_raw = end_obs.level(idx, self.mkt.as_of, history, &forecast)?;
        let ts = self.obs_time(s_obs, idx, history, pay_d)?;
        let te = self.obs_time(end_obs, idx, history, pay_d)?;
        check_pos(
            self.model
                .forward_ratio_moments(ts.min(te), te, t_pay.max(te), start_raw, end_raw)?
                .adjusted_forward_ratio,
        )
    }

    fn price_cpi_leg(
        &self,
        leg: &DatedCpiLeg<T>,
        principal_pay: Option<Date>,
        history: &MonthlyCpiHistory,
    ) -> Result<DatedCpiLegValue<T>, Jy3fError> {
        let idx = leg.index();
        if let (Some(pp), Some(p)) = (principal_pay, leg.principal_flow()) {
            ensure(pp == p.payment_date, Jy3fError::InvalidDates)?;
        }
        let mut uncapped_ratios = Vec::with_capacity(leg.coupons().len());
        let mut base_levels = Vec::with_capacity(leg.coupons().len());
        let forecast = |m: Date| self.project(m);
        for c in leg.coupons() {
            let u = c.underlying();
            if !u.entitled_at(self.mkt.dates) {
                uncapped_ratios.push(None);
                base_levels.push(T::one());
                continue;
            }
            let base_lvl = match (u.base(), u.start_observation()) {
                (CpiCouponBase::FixedBase(b), _) => b,
                (_, Some(obs)) => obs.level(idx, self.mkt.as_of, history, &forecast)?,
                _ => return Err(Jy3fError::InvalidParameters),
            };
            base_levels.push(base_lvl);
            if !c.is_capped() && !c.is_floored() {
                let r = self.expected_ratio_for_obs(
                    idx,
                    u.base(),
                    u.start_observation(),
                    u.end_observation(),
                    u.payment_date(),
                    history,
                )?;
                uncapped_ratios.push(Some(r));
            } else {
                uncapped_ratios.push(None);
            }
        }
        let principal_ratio_override = match leg.principal_flow() {
            Some(p) if self.mkt.dates.entitled(p.payment_date) => {
                Some(self.expected_ratio_for_obs(
                    idx,
                    p.base,
                    p.start_obs,
                    p.end_obs,
                    p.payment_date,
                    history,
                )?)
            }
            _ => None,
        };
        let coupons = leg.coupons();
        Ok(leg.price_each_with_overrides(
            self.mkt.as_of,
            history,
            self.mkt.discount,
            self.mkt.discount_clock,
            self.mkt.dates,
            |i| {
                let u = coupons[i].underlying();
                JyLegCouponPricer {
                    ctx: self,
                    index: idx,
                    history,
                    start_obs: u.start_observation(),
                    end_obs: u.end_observation(),
                    base_cpi: base_levels[i],
                    payment_date: u.payment_date(),
                }
            },
            |i| Ok(uncapped_ratios[i]),
            principal_ratio_override,
            |m| {
                self.project(m)
                    .map_err(|_| DatedCpiCouponError::InvalidValue)
            },
        )?)
    }

    fn price_floored_bond(
        &self,
        bond: &DatedFlooredInflationBond<T>,
        history: &MonthlyCpiHistory,
    ) -> Result<DatedFlooredInflationBondValue<T>, Jy3fError> {
        let f = bond.principal_floor();
        let leg_val = self.price_cpi_leg(bond.leg(), Some(f.payment_date), history)?;
        let (deflation_floor_npv, principal_floor_option_rate) =
            if !self.mkt.dates.entitled(f.payment_date) {
                (T::zero(), T::zero())
            } else {
                let (base, start_obs) = match f.base {
                    CpiCouponBase::FixedBase(b) => (CpiForwardBase::ExplicitBase(b), None),
                    CpiCouponBase::ContractBaseDate(d) => (
                        CpiForwardBase::ObservedStart,
                        Some(CpiObservation::resolve(d, f.lag_months, f.interpolation)?),
                    ),
                    CpiCouponBase::PeriodReset => (
                        CpiForwardBase::ObservedStart,
                        Some(CpiObservation::resolve(
                            f.start_date,
                            f.lag_months,
                            f.interpolation,
                        )?),
                    ),
                    CpiCouponBase::FixingBaseDate(d) => (
                        CpiForwardBase::ObservedStart,
                        Some(CpiObservation::resolve(d, 0, f.interpolation)?),
                    ),
                };
                let end_obs =
                    CpiObservation::resolve(f.maturity_date, f.lag_months, f.interpolation)?;
                let v = self.price_ratio_capfloor_obs(
                    bond.leg().index(),
                    base,
                    start_obs,
                    end_obs,
                    f.payment_date,
                    f.floor_ratio,
                    f.floor_ratio.ln(),
                    f.notional,
                    false,
                    history,
                )?;
                (v.npv, v.projection.map_or_else(T::zero, |p| p.option_rate))
            };
        let (vanilla_bond_npv, floored_bond_npv) = (leg_val.npv, leg_val.npv + deflation_floor_npv);
        ensure(
            all_finite(&[vanilla_bond_npv, deflation_floor_npv, floored_bond_npv]),
            Jy3fError::InvalidParameters,
        )?;
        Ok(DatedFlooredInflationBondValue {
            coupon_npv: leg_val.coupon_npv,
            vanilla_principal_npv: leg_val.principal_npv,
            vanilla_bond_npv,
            deflation_floor_npv,
            floored_bond_npv,
            principal_floor_option_rate,
            leg_value: leg_val,
        })
    }

    fn solve_periodic_lpi_fair_rate(
        weights: &[T],
        cum_years: &[f64],
        target: T,
    ) -> Result<Option<T>, Jy3fError> {
        let w_sum: f64 = weights.iter().map(|w| w.val()).sum();
        if weights.is_empty() || w_sum <= 0.0 || target.val() <= -w_sum + 1e-14 * (1.0 + w_sum) {
            return Ok(None);
        }
        let eval_f = |k: f64| {
            let l = k.ln_1p();
            weights
                .iter()
                .zip(cum_years)
                .map(|(w, &t)| w.val() * (l * t).exp_m1())
                .sum::<f64>()
                - target.val()
        };
        let (mut lo, mut hi) = (-0.999_999_f64, 0.10_f64);
        while eval_f(lo) > 0.0 && lo > -1.0 + 1e-14 {
            lo = 0.5 * (lo - 1.0);
        }
        while eval_f(hi) < 0.0 && hi < 100.0 {
            hi *= 2.0;
        }
        if eval_f(lo) > 0.0 || eval_f(hi) < 0.0 {
            return Ok(None);
        }
        let mut k = T::from_f64(
            brent_solve(eval_f, lo, hi, 1e-15, 200).map_err(|_| Jy3fError::InvalidParameters)?,
        );
        for _ in 0..(if T::needs_second_order() { 3 } else { 2 }) {
            let (ln1p, opk) = (k.ln_1p(), T::one() + k);
            let (mut f, mut df) = (-target, T::zero());
            for (&w, &t) in weights.iter().zip(cum_years) {
                let g = (ln1p * t).exp_m1();
                f += w * g;
                df += w * ((g + T::one()) * t / opk);
            }
            ensure(
                df.all_lanes_finite() && df.val().abs() > 1e-18,
                Jy3fError::InvalidParameters,
            )?;
            k -= f / df;
        }
        ensure(
            k.all_lanes_finite() && k.val() > -1.0,
            Jy3fError::InvalidParameters,
        )?;
        Ok(Some(k))
    }

    fn finalize_lpi(
        &self,
        swap: &DatedLpiSwap<T>,
        disc: &CashflowDiscount<'_, T, D>,
        fixed_rate: T,
        lpi_growth_pv: T,
        expected_lpi_indices: Vec<T>,
    ) -> Result<DatedLpiSwapValue<T>, Jy3fError> {
        let sign = match swap.side() {
            InflationSwapSide::PayFixed => T::one(),
            InflationSwapSide::PayInflation => -T::one(),
        };
        let lpi_leg_npv = lpi_growth_pv * (sign * swap.notional());
        let (fixed_leg_npv, fair_fixed_rate) = match swap.kind() {
            DatedLpiSwapKind::ZeroCoupon => {
                let last_p = *swap.periods().last().unwrap();
                if self.mkt.dates.entitled(last_p.fixed_payment) {
                    let df_f = disc.at(last_p.fixed_payment)?;
                    let f_npv = df_f
                        * (fixed_rate.ln_1p() * swap.total_years()).exp_m1()
                        * (-sign * swap.notional());
                    let growth = lpi_growth_pv / df_f;
                    let fair = (growth.val() > -1.0 + 1e-14)
                        .then(|| (growth.ln_1p() / swap.total_years()).exp_m1());
                    (f_npv, fair)
                } else {
                    (T::zero(), None)
                }
            }
            DatedLpiSwapKind::PeriodicCompounded => {
                let (mut fg, mut fw, mut fy) = (T::zero(), Vec::new(), Vec::new());
                for p in swap.periods() {
                    if self.mkt.dates.entitled(p.fixed_payment) {
                        let w = disc.at(p.fixed_payment)? * p.accrual_fraction;
                        fg += w * (fixed_rate.ln_1p() * p.cumulative_years).exp_m1();
                        fw.push(w);
                        fy.push(p.cumulative_years);
                    }
                }
                (
                    fg * (-sign * swap.notional()),
                    Self::solve_periodic_lpi_fair_rate(&fw, &fy, lpi_growth_pv)?,
                )
            }
        };
        let npv = lpi_leg_npv + fixed_leg_npv;
        ensure(
            all_finite(&[npv, fixed_leg_npv, lpi_leg_npv])
                && fair_fixed_rate.is_none_or(|x| x.all_lanes_finite())
                && all_finite(&expected_lpi_indices),
            Jy3fError::InvalidParameters,
        )?;
        Ok(DatedLpiSwapValue {
            npv,
            fixed_leg_npv,
            lpi_leg_npv,
            fair_fixed_rate,
            expected_lpi_indices,
        })
    }

    fn price_lpi_analytic(
        &self,
        swap: &DatedLpiSwap<T>,
        history: &MonthlyCpiHistory,
        fixed_rate: T,
    ) -> Result<DatedLpiSwapValue<T>, Jy3fError> {
        ensure(
            fixed_rate.all_lanes_finite() && fixed_rate.val() > -1.0,
            Jy3fError::InvalidParameters,
        )?;
        let disc = self.disc()?;
        let m_len = swap.periods().len();
        let (kf, kc) = (T::one() + swap.floor_rate(), T::one() + swap.cap_rate());
        let forecast = |m: Date| self.project(m);
        let (mut raw_lvls, mut obs_t) =
            (Vec::with_capacity(m_len + 1), Vec::with_capacity(m_len + 1));
        let p0 = swap.periods()[0];
        raw_lvls.push(p0.start_observation.level(
            swap.index(),
            self.mkt.as_of,
            history,
            &forecast,
        )?);
        obs_t.push(self.obs_time(
            p0.start_observation,
            swap.index(),
            history,
            swap.cap_date_for(p0),
        )?);
        for &p in swap.periods() {
            raw_lvls.push(p.end_observation.level(
                swap.index(),
                self.mkt.as_of,
                history,
                &forecast,
            )?);
            obs_t.push(self.obs_time(
                p.end_observation,
                swap.index(),
                history,
                swap.cap_date_for(p),
            )?);
        }

        let mut ratio_cov = vec![vec![T::zero(); m_len]; m_len];
        for i in 0..m_len {
            for j in (i + 1)..m_len {
                ratio_cov[i][j] = self.model.cpi_log_covariance(obs_t[i + 1], obs_t[j + 1])?
                    - self.model.cpi_log_covariance(obs_t[i + 1], obs_t[j])?
                    - self.model.cpi_log_covariance(obs_t[i], obs_t[j + 1])?
                    + self.model.cpi_log_covariance(obs_t[i], obs_t[j])?;
            }
        }

        let mut expected_lpi = Vec::with_capacity(m_len);
        for k in 0..m_len {
            let t_pay = self.yf(swap.cap_date_for(swap.periods()[k])).max(0.0);
            let (mut prod_mu, mut deltas) = (T::one(), Vec::with_capacity(k + 1));
            for j in 0..=k {
                let (t1, t2) = (obs_t[j], obs_t[j + 1].max(obs_t[j]));
                let (mu_g, delta) = if t2 <= t1 {
                    (
                        (raw_lvls[j + 1] / raw_lvls[j]).max_val(kf).min_val(kc),
                        T::zero(),
                    )
                } else {
                    let m = self.model.forward_ratio_moments(
                        t1,
                        t2,
                        t_pay.max(t2),
                        raw_lvls[j],
                        raw_lvls[j + 1],
                    )?;
                    let (f_r, var) = (m.adjusted_forward_ratio, m.log_ratio_variance);
                    let no_collar_ad =
                        !kf.has_nonzero_derivative_lanes() && !kc.has_nonzero_derivative_lanes();
                    if kc.val() == kf.val() && no_collar_ad {
                        (kf, T::zero())
                    } else if var.val() <= 0.0 {
                        let clamped = if f_r.val() < kf.val() {
                            kf
                        } else if f_r.val() > kc.val() {
                            kc
                        } else {
                            f_r
                        };
                        (clamped, T::zero())
                    } else {
                        let sd = var.sqrt();
                        let put = black76_with_difference(f_r, kf, f_r - kf, sd, T::one(), false);
                        let call = black76_with_difference(f_r, kc, f_r - kc, sd, T::one(), true);
                        let raw_mu = f_r + put - call;
                        let mu = if raw_mu.val() < kf.val() - 1e-12 * kf.val() {
                            kf
                        } else if raw_mu.val() > kc.val() + 1e-12 * kc.val() {
                            kc
                        } else {
                            raw_mu
                        };
                        let (d1f, d1c) = (
                            (f_r / kf).ln() / sd + sd * 0.5,
                            (f_r / kc).ln() / sd + sd * 0.5,
                        );
                        let raw_dd = d1f.norm_cdf() - d1c.norm_cdf();
                        let dd = if raw_dd.val() < -1e-12 {
                            T::zero()
                        } else {
                            raw_dd
                        };
                        (mu, (f_r / mu) * dd)
                    }
                };
                prod_mu *= mu_g;
                deltas.push(delta);
            }
            let mut cov_adj = T::zero();
            for i in 0..=k {
                for j in (i + 1)..=k {
                    cov_adj += deltas[i] * deltas[j] * ratio_cov[i][j];
                }
            }
            expected_lpi.push(prod_mu * cov_adj.exp());
        }

        let lpi_growth_pv = match swap.kind() {
            DatedLpiSwapKind::ZeroCoupon => {
                let p = *swap.periods().last().unwrap();
                if self.mkt.dates.entitled(p.lpi_payment) {
                    disc.at(p.lpi_payment)? * (*expected_lpi.last().unwrap() - T::one())
                } else {
                    T::zero()
                }
            }
            DatedLpiSwapKind::PeriodicCompounded => {
                let mut acc = T::zero();
                for (k, p) in swap.periods().iter().enumerate() {
                    if self.mkt.dates.entitled(p.lpi_payment) {
                        acc += disc.at(p.lpi_payment)?
                            * p.accrual_fraction
                            * (expected_lpi[k] - T::one());
                    }
                }
                acc
            }
        };
        self.finalize_lpi(swap, &disc, fixed_rate, lpi_growth_pv, expected_lpi)
    }

    fn price_lpi_mc(
        &self,
        swap: &DatedLpiSwap<T>,
        history: &MonthlyCpiHistory,
        fixed_rate: T,
        mc: Jy3fMcConfig,
    ) -> Result<DatedLpiSwapMcValue<T>, Jy3fError> {
        const MAX_MC_PATHS: usize = 4_000_000;
        ensure(
            fixed_rate.all_lanes_finite()
                && fixed_rate.val() > -1.0
                && mc.num_paths > 0
                && mc.num_paths <= MAX_MC_PATHS,
            Jy3fError::InvalidParameters,
        )?;
        let disc = self.disc()?;
        let grid = LpiMcGrid::build(self, swap, history, &disc)?;
        let (m_len, n_steps) = (swap.periods().len(), grid.transitions.len());
        let (kf, kc) = (T::one() + swap.floor_rate(), T::one() + swap.cap_rate());
        let rng = PhiloxRng::new(mc.seed);
        let n_samples = if mc.antithetic {
            mc.num_paths.div_ceil(2)
        } else {
            mc.num_paths
        };
        let effective_paths = if mc.antithetic {
            n_samples * 2
        } else {
            n_samples
        };

        let (mut sum_lpi, mut sum_gpv) = (vec![T::zero(); m_len], T::zero());
        let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);
        let (mut xb, mut yb) = (vec![T::zero(); n_steps], vec![T::zero(); n_steps]);
        let mut z_draws = vec![[0.0_f64; 3]; n_steps];
        let (mut lpi_p, mut lpi_n) = (vec![T::zero(); m_len], vec![T::zero(); m_len]);
        let sign_v = match swap.side() {
            InflationSwapSide::PayFixed => 1.0,
            InflationSwapSide::PayInflation => -1.0,
        };

        for s_idx in 0..n_samples {
            for (s, slot) in z_draws.iter_mut().enumerate() {
                let n4 = rng.normal4(s_idx as u64, s as u32);
                *slot = [n4[0], n4[1], n4[2]];
            }
            let gp = grid.run_path(
                self.model, swap, kf, kc, 1.0, &z_draws, &mut xb, &mut yb, &mut lpi_p,
            )?;
            let g = if mc.antithetic {
                let gn = grid.run_path(
                    self.model, swap, kf, kc, -1.0, &z_draws, &mut xb, &mut yb, &mut lpi_n,
                )?;
                for k in 0..m_len {
                    sum_lpi[k] += (lpi_p[k] + lpi_n[k]) * 0.5;
                }
                (gp + gn) * 0.5
            } else {
                for k in 0..m_len {
                    sum_lpi[k] += lpi_p[k];
                }
                gp
            };
            sum_gpv += g;
            let pv_v = g.val() * sign_v * swap.notional().val();
            let delta = pv_v - w_mean;
            w_mean += delta / ((s_idx + 1) as f64);
            w_m2 += delta * (pv_v - w_mean);
        }

        let inv_n = 1.0 / (n_samples as f64);
        let expected_lpi = sum_lpi.into_iter().map(|s| s * inv_n).collect();
        let value = self.finalize_lpi(swap, &disc, fixed_rate, sum_gpv * inv_n, expected_lpi)?;
        let npv_std_error = if n_samples > 1 {
            ((w_m2 / ((n_samples - 1) as f64)).max(0.0) * inv_n).sqrt()
        } else {
            0.0
        };
        ensure(npv_std_error.is_finite(), Jy3fError::InvalidParameters)?;
        Ok(DatedLpiSwapMcValue {
            value,
            npv_std_error,
            effective_paths,
        })
    }
}

struct JyLegCouponPricer<'a, T: Real, D: YieldTermStructure<T> + ?Sized> {
    ctx: &'a Ctx<'a, T, D>,
    index: &'a MonthlyCpiIndex,
    history: &'a MonthlyCpiHistory,
    start_obs: Option<CpiObservation>,
    end_obs: CpiObservation,
    base_cpi: T,
    payment_date: Date,
}

impl<T: Real, D: YieldTermStructure<T> + ?Sized> CpiCouponPricer<T>
    for JyLegCouponPricer<'_, T, D>
{
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        _vol_start_date: Option<Date>,
        _vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if !pos_finite(raw_forward_ratio) || !ratio_strike.all_lanes_finite() {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            match regime {
                ForwardCpiLifecycleRegime::Historical => Ok((
                    raw_forward_ratio,
                    black_or_intrinsic(raw_forward_ratio, ratio_strike, T::zero(), is_call),
                    T::zero(),
                )),
                ForwardCpiLifecycleRegime::SpotBase => {
                    let log_k = if ratio_strike.val() > 0.0 {
                        ratio_strike.ln()
                    } else {
                        T::zero()
                    };
                    let (adj, var, opt, _) = self
                        .ctx
                        .price_spot_obs(
                            self.end_obs,
                            self.index,
                            self.history,
                            self.payment_date,
                            self.base_cpi,
                            ratio_strike,
                            log_k,
                            is_call,
                        )
                        .map_err(|_| DatedCpiCouponError::InvalidValue)?;
                    all_finite(&[adj, opt, var])
                        .then_some((adj, opt, var))
                        .ok_or(DatedCpiCouponError::InvalidValue)
                }
                ForwardCpiLifecycleRegime::ForwardStarting => {
                    let s_obs = self.start_obs.ok_or(DatedCpiCouponError::InvalidDates)?;
                    let ts = self
                        .ctx
                        .obs_time(s_obs, self.index, self.history, self.payment_date)
                        .map_err(|_| DatedCpiCouponError::InvalidDates)?;
                    let te = self
                        .ctx
                        .obs_time(self.end_obs, self.index, self.history, self.payment_date)
                        .map_err(|_| DatedCpiCouponError::InvalidDates)?;
                    let t_pay = self.ctx.yf(self.payment_date);
                    if !t_pay.is_finite() || t_pay < 0.0 {
                        return Err(DatedCpiCouponError::InvalidDates);
                    }
                    let m = self
                        .ctx
                        .model
                        .forward_ratio_moments(
                            ts.min(te),
                            te,
                            t_pay.max(te),
                            T::one(),
                            raw_forward_ratio,
                        )
                        .map_err(|_| DatedCpiCouponError::InvalidValue)?;
                    let opt = black_or_intrinsic(
                        m.adjusted_forward_ratio,
                        ratio_strike,
                        m.log_ratio_variance,
                        is_call,
                    );
                    all_finite(&[m.adjusted_forward_ratio, opt, m.log_ratio_variance])
                        .then_some((m.adjusted_forward_ratio, opt, m.log_ratio_variance))
                        .ok_or(DatedCpiCouponError::InvalidValue)
                }
            }
        })
    }
}

#[derive(Clone, Copy)]
enum McMonth<T> {
    Fixed(T),
    Future(T, f64, usize),
}
#[derive(Clone, Copy)]
struct McObs<T>(McMonth<T>, Option<(McMonth<T>, f64)>);

struct LpiMcGrid<T: Real> {
    obs_specs: Vec<McObs<T>>,
    transitions: Vec<Jy3fStepTransition<T>>,
    pay_times: Vec<f64>,
    pay_idx: Vec<Option<usize>>,
    lpi_dfs: Vec<T>,
    lpi_ent: Vec<bool>,
    t_measure: f64,
}

impl<T: Real> LpiMcGrid<T> {
    fn build<D: YieldTermStructure<T> + ?Sized>(
        ctx: &Ctx<'_, T, D>,
        swap: &DatedLpiSwap<T>,
        history: &MonthlyCpiHistory,
        disc: &CashflowDiscount<'_, T, D>,
    ) -> Result<Self, Jy3fError> {
        let m_len = swap.periods().len();
        let (mut pay_times, mut t_term, mut times) =
            (Vec::with_capacity(m_len), 0.0_f64, Vec::new());
        for &p in swap.periods() {
            let tp = ctx.yf(swap.cap_date_for(p)).max(0.0);
            ensure(tp.is_finite(), Jy3fError::InvalidDates)?;
            pay_times.push(tp);
            t_term = t_term.max(tp);
            if swap.kind() == DatedLpiSwapKind::PeriodicCompounded && tp > 0.0 {
                times.push(tp);
            }
        }
        let mut build_m = |m: Date, cap: Date| -> Result<McMonth<T>, Jy3fError> {
            if let Some(h) = swap.index().historical_level(m, ctx.mkt.as_of, history)? {
                return Ok(McMonth::Fixed(T::from_f64(h)));
            }
            let (_, tm) = ctx.month_time(m, swap.index(), history, cap)?;
            let i0 = ctx.project(m)?;
            if tm <= 0.0 {
                Ok(McMonth::Fixed(i0))
            } else {
                times.push(tm);
                Ok(McMonth::Future(i0, tm, 0))
            }
        };
        let mut make_obs = |obs: CpiObservation, cap: Date| -> Result<McObs<T>, Jy3fError> {
            Ok(McObs(
                build_m(obs.first_month(), cap)?,
                match obs.second_month() {
                    None => None,
                    Some((m2, w)) => Some((build_m(m2, cap)?, w)),
                },
            ))
        };

        let mut obs_specs = Vec::with_capacity(m_len + 1);
        let p0 = swap.periods()[0];
        obs_specs.push(make_obs(p0.start_observation, swap.cap_date_for(p0))?);
        for &p in swap.periods() {
            obs_specs.push(make_obs(p.end_observation, swap.cap_date_for(p))?);
        }

        times.sort_by(f64::total_cmp);
        times.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        let t_measure = times.last().copied().unwrap_or(0.0).max(t_term);
        let locate = |t: f64| {
            times
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - t).abs().total_cmp(&(*b - t).abs()))
                .map_or(0, |(i, _)| i)
        };
        for os in &mut obs_specs {
            if let McMonth::Future(_, tm, idx) = &mut os.0 {
                *idx = locate(*tm);
            }
            if let Some((McMonth::Future(_, tm, idx), _)) = &mut os.1 {
                *idx = locate(*tm);
            }
        }
        let pay_idx = if swap.kind() == DatedLpiSwapKind::PeriodicCompounded {
            pay_times
                .iter()
                .map(|&tp| (tp > 0.0 && !times.is_empty()).then(|| locate(tp)))
                .collect()
        } else {
            vec![None; m_len]
        };

        let mut transitions = Vec::with_capacity(times.len());
        let mut prev_t = 0.0;
        for &t in &times {
            transitions.push(
                ctx.model
                    .forward_measure_step_transition(prev_t, t, t_measure)?,
            );
            prev_t = t;
        }
        let (mut lpi_dfs, mut lpi_ent) = (Vec::with_capacity(m_len), Vec::with_capacity(m_len));
        for p in swap.periods() {
            let ent = ctx.mkt.dates.entitled(p.lpi_payment);
            lpi_ent.push(ent);
            lpi_dfs.push(if ent {
                disc.at(p.lpi_payment)?
            } else {
                T::zero()
            });
        }
        Ok(Self {
            obs_specs,
            transitions,
            pay_times,
            pay_idx,
            lpi_dfs,
            lpi_ent,
            t_measure,
        })
    }

    #[inline]
    fn eval_obs(os: &McObs<T>, y: &[T]) -> T {
        let em = |ms: McMonth<T>| match ms {
            McMonth::Fixed(v) => v,
            McMonth::Future(i0, _, i) => i0 * y[i].exp(),
        };
        let a = em(os.0);
        match os.1 {
            None => a,
            Some((m2, w)) => (em(m2) - a).mul_add(T::from_f64(w), a),
        }
    }

    #[inline]
    fn obs_is_stochastic(os: &McObs<T>) -> bool {
        matches!(os.0, McMonth::Future(..)) || matches!(os.1, Some((McMonth::Future(..), _)))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_path(
        &self,
        model: &DatedJy3fModel<T>,
        swap: &DatedLpiSwap<T>,
        kf: T,
        kc: T,
        z_sign: f64,
        zb: &[[f64; 3]],
        x: &mut [T],
        y: &mut [T],
        out: &mut [T],
    ) -> Result<T, Jy3fError> {
        let mut st = [T::zero(); 3];
        for (s, tr) in self.transitions.iter().enumerate() {
            st = tr.advance(
                st,
                [z_sign * zb[s][0], z_sign * zb[s][1], z_sign * zb[s][2]],
            );
            x[s] = st[0];
            y[s] = st[2];
        }
        let m_len = swap.periods().len();
        let mut is_stoch = Self::obs_is_stochastic(&self.obs_specs[0]);
        let mut prev = Self::eval_obs(&self.obs_specs[0], y);
        let (mut l_cur, mut c_cur, mut gpv) = (T::one(), T::one(), T::zero());
        for k in 0..m_len {
            is_stoch |= Self::obs_is_stochastic(&self.obs_specs[k + 1]);
            let next = Self::eval_obs(&self.obs_specs[k + 1], y);
            let ratio = next / prev;
            let collared = if ratio.val() < kf.val() {
                kf
            } else if ratio.val() > kc.val() {
                kc
            } else {
                ratio
            };
            l_cur *= collared;
            c_cur *= kf;
            prev = next;
            match swap.kind() {
                DatedLpiSwapKind::ZeroCoupon => out[k] = l_cur,
                DatedLpiSwapKind::PeriodicCompounded => {
                    // When L_k is F_0-measurable (historical), E^{Q^T}[W_k L_k] = L_k; otherwise
                    // use C_k = kf^(k+1) as an exact F_0-measurable control variate so tight-collar
                    // valuations stay continuous and variance-free while preserving W_k on AD lanes.
                    let rn = if !is_stoch {
                        T::one()
                    } else {
                        match self.pay_idx[k] {
                            None => T::one(),
                            Some(i) => model.terminal_measure_rn_weight(
                                self.pay_times[k],
                                self.t_measure,
                                x[i],
                            )?,
                        }
                    };
                    let l_adj = rn * (l_cur - c_cur) + c_cur;
                    out[k] = l_adj;
                    if self.lpi_ent[k] {
                        gpv += self.lpi_dfs[k]
                            * swap.periods()[k].accrual_fraction
                            * (l_adj - T::one());
                    }
                }
            }
        }
        if swap.kind() == DatedLpiSwapKind::ZeroCoupon && self.lpi_ent[m_len - 1] {
            gpv = self.lpi_dfs[m_len - 1] * (l_cur - T::one());
        }
        Ok(gpv)
    }
}
