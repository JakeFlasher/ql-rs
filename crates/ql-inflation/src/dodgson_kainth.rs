//! 1-Factor Dodgson-Kainth (`DK`) Linear-Gauss-Markov inflation model,
//! analytical CPI and YoY pricing engines, and sequential CPI cap/floor calibration
//! with exact multivariate IFT sensitivity lifting.

use crate::cpi_vol_surface::project_cpi_month_with_seasonality;
use crate::{
    CpiForwardBase, CpiInterpolation, CpiObservation, CpiOptionProjection, CpiRatioStrike,
    DatedCpiError, DatedCpiOption, DatedCpiOptionError, DatedCpiOptionValue,
    DatedForwardCpiCapFloor, DatedForwardCpiCapFloorValue, DatedMultiplicativeSeasonality,
    DatedSeasonalityError, DatedYoyCapFloor, DatedYoyCapFloorError, DatedYoyCapFloorValue,
    DatedYoyError, DatedYoyOptionletValue, DatedYoyStrike, DatedYoySwap, DatedYoySwapError,
    DatedYoySwapValue, ForwardCpiCapFloorError, ForwardCpiLifecycleRegime, ForwardCpiProjection,
    MonthlyCpiHistory, MonthlyCpiIndex, MonthlyZeroCurve, MonthlyZeroError, PrimalYieldCurve,
    YoyHistory, YoyObservation, cpi_month_offset, cpi_month_start, lift_multivariate_ift_knots,
    observation_is_fixed,
};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FrozenDiscount, SwapValuationDates, YieldTermStructure,
};
use ql_math::brent_solve;
use ql_math::ou_moments::{decay_moment2, decay_ratio, exponential_b, integrated_b_product};
use ql_time::{Date, DayCounter};
use ql_vol::{OptionletError, OptionletModel, black::black76_with_difference};
use std::collections::VecDeque;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DkError {
    #[error("invalid Dodgson-Kainth model parameters, step dates, or correlation")]
    InvalidParameters,
    #[error("invalid valuation, observation, or payment dates")]
    InvalidDates,
    #[error("invalid CPI calibration instrument or market quote")]
    InvalidQuote,
    #[error("prior DK step variance exceeds target variance at pillar {pillar_index} ({maturity})")]
    CalendarArbitrage { pillar_index: usize, maturity: Date },
    #[error("DK volatility calibration failed at pillar {pillar_index} ({maturity})")]
    CalibrationFailed { pillar_index: usize, maturity: Date },
    #[error("singular Jacobian during DK implicit-function sensitivity lift")]
    SingularJacobian,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Seasonality(#[from] DatedSeasonalityError),
    #[error(transparent)]
    SpotOption(#[from] DatedCpiOptionError),
    #[error(transparent)]
    ForwardOption(#[from] ForwardCpiCapFloorError),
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
}

/// Nominal 1-factor LGM / Hull-White parameterization driving the nominal rate process.
#[derive(Clone, Debug)]
pub enum DkNominalParam<T: Real = f64> {
    /// Piecewise-constant Hull-White volatility $\sigma_n(t) \ge 0$ and mean reversion $\kappa_n$,
    /// converted via $H_n(t) = \int_0^t e^{-\kappa_n u} \, du$, $\alpha_n(u) = \sigma_n(u) e^{\kappa_n u}$,
    /// $\zeta_n(t) = \int_0^t \alpha_n(u)^2 \, du$ with smooth series at $\kappa_n = 0$.
    HullWhite {
        step_dates: Vec<Date>,
        sigmas: Vec<T>,
        kappa: T,
    },
    /// Piecewise-constant LGM volatility $\alpha_n(t) \ge 0$ and decay parameter $\kappa_n$
    /// with $H_n(t) = \int_0^t e^{-\kappa_n u} \, du$ and $\zeta_n(t) = \int_0^t \alpha_n(u)^2 \, du$.
    LgmPiecewiseAlpha {
        step_dates: Vec<Date>,
        alphas: Vec<T>,
        kappa: T,
    },
    /// Explicit LGM `(H_n, zeta_n)` knot grid on `step_dates` (anchored at $H_n(0) = 0, \zeta_n(0) = 0$).
    LgmGrid {
        step_dates: Vec<Date>,
        h_knots: Vec<T>,
        zeta_knots: Vec<T>,
    },
}

impl<T: Real> DkNominalParam<T> {
    pub fn hull_white_constant(sigma: T, kappa: T) -> Self {
        Self::HullWhite {
            step_dates: Vec::new(),
            sigmas: vec![sigma],
            kappa,
        }
    }

    pub fn hull_white_piecewise(step_dates: Vec<Date>, sigmas: Vec<T>, kappa: T) -> Self {
        Self::HullWhite {
            step_dates,
            sigmas,
            kappa,
        }
    }

    fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> DkNominalParam<U> {
        match self {
            Self::HullWhite {
                step_dates,
                sigmas,
                kappa,
            } => DkNominalParam::HullWhite {
                step_dates: step_dates.clone(),
                sigmas: sigmas.iter().copied().map(&mut f).collect(),
                kappa: f(*kappa),
            },
            Self::LgmPiecewiseAlpha {
                step_dates,
                alphas,
                kappa,
            } => DkNominalParam::LgmPiecewiseAlpha {
                step_dates: step_dates.clone(),
                alphas: alphas.iter().copied().map(&mut f).collect(),
                kappa: f(*kappa),
            },
            Self::LgmGrid {
                step_dates,
                h_knots,
                zeta_knots,
            } => DkNominalParam::LgmGrid {
                step_dates: step_dates.clone(),
                h_knots: h_knots.iter().copied().map(&mut f).collect(),
                zeta_knots: zeta_knots.iter().copied().map(&mut f).collect(),
            },
        }
    }
}

#[derive(Clone, Debug)]
enum CompiledNominal<T: Real> {
    HullWhite {
        step_times: Vec<f64>,
        sigmas: Vec<T>,
        kappa: T,
    },
    LgmAlpha {
        step_times: Vec<f64>,
        alphas: Vec<T>,
        kappa: T,
    },
    LgmGrid {
        step_times: Vec<f64>,
        h_knots: Vec<T>,
        zeta_knots: Vec<T>,
        seg_alphas: Vec<T>,
        seg_h_slopes: Vec<T>,
    },
}

fn validate_step_dates(
    reference_date: Date,
    clock: &DayCounter,
    step_dates: &[Date],
) -> Result<Vec<f64>, DkError> {
    let mut times = Vec::with_capacity(step_dates.len());
    for (idx, &d) in step_dates.iter().enumerate() {
        if d <= reference_date || (idx > 0 && d <= step_dates[idx - 1]) {
            return Err(DkError::InvalidParameters);
        }
        let t = clock.year_fraction(reference_date, d, None, None);
        if !t.is_finite() || t <= 0.0 || (idx > 0 && t <= times[idx - 1]) {
            return Err(DkError::InvalidParameters);
        }
        times.push(t);
    }
    Ok(times)
}

impl<T: Real> CompiledNominal<T> {
    fn build(
        reference_date: Date,
        clock: &DayCounter,
        param: DkNominalParam<T>,
    ) -> Result<Self, DkError> {
        match param {
            DkNominalParam::HullWhite {
                step_dates,
                sigmas,
                kappa,
            } => {
                let step_times = validate_step_dates(reference_date, clock, &step_dates)?;
                if sigmas.len() != step_times.len() + 1
                    || !kappa.all_lanes_finite()
                    || sigmas
                        .iter()
                        .any(|s| !s.all_lanes_finite() || s.val() < 0.0)
                {
                    return Err(DkError::InvalidParameters);
                }
                Ok(Self::HullWhite {
                    step_times,
                    sigmas,
                    kappa,
                })
            }
            DkNominalParam::LgmPiecewiseAlpha {
                step_dates,
                alphas,
                kappa,
            } => {
                let step_times = validate_step_dates(reference_date, clock, &step_dates)?;
                if alphas.len() != step_times.len() + 1
                    || !kappa.all_lanes_finite()
                    || alphas
                        .iter()
                        .any(|a| !a.all_lanes_finite() || a.val() < 0.0)
                {
                    return Err(DkError::InvalidParameters);
                }
                Ok(Self::LgmAlpha {
                    step_times,
                    alphas,
                    kappa,
                })
            }
            DkNominalParam::LgmGrid {
                step_dates,
                h_knots,
                zeta_knots,
            } => {
                if step_dates.is_empty()
                    || h_knots.len() != step_dates.len()
                    || zeta_knots.len() != step_dates.len()
                {
                    return Err(DkError::InvalidParameters);
                }
                let step_times = validate_step_dates(reference_date, clock, &step_dates)?;
                let mut seg_alphas = Vec::with_capacity(step_times.len());
                let mut seg_h_slopes = Vec::with_capacity(step_times.len());
                let mut prev_t = 0.0;
                let mut prev_h = T::zero();
                let mut prev_z = T::zero();
                for i in 0..step_times.len() {
                    let h = h_knots[i];
                    let z = zeta_knots[i];
                    if !h.all_lanes_finite() || !z.all_lanes_finite() {
                        return Err(DkError::InvalidParameters);
                    }
                    let dt = step_times[i] - prev_t;
                    let dz = z - prev_z;
                    if dz.val() < -64.0 * f64::EPSILON {
                        return Err(DkError::InvalidParameters);
                    }
                    let alpha = if dz.val() <= 0.0 {
                        if dz.has_nonzero_derivative_lanes() {
                            return Err(DkError::InvalidParameters);
                        }
                        T::zero()
                    } else {
                        (dz / dt).sqrt()
                    };
                    let dh = (h - prev_h) / dt;
                    if !alpha.all_lanes_finite() || !dh.all_lanes_finite() || dh.val() < 0.0 {
                        return Err(DkError::InvalidParameters);
                    }
                    seg_alphas.push(alpha);
                    seg_h_slopes.push(dh);
                    prev_t = step_times[i];
                    prev_h = h;
                    prev_z = z;
                }
                Ok(Self::LgmGrid {
                    step_times,
                    h_knots,
                    zeta_knots,
                    seg_alphas,
                    seg_h_slopes,
                })
            }
        }
    }

    fn step_times(&self) -> &[f64] {
        match self {
            Self::HullWhite { step_times, .. }
            | Self::LgmAlpha { step_times, .. }
            | Self::LgmGrid { step_times, .. } => step_times,
        }
    }

    fn h(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        match self {
            Self::HullWhite { kappa, .. } | Self::LgmAlpha { kappa, .. } => {
                decay_ratio(*kappa * t) * t
            }
            Self::LgmGrid {
                step_times,
                h_knots,
                seg_h_slopes,
                ..
            } => {
                let idx = step_times.partition_point(|&ts| ts < t);
                if idx == 0 {
                    seg_h_slopes[0] * t
                } else if idx < step_times.len() {
                    h_knots[idx - 1] + seg_h_slopes[idx] * (t - step_times[idx - 1])
                } else {
                    let last = step_times.len() - 1;
                    h_knots[last] + seg_h_slopes[last] * (t - step_times[last])
                }
            }
        }
    }

    fn h_diff(&self, t1: f64, t2: f64) -> T {
        if t2 <= t1 {
            return T::zero();
        }
        match self {
            Self::HullWhite { kappa, .. } | Self::LgmAlpha { kappa, .. } => {
                let dt = t2 - t1;
                (-*kappa * t1).exp() * decay_ratio(*kappa * dt) * dt
            }
            Self::LgmGrid { .. } => self.h(t2) - self.h(t1),
        }
    }

    fn zeta(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        match self {
            Self::HullWhite {
                step_times,
                sigmas,
                kappa,
            } => {
                let mut sum = T::zero();
                let mut a = 0.0;
                for (idx, &sig) in sigmas.iter().enumerate() {
                    let b = step_times.get(idx).copied().unwrap_or(t).min(t);
                    if b > a {
                        let dt = b - a;
                        let term = sig
                            * sig
                            * (*kappa * (2.0 * a)).exp()
                            * decay_ratio(-*kappa * (2.0 * dt))
                            * dt;
                        sum += term;
                    }
                    a = b;
                    if a >= t {
                        break;
                    }
                }
                sum
            }
            Self::LgmAlpha {
                step_times, alphas, ..
            } => {
                let mut sum = T::zero();
                let mut a = 0.0;
                for (idx, &al) in alphas.iter().enumerate() {
                    let b = step_times.get(idx).copied().unwrap_or(t).min(t);
                    if b > a {
                        sum += al * al * (b - a);
                    }
                    a = b;
                    if a >= t {
                        break;
                    }
                }
                sum
            }
            Self::LgmGrid {
                step_times,
                zeta_knots,
                seg_alphas,
                ..
            } => {
                let idx = step_times.partition_point(|&ts| ts < t);
                if idx == 0 {
                    seg_alphas[0] * seg_alphas[0] * t
                } else if idx < step_times.len() {
                    zeta_knots[idx - 1]
                        + seg_alphas[idx] * seg_alphas[idx] * (t - step_times[idx - 1])
                } else {
                    let last = step_times.len() - 1;
                    zeta_knots[last] + seg_alphas[last] * seg_alphas[last] * (t - step_times[last])
                }
            }
        }
    }

    fn segment_index(&self, mid: f64) -> usize {
        match self {
            Self::HullWhite { step_times, .. } | Self::LgmAlpha { step_times, .. } => {
                step_times.partition_point(|&ts| ts <= mid)
            }
            Self::LgmGrid { step_times, .. } => step_times
                .partition_point(|&ts| ts <= mid)
                .min(step_times.len() - 1),
        }
    }

    /// Exact $\int_a^b \alpha_n(u) \, du$ on $[a, b]$ lying inside a single nominal step segment.
    fn int_alpha_n_subinterval(&self, a: f64, b: f64) -> T {
        let dt = b - a;
        if dt <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_index(0.5 * (a + b));
        match self {
            Self::HullWhite { sigmas, kappa, .. } => {
                sigmas[seg] * (*kappa * b).exp() * decay_ratio(*kappa * dt) * dt
            }
            Self::LgmAlpha { alphas, .. } => alphas[seg] * dt,
            Self::LgmGrid { seg_alphas, .. } => seg_alphas[seg] * dt,
        }
    }

    /// Exact $\int_a^b (H_I(T_{\text{target}}) - H_I(u)) \alpha_n(u) \, du$ on $[a, b]$
    /// inside a single nominal step segment ($b \le T_{\text{target}}$).
    fn int_hi_diff_alpha_n_subinterval(&self, a: f64, b: f64, t_target: f64, kappa_i: T) -> T {
        let dt = b - a;
        if dt <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_index(0.5 * (a + b));
        let exp_neg_ki_b = (-kappa_i * b).exp();
        let rem = t_target - b;
        let d_b = exp_neg_ki_b * decay_ratio(kappa_i * rem) * rem;
        match self {
            Self::HullWhite { sigmas, kappa, .. } => {
                let scale = sigmas[seg] * (*kappa * b).exp();
                let term1 = d_b * decay_ratio(*kappa * dt) * dt;
                let term2 = exp_neg_ki_b * exponential_b(*kappa, -kappa_i, dt);
                scale * (term1 + term2)
            }
            Self::LgmAlpha { alphas, .. } => {
                let term1 = d_b * dt;
                let term2 = exp_neg_ki_b * decay_moment2(-kappa_i * dt) * (dt * dt);
                alphas[seg] * (term1 + term2)
            }
            Self::LgmGrid { seg_alphas, .. } => {
                let term1 = d_b * dt;
                let term2 = exp_neg_ki_b * decay_moment2(-kappa_i * dt) * (dt * dt);
                seg_alphas[seg] * (term1 + term2)
            }
        }
    }
}

/// Parameters constructing a [`DodgsonKainthModel`].
#[derive(Clone, Debug)]
pub struct DodgsonKainthParams<T: Real = f64> {
    pub reference_date: Date,
    pub clock: DayCounter,
    pub nominal: DkNominalParam<T>,
    pub step_dates: Vec<Date>,
    pub alphas_i: Vec<T>,
    pub kappa_i: T,
    pub rho_nominal_inflation: T,
}

/// 3-variable ORE LGM/DK state $(z_I(t), y_I(t), z_n(t))$ under $\mathbb{Q}^{\text{LGM}}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DkState<T = f64> {
    pub z_i: T,
    pub y_i: T,
    pub z_n: T,
}

/// Calibration target for [`DodgsonKainthModel::calibrate_cpi_capfloors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DkCpiMarketQuote<T = f64> {
    /// Present value of the [`DatedCpiOption`] at `dates.npv_date`.
    Premium(T),
    /// Direct target total lognormal variance $V_{\text{CPI}}(0, T_{\text{obs}}) \ge 0$.
    TotalVariance(T),
}

/// Single CPI cap/floor calibration pillar `(option, market_quote)`.
#[derive(Clone, Debug)]
pub struct DkCpiCalibrationInstrument<T: Real = f64> {
    pub option: DatedCpiOption<T>,
    pub quote: DkCpiMarketQuote<T>,
}

/// 1-Factor Dodgson-Kainth (`DK`) Inflation Model matching ORE `QuantExt::InfDkParametrization`
/// and `CrossAssetAnalytics` with exact payment-lag and forward-ratio convexity adjustments.
#[derive(Clone, Debug)]
pub struct DodgsonKainthModel<T: Real = f64> {
    reference_date: Date,
    clock: DayCounter,
    nominal: CompiledNominal<T>,
    raw_nominal: DkNominalParam<T>,
    step_dates: Vec<Date>,
    step_times: Vec<f64>,
    merged_breakpoints: Vec<f64>,
    alphas_i: Vec<T>,
    kappa_i: T,
    rho_ni: T,
}

impl<T: Real> DodgsonKainthModel<T> {
    pub fn new(params: DodgsonKainthParams<T>) -> Result<Self, DkError> {
        TapeScope::rollback_on_err(|| {
            let step_times =
                validate_step_dates(params.reference_date, &params.clock, &params.step_dates)?;
            if params.alphas_i.len() != step_times.len() + 1
                || !params.kappa_i.all_lanes_finite()
                || !params.rho_nominal_inflation.all_lanes_finite()
                || params.rho_nominal_inflation.val().abs() > 1.0
                || params
                    .alphas_i
                    .iter()
                    .any(|a| !a.all_lanes_finite() || a.val() < 0.0)
            {
                return Err(DkError::InvalidParameters);
            }
            let raw_nominal = params.nominal.clone();
            let nominal =
                CompiledNominal::build(params.reference_date, &params.clock, params.nominal)?;

            let mut merged = Vec::with_capacity(step_times.len() + nominal.step_times().len());
            merged.extend_from_slice(&step_times);
            merged.extend_from_slice(nominal.step_times());
            merged.sort_by(f64::total_cmp);
            merged.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);

            Ok(Self {
                reference_date: params.reference_date,
                clock: params.clock,
                nominal,
                raw_nominal,
                step_dates: params.step_dates,
                step_times,
                merged_breakpoints: merged,
                alphas_i: params.alphas_i,
                kappa_i: params.kappa_i,
                rho_ni: params.rho_nominal_inflation,
            })
        })
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }
    pub fn clock(&self) -> &DayCounter {
        &self.clock
    }
    pub fn nominal_param(&self) -> &DkNominalParam<T> {
        &self.raw_nominal
    }
    pub fn step_dates(&self) -> &[Date] {
        &self.step_dates
    }
    pub fn step_times(&self) -> &[f64] {
        &self.step_times
    }
    pub fn alphas_i(&self) -> &[T] {
        &self.alphas_i
    }
    pub fn kappa_i(&self) -> T {
        self.kappa_i
    }
    pub fn rho_nominal_inflation(&self) -> T {
        self.rho_ni
    }

    pub fn h_n(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            Ok(self.nominal.h(t))
        })
    }

    pub fn zeta_n(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            Ok(self.nominal.zeta(t))
        })
    }

    pub fn h_i(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            Ok(self.h_i_unchecked(t))
        })
    }

    pub fn zeta_i(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            Ok(self.zeta_i_unchecked(t))
        })
    }

    #[inline]
    fn h_i_unchecked(&self, t: f64) -> T {
        if t <= 0.0 {
            T::zero()
        } else {
            decay_ratio(self.kappa_i * t) * t
        }
    }

    #[inline]
    fn h_i_diff(&self, t1: f64, t2: f64) -> T {
        if t2 <= t1 {
            T::zero()
        } else {
            let dt = t2 - t1;
            (-self.kappa_i * t1).exp() * decay_ratio(self.kappa_i * dt) * dt
        }
    }

    fn zeta_i_unchecked(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let mut sum = T::zero();
        let mut a = 0.0;
        for (idx, &al) in self.alphas_i.iter().enumerate() {
            let b = self.step_times.get(idx).copied().unwrap_or(t).min(t);
            if b > a {
                sum += al * al * (b - a);
            }
            a = b;
            if a >= t {
                break;
            }
        }
        sum
    }

    #[inline]
    fn inf_segment_index(&self, mid: f64) -> usize {
        self.step_times.partition_point(|&ts| ts <= mid)
    }

    fn for_each_subinterval(&self, t_start: f64, t_end: f64, mut f: impl FnMut(f64, f64, T)) {
        if t_end <= t_start {
            return;
        }
        let mut a = t_start;
        for &bp in &self.merged_breakpoints {
            if bp <= a {
                continue;
            }
            if bp >= t_end {
                break;
            }
            let al_i = self.alphas_i[self.inf_segment_index(0.5 * (a + bp))];
            f(a, bp, al_i);
            a = bp;
        }
        if t_end > a {
            let al_i = self.alphas_i[self.inf_segment_index(0.5 * (a + t_end))];
            f(a, t_end, al_i);
        }
    }

    /// Exact $\int_{t_1}^{t_2} (H_I(T_{\text{target}}) - H_I(u))^2 \alpha_I(u)^2 \, du$
    /// for $0 \le t_1 \le t_2 \le T_{\text{target}}$.
    fn int_hi_diff_sq_alpha_i_sq(&self, t1: f64, t2: f64, t_target: f64) -> T {
        if t2 <= t1 {
            return T::zero();
        }
        let mut sum = T::zero();
        let mut a = t1;
        for (idx, &al) in self.alphas_i.iter().enumerate() {
            let seg_end = self.step_times.get(idx).copied().unwrap_or(t2);
            if seg_end <= a {
                continue;
            }
            let b = seg_end.min(t2);
            if b > a {
                let dt = b - a;
                let exp_neg_ki_b = (-self.kappa_i * b).exp();
                let rem = t_target - b;
                let d_b = exp_neg_ki_b * decay_ratio(self.kappa_i * rem) * rem;
                let i_kernel = d_b * d_b * dt
                    + d_b * exp_neg_ki_b * decay_moment2(-self.kappa_i * dt) * (2.0 * dt * dt)
                    + exp_neg_ki_b
                        * exp_neg_ki_b
                        * integrated_b_product(-self.kappa_i, -self.kappa_i, dt);
                sum += al * al * i_kernel;
            }
            a = b;
            if a >= t2 {
                break;
            }
        }
        sum
    }

    /// Exact $\int_{t_1}^{t_2} (H_I(T_{\text{target}}) - H_I(u)) \alpha_I(u)^2 \, du$
    /// for $0 \le t_1 \le t_2 \le T_{\text{target}}$.
    fn int_hi_diff_alpha_i_sq(&self, t1: f64, t2: f64, t_target: f64) -> T {
        if t2 <= t1 {
            return T::zero();
        }
        let mut sum = T::zero();
        let mut a = t1;
        for (idx, &al) in self.alphas_i.iter().enumerate() {
            let seg_end = self.step_times.get(idx).copied().unwrap_or(t2);
            if seg_end <= a {
                continue;
            }
            let b = seg_end.min(t2);
            if b > a {
                let dt = b - a;
                let exp_neg_ki_b = (-self.kappa_i * b).exp();
                let rem = t_target - b;
                let d_b = exp_neg_ki_b * decay_ratio(self.kappa_i * rem) * rem;
                let i_kernel =
                    d_b * dt + exp_neg_ki_b * decay_moment2(-self.kappa_i * dt) * (dt * dt);
                sum += al * al * i_kernel;
            }
            a = b;
            if a >= t2 {
                break;
            }
        }
        sum
    }

    /// Exact $C_{n,I}(t_1, t_2; T_{\text{target}}) = \int_{t_1}^{t_2} (H_I(T_{\text{target}}) - H_I(u)) \alpha_n(u) \alpha_I(u) \, du$.
    fn int_hi_diff_alpha_n_alpha_i(&self, t1: f64, t2: f64, t_target: f64) -> T {
        let mut sum = T::zero();
        self.for_each_subinterval(t1, t2, |a, b, al_i| {
            let piece = self
                .nominal
                .int_hi_diff_alpha_n_subinterval(a, b, t_target, self.kappa_i);
            sum += al_i * piece;
        });
        sum
    }

    /// Exact $\int_{t_1}^{t_2} \alpha_n(u) \alpha_I(u) \, du$.
    fn int_alpha_n_alpha_i(&self, t1: f64, t2: f64) -> T {
        let mut sum = T::zero();
        self.for_each_subinterval(t1, t2, |a, b, al_i| {
            sum += al_i * self.nominal.int_alpha_n_subinterval(a, b);
        });
        sum
    }

    /// ORE `infV(t, T)` drift term:
    /// $V(t, T) = \frac{1}{2}\Sigma_I^2(t, T) - \rho_{n,I} H_n(T) C_{n,I}(t, T)$.
    fn inf_v(&self, t: f64, t_obs: f64) -> T {
        if t_obs <= t {
            return T::zero();
        }
        let var = self.int_hi_diff_sq_alpha_i_sq(t, t_obs, t_obs);
        let cross = self.int_hi_diff_alpha_n_alpha_i(t, t_obs, t_obs);
        var * 0.5 - self.rho_ni * self.nominal.h(t_obs) * cross
    }

    fn safe_std_dev_single_time(&self, t_start: f64, t_obs: f64) -> (T, T) {
        if t_obs <= t_start {
            return (T::zero(), T::zero());
        }
        let var = self.int_hi_diff_sq_alpha_i_sq(t_start, t_obs, t_obs);
        if var.val() > 0.0 {
            return (var.sqrt(), var);
        }
        // Preserve right-hand derivative wrt a single active alpha_I at alpha_I = 0.
        if self.alphas_i.len() == 1 {
            let unit_model_w = {
                let dt = t_obs - t_start;
                let exp_neg_ki_b = (-self.kappa_i * t_obs).exp();
                exp_neg_ki_b * exp_neg_ki_b * integrated_b_product(-self.kappa_i, -self.kappa_i, dt)
            };
            if unit_model_w.val() > 0.0 {
                return (self.alphas_i[0] * unit_model_w.sqrt(), var);
            }
        }
        (T::zero(), T::zero())
    }

    fn safe_std_dev_forward_ratio(&self, t_start: f64, t_end: f64, var: T) -> T {
        if t_end <= t_start {
            return T::zero();
        }
        if var.val() > 0.0 {
            return var.sqrt();
        }
        // Preserve right-hand derivative wrt a single active alpha_I at alpha_I = 0 for
        // forward-starting log-ratio variance `var = alpha_I^2 * (dh_I^2 * t_start + unit_post)`.
        if self.alphas_i.len() == 1 {
            let dh_i = self.h_i_diff(t_start, t_end);
            let dt = t_end - t_start;
            let exp_neg_ki_b = (-self.kappa_i * t_end).exp();
            let unit_post = exp_neg_ki_b
                * exp_neg_ki_b
                * integrated_b_product(-self.kappa_i, -self.kappa_i, dt);
            let unit_model_w = dh_i * dh_i * t_start + unit_post;
            if unit_model_w.val() > 0.0 {
                return self.alphas_i[0] * unit_model_w.sqrt();
            }
        }
        T::zero()
    }

    /// Conditional nominal zero-coupon bond $P_n(t, T_{\text{pay}}; z_n)$ under $\mathbb{Q}^{\text{LGM}}$.
    pub fn nominal_discount_bond<D: YieldTermStructure<T> + ?Sized>(
        &self,
        t: f64,
        t_pay: f64,
        discount: &D,
        z_n: T,
    ) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !t_pay.is_finite()
                || t < 0.0
                || t_pay < t
                || !z_n.all_lanes_finite()
            {
                return Err(DkError::InvalidDates);
            }
            if (t_pay - t).abs() <= 1e-15 {
                return Ok(T::one());
            }
            let p0_t = discount.discount_factor(t);
            let p0_pay = discount.discount_factor(t_pay);
            if !p0_t.all_lanes_finite()
                || p0_t.val() <= 0.0
                || !p0_pay.all_lanes_finite()
                || p0_pay.val() <= 0.0
            {
                return Err(DkError::InvalidDates);
            }
            let ht = self.nominal.h(t);
            let h_pay = self.nominal.h(t_pay);
            let dh = self.nominal.h_diff(t, t_pay);
            let zt = self.nominal.zeta(t);
            let bond = (p0_pay / p0_t) * (-dh * z_n - (h_pay + ht) * dh * zt * 0.5).exp();
            (bond.all_lanes_finite() && bond.val() > 0.0)
                .then_some(bond)
                .ok_or(DkError::InvalidParameters)
        })
    }

    /// LGM numeraire $N(t; z_n) = \frac{1}{P_n(0, t)} \exp(H_n(t) z_n + \frac{1}{2} H_n(t)^2 \zeta_n(t))$.
    pub fn lgm_numeraire<D: YieldTermStructure<T> + ?Sized>(
        &self,
        t: f64,
        discount: &D,
        z_n: T,
    ) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !z_n.all_lanes_finite() {
                return Err(DkError::InvalidDates);
            }
            let p0_t = discount.discount_factor(t);
            if !p0_t.all_lanes_finite() || p0_t.val() <= 0.0 {
                return Err(DkError::InvalidDates);
            }
            let ht = self.nominal.h(t);
            let zt = self.nominal.zeta(t);
            let num = (ht * z_n + ht * ht * zt * 0.5).exp() / p0_t;
            (num.all_lanes_finite() && num.val() > 0.0)
                .then_some(num)
                .ok_or(DkError::InvalidParameters)
        })
    }

    /// Lognormal variance $V_{\text{CPI}}(t, T_{\text{obs}}, T_{\text{pay}})$ of $\ln I(T_{\text{obs}})$
    /// conditional on $\mathcal{F}_t$ under the $T_{\text{pay}}$-forward nominal measure ($0 \le t \le T_{\text{obs}} \le T_{\text{pay}}$).
    pub fn cpi_variance(&self, t: f64, t_obs: f64, t_pay: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !t_obs.is_finite()
                || !t_pay.is_finite()
                || t < 0.0
                || t_obs < t
                || t_pay + 1e-12 < t_obs
            {
                return Err(DkError::InvalidDates);
            }
            Ok(self.int_hi_diff_sq_alpha_i_sq(t, t_obs, t_obs))
        })
    }

    /// Payment-lag log-drift adjustment $-\rho_{n,I} (H_n(T_{\text{pay}}) - H_n(T_{\text{obs}})) C_{n,I}(t, T_{\text{obs}})$
    /// accumulated over $[t, T_{\text{obs}}]$ when $T_{\text{pay}} \ge T_{\text{obs}}$.
    pub fn cpi_payment_lag_log_adjustment(
        &self,
        t: f64,
        t_obs: f64,
        t_pay: f64,
    ) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !t_obs.is_finite()
                || !t_pay.is_finite()
                || t < 0.0
                || t_obs < t
                || t_pay + 1e-12 < t_obs
            {
                return Err(DkError::InvalidDates);
            }
            if t_pay <= t_obs || t_obs <= t {
                return Ok(T::zero());
            }
            let dh_n = self.nominal.h_diff(t_obs, t_pay);
            let c_ni = self.int_hi_diff_alpha_n_alpha_i(t, t_obs, t_obs);
            Ok(-self.rho_ni * dh_n * c_ni)
        })
    }

    /// Unconditional expectation $\mathbb{E}_0^{T_{\text{pay}}}[I(T_{\text{obs}})]$ under the
    /// $T_{\text{pay}}$-forward measure given initial curve forward $I_0(T_{\text{obs}})$.
    pub fn cpi_forward_under_payment_measure(
        &self,
        t_obs: f64,
        t_pay: f64,
        i0_obs: T,
    ) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !i0_obs.all_lanes_finite() || i0_obs.val() <= 0.0 {
                return Err(DkError::InvalidParameters);
            }
            let log_adj = self.cpi_payment_lag_log_adjustment(0.0, t_obs, t_pay)?;
            let fwd = i0_obs * log_adj.exp();
            (fwd.all_lanes_finite() && fwd.val() > 0.0)
                .then_some(fwd)
                .ok_or(DkError::InvalidParameters)
        })
    }

    /// Conditional zero-coupon inflation index forward $I^{T_{\text{pay}}}(t, T_{\text{obs}}; z_I, y_I, z_n)$
    /// under $\mathbb{Q}^{T_{\text{pay}}}$ given full ORE DK state $(z_I(t), y_I(t), z_n(t))$.
    pub fn conditional_cpi_forward_state(
        &self,
        t: f64,
        t_obs: f64,
        t_pay: f64,
        i0_obs: T,
        state: DkState<T>,
    ) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !t_obs.is_finite()
                || !t_pay.is_finite()
                || t < 0.0
                || t_obs < t
                || t_pay + 1e-12 < t_obs
                || !i0_obs.all_lanes_finite()
                || i0_obs.val() <= 0.0
                || !state.z_i.all_lanes_finite()
                || !state.y_i.all_lanes_finite()
                || !state.z_n.all_lanes_finite()
            {
                return Err(DkError::InvalidDates);
            }
            let hi_obs = self.h_i_unchecked(t_obs);
            let x_i = hi_obs * state.z_i - state.y_i;
            let v_t = self.inf_v(t, t_obs);
            let v_0 = self.inf_v(0.0, t_obs);
            let lag_adj = self.cpi_payment_lag_log_adjustment(t, t_obs, t_pay.max(t_obs))?;
            let fwd = i0_obs * (x_i + v_t - v_0 + lag_adj).exp();
            (fwd.all_lanes_finite() && fwd.val() > 0.0)
                .then_some(fwd)
                .ok_or(DkError::InvalidParameters)
        })
    }

    /// Conditional zero-coupon inflation index forward $I(t, T_{\text{obs}}; z_I, z_n)$
    /// parameterized by two independent standard normal drivers $(z_I, z_n) \sim \mathcal{N}(0, I_2)$
    /// under $\mathbb{Q}^{\text{LGM}}$, returning `(conditional_cpi_forward_t_pay, deflated_pay_bond_ratio)`
    /// where `deflated_pay_bond_ratio` is $\frac{P_n(t, T_{\text{pay}}; z_n(t))}{N(t; z_n(t)) P_n(0, T_{\text{pay}})}$
    /// (the Radon-Nikodym density $\left.\frac{d\mathbb{Q}^{T_{\text{pay}}}}{d\mathbb{Q}^{\text{LGM}}}\right|_{\mathcal{F}_t}$).
    pub fn conditional_cpi_and_measure_density(
        &self,
        t: f64,
        t_obs: f64,
        t_pay: f64,
        i0_obs: T,
        xi_i: T,
        xi_n: T,
    ) -> Result<(T, T), DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !t_obs.is_finite()
                || !t_pay.is_finite()
                || t < 0.0
                || t_obs < t
                || t_pay + 1e-12 < t_obs
                || !i0_obs.all_lanes_finite()
                || i0_obs.val() <= 0.0
                || !xi_i.all_lanes_finite()
                || !xi_n.all_lanes_finite()
            {
                return Err(DkError::InvalidDates);
            }
            let eff_pay = t_pay.max(t_obs);
            // Variance and covariance of X_I(t; T_obs) = \int_0^t (H_I(T_obs) - H_I(u)) alpha_I(u) dW_I^LGM(u)
            // and z_n(t) = \int_0^t alpha_n(u) dW_n^LGM(u).
            let v_ii = self.int_hi_diff_sq_alpha_i_sq(0.0, t, t_obs);
            let v_nn = self.nominal.zeta(t);
            let c_in = self.rho_ni * self.int_hi_diff_alpha_n_alpha_i(0.0, t, t_obs);

            let (x_i, z_n_state) = cholesky_2d_sample(v_ii, v_nn, c_in, xi_i, xi_n);

            let v_t = self.inf_v(t, t_obs);
            let v_0 = self.inf_v(0.0, t_obs);
            let lag_rem = self.cpi_payment_lag_log_adjustment(t, t_obs, eff_pay)?;
            let cond_cpi = i0_obs * (x_i + v_t - v_0 + lag_rem).exp();

            let h_pay = self.nominal.h(eff_pay);
            let rn_density = (-h_pay * z_n_state - h_pay * h_pay * v_nn * 0.5).exp();

            if !cond_cpi.all_lanes_finite() || !rn_density.all_lanes_finite() {
                return Err(DkError::InvalidParameters);
            }
            Ok((cond_cpi, rn_density))
        })
    }

    /// Exact conditional zero-coupon inflation index forward $I^{T_{\text{pay}}}(t, T_{\text{obs}}; z_I, z_n)$
    /// evaluated directly under $\mathbb{Q}^{T_{\text{pay}}}$ from standard normal $(z_I, z_n) \sim \mathcal{N}(0, I_2)$.
    pub fn conditional_cpi_forward(
        &self,
        t: f64,
        t_obs: f64,
        t_pay: f64,
        i0_obs: T,
        z_i: T,
        z_n: T,
    ) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !t_obs.is_finite()
                || !t_pay.is_finite()
                || t < 0.0
                || t_obs < t
                || t_pay + 1e-12 < t_obs
                || !i0_obs.all_lanes_finite()
                || i0_obs.val() <= 0.0
                || !z_i.all_lanes_finite()
                || !z_n.all_lanes_finite()
            {
                return Err(DkError::InvalidDates);
            }
            let eff_pay = t_pay.max(t_obs);
            let v_ii = self.int_hi_diff_sq_alpha_i_sq(0.0, t, t_obs);
            let v_nn = self.nominal.zeta(t);
            let c_in = self.rho_ni * self.int_hi_diff_alpha_n_alpha_i(0.0, t, t_obs);
            let (x_i_zero_mean, _) = cholesky_2d_sample(v_ii, v_nn, c_in, z_i, z_n);

            let h_pay = self.nominal.h(eff_pay);
            let x_i_tpay = x_i_zero_mean - h_pay * c_in;
            let v_t = self.inf_v(t, t_obs);
            let v_0 = self.inf_v(0.0, t_obs);
            let lag_rem = self.cpi_payment_lag_log_adjustment(t, t_obs, eff_pay)?;
            let cond_cpi = i0_obs * (x_i_tpay + v_t - v_0 + lag_rem).exp();
            (cond_cpi.all_lanes_finite() && cond_cpi.val() > 0.0)
                .then_some(cond_cpi)
                .ok_or(DkError::InvalidParameters)
        })
    }

    /// Exact DK forward-ratio moments for $R = I(T_2) / I(T_1)$ ($0 \le T_1 \le T_2 \le T_{\text{pay}}$)
    /// under $\mathbb{Q}^{T_{\text{pay}}}$, returning `(adjusted_forward_ratio, log_ratio_variance, log_convexity)`.
    pub fn forward_ratio_moments(
        &self,
        t_start: f64,
        t_end: f64,
        t_pay: f64,
        i0_start: T,
        i0_end: T,
    ) -> Result<(T, T, T), DkError> {
        TapeScope::rollback_on_err(|| {
            if !t_start.is_finite()
                || !t_end.is_finite()
                || !t_pay.is_finite()
                || t_start < 0.0
                || t_end < t_start
                || t_pay + 1e-12 < t_end
                || !i0_start.all_lanes_finite()
                || i0_start.val() <= 0.0
                || !i0_end.all_lanes_finite()
                || i0_end.val() <= 0.0
            {
                return Err(DkError::InvalidDates);
            }
            let raw_ratio = i0_end / i0_start;
            if (t_end - t_start).abs() <= 1e-15 {
                return Ok((raw_ratio, T::zero(), T::zero()));
            }
            let eff_pay = t_pay.max(t_end);
            let dh_i = self.h_i_diff(t_start, t_end);
            let var_pre = dh_i * dh_i * self.zeta_i_unchecked(t_start);
            let var_post = self.int_hi_diff_sq_alpha_i_sq(t_start, t_end, t_end);
            let total_var = var_pre + var_post;

            // 1. Ratio Jensen / inter-maturity inflation convexity on [0, T_1].
            let conv_inf = if t_start > 0.0 {
                -dh_i * self.int_hi_diff_alpha_i_sq(0.0, t_start, t_start)
            } else {
                T::zero()
            };

            // 2. Nominal-inflation measure change from T_1 to T_2 on [0, T_1].
            let conv_ir_12 = if t_start > 0.0 {
                let dh_n_12 = self.nominal.h_diff(t_start, t_end);
                self.rho_ni * dh_n_12 * self.int_hi_diff_alpha_n_alpha_i(0.0, t_start, t_start)
            } else {
                T::zero()
            };

            // 3. Payment-lag measure change from T_2 to T_pay on [0, T_2].
            let conv_pay_lag = if eff_pay > t_end {
                let dh_n_pay = self.nominal.h_diff(t_end, eff_pay);
                let c_pre = if t_start > 0.0 {
                    dh_i * self.int_alpha_n_alpha_i(0.0, t_start)
                } else {
                    T::zero()
                };
                let c_post = self.int_hi_diff_alpha_n_alpha_i(t_start, t_end, t_end);
                -self.rho_ni * dh_n_pay * (c_pre + c_post)
            } else {
                T::zero()
            };

            let log_conv = conv_inf + conv_ir_12 + conv_pay_lag;
            let adj_ratio = raw_ratio * log_conv.exp();
            if ![adj_ratio, total_var, log_conv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(DkError::InvalidParameters);
            }
            Ok((adj_ratio, total_var, log_conv))
        })
    }

    /// Sample $(I(T_2)/I(T_1), \text{RN}_{T_{\text{pay}}})$ at $T_2$ under $\mathbb{Q}^{\text{LGM}}$
    /// from two independent standard normals $(z_I, z_n) \sim \mathcal{N}(0, I_2)$.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_lgm_ratio_and_measure_density(
        &self,
        t_start: f64,
        t_end: f64,
        t_pay: f64,
        i0_start: T,
        i0_end: T,
        xi_i: T,
        xi_n: T,
    ) -> Result<(T, T), DkError> {
        TapeScope::rollback_on_err(|| {
            if !t_start.is_finite()
                || !t_end.is_finite()
                || !t_pay.is_finite()
                || t_start < 0.0
                || t_end < t_start
                || t_pay + 1e-12 < t_end
                || !i0_start.all_lanes_finite()
                || i0_start.val() <= 0.0
                || !i0_end.all_lanes_finite()
                || i0_end.val() <= 0.0
            {
                return Err(DkError::InvalidDates);
            }
            let eff_pay = t_pay.max(t_end);
            let dh_i = self.h_i_diff(t_start, t_end);
            let v_ii = dh_i * dh_i * self.zeta_i_unchecked(t_start)
                + self.int_hi_diff_sq_alpha_i_sq(t_start, t_end, t_end);
            let v_nn = self.nominal.zeta(t_end);
            let c_in = self.rho_ni
                * ((if t_start > 0.0 {
                    dh_i * self.int_alpha_n_alpha_i(0.0, t_start)
                } else {
                    T::zero()
                }) + self.int_hi_diff_alpha_n_alpha_i(t_start, t_end, t_end));

            let (g_i, z_n_end) = cholesky_2d_sample(v_ii, v_nn, c_in, xi_i, xi_n);
            let v0_end = self.inf_v(0.0, t_end);
            let v0_start = self.inf_v(0.0, t_start);
            let ratio = (i0_end / i0_start) * (g_i - v0_end + v0_start).exp();

            let h_pay = self.nominal.h(eff_pay);
            let rn_density = (-h_pay * z_n_end - h_pay * h_pay * v_nn * 0.5).exp();
            Ok((ratio, rn_density))
        })
    }

    pub(crate) fn curve_lag_months(
        &self,
        zero_curve: &MonthlyZeroCurve<impl Real>,
    ) -> Result<i32, DkError> {
        let base_m = zero_curve.terms().base_month;
        let ref_m = cpi_month_start(self.reference_date)?;
        let diff = (i64::from(ref_m.year()) - i64::from(base_m.year())) * 12
            + (i64::from(ref_m.month()) - i64::from(base_m.month()));
        i32::try_from(diff).map_err(|_| DkError::InvalidDates)
    }

    pub(crate) fn observation_model_time(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        curve_lag_months: i32,
        t_pay: f64,
    ) -> Result<f64, DkError> {
        if observation_is_fixed(obs, index, as_of, history)? {
            return Ok(0.0);
        }
        let month_time = |m: Date| -> Result<f64, DkError> {
            if index.historical_level(m, as_of, history)?.is_some() {
                return Ok(0.0);
            }
            let sim_d = cpi_month_offset(m, curve_lag_months)?;
            let raw = self
                .clock
                .year_fraction(self.reference_date, sim_d, None, None)
                .max(0.0);
            if !raw.is_finite() {
                return Err(DkError::InvalidDates);
            }
            Ok(raw.min(t_pay))
        };
        let t1 = month_time(obs.first_month())?;
        match obs.second_month() {
            None => Ok(t1),
            Some((m2, w)) => {
                let t2 = month_time(m2)?;
                Ok(((1.0 - w) * t1 + w * t2).min(t_pay))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observation_forward_under_pay_measure(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        curve_lag_months: i32,
        t_pay: f64,
    ) -> Result<T, DkError> {
        let eval_month = |m: Date| -> Result<T, DkError> {
            if let Some(hist) = index.historical_level(m, as_of, history)? {
                return Ok(T::from_f64(hist));
            }
            let i0 = project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                .map_err(|_| DkError::InvalidParameters)?;
            let sim_d = cpi_month_offset(m, curve_lag_months)?;
            let t_m = self
                .clock
                .year_fraction(self.reference_date, sim_d, None, None)
                .max(0.0)
                .min(t_pay);
            self.cpi_forward_under_payment_measure(t_m, t_pay, i0)
        };
        let a = eval_month(obs.first_month())?;
        match obs.second_month() {
            None => Ok(a),
            Some((m2, w)) => {
                let b = eval_month(m2)?;
                Ok((b - a).mul_add(T::from_f64(w), a))
            }
        }
    }

    /// Sequential bootstrap of piecewise-constant $\alpha_{I,k}$ across increasing CPI
    /// cap/floor maturities, detecting calendar arbitrage and lifting `Dual`, `Dual2`,
    /// and `TapeVar` sensitivities wrt quotes, curves, and $(\kappa_I, \kappa_n, \sigma_n, \rho_{n,I})$
    /// via exact multivariate IFT.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_cpi_capfloors<D: YieldTermStructure<T> + ?Sized>(
        reference_date: Date,
        clock: DayCounter,
        nominal: DkNominalParam<T>,
        kappa_i: T,
        rho_nominal_inflation: T,
        instruments: &[DkCpiCalibrationInstrument<T>],
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<Self, DkError> {
        TapeScope::rollback_on_err(|| {
            if instruments.is_empty()
                || zero_curve.terms().reference_date != reference_date
                || !dates.valid(reference_date, discount.reference_date())
                || !kappa_i.all_lanes_finite()
                || !rho_nominal_inflation.all_lanes_finite()
                || rho_nominal_inflation.val().abs() > 1.0
            {
                return Err(DkError::InvalidParameters);
            }
            let _ = CompiledNominal::build(reference_date, &clock, nominal.clone())?;

            let base_m = zero_curve.terms().base_month;
            let ref_m = cpi_month_start(reference_date)?;
            let curve_lag_months = i32::try_from(
                (i64::from(ref_m.year()) - i64::from(base_m.year())) * 12
                    + (i64::from(ref_m.month()) - i64::from(base_m.month())),
            )
            .map_err(|_| DkError::InvalidDates)?;

            // Resolve step dates and verify strictly increasing observation horizons.
            let m_count = instruments.len();
            let mut pillar_sim_dates = Vec::with_capacity(m_count);
            let mut pillar_obs_times = Vec::with_capacity(m_count);
            let mut pillar_straddling = Vec::with_capacity(m_count);

            for (idx, inst) in instruments.iter().enumerate() {
                if !dates.entitled(inst.option.payment()) {
                    return Err(DkError::InvalidQuote);
                }
                match inst.quote {
                    DkCpiMarketQuote::Premium(q) => {
                        if !q.all_lanes_finite() || q.val() < 0.0 {
                            return Err(DkError::InvalidQuote);
                        }
                    }
                    DkCpiMarketQuote::TotalVariance(v) => {
                        if !v.all_lanes_finite() || v.val() <= 0.0 {
                            return Err(DkError::InvalidQuote);
                        }
                    }
                }
                let t_pay = clock.year_fraction(reference_date, inst.option.payment(), None, None);
                if !t_pay.is_finite() || t_pay <= 0.0 {
                    return Err(DkError::InvalidDates);
                }
                let obs = inst.option.observation();
                if observation_is_fixed(obs, inst.option.index(), reference_date, history)? {
                    return Err(DkError::InvalidQuote);
                }
                let sim_first = cpi_month_offset(obs.first_month(), curve_lag_months)?;
                let mut is_straddling = false;
                let sim_date = match obs.second_month() {
                    Some((m2, w)) if w > 0.0 => {
                        if inst
                            .option
                            .index()
                            .historical_level(obs.first_month(), reference_date, history)?
                            .is_some()
                        {
                            is_straddling = true;
                            cpi_month_offset(m2, curve_lag_months)?.min(inst.option.payment())
                        } else {
                            let sim_second = cpi_month_offset(m2, curve_lag_months)?;
                            let days_span = f64::from(sim_second - sim_first);
                            let offset_days = (w * days_span - 1e-12).ceil() as i32;
                            sim_first.add_days(offset_days).min(inst.option.payment())
                        }
                    }
                    _ => sim_first.min(inst.option.payment()),
                };
                if sim_date <= reference_date {
                    return Err(DkError::InvalidDates);
                }
                let t_obs = clock.year_fraction(reference_date, sim_date, None, None);
                if !t_obs.is_finite()
                    || t_obs <= 0.0
                    || (idx > 0
                        && (sim_date <= pillar_sim_dates[idx - 1]
                            || t_obs <= pillar_obs_times[idx - 1]))
                {
                    return Err(DkError::InvalidDates);
                }
                pillar_sim_dates.push(sim_date);
                pillar_obs_times.push(t_obs);
                pillar_straddling.push(is_straddling);
            }

            let step_dates: Vec<Date> = if m_count > 1 {
                pillar_sim_dates[..m_count - 1].to_vec()
            } else {
                Vec::new()
            };

            // Primal curves & instruments for fast f64 sequential root-finding.
            let primal_zero = MonthlyZeroCurve::new_with_seasonality(
                zero_curve.terms().clone(),
                zero_curve.dates().to_vec(),
                zero_curve.rates().iter().map(|r| r.val()).collect(),
                zero_curve.dated_seasonality().cloned(),
            )?;
            let primal_disc = PrimalYieldCurve::new(discount);
            let primal_nominal = nominal.map_scalars(|x| x.val());
            let primal_options: Vec<DatedCpiOption<f64>> = instruments
                .iter()
                .map(|inst| inst.option.map_values(|x| x.val()))
                .collect();

            let eval_primal_residual = |alphas: &[f64], k: usize| -> Result<f64, DkError> {
                let model = DodgsonKainthModel::new(DodgsonKainthParams {
                    reference_date,
                    clock: clock.clone(),
                    nominal: primal_nominal.clone(),
                    step_dates: step_dates.clone(),
                    alphas_i: alphas.to_vec(),
                    kappa_i: kappa_i.val(),
                    rho_nominal_inflation: rho_nominal_inflation.val(),
                })?;
                match instruments[k].quote {
                    DkCpiMarketQuote::Premium(target) => {
                        let eng = AnalyticDkCpiCapFloorEngine::new(&model);
                        let pv = eng
                            .price_cpi_option(
                                &primal_options[k],
                                reference_date,
                                history,
                                &primal_zero,
                                seasonality,
                                &primal_disc,
                                discount_clock,
                                dates,
                            )?
                            .npv;
                        Ok(pv - target.val())
                    }
                    DkCpiMarketQuote::TotalVariance(target_v) => {
                        let t_pay = clock.year_fraction(
                            reference_date,
                            primal_options[k].payment(),
                            None,
                            None,
                        );
                        let t_obs = if pillar_straddling[k] {
                            pillar_obs_times[k].min(t_pay)
                        } else {
                            model.observation_model_time(
                                primal_options[k].observation(),
                                primal_options[k].index(),
                                reference_date,
                                history,
                                curve_lag_months,
                                t_pay,
                            )?
                        };
                        let v = model.cpi_variance(0.0, t_obs, t_pay)?;
                        Ok(v - target_v.val())
                    }
                }
            };

            let dual_zero = MonthlyZeroCurve::new_with_seasonality(
                zero_curve.terms().clone(),
                zero_curve.dates().to_vec(),
                zero_curve
                    .rates()
                    .iter()
                    .map(|r| Dual::<1>::from_value(r.val()))
                    .collect(),
                zero_curve.dated_seasonality().cloned(),
            )?;
            let dual_disc = FrozenDiscount(&primal_disc);
            let dual_nominal = nominal.map_scalars(|x| Dual::<1>::from_value(x.val()));
            let dual_options: Vec<DatedCpiOption<Dual<1>>> = instruments
                .iter()
                .map(|inst| inst.option.map_values(|x| Dual::<1>::from_value(x.val())))
                .collect();

            let eval_dual_residual = |alphas: &[Dual<1>], k: usize| -> Result<Dual<1>, DkError> {
                let model = DodgsonKainthModel::new(DodgsonKainthParams {
                    reference_date,
                    clock: clock.clone(),
                    nominal: dual_nominal.clone(),
                    step_dates: step_dates.clone(),
                    alphas_i: alphas.to_vec(),
                    kappa_i: Dual::from_value(kappa_i.val()),
                    rho_nominal_inflation: Dual::from_value(rho_nominal_inflation.val()),
                })?;
                match instruments[k].quote {
                    DkCpiMarketQuote::Premium(target) => {
                        let eng = AnalyticDkCpiCapFloorEngine::new(&model);
                        let pv = eng
                            .price_cpi_option(
                                &dual_options[k],
                                reference_date,
                                history,
                                &dual_zero,
                                seasonality,
                                &dual_disc,
                                discount_clock,
                                dates,
                            )?
                            .npv;
                        Ok(pv - Dual::from_value(target.val()))
                    }
                    DkCpiMarketQuote::TotalVariance(target_v) => {
                        let t_pay = clock.year_fraction(
                            reference_date,
                            dual_options[k].payment(),
                            None,
                            None,
                        );
                        let t_obs = if pillar_straddling[k] {
                            pillar_obs_times[k].min(t_pay)
                        } else {
                            model.observation_model_time(
                                dual_options[k].observation(),
                                dual_options[k].index(),
                                reference_date,
                                history,
                                curve_lag_months,
                                t_pay,
                            )?
                        };
                        let v = model.cpi_variance(0.0, t_obs, t_pay)?;
                        Ok(v - Dual::from_value(target_v.val()))
                    }
                }
            };

            let mut primal_alphas = vec![0.0_f64; m_count];

            for k in 0..m_count {
                let mat_label = pillar_sim_dates[k];
                let scale = match instruments[k].quote {
                    DkCpiMarketQuote::Premium(q) => {
                        q.val().abs().max(primal_options[k].notional()).max(1e-6)
                    }
                    DkCpiMarketQuote::TotalVariance(v) => v.val().abs().max(1e-6),
                };
                let arb_tol = 256.0 * f64::EPSILON * scale;

                primal_alphas[k] = 0.0;
                let r0 = eval_primal_residual(&primal_alphas, k)?;

                let mut lo = 0.0_f64;
                if r0 > arb_tol {
                    // Check whether payment-lag drift causes a small dip before variance dominates;
                    // if residual stays strictly positive, prior step variance violates calendar monotonicity.
                    let mut found_neg = None;
                    for probe in [1e-5, 1e-4, 1e-3, 5e-3] {
                        primal_alphas[k] = probe;
                        let rp = eval_primal_residual(&primal_alphas, k)?;
                        if rp <= 0.0 {
                            found_neg = Some(probe);
                            break;
                        }
                    }
                    if let Some(p) = found_neg {
                        lo = p;
                    } else {
                        return Err(DkError::CalendarArbitrage {
                            pillar_index: k,
                            maturity: mat_label,
                        });
                    }
                } else if r0.abs() <= arb_tol {
                    return Err(DkError::CalibrationFailed {
                        pillar_index: k,
                        maturity: mat_label,
                    });
                }

                let mut hi = lo.max(0.02);
                loop {
                    primal_alphas[k] = hi;
                    let rh = eval_primal_residual(&primal_alphas, k)?;
                    if rh >= 0.0 {
                        break;
                    }
                    lo = hi;
                    hi *= 2.0;
                    if hi > 64.0 || !hi.is_finite() {
                        return Err(DkError::CalibrationFailed {
                            pillar_index: k,
                            maturity: mat_label,
                        });
                    }
                }

                let mut root = brent_solve(
                    |a| {
                        let mut trial = primal_alphas.clone();
                        trial[k] = a;
                        eval_primal_residual(&trial, k).unwrap_or(f64::NAN)
                    },
                    lo,
                    hi,
                    1e-15,
                    200,
                )
                .map_err(|_| DkError::CalibrationFailed {
                    pillar_index: k,
                    maturity: mat_label,
                })?;

                let mut dual_trial: Vec<Dual<1>> = primal_alphas
                    .iter()
                    .copied()
                    .map(Dual::from_value)
                    .collect();
                for _ in 0..4 {
                    dual_trial[k] = Dual::variable(root, 0);
                    let jet = eval_dual_residual(&dual_trial, k)?;
                    if !jet.all_lanes_finite() || jet.val == 0.0 || jet.d[0].abs() <= 1e-24 {
                        break;
                    }
                    let cand = root - jet.val / jet.d[0];
                    if !cand.is_finite() || cand <= lo || cand >= hi || cand == root {
                        break;
                    }
                    primal_alphas[k] = cand;
                    let cand_err = eval_primal_residual(&primal_alphas, k)?;
                    if cand_err.is_finite() && cand_err.abs() < jet.val.abs() {
                        root = cand;
                    } else {
                        break;
                    }
                }

                if root <= 0.0 || !root.is_finite() {
                    return Err(DkError::CalibrationFailed {
                        pillar_index: k,
                        maturity: mat_label,
                    });
                }
                primal_alphas[k] = root;
            }

            // Assemble exact lower-triangular primal Jacobian J_theta (m_count x m_count)
            // and invert via forward substitution for multivariate IFT lifting.
            let mut j_theta = nalgebra::DMatrix::<f64>::zeros(m_count, m_count);
            let base_dual_alphas: Vec<Dual<1>> = primal_alphas
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect();
            for col in 0..m_count {
                let mut seeded = base_dual_alphas.clone();
                seeded[col] = Dual::variable(primal_alphas[col], 0);
                for row in col..m_count {
                    let jet = eval_dual_residual(&seeded, row)?;
                    if !jet.all_lanes_finite() {
                        return Err(DkError::SingularJacobian);
                    }
                    j_theta[(row, col)] = jet.d[0];
                }
            }

            let mut inv_j = nalgebra::DMatrix::<f64>::zeros(m_count, m_count);
            for col in 0..m_count {
                for row in col..m_count {
                    let diag = j_theta[(row, row)];
                    if !diag.is_finite() || diag.abs() <= 1e-18 {
                        return Err(DkError::SingularJacobian);
                    }
                    let mut rhs = if row == col { 1.0 } else { 0.0 };
                    for p in col..row {
                        rhs -= j_theta[(row, p)] * inv_j[(p, col)];
                    }
                    inv_j[(row, col)] = rhs / diag;
                }
            }
            if inv_j.iter().any(|x| !x.is_finite()) {
                return Err(DkError::SingularJacobian);
            }

            lift_multivariate_ift_knots(
                &primal_alphas,
                &inv_j,
                || DkError::SingularJacobian,
                |alphas_t| {
                    DodgsonKainthModel::new(DodgsonKainthParams {
                        reference_date,
                        clock: clock.clone(),
                        nominal: nominal.clone(),
                        step_dates: step_dates.clone(),
                        alphas_i: alphas_t.to_vec(),
                        kappa_i,
                        rho_nominal_inflation,
                    })
                },
                |model_t, k| {
                    let scale = match instruments[k].quote {
                        DkCpiMarketQuote::Premium(q) => q
                            .val()
                            .abs()
                            .max(instruments[k].option.notional().val())
                            .max(1e-6),
                        DkCpiMarketQuote::TotalVariance(v) => v.val().abs().max(1e-6),
                    };
                    let tol = 1e-11 * (1.0 + scale);
                    let res = match instruments[k].quote {
                        DkCpiMarketQuote::Premium(target_pv) => {
                            let eng = AnalyticDkCpiCapFloorEngine::new(model_t);
                            let pv = eng
                                .price_cpi_option(
                                    &instruments[k].option,
                                    reference_date,
                                    history,
                                    zero_curve,
                                    seasonality,
                                    discount,
                                    discount_clock,
                                    dates,
                                )?
                                .npv;
                            pv - target_pv
                        }
                        DkCpiMarketQuote::TotalVariance(target_v) => {
                            let t_pay = clock.year_fraction(
                                reference_date,
                                instruments[k].option.payment(),
                                None,
                                None,
                            );
                            let t_obs = if pillar_straddling[k] {
                                pillar_obs_times[k].min(t_pay)
                            } else {
                                model_t.observation_model_time(
                                    instruments[k].option.observation(),
                                    instruments[k].option.index(),
                                    reference_date,
                                    history,
                                    curve_lag_months,
                                    t_pay,
                                )?
                            };
                            model_t.cpi_variance(0.0, t_obs, t_pay)? - target_v
                        }
                    };
                    Ok((res, tol))
                },
            )
        })
    }
}

fn cholesky_2d_sample<T: Real>(v_ii: T, v_nn: T, c_in: T, xi_i: T, xi_n: T) -> (T, T) {
    let z_n = if v_nn.val() > 0.0 {
        v_nn.sqrt() * xi_n
    } else {
        T::zero()
    };
    if v_ii.val() <= 0.0 {
        return (T::zero(), z_n);
    }
    if v_nn.val() <= 0.0 {
        return (v_ii.sqrt() * xi_i, z_n);
    }
    let sigma_n = v_nn.sqrt();
    let load_n = c_in / sigma_n;
    let rem_var = (v_ii - load_n * load_n).max_val(T::zero());
    let load_i = if rem_var.val() > 0.0 {
        rem_var.sqrt()
    } else {
        T::zero()
    };
    (load_n * xi_n + load_i * xi_i, z_n)
}

/// Analytical Dodgson-Kainth pricing engine for spot-base [`DatedCpiOption`]
/// and forward-starting [`DatedForwardCpiCapFloor`].
#[derive(Clone, Copy, Debug)]
pub struct AnalyticDkCpiCapFloorEngine<'a, T: Real = f64> {
    model: &'a DodgsonKainthModel<T>,
}

impl<'a, T: Real> AnalyticDkCpiCapFloorEngine<'a, T> {
    pub fn new(model: &'a DodgsonKainthModel<T>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &'a DodgsonKainthModel<T> {
        self.model
    }

    #[allow(clippy::too_many_arguments)]
    fn price_spot_base_observation_option(
        &self,
        end_obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        curve_lag: i32,
        t_pay: f64,
        base: T,
        gross_strike: T,
        is_cap: bool,
    ) -> Result<(T, T, T, T), DkError> {
        if let Some((m2, w)) = end_obs.second_month()
            && w > 0.0
            && w < 1.0
            && let Some(hist_m1) = index.historical_level(end_obs.first_month(), as_of, history)?
            && index.historical_level(m2, as_of, history)?.is_none()
        {
            // Straddling Linear observation: (1 - w) * I_hist(m1) is deterministic
            // while w * I(m2) is lognormal with full variance cpi_variance(0, t2, t_pay).
            let i0_m2 = project_cpi_month_with_seasonality(zero_curve, seasonality, m2)
                .map_err(|_| DkError::InvalidParameters)?;
            let sim_d2 = cpi_month_offset(m2, curve_lag)?;
            let t2 = self
                .model
                .clock()
                .year_fraction(self.model.reference_date(), sim_d2, None, None)
                .max(0.0)
                .min(t_pay);
            if !t2.is_finite() {
                return Err(DkError::InvalidDates);
            }
            let fwd_m2 = self
                .model
                .cpi_forward_under_payment_measure(t2, t_pay, i0_m2)?;
            let fwd_end = T::from_f64((1.0 - w) * hist_m1) + fwd_m2 * w;
            let fixed_part = T::from_f64((1.0 - w) * hist_m1) / base;
            let stochastic_fwd = (fwd_m2 * w) / base;
            let f_ratio = fixed_part + stochastic_fwd;
            let diff = f_ratio - gross_strike;
            let k_eff = gross_strike - fixed_part;
            let (std_dev, var) = self.model.safe_std_dev_single_time(0.0, t2);
            let opt = if k_eff.val() <= 0.0 {
                if is_cap { diff } else { T::zero() }
            } else {
                black76_with_difference(stochastic_fwd, k_eff, diff, std_dev, T::one(), is_cap)
            };
            return Ok((f_ratio, var, opt, fwd_end));
        }
        let fwd_end = self.model.observation_forward_under_pay_measure(
            end_obs,
            index,
            as_of,
            history,
            zero_curve,
            seasonality,
            curve_lag,
            t_pay,
        )?;
        let t_obs = self
            .model
            .observation_model_time(end_obs, index, as_of, history, curve_lag, t_pay)?;
        let (std_dev, var) = self.model.safe_std_dev_single_time(0.0, t_obs);
        let f_ratio = fwd_end / base;
        let diff = f_ratio - gross_strike;
        let opt = black76_with_difference(f_ratio, gross_strike, diff, std_dev, T::one(), is_cap);
        Ok((f_ratio, var, opt, fwd_end))
    }

    /// Closed-form Black76 pricing of a spot-base [`DatedCpiOption`] under $\mathbb{Q}^{T_{\text{pay}}}$.
    #[allow(clippy::too_many_arguments)]
    pub fn price_cpi_option<D: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedCpiOption<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedCpiOptionValue<T>, DkError> {
        TapeScope::rollback_on_err(|| {
            if as_of != self.model.reference_date()
                || zero_curve.terms().reference_date != as_of
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(DkError::InvalidDates);
            }
            if !dates.entitled(option.payment()) {
                return Ok(DatedCpiOptionValue {
                    projection: None,
                    npv: T::zero(),
                });
            }

            let base = option.known_base(as_of, history)?;
            let log_k = option.annual_strike().ln_1p() * option.years();
            let gross_strike = log_k.exp();
            if !gross_strike.all_lanes_finite() || gross_strike.val() <= 0.0 {
                return Err(DkError::InvalidParameters);
            }

            let t_pay = self
                .model
                .clock()
                .year_fraction(as_of, option.payment(), None, None);
            if !t_pay.is_finite() || t_pay <= 0.0 {
                return Err(DkError::InvalidDates);
            }

            let curve_lag = self.model.curve_lag_months(zero_curve)?;
            let end_obs = option.observation();
            let is_fixed = observation_is_fixed(end_obs, option.index(), as_of, history)?;

            let (forward_cpi, option_rate) = if is_fixed {
                let fwd: T = end_obs.level(option.index(), as_of, history, |_| {
                    Err(DkError::InvalidDates)
                })?;
                let diff = fwd / base - gross_strike;
                let opt = (if option.is_cap() { diff } else { -diff }).max_val(T::zero());
                (fwd, opt)
            } else {
                let (_, _, opt, fwd) = self.price_spot_base_observation_option(
                    end_obs,
                    option.index(),
                    as_of,
                    history,
                    zero_curve,
                    seasonality,
                    curve_lag,
                    t_pay,
                    base,
                    gross_strike,
                    option.is_cap(),
                )?;
                (fwd, opt)
            };

            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(option.payment())?;
            let cash = option.notional() * option_rate;
            let npv = df * cash;
            if ![base, forward_cpi, gross_strike, option_rate, cash, npv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(DkError::InvalidParameters);
            }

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
        })
    }

    /// Closed-form Black76 pricing of [`DatedForwardCpiCapFloor`] across `Historical`,
    /// `SpotBase`, and `ForwardStarting` ($I(T_2) / I(T_1)$ with $0 < T_1 < T_2$) regimes.
    #[allow(clippy::too_many_arguments)]
    pub fn price_forward_cpi_option<D: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedForwardCpiCapFloor<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedForwardCpiCapFloorValue<T>, DkError> {
        TapeScope::rollback_on_err(|| {
            if as_of != self.model.reference_date()
                || zero_curve.terms().reference_date != as_of
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(DkError::InvalidDates);
            }
            let regime = option.regime(as_of, history)?;
            if !dates.entitled(option.payment()) {
                return Ok(DatedForwardCpiCapFloorValue {
                    regime,
                    projection: None,
                    npv: T::zero(),
                });
            }

            let gross_strike = match option.strike() {
                CpiRatioStrike::AnnualRate(r) => (r.ln_1p() * option.years()).exp(),
                CpiRatioStrike::DirectRatio(g) => g,
            };
            if !gross_strike.all_lanes_finite() || gross_strike.val() <= 0.0 {
                return Err(DkError::InvalidParameters);
            }

            let t_pay = self
                .model
                .clock()
                .year_fraction(as_of, option.payment(), None, None);
            if !t_pay.is_finite() || t_pay <= 0.0 {
                return Err(DkError::InvalidDates);
            }

            let curve_lag = self.model.curve_lag_months(zero_curve)?;
            let forecast = |m: Date| -> Result<T, DkError> {
                project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                    .map_err(|_| DkError::InvalidParameters)
            };

            let start_cpi = match (option.base(), option.start_observation()) {
                (CpiForwardBase::ExplicitBase(b), _) => b,
                (CpiForwardBase::ObservedStart, Some(obs)) => {
                    obs.level(option.index(), as_of, history, &forecast)?
                }
                _ => unreachable!(),
            };
            let end_obs = option.end_observation();
            let end_cpi_raw = end_obs.level(option.index(), as_of, history, &forecast)?;

            let (forward_ratio, total_variance, option_rate, end_cpi_reported) = match regime {
                ForwardCpiLifecycleRegime::Historical => {
                    let r = end_cpi_raw / start_cpi;
                    let diff = r - gross_strike;
                    let opt = (if option.is_cap() { diff } else { -diff }).max_val(T::zero());
                    (r, T::zero(), opt, end_cpi_raw)
                }
                ForwardCpiLifecycleRegime::SpotBase => self.price_spot_base_observation_option(
                    end_obs,
                    option.index(),
                    as_of,
                    history,
                    zero_curve,
                    seasonality,
                    curve_lag,
                    t_pay,
                    start_cpi,
                    gross_strike,
                    option.is_cap(),
                )?,
                ForwardCpiLifecycleRegime::ForwardStarting => {
                    let start_obs = option.start_observation().ok_or(DkError::InvalidDates)?;
                    let t_start = self.model.observation_model_time(
                        start_obs,
                        option.index(),
                        as_of,
                        history,
                        curve_lag,
                        t_pay,
                    )?;
                    let t_end = self.model.observation_model_time(
                        end_obs,
                        option.index(),
                        as_of,
                        history,
                        curve_lag,
                        t_pay,
                    )?;
                    let (adj_ratio, var, _) = self.model.forward_ratio_moments(
                        t_start,
                        t_end,
                        t_pay,
                        start_cpi,
                        end_cpi_raw,
                    )?;
                    let diff = adj_ratio - gross_strike;
                    let std_dev = self.model.safe_std_dev_forward_ratio(t_start, t_end, var);
                    let opt = black76_with_difference(
                        adj_ratio,
                        gross_strike,
                        diff,
                        std_dev,
                        T::one(),
                        option.is_cap(),
                    );
                    (adj_ratio, var, opt, end_cpi_raw)
                }
            };

            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(option.payment())?;
            let cash = option.notional() * option_rate;
            let npv = df * cash;
            if ![
                start_cpi,
                end_cpi_reported,
                forward_ratio,
                gross_strike,
                total_variance,
                option_rate,
                cash,
                npv,
            ]
            .iter()
            .all(|x| x.all_lanes_finite())
            {
                return Err(DkError::InvalidParameters);
            }

            Ok(DatedForwardCpiCapFloorValue {
                regime,
                projection: Some(ForwardCpiProjection {
                    start_cpi,
                    end_cpi: end_cpi_reported,
                    forward_ratio,
                    gross_strike,
                    total_variance,
                    option_rate,
                    cash,
                }),
                npv,
            })
        })
    }
}

/// Analytical Dodgson-Kainth pricing engine for [`DatedYoyCapFloor`] and [`DatedYoySwap`]
/// incorporating exact DK YoY ratio convexity and payment-lag adjustments.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticDkYoyCapFloorEngine<'a, T: Real = f64> {
    model: &'a DodgsonKainthModel<T>,
}

impl<'a, T: Real> AnalyticDkYoyCapFloorEngine<'a, T> {
    pub fn new(model: &'a DodgsonKainthModel<T>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &'a DodgsonKainthModel<T> {
        self.model
    }

    /// Expected YoY inflation rate $\mathbb{E}^{T_{\text{pay}}}[I(m) / I(m - 12\text{m}) - 1]$
    /// and lognormal gross-ratio variance $V_{\text{ratio}}(T_1, T_2)$ for fixing month `month`.
    #[allow(clippy::too_many_arguments)]
    fn month_yoy_forward_and_variance(
        &self,
        month: Date,
        t_pay: f64,
        as_of: Date,
        cpi_history: Option<&MonthlyCpiHistory>,
        index: &MonthlyCpiIndex,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        curve_lag: i32,
    ) -> Result<(T, T, f64), DkError> {
        let m_curr = cpi_month_start(month)?;
        let m_prev = cpi_month_offset(m_curr, -12)?;

        let resolve_level_and_time = |m: Date| -> Result<(T, f64), DkError> {
            if let Some(h) = cpi_history
                && let Some(val) = index.historical_level(m, as_of, h)?
            {
                return Ok((T::from_f64(val), 0.0));
            }
            let i0 = project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                .map_err(|_| DkError::InvalidParameters)?;
            let sim_d = cpi_month_offset(m, curve_lag)?;
            let t_m = self
                .model
                .clock()
                .year_fraction(as_of, sim_d, None, None)
                .max(0.0)
                .min(t_pay);
            Ok((i0, t_m))
        };

        let (i0_prev, t1) = resolve_level_and_time(m_prev)?;
        let (i0_curr, t2) = resolve_level_and_time(m_curr)?;
        if t2 == 0.0 {
            return Ok(((i0_curr - i0_prev) / i0_prev, T::zero(), 0.0));
        }
        let (adj_ratio, var, _) = self
            .model
            .forward_ratio_moments(t1, t2, t_pay, i0_prev, i0_curr)?;
        Ok((adj_ratio - T::one(), var, t2))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_yoy_observation_dk(
        &self,
        observation: YoyObservation,
        payment_date: Date,
        as_of: Date,
        history: YoyHistory<'_>,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        curve_lag: i32,
    ) -> Result<(T, T, f64, bool), DkError> {
        let t_pay = self
            .model
            .clock()
            .year_fraction(as_of, payment_date, None, None);
        if !t_pay.is_finite() || t_pay <= 0.0 {
            return Err(DkError::InvalidDates);
        }
        let cpi_hist = match history {
            YoyHistory::Ratio(h) => Some(h),
            YoyHistory::Quoted(_) => None,
        };
        let idx = history.index();

        let used_forecast = std::cell::Cell::new(false);
        let rate = observation.rate_with_cpi_forecast(
            as_of,
            history,
            |m| {
                used_forecast.set(true);
                let (yoy_fwd, _, _) = self.month_yoy_forward_and_variance(
                    m,
                    t_pay,
                    as_of,
                    cpi_hist,
                    idx,
                    zero_curve,
                    seasonality,
                    curve_lag,
                )?;
                Ok::<T, DkError>(yoy_fwd)
            },
            |m| {
                used_forecast.set(true);
                let obs_m = CpiObservation::resolve(m, 0, CpiInterpolation::Flat)?;
                match cpi_hist {
                    Some(h) => self.model.observation_forward_under_pay_measure(
                        obs_m,
                        idx,
                        as_of,
                        h,
                        zero_curve,
                        seasonality,
                        curve_lag,
                        t_pay,
                    ),
                    None => project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                        .map_err(|_| DkError::InvalidParameters),
                }
            },
        )?;

        if !used_forecast.get() {
            return Ok((rate, T::zero(), 0.0, true));
        }

        // Compute effective log-ratio variance at the coupon's observation horizon.
        let m1 = observation.first_month();
        let (_, v1, t_exp1) = self.month_yoy_forward_and_variance(
            m1,
            t_pay,
            as_of,
            cpi_hist,
            idx,
            zero_curve,
            seasonality,
            curve_lag,
        )?;
        let (var, expiry) = match cpi_month_offset(m1, 1)
            .ok()
            .filter(|&m2| observation.latest_month() == m2)
        {
            None => (v1, t_exp1),
            Some(m2) => {
                let (_, m, d) = observation.contract_date().ymd();
                let dim = ql_time::days_in_month(observation.contract_date().year(), m);
                let w = f64::from(d.saturating_sub(1)) / f64::from(dim);
                let (_, v2, t_exp2) = self.month_yoy_forward_and_variance(
                    m2,
                    t_pay,
                    as_of,
                    cpi_hist,
                    idx,
                    zero_curve,
                    seasonality,
                    curve_lag,
                )?;
                (v1 + (v2 - v1) * w, (1.0 - w) * t_exp1 + w * t_exp2)
            }
        };
        Ok((rate, var, expiry, false))
    }

    fn price_unit_yoy_optionlet(
        forward_yoy: T,
        log_ratio_var: T,
        is_fixed: bool,
        gearing: T,
        spread: T,
        strike: T,
        is_cap: bool,
    ) -> Result<T, DkError> {
        if is_fixed || (log_ratio_var.val() == 0.0 && !log_ratio_var.has_nonzero_derivative_lanes())
        {
            let cpn = gearing.mul_add(forward_yoy, spread);
            let intr = (if is_cap { cpn - strike } else { strike - cpn }).max_val(T::zero());
            return Ok(intr);
        }
        let k_eff = (strike - spread) / gearing;
        if !k_eff.all_lanes_finite() {
            return Err(DkError::InvalidParameters);
        }
        let is_call = is_cap == (gearing.val() > 0.0);
        // Gross ratio 1 + Y > 0 a.s.; strikes with 1 + k_eff <= 0 are deterministically ITM/OTM.
        if (T::one() + k_eff).val() <= 0.0 {
            let unit = if is_call {
                forward_yoy - k_eff
            } else {
                T::zero()
            };
            return Ok(gearing.abs() * unit);
        }
        let std_dev = log_ratio_var.sqrt();
        let unit = OptionletModel::ShiftedLognormal { shift: T::one() }.unit_price(
            forward_yoy,
            k_eff,
            1.0,
            std_dev,
            is_call,
        )?;
        Ok(gearing.abs() * unit)
    }

    /// Closed-form DK pricing of [`DatedYoyCapFloor`] (caps, floors, and collars).
    #[allow(clippy::too_many_arguments)]
    pub fn price_yoy_capfloor<D: YieldTermStructure<T> + ?Sized>(
        &self,
        capfloor: &DatedYoyCapFloor<T>,
        as_of: Date,
        history: YoyHistory<'_>,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedYoyCapFloorValue<T>, DkError> {
        TapeScope::rollback_on_err(|| {
            if as_of != self.model.reference_date()
                || zero_curve.terms().reference_date != as_of
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(DkError::InvalidDates);
            }
            if !capfloor.index().accepts(history) {
                return Err(DatedYoyCapFloorError::InvalidTerms.into());
            }
            let curve_lag = self.model.curve_lag_months(zero_curve)?;
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;

            let mut npv = T::zero();
            let mut ya = T::zero();
            let mut projected = T::zero();
            let mut out = Vec::with_capacity(capfloor.optionlets().len());

            for row in capfloor.optionlets() {
                if !dates.entitled(row.payment_date) {
                    out.push(DatedYoyOptionletValue {
                        forward: None,
                        is_fixed: false,
                        expiry: 0.0,
                        npv: T::zero(),
                    });
                    continue;
                }
                let df = disc.at(row.payment_date)?;
                let scale = df * (row.accrual_fraction * row.notional);
                let (fwd, var, expiry, is_fixed) = self.resolve_yoy_observation_dk(
                    row.observation,
                    row.payment_date,
                    as_of,
                    history,
                    zero_curve,
                    seasonality,
                    curve_lag,
                )?;
                ya += scale;
                projected = fwd.mul_add(scale, projected);

                let unit = match row.strikes {
                    DatedYoyStrike::Cap(k) => Self::price_unit_yoy_optionlet(
                        fwd,
                        var,
                        is_fixed,
                        row.gearing,
                        row.spread,
                        k,
                        true,
                    )?,
                    DatedYoyStrike::Floor(k) => Self::price_unit_yoy_optionlet(
                        fwd,
                        var,
                        is_fixed,
                        row.gearing,
                        row.spread,
                        k,
                        false,
                    )?,
                    DatedYoyStrike::Collar { cap, floor } => {
                        let c = Self::price_unit_yoy_optionlet(
                            fwd,
                            var,
                            is_fixed,
                            row.gearing,
                            row.spread,
                            cap,
                            true,
                        )?;
                        let f = Self::price_unit_yoy_optionlet(
                            fwd,
                            var,
                            is_fixed,
                            row.gearing,
                            row.spread,
                            floor,
                            false,
                        )?;
                        c - f
                    }
                };
                let pv = unit * scale;
                npv += pv;
                if !pv.all_lanes_finite() || !npv.all_lanes_finite() {
                    return Err(DkError::InvalidParameters);
                }
                out.push(DatedYoyOptionletValue {
                    forward: Some(fwd),
                    is_fixed,
                    expiry,
                    npv: pv,
                });
            }

            let atm = (ya.val() > 0.0).then(|| projected / ya);
            if !ya.all_lanes_finite() || atm.is_some_and(|v| !v.all_lanes_finite()) {
                return Err(DkError::InvalidParameters);
            }
            Ok(DatedYoyCapFloorValue {
                npv,
                yoy_annuity: ya,
                atm_yoy_swap_rate: atm,
                optionlets: out,
            })
        })
    }

    /// Closed-form DK pricing of [`DatedYoySwap`] including exact DK YoY ratio
    /// and payment-lag convexity adjustments per coupon payment date.
    #[allow(clippy::too_many_arguments)]
    pub fn price_yoy_swap<D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedYoySwap,
        as_of: Date,
        history: YoyHistory<'_>,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        spread: T,
    ) -> Result<DatedYoySwapValue<T>, DkError> {
        TapeScope::rollback_on_err(|| {
            if as_of != self.model.reference_date()
                || zero_curve.terms().reference_date != as_of
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(DkError::InvalidDates);
            }
            let curve_lag = self.model.curve_lag_months(zero_curve)?;
            let cpi_hist = match history {
                YoyHistory::Ratio(h) => Some(h),
                YoyHistory::Quoted(_) => None,
            };
            let idx = history.index();

            // Pre-record exact per-coupon payment-measure YoY and CPI projections in the
            // identical call sequence used by `DatedYoySwap::price`.
            let mut yoy_queue: VecDeque<(Date, T)> = VecDeque::new();
            let mut cpi_queue: VecDeque<(Date, T)> = VecDeque::new();
            for cpn in swap.yoy_leg() {
                if !dates.entitled(cpn.payment_date) {
                    continue;
                }
                let t_pay = self
                    .model
                    .clock()
                    .year_fraction(as_of, cpn.payment_date, None, None);
                if !t_pay.is_finite() || t_pay <= 0.0 {
                    return Err(DkError::InvalidDates);
                }
                let _ = cpn.observation.rate_with_cpi_forecast(
                    as_of,
                    history,
                    |m| {
                        let (yoy_fwd, _, _) = self.month_yoy_forward_and_variance(
                            m,
                            t_pay,
                            as_of,
                            cpi_hist,
                            idx,
                            zero_curve,
                            seasonality,
                            curve_lag,
                        )?;
                        yoy_queue.push_back((m, yoy_fwd));
                        Ok::<T, DkError>(yoy_fwd)
                    },
                    |m| {
                        let lvl = match cpi_hist {
                            Some(h) => {
                                let obs_m = CpiObservation::resolve(m, 0, CpiInterpolation::Flat)?;
                                self.model.observation_forward_under_pay_measure(
                                    obs_m,
                                    idx,
                                    as_of,
                                    h,
                                    zero_curve,
                                    seasonality,
                                    curve_lag,
                                    t_pay,
                                )?
                            }
                            None => project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                                .map_err(|_| DkError::InvalidParameters)?,
                        };
                        cpi_queue.push_back((m, lvl));
                        Ok::<T, DkError>(lvl)
                    },
                )?;
            }

            let mut cpi_replay = |m: Date| -> Result<T, DkError> {
                let (expected, val) = cpi_queue.pop_front().ok_or(DkError::InvalidDates)?;
                if expected != m {
                    return Err(DkError::InvalidDates);
                }
                Ok(val)
            };

            swap.price(
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                fixed_rate,
                spread,
                |m| {
                    let (expected, val) = yoy_queue.pop_front().ok_or(DkError::InvalidDates)?;
                    if expected != m {
                        return Err(DkError::InvalidDates);
                    }
                    Ok(val)
                },
                Some(&mut cpi_replay),
            )
        })
    }
}
