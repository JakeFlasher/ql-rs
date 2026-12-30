//! 1-Factor Dodgson-Kainth (`DK`) Linear-Gauss-Markov inflation model,
//! analytical CPI and YoY pricing engines, and sequential CPI cap/floor calibration
//! with exact multivariate IFT sensitivity lifting.

use crate::cpi_vol_surface::project_cpi_month_with_seasonality;
use crate::dated_zciis::CpiProjection;
use crate::{
    CpiForwardBase, CpiInterpolation, CpiObservation, CpiOptionProjection, DatedCpiError,
    DatedCpiOption, DatedCpiOptionError, DatedCpiOptionValue, DatedForwardCpiCapFloor,
    DatedForwardCpiCapFloorValue, DatedMultiplicativeSeasonality, DatedSeasonalityError,
    DatedYoyCapFloor, DatedYoyCapFloorError, DatedYoyCapFloorValue, DatedYoyError,
    DatedYoyOptionletValue, DatedYoyStrike, DatedYoySwap, DatedYoySwapError, DatedYoySwapValue,
    ForwardCpiCapFloorError, ForwardCpiLifecycleRegime, ForwardCpiProjection, MonthlyCpiHistory,
    MonthlyCpiIndex, MonthlyZeroCurve, MonthlyZeroError, PrimalYieldCurve, YoyHistory,
    YoyObservation, cpi_month_offset, cpi_month_start, lift_multivariate_ift_knots,
    observation_is_fixed,
};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FrozenDiscount, SwapValuationDates, YieldTermStructure,
    curve_time,
};
use ql_math::ou_moments::{decay_moment2, decay_ratio, exponential_b, integrated_b_product};
use ql_math::try_brent_solve;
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

fn projection_error(e: crate::CpiVolSurfaceError) -> DkError {
    match e {
        crate::CpiVolSurfaceError::ZeroCurve(z) => DkError::ZeroCurve(z),
        crate::CpiVolSurfaceError::Seasonality(s) => DkError::Seasonality(s),
        _ => DkError::InvalidParameters,
    }
}

fn valid_times(t: f64, obs: f64, pay: f64) -> bool {
    t.is_finite()
        && obs.is_finite()
        && pay.is_finite()
        && t >= 0.
        && obs >= t
        && pay >= 0.
        && pay + 1e-12 >= obs
}

fn finite<T: Real>(value: T) -> Result<T, DkError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(DkError::InvalidParameters)
}

// Integrals of H(b)-H(u) and its square over [a,b]. For fast positive
// reversion, scale from the left so large growing exponentials never occur.
fn h_moment1<T: Real>(k: T, a: f64, b: f64) -> T {
    let dt = b - a;
    if k.val() * dt > 0.5 {
        (-k * a).exp() * exponential_b(k, T::zero(), dt)
    } else {
        (-k * b).exp() * decay_moment2(-k * dt) * (dt * dt)
    }
}

fn h_moment2<T: Real>(k: T, a: f64, b: f64) -> T {
    let dt = b - a;
    let x = k * dt;
    if x.val() > 0.5 {
        let decay = (-x).exp();
        let norm = decay_ratio(x * 2.) - decay * (decay_ratio(x) * 2. - decay);
        (-k * (2. * a)).exp() * norm * dt / k / k
    } else {
        let scale = (-k * b).exp();
        scale * scale * integrated_b_product(-k, -k, dt)
    }
}

fn variance_term<T: Real>(alpha: T, weight: T) -> T {
    if (alpha.val() * alpha.val()).is_normal() || alpha.val() == 0. {
        alpha * alpha * weight
    } else {
        T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), [alpha, alpha, weight])])
    }
}

fn piecewise_zeta<T: Real>(times: &[f64], alphas: &[T], t: f64) -> T {
    let mut sum = T::zero();
    let mut a = 0.;
    for (i, &alpha) in alphas.iter().enumerate() {
        let b = times.get(i).copied().unwrap_or(t).min(t);
        if b > a {
            sum += variance_term(alpha, T::from_f64(b - a));
        }
        if b >= t {
            break;
        }
        a = b;
    }
    sum
}

fn inactive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}

// Interpolate the original H and cumulative variance knots. Annualized
// segment alphas can overflow when squared on a short step.
fn grid_value<T: Real>(times: &[f64], values: &[T], t: f64) -> T {
    if times.len() == 1 || t <= times[0] {
        ql_math::scaled_math::mul_ratio(values[0], T::from_f64(t), T::from_f64(times[0]))
    } else {
        ql_math::LinearInterpolator::eval_with(times, T::from_f64(t), |i| values[i])
    }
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
                    if dz.val() < 0. {
                        return Err(DkError::InvalidParameters);
                    }
                    let alpha = if dz.val() == 0.0 {
                        if dz.has_nonzero_derivative_lanes() {
                            return Err(DkError::InvalidParameters);
                        }
                        T::zero()
                    } else {
                        dz.sqrt() / dt.sqrt()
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
                ..
            } => grid_value(step_times, h_knots, t),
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
            Self::LgmGrid {
                step_times,
                seg_h_slopes,
                ..
            } => {
                let mut a = t1;
                let mut change = T::zero();
                for b in step_times
                    .iter()
                    .copied()
                    .skip_while(|&t| t <= t1)
                    .take_while(|&t| t < t2)
                    .chain([t2])
                {
                    change += seg_h_slopes[self.segment_index(a)] * (b - a);
                    a = b;
                }
                change
            }
        }
    }

    // For positive Hull-White decay use exp(-k*start) z_n as the
    // state, and the reciprocal scaling on H(end)-H(start).
    fn forward_loading(&self, start: f64, end: f64) -> (f64, T) {
        if let Self::HullWhite { kappa, .. } = self
            && kappa.val() >= 0.
        {
            let dt = end - start;
            (start, decay_ratio(*kappa * dt) * dt)
        } else {
            (0., self.h_diff(start, end))
        }
    }

    fn zeta(&self, t: f64) -> T {
        self.scaled_zeta(t, 0.)
    }

    fn scaled_zeta(&self, t: f64, anchor: f64) -> T {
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
                    if b > a && !inactive_zero(sig) {
                        let dt = b - a;
                        let (edge, k) = if kappa.val() >= 0. {
                            (b, *kappa)
                        } else {
                            (a, -*kappa)
                        };
                        let vol = sig * (*kappa * (edge - anchor)).exp();
                        sum += variance_term(vol, decay_ratio(k * (2. * dt)) * dt);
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
            } => piecewise_zeta(step_times, alphas, t),
            Self::LgmGrid {
                step_times,
                zeta_knots,
                ..
            } => grid_value(step_times, zeta_knots, t),
        }
    }

    fn segment_index(&self, at: f64) -> usize {
        match self {
            Self::HullWhite { step_times, .. } | Self::LgmAlpha { step_times, .. } => {
                step_times.partition_point(|&ts| ts <= at)
            }
            Self::LgmGrid { step_times, .. } => step_times
                .partition_point(|&ts| ts <= at)
                .min(step_times.len() - 1),
        }
    }

    /// Exact $\int_a^b \alpha_n(u) \, du$ on $[a, b]$ lying inside a single nominal step segment.
    fn int_alpha_n_subinterval(&self, a: f64, b: f64, anchor: f64) -> T {
        let dt = b - a;
        if dt <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_index(a);
        match self {
            Self::HullWhite { sigmas, .. } if inactive_zero(sigmas[seg]) => T::zero(),
            Self::HullWhite { sigmas, kappa, .. } => {
                sigmas[seg] * (*kappa * (b - anchor)).exp() * decay_ratio(*kappa * dt) * dt
            }
            Self::LgmAlpha { alphas, .. } => alphas[seg] * dt,
            Self::LgmGrid { seg_alphas, .. } => seg_alphas[seg] * dt,
        }
    }

    /// Exact $\int_a^b (H_I(T_{\text{target}}) - H_I(u)) \alpha_n(u) \, du$ on $[a, b]$
    /// inside a single nominal step segment ($b \le T_{\text{target}}$).
    fn int_hi_diff_alpha_n_subinterval(
        &self,
        a: f64,
        b: f64,
        t_target: f64,
        kappa_i: T,
        anchor: f64,
    ) -> T {
        let dt = b - a;
        if dt <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_index(a);
        let rem = t_target - b;
        let remaining = decay_ratio(kappa_i * rem) * rem;
        match self {
            Self::HullWhite { sigmas, .. } if inactive_zero(sigmas[seg]) => T::zero(),
            Self::HullWhite { sigmas, kappa, .. } => {
                // Fubini gives either endpoint as the common exponential
                // scale. Choose the form with decaying relative loadings.
                let gap = *kappa - kappa_i;
                let scale = |u: f64| (*kappa * (u - anchor) - kappa_i * u).exp();
                let right = scale(b);
                let first = right * remaining * decay_ratio(*kappa * dt) * dt;
                let second = if gap.val() <= 0. {
                    scale(a) * exponential_b(-gap, *kappa, dt)
                } else {
                    right * exponential_b(*kappa, -kappa_i, dt)
                };
                sigmas[seg] * (first + second)
            }
            Self::LgmAlpha { alphas, .. }
            | Self::LgmGrid {
                seg_alphas: alphas, ..
            } => alphas[seg] * ((-kappa_i * b).exp() * remaining * dt + h_moment1(kappa_i, a, b)),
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

impl<T: Real> DkCpiCalibrationInstrument<T> {
    fn map_values<U: Real>(&self, f: impl Fn(T) -> U) -> DkCpiCalibrationInstrument<U> {
        DkCpiCalibrationInstrument {
            option: self.option.map_values(&f),
            quote: match self.quote {
                DkCpiMarketQuote::Premium(x) => DkCpiMarketQuote::Premium(f(x)),
                DkCpiMarketQuote::TotalVariance(x) => DkCpiMarketQuote::TotalVariance(f(x)),
            },
        }
    }

    fn quote_scale(&self) -> f64 {
        match self.quote {
            DkCpiMarketQuote::Premium(q) if q.val() == 0. => self.option.notional().val(),
            DkCpiMarketQuote::Premium(q) | DkCpiMarketQuote::TotalVariance(q) => q.val(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn residual<D: YieldTermStructure<T> + ?Sized>(
        &self,
        model: &DodgsonKainthModel<T>,
        variance_time: f64,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<T, DkError> {
        match self.quote {
            DkCpiMarketQuote::Premium(target) => {
                let pv = AnalyticDkCpiCapFloorEngine::new(model)
                    .price_cpi_option(
                        &self.option,
                        model.reference_date,
                        history,
                        zero_curve,
                        seasonality,
                        discount,
                        discount_clock,
                        dates,
                    )?
                    .npv;
                Ok(pv - target)
            }
            DkCpiMarketQuote::TotalVariance(target) => {
                Ok(model.cpi_variance(0., variance_time, variance_time)? - target)
            }
        }
    }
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
            merged.dedup();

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
            finite(self.nominal.h(t))
        })
    }

    pub fn zeta_n(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            finite(self.nominal.zeta(t))
        })
    }

    pub fn h_i(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            finite(self.h_i_unchecked(t))
        })
    }

    pub fn zeta_i(&self, t: f64) -> Result<T, DkError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(DkError::InvalidDates);
            }
            finite(self.zeta_i_unchecked(t))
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
        piecewise_zeta(&self.step_times, &self.alphas_i, t)
    }

    fn for_each_subinterval(&self, t_start: f64, t_end: f64, mut f: impl FnMut(f64, f64, T)) {
        if t_end <= t_start {
            return;
        }
        let mut a = t_start;
        for b in self
            .merged_breakpoints
            .iter()
            .copied()
            .skip_while(|&t| t <= t_start)
            .take_while(|&t| t < t_end)
            .chain([t_end])
        {
            let al_i = self.alphas_i[self.step_times.partition_point(|&t| t <= a)];
            f(a, b, al_i);
            a = b;
        }
    }

    /// Exact $\int_{t_1}^{t_2} (H_I(T_{\text{target}}) - H_I(u))^2 \alpha_I(u)^2 \, du$
    /// for $0 \le t_1 \le t_2 \le T_{\text{target}}$.
    fn int_hi_diff_sq_alpha_i_sq(&self, t1: f64, t2: f64, t_target: f64) -> T {
        let mut sum = T::zero();
        self.for_each_subinterval(t1, t2, |a, b, alpha| {
            let d = self.h_i_diff(b, t_target);
            let weight = h_moment2(self.kappa_i, a, b)
                + d * (h_moment1(self.kappa_i, a, b) * 2. + d * (b - a));
            sum += variance_term(alpha, weight);
        });
        sum
    }

    fn int_hi_diff_alpha_i_sq(&self, t1: f64, t2: f64, t_target: f64) -> T {
        let mut sum = T::zero();
        self.for_each_subinterval(t1, t2, |a, b, alpha| {
            let weight = h_moment1(self.kappa_i, a, b) + self.h_i_diff(b, t_target) * (b - a);
            sum += variance_term(alpha, weight);
        });
        sum
    }

    /// Exact $C_{n,I}(t_1, t_2; T_{\text{target}}) = \int_{t_1}^{t_2} (H_I(T_{\text{target}}) - H_I(u)) \alpha_n(u) \alpha_I(u) \, du$.
    fn int_hi_diff_alpha_n_alpha_i(&self, t1: f64, t2: f64, t_target: f64, anchor: f64) -> T {
        let mut sum = T::zero();
        self.for_each_subinterval(t1, t2, |a, b, al_i| {
            let piece =
                self.nominal
                    .int_hi_diff_alpha_n_subinterval(a, b, t_target, self.kappa_i, anchor);
            sum += al_i * piece;
        });
        sum
    }

    /// Exact $\int_{t_1}^{t_2} \alpha_n(u) \alpha_I(u) \, du$.
    fn int_alpha_n_alpha_i(&self, t1: f64, t2: f64, anchor: f64) -> T {
        let mut sum = T::zero();
        self.for_each_subinterval(t1, t2, |a, b, al_i| {
            sum += al_i * self.nominal.int_alpha_n_subinterval(a, b, anchor);
        });
        sum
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
            let unit_model_w = h_moment2(self.kappa_i, t_start, t_obs);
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
            let unit_post = h_moment2(self.kappa_i, t_start, t_end);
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
            if t_pay == t {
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
            if !valid_times(t, t_obs, t_pay) {
                return Err(DkError::InvalidDates);
            }
            finite(self.int_hi_diff_sq_alpha_i_sq(t, t_obs, t_obs))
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
            if !valid_times(t, t_obs, t_pay) {
                return Err(DkError::InvalidDates);
            }
            if t_pay <= t_obs || t_obs <= t {
                return Ok(T::zero());
            }
            let (anchor, dh_n) = self.nominal.forward_loading(t_obs, t_pay);
            let c_ni = self.int_hi_diff_alpha_n_alpha_i(t, t_obs, t_obs, anchor);
            finite(-self.rho_ni * dh_n * c_ni)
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
            if !valid_times(t, t_obs, t_pay)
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
            let variance = self.int_hi_diff_sq_alpha_i_sq(0., t, t_obs);
            let cov = self.rho_ni * self.int_hi_diff_alpha_n_alpha_i(0., t, t_obs, 0.);
            let lag_adj = self.cpi_payment_lag_log_adjustment(t, t_obs, t_pay)?;
            let fwd = i0_obs * (x_i - variance * 0.5 + self.nominal.h(t_obs) * cov + lag_adj).exp();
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
            if !valid_times(t, t_obs, t_pay)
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
            let c_in = self.rho_ni * self.int_hi_diff_alpha_n_alpha_i(0., t, t_obs, 0.);

            let (x_i, z_n_state) = cholesky_2d_sample(v_ii, v_nn, c_in, xi_i, xi_n);

            let lag_rem = self.cpi_payment_lag_log_adjustment(t, t_obs, eff_pay)?;
            let cond_cpi =
                i0_obs * (x_i - v_ii * 0.5 + self.nominal.h(t_obs) * c_in + lag_rem).exp();
            let h_pay = self.nominal.h(eff_pay);
            let rn_density = (-h_pay * z_n_state - h_pay * h_pay * v_nn * 0.5).exp();

            if !cond_cpi.all_lanes_finite()
                || cond_cpi.val() <= 0.
                || !rn_density.all_lanes_finite()
                || rn_density.val() <= 0.
            {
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
            if !valid_times(t, t_obs, t_pay)
                || !i0_obs.all_lanes_finite()
                || i0_obs.val() <= 0.0
                || !z_i.all_lanes_finite()
                || !z_n.all_lanes_finite()
            {
                return Err(DkError::InvalidDates);
            }
            let eff_pay = t_pay.max(t_obs);
            let v_ii = self.int_hi_diff_sq_alpha_i_sq(0.0, t, t_obs);
            let (anchor, _) = self.nominal.forward_loading(t, t_obs);
            let v_nn = self.nominal.scaled_zeta(t, anchor);
            let c_in = self.rho_ni * self.int_hi_diff_alpha_n_alpha_i(0., t, t_obs, anchor);
            let (x_i_zero_mean, _) = cholesky_2d_sample(v_ii, v_nn, c_in, z_i, z_n);

            // Under the payment measure the elapsed log innovation has
            // drift -V/2. Computing V directly avoids differencing two tails.
            let lag = self.cpi_payment_lag_log_adjustment(0., t_obs, eff_pay)?;
            let cond_cpi = i0_obs * (x_i_zero_mean - v_ii * 0.5 + lag).exp();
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
            if !valid_times(t_start, t_end, t_pay)
                || !i0_start.all_lanes_finite()
                || i0_start.val() <= 0.0
                || !i0_end.all_lanes_finite()
                || i0_end.val() <= 0.0
            {
                return Err(DkError::InvalidDates);
            }
            let raw_ratio = i0_end / i0_start;
            if t_end == t_start {
                return (raw_ratio.all_lanes_finite() && raw_ratio.val() > 0.)
                    .then_some((raw_ratio, T::zero(), T::zero()))
                    .ok_or(DkError::InvalidParameters);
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
                let (anchor, dh_n_12) = self.nominal.forward_loading(t_start, t_end);
                self.rho_ni
                    * dh_n_12
                    * self.int_hi_diff_alpha_n_alpha_i(0., t_start, t_start, anchor)
            } else {
                T::zero()
            };

            // 3. Payment-lag measure change from T_2 to T_pay on [0, T_2].
            let conv_pay_lag = if eff_pay > t_end {
                let (anchor, dh_n_pay) = self.nominal.forward_loading(t_end, eff_pay);
                let c_pre = if t_start > 0.0 {
                    dh_i * self.int_alpha_n_alpha_i(0., t_start, anchor)
                } else {
                    T::zero()
                };
                let c_post = self.int_hi_diff_alpha_n_alpha_i(t_start, t_end, t_end, anchor);
                -self.rho_ni * dh_n_pay * (c_pre + c_post)
            } else {
                T::zero()
            };

            let log_conv = conv_inf + conv_ir_12 + conv_pay_lag;
            let adj_ratio = raw_ratio * log_conv.exp();
            if adj_ratio.val() <= 0.
                || ![adj_ratio, total_var, log_conv]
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
            if !xi_i.all_lanes_finite() || !xi_n.all_lanes_finite() {
                return Err(DkError::InvalidDates);
            }
            let (adjusted, v_ii, _) =
                self.forward_ratio_moments(t_start, t_end, t_pay, i0_start, i0_end)?;
            let eff_pay = t_pay.max(t_end);
            let dh_i = self.h_i_diff(t_start, t_end);
            let v_nn = self.nominal.zeta(t_end);
            let c_in = self.rho_ni
                * ((if t_start > 0.0 {
                    dh_i * self.int_alpha_n_alpha_i(0., t_start, 0.)
                } else {
                    T::zero()
                }) + self.int_hi_diff_alpha_n_alpha_i(t_start, t_end, t_end, 0.));

            let (g_i, z_n_end) = cholesky_2d_sample(v_ii, v_nn, c_in, xi_i, xi_n);
            let h_pay = self.nominal.h(eff_pay);
            let ratio = adjusted * (g_i - v_ii * 0.5 + h_pay * c_in).exp();
            let rn_density = (-h_pay * z_n_end - h_pay * h_pay * v_nn * 0.5).exp();
            if !ratio.all_lanes_finite()
                || ratio.val() <= 0.
                || !rn_density.all_lanes_finite()
                || rn_density.val() <= 0.
            {
                return Err(DkError::InvalidParameters);
            }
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

    // Entitlement is checked by date. Today's payment, or a later one at
    // the same model time, has no remaining variance.
    fn model_time(&self, date: Date) -> Result<f64, DkError> {
        let t = curve_time(&self.clock, self.reference_date, date);
        (date >= self.reference_date && t.is_finite() && t >= 0.)
            .then_some(t)
            .ok_or(DkError::InvalidDates)
    }

    fn simulation_time(&self, date: Date, t_pay: f64) -> Result<f64, DkError> {
        Ok(self.model_time(date.max(self.reference_date))?.min(t_pay))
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
            self.simulation_time(sim_d, t_pay)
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
    fn observation_forward_under_pay_measure(
        &self,
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        curve_lag_months: i32,
        t_pay: f64,
    ) -> Result<CpiProjection<T>, DkError> {
        CpiProjection::observe(obs, index, as_of, history, |m| {
            let p = zero_curve
                .projection_with_seasonality(m, seasonality)
                .map_err(projection_error)?;
            let tm = self.simulation_time(cpi_month_offset(m, curve_lag_months)?, t_pay)?;
            let lag = self.cpi_payment_lag_log_adjustment(0., tm, t_pay)?;
            Ok(p.adjusted(p.level * lag.exp(), lag))
        })
    }

    /// Sequential bootstrap of piecewise-constant $\alpha_{I,k}$ across increasing CPI
    /// cap/floor maturities, detecting calendar arbitrage and lifting `Dual`, `Dual2`,
    /// and `TapeVar` sensitivities wrt quotes, curves, and $(\kappa_I, \kappa_n, \sigma_n, \rho_{n,I})$
    /// via exact multivariate IFT. If the lag adjustment for a linearly interpolated
    /// CPI level reaches beyond its pillar, correct the coupled quotes jointly.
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
                let t_pay = curve_time(&clock, reference_date, inst.option.payment());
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

            let step_dates = pillar_sim_dates[..m_count - 1].to_vec();

            // Primal curves & instruments for fast f64 sequential root-finding.
            let primal_zero = MonthlyZeroCurve::new_with_seasonality(
                zero_curve.terms().clone(),
                zero_curve.dates().to_vec(),
                zero_curve.rates().iter().map(|r| r.val()).collect(),
                zero_curve.dated_seasonality().cloned(),
            )?;
            let primal_disc = PrimalYieldCurve::new(discount);
            let mut primal = DodgsonKainthModel::new(DodgsonKainthParams {
                reference_date,
                clock: clock.clone(),
                nominal: nominal.map_scalars(|x| x.val()),
                step_dates: step_dates.clone(),
                alphas_i: vec![0.; m_count],
                kappa_i: kappa_i.val(),
                rho_nominal_inflation: rho_nominal_inflation.val(),
            })?;
            let primal_quotes: Vec<_> = instruments
                .iter()
                .map(|inst| inst.map_values(|x| x.val()))
                .collect();
            // The stochastic part of a straddling observation has the full second-month
            // horizon. For two unpublished prints the clock interpolates the two times.
            let mut variance_times = pillar_obs_times;
            for (k, inst) in primal_quotes.iter().enumerate() {
                if matches!(inst.quote, DkCpiMarketQuote::TotalVariance(_)) && !pillar_straddling[k]
                {
                    variance_times[k] = primal.observation_model_time(
                        inst.option.observation(),
                        inst.option.index(),
                        reference_date,
                        history,
                        curve_lag_months,
                        primal.model_time(inst.option.payment())?,
                    )?;
                }
            }
            let eval = |model: &DodgsonKainthModel, k: usize| {
                primal_quotes[k].residual(
                    model,
                    variance_times[k],
                    history,
                    &primal_zero,
                    seasonality,
                    &primal_disc,
                    discount_clock,
                    dates,
                )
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
            let freeze = |x: T| Dual::<1>::from_value(x.val());
            let mut dual = DodgsonKainthModel::new(DodgsonKainthParams {
                reference_date,
                clock: clock.clone(),
                nominal: nominal.map_scalars(freeze),
                step_dates: step_dates.clone(),
                alphas_i: vec![Dual::zero(); m_count],
                kappa_i: freeze(kappa_i),
                rho_nominal_inflation: freeze(rho_nominal_inflation),
            })?;
            let dual_quotes: Vec<_> = instruments
                .iter()
                .map(|inst| inst.map_values(freeze))
                .collect();
            let eval_dual = |model: &DodgsonKainthModel<Dual<1>>, k: usize| {
                dual_quotes[k].residual(
                    model,
                    variance_times[k],
                    history,
                    &dual_zero,
                    seasonality,
                    &dual_disc,
                    discount_clock,
                    dates,
                )
            };

            let failed = |k| DkError::CalibrationFailed {
                pillar_index: k,
                maturity: pillar_sim_dates[k],
            };
            for (k, inst) in primal_quotes.iter().enumerate() {
                let arb_tol = 256. * f64::EPSILON * inst.quote_scale();
                let r0 = eval(&primal, k)?;
                if r0.abs() <= arb_tol {
                    return Err(failed(k));
                }
                let mut lo = 0.0_f64;
                if r0 > 0. {
                    // Payment-lag drift can initially drive a premium down.
                    if matches!(inst.quote, DkCpiMarketQuote::Premium(_)) {
                        for probe in [1e-5, 1e-4, 1e-3, 5e-3] {
                            primal.alphas_i[k] = probe;
                            if eval(&primal, k)? <= 0. {
                                lo = probe;
                                break;
                            }
                        }
                    }
                    if lo == 0. {
                        return Err(DkError::CalendarArbitrage {
                            pillar_index: k,
                            maturity: pillar_sim_dates[k],
                        });
                    }
                }

                let root = if let DkCpiMarketQuote::TotalVariance(_) = inst.quote {
                    // A step contributes alpha_k² times its unit variance loading.
                    let t = variance_times[k];
                    let start = if k == 0 { 0. } else { primal.step_times[k - 1] };
                    let end = primal.step_times.get(k).copied().unwrap_or(t).min(t);
                    primal.alphas_i[k] = 1.;
                    let weight = primal.int_hi_diff_sq_alpha_i_sq(start, end, t);
                    (-r0).sqrt() / weight.sqrt()
                } else {
                    let mut hi = 0.02;
                    loop {
                        primal.alphas_i[k] = hi;
                        if eval(&primal, k)? >= 0. {
                            break;
                        }
                        if hi == 64. {
                            return Err(failed(k));
                        }
                        lo = hi;
                        hi = (hi * 2.).min(64.);
                    }
                    try_brent_solve(
                        |a| {
                            primal.alphas_i[k] = a;
                            eval(&primal, k)
                        },
                        lo,
                        hi,
                        0.,
                        200,
                        |_| failed(k),
                    )?
                };
                if !root.is_finite() || root <= 0. || root > 64. {
                    return Err(failed(k));
                }
                primal.alphas_i[k] = root;
            }

            // A delayed payment after the second simulated month can expose an
            // earlier premium to a later step. Include every step up to payment.
            // Normalize each row to remove the units of the premium or variance.
            let singular = || DkError::SingularJacobian;
            let mut row_scale = vec![0.; m_count];
            let mut residual = nalgebra::DVector::zeros(m_count);
            let mut remaining = 12;
            let inv_j = loop {
                let mut j = nalgebra::DMatrix::zeros(m_count, m_count);
                for (seed, &alpha) in dual.alphas_i.iter_mut().zip(&primal.alphas_i) {
                    *seed = Dual::from_value(alpha);
                }
                for col in 0..m_count {
                    dual.alphas_i[col].d[0] = 1.;
                    for (row, inst) in primal_quotes.iter().enumerate() {
                        if col != 0 && step_dates[col - 1] >= inst.option.payment() {
                            continue;
                        }
                        let jet = eval_dual(&dual, row)?;
                        if !jet.all_lanes_finite() {
                            return Err(singular());
                        }
                        j[(row, col)] = jet.d[0];
                        if col == 0 {
                            residual[row] = jet.val;
                        }
                    }
                    dual.alphas_i[col].d[0] = 0.;
                }
                let mut error = 0.0_f64;
                for (row, inst) in primal_quotes.iter().enumerate() {
                    let scale = j.row(row).amax();
                    if scale == 0. {
                        return Err(singular());
                    }
                    row_scale[row] = scale;
                    error = error.max(residual[row].abs() / inst.quote_scale());
                    residual[row] /= scale;
                    for col in 0..m_count {
                        j[(row, col)] /= scale;
                    }
                }
                let lu = crate::quote_lu(j).ok_or_else(singular)?;
                if error <= 1e-12 {
                    break lu.try_inverse().ok_or_else(singular)?;
                }
                if remaining == 0 {
                    return Err(singular());
                }
                remaining -= 1;
                let step = lu.solve(&residual).ok_or_else(singular)?;
                let saved = primal.alphas_i.clone();
                let mut gain = 1.;
                let mut improved = false;
                for _ in 0..16 {
                    for k in 0..m_count {
                        primal.alphas_i[k] = saved[k] - step[k] * gain;
                    }
                    if primal.alphas_i.iter().all(|&a| a > 0. && a <= 64.) {
                        let mut next_error = 0.0_f64;
                        for (row, inst) in primal_quotes.iter().enumerate() {
                            next_error =
                                next_error.max(eval(&primal, row)?.abs() / inst.quote_scale());
                        }
                        if next_error < error {
                            improved = true;
                            break;
                        }
                    }
                    gain *= 0.5;
                }
                if !improved {
                    return Err(singular());
                }
            };

            lift_multivariate_ift_knots(
                &primal.alphas_i,
                &inv_j,
                singular,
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
                    let res = instruments[k].residual(
                        model_t,
                        variance_times[k],
                        history,
                        zero_curve,
                        seasonality,
                        discount,
                        discount_clock,
                        dates,
                    )?;
                    Ok((
                        res / row_scale[k],
                        1e-11 * instruments[k].quote_scale() / row_scale[k],
                    ))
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
        base: CpiProjection<T>,
        gross_strike: T,
        net_strike: T,
        is_cap: bool,
    ) -> Result<(T, T, T, T), DkError> {
        if let Some((m2, days)) = end_obs.weighted_month()
            && let Some(hist_m1) = index.historical_level(end_obs.first_month(), as_of, history)?
            && index.historical_level(m2, as_of, history)?.is_none()
        {
            // Straddling Linear observation: (1 - w) * I_hist(m1) is deterministic
            // while w * I(m2) is lognormal with full variance cpi_variance(0, t2, t_pay).
            let raw = zero_curve
                .projection_with_seasonality(m2, seasonality)
                .map_err(projection_error)?;
            let t2 = self
                .model
                .simulation_time(cpi_month_offset(m2, curve_lag)?, t_pay)?;
            let lag = self.model.cpi_payment_lag_log_adjustment(0., t2, t_pay)?;
            let forecast = raw.adjusted(raw.level * lag.exp(), lag);
            let known = CpiProjection::exact(T::from_f64(hist_m1));
            let end = known.interpolate(forecast, days);
            let w = f64::from(days.0) / f64::from(days.1);
            let growth = base.growth_to(end);
            let stochastic_fwd = forecast.level * w / base.level;
            let diff = growth.strike_gap(gross_strike, net_strike);
            let k_eff = gross_strike - known.level * (1. - w) / base.level;
            let (std_dev, var) = self.model.safe_std_dev_single_time(0.0, t2);
            let opt = if k_eff.val() <= 0.0 {
                if is_cap { diff } else { T::zero() }
            } else {
                black76_with_difference(stochastic_fwd, k_eff, diff, std_dev, T::one(), is_cap)
            };
            return Ok((growth.gross, var, opt, end.level));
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
        let growth = base.growth_to(fwd_end);
        let diff = growth.strike_gap(gross_strike, net_strike);
        let opt =
            black76_with_difference(growth.gross, gross_strike, diff, std_dev, T::one(), is_cap);
        Ok((growth.gross, var, opt, fwd_end.level))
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

            let start = option.base_projection(as_of, history)?;
            let base = start.level;
            let log_k = option.annual_strike().ln_1p() * option.years();
            let gross_strike = log_k.exp();
            if !gross_strike.all_lanes_finite() || gross_strike.val() <= 0.0 {
                return Err(DkError::InvalidParameters);
            }

            let t_pay = self.model.model_time(option.payment())?;

            let curve_lag = self.model.curve_lag_months(zero_curve)?;
            let end_obs = option.observation();
            let is_fixed = observation_is_fixed(end_obs, option.index(), as_of, history)?;

            let (forward_cpi, option_rate) = if is_fixed {
                let end = CpiProjection::observe(end_obs, option.index(), as_of, history, |_| {
                    Err(DkError::InvalidDates)
                })?;
                let diff = start
                    .growth_to(end)
                    .strike_gap(gross_strike, log_k.exp_m1());
                let opt = (if option.is_cap() { diff } else { -diff }).max_val(T::zero());
                (end.level, opt)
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
                    start,
                    gross_strike,
                    log_k.exp_m1(),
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
            let entitled = dates.entitled(option.payment());
            let regime = crate::cpi_ratio_regime(
                option.start_observation(),
                option.end_observation(),
                option.index(),
                as_of,
                history,
                entitled,
            )
            .map_err(ForwardCpiCapFloorError::from)?;
            if !entitled {
                return Ok(DatedForwardCpiCapFloorValue {
                    regime,
                    projection: None,
                    npv: T::zero(),
                });
            }

            let (_, gross_strike, net_strike) = option.strike_coordinates()?;
            let t_pay = self.model.model_time(option.payment())?;
            let curve_lag = self.model.curve_lag_months(zero_curve)?;
            let observe = |obs| {
                CpiProjection::observe(obs, option.index(), as_of, history, |m| {
                    zero_curve
                        .projection_with_seasonality(m, seasonality)
                        .map_err(projection_error)
                })
            };
            let start = match (option.base(), option.start_observation()) {
                (CpiForwardBase::ExplicitBase(b), _) => CpiProjection::exact(b),
                (CpiForwardBase::ObservedStart, Some(obs)) => observe(obs)?,
                _ => unreachable!(),
            };
            let start_cpi = start.level;
            let end_obs = option.end_observation();

            let (forward_ratio, total_variance, option_rate, end_cpi_reported) = match regime {
                ForwardCpiLifecycleRegime::Historical => {
                    let end = observe(end_obs)?;
                    let growth = start.growth_to(end);
                    let diff = growth.strike_gap(gross_strike, net_strike);
                    let opt = (if option.is_cap() { diff } else { -diff }).max_val(T::zero());
                    (growth.gross, T::zero(), opt, end.level)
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
                    start,
                    gross_strike,
                    net_strike,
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
                    let end = observe(end_obs)?;
                    let end_cpi_raw = end.level;
                    let (adj_ratio, var, log) = self.model.forward_ratio_moments(
                        t_start,
                        t_end,
                        t_pay,
                        start_cpi,
                        end_cpi_raw,
                    )?;
                    let diff = start
                        .growth_to(end)
                        .adjusted(adj_ratio, log)
                        .strike_gap(gross_strike, net_strike);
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

        let resolve_level_and_time = |m: Date| -> Result<(CpiProjection<T>, f64), DkError> {
            if let Some(h) = cpi_history
                && let Some(val) = index.historical_level(m, as_of, h)?
            {
                return Ok((CpiProjection::exact(T::from_f64(val)), 0.0));
            }
            let i0 = zero_curve
                .projection_with_seasonality(m, seasonality)
                .map_err(projection_error)?;
            let sim_d = cpi_month_offset(m, curve_lag)?;
            let t_m = self.model.simulation_time(sim_d, t_pay)?;
            Ok((i0, t_m))
        };

        let (i0_prev, t1) = resolve_level_and_time(m_prev)?;
        let (i0_curr, t2) = resolve_level_and_time(m_curr)?;
        let growth = i0_prev.growth_to(i0_curr);
        if t2 == 0.0 {
            return Ok((growth.net, T::zero(), 0.0));
        }
        let (adj_ratio, var, log) =
            self.model
                .forward_ratio_moments(t1, t2, t_pay, i0_prev.level, i0_curr.level)?;
        Ok((growth.adjusted(adj_ratio, log).net, var, t2))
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
        let t_pay = self.model.model_time(payment_date)?;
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
                    Some(h) => self
                        .model
                        .observation_forward_under_pay_measure(
                            obs_m,
                            idx,
                            as_of,
                            h,
                            zero_curve,
                            seasonality,
                            curve_lag,
                            t_pay,
                        )
                        .map(|p| p.level),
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
            let mut rates = crate::dated_yoy_capfloor::YoyRateSum::new();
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
                rates.add(scale, fwd);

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

            let (ya, atm) = (rates.annuity, rates.par);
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
                let t_pay = self.model.model_time(cpn.payment_date)?;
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
                                self.model
                                    .observation_forward_under_pay_measure(
                                        obs_m,
                                        idx,
                                        as_of,
                                        h,
                                        zero_curve,
                                        seasonality,
                                        curve_lag,
                                        t_pay,
                                    )?
                                    .level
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
