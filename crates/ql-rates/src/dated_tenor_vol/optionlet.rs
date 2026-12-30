//! Short-to-long IBOR optionlet smile transport and checked correlation calibration.

use super::{TenorVolError, check_divisible_months, month_tenor, to_normal_annual_vol};
use crate::{DatedCapFloor, DatedCapFloorValue, SwaptionVolQuote};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{RateIndex, SwapValuationDates, YieldTermStructure};
use ql_instruments::IndexMarket;
use ql_math::{
    Interpolator1D, LbfgsbConfig, LinearInterpolator, NaturalCubicSpline, levenberg_marquardt,
    minimize_lbfgsb, solve_tridiagonal,
};
use ql_time::{BusinessDayConvention, Date, DateGenerationRule, DayCounter, ScheduleBuilder};
use ql_vol::{OptionletError, OptionletModel};
use std::sync::Arc;

const CORR_TOL: f64 = 1e-12;

/// Component correlation model across short-tenor forward start times.
#[derive(Clone, Debug, PartialEq)]
pub enum TenorOptionletCorrelation<T: Real = f64> {
    /// Two-parameter stationary correlation $R_{ij} = \rho_\infty + (1 - \rho_\infty)e^{-\beta |t_i - t_j|}$.
    ExponentialDecay { rho_inf: T, beta: T },
    /// Explicit symmetric unit-diagonal PSD correlation matrix $R \in \mathbb{R}^{n \times n}$.
    Matrix(Vec<Vec<T>>),
}

impl<T: Real> TenorOptionletCorrelation<T> {
    /// Equicorrelation matrix with `1` on the diagonal and `rho` off the diagonal.
    pub fn constant_off_diagonal(n: usize, rho: T) -> Self {
        let mut mat = vec![vec![rho; n]; n];
        for (i, row) in mat.iter_mut().enumerate() {
            row[i] = T::one();
        }
        Self::Matrix(mat)
    }

    pub(crate) fn materialize(
        &self,
        start_times: &[f64],
    ) -> Result<(Vec<Vec<T>>, f64), TenorVolError> {
        let n = start_times.len();
        if n == 0 || start_times.iter().any(|t| !t.is_finite()) {
            return Err(TenorVolError::InvalidCorrelation);
        }
        let mat = match self {
            Self::ExponentialDecay { rho_inf, beta } => {
                if !rho_inf.all_lanes_finite()
                    || !beta.all_lanes_finite()
                    || rho_inf.val().abs() > 1.
                    || beta.val() < 0.
                {
                    return Err(TenorVolError::InvalidCorrelation);
                }
                let one_minus_rho = T::one() - *rho_inf;
                let mut m = vec![vec![T::one(); n]; n];
                for i in 0..n {
                    for j in (i + 1)..n {
                        let dt = (start_times[i] - start_times[j]).abs();
                        let r = *rho_inf + one_minus_rho * (-*beta * dt).exp();
                        m[i][j] = r;
                        m[j][i] = r;
                    }
                }
                m
            }
            Self::Matrix(rows) => {
                if rows.len() != n || rows.iter().any(|r| r.len() != n) {
                    return Err(TenorVolError::InvalidCorrelation);
                }
                rows.clone()
            }
        };
        let min_eig = validate_correlation_psd(&mat)?;
        Ok((mat, min_eig))
    }
}

/// Verify that `mat` is finite, unit-diagonal, symmetric, bounded in `[-1, 1]`,
/// and positive semidefinite (allowing zero eigenvalues for rank-deficient PSD matrices).
/// Returns the smallest eigenvalue of the symmetrized primal matrix.
pub fn validate_correlation_psd<T: Real>(mat: &[Vec<T>]) -> Result<f64, TenorVolError> {
    let n = mat.len();
    if n == 0 || mat.iter().any(|r| r.len() != n) {
        return Err(TenorVolError::InvalidCorrelation);
    }
    crate::market_model::correlation_min_eigenvalue(n, CORR_TOL, |i, j| mat[i][j])
        .map_err(|_| TenorVolError::InvalidCorrelation)
}

/// Resolved short-tenor IBOR component inside a target long-tenor optionlet period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TenorOptionletComponent<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub fixing_date: Date,
    pub value_date: Date,
    pub maturity_date: Date,
    /// Base fixing expiry time on the volatility clock.
    pub fixing_time: f64,
    /// Subperiod start time on the volatility clock (used in stationary correlation).
    pub start_time: f64,
    /// Subperiod accrual fraction $\delta_i$ on the base index day counter.
    pub accrual: f64,
    /// Projected/historical base index forward rate $f_i$.
    pub forward: T,
    /// Frozen multiplicative-basis Jacobian weight $v_i = \frac{\delta_i(1 + \tau F)}{\tau(1 + \delta_i f_i)}$.
    pub weight: T,
}

/// Diagnostic breakdown of a transported target optionlet volatility query.
#[derive(Clone, Debug, PartialEq)]
pub struct TenorOptionletQuoteDetails<T: Real = f64> {
    pub strike: T,
    pub annual_normal_vol: T,
    pub component_strikes: Vec<T>,
    pub component_normal_vols: Vec<T>,
    pub min_correlation_eigenvalue: f64,
}

/// Frozen-basis optionlet transport section at one future target fixing date.
#[derive(Clone, Debug, PartialEq)]
pub struct TenorOptionletSection<T: Real = f64> {
    pub fixing_date: Date,
    pub target_value_date: Date,
    pub target_maturity_date: Date,
    pub schedule_start_date: Date,
    pub schedule_end_date: Date,
    pub target_expiry_time: f64,
    pub schedule_accrual: f64,
    pub target_forward: T,
    /// Frozen multiplicative basis $G = \frac{1 + \tau F}{\prod_i (1 + \delta_i f_i)}$.
    pub frozen_basis_factor: T,
    pub components: Vec<TenorOptionletComponent<T>>,
    correlation: Vec<Vec<T>>,
    min_correlation_eigenvalue: f64,
}

// The weights carry annual normal vols. Factor out their common scale
// before squaring when a representable volatility has an extreme variance.
fn transported_vol<T: Real>(
    weighted: &[T],
    corr: impl Fn(usize, usize) -> T,
) -> Result<T, TenorVolError> {
    let finite = |v: T| {
        v.all_lanes_finite()
            .then_some(v)
            .ok_or(TenorVolError::InvalidVolatility)
    };
    if let [a, b] = weighted {
        let v = ql_math::correlated_difference_std_dev(*a, -*b, corr(0, 1));
        if v.val() != 0. {
            return finite(v);
        }
    }
    let largest = weighted.iter().map(|w| w.val().abs()).fold(0., f64::max);
    let scale = if largest > 0. && !(1e-100..=1e100).contains(&largest) {
        largest
    } else {
        1.
    };
    let (mut var, mut diag_sum) = (T::zero(), 0.);
    for (i, &w) in weighted.iter().enumerate() {
        let wi = w / scale;
        let diag = wi * wi;
        diag_sum += diag.val();
        var += diag;
        for (j, &other) in weighted.iter().enumerate().skip(i + 1) {
            var += corr(i, j) * wi * (other / scale) * 2.;
        }
    }
    finite(var)?;
    if var.val() < -CORR_TOL * diag_sum {
        return Err(TenorVolError::InvalidCorrelation);
    }
    let refined =
        if weighted.len() > 2 && diag_sum > 0. && var.val() < f64::EPSILON.sqrt() * diag_sum {
            crate::market_model::hedge_deviation(weighted.len(), |i| weighted[i] / scale, corr)
        } else {
            None
        };
    let sd = refined.unwrap_or_else(|| var.max_val(T::zero()).sqrt());
    if sd.val() == 0. && var.has_nonzero_derivative_lanes() {
        return Err(OptionletError::NotIdentified.into());
    }
    finite(sd * scale)
}

impl<T: Real> TenorOptionletSection<T> {
    pub fn min_correlation_eigenvalue(&self) -> f64 {
        self.min_correlation_eigenvalue
    }

    pub fn correlation_matrix(&self) -> &[Vec<T>] {
        &self.correlation
    }

    /// Affine strike decomposition $k_i = f_i + \frac{K - F}{\sum_j v_j}$.
    pub fn component_strikes(&self, strike: T) -> Result<Vec<T>, TenorVolError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() || !self.target_forward.all_lanes_finite() {
                return Err(TenorVolError::InvalidVolatility);
            }
            if self.components.len() != self.correlation.len() {
                return Err(TenorVolError::InvalidCorrelation);
            }
            let mut sum_v = T::zero();
            for c in &self.components {
                if !c.forward.all_lanes_finite()
                    || !c.weight.all_lanes_finite()
                    || c.weight.val() <= 0.
                {
                    return Err(TenorVolError::InvalidAccrual);
                }
                sum_v += c.weight;
            }
            if !sum_v.all_lanes_finite() || sum_v.val() <= 0. {
                return Err(TenorVolError::InvalidAccrual);
            }
            let shift = (strike - self.target_forward) / sum_v;
            self.components
                .iter()
                .map(|c| {
                    let k = c.forward + shift;
                    k.all_lanes_finite()
                        .then_some(k)
                        .ok_or(TenorVolError::InvalidVolatility)
                })
                .collect()
        })
    }

    /// Transport base smile quotes `(fixing_date, strike) -> SwaptionVolQuote<T>` into
    /// a target annual normal volatility $\sigma_{N,\text{targ}}(K)$.
    pub fn volatility_with_details(
        &self,
        strike: T,
        mut base_smile: impl FnMut(Date, T) -> Result<SwaptionVolQuote<T>, TenorVolError>,
    ) -> Result<TenorOptionletQuoteDetails<T>, TenorVolError> {
        TapeScope::rollback_on_err(|| {
            let comp_strikes = self.component_strikes(strike)?;
            let n = self.components.len();
            let mut comp_vols = Vec::with_capacity(n);
            let mut weighted = Vec::with_capacity(n);
            for (c, &k_i) in self.components.iter().zip(&comp_strikes) {
                let q = base_smile(c.fixing_date, k_i)?;
                let sigma_n = to_normal_annual_vol(c.forward, k_i, c.fixing_time, q)?;
                comp_vols.push(sigma_n);
                weighted.push(c.weight * sigma_n);
            }
            let annual_normal_vol = transported_vol(&weighted, |i, j| self.correlation[i][j])?;
            Ok(TenorOptionletQuoteDetails {
                strike,
                annual_normal_vol,
                component_strikes: comp_strikes,
                component_normal_vols: comp_vols,
                min_correlation_eigenvalue: self.min_correlation_eigenvalue,
            })
        })
    }

    pub fn volatility(
        &self,
        strike: T,
        base_smile: impl FnMut(Date, T) -> Result<SwaptionVolQuote<T>, TenorVolError>,
    ) -> Result<T, TenorVolError> {
        Ok(self
            .volatility_with_details(strike, base_smile)?
            .annual_normal_vol)
    }
}

/// Dated short-index to long-index IBOR optionlet smile transporter.
#[derive(Clone, Debug)]
pub struct TenorOptionletTransport {
    base_index: Arc<RateIndex>,
    target_index: Arc<RateIndex>,
    base_months: i32,
    target_months: i32,
    vol_reference: Date,
    vol_clock: DayCounter,
}

impl TenorOptionletTransport {
    pub fn new(
        base_index: Arc<RateIndex>,
        target_index: Arc<RateIndex>,
        vol_reference: Date,
        vol_clock: DayCounter,
    ) -> Result<Self, TenorVolError> {
        if base_index.is_overnight() || target_index.is_overnight() {
            return Err(TenorVolError::InvalidIndex);
        }
        let (base_months, target_months) =
            check_divisible_months(base_index.tenor(), target_index.tenor())?;
        Ok(Self {
            base_index,
            target_index,
            base_months,
            target_months,
            vol_reference,
            vol_clock,
        })
    }

    pub fn base_index(&self) -> &Arc<RateIndex> {
        &self.base_index
    }

    pub fn target_index(&self) -> &Arc<RateIndex> {
        &self.target_index
    }

    pub fn vol_reference(&self) -> Date {
        self.vol_reference
    }

    pub fn vol_clock(&self) -> &DayCounter {
        &self.vol_clock
    }

    pub fn subperiod_count(&self) -> usize {
        (self.target_months / self.base_months) as usize
    }

    /// Resolve dates, forwards, frozen-basis Jacobian weights, and checked PSD correlation
    /// for a strictly future target fixing date.
    pub fn section<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        fixing_date: Date,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        correlation: &TenorOptionletCorrelation<T>,
    ) -> Result<TenorOptionletSection<T>, TenorVolError> {
        TapeScope::rollback_on_err(|| {
            if fixing_date <= base_market.as_of
                || fixing_date <= target_market.as_of
                || fixing_date <= self.vol_reference
            {
                return Err(TenorVolError::NonFutureFixing(fixing_date));
            }
            let target_expiry_time =
                self.vol_clock
                    .year_fraction(self.vol_reference, fixing_date, None, None);
            if !target_expiry_time.is_finite() || target_expiry_time <= 0. {
                return Err(TenorVolError::NonFutureFixing(fixing_date));
            }

            let target_obs = self.target_index.resolve(fixing_date)?;
            let target_forward = self.target_index.fixing(
                fixing_date,
                target_market.as_of,
                target_market.policy,
                target_market.history,
                target_market.forward,
                target_market.curve_clock,
            )?;

            let base_cal = Arc::new(self.base_index.fixing_calendar().clone());
            let base_fix0 = base_cal.try_adjust(fixing_date, BusinessDayConvention::Following)?;
            let schedule_start_date = self.base_index.value_date(base_fix0)?;
            let schedule_end_date = base_cal.try_advance(
                schedule_start_date,
                self.target_index.tenor(),
                BusinessDayConvention::Unadjusted,
                false,
            )?;
            let schedule_accrual = self.target_index.day_counter().year_fraction(
                schedule_start_date,
                schedule_end_date,
                None,
                None,
            );
            let gross_target = T::one() + target_forward * schedule_accrual;
            if !schedule_accrual.is_finite()
                || schedule_accrual <= 0.
                || !gross_target.all_lanes_finite()
                || gross_target.val() <= 0.
            {
                return Err(TenorVolError::InvalidAccrual);
            }

            let schedule = ScheduleBuilder::new(
                schedule_start_date,
                schedule_end_date,
                self.base_index.tenor(),
                base_cal,
            )
            .convention(BusinessDayConvention::ModifiedFollowing)
            .termination_convention(BusinessDayConvention::Unadjusted)
            .rule(DateGenerationRule::Backward)
            .end_of_month(false)
            .try_build()?;

            let expected_n = self.subperiod_count();
            if schedule.len() != expected_n + 1 {
                return Err(TenorVolError::InvalidAccrual);
            }

            let mut components = Vec::with_capacity(expected_n);
            let mut start_times = Vec::with_capacity(expected_n);
            let mut prod_gross = T::one();
            for w in schedule.dates().windows(2) {
                let (accrual_start, accrual_end) = (w[0], w[1]);
                let comp_fixing = self.base_index.fixing_date(accrual_start)?;
                if comp_fixing <= self.vol_reference {
                    return Err(TenorVolError::NonFutureFixing(comp_fixing));
                }
                let obs = self.base_index.resolve(comp_fixing)?;
                let fixing_time =
                    self.vol_clock
                        .year_fraction(self.vol_reference, comp_fixing, None, None);
                let start_time =
                    self.vol_clock
                        .year_fraction(self.vol_reference, accrual_start, None, None);
                let accrual = self.base_index.day_counter().year_fraction(
                    accrual_start,
                    accrual_end,
                    None,
                    None,
                );
                if !fixing_time.is_finite()
                    || fixing_time <= 0.
                    || !start_time.is_finite()
                    || !accrual.is_finite()
                    || accrual <= 0.
                {
                    return Err(TenorVolError::InvalidAccrual);
                }
                let forward = self.base_index.fixing(
                    comp_fixing,
                    base_market.as_of,
                    base_market.policy,
                    base_market.history,
                    base_market.forward,
                    base_market.curve_clock,
                )?;
                let gross_i = T::one() + forward * accrual;
                if !gross_i.all_lanes_finite() || gross_i.val() <= 0. {
                    return Err(TenorVolError::InvalidAccrual);
                }
                prod_gross *= gross_i;
                let weight = gross_target * (accrual / schedule_accrual) / gross_i;
                if !weight.all_lanes_finite() || weight.val() <= 0. {
                    return Err(TenorVolError::InvalidAccrual);
                }
                start_times.push(start_time);
                components.push(TenorOptionletComponent {
                    accrual_start,
                    accrual_end,
                    fixing_date: comp_fixing,
                    value_date: obs.value_date,
                    maturity_date: obs.maturity_date,
                    fixing_time,
                    start_time,
                    accrual,
                    forward,
                    weight,
                });
            }
            let frozen_basis_factor = gross_target / prod_gross;
            if !frozen_basis_factor.all_lanes_finite() || frozen_basis_factor.val() <= 0. {
                return Err(TenorVolError::InvalidAccrual);
            }
            let (corr_mat, min_eig) = correlation.materialize(&start_times)?;

            Ok(TenorOptionletSection {
                fixing_date,
                target_value_date: target_obs.value_date,
                target_maturity_date: target_obs.maturity_date,
                schedule_start_date,
                schedule_end_date,
                target_expiry_time,
                schedule_accrual,
                target_forward,
                frozen_basis_factor,
                components,
                correlation: corr_mat,
                min_correlation_eigenvalue: min_eig,
            })
        })
    }

    /// Value a target `DatedCapFloor` using transported annual normal volatilities for
    /// future fixings while delegating past/same-day fixings to `DatedCapFloor`'s
    /// deterministic intrinsic settlement logic.
    #[allow(clippy::too_many_arguments)]
    pub fn price_capfloor<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        trade: &DatedCapFloor<T>,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        correlation: &TenorOptionletCorrelation<T>,
        mut base_smile: impl FnMut(Date, T) -> Result<SwaptionVolQuote<T>, TenorVolError>,
    ) -> Result<DatedCapFloorValue<T>, TenorVolError> {
        let first = trade
            .optionlets()
            .first()
            .ok_or(TenorVolError::InvalidIndex)?;
        if *first.coupon.index() != *self.target_index {
            return Err(TenorVolError::InvalidIndex);
        }
        let mut transport_err: Option<TenorVolError> = None;
        let res = trade.price(
            target_market,
            discount,
            discount_clock,
            dates,
            OptionletModel::Normal,
            self.vol_reference,
            &self.vol_clock,
            |fixing, strike| {
                let sec = match self.section(fixing, base_market, target_market, correlation) {
                    Ok(s) => s,
                    Err(e) => {
                        transport_err = Some(e);
                        return Err(OptionletError::InvalidInput);
                    }
                };
                match sec.volatility(strike, &mut base_smile) {
                    Ok(v) => Ok(v),
                    Err(e) => {
                        transport_err = Some(e);
                        Err(OptionletError::InvalidInput)
                    }
                }
            },
        );
        if let Some(e) = transport_err {
            return Err(e);
        }
        Ok(res?)
    }
}

/// Target long-tenor optionlet volatility observation for $(\rho_\infty, \beta)$ calibration.
#[derive(Clone, Debug)]
pub struct TenorCorrelationTarget {
    pub target_index: Arc<RateIndex>,
    pub fixing_date: Date,
    /// Target strike; `None` selects the target index's ATM forward at `fixing_date`.
    pub strike: Option<f64>,
    /// Observed target annual Bachelier normal volatility.
    pub target_normal_vol: f64,
}

/// Configuration for checked two-parameter $(\rho_\infty, \beta)$ correlation calibration.
#[derive(Clone, Debug)]
pub struct TenorCorrelationFitConfig {
    pub initial_guesses: Vec<(f64, f64)>,
    pub rho_bounds: (f64, f64),
    pub beta_bounds: (f64, f64),
    pub max_iterations: usize,
    pub optimizer_tolerance: f64,
    pub max_quote_error: f64,
    /// Minimum acceptable `s_min / s_max` ratio of the $(\rho_\infty, \beta)$ Jacobian.
    pub rank_tolerance: f64,
}

impl Default for TenorCorrelationFitConfig {
    fn default() -> Self {
        Self {
            initial_guesses: vec![(0.4, 1.0), (0.2, 0.5), (0.6, 2.0), (0.0, 1.0)],
            rho_bounds: (-0.95, 0.999),
            beta_bounds: (1e-6, 25.0),
            max_iterations: 300,
            optimizer_tolerance: 1e-13,
            max_quote_error: 1e-4,
            rank_tolerance: 1e-6,
        }
    }
}

/// Result of checked $(\rho_\infty, \beta)$ tenor-basis correlation calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct TenorCorrelationFitResult {
    pub rho_inf: f64,
    pub beta: f64,
    pub model_vols: Vec<f64>,
    pub residuals: Vec<f64>,
    pub max_abs_error: f64,
    pub rms_error: f64,
    /// Singular values $[s_1, s_2]$ of $\partial \sigma_{\text{model}} / \partial (\rho_\infty, \beta)$.
    pub singular_values: [f64; 2],
    pub condition_number: f64,
    pub min_correlation_eigenvalue: f64,
}

struct PrecomputedTarget {
    weighted_vols: Vec<f64>,
    start_times: Vec<f64>,
    observed: f64,
}

impl PrecomputedTarget {
    fn eval<T: Real>(&self, rho_inf: T, beta: T) -> Result<T, TenorVolError> {
        let ws = self
            .weighted_vols
            .iter()
            .map(|&v| T::from_f64(v))
            .collect::<Vec<_>>();
        let one_minus_rho = T::one() - rho_inf;
        transported_vol(&ws, |i, j| {
            let dt = (self.start_times[i] - self.start_times[j]).abs();
            rho_inf + one_minus_rho * (-beta * dt).exp()
        })
    }
}

/// Calibrate $R_{ij} = \rho_\infty + (1 - \rho_\infty)e^{-\beta |t_i - t_j|}$ across
/// multi-tenor/multi-strike optionlet observations, enforcing PSD correlation matrices
/// and full 2-parameter Jacobian rank (rejecting rank-1 single-gap 6M-only targets).
#[allow(clippy::too_many_arguments)]
pub fn calibrate_tenor_optionlet_correlation<
    Fb: YieldTermStructure<f64> + ?Sized,
    Ft: YieldTermStructure<f64> + ?Sized,
>(
    base_index: Arc<RateIndex>,
    vol_reference: Date,
    vol_clock: DayCounter,
    base_market: &IndexMarket<'_, Fb>,
    targets: &[(TenorCorrelationTarget, &IndexMarket<'_, Ft>)],
    mut base_smile: impl FnMut(Date, f64) -> Result<SwaptionVolQuote<f64>, TenorVolError>,
    cfg: &TenorCorrelationFitConfig,
) -> Result<TenorCorrelationFitResult, TenorVolError> {
    if targets.len() < 2 {
        return Err(TenorVolError::RankDeficient);
    }
    if cfg.initial_guesses.is_empty()
        || cfg
            .initial_guesses
            .iter()
            .chain([&cfg.rho_bounds, &cfg.beta_bounds])
            .any(|(a, b)| !a.is_finite() || !b.is_finite())
        || cfg.max_iterations == 0
        || !cfg.optimizer_tolerance.is_finite()
        || cfg.optimizer_tolerance <= 0.
        || !cfg.max_quote_error.is_finite()
        || cfg.max_quote_error <= 0.
        || !cfg.rank_tolerance.is_finite()
        || cfg.rank_tolerance <= 0.
        || cfg.rho_bounds.0 >= cfg.rho_bounds.1
        || cfg.rho_bounds.0 < -1.
        || cfg.rho_bounds.1 >= 1.
        || cfg.beta_bounds.0 < 0.
        || cfg.beta_bounds.0 >= cfg.beta_bounds.1
    {
        return Err(TenorVolError::InvalidCorrelation);
    }

    let identity_corr = TenorOptionletCorrelation::ExponentialDecay {
        rho_inf: 0.5,
        beta: 0.5,
    };
    let mut rows = Vec::with_capacity(targets.len());
    for (t, target_market) in targets {
        if !t.target_normal_vol.is_finite() || t.target_normal_vol <= 0. {
            return Err(TenorVolError::InvalidVolatility);
        }
        let m_base = month_tenor(base_index.tenor())?;
        let m_targ = month_tenor(t.target_index.tenor())?;
        if m_targ <= m_base || m_targ % m_base != 0 {
            return Err(TenorVolError::IncompatibleTenors {
                base_months: m_base,
                target_months: m_targ,
            });
        }
        let transport = TenorOptionletTransport::new(
            base_index.clone(),
            t.target_index.clone(),
            vol_reference,
            vol_clock.clone(),
        )?;
        let sec = transport.section(t.fixing_date, base_market, target_market, &identity_corr)?;
        let strike = t.strike.unwrap_or(sec.target_forward);
        let details = sec.volatility_with_details(strike, &mut base_smile)?;
        let weighted_vols = sec
            .components
            .iter()
            .zip(&details.component_normal_vols)
            .map(|(c, &s)| c.weight * s)
            .collect::<Vec<_>>();
        let start_times = sec
            .components
            .iter()
            .map(|c| c.start_time)
            .collect::<Vec<_>>();
        rows.push(PrecomputedTarget {
            weighted_vols,
            start_times,
            observed: t.target_normal_vol,
        });
    }

    // Scale all rows together so the least-squares objective and its
    // Jacobian have the same size regardless of the volatility units.
    let unit = rows.iter().map(|row| row.observed).fold(0., f64::max);
    let scale = 1e2;
    let (rho_lo, rho_hi) = cfg.rho_bounds;
    let (beta_lo, beta_hi) = cfg.beta_bounds;
    let box_cfg = LbfgsbConfig {
        lower: vec![rho_lo, beta_lo],
        upper: vec![rho_hi, beta_hi],
        max_iterations: cfg.max_iterations,
        projected_gradient_tol: cfg.optimizer_tolerance,
        relative_f_tol: 1e-15,
        ..Default::default()
    };

    let eval_raw = |rho: f64, beta: f64| -> Option<(DVector<f64>, DMatrix<f64>)> {
        let r_ad = Dual::<2>::variable(rho, 0);
        let b_ad = Dual::<2>::variable(beta, 1);
        let mut res = DVector::zeros(rows.len());
        let mut jac = DMatrix::zeros(rows.len(), 2);
        for (i, row) in rows.iter().enumerate() {
            let v = row.eval(r_ad, b_ad).ok()?;
            if v.val <= 0. {
                return None;
            }
            res[i] = (v.val - row.observed) / unit;
            jac[(i, 0)] = v.d[0] / unit;
            jac[(i, 1)] = v.d[1] / unit;
            if !res[i].is_finite() || !jac[(i, 0)].is_finite() || !jac[(i, 1)].is_finite() {
                return None;
            }
        }
        Some((res, jac))
    };

    let mut best_params: Option<(f64, f64, f64)> = None;
    for &(r0, b0) in &cfg.initial_guesses {
        let start = [r0.clamp(rho_lo, rho_hi), b0.clamp(beta_lo, beta_hi)];
        let candidate = minimize_lbfgsb(&start, &box_cfg, |x| {
            let Some((res, jac)) = eval_raw(x[0], x[1]) else {
                return Err(ql_math::LbfgsbError::NonFiniteEvaluation);
            };
            let s2 = scale * scale;
            let obj = 0.5 * s2 * res.dot(&res);
            let grad = vec![s2 * jac.column(0).dot(&res), s2 * jac.column(1).dot(&res)];
            Ok((obj, grad))
        })
        .ok()
        .map(|sol| (sol.solution[0], sol.solution[1]))
        .unwrap_or((start[0], start[1]));

        // Polish interior candidate with Levenberg-Marquardt in smooth box coordinates.
        let to_u = |val: f64, lo: f64, hi: f64| {
            let p = ((val - lo) / (hi - lo)).clamp(1e-9, 1. - 1e-9);
            (p / (1. - p)).ln()
        };
        let u0 = DVector::from_vec(vec![
            to_u(candidate.0, rho_lo, rho_hi),
            to_u(candidate.1, beta_lo, beta_hi),
        ]);
        let polished = levenberg_marquardt(
            u0,
            |u| {
                let s0 = 1. / (1. + (-u[0]).exp());
                let s1 = 1. / (1. + (-u[1]).exp());
                let rho = rho_lo + (rho_hi - rho_lo) * s0;
                let beta = beta_lo + (beta_hi - beta_lo) * s1;
                let drho = (rho_hi - rho_lo) * s0 * (1. - s0);
                let dbeta = (beta_hi - beta_lo) * s1 * (1. - s1);
                if let Some((res, jac)) = eval_raw(rho, beta) {
                    let mut j_u = DMatrix::zeros(rows.len(), 2);
                    for i in 0..rows.len() {
                        j_u[(i, 0)] = jac[(i, 0)] * drho * scale;
                        j_u[(i, 1)] = jac[(i, 1)] * dbeta * scale;
                    }
                    (res * scale, j_u)
                } else {
                    (
                        DVector::from_element(rows.len(), f64::NAN),
                        DMatrix::zeros(rows.len(), 2),
                    )
                }
            },
            cfg.optimizer_tolerance,
            cfg.max_iterations,
        )
        .ok()
        .map(|u| {
            let s0 = 1. / (1. + (-u[0]).exp());
            let s1 = 1. / (1. + (-u[1]).exp());
            (
                rho_lo + (rho_hi - rho_lo) * s0,
                beta_lo + (beta_hi - beta_lo) * s1,
            )
        });

        for (rho, beta) in [Some(candidate), polished].into_iter().flatten() {
            if let Some((res, _)) = eval_raw(rho, beta) {
                let sse = res.dot(&res);
                if sse.is_finite() && best_params.is_none_or(|(_, _, best_sse)| sse < best_sse) {
                    best_params = Some((rho, beta, sse));
                }
            }
        }
    }

    let (rho_inf, beta, _) = best_params.ok_or(TenorVolError::NoConvergence)?;
    let (res, jac) = eval_raw(rho_inf, beta).ok_or(TenorVolError::NoConvergence)?;

    let corr = TenorOptionletCorrelation::ExponentialDecay { rho_inf, beta };
    let mut min_eig = f64::INFINITY;
    for row in &rows {
        let (_, eig) = corr.materialize(&row.start_times)?;
        min_eig = min_eig.min(eig);
    }

    let max_abs_error = res.amax() * unit;
    let rms_error = (res.dot(&res) / rows.len() as f64).sqrt() * unit;
    if !max_abs_error.is_finite() || !rms_error.is_finite() || max_abs_error > cfg.max_quote_error {
        return Err(TenorVolError::NoConvergence);
    }

    let sv = jac.svd(false, false).singular_values;
    let (s_max, s_min) = (sv[0], sv[1]);
    let singular_values = [s_max * unit, s_min * unit];
    if !s_max.is_finite()
        || !s_min.is_finite()
        || s_max <= 0.
        || s_min <= cfg.rank_tolerance * s_max
        || !singular_values[0].is_finite()
        || singular_values[1] <= 0.
    {
        return Err(TenorVolError::RankDeficient);
    }

    let residuals = res.iter().map(|e| e * unit).collect::<Vec<_>>();
    let model_vols = rows
        .iter()
        .zip(&residuals)
        .map(|(r, &e)| r.observed + e)
        .collect::<Vec<_>>();

    Ok(TenorCorrelationFitResult {
        rho_inf,
        beta,
        model_vols,
        residuals,
        max_abs_error,
        rms_error,
        singular_values,
        condition_number: s_max / s_min,
        min_correlation_eigenvalue: min_eig,
    })
}

/// Explicit opt-in adapter matching QuantLib's `StrippedOptionletAdapter::smileSection`:
/// linear interpolation in fixing time at each grid strike, followed by a cubic spline
/// in strike with 4-point Lagrange boundary derivatives (or natural spline if `< 4` strikes).
#[derive(Clone, Debug)]
pub struct LagrangeCubicOptionletSmile {
    reference: Date,
    clock: DayCounter,
    strikes: Vec<f64>,
    strike_columns: Vec<LinearInterpolator<f64>>,
    model: OptionletModel<f64>,
}

impl LagrangeCubicOptionletSmile {
    pub fn new(
        reference: Date,
        clock: DayCounter,
        fixing_dates: Vec<Date>,
        strikes: Vec<f64>,
        rows: Vec<Vec<f64>>,
        model: OptionletModel<f64>,
    ) -> Result<Self, TenorVolError> {
        if matches!(model,OptionletModel::ShiftedLognormal{shift} if !shift.is_finite() || shift<0.)
        {
            return Err(OptionletError::InvalidInput.into());
        }
        if fixing_dates.len() < 2
            || strikes.len() < 2
            || rows.len() != fixing_dates.len()
            || fixing_dates[0] <= reference
            || fixing_dates.windows(2).any(|w| w[0] >= w[1])
            || strikes.iter().any(|k| !k.is_finite())
            || strikes.windows(2).any(|w| w[0] >= w[1])
            || rows
                .iter()
                .any(|r| r.len() != strikes.len() || r.iter().any(|&v| !v.is_finite() || v < 0.))
        {
            return Err(TenorVolError::InvalidVolatility);
        }
        let times: Vec<f64> = fixing_dates
            .iter()
            .map(|&d| clock.year_fraction(reference, d, None, None))
            .collect();
        if times[0] <= 0.
            || times.iter().any(|t| !t.is_finite())
            || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(TenorVolError::InvalidVolatility);
        }
        let mut strike_columns = Vec::with_capacity(strikes.len());
        for j in 0..strikes.len() {
            let col: Vec<f64> = rows.iter().map(|r| r[j]).collect();
            let interp = LinearInterpolator::try_new(times.clone(), col)
                .map_err(|_| TenorVolError::InvalidVolatility)?;
            strike_columns.push(interp);
        }
        Ok(Self {
            reference,
            clock,
            strikes,
            strike_columns,
            model,
        })
    }

    pub fn from_stripped_surface(
        surface: &crate::StrippedOptionletSurface,
        model: OptionletModel<f64>,
    ) -> Result<Self, TenorVolError> {
        let dates = surface.dates().to_vec();
        let strikes = surface.strikes().to_vec();
        let mut rows = Vec::with_capacity(dates.len());
        for &d in &dates {
            let mut row = Vec::with_capacity(strikes.len());
            for &k in &strikes {
                row.push(surface.volatility(d, k, true)?);
            }
            rows.push(row);
        }
        Self::new(
            surface.reference_date(),
            surface.clock().clone(),
            dates,
            strikes,
            rows,
            model,
        )
    }

    pub fn quote<T: Real>(
        &self,
        fixing_date: Date,
        strike: T,
    ) -> Result<SwaptionVolQuote<T>, TenorVolError> {
        TapeScope::rollback_on_err(|| {
            if fixing_date <= self.reference || !strike.all_lanes_finite() {
                return Err(TenorVolError::NonFutureFixing(fixing_date));
            }
            let t = self
                .clock
                .year_fraction(self.reference, fixing_date, None, None);
            if !t.is_finite() || t <= 0. {
                return Err(TenorVolError::NonFutureFixing(fixing_date));
            }
            let vols_at_t: Vec<f64> = self.strike_columns.iter().map(|c| c.eval(t)).collect();
            let vol = eval_lagrange_cubic_spline(&self.strikes, &vols_at_t, strike)?;
            if !vol.all_lanes_finite() || vol.val() < 0. {
                return Err(TenorVolError::InvalidVolatility);
            }
            let model = match self.model {
                OptionletModel::Normal => OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                    shift: T::from_f64(shift),
                },
            };
            Ok(SwaptionVolQuote {
                model,
                volatility: vol,
            })
        })
    }
}

fn lagrange_cubic_end_derivative(xs: &[f64], ys: &[f64], x_eval: f64) -> f64 {
    let mut deriv = 0.;
    for (i, (&xi, &yi)) in xs.iter().zip(ys).enumerate().take(4) {
        let mut sum = 0.;
        for m in 0..4 {
            if m == i {
                continue;
            }
            let mut prod = 1.;
            for (k, &xk) in xs.iter().enumerate().take(4) {
                if k != i && k != m {
                    prod *= x_eval - xk;
                }
            }
            sum += prod;
        }
        let mut denom = 1.;
        for (k, &xk) in xs.iter().enumerate().take(4) {
            if k != i {
                denom *= xi - xk;
            }
        }
        deriv += yi * sum / denom;
    }
    deriv
}

fn eval_lagrange_cubic_spline<T: Real>(x: &[f64], y: &[f64], z: T) -> Result<T, TenorVolError> {
    let n = x.len();
    if n < 4 {
        let spline =
            NaturalCubicSpline::try_new(x.to_vec(), y.iter().map(|&v| T::from_f64(v)).collect())
                .map_err(|_| TenorVolError::InvalidVolatility)?;
        return Ok(spline.eval(z));
    }
    let mut dx = vec![0.; n - 1];
    let mut s = vec![0.; n - 1];
    for i in 0..(n - 1) {
        dx[i] = x[i + 1] - x[i];
        s[i] = (y[i + 1] - y[i]) / dx[i];
    }
    let mut sub = vec![0.; n - 1];
    let mut diag = vec![1.; n];
    let mut sup = vec![0.; n - 1];
    let mut rhs = vec![0.; n];

    rhs[0] = lagrange_cubic_end_derivative(&x[..4], &y[..4], x[0]);
    for i in 1..(n - 1) {
        sub[i - 1] = dx[i];
        diag[i] = 2. * (dx[i] + dx[i - 1]);
        sup[i] = dx[i - 1];
        rhs[i] = 3. * (dx[i] * s[i - 1] + dx[i - 1] * s[i]);
    }
    rhs[n - 1] = lagrange_cubic_end_derivative(&x[n - 4..], &y[n - 4..], x[n - 1]);

    let mut tmp = vec![0.; n];
    let mut scratch = vec![0.; n];
    solve_tridiagonal(&sub, &diag, &sup, &rhs, &mut tmp, &mut scratch);
    if tmp.iter().any(|x| !x.is_finite()) {
        return Err(TenorVolError::InvalidVolatility);
    }

    let zv = z.val();
    let idx = if zv <= x[0] {
        0
    } else if zv >= x[n - 1] {
        n - 2
    } else {
        x.partition_point(|&xi| xi <= zv)
            .saturating_sub(1)
            .min(n - 2)
    };
    let h = dx[idx];
    let a = tmp[idx];
    let b = (3. * s[idx] - 2. * tmp[idx] - tmp[idx + 1]) / h;
    let c = (tmp[idx] + tmp[idx + 1] - 2. * s[idx]) / (h * h);
    let u = z - T::from_f64(x[idx]);
    Ok(T::from_f64(y[idx]) + u * (T::from_f64(a) + u * (T::from_f64(b) + u * T::from_f64(c))))
}
