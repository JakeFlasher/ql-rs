//! Dated Commodity Average Price Options (`DatedCommodityApo`), Commodity Spread Options
//! (`DatedCommoditySpreadOption`), and Schwartz-1F Jamshidian Commodity Swaptions
//! (`DatedCommoditySwaption`).

use crate::apo_moments::{
    RelativeVariance, centered_covariance, in_units, log_covariance, match_lognormal,
    quoted_covariance, vol_unit, weight_total,
};
use crate::spreads::{kirk_deviation, spread_gap};
use CommodityOptionError::{InvalidMarket, InvalidTerms, NumericalFailure};
use ql_ad::{Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d_iterated};
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure};
use ql_instruments::{BarrierType, OptionType, SwapType};
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::{AntitheticMean, AntitheticStats};
use ql_math::scaled_math::mul_ratio;
use ql_math::{PhiloxRng, gauss_hermite, newton_safe_solve_with_guess, probabilist_gauss_hermite};
use ql_time::{Date, DayCounter};
use ql_vol::{black76_with_difference, lognormal_spread_price};
use std::f64::consts::TAU;
use thiserror::Error;

const WEIGHT_SUM_TOL: f64 = 1e-10;
const DEFAULT_GH_ORDER: usize = 64;
const MIN_GH_ORDER: usize = 8;
const MAX_GH_ORDER: usize = 512;
const HALF_LINE_GH_SCALE: f64 = 0.25;

type Res<U> = Result<U, CommodityOptionError>;

/// Errors returned by [`DatedCommodityApo`], [`DatedCommoditySpreadOption`], and
/// [`DatedCommoditySwaption`].
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CommodityOptionError {
    #[error("invalid commodity option terms or dates: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid commodity market input or volatility: {0}")]
    InvalidMarket(&'static str),
    #[error("numerical solver or factorization failed: {0}")]
    NumericalFailure(&'static str),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

// --- Shared Schwartz 1-Factor Model & Numerical Primitives ---

/// Curve-consistent Schwartz (1997) 1-factor log-OU commodity model:
/// $d\ln F(t,T) = -\frac{1}{2}\sigma^2 e^{-2\kappa(T-t)}\,dt + \sigma e^{-\kappa(T-t)}\,dW_t$,
/// smooth across $\kappa \to 0$ via Maclaurin-lifted `decay_ratio`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schwartz1FParams<T: Real = f64> {
    pub kappa: T,
    pub sigma: T,
}

impl<T: Real> Schwartz1FParams<T> {
    pub fn new(kappa: T, sigma: T) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let p = Self { kappa, sigma };
            p.validate()?;
            Ok(p)
        })
    }

    pub fn validate(&self) -> Res<()> {
        if is_nonneg(self.kappa) && is_nonneg(self.sigma) {
            Ok(())
        } else {
            Err(InvalidMarket("Schwartz 1F requires kappa >= 0, sigma >= 0"))
        }
    }

    /// Variance of $x_t = \int_0^t \sigma e^{-\kappa(t-u)}\,dW_u$: $\sigma^2 t\,\mathrm{decay\_ratio}(2\kappa t)$.
    pub fn state_variance(&self, t: f64) -> Res<T> {
        self.log_futures_covariance(t, t, t, t)
    }

    /// Samuelson loading $e^{-\kappa(T - t)}$ of $\ln F(t, T)$ on $x_t$.
    pub fn futures_loading(&self, t: f64, maturity: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite() || !maturity.is_finite() || t < 0.0 || maturity < t {
                return Err(InvalidTerms("require 0 <= t <= maturity"));
            }
            fin((-self.kappa * (maturity - t)).exp())
        })
    }

    /// Exact Schwartz 1F log-futures covariance
    /// $\sigma^2 e^{-\kappa(T_i + T_j - 2 t_{\min})} t_{\min}\,\mathrm{decay\_ratio}(2\kappa t_{\min})$,
    /// smooth across $\kappa \to 0$ and overflow-free for large $\kappa$.
    pub fn log_futures_covariance(&self, t_i: f64, mat_i: f64, t_j: f64, mat_j: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let ok = [t_i, mat_i, t_j, mat_j].iter().all(|x| x.is_finite())
                && t_i >= 0.0
                && t_j >= 0.0
                && mat_i >= t_i
                && mat_j >= t_j;
            if !ok {
                return Err(InvalidTerms("require 0 <= t <= T"));
            }
            let t_min = t_i.min(t_j);
            if t_min == 0.0 {
                return Ok(T::zero());
            }
            fin(self.covariance(t_min, mat_i, mat_j, T::one(), T::one()))
        })
    }

    fn covariance(&self, t: f64, mat_i: f64, mat_j: f64, ui: T, uj: T) -> T {
        let span = (mat_i - t) + (mat_j - t);
        let (k, s) = (self.kappa, self.sigma);
        if ui.val() == 1.
            && uj.val() == 1.
            && crate::schwartz_smith::wide_ou_needed(k.val(), s.val(), t, span * 0.5)
        {
            let gap = (mat_i - t) * 0.5 + (mat_j - t) * 0.5;
            return crate::schwartz_smith::wide_ou_variance(
                k,
                s,
                T::from_f64(t),
                T::from_f64(gap),
                T::zero(),
                T::zero(),
            );
        }
        let scale = if ui.val() == 1. && uj.val() == 1. && s.val() <= 1e150 && k.val() * span < 700.
        {
            s * s * (-k * span).exp()
        } else {
            let v = |mat: f64, unit| in_units(s * (-k * (mat - t)).exp(), unit);
            v(mat_i, ui) * v(mat_j, uj)
        };
        scale * t * decay_ratio(k * (2. * t))
    }
}

fn fin<T: Real>(x: T) -> Res<T> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(NumericalFailure("non-finite"))
    }
}
fn is_pos<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}
fn is_nonneg<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}
fn sqrt_pos<T: Real>(x: T) -> T {
    if x.val() > 0.0 { x.sqrt() } else { T::zero() }
}
fn yf_nonneg(dc: &DayCounter, start: Date, end: Date) -> Res<f64> {
    if end < start {
        return Err(InvalidTerms("date precedes as_of"));
    }
    let t = ql_curves::curve_time(dc, start, end);
    if t.is_finite() && t >= 0.0 {
        Ok(t)
    } else {
        Err(InvalidTerms("invalid yf"))
    }
}
fn flip_opt(opt: OptionType) -> OptionType {
    if opt.is_call() {
        OptionType::Put
    } else {
        OptionType::Call
    }
}
fn opt_sign(opt: OptionType) -> f64 {
    if opt.is_call() { 1.0 } else { -1.0 }
}
fn intrinsic<T: Real>(opt: OptionType, diff: T) -> T {
    (diff * opt_sign(opt)).max_val(T::zero())
}
pub(crate) fn black_std<T: Real>(opt: OptionType, f: T, k: T, gap: T, sd: T) -> T {
    if k.val() <= 0.0 {
        return if opt.is_call() { gap } else { T::zero() };
    }
    if sd.val() <= 0.0 {
        return intrinsic(opt, gap);
    }
    black76_with_difference(f, k, gap, sd, T::one(), opt.is_call())
}
fn step_payoff<T: Real>(diff: T, opt: OptionType, cash: T, sd: Option<T>) -> Res<T> {
    let s = diff.val() * opt_sign(opt);
    if s > 0.0 {
        Ok(cash)
    } else if s < 0.0 {
        Ok(T::zero())
    } else if diff.has_nonzero_derivative_lanes()
        || sd.is_some_and(|v| v.has_nonzero_derivative_lanes())
    {
        Err(NumericalFailure(
            "unidentified AD sensitivity at deterministic digital strike",
        ))
    } else {
        Ok(cash * 0.5)
    }
}
fn digital_std<T: Real>(opt: OptionType, f: T, k: T, gap: T, sd: T, cash: T) -> Res<T> {
    if sd.val() <= 0. {
        return step_payoff(gap, opt, cash, Some(sd));
    }
    Ok(ql_vol::black76_digital_with_difference(
        f,
        k,
        gap,
        sd,
        cash,
        opt.is_call(),
    ))
}
/// PSD lower-triangular Cholesky `L` (`L L^T = C`), zeroing rank-deficient pivots cleanly.
fn cholesky_psd<T: Real>(cov: &[T], m: usize) -> Res<Vec<T>> {
    let mut l = Vec::new();
    l.try_reserve_exact(cov.len())
        .map_err(|_| InvalidTerms("covariance matrix too large"))?;
    l.resize(cov.len(), T::zero());
    for j in 0..m {
        for i in j..m {
            let residual = (0..j).fold(cov[i * m + j], |a, p| {
                (-l[i * m + p]).mul_add(l[j * m + p], a)
            });
            if !residual.all_lanes_finite() {
                return Err(InvalidMarket("covariance matrix is not PSD"));
            }
            l[i * m + j] = residual;
        }
        let diag = l[j * m + j];
        let scale = cov[j * m + j].val().abs();
        // A zero pivot in a PSD matrix requires a zero residual column.
        // Scale each tolerance by its marginal variances to retain small volatilities.
        if diag.val() >= -1e-10 * scale
            && diag.val() <= 1e-14 * scale
            && (j + 1..m).all(|i| {
                l[i * m + j].val().abs() <= 1e-12 * scale.sqrt() * cov[i * m + i].val().abs().sqrt()
            })
        {
            for i in j..m {
                if l[i * m + j].has_nonzero_derivative_lanes() {
                    return Err(NumericalFailure(
                        "unidentified AD sensitivity at rank-deficient Cholesky pivot",
                    ));
                }
                l[i * m + j] = T::zero();
            }
            continue;
        }
        if diag.val() <= 0.0 {
            return Err(InvalidMarket("covariance matrix is not PSD"));
        }
        let ljj = diag.sqrt();
        l[j * m + j] = ljj;
        for i in (j + 1)..m {
            l[i * m + j] /= ljj;
        }
    }
    Ok(l)
}

fn validate_corr_matrix<T: Real>(corr: &[T], n: usize) -> Res<()> {
    if n.checked_mul(n) != Some(corr.len()) {
        return Err(InvalidMarket("corr matrix must be n x n"));
    }
    for i in 0..n {
        if !corr[i * n + i].all_lanes_finite() || (corr[i * n + i].val() - 1.0).abs() > 1e-12 {
            return Err(InvalidMarket("corr diagonal must equal 1"));
        }
        for j in 0..i {
            let (a, b) = (corr[i * n + j], corr[j * n + i]);
            if !a.all_lanes_finite() || !b.all_lanes_finite() || (a.val() - b.val()).abs() > 1e-12 {
                return Err(InvalidMarket("corr must be symmetric in [-1, 1]"));
            }
        }
    }
    let primal: Vec<f64> = corr.iter().map(|x| x.val()).collect();
    if !ql_math::consistent_correlation_loadings(n, |i, j| primal[i * n + j]) {
        return Err(InvalidMarket("invalid correlation loadings"));
    }
    if n == 3 && !ql_math::is_psd_correlation3(primal[3], primal[6], primal[7]) {
        return Err(InvalidMarket("correlation matrix is not PSD"));
    }
    cholesky_psd(&primal, n).map(|_| ())
}

// --- 1. DatedCommodityApo<T> ---

/// Weighted observation in a [`DatedCommodityApo`] or Asian [`CommoditySpreadLeg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommodityApoFixing<T: Real = f64> {
    pub fixing_date: Date,
    pub maturity_date: Date,
    pub weight: f64,
    pub forward: T,
    pub vol: Option<T>,
    pub realized: Option<T>,
}

impl<T: Real> CommodityApoFixing<T> {
    pub fn spot(fixing_date: Date, weight: f64, forward: T, vol: Option<T>) -> Self {
        Self::future(fixing_date, fixing_date, weight, forward, vol)
    }
    pub fn future(
        fixing_date: Date,
        maturity_date: Date,
        weight: f64,
        forward: T,
        vol: Option<T>,
    ) -> Self {
        Self {
            fixing_date,
            maturity_date,
            weight,
            forward,
            vol,
            realized: None,
        }
    }
    pub fn with_realized(mut self, realized: T) -> Self {
        self.realized = Some(realized);
        self
    }
    /// Normalize positive weights in place. Failure leaves every fixing unchanged.
    pub fn normalize_weights(fixings: &mut [Self]) -> Res<()> {
        if fixings.is_empty()
            || fixings
                .iter()
                .any(|f| !f.weight.is_finite() || f.weight <= 0.0)
        {
            return Err(InvalidTerms("weights must be non-empty and > 0"));
        }
        let (scale, sum) = weight_total(fixings.iter().map(|f| f.weight));
        let normalized = |weight: f64| (weight / scale) / sum;
        if fixings.iter().any(|f| normalized(f.weight) == 0.) {
            return Err(InvalidTerms("normalized fixing weight underflows"));
        }
        for fixing in fixings {
            fixing.weight = normalized(fixing.weight);
        }
        Ok(())
    }
}

/// Payoff per unit of quantity. Floor and cap apply to the geared option
/// payoff. A digital pays its cash amount once, independent of gearing,
/// conditional on the same exercise test. Deterministic equality pays half.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CommodityApoPayoff<T: Real = f64> {
    Vanilla { floor: Option<T>, cap: Option<T> },
    CashOrNothing { cash_payout: T },
}

impl<T: Real> Default for CommodityApoPayoff<T> {
    fn default() -> Self {
        Self::Vanilla {
            floor: None,
            cap: None,
        }
    }
}

/// Discrete knock-out barrier monitored on each fixing date of a [`DatedCommodityApo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommodityApoBarrier<T: Real = f64> {
    pub barrier_type: BarrierType,
    pub level: T,
    pub strict: bool,
    pub rebate: T,
}

impl<T: Real> CommodityApoBarrier<T> {
    fn ko(barrier_type: BarrierType, level: T) -> Self {
        Self {
            barrier_type,
            level,
            strict: false,
            rebate: T::zero(),
        }
    }
    pub fn up_and_out(level: T) -> Self {
        Self::ko(BarrierType::UpAndOut, level)
    }
    pub fn down_and_out(level: T) -> Self {
        Self::ko(BarrierType::DownAndOut, level)
    }
    fn validate(&self) -> Res<()> {
        let ok_ty = matches!(
            self.barrier_type,
            BarrierType::UpAndOut | BarrierType::DownAndOut
        );
        if !ok_ty || !is_pos(self.level) || !is_nonneg(self.rebate) {
            return Err(InvalidTerms("invalid knock-out barrier"));
        }
        Ok(())
    }
    fn is_breached(&self, gap: f64) -> bool {
        let signed = if self.barrier_type == BarrierType::UpAndOut {
            gap
        } else {
            -gap
        };
        if self.strict {
            signed > 0.
        } else {
            signed >= 0.
        }
    }
}

/// Covariance dynamics for [`DatedCommodityApo`] and Asian spread legs.
#[derive(Clone, Debug, PartialEq)]
pub enum CommodityApoModel<T: Real = f64> {
    TermFuturesVol { decorrelation_beta: T },
    TermFuturesVolMatrix { correlations: Vec<T> },
    Schwartz1F(Schwartz1FParams<T>),
}

impl<T: Real> CommodityApoModel<T> {
    fn validate(&self, n: usize) -> Res<()> {
        match self {
            Self::TermFuturesVol { decorrelation_beta } if !is_nonneg(*decorrelation_beta) => {
                Err(InvalidMarket("beta >= 0"))
            }
            Self::TermFuturesVol { .. } => Ok(()),
            Self::TermFuturesVolMatrix { correlations } => validate_corr_matrix(correlations, n),
            Self::Schwartz1F(p) => p.validate(),
        }
    }
}

/// Common-random-number Monte Carlo settings for [`DatedCommodityApo::price_monte_carlo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommodityApoMcConfig {
    /// Number of paths, at least two and at most 2^53 when simulation
    /// is needed. An odd antithetic count ends with one unpaired draw.
    pub paths: usize,
    pub seed: u64,
    pub antithetic: bool,
}

impl Default for CommodityApoMcConfig {
    fn default() -> Self {
        Self {
            paths: 32_768,
            seed: 42,
            antithetic: true,
        }
    }
}

/// Analytical Turnbull–Wakeman valuation result for [`DatedCommodityApo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCommodityApoValuation<T: Real = f64> {
    pub npv: T,
    pub discount_factor: T,
    pub accrued_average: T,
    pub future_first_moment: T,
    pub future_second_moment: T,
    pub expected_average: T,
    pub effective_strike: T,
    /// Matched deviation of the positive-time contribution. A zero-time
    /// forecast remains in the projected count and moments.
    pub matched_std_dev: T,
    pub effective_vol: T,
    pub realized_count: usize,
    pub future_count: usize,
    pub knocked_out_historically: bool,
}

/// Monte Carlo valuation result for [`DatedCommodityApo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCommodityApoMcValuation<T: Real = f64> {
    pub npv: T,
    pub std_error: f64,
    pub discount_factor: T,
    pub accrued_average: T,
    pub expected_average: T,
    pub effective_strike: T,
    pub knock_out_probability: f64,
    /// The requested count, or zero when no simulation was needed.
    pub paths_evaluated: usize,
}

/// Dated Commodity Average Price Option on $\bar{F} = \sum_{i=1}^n w_i F(t_i, T_i)$.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCommodityApo<T: Real = f64> {
    fixings: Vec<CommodityApoFixing<T>>,
    pub gearing: T,
    pub spread: T,
    pub strike: T,
    pub quantity: T,
    pub option_type: OptionType,
    pub payment_date: Date,
    pub payoff: CommodityApoPayoff<T>,
    pub barrier: Option<CommodityApoBarrier<T>>,
}

struct LiveFixing<T: Real> {
    orig_idx: usize,
    t_fix: f64,
    t_mat: f64,
    weight: f64,
    forward: T,
    vol: Option<T>,
}

struct SeasonedSplit<T: Real> {
    accrued: T,
    realized_count: usize,
    live: Vec<LiveFixing<T>>,
    knocked_out: bool,
}

impl<T: Real> SeasonedSplit<T> {
    // Keep publication and model time distinct. Analytic valuations can
    // shift zero-time forecasts into the strike. MC retains their slots.
    fn extract_immediate(&mut self) -> T {
        let mut amount = T::zero();
        self.live.retain(|f| {
            if f.t_fix == 0. {
                amount += f.forward * f.weight;
            }
            f.t_fix > 0.
        });
        amount
    }

    fn future_mean(&self) -> T {
        self.live
            .iter()
            .fold(T::zero(), |a, f| a + f.forward * f.weight)
    }
}

fn validate_fixings<T: Real>(fixings: &[CommodityApoFixing<T>], pay: Date) -> Res<()> {
    if fixings.is_empty() {
        return Err(InvalidTerms("empty fixings"));
    }
    let mut w_sum = 0.0_f64;
    for f in fixings {
        let bad_t = !f.weight.is_finite()
            || f.weight <= 0.0
            || f.maturity_date < f.fixing_date
            || f.fixing_date > pay;
        if bad_t {
            return Err(InvalidTerms("invalid fixing weight or dates"));
        }
        let bad_m = !is_pos(f.forward)
            || f.vol.is_some_and(|v| !is_nonneg(v))
            || f.realized.is_some_and(|r| !is_pos(r));
        if bad_m {
            return Err(InvalidMarket(
                "invalid fixing forward, vol, or realized price",
            ));
        }
        w_sum += f.weight;
    }
    if !w_sum.is_finite() || (w_sum - 1.0).abs() > WEIGHT_SUM_TOL {
        return Err(InvalidTerms("fixing weights must sum to 1.0"));
    }
    Ok(())
}

fn split_seasoned<T: Real>(
    fixings: &[CommodityApoFixing<T>],
    as_of: Date,
    dc: &DayCounter,
    fx: T,
    bar: Option<&CommodityApoBarrier<T>>,
) -> Res<SeasonedSplit<T>> {
    let (mut accrued, mut realized_count, mut knocked_out) = (T::zero(), 0, false);
    let mut live = Vec::new();
    for (orig_idx, f) in fixings.iter().enumerate() {
        if f.fixing_date <= as_of {
            let px = f.realized.ok_or(InvalidMarket("missing realized fixing"))? * fx;
            knocked_out |= bar.is_some_and(|b| b.is_breached(px.val() - b.level.val()));
            accrued += px * f.weight;
            realized_count += 1;
        } else {
            live.push(LiveFixing {
                orig_idx,
                t_fix: yf_nonneg(dc, as_of, f.fixing_date)?,
                t_mat: yf_nonneg(dc, as_of, f.maturity_date)?,
                weight: f.weight,
                forward: f.forward * fx,
                vol: f.vol,
            });
        }
    }
    Ok(SeasonedSplit {
        accrued,
        realized_count,
        live,
        knocked_out,
    })
}

/// A common scale for the quoted or Samuelson-decayed log loadings.
/// Ordinary covariance factors retain the original arithmetic and draw order.
fn fixing_unit<T: Real>(live: &[LiveFixing<T>], model: &CommodityApoModel<T>) -> Res<T> {
    let random = live.iter().filter(|f| f.t_fix > 0.);
    if let CommodityApoModel::Schwartz1F(p) = model {
        Ok(vol_unit(random.map(|f| {
            p.sigma * (-p.kappa.val() * (f.t_mat - f.t_fix)).exp()
        })))
    } else if random.clone().any(|f| f.vol.is_none()) {
        Err(InvalidMarket("missing vol"))
    } else {
        Ok(vol_unit(random.filter_map(|f| f.vol)))
    }
}

fn fixing_covariance<T: Real>(
    fi: &LiveFixing<T>,
    fj: &LiveFixing<T>,
    n: usize,
    model: &CommodityApoModel<T>,
    unit: T,
) -> T {
    if fi.t_fix == 0. || fj.t_fix == 0. {
        return T::zero();
    }
    let rho = match model {
        CommodityApoModel::TermFuturesVol { decorrelation_beta } => {
            (-*decorrelation_beta * (fi.t_mat - fj.t_mat).abs()).exp()
        }
        CommodityApoModel::TermFuturesVolMatrix { correlations } => {
            correlations[fi.orig_idx * n + fj.orig_idx]
        }
        CommodityApoModel::Schwartz1F(p) => {
            return p.covariance(fi.t_fix.min(fj.t_fix), fi.t_mat, fj.t_mat, unit, unit);
        }
    };
    let vol = |f: &LiveFixing<T>| in_units(f.vol.expect("checked by fixing_unit"), unit);
    quoted_covariance(vol(fi), vol(fj), rho, fi.t_fix.min(fj.t_fix))
}

// Log deviation and relative variance. A single future already has a
// lognormal law, so keep its loading even when its variance underflows.
fn tw_moments<T: Real>(
    live: &[LiveFixing<T>],
    n: usize,
    model: &CommodityApoModel<T>,
    m1: T,
) -> Res<(T, RelativeVariance<T>)> {
    if live.is_empty() {
        return Ok((T::zero(), RelativeVariance::zero()));
    }
    if !is_pos(m1) {
        return Err(NumericalFailure("m1 <= 0"));
    }
    if let [f] = live {
        let t = f.t_fix;
        let sd = match model {
            CommodityApoModel::TermFuturesVol { .. } => {
                f.vol.ok_or(InvalidMarket("missing vol"))? * t.sqrt()
            }
            CommodityApoModel::TermFuturesVolMatrix { correlations } => {
                let diagonal = correlations[f.orig_idx * n + f.orig_idx];
                f.vol.ok_or(InvalidMarket("missing vol"))? * sqrt_pos(diagonal * t)
            }
            CommodityApoModel::Schwartz1F(p) => {
                p.sigma
                    * p.futures_loading(t, f.t_mat)?
                    * sqrt_pos(decay_ratio(p.kappa * (2. * t)) * t)
            }
        };
        let mut rv = RelativeVariance::zero();
        rv.add(T::one(), T::one(), fin(sd * sd)?, 1.);
        return Ok((fin(sd)?, rv));
    }
    // Scale before multiplication. Neither the absolute variance nor the
    // covariance matrix is needed to price a spread of averages.
    let w: Vec<T> = live.iter().map(|f| f.forward * f.weight / m1).collect();
    let unit = fixing_unit(live, model)?;
    let (sd, rv) = match_lognormal(&w, unit, |i, j| {
        fixing_covariance(&live[i], &live[j], n, model, unit)
    });
    if !rv.valid() {
        return Err(NumericalFailure("var < 0"));
    }
    Ok((fin(sd)?, rv))
}

fn simulate_apo_mc<T: Real>(
    apo: &DatedCommodityApo<T>,
    sp: &SeasonedSplit<T>,
    model: &CommodityApoModel<T>,
    cfg: CommodityApoMcConfig,
) -> Res<(T, f64, f64, usize)> {
    // Every consecutive integer count must be exact for the online moments.
    if cfg.paths as u64 > 1_u64 << f64::MANTISSA_DIGITS {
        return Err(InvalidTerms("MC path count exceeds exact f64 range"));
    }
    let m = sp.live.len();
    let unit = fixing_unit(&sp.live, model)?;
    let len = m
        .checked_mul(m)
        .ok_or(InvalidTerms("covariance matrix too large"))?;
    let mut cov = Vec::new();
    cov.try_reserve_exact(len)
        .map_err(|_| InvalidTerms("covariance matrix too large"))?;
    cov.resize(len, T::zero());
    for i in 0..m {
        for j in 0..=i {
            cov[i * m + j] =
                fixing_covariance(&sp.live[i], &sp.live[j], apo.fixings.len(), model, unit);
        }
    }
    let mut chol = cholesky_psd(&cov, m)?;
    if unit.val() != 1. {
        for x in &mut chol {
            *x *= unit;
        }
        for i in 0..m {
            cov[i * m + i] *= unit * unit;
        }
    }
    let drift: Vec<T> = (0..m).map(|i| -cov[i * m + i] * 0.5).collect();
    // If exp(shock) rounds to one, accumulate the signed moves around
    // the forward average instead. This also resolves barrier ties.
    let centered = chol.iter().all(|v| v.val().abs() < 1e-12);
    let initial = if centered {
        apo.cash_gap(sp.future_mean(), sp.accrued)
    } else {
        T::zero()
    };
    let rng = PhiloxRng::new(cfg.seed);
    let mut z_buf = vec![0.0_f64; m];
    let eval = |zv: &[f64], sgn: f64| -> Res<(T, bool)> {
        let (mut avg_fut, mut ko) = (T::zero(), false);
        for i in 0..m {
            let shock = (0..=i).fold(drift[i], |s, p| s + chol[i * m + p] * (sgn * zv[p]));
            let f = sp.live[i].forward;
            let v = f * if centered {
                shock.exp_m1()
            } else {
                shock.exp()
            };
            ko |= apo.barrier.is_some_and(|b| {
                let gap = if centered {
                    (f.val() - b.level.val()) + v.val()
                } else {
                    v.val() - b.level.val()
                };
                b.is_breached(gap)
            });
            avg_fut += v * sp.live[i].weight;
        }
        if ko {
            Ok((apo.barrier.map_or(T::zero(), |b| b.rebate), true))
        } else {
            let gap = if centered {
                initial + apo.gearing * avg_fut
            } else {
                apo.cash_gap(avg_fut, sp.accrued)
            };
            Ok((apo.unit_payoff(gap)?, false))
        }
    };
    let n_draws = if cfg.antithetic {
        cfg.paths.div_ceil(2)
    } else {
        cfg.paths
    };
    let mut stats = AntitheticStats::new(cfg.antithetic);
    let sample_error = |_| NumericalFailure("invalid Monte Carlo moments");
    let mut mean = AntitheticMean::new(cfg.antithetic);
    let mut ko_hits = 0;
    for draw in 0..n_draws {
        for (b, chunk) in z_buf.chunks_mut(4).enumerate() {
            chunk.copy_from_slice(&rng.normal4(draw as u64, b as u32)[..chunk.len()]);
        }
        let (p1, k1) = eval(&z_buf, 1.0)?;
        stats.push(p1.val()).map_err(sample_error)?;
        mean.push(p1);
        ko_hits += usize::from(k1);
        if cfg.antithetic && draw < cfg.paths / 2 {
            let (p2, k2) = eval(&z_buf, -1.0)?;
            stats.push(p2.val()).map_err(sample_error)?;
            mean.push(p2);
            ko_hits += usize::from(k2);
        }
    }
    let (_, se) = stats.finish().map_err(sample_error)?;
    Ok((
        mean.finish().map_err(sample_error)?,
        se,
        ko_hits as f64 / cfg.paths as f64,
        cfg.paths,
    ))
}

impl<T: Real> DatedCommodityApo<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fixings: Vec<CommodityApoFixing<T>>,
        gearing: T,
        spread: T,
        strike: T,
        quantity: T,
        option_type: OptionType,
        payment_date: Date,
        payoff: CommodityApoPayoff<T>,
        barrier: Option<CommodityApoBarrier<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let contract = Self {
                fixings,
                gearing,
                spread,
                strike,
                quantity,
                option_type,
                payment_date,
                payoff,
                barrier,
            };
            contract.validate()?;
            Ok(contract)
        })
    }

    fn validate(&self) -> Res<()> {
        validate_fixings(&self.fixings, self.payment_date)?;
        let ok_terms = is_pos(self.gearing)
            && is_pos(self.quantity)
            && self.spread.all_lanes_finite()
            && self.strike.all_lanes_finite();
        if !ok_terms {
            return Err(InvalidTerms("invalid gearing, quantity, spread, or strike"));
        }
        match self.payoff {
            CommodityApoPayoff::Vanilla { floor, cap }
                if floor.is_some_and(|x| !is_nonneg(x))
                    || cap.is_some_and(|x| !is_nonneg(x))
                    || matches!((floor, cap), (Some(f), Some(c)) if f.val() > c.val()) =>
            {
                return Err(InvalidTerms("invalid floor/cap"));
            }
            CommodityApoPayoff::CashOrNothing { cash_payout } if !is_pos(cash_payout) => {
                return Err(InvalidTerms("cash_payout > 0"));
            }
            _ => {}
        }
        if let Some(b) = &self.barrier {
            b.validate()?;
        }
        Ok(())
    }

    pub fn fixings(&self) -> &[CommodityApoFixing<T>] {
        &self.fixings
    }

    fn cash_gap(&self, future: T, accrued: T) -> T {
        let direct = self.gearing * (accrued + future) + self.spread - self.strike;
        if direct.val().abs() > 1e-8 * self.strike.val().abs()
            || (self.spread.val() == 0. && accrued.val() == 0.)
        {
            return direct;
        }
        let one = ScaledJetCoeff::from_f64(1.);
        T::sum_products(&[
            (one, [self.gearing * future]),
            (one, [self.gearing * accrued]),
            (one, [self.spread]),
            (-one, [self.strike]),
        ])
    }

    fn unit_payoff(&self, diff: T) -> Res<T> {
        match self.payoff {
            CommodityApoPayoff::Vanilla { floor, cap } => {
                let raw = intrinsic(self.option_type, diff);
                let v = floor.map_or(raw, |fl| raw.max_val(fl));
                Ok(cap.map_or(v, |cp| v.min_val(cp)))
            }
            CommodityApoPayoff::CashOrNothing { cash_payout } => {
                step_payoff(diff, self.option_type, cash_payout, None)
            }
        }
    }

    fn matched_payoff(&self, f: T, k: T, sd: T, accrued: T) -> Res<T> {
        let (opt, g) = (self.option_type, self.gearing);
        let cash_gap = self.cash_gap(f, accrued);
        let (floor, cap) = match self.payoff {
            CommodityApoPayoff::CashOrNothing { cash_payout } => {
                return digital_std(opt, f, k, cash_gap / g, sd, cash_payout);
            }
            CommodityApoPayoff::Vanilla { floor, cap } => (floor, cap),
        };
        if sd.val() == 0. {
            return self.unit_payoff(cash_gap);
        }
        let sign = opt_sign(opt);
        let lo = floor.unwrap_or_else(T::zero);
        let strike = |x: T| k + (x / g) * sign;
        let gap = |x: T| (cash_gap - x * sign) / g;
        let Some(hi) = cap else {
            return Ok(lo + g * black_std(opt, f, strike(lo), gap(lo), sd));
        };
        let width = hi - lo;
        // A narrow vertical spread is the integral of a digital over cash
        // thresholds. Three Gauss points avoid subtracting equal premiums.
        if width.val() == 0. || width.val() / g.val() < 1e-3 * sd.val().min(1.) * strike(lo).val() {
            let mid = lo + width * 0.5;
            let half = width * (0.5 * 0.6_f64.sqrt());
            let pay = |x| digital_std(opt, f, strike(x), gap(x), sd, width);
            return Ok(lo
                + pay(mid - half)? * (5. / 18.)
                + pay(mid + half)? * (5. / 18.)
                + pay(mid)? * (4. / 9.));
        }
        // Clamp the intrinsic amount first and difference only time values.
        let raw = cash_gap * sign;
        let tv = |x: T| {
            let side = if raw.val() > x.val() {
                flip_opt(opt)
            } else {
                opt
            };
            g * black_std(side, f, strike(x), gap(x), sd)
        };
        let base = if raw.val() > hi.val() {
            hi
        } else if raw.val() > lo.val() {
            raw
        } else {
            lo
        };
        Ok(base + (tv(lo) - tv(hi)))
    }

    fn trivial_unit(&self, sp: &SeasonedSplit<T>) -> Res<Option<T>> {
        if sp.knocked_out {
            Ok(Some(self.barrier.map_or(T::zero(), |b| b.rebate)))
        } else if sp.live.is_empty() {
            Ok(Some(
                self.unit_payoff(self.cash_gap(T::zero(), sp.accrued))?,
            ))
        } else {
            Ok(None)
        }
    }

    fn prepare_apo(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
        model: &CommodityApoModel<T>,
    ) -> Res<(T, T, SeasonedSplit<T>, T)> {
        self.validate()?;
        model.validate(self.fixings.len())?;
        let (z, base_k) = (T::zero(), (self.strike - self.spread) / self.gearing);
        if self.payment_date < as_of {
            let sp = SeasonedSplit {
                accrued: z,
                realized_count: self.fixings.len(),
                live: Vec::new(),
                knocked_out: false,
            };
            return Ok((z, base_k, sp, z));
        }
        let df = CashflowDiscount::new(disc, dc, as_of)?.at(self.payment_date)?;
        let sp = split_seasoned(&self.fixings, as_of, dc, T::one(), self.barrier.as_ref())?;
        let m1 = sp.future_mean();
        Ok((df, base_k, sp, m1))
    }

    /// Analytical Turnbull–Wakeman two-moment lognormal valuation.
    pub fn price_turnbull_wakeman(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
        model: &CommodityApoModel<T>,
    ) -> Res<DatedCommodityApoValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let z = T::zero();
            let (df, base_k, mut sp, m1_raw) = self.prepare_apo(as_of, dc, disc, model)?;
            let future_count = sp.live.len();
            let k_eff = fin(base_k - sp.accrued)?;
            let (unit, m1, m2, sd, eff_vol) = if self.payment_date < as_of {
                (z, z, z, z, z)
            } else if let Some(u) = self.trivial_unit(&sp)? {
                (u, m1_raw, fin(m1_raw * m1_raw)?, z, z)
            } else {
                if self.barrier.is_some() {
                    return Err(InvalidTerms("live barrier requires price_monte_carlo"));
                }
                let immediate = sp.extract_immediate();
                let random_mean = if sp.live.len() == future_count {
                    m1_raw
                } else {
                    sp.future_mean()
                };
                let (sd, rv) = tw_moments(&sp.live, self.fixings.len(), model, random_mean)?;
                let m2 = fin(rv.second_moment(m1_raw, random_mean))?;
                let t_max = sp.live.iter().map(|f| f.t_fix).fold(0.0_f64, f64::max);
                let ev = fin(if t_max > 0.0 { sd / t_max.sqrt() } else { z })?;
                let u = self.matched_payoff(
                    random_mean,
                    k_eff - immediate,
                    sd,
                    sp.accrued + immediate,
                )?;
                (u, m1_raw, m2, sd, ev)
            };
            Ok(DatedCommodityApoValuation {
                npv: fin(self.quantity * df * unit)?,
                discount_factor: df,
                accrued_average: sp.accrued,
                future_first_moment: m1,
                future_second_moment: m2,
                expected_average: fin(sp.accrued + m1)?,
                effective_strike: k_eff,
                matched_std_dev: sd,
                effective_vol: eff_vol,
                realized_count: sp.realized_count,
                future_count,
                knocked_out_historically: sp.knocked_out,
            })
        })
    }

    /// Common-random-number (Philox4x32-10) `<T: Real>` Monte Carlo pricer for vanilla,
    /// capped/floored, digital, and discrete knock-out barrier APOs.
    pub fn price_monte_carlo(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
        model: &CommodityApoModel<T>,
        cfg: CommodityApoMcConfig,
    ) -> Res<DatedCommodityApoMcValuation<T>> {
        TapeScope::rollback_on_err(|| {
            if cfg.paths < 2 {
                return Err(InvalidTerms("MC paths >= 2"));
            }
            let (df, base_k, sp, m1) = self.prepare_apo(as_of, dc, disc, model)?;
            let (unit, se_u, ko_p, n_paths) = if self.payment_date < as_of {
                (T::zero(), 0.0, 0.0, 0)
            } else if let Some(u) = self.trivial_unit(&sp)? {
                (u, 0.0, f64::from(sp.knocked_out), 0)
            } else {
                simulate_apo_mc(self, &sp, model, cfg)?
            };
            let scale = self.quantity * df;
            Ok(DatedCommodityApoMcValuation {
                npv: fin(scale * unit)?,
                std_error: fin(se_u * scale.val())?,
                discount_factor: df,
                accrued_average: sp.accrued,
                expected_average: fin(sp.accrued + m1)?,
                effective_strike: fin(base_k - sp.accrued)?,
                knock_out_probability: ko_p,
                paths_evaluated: n_paths,
            })
        })
    }
}

// --- 2. DatedCommoditySpreadOption<T> ---

/// Leg of a [`DatedCommoditySpreadOption`]: single futures fixing or APO Asian average,
/// with optional FX forward conversion into the payoff currency.
#[derive(Clone, Debug, PartialEq)]
pub enum CommoditySpreadLeg<T: Real = f64> {
    SingleFuture {
        fixing_date: Date,
        maturity_date: Date,
        forward: T,
        vol: Option<T>,
        realized: Option<T>,
        fx_forward: Option<T>,
    },
    AsianAverage {
        fixings: Vec<CommodityApoFixing<T>>,
        intra_leg_model: CommodityApoModel<T>,
        fx_forward: Option<T>,
    },
}

/// Cross-leg covariance/correlation model for [`DatedCommoditySpreadOption`].
#[derive(Clone, Debug, PartialEq)]
pub enum CommoditySpreadCorrelation<T: Real = f64> {
    Constant(T),
    ExponentialMaturityDecay { base_rho: T, beta: T },
    Schwartz1F(Schwartz1FParams<T>),
}

/// Valuation result for [`DatedCommoditySpreadOption`]: exact 1D conditional Gauss–Hermite
/// price alongside Kirk's analytical diagnostic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCommoditySpreadValuation<T: Real = f64> {
    pub npv: T,
    pub kirk_npv: T,
    pub kirk_difference: T,
    pub discount_factor: T,
    pub leg1_accrued: T,
    pub leg2_accrued: T,
    pub leg1_future_forward: T,
    pub leg2_future_forward: T,
    pub leg1_std_dev: T,
    pub leg2_std_dev: T,
    pub effective_correlation: T,
    pub effective_strike: T,
}

/// Dated calendar or cross-commodity spread option paying
/// $Q \cdot \max(0, \eta [w_1 L_1 - w_2 L_2 - K])$ at `payment_date`.
/// At perfect correlation the lognormal leg risks use one-sided limits
/// at simple exercise crossings. For two quoted futures, a zero volatility
/// retains its covariance sensitivity to the live future. The reported
/// effective correlation remains zero when either marginal is deterministic.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCommoditySpreadOption<T: Real = f64> {
    pub leg1: CommoditySpreadLeg<T>,
    pub leg2: CommoditySpreadLeg<T>,
    pub weight1: T,
    pub weight2: T,
    pub strike: T,
    pub quantity: T,
    pub option_type: OptionType,
    pub payment_date: Date,
    pub correlation: CommoditySpreadCorrelation<T>,
}

struct ResolvedLeg<T: Real> {
    accrued: T,
    immediate: T,
    live: Vec<LiveFixing<T>>,
    m1: T,
    sd: T,
    quoted: bool,
}

#[derive(Clone, Copy)]
struct BivSpread<T: Real> {
    m1: T,
    m2: T,
    k: T,
    gap: T,
    s1: T,
    s2: T,
    rho: T,
    opt: OptionType,
}

impl<T: Real> CommoditySpreadLeg<T> {
    fn with_parts<R>(
        &self,
        f: impl FnOnce(&[CommodityApoFixing<T>], &CommodityApoModel<T>, Option<T>) -> R,
    ) -> R {
        match self {
            Self::SingleFuture {
                fixing_date,
                maturity_date,
                forward,
                vol,
                realized,
                fx_forward,
            } => {
                let fix = [CommodityApoFixing {
                    fixing_date: *fixing_date,
                    maturity_date: *maturity_date,
                    weight: 1.0,
                    forward: *forward,
                    vol: *vol,
                    realized: *realized,
                }];
                f(
                    &fix,
                    &CommodityApoModel::TermFuturesVol {
                        decorrelation_beta: T::zero(),
                    },
                    *fx_forward,
                )
            }
            Self::AsianAverage {
                fixings,
                intra_leg_model,
                fx_forward,
            } => f(fixings, intra_leg_model, *fx_forward),
        }
    }
}

fn resolve_leg<T: Real>(
    leg: &CommoditySpreadLeg<T>,
    as_of: Date,
    dc: &DayCounter,
    s1f: Option<&Schwartz1FParams<T>>,
) -> Res<ResolvedLeg<T>> {
    leg.with_parts(|fixings, model, fx| {
        let mut sp = split_seasoned(fixings, as_of, dc, fx.unwrap_or_else(T::one), None)?;
        let immediate = sp.extract_immediate();
        let ov = s1f.map(|p| CommodityApoModel::Schwartz1F(*p));
        let model = ov.as_ref().unwrap_or(model);
        let m1 = sp.future_mean();
        let sd = tw_moments(&sp.live, fixings.len(), model, m1)?.0;
        Ok(ResolvedLeg {
            accrued: sp.accrued,
            immediate,
            live: sp.live,
            m1,
            sd,
            quoted: matches!(model, CommodityApoModel::TermFuturesVol { .. }),
        })
    })
}

fn active_zero_loading<T: Real>(a: T, b: T) -> bool {
    (a.val() == 0. && a.has_nonzero_derivative_lanes() && b.val() > 0.)
        || (b.val() == 0. && b.has_nonzero_derivative_lanes() && a.val() > 0.)
}

fn cross_leg_corr<T: Real>(
    l1: &ResolvedLeg<T>,
    l2: &ResolvedLeg<T>,
    cm: &CommoditySpreadCorrelation<T>,
) -> Res<T> {
    if (l1.sd.val() <= 0. || l2.sd.val() <= 0.)
        && !(l1.quoted
            && l2.quoted
            && l1.live.len() == 1
            && l2.live.len() == 1
            && active_zero_loading(l1.sd, l2.sd))
    {
        return Ok(T::zero());
    }
    let pair_rho = |f1: &LiveFixing<T>, f2: &LiveFixing<T>| match cm {
        CommoditySpreadCorrelation::Constant(rho) => *rho,
        CommoditySpreadCorrelation::ExponentialMaturityDecay { base_rho, beta } => {
            *base_rho * (-*beta * (f1.t_mat - f2.t_mat).abs()).exp()
        }
        CommoditySpreadCorrelation::Schwartz1F(_) => unreachable!(),
    };
    if let ([f1], [f2]) = (l1.live.as_slice(), l2.live.as_slice()) {
        let t = f1.t_fix.min(f2.t_fix);
        let u = f1.t_fix.max(f2.t_fix);
        if let CommoditySpreadCorrelation::Schwartz1F(p) = cm {
            if t == u {
                return Ok(T::one());
            }
            let variance_clock = |v| decay_ratio(p.kappa * (2. * v)) * v;
            return fin((-p.kappa * (u - t)).exp() * (variance_clock(t) / variance_clock(u)).sqrt());
        }
        if l1.quoted && l2.quoted {
            return fin(pair_rho(f1, f2) * (t / u).sqrt());
        }
    }
    let u1 = vol_unit([l1.sd]);
    let u2 = vol_unit([l2.sd]);
    let scaled = u1.val() != 1. || u2.val() != 1.;
    let mut rel = T::zero();
    for f1 in &l1.live {
        let w1 = f1.forward * f1.weight / l1.m1;
        for f2 in &l2.live {
            let c = match cm {
                CommoditySpreadCorrelation::Schwartz1F(p) => {
                    p.covariance(f1.t_fix.min(f2.t_fix), f1.t_mat, f2.t_mat, u1, u2)
                }
                _ => {
                    let v1 = in_units(f1.vol.ok_or(InvalidMarket("missing vol"))?, u1);
                    let v2 = in_units(f2.vol.ok_or(InvalidMarket("missing vol"))?, u2);
                    pair_rho(f1, f2) * v1 * v2 * f1.t_fix.min(f2.t_fix)
                }
            };
            let centered = centered_covariance(c, u1, u2);
            rel += w1 * (f2.forward * f2.weight / l2.m1) * centered;
        }
    }
    if !rel.all_lanes_finite() || (!scaled && rel.val() <= -1.0) {
        return Err(NumericalFailure("invalid cross-moment"));
    }
    let log_cov = log_covariance(rel, u1, u2);
    let raw = fin(log_cov / (in_units(l1.sd, u1) * in_units(l2.sd, u2)))?;
    // Moment matching can overshoot even for a PSD input. Preserve the
    // one-sided tangent at a true boundary, but a saturated fit is flat.
    let excess = raw.val().abs() - 1.;
    if excess > 64. * f64::EPSILON {
        Ok(T::from_f64(raw.val().signum()))
    } else if excess > 0. {
        Ok(raw + T::from_f64(raw.val().signum() - raw.val()))
    } else {
        Ok(raw)
    }
}

fn log_a2_plus_k(la2: f64, k: f64) -> (f64, f64) {
    if k == 0. {
        return (la2, 1.);
    }
    let lk = k.ln();
    let shift = la2.max(lk);
    let (u2, uk) = ((la2 - shift).exp(), (lk - shift).exp());
    let us = u2 + uk;
    (us.ln() + shift, u2 / us)
}

// Maximum of the conditional log-forward minus log-strike. At a tangent
// the two exercise boundaries merge here and disappear.
fn spread_peak(a: f64, s2: f64, log_median2: f64, k: f64) -> Option<f64> {
    (k > 0. && 0. < a && a < s2).then(|| (a.ln() + k.ln() - (s2 - a).ln() - log_median2) / s2)
}

// Only used to split the integration panels. Factor out the second
// forward near the money so a small strike or loading survives.
fn spread_crossing(f: f64, g: f64, k: f64, a: f64, b: f64, z: f64) -> (f64, f64) {
    let v = b * (z - b * 0.5);
    let gap = f - g - k;
    let base = g + k;
    if v.abs() < 0.5 && gap.abs() < base * 0.5 {
        let q = k / base;
        let move_k = q * (-v).exp_m1();
        let share = (q + move_k) / (1. + move_k);
        let residual = (gap / base).ln_1p() + (a - b) * (z - (a + b) * 0.5) - move_k.ln_1p();
        (residual, (a - b) + b * share)
    } else {
        let (ls, w) = log_a2_plus_k(g.ln() + v, k);
        (f.ln() + a * (z - a * 0.5) - ls, a - b * w)
    }
}

/// Primal sorted crossing root(s) of $\ln \mu_{1|2}(z) - \ln(A_2(z) + K) = 0$ for $K \ge 0, s_2 > 0$.
fn crossing_roots_primal<T: Real>(b: &BivSpread<T>, rho: f64) -> Vec<f64> {
    let (mu1, mu2, k, s1, s2) = (b.m1.val(), b.m2.val(), b.k.val(), b.s1.val(), b.s2.val());
    let a1 = rho * s1;
    let c2 = mu2.ln() - 0.5 * s2 * s2;
    if k == 0.0 {
        return (a1 != s2)
            .then(|| (a1 + s2) * 0.5 - ql_math::scaled_math::log_ratio(mu1, mu2) / (a1 - s2))
            .into_iter()
            .collect();
    }
    let r_dr = |z| spread_crossing(mu1, mu2, k, a1, s2, z);
    let seek = |start: f64, mut step: f64| -> Option<f64> {
        let (mut a, mut fa) = (start, r_dr(start).0);
        if fa == 0.0 {
            return Some(a);
        }
        for _ in 0..50 {
            let x = a + step;
            let fx = r_dr(x).0;
            if fx == 0.0 {
                return Some(x);
            }
            if fa.is_sign_positive() != fx.is_sign_positive() {
                let (lo, hi) = if a < x { (a, x) } else { (x, a) };
                return newton_safe_solve_with_guess(r_dr, lo, hi, 0.5 * (lo + hi), 1e-14, 64).ok();
            }
            (a, fa) = (x, fx);
            step *= 2.0;
        }
        None
    };
    let Some(zp) = spread_peak(a1, s2, c2, k) else {
        if (a1 == 0.0 && mu1 <= k) || (a1 == s2 && mu1 <= mu2) {
            return Vec::new();
        }
        let step = if (r_dr(0.0).0 > 0.0) == (a1 <= 0.0) {
            2.0
        } else {
            -2.0
        };
        return seek(0.0, step).into_iter().collect();
    };
    if zp.abs() > 40. && s2 < 1e-3 {
        // Only one crossing can have representable mass on this side
        // of a distant turning point. Start at the normal density mode.
        let (y, slope) = r_dr(0.);
        return seek(
            0.,
            if y.is_sign_positive() == slope.is_sign_positive() {
                -2.
            } else {
                2.
            },
        )
        .into_iter()
        .collect();
    }
    if !zp.is_finite() || r_dr(zp).0 <= 0.0 {
        return Vec::new();
    }
    [seek(zp, -1.0), seek(zp, 1.0)]
        .into_iter()
        .flatten()
        .collect()
}

// A half-line rule anchored at a distant crossing can miss the whole
// normal density. Cover both tilted forwards and split around each kink.
fn integrate_split_normal<T: Real>(
    mut breaks: Vec<f64>,
    shifts: [f64; 2],
    gh_order: usize,
    cond: impl Fn(f64) -> T,
) -> Res<T> {
    let gl = gauss_legendre((gh_order * 3 / 4).clamp(32, 96));
    let lo = shifts[0].min(0.) - 10.;
    let hi = shifts[0].max(shifts[1]) + 10.;
    breaks.retain(|&x| lo < x && x < hi);
    breaks.extend([lo, hi]);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    let mut sum = T::zero();
    for pair in breaks.windows(2) {
        let n = ((pair[1] - pair[0]) / 5.).ceil() as usize;
        let half = (pair[1] - pair[0]) / (2 * n) as f64;
        for i in 0..n {
            let mid = pair[0] + (2 * i + 1) as f64 * half;
            for (&u, &w) in gl.nodes().iter().zip(gl.weights()) {
                let z = mid + half * u;
                sum += cond(z) * (half * w * (-0.5 * z * z).exp());
            }
        }
    }
    fin(sum / TAU.sqrt())
}

// The structural power reports supply already-matched lognormal legs.
pub(crate) fn conditional_spread_call<T: Real>(
    [m1, m2]: [T; 2],
    [s1, s2]: [T; 2],
    rho: T,
    k: T,
) -> T {
    TapeScope::rollback_on_err(|| {
        if ![m1, m2, s1, s2, rho, k].iter().all(Real::all_lanes_finite) {
            return Err(NumericalFailure("invalid lognormal spread moments"));
        }
        let b = BivSpread {
            m1,
            m2,
            s1,
            s2,
            rho,
            k,
            gap: spread_gap(m1, m2, k),
            opt: OptionType::Call,
        };
        fin(price_bivariate_spread(b, DEFAULT_GH_ORDER, T::one(), T::one())?.0)
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Exact 1D conditional Gauss–Hermite price and Kirk analytical diagnostic for bivariate lognormal spread.
fn price_bivariate_spread<T: Real>(
    mut b: BivSpread<T>,
    gh_order: usize,
    quantity: T,
    df: T,
) -> Res<(T, T)> {
    let full_rank = b.rho.val().abs() < 1. && b.s1.val() > 0. && b.s2.val() > 0.;
    let ([m1, m2], k, unit) = ql_vol::scaled_spread_inputs([b.m1, b.m2], b.k, full_rank);
    b.m1 = m1;
    b.m2 = m2;
    b.k = k;
    if unit != 1. {
        b.gap = if b.gap.all_lanes_finite() {
            b.gap * unit.recip()
        } else {
            spread_gap(m1, m2, k)
        };
    }
    let (price, kirk) = spread_per_unit(b, gh_order)?;
    if unit == 1. && (quantity.val() * df.val()).is_normal() {
        let scale = quantity * df;
        Ok((price * scale, kirk * scale))
    } else {
        let value = |p| T::sum_products(&[(ScaledJetCoeff::from_f64(unit), [quantity, df, p])]);
        Ok((value(price), value(kirk)))
    }
}

fn spread_per_unit<T: Real>(mut b: BivSpread<T>, gh_order: usize) -> Res<(T, T)> {
    // The conditional integral uses ordinary exponentials and sizes its
    // normal panels by these widths. Keep its finite-second-moment domain.
    if !b.s1.val().max(b.s2.val()).powi(2).exp().is_finite() {
        return Err(NumericalFailure("invalid lognormal spread moments"));
    }
    let mut gap = b.gap;
    let trivial = match (b.s1.val() <= 0.0, b.s2.val() <= 0.0) {
        (true, true) => Some(intrinsic(b.opt, gap)),
        (false, true) => Some(black_std(b.opt, b.m1, b.m2 + b.k, gap, b.s1)),
        (true, false) => Some(black_std(flip_opt(b.opt), b.m2, b.m1 - b.k, -gap, b.s2)),
        (false, false) => None,
    };
    if let Some(v) = trivial {
        if active_zero_loading(b.s1, b.s2) {
            let limit =
                lognormal_spread_price([b.m1, b.m2], [b.s1, b.s2], b.rho, b.k, b.opt.is_call())
                    .map_err(|_| NumericalFailure("zero-volatility spread risk"))?;
            let value = T::from_f64(v.val()) + (limit - limit.val());
            return Ok((value, value));
        }
        return Ok((v, v));
    }
    if b.k.val() < 0.0 {
        (b.m1, b.m2, b.k, b.s1, b.s2, b.opt) = (b.m2, b.m1, -b.k, b.s2, b.s1, flip_opt(b.opt));
        gap = -gap;
    }
    let y = b.m2 + b.k;
    let sd = kirk_deviation(b.m2, b.k, b.s1, b.s2, b.rho);
    let kirk = black_std(b.opt, b.m1, y, gap, sd);
    if b.k.val() == 0. && !b.k.has_nonzero_derivative_lanes() {
        return Ok((kirk, kirk));
    }
    // A live exchange strike moves the exercise boundary. Perfectly correlated
    // spreads also need the one-sided covariance derivatives at each crossing.
    if b.k.val() == 0. || b.rho.val().abs() == 1. {
        let price = lognormal_spread_price([b.m1, b.m2], [b.s1, b.s2], b.rho, b.k, b.opt.is_call())
            .map_err(|_| {
                NumericalFailure(if b.k.val() == 0. {
                    "exchange option risk"
                } else {
                    "spread IFT"
                })
            })?;
        return Ok((price, kirk));
    }
    let omr2 = (T::one() - b.rho) * (T::one() + b.rho);
    let rv1 = b.rho * b.s1;
    let (h1, h2, s_cond) = (-(rv1 * rv1) * 0.5, -(b.s2 * b.s2) * 0.5, b.s1 * omr2.sqrt());
    // Integrate the out-of-the-money side and recover its counterpart
    // from the exact discounted-forward identity at every quadrature order.
    let side = if gap.val() > 0. {
        OptionType::Put
    } else {
        OptionType::Call
    };
    let cond = |z: f64| {
        let (f1, k2) = (
            b.m1 * (rv1 * z + h1).exp(),
            b.m2 * (b.s2 * z + h2).exp() + b.k,
        );
        let d = if f1.val().abs().max(k2.val().abs()) * 1e-8 > (f1.val() - k2.val()).abs() {
            gap + b.m1 * (rv1 * z + h1).exp_m1() - b.m2 * (b.s2 * z + h2).exp_m1()
        } else {
            f1 - k2
        };
        black_std(side, f1, k2, d, s_cond)
    };
    let slope = (rv1.val() - b.s2.val())
        .abs()
        .max(rv1.val().abs())
        .max(b.s2.val());
    let delta = s_cond.val() / slope.max(1e-12);
    let (a, s2, k) = (rv1.val(), b.s2.val(), b.k.val());
    let mut breaks = Vec::new();
    if delta < 0.45 {
        let c2 = b.m2.val().ln() + h2.val();
        let mut split = |z: f64, width: f64| {
            let radius = (8. * width).min(3.);
            breaks.extend([z - radius, z, z + radius]);
        };
        // The local transition width is set by the slope at a simple
        // crossing, or by the curvature a(s2-a) at the maximum. The latter
        // resolves a narrow positive option value even without a crossing.
        if let Some(peak) = spread_peak(a, s2, c2, k) {
            split(peak, (s_cond.val() / (a * (s2 - a))).sqrt());
        }
        for root in crossing_roots_primal(&b, b.rho.val()) {
            let (_, share) = log_a2_plus_k(c2 + s2 * root, k);
            split(root, s_cond.val() / (a - s2 * share).abs());
        }
    }
    let gh = if breaks.is_empty() {
        let r = probabilist_gauss_hermite(gh_order).map_err(|_| NumericalFailure("GH failed"))?;
        fin(r
            .nodes()
            .iter()
            .zip(r.weights())
            .fold(T::zero(), |s, (&z, &w)| s + cond(z) * w))?
    } else {
        integrate_split_normal(breaks, [a, s2], gh_order, cond)?
    };
    let value = if side == b.opt {
        gh
    } else {
        gh + gap * opt_sign(b.opt)
    };
    Ok((value, kirk))
}

impl<T: Real> DatedCommoditySpreadOption<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        leg1: CommoditySpreadLeg<T>,
        leg2: CommoditySpreadLeg<T>,
        weight1: T,
        weight2: T,
        strike: T,
        quantity: T,
        option_type: OptionType,
        payment_date: Date,
        correlation: CommoditySpreadCorrelation<T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let contract = Self {
                leg1,
                leg2,
                weight1,
                weight2,
                strike,
                quantity,
                option_type,
                payment_date,
                correlation,
            };
            contract.validate()?;
            Ok(contract)
        })
    }

    fn validate(&self) -> Res<()> {
        for leg in [&self.leg1, &self.leg2] {
            leg.with_parts(|fixings, model, fx| {
                validate_fixings(fixings, self.payment_date)?;
                model.validate(fixings.len())?;
                if fx.is_some_and(|x| !is_pos(x)) {
                    return Err(InvalidMarket("fx_forward > 0"));
                }
                Ok(())
            })?;
        }
        if !(is_pos(self.weight1)
            && is_pos(self.weight2)
            && is_pos(self.quantity)
            && self.strike.all_lanes_finite())
        {
            return Err(InvalidTerms("invalid spread weights, quantity, or strike"));
        }
        let valid_rho = |r: T| r.all_lanes_finite() && r.val().abs() <= 1.0;
        match &self.correlation {
            CommoditySpreadCorrelation::Constant(r) if !valid_rho(*r) => {
                return Err(InvalidMarket("rho in [-1, 1]"));
            }
            CommoditySpreadCorrelation::ExponentialMaturityDecay { base_rho, beta }
                if !valid_rho(*base_rho) || !is_nonneg(*beta) =>
            {
                return Err(InvalidMarket("base_rho in [-1, 1], beta >= 0"));
            }
            CommoditySpreadCorrelation::Schwartz1F(p) => p.validate()?,
            _ => {}
        }
        Ok(())
    }

    pub fn price(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
    ) -> Res<DatedCommoditySpreadValuation<T>> {
        self.price_with_quadrature_order(as_of, dc, disc, DEFAULT_GH_ORDER)
    }

    pub fn price_with_quadrature_order(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
        gh_order: usize,
    ) -> Res<DatedCommoditySpreadValuation<T>> {
        TapeScope::rollback_on_err(|| {
            if !(MIN_GH_ORDER..=MAX_GH_ORDER).contains(&gh_order) {
                return Err(InvalidTerms("gh_order in [8, 512]"));
            }
            let z = T::zero();
            self.validate()?;
            let (df, a1, a2, mu1, mu2, sd1, sd2, rho, k_eff, npv, kirk_npv) =
                if self.payment_date < as_of {
                    (z, z, z, z, z, z, z, z, self.strike, z, z)
                } else {
                    let df = CashflowDiscount::new(disc, dc, as_of)?.at(self.payment_date)?;
                    let s1f = match &self.correlation {
                        CommoditySpreadCorrelation::Schwartz1F(p) => Some(p),
                        _ => None,
                    };
                    let (r1, r2) = (
                        resolve_leg(&self.leg1, as_of, dc, s1f)?,
                        resolve_leg(&self.leg2, as_of, dc, s1f)?,
                    );
                    let (a1, a2) = (self.weight1 * r1.accrued, self.weight2 * r2.accrued);
                    let (mu1, mu2) = (fin(self.weight1 * r1.m1)?, fin(self.weight2 * r2.m1)?);
                    let (i1, i2) = (self.weight1 * r1.immediate, self.weight2 * r2.immediate);
                    let k_eff = fin(spread_gap(self.strike, a1, -a2))?;
                    let one = ScaledJetCoeff::from_f64(1.);
                    let cash = [
                        (one, [self.strike]),
                        (-one, [a1]),
                        (one, [a2]),
                        (-one, [i1]),
                        (one, [i2]),
                        (-one, [mu1]),
                        (one, [mu2]),
                    ];
                    let strike = fin(T::sum_products(&cash[..5]))?;
                    // A small accrual can disappear from the effective
                    // strike before the remaining forward cancels it.
                    let gap = -T::sum_products(&cash);
                    let rho = cross_leg_corr(&r1, &r2, &self.correlation)?;
                    let (npv, kirk_npv) = price_bivariate_spread(
                        BivSpread {
                            m1: mu1,
                            m2: mu2,
                            k: strike,
                            gap,
                            s1: r1.sd,
                            s2: r2.sd,
                            rho,
                            opt: self.option_type,
                        },
                        gh_order,
                        self.quantity,
                        df,
                    )?;
                    (
                        df,
                        a1,
                        a2,
                        fin(mu1 + i1)?,
                        fin(mu2 + i2)?,
                        r1.sd,
                        r2.sd,
                        if r1.sd.val() == 0. || r2.sd.val() == 0. {
                            z
                        } else {
                            rho
                        },
                        k_eff,
                        fin(npv)?,
                        fin(kirk_npv)?,
                    )
                };
            Ok(DatedCommoditySpreadValuation {
                npv,
                kirk_npv,
                kirk_difference: fin(npv - kirk_npv)?,
                discount_factor: df,
                leg1_accrued: a1,
                leg2_accrued: a2,
                leg1_future_forward: mu1,
                leg2_future_forward: mu2,
                leg1_std_dev: sd1,
                leg2_std_dev: sd2,
                effective_correlation: rho,
                effective_strike: k_eff,
            })
        })
    }
}

// --- 3. DatedCommoditySwaption<T> (Schwartz-1F Jamshidian + 1D GH) ---

/// One period of the underlying commodity futures swap in [`DatedCommoditySwaption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommoditySwaptionPeriod<T: Real = f64> {
    pub notional: T,
    pub futures_maturity: Date,
    pub payment_date: Date,
    pub forward_price: T,
    pub fixed_price: T,
}

/// One weighted Black futures option in the Jamshidian decomposition of [`DatedCommoditySwaption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommoditySwaptionComponent<T: Real = f64> {
    pub period: usize,
    pub weight: T,
    pub forward_price: T,
    pub critical_strike: T,
    pub total_std_dev: T,
    pub option_pv: T,
}

/// Valuation output of [`DatedCommoditySwaption::price_jamshidian`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCommoditySwaptionValuation<T: Real = f64> {
    pub npv: T,
    pub swap_pv: T,
    pub fixed_leg_pv: T,
    pub floating_leg_pv: T,
    pub critical_state_x: Option<T>,
    pub critical_state_z: Option<T>,
    pub components: Vec<CommoditySwaptionComponent<T>>,
}

/// European payer/receiver swaption at `expiry_date` on
/// $\sum_{m=1}^M N_m P(0, T_{\text{pay}, m}) [F(T_e, T_m) - K_m]$ under Schwartz 1F.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCommoditySwaption<T: Real = f64> {
    pub expiry_date: Date,
    pub swap_type: SwapType,
    periods: Vec<CommoditySwaptionPeriod<T>>,
}

struct SwaptionLegPrep<T: Real> {
    weight: T,
    forward: T,
    beta: T,
    nu: T,
}

struct SwaptionPrep<T: Real> {
    legs: Vec<SwaptionLegPrep<T>>,
    sqrt_v_x: T,
    fixed_pv: T,
    // A future with zero loading offsets the exercise cost in every state.
    live_fixed_pv: T,
    float_pv: T,
    swap_pv: T,
}

fn lse_shifted<T: Real>(l: &[T], b: &[T], x: T) -> (T, f64) {
    let mx = l.iter().zip(b).fold(f64::NEG_INFINITY, |m, (li, bi)| {
        m.max(li.val() + bi.val() * x.val())
    });
    let (mut sum, mut slope) = (T::zero(), 0.);
    for (&li, &bi) in l.iter().zip(b) {
        let term = (li + bi * x - mx).exp();
        sum += term;
        slope += term.val() * bi.val();
    }
    (sum.ln() + mx, slope / sum.val())
}

/// Near the money, solve for the normal variate directly. Dividing the
/// centered exercise equation by the largest loading keeps the slope
/// finite even when every variance rounds to zero.
fn critical_state<T: Real>(p: &SwaptionPrep<T>) -> Res<(T, T, bool)> {
    let max_nu = p
        .legs
        .iter()
        .map(|l| l.nu)
        .max_by(|a, b| a.val().total_cmp(&b.val()))
        .unwrap_or_else(T::zero);
    let far = || {
        let x = solve_critical_state_ift(p)?;
        Ok((x, fin(x / p.sqrt_v_x)?, false))
    };
    if max_nu.val() <= 0.
        || max_nu.val() > 0.05
        || p.swap_pv.val().abs() > 0.01 * p.live_fixed_pv.val()
    {
        return far();
    }
    let cash = p.live_fixed_pv.val();
    let unit = max_nu.val();
    let mut z = 0.;
    let live = || p.legs.iter().filter(|l| l.nu.val() > 0.);
    let equation = |z: f64| {
        let (mut h, mut dh) = (p.swap_pv.val() / cash / unit, 0.);
        for l in live() {
            let nu = l.nu.val();
            let a = l.weight.val() * l.forward.val() / cash * (nu / unit);
            let d = z - nu * 0.5;
            h += a * d * decay_ratio(-nu * d);
            dh += a * (nu * d).exp();
        }
        (h, dh)
    };
    for _ in 0..8 {
        let (h, dh) = equation(z);
        let next = z - h / dh;
        if !next.is_finite() || (next * unit).abs() > 0.25 {
            return far();
        }
        if z == next {
            break;
        }
        z = next;
    }
    let initial = mul_ratio(T::one(), p.swap_pv / p.live_fixed_pv, max_nu);
    let residual = |z: T| {
        let mut h = initial;
        for l in live() {
            let a = mul_ratio(l.weight * l.forward / p.live_fixed_pv, l.nu, max_nu);
            let d = z - l.nu * 0.5;
            h += a * d * decay_ratio(-l.nu * d);
        }
        h
    };
    let z = try_ift_lift_1d_iterated(z, equation(z).1, residual)
        .map_err(|_| NumericalFailure("swaption IFT"))?;
    Ok((fin(z * p.sqrt_v_x)?, fin(z)?, true))
}

/// Solve the unique critical Schwartz-1F state $x^*$ via safeguarded Newton + 1D IFT lift.
fn solve_critical_state_ift<T: Real>(p: &SwaptionPrep<T>) -> Res<T> {
    let mut betas = Vec::with_capacity(p.legs.len());
    let mut l_ad = Vec::with_capacity(p.legs.len());
    for l in p.legs.iter().filter(|l| l.beta.val() > 0.) {
        betas.push(l.beta);
        l_ad.push(fin((l.weight * l.forward).ln() - l.nu * l.nu * 0.5)?);
    }
    let lf: Vec<f64> = l_ad.iter().map(|x| x.val()).collect();
    let bf: Vec<f64> = betas.iter().map(|x| x.val()).collect();
    let log_c = fin(p.live_fixed_pv.ln())?;
    let log_cf = log_c.val();

    let (l0, b_bar) = lse_shifted(&lf, &bf, 0.0);
    let (b_min, b_max) = bf.iter().fold((f64::INFINITY, 0.0_f64), |(lo, hi), &b| {
        (lo.min(b), hi.max(b))
    });
    let delta = log_cf - l0;
    let (a, b) = (delta / b_max, delta / b_min);
    let pad = 1e-11 * (1.0 + a.abs().max(b.abs()));
    let (x_lo, x_hi) = (a.min(b) - pad, a.max(b) + pad);
    let guess = delta / b_bar;
    if !x_lo.is_finite() || !x_hi.is_finite() || !guess.is_finite() {
        return Err(NumericalFailure("non-finite swaption root bracket"));
    }

    let h_dh = |x: f64| {
        let (v, dv) = lse_shifted(&lf, &bf, x);
        (v - log_cf, dv)
    };
    let mut x_star =
        newton_safe_solve_with_guess(h_dh, x_lo, x_hi, guess.clamp(x_lo, x_hi), 1e-15, 64)
            .map_err(|_| NumericalFailure("swaption Newton failed"))?;
    for _ in 0..3 {
        let (h, dh) = h_dh(x_star);
        if h.abs() <= 4.0 * f64::EPSILON * (1.0 + log_cf.abs()) {
            break;
        }
        x_star = fin(x_star - h / dh)?;
    }
    let residual = |x: T| lse_shifted(&l_ad, &betas, x).0 - log_c;
    fin(try_ift_lift_1d_iterated(x_star, h_dh(x_star).1, residual)
        .map_err(|_| NumericalFailure("swaption IFT"))?)
}

impl<T: Real> DatedCommoditySwaption<T> {
    pub fn new(
        expiry_date: Date,
        swap_type: SwapType,
        periods: Vec<CommoditySwaptionPeriod<T>>,
    ) -> Res<Self> {
        let swaption = Self {
            expiry_date,
            swap_type,
            periods,
        };
        swaption.validate()?;
        Ok(swaption)
    }

    fn validate(&self) -> Res<()> {
        if self.periods.is_empty()
            || self.periods.iter().any(|p| {
                p.futures_maturity < self.expiry_date
                    || p.payment_date < self.expiry_date
                    || !is_pos(p.notional)
                    || !is_pos(p.forward_price)
                    || !p.fixed_price.all_lanes_finite()
            })
        {
            return Err(InvalidTerms("invalid swaption periods"));
        }
        Ok(())
    }

    pub fn periods(&self) -> &[CommoditySwaptionPeriod<T>] {
        &self.periods
    }

    fn prepare(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc_curve: &dyn YieldTermStructure<T>,
        model: &Schwartz1FParams<T>,
    ) -> Res<SwaptionPrep<T>> {
        self.validate()?;
        model.validate()?;
        let z = T::zero();
        if self.expiry_date < as_of {
            return Ok(SwaptionPrep {
                legs: Vec::new(),
                sqrt_v_x: z,
                fixed_pv: z,
                live_fixed_pv: z,
                float_pv: z,
                swap_pv: z,
            });
        }
        let t_e = yf_nonneg(dc, as_of, self.expiry_date)?;
        let disc = CashflowDiscount::new(disc_curve, dc, as_of)?;
        let sqrt_v_x = fin(model.sigma * sqrt_pos(decay_ratio(model.kappa * (2. * t_e)) * t_e))?;
        let mut legs = Vec::with_capacity(self.periods.len());
        let (mut fixed_pv, mut float_pv, mut live_fixed_pv, mut swap_pv) = (z, z, z, z);
        for p in &self.periods {
            let weight = p.notional * disc.at(p.payment_date)?;
            let beta = model.futures_loading(t_e, yf_nonneg(dc, as_of, p.futures_maturity)?)?;
            legs.push(SwaptionLegPrep {
                weight,
                forward: p.forward_price,
                beta,
                nu: beta * sqrt_v_x,
            });
            // Net deterministic periods before summing so a large offsetting
            // pair cannot erase the strike on a smaller live period.
            let fixed = weight * p.fixed_price;
            let spread = weight * (p.forward_price - p.fixed_price);
            fixed_pv += fixed;
            float_pv += weight * p.forward_price;
            live_fixed_pv += if beta.val() == 0. { -spread } else { fixed };
            swap_pv += spread;
        }
        Ok(SwaptionPrep {
            legs,
            sqrt_v_x,
            fixed_pv: fin(fixed_pv)?,
            live_fixed_pv: fin(live_fixed_pv)?,
            float_pv: fin(float_pv)?,
            swap_pv: fin(swap_pv)?,
        })
    }

    fn opt_type(&self) -> OptionType {
        if matches!(self.swap_type, SwapType::Payer) {
            OptionType::Call
        } else {
            OptionType::Put
        }
    }

    fn trivial_npv(&self, p: &SwaptionPrep<T>) -> Option<T> {
        let opt = self.opt_type();
        if p.live_fixed_pv.val() <= 0.0 {
            Some(if opt.is_call() { p.swap_pv } else { T::zero() })
        } else if p.sqrt_v_x.val() <= 0.0 || p.legs.iter().all(|l| l.beta.val() == 0.) {
            Some(intrinsic(opt, p.swap_pv))
        } else {
            None
        }
    }

    /// Exact Schwartz-1F Jamshidian decomposition into weighted Black futures options.
    pub fn price_jamshidian(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
        model: &Schwartz1FParams<T>,
    ) -> Res<DatedCommoditySwaptionValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let z = T::zero();
            let prep = self.prepare(as_of, dc, disc, model)?;
            let opt = self.opt_type();
            let (mut npv, cx, cz, centered) = if let Some(v) = self.trivial_npv(&prep) {
                (v, None, None, false)
            } else {
                let (x_star, z_star, centered) = critical_state(&prep)?;
                (z, Some(x_star), Some(z_star), centered)
            };
            let mut components = Vec::with_capacity(prep.legs.len());
            let mut exercise_cost = z;
            for (i, l) in prep.legs.iter().enumerate() {
                let critical_strike = if let Some(x_star) = cx {
                    let k = fin(l.forward * (l.beta * x_star - l.nu * l.nu * 0.5).exp())?;
                    if l.beta.val() > 0. {
                        exercise_cost += l.weight * k;
                    }
                    k
                } else {
                    self.periods[i].fixed_price
                };
                components.push(CommoditySwaptionComponent {
                    period: i,
                    weight: l.weight,
                    forward_price: l.forward,
                    critical_strike,
                    total_std_dev: fin(l.nu)?,
                    option_pv: z,
                });
            }
            if let Some(z_star) = cz {
                // Large, nearly cancelling log terms can lose the common strike scale.
                // At the exercise boundary the weighted strikes must fund the fixed leg.
                let scale = if centered {
                    T::one()
                } else {
                    fin(prep.live_fixed_pv / fin(exercise_cost)?)?
                };
                for (component, leg) in components.iter_mut().zip(&prep.legs) {
                    if leg.beta.val() == 0. {
                        continue;
                    }
                    component.critical_strike = fin(component.critical_strike * scale)?;
                    let gap = if centered {
                        -leg.forward * (leg.nu * (z_star - leg.nu * 0.5)).exp_m1()
                    } else {
                        leg.forward - component.critical_strike
                    };
                    component.option_pv = fin(leg.weight
                        * black_std(opt, leg.forward, component.critical_strike, gap, leg.nu))?;
                    npv += component.option_pv;
                }
            }
            Ok(DatedCommoditySwaptionValuation {
                npv: fin(npv)?,
                swap_pv: prep.swap_pv,
                fixed_leg_pv: prep.fixed_pv,
                floating_leg_pv: prep.float_pv,
                critical_state_x: cx,
                critical_state_z: cz,
                components,
            })
        })
    }

    /// Gauss–Hermite integration of the Schwartz-1F payoff using the same exercise
    /// boundary as [`Self::price_jamshidian`]. Check convergence by increasing the order.
    pub fn price_gauss_hermite(
        &self,
        as_of: Date,
        dc: &DayCounter,
        disc: &dyn YieldTermStructure<T>,
        model: &Schwartz1FParams<T>,
        gh_order: usize,
    ) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if !(MIN_GH_ORDER..=MAX_GH_ORDER).contains(&gh_order) {
                return Err(InvalidTerms("gh_order in [8, 512]"));
            }
            let prep = self.prepare(as_of, dc, disc, model)?;
            if let Some(npv) = self.trivial_npv(&prep) {
                return fin(npv);
            }
            let (_, z_star, _) = critical_state(&prep)?;
            let rule = gauss_hermite(gh_order, 0.5).map_err(|_| NumericalFailure("GH(0.5)"))?;
            // Normalize at the origin so reflection is continuous even at low order.
            let nodes: Vec<_> = rule
                .nodes()
                .iter()
                .zip(rule.weights())
                .map(|(&y, &w)| {
                    let z = HALF_LINE_GH_SCALE * y * y;
                    (z, w * (y * y - z * z * 0.5).exp())
                })
                .collect();
            let mass = nodes.iter().map(|&(_, w)| w).sum::<f64>() * 2.;
            // Each futures term tilts the normal by its own total volatility.
            // Integrate the smaller tail so a distant peak cannot fall beyond the nodes.
            let upper_tail = |edge: T| {
                let reflect = edge.val() < 0.;
                let a = if reflect { -edge } else { edge };
                let mut sum = T::zero();
                for &(z, w) in &nodes {
                    if w > 0. && a.val() < 39. {
                        sum += (-a * (a * 0.5 + z)).exp() * w;
                    }
                }
                let tail = sum / mass;
                if reflect { T::one() - tail } else { tail }
            };
            let sign = opt_sign(self.opt_type());
            let mut value = prep.swap_pv * sign * upper_tail(z_star * sign);
            for l in prep.legs.iter().filter(|l| l.beta.val() > 0.) {
                // Both sides use the same interval Φ(z*) − Φ(z*−ν).
                // Reflect it about zero and integrate the density difference
                // directly for short intervals, before summing the weights.
                let middle = z_star - l.nu * 0.5;
                let mid = if middle.val() < 0. { -middle } else { middle };
                let a = mid + l.nu * 0.5;
                let interval = if l.nu.val() > 0.05 {
                    upper_tail(mid - l.nu * 0.5) - upper_tail(a)
                } else if a.val() > 39. {
                    T::zero()
                } else {
                    let mut sum = T::zero();
                    for &(z, w) in &nodes {
                        if w > 0. {
                            let y = l.nu * (mid + z);
                            let diff = if y.val().abs() < 1e-3 {
                                // Symmetric density difference preserves the
                                // vanishing second derivative at zero width.
                                let y2 = y * y;
                                let center = -mid * (mid * 0.5 + z) - l.nu * l.nu * 0.125;
                                center.exp() * y * (T::one() + y2 * (y2 / 1920. + 1. / 24.))
                            } else {
                                (-a * (a * 0.5 + z)).exp() * y.exp_m1()
                            };
                            sum += diff * w;
                        }
                    }
                    sum / mass
                };
                value += l.weight * l.forward * interval;
            }
            let npv = fin(value)?;
            let lower = intrinsic(self.opt_type(), prep.swap_pv);
            let tol = 64. * f64::EPSILON * prep.live_fixed_pv.val().max(prep.swap_pv.val().abs());
            if npv.val() < lower.val() - tol {
                return Err(NumericalFailure(
                    "swaption quadrature below intrinsic value",
                ));
            }
            Ok(if npv.val() < lower.val() { lower } else { npv })
        })
    }
}
