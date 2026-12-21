//! Dated Commodity Average Price Options (`DatedCommodityApo`), Commodity Spread Options
//! (`DatedCommoditySpreadOption`), and Schwartz-1F Jamshidian Commodity Swaptions
//! (`DatedCommoditySwaption`).

use CommodityOptionError::{InvalidMarket, InvalidTerms, NumericalFailure};
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure};
use ql_instruments::{BarrierType, OptionType, SwapType};
use ql_math::ou_moments::decay_ratio;
use ql_math::sample_moments::AntitheticStats;
use ql_math::{
    PhiloxRng, gauss_hermite, gauss_jacobi, newton_safe_solve_with_guess, probabilist_gauss_hermite,
};
use ql_time::{Date, DayCounter};
use ql_vol::black76_undiscounted;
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
            let (k, s, span) = (self.kappa, self.sigma, (mat_i - t_min) + (mat_j - t_min));
            fin(s * s * (-k * span).exp() * t_min * decay_ratio(k * (2.0 * t_min)))
        })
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
    let t = if end == start {
        0.0
    } else {
        dc.year_fraction(start, end, None, None)
    };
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
fn black_std<T: Real>(opt: OptionType, f: T, k: T, sd: T) -> T {
    if k.val() <= 0.0 {
        return if opt.is_call() { f - k } else { T::zero() };
    }
    if sd.val() <= 0.0 {
        return intrinsic(opt, f - k);
    }
    black76_undiscounted(f, k, sd, T::one(), opt.is_call())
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
fn digital_std<T: Real>(opt: OptionType, f: T, k: T, sd: T, cash: T) -> Res<T> {
    if k.val() <= 0.0 {
        return Ok(if opt.is_call() { cash } else { T::zero() });
    }
    if sd.val() <= 1e-15 {
        return step_payoff(f - k, opt, cash, Some(sd));
    }
    Ok(cash * (((f / k).ln() / sd - sd * 0.5) * opt_sign(opt)).norm_cdf())
}

/// PSD lower-triangular Cholesky `L` (`L L^T = C`), zeroing rank-deficient pivots cleanly.
fn cholesky_psd<T: Real>(cov: &[T], m: usize) -> Res<Vec<T>> {
    let mut l = vec![T::zero(); m * m];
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
    if corr.len() != n * n {
        return Err(InvalidMarket("corr matrix must be n x n"));
    }
    for i in 0..n {
        if !corr[i * n + i].all_lanes_finite() || (corr[i * n + i].val() - 1.0).abs() > 1e-12 {
            return Err(InvalidMarket("corr diagonal must equal 1"));
        }
        for j in 0..i {
            let (a, b) = (corr[i * n + j], corr[j * n + i]);
            if !a.all_lanes_finite()
                || !b.all_lanes_finite()
                || (a.val() - b.val()).abs() > 1e-12
                || a.val().abs() > 1.0 + 1e-12
            {
                return Err(InvalidMarket("corr must be symmetric in [-1, 1]"));
            }
        }
    }
    let primal: Vec<f64> = corr.iter().map(|x| x.val()).collect();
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
    /// Normalize strictly positive fixing weights in place to sum to `1.0`.
    pub fn normalize_weights(fixings: &mut [Self]) -> Res<()> {
        if fixings.is_empty()
            || fixings
                .iter()
                .any(|f| !f.weight.is_finite() || f.weight <= 0.0)
        {
            return Err(InvalidTerms("weights must be non-empty and > 0"));
        }
        let s: f64 = fixings.iter().map(|f| f.weight).sum();
        if !s.is_finite() {
            return Err(InvalidTerms("weight sum must be finite"));
        }
        fixings.iter_mut().for_each(|f| f.weight /= s);
        Ok(())
    }
}

/// Payoff structure of a [`DatedCommodityApo`].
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
    fn is_breached(&self, px: f64) -> bool {
        let lvl = self.level.val();
        match self.barrier_type {
            BarrierType::UpAndOut => {
                if self.strict {
                    px > lvl
                } else {
                    px >= lvl
                }
            }
            BarrierType::DownAndOut => {
                if self.strict {
                    px < lvl
                } else {
                    px <= lvl
                }
            }
            _ => false,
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
    /// Number of simulated paths, at least two. An odd antithetic count ends with one unpaired draw.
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
            knocked_out |= bar.is_some_and(|b| b.is_breached(px.val()));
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

fn vol_pair_cov<T: Real>(fi: &LiveFixing<T>, fj: &LiveFixing<T>, rho: T) -> Res<T> {
    let vi = fi.vol.ok_or(InvalidMarket("missing vol"))?;
    let vj = fj.vol.ok_or(InvalidMarket("missing vol"))?;
    Ok(rho * vi * vj * fi.t_fix.min(fj.t_fix))
}

fn live_covariance<T: Real>(
    live: &[LiveFixing<T>],
    n: usize,
    model: &CommodityApoModel<T>,
) -> Res<Vec<T>> {
    model.validate(n)?;
    let m = live.len();
    let mut cov = vec![T::zero(); m * m];
    for i in 0..m {
        for j in 0..=i {
            let (fi, fj) = (&live[i], &live[j]);
            let c = match model {
                CommodityApoModel::TermFuturesVol {
                    decorrelation_beta: b,
                } => vol_pair_cov(fi, fj, (-*b * (fi.t_mat - fj.t_mat).abs()).exp())?,
                CommodityApoModel::TermFuturesVolMatrix { correlations } => {
                    vol_pair_cov(fi, fj, correlations[fi.orig_idx * n + fj.orig_idx])?
                }
                CommodityApoModel::Schwartz1F(p) => {
                    p.log_futures_covariance(fi.t_fix, fi.t_mat, fj.t_fix, fj.t_mat)?
                }
            };
            cov[i * m + j] = c;
            cov[j * m + i] = c;
        }
    }
    Ok(cov)
}

fn tw_moments<T: Real>(live: &[LiveFixing<T>], cov: &[T]) -> Res<(T, T, T)> {
    let m = live.len();
    let m1 = live.iter().fold(T::zero(), |a, f| a + f.forward * f.weight);
    if !is_pos(m1) {
        return Err(NumericalFailure("m1 <= 0"));
    }
    let mut mu2 = T::zero();
    for i in 0..m {
        let xi = live[i].forward * live[i].weight;
        mu2 += xi * xi * cov[i * m + i].exp_m1();
        for j in 0..i {
            mu2 += xi * (live[j].forward * live[j].weight) * cov[i * m + j].exp_m1() * 2.0;
        }
    }
    let rv = mu2 / (m1 * m1);
    if !rv.all_lanes_finite() || rv.val() < -1e-10 {
        return Err(NumericalFailure("var < 0"));
    }
    Ok((fin(m1)?, fin(m1 * m1 + mu2)?, fin(sqrt_pos(rv.ln_1p()))?))
}

fn simulate_apo_mc<T: Real>(
    apo: &DatedCommodityApo<T>,
    sp: &SeasonedSplit<T>,
    cov: &[T],
    cfg: CommodityApoMcConfig,
) -> Res<(T, f64, f64, usize)> {
    let m = sp.live.len();
    let chol = cholesky_psd(cov, m)?;
    let drift: Vec<T> = (0..m).map(|i| -cov[i * m + i] * 0.5).collect();
    let rng = PhiloxRng::new(cfg.seed);
    let mut z_buf = vec![0.0_f64; m];
    let eval = |zv: &[f64], sgn: f64| -> Res<(T, bool)> {
        let (mut avg_fut, mut ko) = (T::zero(), false);
        for i in 0..m {
            let shock = (0..=i).fold(drift[i], |s, p| s + chol[i * m + p] * (sgn * zv[p]));
            let px = sp.live[i].forward * shock.exp();
            ko |= apo.barrier.is_some_and(|b| b.is_breached(px.val()));
            avg_fut += px * sp.live[i].weight;
        }
        if ko {
            Ok((apo.barrier.map_or(T::zero(), |b| b.rebate), true))
        } else {
            Ok((apo.unit_payoff(sp.accrued + avg_fut)?, false))
        }
    };
    let n_draws = if cfg.antithetic {
        cfg.paths.div_ceil(2)
    } else {
        cfg.paths
    };
    let mut stats = AntitheticStats::new(cfg.antithetic);
    let sample_error = |_| NumericalFailure("invalid Monte Carlo moments");
    let (mut sum, mut ko_hits) = (T::zero(), 0);
    for draw in 0..n_draws {
        for (b, chunk) in z_buf.chunks_mut(4).enumerate() {
            chunk.copy_from_slice(&rng.normal4(draw as u64, b as u32)[..chunk.len()]);
        }
        let (p1, k1) = eval(&z_buf, 1.0)?;
        stats.push(p1.val()).map_err(sample_error)?;
        ko_hits += usize::from(k1);
        // Keep the paired AD reduction order, with half weight for a final singleton.
        if cfg.antithetic && draw < cfg.paths / 2 {
            let (p2, k2) = eval(&z_buf, -1.0)?;
            stats.push(p2.val()).map_err(sample_error)?;
            ko_hits += usize::from(k2);
            sum += (p1 + p2) * 0.5;
        } else {
            sum += if cfg.antithetic { p1 * 0.5 } else { p1 };
        }
    }
    let (_, se) = stats.finish().map_err(sample_error)?;
    let weight = if cfg.antithetic { 0.5 } else { 1.0 };
    Ok((
        sum / (cfg.paths as f64 * weight),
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
            validate_fixings(&fixings, payment_date)?;
            let ok_terms = is_pos(gearing)
                && is_pos(quantity)
                && spread.all_lanes_finite()
                && strike.all_lanes_finite();
            if !ok_terms {
                return Err(InvalidTerms("invalid gearing, quantity, spread, or strike"));
            }
            match payoff {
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
            if let Some(b) = &barrier {
                b.validate()?;
            }
            Ok(Self {
                fixings,
                gearing,
                spread,
                strike,
                quantity,
                option_type,
                payment_date,
                payoff,
                barrier,
            })
        })
    }

    pub fn fixings(&self) -> &[CommodityApoFixing<T>] {
        &self.fixings
    }

    fn unit_payoff(&self, total_avg: T) -> Res<T> {
        let diff = self.gearing * total_avg + self.spread - self.strike;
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

    fn trivial_unit(&self, sp: &SeasonedSplit<T>) -> Res<Option<T>> {
        if sp.knocked_out {
            Ok(Some(self.barrier.map_or(T::zero(), |b| b.rebate)))
        } else if sp.live.is_empty() {
            Ok(Some(self.unit_payoff(sp.accrued)?))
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
        let m1 = sp.live.iter().fold(z, |a, f| a + f.forward * f.weight);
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
            let (df, base_k, sp, m1_raw) = self.prepare_apo(as_of, dc, disc, model)?;
            let k_eff = fin(base_k - sp.accrued)?;
            let (unit, m1, m2, sd, eff_vol) = if self.payment_date < as_of {
                (z, z, z, z, z)
            } else if let Some(u) = self.trivial_unit(&sp)? {
                (u, m1_raw, fin(m1_raw * m1_raw)?, z, z)
            } else {
                if self.barrier.is_some() {
                    return Err(InvalidTerms("live barrier requires price_monte_carlo"));
                }
                let cov = live_covariance(&sp.live, self.fixings.len(), model)?;
                let (m1, m2, sd) = tw_moments(&sp.live, &cov)?;
                let t_max = sp.live.iter().map(|f| f.t_fix).fold(0.0_f64, f64::max);
                let ev = fin(if t_max > 0.0 { sd / t_max.sqrt() } else { z })?;
                let u = match self.payoff {
                    CommodityApoPayoff::Vanilla { floor, cap } => {
                        let (eta, g, opt) =
                            (opt_sign(self.option_type), self.gearing, self.option_type);
                        let (fl0, k1) = floor.map_or((z, k_eff), |fl| (fl, k_eff + (fl / g) * eta));
                        let cap_sub =
                            cap.map_or(z, |cp| g * black_std(opt, m1, k_eff + (cp / g) * eta, sd));
                        fl0 + g * black_std(opt, m1, k1, sd) - cap_sub
                    }
                    CommodityApoPayoff::CashOrNothing { cash_payout } => {
                        digital_std(self.option_type, m1, k_eff, sd, cash_payout)?
                    }
                };
                (u, m1, m2, sd, ev)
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
                future_count: sp.live.len(),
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
                let cov = live_covariance(&sp.live, self.fixings.len(), model)?;
                simulate_apo_mc(self, &sp, &cov, cfg)?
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
    live: Vec<LiveFixing<T>>,
    m1: T,
    sd: T,
}

#[derive(Clone, Copy)]
struct BivSpread<T: Real> {
    m1: T,
    m2: T,
    k: T,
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
        let sp = split_seasoned(fixings, as_of, dc, fx.unwrap_or_else(T::one), None)?;
        if sp.live.is_empty() {
            return Ok(ResolvedLeg {
                accrued: sp.accrued,
                live: Vec::new(),
                m1: T::zero(),
                sd: T::zero(),
            });
        }
        let ov = s1f.map(|p| CommodityApoModel::Schwartz1F(*p));
        let cov = live_covariance(&sp.live, fixings.len(), ov.as_ref().unwrap_or(model))?;
        let (m1, _, sd) = tw_moments(&sp.live, &cov)?;
        Ok(ResolvedLeg {
            accrued: sp.accrued,
            live: sp.live,
            m1,
            sd,
        })
    })
}

fn cross_leg_corr<T: Real>(
    l1: &ResolvedLeg<T>,
    l2: &ResolvedLeg<T>,
    cm: &CommoditySpreadCorrelation<T>,
) -> Res<T> {
    if l1.sd.val() <= 0.0 || l2.sd.val() <= 0.0 {
        return Ok(T::zero());
    }
    let mut excess = T::zero();
    for f1 in &l1.live {
        for f2 in &l2.live {
            let c = match cm {
                CommoditySpreadCorrelation::Constant(rho) => vol_pair_cov(f1, f2, *rho)?,
                CommoditySpreadCorrelation::ExponentialMaturityDecay { base_rho, beta } => {
                    vol_pair_cov(
                        f1,
                        f2,
                        *base_rho * (-*beta * (f1.t_mat - f2.t_mat).abs()).exp(),
                    )?
                }
                CommoditySpreadCorrelation::Schwartz1F(p) => {
                    p.log_futures_covariance(f1.t_fix, f1.t_mat, f2.t_fix, f2.t_mat)?
                }
            };
            excess += (f1.forward * f1.weight) * (f2.forward * f2.weight) * c.exp_m1();
        }
    }
    let rel = excess / (l1.m1 * l2.m1);
    if !rel.all_lanes_finite() || rel.val() <= -1.0 {
        return Err(NumericalFailure("invalid cross-moment"));
    }
    let raw = rel.ln_1p() / (l1.sd * l2.sd);
    let clamped = if raw.val().abs() > 1.0 {
        raw + T::from_f64(raw.val().signum() - raw.val())
    } else {
        raw
    };
    fin(clamped)
}

fn log_a2_plus_k<T: Real>(la2: T, k: T) -> (T, T) {
    if k.val() == 0.0 {
        let ratio = k / la2.exp();
        return (la2 + ratio.ln_1p(), T::one() / (T::one() + ratio));
    }
    let lk = k.ln();
    let shift = la2.val().max(lk.val());
    let (u2, uk) = ((la2 - shift).exp(), (lk - shift).exp());
    let us = u2 + uk;
    (us.ln() + shift, u2 / us)
}

/// Primal sorted crossing root(s) of $\ln \mu_{1|2}(z) - \ln(A_2(z) + K) = 0$ for $K \ge 0, s_2 > 0$.
fn crossing_roots_primal<T: Real>(b: &BivSpread<T>, rho: f64) -> Vec<f64> {
    let (mu1, mu2, k, s1, s2) = (b.m1.val(), b.m2.val(), b.k.val(), b.s1.val(), b.s2.val());
    let a1 = rho * s1;
    let (c1, c2) = (mu1.ln() - 0.5 * a1 * a1, mu2.ln() - 0.5 * s2 * s2);
    if k == 0.0 {
        return ((a1 - s2).abs() > 1e-12)
            .then_some((c2 - c1) / (a1 - s2))
            .into_iter()
            .collect();
    }
    let r_dr = |z: f64| -> (f64, f64) {
        let (ls, sh) = log_a2_plus_k(c2 + s2 * z, k);
        ((c1 + a1 * z) - ls, a1 - s2 * sh)
    };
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
    if a1 <= 0.0 || a1 >= s2 {
        if (a1 == 0.0 && mu1 <= k) || ((a1 - s2).abs() <= 1e-14 && c1 <= c2) {
            return Vec::new();
        }
        let step = if (r_dr(0.0).0 > 0.0) == (a1 <= 0.0) {
            2.0
        } else {
            -2.0
        };
        return seek(0.0, step).into_iter().collect();
    }
    let zp = (((a1 * k) / ((s2 - a1) * mu2)).ln() + 0.5 * s2 * s2) / s2;
    if !zp.is_finite() || r_dr(zp).0 <= 0.0 {
        return Vec::new();
    }
    [seek(zp, -1.0), seek(zp, 1.0)]
        .into_iter()
        .flatten()
        .collect()
}

/// Exact analytical spread price at $|\rho| = 1$ with `b.k >= 0` and IFT-lifted crossing roots.
fn perfect_corr_spread<T: Real>(b: BivSpread<T>, rho_sgn: f64) -> Res<T> {
    let a1 = b.s1 * rho_sgn;
    let (c1, c2) = (b.m1.ln() - a1 * a1 * 0.5, b.m2.ln() - b.s2 * b.s2 * 0.5);
    let eval = |z: T| {
        let (ls, sh) = log_a2_plus_k(c2 + b.s2 * z, b.k);
        let d2 = -b.s2.val().powi(2) * sh.val() * (1.0 - sh.val());
        ((c1 + a1 * z) - ls, a1 - b.s2 * sh, d2)
    };
    let lift = |z0: f64| -> Res<(T, f64)> {
        let (_, dr, d2) = eval(T::from_f64(z0));
        let za = try_ift_lift_1d(z0, |z| eval(z).0, dr, d2)
            .map_err(|_| NumericalFailure("spread IFT"))?;
        Ok((za, dr.val()))
    };
    let int_call = |lo: Option<T>, hi: Option<T>| {
        let d = |sh: T| {
            hi.map_or(T::one(), |u| (u - sh).norm_cdf())
                - lo.map_or(T::zero(), |l| (l - sh).norm_cdf())
        };
        b.m1 * d(a1) - b.m2 * d(b.s2) - b.k * d(T::zero())
    };
    let roots = crossing_roots_primal(&b, rho_sgn);
    let mut d_rho = T::zero();
    let mut accum_drho = |za: T| {
        let (_, dr_t, _) = eval(za);
        if dr_t.val().abs() > 1e-12 {
            let a2 = (c2 + b.s2 * za).exp();
            d_rho -= (b.s1 * b.s2 * a2 * za.norm_pdf()) / dr_t.abs();
        }
    };
    let call_v = match roots.as_slice() {
        [] => {
            let mid = b.m1.val() * (-0.5 * a1.val().powi(2)).exp()
                - b.m2.val() * (-0.5 * b.s2.val().powi(2)).exp()
                - b.k.val();
            if mid > 0.0 {
                b.m1 - b.m2 - b.k
            } else {
                T::zero()
            }
        }
        &[z0] => {
            let (za, sl) = lift(z0)?;
            accum_drho(za);
            if sl > 0.0 {
                int_call(Some(za), None)
            } else {
                int_call(None, Some(za))
            }
        }
        &[z0, z1] => {
            let za0 = lift(z0)?.0;
            let za1 = lift(z1)?.0;
            accum_drho(za0);
            accum_drho(za1);
            int_call(Some(za0), Some(za1))
        }
        _ => unreachable!(),
    } + (b.rho - T::from_f64(rho_sgn)) * d_rho;
    Ok(if b.opt.is_call() {
        call_v
    } else {
        call_v - (b.m1 - b.m2 - b.k)
    })
}

fn integrate_split_normal<T: Real>(
    roots: &[f64],
    hb: f64,
    gh_order: usize,
    cond: impl Fn(f64) -> T,
) -> Res<T> {
    let gl = gauss_jacobi((gh_order * 3 / 4).clamp(32, 96), 0.0, 0.0)
        .map_err(|_| NumericalFailure("GL failed"))?;
    let gh = gauss_hermite(gh_order, 0.5).map_err(|_| NumericalFailure("GH(0.5) failed"))?;
    let inv = 1.0 / TAU.sqrt();
    let fin_seg = |a: f64, b: f64| -> T {
        let (mid, half, mut s) = (0.5 * (a + b), 0.5 * (b - a), T::zero());
        for (&u, &w) in gl.nodes().iter().zip(gl.weights()) {
            let z = mid + half * u;
            s += cond(z) * (half * w * (-0.5 * z * z).exp() * inv);
        }
        s
    };
    let tail = |edge: f64, sgn: f64| -> T {
        let mut s = T::zero();
        for (&y, &w) in gh.nodes().iter().zip(gh.weights()) {
            if y > 0.0 {
                let z = edge + sgn * HALF_LINE_GH_SCALE * y * y;
                let ex = y * y - 0.5 * z * z;
                if ex > -700.0 {
                    s += cond(z) * (2.0 * w * HALF_LINE_GH_SCALE * inv * ex.exp());
                }
            }
        }
        s
    };
    let (z0, z1) = (
        roots[0].clamp(-10.0, 10.0),
        roots[roots.len() - 1].clamp(-10.0, 10.0),
    );
    let mid = if roots.len() == 1 || z1 - hb <= z0 + hb {
        fin_seg(z0 - hb, z1 + hb)
    } else {
        fin_seg(z0 - hb, z0 + hb) + fin_seg(z0 + hb, z1 - hb) + fin_seg(z1 - hb, z1 + hb)
    };
    fin(tail(z0 - hb, -1.0) + mid + tail(z1 + hb, 1.0))
}

/// Exact 1D conditional Gauss–Hermite price and Kirk analytical diagnostic for bivariate lognormal spread.
fn price_bivariate_spread<T: Real>(mut b: BivSpread<T>, gh_order: usize) -> Res<(T, T)> {
    let trivial = match (b.s1.val() <= 0.0, b.s2.val() <= 0.0) {
        (true, true) => Some(intrinsic(b.opt, b.m1 - b.m2 - b.k)),
        (false, true) => Some(black_std(b.opt, b.m1, b.m2 + b.k, b.s1)),
        (true, false) => Some(black_std(flip_opt(b.opt), b.m2, b.m1 - b.k, b.s2)),
        (false, false) => None,
    };
    if let Some(v) = trivial {
        return Ok((v, v));
    }
    if b.k.val() < 0.0 {
        (b.m1, b.m2, b.k, b.s1, b.s2, b.opt) = (b.m2, b.m1, -b.k, b.s2, b.s1, flip_opt(b.opt));
    }
    let y = b.m2 + b.k;
    let kb = b.m2 / y;
    let kvar = b.s1 * b.s1 + kb * kb * b.s2 * b.s2 - b.rho * kb * b.s1 * b.s2 * 2.0;
    let kirk = black_std(b.opt, b.m1, y, sqrt_pos(kvar));

    let omr2 = T::one() - b.rho * b.rho;
    if omr2.val() <= 1e-15 {
        let sgn = if b.rho.val() >= 0.0 { 1.0 } else { -1.0 };
        return Ok((perfect_corr_spread(b, sgn)?, kirk));
    }
    let rv1 = b.rho * b.s1;
    let (h1, h2, s_cond) = (-(rv1 * rv1) * 0.5, -(b.s2 * b.s2) * 0.5, b.s1 * omr2.sqrt());
    let cond = |z: f64| {
        let (f1, k2) = (
            b.m1 * (rv1 * z + h1).exp(),
            b.m2 * (b.s2 * z + h2).exp() + b.k,
        );
        black_std(b.opt, f1, k2, s_cond)
    };
    let slope = (rv1.val() - b.s2.val())
        .abs()
        .max(rv1.val().abs())
        .max(b.s2.val());
    let delta = s_cond.val() / slope.max(1e-12);
    let roots = if delta >= 0.45 {
        Vec::new()
    } else {
        crossing_roots_primal(&b, b.rho.val())
    };
    let gh = if roots.is_empty() {
        let r = probabilist_gauss_hermite(gh_order).map_err(|_| NumericalFailure("GH failed"))?;
        fin(r
            .nodes()
            .iter()
            .zip(r.weights())
            .fold(T::zero(), |s, (&z, &w)| s + cond(z) * w))?
    } else {
        integrate_split_normal(&roots, (10.0 * delta).min(3.0), gh_order, cond)?
    };
    Ok((gh, kirk))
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
            for leg in [&leg1, &leg2] {
                leg.with_parts(|fixings, model, fx| {
                    validate_fixings(fixings, payment_date)?;
                    model.validate(fixings.len())?;
                    if fx.is_some_and(|x| !is_pos(x)) {
                        return Err(InvalidMarket("fx_forward > 0"));
                    }
                    Ok(())
                })?;
            }
            if !(is_pos(weight1)
                && is_pos(weight2)
                && is_pos(quantity)
                && strike.all_lanes_finite())
            {
                return Err(InvalidTerms("invalid spread weights, quantity, or strike"));
            }
            let valid_rho = |r: T| r.all_lanes_finite() && r.val().abs() <= 1.0;
            match &correlation {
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
            Ok(Self {
                leg1,
                leg2,
                weight1,
                weight2,
                strike,
                quantity,
                option_type,
                payment_date,
                correlation,
            })
        })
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
            let (df, a1, a2, mu1, mu2, sd1, sd2, rho, k_eff, u_gh, u_kirk) =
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
                    let k_eff = fin(self.strike - a1 + a2)?;
                    let rho = cross_leg_corr(&r1, &r2, &self.correlation)?;
                    let (u_gh, u_kirk) = price_bivariate_spread(
                        BivSpread {
                            m1: mu1,
                            m2: mu2,
                            k: k_eff,
                            s1: r1.sd,
                            s2: r2.sd,
                            rho,
                            opt: self.option_type,
                        },
                        gh_order,
                    )?;
                    (df, a1, a2, mu1, mu2, r1.sd, r2.sd, rho, k_eff, u_gh, u_kirk)
                };
            let scale = self.quantity * df;
            let (npv, kirk_npv) = (fin(scale * u_gh)?, fin(scale * u_kirk)?);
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
    v_x: T,
    sqrt_v_x: T,
    fixed_pv: T,
    // A future with zero loading offsets the exercise cost in every state.
    live_fixed_pv: T,
    float_pv: T,
    swap_pv: T,
}

fn lse_shifted<T: Real>(l: &[T], b: &[T], x: T) -> (T, T, f64) {
    let mx = l.iter().zip(b).fold(f64::NEG_INFINITY, |m, (li, bi)| {
        m.max(li.val() + bi.val() * x.val())
    });
    let (mut su, mut sub, mut vb, mut u) =
        (T::zero(), T::zero(), 0.0_f64, Vec::with_capacity(l.len()));
    for (&li, &bi) in l.iter().zip(b) {
        let ui = (li + bi * x - mx).exp();
        su += ui;
        sub += ui * bi;
        u.push(ui.val());
    }
    let mb = sub / su;
    let (mb_f, su_f) = (mb.val(), su.val());
    for (uf, bi) in u.into_iter().zip(b) {
        vb += (uf / su_f) * (bi.val() - mb_f).powi(2);
    }
    (su.ln() + mx, mb, vb)
}

/// Solve the unique critical Schwartz-1F state $x^*$ via safeguarded Newton + 1D IFT lift.
fn solve_critical_state_ift<T: Real>(p: &SwaptionPrep<T>) -> Res<T> {
    let mut betas = Vec::with_capacity(p.legs.len());
    let mut l_ad = Vec::with_capacity(p.legs.len());
    for l in p.legs.iter().filter(|l| l.beta.val() > 0.) {
        betas.push(l.beta);
        l_ad.push(fin(
            (l.weight * l.forward).ln() - l.beta * l.beta * p.v_x * 0.5
        )?);
    }
    let lf: Vec<f64> = l_ad.iter().map(|x| x.val()).collect();
    let bf: Vec<f64> = betas.iter().map(|x| x.val()).collect();
    let log_c = fin(p.live_fixed_pv.ln())?;
    let log_cf = log_c.val();

    let (l0, b_bar, _) = lse_shifted(&lf, &bf, 0.0);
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
        let (v, dv, _) = lse_shifted(&lf, &bf, x);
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
    let (_, hp, h2) = lse_shifted(&l_ad, &betas, T::from_f64(x_star));
    let f_ift = |x: T| lse_shifted(&l_ad, &betas, x).0 - log_c;
    fin(try_ift_lift_1d(x_star, f_ift, hp, h2).map_err(|_| NumericalFailure("swaption IFT"))?)
}

impl<T: Real> DatedCommoditySwaption<T> {
    pub fn new(
        expiry_date: Date,
        swap_type: SwapType,
        periods: Vec<CommoditySwaptionPeriod<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            if periods.is_empty()
                || periods.iter().any(|p| {
                    p.futures_maturity < expiry_date
                        || p.payment_date < expiry_date
                        || !is_pos(p.notional)
                        || !is_pos(p.forward_price)
                        || !p.fixed_price.all_lanes_finite()
                })
            {
                return Err(InvalidTerms("invalid swaption periods"));
            }
            Ok(Self {
                expiry_date,
                swap_type,
                periods,
            })
        })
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
        model.validate()?;
        let z = T::zero();
        if self.expiry_date < as_of {
            return Ok(SwaptionPrep {
                legs: Vec::new(),
                v_x: z,
                sqrt_v_x: z,
                fixed_pv: z,
                live_fixed_pv: z,
                float_pv: z,
                swap_pv: z,
            });
        }
        let t_e = yf_nonneg(dc, as_of, self.expiry_date)?;
        let disc = CashflowDiscount::new(disc_curve, dc, as_of)?;
        let v_x = model.state_variance(t_e)?;
        let sqrt_v_x = sqrt_pos(v_x);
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
            v_x,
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
        } else if p.v_x.val() <= 0.0 || p.legs.iter().all(|l| l.beta.val() == 0.) {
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
            let (mut npv, cx, cz) = if let Some(v) = self.trivial_npv(&prep) {
                (v, None, None)
            } else {
                let x_star = solve_critical_state_ift(&prep)?;
                let z_star = fin(x_star / prep.sqrt_v_x)?;
                (z, Some(x_star), Some(z_star))
            };
            let mut components = Vec::with_capacity(prep.legs.len());
            let mut exercise_cost = z;
            for (i, l) in prep.legs.iter().enumerate() {
                let critical_strike = if let Some(x_star) = cx {
                    let k = fin(
                        l.forward * (l.beta * x_star - l.beta * l.beta * prep.v_x * 0.5).exp()
                    )?;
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
            if cx.is_some() {
                // Large, nearly cancelling log terms can lose the common strike scale.
                // At the exercise boundary the weighted strikes must fund the fixed leg.
                let scale = fin(prep.live_fixed_pv / fin(exercise_cost)?)?;
                for (component, leg) in components.iter_mut().zip(&prep.legs) {
                    if leg.beta.val() == 0. {
                        continue;
                    }
                    component.critical_strike = fin(component.critical_strike * scale)?;
                    component.option_pv =
                        fin(leg.weight
                            * black_std(opt, leg.forward, component.critical_strike, leg.nu))?;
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
            let z_star = fin(solve_critical_state_ift(&prep)? / prep.sqrt_v_x)?;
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
            let mut value = -prep.live_fixed_pv * upper_tail(z_star * sign);
            for l in prep.legs.iter().filter(|l| l.beta.val() > 0.) {
                value += l.weight * l.forward * upper_tail((z_star - l.nu) * sign);
            }
            let npv = fin(value * sign)?;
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
