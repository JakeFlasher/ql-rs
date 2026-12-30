//! Andersen--Bang (2024) Spike-and-Hike overnight risk-free rate (RFR) model.
//!
//! References:
//! - L. Andersen & D. Bang (2024), [Spike and hike modeling for interest rate derivatives](https://doi.org/10.1080/14697688.2024.2364800),
//!   *Quantitative Finance* 24(8), 1017–1033.
//! - A. Lyashenko & F. Mercurio (2019), *"Looking Forward to Backward-Looking Rates"*.
//! - J. Skov & D. Skovmand (2021), [Dynamic Term Structure Models for SOFR Futures](https://arxiv.org/abs/2103.11180), equations (18)–(21).
//!
//! # Decomposition (`r_t = x_t + phi(t) + H_t + S_t`)
//!
//! 1. **Hull--White OU factor `x_t`:** `dx_t = -kappa * x_t dt + sigma dW_t` (`x_0 = 0`,
//!    `kappa >= 0`, `sigma >= 0`), using Maclaurin-lifted decay ratios so `kappa = 0` (Ho--Lee)
//!    is `C^inf` smooth across `f64`, `Dual`, `Dual2`, and `TapeVar`.
//! 2. **Curve-fitting drift `phi(t)`:** matches any `YieldTermStructure<T>` `P^M(0, T)` to
//!    `< 1e-13` via `int_0^T phi(u) du = -ln P^M(0, T) + ln E^Q[exp(-int_0^T (x + H + S) du)]`.
//! 3. **Scheduled meeting jumps `H_t = sum_{t_m <= t} J_m`:** independent categorical jump laws
//!    `{(p_{m,j}, h_{m,j})}` (with softmax calibration) plus optional 2-state Markov regime chain.
//! 4. **Non-accumulating spikes `S_t`:** scheduled turn-of-period spikes (deterministic, Gaussian,
//!    shifted-exponential, or discrete) plus unscheduled compound-Poisson shot-noise spikes
//!    `S_t = sum_k xi_k exp(-alpha_S (t - tau_k)) 1_{t >= tau_k}` (or rectangular impulse duration
//!    `delta_S > 0`) with exponential or two-sided double-exponential amplitudes.
//!
//! # Continuous vs. Daily Compounding Error Bound
//!
//! For nonnegative annual rates bounded by `r`, replacing daily compounding
//! by continuous compounding at the same sampled rates changes log growth
//! by at most `0.5 * tau * delta_max * r²`. For signed rates with
//! `|r_i| <= r` and `delta_max * r < 1`, divide this bound by `1 - delta_max * r`.
//! This follows by integrating `x/(1+x)` over each accrual increment.
//! At 5% and equal steps of 1/252 year the annualized log difference is below
//! 0.05 bp. This excludes the separate error from sampling a continuous rate path.

use crate::rfr::{RfrRateType, hw_accrual_deviation, hw_optionlet_pv};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual2, IftSystemSensitivity, Real, TapeScope, try_ift_lift_1d_fallible};
use ql_curves::{
    YieldTermStructure, hull_white_compounded_log_convexity_per_year, log_discount_ratio,
};
use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_math::quadrature::gauss_legendre;
use ql_math::{MathError, PhiloxRng, try_brent_solve};
use ql_mc::MonteCarloMoments;
pub use ql_models::Complex;
use std::f64::consts::{FRAC_1_PI, TAU};
use thiserror::Error;

// Convolving meeting states must retain mixed shift derivatives.
type Jet1<T> = ql_ad::Jet1<T, true>;
type NonPoissonMixture<T> = (T, T, Vec<(T, T)>);

const PROB_SUM_TOL: f64 = 1e-9;
const MAX_EXACT_MIXTURE_STATES: usize = 1024;
const STATE_MERGE_TOL: f64 = 1e-13;

/// Errors returned by Spike-and-Hike RFR modeling, pricing, calibration, and simulation.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum SpikeHikeError {
    #[error("non-finite input: {0}")]
    NonFiniteInput(&'static str),
    #[error("invalid model or configuration parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("invalid time interval: t0={t0}, t1={t1} (require 0 <= t0 < t1)")]
    InvalidTimeRange { t0: f64, t1: f64 },
    #[error("invalid probability distribution: {0}")]
    InvalidProbabilityDistribution(&'static str),
    #[error("non-positive or non-finite discount factor {discount} at t={time}")]
    NonPositiveDiscount { time: f64, discount: f64 },
    #[error("gross strike 1 + tau * K must be strictly positive, got {gross_strike}")]
    NonPositiveGrossStrike { gross_strike: f64 },
    #[error("exponential moment explosion or pole on transform domain: {0}")]
    MomentExplosion(&'static str),
    #[error("calibration failed: {0}")]
    CalibrationFailed(String),
    #[error("IFT sensitivity lift failed: {0}")]
    IftLiftFailed(String),
}

/// Pricing measure for integrated-rate characteristic functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PricingMeasure {
    RiskNeutral,
    ForwardT1,
}

// ---------------------------------------------------------------------------
// Internal math, complex, curve-mapping, and forward-jet helpers
// ---------------------------------------------------------------------------

/// Smooth `(1 - exp(-x)) / x` lifted to 1st and 2nd AD order at `x = 0`.
#[inline]
pub fn decay_integral_ratio<T: Real>(x: T) -> T {
    decay_ratio(x)
}

#[inline]
fn expm1_ratio<T: Real>(x: T) -> T {
    decay_integral_ratio(-x)
}

#[inline]
fn is_finite_t<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}
#[inline]
fn is_finite_cplx<T: Real>(z: Complex<T>) -> bool {
    z.re.all_lanes_finite() && z.im.all_lanes_finite()
}
#[inline]
fn is_active_prob<T: Real>(p: T) -> bool {
    p.val() > 0.0 || p.has_nonzero_derivative_lanes()
}
#[inline]
fn is_active_cplx<T: Real>(z: Complex<T>) -> bool {
    cplx_norm_sq_f64(z) > 0.0
        || z.re.has_nonzero_derivative_lanes()
        || z.im.has_nonzero_derivative_lanes()
}
#[inline]
fn cplx_scale<T: Real>(z: Complex<T>, s: T) -> Complex<T> {
    Complex::new(z.re * s, z.im * s)
}
#[inline]
fn cplx_scale_f64<T: Real>(z: Complex<T>, s: f64) -> Complex<T> {
    if s == 0.0 && is_finite_cplx(z) {
        return Complex::zero();
    }
    Complex::new(z.re * s, z.im * s)
}
#[inline]
fn cplx_mul_i<T: Real>(z: Complex<T>) -> Complex<T> {
    Complex::new(-z.im, z.re)
}
#[inline]
fn cplx_norm_sq_f64<T: Real>(z: Complex<T>) -> f64 {
    let (r, i) = (z.re.val(), z.im.val());
    r * r + i * i
}

fn cplx_log1p_over_x<T: Real>(w: Complex<T>) -> Complex<T> {
    if cplx_norm_sq_f64(w) <= 0.0625 {
        let mut acc = Complex::from_f64(1.0 / 23.0, 0.0);
        for k in (0..22).rev() {
            let c = if k % 2 == 0 { 1.0 } else { -1.0 } / (k + 1) as f64;
            acc = Complex::from_f64(c, 0.0) + w * acc;
        }
        acc
    } else {
        (Complex::one() + w).ln() / w
    }
}

#[inline]
fn cplx_log1p<T: Real>(w: Complex<T>) -> Complex<T> {
    if cplx_norm_sq_f64(w) <= 0.0625 {
        w * cplx_log1p_over_x(w)
    } else {
        (Complex::one() + w).ln()
    }
}

#[inline]
fn quantize_pow2_ceil(x: f64, lo: f64, hi: f64) -> f64 {
    2.0_f64.powi(x.clamp(lo, hi).log2().ceil() as i32)
}
#[inline]
fn quantize_pow2_round(x: f64, lo: f64, hi: f64) -> f64 {
    2.0_f64.powi(x.clamp(lo, hi).log2().round() as i32)
}

fn black76_gross_optionlet<T: Real>(f: T, k: T, variance: T, cap: bool) -> T {
    atom_optionlet(f, k, f - k, variance.sqrt(), cap)
}

fn mixture_optionlet<T: Real>(log: T, accrual: T, deviation: T, cap: bool) -> T {
    let f = log.exp();
    let k = accrual + 1.;
    let gap = if log.val().abs() <= f64::EPSILON.sqrt() {
        log.exp_m1() - accrual
    } else {
        f - k
    };
    atom_optionlet(f, k, gap, deviation, cap)
}

fn atom_optionlet<T: Real>(f: T, k: T, gap: T, deviation: T, cap: bool) -> T {
    let pv = ql_vol::black76_with_difference(f, k, gap, deviation, T::one(), cap);
    // A discrete atom selects the intrinsic branch at an exact strike
    // tie. Keep the fixed-ATM right vega when a Gaussian width is active.
    if deviation.val() == 0. && gap.val() == 0. {
        pv + if cap { gap } else { -gap }
    } else {
        pv
    }
}

struct MappedCurve<'a, T, U, C: ?Sized, F> {
    inner: &'a C,
    map: F,
    _marker: std::marker::PhantomData<(T, U)>,
}
impl<'a, T: Real, U: Real, C: YieldTermStructure<T> + ?Sized, F: Fn(T) -> U + Sync + Send>
    MappedCurve<'a, T, U, C, F>
{
    fn new(inner: &'a C, map: F) -> Self {
        Self {
            inner,
            map,
            _marker: std::marker::PhantomData,
        }
    }
}
impl<T: Real, U: Real, C: YieldTermStructure<T> + ?Sized, F: Fn(T) -> U + Sync + Send>
    YieldTermStructure<U> for MappedCurve<'_, T, U, C, F>
{
    fn reference_date(&self) -> ql_time::Date {
        self.inner.reference_date()
    }
    fn discount_factor(&self, t: f64) -> U {
        (self.map)(self.inner.discount_factor(t))
    }
    fn flat_zero_rate(&self) -> Option<U> {
        self.inner.flat_zero_rate().map(&self.map)
    }
    fn zero_rate(&self, t: f64) -> U {
        (self.map)(self.inner.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> U {
        (self.map)(self.inner.instantaneous_forward(t))
    }
}

fn svd_guarded_inverse(mat: &DMatrix<f64>) -> Result<DMatrix<f64>, SpikeHikeError> {
    let n = mat.nrows();
    if n == 0 || n != mat.ncols() || mat.iter().any(|v| !v.is_finite()) {
        return Err(SpikeHikeError::IftLiftFailed(
            "invalid or non-finite IFT matrix".into(),
        ));
    }
    let mut row_scale = vec![1.0; n];
    let mut scaled = mat.clone();
    for i in 0..n {
        let s = (0..n)
            .map(|j| mat[(i, j)].abs())
            .fold(0.0_f64, f64::max)
            .max(1e-30);
        row_scale[i] = s;
        for j in 0..n {
            scaled[(i, j)] /= s;
        }
    }
    let svd = scaled.clone().svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !s_max.is_finite() || s_max <= 1e-30 || !s_min.is_finite() || s_min <= s_max * 1e-13 {
        return Err(SpikeHikeError::IftLiftFailed(format!(
            "singular IFT Jacobian (s_min={s_min:.3e}, s_max={s_max:.3e})"
        )));
    }
    let eye = DMatrix::<f64>::identity(n, n);
    let mut inv = scaled
        .lu()
        .solve(&eye)
        .or_else(|| svd.solve(&eye, s_max * 1e-13).ok())
        .ok_or_else(|| SpikeHikeError::IftLiftFailed("matrix inversion failed".into()))?;
    for j in 0..n {
        for i in 0..n {
            inv[(i, j)] /= row_scale[j];
        }
    }
    Ok(inv)
}

// ---------------------------------------------------------------------------
// Model Component Definitions
// ---------------------------------------------------------------------------

/// Overflow-free softmax mapping logits to strictly positive probabilities summing to `1`.
pub fn softmax_probabilities<T: Real>(logits: &[T]) -> Vec<T> {
    let shift = logits
        .iter()
        .map(|z| z.val())
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<T> = logits
        .iter()
        .map(|&z| {
            if (z.val() - shift).exp() == 0.0 {
                T::zero()
            } else {
                (z - shift).exp()
            }
        })
        .collect();
    let denom = exps.iter().copied().fold(T::zero(), |a, b| a + b);
    let denom_v = denom.val();
    exps.into_iter()
        .map(|e| {
            if e.val() == 0.0 || (e.val() / denom_v) == 0.0 {
                T::zero()
            } else {
                e / denom
            }
        })
        .collect()
}

fn validate_categorical_outcomes<T: Real>(
    outcomes: &[(T, T)],
    label: &'static str,
) -> Result<(), SpikeHikeError> {
    if outcomes.is_empty() {
        return Err(SpikeHikeError::InvalidProbabilityDistribution(label));
    }
    let mut sum_p = 0.0;
    for &(p, h) in outcomes {
        if !is_finite_t(p) || !is_finite_t(h) {
            return Err(SpikeHikeError::NonFiniteInput(label));
        }
        if p.val() < -1e-15 {
            return Err(SpikeHikeError::InvalidProbabilityDistribution(label));
        }
        sum_p += p.val();
    }
    if (sum_p - 1.0).abs() > PROB_SUM_TOL {
        return Err(SpikeHikeError::InvalidProbabilityDistribution(label));
    }
    Ok(())
}

fn validate_two_state_row<T: Real>(row: [T; 2], label: &'static str) -> Result<(), SpikeHikeError> {
    if !is_finite_t(row[0]) || !is_finite_t(row[1]) {
        return Err(SpikeHikeError::NonFiniteInput(label));
    }
    if row[0].val() < -1e-15
        || row[1].val() < -1e-15
        || (row[0].val() + row[1].val() - 1.0).abs() > PROB_SUM_TOL
    {
        return Err(SpikeHikeError::InvalidProbabilityDistribution(label));
    }
    Ok(())
}

/// Scheduled central-bank policy meeting jump `J_m` at time `t_m > 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct MeetingJump<T: Real = f64> {
    pub time: f64,
    pub outcomes: Vec<(T, T)>,
}

impl<T: Real> MeetingJump<T> {
    pub fn new(time: f64, outcomes: Vec<(T, T)>) -> Result<Self, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            let m = Self { time, outcomes };
            m.validate()?;
            Ok(m)
        })
    }
    pub fn deterministic(time: f64, jump_size: T) -> Result<Self, SpikeHikeError> {
        Self::new(time, vec![(T::one(), jump_size)])
    }
    pub fn from_softmax_logits(
        time: f64,
        jump_sizes: &[T],
        logits: &[T],
    ) -> Result<Self, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            if !time.is_finite()
                || time <= 0.0
                || jump_sizes.is_empty()
                || jump_sizes.len() != logits.len()
            {
                return Err(SpikeHikeError::InvalidParameter(
                    "invalid meeting softmax arguments",
                ));
            }
            if jump_sizes.iter().any(|&h| !is_finite_t(h))
                || logits.iter().any(|&e| !is_finite_t(e))
            {
                return Err(SpikeHikeError::NonFiniteInput(
                    "meeting jump sizes or logits",
                ));
            }
            let outcomes = softmax_probabilities(logits)
                .into_iter()
                .zip(jump_sizes.iter().copied())
                .collect();
            Ok(Self { time, outcomes })
        })
    }
    pub fn validate(&self) -> Result<(), SpikeHikeError> {
        if !self.time.is_finite() || self.time <= 0.0 {
            return Err(SpikeHikeError::InvalidParameter(
                "meeting time must be finite and > 0",
            ));
        }
        validate_categorical_outcomes(&self.outcomes, "meeting jump")
    }
    pub fn expected_jump(&self) -> T {
        self.outcomes.iter().fold(T::zero(), |a, &(p, h)| a + p * h)
    }
    pub fn variance(&self) -> T {
        let m = self.expected_jump();
        self.outcomes.iter().fold(T::zero(), |a, &(p, h)| {
            let d = h - m;
            a + p * d * d
        })
    }
    #[inline]
    pub fn discount_weight(&self, t: f64) -> f64 {
        (t - self.time).max(0.0)
    }
    #[inline]
    pub fn accrual_weight(&self, t0: f64, t1: f64) -> f64 {
        (t1 - t0.max(self.time)).max(0.0)
    }
    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U + Copy) -> MeetingJump<U> {
        MeetingJump {
            time: self.time,
            outcomes: self.outcomes.iter().map(|&(p, h)| (f(p), f(h))).collect(),
        }
    }
}

/// One meeting inside a 2-state Markov regime-switching meeting chain.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovMeetingStep<T: Real = f64> {
    pub time: f64,
    pub regime_outcomes: [Vec<(T, T)>; 2],
    pub transition: [[T; 2]; 2],
}

/// 2-state Markov regime-switching central-bank meeting jump process (Andersen--Bang §2.2).
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovMeetingChain<T: Real = f64> {
    pub initial_regime_probs: [T; 2],
    pub steps: Vec<MarkovMeetingStep<T>>,
}

impl<T: Real> MarkovMeetingChain<T> {
    pub fn validate(&self) -> Result<(), SpikeHikeError> {
        if self.steps.is_empty() {
            return Err(SpikeHikeError::InvalidParameter(
                "Markov meeting chain is empty",
            ));
        }
        validate_two_state_row(self.initial_regime_probs, "initial regime probabilities")?;
        let mut prev_t = 0.0;
        for (idx, step) in self.steps.iter().enumerate() {
            if !step.time.is_finite() || step.time <= prev_t {
                return Err(SpikeHikeError::InvalidParameter(
                    "Markov meeting times must be strictly increasing > 0",
                ));
            }
            prev_t = step.time;
            validate_categorical_outcomes(&step.regime_outcomes[0], "Markov regime-0 outcomes")?;
            validate_categorical_outcomes(&step.regime_outcomes[1], "Markov regime-1 outcomes")?;
            if idx > 0 {
                validate_two_state_row(step.transition[0], "Markov transition row 0")?;
                validate_two_state_row(step.transition[1], "Markov transition row 1")?;
            }
        }
        Ok(())
    }

    fn joint_mgf_complex_scaled(&self, z_weights: &[Complex<T>]) -> (Complex<T>, f64) {
        let active_len = z_weights
            .iter()
            .rposition(|&z| is_active_cplx(z))
            .map_or(0, |i| i + 1);
        if active_len == 0 {
            return (Complex::one(), 0.0);
        }
        let mut st = [
            Complex::from_real(self.initial_regime_probs[0]),
            Complex::from_real(self.initial_regime_probs[1]),
        ];
        let mut log_scale = 0.0_f64;
        for (idx, step) in self.steps[..active_len].iter().enumerate() {
            let z = z_weights[idx];
            if idx > 0 {
                let p = step.transition;
                let mut next = [Complex::zero(), Complex::zero()];
                for (from, &st_from) in st.iter().enumerate() {
                    if !is_active_cplx(st_from) {
                        continue;
                    }
                    for (to, dst) in next.iter_mut().enumerate() {
                        if is_active_prob(p[from][to]) {
                            *dst = *dst + cplx_scale(st_from, p[from][to]);
                        }
                    }
                }
                st = next;
            }
            if is_active_cplx(z) {
                let active_r = [is_active_cplx(st[0]), is_active_cplx(st[1])];
                let mut mx = f64::NEG_INFINITY;
                for r in 0..2 {
                    if active_r[r] {
                        for &(pr, h) in &step.regime_outcomes[r] {
                            if is_active_prob(pr) {
                                mx = mx.max((z.re * h).val());
                            }
                        }
                    }
                }
                if !mx.is_finite() {
                    mx = 0.0;
                }
                for r in 0..2 {
                    if !active_r[r] {
                        continue;
                    }
                    let mgf = step.regime_outcomes[r]
                        .iter()
                        .filter(|&&(pr, _)| is_active_prob(pr))
                        .fold(Complex::zero(), |a, &(pr, h)| {
                            a + cplx_scale(
                                (cplx_scale(z, h) - Complex::from_f64(mx, 0.0)).exp(),
                                pr,
                            )
                        });
                    st[r] = st[r] * mgf;
                }
                log_scale += mx;
            }
        }
        (st[0] + st[1], log_scale)
    }

    fn log_moment(&self, t0: f64, t1: f64, sign: f64) -> Result<T, SpikeHikeError> {
        let zs: Vec<_> = self
            .steps
            .iter()
            .map(|s| Complex::from_f64(sign * (t1 - t0.max(s.time)).max(0.0), 0.0))
            .collect();
        let (val, ls) = self.joint_mgf_complex_scaled(&zs);
        let re = val.re;
        if !is_finite_t(re) || re.val() <= 0.0 || !ls.is_finite() {
            return Err(SpikeHikeError::NonPositiveDiscount {
                time: t1,
                discount: re.val(),
            });
        }
        Ok(re.ln() + ls)
    }

    fn has_nonzero_shift_deriv(&self, t1: f64) -> bool {
        self.steps.iter().any(|s| {
            s.time < t1
                && s.regime_outcomes
                    .iter()
                    .any(|ro| ro.iter().any(|&(_, h)| h.has_nonzero_derivative_lanes()))
        })
    }

    fn tilted_accrual_distribution(
        &self,
        t0: f64,
        t1: f64,
        preserve_second_order_jets: bool,
        allow_binned: bool,
    ) -> Option<Vec<(T, T)>> {
        let mut regimes: [Vec<(T, T)>; 2] = [Vec::new(), Vec::new()];
        for r in 0..2 {
            let p0 = self.initial_regime_probs[r];
            if is_active_prob(p0) {
                regimes[r].push((p0, T::zero()));
            }
        }
        let mut active_steps = 0usize;
        for (idx, step) in self.steps.iter().enumerate() {
            if step.time >= t1 {
                break;
            }
            active_steps += 1;
            if idx > 0 {
                let tr = step.transition;
                let mut next_r: [Vec<(T, T)>; 2] = [Vec::new(), Vec::new()];
                for (from, states_from) in regimes.iter().enumerate() {
                    for (to, dst) in next_r.iter_mut().enumerate() {
                        let tp = tr[from][to];
                        if !is_active_prob(tp) {
                            continue;
                        }
                        for &(w, s) in states_from {
                            let w_new = w * tp;
                            if is_active_prob(w_new) {
                                dst.push((w_new, s));
                            }
                        }
                    }
                }
                for r in 0..2 {
                    regimes[r] = merge_discrete_states(
                        std::mem::take(&mut next_r[r]),
                        preserve_second_order_jets,
                    );
                }
            }
            let d_m = (t1 - step.time).max(0.0);
            let c_m = (t1 - t0.max(step.time)).max(0.0);
            let mut mx = f64::NEG_INFINITY;
            for r in 0..2 {
                if regimes[r].iter().any(|&(w, _)| is_active_prob(w)) {
                    for &(pr, h) in &step.regime_outcomes[r] {
                        if is_active_prob(pr) {
                            mx = mx.max(-d_m * h.val());
                        }
                    }
                }
            }
            if !mx.is_finite() {
                mx = 0.0;
            }
            let mut next_r: [Vec<(T, T)>; 2] = [Vec::new(), Vec::new()];
            for r in 0..2 {
                for &(w, s) in &regimes[r] {
                    for &(pr, h) in &step.regime_outcomes[r] {
                        if !is_active_prob(pr) {
                            continue;
                        }
                        let w_new = w * pr * (-h * d_m - mx).exp();
                        if is_active_prob(w_new) {
                            next_r[r].push((w_new, s + h * c_m));
                        }
                    }
                }
                next_r[r] = merge_discrete_states(
                    std::mem::take(&mut next_r[r]),
                    preserve_second_order_jets,
                );
            }
            if next_r[0].len() + next_r[1].len() > MAX_EXACT_MIXTURE_STATES {
                if preserve_second_order_jets {
                    for slot in &mut next_r {
                        *slot = merge_discrete_states(std::mem::take(slot), false);
                    }
                }
                if next_r[0].len() + next_r[1].len() > MAX_EXACT_MIXTURE_STATES {
                    if !allow_binned {
                        return None;
                    }
                    for slot in &mut next_r {
                        *slot =
                            bin_discrete_states(std::mem::take(slot), MAX_EXACT_MIXTURE_STATES / 2);
                    }
                }
            }
            regimes = next_r;
        }
        if active_steps == 0 {
            return Some(vec![(T::one(), T::zero())]);
        }
        let mut combined = regimes[0].clone();
        combined.extend_from_slice(&regimes[1]);
        combined = merge_discrete_states(combined, preserve_second_order_jets);
        if combined.len() > MAX_EXACT_MIXTURE_STATES && preserve_second_order_jets {
            combined = merge_discrete_states(combined, false);
        }
        if combined.len() > MAX_EXACT_MIXTURE_STATES {
            if !allow_binned {
                return None;
            }
            combined = bin_discrete_states(combined, MAX_EXACT_MIXTURE_STATES);
        }
        let total = combined.iter().fold(T::zero(), |a, &(w, _)| a + w);
        if total.val() <= 0.0 || !is_finite_t(total) {
            return None;
        }
        for (w, _) in &mut combined {
            *w /= total;
        }
        Some(combined)
    }

    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.initial_regime_probs
            .iter()
            .any(Real::has_nonzero_derivative_lanes)
            || self.steps.iter().any(|s| {
                s.regime_outcomes.iter().any(|ro| {
                    ro.iter().any(|&(p, h)| {
                        p.has_nonzero_derivative_lanes() || h.has_nonzero_derivative_lanes()
                    })
                }) || s
                    .transition
                    .iter()
                    .flatten()
                    .any(Real::has_nonzero_derivative_lanes)
            })
    }

    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U + Copy) -> MarkovMeetingChain<U> {
        MarkovMeetingChain {
            initial_regime_probs: [
                f(self.initial_regime_probs[0]),
                f(self.initial_regime_probs[1]),
            ],
            steps: self
                .steps
                .iter()
                .map(|s| MarkovMeetingStep {
                    time: s.time,
                    regime_outcomes: [
                        s.regime_outcomes[0]
                            .iter()
                            .map(|&(p, h)| (f(p), f(h)))
                            .collect(),
                        s.regime_outcomes[1]
                            .iter()
                            .map(|&(p, h)| (f(p), f(h)))
                            .collect(),
                    ],
                    transition: [
                        [f(s.transition[0][0]), f(s.transition[0][1])],
                        [f(s.transition[1][0]), f(s.transition[1][1])],
                    ],
                })
                .collect(),
        }
    }
}

/// Amplitude distribution `A_s` for a scheduled turn-of-period spike.
#[derive(Clone, Debug, PartialEq)]
pub enum SpikeAmplitude<T: Real = f64> {
    Deterministic(T),
    Gaussian { mean: T, std_dev: T },
    ShiftedExponential { shift: T, mean_excess: T },
    Discrete(Vec<(T, T)>),
}

/// Scheduled turn-of-month, quarter-end, or year-end liquidity spike on `[start_time, start_time + duration]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledSpike<T: Real = f64> {
    pub start_time: f64,
    pub duration: f64,
    pub amplitude: SpikeAmplitude<T>,
}

impl<T: Real> ScheduledSpike<T> {
    pub fn new(
        start_time: f64,
        duration: f64,
        amplitude: SpikeAmplitude<T>,
    ) -> Result<Self, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            let s = Self {
                start_time,
                duration,
                amplitude,
            };
            s.validate()?;
            Ok(s)
        })
    }
    pub fn deterministic(
        start_time: f64,
        duration: f64,
        amplitude: T,
    ) -> Result<Self, SpikeHikeError> {
        Self::new(
            start_time,
            duration,
            SpikeAmplitude::Deterministic(amplitude),
        )
    }
    pub fn gaussian(
        start_time: f64,
        duration: f64,
        mean: T,
        std_dev: T,
    ) -> Result<Self, SpikeHikeError> {
        Self::new(
            start_time,
            duration,
            SpikeAmplitude::Gaussian { mean, std_dev },
        )
    }
    pub fn shifted_exponential(
        start_time: f64,
        duration: f64,
        shift: T,
        mean_excess: T,
    ) -> Result<Self, SpikeHikeError> {
        Self::new(
            start_time,
            duration,
            SpikeAmplitude::ShiftedExponential { shift, mean_excess },
        )
    }
    pub fn discrete(
        start_time: f64,
        duration: f64,
        outcomes: Vec<(T, T)>,
    ) -> Result<Self, SpikeHikeError> {
        Self::new(start_time, duration, SpikeAmplitude::Discrete(outcomes))
    }

    pub fn validate(&self) -> Result<(), SpikeHikeError> {
        if !self.start_time.is_finite()
            || !self.duration.is_finite()
            || self.start_time < 0.0
            || self.duration <= 0.0
        {
            return Err(SpikeHikeError::InvalidParameter(
                "scheduled spike requires start_time >= 0 and duration > 0",
            ));
        }
        match &self.amplitude {
            SpikeAmplitude::Deterministic(a) if !is_finite_t(*a) => {
                Err(SpikeHikeError::NonFiniteInput("spike amplitude"))
            }
            SpikeAmplitude::Gaussian { mean, std_dev } => {
                if !is_finite_t(*mean) || !is_finite_t(*std_dev) {
                    return Err(SpikeHikeError::NonFiniteInput("Gaussian spike"));
                }
                if std_dev.val() < 0.0 {
                    return Err(SpikeHikeError::InvalidParameter(
                        "Gaussian spike std_dev < 0",
                    ));
                }
                Ok(())
            }
            SpikeAmplitude::ShiftedExponential { shift, mean_excess } => {
                if !is_finite_t(*shift) || !is_finite_t(*mean_excess) {
                    return Err(SpikeHikeError::NonFiniteInput("shifted-exponential spike"));
                }
                if mean_excess.val() <= 0.0 {
                    return Err(SpikeHikeError::InvalidParameter(
                        "shifted-exponential mean_excess <= 0",
                    ));
                }
                Ok(())
            }
            SpikeAmplitude::Discrete(o) => {
                validate_categorical_outcomes(o, "discrete scheduled spike")
            }
            _ => Ok(()),
        }
    }

    #[inline]
    pub fn overlap(&self, a: f64, b: f64) -> f64 {
        ((self.start_time + self.duration).min(b) - self.start_time.max(a)).max(0.0)
    }

    fn log_mgf_real(&self, w: f64) -> Result<T, SpikeHikeError> {
        if w == 0.0 {
            return Ok(T::zero());
        }
        match &self.amplitude {
            SpikeAmplitude::Deterministic(a) => Ok(*a * w),
            SpikeAmplitude::Gaussian { mean, std_dev } => {
                Ok(*mean * w + (*std_dev * *std_dev) * (0.5 * w * w))
            }
            SpikeAmplitude::ShiftedExponential { shift, mean_excess } => {
                let den = T::one() - *mean_excess * w;
                if den.val() <= 1e-12 {
                    return Err(SpikeHikeError::MomentExplosion(
                        "shifted-exponential spike moment explosion",
                    ));
                }
                Ok(*shift * w - (-*mean_excess * w).ln_1p())
            }
            SpikeAmplitude::Discrete(outcomes) => {
                let res = discrete_log_mgf(outcomes, w);
                if !is_finite_t(res) {
                    return Err(SpikeHikeError::MomentExplosion(
                        "discrete scheduled spike log-MGF overflow",
                    ));
                }
                Ok(res)
            }
        }
    }

    fn cf_contribution(
        &self,
        iu: Complex<T>,
        c_s: f64,
        d_s: f64,
        measure: PricingMeasure,
    ) -> Result<(Complex<T>, Complex<T>), SpikeHikeError> {
        match &self.amplitude {
            SpikeAmplitude::Deterministic(a) => Ok((cplx_scale(iu, *a * c_s), Complex::one())),
            SpikeAmplitude::Gaussian { mean, std_dev } => {
                let v = *std_dev * *std_dev;
                let adj_mean = if measure == PricingMeasure::ForwardT1 {
                    *mean - v * d_s
                } else {
                    *mean
                };
                let log_add =
                    cplx_scale(iu, adj_mean * c_s) + cplx_scale(iu * iu, v * (0.5 * c_s * c_s));
                Ok((log_add, Complex::one()))
            }
            SpikeAmplitude::ShiftedExponential { shift, mean_excess } => {
                let log_add = cplx_scale(iu, *shift * c_s);
                let w = match measure {
                    PricingMeasure::RiskNeutral => cplx_scale_f64(iu, c_s),
                    PricingMeasure::ForwardT1 => {
                        cplx_scale_f64(iu, c_s) - Complex::from_f64(d_s, 0.0)
                    }
                };
                let den = Complex::one() - cplx_scale(w, *mean_excess);
                if den.re.val() <= 1e-12 {
                    return Err(SpikeHikeError::MomentExplosion(
                        "shifted-exponential spike leaves analytic strip",
                    ));
                }
                let fac = match measure {
                    PricingMeasure::RiskNeutral => Complex::one() / den,
                    PricingMeasure::ForwardT1 => {
                        let den0 = T::one() + *mean_excess * d_s;
                        if den0.val() <= 1e-12 {
                            return Err(SpikeHikeError::MomentExplosion(
                                "shifted-exponential spike moment explosion",
                            ));
                        }
                        Complex::from_real(den0) / den
                    }
                };
                Ok((log_add, fac))
            }
            SpikeAmplitude::Discrete(outcomes) => {
                let (fac, ls) = discrete_cf_factor(outcomes, iu, c_s, d_s, measure)?;
                Ok((Complex::from_f64(ls, 0.0), fac))
            }
        }
    }

    fn has_nonzero_derivative_lanes(&self) -> bool {
        match &self.amplitude {
            SpikeAmplitude::Deterministic(a) => a.has_nonzero_derivative_lanes(),
            SpikeAmplitude::Gaussian { mean, std_dev } => {
                mean.has_nonzero_derivative_lanes() || std_dev.has_nonzero_derivative_lanes()
            }
            SpikeAmplitude::ShiftedExponential { shift, mean_excess } => {
                shift.has_nonzero_derivative_lanes() || mean_excess.has_nonzero_derivative_lanes()
            }
            SpikeAmplitude::Discrete(o) => o.iter().any(|&(p, a)| {
                p.has_nonzero_derivative_lanes() || a.has_nonzero_derivative_lanes()
            }),
        }
    }

    fn primal_variance(&self) -> f64 {
        match &self.amplitude {
            SpikeAmplitude::Deterministic(_) => 0.0,
            SpikeAmplitude::Gaussian { std_dev, .. } => std_dev.val().powi(2),
            SpikeAmplitude::ShiftedExponential { mean_excess, .. } => mean_excess.val().powi(2),
            SpikeAmplitude::Discrete(o) => {
                let m: f64 = o.iter().map(|&(p, a)| p.val() * a.val()).sum();
                o.iter()
                    .map(|&(p, a)| p.val() * (a.val() - m).powi(2))
                    .sum()
            }
        }
    }

    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U + Copy) -> ScheduledSpike<U> {
        let amplitude = match &self.amplitude {
            SpikeAmplitude::Deterministic(a) => SpikeAmplitude::Deterministic(f(*a)),
            SpikeAmplitude::Gaussian { mean, std_dev } => SpikeAmplitude::Gaussian {
                mean: f(*mean),
                std_dev: f(*std_dev),
            },
            SpikeAmplitude::ShiftedExponential { shift, mean_excess } => {
                SpikeAmplitude::ShiftedExponential {
                    shift: f(*shift),
                    mean_excess: f(*mean_excess),
                }
            }
            SpikeAmplitude::Discrete(o) => {
                SpikeAmplitude::Discrete(o.iter().map(|&(p, a)| (f(p), f(a))).collect())
            }
        };
        ScheduledSpike {
            start_time: self.start_time,
            duration: self.duration,
            amplitude,
        }
    }
}

/// Decay kernel for unscheduled compound-Poisson non-accumulating spikes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PoissonSpikeDecay<T: Real = f64> {
    Exponential { alpha: T },
    ImpulseDuration { duration: f64 },
}

/// Jump-amplitude distribution `xi_k` for compound-Poisson spikes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PoissonSpikeJumpLaw<T: Real = f64> {
    Exponential { mean: T },
    DoubleExponential { p_up: T, mean_up: T, mean_down: T },
}

/// Unscheduled compound-Poisson non-accumulating spike process `S_t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoissonSpike<T: Real = f64> {
    pub intensity: T,
    pub decay: PoissonSpikeDecay<T>,
    pub jump_law: PoissonSpikeJumpLaw<T>,
}

impl<T: Real> PoissonSpike<T> {
    pub fn exponential(intensity: T, alpha: T, mean: T) -> Result<Self, SpikeHikeError> {
        Self::checked(
            intensity,
            PoissonSpikeDecay::Exponential { alpha },
            PoissonSpikeJumpLaw::Exponential { mean },
        )
    }
    pub fn double_exponential(
        intensity: T,
        alpha: T,
        p_up: T,
        mean_up: T,
        mean_down: T,
    ) -> Result<Self, SpikeHikeError> {
        Self::checked(
            intensity,
            PoissonSpikeDecay::Exponential { alpha },
            PoissonSpikeJumpLaw::DoubleExponential {
                p_up,
                mean_up,
                mean_down,
            },
        )
    }
    pub fn impulse_exponential(
        intensity: T,
        duration: f64,
        mean: T,
    ) -> Result<Self, SpikeHikeError> {
        Self::checked(
            intensity,
            PoissonSpikeDecay::ImpulseDuration { duration },
            PoissonSpikeJumpLaw::Exponential { mean },
        )
    }
    fn checked(
        intensity: T,
        decay: PoissonSpikeDecay<T>,
        jump_law: PoissonSpikeJumpLaw<T>,
    ) -> Result<Self, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            let p = Self {
                intensity,
                decay,
                jump_law,
            };
            p.validate()?;
            Ok(p)
        })
    }

    pub fn validate(&self) -> Result<(), SpikeHikeError> {
        if !is_finite_t(self.intensity) || self.intensity.val() < 0.0 {
            return Err(SpikeHikeError::InvalidParameter(
                "Poisson intensity must be >= 0",
            ));
        }
        match self.decay {
            PoissonSpikeDecay::Exponential { alpha }
                if !is_finite_t(alpha) || alpha.val() <= 0.0 =>
            {
                return Err(SpikeHikeError::InvalidParameter(
                    "Poisson alpha must be > 0",
                ));
            }
            PoissonSpikeDecay::ImpulseDuration { duration }
                if !duration.is_finite() || duration <= 0.0 =>
            {
                return Err(SpikeHikeError::InvalidParameter(
                    "Poisson impulse duration must be > 0",
                ));
            }
            _ => {}
        }
        match self.jump_law {
            PoissonSpikeJumpLaw::Exponential { mean }
                if !is_finite_t(mean) || mean.val() <= 0.0 =>
            {
                Err(SpikeHikeError::InvalidParameter(
                    "Poisson jump mean must be > 0",
                ))
            }
            PoissonSpikeJumpLaw::DoubleExponential {
                p_up,
                mean_up,
                mean_down,
            } => {
                if !is_finite_t(p_up) || !is_finite_t(mean_up) || !is_finite_t(mean_down) {
                    return Err(SpikeHikeError::NonFiniteInput("double-exponential spike"));
                }
                if p_up.val() < 0.0 || p_up.val() > 1.0 {
                    return Err(SpikeHikeError::InvalidProbabilityDistribution(
                        "p_up not in [0, 1]",
                    ));
                }
                if mean_up.val() <= 0.0 || mean_down.val() <= 0.0 {
                    return Err(SpikeHikeError::InvalidParameter(
                        "mean_up and mean_down must be > 0",
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn unit_signed_components(&self) -> [(T, T); 2] {
        match self.jump_law {
            PoissonSpikeJumpLaw::Exponential { mean } => [(T::one(), mean), (T::zero(), T::zero())],
            PoissonSpikeJumpLaw::DoubleExponential {
                p_up,
                mean_up,
                mean_down,
            } => [(p_up, mean_up), (T::one() - p_up, -mean_down)],
        }
    }

    /// Kernel `w(s; t0, t1)` of a spike arriving at `s` integrated over `[t0, t1]`.
    pub fn integration_kernel(&self, s: f64, t0: f64, t1: f64) -> T {
        if s >= t1 || t1 <= t0 {
            return T::zero();
        }
        match self.decay {
            PoissonSpikeDecay::Exponential { alpha } => {
                let dt = t1 - t0.max(s);
                (-alpha * (t0 - s).max(0.0)).exp() * (decay_integral_ratio(alpha * dt) * dt)
            }
            PoissonSpikeDecay::ImpulseDuration { duration } => {
                T::from_f64(((s + duration).min(t1) - s.max(t0)).max(0.0))
            }
        }
    }

    fn unit_log_char_func(
        &self,
        t0: f64,
        t1: f64,
        u: Complex<T>,
        measure: PricingMeasure,
    ) -> Result<Complex<T>, SpikeHikeError> {
        let mut total = Complex::zero();
        for (w, eta) in self.unit_signed_components() {
            if (w.val() == 0.0 && !w.has_nonzero_derivative_lanes())
                || (eta.val() == 0.0 && !eta.has_nonzero_derivative_lanes())
            {
                continue;
            }
            let val = match self.decay {
                PoissonSpikeDecay::Exponential { alpha } => {
                    poisson_exp_cf_integral(alpha, t0, t1, eta, u, measure)?
                }
                PoissonSpikeDecay::ImpulseDuration { duration } => {
                    poisson_impulse_cf_integral(duration, t0, t1, eta, u, measure)?
                }
            };
            total = total + cplx_scale(val, w);
        }
        Ok(total)
    }

    fn unit_log_discount_exponent(&self, t: f64) -> Result<T, SpikeHikeError> {
        if t <= 0.0 {
            return Ok(T::zero());
        }
        Ok(self
            .unit_log_char_func(
                0.0,
                t,
                Complex::from_f64(0.0, 1.0),
                PricingMeasure::RiskNeutral,
            )?
            .re)
    }

    fn log_char_func(
        &self,
        t0: f64,
        t1: f64,
        u: Complex<T>,
        measure: PricingMeasure,
    ) -> Result<Complex<T>, SpikeHikeError> {
        if self.intensity.val() == 0.0 && !self.intensity.has_nonzero_derivative_lanes() {
            return Ok(Complex::zero());
        }
        Ok(cplx_scale(
            self.unit_log_char_func(t0, t1, u, measure)?,
            self.intensity,
        ))
    }

    fn unit_zero_jump_exponent_t1(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        match self.decay {
            PoissonSpikeDecay::Exponential { .. } => {
                Ok(T::from_f64(t1) + self.unit_log_discount_exponent(t1)?)
            }
            PoissonSpikeDecay::ImpulseDuration { duration } => {
                let eff_start = (t0 - duration).max(0.0);
                let mut l_eff = self.unit_log_discount_exponent(t1)?;
                if eff_start > 0.0 {
                    for (w, eta) in self.unit_signed_components() {
                        if (w.val() == 0.0 && !w.has_nonzero_derivative_lanes())
                            || (eta.val() == 0.0 && !eta.has_nonzero_derivative_lanes())
                        {
                            continue;
                        }
                        let den = T::one() + eta * duration;
                        if den.val() <= 1e-12 {
                            return Err(SpikeHikeError::MomentExplosion(
                                "impulse spike discount denominator <= 0",
                            ));
                        }
                        l_eff -= w * ((-eta * duration / den) * eff_start);
                    }
                }
                Ok(T::from_f64(t1 - eff_start) + l_eff)
            }
        }
    }

    fn primal_unit_integrated_variance(&self, t0: f64, t1: f64) -> f64 {
        let m2 = match self.jump_law {
            PoissonSpikeJumpLaw::Exponential { mean } => 2.0 * mean.val().powi(2),
            PoissonSpikeJumpLaw::DoubleExponential {
                p_up,
                mean_up,
                mean_down,
            } => {
                let p = p_up.val();
                2.0 * (p * mean_up.val().powi(2) + (1.0 - p) * mean_down.val().powi(2))
            }
        };
        let tau = t1 - t0;
        let int_w2 = match self.decay {
            PoissonSpikeDecay::Exponential { alpha } => {
                let a = alpha.val();
                let b_tau = tau * decay_integral_ratio(a * tau);
                b_tau * b_tau * t0 * decay_integral_ratio(2.0 * a * t0)
                    + tau.powi(3) * integrated_decay_square(a * tau)
            }
            PoissonSpikeDecay::ImpulseDuration { duration } => {
                let (lo, hi) = (duration.min(tau), duration.max(tau));
                lo * lo * (hi - lo / 3.0)
            }
        };
        m2 * int_w2
    }

    fn primal_integrated_variance(&self, t0: f64, t1: f64) -> f64 {
        let lam = self.intensity.val();
        if lam <= 0.0 {
            return 0.0;
        }
        lam * self.primal_unit_integrated_variance(t0, t1)
    }

    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.intensity.has_nonzero_derivative_lanes()
            || match self.decay {
                PoissonSpikeDecay::Exponential { alpha } => alpha.has_nonzero_derivative_lanes(),
                PoissonSpikeDecay::ImpulseDuration { .. } => false,
            }
            || match self.jump_law {
                PoissonSpikeJumpLaw::Exponential { mean } => mean.has_nonzero_derivative_lanes(),
                PoissonSpikeJumpLaw::DoubleExponential {
                    p_up,
                    mean_up,
                    mean_down,
                } => {
                    p_up.has_nonzero_derivative_lanes()
                        || mean_up.has_nonzero_derivative_lanes()
                        || mean_down.has_nonzero_derivative_lanes()
                }
            }
    }

    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U + Copy) -> PoissonSpike<U> {
        PoissonSpike {
            intensity: f(self.intensity),
            decay: match self.decay {
                PoissonSpikeDecay::Exponential { alpha } => {
                    PoissonSpikeDecay::Exponential { alpha: f(alpha) }
                }
                PoissonSpikeDecay::ImpulseDuration { duration } => {
                    PoissonSpikeDecay::ImpulseDuration { duration }
                }
            },
            jump_law: match self.jump_law {
                PoissonSpikeJumpLaw::Exponential { mean } => {
                    PoissonSpikeJumpLaw::Exponential { mean: f(mean) }
                }
                PoissonSpikeJumpLaw::DoubleExponential {
                    p_up,
                    mean_up,
                    mean_down,
                } => PoissonSpikeJumpLaw::DoubleExponential {
                    p_up: f(p_up),
                    mean_up: f(mean_up),
                    mean_down: f(mean_down),
                },
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Compound-Poisson Lévy--Khintchine Integrals
// ---------------------------------------------------------------------------

fn poisson_exp_in_accrual_complex<T: Real>(
    alpha: T,
    delta: f64,
    w_c: Complex<T>,
) -> Result<Complex<T>, SpikeHikeError> {
    if delta <= 0.0 {
        return Ok(Complex::zero());
    }
    let x = alpha * delta;
    let b = decay_integral_ratio(x) * delta;
    let wb_end = cplx_scale(w_c, b);
    let d1 = Complex::one() - wb_end;
    if d1.re.val() <= 1e-12 {
        return Err(SpikeHikeError::MomentExplosion(
            "Poisson spike leaves Re(1 - eta*z) > 0 strip",
        ));
    }
    if x.val() <= 0.5 && cplx_norm_sq_f64(wb_end) <= 0.0625 {
        let gl = gauss_legendre(16);
        let half = 0.5 * delta;
        let mut sum = Complex::zero();
        for (&node, &wt) in gl.nodes().iter().zip(gl.weights()) {
            let u = half * (node + 1.0);
            let wb = cplx_scale(w_c, decay_integral_ratio(alpha * u) * u);
            sum = sum + cplx_scale_f64(wb / (Complex::one() - wb), half * wt);
        }
        return Ok(sum);
    }
    let alpha_minus_w = Complex::from_real(alpha) - w_c;
    if cplx_norm_sq_f64(alpha_minus_w).sqrt() < 0.25 * alpha.val() * cplx_norm_sq_f64(d1).sqrt() {
        let (c0, c1) = (alpha_minus_w / alpha, w_c / alpha);
        let exp_x = x.exp();
        let r_scaled = cplx_scale(-c0 / c1, exp_x);
        let (mut pow_r, mut acc) = (Complex::one(), Complex::zero());
        for k in 0..42 {
            let kp1 = (k + 1) as f64;
            acc = acc + cplx_scale(pow_r, exp_x * decay_integral_ratio(x * kp1) * delta);
            pow_r = pow_r * r_scaled;
        }
        return Ok(acc / c1 - Complex::from_f64(delta, 0.0));
    }
    let z_ratio = wb_end / d1;
    if cplx_norm_sq_f64(z_ratio) <= 0.0625 {
        let log_term = cplx_scale(cplx_log1p_over_x(z_ratio) / d1, b);
        Ok((w_c * (Complex::from_f64(delta, 0.0) - log_term)) / alpha_minus_w)
    } else {
        Ok((cplx_scale_f64(w_c, delta) + d1.ln()) / alpha_minus_w)
    }
}

fn poisson_exp_cf_integral<T: Real>(
    alpha: T,
    t0: f64,
    t1: f64,
    eta: T,
    u: Complex<T>,
    measure: PricingMeasure,
) -> Result<Complex<T>, SpikeHikeError> {
    let tau = t1 - t0;
    let iu = cplx_mul_i(u);
    let b_tau = decay_integral_ratio(alpha * tau) * tau;

    match measure {
        PricingMeasure::RiskNeutral => {
            let in_part = poisson_exp_in_accrual_complex(alpha, tau, cplx_scale(iu, eta))?;
            if t0 <= 0.0 {
                return Ok(in_part);
            }
            let a = cplx_scale(-iu, eta * b_tau);
            let q0 = (-alpha * t0).exp();
            let (d0, d1) = (Complex::one() + a, Complex::one() + cplx_scale(a, q0));
            if d0.re.val() <= 1e-12 || d1.re.val() <= 1e-12 {
                return Err(SpikeHikeError::MomentExplosion(
                    "Poisson pre-accrual Q transform pole",
                ));
            }
            let w_ratio = cplx_scale(a, alpha * t0 * decay_integral_ratio(alpha * t0)) / d1;
            let pre_part = if cplx_norm_sq_f64(w_ratio) <= 0.0625 || (alpha * t0).val() <= 0.5 {
                (cplx_scale(-a, decay_integral_ratio(alpha * t0) * t0) / d1)
                    * cplx_log1p_over_x(w_ratio)
            } else {
                -(d0.ln() - d1.ln()) / alpha
            };
            Ok(pre_part + in_part)
        }
        PricingMeasure::ForwardT1 => {
            let num_in =
                poisson_exp_in_accrual_complex(alpha, tau, cplx_scale(iu - Complex::one(), eta))?;
            let den_in = poisson_exp_in_accrual_complex(alpha, tau, Complex::from_real(-eta))?.re;
            let in_part = num_in - Complex::from_real(den_in);
            if t0 <= 0.0 {
                return Ok(in_part);
            }
            let b_t1 = decay_integral_ratio(alpha * t1) * t1;
            let q0 = (-alpha * t0).exp();
            let (d0_den, d1_den) = (T::one() + eta * b_tau, T::one() + eta * b_t1);
            let shift0 = cplx_scale(-iu, eta * b_tau);
            let shift1 = cplx_scale(shift0, q0);
            if d0_den.val() <= 1e-12
                || d1_den.val() <= 1e-12
                || (d0_den + shift0.re).val() <= 1e-12
                || (d1_den + shift1.re).val() <= 1e-12
            {
                return Err(SpikeHikeError::MomentExplosion(
                    "Poisson pre-accrual Q^{t1} transform pole",
                ));
            }
            let (alpha_plus_eta, x0) = (alpha + eta, alpha * t0);
            let (r0, r1) = (shift0 / d0_den, shift1 / d1_den);
            let use_gl = (x0.val() <= 0.5 && cplx_norm_sq_f64(r0) <= 0.0625)
                || alpha_plus_eta.val().abs() < 0.25 * alpha.val() * d1_den.val();
            let pre_part = if use_gl {
                let n_sub = if cplx_norm_sq_f64(r0) <= 0.0625 {
                    1usize
                } else {
                    (cplx_norm_sq_f64(r0).sqrt().ceil() as usize).clamp(2, 16)
                };
                let gl = gauss_legendre(16);
                let sub_len = t0 / n_sub as f64;
                let mut sum = Complex::zero();
                for sub in 0..n_sub {
                    let half = 0.5 * sub_len;
                    let mid = sub as f64 * sub_len + half;
                    for (&node, &wt) in gl.nodes().iter().zip(gl.weights()) {
                        let gap = mid + half * node;
                        let den_s = T::one()
                            + eta * (decay_integral_ratio(alpha * (tau + gap)) * (tau + gap));
                        let num_diff = cplx_scale(iu, eta * b_tau * (-alpha * gap).exp());
                        sum = sum
                            + cplx_scale_f64(
                                (num_diff / (Complex::from_real(den_s) - num_diff)) / den_s,
                                half * wt,
                            );
                    }
                }
                sum
            } else {
                -(cplx_log1p(r0) - cplx_log1p(r1)) / alpha_plus_eta
            };
            Ok(pre_part + in_part)
        }
    }
}

fn impulse_breakpoints(t0: f64, t1: f64, duration: f64) -> Vec<f64> {
    let mut pts = Vec::with_capacity(6);
    pts.push(0.0);
    for c in [t0 - duration, t0, t1 - duration, t1] {
        if c > 0.0 && c < t1 {
            pts.push(c);
        }
    }
    pts.push(t1);
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-14 * (1.0 + t1));
    pts
}

fn affine_reciprocal_segment<T: Real>(
    len: f64,
    one_minus_da: Complex<T>,
    da: Complex<T>,
    db: Complex<T>,
) -> Result<Complex<T>, SpikeHikeError> {
    if len <= 0.0 {
        return Ok(Complex::zero());
    }
    if da.re.val() <= 1e-12 || db.re.val() <= 1e-12 {
        return Err(SpikeHikeError::MomentExplosion(
            "impulse-duration spike leaves Re > 0 strip",
        ));
    }
    let w = (db - da) / da;
    let avg_m1 = if cplx_norm_sq_f64(w) <= 0.0625 {
        let mut tail = Complex::from_f64(-1.0 / 23.0, 0.0);
        for k in (1..22).rev() {
            let c = if k % 2 == 0 { 1.0 } else { -1.0 } / (k + 1) as f64;
            tail = Complex::from_f64(c, 0.0) + w * tail;
        }
        (w * tail + one_minus_da) / da
    } else {
        (db.ln() - da.ln()) / (db - da) - Complex::one()
    };
    Ok(cplx_scale_f64(avg_m1, len))
}

fn poisson_impulse_cf_integral<T: Real>(
    duration: f64,
    t0: f64,
    t1: f64,
    eta: T,
    u: Complex<T>,
    measure: PricingMeasure,
) -> Result<Complex<T>, SpikeHikeError> {
    let iu = cplx_mul_i(u);
    let mut num_sum = Complex::zero();
    for seg in impulse_breakpoints(t0, t1, duration).windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let (w01_a, w01_b) = (
            ((a + duration).min(t1) - a.max(t0)).max(0.0),
            ((b + duration).min(t1) - b.max(t0)).max(0.0),
        );
        let (za, zb) = match measure {
            PricingMeasure::RiskNeutral => {
                (cplx_scale(iu, eta * w01_a), cplx_scale(iu, eta * w01_b))
            }
            PricingMeasure::ForwardT1 => (
                cplx_scale(iu, eta * w01_a) - Complex::from_real(eta * duration.min(t1 - a)),
                cplx_scale(iu, eta * w01_b) - Complex::from_real(eta * duration.min(t1 - b)),
            ),
        };
        num_sum = num_sum
            + affine_reciprocal_segment(b - a, za, Complex::one() - za, Complex::one() - zb)?;
    }
    match measure {
        PricingMeasure::RiskNeutral => Ok(num_sum),
        PricingMeasure::ForwardT1 => {
            let den = poisson_impulse_cf_integral(
                duration,
                0.0,
                t1,
                eta,
                Complex::from_f64(0.0, 1.0),
                PricingMeasure::RiskNeutral,
            )?
            .re;
            Ok(num_sum - Complex::from_real(den))
        }
    }
}

// ---------------------------------------------------------------------------
// SpikeHikeModel & FittedSpikeHikeModel
// ---------------------------------------------------------------------------

/// Andersen--Bang (2024) 4-component Spike-and-Hike overnight RFR model: `r_t = x_t + phi(t) + H_t + S_t`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpikeHikeModel<T: Real = f64> {
    pub kappa: T,
    pub sigma: T,
    pub base_rate: T,
    pub meetings: Vec<MeetingJump<T>>,
    pub markov_meetings: Option<MarkovMeetingChain<T>>,
    pub scheduled_spikes: Vec<ScheduledSpike<T>>,
    pub poisson: Option<PoissonSpike<T>>,
}

/// Curve-fitted view of [`SpikeHikeModel`] where `phi(t)` matches `curve.discount_factor(T)` identically.
#[derive(Clone, Copy, Debug)]
pub struct FittedSpikeHikeModel<'a, T: Real, C: YieldTermStructure<T> + ?Sized> {
    pub model: &'a SpikeHikeModel<T>,
    pub curve: &'a C,
}

// The exact log growth can be smaller than one tick of the quoted discounts.
#[derive(Clone, Copy)]
struct Accrual<T> {
    t0: f64,
    t1: f64,
    p0: T,
    p1: T,
    phi: T,
    log_growth: T,
    drift_adjustment: T,
}
impl<T: Real> Accrual<T> {
    fn annualize(self, log: T) -> T {
        let span = self.t1 - self.t0;
        if log.val() > 700. && span > 1. {
            (log - span.ln()).exp() - span.recip()
        } else {
            log.exp_m1() / span
        }
    }

    fn forward(self) -> Result<T, SpikeHikeError> {
        let rate =
            if self.log_growth.val().abs() <= f64::EPSILON.sqrt() || self.log_growth.val() > 700. {
                self.annualize(self.log_growth)
            } else {
                (self.p0 - self.p1) / self.p1 / (self.t1 - self.t0)
            };
        is_finite_t(rate)
            .then_some(rate)
            .ok_or(SpikeHikeError::MomentExplosion(
                "compounded forward overflow",
            ))
    }
}

impl<T: Real> SpikeHikeModel<T> {
    pub fn hull_white(kappa: T, sigma: T, base_rate: T) -> Result<Self, SpikeHikeError> {
        Self::new(kappa, sigma, base_rate, Vec::new(), Vec::new(), None)
    }

    pub fn new(
        kappa: T,
        sigma: T,
        base_rate: T,
        meetings: Vec<MeetingJump<T>>,
        scheduled_spikes: Vec<ScheduledSpike<T>>,
        poisson: Option<PoissonSpike<T>>,
    ) -> Result<Self, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            let m = Self {
                kappa,
                sigma,
                base_rate,
                meetings,
                markov_meetings: None,
                scheduled_spikes,
                poisson,
            };
            m.validate()?;
            Ok(m)
        })
    }

    pub fn with_markov_meetings(
        mut self,
        chain: MarkovMeetingChain<T>,
    ) -> Result<Self, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            chain.validate()?;
            self.markov_meetings = Some(chain);
            self.validate()?;
            Ok(self)
        })
    }

    #[inline]
    pub fn fitted<'a, C: YieldTermStructure<T> + ?Sized>(
        &'a self,
        curve: &'a C,
    ) -> FittedSpikeHikeModel<'a, T, C> {
        FittedSpikeHikeModel { model: self, curve }
    }

    pub fn validate(&self) -> Result<(), SpikeHikeError> {
        if !is_finite_t(self.kappa) || !is_finite_t(self.sigma) || !is_finite_t(self.base_rate) {
            return Err(SpikeHikeError::NonFiniteInput("kappa, sigma, base_rate"));
        }
        if self.kappa.val() < 0.0 || self.sigma.val() < 0.0 {
            return Err(SpikeHikeError::InvalidParameter(
                "kappa and sigma must be >= 0",
            ));
        }
        for m in &self.meetings {
            m.validate()?;
        }
        if let Some(c) = &self.markov_meetings {
            c.validate()?;
        }
        for s in &self.scheduled_spikes {
            s.validate()?;
        }
        if let Some(p) = &self.poisson {
            p.validate()?;
        }
        Ok(())
    }

    /// Exact OU integrated variance `V_x(t0, t1)` and covariance `Cov(int_0^{t1} x, int_{t0}^{t1} x)`.
    pub fn ou_integrated_variance_and_cov(&self, t0: f64, t1: f64) -> (T, T) {
        let (tau, sig2) = (t1 - t0, self.sigma * self.sigma);
        let b_tau = decay_integral_ratio(self.kappa * tau) * tau;
        let s_rr = sig2 * decay_integral_ratio(self.kappa * (2.0 * t0)) * t0;
        let var_x =
            b_tau * b_tau * s_rr + sig2 * tau.powi(3) * integrated_decay_square(self.kappa * tau);
        let b_0 = decay_integral_ratio(self.kappa * t0) * t0;
        (var_x, b_tau * (sig2 * b_0 * b_0 * 0.5) + var_x)
    }

    fn stochastic_log_discount(&self, t: f64) -> Result<T, SpikeHikeError> {
        if !t.is_finite() || t < 0.0 {
            return Err(SpikeHikeError::InvalidParameter(
                "maturity t must be finite and >= 0",
            ));
        }
        if t == 0.0 {
            return Ok(T::zero());
        }
        self.stochastic_log_moment(0., t, -1.)
    }

    // Negative moment for discounting, positive moment for futures.
    fn stochastic_log_moment(&self, t0: f64, t1: f64, sign: f64) -> Result<T, SpikeHikeError> {
        let mut log_p = if t0 == 0. {
            (self.sigma * self.sigma)
                * (0.5 * t1.powi(3))
                * integrated_decay_square(self.kappa * t1)
        } else {
            self.ou_integrated_variance_and_cov(t0, t1).0 * 0.5
        };
        for m in &self.meetings {
            let c = m.accrual_weight(t0, t1);
            if c > 0. {
                log_p += discrete_log_mgf(&m.outcomes, sign * c);
            }
        }
        if let Some(chain) = &self.markov_meetings {
            log_p += chain.log_moment(t0, t1, sign)?;
        }
        for s in &self.scheduled_spikes {
            let c = s.overlap(t0, t1);
            if c > 0. {
                log_p += s.log_mgf_real(sign * c)?;
            }
        }
        if let Some(pois) = &self.poisson {
            log_p += pois
                .log_char_func(
                    t0,
                    t1,
                    Complex::from_f64(0., -sign),
                    PricingMeasure::RiskNeutral,
                )?
                .re;
        }
        if !is_finite_t(log_p) {
            return Err(SpikeHikeError::MomentExplosion(
                "stochastic log moment overflow",
            ));
        }
        Ok(log_p)
    }

    fn unshifted_discount(&self, t: f64) -> Result<(T, T), SpikeHikeError> {
        let log_adjustment = self.stochastic_log_discount(t)?;
        let df = (-self.base_rate * t + log_adjustment).exp();
        if !is_finite_t(df) || df.val() <= 0.0 {
            return Err(SpikeHikeError::MomentExplosion(
                "unshifted discount factor overflow or underflow",
            ));
        }
        Ok((df, log_adjustment))
    }

    pub fn discount(&self, t: f64) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            Ok(self.unshifted_discount(t)?.0)
        })
    }

    pub fn integrated_drift_phi<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t: f64,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite() || t < 0.0 {
                return Err(SpikeHikeError::InvalidParameter(
                    "maturity t must be finite and >= 0",
                ));
            }
            if t == 0.0 {
                return Ok(T::zero());
            }
            let df = checked_curve_discount(curve, t)?;
            let res =
                log_discount_ratio(curve, 0., T::one(), t, df) + self.stochastic_log_discount(t)?;
            if !is_finite_t(res) {
                return Err(SpikeHikeError::MomentExplosion("integrated drift overflow"));
            }
            Ok(res)
        })
    }

    pub fn discount_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t: f64,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite() || t < 0.0 {
                return Err(SpikeHikeError::InvalidParameter(
                    "maturity t must be finite and >= 0",
                ));
            }
            if t == 0.0 {
                return Ok(T::one());
            }
            let pm = checked_curve_discount(curve, t)?;
            let _ = self.stochastic_log_discount(t)?;
            Ok(pm)
        })
    }

    fn unshifted_accrual(&self, t0: f64, t1: f64) -> Result<Accrual<T>, SpikeHikeError> {
        validate_time_interval(t0, t1)?;
        let (p0, l0) = self.unshifted_discount(t0)?;
        let (p1, l1) = self.unshifted_discount(t1)?;
        let phi = self.base_rate * (t1 - t0);
        let drift_adjustment = l1 - l0;
        let log_growth = if self.is_hull_white() {
            let (variance, covariance) = self.ou_integrated_variance_and_cov(t0, t1);
            phi + variance * 0.5 - covariance
        } else {
            phi - drift_adjustment
        };
        Ok(Accrual {
            t0,
            t1,
            p0,
            p1,
            phi,
            log_growth,
            drift_adjustment,
        })
    }

    fn fitted_accrual<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
    ) -> Result<Accrual<T>, SpikeHikeError> {
        validate_time_interval(t0, t1)?;
        let (l0, l1) = (
            self.stochastic_log_discount(t0)?,
            self.stochastic_log_discount(t1)?,
        );
        let p0 = if t0 == 0.0 {
            T::one()
        } else {
            checked_curve_discount(curve, t0)?
        };
        let p1 = checked_curve_discount(curve, t1)?;
        let log_growth = log_discount_ratio(curve, t0, p0, t1, p1);
        let drift_adjustment = l1 - l0;
        let phi = log_growth + drift_adjustment;
        if !is_finite_t(phi) {
            return Err(SpikeHikeError::MomentExplosion("fitted drift overflow"));
        }
        Ok(Accrual {
            t0,
            t1,
            p0,
            p1,
            phi,
            log_growth,
            drift_adjustment,
        })
    }

    fn char_func_with_drift(
        &self,
        t0: f64,
        t1: f64,
        phi_01: T,
        u: Complex<T>,
        measure: PricingMeasure,
        include_poisson: bool,
    ) -> Result<Complex<T>, SpikeHikeError> {
        if !is_finite_cplx(u) {
            return Err(SpikeHikeError::NonFiniteInput(
                "characteristic function frequency u",
            ));
        }
        let iu = cplx_mul_i(u);
        let (var_x, cov_x) = self.ou_integrated_variance_and_cov(t0, t1);
        let drift = if measure == PricingMeasure::ForwardT1 {
            phi_01 - cov_x
        } else {
            phi_01
        };
        let mut log_f = cplx_scale(iu, drift) - cplx_scale(u * u, var_x * 0.5);
        if include_poisson && let Some(pois) = &self.poisson {
            log_f = log_f + pois.log_char_func(t0, t1, u, measure)?;
        }
        let mut factor_prod = Complex::one();

        for m in &self.meetings {
            let c_m = m.accrual_weight(t0, t1);
            if c_m <= 0.0 {
                continue;
            }
            let (fac, ls) =
                discrete_cf_factor(&m.outcomes, iu, c_m, m.discount_weight(t1), measure)?;
            log_f.re = log_f.re + ls;
            factor_prod = factor_prod * fac;
        }
        if let Some(chain) = &self.markov_meetings {
            let (fac, ls) = match measure {
                PricingMeasure::RiskNeutral => {
                    let zs: Vec<_> = chain
                        .steps
                        .iter()
                        .map(|s| cplx_scale_f64(iu, (t1 - t0.max(s.time)).max(0.0)))
                        .collect();
                    chain.joint_mgf_complex_scaled(&zs)
                }
                PricingMeasure::ForwardT1 => {
                    let zs: Vec<_> = chain
                        .steps
                        .iter()
                        .map(|s| {
                            cplx_scale_f64(iu, (t1 - t0.max(s.time)).max(0.0))
                                - Complex::from_f64((t1 - s.time).max(0.0), 0.0)
                        })
                        .collect();
                    let (num, ls_n) = chain.joint_mgf_complex_scaled(&zs);
                    let zs_d: Vec<_> = chain
                        .steps
                        .iter()
                        .map(|s| Complex::from_f64(-(t1 - s.time).max(0.0), 0.0))
                        .collect();
                    let (den, ls_d) = chain.joint_mgf_complex_scaled(&zs_d);
                    if !is_finite_t(den.re) || den.re.val() <= 0.0 {
                        return Err(SpikeHikeError::NonPositiveDiscount {
                            time: t1,
                            discount: den.re.val(),
                        });
                    }
                    (num / den.re, ls_n - ls_d)
                }
            };
            log_f.re = log_f.re + ls;
            factor_prod = factor_prod * fac;
        }
        for s in &self.scheduled_spikes {
            let c_s = s.overlap(t0, t1);
            if c_s <= 0.0 {
                continue;
            }
            let (log_add, fac) = s.cf_contribution(iu, c_s, s.overlap(0.0, t1), measure)?;
            log_f = log_f + log_add;
            factor_prod = factor_prod * fac;
        }
        let prod = log_f.exp() * factor_prod;
        if !is_finite_cplx(log_f) || !is_finite_cplx(prod) {
            return Err(SpikeHikeError::MomentExplosion(
                "characteristic function overflow",
            ));
        }
        Ok(prod)
    }

    pub fn integrated_rate_char_func(
        &self,
        t0: f64,
        t1: f64,
        u: Complex<T>,
        measure: PricingMeasure,
    ) -> Result<Complex<T>, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            validate_time_interval(t0, t1)?;
            self.char_func_with_drift(t0, t1, self.base_rate * (t1 - t0), u, measure, true)
        })
    }

    pub fn integrated_rate_char_func_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
        u: Complex<T>,
        measure: PricingMeasure,
    ) -> Result<Complex<T>, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let interval = self.fitted_accrual(curve, t0, t1)?;
            self.char_func_with_drift(t0, t1, interval.phi, u, measure, true)
        })
    }

    fn is_hull_white(&self) -> bool {
        self.meetings.is_empty()
            && self.markov_meetings.is_none()
            && self.scheduled_spikes.is_empty()
            && self.poisson.is_none()
    }

    // Conditioning on a deterministic jump shifts the mean only. A
    // Gaussian spike additionally contributes to the accrual covariance.
    fn gaussian_accrual(&self, t0: f64, t1: f64) -> bool {
        !self.has_active_poisson()
            && !self
                .meetings
                .iter()
                .any(|m| m.time < t1 && m.outcomes.len() > 1)
            && !self
                .markov_meetings
                .as_ref()
                .is_some_and(|chain| chain.steps.iter().any(|m| m.time < t1))
            && self.scheduled_spikes.iter().all(|s| {
                s.overlap(t0, t1) == 0.
                    || matches!(
                        s.amplitude,
                        SpikeAmplitude::Deterministic(_) | SpikeAmplitude::Gaussian { .. }
                    )
            })
    }

    pub fn compounded_forward(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.unshifted_accrual(t0, t1)?.forward()
        })
    }

    pub fn compounded_forward_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.fitted_accrual(curve, t0, t1)?.forward()
        })
    }

    // Log expected gross return and the annual log difference from the
    // forward. Keep the latter separate when it is below a price tick.
    fn futures_logs(&self, interval: Accrual<T>) -> Result<(T, T), SpikeHikeError> {
        let Accrual { t0, t1, .. } = interval;
        let tau = t1 - t0;
        if self.gaussian_accrual(t0, t1) {
            let mut spread = hull_white_compounded_log_convexity_per_year(
                self.kappa,
                self.sigma,
                T::from_f64(t0),
                T::from_f64(tau),
            );
            for s in &self.scheduled_spikes {
                if let SpikeAmplitude::Gaussian { std_dev, .. } = s.amplitude {
                    let overlap = s.overlap(t0, t1);
                    if overlap > 0. {
                        spread += std_dev * std_dev * ((overlap / tau) * s.overlap(0., t1));
                    }
                }
            }
            Ok((interval.log_growth + spread * tau, spread))
        } else {
            let positive = self.stochastic_log_moment(t0, t1, 1.)?;
            Ok((
                interval.phi + positive,
                (interval.drift_adjustment + positive) / tau,
            ))
        }
    }

    fn futures_bias(&self, interval: Accrual<T>) -> Result<T, SpikeHikeError> {
        let (log, spread) = self.futures_logs(interval)?;
        let tau = interval.t1 - interval.t0;
        let adj = spread * tau;
        let bias = if adj.val() > 0.5 {
            -(log - tau.ln()).exp() * (-adj).exp_m1()
        } else if interval.log_growth.val() > 700. {
            (interval.log_growth - tau.ln()).exp() * adj.exp_m1()
        } else {
            (interval.p0 / interval.p1) * spread * decay_ratio(-adj)
        };
        is_finite_t(bias)
            .then_some(bias)
            .ok_or(SpikeHikeError::MomentExplosion(
                "SOFR futures convexity overflow",
            ))
    }

    fn futures_rate(&self, interval: Accrual<T>) -> Result<T, SpikeHikeError> {
        let rate = interval.annualize(self.futures_logs(interval)?.0);
        is_finite_t(rate)
            .then_some(rate)
            .ok_or(SpikeHikeError::MomentExplosion(
                "SOFR futures rate overflow",
            ))
    }

    pub fn sofr_futures_rate(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.futures_rate(self.unshifted_accrual(t0, t1)?)
        })
    }

    pub fn sofr_futures_rate_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.futures_rate(self.fitted_accrual(curve, t0, t1)?)
        })
    }

    pub fn sofr_futures_convexity(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.futures_bias(self.unshifted_accrual(t0, t1)?)
        })
    }

    pub fn sofr_futures_convexity_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.futures_bias(self.fitted_accrual(curve, t0, t1)?)
        })
    }

    pub fn price_compounded_caplet(
        &self,
        t0: f64,
        t1: f64,
        strike: T,
        notional: T,
        is_cap: bool,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let interval = self.unshifted_accrual(t0, t1)?;
            Ok(self.price_caplet_strip_core(interval, &[strike], notional, is_cap, false)?[0])
        })
    }

    pub fn price_compounded_caplet_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
        strike: T,
        notional: T,
        is_cap: bool,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let interval = self.fitted_accrual(curve, t0, t1)?;
            Ok(self.price_caplet_strip_core(interval, &[strike], notional, is_cap, false)?[0])
        })
    }

    pub fn price_compounded_caplet_fourier_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
        strike: T,
        notional: T,
        is_cap: bool,
    ) -> Result<T, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let interval = self.fitted_accrual(curve, t0, t1)?;
            Ok(self.price_caplet_strip_core(interval, &[strike], notional, is_cap, true)?[0])
        })
    }

    pub fn price_compounded_caplet_strip_fitted<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t0: f64,
        t1: f64,
        strikes: &[T],
        notional: T,
        is_cap: bool,
    ) -> Result<Vec<T>, SpikeHikeError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if strikes.is_empty() {
                return Err(SpikeHikeError::InvalidParameter(
                    "strikes slice must be non-empty",
                ));
            }
            let interval = self.fitted_accrual(curve, t0, t1)?;
            self.price_caplet_strip_core(interval, strikes, notional, is_cap, false)
        })
    }

    fn has_active_poisson(&self) -> bool {
        self.poisson
            .as_ref()
            .is_some_and(|p| p.intensity.val() > 0.0 || p.intensity.has_nonzero_derivative_lanes())
    }

    fn can_use_exact_mixture(&self, t0: f64, t1: f64) -> bool {
        !self.has_active_poisson() && self.can_price_non_poisson_atom(t0, t1)
    }

    fn can_price_non_poisson_atom(&self, t0: f64, t1: f64) -> bool {
        !self.scheduled_spikes.iter().any(|s| {
            s.overlap(t0, t1) > 0.0
                && matches!(s.amplitude, SpikeAmplitude::ShiftedExponential { .. })
        })
    }

    fn collect_non_poisson_mixture_components(
        &self,
        t0: f64,
        t1: f64,
        phi_01: T,
    ) -> (T, T, Vec<Vec<(T, T)>>) {
        let (var_x, cov_x) = self.ou_integrated_variance_and_cov(t0, t1);
        let (mut base_mean, mut base_var) = (phi_01 - cov_x, var_x);
        let mut factors: Vec<Vec<(T, T)>> = Vec::new();
        for m in &self.meetings {
            let c_m = m.accrual_weight(t0, t1);
            if c_m > 0.0 {
                let tilted = tilt_discrete_outcomes(&m.outcomes, m.discount_weight(t1), c_m);
                if tilted.len() == 1 {
                    base_mean += tilted[0].1;
                } else {
                    factors.push(tilted);
                }
            }
        }
        for s in &self.scheduled_spikes {
            let c_s = s.overlap(t0, t1);
            if c_s <= 0.0 {
                continue;
            }
            let d_s = s.overlap(0.0, t1);
            match &s.amplitude {
                SpikeAmplitude::Deterministic(a) => base_mean += *a * c_s,
                SpikeAmplitude::Gaussian { mean, std_dev } => {
                    let v_s = *std_dev * *std_dev;
                    base_mean += (*mean - v_s * d_s) * c_s;
                    base_var += v_s * (c_s * c_s);
                }
                SpikeAmplitude::Discrete(outcomes) => {
                    let tilted = tilt_discrete_outcomes(outcomes, d_s, c_s);
                    if tilted.len() == 1 {
                        base_mean += tilted[0].1;
                    } else {
                        factors.push(tilted);
                    }
                }
                SpikeAmplitude::ShiftedExponential { .. } => {}
            }
        }
        (base_mean, base_var, factors)
    }

    fn convolve_discrete_factors(
        factors: &[Vec<(T, T)>],
        preserve_second_order_jets: bool,
    ) -> Option<Vec<(T, T)>> {
        let mut states = vec![(T::one(), T::zero())];
        for factor in factors {
            let mut next =
                Vec::with_capacity((states.len() * factor.len()).min(MAX_EXACT_MIXTURE_STATES + 1));
            for &(pa, sa) in &states {
                for &(pf, sf) in factor {
                    let p_new = pa * pf;
                    if is_active_prob(p_new) {
                        next.push((p_new, sa + sf));
                    }
                }
            }
            next = merge_discrete_states(next, preserve_second_order_jets);
            if next.len() > MAX_EXACT_MIXTURE_STATES && preserve_second_order_jets {
                next = merge_discrete_states(next, false);
            }
            if next.len() > MAX_EXACT_MIXTURE_STATES {
                return None;
            }
            states = next;
        }
        Some(states)
    }

    fn convolve_discrete_binned(factors: &[Vec<(T, T)>], n_bins: usize) -> Vec<(T, T)> {
        let mut states = vec![(T::one(), T::zero())];
        for factor in factors {
            let mut next = Vec::with_capacity(states.len() * factor.len());
            for &(pa, sa) in &states {
                for &(pf, sf) in factor {
                    let p_new = pa * pf;
                    if is_active_prob(p_new) {
                        next.push((p_new, sa + sf));
                    }
                }
            }
            states = bin_discrete_states(next, n_bins);
        }
        states
    }

    fn build_non_poisson_states(
        &self,
        t0: f64,
        t1: f64,
        phi_01: T,
        allow_binned: bool,
    ) -> Option<NonPoissonMixture<T>> {
        let (mut bm, bv, mut factors) = self.collect_non_poisson_mixture_components(t0, t1, phi_01);
        let any_h = factors
            .iter()
            .flat_map(|f| f.iter())
            .any(|&(_, s)| s.has_nonzero_derivative_lanes())
            || self
                .markov_meetings
                .as_ref()
                .is_some_and(|c| c.has_nonzero_shift_deriv(t1));
        let preserve_d2 = T::needs_second_order() && any_h;
        if let Some(chain) = &self.markov_meetings {
            let markov_states =
                chain.tilted_accrual_distribution(t0, t1, preserve_d2, allow_binned)?;
            if markov_states.len() == 1 {
                bm += markov_states[0].1;
            } else {
                factors.push(markov_states);
            }
        }
        let states = if let Some(exact) = Self::convolve_discrete_factors(&factors, preserve_d2) {
            exact
        } else if allow_binned {
            Self::convolve_discrete_binned(&factors, MAX_EXACT_MIXTURE_STATES)
        } else {
            return None;
        };
        Some((bm, bv, states))
    }

    fn gaussian_deviation(&self, t0: f64, t1: f64) -> T {
        let ou = hw_accrual_deviation(
            self.kappa,
            self.sigma,
            t0,
            t1 - t0,
            RfrRateType::BackwardLooking,
        );
        if self.scheduled_spikes.is_empty() {
            return ou;
        }
        let mut widths = vec![ou];
        for s in &self.scheduled_spikes {
            if let SpikeAmplitude::Gaussian { std_dev, .. } = s.amplitude
                && s.overlap(t0, t1) > 0.
            {
                widths.push(std_dev * s.overlap(t0, t1));
            }
        }
        crate::dated_gsr::gaussian_width(widths)
    }

    fn eval_mixture_optionlets(
        &self,
        interval: Accrual<T>,
        (base_mean, base_var, states): NonPoissonMixture<T>,
        accruals: &[T],
        scale: T,
        is_cap: bool,
    ) -> Result<Vec<T>, SpikeHikeError> {
        // A squared width can underflow or erase the right vega of an ATM atom.
        let deviation = if base_var.val() < f64::MIN_POSITIVE {
            self.gaussian_deviation(interval.t0, interval.t1)
        } else {
            base_var.sqrt()
        };
        accruals
            .iter()
            .map(|&accrual| {
                let sum = states.iter().fold(T::zero(), |a, &(w, sh)| {
                    let log = base_mean + sh + base_var * 0.5;
                    a + w * mixture_optionlet(log, accrual, deviation, is_cap)
                });
                checked_optionlet(scale * sum)
            })
            .collect()
    }

    fn price_caplet_strip_core(
        &self,
        interval: Accrual<T>,
        strikes: &[T],
        notional: T,
        is_cap: bool,
        force_fourier: bool,
    ) -> Result<Vec<T>, SpikeHikeError> {
        if !is_finite_t(notional) {
            return Err(SpikeHikeError::NonFiniteInput("notional"));
        }
        let Accrual {
            t0,
            t1,
            p0,
            p1,
            phi,
            log_growth,
            ..
        } = interval;
        let tau = t1 - t0;
        let accruals = strikes
            .iter()
            .map(|&k| checked_strike_accrual(k, tau))
            .collect::<Result<Vec<_>, _>>()?;
        if self.gaussian_accrual(t0, t1) {
            let deviation = self.gaussian_deviation(t0, t1);
            // Fourier inversion also uses the exact law below this threshold.
            if !force_fourier || deviation.val() <= 1e-6 {
                return accruals
                    .iter()
                    .map(|&a| {
                        if deviation.val() == 0.
                            && !self.is_hull_white()
                            && log_growth.val().exp() == 1. + a.val()
                        {
                            return checked_optionlet(
                                notional * p1 * mixture_optionlet(log_growth, a, deviation, is_cap),
                            );
                        }
                        checked_optionlet(hw_optionlet_pv(
                            p0,
                            p1,
                            a,
                            Some(log_growth),
                            deviation,
                            notional,
                            is_cap,
                        ))
                    })
                    .collect();
            }
        }
        if !force_fourier
            && self.can_use_exact_mixture(t0, t1)
            && let Some(mixture) = self.build_non_poisson_states(t0, t1, phi, false)
        {
            return self.eval_mixture_optionlets(
                interval,
                mixture,
                &accruals,
                notional * p1,
                is_cap,
            );
        }
        self.price_caplet_strip_fourier(interval, &accruals, notional, is_cap)
    }

    fn primal_variance_scales(&self, t0: f64, t1: f64) -> (f64, f64, f64) {
        let (var_x, _) = self.ou_integrated_variance_and_cov(t0, t1);
        let (mut vg, mut vt, mut span) = (var_x.val().max(0.0), var_x.val().max(0.0), 0.0_f64);
        for m in &self.meetings {
            let c_m = m.accrual_weight(t0, t1);
            if c_m > 0.0 {
                vt += c_m * c_m * m.variance().val().max(0.0);
                let (lo, hi) = m
                    .outcomes
                    .iter()
                    .filter(|&&(p, _)| p.val() > 0.0)
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &(_, x)| {
                        (l.min(x.val()), h.max(x.val()))
                    });
                if lo.is_finite() && hi.is_finite() {
                    span += c_m * (hi - lo).max(0.0);
                }
            }
        }
        if let Some(chain) = &self.markov_meetings {
            let mut reg_p = [
                chain.initial_regime_probs[0].val(),
                chain.initial_regime_probs[1].val(),
            ];
            for (idx, s) in chain.steps.iter().enumerate() {
                if idx > 0 {
                    let tr = &s.transition;
                    reg_p = [
                        reg_p[0] * tr[0][0].val() + reg_p[1] * tr[1][0].val(),
                        reg_p[0] * tr[0][1].val() + reg_p[1] * tr[1][1].val(),
                    ];
                }
                let c_m = (t1 - t0.max(s.time)).max(0.0);
                if c_m > 0.0 {
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for (r, regime) in s.regime_outcomes.iter().enumerate() {
                        if reg_p[r] > 0.0 {
                            for &(p, h) in regime {
                                if p.val() > 0.0 {
                                    lo = lo.min(h.val());
                                    hi = hi.max(h.val());
                                }
                            }
                        }
                    }
                    if lo.is_finite() && hi.is_finite() {
                        let ds = c_m * (hi - lo).max(0.0);
                        span += ds;
                        vt += 0.25 * ds * ds;
                    }
                }
            }
        }
        for s in &self.scheduled_spikes {
            let c_s = s.overlap(t0, t1);
            if c_s > 0.0 {
                let vs = c_s * c_s * s.primal_variance();
                vt += vs;
                if matches!(s.amplitude, SpikeAmplitude::Gaussian { .. }) {
                    vg += vs;
                }
            }
        }
        if let Some(pois) = &self.poisson {
            vt += pois.primal_integrated_variance(t0, t1);
        }
        (vg, vt, span)
    }

    fn price_caplet_strip_fourier(
        &self,
        interval: Accrual<T>,
        accruals: &[T],
        notional: T,
        is_cap: bool,
    ) -> Result<Vec<T>, SpikeHikeError> {
        let Accrual {
            t0,
            t1,
            p0,
            p1,
            phi: phi_01,
            log_growth: ln_f,
            ..
        } = interval;
        let f_gross = p0 / p1;
        let (var_gauss, var_total, jump_span) = self.primal_variance_scales(t0, t1);
        if self.can_use_exact_mixture(t0, t1)
            && (var_total <= 1e-12 || var_gauss <= 1e-18)
            && let Some(mixture) = self.build_non_poisson_states(t0, t1, phi_01, true)
        {
            return self.eval_mixture_optionlets(
                interval,
                mixture,
                accruals,
                notional * p1,
                is_cap,
            );
        }
        let k_tildes: Vec<T> = accruals.iter().map(|&a| a + 1.).collect();
        if var_total <= 1e-28 && !self.has_active_poisson() {
            return accruals
                .iter()
                .map(|&a| {
                    checked_optionlet(hw_optionlet_pv(
                        p0,
                        p1,
                        a,
                        Some(ln_f),
                        T::zero(),
                        notional,
                        is_cap,
                    ))
                })
                .collect();
        }
        let ln_ks: Vec<T> = accruals.iter().map(|&a| a.ln_1p()).collect();
        let sqrt_ks: Vec<T> = k_tildes.iter().map(|&kt| kt.sqrt()).collect();
        let max_mon = ln_ks
            .iter()
            .map(|lk| (ln_f.val() - lk.val()).abs())
            .fold(0.0_f64, f64::max);
        let omega_max = (max_mon + jump_span + 4.0 * var_total.sqrt()).max(1e-4);

        // Check whether Gaussian damping alone decays cleanly within the oscillation-safe GL16 budget.
        let h_osc = quantize_pow2_round(5.0 / omega_max, 0.25, 1.0e5);
        let gauss_budget_ok = var_gauss > 1e-18 && (10.0 / var_gauss.sqrt()) <= 4096.0 * h_osc;

        if gauss_budget_ok {
            let v_cv_f64 = quantize_pow2_round(var_total.max(var_gauss), 1e-16, 4.0);
            let (v_cv, sqrt_f) = (T::from_f64(v_cv_f64), f_gross.sqrt());
            let lambda_max = quantize_pow2_ceil(10.0 / var_gauss.min(v_cv_f64).sqrt(), 16.0, 1e7);
            let panels = build_lewis_panels(lambda_max, h_osc.min(lambda_max), 4096);
            let gl = gauss_legendre(16);
            let mut ints = vec![T::zero(); k_tildes.len()];
            for seg in panels.windows(2) {
                let (mid, half) = (0.5 * (seg[0] + seg[1]), 0.5 * (seg[1] - seg[0]));
                for (&node, &wt) in gl.nodes().iter().zip(gl.weights()) {
                    let lam = mid + half * node;
                    let psi = self.char_func_with_drift(
                        t0,
                        t1,
                        phi_01,
                        Complex::from_f64(lam, -0.5),
                        PricingMeasure::ForwardT1,
                        true,
                    )?;
                    let cv_amp = sqrt_f * (v_cv * (-0.5 * (lam * lam + 0.25))).exp();
                    let cv_ph = ln_f * lam;
                    let diff = psi - Complex::new(cv_amp * cv_ph.cos(), cv_amp * cv_ph.sin());
                    let w = (half * wt * FRAC_1_PI) / (0.25 + lam * lam);
                    for (i, (&lk, &sk)) in ln_ks.iter().zip(&sqrt_ks).enumerate() {
                        let ph = -lk * lam;
                        ints[i] += sk * (ph.cos() * diff.re - ph.sin() * diff.im) * w;
                    }
                }
            }
            let mut out = Vec::with_capacity(k_tildes.len());
            for (i, &kt) in k_tildes.iter().enumerate() {
                let raw = black76_gross_optionlet(f_gross, kt, v_cv, is_cap) - ints[i];
                let intrinsic = black76_gross_optionlet(f_gross, kt, T::zero(), is_cap);
                let px = notional * p1 * raw.max_val(intrinsic);
                if !is_finite_t(px) {
                    return Err(SpikeHikeError::MomentExplosion("optionlet price overflow"));
                }
                out.push(px);
            }
            return Ok(out);
        }

        // Zero-vol or tiny-Gaussian regime: extract exact zero-Poisson atom (handled via exact
        // Black-76 mixture) and integrate the smooth O(lam^-3) remainder with strict h_osc panels.
        let use_atom = self.has_active_poisson() && self.can_price_non_poisson_atom(t0, t1);
        let (atom_prob, p_rem, atom_vals, f_rem, v_rem_f64) = if use_atom {
            let pois = self.poisson.as_ref().unwrap();
            let a_tilde =
                pois.unit_log_discount_exponent(t0)? - pois.unit_log_discount_exponent(t1)?;
            let b_tilde = pois.unit_zero_jump_exponent_t1(t0, t1)?;
            let a_cap = pois.intensity * a_tilde;
            let b_cap = pois.intensity * b_tilde;
            let atom_prob = (-b_cap).exp();
            let decay_b = decay_integral_ratio(b_cap);
            let p_rem = b_cap * decay_b;
            let mixture = self.build_non_poisson_states(t0, t1, phi_01, true).ok_or(
                SpikeHikeError::MomentExplosion("non-Poisson atom state construction failed"),
            )?;
            let vals =
                self.eval_mixture_optionlets(interval, mixture, accruals, T::one(), is_cap)?;
            if p_rem.val() <= 1e-15 && !p_rem.has_nonzero_derivative_lanes() {
                let mut out = Vec::with_capacity(k_tildes.len());
                for av in vals {
                    let px = notional * p1 * atom_prob * av;
                    if !is_finite_t(px) {
                        return Err(SpikeHikeError::MomentExplosion("optionlet price overflow"));
                    }
                    out.push(px);
                }
                return Ok(out);
            }
            let f_atom = self
                .char_func_with_drift(
                    t0,
                    t1,
                    phi_01,
                    Complex::from_f64(0.0, -1.0),
                    PricingMeasure::ForwardT1,
                    false,
                )?
                .re;
            let f_rem = f_atom * (T::one() + (a_tilde * expm1_ratio(a_cap)) / (b_tilde * decay_b));
            let var_unit = pois.primal_unit_integrated_variance(t0, t1);
            let var_pois = pois.intensity.val().max(0.0) * var_unit;
            let var_non_pois = (var_total - var_pois).max(0.0);
            let var_pois_cond = if p_rem.val() > 1e-12 {
                var_pois / p_rem.val()
            } else {
                var_unit
            };
            (
                atom_prob,
                p_rem,
                vals,
                f_rem,
                (var_non_pois + var_pois_cond).max(1e-12),
            )
        } else {
            (
                T::zero(),
                T::one(),
                vec![T::zero(); k_tildes.len()],
                f_gross,
                var_total.max(1e-12),
            )
        };
        if !is_finite_t(f_rem) || f_rem.val() <= 0.0 {
            return Err(SpikeHikeError::MomentExplosion(
                "non-positive remainder forward in Fourier pricer",
            ));
        }
        let ln_f_rem = f_rem.ln();
        let sqrt_f_rem = f_rem.sqrt();
        let v_cv_f64 = quantize_pow2_round(v_rem_f64, 1e-14, 4.0);
        let v_cv = T::from_f64(v_cv_f64);
        let lam_raw = quantize_pow2_ceil(
            (200.0 / var_total.max(v_rem_f64).sqrt()).max(1.3e5),
            1.6e4,
            1.0e6,
        );
        let panels = build_lewis_panels(lam_raw, h_osc.min(lam_raw), 2048);
        let gl = gauss_legendre(16);
        let mut ints = vec![T::zero(); k_tildes.len()];

        for seg in panels.windows(2) {
            let (mid, half) = (0.5 * (seg[0] + seg[1]), 0.5 * (seg[1] - seg[0]));
            for (&node, &wt) in gl.nodes().iter().zip(gl.weights()) {
                let lam = mid + half * node;
                let u = Complex::from_f64(lam, -0.5);
                let mut eff =
                    self.char_func_with_drift(t0, t1, phi_01, u, PricingMeasure::ForwardT1, true)?;
                if use_atom {
                    eff = eff
                        - cplx_scale(
                            self.char_func_with_drift(
                                t0,
                                t1,
                                phi_01,
                                u,
                                PricingMeasure::ForwardT1,
                                false,
                            )?,
                            atom_prob,
                        );
                }
                let cv_amp = p_rem * sqrt_f_rem * (v_cv * (-0.5 * (lam * lam + 0.25))).exp();
                let cv_ph = ln_f_rem * lam;
                let diff = eff - Complex::new(cv_amp * cv_ph.cos(), cv_amp * cv_ph.sin());
                let w = (half * wt * FRAC_1_PI) / (0.25 + lam * lam);
                for (i, (&lk, &sk)) in ln_ks.iter().zip(&sqrt_ks).enumerate() {
                    let ph = -lk * lam;
                    ints[i] += sk * (ph.cos() * diff.re - ph.sin() * diff.im) * w;
                }
            }
        }
        let mut out = Vec::with_capacity(k_tildes.len());
        for (i, &kt) in k_tildes.iter().enumerate() {
            let rem_cv = p_rem * black76_gross_optionlet(f_rem, kt, v_cv, is_cap);
            let raw = atom_prob * atom_vals[i] + rem_cv - ints[i];
            let clamped = if use_atom && p_rem.val() == 0.0 {
                raw
            } else {
                let intrinsic = black76_gross_optionlet(f_gross, kt, T::zero(), is_cap);
                raw.max_val(intrinsic)
            };
            let px = notional * p1 * clamped;
            if !is_finite_t(px) {
                return Err(SpikeHikeError::MomentExplosion("optionlet price overflow"));
            }
            out.push(px);
        }
        Ok(out)
    }

    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.kappa.has_nonzero_derivative_lanes()
            || self.sigma.has_nonzero_derivative_lanes()
            || self.base_rate.has_nonzero_derivative_lanes()
            || self.meetings.iter().any(|m| {
                m.outcomes.iter().any(|&(p, h)| {
                    p.has_nonzero_derivative_lanes() || h.has_nonzero_derivative_lanes()
                })
            })
            || self
                .markov_meetings
                .as_ref()
                .is_some_and(MarkovMeetingChain::has_nonzero_derivative_lanes)
            || self
                .scheduled_spikes
                .iter()
                .any(ScheduledSpike::has_nonzero_derivative_lanes)
            || self
                .poisson
                .as_ref()
                .is_some_and(PoissonSpike::has_nonzero_derivative_lanes)
    }

    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U + Copy) -> SpikeHikeModel<U> {
        SpikeHikeModel {
            kappa: f(self.kappa),
            sigma: f(self.sigma),
            base_rate: f(self.base_rate),
            meetings: self.meetings.iter().map(|m| m.map_scalar(f)).collect(),
            markov_meetings: self.markov_meetings.as_ref().map(|c| c.map_scalar(f)),
            scheduled_spikes: self
                .scheduled_spikes
                .iter()
                .map(|s| s.map_scalar(f))
                .collect(),
            poisson: self.poisson.as_ref().map(|p| p.map_scalar(f)),
        }
    }
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> FittedSpikeHikeModel<'_, T, C> {
    pub fn discount(&self, t: f64) -> Result<T, SpikeHikeError> {
        self.model.discount_fitted(self.curve, t)
    }
    pub fn integrated_drift_phi(&self, t: f64) -> Result<T, SpikeHikeError> {
        self.model.integrated_drift_phi(self.curve, t)
    }
    pub fn integrated_rate_char_func(
        &self,
        t0: f64,
        t1: f64,
        u: Complex<T>,
        measure: PricingMeasure,
    ) -> Result<Complex<T>, SpikeHikeError> {
        self.model
            .integrated_rate_char_func_fitted(self.curve, t0, t1, u, measure)
    }
    pub fn compounded_forward(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        self.model.compounded_forward_fitted(self.curve, t0, t1)
    }
    pub fn sofr_futures_rate(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        self.model.sofr_futures_rate_fitted(self.curve, t0, t1)
    }
    pub fn sofr_futures_convexity(&self, t0: f64, t1: f64) -> Result<T, SpikeHikeError> {
        self.model.sofr_futures_convexity_fitted(self.curve, t0, t1)
    }
    pub fn price_compounded_caplet(
        &self,
        t0: f64,
        t1: f64,
        strike: T,
        notional: T,
        is_cap: bool,
    ) -> Result<T, SpikeHikeError> {
        self.model
            .price_compounded_caplet_fitted(self.curve, t0, t1, strike, notional, is_cap)
    }
    pub fn price_compounded_caplet_strip(
        &self,
        t0: f64,
        t1: f64,
        strikes: &[T],
        notional: T,
        is_cap: bool,
    ) -> Result<Vec<T>, SpikeHikeError> {
        self.model
            .price_compounded_caplet_strip_fitted(self.curve, t0, t1, strikes, notional, is_cap)
    }
}

fn discrete_log_mgf<T: Real>(outcomes: &[(T, T)], weight: f64) -> T {
    let active = outcomes.iter().filter(|&&(p, _)| is_active_prob(p));
    if active
        .clone()
        .all(|&(_, h)| (h.val() * weight).abs() <= f64::EPSILON.sqrt())
    {
        // Preserve the second moment if opposite jumps cancel in the mean.
        let (mut mass, mut linear, mut rest) = (T::zero(), T::zero(), T::zero());
        for &(p, h) in active {
            let x = h * weight;
            mass += p;
            linear += p * x;
            rest += p * x * x * ql_math::ou_moments::decay_moment2(-x);
        }
        return ((mass - 1.) + linear + rest).ln_1p();
    }
    let mx = active
        .clone()
        .map(|&(_, a)| weight * a.val())
        .fold(f64::NEG_INFINITY, f64::max);
    let sum = active.fold(T::zero(), |acc, &(p, a)| acc + p * (a * weight - mx).exp());
    sum.ln() + mx
}

fn discrete_cf_factor<T: Real>(
    outcomes: &[(T, T)],
    iu: Complex<T>,
    c_w: f64,
    d_w: f64,
    measure: PricingMeasure,
) -> Result<(Complex<T>, f64), SpikeHikeError> {
    match measure {
        PricingMeasure::RiskNeutral => {
            let mx = outcomes
                .iter()
                .filter(|&&(p, _)| is_active_prob(p))
                .map(|&(_, h)| (iu.re * h * c_w).val())
                .fold(f64::NEG_INFINITY, f64::max);
            let fac = outcomes.iter().filter(|&&(p, _)| is_active_prob(p)).fold(
                Complex::zero(),
                |a, &(p, h)| {
                    a + cplx_scale(
                        (cplx_scale(iu, h * c_w) - Complex::from_f64(mx, 0.0)).exp(),
                        p,
                    )
                },
            );
            if !is_finite_cplx(fac) || !mx.is_finite() {
                return Err(SpikeHikeError::MomentExplosion(
                    "discrete characteristic function overflow",
                ));
            }
            Ok((fac, mx))
        }
        PricingMeasure::ForwardT1 => {
            let mx_d = outcomes
                .iter()
                .filter(|&&(p, _)| is_active_prob(p))
                .map(|&(_, h)| -h.val() * d_w)
                .fold(f64::NEG_INFINITY, f64::max);
            let mx_n = outcomes
                .iter()
                .filter(|&&(p, _)| is_active_prob(p))
                .map(|&(_, h)| (iu.re.val() * c_w - d_w) * h.val())
                .fold(f64::NEG_INFINITY, f64::max);
            let (mut num, mut den) = (Complex::zero(), T::zero());
            for &(p, h) in outcomes.iter().filter(|&&(p, _)| is_active_prob(p)) {
                den += p * (-h * d_w - mx_d).exp();
                let exp_arg = cplx_scale(iu, h * c_w) + Complex::from_real(-h * d_w)
                    - Complex::from_f64(mx_n, 0.0);
                num = num + cplx_scale(exp_arg.exp(), p);
            }
            if !is_finite_t(den) || den.val() <= 0.0 || !is_finite_cplx(num) {
                return Err(SpikeHikeError::MomentExplosion(
                    "tilted discrete characteristic function overflow",
                ));
            }
            Ok((num / den, mx_n - mx_d))
        }
    }
}

fn merge_discrete_states<T: Real>(
    mut next: Vec<(T, T)>,
    preserve_second_order_jets: bool,
) -> Vec<(T, T)> {
    if next.len() <= 1 {
        return next;
    }
    next.sort_by(|a, b| a.1.val().total_cmp(&b.1.val()));
    // A small state space can still straddle a strike.
    let tol = STATE_MERGE_TOL
        * next[0]
            .1
            .val()
            .abs()
            .max(next[next.len() - 1].1.val().abs())
            .min(1.);
    let mut merged: Vec<(T, T)> = Vec::with_capacity(next.len());
    let mut i = 0;
    while i < next.len() {
        let base_s = next[i].1.val();
        let mut j = i + 1;
        while j < next.len() && (next[j].1.val() - base_s).abs() <= tol {
            j += 1;
        }
        let cluster = &next[i..j];
        if cluster.len() == 1 {
            merged.push(cluster[0]);
        } else if !preserve_second_order_jets {
            let p_tot = cluster.iter().fold(T::zero(), |a, &(p, _)| a + p);
            if p_tot.val() > 0.0 {
                let ps_tot = cluster.iter().fold(T::zero(), |a, &(p, s)| a + p * s);
                merged.push((p_tot, ps_tot / p_tot));
            } else {
                merged.extend_from_slice(cluster);
            }
        } else {
            let start = merged.len();
            for &(p, s) in cluster {
                if let Some(slot) = merged[start..]
                    .iter_mut()
                    .find(|slot| !(slot.1 - s).has_nonzero_derivative_lanes())
                {
                    slot.0 += p;
                } else {
                    merged.push((p, s));
                }
            }
        }
        i = j;
    }
    merged
}

fn bin_discrete_states<T: Real>(states: Vec<(T, T)>, n_bins: usize) -> Vec<(T, T)> {
    if states.len() <= n_bins {
        return states;
    }
    let s_min = states
        .iter()
        .map(|x| x.1.val())
        .fold(f64::INFINITY, f64::min);
    let s_max = states
        .iter()
        .map(|x| x.1.val())
        .fold(f64::NEG_INFINITY, f64::max);
    let step = (s_max - s_min) / (n_bins - 1) as f64;
    if step == 0. {
        let tp = states.iter().fold(T::zero(), |a, &(p, _)| a + p);
        if tp.val() > 0.0 {
            let ps = states.iter().fold(T::zero(), |a, &(p, s)| a + p * s);
            return vec![(tp, ps / tp)];
        }
        return states;
    }
    let mut bin_p = vec![T::zero(); n_bins];
    for (p, s) in states {
        let idx = (((s.val() - s_min) / step)
            .clamp(0.0, (n_bins - 1) as f64)
            .floor() as usize)
            .min(n_bins - 2);
        let w_hi = (s - (s_min + idx as f64 * step)) / step;
        bin_p[idx] += p * (T::one() - w_hi);
        bin_p[idx + 1] += p * w_hi;
    }
    bin_p
        .into_iter()
        .enumerate()
        .filter(|(_, p)| is_active_prob(*p))
        .map(|(i, p)| (p, T::from_f64(s_min + i as f64 * step)))
        .collect()
}

fn tilt_discrete_outcomes<T: Real>(outcomes: &[(T, T)], d_w: f64, c_w: f64) -> Vec<(T, T)> {
    let mx = outcomes
        .iter()
        .filter(|&&(p, _)| is_active_prob(p))
        .map(|&(_, h)| -h.val() * d_w)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut den = T::zero();
    let mut tilted: Vec<(T, T)> = outcomes
        .iter()
        .filter(|&&(p, _)| is_active_prob(p))
        .map(|&(p, h)| {
            let w = p * (-h * d_w - mx).exp();
            den += w;
            (w, h * c_w)
        })
        .collect();
    for (w, _) in &mut tilted {
        *w /= den;
    }
    tilted
}

fn build_lewis_panels(lambda_max: f64, h_osc: f64, max_osc_panels: usize) -> Vec<f64> {
    let mut pts = Vec::with_capacity(64);
    pts.push(0.0);
    let bulk_end = lambda_max.min(h_osc * max_osc_panels as f64);
    let (mut cur, mut step) = (0.0, 0.5_f64.min(h_osc).min(lambda_max));
    while cur < bulk_end && pts.len() <= max_osc_panels {
        cur = (cur + step).min(bulk_end);
        pts.push(cur);
        step = (step * 1.8).min(h_osc);
    }
    if cur < lambda_max {
        let mut tail_step = h_osc.max(1.0);
        while cur < lambda_max {
            cur = (cur + tail_step).min(lambda_max);
            pts.push(cur);
            tail_step *= 1.5;
        }
    }
    pts
}

fn validate_time_interval(t0: f64, t1: f64) -> Result<(), SpikeHikeError> {
    if !t0.is_finite() || !t1.is_finite() || t0 < 0.0 || t1 <= t0 {
        return Err(SpikeHikeError::InvalidTimeRange { t0, t1 });
    }
    Ok(())
}

fn checked_strike_accrual<T: Real>(strike: T, tau: f64) -> Result<T, SpikeHikeError> {
    if !is_finite_t(strike) {
        return Err(SpikeHikeError::NonFiniteInput("strike"));
    }
    let accrual = strike * tau;
    let gross = 1. + accrual.val();
    if !is_finite_t(accrual) {
        return Err(SpikeHikeError::NonFiniteInput("gross strike"));
    }
    if gross <= 0.0 {
        return Err(SpikeHikeError::NonPositiveGrossStrike {
            gross_strike: gross,
        });
    }
    Ok(accrual)
}

fn checked_optionlet<T: Real>(pv: T) -> Result<T, SpikeHikeError> {
    is_finite_t(pv)
        .then_some(pv)
        .ok_or(SpikeHikeError::MomentExplosion("optionlet price overflow"))
}

fn checked_curve_discount<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    t: f64,
) -> Result<T, SpikeHikeError> {
    let df = curve.discount_factor(t);
    if !is_finite_t(df) || df.val() <= 0.0 {
        return Err(SpikeHikeError::NonPositiveDiscount {
            time: t,
            discount: df.val(),
        });
    }
    Ok(df)
}

// ---------------------------------------------------------------------------
// Softmax Meeting-Probability & Hull--White Sigma Calibration with IFT AD
// ---------------------------------------------------------------------------

/// Short-end market quote used to calibrate central-bank meeting jump probabilities.
#[derive(Clone, Debug, PartialEq)]
pub enum MeetingCalibrationQuote<T: Real = f64> {
    OisForward {
        t0: f64,
        t1: f64,
        rate: T,
        weight: f64,
    },
    SofrFuture {
        t0: f64,
        t1: f64,
        rate: T,
        weight: f64,
    },
    OisDiscount {
        maturity: f64,
        discount: T,
        weight: f64,
    },
    CompoundedCaplet {
        t0: f64,
        t1: f64,
        strike: T,
        notional: T,
        is_cap: bool,
        price: T,
        weight: f64,
    },
}

impl<T: Real> MeetingCalibrationQuote<T> {
    fn validate(&self) -> Result<(), SpikeHikeError> {
        if !self.weight().is_finite() || self.weight() <= 0.0 {
            return Err(SpikeHikeError::InvalidParameter(
                "quote weight must be finite and > 0",
            ));
        }
        match *self {
            Self::OisForward { t0, t1, rate, .. } | Self::SofrFuture { t0, t1, rate, .. } => {
                validate_time_interval(t0, t1)?;
                if !is_finite_t(rate) {
                    return Err(SpikeHikeError::NonFiniteInput("quote rate"));
                }
            }
            Self::OisDiscount {
                maturity, discount, ..
            } => {
                if !maturity.is_finite() || maturity <= 0.0 {
                    return Err(SpikeHikeError::InvalidParameter(
                        "OIS discount maturity must be > 0",
                    ));
                }
                if !is_finite_t(discount) || discount.val() <= 0.0 {
                    return Err(SpikeHikeError::NonPositiveDiscount {
                        time: maturity,
                        discount: discount.val(),
                    });
                }
            }
            Self::CompoundedCaplet {
                t0,
                t1,
                strike,
                notional,
                price,
                ..
            } => {
                validate_time_interval(t0, t1)?;
                if !is_finite_t(strike) || !is_finite_t(notional) || !is_finite_t(price) {
                    return Err(SpikeHikeError::NonFiniteInput("caplet quote"));
                }
                checked_strike_accrual(strike.val(), t1 - t0)?;
            }
        }
        Ok(())
    }
    fn weight(&self) -> f64 {
        match *self {
            Self::OisForward { weight, .. }
            | Self::SofrFuture { weight, .. }
            | Self::OisDiscount { weight, .. }
            | Self::CompoundedCaplet { weight, .. } => weight,
        }
    }
    fn target_value(&self) -> T {
        match *self {
            Self::OisForward { rate, .. } | Self::SofrFuture { rate, .. } => rate,
            Self::OisDiscount { discount, .. } => discount,
            Self::CompoundedCaplet { price, .. } => price,
        }
    }
    fn has_deriv(&self) -> bool {
        match *self {
            Self::OisForward { rate, .. } | Self::SofrFuture { rate, .. } => {
                rate.has_nonzero_derivative_lanes()
            }
            Self::OisDiscount { discount, .. } => discount.has_nonzero_derivative_lanes(),
            Self::CompoundedCaplet {
                strike,
                notional,
                price,
                ..
            } => {
                strike.has_nonzero_derivative_lanes()
                    || notional.has_nonzero_derivative_lanes()
                    || price.has_nonzero_derivative_lanes()
            }
        }
    }
    fn eval_model(&self, model: &SpikeHikeModel<T>) -> Result<T, SpikeHikeError> {
        match *self {
            Self::OisForward { t0, t1, .. } => model.compounded_forward(t0, t1),
            Self::SofrFuture { t0, t1, .. } => model.sofr_futures_rate(t0, t1),
            Self::OisDiscount { maturity, .. } => model.discount(maturity),
            Self::CompoundedCaplet {
                t0,
                t1,
                strike,
                notional,
                is_cap,
                ..
            } => model.price_compounded_caplet(t0, t1, strike, notional, is_cap),
        }
    }
    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U + Copy) -> MeetingCalibrationQuote<U> {
        match *self {
            Self::OisForward {
                t0,
                t1,
                rate,
                weight,
            } => MeetingCalibrationQuote::OisForward {
                t0,
                t1,
                rate: f(rate),
                weight,
            },
            Self::SofrFuture {
                t0,
                t1,
                rate,
                weight,
            } => MeetingCalibrationQuote::SofrFuture {
                t0,
                t1,
                rate: f(rate),
                weight,
            },
            Self::OisDiscount {
                maturity,
                discount,
                weight,
            } => MeetingCalibrationQuote::OisDiscount {
                maturity,
                discount: f(discount),
                weight,
            },
            Self::CompoundedCaplet {
                t0,
                t1,
                strike,
                notional,
                is_cap,
                price,
                weight,
            } => MeetingCalibrationQuote::CompoundedCaplet {
                t0,
                t1,
                strike: f(strike),
                notional: f(notional),
                is_cap,
                price: f(price),
                weight,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeetingCalibrationConfig {
    pub l2_regularization: f64,
    pub entropy_regularization: f64,
    pub tol: f64,
    pub max_iter: usize,
    pub max_logit_step: f64,
}
impl Default for MeetingCalibrationConfig {
    fn default() -> Self {
        Self {
            l2_regularization: 0.0,
            entropy_regularization: 0.0,
            tol: 1e-12,
            max_iter: 120,
            max_logit_step: 6.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeetingCalibrationResult<T: Real = f64> {
    pub model: SpikeHikeModel<T>,
    pub logits: Vec<T>,
    pub residuals: Vec<T>,
    pub rmse: T,
    pub max_abs_error: f64,
    pub iterations: usize,
    pub sensitivity: IftSystemSensitivity,
}

struct SoftmaxMeetingLayout {
    // (model meeting index, first free logit)
    meetings: Vec<(usize, usize)>,
    p_dim: usize,
    weights: Vec<f64>,
    l2: f64,
    kl: f64,
}

impl SoftmaxMeetingLayout {
    fn new<T: Real>(
        model: &SpikeHikeModel<T>,
        quotes: &[MeetingCalibrationQuote<T>],
        cfg: &MeetingCalibrationConfig,
    ) -> Result<Self, SpikeHikeError> {
        let mut meetings = Vec::new();
        let mut p_dim = 0;
        for (idx, m) in model.meetings.iter().enumerate() {
            if m.outcomes.len() < 2 {
                continue;
            }
            if m.outcomes.iter().any(|&(p, _)| p.val() <= 0.0) {
                return Err(SpikeHikeError::InvalidProbabilityDistribution(
                    "softmax calibration requires prior p > 0",
                ));
            }
            meetings.push((idx, p_dim));
            p_dim += m.outcomes.len() - 1;
        }
        if p_dim == 0 {
            return Err(SpikeHikeError::InvalidParameter(
                "at least one multi-outcome meeting required",
            ));
        }
        // A common objective scale preserves the relative penalties and
        // avoids squaring the caller's possibly very large or small weights.
        let scale = quotes.iter().map(MeetingCalibrationQuote::weight).fold(
            cfg.l2_regularization.max(cfg.entropy_regularization).sqrt(),
            f64::max,
        );
        Ok(Self {
            meetings,
            p_dim,
            weights: quotes.iter().map(|q| q.weight() / scale).collect(),
            l2: cfg.l2_regularization / scale / scale,
            kl: cfg.entropy_regularization / scale / scale,
        })
    }

    fn build_model<T: Real>(&self, base: &SpikeHikeModel<T>, theta: &[T]) -> SpikeHikeModel<T> {
        let mut mdl = base.clone();
        for &(m_idx, off) in &self.meetings {
            let prior = &base.meetings[m_idx].outcomes;
            let k_m = prior.len();
            let ln_p0 = prior[0].0.ln();
            let mut logits = Vec::with_capacity(k_m);
            logits.push(T::zero());
            for j in 1..k_m {
                logits.push(prior[j].0.ln() - ln_p0 + theta[off + j - 1]);
            }
            mdl.meetings[m_idx].outcomes = softmax_probabilities(&logits)
                .into_iter()
                .zip(prior.iter().map(|&(_, h)| h))
                .collect();
        }
        mdl
    }

    fn eval_objective<T: Real>(
        &self,
        base: &SpikeHikeModel<T>,
        quotes: &[MeetingCalibrationQuote<T>],
        theta: &[T],
        mut record: impl FnMut(usize, T),
    ) -> Result<T, SpikeHikeError> {
        let mdl = self.build_model(base, theta);
        let mut obj = T::zero();
        for (i, q) in quotes.iter().enumerate() {
            let r = (q.eval_model(&mdl)? - q.target_value()) * self.weights[i];
            record(i, r);
            obj += r * r * 0.5;
        }
        if self.l2 > 0.0 {
            for &th in theta {
                obj += th * th * (0.5 * self.l2);
            }
        }
        if self.kl > 0.0 {
            for &(m_idx, _) in &self.meetings {
                let (pr, cu) = (
                    &base.meetings[m_idx].outcomes,
                    &mdl.meetings[m_idx].outcomes,
                );
                obj += (0..pr.len()).fold(T::zero(), |a, j| a + cu[j].0 * (cu[j].0 / pr[j].0).ln())
                    * self.kl;
            }
        }
        if !is_finite_t(obj) {
            return Err(SpikeHikeError::CalibrationFailed(
                "non-finite meeting objective".into(),
            ));
        }
        Ok(obj)
    }

    fn eval_optimality_gradient<T: Real>(
        &self,
        base: &SpikeHikeModel<T>,
        quotes: &[MeetingCalibrationQuote<T>],
        theta: &[T],
    ) -> Result<Vec<T>, SpikeHikeError> {
        let base_j1 = base.map_scalar(Jet1::constant);
        let quotes_j1: Vec<_> = quotes
            .iter()
            .map(|q| q.map_scalar(Jet1::constant))
            .collect();
        (0..self.p_dim)
            .map(|a| {
                let th_j1: Vec<_> = theta
                    .iter()
                    .enumerate()
                    .map(|(b, &v)| {
                        if b == a {
                            Jet1::variable(v)
                        } else {
                            Jet1::constant(v)
                        }
                    })
                    .collect();
                Ok(self
                    .eval_objective(&base_j1, &quotes_j1, &th_j1, |_, _| {})?
                    .dv)
            })
            .collect()
    }
}

fn dual2_pair_vec(th: &[f64], a: usize, b: Option<usize>) -> Vec<Dual2<2>> {
    th.iter()
        .enumerate()
        .map(|(i, &v)| {
            if i == a {
                Dual2::variable(v, 0)
            } else if b == Some(i) {
                Dual2::variable(v, 1)
            } else {
                Dual2::from_value(v)
            }
        })
        .collect()
}

/// Calibrates softmax meeting jump probabilities with optional L2 and KL
/// penalties. The implicit sensitivities solve the fitted price equations
/// for an exact square fit and the optimality equations otherwise.
pub fn calibrate_meeting_probabilities<T: Real>(
    base_model: &SpikeHikeModel<T>,
    quotes: &[MeetingCalibrationQuote<T>],
    cfg: &MeetingCalibrationConfig,
) -> Result<MeetingCalibrationResult<T>, SpikeHikeError> {
    TapeScope::rollback_on_err(|| {
        base_model.validate()?;
        if quotes.is_empty() {
            return Err(SpikeHikeError::InvalidParameter(
                "at least one quote required",
            ));
        }
        for q in quotes {
            q.validate()?;
        }
        if !cfg.l2_regularization.is_finite()
            || cfg.l2_regularization < 0.0
            || !cfg.entropy_regularization.is_finite()
            || cfg.entropy_regularization < 0.0
            || !cfg.tol.is_finite()
            || cfg.tol <= 0.0
            || cfg.max_iter == 0
            || !cfg.max_logit_step.is_finite()
            || cfg.max_logit_step <= 0.0
        {
            return Err(SpikeHikeError::InvalidParameter(
                "invalid MeetingCalibrationConfig",
            ));
        }

        let layout = SoftmaxMeetingLayout::new(base_model, quotes, cfg)?;
        let (p_dim, m_quotes) = (layout.p_dim, quotes.len());
        let unregularized = layout.l2 == 0. && layout.kl == 0.;
        if unregularized && m_quotes < p_dim {
            return Err(SpikeHikeError::IftLiftFailed(
                "fewer quotes than free meeting logits".into(),
            ));
        }
        let square = unregularized && m_quotes == p_dim;
        let base_f64 = base_model.map_scalar(|x| x.val());
        let quotes_f64: Vec<_> = quotes.iter().map(|q| q.map_scalar(|x| x.val())).collect();
        let base_d2 = base_model.map_scalar(|x| Dual2::<2>::from_value(x.val()));
        let quotes_d2: Vec<_> = quotes
            .iter()
            .map(|q| q.map_scalar(|x| Dual2::<2>::from_value(x.val())))
            .collect();

        type GradHessEval = (f64, DVector<f64>, DMatrix<f64>, Vec<f64>, DMatrix<f64>);
        let eval_gh = |th: &[f64]| -> Result<GradHessEval, SpikeHikeError> {
            let mut res0 = Vec::with_capacity(m_quotes);
            let obj0 = layout.eval_objective(&base_f64, &quotes_f64, th, |_, r| res0.push(r))?;
            let (mut g, mut h, mut j_res) = (
                DVector::<f64>::zeros(p_dim),
                DMatrix::<f64>::zeros(p_dim, p_dim),
                DMatrix::<f64>::zeros(m_quotes, p_dim),
            );
            for a in 0..p_dim {
                let th_a = dual2_pair_vec(th, a, None);
                let obj_a = layout.eval_objective(&base_d2, &quotes_d2, &th_a, |i, r| {
                    j_res[(i, a)] = r.d1[0];
                })?;
                g[a] = obj_a.d1[0];
                h[(a, a)] = obj_a.d2[0][0];
                for b in (a + 1)..p_dim {
                    let obj_ab = layout.eval_objective(
                        &base_d2,
                        &quotes_d2,
                        &dual2_pair_vec(th, a, Some(b)),
                        |_, _| {},
                    )?;
                    h[(a, b)] = obj_ab.d2[0][1];
                    h[(b, a)] = obj_ab.d2[0][1];
                }
            }
            Ok((obj0, g, h, res0, j_res))
        };

        // Measure stationarity in quote units. A tiny logit derivative
        // (e.g. from a strong prior) must not mask a material pricing error.
        let gradient_norm = |g: &DVector<f64>, j: &DMatrix<f64>| {
            let reg = (layout.l2 + layout.kl).sqrt();
            (0..p_dim)
                .map(|i| g[i].abs() / j.column(i).norm().max(reg).max(f64::MIN_POSITIVE))
                .fold(0., f64::max)
        };
        let target_scale = quotes_f64
            .iter()
            .enumerate()
            .map(|(i, q)| q.target_value().abs() * layout.weights[i])
            .fold(1., f64::max);
        let tolerance = cfg.tol.max(64. * f64::EPSILON * target_scale);
        let (mut theta_star, mut damping, mut iterations) = (vec![0.0; p_dim], 1e-6_f64, 0usize);
        for iter in 0..cfg.max_iter {
            iterations = iter + 1;
            let (obj0, g, h, _, j_res) = eval_gh(&theta_star)?;
            if gradient_norm(&g, &j_res) <= tolerance {
                break;
            }
            let gn_h = j_res.transpose() * &j_res;
            let diag: Vec<f64> = (0..p_dim)
                .map(|a| {
                    h[(a, a)]
                        .abs()
                        .max(gn_h[(a, a)].abs())
                        .max(f64::MIN_POSITIVE)
                })
                .collect();
            let mut accepted = false;
            for trial in 0..18 {
                let mut lhs = if trial < 6 { h.clone() } else { gn_h.clone() };
                let mu = if trial == 0 {
                    damping
                } else {
                    damping * 10.0_f64.powi(trial - 3)
                };
                for a in 0..p_dim {
                    lhs[(a, a)] += mu * diag[a];
                }
                let Some(step) = lhs.lu().solve(&(-&g)) else {
                    continue;
                };
                let step_norm = step.norm();
                if !step.iter().all(|v| v.is_finite()) || step_norm == 0.0 {
                    continue;
                }
                let dir = step * (cfg.max_logit_step / step_norm).min(1.0);
                let dd = g.dot(&dir);
                if dd >= 0.0 {
                    continue;
                }
                let mut alpha = 1.0;
                for _ in 0..10 {
                    let cand: Vec<f64> =
                        (0..p_dim).map(|a| theta_star[a] + alpha * dir[a]).collect();
                    if let Ok(oc) = layout.eval_objective(&base_f64, &quotes_f64, &cand, |_, _| {})
                        && oc <= obj0 + 1e-4 * alpha * dd
                    {
                        theta_star = cand;
                        damping = (damping * 0.3).max(1e-12);
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if accepted {
                    break;
                }
            }
            if !accepted {
                break;
            }
        }

        // A rounded objective may stop decreasing before its gradient
        // vanishes. Refine the same equations that will be lifted by IFT.
        let error = |(_, g, _, r, j): &GradHessEval| {
            if square {
                r.iter().map(|r| r.abs()).fold(0., f64::max)
            } else {
                gradient_norm(g, j)
            }
        };
        let mut current = eval_gh(&theta_star)?;
        for _ in 0..3 {
            let norm = error(&current);
            if norm <= 1e-14 * target_scale {
                break;
            }
            let (obj, g, h, r, j) = &current;
            let step = if square {
                j.clone().lu().solve(&DVector::from_column_slice(r))
            } else {
                h.clone().cholesky().map(|chol| chol.solve(g))
            };
            let Some(delta) = step else { break };
            if !delta.iter().all(|v| v.is_finite()) || delta.norm() > 1. {
                break;
            }
            let cand: Vec<_> = (0..p_dim).map(|a| theta_star[a] - delta[a]).collect();
            let Ok(next) = eval_gh(&cand) else { break };
            let roundoff = 256. * f64::EPSILON * target_scale * obj.sqrt();
            if error(&next) >= norm || (!square && next.0 > obj + roundoff) {
                break;
            }
            theta_star = cand;
            current = next;
        }
        let (_, g_fin, h_opt, res_fin, j_fin) = current;
        let g_inf = gradient_norm(&g_fin, &j_fin);
        if !g_inf.is_finite() || g_inf > tolerance {
            return Err(SpikeHikeError::CalibrationFailed(format!(
                "did not reach stationarity (scaled gradient={g_inf:.3e})"
            )));
        }
        // The result exposes IFT sensitivities even to a passive caller.
        let use_sq = square && res_fin.iter().all(|r| r.abs() <= tolerance);
        let inv = svd_guarded_inverse(if use_sq { &j_fin } else { &h_opt })?;
        if !use_sq && h_opt.clone().cholesky().is_none() {
            return Err(SpikeHikeError::CalibrationFailed(
                "meeting fit is not a local minimum".into(),
            ));
        }

        let (mut h_eq, mut jq_eq) = (vec![0.0; p_dim * p_dim], vec![0.0; p_dim * m_quotes]);
        if use_sq {
            for i in 0..p_dim {
                let s_i = (0..p_dim)
                    .map(|b| j_fin[(i, b)].abs())
                    .fold(0.0_f64, f64::max)
                    .max(1e-30);
                for b in 0..p_dim {
                    h_eq[i * p_dim + b] = j_fin[(i, b)] / s_i;
                }
                jq_eq[i * m_quotes + i] = -layout.weights[i] / s_i;
            }
        } else {
            for a in 0..p_dim {
                let sa = h_opt[(a, a)].abs().sqrt().max(1e-30);
                for b in 0..p_dim {
                    h_eq[a * p_dim + b] = h_opt[(a, b)] / sa;
                }
                for i in 0..m_quotes {
                    jq_eq[a * m_quotes + i] = -layout.weights[i] * j_fin[(i, a)] / sa;
                }
            }
        }
        let sensitivity =
            IftSystemSensitivity::from_matrices(&h_eq, p_dim, p_dim, &jq_eq, m_quotes);

        let any_deriv = base_model.has_nonzero_derivative_lanes()
            || quotes.iter().any(MeetingCalibrationQuote::has_deriv);

        let mut theta_t: Vec<T> = theta_star.iter().map(|&v| T::from_f64(v)).collect();
        if any_deriv {
            for _ in 0..T::derivative_order() {
                let rhs: Vec<T> = if use_sq {
                    let mdl_t = layout.build_model(base_model, &theta_t);
                    quotes
                        .iter()
                        .enumerate()
                        .map(|(i, q)| {
                            Ok((q.eval_model(&mdl_t)? - q.target_value()) * layout.weights[i])
                        })
                        .collect::<Result<_, _>>()?
                } else {
                    layout.eval_optimality_gradient(base_model, quotes, &theta_t)?
                };
                for a in 0..p_dim {
                    let corr = (0..p_dim).fold(T::zero(), |acc, b| {
                        let c = inv[(a, b)];
                        if c != 0.0 {
                            acc + (rhs[b] - rhs[b].val()) * c
                        } else {
                            acc
                        }
                    });
                    theta_t[a] -= corr;
                }
            }
        }
        if theta_t.iter().any(|v| !is_finite_t(*v)) {
            return Err(SpikeHikeError::IftLiftFailed(
                "non-finite lifted meeting logit".into(),
            ));
        }

        let final_model = layout.build_model(base_model, &theta_t);
        let (mut residuals, mut sq_err, mut max_abs_error) =
            (Vec::with_capacity(m_quotes), T::zero(), 0.0_f64);
        for q in quotes {
            let err = q.eval_model(&final_model)? - q.target_value();
            max_abs_error = max_abs_error.max(err.val().abs());
            sq_err += err * err;
            residuals.push(err * q.weight());
        }
        Ok(MeetingCalibrationResult {
            model: final_model,
            logits: theta_t,
            residuals,
            rmse: (sq_err / m_quotes as f64).sqrt(),
            max_abs_error,
            iterations,
            sensitivity,
        })
    })
}

/// Caplet/floorlet quote used to calibrate Hull--White diffusion volatility `sigma`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapletCalibrationQuote<T: Real = f64> {
    pub t0: f64,
    pub t1: f64,
    pub strike: T,
    pub notional: T,
    pub is_cap: bool,
    pub market_price: T,
    pub weight: f64,
}
impl<T: Real> CapletCalibrationQuote<T> {
    fn validate(&self) -> Result<(), SpikeHikeError> {
        validate_time_interval(self.t0, self.t1)?;
        if !is_finite_t(self.strike)
            || !is_finite_t(self.notional)
            || !is_finite_t(self.market_price)
        {
            return Err(SpikeHikeError::NonFiniteInput("caplet quote"));
        }
        if self.notional.val() <= 0.0 || !self.weight.is_finite() || self.weight <= 0.0 {
            return Err(SpikeHikeError::InvalidParameter(
                "caplet notional and weight must be > 0",
            ));
        }
        if self.market_price.val() < 0. {
            return Err(SpikeHikeError::CalibrationFailed(
                "negative caplet premium".into(),
            ));
        }
        checked_strike_accrual(self.strike.val(), self.t1 - self.t0)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SigmaCalibrationConfig {
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub tol: f64,
    pub max_iter: usize,
}
impl Default for SigmaCalibrationConfig {
    fn default() -> Self {
        Self {
            sigma_min: 1e-6,
            sigma_max: 0.50,
            tol: 1e-12,
            max_iter: 100,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SigmaCalibrationResult<T: Real = f64> {
    pub sigma: T,
    pub model: SpikeHikeModel<T>,
    pub residuals: Vec<T>,
    pub rmse: T,
    pub max_abs_error: f64,
    /// Brent steps after the initial bracket for a single quote,
    /// or iterations of the selected strip optimizer.
    pub iterations: usize,
}

/// Calibrates Hull--White `sigma` of a curve-fitted [`SpikeHikeModel`] to backward-looking
/// compounded caplet/floorlet quotes with exact `<T: Real>` IFT AD (`Dual`, `Dual2`, `TapeVar`).
pub fn calibrate_sigma_to_caplets<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base_model: &SpikeHikeModel<T>,
    curve: &C,
    quotes: &[CapletCalibrationQuote<T>],
    cfg: &SigmaCalibrationConfig,
) -> Result<SigmaCalibrationResult<T>, SpikeHikeError> {
    TapeScope::rollback_on_err(|| {
        base_model.validate()?;
        if quotes.is_empty() {
            return Err(SpikeHikeError::InvalidParameter(
                "at least one caplet quote required",
            ));
        }
        for q in quotes {
            q.validate()?;
        }
        if !cfg.sigma_min.is_finite()
            || !cfg.sigma_max.is_finite()
            || cfg.sigma_min <= 0.0
            || cfg.sigma_max <= cfg.sigma_min
            || !cfg.tol.is_finite()
            || cfg.tol <= 0.0
            || cfg.max_iter == 0
        {
            return Err(SpikeHikeError::InvalidParameter(
                "invalid SigmaCalibrationConfig",
            ));
        }

        let base_f64 = base_model.map_scalar(|x| x.val());
        let primal_curve = MappedCurve::new(curve, |x: T| x.val());
        let base_d2 = base_model.map_scalar(|x| Dual2::<1>::from_value(x.val()));
        let d2_curve = MappedCurve::new(curve, |x: T| Dual2::<1>::from_value(x.val()));
        let single = quotes.len() == 1;

        #[derive(Clone, Copy)]
        struct StripEval {
            obj: Dual2<1>,
            all_le: bool,
            any_lt: bool,
            all_ge: bool,
            any_gt: bool,
            gn_curv: f64,
        }

        // A common weight factor leaves the optimum and its derivatives
        // unchanged. Remove it before the squared objective and live IFT pass.
        let weight_scale = quotes.iter().map(|q| q.weight).fold(0., f64::max);
        let max_scale_sq = quotes
            .iter()
            .map(|q| {
                let wn = (q.weight / weight_scale) * q.notional.val();
                wn * wn
            })
            .fold(0.0_f64, f64::max);
        let curv_floor = 1e-24 * max_scale_sq;

        let strip_trial = |sig: f64| -> Result<StripEval, SpikeHikeError> {
            let mut m = base_d2.clone();
            m.sigma = Dual2::variable(sig, 0);
            let (mut obj, mut all_le, mut any_lt, mut all_ge, mut any_gt, mut gn_curv) =
                (Dual2::<1>::zero(), true, false, true, false, 0.0_f64);
            for q in quotes {
                let pv = m.price_compounded_caplet_fitted(
                    &d2_curve,
                    q.t0,
                    q.t1,
                    Dual2::from_value(q.strike.val()),
                    Dual2::from_value(q.notional.val()),
                    q.is_cap,
                )?;
                let mkt = q.market_price.val();
                let pv_v = pv.val;
                let px_tol = 1e-15 * pv_v.abs().max(mkt.abs());
                if mkt > pv_v + px_tol {
                    all_le = false;
                    any_gt = true;
                }
                if mkt < pv_v - px_tol {
                    any_lt = true;
                    all_ge = false;
                }
                let weight = q.weight / weight_scale;
                let r = (pv - Dual2::from_value(mkt)) * weight;
                obj += r * r * 0.5;
                let w_vega = weight * pv.d1[0];
                gn_curv += w_vega * w_vega;
            }
            Ok(StripEval {
                obj,
                all_le,
                any_lt,
                all_ge,
                any_gt,
                gn_curv,
            })
        };

        // The mapped curve may read from the caller’s active tape before
        // converting a level to a detached scalar.
        let eval_strip_d2 = |sig| TapeScope::probe(|| strip_trial(sig));
        let eval_single_d2 = |sig: f64| -> Result<Dual2<1>, SpikeHikeError> {
            let mut m = base_d2.clone();
            m.sigma = Dual2::variable(sig, 0);
            let q = &quotes[0];
            Ok(m.price_compounded_caplet_fitted(
                &d2_curve,
                q.t0,
                q.t1,
                Dual2::from_value(q.strike.val()),
                Dual2::from_value(q.notional.val()),
                q.is_cap,
            )? - Dual2::from_value(q.market_price.val()))
        };

        let (sigma_star, iterations, h_opt_strip) = if single {
            let q = &quotes[0];
            let mut evaluations = 0usize;
            let eval_f64 = |sig: f64| -> Result<f64, SpikeHikeError> {
                evaluations += 1;
                let mut m = base_f64.clone();
                m.sigma = sig;
                Ok(m.price_compounded_caplet_fitted(
                    &primal_curve,
                    q.t0,
                    q.t1,
                    q.strike.val(),
                    q.notional.val(),
                    q.is_cap,
                )? - q.market_price.val())
            };
            let sol = try_brent_solve(
                eval_f64,
                cfg.sigma_min,
                cfg.sigma_max,
                cfg.tol,
                cfg.max_iter,
                |e| {
                    SpikeHikeError::CalibrationFailed(match e {
                        MathError::NotBracketed => {
                            "target caplet price not bracketed on [sigma_min, sigma_max]".into()
                        }
                        _ => format!("sigma Brent solve failed: {e}"),
                    })
                },
            )?;
            (sol, evaluations.saturating_sub(2), 0.0)
        } else {
            let ev_min = eval_strip_d2(cfg.sigma_min)?;
            let ev_max = eval_strip_d2(cfg.sigma_max)?;
            if !ev_min.obj.val.is_finite() || !ev_max.obj.val.is_finite() {
                return Err(SpikeHikeError::CalibrationFailed(
                    "non-finite sigma calibration endpoint objective".into(),
                ));
            }
            if (ev_min.all_le && (ev_min.any_lt || ev_min.gn_curv <= curv_floor))
                || (ev_max.all_ge && (ev_max.any_gt || ev_max.gn_curv <= curv_floor))
            {
                return Err(SpikeHikeError::CalibrationFailed(
                    "caplet quotes lie outside [sigma_min, sigma_max] attainable price bounds"
                        .into(),
                ));
            }

            let span = cfg.sigma_max - cfg.sigma_min;
            let solve_bracket = |a: f64,
                                 e_a: StripEval,
                                 b: f64,
                                 e_b: StripEval|
             -> Result<(f64, StripEval, usize), SpikeHikeError> {
                let (mut lo, mut hi) = (a, b);
                let (g_lo, g_hi) = (e_a.obj.d1[0], e_b.obj.d1[0]);
                let mut s = 0.5 * (lo + hi);
                if (g_hi - g_lo).is_finite() && (g_hi - g_lo) > 0.0 {
                    let sec = lo - g_lo * (hi - lo) / (g_hi - g_lo);
                    if sec > lo + 0.05 * (hi - lo) && sec < hi - 0.05 * (hi - lo) {
                        s = sec;
                    }
                }
                let mut dx_old = hi - lo;
                let mut dx = dx_old;
                let mut best = if e_a.obj.val <= e_b.obj.val {
                    (lo, e_a)
                } else {
                    (hi, e_b)
                };
                let mut iters = 0usize;
                for it in 0..cfg.max_iter {
                    iters = it + 1;
                    let ev = eval_strip_d2(s)?;
                    let g = ev.obj.d1[0];
                    let h = ev.obj.d2[0][0];
                    if ev.obj.val.is_finite()
                        && (ev.obj.val < best.1.obj.val
                            || (ev.obj.val == best.1.obj.val && g.abs() < best.1.obj.d1[0].abs()))
                    {
                        best = (s, ev);
                    }
                    if !g.is_finite() || !h.is_finite() {
                        dx_old = dx;
                        dx = 0.5 * (hi - lo);
                        s = lo + dx;
                        continue;
                    }
                    let curv_scale = h.abs().max(ev.gn_curv);
                    if curv_scale > curv_floor && g.abs() <= cfg.tol * curv_scale * (1.0 + s) {
                        return Ok((s, ev, iters));
                    }
                    if g < 0.0 {
                        lo = s;
                    } else if g > 0.0 {
                        hi = s;
                    } else if ev.gn_curv > curv_floor {
                        return Ok((s, ev, iters));
                    } else {
                        lo = s;
                    }
                    if hi - lo <= 4.0 * f64::EPSILON * (1.0 + s) {
                        let mid = 0.5 * (lo + hi);
                        let ev_mid = eval_strip_d2(mid)?;
                        return Ok((mid, ev_mid, iters));
                    }
                    let newton_ok = h > curv_floor
                        && ((s - hi) * h - g) * ((s - lo) * h - g) < 0.0
                        && (2.0 * g).abs() <= (dx_old * h).abs();
                    if newton_ok {
                        dx_old = dx;
                        dx = g / h;
                        let cand = s - dx;
                        if cand > lo && cand < hi && cand != s {
                            s = cand;
                            continue;
                        }
                    }
                    dx_old = dx;
                    dx = 0.5 * (hi - lo);
                    s = lo + dx;
                }
                Ok((best.0, best.1, iters))
            };

            let damped_newton = |s0: f64,
                                 e0: StripEval|
             -> Result<(f64, StripEval, usize), SpikeHikeError> {
                let (mut sig, mut ev, mut iters) = (s0, e0, 0usize);
                for it in 0..cfg.max_iter {
                    iters = it + 1;
                    let g = ev.obj.d1[0];
                    let h = ev.obj.d2[0][0];
                    if !ev.obj.val.is_finite() || !g.is_finite() || !h.is_finite() {
                        break;
                    }
                    let curv_scale = h.abs().max(ev.gn_curv);
                    if curv_scale > curv_floor && g.abs() <= cfg.tol * curv_scale * (1.0 + sig) {
                        break;
                    }
                    let denom = if h > 1e-6 * ev.gn_curv.max(curv_floor) && h > curv_floor {
                        h
                    } else if ev.gn_curv > curv_floor {
                        ev.gn_curv
                    } else {
                        0.0
                    };
                    let raw_step = if denom > 0.0 {
                        -g / denom
                    } else if g != 0.0 {
                        -g.signum() * (0.25 * sig).max(1e-4 * span)
                    } else {
                        break;
                    };
                    let step = raw_step.clamp(-span, span);
                    let (mut alpha, mut acc, mut moved) = (1.0, false, 0.0);
                    for _ in 0..45 {
                        let cand = (sig + alpha * step).clamp(cfg.sigma_min, cfg.sigma_max);
                        let disp = cand - sig;
                        let dir_deriv = g * disp;
                        if cand != sig
                            && dir_deriv < 0.0
                            && let Ok(oc) = eval_strip_d2(cand)
                            && oc.obj.val.is_finite()
                        {
                            if g * oc.obj.d1[0] < 0.0 {
                                let (lo_b, e_lo_b, hi_b, e_hi_b) = if cand < sig {
                                    (cand, oc, sig, ev)
                                } else {
                                    (sig, ev, cand, oc)
                                };
                                if e_lo_b.obj.d1[0] < 0.0 && e_hi_b.obj.d1[0] > 0.0 {
                                    let (sb, eb, bi) = solve_bracket(lo_b, e_lo_b, hi_b, e_hi_b)?;
                                    return Ok((sb, eb, iters + bi));
                                }
                            }
                            if ev.gn_curv > curv_floor && oc.gn_curv <= curv_floor {
                                alpha *= 0.5;
                                continue;
                            }
                            let armijo_ok = oc.obj.val <= ev.obj.val + 1e-4 * dir_deriv;
                            let grad_polish_ok = oc.obj.val
                                <= ev.obj.val * (1.0 + 4.0 * f64::EPSILON)
                                && oc.obj.d1[0].abs() < 0.5 * g.abs();
                            if armijo_ok || grad_polish_ok {
                                moved = disp.abs();
                                sig = cand;
                                ev = oc;
                                acc = true;
                                break;
                            }
                        }
                        alpha *= 0.5;
                    }
                    if !acc || moved <= cfg.tol * (1.0 + sig) {
                        break;
                    }
                }
                Ok((sig, ev, iters))
            };

            // Deterministic log + linear multi-start grid across [sigma_min, sigma_max].
            const N_LOG: usize = 12;
            const N_LIN: usize = 5;
            let mut grid_sig = Vec::with_capacity(N_LOG + N_LIN + 3);
            grid_sig.push(cfg.sigma_min);
            grid_sig.push(cfg.sigma_max);
            grid_sig.push(base_model.sigma.val().clamp(cfg.sigma_min, cfg.sigma_max));
            let ratio = cfg.sigma_max / cfg.sigma_min;
            for k in 1..=N_LOG {
                grid_sig.push(cfg.sigma_min * ratio.powf(k as f64 / (N_LOG + 1) as f64));
            }
            for k in 1..=N_LIN {
                grid_sig.push(cfg.sigma_min + span * (k as f64 / (N_LIN + 1) as f64));
            }
            grid_sig.sort_by(f64::total_cmp);
            let mut unique_sig = Vec::with_capacity(grid_sig.len());
            for s in grid_sig {
                if unique_sig
                    .last()
                    .is_none_or(|&prev: &f64| (s - prev) > 1e-12 * (1.0 + prev))
                {
                    unique_sig.push(s);
                }
            }
            if let Some(first) = unique_sig.first_mut() {
                *first = cfg.sigma_min;
            }
            if unique_sig.len() == 1 {
                unique_sig.push(cfg.sigma_max);
            } else if let Some(last) = unique_sig.last_mut() {
                *last = cfg.sigma_max;
            }

            let mut grid = Vec::with_capacity(unique_sig.len());
            for (idx, &s) in unique_sig.iter().enumerate() {
                let ev = if idx == 0 {
                    ev_min
                } else if idx + 1 == unique_sig.len() {
                    ev_max
                } else {
                    eval_strip_d2(s)?
                };
                grid.push((s, ev));
            }

            let mut candidates: Vec<(f64, StripEval, usize)> = Vec::new();
            for w in grid.windows(2) {
                let ((s_a, e_a), (s_b, e_b)) = (w[0], w[1]);
                if e_a.obj.d1[0] < 0.0 && e_b.obj.d1[0] > 0.0 {
                    candidates.push(solve_bracket(s_a, e_a, s_b, e_b)?);
                } else if e_a.gn_curv <= curv_floor
                    && e_b.gn_curv > curv_floor
                    && e_b.obj.d1[0] > 0.0
                {
                    let (mut lo_p, mut hi_p, mut e_hi_p) = (s_a, s_b, e_b);
                    for probe_it in 1..=24 {
                        let mid = 0.5 * (lo_p + hi_p);
                        if mid <= lo_p || mid >= hi_p {
                            break;
                        }
                        let e_mid = eval_strip_d2(mid)?;
                        if e_mid.obj.d1[0] < 0.0 {
                            let (sb, eb, bi) = solve_bracket(mid, e_mid, hi_p, e_hi_p)?;
                            candidates.push((sb, eb, probe_it + bi));
                            break;
                        } else if e_mid.gn_curv <= curv_floor {
                            lo_p = mid;
                        } else if e_mid.obj.d1[0] == 0.0 {
                            candidates.push((mid, e_mid, probe_it));
                            break;
                        } else {
                            hi_p = mid;
                            e_hi_p = e_mid;
                        }
                    }
                }
            }

            if let Some(&(s_best, e_best)) = grid
                .iter()
                .filter(|(_, e)| e.obj.val.is_finite() && e.gn_curv > curv_floor)
                .min_by(|(_, a), (_, b)| {
                    a.obj
                        .val
                        .total_cmp(&b.obj.val)
                        .then_with(|| b.gn_curv.total_cmp(&a.gn_curv))
                })
            {
                candidates.push(damped_newton(s_best, e_best)?);
            }

            let (sig, ev_fin, iters) = candidates
                .iter()
                .copied()
                .filter(|(_, e, _)| {
                    e.obj.val.is_finite() && e.gn_curv > curv_floor && e.obj.d2[0][0] > curv_floor
                })
                .min_by(|(_, a, _), (_, b, _)| {
                    a.obj
                        .val
                        .total_cmp(&b.obj.val)
                        .then_with(|| a.obj.d1[0].abs().total_cmp(&b.obj.d1[0].abs()))
                })
                .or_else(|| {
                    candidates
                        .into_iter()
                        .filter(|(_, e, _)| e.obj.val.is_finite())
                        .min_by(|(_, a, _), (_, b, _)| a.obj.val.total_cmp(&b.obj.val))
                })
                .unwrap_or((cfg.sigma_min, ev_min, 1));

            let obj_fin = ev_fin.obj;
            let gn_curv = ev_fin.gn_curv;
            if !obj_fin.val.is_finite()
                || !obj_fin.d1[0].is_finite()
                || !obj_fin.d2[0][0].is_finite()
                || !gn_curv.is_finite()
            {
                return Err(SpikeHikeError::CalibrationFailed(
                    "non-finite sigma calibration objective".into(),
                ));
            }
            if gn_curv <= curv_floor {
                return Err(SpikeHikeError::CalibrationFailed(format!(
                    "sigma calibration has degenerate zero-vega curvature (sigma={sig:.6e}, gn_curv={gn_curv:.3e})"
                )));
            }
            if obj_fin.d2[0][0] <= curv_floor {
                return Err(SpikeHikeError::CalibrationFailed(format!(
                    "sigma calibration did not reach positive-curvature minimum (sigma={sig:.6e}, hess={:.3e})",
                    obj_fin.d2[0][0]
                )));
            }
            let curv_scale = obj_fin.d2[0][0].abs().max(gn_curv);
            let bound_tol = cfg.tol.clamp(1e-12, 1e-8) * (1.0 + cfg.sigma_max);
            let stat_tol = cfg.tol.sqrt().min(1e-6).max(cfg.tol) * curv_scale * (1.0 + sig);
            let boundary_clamp_tol =
                cfg.tol.sqrt().min(1e-8).max(cfg.tol) * curv_scale * (1.0 + sig);
            let at_min = sig <= cfg.sigma_min + bound_tol;
            let at_max = sig >= cfg.sigma_max - bound_tol;
            let exact_match = ev_fin.all_le && ev_fin.all_ge;
            if (at_min && !exact_match && obj_fin.d1[0] > boundary_clamp_tol)
                || (at_max && !exact_match && obj_fin.d1[0] < -boundary_clamp_tol)
            {
                return Err(SpikeHikeError::CalibrationFailed(format!(
                    "sigma calibration clamped at boundary without stationary point (sigma={sig:.6e}, grad={:.3e})",
                    obj_fin.d1[0]
                )));
            }
            if obj_fin.d1[0].abs() > stat_tol {
                return Err(SpikeHikeError::CalibrationFailed(format!(
                    "sigma calibration did not reach stationary minimum (sigma={sig:.6e}, grad={:.3e}, hess={:.3e})",
                    obj_fin.d1[0], obj_fin.d2[0][0]
                )));
            }
            if !at_min && obj_fin.val >= ev_min.obj.val {
                let min_curv = ev_min.obj.d2[0][0].abs().max(ev_min.gn_curv);
                let descending_at_min = obj_fin.val == ev_min.obj.val
                    && ev_min.obj.d1[0] < -cfg.tol * min_curv * (1.0 + cfg.sigma_min);
                if !descending_at_min {
                    return Err(SpikeHikeError::CalibrationFailed(format!(
                        "sigma calibration stalled on flat plateau without improving lower bound (sigma={sig:.6e}, obj={:.3e}, obj_min={:.3e})",
                        obj_fin.val, ev_min.obj.val
                    )));
                }
            }
            if !at_max && obj_fin.val >= ev_max.obj.val {
                let max_curv = ev_max.obj.d2[0][0].abs().max(ev_max.gn_curv);
                let ascending_at_max = obj_fin.val == ev_max.obj.val
                    && ev_max.obj.d1[0] > cfg.tol * max_curv * (1.0 + cfg.sigma_max);
                if !ascending_at_max {
                    return Err(SpikeHikeError::CalibrationFailed(format!(
                        "sigma calibration stalled on flat plateau without improving upper bound (sigma={sig:.6e}, obj={:.3e}, obj_max={:.3e})",
                        obj_fin.val, ev_max.obj.val
                    )));
                }
            }
            (sig, iters, obj_fin.d2[0][0])
        };

        let sigma_t = if single {
            let q = &quotes[0];
            let vega = TapeScope::probe(|| eval_single_d2(sigma_star))?.d1[0];
            let mut model = base_model.clone();
            try_ift_lift_1d_fallible(
                sigma_star,
                vega,
                |s| {
                    model.sigma = s;
                    Ok(model.price_compounded_caplet_fitted(
                        curve, q.t0, q.t1, q.strike, q.notional, q.is_cap,
                    )? - q.market_price)
                },
                |e| SpikeHikeError::IftLiftFailed(format!("sigma 1D IFT lift: {e}")),
            )?
        } else {
            let curve_j1 = MappedCurve::new(curve, Jet1::constant);
            let h_opt = h_opt_strip;
            if !h_opt.is_finite() || h_opt.abs() <= curv_floor {
                return Err(SpikeHikeError::IftLiftFailed(
                    "singular Hessian in sigma calibration".into(),
                ));
            }
            let mut sig_t = T::from_f64(sigma_star);
            for _ in 0..T::derivative_order() {
                let mut m_j1 = base_model.map_scalar(Jet1::constant);
                m_j1.sigma = Jet1::variable(sig_t);
                let mut g_t = T::zero();
                for q in quotes {
                    let pv = m_j1.price_compounded_caplet_fitted(
                        &curve_j1,
                        q.t0,
                        q.t1,
                        Jet1::constant(q.strike),
                        Jet1::constant(q.notional),
                        q.is_cap,
                    )?;
                    let weight = q.weight / weight_scale;
                    g_t += ((pv.v - q.market_price) * weight) * (pv.dv * weight);
                }
                sig_t -= (g_t - g_t.val()) / h_opt;
            }
            sig_t
        };

        let mut final_model = base_model.clone();
        final_model.sigma = sigma_t;
        let (mut residuals, mut sq_err, mut max_abs_error) =
            (Vec::with_capacity(quotes.len()), T::zero(), 0.0_f64);
        for q in quotes {
            let err = final_model.price_compounded_caplet_fitted(
                curve, q.t0, q.t1, q.strike, q.notional, q.is_cap,
            )? - q.market_price;
            max_abs_error = max_abs_error.max(err.val().abs());
            sq_err += err * err;
            residuals.push(err * q.weight);
        }
        Ok(SigmaCalibrationResult {
            sigma: sigma_t,
            model: final_model,
            residuals,
            rmse: (sq_err / quotes.len() as f64).sqrt(),
            max_abs_error,
            iterations,
        })
    })
}

// ---------------------------------------------------------------------------
// Independent Continuous-Time Philox Monte Carlo Verification Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpikeHikeMcConfig {
    /// Path count, rounded up to a complete pair when antithetic sampling is enabled.
    pub num_paths: usize,
    pub seed: u64,
    pub antithetic_gaussian: bool,
}
impl Default for SpikeHikeMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 200_000,
            seed: 42,
            antithetic_gaussian: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpikeHikeMcQuery {
    pub t0: f64,
    pub t1: f64,
    pub strikes: Vec<f64>,
    pub notional: f64,
    pub cf_u_values: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct McEstimate {
    pub mean: f64,
    /// Sample standard error across paths or pair means. Zero for a single observation.
    pub std_err: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpikeHikeMcResult {
    pub discount_t1: McEstimate,
    pub sofr_futures_rate: McEstimate,
    pub caplet_prices: Vec<McEstimate>,
    pub floorlet_prices: Vec<McEstimate>,
    pub q_char_func_re: Vec<McEstimate>,
    pub q_char_func_im: Vec<McEstimate>,
    pub t1_char_func_re: Vec<McEstimate>,
    pub t1_char_func_im: Vec<McEstimate>,
}

#[derive(Clone, Copy, Default)]
struct McSamples {
    first: f64,
    moments: MonteCarloMoments,
}
impl McSamples {
    fn finish(self) -> Result<McEstimate, SpikeHikeError> {
        let (mean, std_err) = if self.moments.count() == 1 {
            self.moments.sample_mean().map(|mean| (mean, 0.0))
        } else {
            self.moments.estimate()
        }
        .map_err(|_| SpikeHikeError::MomentExplosion("MC estimate overflow"))?;
        Ok(McEstimate { mean, std_err })
    }
}

pub fn simulate_spike_hike_mc(
    model: &SpikeHikeModel<f64>,
    query: &SpikeHikeMcQuery,
    cfg: &SpikeHikeMcConfig,
) -> Result<SpikeHikeMcResult, SpikeHikeError> {
    model.validate()?;
    let interval = model.unshifted_accrual(query.t0, query.t1)?;
    simulate_mc_core(
        model,
        query,
        cfg,
        model.base_rate * query.t0,
        interval.phi,
        interval.p1,
    )
}

pub fn simulate_spike_hike_mc_fitted<C: YieldTermStructure<f64> + ?Sized>(
    model: &SpikeHikeModel<f64>,
    curve: &C,
    query: &SpikeHikeMcQuery,
    cfg: &SpikeHikeMcConfig,
) -> Result<SpikeHikeMcResult, SpikeHikeError> {
    model.validate()?;
    let interval = model.fitted_accrual(curve, query.t0, query.t1)?;
    simulate_mc_core(
        model,
        query,
        cfg,
        model.integrated_drift_phi(curve, query.t0)?,
        interval.phi,
        interval.p1,
    )
}

fn simulate_mc_core(
    model: &SpikeHikeModel<f64>,
    query: &SpikeHikeMcQuery,
    cfg: &SpikeHikeMcConfig,
    phi_0: f64,
    phi_01: f64,
    p1_exact: f64,
) -> Result<SpikeHikeMcResult, SpikeHikeError> {
    if cfg.num_paths == 0 {
        return Err(SpikeHikeError::InvalidParameter("MC num_paths must be > 0"));
    }
    if !query.notional.is_finite() || query.cf_u_values.iter().any(|u| !u.is_finite()) {
        return Err(SpikeHikeError::NonFiniteInput("MC notional or cf_u_values"));
    }
    let tau = query.t1 - query.t0;
    let accruals: Vec<f64> = query
        .strikes
        .iter()
        .map(|&k| checked_strike_accrual(k, tau))
        .collect::<Result<_, _>>()?;

    let rng = PhiloxRng::new(cfg.seed);
    let (t0, t1, kappa, sig2) = (query.t0, query.t1, model.kappa, model.sigma * model.sigma);
    let l11 = (sig2 * t0 * decay_integral_ratio(2.0 * kappa * t0)).sqrt();
    let var_i0 = sig2 * t0.powi(3) * integrated_decay_square(kappa * t0);
    let b0 = t0 * decay_integral_ratio(kappa * t0);
    let l21 = if l11 > 1e-18 {
        0.5 * sig2 * b0 * b0 / l11
    } else {
        0.0
    };
    let l22 = (var_i0 - l21 * l21).max(0.0).sqrt();
    let b_tau = tau * decay_integral_ratio(kappa * tau);
    let std_iz = (sig2 * tau.powi(3) * integrated_decay_square(kappa * tau))
        .max(0.0)
        .sqrt();

    type ActiveMeetingCdf = (f64, f64, Vec<(f64, f64)>);
    let active_meetings: Vec<ActiveMeetingCdf> = model
        .meetings
        .iter()
        .filter(|m| m.time < t1)
        .map(|m| {
            let mut acc = 0.0;
            let mut cdf: Vec<_> = m
                .outcomes
                .iter()
                .map(|&(p, h)| {
                    acc += p;
                    (acc, h)
                })
                .collect();
            if let Some(last) = cdf.last_mut() {
                last.0 = 1.0;
            }
            (m.discount_weight(t1), m.accrual_weight(t0, t1), cdf)
        })
        .collect();

    let simulate_single = |path_id: u64, sign_z: f64, z_pair_id: u64| -> (f64, f64) {
        let (mut ctr, mut buf, mut pos) = (1u32, [0.0; 4], 4usize);
        let mut next_u = || -> f64 {
            if pos >= 4 {
                buf = rng.uniform4(path_id, ctr);
                ctr = ctr.wrapping_add(1);
                pos = 0;
            }
            let v = buf[pos];
            pos += 1;
            v
        };
        let z4 = rng.normal4(z_pair_id, 0);
        let (z1, z2, z3) = (sign_z * z4[0], sign_z * z4[1], sign_z * z4[2]);
        let (x_t0, i_x0) = (l11 * z1, l21 * z1 + l22 * z2);
        let i_x01 = b_tau * x_t0 + std_iz * z3;
        let (mut i_01, mut i_1) = (phi_01 + i_x01, phi_0 + phi_01 + i_x0 + i_x01);

        for (d_m, c_m, cdf) in &active_meetings {
            let j = sample_cdf(cdf, next_u());
            i_1 += d_m * j;
            i_01 += c_m * j;
        }
        if let Some(chain) = &model.markov_meetings {
            let mut reg = usize::from(next_u() >= chain.initial_regime_probs[0]);
            for (idx, step) in chain.steps.iter().enumerate() {
                if step.time >= t1 {
                    break;
                }
                if idx > 0 {
                    reg = usize::from(next_u() >= step.transition[reg][0]);
                }
                let j = sample_outcomes(&step.regime_outcomes[reg], next_u());
                i_1 += (t1 - step.time) * j;
                i_01 += (t1 - t0.max(step.time)).max(0.0) * j;
            }
        }
        for s in &model.scheduled_spikes {
            let d_s = s.overlap(0.0, t1);
            if d_s <= 0.0 {
                continue;
            }
            let amp = match &s.amplitude {
                SpikeAmplitude::Deterministic(a) => *a,
                SpikeAmplitude::Gaussian { mean, std_dev } => {
                    let (u1, u2) = (next_u(), next_u());
                    mean + std_dev * (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
                }
                SpikeAmplitude::ShiftedExponential { shift, mean_excess } => {
                    shift - mean_excess * next_u().ln()
                }
                SpikeAmplitude::Discrete(o) => sample_outcomes(o, next_u()),
            };
            i_1 += d_s * amp;
            i_01 += s.overlap(t0, t1) * amp;
        }
        if let Some(pois) = &model.poisson
            && pois.intensity > 0.0
        {
            let mut s_arr = 0.0;
            loop {
                s_arr += -next_u().ln() / pois.intensity;
                if s_arr >= t1 {
                    break;
                }
                let xi = match pois.jump_law {
                    PoissonSpikeJumpLaw::Exponential { mean } => -mean * next_u().ln(),
                    PoissonSpikeJumpLaw::DoubleExponential {
                        p_up,
                        mean_up,
                        mean_down,
                    } => {
                        let (us, um) = (next_u(), next_u());
                        if us < p_up {
                            -mean_up * um.ln()
                        } else {
                            mean_down * um.ln()
                        }
                    }
                };
                i_1 += xi * pois.integration_kernel(s_arr, 0.0, t1);
                i_01 += xi * pois.integration_kernel(s_arr, t0, t1);
            }
        }
        (i_1, i_01)
    };

    let (pair_len, n_k, n_u) = (
        if cfg.antithetic_gaussian { 2 } else { 1 },
        accruals.len(),
        query.cf_u_values.len(),
    );
    let (mut disc_st, mut fut_st) = (McSamples::default(), McSamples::default());
    let [mut cap_st, mut flr_st] = std::array::from_fn(|_| vec![McSamples::default(); n_k]);
    let [mut qr_st, mut qi_st, mut tr_st, mut ti_st] =
        std::array::from_fn(|_| vec![McSamples::default(); n_u]);

    for g in 0..cfg.num_paths.div_ceil(pair_len) {
        for lane in 0..pair_len {
            // Only independent observations enter the variance estimate.
            let record = |stats: &mut McSamples, x: f64| {
                if lane == 0 && cfg.antithetic_gaussian {
                    stats.first = x;
                    return Ok(());
                }
                let mean = if lane == 0 {
                    x
                } else {
                    stats.first.midpoint(x)
                };
                stats
                    .moments
                    .push(mean)
                    .map_err(|_| SpikeHikeError::MomentExplosion("non-finite MC sample"))
            };
            let (i_1, i_01) = simulate_single(
                (g * pair_len + lane) as u64,
                if lane == 0 { 1.0 } else { -1.0 },
                g as u64,
            );
            let (df_1, gross) = ((-i_1).exp(), i_01.exp());
            if df_1 <= 0.0 || gross <= 0.0 {
                return Err(SpikeHikeError::MomentExplosion("MC factor underflow"));
            }
            let rn_t1 = df_1 / p1_exact;
            record(&mut disc_st, df_1)?;
            let small = i_01.abs() <= f64::EPSILON.sqrt();
            let growth = if small { i_01.exp_m1() } else { gross - 1. };
            record(&mut fut_st, growth / tau)?;
            for (idx, &a) in accruals.iter().enumerate() {
                let gap = if small { growth - a } else { gross - (1. + a) };
                record(&mut cap_st[idx], query.notional * df_1 * gap.max(0.))?;
                record(&mut flr_st[idx], query.notional * df_1 * (-gap).max(0.))?;
            }
            for (idx, &u) in query.cf_u_values.iter().enumerate() {
                let (su, cu) = (u * i_01).sin_cos();
                record(&mut qr_st[idx], cu)?;
                record(&mut qi_st[idx], su)?;
                record(&mut tr_st[idx], rn_t1 * cu)?;
                record(&mut ti_st[idx], rn_t1 * su)?;
            }
        }
    }

    let estimates = |stats: Vec<McSamples>| {
        stats
            .into_iter()
            .map(McSamples::finish)
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(SpikeHikeMcResult {
        discount_t1: disc_st.finish()?,
        sofr_futures_rate: fut_st.finish()?,
        caplet_prices: estimates(cap_st)?,
        floorlet_prices: estimates(flr_st)?,
        q_char_func_re: estimates(qr_st)?,
        q_char_func_im: estimates(qi_st)?,
        t1_char_func_re: estimates(tr_st)?,
        t1_char_func_im: estimates(ti_st)?,
    })
}

#[inline]
fn sample_cdf(cdf: &[(f64, f64)], u: f64) -> f64 {
    for &(cp, v) in cdf {
        if u <= cp {
            return v;
        }
    }
    cdf.last().map_or(0.0, |x| x.1)
}

#[inline]
fn sample_outcomes(outcomes: &[(f64, f64)], u: f64) -> f64 {
    let mut acc = 0.0;
    for &(p, v) in outcomes {
        acc += p;
        if u <= acc {
            return v;
        }
    }
    outcomes.last().map_or(0.0, |x| x.1)
}
