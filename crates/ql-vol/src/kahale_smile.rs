//! Kahale (2004) arbitrage-free $C^1$ smile interpolation and wing extrapolation.
//!
//! Reference: Nabil Kahale, *"An Arbitrage-Free Interpolation of Volatilities"*,
//! Risk 17(5), May 2004, and QuantLib `ql/termstructures/volatility/kahalesmilesection.{hpp,cpp}`.

use crate::black::{VolError, black76_undiscounted, implied_black_with_difference};
use implied_vol::{DefaultSpecialFn, ImpliedBlackVolatility};
use ql_ad::{Real, try_ift_lift_1d};
use ql_math::{brent_solve, try_inv_norm_cdf_f64};
use std::sync::Arc;
use thiserror::Error;

const KAHALE_SMAX: f64 = 5.0;
const KAHALE_ACC: f64 = 1e-12;
const KAHALE_EPS: f64 = f64::EPSILON;

const DEFAULT_MONEYNESS_GRID: [f64; 21] = [
    0.0, 0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.25, 1.5, 1.75, 2.0,
    5.0, 7.5, 10.0, 15.0, 20.0,
];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum KahaleError {
    #[error("invalid Kahale smile inputs: {0}")]
    InvalidInput(&'static str),
    #[error("arbitrage-free core region contains fewer than two strikes")]
    InsufficientArbitrageFreeCore,
    #[error("failed to extrapolate left wing cleanly before reaching right core boundary")]
    LeftExtrapolationFailed,
    #[error("failed to extrapolate right wing cleanly before reaching left core boundary")]
    RightExtrapolationFailed,
}

/// Source smile slice interface supporting shifted-lognormal volatility, price, digital, and density queries.
pub trait SmileSectionSlice: Send + Sync {
    fn forward(&self) -> f64;
    fn expiry(&self) -> f64;
    fn shift(&self) -> f64 {
        0.0
    }
    fn min_strike(&self) -> f64 {
        -self.shift()
    }
    fn max_strike(&self) -> f64 {
        f64::INFINITY
    }
    fn volatility(&self, strike: f64) -> f64;

    fn variance(&self, strike: f64) -> f64 {
        let v = self.volatility(strike);
        v * v * self.expiry()
    }

    fn option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        let shift = self.shift();
        let f_s = self.forward() + shift;
        let k_s = strike + shift;
        if k_s <= KAHALE_EPS {
            let intrinsic = if is_call {
                (f_s - k_s).max(0.0)
            } else {
                (k_s - f_s).max(0.0)
            };
            return discount * intrinsic;
        }
        let vol = self.volatility(strike).max(0.0);
        discount * black76_undiscounted(f_s, k_s, vol, self.expiry(), is_call)
    }

    fn digital_option_price(&self, strike: f64, is_call: bool, discount: f64, gap: f64) -> f64 {
        let m = -self.shift();
        let g = gap.max(strike.abs() * 1e-10).max(1e-12);
        let kl = (strike - 0.5 * g).max(m);
        let kr = kl + g;
        let sign = if is_call { 1.0 } else { -1.0 };
        sign * (self.option_price(kl, is_call, discount) - self.option_price(kr, is_call, discount))
            / g
    }

    fn density(&self, strike: f64, discount: f64, gap: f64) -> f64 {
        let m = -self.shift();
        let g = gap.max(strike.abs() * 1e-6).max(1e-8);
        let kl = (strike - 0.5 * g).max(m);
        let kr = kl + g;
        (self.digital_option_price(kl, true, discount, g)
            - self.digital_option_price(kr, true, discount, g))
            / g
    }
}

/// Linearly interpolated total-standard-deviation Black smile slice (mirroring `InterpolatedSmileSection<Linear>`).
#[derive(Debug, Clone)]
pub struct InterpolatedBlackSmileSlice {
    forward: f64,
    expiry: f64,
    shift: f64,
    strikes: Vec<f64>,
    std_devs: Vec<f64>,
}

impl InterpolatedBlackSmileSlice {
    pub fn try_new(
        forward: f64,
        expiry: f64,
        shift: f64,
        strikes: Vec<f64>,
        black_vols: &[f64],
    ) -> Result<Self, KahaleError> {
        if !forward.is_finite() || !expiry.is_finite() || expiry <= 0.0 || !shift.is_finite() {
            return Err(KahaleError::InvalidInput(
                "forward, expiry, and shift must be finite with expiry > 0",
            ));
        }
        if shift < 0.0 || forward + shift <= 0.0 {
            return Err(KahaleError::InvalidInput(
                "shift must be non-negative and shifted forward must be strictly positive",
            ));
        }
        if strikes.len() < 2 || strikes.len() != black_vols.len() {
            return Err(KahaleError::InvalidInput(
                "at least two matching (strike, vol) pillars are required",
            ));
        }
        if strikes
            .iter()
            .any(|&k| !k.is_finite() || k + shift <= KAHALE_EPS)
            || strikes.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(KahaleError::InvalidInput(
                "strikes must be finite, strictly increasing, and > -shift",
            ));
        }
        if black_vols.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(KahaleError::InvalidInput(
                "Black volatilities must be finite and non-negative",
            ));
        }
        let sqrt_t = expiry.sqrt();
        let std_devs = black_vols.iter().map(|&v| v * sqrt_t).collect();
        Ok(Self {
            forward,
            expiry,
            shift,
            strikes,
            std_devs,
        })
    }
}

impl SmileSectionSlice for InterpolatedBlackSmileSlice {
    fn forward(&self) -> f64 {
        self.forward
    }

    fn expiry(&self) -> f64 {
        self.expiry
    }

    fn shift(&self) -> f64 {
        self.shift
    }

    fn min_strike(&self) -> f64 {
        self.strikes[0]
    }

    fn max_strike(&self) -> f64 {
        *self.strikes.last().expect("non-empty strikes")
    }

    fn volatility(&self, strike: f64) -> f64 {
        let n = self.strikes.len();
        let sd = if strike <= self.strikes[0] {
            self.std_devs[0]
        } else if strike >= self.strikes[n - 1] {
            self.std_devs[n - 1]
        } else {
            let idx = self
                .strikes
                .partition_point(|&x| x <= strike)
                .saturating_sub(1)
                .min(n - 2);
            let w = (strike - self.strikes[idx]) / (self.strikes[idx + 1] - self.strikes[idx]);
            self.std_devs[idx] + w * (self.std_devs[idx + 1] - self.std_devs[idx])
        };
        sd.max(0.0) / self.expiry.sqrt()
    }
}

/// Configuration options for [`KahaleSmileSection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KahaleSmileConfig {
    pub interpolate_interior: bool,
    pub exponential_right_wing: bool,
    pub delete_arbitrage_points: bool,
    pub shift: f64,
    pub discount: f64,
    pub gap: f64,
    pub forced_left_index: Option<usize>,
    pub forced_right_index: Option<usize>,
}

impl Default for KahaleSmileConfig {
    fn default() -> Self {
        Self {
            interpolate_interior: false,
            exponential_right_wing: false,
            delete_arbitrage_points: false,
            shift: 0.0,
            discount: 1.0,
            gap: 1e-5,
            forced_left_index: None,
            forced_right_index: None,
        }
    }
}

impl KahaleSmileConfig {
    pub fn with_interpolate_interior(mut self, interpolate: bool) -> Self {
        self.interpolate_interior = interpolate;
        self
    }

    pub fn with_delete_arbitrage_points(mut self, delete: bool) -> Self {
        self.delete_arbitrage_points = delete;
        self
    }

    pub fn with_exponential_right_wing(mut self, exponential: bool) -> Self {
        self.exponential_right_wing = exponential;
        self
    }

    pub fn with_shift(mut self, shift: f64) -> Self {
        self.shift = shift;
        self
    }

    pub fn with_discount(mut self, discount: f64) -> Self {
        self.discount = discount;
        self
    }
}

/// Functional form on a Kahale wing or interior interval in shifted strike $\tilde{K} = K + \text{shift} > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KahaleWingPiece {
    /// $c(\tilde{K}) = f_0 \Phi(d_1(\tilde{K})) - \tilde{K} \Phi(d_2(\tilde{K})) + a \tilde{K} + b$,
    /// storing `f_plus_b = f_0 + b` explicitly to avoid catastrophic ITM cancellation as $\tilde{K} \to 0^+$.
    BlackFunctional {
        f: f64,
        s: f64,
        a: f64,
        b: f64,
        f_plus_b: f64,
    },
    /// Exponential right-wing $c(\tilde{K}) = \exp(-\alpha \tilde{K} + \beta)$ with $\alpha > 0$.
    Exponential { alpha: f64, beta: f64 },
}

impl KahaleWingPiece {
    #[inline]
    fn black(f: f64, s: f64, a: f64, b: f64, f_plus_b: f64) -> Self {
        Self::BlackFunctional {
            f,
            s,
            a,
            b,
            f_plus_b,
        }
    }

    #[inline]
    pub fn eval_call_undiscounted(&self, k_shifted: f64) -> f64 {
        self.eval_call_undiscounted_ad(k_shifted)
    }

    #[inline]
    pub fn eval_call_undiscounted_ad<T: Real>(&self, k_shifted: T) -> T {
        match *self {
            Self::Exponential { alpha, beta } => (-k_shifted * alpha + beta).exp(),
            Self::BlackFunctional {
                f,
                s,
                a,
                b,
                f_plus_b,
            } => {
                if k_shifted.val() <= 0.0 {
                    return T::from_f64(f_plus_b);
                }
                if s <= KAHALE_EPS {
                    let intrinsic = (T::from_f64(f) - k_shifted).max_val(T::zero());
                    return intrinsic + k_shifted * a + b;
                }
                let f_t = T::from_f64(f);
                let s_t = T::from_f64(s);
                if k_shifted.val() < f {
                    // Put-call parity form: (f + b) + (a - 1)*k + P_BS(f, k, s) avoids ITM cancellation!
                    let put_bs = black76_undiscounted(f_t, k_shifted, s_t, T::one(), false);
                    T::from_f64(f_plus_b) + k_shifted * (a - 1.0) + put_bs
                } else {
                    let call_bs = black76_undiscounted(f_t, k_shifted, s_t, T::one(), true);
                    call_bs + k_shifted * a + b
                }
            }
        }
    }

    /// Evaluates undiscounted put $c(\tilde{K}) - (\tilde{F} - \tilde{K})$ without ITM roundoff loss.
    #[inline]
    fn eval_put_undiscounted_ad<T: Real>(&self, k_shifted: T, f_shifted: f64) -> T {
        match *self {
            Self::Exponential { alpha, beta } => {
                (-k_shifted * alpha + beta).exp() + k_shifted - f_shifted
            }
            Self::BlackFunctional {
                f,
                s,
                a,
                b,
                f_plus_b,
            } => {
                if k_shifted.val() <= 0.0 {
                    return T::from_f64(f_plus_b - f_shifted);
                }
                if s <= KAHALE_EPS {
                    let intrinsic = (T::from_f64(f) - k_shifted).max_val(T::zero());
                    return intrinsic + k_shifted * (a + 1.0) + (b - f_shifted);
                }
                let f_t = T::from_f64(f);
                let s_t = T::from_f64(s);
                if k_shifted.val() <= f {
                    // On the left wing (a = 0, f_plus_b = f_shifted), this reduces identically
                    // to pure OTM put P_BS(f_0, k, s_0) with zero subtraction!
                    let put_bs = black76_undiscounted(f_t, k_shifted, s_t, T::one(), false);
                    put_bs + k_shifted * a + (f_plus_b - f_shifted)
                } else {
                    let call_bs = black76_undiscounted(f_t, k_shifted, s_t, T::one(), true);
                    call_bs + k_shifted * (a + 1.0) + (b - f_shifted)
                }
            }
        }
    }

    #[inline]
    pub fn eval_digital_call_undiscounted_ad<T: Real>(&self, k_shifted: T) -> T {
        match *self {
            Self::Exponential { alpha, beta } => (-k_shifted * alpha + beta).exp() * alpha,
            Self::BlackFunctional { f, s, a, .. } => {
                if k_shifted.val() <= 0.0 {
                    return T::from_f64(1.0 - a);
                }
                if s <= KAHALE_EPS {
                    let ind = if k_shifted.val() < f { 1.0 } else { 0.0 };
                    return T::from_f64((ind - a).clamp(0.0, 1.0));
                }
                let d2 = (T::from_f64(f) / k_shifted).ln() / s - 0.5 * s;
                (d2.norm_cdf() - a).max_val(T::zero()).min_val(T::one())
            }
        }
    }

    #[inline]
    pub fn eval_density_undiscounted_ad<T: Real>(&self, k_shifted: T) -> T {
        match *self {
            Self::Exponential { alpha, beta } => {
                (-k_shifted * alpha + beta).exp() * (alpha * alpha)
            }
            Self::BlackFunctional { f, s, .. } => {
                if k_shifted.val() <= 0.0 || s <= KAHALE_EPS {
                    return T::zero();
                }
                let d2 = (T::from_f64(f) / k_shifted).ln() / s - 0.5 * s;
                (d2.norm_pdf() / (k_shifted * s)).max_val(T::zero())
            }
        }
    }
}

#[inline]
fn mills_ratio(x: f64) -> f64 {
    if x <= 8.0 {
        let pdf = (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
        let cdf_neg = 0.5 * libm_erfc_frac_sqrt2(x);
        cdf_neg / pdf
    } else {
        let inv2 = 1.0 / (x * x);
        let mut term = 1.0 / x;
        let mut sum = term;
        for n in 1..24 {
            term *= -(2 * n - 1) as f64 * inv2;
            sum += term;
            if term.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        sum
    }
}

#[inline]
fn libm_erfc_frac_sqrt2(x: f64) -> f64 {
    ql_ad::Real::erfc(x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Solves Kahale's left-wing residual $c_{\text{left}}(k_1; s) - c_1 = 0$ for $s \in (0, S_{\max}]$.
fn solve_left_wing(k1: f64, c0: f64, c1: f64, c1p: f64) -> Option<KahaleWingPiece> {
    if !(c1p > -1.0 && c1p < 0.0) {
        return None;
    }
    let d21 = try_inv_norm_cdf_f64(-c1p).ok()?;
    let pdf_d21 = d21.norm_pdf();
    // Using exact identity f(s)*Phi(-d1) = k1 * phi(d21) * mills_ratio(d21 + s):
    // c_left(k1; s) = c0 + k1 * c1p - k1 * phi(d21) * mills_ratio(d21 + s).
    let residual = |s: f64| -> f64 {
        let s = s.max(0.0);
        if s == 0.0 {
            return (c0 - k1) - c1;
        }
        let d1 = d21 + s;
        let put_bs = k1 * (1.0 + c1p) - k1 * pdf_d21 * mills_ratio(d1);
        (c0 - k1) + put_bs - c1
    };
    let r_lo = residual(0.0);
    let r_hi = residual(KAHALE_SMAX);
    if !r_lo.is_finite() || !r_hi.is_finite() || r_lo >= 0.0 || r_hi <= 0.0 {
        return None;
    }
    let s = brent_solve(residual, 0.0, KAHALE_SMAX, KAHALE_ACC, 200).ok()?;
    let log_f = (s * d21 + 0.5 * s * s).ln_1p_exp_guard(k1)?;
    let f = log_f;
    let b = c0 - f;
    Some(KahaleWingPiece::black(f, s, 0.0, b, c0))
}

/// Solves Kahale's right-wing residual $C_{\text{BS}}(f(s), k_0, s) - c_0 = 0$ for $s \in (0, S_{\max}]$.
fn solve_right_wing(k0: f64, c0: f64, cp0: f64) -> Option<KahaleWingPiece> {
    if !(cp0 > -1.0 && cp0 < 0.0) || c0 <= 0.0 {
        return None;
    }
    let d20 = try_inv_norm_cdf_f64(-cp0).ok()?;
    let eval_f = |s: f64| -> Option<f64> {
        let exp_arg = s * d20 + 0.5 * s * s;
        if exp_arg > 650.0 {
            None
        } else {
            let f = k0 * exp_arg.exp();
            f.is_finite().then_some(f)
        }
    };
    let mut hi = KAHALE_SMAX;
    while hi > 1e-6 && eval_f(hi).is_none() {
        hi *= 0.5;
    }
    eval_f(hi)?;
    let residual = |s: f64| -> f64 {
        let s = s.max(0.0);
        let Some(f) = eval_f(s) else {
            return f64::NAN;
        };
        black76_undiscounted(f, k0, s, 1.0, true) - c0
    };
    let r_lo = residual(0.0);
    let r_hi = residual(hi);
    if !r_lo.is_finite() || !r_hi.is_finite() || r_lo > 0.0 || r_hi < 0.0 {
        return None;
    }
    let s = brent_solve(residual, 0.0, hi, KAHALE_ACC, 200).ok()?;
    let f = eval_f(s)?;
    Some(KahaleWingPiece::black(f, s, 0.0, 0.0, f))
}

/// Solves Kahale's 4-parameter interior $C^1$ Black-functional piece on $[k_0, k_1]$.
fn solve_interior_piece(
    k0: f64,
    k1: f64,
    c0: f64,
    c1: f64,
    cp0: f64,
    cp1: f64,
) -> Option<KahaleWingPiece> {
    let sec = (c1 - c0) / (k1 - k0);
    // Exact linear limit when slopes and secant coincide.
    if (cp1 - cp0).abs() <= 1e-14 && (sec - cp0).abs() <= 1e-14 {
        let a = sec;
        let b = c0 - a * k0;
        return Some(KahaleWingPiece::black(k0, 0.0, a, b, k0 + b));
    }
    if !(cp0 >= -1.0 && cp0 < sec && sec < cp1 && cp1 <= 0.0) {
        return None;
    }
    let lo_bound = cp1;
    let hi_bound = 1.0 + cp0;
    if hi_bound <= lo_bound + 4.0 * KAHALE_EPS {
        return None;
    }
    let log_dk = k0.ln() - k1.ln(); // < 0

    let eval_params = |a: f64| -> Option<(f64, f64, f64, f64)> {
        let p0 = -cp0 + a;
        let p1 = -cp1 + a;
        if !(p0 > 0.0 && p0 < 1.0 && p1 > 0.0 && p1 < 1.0) {
            return None;
        }
        let d20 = try_inv_norm_cdf_f64(p0).ok()?;
        let d21 = try_inv_norm_cdf_f64(p1).ok()?;
        let alpha = (d20 - d21) / log_dk;
        if !alpha.is_finite() || alpha >= 0.0 {
            return None;
        }
        let s = -1.0 / alpha;
        if !s.is_finite() || s <= 0.0 {
            return None;
        }
        let beta = d20 - alpha * k0.ln();
        let exp_arg = s * (beta + 0.5 * s);
        if !exp_arg.is_finite() || exp_arg > 650.0 {
            return None;
        }
        let f = exp_arg.exp();
        if !f.is_finite() || f <= 0.0 {
            return None;
        }
        let c_tmp_k0 = KahaleWingPiece::black(f, s, a, 0.0, f).eval_call_undiscounted(k0);
        let b = c0 - c_tmp_k0;
        let c_at_k1 = KahaleWingPiece::black(f, s, a, b, f + b).eval_call_undiscounted(k1);
        let res = c_at_k1 - c1;
        res.is_finite().then_some((f, s, b, res))
    };

    let span = hi_bound - lo_bound;
    let mid = 0.5 * (lo_bound + hi_bound);
    // Find valid inner bracket [a_lo, a_hi] inside (cp1, 1 + cp0) where residual changes sign (+ to -).
    let mut a_lo = None;
    let mut d = 0.25 * span;
    for _ in 0..52 {
        let cand = lo_bound + d;
        if let Some((_, _, _, r)) = eval_params(cand)
            && r >= 0.0
        {
            a_lo = Some(cand);
            break;
        }
        d *= 0.5;
    }
    let mut a_hi = None;
    let mut d = 0.25 * span;
    for _ in 0..52 {
        let cand = hi_bound - d;
        if let Some((_, _, _, r)) = eval_params(cand)
            && r <= 0.0
        {
            a_hi = Some(cand);
            break;
        }
        d *= 0.5;
    }
    // Also check midpoint to tighten bracket immediately when valid.
    if let Some((_, _, _, r_mid)) = eval_params(mid) {
        if r_mid >= 0.0 {
            a_lo = Some(a_lo.map_or(mid, |lo| lo.max(mid)));
        } else {
            a_hi = Some(a_hi.map_or(mid, |hi| hi.min(mid)));
        }
    }
    let (lo, hi) = (a_lo?, a_hi?);
    let a = brent_solve(
        |x| eval_params(x).map_or(f64::NAN, |(_, _, _, r)| r),
        lo,
        hi,
        KAHALE_ACC,
        200,
    )
    .ok()?;
    let (f, s, b, _) = eval_params(a)?;
    Some(KahaleWingPiece::black(f, s, a, b, f + b))
}

trait ExpGuard {
    fn ln_1p_exp_guard(self, scale: f64) -> Option<f64>;
}

impl ExpGuard for f64 {
    #[inline]
    fn ln_1p_exp_guard(self, scale: f64) -> Option<f64> {
        if !self.is_finite() || self > 650.0 {
            None
        } else {
            let v = scale * self.exp();
            (v.is_finite() && v > 0.0).then_some(v)
        }
    }
}

#[inline]
fn af_check(k: &[f64], c: &[f64], i0: usize, i: usize, i1: usize) -> bool {
    if i == 0 {
        return true;
    }
    let im = if i > i0 { i - 1 } else { 0 };
    let q1 = (c[i] - c[im]) / (k[i] - k[im]);
    if !(-1.0..=0.0).contains(&q1) {
        return false;
    }
    if i >= i1 {
        return true;
    }
    let q2 = (c[i + 1] - c[i]) / (k[i + 1] - k[i]);
    q1 <= q2 && q2 <= 0.0
}

fn locate_arbitrage_free_core(
    k: &mut Vec<f64>,
    c: &mut Vec<f64>,
    f_shifted: f64,
    delete_arbitrage_points: bool,
) -> Result<(usize, usize), KahaleError> {
    if k.len() < 3 {
        return Err(KahaleError::InsufficientArbitrageFreeCore);
    }
    let mut central = k
        .partition_point(|&x| x <= f_shifted - KAHALE_EPS)
        .clamp(1, k.len() - 2);
    while central < k.len() - 1 && !af_check(k, c, central, central, central + 1) {
        central += 1;
    }
    if central >= k.len() {
        return Err(KahaleError::InsufficientArbitrageFreeCore);
    }

    let mut left_idx = central;
    let mut right_idx = central;
    let mut done = false;
    while !done {
        done = true;
        let mut is_af = true;
        while is_af && right_idx < k.len() - 1 {
            right_idx += 1;
            is_af = af_check(k, c, left_idx, right_idx, right_idx)
                && af_check(k, c, left_idx, right_idx - 1, right_idx);
        }
        if !is_af {
            right_idx -= 1;
        }

        is_af = true;
        while is_af && left_idx > 1 {
            left_idx -= 1;
            is_af = af_check(k, c, left_idx, left_idx, right_idx)
                && af_check(k, c, left_idx, left_idx + 1, right_idx);
        }
        if !is_af {
            left_idx += 1;
        }

        if right_idx < left_idx {
            right_idx = left_idx;
        }

        if delete_arbitrage_points && left_idx > 1 {
            k.remove(left_idx - 1);
            c.remove(left_idx - 1);
            left_idx -= 1;
            right_idx = right_idx.saturating_sub(1);
            done = false;
        }
        if delete_arbitrage_points && right_idx < k.len() - 1 {
            k.remove(right_idx + 1);
            c.remove(right_idx + 1);
            right_idx = right_idx.saturating_sub(1).max(left_idx);
            done = false;
        }
    }

    if right_idx <= left_idx {
        return Err(KahaleError::InsufficientArbitrageFreeCore);
    }
    Ok((left_idx, right_idx))
}

/// Arbitrage-free $C^1$ smile section using Kahale (2004) Black-functional extrapolation & interpolation.
#[derive(Clone)]
pub struct KahaleSmileSection {
    source: Option<Arc<dyn SmileSectionSlice>>,
    forward: f64,
    f_shifted: f64,
    expiry: f64,
    shift: f64,
    discount: f64,
    gap: f64,
    interpolate_interior: bool,
    exponential_right_wing: bool,
    k_shifted: Vec<f64>,
    c_undisc: Vec<f64>,
    left_index: usize,
    right_index: usize,
    pieces: Vec<Option<KahaleWingPiece>>,
}

impl std::fmt::Debug for KahaleSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KahaleSmileSection")
            .field("forward", &self.forward)
            .field("expiry", &self.expiry)
            .field("shift", &self.shift)
            .field("interpolate_interior", &self.interpolate_interior)
            .field("left_index", &self.left_index)
            .field("right_index", &self.right_index)
            .finish()
    }
}

impl KahaleSmileSection {
    /// Builds a Kahale smile section from positive strikes and implied Black volatilities.
    pub fn new(
        forward: f64,
        expiry: f64,
        strikes: &[f64],
        black_vols: &[f64],
        interpolate_interior: bool,
        delete_arbitrage_points: bool,
    ) -> Result<Self, KahaleError> {
        Self::from_black_vols(
            forward,
            expiry,
            strikes,
            black_vols,
            KahaleSmileConfig {
                interpolate_interior,
                delete_arbitrage_points,
                ..KahaleSmileConfig::default()
            },
        )
    }

    /// Builds a Kahale smile section from implied Black volatilities with full [`KahaleSmileConfig`].
    pub fn from_black_vols(
        forward: f64,
        expiry: f64,
        strikes: &[f64],
        black_vols: &[f64],
        config: KahaleSmileConfig,
    ) -> Result<Self, KahaleError> {
        if !config.discount.is_finite() || config.discount <= 0.0 {
            return Err(KahaleError::InvalidInput(
                "discount factor must be finite and strictly positive",
            ));
        }
        if !config.gap.is_finite() || config.gap <= 0.0 {
            return Err(KahaleError::InvalidInput(
                "finite-difference gap must be positive",
            ));
        }
        let slice = Arc::new(InterpolatedBlackSmileSlice::try_new(
            forward,
            expiry,
            config.shift,
            strikes.to_vec(),
            black_vols,
        )?);
        let f_shifted = forward + config.shift;
        let mut k_shifted = Vec::with_capacity(strikes.len() + 1);
        let mut c_undisc = Vec::with_capacity(strikes.len() + 1);
        k_shifted.push(0.0);
        c_undisc.push(f_shifted);
        for &k in strikes {
            k_shifted.push(k + config.shift);
            c_undisc.push(slice.option_price(k, true, 1.0));
        }
        Self::build(Some(slice), forward, expiry, k_shifted, c_undisc, config)
    }

    /// Builds a Kahale smile section from discounted (or undiscounted when `discount == 1.0`) call prices.
    pub fn from_call_prices(
        forward: f64,
        expiry: f64,
        strikes: &[f64],
        call_prices: &[f64],
        discount: f64,
        mut config: KahaleSmileConfig,
    ) -> Result<Self, KahaleError> {
        if !forward.is_finite()
            || !expiry.is_finite()
            || expiry <= 0.0
            || !discount.is_finite()
            || discount <= 0.0
            || !config.shift.is_finite()
            || config.shift < 0.0
            || forward + config.shift <= 0.0
            || !config.gap.is_finite()
            || config.gap <= 0.0
        {
            return Err(KahaleError::InvalidInput(
                "invalid forward, expiry, discount, shift, or gap",
            ));
        }
        if strikes.len() < 2 || strikes.len() != call_prices.len() {
            return Err(KahaleError::InvalidInput(
                "at least two matching (strike, call_price) quotes are required",
            ));
        }
        if strikes
            .iter()
            .any(|&k| !k.is_finite() || k + config.shift <= KAHALE_EPS)
            || strikes.windows(2).any(|w| w[1] <= w[0])
            || call_prices.iter().any(|&c| !c.is_finite() || c < 0.0)
        {
            return Err(KahaleError::InvalidInput(
                "strikes must be strictly increasing > -shift and call prices non-negative",
            ));
        }
        config.discount = discount;
        let f_shifted = forward + config.shift;
        let mut k_shifted = Vec::with_capacity(strikes.len() + 1);
        let mut c_undisc = Vec::with_capacity(strikes.len() + 1);
        k_shifted.push(0.0);
        c_undisc.push(f_shifted);
        let mut implied_vols = Vec::with_capacity(strikes.len());
        for (&k, &cp) in strikes.iter().zip(call_prices) {
            let ks = k + config.shift;
            let cu = cp / discount;
            k_shifted.push(ks);
            c_undisc.push(cu);
            let intrinsic = (f_shifted - ks).max(0.0);
            let iv = if cu <= intrinsic + 1e-15 || cu >= f_shifted - 1e-15 {
                0.0
            } else {
                let is_call = ks >= f_shifted;
                let otm = if is_call { cu } else { cu - (f_shifted - ks) };
                ImpliedBlackVolatility::builder()
                    .forward(f_shifted)
                    .strike(ks)
                    .expiry(expiry)
                    .option_price(otm)
                    .is_call(is_call)
                    .build()
                    .and_then(|x| x.calculate::<DefaultSpecialFn>())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(0.0)
            };
            implied_vols.push(iv);
        }
        let slice = Arc::new(InterpolatedBlackSmileSlice::try_new(
            forward,
            expiry,
            config.shift,
            strikes.to_vec(),
            &implied_vols,
        )?);
        Self::build(Some(slice), forward, expiry, k_shifted, c_undisc, config)
    }

    /// Wraps an arbitrary [`SmileSectionSlice`] on a moneyness grid (defaulting to QuantLib's 21-point grid).
    pub fn from_source(
        source: Arc<dyn SmileSectionSlice>,
        moneyness_grid: Option<&[f64]>,
        mut config: KahaleSmileConfig,
    ) -> Result<Self, KahaleError> {
        let forward = source.forward();
        let expiry = source.expiry();
        let shift = source.shift();
        config.shift = shift;
        if !forward.is_finite()
            || !expiry.is_finite()
            || expiry <= 0.0
            || !shift.is_finite()
            || shift < 0.0
            || forward + shift <= 0.0
            || !config.discount.is_finite()
            || config.discount <= 0.0
        {
            return Err(KahaleError::InvalidInput(
                "invalid source smile parameters or discount",
            ));
        }
        let raw_m = moneyness_grid.unwrap_or(&DEFAULT_MONEYNESS_GRID);
        if !raw_m.is_empty() && (raw_m[0] < 0.0 || raw_m.windows(2).any(|w| w[1] <= w[0])) {
            return Err(KahaleError::InvalidInput(
                "moneyness grid must be non-negative and strictly increasing",
            ));
        }
        let f_shifted = forward + shift;
        let mut k_unshifted = Vec::new();
        if raw_m.first().copied().unwrap_or(0.0) > KAHALE_EPS {
            k_unshifted.push(-shift);
        }
        let mut min_added = false;
        let mut max_added = false;
        let min_k = source.min_strike();
        let max_k = source.max_strike();
        for &m in raw_m {
            let k = m * f_shifted - shift;
            if m <= KAHALE_EPS || (k >= min_k && k <= max_k) {
                if !min_added || (k - min_k).abs() > 42.0 * KAHALE_EPS * (1.0 + min_k.abs()) {
                    k_unshifted.push(k);
                }
                if max_k.is_finite() && (k - max_k).abs() <= 42.0 * KAHALE_EPS * (1.0 + max_k.abs())
                {
                    max_added = true;
                }
            } else if k < min_k && !min_added {
                k_unshifted.push(min_k);
                min_added = true;
            } else if k > max_k && !max_added && max_k.is_finite() {
                k_unshifted.push(max_k);
                max_added = true;
            }
        }
        let mut k_shifted = Vec::with_capacity(k_unshifted.len());
        let mut c_undisc = Vec::with_capacity(k_unshifted.len());
        k_shifted.push(0.0);
        c_undisc.push(f_shifted);
        for &k in k_unshifted.iter().skip(1) {
            k_shifted.push(k + shift);
            c_undisc.push(source.option_price(k, true, 1.0));
        }
        Self::build(Some(source), forward, expiry, k_shifted, c_undisc, config)
    }

    fn build(
        source: Option<Arc<dyn SmileSectionSlice>>,
        forward: f64,
        expiry: f64,
        mut k_shifted: Vec<f64>,
        mut c_undisc: Vec<f64>,
        config: KahaleSmileConfig,
    ) -> Result<Self, KahaleError> {
        let f_shifted = forward + config.shift;
        let (mut left_index, mut right_index) = locate_arbitrage_free_core(
            &mut k_shifted,
            &mut c_undisc,
            f_shifted,
            config.delete_arbitrage_points,
        )?;

        if !config.interpolate_interior && source.is_none() {
            return Err(KahaleError::InvalidInput(
                "non-interpolated Kahale section requires a source smile",
            ));
        }

        // 1. Left-wing extrapolation on [0, k[left_index]].
        let mut left_piece = None;
        let mut secl = 0.0;
        while left_index < right_index {
            let forced_reject = config.forced_left_index.is_some_and(|fl| left_index < fl);
            if !forced_reject {
                let k1 = k_shifted[left_index];
                let c1 = c_undisc[left_index];
                let c0 = c_undisc[0];
                secl = (c1 - c0) / (k1 - k_shifted[0]);
                let sec = (c_undisc[left_index + 1] - c1) / (k_shifted[left_index + 1] - k1);
                let c1p_opt = if config.interpolate_interior {
                    Some(0.5 * (secl + sec))
                } else if let Some(src) = &source {
                    let slope = -src.digital_option_price(
                        k1 - config.shift + 0.5 * config.gap,
                        true,
                        1.0,
                        config.gap,
                    );
                    (secl < slope && slope <= 0.0).then_some(slope)
                } else {
                    None
                };
                if let Some(c1p) = c1p_opt
                    && let Some(piece) = solve_left_wing(k1, c0, c1, c1p)
                {
                    let dig_mid = piece.eval_digital_call_undiscounted_ad(0.5 * k1);
                    if dig_mid >= -c1p - 1e-12 && dig_mid <= 1.0 + 1e-12 {
                        left_piece = Some(piece);
                        break;
                    }
                }
            }
            left_index += 1;
        }
        let Some(left_piece) = left_piece else {
            return Err(KahaleError::LeftExtrapolationFailed);
        };
        if left_index >= right_index {
            return Err(KahaleError::LeftExtrapolationFailed);
        }

        // 2. Right-wing extrapolation & interior C^1 pieces (coupled at right_index when interpolating).
        let mut interior_pieces: Vec<KahaleWingPiece> = Vec::new();
        let mut right_piece = None;

        while right_index > left_index {
            if config.forced_right_index.is_some_and(|fr| right_index > fr) {
                right_index -= 1;
                continue;
            }

            if config.interpolate_interior {
                interior_pieces.clear();
                let mut cp0 = 0.0;
                let mut i = left_index;
                while i < right_index {
                    let k0 = k_shifted[i];
                    let k1 = k_shifted[i + 1];
                    let c0 = c_undisc[i];
                    let c1 = c_undisc[i + 1];
                    let sec = (c1 - c0) / (k1 - k0);
                    if i == left_index {
                        cp0 = if left_index > 0 {
                            0.5 * (secl + sec)
                        } else {
                            sec
                        };
                    }
                    let secr = if i == right_index - 1 {
                        0.0
                    } else {
                        (c_undisc[i + 2] - c_undisc[i + 1]) / (k_shifted[i + 2] - k_shifted[i + 1])
                    };
                    let cp1 = 0.5 * (sec + secr);
                    if let Some(piece) = solve_interior_piece(k0, k1, c0, c1, cp0, cp1) {
                        interior_pieces.push(piece);
                        cp0 = cp1;
                        i += 1;
                    } else {
                        k_shifted.remove(i + 1);
                        c_undisc.remove(i + 1);
                        right_index -= 1;
                        if right_index <= left_index {
                            return Err(KahaleError::RightExtrapolationFailed);
                        }
                    }
                }
            }

            let k0 = k_shifted[right_index];
            let c0 = c_undisc[right_index];
            let cp0 = if config.interpolate_interior {
                0.5 * (c_undisc[right_index] - c_undisc[right_index - 1])
                    / (k_shifted[right_index] - k_shifted[right_index - 1])
            } else if let Some(src) = &source {
                -src.digital_option_price(
                    k0 - config.shift - 0.5 * config.gap,
                    true,
                    1.0,
                    config.gap,
                )
            } else {
                0.0
            };

            let solved_right = if config.exponential_right_wing {
                if c0 > 0.0 && -cp0 / c0 > 0.0 {
                    let alpha = -cp0 / c0;
                    let beta = c0.ln() - (cp0 / c0) * k0;
                    (alpha.is_finite() && beta.is_finite())
                        .then_some(KahaleWingPiece::Exponential { alpha, beta })
                } else {
                    None
                }
            } else {
                solve_right_wing(k0, c0, cp0)
            };

            if let Some(rp) = solved_right {
                right_piece = Some(rp);
                break;
            }
            right_index -= 1;
        }

        let Some(right_piece) = right_piece else {
            return Err(KahaleError::RightExtrapolationFailed);
        };
        if left_index >= right_index {
            return Err(KahaleError::RightExtrapolationFailed);
        }

        let n_segments = right_index - left_index + 2;
        let mut pieces = vec![None; n_segments];
        pieces[0] = Some(left_piece);
        if config.interpolate_interior {
            for (offset, p) in interior_pieces.into_iter().enumerate() {
                pieces[offset + 1] = Some(p);
            }
        }
        pieces[n_segments - 1] = Some(right_piece);

        Ok(Self {
            source,
            forward,
            f_shifted,
            expiry,
            shift: config.shift,
            discount: config.discount,
            gap: config.gap,
            interpolate_interior: config.interpolate_interior,
            exponential_right_wing: config.exponential_right_wing,
            k_shifted,
            c_undisc,
            left_index,
            right_index,
            pieces,
        })
    }

    #[inline]
    pub fn forward(&self) -> f64 {
        self.forward
    }

    #[inline]
    pub fn expiry(&self) -> f64 {
        self.expiry
    }

    #[inline]
    pub fn shift(&self) -> f64 {
        self.shift
    }

    #[inline]
    pub fn discount(&self) -> f64 {
        self.discount
    }

    #[inline]
    pub fn interpolate_interior(&self) -> bool {
        self.interpolate_interior
    }

    #[inline]
    pub fn exponential_right_wing(&self) -> bool {
        self.exponential_right_wing
    }

    #[inline]
    pub fn left_core_strike(&self) -> f64 {
        self.k_shifted[self.left_index] - self.shift
    }

    #[inline]
    pub fn right_core_strike(&self) -> f64 {
        self.k_shifted[self.right_index] - self.shift
    }

    #[inline]
    pub fn core_indices(&self) -> (usize, usize) {
        (self.left_index, self.right_index)
    }

    #[inline]
    pub fn shifted_strike_grid(&self) -> &[f64] {
        &self.k_shifted
    }

    #[inline]
    pub fn undiscounted_call_grid(&self) -> &[f64] {
        &self.c_undisc
    }

    #[inline]
    fn segment_index(&self, shifted_strike: f64) -> usize {
        let raw = self.k_shifted.partition_point(|&x| x <= shifted_strike) as isize
            - self.left_index as isize;
        raw.clamp(0, (self.right_index - self.left_index + 1) as isize) as usize
    }

    /// Discounted call option price at `strike` (using the section's configured `discount`).
    #[inline]
    pub fn call_price(&self, strike: f64) -> f64 {
        self.option_price(strike, true, self.discount)
    }

    /// Discounted put option price at `strike` (using the section's configured `discount`).
    #[inline]
    pub fn put_price(&self, strike: f64) -> f64 {
        self.option_price(strike, false, self.discount)
    }

    /// Option price with explicit `is_call` and `discount`.
    pub fn option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        let ks_raw = strike + self.shift;
        if ks_raw <= 0.0 {
            let intrinsic = if is_call {
                (self.f_shifted - ks_raw).max(0.0)
            } else {
                (ks_raw - self.f_shifted).max(0.0)
            };
            return discount * intrinsic;
        }
        let seg = self.segment_index(ks_raw);
        if let Some(piece) = &self.pieces[seg] {
            let undisc = if is_call {
                piece.eval_call_undiscounted_ad(ks_raw)
            } else {
                piece.eval_put_undiscounted_ad(ks_raw, self.f_shifted)
            };
            discount * undisc.max(0.0)
        } else if let Some(src) = &self.source {
            src.option_price(strike, is_call, discount)
        } else {
            0.0
        }
    }

    /// Generic AD option price wrt `strike` and `discount` on all analytic Kahale pieces.
    pub fn option_price_ad<T: Real>(&self, strike: T, is_call: bool, discount: T) -> T {
        let ks = strike + self.shift;
        if ks.val() <= 0.0 {
            let d = T::from_f64(self.f_shifted) - ks;
            let intrinsic = if is_call {
                d.max_val(T::zero())
            } else {
                (-d).max_val(T::zero())
            };
            return discount * intrinsic;
        }
        let seg = self.segment_index(ks.val());
        if let Some(piece) = &self.pieces[seg] {
            let undisc = if is_call {
                piece.eval_call_undiscounted_ad(ks)
            } else {
                piece.eval_put_undiscounted_ad(ks, self.f_shifted)
            };
            discount * undisc.max_val(T::zero())
        } else {
            // Non-interpolated core: evaluate Black-76 with sticky-strike AD source volatility.
            let vol = self
                .implied_vol_ad(strike)
                .unwrap_or_else(|_| T::from_f64(self.volatility(strike.val())));
            discount
                * black76_undiscounted(
                    T::from_f64(self.f_shifted),
                    ks,
                    vol,
                    T::from_f64(self.expiry),
                    is_call,
                )
        }
    }

    /// Implied shifted-Black volatility $\sigma(K)$ at `strike > -shift`.
    pub fn implied_vol(&self, strike: f64) -> Result<f64, VolError> {
        let ks = strike + self.shift;
        if !strike.is_finite() || ks <= 0.0 {
            return Err(VolError::InvalidInput);
        }
        let seg = self.segment_index(ks);
        if let Some(piece) = &self.pieces[seg] {
            let is_call = ks >= self.f_shifted;
            let otm = if is_call {
                piece.eval_call_undiscounted_ad(ks)
            } else {
                piece.eval_put_undiscounted_ad(ks, self.f_shifted)
            };
            if otm <= 0.0 {
                return Ok(0.0);
            }
            if let Ok(iv) = implied_black_with_difference(
                self.f_shifted,
                ks,
                self.forward - strike,
                self.expiry,
                otm,
                is_call,
            ) {
                return Ok(iv);
            }
            // Bracketed Brent fallback for extreme multi-sigma deep wings.
            let mut hi = 4.0 / self.expiry.sqrt().max(1e-2);
            for _ in 0..32 {
                if black76_undiscounted(self.f_shifted, ks, hi, self.expiry, is_call) >= otm {
                    break;
                }
                hi *= 2.0;
            }
            brent_solve(
                |v| black76_undiscounted(self.f_shifted, ks, v, self.expiry, is_call) - otm,
                0.0,
                hi,
                1e-14,
                150,
            )
            .map_err(|_| VolError::SolverFailed)
        } else if let Some(src) = &self.source {
            Ok(src.volatility(strike))
        } else {
            Err(VolError::SolverFailed)
        }
    }

    /// Generic AD implied shifted-Black volatility wrt `strike`.
    pub fn implied_vol_ad<T: Real>(&self, strike: T) -> Result<T, VolError> {
        let sigma = self.implied_vol(strike.val())?;
        if sigma <= 0.0 {
            return Ok(T::zero());
        }
        let ks = strike + self.shift;
        let seg = self.segment_index(ks.val());
        if let Some(piece) = &self.pieces[seg] {
            let is_call = ks.val() >= self.f_shifted;
            let otm = if is_call {
                piece.eval_call_undiscounted_ad(ks)
            } else {
                piece.eval_put_undiscounted_ad(ks, self.f_shifted)
            };
            let f_t = T::from_f64(self.f_shifted);
            let t_t = T::from_f64(self.expiry);
            let ss = T::from_f64(sigma);
            let sq = t_t.sqrt();
            let d1 = ((f_t / ks).ln() + T::from_f64(0.5) * ss * ss * t_t) / (ss * sq);
            let vega = f_t * d1.norm_pdf() * sq;
            let volga = (vega * d1 * (d1 - ss * sq) / ss).val();
            try_ift_lift_1d(
                sigma,
                |v| black76_undiscounted(f_t, ks, v, t_t, is_call) - otm,
                vega,
                volga,
            )
            .map_err(|_| VolError::SolverFailed)
        } else if let Some(src) = &self.source {
            if !strike.has_nonzero_derivative_lanes()
                && ql_ad::TapeScope::try_with_active(|_| ()).is_none()
            {
                return Ok(T::from_f64(sigma));
            }
            let k0 = strike.val();
            let k_min = src.min_strike() + 1e-12;
            let k_max = src.max_strike();
            let h_nom = self.gap.max(1e-4 * k0.abs()).max(1e-6);
            let step_l = (k0 - (k0 - h_nom).max(k_min)).max(0.0);
            let step_r = ((k0 + h_nom).min(k_max) - k0).max(0.0);
            let (dv, d2v) = if step_l > 1e-12 && step_r > 1e-12 {
                let h = step_l.min(step_r);
                let vm = src.volatility(k0 - h);
                let vp = src.volatility(k0 + h);
                ((vp - vm) / (2.0 * h), (vp - 2.0 * sigma + vm) / (h * h))
            } else if step_r > 1e-12 {
                let h = 0.5 * step_r;
                let v1 = src.volatility(k0 + h);
                let v2 = src.volatility(k0 + 2.0 * h);
                (
                    (-3.0 * sigma + 4.0 * v1 - v2) / (2.0 * h),
                    (sigma - 2.0 * v1 + v2) / (h * h),
                )
            } else if step_l > 1e-12 {
                let h = 0.5 * step_l;
                let v1 = src.volatility(k0 - h);
                let v2 = src.volatility(k0 - 2.0 * h);
                (
                    (3.0 * sigma - 4.0 * v1 + v2) / (2.0 * h),
                    (sigma - 2.0 * v1 + v2) / (h * h),
                )
            } else {
                (0.0, 0.0)
            };
            let dk = strike - k0;
            Ok(T::from_f64(sigma) + dk * dv + dk * dk * (0.5 * d2v))
        } else {
            Ok(T::from_f64(sigma))
        }
    }

    /// Discounted digital call price $-D \cdot c'(K)$ using the section's configured `discount`.
    #[inline]
    pub fn digital_call(&self, strike: f64) -> f64 {
        self.digital_option_price(strike, true, self.discount)
    }

    /// Discounted digital put price $D \cdot (1 + c'(K))$ using the section's configured `discount`.
    #[inline]
    pub fn digital_put(&self, strike: f64) -> f64 {
        self.digital_option_price(strike, false, self.discount)
    }

    /// Digital option price with explicit `is_call` and `discount`.
    pub fn digital_option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        let ks = strike + self.shift;
        if ks <= 0.0 {
            return if is_call { discount } else { 0.0 };
        }
        let seg = self.segment_index(ks);
        let call_dig_undisc = if let Some(piece) = &self.pieces[seg] {
            piece.eval_digital_call_undiscounted_ad(ks)
        } else if let Some(src) = &self.source {
            src.digital_option_price(strike, true, 1.0, self.gap)
        } else {
            0.0
        };
        let undisc = if is_call {
            call_dig_undisc
        } else {
            (1.0 - call_dig_undisc).clamp(0.0, 1.0)
        };
        discount * undisc
    }

    /// Undiscounted non-negative Breeden–Litzenberger risk-neutral density $c''(K) \ge 0$.
    pub fn density(&self, strike: f64) -> f64 {
        self.density_discounted(strike, 1.0)
    }

    /// Discounted risk-neutral density $D \cdot c''(K) \ge 0$.
    pub fn density_discounted(&self, strike: f64, discount: f64) -> f64 {
        let ks = strike + self.shift;
        if ks <= 0.0 {
            return 0.0;
        }
        let seg = self.segment_index(ks);
        let dens_undisc = if let Some(piece) = &self.pieces[seg] {
            piece.eval_density_undiscounted_ad(ks)
        } else if let Some(src) = &self.source {
            src.density(strike, 1.0, self.gap.max(1e-4)).max(0.0)
        } else {
            0.0
        };
        discount * dens_undisc
    }

    /// Generic AD undiscounted risk-neutral density $c''(K)$ wrt `strike`.
    pub fn density_ad<T: Real>(&self, strike: T) -> T {
        let ks = strike + self.shift;
        if ks.val() <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_index(ks.val());
        if let Some(piece) = &self.pieces[seg] {
            piece.eval_density_undiscounted_ad(ks)
        } else {
            T::from_f64(self.density(strike.val()))
        }
    }
}

impl SmileSectionSlice for KahaleSmileSection {
    fn forward(&self) -> f64 {
        self.forward
    }

    fn expiry(&self) -> f64 {
        self.expiry
    }

    fn shift(&self) -> f64 {
        self.shift
    }

    fn min_strike(&self) -> f64 {
        -self.shift
    }

    fn max_strike(&self) -> f64 {
        f64::INFINITY
    }

    fn volatility(&self, strike: f64) -> f64 {
        self.implied_vol(strike).unwrap_or(0.0)
    }

    fn option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        KahaleSmileSection::option_price(self, strike, is_call, discount)
    }

    fn digital_option_price(&self, strike: f64, is_call: bool, discount: f64, _gap: f64) -> f64 {
        KahaleSmileSection::digital_option_price(self, strike, is_call, discount)
    }

    fn density(&self, strike: f64, discount: f64, _gap: f64) -> f64 {
        self.density_discounted(strike, discount)
    }
}
