//! Kahale (2004) arbitrage-free $C^1$ smile interpolation and wing extrapolation.
//!
//! Reference: Nabil Kahale, *"An Arbitrage-Free Interpolation of Volatilities"*,
//! Risk 17(5), May 2004, and QuantLib `ql/termstructures/volatility/kahalesmilesection.{hpp,cpp}`.

use crate::black::{VolError, black76_undiscounted, quoted_time_value};
use crate::implied::{Distribution, Otm};
use ql_ad::Real;
use ql_math::{
    LinearInterpolator,
    scaled_math::{log_ratio, mul_ratio},
};
mod interpolation;
pub use interpolation::KahaleInterpolation;
use std::sync::Arc;
use thiserror::Error;

const KAHALE_SMAX: f64 = 5.0;

/// Default shifted moneyness checkpoints for a Kahale section.
pub const DEFAULT_KAHALE_MONEYNESS_GRID: [f64; 21] = [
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

// Translate a spread at a boundary instead of asking the source to
// extrapolate. A density stencil needs room for two adjacent spreads.
fn source_spread<S: SmileSectionSlice + ?Sized>(
    source: &S,
    strike: f64,
    gap: f64,
    density: bool,
) -> (f64, f64) {
    let min = source.min_strike().max(-source.shift());
    let max = source.max_strike().min(f64::MAX);
    let relative = if density { 1e-6 } else { 1e-10 };
    let width = gap
        .max((strike + source.shift()) * relative)
        .max(strike.abs() * (8. * f64::EPSILON))
        .min((max - min) / if density { 2. } else { 1. });
    let pad = if density { width * 0.5 } else { 0. };
    let left = (strike - width * 0.5).min(max - pad - width).max(min + pad);
    (left, (left + width).min(max - pad))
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

    /// Return (change in volatility, change in strike) on a locally linear
    /// segment. At a kink or for a nonlinear source, use the default stencil.
    fn linear_volatility_increment(&self, _strike: f64) -> Option<(f64, f64)> {
        None
    }

    fn variance(&self, strike: f64) -> f64 {
        (self.volatility(strike) * self.expiry().sqrt()).powi(2)
    }

    fn option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        let shift = self.shift();
        let f_s = self.forward() + shift;
        let k_s = strike + shift;
        if k_s <= 0. {
            let intrinsic = if is_call {
                (f_s - k_s).max(0.0)
            } else {
                (k_s - f_s).max(0.0)
            };
            return discount * intrinsic;
        }
        let vol = self.volatility(strike);
        crate::black76_price_with_difference(
            f_s,
            k_s,
            self.forward() - strike,
            vol,
            self.expiry(),
            discount,
            is_call,
        )
    }

    fn digital_option_price(&self, strike: f64, is_call: bool, discount: f64, gap: f64) -> f64 {
        let (kl, kr) = source_spread(self, strike, gap, false);
        let call = strike >= self.forward();
        let spread = self.option_price(kl, call, discount) - self.option_price(kr, call, discount);
        let digital = (if call { spread } else { -spread }) / (kr - kl);
        if call == is_call {
            digital
        } else {
            discount - digital
        }
    }

    fn density(&self, strike: f64, discount: f64, gap: f64) -> f64 {
        let (kl, kr) = source_spread(self, strike, gap, true);
        let g = kr - kl;
        let call = strike >= self.forward();
        let spread = self.digital_option_price(kl, call, discount, g)
            - self.digital_option_price(kr, call, discount, g);
        (if call { spread } else { -spread }) / g
    }
}

fn validate_smile(forward: f64, expiry: f64, shift: f64) -> Result<(), KahaleError> {
    let f = forward + shift;
    if !(f.is_finite() && f > 0. && shift >= 0. && expiry.is_finite() && expiry > 0.) {
        return Err(KahaleError::InvalidInput(
            "shifted forward and expiry must be finite and positive, shift non-negative",
        ));
    }
    Ok(())
}

fn validate_quotes(
    forward: f64,
    expiry: f64,
    shift: f64,
    strikes: &[f64],
    quotes: &[f64],
) -> Result<(), KahaleError> {
    validate_smile(forward, expiry, shift)?;
    if strikes.len() < 2
        || strikes.len() != quotes.len()
        || strikes
            .iter()
            .any(|&k| !(k + shift).is_finite() || k + shift <= 0.)
        || strikes.windows(2).any(|w| w[1] <= w[0])
        || quotes.iter().any(|&q| !q.is_finite() || q < 0.)
    {
        return Err(KahaleError::InvalidInput(
            "need two or more increasing positive shifted strikes with matching non-negative finite quotes",
        ));
    }
    Ok(())
}

/// Linearly interpolated total-standard-deviation Black smile slice (mirroring `InterpolatedSmileSection<Linear>`).
#[derive(Debug, Clone)]
pub struct InterpolatedBlackSmileSlice {
    forward: f64,
    expiry: f64,
    shift: f64,
    strikes: Vec<f64>,
    vols: Vec<f64>,
}

impl InterpolatedBlackSmileSlice {
    pub fn try_new(
        forward: f64,
        expiry: f64,
        shift: f64,
        strikes: Vec<f64>,
        black_vols: &[f64],
    ) -> Result<Self, KahaleError> {
        validate_quotes(forward, expiry, shift, &strikes, black_vols)?;
        Ok(Self {
            forward,
            expiry,
            shift,
            strikes,
            vols: black_vols.to_vec(),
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
        if strike <= self.strikes[0] {
            self.vols[0]
        } else if strike >= self.strikes[n - 1] {
            self.vols[n - 1]
        } else {
            LinearInterpolator::eval_with(&self.strikes, strike, |i| self.vols[i])
        }
    }

    fn linear_volatility_increment(&self, strike: f64) -> Option<(f64, f64)> {
        let j = self.strikes.partition_point(|&k| k < strike);
        if j == 0 || j == self.strikes.len() || self.strikes[j] == strike {
            return None;
        }
        Some((
            self.vols[j] - self.vols[j - 1],
            self.strikes[j] - self.strikes[j - 1],
        ))
    }
}

/// Configuration options for [`KahaleSmileSection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KahaleSmileConfig {
    /// Fit a convex interior. When false, the original source supplies the core
    /// even if a point was dropped while identifying the wing boundaries.
    pub interpolate_interior: bool,
    pub exponential_right_wing: bool,
    pub delete_arbitrage_points: bool,
    pub shift: f64,
    pub discount: f64,
    /// Absolute strike width used for source digital spreads.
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
    fn validate(&self) -> Result<(), KahaleError> {
        if !self.discount.is_finite()
            || self.discount <= 0.
            || !self.gap.is_finite()
            || self.gap <= 0.
        {
            return Err(KahaleError::InvalidInput(
                "discount and gap must be finite and positive",
            ));
        }
        Ok(())
    }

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
                if s <= 0. {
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

    #[inline]
    pub fn eval_digital_call_undiscounted_ad<T: Real>(&self, k_shifted: T) -> T {
        match *self {
            Self::Exponential { alpha, beta } => {
                exponential_derivative(-k_shifted * alpha + beta, alpha, 1)
            }
            Self::BlackFunctional { f, s, a, .. } => {
                if k_shifted.val() <= 0.0 {
                    return T::from_f64(1.0 - a);
                }
                if s <= 0. {
                    let ind = if k_shifted.val() < f { 1.0 } else { 0.0 };
                    return T::from_f64((ind - a).clamp(0.0, 1.0));
                }
                let d2 = log_ratio(T::from_f64(f), k_shifted) / s - 0.5 * s;
                (d2.norm_cdf() - a).max_val(T::zero()).min_val(T::one())
            }
        }
    }

    #[inline]
    pub fn eval_density_undiscounted_ad<T: Real>(&self, k_shifted: T) -> T {
        match *self {
            Self::Exponential { alpha, beta } => {
                exponential_derivative(-k_shifted * alpha + beta, alpha, 2)
            }
            Self::BlackFunctional { f, s, .. } => {
                if k_shifted.val() <= 0.0 || s <= 0. {
                    return T::zero();
                }
                let d2 = log_ratio(T::from_f64(f), k_shifted) / s - 0.5 * s;
                black_density(d2, k_shifted, T::from_f64(s))
            }
        }
    }
}

fn exponential_derivative<T: Real>(log: T, alpha: f64, order: i32) -> T {
    let scale = alpha.powi(order);
    if scale.is_normal() && log.val().abs() < 700. {
        log.exp() * scale
    } else {
        (log + alpha.ln() * order as f64).exp()
    }
}

fn black_density<T: Real>(d2: T, k: T, s: T) -> T {
    if d2.val().abs() <= 37. && (k.val() * s.val()).is_normal() {
        d2.norm_pdf() / (k * s)
    } else {
        (-d2 * 0.5 * d2 - k.ln() - s.ln() - 0.5 * std::f64::consts::TAU.ln()).exp()
    }
}

// Quadratic lift for a source exposing scalar quotes only. Work in units
// of one step, so neither the squared step nor its inverse needs to fit.
fn source_risk<T: Real>(
    src: &dyn SmileSectionSlice,
    strike: T,
    value: f64,
    gap: f64,
    sample: impl Fn(f64) -> f64,
) -> T {
    let v = T::from_f64(value);
    if !strike.has_nonzero_derivative_lanes() {
        return v;
    }
    let x = strike.val();
    let h = gap
        .max((x + src.shift()) * 1e-4)
        .max(x.abs() * (8. * f64::EPSILON));
    let l = (x - h).max(src.min_strike());
    let r = (x + h).min(src.max_strike()).min(f64::MAX);
    let (a, b) = if (x - l).min(r - x) >= 0.5 * h {
        (l, r)
    } else {
        let far = if r - x >= x - l { r } else { l };
        (x.midpoint(far), far)
    };
    if a == x || b == x || a == b {
        return v;
    }
    let da = sample(a) - value;
    let ratio = (b - x) / (a - x);
    let quad = ((sample(b) - value) / ratio - da) / (ratio - 1.);
    let u = (strike - x) / (a - x);
    v + u * (T::from_f64(da) + (u - 1.) * quad)
}

fn linear_increment<T: Real>(dx: T, (dv, width): (f64, f64)) -> T {
    mul_ratio(dx, T::from_f64(dv), T::from_f64(width))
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
    fit: KahaleInterpolation<f64>,
}

impl std::fmt::Debug for KahaleSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KahaleSmileSection")
            .field("forward", &self.forward)
            .field("expiry", &self.expiry)
            .field("shift", &self.shift)
            .field("interpolate_interior", &self.interpolate_interior)
            .field("left_index", &self.fit.left)
            .field("right_index", &self.fit.right)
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
        config.validate()?;
        validate_quotes(forward, expiry, config.shift, strikes, black_vols)?;
        let f = forward + config.shift;
        let calls = strikes.iter().zip(black_vols).map(|(&k, &vol)| {
            crate::black76_with_difference(f, k + config.shift, forward - k, vol, expiry, true)
        });
        Self::from_quotes(forward, expiry, strikes, calls, config, None, || {
            Ok(black_vols.to_vec())
        })
    }

    /// Builds a section from discounted calls. Only an unchanged core requires
    /// Black inversion. A quote exactly at discounted intrinsic has zero volatility.
    pub fn from_call_prices(
        forward: f64,
        expiry: f64,
        strikes: &[f64],
        call_prices: &[f64],
        discount: f64,
        mut config: KahaleSmileConfig,
    ) -> Result<Self, KahaleError> {
        config.discount = discount;
        config.validate()?;
        validate_quotes(forward, expiry, config.shift, strikes, call_prices)?;
        let vols = || {
            strikes
                .iter()
                .zip(call_prices)
                .map(|(&k, &price)| {
                    if price == discount * (forward - k).max(0.) {
                        return Ok(0.);
                    }
                    // Preserve the scalar root used by the source smile. A further
                    // Newton correction is visible in the finite-difference wings.
                    crate::OptionletModel::ShiftedLognormal {
                        shift: config.shift,
                    }
                    .solve_discounted([forward, k], None, expiry, [price, discount], true, |q| {
                        q.primal(0)
                    })
                    .map_err(|_| {
                        KahaleError::InvalidInput("call outside the invertible Black price range")
                    })
                })
                .collect()
        };
        Self::from_quotes(
            forward,
            expiry,
            strikes,
            call_prices.iter().map(|&c| c / discount),
            config,
            Some(call_prices),
            vols,
        )
    }

    fn from_quotes(
        forward: f64,
        expiry: f64,
        strikes: &[f64],
        calls: impl Iterator<Item = f64>,
        config: KahaleSmileConfig,
        cash_calls: Option<&[f64]>,
        vols: impl FnOnce() -> Result<Vec<f64>, KahaleError>,
    ) -> Result<Self, KahaleError> {
        let shift = config.shift;
        let source = if config.interpolate_interior {
            None
        } else {
            Some(Arc::new(InterpolatedBlackSmileSlice {
                forward,
                expiry,
                shift,
                strikes: strikes.to_vec(),
                vols: vols()?,
            }) as Arc<dyn SmileSectionSlice>)
        };
        let ks = std::iter::once(0.)
            .chain(strikes.iter().map(|k| k + shift))
            .collect();
        let cs = std::iter::once(forward + shift).chain(calls).collect();
        // Preserve the discounted time value before division can round it
        // away. Knot deletions during the fit leave the original grid intact.
        Self::build(source, forward, expiry, ks, cs, config, |ks| {
            let raw = cash_calls?;
            let i = strikes.partition_point(|&k| k + shift < ks);
            let k = *strikes.get(i)?;
            (k < forward).then(|| {
                quoted_time_value(forward, k, config.discount, raw[i], true).0 / config.discount
            })
        })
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
        config.validate()?;
        validate_smile(forward, expiry, shift)?;
        let (min_k, max_k) = (source.min_strike(), source.max_strike());
        if !min_k.is_finite() || min_k < -shift || max_k.is_nan() || max_k <= min_k {
            return Err(KahaleError::InvalidInput("invalid source strike bounds"));
        }
        let raw_m = moneyness_grid.unwrap_or(&DEFAULT_KAHALE_MONEYNESS_GRID);
        if raw_m.iter().any(|m| !m.is_finite() || *m < 0.) || raw_m.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(KahaleError::InvalidInput(
                "moneyness grid must be non-negative and strictly increasing",
            ));
        }
        let f_shifted = forward + shift;
        let mut k_shifted = vec![0.];
        let mut c_undisc = vec![f_shifted];
        for &m in raw_m {
            if m == 0. {
                continue;
            }
            let raw = if m == 1. {
                forward
            } else {
                m * f_shifted - shift
            };
            let k = raw.clamp(min_k, max_k);
            let ks = k + shift;
            if !ks.is_finite() {
                return Err(KahaleError::InvalidInput("nonfinite shifted strike"));
            }
            if k_shifted.last() != Some(&ks) {
                k_shifted.push(ks);
                c_undisc.push(source.option_price(k, true, 1.));
            }
        }
        let source = (!config.interpolate_interior).then_some(source);
        Self::build(source, forward, expiry, k_shifted, c_undisc, config, |_| {
            None
        })
    }

    fn build(
        source: Option<Arc<dyn SmileSectionSlice>>,
        forward: f64,
        expiry: f64,
        k_shifted: Vec<f64>,
        c_undisc: Vec<f64>,
        config: KahaleSmileConfig,
        put: impl Fn(f64) -> Option<f64>,
    ) -> Result<Self, KahaleError> {
        let f_shifted = forward + config.shift;
        let fit = KahaleInterpolation::fit_with_puts(k_shifted, c_undisc, config, put, |k| {
            let src = source.as_ref().ok_or(KahaleError::InvalidInput(
                "non-interpolated Kahale section requires a source smile",
            ))?;
            let strike = (k - config.shift).clamp(src.min_strike(), src.max_strike());
            Ok::<_, KahaleError>(src.digital_option_price(strike, true, 1., config.gap))
        })?;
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
            fit,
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
        self.fit.strikes[self.fit.left] - self.shift
    }

    #[inline]
    pub fn right_core_strike(&self) -> f64 {
        self.fit.strikes[self.fit.right] - self.shift
    }

    #[inline]
    pub fn core_indices(&self) -> (usize, usize) {
        (self.fit.left, self.fit.right)
    }

    #[inline]
    pub fn shifted_strike_grid(&self) -> &[f64] {
        &self.fit.strikes
    }

    #[inline]
    pub fn undiscounted_call_grid(&self) -> &[f64] {
        &self.fit.calls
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
                (self.forward - strike).max(0.)
            } else {
                (strike - self.forward).max(0.)
            };
            return discount * intrinsic;
        }
        if let Some(undisc) = self.fit.price(ks_raw, self.f_shifted, is_call) {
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
            let d = T::from_f64(self.forward) - strike;
            let intrinsic = if is_call {
                d.max_val(T::zero())
            } else {
                (-d).max_val(T::zero())
            };
            return discount * intrinsic;
        }
        if let Some(undisc) = self.fit.price_ad(ks, self.f_shifted, is_call) {
            discount * undisc.max_val(T::zero())
        } else {
            // Non-interpolated core: evaluate Black-76 with sticky-strike AD source volatility.
            let vol = self
                .implied_vol_ad(strike)
                .unwrap_or_else(|_| T::from_f64(self.volatility(strike.val())));
            crate::black76_price_with_difference(
                T::from_f64(self.f_shifted),
                ks,
                T::from_f64(self.forward) - strike,
                vol,
                T::from_f64(self.expiry),
                discount,
                is_call,
            )
        }
    }

    /// Implied shifted-Black volatility $\sigma(K)$ at `strike > -shift`.
    pub fn implied_vol(&self, strike: f64) -> Result<f64, VolError> {
        let ks = strike + self.shift;
        if !ks.is_finite() || ks <= 0.0 {
            return Err(VolError::InvalidInput);
        }
        let is_call = strike >= self.forward;
        if let Some(otm) = self.fit.price(ks, self.f_shifted, is_call) {
            if otm <= 0.0 {
                return Ok(0.0);
            }
            Otm {
                law: Distribution::Black {
                    gap: self.forward - strike,
                },
                forward: self.f_shifted,
                strike: ks,
                expiry: self.expiry,
                discount: 1.,
                premium: otm,
                call: is_call,
            }
            .primal(0)
        } else if let Some(src) = &self.source {
            let v = src.volatility(strike);
            if v.is_finite() && v >= 0. {
                Ok(v)
            } else {
                Err(VolError::InvalidInput)
            }
        } else {
            Err(VolError::SolverFailed)
        }
    }

    /// Generic AD implied shifted-Black volatility wrt `strike`.
    pub fn implied_vol_ad<T: Real>(&self, strike: T) -> Result<T, VolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(VolError::InvalidInput);
            }
            let sigma = self.implied_vol(strike.val())?;
            if sigma <= 0.0 {
                return Ok(T::zero());
            }
            let ks = strike + self.shift;
            let is_call = strike.val() >= self.forward;
            let out = if let Some(otm) = self.fit.price_ad(ks, self.f_shifted, is_call) {
                Otm {
                    law: Distribution::Black {
                        gap: T::from_f64(self.forward) - strike,
                    },
                    forward: T::from_f64(self.f_shifted),
                    strike: ks,
                    expiry: T::from_f64(self.expiry),
                    discount: T::one(),
                    premium: otm,
                    call: is_call,
                }
                .lift(sigma)?
            } else if let Some(src) = &self.source {
                if let Some(slope) = src.linear_volatility_increment(strike.val()) {
                    T::from_f64(sigma) + linear_increment(strike - strike.val(), slope)
                } else {
                    source_risk(src.as_ref(), strike, sigma, self.gap, |k| src.volatility(k))
                }
            } else {
                T::from_f64(sigma)
            };
            if !out.all_lanes_finite() {
                return Err(VolError::SolverFailed);
            }
            Ok(out)
        })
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
        if let Some(value) = self.fit.digital(ks, is_call) {
            discount * value.clamp(0., 1.)
        } else if let Some(src) = &self.source {
            src.digital_option_price(strike, is_call, discount, self.gap)
        } else {
            0.
        }
    }

    /// Undiscounted non-negative Breeden–Litzenberger risk-neutral density $c''(K) \ge 0$.
    pub fn density(&self, strike: f64) -> f64 {
        self.density_discounted(strike, 1.0)
    }

    /// Discounted risk-neutral density $D \cdot c''(K) \ge 0$.
    pub fn density_discounted(&self, strike: f64, discount: f64) -> f64 {
        discount * self.density_ad(strike)
    }

    /// Undiscounted density and strike risk. The source stencil applies at
    /// volatility kinks and to external smiles without a local linear segment.
    pub fn density_ad<T: Real>(&self, strike: T) -> T {
        let k = strike + self.shift;
        if k.val() <= 0. {
            return T::zero();
        }
        if let Some(value) = self.fit.density(k) {
            return value;
        }
        let Some(src) = &self.source else {
            return T::zero();
        };
        if let Some(slope) = src.linear_volatility_increment(strike.val()) {
            let v = src.volatility(strike.val());
            if v > 0. {
                // Twice differentiate C(K, s(K)) on a linear segment, r = K s'(K).
                let sqrt_t = self.expiry.sqrt();
                let s = (linear_increment(strike - strike.val(), slope) + v) * sqrt_t;
                let r = linear_increment(k, slope) * sqrt_t;
                let d2 = log_ratio(T::from_f64(self.f_shifted), k) / s - s * 0.5;
                let d1 = d2 + s;
                let factor = T::one() + d1 * r * (d2 * r + 2.);
                return (black_density(d2, k, s) * factor).max_val(T::zero());
            }
        }
        let gap = self.gap.max(k.val() * 1e-4);
        let sample = |x| src.density(x, 1., gap).max(0.);
        source_risk(src.as_ref(), strike, sample(strike.val()), gap, sample)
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
