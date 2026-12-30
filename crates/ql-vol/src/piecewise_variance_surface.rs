//! Piecewise arbitrage-checked Black variance surface (`PiecewiseBlackVarianceSurface`).
//!
//! Interpolates total Black variance linearly in expiry at fixed forward log-moneyness.
//! Optional checks sample a finite strike range. They include extrema of cubic
//! calendar spreads and local butterfly tests at smile knots. They do not
//! certify every strike, extrapolated wing or interpolated expiry.
//!
//! Reference: QuantLib `ql/termstructures/volatility/equityfx/piecewiseblackvariancesurface.{hpp,cpp}`
//! and Jim Gatheral & Antoine Jacquier (2014), *"Arbitrage-Free SVI Volatility Surfaces"*.

use crate::black::{VolError, black76_price, black76_undiscounted};
use crate::kahale_smile::{KahaleError, KahaleSmileConfig, KahaleSmileSection, SmileSectionSlice};
use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff, TapeScope};
use ql_math::{
    scaled_math::{log_ratio, mul_ratio, scaled_sqrt},
    solve_tridiagonal,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum PiecewiseSurfaceError {
    #[error("invalid surface input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid calendar date ({year:04}-{month:02}-{day:02})")]
    InvalidDate { year: i32, month: u8, day: u8 },
    #[error("static butterfly arbitrage at tenor {tenor_index} near strike {strike}")]
    ButterflyArbitrage { tenor_index: usize, strike: f64 },
    #[error(
        "calendar variance arbitrage at tenor pair ({tenor_index}, {}) at log-moneyness y = {log_moneyness}: w_next = {w_next} < w_curr = {w_curr}",
        tenor_index + 1
    )]
    CalendarArbitrage {
        tenor_index: usize,
        log_moneyness: f64,
        w_curr: f64,
        w_next: f64,
    },
    #[error(
        "strike {strike} outside smile domain [{min_strike}, {max_strike}] without extrapolation"
    )]
    StrikeOutOfBounds {
        strike: f64,
        min_strike: f64,
        max_strike: f64,
    },
    #[error("Kahale smile construction failed at tenor {tenor_index}: {source}")]
    Kahale {
        tenor_index: usize,
        source: KahaleError,
    },
    #[error("invalid Dupire local variance at (T={t}, K={strike})")]
    InvalidLocalVariance { t: f64, strike: f64 },
    #[error("volatility solver error: {0}")]
    Vol(#[from] VolError),
}

/// Lightweight proleptic Gregorian calendar date `(year, month, day)` for dated variance surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SurfaceDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    serial_days: i64,
}

impl SurfaceDate {
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Result<Self, PiecewiseSurfaceError> {
        if !(1..=12).contains(&month) {
            return Err(PiecewiseSurfaceError::InvalidDate { year, month, day });
        }
        let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
        let max_day = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if is_leap {
                    29
                } else {
                    28
                }
            }
            _ => unreachable!(),
        };
        if day == 0 || day > max_day {
            return Err(PiecewiseSurfaceError::InvalidDate { year, month, day });
        }
        // Howard Hinnant's exact civil-from-days bijection.
        let y = year as i64 - if month <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = month as u64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as u64 - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let serial_days = era * 146_097 + doe as i64 - 719_468;
        Ok(Self {
            year,
            month,
            day,
            serial_days,
        })
    }

    fn validate(self) -> Result<(), PiecewiseSurfaceError> {
        let Self {
            year, month, day, ..
        } = self;
        if Self::from_ymd(year, month, day)? != self {
            return Err(PiecewiseSurfaceError::InvalidDate { year, month, day });
        }
        Ok(())
    }

    #[inline]
    pub fn serial_days(self) -> i64 {
        self.serial_days
    }

    #[inline]
    pub fn year_fraction_act365f(self, end: Self) -> f64 {
        (end.serial_days - self.serial_days) as f64 / 365.0
    }
}

/// Cross-strike smile interpolation mode on each expiry pillar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceSmileInterpolation {
    /// Linear interpolation in total standard deviation $\sigma(K)\sqrt{T}$ across strike $K$
    /// with flat annual volatility outside `[k_min, k_max]` when extrapolation is enabled.
    LinearStdDev,
    /// $C^2$ natural cubic spline in total variance $w(y)$ over forward log-moneyness $y = \ln(K / F_j)$
    /// with Roger Lee slope-clamped linear wings ($|w'(y)| \le 2$).
    SmoothLogMoneynessVariance,
}

/// Construction and arbitrage-checking options for [`PiecewiseBlackVarianceSurface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiecewiseSurfaceConfig {
    pub smile_interpolation: SliceSmileInterpolation,
    pub check_butterfly_arbitrage: bool,
    pub check_calendar_arbitrage: bool,
    pub allow_extrapolation: bool,
    pub arbitrage_tolerance: f64,
}

impl Default for PiecewiseSurfaceConfig {
    fn default() -> Self {
        Self {
            smile_interpolation: SliceSmileInterpolation::SmoothLogMoneynessVariance,
            check_butterfly_arbitrage: true,
            check_calendar_arbitrage: true,
            allow_extrapolation: true,
            arbitrage_tolerance: 1e-10,
        }
    }
}

impl PiecewiseSurfaceConfig {
    pub fn quantlib_grid_default() -> Self {
        Self {
            smile_interpolation: SliceSmileInterpolation::LinearStdDev,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), PiecewiseSurfaceError> {
        if !self.arbitrage_tolerance.is_finite() || self.arbitrage_tolerance < 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "arbitrage tolerance must be finite and non-negative",
            ));
        }
        Ok(())
    }

    pub fn with_smile_interpolation(mut self, mode: SliceSmileInterpolation) -> Self {
        self.smile_interpolation = mode;
        self
    }

    pub fn with_butterfly_check(mut self, check: bool) -> Self {
        self.check_butterfly_arbitrage = check;
        self
    }

    pub fn with_calendar_check(mut self, check: bool) -> Self {
        self.check_calendar_arbitrage = check;
        self
    }

    pub fn with_extrapolation(mut self, allow: bool) -> Self {
        self.allow_extrapolation = allow;
        self
    }
}

fn section_vol(
    section: &dyn SmileSectionSlice,
    strike: f64,
    extrapolate: bool,
) -> Result<f64, PiecewiseSurfaceError> {
    // The domain check permits roundoff from exp(log(K/F)). Clamp that
    // last ulp before calling a section that enforces exact endpoints.
    let k = if extrapolate {
        strike
    } else {
        strike.clamp(section.min_strike(), section.max_strike())
    };
    let v = section.volatility(k);
    if !v.is_finite() || v < 0. {
        return Err(PiecewiseSurfaceError::InvalidInput(
            "invalid smile volatility",
        ));
    }
    Ok(v)
}

fn finite<T: Real>(value: T) -> Result<T, PiecewiseSurfaceError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(PiecewiseSurfaceError::InvalidInput(
            "non-finite surface value or sensitivity",
        ))
}

fn log_moneyness_probes() -> impl Iterator<Item = f64> {
    (-12..=12).map(|k| k as f64 * 0.05)
}

// Gatheral and Jacquier (2.1), also the denominator in Dupire's formula.
fn density_factor(y: f64, variance: Dual2<1>) -> f64 {
    crate::surface::durrleman_terms(y, variance.val, variance.d1[0], variance.d2[0][0]).1
}

// The annual variance may underflow or overflow before the time factor.
pub(crate) fn total_variance<T: Real>(v: T, t: T) -> T {
    if (v.val() * v.val()).is_normal() {
        v * v * t
    } else {
        T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [v, v, t])])
    }
}

// Keep the anchor quote separate from its spline increment. Even one
// ulp of rounding in v² can dominate a short forward variance.
#[derive(Clone, Copy)]
struct VarianceMark<T> {
    value: T,
    quote: T,
    offset: T,
    clock: T,
    annual: bool,
}

fn close_variances(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-5 * a.max(b)
}

impl<T: Real> VarianceMark<T> {
    fn quote(v: T, expiry: T) -> Self {
        Self {
            value: total_variance(v, expiry),
            quote: v,
            offset: T::zero(),
            clock: expiry,
            annual: true,
        }
    }

    fn difference(self, earlier: Self, left: T, right: T) -> T {
        let w = ScaledJetCoeff::from_f64(1.);
        let one = T::one();
        T::sum_products(&[
            (w, [self.quote, self.quote, right]),
            (w, [self.offset, one, right]),
            (-w, [earlier.quote, earlier.quote, left]),
            (-w, [earlier.offset, one, left]),
        ])
    }

    fn spread(self, earlier: Self) -> T {
        if close_variances(self.value.val(), earlier.value.val()) {
            self.difference(earlier, earlier.clock, self.clock)
        } else {
            self.value - earlier.value
        }
    }

    // (B*t1 - A*t0)/(t1-t0) = B + (B-A)*t0/(t1-t0).
    // If the annual marks coincide the slope is independent of both dates.
    fn annual_slope(self, earlier: Self, dt: T) -> Option<T> {
        if !self.annual || !earlier.annual {
            return None;
        }
        let rate = |m: Self| m.quote.val() * m.quote.val() + m.offset.val();
        let (a, b) = (rate(earlier), rate(self));
        if !close_variances(a, b) || !b.is_normal() || !a.is_normal() {
            return None;
        }
        if T::derivative_order() == 0
            && self.quote.val() == earlier.quote.val()
            && self.offset.val() == earlier.offset.val()
        {
            return Some(T::from_f64(b));
        }
        let adj = mul_ratio(b - a, earlier.clock.val(), dt.val());
        if !adj.is_finite() || adj < -0.5 * b {
            return None;
        }
        let change = self.difference(earlier, T::one(), T::one());
        Some(self.quote * self.quote + self.offset + mul_ratio(change, earlier.clock, dt))
    }
}

// Unlike a fixed interpolation grid, strike and expiry knots can themselves
// carry risk. Anchor at the nearer knot and form the scaled increment once.
pub(crate) fn linear_segment<T: Real>(x: T, a: T, b: T, left: T, right: T) -> T {
    let (a, b, left, right) = if (x.val() - a.val()).abs() <= (x.val() - b.val()).abs() {
        (a, b, left, right)
    } else {
        (b, a, right, left)
    };
    let (dx, width) = if (x.val() - a.val()).is_finite() && (b.val() - a.val()).is_finite() {
        (x - a, b - a)
    } else {
        (x * 0.5 - a * 0.5, b * 0.5 - a * 0.5)
    };
    if dx.val() == 0. && !dx.has_nonzero_derivative_lanes() {
        return left;
    }
    if (right.val() - left.val()).is_finite() {
        left + mul_ratio(right - left, dx, width)
    } else {
        mul_ratio(left, width - dx, width) + mul_ratio(right, dx, width)
    }
}

fn preserve_quote(w: f64, t: f64) -> bool {
    w < f64::MIN_POSITIVE || !(1e-60..=1e60).contains(&(w / t))
}

// Differentiate the annualized root directly if its intermediate variance
// or the square-root curvature would exceed the scalar exponent range.
pub(crate) fn sqrt_ratio<T: Real>(w: T, t: T) -> T {
    if w.val() <= 0.
        || [w.val(), t.val()]
            .iter()
            .all(|v| (1e-60..=1e60).contains(v))
    {
        return (w / t).sqrt();
    }
    let [a, b] = [w, t].map(|x| ScaledJetCoeff::from_f64(x.val()));
    let vol = scaled_sqrt(a / b);
    if T::derivative_order() > 2 {
        // Scale the variance to one before expanding the square root.
        let unit = ql_math::scaled_math::scaled_mul_ratio(w, T::one(), t, b / a).sqrt();
        return T::from_f64(vol.to_f64()) + T::sum_products(&[(vol, [unit - unit.val()])]);
    }
    let dw = vol * 0.5 / a;
    let dt = -vol * 0.5 / b;
    let cross = dt * 0.5 / a;
    T::lift_jet2(
        &[w, t],
        vol.to_f64(),
        &Jet2Term {
            grad: [dw, dt],
            hess: [[-dw * 0.5 / a, cross], [cross, -dt * 1.5 / b]],
        },
    )
}

// Preserve the original ratio when mapping a strike across tenors.
// Rebuilding K via F exp(log(K/F)) can move it to an adjacent knot.
#[derive(Clone, Copy)]
enum Moneyness<T> {
    Log(T),
    Ratio(T, T),
}

impl<T: Real> Moneyness<T> {
    fn log(self) -> T {
        match self {
            Self::Log(y) => y,
            Self::Ratio(k, f) => log_ratio(k, f),
        }
    }
    fn strike(self, forward: T) -> T {
        match self {
            Self::Ratio(k, f) => mul_ratio(k, forward, f),
            Self::Log(y) if y.val().abs() <= 0.5 => forward.mul_add(y.exp_m1(), forward),
            Self::Log(y) if y.val().abs() > 700. => (forward.ln() + y).exp(),
            Self::Log(y) => forward * y.exp(),
        }
    }
}

#[derive(Clone, Copy)]
struct CalendarProbe {
    y: f64,
    knot: Option<(usize, usize)>,
}

impl CalendarProbe {
    fn fixed(y: f64) -> Self {
        Self { y, knot: None }
    }
    // A coincident knot from an unrelated tenor may have survived
    // deduplication. Use the first matching knot in the binding pair.
    fn for_pair<T: Real>(self, slices: &[PiecewiseSmileSlice<T>], j: usize) -> Self {
        if self
            .knot
            .is_none_or(|(owner, _)| (j..=j + 1).contains(&owner))
        {
            return self;
        }
        for i in [j, j + 1] {
            let slice = &slices[i];
            let index = match &slice.backend {
                SliceBackend::LinearStdDev { strikes, .. } => strikes
                    .iter()
                    .position(|k| log_ratio(k.val(), slice.forward.val()) == self.y),
                SliceBackend::CubicLogMoneyness { y_nodes, .. } => {
                    y_nodes.iter().position(|y| y.val() == self.y)
                }
                _ => None,
            };
            if let Some(index) = index {
                return Self {
                    knot: Some((i, index)),
                    ..self
                };
            }
        }
        self
    }

    fn point<T: Real, U: Real>(
        self,
        slices: &[PiecewiseSmileSlice<T>],
        lift: impl Fn(T) -> U,
    ) -> Moneyness<U> {
        if let Some((j, i)) = self.knot {
            let slice = &slices[j];
            match &slice.backend {
                SliceBackend::LinearStdDev { strikes, .. } => {
                    return Moneyness::Ratio(lift(strikes[i]), lift(slice.forward));
                }
                SliceBackend::CubicLogMoneyness { y_nodes, .. } => {
                    return Moneyness::Log(lift(y_nodes[i]));
                }
                _ => {}
            }
        }
        Moneyness::Log(U::from_f64(self.y))
    }
}

#[derive(Clone)]
enum SliceBackend<T: Real> {
    LinearStdDev {
        strikes: Vec<T>,
        vols: Vec<T>,
    },
    CubicLogMoneyness {
        y_nodes: Vec<T>,
        annual: bool,
        w_nodes: Vec<T>,
        w_second: Vec<T>,
        quotes: Vec<(T, T)>,
        left_slope: T,
        right_slope: T,
    },
    ExternalSection {
        section: Arc<dyn SmileSectionSlice>,
    },
    KahaleSection {
        section: Arc<KahaleSmileSection>,
    },
}

impl<T: Real> std::fmt::Debug for SliceBackend<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LinearStdDev { strikes, .. } => f
                .debug_struct("LinearStdDev")
                .field("n_strikes", &strikes.len())
                .finish(),
            Self::CubicLogMoneyness { y_nodes, .. } => f
                .debug_struct("CubicLogMoneyness")
                .field("n_nodes", &y_nodes.len())
                .finish(),
            Self::ExternalSection { section } => f
                .debug_struct("ExternalSection")
                .field("expiry", &section.expiry())
                .finish(),
            Self::KahaleSection { section } => f
                .debug_struct("KahaleSection")
                .field("section", section)
                .finish(),
        }
    }
}

/// Single-expiry smile pillar inside [`PiecewiseBlackVarianceSurface`].
#[derive(Debug, Clone)]
pub struct PiecewiseSmileSlice<T: Real = f64> {
    expiry: T,
    forward: T,
    backend: SliceBackend<T>,
}

impl<T: Real> PiecewiseSmileSlice<T> {
    pub fn from_strikes_and_vols(
        tenor_index: usize,
        expiry: T,
        forward: T,
        strikes: &[T],
        black_vols: &[T],
        config: &PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| {
            Self::build(tenor_index, expiry, forward, strikes, black_vols, config)
        })
    }

    fn build(
        tenor_index: usize,
        expiry: T,
        forward: T,
        strikes: &[T],
        black_vols: &[T],
        config: &PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        config.validate()?;
        if !expiry.all_lanes_finite()
            || expiry.val() <= 0.0
            || !forward.all_lanes_finite()
            || forward.val() <= 0.0
        {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "slice expiry and forward must be finite and strictly positive",
            ));
        }
        if strikes.is_empty() || strikes.len() != black_vols.len() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "slice strikes and black_vols must be non-empty and match in length",
            ));
        }
        if strikes
            .iter()
            .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
            || strikes.windows(2).any(|w| w[1].val() <= w[0].val())
        {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "slice strikes must be finite, strictly positive, and strictly increasing",
            ));
        }
        if black_vols
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
        {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "slice Black volatilities must be finite and non-negative",
            ));
        }

        let backend = match config.smile_interpolation {
            SliceSmileInterpolation::LinearStdDev => {
                // All strikes share √T. Keeping annual marks avoids losing
                // the quote when even the standard deviation is subnormal.
                if black_vols
                    .iter()
                    .any(|v| !(v.val() * expiry.val().sqrt()).is_finite())
                {
                    return Err(PiecewiseSurfaceError::InvalidInput(
                        "non-finite standard deviation",
                    ));
                }
                SliceBackend::LinearStdDev {
                    strikes: strikes.to_vec(),
                    vols: black_vols.to_vec(),
                }
            }
            SliceSmileInterpolation::SmoothLogMoneynessVariance => {
                let n = strikes.len();
                let y_nodes: Vec<T> = strikes
                    .iter()
                    .map(|&k| finite(log_ratio(k, forward)))
                    .collect::<Result<_, _>>()?;
                if y_nodes.windows(2).any(|p| p[0].val() >= p[1].val()) {
                    return Err(PiecewiseSurfaceError::InvalidInput(
                        "indistinguishable log-moneyness knots",
                    ));
                }
                // Natural splines are homogeneous. Leave a common expiry
                // outside the solve when annual variances are well scaled.
                let annual = black_vols.iter().all(|v| {
                    let w = v.val() * v.val() * expiry.val();
                    (v.val() == 0. && !v.has_extreme_derivative_lanes())
                        || (w.is_normal() && !preserve_quote(w, expiry.val()))
                });
                let clock = if annual { expiry } else { T::one() };
                let w_nodes: Vec<T> = black_vols
                    .iter()
                    .map(|&v| {
                        finite(if annual {
                            v * v
                        } else {
                            total_variance(v, expiry)
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let mut w_second = vec![T::zero(); n];
                if n > 2 {
                    let m = n - 2;
                    let mut lo = vec![T::zero(); m.saturating_sub(1)];
                    let mut di = vec![T::zero(); m];
                    let mut up = vec![T::zero(); m.saturating_sub(1)];
                    let mut rhs = vec![T::zero(); m];
                    let mut prev_h = y_nodes[1] - y_nodes[0];
                    let mut prev_sec = (w_nodes[1] - w_nodes[0]) / prev_h;
                    for i in 1..n - 1 {
                        let h1 = y_nodes[i + 1] - y_nodes[i];
                        let sec = (w_nodes[i + 1] - w_nodes[i]) / h1;
                        let j = i - 1;
                        if j > 0 {
                            lo[j - 1] = prev_h;
                        }
                        di[j] = (prev_h + h1) * 2.0;
                        if j + 1 < m {
                            up[j] = h1;
                        }
                        rhs[j] = (sec - prev_sec) * 6.0;
                        prev_h = h1;
                        prev_sec = sec;
                    }
                    let mut scratch = vec![T::zero(); m];
                    solve_tridiagonal(&lo, &di, &up, &rhs, &mut w_second[1..n - 1], &mut scratch);
                    if w_second.iter().any(|w| !w.all_lanes_finite()) {
                        return Err(PiecewiseSurfaceError::InvalidInput(
                            "non-finite smile spline",
                        ));
                    }
                }
                let (left_slope, right_slope) = if n >= 2 {
                    let h0 = y_nodes[1] - y_nodes[0];
                    let s_l_raw = (w_nodes[1] - w_nodes[0]) / h0
                        - h0 * (w_second[0] * 2.0 + w_second[1]) / 6.0;
                    let hn = y_nodes[n - 1] - y_nodes[n - 2];
                    let s_r_raw = (w_nodes[n - 1] - w_nodes[n - 2]) / hn
                        + hn * (w_second[n - 2] + w_second[n - 1] * 2.0) / 6.0;
                    // Clamp asymptotic total-variance slopes into Roger Lee's moment-finite range [-1.95, 0] and [0, 1.95].
                    let cap = T::from_f64(1.95) / clock;
                    let left_s = finite(s_l_raw)?.min_val(T::zero()).max_val(-cap);
                    let right_s = finite(s_r_raw)?.max_val(T::zero()).min_val(cap);
                    (left_s, right_s)
                } else {
                    (T::zero(), T::zero())
                };
                SliceBackend::CubicLogMoneyness {
                    y_nodes,
                    annual,
                    w_second,
                    quotes: strikes
                        .iter()
                        .copied()
                        .zip(black_vols.iter().copied())
                        .collect(),
                    w_nodes,
                    left_slope,
                    right_slope,
                }
            }
        };

        let slice = Self {
            expiry,
            forward,
            backend,
        };

        if config.check_butterfly_arbitrage {
            slice.verify_butterfly_convexity(tenor_index, strikes, config.arbitrage_tolerance)?;
        }
        Ok(slice)
    }

    #[inline]
    pub fn expiry(&self) -> T {
        self.expiry
    }

    #[inline]
    pub fn forward(&self) -> T {
        self.forward
    }

    pub fn strike_bounds(&self) -> (f64, f64) {
        match &self.backend {
            SliceBackend::LinearStdDev { strikes, .. } => (
                strikes[0].val(),
                strikes.last().expect("non-empty strikes").val(),
            ),
            SliceBackend::CubicLogMoneyness { quotes, .. } => {
                (quotes[0].0.val(), quotes[quotes.len() - 1].0.val())
            }
            SliceBackend::ExternalSection { section } => {
                (section.min_strike(), section.max_strike())
            }
            SliceBackend::KahaleSection { section } => (section.min_strike(), section.max_strike()),
        }
    }

    fn check_strike(&self, strike: f64) -> Result<(), PiecewiseSurfaceError> {
        let (k_min, k_max) = self.strike_bounds();
        let roundoff = 64. * f64::EPSILON * strike.abs();
        if !strike.is_finite() || strike < k_min - roundoff || strike > k_max + roundoff {
            return Err(PiecewiseSurfaceError::StrikeOutOfBounds {
                strike,
                min_strike: k_min,
                max_strike: k_max,
            });
        }
        Ok(())
    }

    fn log_bounds(&self) -> (f64, f64) {
        let (lo, hi) = self.strike_bounds();
        let f = self.forward.val();
        (
            if lo > 0. {
                log_ratio(lo, f)
            } else {
                f64::NEG_INFINITY
            },
            if hi.is_finite() {
                log_ratio(hi, f)
            } else {
                f64::INFINITY
            },
        )
    }

    pub fn variance_at_log_moneyness(
        &self,
        y: T,
        allow_extrapolation: bool,
    ) -> Result<T, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| {
            self.interpolate(Moneyness::Log(y), allow_extrapolation, |x| x)
        })
    }

    fn linear_vol<U: Real>(strikes: &[T], vols: &[T], strike: U, lift: impl Fn(T) -> U) -> U {
        let last = strikes.len() - 1;
        if last == 0 || strike.val() <= strikes[0].val() {
            return lift(vols[0]);
        }
        if strike.val() >= strikes[last].val() {
            return lift(vols[last]);
        }
        let i = strikes.partition_point(|k| k.val() <= strike.val()) - 1;
        linear_segment(
            strike,
            lift(strikes[i]),
            lift(strikes[i + 1]),
            lift(vols[i]),
            lift(vols[i + 1]),
        )
    }

    fn original_vol<U: Real>(
        &self,
        point: Moneyness<U>,
        extrapolate: bool,
        lift: impl Fn(T) -> U + Copy,
    ) -> Result<Option<U>, PiecewiseSurfaceError> {
        Ok(match &self.backend {
            SliceBackend::LinearStdDev { strikes, vols } => Some(Self::linear_vol(
                strikes,
                vols,
                point.strike(lift(self.forward)),
                lift,
            )),
            SliceBackend::CubicLogMoneyness {
                y_nodes,
                w_nodes,
                quotes,
                ..
            } => {
                if y_nodes.len() == 1 {
                    return Ok(Some(lift(quotes[0].1)));
                }
                let y = point.log();
                if let Some((_, &(_, v))) = quotes.iter().enumerate().find(|&(i, &(_, v))| {
                    y_nodes[i].val() == y.val()
                        && (v.val() == 0. || !(y - lift(y_nodes[i])).has_nonzero_derivative_lanes())
                }) {
                    return Ok(Some(lift(v)));
                }
                // If the whole slice underflows, spline the same annual
                // quotes in a common unit. Undo it inside the root so a
                // representable volga never needs a larger intermediate.
                if w_nodes.iter().any(|w| w.val() >= f64::MIN_POSITIVE) {
                    return Ok(None);
                }
                let peak = quotes.iter().map(|q| q.1.val()).fold(0., f64::max);
                if peak == 0. {
                    return Ok(None);
                }
                let scale = if peak < 1e-300 {
                    1e180
                } else {
                    (f64::EPSILON / peak).min(1e148)
                };
                let (strikes, vols): (Vec<_>, Vec<_>) = quotes
                    .iter()
                    .map(|&(k, v)| (lift(k), lift(v) * scale))
                    .unzip();
                let scaled = PiecewiseSmileSlice::build(
                    0,
                    U::one(),
                    lift(self.forward),
                    &strikes,
                    &vols,
                    &PiecewiseSurfaceConfig::default().with_butterfly_check(false),
                )?;
                let w = scaled.interpolate(point, true, |x| x)?;
                Some(if (scale * scale).is_finite() {
                    sqrt_ratio(w, U::from_f64(scale * scale))
                } else {
                    w.sqrt() / scale
                })
            }
            SliceBackend::ExternalSection { section } => {
                let k = point.strike(lift(self.forward)).val();
                let v = section_vol(section.as_ref(), k, extrapolate)?;
                Some(U::from_f64(mul_ratio(
                    v,
                    section.expiry().sqrt(),
                    self.expiry.val().sqrt(),
                )))
            }
            SliceBackend::KahaleSection { section } => {
                Some(section.implied_vol_ad(point.strike(lift(self.forward)))?)
            }
        })
    }

    // Use one interpolation path for market jets, primal arbitrage probes
    // and Dupire's independent log-moneyness jet.
    fn interpolate<U: Real>(
        &self,
        point: Moneyness<U>,
        extrapolate: bool,
        lift: impl Fn(T) -> U,
    ) -> Result<U, PiecewiseSurfaceError> {
        self.mark(point, extrapolate, lift).map(|m| m.value)
    }

    fn mark<U: Real>(
        &self,
        point: Moneyness<U>,
        extrapolate: bool,
        lift: impl Fn(T) -> U,
    ) -> Result<VarianceMark<U>, PiecewiseSurfaceError> {
        if let Moneyness::Log(y) = point {
            finite(y)?;
        }
        let strike =
            if extrapolate && matches!(self.backend, SliceBackend::CubicLogMoneyness { .. }) {
                U::zero()
            } else {
                point.strike(lift(self.forward))
            };
        if !extrapolate {
            self.check_strike(strike.val())?;
        }
        let mark = match &self.backend {
            SliceBackend::LinearStdDev { strikes, vols } => {
                let v = Self::linear_vol(strikes, vols, strike, &lift);
                VarianceMark::quote(v, lift(self.expiry))
            }
            SliceBackend::CubicLogMoneyness {
                y_nodes,
                annual,
                w_nodes,
                w_second,
                left_slope,
                right_slope,
                quotes,
            } => {
                let y = finite(point.log())?;
                let last = y_nodes.len() - 1;
                let (i, offset) = if last == 0 {
                    (0, U::zero())
                } else if y.val() <= y_nodes[0].val() {
                    (0, lift(*left_slope) * (y - lift(y_nodes[0])))
                } else if y.val() >= y_nodes[last].val() {
                    (last, lift(*right_slope) * (y - lift(y_nodes[last])))
                } else {
                    let i = y_nodes.partition_point(|yn| yn.val() <= y.val()) - 1;
                    let (lo, hi) = (lift(y_nodes[i]), lift(y_nodes[i + 1]));
                    let h = hi - lo;
                    let a = (hi - y) / h;
                    let b = (y - lo) / h;
                    let correction = ((a * a * a - a) * lift(w_second[i])
                        + (b * b * b - b) * lift(w_second[i + 1]))
                        * (h * h / 6.);
                    let (near, far, u) = if a.val() >= b.val() {
                        (i, i + 1, b)
                    } else {
                        (i + 1, i, a)
                    };
                    (
                        near,
                        (lift(w_nodes[far]) - lift(w_nodes[near])) * u + correction,
                    )
                };
                let w = finite(lift(w_nodes[i]) + offset)?;
                if *annual && w.val() >= 0. {
                    let clock = lift(self.expiry);
                    VarianceMark {
                        value: w * clock,
                        quote: lift(quotes[i].1),
                        offset,
                        clock,
                        annual: true,
                    }
                } else {
                    let w = w.max_val(U::zero());
                    VarianceMark {
                        value: w,
                        quote: U::zero(),
                        offset: w,
                        clock: U::one(),
                        annual: false,
                    }
                }
            }
            SliceBackend::ExternalSection { section } => {
                let v = section_vol(section.as_ref(), finite(strike)?.val(), extrapolate)?;
                let mut quote = VarianceMark::quote(U::from_f64(v), U::from_f64(section.expiry()));
                quote.annual = section.expiry() == self.expiry.val();
                quote
            }
            SliceBackend::KahaleSection { section } => {
                let iv = section.implied_vol_ad(strike)?;
                VarianceMark::quote(iv, lift(self.expiry))
            }
        };
        finite(mark.value)?;
        Ok(mark)
    }

    // On a common knot interval the calendar spread is cubic. Its derivative
    // in the centered coordinate u = (y - mid) / half is a quadratic.
    fn calendar_trough<U: Real>(
        &self,
        later: &Self,
        lo: f64,
        hi: f64,
        lift: impl Fn(T) -> U,
    ) -> Option<U> {
        let mid = lo.midpoint(hi);
        let half = hi.midpoint(-lo);
        let gradient = |slice: &Self| {
            let SliceBackend::CubicLogMoneyness {
                y_nodes,
                annual,
                w_nodes,
                w_second,
                left_slope,
                right_slope,
                ..
            } = &slice.backend
            else {
                return None;
            };
            let clock = if *annual {
                lift(slice.expiry)
            } else {
                U::one()
            };
            let j = y_nodes.partition_point(|k| k.val() <= mid);
            if j == 0 || j == y_nodes.len() {
                let slope = if j == 0 { *left_slope } else { *right_slope };
                return Some([U::zero(), U::zero(), lift(slope) * clock]);
            }
            let y0 = lift(y_nodes[j - 1]);
            let h = lift(y_nodes[j]) - y0;
            let r = (U::from_f64(mid) - y0) / h;
            let l = U::one() - r;
            let d0 = lift(w_second[j - 1]);
            let d1 = lift(w_second[j]);
            let secant = (lift(w_nodes[j]) - lift(w_nodes[j - 1])) / h;
            Some(
                [
                    (d1 - d0) * (U::from_f64(half) / h) * (half * 0.5),
                    (l * d0 + r * d1) * half,
                    secant + h / 6. * ((U::one() - l * l * 3.) * d0 + (r * r * 3. - 1.) * d1),
                ]
                .map(|v| v * clock),
            )
        };
        let first = gradient(self)?;
        let last = gradient(later)?;
        let slopes: [U; 3] = std::array::from_fn(|i| last[i] - first[i]);
        let scale = slopes.iter().map(|x| x.val().abs()).fold(0., f64::max);
        if scale == 0. {
            return None;
        }
        let [a, b, c] = slopes.map(|x| x / scale);
        let disc = b * b - a * c * 4.;
        if disc.val() <= 0. {
            return None;
        }
        // Select the root with positive curvature, using the conjugate to
        // avoid cancellation and to include a linear derivative (a = 0).
        let u = if b.val() > 0. {
            -c * 2. / (b + disc.sqrt())
        } else if a.val() != 0. {
            (disc.sqrt() - b) / (a * 2.)
        } else {
            return None;
        };
        if (u.val().abs() - 1.).abs() <= 32. * f64::EPSILON {
            // A stationary knot and its solved root can differ by roundoff.
            // Keep the knot's value and the root's motion with market quotes.
            let knot = if u.val() < 0. { lo } else { hi };
            return Some((u - u.val()) * half + knot);
        }
        (u.val().abs() < 1.).then(|| u * half + mid)
    }

    // A unit perturbation in log strike gives dK/dy = d²K/dy² = K.
    // Keep the original strike at exact nodes of linear or Kahale smiles.
    fn jet_point(&self, k: f64, f: f64, y: f64) -> Moneyness<Dual2<1>> {
        match self.backend {
            SliceBackend::CubicLogMoneyness { .. } => Moneyness::Log(Dual2::variable(y, 0)),
            _ => Moneyness::Ratio(
                Dual2 {
                    val: k,
                    d1: [k],
                    d2: [[k]],
                },
                Dual2::from_value(f),
            ),
        }
    }

    fn verify_butterfly_convexity(
        &self,
        tenor_index: usize,
        input_strikes: &[T],
        tol: f64,
    ) -> Result<(), PiecewiseSurfaceError> {
        if input_strikes.len() < 2 {
            return Ok(());
        }
        let f = self.forward.val();
        let mut strikes: Vec<_> = input_strikes.iter().map(|k| k.val()).collect();
        if let SliceBackend::LinearStdDev { vols, .. } = &self.backend {
            // A downward jump in call slope gives a negative point mass.
            let root = self.expiry.val().sqrt();
            for (ks, vs) in strikes.windows(3).zip(vols.windows(3)) {
                let v = vs[1].val() * root;
                if v == 0. {
                    continue;
                }
                let left = (v - vs[0].val() * root) / (ks[1] - ks[0]);
                let right = (vs[2].val() * root - v) / (ks[2] - ks[1]);
                let d1 = log_ratio(f, ks[1]) / v + 0.5 * v;
                let jump = f * d1.norm_pdf() * (right - left);
                if !jump.is_finite() || jump < -tol {
                    return Err(PiecewiseSurfaceError::ButterflyArbitrage {
                        tenor_index,
                        strike: ks[1],
                    });
                }
            }
        }
        let first = strikes[0];
        let width = strikes[strikes.len() - 1] - first;
        strikes.extend(
            input_strikes
                .windows(2)
                .map(|w| w[0].val().midpoint(w[1].val())),
        );
        strikes.extend((1..24).map(|i| first + width * (i as f64 / 24.)));
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();

        // Start at C(0) = F. Compute vertical spreads from OTM premiums
        // and exact intrinsic differences to preserve deep ITM slopes.
        let (mut prev_k, mut prev_otm, mut prev_slope, mut prev_err) = (0_f64, 0., -1., 0.);
        for k in strikes {
            let y = log_ratio(k, f);
            let w = if matches!(
                self.backend,
                SliceBackend::CubicLogMoneyness { .. } | SliceBackend::LinearStdDev { .. }
            ) {
                let jet = self.interpolate(self.jet_point(k, f, y), true, |x| {
                    Dual2::from_value(x.val())
                })?;
                if jet.val > 0. {
                    let g = density_factor(y, jet);
                    if !g.is_finite() || g < -tol {
                        return Err(PiecewiseSurfaceError::ButterflyArbitrage {
                            tenor_index,
                            strike: k,
                        });
                    }
                }
                jet.val
            } else {
                self.interpolate(Moneyness::Ratio(k, f), true, |x| x.val())?
            };
            let otm = black76_undiscounted(f, k, w.sqrt(), 1., k >= f);
            let dk = k - prev_k;
            let slope = (otm - prev_otm - (k.min(f) - prev_k.min(f))) / dk;
            let err = 16. * f64::EPSILON * (f.min(k) / dk);
            if !slope.is_finite()
                || slope < -1. - tol - err
                || slope > tol + err
                || slope < prev_slope - tol - prev_err - err
            {
                return Err(PiecewiseSurfaceError::ButterflyArbitrage {
                    tenor_index,
                    strike: k,
                });
            }
            (prev_k, prev_otm, prev_slope, prev_err) = (k, otm, slope, err);
        }
        Ok(())
    }
}

/// Arbitrage-checked piecewise Black variance surface interpolating $w(T, y)$ along forward log-moneyness $y = \ln(K / F(T))$.
#[derive(Debug, Clone)]
pub struct PiecewiseBlackVarianceSurface<T: Real = f64> {
    reference_date: Option<SurfaceDate>,
    dates: Vec<SurfaceDate>,
    times: Vec<T>,
    forwards: Vec<T>,
    spot_forward: T,
    slices: Vec<PiecewiseSmileSlice<T>>,
    config: PiecewiseSurfaceConfig,
    min_calendar_spread: T,
}

impl<T: Real> PiecewiseBlackVarianceSurface<T> {
    /// Builds a surface from sorted positive `times`, per-expiry `forwards`, and ragged or uniform `(strikes, black_vols)` slices.
    pub fn from_tenor_slices(
        spot_forward: T,
        times: &[T],
        forwards: &[T],
        strikes_per_tenor: &[Vec<T>],
        vols_per_tenor: &[Vec<T>],
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        if strikes_per_tenor.len() != vols_per_tenor.len() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "strike and volatility slice counts must match",
            ));
        }
        let rows = strikes_per_tenor.iter().zip(vols_per_tenor);
        Self::from_rows(spot_forward, times, forwards, rows, config)
    }

    fn from_rows<S: AsRef<[T]>, V: AsRef<[T]>>(
        spot_forward: T,
        times: &[T],
        forwards: &[T],
        rows: impl ExactSizeIterator<Item = (S, V)>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        if times.is_empty() || forwards.len() != times.len() || rows.len() != times.len() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "times, forwards, strikes_per_tenor, and vols_per_tenor must be non-empty and match in length",
            ));
        }
        if !spot_forward.all_lanes_finite() || spot_forward.val() <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "spot_forward must be finite and strictly positive",
            ));
        }
        validate_sorted_positive_times(times)?;

        TapeScope::rollback_on_err(|| {
            let mut slices = Vec::with_capacity(times.len());
            let mut y_probe = Vec::new();
            for (j, (strikes, vols)) in rows.enumerate() {
                let strikes = strikes.as_ref();
                slices.push(PiecewiseSmileSlice::build(
                    j,
                    times[j],
                    forwards[j],
                    strikes,
                    vols.as_ref(),
                    &config,
                )?);
                y_probe.extend(strikes.iter().enumerate().map(|(i, k)| CalendarProbe {
                    y: log_ratio(k.val(), forwards[j].val()),
                    knot: Some((j, i)),
                }));
            }
            Self::assemble(spot_forward, slices, y_probe, config)
        })
    }

    /// Uses the matrix orientation of QuantLib `PiecewiseBlackVarianceSurface::makeFromGrid`.
    /// The entry `vols_strike_by_tenor[i][j]` is indexed by `i = strike` (row) and `j = tenor` (column).
    pub fn make_from_grid(
        spot_forward: T,
        times: &[T],
        forwards: &[T],
        strikes: &[T],
        vols_strike_by_tenor: &[Vec<T>],
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        if strikes.is_empty() || vols_strike_by_tenor.len() != strikes.len() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "vols_strike_by_tenor row count must match strikes.len()",
            ));
        }
        let m = times.len();
        if m == 0 || vols_strike_by_tenor.iter().any(|row| row.len() != m) {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "vols_strike_by_tenor column count must match times.len()",
            ));
        }
        let rows = (0..m).map(|j| {
            let vols = vols_strike_by_tenor
                .iter()
                .map(|row| row[j])
                .collect::<Vec<_>>();
            (strikes, vols)
        });
        Self::from_rows(spot_forward, times, forwards, rows, config)
    }

    /// Dated rectangular grid constructor using [`SurfaceDate`] and Actual/365 (Fixed) year fractions.
    pub fn from_dated_grid(
        reference_date: SurfaceDate,
        dates: &[SurfaceDate],
        spot_forward: T,
        forwards: &[T],
        strikes: &[T],
        vols_strike_by_tenor: &[Vec<T>],
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        let times = expiry_times(reference_date, dates)?;
        let mut surf = Self::make_from_grid(
            spot_forward,
            &times,
            forwards,
            strikes,
            vols_strike_by_tenor,
            config,
        )?;
        surf.reference_date = Some(reference_date);
        surf.dates = dates.to_vec();
        Ok(surf)
    }

    fn assemble(
        spot_forward: T,
        slices: Vec<PiecewiseSmileSlice<T>>,
        mut y_probe: Vec<CalendarProbe>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        y_probe.extend(log_moneyness_probes().map(CalendarProbe::fixed));
        y_probe.sort_by(|a, b| a.y.total_cmp(&b.y));
        y_probe.dedup_by(|a, b| a.y == b.y);

        let min_calendar_spread = Self::calendar_minimum(&slices, &y_probe, config)?;
        Ok(Self {
            reference_date: None,
            dates: Vec::new(),
            times: slices.iter().map(|s| s.expiry).collect(),
            forwards: slices.iter().map(|s| s.forward).collect(),
            spot_forward,
            slices,
            config,
            min_calendar_spread,
        })
    }

    fn calendar_minimum(
        slices: &[PiecewiseSmileSlice<T>],
        y_probe: &[CalendarProbe],
        config: PiecewiseSurfaceConfig,
    ) -> Result<T, PiecewiseSurfaceError> {
        let restricted = !config.allow_extrapolation
            && matches!(slices[0].backend, SliceBackend::ExternalSection { .. });
        if slices.len() == 1 {
            return slices[0].interpolate(Moneyness::Log(T::zero()), !restricted, |x| x);
        }
        // Keep rejected candidates off the caller's tape. At ties, prefer
        // the first minimum in the original tenor and probe order.
        let mut best = (f64::INFINITY, 0, CalendarProbe::fixed(0.), None);
        for (j, pair) in slices.windows(2).enumerate() {
            let mut inspect = |probe: CalendarProbe, bracket| {
                let point = probe.point(slices, |x| x.val());
                let early = pair[0].mark(point, !restricted, |x| x.val())?;
                let late = pair[1].mark(point, !restricted, |x| x.val())?;
                let spread = finite(late.spread(early))?;
                let (w_curr, w_next) = (early.value, late.value);
                if spread < best.0 {
                    best = (spread, j, probe, bracket);
                } else if j == best.1 && probe.y == best.2.y && best.3.is_none() {
                    best.3 = bracket;
                }
                if config.check_calendar_arbitrage && spread < -config.arbitrage_tolerance {
                    return Err(PiecewiseSurfaceError::CalendarArbitrage {
                        tenor_index: j,
                        log_moneyness: probe.y,
                        w_curr,
                        w_next,
                    });
                }
                Ok(())
            };
            let mut probes = y_probe;
            let mut end = None;
            if !config.allow_extrapolation {
                let (a, b) = pair[0].log_bounds();
                let (c, d) = pair[1].log_bounds();
                let (lo, hi) = (a.max(c), b.min(d));
                if lo > hi {
                    return Err(PiecewiseSurfaceError::InvalidInput(
                        "adjacent smiles have no common forward moneyness",
                    ));
                }
                let left = probes.partition_point(|p| p.y < lo);
                let right = probes.partition_point(|p| p.y <= hi);
                probes = &probes[left..right];
                // Native endpoints are live quote knots. External sections
                // supply their own bounds independently of the probe grid.
                if lo.is_finite() && probes.first().is_none_or(|p| p.y != lo) {
                    inspect(CalendarProbe::fixed(lo), None)?;
                }
                if hi.is_finite() && hi != lo && probes.last().is_none_or(|p| p.y != hi) {
                    end = Some(hi);
                }
            }
            for &probe in probes {
                inspect(probe, None)?;
            }
            if let Some(y) = end {
                inspect(CalendarProbe::fixed(y), None)?;
            }
            for interval in probes.windows(2) {
                let (lo, hi) = (interval[0].y, interval[1].y);
                if let Some(y) = pair[0].calendar_trough(&pair[1], lo, hi, |v| v.val()) {
                    inspect(CalendarProbe::fixed(y), Some((lo, hi)))?;
                }
            }
        }
        let (spread, j, probe, bracket) = best;
        let (early, late) = (&slices[j], &slices[j + 1]);
        if matches!(
            early.backend,
            SliceBackend::ExternalSection { .. } | SliceBackend::KahaleSection { .. }
        ) {
            // These constructors only accept f64 sections.
            return Ok(T::from_f64(spread));
        }
        // A smooth stationary point moves only the second derivative.
        // A quoted kink also contributes its motion to the first.
        let location = if let Some((lo, hi)) = bracket {
            let root = if T::needs_second_order() {
                early.calendar_trough(late, lo, hi, |v| v)
            } else {
                None
            };
            Moneyness::Log(root.unwrap_or_else(|| T::from_f64(probe.y)))
        } else {
            probe.for_pair(slices, j).point(slices, |x| x)
        };
        let w_curr = early.mark(location, true, |v| v)?;
        let w_next = late.mark(location, true, |v| v)?;
        finite(w_next.spread(w_curr))
    }

    #[inline]
    pub fn reference_date(&self) -> Option<SurfaceDate> {
        self.reference_date
    }

    #[inline]
    pub fn dates(&self) -> &[SurfaceDate] {
        &self.dates
    }

    #[inline]
    pub fn max_date(&self) -> Option<SurfaceDate> {
        self.dates.last().copied()
    }

    #[inline]
    pub fn times(&self) -> &[T] {
        &self.times
    }

    #[inline]
    pub fn max_time(&self) -> T {
        *self.times.last().expect("non-empty times")
    }

    #[inline]
    pub fn forwards(&self) -> &[T] {
        &self.forwards
    }

    #[inline]
    pub fn slices(&self) -> &[PiecewiseSmileSlice<T>] {
        &self.slices
    }

    /// Smallest adjacent-tenor spread on the construction probes, including
    /// cubic troughs between them. With extrapolation disabled only the common
    /// moneyness range is tested. A single tenor returns its ATM variance.
    #[inline]
    pub fn min_calendar_variance_spread(&self) -> T {
        self.min_calendar_spread
    }

    /// Log-linearly interpolated forward $F(T)$ (piecewise-constant carry rate).
    pub fn forward_at(&self, t: T) -> Result<T, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| self.forward(t))
    }

    fn validate_time(&self, t: T) -> Result<(), PiecewiseSurfaceError> {
        if !t.all_lanes_finite() || t.val() < 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query time must be finite and non-negative",
            ));
        }
        let last = self.max_time().val();
        if !self.config.allow_extrapolation && t.val() - last > 64. * f64::EPSILON * last {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query time exceeds max_time with extrapolation disabled",
            ));
        }
        Ok(())
    }

    fn forward(&self, t: T) -> Result<T, PiecewiseSurfaceError> {
        self.validate_time(t)?;
        if t.val() == 0. && !t.has_nonzero_derivative_lanes() {
            return Ok(self.spot_forward);
        }
        let last = self.times.len() - 1;
        let (lo, hi, t0, t1) = if last == 0 || t.val() <= self.times[0].val() {
            (
                self.spot_forward,
                self.forwards[0],
                T::zero(),
                self.times[0],
            )
        } else {
            let j = self.times.partition_point(|u| u.val() <= t.val()).min(last);
            (
                self.forwards[j - 1],
                self.forwards[j],
                self.times[j - 1],
                self.times[j],
            )
        };
        let carry = log_ratio(hi, lo);
        if carry.val() == 0. && !carry.has_nonzero_derivative_lanes() {
            return Ok(hi);
        }
        // Anchor an exact pillar query at its quoted forward. A one-ulp
        // log/exp round trip changes the ATM branch at zero volatility.
        let (base, origin) = if t.val() == t1.val() {
            (hi, t1)
        } else {
            (lo, t0)
        };
        let alpha = (t - origin) / (t1 - t0);
        let change = alpha * carry;
        let value = if change.val().abs() < 700. {
            base * change.exp()
        } else {
            (base.ln() + change).exp()
        };
        if !value.all_lanes_finite() || value.val() <= 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "unrepresentable forward",
            ));
        }
        Ok(value)
    }

    /// Total Black variance at fixed log-moneyness `y = ln(K / F(t))`.
    pub fn total_variance_at_log_moneyness(&self, t: T, y: T) -> Result<T, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| self.variance(t, Moneyness::Log(y), false))
    }

    // Before the first tenor and beyond the last, annualized volatility is flat.
    fn variance(&self, t: T, y: Moneyness<T>, slope: bool) -> Result<T, PiecewiseSurfaceError> {
        self.validate_time(t)?;
        if let Moneyness::Log(y) = y {
            finite(y)?;
        }
        if !slope && t.val() == 0. && !t.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        let last = self.times.len() - 1;
        let at = |i: usize| self.slices[i].mark(y, self.config.allow_extrapolation, |x| x);
        if t.val() <= self.times[0].val() || t.val() >= self.times[last].val() {
            let i = if t.val() <= self.times[0].val() {
                0
            } else {
                last
            };
            let w = at(i)?.value;
            // A rounded-away pillar variance can still imply a nonzero
            // annual slope and a representable longer-dated variance.
            if w.val() < f64::MIN_POSITIVE
                && (slope || t.val() != self.times[i].val())
                && let Some(v) =
                    self.slices[i].original_vol(y, self.config.allow_extrapolation, |x| x)?
            {
                return finite(total_variance(v, if slope { T::one() } else { t }));
            }
            return finite(if slope {
                w / self.times[i]
            } else {
                mul_ratio(w, t, self.times[i])
            });
        }
        let hi = self.times.partition_point(|u| u.val() <= t.val());
        let lo = hi - 1;
        let a = at(lo)?;
        let w = a.value;
        let delta = t - self.times[lo];
        if !slope && delta.val() == 0. && !delta.has_nonzero_derivative_lanes() {
            return Ok(w);
        }
        let b = at(hi)?;
        let next = b.value;
        let dt = self.times[hi] - self.times[lo];
        let close = if slope || dt.val() < self.times[hi].val() * 1e-5 {
            // A slope sensitivity may overflow even when its contribution
            // over the interpolation interval is representable.
            b.annual_slope(a, dt).filter(Real::all_lanes_finite)
        } else {
            None
        };
        if !slope {
            let (anchor, offset) = if delta.val() <= self.times[hi].val() - t.val() {
                (w, delta)
            } else {
                (next, t - self.times[hi])
            };
            let increment =
                close.map_or_else(|| mul_ratio(b.spread(a), offset, dt), |s| s * offset);
            return finite(anchor + increment);
        }
        if let Some(s) = close {
            return Ok(s);
        }
        if w.val().min(next.val()) < f64::MIN_POSITIVE
            && let Some(v0) =
                self.slices[lo].original_vol(y, self.config.allow_extrapolation, |x| x)?
            && let Some(v1) =
                self.slices[hi].original_vol(y, self.config.allow_extrapolation, |x| x)?
        {
            // Keep each product on the slope scale until after subtraction.
            // Retain the risk of the interval length in the final ratio.
            let inv = ScaledJetCoeff::from_f64(1.) / dt.val();
            let scaled = T::sum_products(&[
                (inv, [v1, v1, self.times[hi]]),
                (-inv, [v0, v0, self.times[lo]]),
            ]);
            return finite(mul_ratio(scaled, T::from_f64(dt.val()), dt));
        }
        finite(b.spread(a) / dt)
    }

    fn at_strike<R>(
        &self,
        t: T,
        strike: T,
        evaluate: impl FnOnce(T, Moneyness<T>) -> Result<R, PiecewiseSurfaceError>,
    ) -> Result<R, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() || strike.val() <= 0. {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "strike must be finite and strictly positive",
                ));
            }
            let f = self.forward(t)?;
            evaluate(f, Moneyness::Ratio(strike, f))
        })
    }

    fn volatility(&self, t: T, y: Moneyness<T>) -> Result<T, PiecewiseSurfaceError> {
        // Annualize the boundary pillar directly on flat extensions. The
        // extrapolated total variance need not itself fit in a float.
        let expiry = if t.val() < self.times[0].val() {
            self.times[0]
        } else if t.val() > self.max_time().val() {
            self.max_time()
        } else {
            t
        };
        let total = self.variance(expiry, y, false)?;
        if preserve_quote(total.val(), expiry.val()) {
            // At a quoted tenor (or its flat-volatility extension), the
            // original nonnegative quote identifies the one-sided vega.
            let last = self.times.len() - 1;
            let i = self.times.partition_point(|u| u.val() < t.val()).min(last);
            if (i == 0 || t.val() == self.times[i].val() || t.val() >= self.times[last].val())
                && let Some(vol) =
                    self.slices[i].original_vol(y, self.config.allow_extrapolation, |x| x)?
            {
                return finite(vol);
            }
            if i > 0
                && t.val() < self.times[i].val()
                && let Some(v0) =
                    self.slices[i - 1].original_vol(y, self.config.allow_extrapolation, |x| x)?
                && let Some(v1) =
                    self.slices[i].original_vol(y, self.config.allow_extrapolation, |x| x)?
                && v0.val().max(v1.val()) > 0.
            {
                return finite(crate::surface::variance_blend(
                    t,
                    self.times[i - 1],
                    self.times[i],
                    v0,
                    v1,
                ));
            }
        }
        finite(sqrt_ratio(total, expiry))
    }

    /// Total Black variance at `strike > 0`.
    pub fn black_variance(&self, t: T, strike: T) -> Result<T, PiecewiseSurfaceError> {
        self.at_strike(t, strike, |_, y| self.variance(t, y, false))
    }

    /// Implied Black volatility, with the right limit at zero time.
    pub fn black_vol(&self, t: T, strike: T) -> Result<T, PiecewiseSurfaceError> {
        self.at_strike(t, strike, |_, y| self.volatility(t, y))
    }

    /// Calendar derivative of total variance at fixed forward log-moneyness.
    pub fn dw_dt(&self, t: T, strike: T) -> Result<T, PiecewiseSurfaceError> {
        self.at_strike(t, strike, |_, y| self.variance(t, y, true))
    }

    fn time_on_date(&self, date: SurfaceDate) -> Result<T, PiecewiseSurfaceError> {
        let reference = self
            .reference_date
            .ok_or(PiecewiseSurfaceError::InvalidInput(
                "surface was constructed without a reference_date",
            ))?;
        date.validate()?;
        let t = reference.year_fraction_act365f(date);
        if t < 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query date precedes reference_date",
            ));
        }
        Ok(T::from_f64(t))
    }

    /// Dated `black_variance` using Actual/365 (Fixed).
    pub fn black_variance_on_date(
        &self,
        date: SurfaceDate,
        strike: T,
    ) -> Result<T, PiecewiseSurfaceError> {
        self.black_variance(self.time_on_date(date)?, strike)
    }

    /// Dated `black_vol` using Actual/365 (Fixed).
    pub fn black_vol_on_date(
        &self,
        date: SurfaceDate,
        strike: T,
    ) -> Result<T, PiecewiseSurfaceError> {
        self.black_vol(self.time_on_date(date)?, strike)
    }

    fn option_price(
        &self,
        t: T,
        strike: T,
        discount: T,
        call: bool,
    ) -> Result<T, PiecewiseSurfaceError> {
        if !discount.all_lanes_finite() || discount.val() <= 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "discount factor must be finite and strictly positive",
            ));
        }
        self.at_strike(t, strike, |f, y| {
            // At expiry only intrinsic matters, even outside the smile.
            let vol = if t.val() == 0. && !t.has_nonzero_derivative_lanes() {
                T::zero()
            } else {
                self.volatility(t, y)?
            };
            finite(black76_price(f, strike, vol, t, discount, call))
        })
    }

    /// Discounted Black-76 call option price at `(t, strike)`.
    pub fn call_price(&self, t: T, strike: T, discount: T) -> Result<T, PiecewiseSurfaceError> {
        self.option_price(t, strike, discount, true)
    }

    /// Discounted Black-76 put option price at `(t, strike)`.
    pub fn put_price(&self, t: T, strike: T, discount: T) -> Result<T, PiecewiseSurfaceError> {
        self.option_price(t, strike, discount, false)
    }
}

impl PiecewiseSmileSlice<f64> {
    // w, w_y, w_yy on the pillar's own clock. Annual quotes can survive
    // even when a short tenor's variance has rounded to zero.
    fn dupire_jet(
        &self,
        t: f64,
        k: f64,
        f: f64,
        y: f64,
        allow: bool,
    ) -> Result<[ScaledJetCoeff; 3], PiecewiseSurfaceError> {
        let wide = ScaledJetCoeff::from_f64;
        let SliceBackend::ExternalSection { section } = &self.backend else {
            let point = self.jet_point(k, f, y);
            let mark = self.mark(point, allow, Dual2::from_value)?;
            let jet = mark.value;
            if jet.val < f64::MIN_POSITIVE
                && let Some(v) = self.original_vol(point, allow, Dual2::from_value)?
            {
                let [v, p, q] = [v.val, v.d1[0], v.d2[0][0]].map(wide);
                return Ok([v * v, v * p * 2., (p * p + v * q) * 2.].map(|x| x * self.expiry));
            }
            let w =
                (wide(mark.quote.val) * mark.quote.val + wide(mark.offset.val)) * mark.clock.val;
            return Ok([w, wide(jet.d1[0]), wide(jet.d2[0][0])]);
        };

        // A centered stencil, with second-order one-sided differences at
        // finite boundaries. No query may escape a non-extrapolating smile.
        let at = |point: Moneyness<f64>| {
            let strike = point.strike(self.forward);
            if !allow {
                self.check_strike(strike)?;
            }
            section_vol(section.as_ref(), finite(strike)?, allow)
        };
        let v = at(Moneyness::Ratio(k, f))?;
        let shifted = |dy| at(Moneyness::Log(y + dy));
        let h = 1e-4;
        let edge = if allow {
            None
        } else {
            let (lo, hi) = self.log_bounds();
            let (left, right) = (y - lo, hi - y);
            (left.min(right) < h).then(|| {
                let step = h.min(left.max(right).max(0.) / 3.);
                if left > right { -step } else { step }
            })
        };
        let step = edge.unwrap_or(h);
        if y + step == y {
            return Err(PiecewiseSurfaceError::InvalidLocalVariance { t, strike: k });
        }
        let a = shifted(step)?;
        let (b, c) = if edge.is_some() {
            (shifted(2. * step)?, shifted(3. * step)?)
        } else {
            (shifted(-step)?, 0.)
        };
        // Difference the squares before applying their common expiry.
        let peak = v.max(a).max(b).max(c);
        let scale = if peak == 0. || (1e-80..=1e80).contains(&peak) {
            1.
        } else {
            peak
        };
        let change = |x: f64| ((x - v) / scale) * (x / scale + v / scale);
        let (a, b) = (change(a), change(b));
        let (p, q) = if edge.is_some() {
            (4. * a - b, 4. * b - 5. * a - change(c))
        } else {
            (a - b, a + b)
        };
        let jet = [(v / scale).powi(2), p / (2. * step), q / (step * step)];
        if scale == 1. && (1e-60..=1e60).contains(&section.expiry()) {
            return Ok([
                wide(v) * v * section.expiry(),
                wide(jet[1] * section.expiry()),
                wide(jet[2] * section.expiry()),
            ]);
        }
        let factor = wide(scale) * scale * section.expiry();
        Ok(jet.map(|z| factor * z))
    }
}

// One interpolation for the variance and both strike derivatives.
// The origin has zero total variance for the flat-volatility extensions.
fn calendar_jet<X>(a: [X; 3], b: [X; 3], l: f64, r: f64, t: f64) -> (X, [X; 3])
where
    X: Copy
        + std::ops::Add<Output = X>
        + std::ops::Sub<Output = X>
        + std::ops::Mul<f64, Output = X>
        + std::ops::Div<f64, Output = X>,
{
    let jet = std::array::from_fn(|i| (a[i] * (r - t) + b[i] * (t - l)) / (r - l));
    ((b[0] - a[0]) / (r - l), jet)
}

impl PiecewiseBlackVarianceSurface<f64> {
    fn validate_shift(shift: f64) -> Result<(), PiecewiseSurfaceError> {
        if shift != 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "Black variance surfaces require unshifted smile quotes",
            ));
        }
        Ok(())
    }

    /// Maps each unshifted [`SmileSectionSlice`] to a surface time, preserving
    /// total variance on the section's own expiry clock. Without extrapolation
    /// the calendar diagnostic requires overlapping forward-moneyness ranges.
    pub fn from_smile_sections(
        spot_forward: f64,
        times: &[f64],
        sections: Vec<Arc<dyn SmileSectionSlice>>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        if times.is_empty() || times.len() != sections.len() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "times and sections must be non-empty and match in length",
            ));
        }
        if !spot_forward.is_finite() || spot_forward <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "spot_forward must be finite and strictly positive",
            ));
        }
        validate_sorted_positive_times(times)?;
        config.validate()?;
        let mut slices = Vec::with_capacity(times.len());
        for (t, sec) in times.iter().copied().zip(sections) {
            Self::validate_shift(sec.shift())?;
            let f = sec.forward();
            if !f.is_finite() || f <= 0.0 || !sec.expiry().is_finite() || sec.expiry() <= 0. {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "each smile must have a finite positive forward and expiry",
                ));
            }
            let slice = PiecewiseSmileSlice {
                expiry: t,
                forward: f,
                backend: SliceBackend::ExternalSection { section: sec },
            };
            let (lo, hi) = slice.strike_bounds();
            if !lo.is_finite() || lo < 0. || hi.is_nan() || hi <= 0. || hi < lo {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "invalid smile strike bounds",
                ));
            }
            if config.check_butterfly_arbitrage {
                // External sections need not expose strike nodes. Include their finite
                // endpoints and the same log-moneyness probes used for calendar spreads.
                let strikes: Vec<_> = std::iter::once(lo)
                    .chain(log_moneyness_probes().map(|y| f * y.exp()))
                    .chain([hi])
                    .filter(|&k| k > 0. && k.is_finite() && lo <= k && k <= hi)
                    .collect();
                slice.verify_butterfly_convexity(
                    slices.len(),
                    &strikes,
                    config.arbitrage_tolerance,
                )?;
            }
            slices.push(slice);
        }
        Self::assemble(spot_forward, slices, Vec::new(), config)
    }

    /// Dated constructor accepting [`SmileSectionSlice`] pillars and Actual/365 (Fixed) dates.
    pub fn from_dated_smile_sections(
        reference_date: SurfaceDate,
        dates: &[SurfaceDate],
        spot_forward: f64,
        sections: Vec<Arc<dyn SmileSectionSlice>>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        let times = expiry_times(reference_date, dates)?;
        let mut surf = Self::from_smile_sections(spot_forward, &times, sections, config)?;
        surf.reference_date = Some(reference_date);
        surf.dates = dates.to_vec();
        Ok(surf)
    }

    /// Builds unshifted Kahale smiles and optionally checks calendar variance monotonicity.
    pub fn from_kahale_slices(
        spot_forward: f64,
        times: &[f64],
        forwards: &[f64],
        strikes_per_tenor: &[Vec<f64>],
        vols_per_tenor: &[Vec<f64>],
        kahale_config: KahaleSmileConfig,
        check_calendar_arbitrage: bool,
    ) -> Result<Self, PiecewiseSurfaceError> {
        let m = times.len();
        if m == 0
            || forwards.len() != m
            || strikes_per_tenor.len() != m
            || vols_per_tenor.len() != m
        {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "times, forwards, strikes_per_tenor, and vols_per_tenor must match in length",
            ));
        }
        if !spot_forward.is_finite() || spot_forward <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "spot_forward must be finite and strictly positive",
            ));
        }
        validate_sorted_positive_times(times)?;
        Self::validate_shift(kahale_config.shift)?;
        let mut slices = Vec::with_capacity(m);
        let mut y_probe = Vec::new();
        for j in 0..m {
            let kahale = KahaleSmileSection::from_black_vols(
                forwards[j],
                times[j],
                &strikes_per_tenor[j],
                &vols_per_tenor[j],
                kahale_config,
            )
            .map_err(|source| PiecewiseSurfaceError::Kahale {
                tenor_index: j,
                source,
            })?;
            for &k in &strikes_per_tenor[j] {
                if k > 0.0 && forwards[j] > 0.0 {
                    y_probe.push(CalendarProbe::fixed(log_ratio(k, forwards[j])));
                }
            }
            slices.push(PiecewiseSmileSlice {
                expiry: times[j],
                forward: forwards[j],
                backend: SliceBackend::KahaleSection {
                    section: Arc::new(kahale),
                },
            });
        }
        let cfg = PiecewiseSurfaceConfig {
            check_butterfly_arbitrage: false, // Guaranteed by KahaleSmileSection!
            check_calendar_arbitrage,
            allow_extrapolation: true,
            ..PiecewiseSurfaceConfig::default()
        };
        Self::assemble(spot_forward, slices, y_probe, cfg)
    }

    /// Evaluates Dupire local volatility at fixed forward log-moneyness.
    /// External scalar smiles use finite differences within their allowed domain.
    pub fn dupire_local_vol(&self, t: f64, strike: f64) -> Result<f64, PiecewiseSurfaceError> {
        if !t.is_finite() || t <= 0.0 || !strike.is_finite() || strike <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "dupire_local_vol requires finite t > 0 and strike > 0",
            ));
        }
        let forward = self.forward(t)?;
        let y = log_ratio(strike, forward);
        let at = |i: usize| {
            self.slices[i].dupire_jet(t, strike, forward, y, self.config.allow_extrapolation)
        };
        let last = self.times.len() - 1;
        let (a, b, l, r) = if t <= self.times[0] || t >= self.times[last] {
            let i = if t <= self.times[0] { 0 } else { last };
            ([ScaledJetCoeff::ZERO; 3], at(i)?, 0., self.times[i])
        } else {
            let hi = self.times.partition_point(|&ti| ti <= t);
            (at(hi - 1)?, at(hi)?, self.times[hi - 1], self.times[hi])
        };
        if (1e-40..=1e40).contains(&t)
            && (1e-40..=1e40).contains(&r)
            && a.iter().chain(&b).all(|x| (-128..=128).contains(&x.exp2))
            && !close_variances(a[0].to_f64(), b[0].to_f64())
        {
            let (dw, [w, p, q]) = calendar_jet(
                a.map(ScaledJetCoeff::to_f64),
                b.map(ScaledJetCoeff::to_f64),
                l,
                r,
                t,
            );
            if dw > 0. && w > 0. {
                let g = crate::surface::durrleman_terms(y, w, p, q).1;
                let local_var = dw / g;
                if local_var > 0. && local_var.is_normal() {
                    return Ok(local_var.sqrt());
                }
            }
        }
        let (dw, [w, p, q]) = calendar_jet(a, b, l, r, t);
        if dw.hi <= 0. {
            if (b[0] - a[0]).to_f64() < -self.config.arbitrage_tolerance {
                return Err(PiecewiseSurfaceError::InvalidLocalVariance { t, strike });
            }
            return Ok(0.);
        }
        let g = crate::surface::durrleman_jets([ScaledJetCoeff::from_f64(y), w, p, q])[1].0;
        if !g.hi.is_finite() || g.hi <= 0. {
            return Err(PiecewiseSurfaceError::InvalidLocalVariance { t, strike });
        }
        finite(scaled_sqrt(dw / g).to_f64())
    }
}

fn expiry_times<T: Real>(
    reference: SurfaceDate,
    dates: &[SurfaceDate],
) -> Result<Vec<T>, PiecewiseSurfaceError> {
    reference.validate()?;
    dates
        .iter()
        .map(|&d| {
            d.validate()?;
            Ok(T::from_f64(reference.year_fraction_act365f(d)))
        })
        .collect()
}

fn validate_sorted_positive_times<T: Real>(times: &[T]) -> Result<(), PiecewiseSurfaceError> {
    if times.is_empty() {
        return Err(PiecewiseSurfaceError::InvalidInput(
            "at least one expiry time is required",
        ));
    }
    if times
        .iter()
        .any(|t| !t.all_lanes_finite() || t.val() <= 0.0)
    {
        return Err(PiecewiseSurfaceError::InvalidInput(
            "all expiry times must be finite and strictly positive",
        ));
    }
    if times.windows(2).any(|w| w[1].val() <= w[0].val()) {
        return Err(PiecewiseSurfaceError::InvalidInput(
            "expiry times must be strictly increasing and unique",
        ));
    }
    Ok(())
}
