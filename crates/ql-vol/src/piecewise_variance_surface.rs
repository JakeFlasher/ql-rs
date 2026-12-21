//! Piecewise arbitrage-checked Black variance surface (`PiecewiseBlackVarianceSurface`).
//!
//! Interpolates total Black variance linearly in expiry at fixed forward log-moneyness.
//! Optional butterfly and calendar checks sample the smile at a finite set of strikes.
//!
//! Reference: QuantLib `ql/termstructures/volatility/equityfx/piecewiseblackvariancesurface.{hpp,cpp}`
//! and Jim Gatheral & Antoine Jacquier (2014), *"Arbitrage-Free SVI Volatility Surfaces"*.

use crate::black::{VolError, black76_price, black76_undiscounted};
use crate::kahale_smile::{KahaleError, KahaleSmileConfig, KahaleSmileSection, SmileSectionSlice};
use ql_ad::{Dual2, Real, TapeScope};
use ql_math::solve_tridiagonal;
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
    #[error("Dupire local variance denominator non-positive at (T={t}, K={strike})")]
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
    /// with flat-volatility extrapolation outside `[k_min, k_max]` (matching QuantLib `makeFromGrid`).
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

#[derive(Clone)]
enum SliceBackend<T: Real> {
    LinearStdDev {
        strikes: Vec<T>,
        std_devs: Vec<T>,
    },
    CubicLogMoneyness {
        y_nodes: Vec<T>,
        w_nodes: Vec<T>,
        w_second: Vec<T>,
        left_slope: T,
        right_slope: T,
        min_strike: T,
        max_strike: T,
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
                let sq = expiry.sqrt();
                let std_devs = black_vols
                    .iter()
                    .map(|&v| finite(v * sq))
                    .collect::<Result<_, _>>()?;
                SliceBackend::LinearStdDev {
                    strikes: strikes.to_vec(),
                    std_devs,
                }
            }
            SliceSmileInterpolation::SmoothLogMoneynessVariance => {
                let n = strikes.len();
                let y_nodes: Vec<T> = strikes
                    .iter()
                    .map(|&k| finite((k / forward).ln()))
                    .collect::<Result<_, _>>()?;
                if y_nodes.windows(2).any(|p| p[0].val() >= p[1].val()) {
                    return Err(PiecewiseSurfaceError::InvalidInput(
                        "indistinguishable log-moneyness knots",
                    ));
                }
                let w_nodes: Vec<T> = black_vols
                    .iter()
                    .map(|&v| finite(v * v * expiry))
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
                    let left_s = finite(s_l_raw)?
                        .min_val(T::zero())
                        .max_val(T::from_f64(-1.95));
                    let right_s = finite(s_r_raw)?
                        .max_val(T::zero())
                        .min_val(T::from_f64(1.95));
                    (left_s, right_s)
                } else {
                    (T::zero(), T::zero())
                };
                SliceBackend::CubicLogMoneyness {
                    y_nodes,
                    w_nodes,
                    w_second,
                    left_slope,
                    right_slope,
                    min_strike: strikes[0],
                    max_strike: strikes[n - 1],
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
            SliceBackend::CubicLogMoneyness {
                min_strike,
                max_strike,
                ..
            } => (min_strike.val(), max_strike.val()),
            SliceBackend::ExternalSection { section } => {
                (section.min_strike(), section.max_strike())
            }
            SliceBackend::KahaleSection { section } => (section.min_strike(), section.max_strike()),
        }
    }

    pub fn variance_at_log_moneyness(
        &self,
        y: T,
        allow_extrapolation: bool,
    ) -> Result<T, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| self.interpolate(y, allow_extrapolation, |x| x))
    }

    // Use one interpolation path for market jets, primal arbitrage probes
    // and Dupire's independent log-moneyness jet.
    fn interpolate<U: Real>(
        &self,
        y: U,
        extrapolate: bool,
        lift: impl Fn(T) -> U,
    ) -> Result<U, PiecewiseSurfaceError> {
        finite(y)?;
        let strike = lift(self.forward) * y.exp();
        if !extrapolate {
            let (k_min, k_max) = self.strike_bounds();
            let roundoff = 64. * f64::EPSILON * strike.val().abs();
            if !strike.val().is_finite()
                || strike.val() < k_min - roundoff
                || strike.val() > k_max + roundoff
            {
                return Err(PiecewiseSurfaceError::StrikeOutOfBounds {
                    strike: strike.val(),
                    min_strike: k_min,
                    max_strike: k_max,
                });
            }
        }
        let w = match &self.backend {
            SliceBackend::LinearStdDev { strikes, std_devs } => {
                let last = strikes.len() - 1;
                let sd = if last == 0 || strike.val() <= strikes[0].val() {
                    lift(std_devs[0])
                } else if strike.val() >= strikes[last].val() {
                    lift(std_devs[last])
                } else {
                    let i = strikes.partition_point(|k| k.val() <= strike.val()) - 1;
                    let k0 = lift(strikes[i]);
                    let u = (strike - k0) / (lift(strikes[i + 1]) - k0);
                    let v0 = lift(std_devs[i]);
                    v0 + u * (lift(std_devs[i + 1]) - v0)
                };
                sd * sd
            }
            SliceBackend::CubicLogMoneyness {
                y_nodes,
                w_nodes,
                w_second,
                left_slope,
                right_slope,
                ..
            } => {
                let last = y_nodes.len() - 1;
                if last == 0 {
                    lift(w_nodes[0])
                } else if y.val() <= y_nodes[0].val() {
                    lift(w_nodes[0]) + lift(*left_slope) * (y - lift(y_nodes[0]))
                } else if y.val() >= y_nodes[last].val() {
                    lift(w_nodes[last]) + lift(*right_slope) * (y - lift(y_nodes[last]))
                } else {
                    let i = y_nodes.partition_point(|yn| yn.val() <= y.val()) - 1;
                    let (lo, hi) = (lift(y_nodes[i]), lift(y_nodes[i + 1]));
                    let h = hi - lo;
                    let a = (hi - y) / h;
                    let b = (y - lo) / h;
                    a * lift(w_nodes[i])
                        + b * lift(w_nodes[i + 1])
                        + ((a * a * a - a) * lift(w_second[i])
                            + (b * b * b - b) * lift(w_second[i + 1]))
                            * (h * h / 6.)
                }
            }
            SliceBackend::ExternalSection { section } => {
                let v = section.volatility(finite(strike)?.val());
                if !v.is_finite() || v < 0. {
                    return Err(PiecewiseSurfaceError::InvalidInput(
                        "invalid smile volatility",
                    ));
                }
                U::from_f64(v * v * section.expiry())
            }
            SliceBackend::KahaleSection { section } => {
                let iv = section.implied_vol_ad(strike)?;
                iv * iv * lift(self.expiry)
            }
        };
        Ok(finite(w)?.max_val(U::zero()))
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
        let first = strikes[0];
        let width = strikes[strikes.len() - 1] - first;
        strikes.extend((1..24).map(|i| first + width * (i as f64 / 24.)));
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();

        // Start at C(0) = F. Compute vertical spreads from OTM premiums
        // and exact intrinsic differences to preserve deep ITM slopes.
        let (mut prev_k, mut prev_otm, mut prev_slope, mut prev_err) = (0_f64, 0., -1., 0.);
        for k in strikes {
            let w = self.interpolate((k / f).ln(), true, |x| x.val())?;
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
                y_probe.extend(strikes.iter().map(|k| (k.val() / forwards[j].val()).ln()));
            }
            Self::assemble(spot_forward, slices, y_probe, config)
        })
    }

    /// Rectangular grid factory matching QuantLib `PiecewiseBlackVarianceSurface::makeFromGrid`
    /// where `vols_strike_by_tenor[i][j]` is indexed by `i = strike` (row) and `j = tenor` (column).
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
        let times = expiry_times(reference_date, dates);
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
        mut y_probe: Vec<f64>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        y_probe.extend(log_moneyness_probes());
        y_probe.sort_by(f64::total_cmp);
        y_probe.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        let m = slices.len();
        let mut min_calendar_spread = if m == 1 {
            slices[0].interpolate(T::zero(), true, |x| x)?
        } else {
            T::from_f64(f64::INFINITY)
        };

        for j in 0..m.saturating_sub(1) {
            for &y_v in &y_probe {
                let y = T::from_f64(y_v);
                let w_curr = slices[j].interpolate(y, true, |x| x)?;
                let w_next = slices[j + 1].interpolate(y, true, |x| x)?;
                let spread = finite(w_next - w_curr)?;
                min_calendar_spread = min_calendar_spread.min_val(spread);
                if config.check_calendar_arbitrage && spread.val() < -config.arbitrage_tolerance {
                    return Err(PiecewiseSurfaceError::CalendarArbitrage {
                        tenor_index: j,
                        log_moneyness: y_v,
                        w_curr: w_curr.val(),
                        w_next: w_next.val(),
                    });
                }
            }
        }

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

    #[inline]
    pub fn min_calendar_variance_spread(&self) -> T {
        self.min_calendar_spread
    }

    /// Log-linearly interpolated forward $F(T)$ (piecewise-constant carry rate).
    pub fn forward_at(&self, t: T) -> Result<T, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| self.forward(t))
    }

    fn forward(&self, t: T) -> Result<T, PiecewiseSurfaceError> {
        if !t.all_lanes_finite() || t.val() < 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query time must be finite and non-negative",
            ));
        }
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
        let ratio = hi / lo;
        if ratio.val() == 1. && !ratio.has_nonzero_derivative_lanes() {
            return Ok(hi);
        }
        let alpha = (t - t0) / (t1 - t0);
        let change = alpha
            * if ratio.val().is_normal() {
                ratio.ln()
            } else {
                hi.ln() - lo.ln()
            };
        let value = if change.val().abs() < 700. {
            lo * change.exp()
        } else {
            (lo.ln() + change).exp()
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
        TapeScope::rollback_on_err(|| self.variance(t, y, false))
    }

    // Before the first tenor and beyond the last, annualized volatility is flat.
    fn variance(&self, t: T, y: T, slope: bool) -> Result<T, PiecewiseSurfaceError> {
        if !t.all_lanes_finite() || !y.all_lanes_finite() || t.val() < 0. {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "time t >= 0 and log-moneyness y must be finite",
            ));
        }
        if !slope && t.val() == 0. && !t.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        let last = self.times.len() - 1;
        if !self.config.allow_extrapolation && t.val() > self.times[last].val() + 1e-12 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query time exceeds max_time with extrapolation disabled",
            ));
        }
        let at = |i: usize| self.slices[i].interpolate(y, self.config.allow_extrapolation, |x| x);
        if t.val() <= self.times[0].val() || t.val() >= self.times[last].val() {
            let i = if t.val() <= self.times[0].val() {
                0
            } else {
                last
            };
            let annual = at(i)? / self.times[i];
            return finite(if slope { annual } else { annual * t });
        }
        let hi = self.times.partition_point(|u| u.val() <= t.val());
        let lo = hi - 1;
        let w = at(lo)?;
        let delta = t - self.times[lo];
        if !slope && delta.val() == 0. && !delta.has_nonzero_derivative_lanes() {
            return Ok(w);
        }
        let dw = at(hi)? - w;
        let dt = self.times[hi] - self.times[lo];
        finite(if slope {
            dw / dt
        } else {
            w + dw * (delta / dt)
        })
    }

    fn at_strike<R>(
        &self,
        t: T,
        strike: T,
        evaluate: impl FnOnce(T, T) -> Result<R, PiecewiseSurfaceError>,
    ) -> Result<R, PiecewiseSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() || strike.val() <= 0. {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "strike must be finite and strictly positive",
                ));
            }
            let f = self.forward(t)?;
            evaluate(f, (strike / f).ln())
        })
    }

    fn volatility(&self, t: T, y: T) -> Result<T, PiecewiseSurfaceError> {
        let annual = if t.val() < self.times[0].val() {
            self.variance(t, y, true)?
        } else {
            self.variance(t, y, false)? / t
        };
        finite(annual.sqrt())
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
    /// total variance on the section's own expiry clock.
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
        let times = expiry_times(reference_date, dates);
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
                    y_probe.push((k / forwards[j]).ln());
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

    /// Evaluates Dupire local volatility $\sigma_{\text{loc}}(T, K)$ using exact `Dual2` derivatives wrt $y = \ln(K / F(T))$.
    pub fn dupire_local_vol(&self, t: f64, strike: f64) -> Result<f64, PiecewiseSurfaceError> {
        if !t.is_finite() || t <= 0.0 || !strike.is_finite() || strike <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "dupire_local_vol requires finite t > 0 and strike > 0",
            ));
        }
        let (dw_dt, y_val) =
            self.at_strike(t, strike, |_, y| Ok((self.variance(t, y, true)?, y)))?;
        if dw_dt <= 0.0 {
            return Ok(0.0);
        }
        let eval_slice_jet = |idx: usize| -> Result<Dual2<1>, PiecewiseSurfaceError> {
            let s = &self.slices[idx];
            if matches!(s.backend, SliceBackend::ExternalSection { .. }) {
                // External sections only expose scalar volatility.
                let h = 1e-4;
                let w = s.variance_at_log_moneyness(y_val, true)?;
                let up = s.variance_at_log_moneyness(y_val + h, true)?;
                let down = s.variance_at_log_moneyness(y_val - h, true)?;
                return Ok(Dual2 {
                    val: w,
                    d1: [(up - down) / (2. * h)],
                    d2: [[(up - 2. * w + down) / (h * h)]],
                });
            }
            s.interpolate(Dual2::variable(y_val, 0), true, Dual2::from_value)
        };

        let m = self.slices.len();
        let w_jet = if t <= self.times[0] {
            eval_slice_jet(0)? * (t / self.times[0])
        } else if t >= self.times[m - 1] {
            eval_slice_jet(m - 1)? * (t / self.times[m - 1])
        } else {
            let lo = self
                .times
                .partition_point(|&ti| ti <= t)
                .saturating_sub(1)
                .min(m - 2);
            let hi = lo + 1;
            let alpha = (t - self.times[lo]) / (self.times[hi] - self.times[lo]);
            eval_slice_jet(lo)? * (1.0 - alpha) + eval_slice_jet(hi)? * alpha
        };

        let w = w_jet.val;
        let wp = w_jet.d1[0];
        let wpp = w_jet.d2[0][0];
        let relative = wp / w;
        let level = 1. - y_val * relative * 0.5;
        let denom = level * level - wp * (relative + wp * 0.25) * 0.25 + 0.5 * wpp;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidLocalVariance { t, strike });
        }
        finite((dw_dt / denom).sqrt())
    }
}

fn expiry_times<T: Real>(reference: SurfaceDate, dates: &[SurfaceDate]) -> Vec<T> {
    dates
        .iter()
        .map(|&d| T::from_f64(reference.year_fraction_act365f(d)))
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
