//! Piecewise arbitrage-checked Black variance surface (`PiecewiseBlackVarianceSurface`).
//!
//! Builds arbitrage-free per-expiry volatility smiles on dated or timed grids and interpolates
//! total Black variance $w(T, y)$ linearly in expiry $T$ along forward log-moneyness
//! $y = \ln(K / F(T))$, verifying static butterfly convexity and calendar variance monotonicity
//! $\partial w / \partial T \ge 0$ while preserving `f64`, `Dual`, `Dual2`, and `TapeVar` sensitivities.
//!
//! Reference: QuantLib `ql/termstructures/volatility/equityfx/piecewiseblackvariancesurface.{hpp,cpp}`
//! and Jim Gatheral & Antoine Jacquier (2014), *"Arbitrage-Free SVI Volatility Surfaces"*.

use crate::black::{VolError, black76_price, black76_undiscounted};
use crate::kahale_smile::{KahaleError, KahaleSmileConfig, KahaleSmileSection, SmileSectionSlice};
use ql_ad::{Dual2, Real};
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
            check_butterfly_arbitrage: true,
            check_calendar_arbitrage: true,
            allow_extrapolation: true,
            arbitrage_tolerance: 1e-10,
        }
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
                let std_devs = black_vols.iter().map(|&v| v * sq).collect();
                SliceBackend::LinearStdDev {
                    strikes: strikes.to_vec(),
                    std_devs,
                }
            }
            SliceSmileInterpolation::SmoothLogMoneynessVariance => {
                let n = strikes.len();
                let y_nodes: Vec<T> = strikes.iter().map(|&k| (k / forward).ln()).collect();
                let w_nodes: Vec<T> = black_vols.iter().map(|&v| v * v * expiry).collect();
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
                }
                let (left_slope, right_slope) = if n >= 2 {
                    let h0 = y_nodes[1] - y_nodes[0];
                    let s_l_raw = (w_nodes[1] - w_nodes[0]) / h0
                        - h0 * (w_second[0] * 2.0 + w_second[1]) / 6.0;
                    let hn = y_nodes[n - 1] - y_nodes[n - 2];
                    let s_r_raw = (w_nodes[n - 1] - w_nodes[n - 2]) / hn
                        + hn * (w_second[n - 2] + w_second[n - 1] * 2.0) / 6.0;
                    // Clamp asymptotic total-variance slopes into Roger Lee's moment-finite range [-1.95, 0] and [0, 1.95].
                    let left_s = s_l_raw.min_val(T::zero()).max_val(T::from_f64(-1.95));
                    let right_s = s_r_raw.max_val(T::zero()).min_val(T::from_f64(1.95));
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
        let strike = self.forward * y.exp();
        if !allow_extrapolation {
            let (k_min, k_max) = self.strike_bounds();
            if strike.val() < k_min - 1e-12 || strike.val() > k_max + 1e-12 {
                return Err(PiecewiseSurfaceError::StrikeOutOfBounds {
                    strike: strike.val(),
                    min_strike: k_min,
                    max_strike: k_max,
                });
            }
        }
        match &self.backend {
            SliceBackend::LinearStdDev { strikes, std_devs } => {
                let n = strikes.len();
                let sd = if n == 1 || strike.val() <= strikes[0].val() {
                    std_devs[0]
                } else if strike.val() >= strikes[n - 1].val() {
                    std_devs[n - 1]
                } else {
                    let idx = strikes
                        .partition_point(|k| k.val() <= strike.val())
                        .saturating_sub(1)
                        .min(n - 2);
                    let u = (strike - strikes[idx]) / (strikes[idx + 1] - strikes[idx]);
                    std_devs[idx] + u * (std_devs[idx + 1] - std_devs[idx])
                };
                Ok((sd * sd).max_val(T::zero()))
            }
            SliceBackend::CubicLogMoneyness {
                y_nodes,
                w_nodes,
                w_second,
                left_slope,
                right_slope,
                ..
            } => {
                let n = y_nodes.len();
                if n == 1 {
                    return Ok(w_nodes[0].max_val(T::zero()));
                }
                if y.val() <= y_nodes[0].val() {
                    let w = w_nodes[0] + *left_slope * (y - y_nodes[0]);
                    return Ok(w.max_val(T::zero()));
                }
                if y.val() >= y_nodes[n - 1].val() {
                    let w = w_nodes[n - 1] + *right_slope * (y - y_nodes[n - 1]);
                    return Ok(w.max_val(T::zero()));
                }
                let i = y_nodes
                    .partition_point(|yn| yn.val() <= y.val())
                    .saturating_sub(1)
                    .min(n - 2);
                let h = y_nodes[i + 1] - y_nodes[i];
                let a = (y_nodes[i + 1] - y) / h;
                let b = (y - y_nodes[i]) / h;
                let w = a * w_nodes[i]
                    + b * w_nodes[i + 1]
                    + ((a * a * a - a) * w_second[i] + (b * b * b - b) * w_second[i + 1])
                        * (h * h / 6.0);
                Ok(w.max_val(T::zero()))
            }
            SliceBackend::ExternalSection { section } => {
                let k_f64 = strike.val();
                let v = section.volatility(k_f64);
                Ok(T::from_f64(v * v * section.expiry()))
            }
            SliceBackend::KahaleSection { section } => {
                let iv = section.implied_vol_ad(strike)?;
                Ok(iv * iv * self.expiry)
            }
        }
    }

    fn verify_butterfly_convexity(
        &self,
        tenor_index: usize,
        input_strikes: &[T],
        tol: f64,
    ) -> Result<(), PiecewiseSurfaceError> {
        let f_v = self.forward.val();
        let t_v = self.expiry.val();
        let (k_lo, k_hi) = if input_strikes.len() >= 2 {
            (
                input_strikes[0].val().min(0.6 * f_v),
                input_strikes[input_strikes.len() - 1].val().max(1.5 * f_v),
            )
        } else {
            (0.5 * f_v, 1.5 * f_v)
        };
        // Check both exact input strikes and a uniform interior probe grid.
        let mut probe_strikes: Vec<f64> = input_strikes.iter().map(|k| k.val()).collect();
        if input_strikes.len() >= 3 {
            let k0 = input_strikes[0].val();
            let kn = input_strikes[input_strikes.len() - 1].val();
            for step in 1..24 {
                probe_strikes.push(k0 + (kn - k0) * (step as f64 / 24.0));
            }
            let _ = (k_lo, k_hi);
        }
        probe_strikes.sort_by(f64::total_cmp);
        probe_strikes.dedup_by(|a, b| (*a - *b).abs() <= 1e-11 * (1.0 + a.abs()));
        if probe_strikes.len() < 3 {
            return Ok(());
        }

        let mut calls = Vec::with_capacity(probe_strikes.len());
        for &k in &probe_strikes {
            let y = T::from_f64((k / f_v).ln());
            let w = self.variance_at_log_moneyness(y, true)?.val();
            let vol = (w / t_v).max(0.0).sqrt();
            calls.push(black76_undiscounted(f_v, k, vol, t_v, true));
        }

        let mut prev_slope = (calls[0] - f_v) / probe_strikes[0];
        if prev_slope < -1.0 - tol || prev_slope > tol {
            return Err(PiecewiseSurfaceError::ButterflyArbitrage {
                tenor_index,
                strike: probe_strikes[0],
            });
        }
        for i in 0..(probe_strikes.len() - 1) {
            let dk = probe_strikes[i + 1] - probe_strikes[i];
            let slope = (calls[i + 1] - calls[i]) / dk;
            if slope < -1.0 - tol || slope > tol || slope < prev_slope - tol {
                return Err(PiecewiseSurfaceError::ButterflyArbitrage {
                    tenor_index,
                    strike: probe_strikes[i],
                });
            }
            prev_slope = slope;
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
        let m = times.len();
        if m == 0
            || forwards.len() != m
            || strikes_per_tenor.len() != m
            || vols_per_tenor.len() != m
        {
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

        let mut slices = Vec::with_capacity(m);
        let mut y_probe = Vec::new();
        for j in 0..m {
            let slice = PiecewiseSmileSlice::from_strikes_and_vols(
                j,
                times[j],
                forwards[j],
                &strikes_per_tenor[j],
                &vols_per_tenor[j],
                &config,
            )?;
            for &k in &strikes_per_tenor[j] {
                y_probe.push((k.val() / forwards[j].val()).ln());
            }
            slices.push(slice);
        }
        Self::assemble(
            None,
            Vec::new(),
            spot_forward,
            times.to_vec(),
            forwards.to_vec(),
            slices,
            y_probe,
            config,
        )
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
        let strikes_per_tenor = vec![strikes.to_vec(); m];
        let vols_per_tenor: Vec<Vec<T>> = (0..m)
            .map(|j| vols_strike_by_tenor.iter().map(|row| row[j]).collect())
            .collect();
        Self::from_tenor_slices(
            spot_forward,
            times,
            forwards,
            &strikes_per_tenor,
            &vols_per_tenor,
            config,
        )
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
        if dates.is_empty() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "at least one expiry date is required",
            ));
        }
        let mut times = Vec::with_capacity(dates.len());
        for (j, &d) in dates.iter().enumerate() {
            let yf = reference_date.year_fraction_act365f(d);
            if yf <= 0.0 {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "expiry dates must be strictly after reference_date",
                ));
            }
            if j > 0 && d <= dates[j - 1] {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "expiry dates must be strictly increasing and unique",
                ));
            }
            times.push(T::from_f64(yf));
        }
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

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        reference_date: Option<SurfaceDate>,
        dates: Vec<SurfaceDate>,
        spot_forward: T,
        times: Vec<T>,
        forwards: Vec<T>,
        slices: Vec<PiecewiseSmileSlice<T>>,
        mut y_probe: Vec<f64>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        // Augment pillar log-moneyness nodes with a standard [-0.6, 0.6] check grid.
        for k in -12..=12 {
            y_probe.push(k as f64 * 0.05);
        }
        y_probe.sort_by(f64::total_cmp);
        y_probe.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        let m = slices.len();
        let mut min_calendar_spread = if m == 1 {
            slices[0].variance_at_log_moneyness(T::zero(), true)?
        } else {
            T::from_f64(f64::INFINITY)
        };

        for j in 0..m.saturating_sub(1) {
            for &y_v in &y_probe {
                let y = T::from_f64(y_v);
                let w_curr = slices[j].variance_at_log_moneyness(y, true)?;
                let w_next = slices[j + 1].variance_at_log_moneyness(y, true)?;
                let spread = w_next - w_curr;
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
            reference_date,
            dates,
            times,
            forwards,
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
        if !t.all_lanes_finite() || t.val() < 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query time t must be finite and non-negative",
            ));
        }
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(self.spot_forward);
        }
        let m = self.times.len();
        if t.val() <= self.times[0].val() {
            let ratio = self.forwards[0] / self.spot_forward;
            if (ratio.val() - 1.0).abs() <= 1e-15 && !ratio.has_nonzero_derivative_lanes() {
                return Ok(self.forwards[0]);
            }
            let alpha = t / self.times[0];
            return Ok(self.spot_forward * (alpha * ratio.ln()).exp());
        }
        if t.val() >= self.times[m - 1].val() {
            if m == 1 {
                let ratio = self.forwards[0] / self.spot_forward;
                if (ratio.val() - 1.0).abs() <= 1e-15 && !ratio.has_nonzero_derivative_lanes() {
                    return Ok(self.forwards[0]);
                }
                let alpha = t / self.times[0];
                return Ok(self.spot_forward * (alpha * ratio.ln()).exp());
            }
            let ratio = self.forwards[m - 1] / self.forwards[m - 2];
            if (ratio.val() - 1.0).abs() <= 1e-15 && !ratio.has_nonzero_derivative_lanes() {
                return Ok(self.forwards[m - 1]);
            }
            let alpha = (t - self.times[m - 2]) / (self.times[m - 1] - self.times[m - 2]);
            return Ok(self.forwards[m - 2] * (alpha * ratio.ln()).exp());
        }
        let idx = self
            .times
            .partition_point(|ti| ti.val() <= t.val())
            .saturating_sub(1)
            .min(m - 2);
        let ratio = self.forwards[idx + 1] / self.forwards[idx];
        if (ratio.val() - 1.0).abs() <= 1e-15 && !ratio.has_nonzero_derivative_lanes() {
            return Ok(self.forwards[idx]);
        }
        let alpha = (t - self.times[idx]) / (self.times[idx + 1] - self.times[idx]);
        Ok(self.forwards[idx] * (alpha * ratio.ln()).exp())
    }

    /// Evaluates total Black variance $w(T, y)$ at expiry `t >= 0` and forward log-moneyness `y = ln(K / F(T))`.
    pub fn total_variance_at_log_moneyness(&self, t: T, y: T) -> Result<T, PiecewiseSurfaceError> {
        if !t.all_lanes_finite() || !y.all_lanes_finite() || t.val() < 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "time t >= 0 and log-moneyness y must be finite",
            ));
        }
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        let m = self.slices.len();
        if t.val() <= self.times[0].val() {
            let w0 =
                self.slices[0].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
            return Ok(w0 * t / self.times[0]);
        }
        if t.val() >= self.times[m - 1].val() {
            if !self.config.allow_extrapolation && t.val() > self.times[m - 1].val() + 1e-12 {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "query time exceeds max_time with extrapolation disabled",
                ));
            }
            let wn =
                self.slices[m - 1].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
            return Ok(wn * t / self.times[m - 1]);
        }
        let lo = self
            .times
            .partition_point(|ti| ti.val() <= t.val())
            .saturating_sub(1)
            .min(m - 2);
        let hi = lo + 1;
        let w_lo = self.slices[lo].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
        let w_hi = self.slices[hi].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
        let alpha = (t - self.times[lo]) / (self.times[hi] - self.times[lo]);
        Ok(w_lo + (w_hi - w_lo) * alpha)
    }

    /// Evaluates total Black variance $w(T, \ln(K / F(T)))$ at expiry `t >= 0` and `strike > 0`.
    pub fn black_variance(&self, t: T, strike: T) -> Result<T, PiecewiseSurfaceError> {
        if !strike.all_lanes_finite() || strike.val() <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "strike must be finite and strictly positive",
            ));
        }
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        let fwd = self.forward_at(t)?;
        let y = (strike / fwd).ln();
        self.total_variance_at_log_moneyness(t, y)
    }

    /// Dated `black_variance` query using Actual/365 (Fixed) year fraction from `reference_date`.
    pub fn black_variance_on_date(
        &self,
        date: SurfaceDate,
        strike: T,
    ) -> Result<T, PiecewiseSurfaceError> {
        let Some(ref_date) = self.reference_date else {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "surface was constructed without a reference_date",
            ));
        };
        let t = ref_date.year_fraction_act365f(date);
        if t < 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query date precedes reference_date",
            ));
        }
        self.black_variance(T::from_f64(t), strike)
    }

    /// Evaluates implied Black volatility $\sigma(T, K) = \sqrt{w(T, y) / T}$ at `t >= 0` and `strike > 0`.
    pub fn black_vol(&self, t: T, strike: T) -> Result<T, PiecewiseSurfaceError> {
        if !strike.all_lanes_finite() || strike.val() <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "strike must be finite and strictly positive",
            ));
        }
        if t.val() < 0.0 || !t.all_lanes_finite() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "time t must be finite and non-negative",
            ));
        }
        if t.val() < self.times[0].val() {
            let fwd = self.forward_at(t)?;
            let y = (strike / fwd).ln();
            let w0 =
                self.slices[0].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
            return Ok((w0 / self.times[0]).max_val(T::zero()).sqrt());
        }
        let w = self.black_variance(t, strike)?;
        Ok((w / t).max_val(T::zero()).sqrt())
    }

    /// Dated `black_vol` query using Actual/365 (Fixed) year fraction from `reference_date`.
    pub fn black_vol_on_date(
        &self,
        date: SurfaceDate,
        strike: T,
    ) -> Result<T, PiecewiseSurfaceError> {
        let Some(ref_date) = self.reference_date else {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "surface was constructed without a reference_date",
            ));
        };
        let t = ref_date.year_fraction_act365f(date);
        if t < 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "query date precedes reference_date",
            ));
        }
        self.black_vol(T::from_f64(t), strike)
    }

    /// Forward-moneyness calendar derivative $\left.\frac{\partial w(T, y)}{\partial T}\right|_{y = \ln(K / F(T))} \ge 0$.
    pub fn dw_dt(&self, t: T, strike: T) -> Result<T, PiecewiseSurfaceError> {
        if !t.all_lanes_finite()
            || t.val() < 0.0
            || !strike.all_lanes_finite()
            || strike.val() <= 0.0
        {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "dw_dt requires finite t >= 0 and strike > 0",
            ));
        }
        let fwd = self.forward_at(t)?;
        let y = (strike / fwd).ln();
        let m = self.slices.len();
        if t.val() <= self.times[0].val() {
            let w0 =
                self.slices[0].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
            return Ok(w0 / self.times[0]);
        }
        if t.val() >= self.times[m - 1].val() {
            if !self.config.allow_extrapolation && t.val() > self.times[m - 1].val() + 1e-12 {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "query time exceeds max_time with extrapolation disabled",
                ));
            }
            let wn =
                self.slices[m - 1].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
            return Ok(wn / self.times[m - 1]);
        }
        let lo = self
            .times
            .partition_point(|ti| ti.val() <= t.val())
            .saturating_sub(1)
            .min(m - 2);
        let hi = lo + 1;
        let w_lo = self.slices[lo].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
        let w_hi = self.slices[hi].variance_at_log_moneyness(y, self.config.allow_extrapolation)?;
        Ok((w_hi - w_lo) / (self.times[hi] - self.times[lo]))
    }

    /// Discounted Black-76 call option price at `(t, strike)`.
    pub fn call_price(&self, t: T, strike: T, discount: T) -> Result<T, PiecewiseSurfaceError> {
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(discount * (self.spot_forward - strike).max_val(T::zero()));
        }
        let fwd = self.forward_at(t)?;
        let vol = self.black_vol(t, strike)?;
        Ok(black76_price(fwd, strike, vol, t, discount, true))
    }

    /// Discounted Black-76 put option price at `(t, strike)`.
    pub fn put_price(&self, t: T, strike: T, discount: T) -> Result<T, PiecewiseSurfaceError> {
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(discount * (strike - self.spot_forward).max_val(T::zero()));
        }
        let fwd = self.forward_at(t)?;
        let vol = self.black_vol(t, strike)?;
        Ok(black76_price(fwd, strike, vol, t, discount, false))
    }
}

impl PiecewiseBlackVarianceSurface<f64> {
    /// Builds a surface from arbitrary [`SmileSectionSlice`] pillars (mirroring QuantLib `PiecewiseBlackVarianceSurface`).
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
        let mut forwards = Vec::with_capacity(times.len());
        let mut slices = Vec::with_capacity(times.len());
        for (t, sec) in times.iter().copied().zip(sections) {
            let f = sec.forward();
            if !f.is_finite() || f <= 0.0 {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "each SmileSectionSlice must have a strictly positive forward",
                ));
            }
            forwards.push(f);
            slices.push(PiecewiseSmileSlice {
                expiry: t,
                forward: f,
                backend: SliceBackend::ExternalSection { section: sec },
            });
        }
        Self::assemble(
            None,
            Vec::new(),
            spot_forward,
            times.to_vec(),
            forwards,
            slices,
            Vec::new(),
            config,
        )
    }

    /// Dated constructor accepting [`SmileSectionSlice`] pillars and Actual/365 (Fixed) dates.
    pub fn from_dated_smile_sections(
        reference_date: SurfaceDate,
        dates: &[SurfaceDate],
        spot_forward: f64,
        sections: Vec<Arc<dyn SmileSectionSlice>>,
        config: PiecewiseSurfaceConfig,
    ) -> Result<Self, PiecewiseSurfaceError> {
        if dates.is_empty() || dates.len() != sections.len() {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "dates and sections must be non-empty and match in length",
            ));
        }
        let mut times = Vec::with_capacity(dates.len());
        for (j, &d) in dates.iter().enumerate() {
            let yf = reference_date.year_fraction_act365f(d);
            if yf <= 0.0 {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "first expiry date must be strictly after reference_date",
                ));
            }
            if j > 0 && d <= dates[j - 1] {
                return Err(PiecewiseSurfaceError::InvalidInput(
                    "expiry dates must be sorted and unique",
                ));
            }
            times.push(yf);
        }
        let mut surf = Self::from_smile_sections(spot_forward, &times, sections, config)?;
        surf.reference_date = Some(reference_date);
        surf.dates = dates.to_vec();
        Ok(surf)
    }

    /// Builds an arbitrage-free `KahaleSmileSection` at each expiry slice and checks calendar variance monotonicity.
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
        Self::assemble(
            None,
            Vec::new(),
            spot_forward,
            times.to_vec(),
            forwards.to_vec(),
            slices,
            y_probe,
            cfg,
        )
    }

    /// Evaluates Dupire local volatility $\sigma_{\text{loc}}(T, K)$ using exact `Dual2` derivatives wrt $y = \ln(K / F(T))$.
    pub fn dupire_local_vol(&self, t: f64, strike: f64) -> Result<f64, PiecewiseSurfaceError> {
        if !t.is_finite() || t <= 0.0 || !strike.is_finite() || strike <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidInput(
                "dupire_local_vol requires finite t > 0 and strike > 0",
            ));
        }
        let dw_dt = self.dw_dt(t, strike)?;
        if dw_dt <= 0.0 {
            return Ok(0.0);
        }
        let fwd = self.forward_at(t)?;
        let y_val = (strike / fwd).ln();

        // Lift slice evaluation into Dual2<1> wrt y to obtain exact (w, dw/dy, d^2w/dy^2).
        let eval_slice_jet = |idx: usize| -> Result<Dual2<1>, PiecewiseSurfaceError> {
            let y_jet = Dual2::<1>::variable(y_val, 0);
            let s = &self.slices[idx];
            match &s.backend {
                SliceBackend::LinearStdDev { strikes, std_devs } => {
                    let k_jet = y_jet.exp() * s.forward;
                    let n = strikes.len();
                    let sd = if n == 1 || k_jet.val <= strikes[0] {
                        Dual2::from_f64(std_devs[0])
                    } else if k_jet.val >= strikes[n - 1] {
                        Dual2::from_f64(std_devs[n - 1])
                    } else {
                        let i = strikes
                            .partition_point(|&kv| kv <= k_jet.val)
                            .saturating_sub(1)
                            .min(n - 2);
                        let u = (k_jet - strikes[i]) / (strikes[i + 1] - strikes[i]);
                        Dual2::from_f64(std_devs[i]) + u * (std_devs[i + 1] - std_devs[i])
                    };
                    Ok(sd * sd)
                }
                SliceBackend::CubicLogMoneyness {
                    y_nodes,
                    w_nodes,
                    w_second,
                    left_slope,
                    right_slope,
                    ..
                } => {
                    let n = y_nodes.len();
                    if n == 1 {
                        return Ok(Dual2::from_f64(w_nodes[0]));
                    }
                    if y_val <= y_nodes[0] {
                        return Ok((y_jet - y_nodes[0]) * *left_slope + w_nodes[0]);
                    }
                    if y_val >= y_nodes[n - 1] {
                        return Ok((y_jet - y_nodes[n - 1]) * *right_slope + w_nodes[n - 1]);
                    }
                    let i = y_nodes
                        .partition_point(|&yn| yn <= y_val)
                        .saturating_sub(1)
                        .min(n - 2);
                    let h = y_nodes[i + 1] - y_nodes[i];
                    let a = (Dual2::from_f64(y_nodes[i + 1]) - y_jet) / h;
                    let b = (y_jet - y_nodes[i]) / h;
                    Ok(a * w_nodes[i]
                        + b * w_nodes[i + 1]
                        + ((a * a * a - a) * w_second[i] + (b * b * b - b) * w_second[i + 1])
                            * (h * h / 6.0))
                }
                SliceBackend::KahaleSection { section } => {
                    let k_jet = y_jet.exp() * s.forward;
                    let iv = section.implied_vol_ad(k_jet)?;
                    Ok(iv * iv * s.expiry)
                }
                SliceBackend::ExternalSection { section } => {
                    let h = 1e-4_f64;
                    let w_0 = {
                        let v = section.volatility(s.forward * y_val.exp());
                        v * v * section.expiry()
                    };
                    let w_p = {
                        let v = section.volatility(s.forward * (y_val + h).exp());
                        v * v * section.expiry()
                    };
                    let w_m = {
                        let v = section.volatility(s.forward * (y_val - h).exp());
                        v * v * section.expiry()
                    };
                    Ok(Dual2 {
                        val: w_0,
                        d1: [(w_p - w_m) / (2.0 * h)],
                        d2: [[(w_p - 2.0 * w_0 + w_m) / (h * h)]],
                    })
                }
            }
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

        let w = w_jet.val.max(1e-16);
        let wp = w_jet.d1[0];
        let wpp = w_jet.d2[0][0];
        let denom = 1.0 - (y_val / w) * wp
            + 0.25 * (-0.25 - 1.0 / w + (y_val * y_val) / (w * w)) * wp * wp
            + 0.5 * wpp;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(PiecewiseSurfaceError::InvalidLocalVariance { t, strike });
        }
        Ok((dw_dt / denom).sqrt())
    }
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
