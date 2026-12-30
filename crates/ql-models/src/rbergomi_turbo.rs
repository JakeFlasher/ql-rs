//! Piecewise forward-variance $\xi_0(t)$ rough Bergomi (rBergomi) engine with
//! Bennedsen–Lunde–Pakkanen (2017) $\kappa = 1$ hybrid scheme, $O(N \log N)$ radix-2 FFT
//! Volterra convolution, McCrickerd–Pakkanen (2018) turbocharged conditional Black–Scholes
//! + zero-mean control variates, and generic `<T: Real>` Hurst parameter $H \in (0, 0.5)$.

use crate::Complex;
use ql_ad::{Real, ScaledJetCoeff, TapeScope, sum_products};
use ql_math::PhiloxRng;
use ql_vol::{VolError, black76_with_difference, implied_black_with_difference};
use std::f64::consts::TAU;
use thiserror::Error;

/// Errors returned by [`ForwardVarianceCurve`], [`TurboRoughBergomiParams`],
/// Volterra FFT helpers, and turbocharged rBergomi pricing routines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum RbergomiTurboError {
    /// Financial or numerical input failed validation.
    #[error("invalid turbocharged rBergomi input: {0}")]
    InvalidInput(&'static str),
    /// Forward variance curve knot or variance-swap arbitrage validation failed.
    #[error("invalid forward variance curve: {0}")]
    InvalidCurve(&'static str),
    /// Implied volatility inversion error.
    #[error("implied volatility inversion failed: {0}")]
    ImpliedVol(#[from] VolError),
}

type TurboResult<R> = Result<R, RbergomiTurboError>;

#[inline]
fn req(ok: bool, err: RbergomiTurboError) -> TurboResult<()> {
    if ok { Ok(()) } else { Err(err) }
}

fn check_buffer_len<T>(len: usize) -> TurboResult<()> {
    req(
        std::alloc::Layout::array::<T>(len).is_ok(),
        RbergomiTurboError::InvalidInput("buffer length exceeds addressable size"),
    )
}

#[inline]
fn check_finite<T: Real>(x: T, msg: &'static str) -> TurboResult<T> {
    req(x.all_lanes_finite(), RbergomiTurboError::InvalidInput(msg)).map(|()| x)
}

#[inline]
fn check_positive<T: Real>(x: T, msg: &'static str) -> TurboResult<T> {
    req(
        x.all_lanes_finite() && x.val() > 0.0,
        RbergomiTurboError::InvalidInput(msg),
    )
    .map(|()| x)
}

#[inline]
fn check_non_negative<T: Real>(x: T, msg: &'static str) -> TurboResult<T> {
    req(
        x.all_lanes_finite() && x.val() >= 0.0,
        RbergomiTurboError::InvalidInput(msg),
    )
    .map(|()| x)
}

// ============================================================================
// Piecewise-Constant Forward Variance Curve xi_0(t)
// ============================================================================

/// Piecewise-constant initial forward variance curve $\xi_0(t) > 0$.
///
/// With strictly increasing knot end times $0 < t_1 < t_2 < \dots < t_M$ and
/// forward variance levels $\xi_1, \dots, \xi_M > 0$:
/// - $\xi_0(t) = \xi_1$ on $[0, t_1)$,
/// - $\xi_0(t) = \xi_k$ on $[t_{k-1}, t_k)$ for $k = 2, \dots, M$,
/// - $\xi_0(t) = \xi_M$ for $t \ge t_M$ (flat extrapolation).
///
/// A flat curve has empty `knot_times` and a single forward variance level.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardVarianceCurve<T: Real = f64> {
    knot_times: Vec<f64>,
    forward_variances: Vec<T>,
}

impl<T: Real> ForwardVarianceCurve<T> {
    /// Construct a flat forward variance curve $\xi_0(t) \equiv \xi_0 > 0$.
    pub fn flat(xi0: T) -> TurboResult<Self> {
        TapeScope::rollback_on_err(|| {
            req(
                xi0.all_lanes_finite() && xi0.val() > 0.0,
                RbergomiTurboError::InvalidCurve("flat forward variance must be finite and > 0"),
            )?;
            Ok(Self {
                knot_times: Vec::new(),
                forward_variances: vec![xi0],
            })
        })
    }

    /// Construct a piecewise-constant forward variance curve from bucket end times
    /// $0 < t_1 < \dots < t_M$ and strictly positive bucket levels $\xi_1, \dots, \xi_M$.
    pub fn try_piecewise(knot_times: Vec<f64>, forward_variances: Vec<T>) -> TurboResult<Self> {
        TapeScope::rollback_on_err(|| {
            req(
                !knot_times.is_empty(),
                RbergomiTurboError::InvalidCurve("knot_times must be non-empty"),
            )?;
            let curve = Self {
                knot_times,
                forward_variances,
            };
            curve.validate()?;
            Ok(curve)
        })
    }

    /// Bootstrap a piecewise-constant forward variance curve matching an observed
    /// annualized variance-swap term structure $\int_0^{T_k} \xi_0(s)\,\mathrm{d}s = V_{\text{swap}}(T_k) \cdot T_k$.
    pub fn try_from_variance_swap_curve(
        maturities: &[f64],
        variance_swap_rates: &[T],
    ) -> TurboResult<Self> {
        TapeScope::rollback_on_err(|| {
            req(
                !maturities.is_empty(),
                RbergomiTurboError::InvalidCurve("variance swap maturities must be non-empty"),
            )?;
            req(
                maturities.len() == variance_swap_rates.len(),
                RbergomiTurboError::InvalidCurve(
                    "maturities and variance_swap_rates must have equal length",
                ),
            )?;
            let mut prev_t = 0.0;
            let mut prev_rate = T::zero();
            let mut levels = Vec::with_capacity(maturities.len());
            for (&t, &v_swap) in maturities.iter().zip(variance_swap_rates.iter()) {
                req(
                    t.is_finite() && t > prev_t,
                    RbergomiTurboError::InvalidCurve(
                        "variance swap maturities must be finite, > 0, and strictly increasing",
                    ),
                )?;
                req(
                    v_swap.all_lanes_finite() && v_swap.val() > 0.0,
                    RbergomiTurboError::InvalidCurve("variance swap rates must be finite and > 0"),
                )?;
                // Difference the rates before scaling. Rounding the two total
                // variances first can erase an entire short bucket.
                let weight = ScaledJetCoeff::from_f64(prev_t) / (t - prev_t);
                let xi_k = sum_products(&[
                    (ScaledJetCoeff::from_f64(1.), [v_swap]),
                    (weight, [v_swap]),
                    (-weight, [prev_rate]),
                ]);
                req(
                    xi_k.all_lanes_finite() && xi_k.val() > 0.0,
                    RbergomiTurboError::InvalidCurve(
                        "variance swap term structure has non-positive forward variance (calendar arbitrage)",
                    ),
                )?;
                levels.push(xi_k);
                prev_t = t;
                prev_rate = v_swap;
            }
            Ok(Self {
                knot_times: maturities.to_vec(),
                forward_variances: levels,
            })
        })
    }

    /// Bucket end times $t_1 < \dots < t_M$ (empty for a flat curve).
    pub fn knot_times(&self) -> &[f64] {
        &self.knot_times
    }

    /// Piecewise-constant forward variance levels $\xi_1, \dots, \xi_M$.
    pub fn forward_variances(&self) -> &[T] {
        &self.forward_variances
    }

    /// Validate curve invariants (defensive check for manually deserialized or mutated state).
    pub fn validate(&self) -> TurboResult<()> {
        req(
            !self.forward_variances.is_empty(),
            RbergomiTurboError::InvalidCurve("forward_variances must be non-empty"),
        )?;
        if self.knot_times.is_empty() {
            req(
                self.forward_variances.len() == 1,
                RbergomiTurboError::InvalidCurve(
                    "flat forward variance curve must contain exactly one level",
                ),
            )?;
        } else {
            req(
                self.knot_times.len() == self.forward_variances.len(),
                RbergomiTurboError::InvalidCurve(
                    "knot_times and forward_variances length mismatch",
                ),
            )?;
            let mut prev = 0.0;
            for &t in &self.knot_times {
                req(
                    t.is_finite() && t > prev,
                    RbergomiTurboError::InvalidCurve(
                        "knot_times must be finite, > 0, and strictly increasing",
                    ),
                )?;
                prev = t;
            }
        }
        for &xi in &self.forward_variances {
            req(
                xi.all_lanes_finite() && xi.val() > 0.0,
                RbergomiTurboError::InvalidCurve(
                    "all forward variance levels must be finite and > 0",
                ),
            )?;
        }
        Ok(())
    }

    /// Right-continuous instantaneous forward variance $\xi_0(t)$ for $t \ge 0$.
    pub fn value_at(&self, t: f64) -> TurboResult<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            req(
                t.is_finite() && t >= 0.0,
                RbergomiTurboError::InvalidInput("evaluation time must be finite and >= 0"),
            )?;
            if self.knot_times.is_empty() {
                return Ok(self.forward_variances[0]);
            }
            for (&knot, &xi) in self.knot_times.iter().zip(self.forward_variances.iter()) {
                if t < knot {
                    return Ok(xi);
                }
            }
            Ok(*self.forward_variances.last().unwrap())
        })
    }

    /// Exact integrated forward variance $\int_0^T \xi_0(s)\,\mathrm{d}s$.
    pub fn integrated_variance(&self, expiry: T) -> TurboResult<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            check_non_negative(expiry, "expiry must be finite and >= 0")?;
            let mut acc = T::zero();
            let mut prev = 0.0;
            let mut bucket = 0;
            while bucket + 1 < self.forward_variances.len()
                && self.knot_times[bucket] <= expiry.val()
            {
                let knot = self.knot_times[bucket];
                acc += self.forward_variances[bucket] * (knot - prev);
                prev = knot;
                bucket += 1;
            }
            check_finite(
                acc + self.forward_variances[bucket] * (expiry - prev),
                "non-finite integrated forward variance",
            )
        })
    }

    /// Exact step-averaged forward variance $\bar{\xi}_i = \frac{1}{\Delta t}\int_{t_i}^{t_{i+1}} \xi_0(s)\,\mathrm{d}s$
    /// on the uniform grid $t_i = i T / n$, ensuring $\sum_{i=0}^{n-1} \bar{\xi}_i \Delta t = \int_0^T \xi_0(s)\,\mathrm{d}s$
    /// even when curve knots do not align with time-grid boundaries.
    pub fn step_average_variances(&self, expiry: T, n_steps: usize) -> TurboResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            check_positive(expiry, "expiry must be finite and > 0 for step averages")?;
            req(
                n_steps >= 1,
                RbergomiTurboError::InvalidInput("n_steps must be >= 1"),
            )?;
            check_buffer_len::<T>(n_steps)?;
            if self.knot_times.is_empty() {
                return Ok(vec![self.forward_variances[0]; n_steps]);
            }
            let n_f = n_steps as f64;
            let dt = expiry / n_f;
            let mut averages = Vec::with_capacity(n_steps);
            let mut bucket = 0usize;
            for i in 0..n_steps {
                let mut start = expiry * (i as f64 / n_f);
                let end = expiry * ((i + 1) as f64 / n_f);
                // Inside a single bucket the average is its exact level.
                // Keep the crossing at the right endpoint for expiry risk.
                if bucket + 1 == self.forward_variances.len() || self.knot_times[bucket] > end.val()
                {
                    averages.push(self.forward_variances[bucket]);
                    continue;
                }
                let mut average = T::zero();
                while bucket + 1 < self.forward_variances.len()
                    && self.knot_times[bucket] <= end.val()
                {
                    let knot = T::from_f64(self.knot_times[bucket]);
                    average += self.forward_variances[bucket] * ((knot - start) / dt);
                    start = knot;
                    bucket += 1;
                }
                average += self.forward_variances[bucket] * ((end - start) / dt);
                averages.push(check_positive(average, "invalid average forward variance")?);
            }
            Ok(averages)
        })
    }
}

// ============================================================================
// Parameters, Configuration, and Report Structs
// ============================================================================

/// Generic `<T: Real>` rough Bergomi parameter set with piecewise forward variance $\xi_0(t)$.
#[derive(Clone, Debug, PartialEq)]
pub struct TurboRoughBergomiParams<T: Real = f64> {
    /// Initial forward variance curve $\xi_0(t) > 0$.
    pub xi0_curve: ForwardVarianceCurve<T>,
    /// Volatility-of-volatility $\eta \ge 0$.
    pub eta: T,
    /// Spot-variance correlation $\rho \in [-1, 1]$.
    pub rho: T,
    /// Hurst exponent $H \in (0, 0.5)$ (generic `<T: Real>` for exact AD sensitivities).
    pub hurst: T,
}

impl<T: Real> TurboRoughBergomiParams<T> {
    /// Validate all model parameters and finite AD lanes.
    pub fn validate(&self) -> TurboResult<()> {
        self.xi0_curve.validate()?;
        check_non_negative(self.eta, "eta must be finite and >= 0")?;
        check_finite(self.rho, "rho must be finite")?;
        req(
            self.rho.val().abs() <= 1.0,
            RbergomiTurboError::InvalidInput("rho must lie in [-1, 1]"),
        )?;
        check_finite(self.hurst, "hurst must be finite")?;
        req(
            self.hurst.val() > 0.0 && self.hurst.val() < 0.5,
            RbergomiTurboError::InvalidInput("hurst must lie strictly in (0, 0.5)"),
        )?;
        Ok(())
    }
}

/// Differentiation mode for sample-estimated control-variate weights $\hat{\alpha}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ControlVariateAdMode {
    /// Differentiate through the cross-fitted OLS control-variate weights $\hat{\alpha}(\theta)$,
    /// yielding exact pathwise AD vs central finite-difference parity.
    #[default]
    DifferentiableAlpha,
    /// Freeze $\hat{\alpha}$ at its primal value during AD (reduces gradient MC variance and tape size).
    FrozenAlpha,
}

/// Simulation configuration for the turbocharged hybrid rBergomi Monte Carlo engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RbergomiTurboConfig {
    /// Number of uniform time steps $N \ge 2$ on $[0, T]$.
    pub n_steps: usize,
    /// Minimum number of simulated paths ($\ge 2$; rounded up to even for antithetic pairing).
    pub n_paths: usize,
    /// Deterministic Philox4x32-10 seed.
    pub seed: u64,
    /// Differentiation strategy for sample-estimated control-variate weights.
    pub ad_mode: ControlVariateAdMode,
    /// Whether to invert implied Black volatilities via IFT for each strike.
    pub compute_implied_vols: bool,
}

impl Default for RbergomiTurboConfig {
    fn default() -> Self {
        Self {
            n_steps: 64,
            n_paths: 4_096,
            seed: 42,
            ad_mode: ControlVariateAdMode::DifferentiableAlpha,
            compute_implied_vols: true,
        }
    }
}

impl RbergomiTurboConfig {
    /// Validate numerical simulation settings.
    pub fn validate(&self) -> TurboResult<()> {
        self.validated_effective_paths().map(|_| ())
    }

    fn validated_effective_paths(&self) -> TurboResult<usize> {
        req(
            self.n_steps >= 2,
            RbergomiTurboError::InvalidInput("n_steps must be >= 2"),
        )?;
        req(
            self.n_paths >= 2,
            RbergomiTurboError::InvalidInput("n_paths must be >= 2"),
        )?;
        req(
            u32::try_from(self.n_steps - 1).is_ok(),
            RbergomiTurboError::InvalidInput("step index exceeds the Philox counter"),
        )?;
        self.n_paths
            .checked_next_multiple_of(2)
            .ok_or(RbergomiTurboError::InvalidInput(
                "even antithetic path count overflows",
            ))
    }
}

/// Output of a single-pass turbocharged rBergomi strike-strip valuation.
#[derive(Clone, Debug, PartialEq)]
pub struct RbergomiTurboStripResult<T: Real = f64> {
    /// Discounted turbocharged option prices, one per strike.
    pub prices: Vec<T>,
    /// Discounted naive conditional Black–Scholes prices (without control variates), one per strike.
    pub naive_cond_bs_prices: Vec<T>,
    /// Implied Black volatilities inverted via IFT (exact AD), `None` when `expiry == 0`,
    /// `compute_implied_vols == false`, or a wing strike has zero time value.
    pub implied_vols: Vec<Option<T>>,
    /// Monte Carlo standard errors of the discounted turbocharged prices.
    pub standard_errors: Vec<f64>,
    /// Monte Carlo standard errors of the discounted naive conditional BS prices.
    pub naive_standard_errors: Vec<f64>,
    /// Variance-reduction ratio $\widehat{\mathrm{Var}}(\text{naive}) / \widehat{\mathrm{Var}}(\text{turbo})$ per strike.
    pub variance_reduction_ratios: Vec<f64>,
    /// Analytical forward price $F = S_0 e^{(r - q)T}$.
    pub forward: T,
    /// Discount factor $e^{-rT}$.
    pub discount: T,
    /// Exact analytical integrated forward variance $\int_0^T \xi_0(s)\,\mathrm{d}s$.
    pub target_integrated_variance: T,
    /// Sample mean of discrete integrated variance $\hat{\mathbb{E}}\[I_T\]$.
    pub sample_mean_integrated_variance: T,
    /// Monte Carlo standard error of $\hat{\mathbb{E}}\[I_T\]$.
    pub integrated_variance_se: f64,
    /// Sample mean of correlated spot martingale $\hat{\mathbb{E}}[S_T^\parallel]$.
    pub sample_mean_parallel_spot: T,
    /// Monte Carlo standard error of $\hat{\mathbb{E}}[S_T^\parallel]$.
    pub parallel_spot_se: f64,
    /// Total simulated paths executed (even, due to antithetic pairing).
    pub effective_paths: usize,
}

/// Output of a single-strike turbocharged rBergomi valuation.
#[derive(Clone, Debug, PartialEq)]
pub struct RbergomiTurboResult<T: Real = f64> {
    /// Discounted turbocharged option price.
    pub price: T,
    /// Discounted naive conditional Black–Scholes price.
    pub naive_cond_bs_price: T,
    /// Implied Black volatility inverted via IFT, if available.
    pub implied_vol: Option<T>,
    /// Monte Carlo standard error of the turbocharged price.
    pub standard_error: f64,
    /// Monte Carlo standard error of the naive conditional BS price.
    pub naive_standard_error: f64,
    /// Variance-reduction ratio $\widehat{\mathrm{Var}}(\text{naive}) / \widehat{\mathrm{Var}}(\text{turbo})$.
    pub variance_reduction_ratio: f64,
    /// Analytical forward price $F = S_0 e^{(r - q)T}$.
    pub forward: T,
    /// Discount factor $e^{-rT}$.
    pub discount: T,
    /// Exact analytical integrated forward variance $\int_0^T \xi_0(s)\,\mathrm{d}s$.
    pub target_integrated_variance: T,
    /// Sample mean of discrete integrated variance $\hat{\mathbb{E}}\[I_T\]$.
    pub sample_mean_integrated_variance: T,
    /// Monte Carlo standard error of $\hat{\mathbb{E}}\[I_T\]$.
    pub integrated_variance_se: f64,
    /// Sample mean of correlated spot martingale $\hat{\mathbb{E}}[S_T^\parallel]$.
    pub sample_mean_parallel_spot: T,
    /// Monte Carlo standard error of $\hat{\mathbb{E}}[S_T^\parallel]$.
    pub parallel_spot_se: f64,
    /// Total simulated paths executed.
    pub effective_paths: usize,
}

// ============================================================================
// Bennedsen-Lunde-Pakkanen (2017) Hybrid Kernel & Radix-2 FFT Convolution
// ============================================================================

fn volterra_fft_len<T: Real>(n: usize) -> TurboResult<usize> {
    // For N >= 2, the convolution length 2N-1 and 2N pad to the same power of two.
    let len = n
        .checked_mul(2)
        .and_then(usize::checked_next_power_of_two)
        .ok_or(RbergomiTurboError::InvalidInput(
            "Volterra FFT length overflows",
        ))?;
    check_buffer_len::<Complex<T>>(len)?;
    check_buffer_len::<(f64, f64)>(len)?;
    Ok(len)
}

/// Precomputed bit-reversal and pure-`f64` twiddle table for length-$L$ radix-2 FFTs.
struct Radix2FftPlan {
    len: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddles `twiddles[stage]` of length `half` for forward (`-`) transform;
    /// inverse (`+`) uses the conjugate `(re, -im)`.
    stages: Vec<Vec<(f64, f64)>>,
}

impl Radix2FftPlan {
    fn new(len: usize) -> Self {
        debug_assert!(len.is_power_of_two() && len >= 2);
        let log2_n = len.trailing_zeros() as usize;
        let mut bit_rev = vec![0usize; len];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS as usize - log2_n);
        }
        let mut stages = Vec::with_capacity(log2_n);
        let mut stage_len = 2usize;
        while stage_len <= len {
            let half = stage_len / 2;
            let mut tw = Vec::with_capacity(half);
            let step_angle = -TAU / (stage_len as f64);
            for k in 0..half {
                let angle = step_angle * (k as f64);
                tw.push((angle.cos(), angle.sin()));
            }
            stages.push(tw);
            stage_len <<= 1;
        }
        Self {
            len,
            bit_rev,
            stages,
        }
    }

    /// In-place forward radix-2 FFT on pure `f64` complex pairs `(re, im)`.
    fn forward_f64(&self, buf: &mut [(f64, f64)]) {
        debug_assert_eq!(buf.len(), self.len);
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }
        for tw in &self.stages {
            let half = tw.len();
            let step = half << 1;
            for base in (0..self.len).step_by(step) {
                for (k, &(wr, wi)) in tw.iter().enumerate() {
                    let u = buf[base + k];
                    let v = buf[base + k + half];
                    let tr = wr * v.0 - wi * v.1;
                    let ti = wr * v.1 + wi * v.0;
                    buf[base + k] = (u.0 + tr, u.1 + ti);
                    buf[base + k + half] = (u.0 - tr, u.1 - ti);
                }
            }
        }
    }

    /// In-place forward (`inverse = false`) or inverse (`inverse = true`) radix-2 FFT
    /// on generic `Complex<T>` using pure-`f64` twiddle factors.
    fn transform_generic<T: Real>(&self, buf: &mut [Complex<T>], inverse: bool) {
        debug_assert_eq!(buf.len(), self.len);
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }
        for tw in &self.stages {
            let half = tw.len();
            let step = half << 1;
            for base in (0..self.len).step_by(step) {
                for (k, &(wr, wi_fwd)) in tw.iter().enumerate() {
                    let wi = if inverse { -wi_fwd } else { wi_fwd };
                    let u = buf[base + k];
                    let v = buf[base + k + half];
                    let tr = v.re * wr - v.im * wi;
                    let ti = v.re * wi + v.im * wr;
                    buf[base + k] = Complex::new(u.re + tr, u.im + ti);
                    buf[base + k + half] = Complex::new(u.re - tr, u.im - ti);
                }
            }
        }
        if inverse {
            let inv_len = 1.0 / (self.len as f64);
            for slot in buf.iter_mut() {
                slot.re = slot.re * inv_len;
                slot.im = slot.im * inv_len;
            }
        }
    }
}

/// Unit-step hybrid scheme shared by the direct and FFT rough Bergomi engines.
pub(crate) struct BlpKernel<T> {
    pub c_h: T,
    pub s_h: T,
    pub weights: Vec<T>,
}

impl<T: Real> BlpKernel<T> {
    pub fn new(hurst: T, n_steps: usize) -> Self {
        let exponent = hurst + 0.5;
        let c_h = (hurst * 2.).sqrt() / exponent;
        let s_h = (T::from_f64(0.5) - hurst) / exponent;
        // BLP Proposition 2.8: project sqrt(2H) x^(H-1/2) onto constants
        // on [k-1, k]. Use expm1 to resolve the difference at large lags.
        let mut weights = vec![T::zero(); n_steps];
        for (k, weight) in weights.iter_mut().enumerate().skip(2) {
            let k = k as f64;
            *weight = -c_h * (exponent * k.ln()).exp() * (exponent * (-1. / k).ln_1p()).exp_m1();
        }
        Self { c_h, s_h, weights }
    }

    /// Compensate the discrete Gaussian driver, so E[V_i] = xi_i on every grid.
    pub fn unit_variances(&self) -> Vec<T> {
        let mut var = Vec::with_capacity(self.weights.len());
        var.push(T::zero());
        let mut cum = self.c_h * self.c_h + self.s_h * self.s_h;
        var.push(cum);
        for &w in self.weights.iter().skip(2) {
            cum += w * w;
            var.push(cum);
        }
        var
    }
}

struct FarFieldFft<T: Real> {
    kernel_fft: Vec<Complex<T>>,
    fft: Radix2FftPlan,
}

impl<T: Real> FarFieldFft<T> {
    fn new(weights: &[T], fft_len: usize) -> Self {
        let fft = Radix2FftPlan::new(fft_len);
        let mut kernel_fft = vec![Complex::zero(); fft_len];
        for (slot, &w) in kernel_fft.iter_mut().zip(weights.iter()) {
            slot.re = w;
        }
        fft.transform_generic(&mut kernel_fft, false);

        Self { kernel_fft, fft }
    }

    /// Convolve two independent real shock vectors `(z1_a, z1_b)` with the real far-field kernel
    /// in a single complex FFT pair: `Re(out)` = `w * z1_a`, `Im(out)` = `w * z1_b`.
    fn convolve_pair_into(
        &self,
        z1_a: &[f64],
        z1_b: Option<&[f64]>,
        f64_buf: &mut [(f64, f64)],
        t_buf: &mut [Complex<T>],
    ) {
        let n = z1_a.len();
        f64_buf.fill((0.0, 0.0));
        if let Some(zb) = z1_b {
            for j in 0..n {
                f64_buf[j] = (z1_a[j], zb[j]);
            }
        } else {
            for j in 0..n {
                f64_buf[j] = (z1_a[j], 0.0);
            }
        }
        self.fft.forward_f64(f64_buf);
        for ((dst, &kw), &(zr, zi)) in t_buf
            .iter_mut()
            .zip(self.kernel_fft.iter())
            .zip(f64_buf.iter())
        {
            *dst = Complex::new(kw.re * zr - kw.im * zi, kw.re * zi + kw.im * zr);
        }
        self.fft.transform_generic(t_buf, true);
    }
}

fn validate_volterra_convolve_inputs<T: Real>(hurst: T, shocks: &[f64]) -> TurboResult<()> {
    check_finite(hurst, "hurst must be finite")?;
    req(
        hurst.val() > 0.0 && hurst.val() < 0.5,
        RbergomiTurboError::InvalidInput("hurst must lie strictly in (0, 0.5)"),
    )?;
    req(
        shocks.len() >= 2,
        RbergomiTurboError::InvalidInput("shocks length must be >= 2"),
    )?;
    req(
        shocks.iter().all(|x| x.is_finite()),
        RbergomiTurboError::InvalidInput("all shocks must be finite"),
    )?;
    Ok(())
}

/// Evaluate the far-field Volterra causal convolution $F_i = \sum_{j=0}^{i-2} w_{i-j} Z_j$
/// for $i = 0, \dots, N-1$ in $O(N \log N)$ via radix-2 FFT with generic `<T: Real>` Hurst $H$.
pub fn try_volterra_far_field_fft_convolve<T: Real>(
    hurst: T,
    shocks: &[f64],
) -> TurboResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        validate_volterra_convolve_inputs(hurst, shocks)?;

        let n = shocks.len();
        let fft_len = volterra_fft_len::<T>(n)?;
        let kernel = BlpKernel::new(hurst, n);
        let fft = FarFieldFft::new(&kernel.weights, fft_len);
        let mut work = vec![(0., 0.); fft_len];
        let mut prod = vec![Complex::zero(); fft_len];
        fft.convolve_pair_into(shocks, None, &mut work, &mut prod);
        prod.into_iter()
            .take(n)
            .map(|c| check_finite(c.re, "non-finite FFT convolution"))
            .collect()
    })
}

/// Reference $O(N^2)$ direct causal convolution $F_i = \sum_{j=0}^{i-2} w_{i-j} Z_j$
/// for exact parity verification against [`try_volterra_far_field_fft_convolve`].
pub fn try_volterra_far_field_direct_convolve<T: Real>(
    hurst: T,
    shocks: &[f64],
) -> TurboResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        validate_volterra_convolve_inputs(hurst, shocks)?;

        let n = shocks.len();
        check_buffer_len::<T>(n)?;
        let weights = BlpKernel::new(hurst, n).weights;
        let mut out = vec![T::zero(); n];
        for i in 2..n {
            let mut acc = T::zero();
            for (j, &zj) in shocks.iter().enumerate().take(i - 1) {
                acc += weights[i - j] * zj;
            }
            out[i] = check_finite(acc, "non-finite direct convolution")?;
        }
        Ok(out)
    })
}

// ============================================================================
// Control Variate Regression & Statistical Helpers
// ============================================================================

const NUM_CV: usize = 5;

/// Undiscounted Black–76 option price given total variance $w = \sigma^2 T \ge 0$,
/// guarding `sqrt(0)` so boundary $|\rho| = 1$ or stopped paths never produce NaN AD lanes.
#[inline]
fn black76_total_var<T: Real>(forward: T, strike: T, gap: T, total_var: T, is_call: bool) -> T {
    let std_dev = if total_var.val() <= 0.0 {
        T::zero()
    } else {
        total_var.sqrt()
    };
    black76_with_difference(forward, strike, gap, std_dev, T::one(), is_call)
}

// A conditional forward and its change relative to the market forward.
// Keeping both retains small shocks near the money and deeply negative paths.
#[derive(Clone, Copy)]
struct PathForward<T: Real> {
    level: T,
    change: T,
}
impl<T: Real> PathForward<T> {
    fn new(base: T, log_return: T) -> Self {
        let level = base * log_return.exp();
        let change = if log_return.val().abs() < 0.5 {
            base * log_return.exp_m1()
        } else {
            level - base
        };
        Self { level, change }
    }
    fn value(self, strike: T, gap: T, total_var: T, is_call: bool) -> T {
        let spread = if self.change.val().abs() < self.level.val() {
            gap + self.change
        } else {
            self.level - strike
        };
        black76_total_var(self.level, strike, spread, total_var, is_call)
    }
}

#[inline]
fn black76_antithetic_pair<T: Real>(
    plus: (PathForward<T>, T),
    minus: (PathForward<T>, T),
    strike: T,
    gap: T,
    is_call: bool,
) -> T {
    let p = plus.0.value(strike, gap, plus.1, is_call);
    let m = minus.0.value(strike, gap, minus.1, is_call);
    (p + m) * 0.5
}

/// Solve the strictly positive-definite ridge-regularized $d \times d$ normal equations
/// $(\mathbf{G} + \boldsymbol{\Lambda})\boldsymbol{\delta} = \mathbf{b}$ via smooth $L D L^\top$
/// with zero hard-threshold branching so derivatives remain $C^\infty$ across $\rho \to 0$ and $\eta \to 0$.
fn solve_cv_weights_ldlt<T: Real>(
    g: &[[T; NUM_CV]; NUM_CV],
    b: &[T; NUM_CV],
    d: usize,
) -> [T; NUM_CV] {
    let mut l = [[T::zero(); NUM_CV]; NUM_CV];
    let mut diag = [T::zero(); NUM_CV];
    let mut active = [false; NUM_CV];

    for j in 0..d {
        l[j][j] = T::one();
        let mut d_j = g[j][j];
        for k in 0..j {
            if active[k] {
                d_j -= l[j][k] * l[j][k] * diag[k];
            }
        }
        if d_j.val() > 0.0 {
            active[j] = true;
            diag[j] = d_j;
            for i in (j + 1)..d {
                let mut s = g[i][j];
                for k in 0..j {
                    if active[k] {
                        s -= l[i][k] * l[j][k] * diag[k];
                    }
                }
                l[i][j] = s / d_j;
            }
        }
    }

    let mut y = [T::zero(); NUM_CV];
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            if active[k] {
                s -= l[i][k] * y[k];
            }
        }
        y[i] = s;
    }

    let mut z = [T::zero(); NUM_CV];
    for i in 0..d {
        if active[i] {
            z[i] = y[i] / diag[i];
        }
    }

    let mut alpha = [T::zero(); NUM_CV];
    for i in (0..d).rev() {
        if active[i] {
            let mut s = z[i];
            for k in (i + 1)..d {
                if active[k] {
                    s -= l[k][i] * alpha[k];
                }
            }
            alpha[i] = s;
        }
    }
    alpha
}

/// Fit OLS control-variate weights for the first `active_cv` controls (`1..=NUM_CV`) on a slice
/// of scalar values using smooth scale-aware Tikhonov regularization around prior $e_0$,
/// guaranteeing $C^\infty$ derivatives and bounded weights across $\rho \to 0$ and $\eta \to 0$.
fn fit_cv_fold_impl<S: Real>(
    x_slice: impl Fn(usize) -> S,
    y_slice: impl Fn(usize, usize) -> S,
    range: std::ops::Range<usize>,
    active_cv: usize,
    cv_scales_sq: &[S; NUM_CV],
) -> [S; NUM_CV] {
    let m = range.len();
    let d = active_cv.min(NUM_CV);
    if m < 2 || d == 0 {
        return [S::zero(); NUM_CV];
    }
    let m_f = m as f64;
    let mut x_mean = S::zero();
    let mut y_mean = [S::zero(); NUM_CV];
    for idx in range.clone() {
        x_mean += x_slice(idx);
        for (c, ym) in y_mean.iter_mut().enumerate().take(d) {
            *ym += y_slice(idx, c);
        }
    }
    x_mean = x_mean / m_f;
    for ym in y_mean.iter_mut().take(d) {
        *ym = *ym / m_f;
    }

    let mut g = [[S::zero(); NUM_CV]; NUM_CV];
    let mut b_shifted = [S::zero(); NUM_CV];
    for idx in range {
        let dx_raw = x_slice(idx) - x_mean;
        let mut dy = [S::zero(); NUM_CV];
        for c in 0..d {
            dy[c] = y_slice(idx, c) - y_mean[c];
        }
        let dx_shifted = dx_raw - dy[0];
        for c in 0..d {
            b_shifted[c] += dy[c] * dx_shifted;
        }
        for a in 0..d {
            for c in a..d {
                let prod = dy[a] * dy[c];
                g[a][c] += prod;
                if a != c {
                    g[c][a] += prod;
                }
            }
        }
    }

    // Smooth scale-aware diagonal Tikhonov ridge: vanishes relative to well-conditioned
    // control variances (preserving VRR) while keeping (G + Lambda) strictly SPD and C^infty
    // as rho -> 0 or eta -> 0 without hard-threshold branch discontinuities.
    const RIDGE_ABS: f64 = 1e-4;
    const RIDGE_REL: f64 = 1e-5;
    for c in 0..d {
        let ridge = cv_scales_sq[c] * (RIDGE_ABS * m_f) + g[c][c] * RIDGE_REL;
        g[c][c] += ridge;
    }

    let mut alpha = solve_cv_weights_ldlt(&g, &b_shifted, d);
    alpha[0] += S::one();
    alpha
}

/// Fit the cross-fold OLS weights for the first `active_cv` controls on a training fold.
fn fit_cv_fold<T: Real>(
    x_pairs: &[T],
    y_pairs: &[[T; NUM_CV]],
    range: std::ops::Range<usize>,
    active_cv: usize,
    cv_scales_sq: &[T; NUM_CV],
    ad_mode: ControlVariateAdMode,
) -> [T; NUM_CV] {
    match ad_mode {
        ControlVariateAdMode::DifferentiableAlpha => fit_cv_fold_impl(
            |i| x_pairs[i],
            |i, c| y_pairs[i][c],
            range,
            active_cv,
            cv_scales_sq,
        ),
        ControlVariateAdMode::FrozenAlpha => {
            let scales_f64 = cv_scales_sq.map(|s| s.val());
            fit_cv_fold_impl(
                |i| x_pairs[i].val(),
                |i, c| y_pairs[i][c].val(),
                range,
                active_cv,
                &scales_f64,
            )
            .map(T::from_f64)
        }
    }
}

/// Unbiased sample variance of the mean $\widehat{\mathrm{Var}}(\bar{x}) = \frac{1}{m(m-1)}\sum (x_i - \bar{x})^2$.
fn sample_mean_variance(values: &[f64]) -> f64 {
    let m = values.len();
    if m < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / (m as f64);
    let ss: f64 = values.iter().map(|&v| (v - mean) * (v - mean)).sum();
    ss / ((m as f64) * ((m - 1) as f64))
}

/// Path-level summary quantities independent of strike, shared across the entire strike strip.
struct PathSummary<T: Real> {
    s_par: PathForward<T>,
    orth_var: T,
    i_t: T,
    s_bs_tilde: PathForward<T>,
    s_stopped_lo: PathForward<T>,
    rem_var_lo: T,
    s_stopped_hi: PathForward<T>,
    rem_var_hi: T,
}

/// Path-invariant parameters passed to [`simulate_one_path`].
struct PathContext<'a, T: Real> {
    bar_xi: &'a [T],
    mu_sqrt_v: &'a [T],
    discrete_var: &'a [T],
    dt: T,
    sqrt_dt: T,
    dt_h: T,
    forward: T,
    v_eff: T,
    v_cap_lo: T,
    v_cap_hi: T,
    eta: T,
    half_eta_sq: T,
    rho: T,
    rho_sq: T,
    half_rho_sq: T,
    rho_complement: T,
    sign_rho: f64,
}

#[inline]
fn step_stopped_bs<T: Real>(log_s: &mut T, rem_var: &mut T, par_shock: T, dv_i: T, signed_z: f64) {
    if rem_var.val() > 0.0 {
        if dv_i.val() <= rem_var.val() {
            *log_s += par_shock - dv_i * 0.5;
            *rem_var -= dv_i;
        } else {
            *log_s += rem_var.sqrt() * signed_z - *rem_var * 0.5;
            *rem_var = T::zero();
        }
    }
}

/// Evolve one path (sign `+1.0` or `-1.0`) given precomputed unit-step Volterra values `unit_volterra`
/// and standard normal shocks `z1`.
fn simulate_one_path<T: Real>(
    ctx: &PathContext<'_, T>,
    sign: f64,
    z1: &[f64],
    unit_volterra: &[T],
) -> PathSummary<T> {
    let n = z1.len();
    let mut log_s_par = T::zero();
    let mut log_s_bs = T::zero();
    let mut log_s_lo = T::zero();
    let mut log_s_hi = T::zero();
    let mut i_t = T::zero();
    let mut w_lo = ctx.v_cap_lo;
    let mut w_hi = ctx.v_cap_hi;

    for i in 0..n {
        let v_i = if i == 0 {
            ctx.bar_xi[0]
        } else {
            let w_hat_i = ctx.dt_h * (unit_volterra[i] * sign);
            ctx.bar_xi[i] * (ctx.eta * w_hat_i - ctx.half_eta_sq * ctx.discrete_var[i]).exp()
        };
        let z_i = z1[i] * sign;
        let dw_i = ctx.sqrt_dt * z_i;
        let v_dt = v_i * ctx.dt;

        // Correlated parallel martingale S_T^\parallel and L^2-optimal BS driver \tilde{S}_T^{BS}.
        let par_shock = ctx.rho * v_i.sqrt() * dw_i;
        log_s_par += par_shock;
        log_s_bs += ctx.rho * ctx.mu_sqrt_v[i] * dw_i;
        i_t += v_dt;

        // Two-scale exact discrete-time Itô-martingale stopped Black-Scholes control variates.
        let dv_i = ctx.rho_sq * v_dt;
        let signed_z = ctx.sign_rho * z_i;
        step_stopped_bs(&mut log_s_lo, &mut w_lo, par_shock, dv_i, signed_z);
        step_stopped_bs(&mut log_s_hi, &mut w_hi, par_shock, dv_i, signed_z);
    }
    log_s_par -= ctx.half_rho_sq * i_t;
    log_s_bs -= ctx.half_rho_sq * ctx.v_eff;

    PathSummary {
        s_par: PathForward::new(ctx.forward, log_s_par),
        orth_var: ctx.rho_complement * i_t,
        i_t,
        s_bs_tilde: PathForward::new(ctx.forward, log_s_bs),
        s_stopped_lo: PathForward::new(ctx.forward, log_s_lo),
        rem_var_lo: w_lo,
        s_stopped_hi: PathForward::new(ctx.forward, log_s_hi),
        rem_var_hi: w_hi,
    }
}

// ============================================================================
// Public Pricing Entry Points
// ============================================================================

/// Price an entire strike strip in a single Monte Carlo pass under the piecewise forward-variance
/// rough Bergomi model using Bennedsen–Lunde–Pakkanen ($\kappa = 1$) $O(N \log N)$ FFT Volterra
/// convolution and McCrickerd–Pakkanen turbocharged conditional Black–Scholes + 2-fold cross-fitted
/// zero-mean control variates.
#[allow(clippy::too_many_arguments)]
pub fn try_price_rbergomi_turbo_strip<T: Real>(
    spot: T,
    strikes: &[T],
    expiry: T,
    rate: T,
    div_yield: T,
    params: &TurboRoughBergomiParams<T>,
    is_call: bool,
    config: &RbergomiTurboConfig,
) -> TurboResult<RbergomiTurboStripResult<T>> {
    TapeScope::rollback_on_err(|| {
        check_positive(spot, "spot must be finite and > 0")?;
        req(
            !strikes.is_empty(),
            RbergomiTurboError::InvalidInput("strikes slice must be non-empty"),
        )?;
        for &k in strikes {
            check_positive(k, "all strikes must be finite and > 0")?;
        }
        check_non_negative(expiry, "expiry must be finite and >= 0")?;
        check_finite(rate, "rate must be finite")?;
        check_finite(div_yield, "div_yield must be finite")?;
        params.validate()?;
        let effective_paths = config.validated_effective_paths()?;

        let growth = (rate - div_yield) * expiry;
        let forward = spot * growth.exp();
        let discount = (-rate * expiry).exp();
        let v_bar = params.xi0_curve.integrated_variance(expiry)?;
        req(
            forward.all_lanes_finite() && discount.all_lanes_finite() && v_bar.all_lanes_finite(),
            RbergomiTurboError::InvalidInput(
                "non-finite forward, discount, or integrated variance",
            ),
        )?;
        let n_strikes = strikes.len();
        check_buffer_len::<Option<T>>(n_strikes)?;
        check_buffer_len::<f64>(n_strikes)?;

        // Deterministic expiry = 0 limit: exact intrinsic payoff without 0^H or division by expiry.
        if expiry.val() == 0.0 {
            let prices: Vec<T> = strikes
                .iter()
                .map(|&k| {
                    let intrinsic =
                        (if is_call { forward - k } else { k - forward }).max_val(T::zero());
                    discount * intrinsic
                })
                .collect();
            return Ok(RbergomiTurboStripResult {
                naive_cond_bs_prices: prices.clone(),
                prices,
                implied_vols: vec![None; n_strikes],
                standard_errors: vec![0.0; n_strikes],
                naive_standard_errors: vec![0.0; n_strikes],
                variance_reduction_ratios: vec![1.0; n_strikes],
                forward,
                discount,
                target_integrated_variance: v_bar,
                sample_mean_integrated_variance: T::zero(),
                integrated_variance_se: 0.0,
                sample_mean_parallel_spot: forward,
                parallel_spot_se: 0.0,
                effective_paths,
            });
        }

        // A passive currency unit keeps the regression and its standard errors
        // independent of the quote scale, including in FrozenAlpha mode.
        let quoted_forward = check_positive(forward, "invalid forward")?;
        let unit = quoted_forward.val();
        let forward = quoted_forward / unit;
        let strikes: Vec<_> = strikes
            .iter()
            .map(|&k| {
                let gap = ql_math::scaled_math::forward_gap(spot, k, growth, quoted_forward);
                (k / unit, gap / unit)
            })
            .collect();

        let n = config.n_steps;
        let n_pairs = effective_paths / 2;
        let fft_len = volterra_fft_len::<T>(n)?;
        check_buffer_len::<Vec<T>>(n_strikes)?;
        check_buffer_len::<[T; NUM_CV]>(n_pairs)?;
        check_buffer_len::<f64>(n_pairs)?;
        let dt = expiry / (n as f64);
        let sqrt_dt = dt.sqrt();
        let bar_xi = params.xi0_curve.step_average_variances(expiry, n)?;

        let rho = params.rho;
        let rho_sq = rho * rho;
        let rho_complement = if (1.0 - rho_sq.val()) <= 0.0 {
            T::zero()
        } else {
            T::one() - rho_sq
        };

        let kernel = BlpKernel::new(params.hurst, n);
        let fft = FarFieldFft::new(&kernel.weights, fft_len);
        let dt_h = dt.pow(params.hurst);
        let dt_2h = dt_h * dt_h;
        let mut discrete_var = kernel.unit_variances();
        for v in &mut discrete_var {
            *v *= dt_2h;
        }

        // L^2-optimal deterministic predictor \mu_i = E[\sqrt{V_i}] = \sqrt{\bar{\xi}_i} exp(-eta^2 Var(\hat{W}_{t_i}^H) / 8),
        // giving exact total variance \bar{V}_{eff} = \sum_i \mu_i^2 dt (\equiv \bar{V} at eta = 0).
        let eta_sq = params.eta * params.eta;
        req(
            eta_sq.all_lanes_finite(),
            RbergomiTurboError::InvalidInput("eta^2 overflowed finite range"),
        )?;
        let eighth_eta_sq = eta_sq * 0.125;
        let mut mu_sqrt_v = Vec::with_capacity(n);
        let mut v_eff = T::zero();
        for i in 0..n {
            let mu_i = if i == 0 {
                bar_xi[0].sqrt()
            } else {
                bar_xi[i].sqrt() * (-eighth_eta_sq * discrete_var[i]).exp()
            };
            mu_sqrt_v.push(mu_i);
            v_eff += mu_i * mu_i * dt;
        }

        // Two-scale C^\infty stopping budgets for the exact discrete-time Itô-martingale
        // conditional Black-Scholes control variates (both strictly > \bar{V} at eta = 0,
        // and their linear combination spans both spot gamma and state-dependent BS vega).
        let v_cap_lo = v_bar * 1.05;
        let v_cap_hi = v_bar * 2.50;

        // Analytical expectations of the Black-Scholes control variates for every strike.
        let bs_ref_veff: Vec<T> = strikes
            .iter()
            .map(|&(k, gap)| black76_total_var(forward, k, gap, v_eff, is_call))
            .collect();
        let bs_ref_vcap_lo: Vec<T> = strikes
            .iter()
            .map(|&(k, gap)| black76_total_var(forward, k, gap, v_cap_lo, is_call))
            .collect();
        let bs_ref_vcap_hi: Vec<T> = strikes
            .iter()
            .map(|&(k, gap)| black76_total_var(forward, k, gap, v_cap_hi, is_call))
            .collect();
        let bs_orth_var = rho_complement * v_eff;

        let rng = PhiloxRng::new(config.seed);
        let path_ctx = PathContext {
            bar_xi: &bar_xi,
            mu_sqrt_v: &mu_sqrt_v,
            discrete_var: &discrete_var,
            dt,
            sqrt_dt,
            dt_h,
            forward,
            v_eff,
            v_cap_lo,
            v_cap_hi,
            eta: params.eta,
            half_eta_sq: params.eta * params.eta * 0.5,
            rho,
            rho_sq,
            half_rho_sq: rho_sq * 0.5,
            rho_complement,
            sign_rho: if rho.val() >= 0.0 { 1.0 } else { -1.0 },
        };

        let mut x_pairs: Vec<Vec<T>> = (0..n_strikes)
            .map(|_| Vec::with_capacity(n_pairs))
            .collect();
        let mut y_pairs: Vec<Vec<[T; NUM_CV]>> = (0..n_strikes)
            .map(|_| Vec::with_capacity(n_pairs))
            .collect();
        let mut it_pairs: Vec<T> = Vec::with_capacity(n_pairs);
        let mut spar_pairs: Vec<T> = Vec::with_capacity(n_pairs);

        // Reusable per-batch work buffers (zero inner-loop allocations).
        let mut z1_a = vec![0.0; n];
        let mut z2_a = vec![0.0; n];
        let mut z1_b = vec![0.0; n];
        let mut z2_b = vec![0.0; n];
        let mut f64_fft_buf = vec![(0.0, 0.0); fft_len];
        let mut t_fft_buf = vec![Complex::zero(); fft_len];
        let mut uv_a = vec![T::zero(); n];
        let mut uv_b = vec![T::zero(); n];

        let mut pair_idx = 0usize;
        let mut batch_idx = 0u64;
        while pair_idx < n_pairs {
            let has_b = pair_idx + 1 < n_pairs;
            for j in 0..n {
                let g = rng.normal4(batch_idx, j as u32);
                z1_a[j] = g[0];
                z2_a[j] = g[1];
                if has_b {
                    z1_b[j] = g[2];
                    z2_b[j] = g[3];
                }
            }
            batch_idx += 1;

            fft.convolve_pair_into(
                &z1_a,
                if has_b { Some(&z1_b) } else { None },
                &mut f64_fft_buf,
                &mut t_fft_buf,
            );

            uv_a[0] = T::zero();
            for i in 1..n {
                uv_a[i] = kernel.c_h * z1_a[i - 1] + kernel.s_h * z2_a[i - 1] + t_fft_buf[i].re;
            }
            if has_b {
                uv_b[0] = T::zero();
                for i in 1..n {
                    uv_b[i] = kernel.c_h * z1_b[i - 1] + kernel.s_h * z2_b[i - 1] + t_fft_buf[i].im;
                }
            }

            let pair_specs: [(&[f64], &[T]); 2] = [(&z1_a, &uv_a), (&z1_b, &uv_b)];
            let count = if has_b { 2 } else { 1 };
            for &(z1_ref, uv_ref) in pair_specs.iter().take(count) {
                let p_plus = simulate_one_path(&path_ctx, 1.0, z1_ref, uv_ref);
                let p_minus = simulate_one_path(&path_ctx, -1.0, z1_ref, uv_ref);

                let pair_it = (p_plus.i_t + p_minus.i_t) * 0.5;
                let pair_spar = (p_plus.s_par.level + p_minus.s_par.level) * 0.5;
                it_pairs.push(pair_it);
                spar_pairs.push(pair_spar);

                let cv_spot = (p_plus.s_par.change + p_minus.s_par.change) * 0.5;
                let cv_var = pair_it - v_bar;

                for (si, &(k, gap)) in strikes.iter().enumerate() {
                    let pair_x = black76_antithetic_pair(
                        (p_plus.s_par, p_plus.orth_var),
                        (p_minus.s_par, p_minus.orth_var),
                        k,
                        gap,
                        is_call,
                    );
                    let cv_bs = black76_antithetic_pair(
                        (p_plus.s_bs_tilde, bs_orth_var),
                        (p_minus.s_bs_tilde, bs_orth_var),
                        k,
                        gap,
                        is_call,
                    ) - bs_ref_veff[si];
                    let cv_stopped_lo = black76_antithetic_pair(
                        (p_plus.s_stopped_lo, p_plus.rem_var_lo),
                        (p_minus.s_stopped_lo, p_minus.rem_var_lo),
                        k,
                        gap,
                        is_call,
                    ) - bs_ref_vcap_lo[si];
                    let cv_stopped_hi = black76_antithetic_pair(
                        (p_plus.s_stopped_hi, p_plus.rem_var_hi),
                        (p_minus.s_stopped_hi, p_minus.rem_var_hi),
                        k,
                        gap,
                        is_call,
                    ) - bs_ref_vcap_hi[si];

                    // Multiply the rho-coupled controls (stopped BS & parallel spot) by the
                    // deterministic scalar rho: exact zero mean and identical span for all rho != 0,
                    // while making every control vanish at O(rho^2) at rho = 0 so ridge-regularized
                    // OLS weights and Dual2 curvatures remain C^infty and bounded everywhere.
                    let rho_s = params.rho;
                    x_pairs[si].push(pair_x);
                    y_pairs[si].push([
                        cv_bs,
                        rho_s * cv_stopped_lo,
                        rho_s * cv_stopped_hi,
                        rho_s * cv_spot,
                        cv_var,
                    ]);
                }
                pair_idx += 1;
            }
        }

        // Martingale and variance-swap diagnostics.
        let n_pairs_f = n_pairs as f64;
        let sample_mean_integrated_variance =
            it_pairs.iter().copied().fold(T::zero(), |a, b| a + b) / n_pairs_f;
        let sample_mean_parallel_spot =
            spar_pairs.iter().copied().fold(T::zero(), |a, b| a + b) / n_pairs_f * unit;
        let it_vals: Vec<f64> = it_pairs.iter().map(|x| x.val()).collect();
        let spar_vals: Vec<f64> = spar_pairs.iter().map(|x| x.val()).collect();
        let integrated_variance_se = sample_mean_variance(&it_vals).sqrt();
        let parallel_spot_se = sample_mean_variance(&spar_vals).sqrt() * unit;

        // Cross-fitted control-variate aggregation & implied volatility inversion per strike.
        let mut prices = Vec::with_capacity(n_strikes);
        let mut naive_cond_bs_prices = Vec::with_capacity(n_strikes);
        let mut implied_vols = Vec::with_capacity(n_strikes);
        let mut standard_errors = Vec::with_capacity(n_strikes);
        let mut naive_standard_errors = Vec::with_capacity(n_strikes);
        let mut variance_reduction_ratios = Vec::with_capacity(n_strikes);

        let disc_val = discount.val();
        let half_a = n_pairs / 2;
        let price_scale_sq = forward * forward * v_bar;
        let var_scale_sq = v_bar * v_bar;
        let cv_scales_sq = [
            price_scale_sq,
            price_scale_sq,
            price_scale_sq,
            price_scale_sq,
            var_scale_sq,
        ];

        for (si, &(k, gap)) in strikes.iter().enumerate() {
            let xs = &x_pairs[si];
            let ys = &y_pairs[si];

            let naive_undisc = xs.iter().copied().fold(T::zero(), |a, b| a + b) / n_pairs_f;
            let x_vals: Vec<f64> = xs.iter().map(|v| v.val()).collect();
            let naive_var_undisc = sample_mean_variance(&x_vals);

            // Require sufficient degrees of freedom per fold so cross-fitted OLS has finite
            // second moment and avoids small-sample overfitting: full 5-CV when each fold has
            // >= 2 * NUM_CV pairs, 1-CV when each fold has >= 4 pairs, else fixed unit BS weight.
            let active_cv = if half_a >= 2 * NUM_CV {
                NUM_CV
            } else if half_a >= 4 {
                1
            } else {
                0
            };

            let (turbo_undisc, turbo_var_undisc) = if active_cv > 0 {
                // 2-fold cross-fitting: weights fitted on Fold B apply to Fold A, and vice versa.
                // Because each fold's weights are independent of the fold's exact zero-mean controls,
                // the resulting estimator has strictly zero finite-sample bias.
                let alpha_for_a = fit_cv_fold(
                    xs,
                    ys,
                    half_a..n_pairs,
                    active_cv,
                    &cv_scales_sq,
                    config.ad_mode,
                );
                let alpha_for_b =
                    fit_cv_fold(xs, ys, 0..half_a, active_cv, &cv_scales_sq, config.ad_mode);

                let mut sum_z = T::zero();
                let mut combined_var = 0.0;
                let mut z_vals = Vec::with_capacity(n_pairs - half_a);

                for (range, alpha) in [(0..half_a, &alpha_for_a), (half_a..n_pairs, &alpha_for_b)] {
                    z_vals.clear();
                    for idx in range {
                        let mut z = xs[idx];
                        for c in 0..active_cv {
                            z -= alpha[c] * ys[idx][c];
                        }
                        sum_z += z;
                        z_vals.push(z.val());
                    }
                    let weight = (z_vals.len() as f64) / n_pairs_f;
                    combined_var += weight.powi(2) * sample_mean_variance(&z_vals);
                }
                (sum_z / n_pairs_f, combined_var)
            } else {
                // For very small path counts (n_pairs < 8), apply exact fixed weight 1 on the
                // constant-vol BS control variate (exact zero-variance recovery at eta = 0, zero bias).
                let mut sum_z = T::zero();
                let mut z_vals = Vec::with_capacity(n_pairs);
                for idx in 0..n_pairs {
                    let z = xs[idx] - ys[idx][0];
                    sum_z += z;
                    z_vals.push(z.val());
                }
                (sum_z / n_pairs_f, sample_mean_variance(&z_vals))
            };

            let price = discount * turbo_undisc * unit;
            let naive_price = discount * naive_undisc * unit;
            let se = disc_val * turbo_var_undisc.max(0.0).sqrt() * unit;
            let naive_se = disc_val * naive_var_undisc.max(0.0).sqrt() * unit;
            let vrr = if naive_var_undisc == 0. {
                1.0
            } else if turbo_var_undisc == 0. {
                f64::INFINITY
            } else {
                naive_var_undisc / turbo_var_undisc
            };

            let iv = if config.compute_implied_vols {
                implied_black_with_difference(forward, k, gap, expiry, turbo_undisc, is_call).ok()
            } else {
                None
            };
            req(
                price.all_lanes_finite()
                    && naive_price.all_lanes_finite()
                    && se.is_finite()
                    && naive_se.is_finite()
                    && iv.is_none_or(|v| v.all_lanes_finite()),
                RbergomiTurboError::InvalidInput("non-finite rBergomi pricing output"),
            )?;

            prices.push(price);
            naive_cond_bs_prices.push(naive_price);
            implied_vols.push(iv);
            standard_errors.push(se);
            naive_standard_errors.push(naive_se);
            variance_reduction_ratios.push(vrr);
        }

        req(
            forward.all_lanes_finite()
                && discount.all_lanes_finite()
                && v_bar.all_lanes_finite()
                && sample_mean_integrated_variance.all_lanes_finite()
                && sample_mean_parallel_spot.all_lanes_finite()
                && integrated_variance_se.is_finite()
                && parallel_spot_se.is_finite(),
            RbergomiTurboError::InvalidInput("non-finite rBergomi diagnostic output"),
        )?;

        Ok(RbergomiTurboStripResult {
            prices,
            naive_cond_bs_prices,
            implied_vols,
            standard_errors,
            naive_standard_errors,
            variance_reduction_ratios,
            forward: quoted_forward,
            discount,
            target_integrated_variance: v_bar,
            sample_mean_integrated_variance,
            integrated_variance_se,
            sample_mean_parallel_spot,
            parallel_spot_se,
            effective_paths,
        })
    })
}

/// Price a single European option under the turbocharged piecewise forward-variance rough Bergomi model.
#[allow(clippy::too_many_arguments)]
pub fn try_price_rbergomi_turbo<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div_yield: T,
    params: &TurboRoughBergomiParams<T>,
    is_call: bool,
    config: &RbergomiTurboConfig,
) -> TurboResult<RbergomiTurboResult<T>> {
    TapeScope::rollback_on_err(|| {
        let strip = try_price_rbergomi_turbo_strip(
            spot,
            &[strike],
            expiry,
            rate,
            div_yield,
            params,
            is_call,
            config,
        )?;
        Ok(RbergomiTurboResult {
            price: strip.prices[0],
            naive_cond_bs_price: strip.naive_cond_bs_prices[0],
            implied_vol: strip.implied_vols[0],
            standard_error: strip.standard_errors[0],
            naive_standard_error: strip.naive_standard_errors[0],
            variance_reduction_ratio: strip.variance_reduction_ratios[0],
            forward: strip.forward,
            discount: strip.discount,
            target_integrated_variance: strip.target_integrated_variance,
            sample_mean_integrated_variance: strip.sample_mean_integrated_variance,
            integrated_variance_se: strip.integrated_variance_se,
            sample_mean_parallel_spot: strip.sample_mean_parallel_spot,
            parallel_spot_se: strip.parallel_spot_se,
            effective_paths: strip.effective_paths,
        })
    })
}
