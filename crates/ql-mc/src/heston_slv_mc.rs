//! Guyon & Henry-Labordère / van der Stoep–Grzelak–Oosterlee multi-step particle
//! Monte Carlo calibration and simulation for the Heston Stochastic Local Volatility
//! (`SLV`) model (`QuantLib::HestonSLVMCModel` & `QuantLib::HestonSLVProcess`).

use crate::{
    BridgeOrdering, BridgeUnits, BrownianSequence, HestonQeStep, MAX_SOBOL_DIMENSION, PhiloxRng,
    SobolBrownianGenerator, SobolFamily,
};
use ql_ad::ScaledJetCoeff as Wide;
use ql_math::sample_moments::AntitheticStats;
use ql_models::ql_curves::{YieldTermStructure, curve_time};
use ql_models::{HestonParams, LocalVolSurface, ModelsError};
use ql_time::{Date, DayCounter};
use std::sync::Arc;
use thiserror::Error;

/// Error type for [`HestonSlvMcModel`] calibration and Monte Carlo pricing.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum HestonSlvMcError {
    #[error("invalid Heston SLV MC input: {0}")]
    InvalidInput(&'static str),
    #[error("local volatility query failed: {0}")]
    LocalVol(#[from] ModelsError),
    #[error("Sobol Brownian generator error: {0}")]
    Sobol(String),
    #[error("numerical failure during SLV simulation: {0}")]
    Numerical(&'static str),
}

// Keep the original pairwise reduction and discount order for even runs.
// An odd run needs the raw payoffs to weight the singleton and estimate its variance.
fn slv_estimate(
    n_paths: usize,
    discount: f64,
    mut simulate: impl FnMut(u64, bool) -> Result<(f64, Option<f64>), HestonSlvMcError>,
) -> Result<(f64, f64), HestonSlvMcError> {
    let odd = !n_paths.is_multiple_of(2);
    let mut stats = AntitheticStats::new(true);
    let mut pairs = crate::MonteCarloMoments::in_path_order();
    let error = |_| HestonSlvMcError::Numerical("non-finite path payoff or SLV estimate");
    for p in 0..n_paths.div_ceil(2) {
        let (pos, neg) = simulate(p as u64, p < n_paths / 2)?;
        if let Some(neg) = neg
            && !odd
        {
            pairs
                .push_discounted_pair(pos, neg, discount)
                .map_err(error)?;
        } else {
            stats.push(pos * discount).map_err(error)?;
            if let Some(neg) = neg {
                stats.push(neg * discount).map_err(error)?;
            }
        }
    }
    if odd {
        stats.finish().map_err(error)
    } else {
        crate::paths::pair_estimate(&pairs).map_err(error)
    }
}

/// Random / quasi-random Brownian driver selection for [`HestonSlvMcModel`] calibration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlvMcGenerator {
    /// Counter-based Philox pseudo-random normal generator.
    Philox { seed: u64 },
    /// Sobol Brownian-bridge generator matching QuantLib's
    /// `SobolBrownianGeneratorFactory(Diagonal, seed, JoeKuoD7)`.
    SobolDiagonal {
        family: SobolFamily,
        direction_seed: u32,
    },
}

impl Default for SlvMcGenerator {
    fn default() -> Self {
        Self::SobolDiagonal {
            family: SobolFamily::JoeKuoD7,
            direction_seed: 1234,
        }
    }
}

/// Calibration settings for [`HestonSlvMcModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct HestonSlvMcConfig {
    /// Total calibration steps on `[0, end_time]` (subdivided further if required by mandatory dates).
    pub calibration_steps: usize,
    /// Number of equal-occupancy sorted spot bins per time slice (`nBins` in QuantLib, default `201`).
    pub n_bins: usize,
    /// Number of calibration particles (`calibrationPaths` in QuantLib, default `32768`).
    pub n_particles: usize,
    /// Stochastic vol-of-vol mixing factor $\eta \in (0, 1]$ (`mixingFactor` in QuantLib, default `1.0`).
    pub mixing_factor: f64,
    /// Optional mandatory interior dates that must appear as exact knots in the calibration time grid.
    pub mandatory_dates: Vec<Date>,
    /// Optional mandatory interior year-fraction times in `(0, end_time)`.
    pub mandatory_times: Vec<f64>,
    /// Brownian path generator used for the particle cloud.
    pub generator: SlvMcGenerator,
}

impl Default for HestonSlvMcConfig {
    fn default() -> Self {
        Self {
            calibration_steps: 182,
            n_bins: 201,
            n_particles: 1 << 15,
            mixing_factor: 1.0,
            mandatory_dates: Vec::new(),
            mandatory_times: Vec::new(),
            generator: SlvMcGenerator::default(),
        }
    }
}

/// Piecewise-linear time/strike local volatility or leverage grid with flat strike
/// and time extrapolation, matching `QuantLib::FixedLocalVolSurface`.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedLocalVolGrid {
    times: Vec<f64>,
    strikes_per_time: Vec<Vec<f64>>,
    values_per_time: Vec<Vec<f64>>,
}

impl FixedLocalVolGrid {
    /// Construct a rectangular `(times, strikes, matrix)` grid where `values_per_time[t_idx][k_idx]`
    /// holds $\sigma(t_{\text{idx}}, K_{\text{idx}})$.
    pub fn try_new(
        times: Vec<f64>,
        strikes_per_time: Vec<Vec<f64>>,
        values_per_time: Vec<Vec<f64>>,
    ) -> Result<Self, HestonSlvMcError> {
        if times.is_empty()
            || strikes_per_time.len() != times.len()
            || values_per_time.len() != times.len()
        {
            return Err(HestonSlvMcError::InvalidInput(
                "FixedLocalVolGrid requires non-empty aligned times, strikes, and values",
            ));
        }
        if times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(HestonSlvMcError::InvalidInput(
                "FixedLocalVolGrid times must be finite, nonnegative, and strictly increasing",
            ));
        }
        for (ks, vs) in strikes_per_time.iter().zip(values_per_time.iter()) {
            if ks.is_empty()
                || ks.len() != vs.len()
                || ks.iter().any(|k| !k.is_finite() || *k <= 0.0)
                || ks.windows(2).any(|w| w[1] < w[0])
                || vs.iter().any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(HestonSlvMcError::InvalidInput(
                    "FixedLocalVolGrid requires positive sorted strikes and nonnegative finite values",
                ));
            }
        }
        Ok(Self {
            times,
            strikes_per_time,
            values_per_time,
        })
    }

    /// Construct from a shared strike vector across all time slices.
    pub fn try_from_uniform_strikes(
        times: Vec<f64>,
        strikes: Vec<f64>,
        values_per_time: Vec<Vec<f64>>,
    ) -> Result<Self, HestonSlvMcError> {
        let m = times.len();
        Self::try_new(times, vec![strikes; m], values_per_time)
    }

    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn strikes_at_slice(&self, idx: usize) -> &[f64] {
        &self.strikes_per_time[idx]
    }

    pub fn values_at_slice(&self, idx: usize) -> &[f64] {
        &self.values_per_time[idx]
    }

    #[inline]
    fn eval_slice(&self, idx: usize, strike: f64) -> f64 {
        let ks = &self.strikes_per_time[idx];
        let vs = &self.values_per_time[idx];
        Self::interpolate_slice(ks, vs, strike)
    }

    fn interpolate_slice(ks: &[f64], vs: &[f64], strike: f64) -> f64 {
        let n = ks.len();
        if n == 1 || ks[0] >= ks[n - 1] {
            return vs[n / 2];
        }
        if strike <= ks[0] {
            return vs[0];
        }
        if strike >= ks[n - 1] {
            return vs[n - 1];
        }
        let j = ks.partition_point(|&k| k <= strike).saturating_sub(1);
        // The upper node is strictly greater, even with repeated strikes.
        Self::linear(ks[j], ks[j + 1], vs[j], vs[j + 1], strike)
    }

    fn linear(a: f64, b: f64, left: f64, right: f64, x: f64) -> f64 {
        let weight = (x - a) / (b - a);
        let y = left + weight * (right - left);
        if y < 1e-5 * left || (weight == 0. && x > a) {
            ql_math::LinearInterpolator::eval_with(&[a, b], x, |i| [left, right][i])
        } else {
            y
        }
    }

    /// Evaluate interpolated value at `(t, strike)` with constant extrapolation,
    /// matching `QuantLib::FixedLocalVolSurface::localVolImpl`.
    #[inline]
    pub fn eval(&self, t: f64, strike: f64) -> f64 {
        let n_t = self.times.len();
        let tc = t.clamp(self.times[0], self.times[n_t - 1]);
        let idx = self.times.partition_point(|&tk| tk < tc).min(n_t - 1);
        if idx == 0 || tc == self.times[idx] {
            self.eval_slice(idx, strike)
        } else {
            let early = self.eval_slice(idx - 1, strike);
            let later = self.eval_slice(idx, strike);
            Self::linear(self.times[idx - 1], self.times[idx], early, later, tc)
        }
    }
}

impl LocalVolSurface<f64> for FixedLocalVolGrid {
    fn local_vol(&self, t: f64, spot: f64) -> Result<f64, ModelsError> {
        if !t.is_finite() || t < 0.0 || !spot.is_finite() || spot <= 0.0 {
            return Err(ModelsError::InvalidInput(
                "FixedLocalVolGrid::local_vol requires finite t >= 0 and spot > 0",
            ));
        }
        Ok(self.eval(t, spot))
    }
}

fn discount(curve: &dyn YieldTermStructure<f64>, t: f64) -> Result<f64, HestonSlvMcError> {
    let df = curve.discount_factor(t);
    if !df.is_finite() || df <= 0. {
        return Err(HestonSlvMcError::InvalidInput(
            "invalid SLV discount factor",
        ));
    }
    Ok(df)
}

fn slv_step(
    risk_free: &dyn YieldTermStructure<f64>,
    dividend: &dyn YieldTermStructure<f64>,
    mut model: HestonParams<f64>,
    mixing: f64,
    t0: f64,
    t1: f64,
) -> Result<HestonQeStep, HestonSlvMcError> {
    let change = |curve| {
        let start = discount(curve, t0)?;
        let end = discount(curve, t1)?;
        let ratio = end / start;
        Ok::<_, HestonSlvMcError>(if ratio.is_normal() {
            ratio.ln()
        } else {
            end.ln() - start.ln()
        })
    };
    model.sigma_v *= mixing;
    let carry = change(dividend)? - change(risk_free)?;
    HestonQeStep::new(&model, t1 - t0, carry)
        .map_err(|_| HestonSlvMcError::Numerical("invalid SLV transition"))
}

fn evolve_slv_step(
    step: &HestonQeStep,
    spot: f64,
    variance: f64,
    leverage: f64,
    rho: f64,
    shocks: (f64, f64),
) -> Result<(f64, f64), HestonSlvMcError> {
    let (log_return, next_v) = step
        .advance_slv(variance, leverage, rho, shocks.0, shocks.1)
        .map_err(|_| HestonSlvMcError::Numerical("invalid SLV QE-M transition or moment"))?;
    let next = crate::paths::spot_from_log_return(spot, log_return);
    if !next.is_finite() || next <= 0. {
        return Err(HestonSlvMcError::Numerical("invalid SLV path state"));
    }
    Ok((next, next_v))
}

/// Single-barrier specification for [`HestonSlvMcModel::price_barrier`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum SlvBarrierType {
    DownAndOut,
    DownAndIn,
    UpAndOut,
    UpAndIn,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SlvMcBarrierSpec {
    pub barrier_type: SlvBarrierType,
    pub barrier: f64,
    pub rebate: f64,
    pub strike: f64,
    pub is_call: bool,
    /// When true, applies Brownian-bridge intra-step barrier crossing probability.
    pub continuous_bridge: bool,
}

/// Double-barrier specification for [`HestonSlvMcModel::price_double_barrier`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SlvMcDoubleBarrierSpec {
    pub lower_barrier: f64,
    pub upper_barrier: f64,
    pub rebate: f64,
    pub strike: f64,
    pub is_call: bool,
    pub is_knock_out: bool,
}

impl SlvMcDoubleBarrierSpec {
    fn contains(&self, s: f64) -> bool {
        self.lower_barrier < s && s < self.upper_barrier
    }

    // Both endpoints are strictly inside the corridor. A one-sided barrier
    // uses zero or infinity for the missing boundary.
    fn log_survival(&self, s: f64, next: f64, variance: f64) -> f64 {
        if variance == 0. {
            return 0.;
        }
        let gap = |a: f64, b: f64| {
            let ratio = (a - b) / b;
            if ratio.is_finite() {
                ratio.ln_1p()
            } else {
                a.ln() - b.ln()
            }
        };
        let (d0, d1) = (gap(s, self.lower_barrier), gap(next, self.lower_barrier));
        let (u0, u1) = (gap(self.upper_barrier, s), gap(self.upper_barrier, next));
        let lo = 2. * d0 * d1 / variance;
        let hi = 2. * u0 * u1 / variance;
        let near = lo.min(hi);
        // The farther hit bounds the error of the one-sided formula.
        if lo.is_infinite() || hi.is_infinite() || (near >= 1. && (hi - lo).abs() > 40.) {
            return if near <= 0.5 {
                (-(-near).exp_m1()).ln()
            } else {
                (-(-near).exp()).ln_1p()
            };
        }
        let [d0, u0, d1, u1, dv] = [d0, u0, d1, u1, variance].map(Wide::from_f64);
        ql_math::brownian_bridge::corridor_cell_log_survival(d0, u0, d1, u1, d0 + u0, d1 - d0, dv)
            .to_f64()
    }
}

/// Particle-MC Heston stochastic local volatility model using QuantLib-style
/// leverage calibration. The stock update uses a centered QE-M transition
/// with leverage fixed at the start of each step.
pub struct HestonSlvMcModel {
    spot: f64,
    heston: HestonParams<f64>,
    mixing_factor: f64,
    reference_date: Date,
    end_date: Option<Date>,
    day_counter: DayCounter,
    r_curve: Arc<dyn YieldTermStructure<f64>>,
    q_curve: Arc<dyn YieldTermStructure<f64>>,
    leverage: FixedLocalVolGrid,
}

impl std::fmt::Debug for HestonSlvMcModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonSlvMcModel")
            .field("spot", &self.spot)
            .field("heston", &self.heston)
            .field("mixing_factor", &self.mixing_factor)
            .field("reference_date", &self.reference_date)
            .field("end_date", &self.end_date)
            .field(
                "time_steps",
                &(self.leverage.times().len().saturating_sub(1)),
            )
            .finish()
    }
}

impl HestonSlvMcModel {
    /// Calibrate the leverage surface $L(t_k, S) = \sigma_{\text{LV}}(t_k, S) / \sqrt{\hat{\mathbb{E}}[V_{t_k} \mid S_{t_k} \approx S]}$
    /// up to `end_date` over dated risk-free and dividend `YieldTermStructure`s.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_dated<L>(
        local_vol: &L,
        heston: HestonParams<f64>,
        spot: f64,
        r_curve: Arc<dyn YieldTermStructure<f64>>,
        q_curve: Arc<dyn YieldTermStructure<f64>>,
        day_counter: DayCounter,
        end_date: Date,
        config: HestonSlvMcConfig,
    ) -> Result<Self, HestonSlvMcError>
    where
        L: LocalVolSurface<f64> + ?Sized,
    {
        let ref_date = r_curve.reference_date();
        if end_date <= ref_date || config.mandatory_dates.iter().any(|&d| d >= end_date) {
            return Err(HestonSlvMcError::InvalidInput(
                "end_date must be strictly after the reference and all mandatory dates",
            ));
        }
        let end_time = curve_time(&day_counter, ref_date, end_date);
        let mut model = Self::calibrate_timed_impl(
            local_vol,
            heston,
            spot,
            r_curve,
            q_curve,
            day_counter,
            end_time,
            &config,
        )?;
        model.end_date = Some(end_date);
        Ok(model)
    }

    /// Calibrate up to continuous horizon `end_time > 0` over concrete curve references.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_with_curves<L, R, Q>(
        local_vol: &L,
        heston: HestonParams<f64>,
        spot: f64,
        r_curve: &R,
        q_curve: &Q,
        day_counter: DayCounter,
        end_time: f64,
        config: HestonSlvMcConfig,
    ) -> Result<Self, HestonSlvMcError>
    where
        L: LocalVolSurface<f64> + ?Sized,
        R: YieldTermStructure<f64> + Clone + 'static,
        Q: YieldTermStructure<f64> + Clone + 'static,
    {
        Self::calibrate_timed_impl(
            local_vol,
            heston,
            spot,
            Arc::new(r_curve.clone()),
            Arc::new(q_curve.clone()),
            day_counter,
            end_time,
            &config,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrate_timed_impl<L>(
        local_vol: &L,
        heston: HestonParams<f64>,
        spot: f64,
        r_curve: Arc<dyn YieldTermStructure<f64>>,
        q_curve: Arc<dyn YieldTermStructure<f64>>,
        day_counter: DayCounter,
        end_time: f64,
        config: &HestonSlvMcConfig,
    ) -> Result<Self, HestonSlvMcError>
    where
        L: LocalVolSurface<f64> + ?Sized,
    {
        if !spot.is_finite()
            || spot <= 0.0
            || !heston.is_valid()
            || heston.v0 <= 0.0
            || heston.rho.abs() >= 1.0
            || !config.mixing_factor.is_finite()
            || config.mixing_factor < 0.0
        {
            return Err(HestonSlvMcError::InvalidInput(
                "invalid spot, Heston parameters (|rho| < 1, v0 > 0), or mixing_factor",
            ));
        }
        if config.n_bins == 0 || config.n_particles < config.n_bins {
            return Err(HestonSlvMcError::InvalidInput(
                "HestonSlvMcModel requires n_bins >= 1 and n_particles >= n_bins",
            ));
        }

        let max_steps = match config.generator {
            SlvMcGenerator::Philox { .. } => u32::MAX as usize,
            SlvMcGenerator::SobolDiagonal { .. } => {
                if config.n_particles > u32::MAX as usize {
                    return Err(HestonSlvMcError::InvalidInput(
                        "SLV Sobol sequence exhausted",
                    ));
                }
                MAX_SOBOL_DIMENSION / 2
            }
        };
        let reference_date = r_curve.reference_date();
        if config.mandatory_dates.iter().any(|&d| d <= reference_date) {
            return Err(HestonSlvMcError::InvalidInput(
                "SLV mandatory dates must follow reference_date",
            ));
        }
        let mandatory = config.mandatory_times.iter().copied().chain(
            config
                .mandatory_dates
                .iter()
                .map(|&d| curve_time(&day_counter, reference_date, d)),
        );
        if mandatory.clone().any(|t| !(0. < t && t < end_time)) {
            return Err(HestonSlvMcError::InvalidInput(
                "SLV mandatory knots must be interior to the calibration horizon",
            ));
        }
        let time_grid = crate::paths::simulation_time_grid(
            end_time,
            mandatory,
            config.calibration_steps.max(2),
            max_steps,
        )
        .map_err(HestonSlvMcError::InvalidInput)?;
        let n_times = time_grid.len();
        let n_steps = n_times - 1;
        let n_bins = config.n_bins;
        let n_particles = config.n_particles;
        if std::alloc::Layout::array::<(f64, f64)>(n_particles).is_err()
            || std::alloc::Layout::array::<f64>(n_bins.saturating_mul(n_times)).is_err()
            || !(config.mixing_factor * heston.sigma_v).is_finite()
        {
            return Err(HestonSlvMcError::InvalidInput(
                "unrepresentable SLV calibration dimensions or mixing factor",
            ));
        }

        let lv0 = local_vol.local_vol(0.0, spot)? / heston.v0.sqrt();
        if !lv0.is_finite() || lv0 < 0.0 {
            return Err(HestonSlvMcError::Numerical(
                "non-finite initial leverage L(0, S0)",
            ));
        }

        let mut strikes_per_time = vec![vec![spot; n_bins]; n_times];
        let mut values_per_time = vec![vec![lv0; n_bins]; n_times];
        let half_bin = (n_bins / 2) as isize;
        let dx0 = spot * f64::EPSILON.sqrt();
        for (j, s_val) in strikes_per_time[0].iter_mut().enumerate() {
            *s_val = spot + ((j as isize - half_bin) as f64) * dx0;
        }

        // Pre-draw shocks [particle][step][2] when SobolDiagonal is used (since Sobol paths are
        // generated path-by-path by Brownian bridge, whereas particle calibration advances step-by-step).
        let sobol_shocks: Option<Vec<f64>> = match config.generator {
            SlvMcGenerator::Philox { .. } => None,
            SlvMcGenerator::SobolDiagonal {
                family,
                direction_seed,
            } => {
                let step_end_times = time_grid[1..].to_vec();
                let mut sobol_gen = SobolBrownianGenerator::try_new(
                    2,
                    step_end_times,
                    BridgeOrdering::Diagonal,
                    BridgeUnits::Normalized,
                    BrownianSequence::Sobol {
                        family,
                        direction_seed,
                    },
                )
                .map_err(|e| HestonSlvMcError::Sobol(e.to_string()))?;
                let len = n_particles.saturating_mul(n_steps * 2);
                let mut all = Vec::new();
                all.try_reserve_exact(len).map_err(|_| {
                    HestonSlvMcError::InvalidInput("SLV Sobol sample capacity overflow")
                })?;
                for _ in 0..n_particles {
                    let p = sobol_gen
                        .next_path()
                        .map_err(|e| HestonSlvMcError::Sobol(e.to_string()))?;
                    all.extend_from_slice(p);
                }
                Some(all)
            }
        };

        let philox_seed = match config.generator {
            SlvMcGenerator::Philox { seed } => seed,
            SlvMcGenerator::SobolDiagonal { direction_seed, .. } => u64::from(direction_seed),
        };
        let philox = PhiloxRng::new(philox_seed);

        // Particle cloud `(spot, variance)`, sorted by spot after each step (Array-QMC
        // ordering matching `QuantLib::HestonSLVMCModel::performCalculations`).
        let mut particles: Vec<(f64, f64)> = vec![(spot, heston.v0); n_particles];

        let k_per_bin = n_particles / n_bins;
        let rem_bins = n_particles % n_bins;

        for step_idx in 1..n_times {
            let t0 = time_grid[step_idx - 1];
            let t1 = time_grid[step_idx];
            let step = slv_step(
                r_curve.as_ref(),
                q_curve.as_ref(),
                heston,
                config.mixing_factor,
                t0,
                t1,
            )?;

            let prev_ks = &strikes_per_time[step_idx - 1];
            let prev_ls = &values_per_time[step_idx - 1];
            for (i, (s_p, v_p)) in particles.iter_mut().enumerate() {
                let (dw0, dw1) = if let Some(ref buf) = sobol_shocks {
                    let off = (i * n_steps + (step_idx - 1)) * 2;
                    (buf[off], buf[off + 1])
                } else {
                    let z = philox.normal4(i as u64, (step_idx - 1) as u32);
                    (z[0], z[1])
                };
                let l0 = FixedLocalVolGrid::interpolate_slice(prev_ks, prev_ls, *s_p);
                let (s_next, v_next) =
                    evolve_slv_step(&step, *s_p, *v_p, l0, heston.rho, (dw0, dw1))?;
                *s_p = s_next;
                *v_p = v_next;
            }

            particles.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut s_idx = 0usize;
            for b in 0..n_bins {
                let inc = k_per_bin + usize::from(b < rem_bins);
                let e_idx = s_idx + inc;
                let mut sum_v = crate::paths::PayoffSum::new();
                for p in &particles[s_idx..e_idx] {
                    sum_v.add(p.1);
                }
                let cond_v = sum_v.finish(|sum| sum / inc as f64);
                let bin_spot = particles[e_idx - 1].0.midpoint(particles[s_idx].0);
                let lv = local_vol.local_vol(t1, bin_spot)?;
                if !lv.is_finite() || lv < 0. || !cond_v.is_finite() {
                    return Err(HestonSlvMcError::Numerical("invalid SLV calibration slice"));
                }
                strikes_per_time[step_idx][b] = bin_spot;
                // Retain the empty-variance-bin fallback for a QE atom at zero.
                // Every positive conditional variance fixes the leverage exactly.
                let denom = if cond_v == 0. { 1e-14 } else { cond_v };
                values_per_time[step_idx][b] = lv / denom.sqrt();
                s_idx = e_idx;
            }
        }

        let leverage = FixedLocalVolGrid::try_new(time_grid, strikes_per_time, values_per_time)?;

        Ok(Self {
            spot,
            heston,
            mixing_factor: config.mixing_factor,
            reference_date,
            end_date: None,
            day_counter,
            r_curve,
            q_curve,
            leverage,
        })
    }

    pub fn spot(&self) -> f64 {
        self.spot
    }

    pub fn heston_params(&self) -> HestonParams<f64> {
        self.heston
    }

    pub fn mixing_factor(&self) -> f64 {
        self.mixing_factor
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }

    pub fn end_date(&self) -> Option<Date> {
        self.end_date
    }

    /// Calibrated leverage surface $L(t, S)$ as a [`FixedLocalVolGrid`] (implementing [`LocalVolSurface`]).
    pub fn leverage_surface(&self) -> &FixedLocalVolGrid {
        &self.leverage
    }

    /// Evaluate calibrated leverage $L(t, S)$ at time `t` and spot `S`.
    pub fn leverage(&self, t: f64, spot: f64) -> f64 {
        self.leverage.eval(t, spot)
    }

    fn simulation_grid(
        &self,
        expiry_time: f64,
        extra_knots: &[f64],
    ) -> Result<Vec<f64>, HestonSlvMcError> {
        if !expiry_time.is_finite() || expiry_time <= 0.0 {
            return Err(HestonSlvMcError::InvalidInput(
                "simulation expiry_time must be finite and positive",
            ));
        }
        let cal_times = self.leverage.times();
        let mut knots: Vec<f64> = cal_times
            .iter()
            .copied()
            .filter(|&t| t > 0.0 && t < expiry_time)
            .chain(
                extra_knots
                    .iter()
                    .copied()
                    .filter(|t| t.is_finite() && *t > 0.0 && *t < expiry_time),
            )
            .collect();
        knots.push(expiry_time);
        knots.sort_by(f64::total_cmp);
        knots.dedup();

        let mut grid = Vec::with_capacity(knots.len() + 1);
        grid.push(0.0);
        grid.extend(knots);
        Ok(grid)
    }

    /// Monte Carlo European Call or Put pricing under the calibrated SLV process
    /// using antithetic pairs and a final unpaired draw for odd counts.
    /// Returns `(price, standard_error)` with sample dispersion across independent pairs.
    pub fn price_european(
        &self,
        strike: f64,
        expiry_time: f64,
        is_call: bool,
        n_paths: usize,
        seed: u64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        if !strike.is_finite() || strike <= 0.0 || !expiry_time.is_finite() || expiry_time < 0.0 {
            return Err(HestonSlvMcError::InvalidInput(
                "price_european requires strike > 0 and expiry_time >= 0",
            ));
        }
        if n_paths < 2 {
            return Err(HestonSlvMcError::InvalidInput(
                "price_european requires at least 2 paths",
            ));
        }
        if expiry_time == 0.0 {
            let v = if is_call {
                (self.spot - strike).max(0.0)
            } else {
                (strike - self.spot).max(0.0)
            };
            return Ok((v, 0.0));
        }

        self.price_observed(expiry_time, &[], n_paths, seed, None, |path| {
            if is_call {
                (path[0] - strike).max(0.0)
            } else {
                (strike - path[0]).max(0.0)
            }
        })
    }

    pub fn price_european_dated(
        &self,
        strike: f64,
        expiry_date: Date,
        is_call: bool,
        n_paths: usize,
        seed: u64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        if expiry_date < self.reference_date {
            return Err(HestonSlvMcError::InvalidInput(
                "expiry_date precedes reference_date",
            ));
        }
        let t = curve_time(&self.day_counter, self.reference_date, expiry_date);
        self.price_european(strike, t, is_call, n_paths, seed)
    }

    /// Monte Carlo single-barrier option pricing under the calibrated SLV process
    /// (with optional Brownian-bridge intra-step survival probability).
    pub fn price_barrier(
        &self,
        spec: &SlvMcBarrierSpec,
        expiry_time: f64,
        n_paths: usize,
        seed: u64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        if !spec.barrier.is_finite()
            || spec.barrier <= 0.0
            || !spec.strike.is_finite()
            || spec.strike <= 0.0
            || !spec.rebate.is_finite()
            || !expiry_time.is_finite()
            || expiry_time <= 0.0
            || n_paths < 2
        {
            return Err(HestonSlvMcError::InvalidInput(
                "invalid barrier option specification in HestonSlvMcModel::price_barrier",
            ));
        }

        let is_down = matches!(
            spec.barrier_type,
            SlvBarrierType::DownAndOut | SlvBarrierType::DownAndIn
        );
        let is_knock_out = matches!(
            spec.barrier_type,
            SlvBarrierType::DownAndOut | SlvBarrierType::UpAndOut
        );

        let window = SlvMcDoubleBarrierSpec {
            lower_barrier: if is_down { spec.barrier } else { 0. },
            upper_barrier: if is_down { f64::INFINITY } else { spec.barrier },
            strike: spec.strike,
            rebate: spec.rebate,
            is_call: spec.is_call,
            is_knock_out,
        };
        self.price_window(window, spec.continuous_bridge, expiry_time, n_paths, seed)
    }

    /// Monte Carlo double-barrier option pricing under the calibrated SLV process.
    pub fn price_double_barrier(
        &self,
        spec: &SlvMcDoubleBarrierSpec,
        expiry_time: f64,
        n_paths: usize,
        seed: u64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        if !spec.lower_barrier.is_finite()
            || !spec.upper_barrier.is_finite()
            || spec.lower_barrier <= 0.0
            || spec.upper_barrier <= spec.lower_barrier
            || !spec.strike.is_finite()
            || spec.strike <= 0.0
            || !spec.rebate.is_finite()
            || !expiry_time.is_finite()
            || expiry_time <= 0.0
            || n_paths < 2
        {
            return Err(HestonSlvMcError::InvalidInput(
                "invalid double-barrier option specification",
            ));
        }

        self.price_window(*spec, true, expiry_time, n_paths, seed)
    }

    fn price_window(
        &self,
        spec: SlvMcDoubleBarrierSpec,
        continuous: bool,
        expiry_time: f64,
        n_paths: usize,
        seed: u64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        if !spec.contains(self.spot) {
            if !spec.is_knock_out {
                return self.price_european(spec.strike, expiry_time, spec.is_call, n_paths, seed);
            }
            let pv = spec.rebate * discount(self.r_curve.as_ref(), expiry_time)?;
            if !pv.is_finite() {
                return Err(HestonSlvMcError::Numerical(
                    "non-finite discounted SLV rebate",
                ));
            }
            return Ok((pv, 0.));
        }
        self.price_observed(
            expiry_time,
            &[],
            n_paths,
            seed,
            Some((spec, continuous)),
            |path| crate::paths::intrinsic(path[0], spec.strike, spec.is_call),
        )
    }

    /// Price a general discounted path-dependent payoff $P(0, T) \cdot g(S_{t_1}, \dots, S_{t_m})$
    /// observed at `observation_times` (`0 < t_1 < ... < t_m = T`).
    pub fn price_path_dependent<F>(
        &self,
        observation_times: &[f64],
        n_paths: usize,
        seed: u64,
        payoff: F,
    ) -> Result<(f64, f64), HestonSlvMcError>
    where
        F: Fn(&[f64]) -> f64,
    {
        if observation_times.is_empty()
            || observation_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || observation_times.windows(2).any(|w| w[0] >= w[1])
            || n_paths < 2
        {
            return Err(HestonSlvMcError::InvalidInput(
                "observation_times must be non-empty, positive, strictly increasing, and n_paths >= 2",
            ));
        }
        let expiry_time = *observation_times.last().unwrap();
        self.price_observed(expiry_time, observation_times, n_paths, seed, None, payoff)
    }

    fn price_observed(
        &self,
        expiry_time: f64,
        observation_times: &[f64],
        n_paths: usize,
        seed: u64,
        barrier: Option<(SlvMcDoubleBarrierSpec, bool)>,
        payoff: impl Fn(&[f64]) -> f64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        let grid = self.simulation_grid(expiry_time, observation_times)?;
        let m_steps = grid.len() - 1;
        let mut steps = Vec::with_capacity(m_steps);
        let mut obs_at_step: Vec<Option<usize>> = vec![None; m_steps];
        let mut obs_cursor = 0usize;
        for k in 0..m_steps {
            let t0 = grid[k];
            let t1 = grid[k + 1];
            steps.push(slv_step(
                self.r_curve.as_ref(),
                self.q_curve.as_ref(),
                self.heston,
                self.mixing_factor,
                t0,
                t1,
            )?);
            if observation_times.get(obs_cursor) == Some(&t1) {
                obs_at_step[k] = Some(obs_cursor);
                obs_cursor += 1;
            }
        }
        if obs_cursor != observation_times.len() {
            return Err(HestonSlvMcError::InvalidInput(
                "observation_times could not be uniquely mapped onto simulation grid",
            ));
        }

        let df_end = discount(self.r_curve.as_ref(), expiry_time)?;
        let rng = PhiloxRng::new(seed);
        // A European payoff only needs the terminal spot.
        if observation_times.is_empty() {
            obs_at_step[m_steps - 1] = Some(0);
        }
        let mut obs_pos = vec![0.0; observation_times.len().max(1)];
        let mut obs_neg = vec![0.0; obs_pos.len()];

        // Preserve the original discount order: barrier cash before pairing,
        // vanilla and path-dependent cash after pairing.
        let settle = |obs: &[f64], log_survival: f64| {
            let value = payoff(obs);
            let Some((spec, _)) = barrier else {
                return value;
            };
            let survive = log_survival.exp();
            let hit = -log_survival.exp_m1();
            let cash = if spec.is_knock_out {
                survive * value + hit * spec.rebate
            } else {
                hit * value + survive * spec.rebate
            };
            cash * df_end
        };
        let df = if barrier.is_some() { 1. } else { df_end };
        slv_estimate(n_paths, df, |p, paired| {
            let mut positive = (self.spot, self.heston.v0, 0.);
            let mut negative = positive;
            for k in 0..m_steps {
                let t0 = grid[k];
                let z = rng.normal4(p, k as u32);
                let advance = |(s, v, mut log_survival), sign: f64| {
                    let dt = grid[k + 1] - t0;
                    let leverage = self.leverage.eval(t0, s);
                    let (next, v_next) = evolve_slv_step(
                        &steps[k],
                        s,
                        v,
                        leverage,
                        self.heston.rho,
                        (sign * z[0], sign * z[1]),
                    )?;
                    if let Some((spec, continuous)) = barrier
                        && log_survival != f64::NEG_INFINITY
                    {
                        if !spec.contains(next) {
                            log_survival = f64::NEG_INFINITY;
                        } else if continuous {
                            let dv = v.midpoint(v_next) * leverage * leverage * dt;
                            if !dv.is_finite() {
                                return Err(HestonSlvMcError::Numerical(
                                    "invalid SLV bridge variance",
                                ));
                            }
                            log_survival += spec.log_survival(s, next, dv);
                        }
                    }
                    Ok((next, v_next, log_survival))
                };
                positive = advance(positive, 1.)?;
                if paired {
                    negative = advance(negative, -1.)?;
                }
                if let Some(oi) = obs_at_step[k] {
                    obs_pos[oi] = positive.0;
                    obs_neg[oi] = negative.0;
                }
            }
            Ok((
                settle(&obs_pos, positive.2),
                paired.then(|| settle(&obs_neg, negative.2)),
            ))
        })
    }
}
