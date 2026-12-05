//! Guyon & Henry-Labordère / van der Stoep–Grzelak–Oosterlee multi-step particle
//! Monte Carlo calibration and simulation for the Heston Stochastic Local Volatility
//! (`SLV`) model (`QuantLib::HestonSLVMCModel` & `QuantLib::HestonSLVProcess`).

use crate::{
    BridgeOrdering, BridgeUnits, BrownianSequence, MAX_SOBOL_DIMENSION, PhiloxRng,
    SobolBrownianGenerator, SobolFamily,
};
use ql_ad::Real;
use ql_models::ql_curves::YieldTermStructure;
use ql_models::{HestonParams, LocalVolSurface, ModelsError, hw_decay_ratio};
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
        let j = ks
            .partition_point(|&k| k <= strike)
            .saturating_sub(1)
            .min(n - 2);
        let dk = ks[j + 1] - ks[j];
        if dk <= 1e-15 * ks[j].max(1.0) {
            vs[j]
        } else {
            vs[j] + (strike - ks[j]) * (vs[j + 1] - vs[j]) / dk
        }
    }

    /// Evaluate interpolated value at `(t, strike)` with constant extrapolation,
    /// matching `QuantLib::FixedLocalVolSurface::localVolImpl`.
    #[inline]
    pub fn eval(&self, t: f64, strike: f64) -> f64 {
        let n_t = self.times.len();
        let tc = t.clamp(self.times[0], self.times[n_t - 1]);
        let idx = self.times.partition_point(|&tk| tk < tc).min(n_t - 1);
        if idx == 0
            || (tc - self.times[idx]).abs() <= 42.0 * f64::EPSILON * self.times[idx].max(1.0)
        {
            self.eval_slice(idx, strike)
        } else {
            let early = self.eval_slice(idx - 1, strike);
            let later = self.eval_slice(idx, strike);
            let dt = self.times[idx] - self.times[idx - 1];
            early + (later - early) * (tc - self.times[idx - 1]) / dt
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

fn build_slv_time_grid(
    end_time: f64,
    mandatory_times: &[f64],
    target_steps: usize,
) -> Result<Vec<f64>, HestonSlvMcError> {
    if !end_time.is_finite() || end_time <= 0.0 {
        return Err(HestonSlvMcError::InvalidInput(
            "SLV end_time must be finite and strictly positive",
        ));
    }
    let steps = target_steps.max(2);
    let dt_max = end_time / steps as f64;

    let mut knots: Vec<f64> = mandatory_times
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t > 0.0 && *t < end_time)
        .collect();
    knots.push(end_time);
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * end_time.max(1.0));

    let mut grid = Vec::with_capacity(steps + knots.len() + 1);
    grid.push(0.0);
    let mut prev = 0.0;
    for knot in knots {
        let span = knot - prev;
        if span <= 1e-14 * end_time.max(1.0) {
            continue;
        }
        let n_sub = ((span / dt_max) - 1e-11).ceil().max(1.0) as usize;
        let sub_dt = span / n_sub as f64;
        for j in 1..n_sub {
            grid.push(prev + j as f64 * sub_dt);
        }
        grid.push(knot);
        prev = knot;
    }
    Ok(grid)
}

/// Single step of `QuantLib::HestonSLVProcess::evolve(t0, [S, V], dt, [dw0, dw1])`,
/// smoothed across `mixed_sigma -> 0` and `kappa -> 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn evolve_slv_step(
    s0: f64,
    v0: f64,
    l0: f64,
    mu_dt: f64,
    dt: f64,
    kappa: f64,
    theta: f64,
    mixed_sigma: f64,
    rho: f64,
    rho_compl: f64,
    dw0: f64,
    dw1: f64,
) -> (f64, f64) {
    let v0_pos = v0.max(0.0);
    let ex = (-kappa * dt).exp();
    let m = theta + (v0_pos - theta) * ex;

    if mixed_sigma < 1e-10 || m <= 1e-16 {
        let v1 = m.max(0.0);
        let v_eff = 0.5 * (v0_pos + v1) * l0 * l0;
        let z_spot = rho * dw1 + rho_compl * dw0;
        let s1 = s0 * (mu_dt - 0.5 * v_eff * dt + (v_eff * dt).max(0.0).sqrt() * z_spot).exp();
        return (s1, v1);
    }

    let one_m_ex_over_kappa = dt * hw_decay_ratio(kappa * dt);
    let sig2 = mixed_sigma * mixed_sigma;
    let s2 = (v0_pos * sig2 * ex * one_m_ex_over_kappa
        + 0.5 * theta * sig2 * kappa * one_m_ex_over_kappa * one_m_ex_over_kappa)
        .max(0.0);
    let psi = s2 / (m * m);

    let v1 = if psi < 1.5 {
        let inv_psi = 2.0 / psi.max(1e-16);
        let b2 = inv_psi - 1.0 + (inv_psi * (inv_psi - 1.0)).max(0.0).sqrt();
        let b = b2.sqrt();
        let a = m / (1.0 + b2);
        a * (b + dw1) * (b + dw1)
    } else {
        let p = (psi - 1.0) / (psi + 1.0);
        let beta = (1.0 - p) / m;
        let u = Real::norm_cdf(dw1);
        if u <= p {
            0.0
        } else {
            ((1.0 - p) / (1.0 - u).max(f64::MIN_POSITIVE)).ln() / beta
        }
    };

    let v_eff = 0.5 * (v0_pos + v1) * l0 * l0;
    let s1 = s0
        * (mu_dt - 0.5 * v_eff * dt
            + (rho / mixed_sigma)
                * l0
                * (v1 - kappa * theta * dt + 0.5 * (v0_pos + v1) * kappa * dt - v0_pos)
            + rho_compl * (v_eff * dt).max(0.0).sqrt() * dw0)
            .exp();
    (s1, v1)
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

/// Calibrated particle-MC Heston Stochastic Local Volatility model matching
/// `QuantLib::HestonSLVMCModel`.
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
        let end_time = day_counter.year_fraction(ref_date, end_date, None, None);
        if !end_time.is_finite() || end_time <= 0.0 {
            return Err(HestonSlvMcError::InvalidInput(
                "end_date must be strictly after r_curve.reference_date()",
            ));
        }
        let mut mandatory = config.mandatory_times.clone();
        for &d in &config.mandatory_dates {
            mandatory.push(day_counter.year_fraction(ref_date, d, None, None));
        }
        let mut model = Self::calibrate_timed_impl(
            local_vol,
            heston,
            spot,
            r_curve,
            q_curve,
            day_counter,
            end_time,
            &mandatory,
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
        let ref_date = r_curve.reference_date();
        let mut mandatory = config.mandatory_times.clone();
        for &d in &config.mandatory_dates {
            mandatory.push(day_counter.year_fraction(ref_date, d, None, None));
        }
        Self::calibrate_timed_impl(
            local_vol,
            heston,
            spot,
            Arc::new(r_curve.clone()),
            Arc::new(q_curve.clone()),
            day_counter,
            end_time,
            &mandatory,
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
        mandatory_times: &[f64],
        config: &HestonSlvMcConfig,
    ) -> Result<Self, HestonSlvMcError>
    where
        L: LocalVolSurface<f64> + ?Sized,
    {
        if !spot.is_finite()
            || spot <= 0.0
            || !heston.v0.is_finite()
            || heston.v0 <= 0.0
            || !heston.kappa.is_finite()
            || heston.kappa < 0.0
            || !heston.theta.is_finite()
            || heston.theta < 0.0
            || !heston.sigma_v.is_finite()
            || heston.sigma_v < 0.0
            || !heston.rho.is_finite()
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

        let time_grid = build_slv_time_grid(end_time, mandatory_times, config.calibration_steps)?;
        let n_times = time_grid.len();
        let n_steps = n_times - 1;
        let n_bins = config.n_bins;
        let n_particles = config.n_particles;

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
        for t_strikes in &mut strikes_per_time {
            for (j, s_val) in t_strikes.iter_mut().enumerate() {
                *s_val = (spot + ((j as isize - half_bin) as f64) * dx0).max(1e-12);
            }
        }

        // Pre-draw shocks [particle][step][2] when SobolDiagonal is used (since Sobol paths are
        // generated path-by-path by Brownian bridge, whereas particle calibration advances step-by-step).
        let mixed_sigma = config.mixing_factor * heston.sigma_v;
        let rho_compl = (1.0 - heston.rho * heston.rho).max(0.0).sqrt();

        let sobol_shocks: Option<Vec<f64>> = match config.generator {
            SlvMcGenerator::Philox { .. } => None,
            SlvMcGenerator::SobolDiagonal {
                family,
                direction_seed,
            } => {
                if 2 * n_steps <= MAX_SOBOL_DIMENSION {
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
                    let mut all = vec![0.0; n_particles * n_steps * 2];
                    for i in 0..n_particles {
                        let p = sobol_gen
                            .next_path()
                            .map_err(|e| HestonSlvMcError::Sobol(e.to_string()))?;
                        let base = i * n_steps * 2;
                        all[base..(base + n_steps * 2)].copy_from_slice(p);
                    }
                    Some(all)
                } else {
                    None
                }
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
            let dt = t1 - t0;

            let df0 = r_curve.discount_factor(t0);
            let df1 = r_curve.discount_factor(t1);
            let qf0 = q_curve.discount_factor(t0);
            let qf1 = q_curve.discount_factor(t1);
            if df0 <= 0.0 || df1 <= 0.0 || qf0 <= 0.0 || qf1 <= 0.0 {
                return Err(HestonSlvMcError::InvalidInput(
                    "non-positive discount factor in HestonSlvMcModel calibration",
                ));
            }
            let mu_dt = (qf1 / qf0).ln() - (df1 / df0).ln();

            let prev_ks = &strikes_per_time[step_idx - 1];
            let prev_ls = &values_per_time[step_idx - 1];
            let eval_prev_l = |s_val: f64| -> f64 {
                let m = prev_ks.len();
                if m == 1 || prev_ks[0] >= prev_ks[m - 1] {
                    return prev_ls[m / 2];
                }
                if s_val <= prev_ks[0] {
                    return prev_ls[0];
                }
                if s_val >= prev_ks[m - 1] {
                    return prev_ls[m - 1];
                }
                let j = prev_ks
                    .partition_point(|&k| k <= s_val)
                    .saturating_sub(1)
                    .min(m - 2);
                let dk = prev_ks[j + 1] - prev_ks[j];
                if dk <= 1e-15 * prev_ks[j].max(1.0) {
                    prev_ls[j]
                } else {
                    prev_ls[j] + (s_val - prev_ks[j]) * (prev_ls[j + 1] - prev_ls[j]) / dk
                }
            };

            for (i, (s_p, v_p)) in particles.iter_mut().enumerate() {
                let (dw0, dw1) = if let Some(ref buf) = sobol_shocks {
                    let off = (i * n_steps + (step_idx - 1)) * 2;
                    (buf[off], buf[off + 1])
                } else {
                    let z = philox.normal4(i as u64, (step_idx - 1) as u32);
                    (z[0], z[1])
                };
                let l0 = eval_prev_l(*s_p);
                let (s_next, v_next) = evolve_slv_step(
                    *s_p,
                    *v_p,
                    l0,
                    mu_dt,
                    dt,
                    heston.kappa,
                    heston.theta,
                    mixed_sigma,
                    heston.rho,
                    rho_compl,
                    dw0,
                    dw1,
                );
                if !s_next.is_finite() || s_next <= 0.0 || !v_next.is_finite() {
                    return Err(HestonSlvMcError::Numerical(
                        "non-finite particle state during SLV calibration",
                    ));
                }
                *s_p = s_next;
                *v_p = v_next;
            }

            particles.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut s_idx = 0usize;
            for b in 0..n_bins {
                let inc = k_per_bin + usize::from(b < rem_bins);
                let e_idx = s_idx + inc;
                let mut sum_v = 0.0;
                for p in &particles[s_idx..e_idx] {
                    sum_v += p.1;
                }
                let cond_v = (sum_v / inc as f64).max(1e-14);
                let bin_spot = 0.5 * (particles[e_idx - 1].0 + particles[s_idx].0);
                let lv = local_vol.local_vol(t1, bin_spot)?;
                strikes_per_time[step_idx][b] = bin_spot;
                values_per_time[step_idx][b] = (lv * lv / cond_v).max(0.0).sqrt();
                s_idx = e_idx;
            }
        }

        let reference_date = r_curve.reference_date();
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
        knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * expiry_time.max(1.0));

        let mut grid = Vec::with_capacity(knots.len() + 1);
        grid.push(0.0);
        grid.extend(knots);
        Ok(grid)
    }

    /// Monte Carlo European Call or Put pricing under the calibrated SLV process
    /// using antithetic variates; returns `(price, standard_error)`.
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

        let grid = self.simulation_grid(expiry_time, &[])?;
        let m_steps = grid.len() - 1;
        let mut step_mu_dt = Vec::with_capacity(m_steps);
        for k in 0..m_steps {
            let t0 = grid[k];
            let t1 = grid[k + 1];
            let mu_dt = (self.q_curve.discount_factor(t1) / self.q_curve.discount_factor(t0)).ln()
                - (self.r_curve.discount_factor(t1) / self.r_curve.discount_factor(t0)).ln();
            step_mu_dt.push(mu_dt);
        }

        let df_end = self.r_curve.discount_factor(expiry_time);
        let mixed_sigma = self.mixing_factor * self.heston.sigma_v;
        let rho_compl = (1.0 - self.heston.rho * self.heston.rho).max(0.0).sqrt();
        let rng = PhiloxRng::new(seed);
        let n_pairs = n_paths.div_ceil(2);

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for p in 0..n_pairs {
            let mut s_pos = self.spot;
            let mut v_pos = self.heston.v0;
            let mut s_neg = self.spot;
            let mut v_neg = self.heston.v0;

            for k in 0..m_steps {
                let t0 = grid[k];
                let dt = grid[k + 1] - t0;
                let z = rng.normal4(p as u64, k as u32);
                let l_pos = self.leverage.eval(t0, s_pos);
                let l_neg = self.leverage.eval(t0, s_neg);
                (s_pos, v_pos) = evolve_slv_step(
                    s_pos,
                    v_pos,
                    l_pos,
                    step_mu_dt[k],
                    dt,
                    self.heston.kappa,
                    self.heston.theta,
                    mixed_sigma,
                    self.heston.rho,
                    rho_compl,
                    z[0],
                    z[1],
                );
                (s_neg, v_neg) = evolve_slv_step(
                    s_neg,
                    v_neg,
                    l_neg,
                    step_mu_dt[k],
                    dt,
                    self.heston.kappa,
                    self.heston.theta,
                    mixed_sigma,
                    self.heston.rho,
                    rho_compl,
                    -z[0],
                    -z[1],
                );
            }
            let pay_pos = if is_call {
                (s_pos - strike).max(0.0)
            } else {
                (strike - s_pos).max(0.0)
            };
            let pay_neg = if is_call {
                (s_neg - strike).max(0.0)
            } else {
                (strike - s_neg).max(0.0)
            };
            let pair_val = 0.5 * (pay_pos + pay_neg) * df_end;
            sum += pair_val;
            sum_sq += pair_val * pair_val;
        }

        let n_f = n_pairs as f64;
        let mean = sum / n_f;
        let se = ((sum_sq / n_f - mean * mean).max(0.0) / n_f).sqrt();
        Ok((mean, se))
    }

    pub fn price_european_dated(
        &self,
        strike: f64,
        expiry_date: Date,
        is_call: bool,
        n_paths: usize,
        seed: u64,
    ) -> Result<(f64, f64), HestonSlvMcError> {
        let t = self
            .day_counter
            .year_fraction(self.reference_date, expiry_date, None, None);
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

        let breached_at_start = if is_down {
            self.spot <= spec.barrier
        } else {
            self.spot >= spec.barrier
        };
        if breached_at_start {
            if is_knock_out {
                return Ok((spec.rebate * self.r_curve.discount_factor(expiry_time), 0.0));
            } else {
                return self.price_european(spec.strike, expiry_time, spec.is_call, n_paths, seed);
            }
        }

        let grid = self.simulation_grid(expiry_time, &[])?;
        let m_steps = grid.len() - 1;
        let mut step_mu_dt = Vec::with_capacity(m_steps);
        for k in 0..m_steps {
            let t0 = grid[k];
            let t1 = grid[k + 1];
            let mu_dt = (self.q_curve.discount_factor(t1) / self.q_curve.discount_factor(t0)).ln()
                - (self.r_curve.discount_factor(t1) / self.r_curve.discount_factor(t0)).ln();
            step_mu_dt.push(mu_dt);
        }

        let df_end = self.r_curve.discount_factor(expiry_time);
        let mixed_sigma = self.mixing_factor * self.heston.sigma_v;
        let rho_compl = (1.0 - self.heston.rho * self.heston.rho).max(0.0).sqrt();
        let rng = PhiloxRng::new(seed);
        let n_pairs = n_paths.div_ceil(2);
        let ln_b = spec.barrier.ln();

        let sim_one = |sign: f64, p_idx: u64| -> f64 {
            let mut s = self.spot;
            let mut v = self.heston.v0;
            let mut survival = 1.0_f64;

            for k in 0..m_steps {
                let t0 = grid[k];
                let dt = grid[k + 1] - t0;
                let z = rng.normal4(p_idx, k as u32);
                let l0 = self.leverage.eval(t0, s);
                let (s_next, v_next) = evolve_slv_step(
                    s,
                    v,
                    l0,
                    step_mu_dt[k],
                    dt,
                    self.heston.kappa,
                    self.heston.theta,
                    mixed_sigma,
                    self.heston.rho,
                    rho_compl,
                    sign * z[0],
                    sign * z[1],
                );
                let hit = if is_down {
                    s_next <= spec.barrier
                } else {
                    s_next >= spec.barrier
                };
                if hit {
                    survival = 0.0;
                } else if spec.continuous_bridge {
                    let v_eff = (0.5 * (v + v_next) * l0 * l0 * dt).max(1e-16);
                    let d0 = (s.ln() - ln_b).abs();
                    let d1 = (s_next.ln() - ln_b).abs();
                    let p_no_hit = 1.0 - (-2.0 * d0 * d1 / v_eff).exp();
                    survival *= p_no_hit.clamp(0.0, 1.0);
                }
                s = s_next;
                v = v_next;
            }

            let vanilla = if spec.is_call {
                (s - spec.strike).max(0.0)
            } else {
                (spec.strike - s).max(0.0)
            };
            let hit_prob = 1.0 - survival;
            let val = if is_knock_out {
                survival * vanilla + hit_prob * spec.rebate
            } else {
                hit_prob * vanilla + survival * spec.rebate
            };
            val * df_end
        };

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for p in 0..n_pairs {
            let pair = 0.5 * (sim_one(1.0, p as u64) + sim_one(-1.0, p as u64));
            sum += pair;
            sum_sq += pair * pair;
        }
        let n_f = n_pairs as f64;
        let mean = sum / n_f;
        let se = ((sum_sq / n_f - mean * mean).max(0.0) / n_f).sqrt();
        Ok((mean, se))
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

        if self.spot <= spec.lower_barrier || self.spot >= spec.upper_barrier {
            if spec.is_knock_out {
                return Ok((spec.rebate * self.r_curve.discount_factor(expiry_time), 0.0));
            } else {
                return self.price_european(spec.strike, expiry_time, spec.is_call, n_paths, seed);
            }
        }

        let grid = self.simulation_grid(expiry_time, &[])?;
        let m_steps = grid.len() - 1;
        let mut step_mu_dt = Vec::with_capacity(m_steps);
        for k in 0..m_steps {
            let t0 = grid[k];
            let t1 = grid[k + 1];
            let mu_dt = (self.q_curve.discount_factor(t1) / self.q_curve.discount_factor(t0)).ln()
                - (self.r_curve.discount_factor(t1) / self.r_curve.discount_factor(t0)).ln();
            step_mu_dt.push(mu_dt);
        }

        let df_end = self.r_curve.discount_factor(expiry_time);
        let mixed_sigma = self.mixing_factor * self.heston.sigma_v;
        let rho_compl = (1.0 - self.heston.rho * self.heston.rho).max(0.0).sqrt();
        let rng = PhiloxRng::new(seed);
        let n_pairs = n_paths.div_ceil(2);
        let ln_lo = spec.lower_barrier.ln();
        let ln_hi = spec.upper_barrier.ln();

        let sim_one = |sign: f64, p_idx: u64| -> f64 {
            let mut s = self.spot;
            let mut v = self.heston.v0;
            let mut survival = 1.0_f64;

            for k in 0..m_steps {
                let t0 = grid[k];
                let dt = grid[k + 1] - t0;
                let z = rng.normal4(p_idx, k as u32);
                let l0 = self.leverage.eval(t0, s);
                let (s_next, v_next) = evolve_slv_step(
                    s,
                    v,
                    l0,
                    step_mu_dt[k],
                    dt,
                    self.heston.kappa,
                    self.heston.theta,
                    mixed_sigma,
                    self.heston.rho,
                    rho_compl,
                    sign * z[0],
                    sign * z[1],
                );
                if s_next <= spec.lower_barrier || s_next >= spec.upper_barrier {
                    survival = 0.0;
                } else {
                    let v_eff = (0.5 * (v + v_next) * l0 * l0 * dt).max(1e-16);
                    let ln_s0 = s.ln();
                    let ln_s1 = s_next.ln();
                    let p_lo = (-2.0 * (ln_s0 - ln_lo) * (ln_s1 - ln_lo) / v_eff).exp();
                    let p_hi = (-2.0 * (ln_hi - ln_s0) * (ln_hi - ln_s1) / v_eff).exp();
                    survival *= (1.0 - p_lo - p_hi).clamp(0.0, 1.0);
                }
                s = s_next;
                v = v_next;
            }

            let vanilla = if spec.is_call {
                (s - spec.strike).max(0.0)
            } else {
                (spec.strike - s).max(0.0)
            };
            let hit_prob = 1.0 - survival;
            let val = if spec.is_knock_out {
                survival * vanilla + hit_prob * spec.rebate
            } else {
                hit_prob * vanilla + survival * spec.rebate
            };
            val * df_end
        };

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for p in 0..n_pairs {
            let pair = 0.5 * (sim_one(1.0, p as u64) + sim_one(-1.0, p as u64));
            sum += pair;
            sum_sq += pair * pair;
        }
        let n_f = n_pairs as f64;
        let mean = sum / n_f;
        let se = ((sum_sq / n_f - mean * mean).max(0.0) / n_f).sqrt();
        Ok((mean, se))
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
            || n_paths < 2
        {
            return Err(HestonSlvMcError::InvalidInput(
                "observation_times must be non-empty, positive, strictly increasing, and n_paths >= 2",
            ));
        }
        let expiry_time = *observation_times.last().unwrap();
        if observation_times
            .windows(2)
            .any(|w| w[1] - w[0] <= 1e-11 * expiry_time.max(1.0))
        {
            return Err(HestonSlvMcError::InvalidInput(
                "observation_times must be strictly separated beyond grid deduplication tolerance",
            ));
        }
        let grid = self.simulation_grid(expiry_time, observation_times)?;
        let m_steps = grid.len() - 1;
        let mut step_mu_dt = Vec::with_capacity(m_steps);
        let mut obs_at_step: Vec<Option<usize>> = vec![None; m_steps];
        let mut obs_cursor = 0usize;
        for k in 0..m_steps {
            let t0 = grid[k];
            let t1 = grid[k + 1];
            let mu_dt = (self.q_curve.discount_factor(t1) / self.q_curve.discount_factor(t0)).ln()
                - (self.r_curve.discount_factor(t1) / self.r_curve.discount_factor(t0)).ln();
            step_mu_dt.push(mu_dt);
            if obs_cursor < observation_times.len()
                && (t1 - observation_times[obs_cursor]).abs() <= 1e-11 * expiry_time.max(1.0)
            {
                obs_at_step[k] = Some(obs_cursor);
                obs_cursor += 1;
            }
        }
        if obs_cursor != observation_times.len() {
            return Err(HestonSlvMcError::InvalidInput(
                "observation_times could not be uniquely mapped onto simulation grid",
            ));
        }

        let df_end = self.r_curve.discount_factor(expiry_time);
        let mixed_sigma = self.mixing_factor * self.heston.sigma_v;
        let rho_compl = (1.0 - self.heston.rho * self.heston.rho).max(0.0).sqrt();
        let rng = PhiloxRng::new(seed);
        let n_pairs = n_paths.div_ceil(2);
        let mut obs_pos = vec![0.0; observation_times.len()];
        let mut obs_neg = vec![0.0; observation_times.len()];

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for p in 0..n_pairs {
            let mut s_pos = self.spot;
            let mut v_pos = self.heston.v0;
            let mut s_neg = self.spot;
            let mut v_neg = self.heston.v0;

            for k in 0..m_steps {
                let t0 = grid[k];
                let dt = grid[k + 1] - t0;
                let z = rng.normal4(p as u64, k as u32);
                let l_pos = self.leverage.eval(t0, s_pos);
                let l_neg = self.leverage.eval(t0, s_neg);
                (s_pos, v_pos) = evolve_slv_step(
                    s_pos,
                    v_pos,
                    l_pos,
                    step_mu_dt[k],
                    dt,
                    self.heston.kappa,
                    self.heston.theta,
                    mixed_sigma,
                    self.heston.rho,
                    rho_compl,
                    z[0],
                    z[1],
                );
                (s_neg, v_neg) = evolve_slv_step(
                    s_neg,
                    v_neg,
                    l_neg,
                    step_mu_dt[k],
                    dt,
                    self.heston.kappa,
                    self.heston.theta,
                    mixed_sigma,
                    self.heston.rho,
                    rho_compl,
                    -z[0],
                    -z[1],
                );
                if let Some(oi) = obs_at_step[k] {
                    obs_pos[oi] = s_pos;
                    obs_neg[oi] = s_neg;
                }
            }

            let pair = 0.5 * (payoff(&obs_pos) + payoff(&obs_neg)) * df_end;
            if !pair.is_finite() {
                return Err(HestonSlvMcError::Numerical(
                    "non-finite path-dependent payoff evaluation",
                ));
            }
            sum += pair;
            sum_sq += pair * pair;
        }

        let n_f = n_pairs as f64;
        let mean = sum / n_f;
        let se = ((sum_sq / n_f - mean * mean).max(0.0) / n_f).sqrt();
        Ok((mean, se))
    }
}
