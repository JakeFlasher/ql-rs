//! $R$-replicate Owen-scrambled RQMC variance estimator and Giles–Waterhouse
//! (2009) greedy power-of-two adaptive MLQMC allocator.

use super::{
    MlqmcConfig, MlqmcError, MlqmcLevelReport, MlqmcReport, SamplingVariance,
    bridge::level_scrambles,
};
use crate::{MonteCarloMoments, sample_moments::OrderedSum};
use ql_ad::ScaledJetCoeff as Wide;

/// Level evaluator interface for adaptive Giles–Waterhouse MLQMC.
///
/// Implementations cache per-level Sobol direction tables and scratch buffers so
/// progressive power-of-two doublings (`N -> 2N`) evaluate only the new ordinals
/// `start_ordinal .. start_ordinal + count` with zero wasted points.
pub trait MlqmcLevelEvaluator {
    /// Evaluate ordinals `start_ordinal .. start_ordinal + count` for
    /// `(level, replicate)` using `scramble_seed`, returning `(sum_of_values, total_work)`.
    ///
    /// `total_work` must be finite and strictly positive (for `count > 0`).
    fn eval_range(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(f64, f64), MlqmcError>;
}

// A block contains either individual points from our own samplers, or
// the single block mean supplied by an external aggregate evaluator.
pub(super) trait BlockEvaluator {
    fn eval_block(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(MonteCarloMoments, f64), MlqmcError>;
}

impl<E: MlqmcLevelEvaluator> BlockEvaluator for E {
    fn eval_block(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(MonteCarloMoments, f64), MlqmcError> {
        let (sum, work) = self.eval_range(level, replicate, scramble_seed, start_ordinal, count)?;
        let mut block = MonteCarloMoments::in_path_order();
        block.push(sum / f64::from(count))?;
        Ok((block, work))
    }
}

#[derive(Clone, Debug)]
struct ReplicateState {
    scramble_seed: u32,
    net: super::Net,
    origin: f64,
    shift: Wide,
    work: f64,
}

impl ReplicateState {
    fn double(&mut self, block: MonteCarloMoments, work: f64) -> Result<(), MlqmcError> {
        self.work += work;
        if work <= 0. || !self.work.is_finite() {
            return Err(MlqmcError::Numerical("invalid MLQMC block work"));
        }
        // Each doubling appends exactly as many points as we already
        // have. Average the two halves without rounding either first.
        let mut merged = MonteCarloMoments::in_path_order();
        merged.push_replicate_mean(&self.net.points)?;
        merged.push_replicate_mean(&block)?;
        self.net = super::Net::new(merged)?;

        // Preserve the original centered block order for ordinary means.
        let delta = block.sample_mean()? - self.origin;
        self.shift = (self.shift + Wide::from_f64(delta)) * 0.5;
        let mean = self.origin + self.shift.to_f64();
        if mean.is_finite() && mean.abs() > 1e-8 * self.origin.abs() {
            self.net.mean = mean;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct LevelState {
    level: usize,
    log2_points: u32,
    replicates: Vec<ReplicateState>,
    mean: f64,
    sampling: SamplingVariance,
    total_work: f64,
}

impl LevelState {
    fn init(
        level: usize,
        cfg: &MlqmcConfig,
        eval: &mut impl BlockEvaluator,
    ) -> Result<Self, MlqmcError> {
        let mut replicates = Vec::with_capacity(cfg.replicates);
        let n0 = 1_u32 << cfg.initial_log2_points;
        let seeds = level_scrambles(cfg.seed, level, cfg.replicates, cfg.scramble_mode);
        for (r, seed) in seeds.enumerate() {
            let (block, work) = eval.eval_block(level, r, seed, 0, n0)?;
            if work <= 0. || !work.is_finite() {
                return Err(MlqmcError::Numerical("invalid MLQMC block work"));
            }
            let net = super::Net::new(block)?;
            replicates.push(ReplicateState {
                scramble_seed: seed,
                origin: net.mean,
                net,
                shift: Wide::ZERO,
                work,
            });
        }
        let mut state = Self {
            level,
            log2_points: cfg.initial_log2_points,
            replicates,
            mean: 0.0,
            sampling: SamplingVariance::default(),
            total_work: 0.0,
        };
        state.recompute_stats()?;
        Ok(state)
    }

    fn double_points(&mut self, eval: &mut impl BlockEvaluator) -> Result<(), MlqmcError> {
        let old_n = 1_u32 << self.log2_points;
        for (r, rep) in self.replicates.iter_mut().enumerate() {
            let (block, work) = eval.eval_block(self.level, r, rep.scramble_seed, old_n, old_n)?;
            rep.double(block, work)?;
        }
        self.log2_points += 1;
        self.recompute_stats()
    }

    fn recompute_stats(&mut self) -> Result<(), MlqmcError> {
        debug_assert!(self.replicates.len() >= 2);
        let (mean, sampling) =
            super::rqmc_mean_and_variance(self.replicates.iter().map(|r| &r.net))?;
        let total_work: f64 = self.replicates.iter().map(|rep| rep.work).sum();
        if !mean.is_finite() || !sampling.variance.is_finite() || !total_work.is_finite() {
            return Err(MlqmcError::Numerical("non-finite MLQMC level statistics"));
        }
        self.mean = mean;
        self.sampling = sampling;
        self.total_work = total_work;
        Ok(())
    }

    fn more_efficient_than(&self, other: &Self) -> bool {
        let a = self.sampling.variance / self.total_work;
        let b = other.sampling.variance / other.total_work;
        if a.is_normal()
            && b.is_normal()
            && self.sampling.variance.is_normal()
            && other.sampling.variance.is_normal()
        {
            return a > b;
        }
        // Compare the unrounded scores by cross multiplication when
        // cash or work units would overflow the ratios or lose a square.
        let variance = |l: &Self| {
            let se = Wide::from_f64(l.sampling.standard_error);
            se * se
        };
        (variance(self) * other.total_work - variance(other) * self.total_work).hi > 0.
    }

    fn to_report(&self) -> MlqmcLevelReport {
        let n = 1_usize << self.log2_points;
        let r = self.replicates.len();
        MlqmcLevelReport {
            level: self.level,
            log2_points: self.log2_points,
            points_per_replicate: n,
            replicates: r,
            mean: self.mean,
            rqmc_variance: self.sampling.variance,
            standard_error: self.sampling.standard_error,
            work: self.total_work,
            mean_cost_per_sample: self.total_work / ((n * r) as f64),
        }
    }
}

/// Estimate weak convergence order $\alpha$ from observed level corrections
/// $|\hat Y_\ell|$ on $\ell \in \{1 \dots L\}$ via OLS on $\log_2 |\hat Y_\ell|$,
/// ignoring noise-dominated levels and falling back to `1.0` when fewer than
/// two signal-dominated levels are available.
fn estimate_weak_order_alpha(levels: &[LevelState], fixed_alpha: Option<f64>) -> f64 {
    if let Some(alpha) = fixed_alpha {
        return alpha;
    }
    let pairs: Vec<(f64, f64)> = levels
        .iter()
        .skip(1)
        .filter_map(|l| {
            let abs_m = l.mean.abs();
            let se = l.sampling.standard_error;
            (abs_m > 0.0 && abs_m > 2.0 * se).then(|| (l.level as f64, abs_m.log2()))
        })
        .collect();
    super::ols_slope(&pairs).map_or(1.0, |s| (-s).clamp(0.5, 2.0))
}

/// Weak-bias extrapolation following Giles (2008) & Giles–Waterhouse (2009):
/// combines the finest level $|\hat Y_L|$ and penultimate level
/// $|\hat Y_{L-1}| / 2^\alpha$ divided by $(2^\alpha - 1)$ so an accidental sign
/// flip at level $L$ cannot trigger premature termination.
fn extrapolate_weak_bias(levels: &[LevelState], alpha: f64) -> f64 {
    let decay = (-alpha).exp2();
    let denom = -(-alpha * std::f64::consts::LN_2).exp_m1();
    let last = levels.last().expect("at least two levels").mean.abs();
    let max_term = if levels.len() >= 3 {
        let prev = levels[levels.len() - 2].mean.abs() * decay;
        last.max(prev)
    } else {
        last
    };
    max_term * decay / denom
}

/// Adaptive Giles–Waterhouse (2009) power-of-two MLQMC allocator.
///
/// Runs $R \ge 8$ independent Owen-scrambled replicates per level, computes the
/// unbiased RQMC level variance
/// $\hat V_\ell^{\mathrm{RQMC}} = \frac{1}{R(R-1)}\sum_{r=1}^R (\bar Y_{\ell,r} - \hat Y_\ell)^2$,
/// greedily doubles $N_{\ell^*} \leftarrow 2 N_{\ell^*}$ on
/// $\arg\max_\ell (\hat V_\ell^{\mathrm{RQMC}} / C_\ell(N_\ell))$ until
/// $\sum_\ell \hat V_\ell^{\mathrm{RQMC}} \le \varepsilon^2 / 2$, and refines
/// $L \leftarrow L + 1$ until the weak-bias estimate is $\le \varepsilon / \sqrt{2}$
/// or `cfg.max_level` is reached.
pub fn adaptive_mlqmc<E: MlqmcLevelEvaluator>(
    cfg: &MlqmcConfig,
    eval: &mut E,
) -> Result<MlqmcReport, MlqmcError> {
    adaptive_blocks(cfg, eval)
}

pub(super) fn adaptive_blocks(
    cfg: &MlqmcConfig,
    eval: &mut impl BlockEvaluator,
) -> Result<MlqmcReport, MlqmcError> {
    cfg.validate()?;
    let target_se = cfg.tolerance * std::f64::consts::FRAC_1_SQRT_2;
    let target_var = 0.5 * cfg.tolerance * cfg.tolerance;
    let init_max_l = cfg.initial_max_level.clamp(1, cfg.max_level);

    let mut levels = Vec::with_capacity(cfg.max_level + 1);
    for l in 0..=init_max_l {
        levels.push(LevelState::init(l, cfg, eval)?);
    }

    loop {
        // Phase 1: Giles–Waterhouse greedy doubling until total RQMC variance <= eps^2 / 2.
        let total = loop {
            let total = levels.iter().fold(SamplingVariance::default(), |acc, l| {
                acc.combine(l.sampling)
            });
            let within_budget = if target_var.is_normal() {
                total.variance <= target_var
            } else {
                total.standard_error <= target_se
            };
            if within_budget {
                break total;
            }
            let mut best_idx: Option<usize> = None;
            for (idx, l) in levels.iter().enumerate() {
                if l.log2_points >= cfg.max_log2_points || l.sampling.standard_error <= 0.0 {
                    continue;
                }
                if best_idx.is_none_or(|best| l.more_efficient_than(&levels[best])) {
                    best_idx = Some(idx);
                }
            }
            let Some(l_star) = best_idx else {
                return Err(MlqmcError::SampleLimitExceeded);
            };
            levels[l_star].double_points(eval)?;
        };

        // Phase 2: Weak-bias extrapolation and adaptive level expansion.
        let alpha = estimate_weak_order_alpha(&levels, cfg.weak_order_alpha);
        let estimated_bias = extrapolate_weak_bias(&levels, alpha);
        let tolerance_met = estimated_bias <= target_se;
        if tolerance_met || levels.len() > cfg.max_level {
            let mut sum = OrderedSum::default();
            for level in &levels {
                sum.add(level.mean);
            }
            let estimate = sum.value();
            let total_work: f64 = levels.iter().map(|l| l.total_work).sum();
            if !estimate.is_finite()
                || !total.variance.is_finite()
                || !total_work.is_finite()
                || !estimated_bias.is_finite()
            {
                return Err(MlqmcError::Numerical("non-finite MLQMC final report"));
            }
            return Ok(MlqmcReport {
                estimate,
                standard_error: total.standard_error,
                total_rqmc_variance: total.variance,
                estimated_bias,
                estimated_alpha: alpha,
                tolerance_met,
                total_work,
                levels: levels.iter().map(LevelState::to_report).collect(),
            });
        }

        let next_level = levels.len();
        levels.push(LevelState::init(next_level, cfg, eval)?);
    }
}

struct ClosureEvaluator<F> {
    f: F,
}

impl<F> BlockEvaluator for ClosureEvaluator<F>
where
    F: FnMut(usize, u32, u32) -> Result<(f64, f64), MlqmcError>,
{
    fn eval_block(
        &mut self,
        level: usize,
        _replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(MonteCarloMoments, f64), MlqmcError> {
        let mut block = MonteCarloMoments::in_path_order();
        let mut work = 0.0;
        for i in 0..count {
            let (y, c) = (self.f)(level, scramble_seed, start_ordinal + i)?;
            if !y.is_finite() || !c.is_finite() || c <= 0.0 {
                return Err(MlqmcError::Numerical(
                    "invalid value or non-positive cost from MLQMC closure",
                ));
            }
            block.push(y)?;
            work += c;
        }
        Ok((block, work))
    }
}

/// Closure-based adaptive MLQMC entry point taking
/// `sample(level, scramble_seed, ordinal) -> Result<(value, cost), MlqmcError>`.
pub fn adaptive_mlqmc_with_cost<F>(cfg: &MlqmcConfig, sample: F) -> Result<MlqmcReport, MlqmcError>
where
    F: FnMut(usize, u32, u32) -> Result<(f64, f64), MlqmcError>,
{
    let mut eval = ClosureEvaluator { f: sample };
    adaptive_blocks(cfg, &mut eval)
}

/// One data point `(m, N = 2^m, mean, rqmc_variance)` in an RQMC variance-rate diagnostic.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcVarianceRatePoint {
    pub log2_points: u32,
    pub points_per_replicate: usize,
    pub mean: f64,
    pub rqmc_variance: f64,
    pub standard_error: f64,
}

/// Diagnostic report measuring the RQMC variance decay rate
/// $-\Delta \log_2 \hat V_\ell^{\mathrm{RQMC}} / \Delta m$ across powers of two.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcVarianceRateReport {
    pub level: usize,
    pub replicates: usize,
    pub points: Vec<MlqmcVarianceRatePoint>,
    /// OLS slope $-\Delta \log_2 \hat V_\ell^{\mathrm{RQMC}} / \Delta m$
    /// (`~1.0` for standard MC, `>= 1.5` up to `~3.0` for Owen-scrambled RQMC).
    pub variance_decay_rate: f64,
}

/// Progressively double `m` from `min_log2_points` through `max_log2_points` at
/// `level` (reusing all previously evaluated points) and measure the OLS RQMC
/// variance decay rate $-\Delta \log_2 \hat V_\ell^{\mathrm{RQMC}} / \Delta m$.
pub fn estimate_rqmc_variance_rate<E: MlqmcLevelEvaluator>(
    level: usize,
    min_log2_points: u32,
    max_log2_points: u32,
    replicates: usize,
    seed: u64,
    eval: &mut E,
) -> Result<MlqmcVarianceRateReport, MlqmcError> {
    estimate_block_variance_rate(
        level,
        min_log2_points,
        max_log2_points,
        MlqmcConfig {
            replicates,
            seed,
            ..Default::default()
        },
        eval,
    )
}

pub(super) fn estimate_block_variance_rate(
    level: usize,
    min_log2_points: u32,
    max_log2_points: u32,
    mut cfg: MlqmcConfig,
    eval: &mut impl BlockEvaluator,
) -> Result<MlqmcVarianceRateReport, MlqmcError> {
    let replicates = cfg.replicates;
    if level > super::MLQMC_MAX_LEVEL_CAP {
        return Err(MlqmcError::InvalidInput(
            "level must be <= MLQMC_MAX_LEVEL_CAP",
        ));
    }
    if !(super::MLQMC_MIN_REPLICATES..=super::MLQMC_MAX_REPLICATES).contains(&replicates) {
        return Err(MlqmcError::InvalidInput(
            "replicates R must lie in MLQMC_MIN_REPLICATES..=MLQMC_MAX_REPLICATES for variance rate estimation",
        ));
    }
    if min_log2_points == 0
        || min_log2_points >= max_log2_points
        || max_log2_points > super::MLQMC_MAX_LOG2_POINTS
    {
        return Err(MlqmcError::InvalidInput(
            "require 1 <= min_log2_points < max_log2_points <= 24",
        ));
    }
    cfg.initial_log2_points = min_log2_points;
    let mut state = LevelState::init(level, &cfg, eval)?;
    let mut points = Vec::with_capacity((max_log2_points - min_log2_points + 1) as usize);
    loop {
        points.push(MlqmcVarianceRatePoint {
            log2_points: state.log2_points,
            points_per_replicate: 1_usize << state.log2_points,
            mean: state.mean,
            rqmc_variance: state.sampling.variance,
            standard_error: state.sampling.standard_error,
        });
        if state.log2_points >= max_log2_points {
            break;
        }
        state.double_points(eval)?;
    }

    let valid: Vec<(f64, f64)> = points
        .iter()
        .filter(|p| p.standard_error > 0.)
        .map(|p| (p.log2_points as f64, 2. * p.standard_error.log2()))
        .collect();
    if valid.len() < 2 {
        return Err(MlqmcError::Numerical(
            "insufficient positive variance points to fit RQMC decay rate",
        ));
    }
    let slope = super::ols_slope(&valid)
        .ok_or(MlqmcError::Numerical("non-finite RQMC variance decay rate"))?;
    let variance_decay_rate = -slope;
    Ok(MlqmcVarianceRateReport {
        level,
        replicates,
        points,
        variance_decay_rate,
    })
}
