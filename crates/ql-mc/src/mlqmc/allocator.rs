//! $R$-replicate Owen-scrambled RQMC variance estimator and Giles–Waterhouse
//! (2009) greedy power-of-two adaptive MLQMC allocator.

use super::{MlqmcConfig, MlqmcError, MlqmcLevelReport, MlqmcReport, derive_mlqmc_scramble_seed};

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

/// Compensated accumulator for one Owen-scrambled replicate so large cash offsets
/// do not lose precision in mean or variance calculations.
#[derive(Clone, Debug)]
struct ReplicateState {
    scramble_seed: u32,
    origin: f64,
    has_origin: bool,
    shifted_sum: f64,
    comp: f64,
    work: f64,
    count: usize,
}

impl ReplicateState {
    fn new(scramble_seed: u32) -> Self {
        Self {
            scramble_seed,
            origin: 0.0,
            has_origin: false,
            shifted_sum: 0.0,
            comp: 0.0,
            work: 0.0,
            count: 0,
        }
    }

    fn add_block(
        &mut self,
        block_sum: f64,
        block_work: f64,
        count: usize,
    ) -> Result<(), MlqmcError> {
        if !block_sum.is_finite() || !block_work.is_finite() || block_work <= 0.0 {
            return Err(MlqmcError::Numerical(
                "non-finite sample sum or non-positive work in MLQMC level",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        if !self.has_origin {
            self.origin = block_sum / (count as f64);
            self.has_origin = true;
        }
        let delta = block_sum - self.origin * (count as f64);
        let t = self.shifted_sum + delta;
        let err = if self.shifted_sum.abs() >= delta.abs() {
            (self.shifted_sum - t) + delta
        } else {
            (delta - t) + self.shifted_sum
        };
        self.shifted_sum = t;
        self.comp += err;
        self.work += block_work;
        self.count += count;
        if !self.work.is_finite() || !(self.shifted_sum + self.comp).is_finite() {
            return Err(MlqmcError::Numerical("MLQMC accumulator overflow"));
        }
        Ok(())
    }

    fn mean(&self) -> f64 {
        self.origin + (self.shifted_sum + self.comp) / (self.count as f64)
    }
}

#[derive(Clone, Debug)]
struct LevelState {
    level: usize,
    log2_points: u32,
    replicates: Vec<ReplicateState>,
    mean: f64,
    rqmc_variance: f64,
    total_work: f64,
}

impl LevelState {
    fn init(
        level: usize,
        cfg: &MlqmcConfig,
        eval: &mut impl MlqmcLevelEvaluator,
    ) -> Result<Self, MlqmcError> {
        let mut replicates = Vec::with_capacity(cfg.replicates);
        let n0 = 1_u32 << cfg.initial_log2_points;
        for r in 0..cfg.replicates {
            let seed = derive_mlqmc_scramble_seed(cfg.seed, level, r);
            let mut rep = ReplicateState::new(seed);
            let (sum, work) = eval.eval_range(level, r, seed, 0, n0)?;
            rep.add_block(sum, work, n0 as usize)?;
            replicates.push(rep);
        }
        let mut state = Self {
            level,
            log2_points: cfg.initial_log2_points,
            replicates,
            mean: 0.0,
            rqmc_variance: 0.0,
            total_work: 0.0,
        };
        state.recompute_stats()?;
        Ok(state)
    }

    fn double_points(&mut self, eval: &mut impl MlqmcLevelEvaluator) -> Result<(), MlqmcError> {
        let old_n = 1_u32 << self.log2_points;
        for (r, rep) in self.replicates.iter_mut().enumerate() {
            let (sum, work) = eval.eval_range(self.level, r, rep.scramble_seed, old_n, old_n)?;
            rep.add_block(sum, work, old_n as usize)?;
        }
        self.log2_points += 1;
        self.recompute_stats()
    }

    fn recompute_stats(&mut self) -> Result<(), MlqmcError> {
        let r = self.replicates.len();
        debug_assert!(r >= 2);
        let rf = r as f64;
        // Center on replicate 0 to preserve accuracy on large cash offsets.
        let base = self.replicates[0].mean();
        let mut mean_shift = 0.0;
        let mut total_work = 0.0;
        for rep in &self.replicates {
            mean_shift += rep.mean() - base;
            total_work += rep.work;
        }
        mean_shift /= rf;
        let mean = base + mean_shift;

        let mut sum_sq = 0.0;
        for rep in &self.replicates {
            let diff = (rep.mean() - base) - mean_shift;
            sum_sq += diff * diff;
        }
        let rqmc_variance = sum_sq / (rf * (rf - 1.0));
        if !mean.is_finite() || !rqmc_variance.is_finite() || !total_work.is_finite() {
            return Err(MlqmcError::Numerical("non-finite MLQMC level statistics"));
        }
        self.mean = mean;
        self.rqmc_variance = rqmc_variance;
        self.total_work = total_work;
        Ok(())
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
            rqmc_variance: self.rqmc_variance,
            standard_error: self.rqmc_variance.sqrt(),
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
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for l in levels.iter().skip(1) {
        let abs_m = l.mean.abs();
        let se = l.rqmc_variance.sqrt();
        if abs_m > 0.0 && abs_m > 2.0 * se {
            xs.push(l.level as f64);
            ys.push(abs_m.log2());
        }
    }
    if xs.len() < 2 {
        return 1.0;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(&ys) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den <= 0.0 || !num.is_finite() {
        return 1.0;
    }
    (-num / den).clamp(0.5, 2.0)
}

/// Weak-bias extrapolation following Giles (2008) & Giles–Waterhouse (2009):
/// combines the finest level $|\hat Y_L|$ and penultimate level
/// $|\hat Y_{L-1}| / 2^\alpha$ divided by $(2^\alpha - 1)$ so an accidental sign
/// flip at level $L$ cannot trigger premature termination.
fn extrapolate_weak_bias(levels: &[LevelState], alpha: f64) -> f64 {
    let denom = 2.0_f64.powf(alpha) - 1.0;
    let last = levels.last().expect("at least two levels").mean.abs();
    let max_term = if levels.len() >= 3 {
        let prev = levels[levels.len() - 2].mean.abs() / 2.0_f64.powf(alpha);
        last.max(prev)
    } else {
        last
    };
    max_term / denom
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
        loop {
            let total_var: f64 = levels.iter().map(|l| l.rqmc_variance).sum();
            if total_var <= target_var {
                break;
            }
            let mut best_idx: Option<usize> = None;
            let mut best_score = -1.0_f64;
            for (idx, l) in levels.iter().enumerate() {
                if l.log2_points >= cfg.max_log2_points || l.rqmc_variance <= 0.0 {
                    continue;
                }
                let score = l.rqmc_variance / l.total_work;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
            let Some(l_star) = best_idx else {
                return Err(MlqmcError::SampleLimitExceeded);
            };
            levels[l_star].double_points(eval)?;
        }

        // Phase 2: Weak-bias extrapolation and adaptive level expansion.
        let alpha = estimate_weak_order_alpha(&levels, cfg.weak_order_alpha);
        let estimated_bias = extrapolate_weak_bias(&levels, alpha);
        let tolerance_met = estimated_bias <= target_se;
        if tolerance_met || levels.len() > cfg.max_level {
            let estimate: f64 = levels.iter().map(|l| l.mean).sum();
            let total_rqmc_variance: f64 = levels.iter().map(|l| l.rqmc_variance).sum();
            let total_work: f64 = levels.iter().map(|l| l.total_work).sum();
            if !estimate.is_finite()
                || !total_rqmc_variance.is_finite()
                || !total_work.is_finite()
                || !estimated_bias.is_finite()
            {
                return Err(MlqmcError::Numerical("non-finite MLQMC final report"));
            }
            return Ok(MlqmcReport {
                estimate,
                standard_error: total_rqmc_variance.sqrt(),
                total_rqmc_variance,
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

impl<F> MlqmcLevelEvaluator for ClosureEvaluator<F>
where
    F: FnMut(usize, u32, u32) -> Result<(f64, f64), MlqmcError>,
{
    fn eval_range(
        &mut self,
        level: usize,
        _replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(f64, f64), MlqmcError> {
        let mut sum = 0.0;
        let mut work = 0.0;
        for i in 0..count {
            let (y, c) = (self.f)(level, scramble_seed, start_ordinal + i)?;
            if !y.is_finite() || !c.is_finite() || c <= 0.0 {
                return Err(MlqmcError::Numerical(
                    "invalid value or non-positive cost from MLQMC closure",
                ));
            }
            sum += y;
            work += c;
        }
        Ok((sum, work))
    }
}

/// Closure-based adaptive MLQMC entry point taking
/// `sample(level, scramble_seed, ordinal) -> Result<(value, cost), MlqmcError>`.
pub fn adaptive_mlqmc_with_cost<F>(cfg: &MlqmcConfig, sample: F) -> Result<MlqmcReport, MlqmcError>
where
    F: FnMut(usize, u32, u32) -> Result<(f64, f64), MlqmcError>,
{
    let mut eval = ClosureEvaluator { f: sample };
    adaptive_mlqmc(cfg, &mut eval)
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
    let cfg = MlqmcConfig {
        replicates,
        initial_log2_points: min_log2_points,
        max_log2_points,
        seed,
        ..Default::default()
    };
    let mut state = LevelState::init(level, &cfg, eval)?;
    let mut points = Vec::with_capacity((max_log2_points - min_log2_points + 1) as usize);
    loop {
        points.push(MlqmcVarianceRatePoint {
            log2_points: state.log2_points,
            points_per_replicate: 1_usize << state.log2_points,
            mean: state.mean,
            rqmc_variance: state.rqmc_variance,
            standard_error: state.rqmc_variance.sqrt(),
        });
        if state.log2_points >= max_log2_points {
            break;
        }
        state.double_points(eval)?;
    }

    let valid: Vec<(f64, f64)> = points
        .iter()
        .filter(|p| p.rqmc_variance > 0.0 && p.rqmc_variance.is_finite())
        .map(|p| (p.log2_points as f64, p.rqmc_variance.log2()))
        .collect();
    if valid.len() < 2 {
        return Err(MlqmcError::Numerical(
            "insufficient positive variance points to fit RQMC decay rate",
        ));
    }
    let n = valid.len() as f64;
    let mx = valid.iter().map(|&(x, _)| x).sum::<f64>() / n;
    let my = valid.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, y) in &valid {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    let variance_decay_rate = -num / den;
    if !variance_decay_rate.is_finite() {
        return Err(MlqmcError::Numerical("non-finite RQMC variance decay rate"));
    }
    Ok(MlqmcVarianceRateReport {
        level,
        replicates,
        points,
        variance_decay_rate,
    })
}
