//! Multilevel and single-term estimators on a finite dyadic hierarchy.
use crate::{MonteCarloMoments, sample_moments::OrderedSum};
use ql_ad::ScaledJetCoeff as Wide;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum MlmcError {
    InvalidInput(&'static str),
    MaxLevelRequired,
    SamplingFailed,
}
impl fmt::Display for MlmcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for MlmcError {}
/// Maximum level 1–63 and at most 2^53 samples per level (exact f64 counts).
/// Adaptive runs allow up to `max(2^24, (max_level + 1) * min_samples)`
/// corrections in total. Raise the pilot count for larger simulations.
/// Randomized estimators use `max(min_samples, 16)` draws, ignoring tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcConfig {
    /// Adaptive root mean square error target.
    pub tolerance: f64,
    pub max_level: usize,
    /// Adaptive pilot count per level, with a minimum of eight.
    pub min_samples: usize,
    pub seed: u64,
}
impl Default for MlmcConfig {
    fn default() -> Self {
        Self {
            tolerance: 1e-3,
            max_level: 8,
            min_samples: 32,
            seed: 1,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcLevelReport<T = f64> {
    pub level: usize,
    pub samples: usize,
    pub mean: T,
    pub variance: T,
    /// Mean work per correction in this report.
    pub cost: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcReport<T = f64> {
    pub estimate: T,
    /// Sampling uncertainty only, excluding discretization bias.
    pub standard_error: T,
    /// Per-correction statistics by level, empty for single-term runs.
    pub levels: Vec<MlmcLevelReport<T>>,
    /// Total work, using 2^level units per callback unless supplied explicitly.
    pub work: T,
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

const MAX_COUNT: u64 = 1 << 53;
const SAMPLE_LIMIT: MlmcError = MlmcError::InvalidInput("MLMC sample limit exceeded");

fn check_counts(counts: &[usize], limit: usize) -> Result<(), MlmcError> {
    counts
        .iter()
        .try_fold(limit, |left, &n| left.checked_sub(n))
        .ok_or(SAMPLE_LIMIT)?;
    Ok(())
}

fn validate(cfg: &MlmcConfig) -> Result<(), MlmcError> {
    if cfg.max_level == 0 {
        return Err(MlmcError::MaxLevelRequired);
    }
    if cfg.max_level > 63 || cfg.min_samples as u64 > MAX_COUNT {
        return Err(MlmcError::InvalidInput(
            "MLMC level or sample limit exceeded",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct MlmcDiagnostics {
    pub report: MlmcReport,
    /// Extrapolation assuming first-order weak convergence, not a bound.
    pub estimated_bias: f64,
    /// Both sampling error and estimated bias are at most tolerance / √2.
    pub tolerance_met: bool,
}

/// Giles estimator. `sample(level, seed)` returns a coupled correction
/// P_l − P_{l−1}, or P_0 at level zero. Returns the best available resolution
/// at the level cap. See [adaptive_mlmc_with_diagnostics] for bias diagnostics.
pub fn adaptive_mlmc<F>(cfg: &MlmcConfig, sample: F) -> Result<MlmcReport, MlmcError>
where
    F: FnMut(usize, u64) -> f64,
{
    Ok(adaptive_mlmc_with_diagnostics(cfg, sample)?.report)
}

/// Allocate samples by estimated correction variance and dyadic cost
/// (Giles, 2008). Split the squared error target equally between sampling
/// variance and squared bias. A level cap can leave the bias target unmet.
/// A pilot that misses rare payoffs can underestimate variance or report zero.
/// Choose enough pilot samples to observe the relevant tails.
pub fn adaptive_mlmc_with_diagnostics<F>(
    cfg: &MlmcConfig,
    mut sample: F,
) -> Result<MlmcDiagnostics, MlmcError>
where
    F: FnMut(usize, u64) -> f64,
{
    adaptive_mlmc_with_cost(cfg, |level, seed| {
        (sample(level, seed), (1_u64 << level) as f64)
    })
}

/// Like [adaptive_mlmc_with_diagnostics], with `sample(level, seed)` returning
/// the coupled correction and its positive, finite work in consistent units.
/// Include both fine and coarse work. For reproducible allocation, count
/// operations such as inner draws instead of measuring elapsed time.
/// [Giles (2015), p. 4](https://people.maths.ox.ac.uk/~gilesm/files/acta15.pdf#page=4).
pub fn adaptive_mlmc_with_cost<F>(
    cfg: &MlmcConfig,
    mut sample: F,
) -> Result<MlmcDiagnostics, MlmcError>
where
    F: FnMut(usize, u64) -> (f64, f64),
{
    validate(cfg)?;
    let target = cfg.tolerance * std::f64::consts::FRAC_1_SQRT_2;
    if !target.is_finite() || target <= 0.0 {
        return Err(MlmcError::InvalidInput("invalid MLMC tolerance"));
    }
    let limit = cfg
        .min_samples
        .checked_mul(cfg.max_level + 1)
        .ok_or(MlmcError::InvalidInput("MLMC sample count overflow"))?
        .max(1 << 24);
    let base = splitmix(cfg.seed);
    let mut moments = vec![LevelTracker::default(); cfg.max_level + 1];
    let mut counts = vec![cfg.min_samples.max(8); cfg.max_level.min(2) + 1];
    loop {
        check_counts(&counts, limit)?;
        let mut deviations = [0.; 64];
        let report = sample_levels(
            &mut moments,
            &counts,
            base,
            Some(&mut deviations),
            &mut sample,
        )?;
        if report.standard_error > target {
            // N_l ∝ sqrt(V_l/C_l). Use standard deviations directly, since
            // a finite sampling error can have an unrepresentably small square.
            let scale: f64 = report
                .levels
                .iter()
                .map(|l| deviations[l.level] / target * l.cost.sqrt())
                .sum();
            let mut grew = false;
            for (count, level) in counts.iter_mut().zip(&report.levels) {
                let n = (deviations[level.level] / target / level.cost.sqrt() * scale).ceil();
                if !n.is_finite() || n > MAX_COUNT as f64 || n > limit as f64 {
                    return Err(SAMPLE_LIMIT);
                }
                if n > *count as f64 {
                    *count = n as usize;
                    grew = true;
                }
            }
            if !grew {
                // Roundoff at a target exactly on an integer sample count.
                let i = deviations
                    .iter()
                    .position(|&s| s > 0.)
                    .ok_or(MlmcError::SamplingFailed)?;
                if counts[i] as u64 >= MAX_COUNT {
                    return Err(SAMPLE_LIMIT);
                }
                counts[i] = counts[i].checked_add(1).ok_or(MlmcError::SamplingFailed)?;
            }
            continue;
        }
        // Extrapolate the last three corrections, excluding the base payoff.
        let estimated_bias = report.levels[1..]
            .iter()
            .rev()
            .take(3)
            .enumerate()
            .map(|(i, l)| l.mean.abs() / (1_u64 << i) as f64)
            .fold(0., f64::max);
        let tolerance_met = estimated_bias <= target;
        if tolerance_met || counts.len() == moments.len() {
            return Ok(MlmcDiagnostics {
                report,
                estimated_bias,
                tolerance_met,
            });
        }
        counts.push(cfg.min_samples.max(8));
    }
}

// Keep the centered Welford recurrence for cash offsets. The unshifted
// total recovers small signed legs rounded away by subtracting the origin.
#[derive(Clone, Copy, Default)]
pub(super) struct LevelTracker {
    centered: MonteCarloMoments,
    total: OrderedSum<f64>,
    origin: f64,
    scale: f64,
    peak: f64,
    pub(super) work: f64,
}

impl LevelTracker {
    pub(super) fn count(&self) -> usize {
        self.centered.count()
    }

    pub(super) fn push(&mut self, value: f64, cost: f64) -> Result<(), MlmcError> {
        self.work += cost;
        if cost <= 0. || !self.work.is_finite() || !value.is_finite() {
            return Err(MlmcError::SamplingFailed);
        }
        if self.count() == 0 {
            self.origin = value;
            // Keep the offset finite even if a later draw has the opposite
            // sign and maximal magnitude.
            self.scale = if (value.abs() + f64::MAX).is_finite() {
                1.
            } else {
                0.5
            };
        }
        self.peak = self.peak.max(value.abs());
        self.total.add(value);
        self.centered
            .push(value * self.scale - self.origin * self.scale)
            .map_err(|_| MlmcError::SamplingFailed)
    }

    fn estimate(&self) -> Result<(f64, f64), MlmcError> {
        let (offset, se) = self
            .centered
            .estimate()
            .map_err(|_| MlmcError::SamplingFailed)?;
        let mut mean = offset.mul_add(self.scale.recip(), self.origin);
        if mean.abs() <= 1e-8 * self.peak {
            let total = self.total.value();
            if total.is_finite() {
                mean = total / self.count() as f64;
            }
        }
        let se = se / self.scale;
        if !mean.is_finite() || !se.is_finite() {
            return Err(MlmcError::SamplingFailed);
        }
        Ok((mean, se))
    }

    pub(super) fn finish_level(
        &self,
        level: usize,
    ) -> Result<(MlmcLevelReport, f64, f64), MlmcError> {
        let samples = self.count();
        let (mean, se) = self.estimate()?;
        let sd = se * (samples as f64).sqrt();
        let report = MlmcLevelReport {
            level,
            samples,
            mean,
            variance: sd * sd,
            cost: self.work / samples as f64,
        };
        Ok((report, se, sd))
    }
}

fn sample_levels(
    moments: &mut [LevelTracker],
    counts: &[usize],
    base: u64,
    mut deviations: Option<&mut [f64]>,
    sample: &mut impl FnMut(usize, u64) -> (f64, f64),
) -> Result<MlmcReport, MlmcError> {
    let mut report: MlmcReport = MlmcReport {
        estimate: 0.0,
        standard_error: 0.0,
        levels: Vec::with_capacity(counts.len()),
        work: 0.0,
    };
    for (level, (&samples, tracker)) in counts.iter().zip(moments).enumerate() {
        for i in tracker.count()..samples {
            let key = base.wrapping_add(((i as u64) << 6) | level as u64);
            let (y, cost) = sample(level, splitmix(key));
            tracker.push(y, cost)?;
        }
        let (stats, se, sd) = tracker.finish_level(level)?;
        // The fixed-work pilot still needs a representable variance for
        // allocation and for the subsequent confidence calculation.
        if !stats.variance.is_finite() || (se > 0. && stats.variance == 0. && deviations.is_none())
        {
            return Err(MlmcError::SamplingFailed);
        }
        if let Some(out) = deviations.as_deref_mut() {
            out[level] = sd;
        }
        report.standard_error = report.standard_error.hypot(se);
        report.work += tracker.work;
        report.levels.push(stats);
    }
    // Level corrections can cancel across widely separated payoff scales.
    let terms: Vec<_> = report
        .levels
        .iter()
        .map(|l| (Wide::from_f64(1.), [l.mean]))
        .collect();
    report.estimate = ql_ad::sum_products(&terms);
    if !report.estimate.is_finite() || !report.work.is_finite() {
        return Err(MlmcError::SamplingFailed);
    }
    Ok(report)
}

#[derive(Clone, Debug, PartialEq)]
pub struct MlmcPilotReport {
    pub pilot: MlmcReport,
    /// Fresh samples only, with counts fixed before production.
    pub production: MlmcReport,
    /// Actual pilot work plus production at pilot mean costs or declared limits.
    /// Realized work is `pilot.work + production.work`.
    pub planned_work: f64,
}

impl MlmcPilotReport {
    /// Two-sided sampling error radius for the fixed-level production estimate
    /// with coverage at least `1 - alpha`, conditional on the pilot. Excludes
    /// discretization bias. Requires independent production draws, identically
    /// distributed within each level, and a valid range width per correction
    /// fixed before production. Observed ranges cannot establish these bounds.
    ///
    /// Combines Hoeffding with a variance-sensitive Bernstein bound. To bound
    /// variance, average disjoint pair estimates over permutations as in
    /// [Hoeffding (1963), §5](https://userpages.cs.umbc.edu/lomonaco/f08/643/hwk643/Hoeffding.pdf#page=13).
    pub fn sampling_radius(&self, widths: &[f64], alpha: f64) -> Result<f64, MlmcError> {
        let levels = &self.production.levels;
        if !(alpha > 0. && alpha < 1.) || widths.len() != levels.len() || widths.is_empty() {
            return Err(MlmcError::InvalidInput("invalid MLMC confidence inputs"));
        }
        let scale = widths.iter().copied().fold(0., f64::max);
        let mut range = 0_f64;
        let mut hoeffding = 0_f64;
        let mut se = 0_f64;
        let mut jump = 0_f64;
        let mut pair = 0_f64;
        for (i, (l, &width)) in levels.iter().zip(widths).enumerate() {
            let sd = l.variance.sqrt();
            if l.level != i
                || !(2..=MAX_COUNT).contains(&(l.samples as u64))
                || !sd.is_finite()
                || !width.is_finite()
                || width < sd
            {
                return Err(MlmcError::InvalidInput("invalid MLMC level or range width"));
            }
            if width == 0. {
                continue;
            }
            let n = l.samples as f64;
            let w = width / scale;
            range += w;
            hoeffding = hoeffding.hypot(w / n.sqrt());
            se = se.hypot((sd / scale) / n.sqrt());
            jump = jump.max(w / n);
            // k independent pairs contribute (X-X')²/(2 n k) each to
            // the variance estimate. Track sqrt(maximum term / 2).
            pair = pair.max(w / (2. * (n * (l.samples / 2) as f64).sqrt()));
        }
        // Two tails for each mean bound and one for variance. Lower-tail
        // Chernoff inversion gives V <= v + sqrt(2 v u) + u, u = 2 t pair².
        let t = 5_f64.ln() - alpha.ln();
        let a = pair * t.sqrt();
        let upper_sd = (se + a).hypot(a);
        let bernstein = (2. * t).sqrt() * upper_sd + jump * (t / 3.);
        let radius = scale * range.min(hoeffding * (0.5 * t).sqrt()).min(bernstein);
        if !radius.is_finite() || (scale > 0. && radius == 0.) {
            return Err(MlmcError::SamplingFailed);
        }
        Ok(radius)
    }
}

/// Estimate `E[P_max_level]` using a separate pilot to allocate a work budget.
/// Use independent draws keyed by the supplied seed as in [adaptive_mlmc_with_cost].
/// Conditional on the pilot, no production observation affects its sample count.
/// The standard error excludes discretization bias.
///
/// Each level 0..=max_level (up to 63) gets `pilot_samples` (at least two)
/// pilot draws and at least as many fresh draws. The budget must cover twice
/// the observed pilot work. Random costs can exceed the plan. A zero pilot
/// variance leaves that level at the floor even if the pilot missed rare events.
/// Counts are rounded down with up to one extra draw per fractional level,
/// so some budget can remain unused. The total draw limit is the larger
/// of 2^24 and the two phases' minimum.
pub fn pilot_mlmc_with_cost<F>(
    max_level: usize,
    pilot_samples: usize,
    work_budget: f64,
    seed: u64,
    sample: F,
) -> Result<MlmcPilotReport, MlmcError>
where
    F: FnMut(usize, u64) -> (f64, f64),
{
    if !work_budget.is_finite() || work_budget <= 0. {
        return Err(MlmcError::InvalidInput("invalid MLMC pilot or work budget"));
    }
    run_pilot(max_level, pilot_samples, seed, sample, |pilot, counts| {
        allocate_work(&pilot.levels, 2. * pilot.work, work_budget, counts)
    })
}

/// Fixed-level MLMC with an integer work ceiling. Supply a positive worst-case
/// cost per level and return the actual positive cost with each correction.
/// The limit (at most 2^53) must fund both phases at their minimum counts
/// even at maximum cost. The plan charges actual pilot work and reserves
/// worst-case production work, keeping all production counts fixed.
///
/// The ceiling relies on the sampler respecting its declared per-call limits.
/// A violation is detected only after that callback returns. The draw limits
/// and independence assumptions of [pilot_mlmc_with_cost] also apply.
pub fn pilot_mlmc_with_work_limit(
    level_work_limits: &[u64],
    pilot_samples: usize,
    work_limit: u64,
    seed: u64,
    mut sample: impl FnMut(usize, u64) -> (f64, u64),
) -> Result<MlmcPilotReport, MlmcError> {
    let bad_limit = MlmcError::InvalidInput("invalid or insufficient MLMC work limit");
    if !(1..=64).contains(&level_work_limits.len())
        || level_work_limits.contains(&0)
        || work_limit > MAX_COUNT
    {
        return Err(bad_limit);
    }
    let reserve = level_work_limits
        .iter()
        .copied()
        .try_fold(0_u64, u64::checked_add)
        .and_then(|sum| sum.checked_mul(pilot_samples as u64))
        .filter(|&cost| cost <= work_limit / 2)
        .ok_or(bad_limit)?;
    run_pilot(
        level_work_limits.len() - 1,
        pilot_samples,
        seed,
        |l, key| {
            let (y, cost) = sample(l, key);
            (
                y,
                if cost <= level_work_limits[l] {
                    cost as f64
                } else {
                    0.
                },
            )
        },
        |pilot, counts| {
            let mut levels = pilot.levels.clone();
            for (l, &cap) in levels.iter_mut().zip(level_work_limits) {
                l.cost = cap as f64;
            }
            allocate_work(
                &levels,
                pilot.work + reserve as f64,
                work_limit as f64,
                counts,
            )?;
            // Check the entire reservation in integers before production starts.
            let left = counts
                .iter()
                .zip(level_work_limits)
                .try_fold(work_limit - pilot.work as u64, |left, (&n, &cap)| {
                    left.checked_sub(cap.checked_mul(n as u64)?)
                })
                .ok_or(MlmcError::SamplingFailed)?;
            Ok((work_limit - left) as f64)
        },
    )
}

fn run_pilot(
    max_level: usize,
    pilot_samples: usize,
    seed: u64,
    mut sample: impl FnMut(usize, u64) -> (f64, f64),
    plan: impl FnOnce(&MlmcReport, &mut [usize]) -> Result<f64, MlmcError>,
) -> Result<MlmcPilotReport, MlmcError> {
    if max_level > 63 || !(2..=MAX_COUNT).contains(&(pilot_samples as u64)) {
        return Err(MlmcError::InvalidInput("invalid MLMC pilot or work budget"));
    }
    let minimum = pilot_samples
        .checked_mul(2 * (max_level + 1))
        .ok_or(SAMPLE_LIMIT)?;
    let base = splitmix(seed);
    let mut counts = vec![pilot_samples; max_level + 1];
    let mut draw = |counts: &[usize], base| {
        let mut moments = vec![LevelTracker::default(); counts.len()];
        sample_levels(&mut moments, counts, base, None, &mut sample)
    };
    let pilot = draw(&counts, base)?;
    let planned_work = plan(&pilot, &mut counts)?;
    check_counts(&counts, minimum.max(1 << 24) - minimum / 2)?;
    // The sample index and level use only the low 59 bits of the offset.
    let production = draw(&counts, base ^ (1 << 62))?;
    if !(pilot.work + production.work).is_finite() {
        return Err(MlmcError::SamplingFailed);
    }
    Ok(MlmcPilotReport {
        pilot,
        production,
        planned_work,
    })
}

fn allocate_work(
    levels: &[MlmcLevelReport],
    floor: f64,
    budget: f64,
    counts: &mut [usize],
) -> Result<f64, MlmcError> {
    if budget < floor {
        return Err(MlmcError::InvalidInput("insufficient MLMC work budget"));
    }
    if budget == floor {
        return Ok(floor);
    }
    // Variance times cost can overflow even with small sample counts.
    let mut planned = Wide::from_f64(floor);
    let budget = Wide::from_f64(budget);
    let mut free: Vec<_> = levels.iter().filter(|l| l.variance > 0.).collect();
    // Minimize sum V/n subject to sum C n <= B and n >= m.
    // Pin levels below m and recompute the multiplier on the remaining levels.
    let rate = |l: &MlmcLevelReport| Wide::from_f64(l.variance.sqrt()) / l.cost.sqrt();
    let mut extra = Vec::new();
    while !free.is_empty() {
        let mut work = budget - planned;
        let mut weight = Wide::ZERO;
        for l in &free {
            work = work + Wide::from_f64(l.cost) * l.samples as f64;
            // Use the same rate as the count. Squaring rounded sqrt(C)
            // can otherwise fund an extra draw just below a budget boundary.
            weight = weight + rate(l) * l.cost;
        }
        let multiplier = work / weight;
        let count = |l: &MlmcLevelReport| multiplier * rate(l);
        let size = free.len();
        free.retain(|l| count(l).to_f64() > l.samples as f64);
        if free.len() < size {
            continue;
        }
        for l in &free {
            let ideal = count(l);
            let n = ideal.to_f64().floor();
            if n > MAX_COUNT as f64 || n > usize::MAX as f64 {
                return Err(SAMPLE_LIMIT);
            }
            let cost = Wide::from_f64(l.cost);
            let mut add = n as usize - l.samples;
            // The final conversion to f64 may have rounded up to an integer.
            if (ideal - Wide::from_f64(n)).hi < 0. {
                add -= 1;
            }
            planned = planned + cost * add as f64;
            counts[l.level] += add;
            let n = counts[l.level] as f64;
            if (ideal - Wide::from_f64(n)).hi > 0. {
                let gain = Wide::from_f64(l.variance) / n / (n + 1.);
                extra.push((l.level, gain, cost));
            }
        }
        break;
    }
    let spent = round_counts(counts, &mut extra, budget - planned)?;
    Ok((planned + spent).to_f64())
}

// Each fractional candidate gives its level, variance reduction and cost.
fn round_counts(
    counts: &mut [usize],
    extra: &mut [(usize, Wide, Wide)],
    remaining: Wide,
) -> Result<Wide, MlmcError> {
    // Try fractional increments by variance saved per unit of work.
    // Stable ties favor low levels. With unequal costs one affordable
    // draw alone can save more variance than this whole greedy set.
    extra.sort_by(|a, b| (b.1 * a.2 - a.1 * b.2).hi.total_cmp(&0.));
    let mut chosen = Vec::new();
    let mut saved = Wide::ZERO;
    let mut spent = Wide::ZERO;
    for &(i, gain, cost) in extra.iter() {
        if (remaining - spent - cost).hi >= 0. {
            chosen.push(i);
            saved = saved + gain;
            spent = spent + cost;
        }
    }
    for &(i, gain, cost) in extra.iter() {
        if (remaining - cost).hi >= 0. && (gain - saved).hi > 0. {
            chosen.clear();
            chosen.push(i);
            saved = gain;
            spent = cost;
        }
    }
    for i in chosen {
        if counts[i] as u64 >= MAX_COUNT {
            return Err(SAMPLE_LIMIT);
        }
        counts[i] = counts[i].checked_add(1).ok_or(SAMPLE_LIMIT)?;
    }
    Ok(spent)
}

/// Rhee–Glynn (2015) single-term estimator for `E[P_max_level]`.
/// The cap leaves discretization bias relative to the infinite-level limit.
/// Supply raw payoff samples. Both levels receive the same seed. For explicit
/// fine/coarse path coupling, use [randomized_mlmc].
pub fn unbiased_rmlmc<F>(cfg: &MlmcConfig, mut sample: F) -> Result<MlmcReport, MlmcError>
where
    F: FnMut(usize, u64) -> f64,
{
    let mut extra_work = 0.0;
    let mut report = randomized_mlmc(cfg, |l, seed| {
        let fine = sample(l, seed);
        if l == 0 {
            return fine;
        }
        extra_work += (1_u64 << (l - 1)) as f64;
        fine - sample(l - 1, seed)
    })?;
    report.work += extra_work;
    Ok(report)
}

/// Finite-level single-term estimator with the same correction callback as
/// [adaptive_mlmc]. Standard error is estimated across weighted draws.
pub fn randomized_mlmc<F>(cfg: &MlmcConfig, mut correction: F) -> Result<MlmcReport, MlmcError>
where
    F: FnMut(usize, u64) -> f64,
{
    validate(cfg)?;
    let base = splitmix(cfg.seed) ^ (1 << 63);
    let mut tracker = LevelTracker::default();
    for i in 0..cfg.min_samples.max(16) {
        // Separate counter streams for the geometric draw and path seed.
        let key = base.wrapping_add(2 * i as u64);
        let l = (splitmix(key).trailing_zeros() as usize).min(cfg.max_level);
        let delta = correction(l, splitmix(key.wrapping_add(1)));
        let cost = (1_u64 << l) as f64;
        // The entire geometric tail is assigned to the cap.
        let inv_p = if l == cfg.max_level { cost } else { 2. * cost };
        tracker.push(delta * inv_p, cost)?;
    }
    let (estimate, standard_error) = tracker.estimate()?;
    Ok(MlmcReport {
        estimate,
        standard_error,
        levels: Vec::new(),
        work: tracker.work,
    })
}
