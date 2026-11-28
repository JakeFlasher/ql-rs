//! Adaptive MLMC and unbiased randomized-level estimators.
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
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcConfig {
    pub tolerance: f64,
    pub max_level: usize,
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
    pub cost: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcReport<T = f64> {
    pub estimate: T,
    pub standard_error: T,
    pub levels: Vec<MlmcLevelReport<T>>,
    pub work: T,
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
/// Giles estimator. `sample(level, seed)` must return a coupled correction, with
/// level zero interpreted as the coarse payoff.
pub fn adaptive_mlmc<F>(cfg: &MlmcConfig, mut sample: F) -> Result<MlmcReport<f64>, MlmcError>
where
    F: FnMut(usize, u64) -> f64,
{
    if !cfg.tolerance.is_finite() || cfg.tolerance <= 0.0 || cfg.max_level == 0 {
        return Err(MlmcError::InvalidInput("invalid MLMC configuration"));
    }
    let mut reports = Vec::new();
    let mut estimate = 0.0;
    let mut var = 0.0;
    let mut work = 0.0;
    for l in 0..=cfg.max_level {
        let n = cfg.min_samples.max(8 * (l + 1));
        let mut s = 0.0;
        let mut ss = 0.0;
        for i in 0..n {
            let y = sample(
                l,
                splitmix(
                    cfg.seed
                        .wrapping_add(i as u64)
                        .wrapping_add((l as u64) << 32),
                ),
            );
            s += y;
            ss += y * y;
        }
        let mean = s / n as f64;
        let v = (ss / n as f64 - mean * mean).max(0.0);
        estimate += mean;
        var += v / n as f64;
        work += n as f64 * (1usize << l) as f64;
        reports.push(MlmcLevelReport {
            level: l,
            samples: n,
            mean,
            variance: v,
            cost: (1usize << l) as f64,
        });
        if var.sqrt() <= cfg.tolerance * 0.5 && l >= 2 {
            break;
        }
    }
    Ok(MlmcReport {
        estimate,
        standard_error: var.sqrt(),
        levels: reports,
        work,
    })
}
/// Rhee--Glynn single-term estimator.  A geometric level distribution is used;
/// callers must provide `max_level` to avoid an infinite-tail accidental run.
pub fn unbiased_rmlmc<F>(cfg: &MlmcConfig, mut sample: F) -> Result<MlmcReport<f64>, MlmcError>
where
    F: FnMut(usize, u64) -> f64,
{
    if cfg.max_level == 0 {
        return Err(MlmcError::MaxLevelRequired);
    };
    let n = cfg.min_samples.max(16);
    let p = 0.5f64;
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let mut level = 0;
        let mut u = (splitmix(cfg.seed + i as u64) >> 11) as f64 / (1u64 << 53) as f64;
        while u < p && level < cfg.max_level {
            level += 1;
            u /= p;
        }
        let fine = sample(level, splitmix(cfg.seed ^ i as u64));
        let coarse = if level == 0 {
            0.0
        } else {
            sample(level - 1, splitmix(cfg.seed ^ (!i as u64)))
        };
        vals.push((fine - coarse) / ((1.0 - p) * p.powi(level as i32)));
    }
    let m = vals.iter().sum::<f64>() / n as f64;
    let v =
        vals.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n.saturating_sub(1).max(1) as f64);
    Ok(MlmcReport {
        estimate: m,
        standard_error: (v / n as f64).sqrt(),
        levels: Vec::new(),
        work: n as f64,
    })
}
