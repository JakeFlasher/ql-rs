//! Stream and randomized-net statistics on a resolved joint equity path.
use super::{DatedLognormalPath, EquityPathError, EquityPathScenario, Result};
use crate::{MonteCarloMoments, MultiAssetPathDriver, mc_multi_asset_stopping::NormalPathSource};
use std::collections::HashSet;
/// Number of *paths*, not pairs. An unrandomized or single-scramble QMC
/// net does not provide an IID sampling-error estimate.
#[derive(Clone, Copy, Debug)]
pub struct EquityPathSampling {
    pub paths: usize,
    pub driver: MultiAssetPathDriver,
    pub seed: u64,
    /// Sobol path ordinal, not an offset into the normal coordinates.
    pub qmc_skip: u32,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquityPathEstimate {
    pub mean: f64,
    pub standard_error: Option<f64>,
    pub paths: usize,
    pub independent_samples: Option<usize>,
}
impl EquityPathEstimate {
    pub fn exact(x: f64) -> Result<Self> {
        if !x.is_finite() {
            return Err(EquityPathError::Numerical);
        }
        Ok(Self {
            mean: x,
            standard_error: Some(0.),
            paths: 0,
            independent_samples: None,
        })
    }
}
/// Either a single path stream or independent Burley nets of equal size.
#[derive(Clone, Copy, Debug)]
pub enum EquitySamplingPlan<'a> {
    Single(EquityPathSampling),
    Scrambles {
        per_net: EquityPathSampling,
        seeds: &'a [u32],
    },
}
impl From<EquityPathSampling> for EquitySamplingPlan<'_> {
    fn from(cfg: EquityPathSampling) -> Self {
        Self::Single(cfg)
    }
}
impl EquityPathEstimate {
    fn sampled(m: MonteCarloMoments, paths: usize, iid: bool) -> Result<Self> {
        let (mean, standard_error) = if iid && m.count() > 1 {
            let (mean, se) = m.estimate()?;
            (mean, Some(se))
        } else {
            (m.sample_mean()?, None)
        };
        Ok(Self {
            mean,
            standard_error,
            paths,
            independent_samples: iid.then_some(m.count()),
        })
    }
}
impl DatedLognormalPath {
    /// Apply a cash function to observation log-increment rows. Callback
    /// errors are propagated, not replaced by zero-payoff scenarios.
    pub fn average<E: From<EquityPathError>>(
        &self,
        cfg: EquityPathSampling,
        cash: impl FnMut(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        self.estimate(cfg, cash)
    }

    /// Estimate uncertainty across independent randomized nets, never across
    /// individual points in one net. The given seeds replace the scramble seed.
    pub fn average_scrambles<E: From<EquityPathError>>(
        &self,
        per_net: EquityPathSampling,
        seeds: &[u32],
        cash: impl FnMut(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        self.estimate(EquitySamplingPlan::Scrambles { per_net, seeds }, cash)
    }
    pub fn estimate<'a, E: From<EquityPathError>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'a>>,
        mut cash: impl FnMut(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        let [v] = self.run::<1, E>(plan.into(), false, |rows, _| cash(rows).map(|v| [v]))?;
        Ok(v)
    }
    /// Evaluate several statistics on the same path. The second callback
    /// slice holds the independent normal coordinates *before* correlation.
    /// Even a zero-loading model samples them if the callback can observe them.
    pub fn estimate_with_normals<'a, const K: usize, E: From<EquityPathError>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'a>>,
        stats: impl FnMut(&[f64], &[f64]) -> std::result::Result<[f64; K], E>,
    ) -> std::result::Result<[EquityPathEstimate; K], E> {
        self.run(plan.into(), true, stats)
    }
    /// Sample several statistics that can inspect both economic contrasts and independent shocks.
    pub fn estimate_joint<'a, const K: usize, E: From<EquityPathError>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'a>>,
        mut stats: impl FnMut(EquityPathScenario<'_>, &[f64]) -> std::result::Result<[f64; K], E>,
    ) -> std::result::Result<[EquityPathEstimate; K], E> {
        self.run(plan.into(), true, |inc, z| {
            stats(
                EquityPathScenario {
                    residual: &[],
                    market: self,
                    inc,
                    z,
                },
                z,
            )
        })
    }
    /// For an economic payoff on this market, zero-volatility increments are exact.
    pub fn estimate_scenarios<'a, E: From<EquityPathError>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'a>>,
        mut cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        let [v] = self.run::<1, E>(plan.into(), false, |inc, z| {
            cash(EquityPathScenario {
                residual: &[],
                market: self,
                inc,
                z,
            })
            .map(|v| [v])
        })?;
        Ok(v)
    }
    fn run<const K: usize, E: From<EquityPathError>>(
        &self,
        plan: EquitySamplingPlan<'_>,
        observes_normals: bool,
        mut stats: impl FnMut(&[f64], &[f64]) -> std::result::Result<[f64; K], E>,
    ) -> std::result::Result<[EquityPathEstimate; K], E> {
        let n = self.spots.len();
        let mut out = vec![
            0.;
            self.dates
                .len()
                .checked_mul(n)
                .ok_or(EquityPathError::Shape)?
        ];
        let mut low = vec![0.; n];
        self.run_normals(plan, observes_normals, |z| {
            self.fill(z, &[], &mut out, &mut low)?;
            stats(&out, z)
        })
    }

    pub(crate) fn run_normals<const K: usize, E: From<EquityPathError>>(
        &self,
        plan: EquitySamplingPlan<'_>,
        observes_normals: bool,
        mut stats: impl FnMut(&[f64]) -> std::result::Result<[f64; K], E>,
    ) -> std::result::Result<[EquityPathEstimate; K], E> {
        let n = self.spots.len();
        let mut z = vec![0.; self.normal_count()];
        let mut result = [EquityPathEstimate::exact(0.)?; K];
        if self.is_deterministic() && (!observes_normals || z.is_empty()) {
            for (r, value) in result.iter_mut().zip(stats(&z)?) {
                *r = EquityPathEstimate::exact(value)?;
            }
            return Ok(result);
        }
        let times: Vec<_> = self
            .cells
            .iter()
            .map(|c| (i64::from(c.end.days()) - i64::from(self.as_of.days())) as f64 / 365.)
            .collect();
        let source = |cfg: EquityPathSampling| -> Result<_> {
            let iid = matches!(
                cfg.driver,
                MultiAssetPathDriver::Philox { .. } | MultiAssetPathDriver::Mt19937 { .. }
            );
            if cfg.paths == 0
                || iid && cfg.qmc_skip != 0
                || !iid && cfg.paths as u128 + u128::from(cfg.qmc_skip) > u128::from(u32::MAX)
            {
                return Err(EquityPathError::Sampling);
            }
            let src = NormalPathSource::try_new(cfg.driver, n, times, cfg.seed, cfg.qmc_skip)?;
            if src.is_antithetic() && !cfg.paths.is_multiple_of(2) {
                return Err(EquityPathError::Sampling);
            }
            Ok((src, iid))
        };
        let mut sample = |src: &mut NormalPathSource, paths: usize| -> std::result::Result<_, E> {
            let pair = src.is_antithetic();
            let mut moments = [MonteCarloMoments::default(); K];
            let mut first = [0_f64; K];
            for i in 0..paths {
                src.next_standard_normals(&mut z)
                    .map_err(EquityPathError::from)?;
                let v = stats(&z)?;
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(EquityPathError::Numerical.into());
                }
                if pair && i % 2 == 0 {
                    first = v;
                } else {
                    for j in 0..K {
                        if pair {
                            moments[j].push_pair(first[j], v[j])
                        } else {
                            moments[j].push(v[j])
                        }
                        .map_err(EquityPathError::from)?;
                    }
                }
            }
            Ok(moments)
        };
        let (moments, total, iid) = match plan {
            EquitySamplingPlan::Single(cfg) => {
                let (mut src, iid) = source(cfg)?;
                (sample(&mut src, cfg.paths)?, cfg.paths, iid)
            }
            EquitySamplingPlan::Scrambles { mut per_net, seeds } => {
                let MultiAssetPathDriver::BurleyBridge { scramble_seed, .. } = &mut per_net.driver
                else {
                    return Err(EquityPathError::Sampling.into());
                };
                let paths = per_net
                    .paths
                    .checked_mul(seeds.len())
                    .ok_or(EquityPathError::Sampling)?;
                let mut unique = HashSet::new();
                if seeds.len() < 2
                    || seeds
                        .iter()
                        .any(|&s| !unique.insert(crate::QuantLibBurleySobol::first_group(s.max(1))))
                {
                    return Err(EquityPathError::Sampling.into());
                }
                *scramble_seed = seeds[0];
                let (mut src, _) = source(per_net)?;
                let mut m = [MonteCarloMoments::default(); K];
                for (i, &s) in seeds.iter().enumerate() {
                    if i != 0 {
                        src.reseed_burley(s, per_net.qmc_skip)
                            .map_err(EquityPathError::from)?;
                    }
                    for (dst, rep) in m.iter_mut().zip(sample(&mut src, per_net.paths)?) {
                        dst.push_replicate_mean(&rep)
                            .map_err(EquityPathError::from)?;
                    }
                }
                (m, paths, true)
            }
        };
        for (r, m) in result.iter_mut().zip(moments) {
            *r = EquityPathEstimate::sampled(m, total, iid)?;
        }
        Ok(result)
    }
}
