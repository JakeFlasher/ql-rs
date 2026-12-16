//! Gaussian importance sampling and likelihood-ratio directional risks for
//! deterministic translations of observed log increments. Covariance, initial prices and payoff are fixed;
//! the payoff must have the corresponding Gaussian-weighted moments.
use crate::{
    DatedLognormalPath, EquityPathError as Error, EquityPathEstimate, EquityPathScenario,
    EquitySamplingPlan, MultiAssetPathDriver,
};
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};
use ql_ad::ScaledJetCoeff as Wide;
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1};
use std::collections::{HashMap, HashSet};

type Result<T> = std::result::Result<T, Error>;
fn rational(x: f64) -> Q {
    Q::from_float(x).expect("validated finite binary64")
}
fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or(Error::Numerical)
}
fn direction(x: &Q) -> Result<f64> {
    let d = finite(x.to_f64().ok_or(Error::Numerical)?)?;
    if d == 0. && !x.is_zero() {
        Err(Error::Numerical)
    } else {
        Ok(d)
    }
}
fn require_finite(xs: &[f64]) -> Result<()> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Numerical)
    }
}
fn near_cancellation(v: Wide, scale: Wide) -> bool {
    !scale.is_zero() && (v.is_zero() || v.exp2 < scale.exp2 - 32)
}

// TwoSum preserves shifts smaller than an ulp of the shock.
// A cancellation against drift can decide a digital payoff.
fn translate(z: &[f64], h: &[f64], reflect: bool, shifted: &mut [f64], residual: &mut [f64]) {
    for (((x, tail), &h), &v) in shifted.iter_mut().zip(residual).zip(h).zip(z) {
        let v = if reflect { -v } else { v };
        *x = h + v;
        let b = *x - h;
        *tail = (h - (*x - b)) + (v - b);
    }
}

/// Gaussian proposals for pricing under the original path law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianImportance {
    /// Evaluate h+Z once and multiply by exp(−h·Z − ‖h‖²/2). The weight
    /// is unbounded, even if the unweighted payoff is bounded.
    Shift,
    /// Evaluate Z then h−Z, weighting each by its standard normal density
    /// divided by the sum of both densities. Reflection preserves volume,
    /// so this conditional average preserves both the mean and payoff range.
    Defensive,
}

// Odds of the original path against its reflection. Form the smaller
// weight directly so it can still scale a large cash amount in the tail.
fn balance(a: f64, b: f64, odds: Wide) -> f64 {
    let (a, b, x) = if odds.hi < 0. {
        (b, a, odds)
    } else {
        (a, b, -odds)
    };
    let of = Wide::from_f64;
    if x.exp2 < 0 {
        // Preserve the residual of nearly opposite cash amounts at even odds.
        let d = scaled_exp_m1(x);
        ((of(a) + of(b) + d * b) / (of(2.) + d)).to_f64()
    } else {
        let w = scaled_exp(x);
        ((of(a) + w * b) / (of(1.) + w)).to_f64()
    }
}

/// For independent standard normals Z, perturb their mean to εh; the
/// observed law Y=m+BZ then has mean m+εBh. This is neither a spot delta
/// nor a change in volatility. Different h with the same Bh can differ in
/// sampling variance. No inversion or regularization of B is performed.
#[derive(Clone, Debug)]
pub struct DatedGaussianTilt<'a> {
    path: &'a DatedLognormalPath,
    h: Vec<f64>,
    increments: Vec<f64>,
    h2: Wide,
    exact_h2: Q,
    noop: bool,
}

impl<'a> DatedGaussianTilt<'a> {
    /// Independent coordinates follow the exact path layout, including
    /// volatility/correlation knots between requested observation dates.
    pub fn from_normal_shift(path: &'a DatedLognormalPath, h: &[f64]) -> Result<Self> {
        if h.len() != path.normal_count() {
            return Err(Error::Shape);
        }
        require_finite(h)?;
        let n = path.assets().len();
        let mut increments = vec![0.; path.dates().len().checked_mul(n).ok_or(Error::Shape)?];
        let q: Vec<_> = h.iter().copied().map(rational).collect();
        let mut offset = 0;
        for cells in path
            .cells()
            .chunk_by(|a, b| a.observation_index() == b.observation_index())
        {
            let begin = cells[0].observation_index() * n;
            for (i, output) in increments[begin..begin + n].iter_mut().enumerate() {
                let mut d = Q::zero();
                for (cell, hs) in cells.iter().zip(q[offset..].chunks_exact(n)) {
                    for (&b, h) in cell.loadings()[i].iter().zip(hs) {
                        if b != 0. && !h.is_zero() {
                            d += rational(b) * h;
                        }
                    }
                }
                *output = direction(&d)?;
            }
            offset += cells.len() * n;
        }
        // Every nonzero exact direction has survived conversion. No rank
        // tolerance or rounded-to-zero dot product certifies a null risk.
        let noop = increments.iter().all(|&x| x == 0.);
        let exact_h2 = if noop {
            Q::zero()
        } else {
            q.iter().map(|x| x * x).sum()
        };
        let h2 = h.iter().fold(Wide::ZERO, |a, &x| a + Wide::from_f64(x) * x);
        Ok(Self {
            path,
            h: h.to_vec(),
            increments,
            h2,
            exact_h2,
            noop,
        })
    }

    /// Input λ is an observation-space *tilt*, not a requested mean shift.
    /// Form h=Bᵀλ (round each independent coordinate once), then report Bh.
    /// In exact arithmetic this is the minimum-norm lift for the induced
    /// shift BBᵀλ. Multipliers on as-of/deterministic rows have no effect.
    pub fn from_observation_tilt(path: &'a DatedLognormalPath, lambda: &[f64]) -> Result<Self> {
        let n = path.assets().len();
        if path.dates().len().checked_mul(n) != Some(lambda.len()) {
            return Err(Error::Shape);
        }
        require_finite(lambda)?;
        let q: Vec<_> = lambda.iter().copied().map(rational).collect();
        let mut h = Vec::with_capacity(path.normal_count());
        for c in path.cells() {
            let i = c.observation_index() * n;
            for j in 0..n {
                let mut v = Q::zero();
                for (l, row) in q[i..i + n].iter().zip(c.loadings()) {
                    if !l.is_zero() && row[j] != 0. {
                        v += l * rational(row[j]);
                    }
                }
                h.push(direction(&v)?);
            }
        }
        Self::from_normal_shift(path, &h)
    }

    pub fn normal_shift(&self) -> &[f64] {
        &self.h
    }
    /// Time-major mean shifts of the observed *increments*, not cumulative
    /// log-level changes. An observation at as-of has an all-zero row.
    pub fn log_increment_shift(&self) -> &[f64] {
        &self.increments
    }

    fn dot(&self, z: &[f64]) -> (Wide, Wide) {
        let (mut u, mut l1) = (Wide::ZERO, Wide::ZERO);
        for (&h, &z) in self.h.iter().zip(z) {
            let t = Wide::from_f64(h) * z;
            u = u + t;
            l1 = l1 + if t.hi < 0. { -t } else { t };
        }
        (u, l1)
    }

    fn exact_dot(&self, z: &[f64]) -> Q {
        self.h
            .iter()
            .zip(z)
            .filter(|(h, z)| **h != 0. && **z != 0.)
            .map(|(&h, &z)| rational(h) * rational(z))
            .sum()
    }

    /// [cash, first, second] contributions on the same supplied normal path.
    /// Cash must depend on economic observations, not directly on unobserved
    /// factor noise. The fixed centering amount is in the same units as cash;
    /// do not substitute the mean of the same sample.
    pub fn contributions(&self, z: &[f64], cash: f64, center: f64) -> Result<[f64; 3]> {
        if z.len() != self.h.len() {
            return Err(Error::Shape);
        }
        require_finite(z)?;
        finite(cash)?;
        finite(center)?;
        if self.noop || cash == center {
            return Ok([cash, 0., 0.]);
        }
        let (u, l1) = self.dot(z);
        let sq = u * u;
        let v = sq - self.h2;
        if near_cancellation(u, l1) || near_cancellation(v, self.h2) {
            // Preserve a small coordinate after cancelling huge squared terms.
            // E.g. h=(2^700,1), z=(1,0) has second score exactly −1.
            let dot = self.exact_dot(z);
            let x = rational(cash) - rational(center);
            let round = |x: Q| finite(x.to_f64().ok_or(Error::Numerical)?);
            Ok([
                cash,
                round(&x * &dot)?,
                round(x * (&dot * &dot - &self.exact_h2))?,
            ])
        } else {
            let x = Wide::from_f64(cash) - Wide::from_f64(center);
            Ok([cash, finite((x * u).to_f64())?, finite((x * v).to_f64())?])
        }
    }

    /// Evaluate supplied normals; all three entries use this exact same path.
    pub fn evaluate<E: From<Error>>(
        &self,
        normals: &[f64],
        center: f64,
        cash: impl FnOnce(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[f64; 3], E> {
        self.evaluate_scenario(normals, center, |s| cash(s.increments()))
    }

    /// Like evaluate, but retains common-factor contrasts before rounding
    /// individual increments. Suitable for a payoff decided by a close rank.
    pub fn evaluate_scenario<E: From<Error>>(
        &self,
        normals: &[f64],
        center: f64,
        cash: impl FnOnce(crate::EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[f64; 3], E> {
        finite(center)?;
        let mut rows = vec![0.; self.increments.len()];
        let sc = self.path.scenario(normals, &mut rows)?;
        Ok(self.contributions(normals, cash(sc)?, center)?)
    }

    /// MC pairs or randomized-net replicates, shared by all three estimates.
    pub fn estimate<'s, E: From<Error>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'s>>,
        center: f64,
        mut cash: impl FnMut(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[EquityPathEstimate; 3], E> {
        self.estimate_scenarios(plan, center, |s| cash(s.increments()))
    }

    /// Scenario-aware price and the two mean-shift risks. A proven null
    /// direction has exact zero risks even when its price still needs sampling.
    pub fn estimate_scenarios<'s, E: From<Error>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'s>>,
        center: f64,
        mut cash: impl FnMut(crate::EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[EquityPathEstimate; 3], E> {
        finite(center)?;
        if self.noop {
            let z = EquityPathEstimate::exact(0.)?;
            return Ok([self.path.estimate_scenarios(plan, cash)?, z, z]);
        }
        self.path.estimate_joint(plan, |sc, z| {
            Ok(self.contributions(z, cash(sc)?, center)?)
        })
    }

    /// One change-of-measure contribution from independent standard normals.
    /// The callback prices the supplied scenario in the original cash units.
    /// Choose h before sampling. A direction with Bh = 0 uses the original
    /// path and unit weight for either method.
    pub fn evaluate_importance<E: From<Error>>(
        &self,
        normals: &[f64],
        method: GaussianImportance,
        cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<f64, E> {
        self.importance_payoff(method, cash)(normals)
    }

    /// Estimate original-measure cash using [GaussianImportance]. Path and
    /// independent sample counts refer to the base stream. A defensive pair
    /// is one observation before antithetic pairing or averaging within a net.
    /// A poor shift may increase variance. Use a fixed proposal and payoff.
    pub fn estimate_importance<'s, E: From<Error>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'s>>,
        method: GaussianImportance,
        cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        if self.noop {
            return self.path.estimate_scenarios(plan, cash);
        }
        let mut sample = self.importance_payoff(method, cash);
        let [v] = self
            .path
            .run_normals(plan.into(), false, |z| sample(z).map(|p| [p]))?;
        Ok(v)
    }

    fn importance_payoff<E: From<Error>>(
        &self,
        method: GaussianImportance,
        mut cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> impl FnMut(&[f64]) -> std::result::Result<f64, E> {
        let mut shifted = vec![0.; self.h.len()];
        let mut residual = vec![0.; self.h.len()];
        let mut low = vec![0.; self.path.assets().len()];
        let mut rows = vec![0.; self.increments.len()];
        move |z| {
            if z.len() != self.h.len() {
                return Err(Error::Shape.into());
            }
            let mut value = |x: &[f64], tail: &[f64]| -> std::result::Result<f64, E> {
                let scenario = self
                    .path
                    .scenario_with_residual(x, tail, &mut rows, &mut low)?;
                Ok(finite(cash(scenario)?)?)
            };
            if self.noop {
                return value(z, &[]);
            }
            let defensive = method == GaussianImportance::Defensive;
            translate(z, &self.h, defensive, &mut shifted, &mut residual);
            if defensive {
                let a = value(z, &[])?;
                let b = value(&shifted, &residual)?;
                if a == b {
                    return Ok(a);
                }
                let odds = self.log_ratio(z, &[], 0.5)?;
                Ok(finite(balance(a, b, odds))?)
            } else {
                let y = value(&shifted, &residual)?;
                if y == 0. {
                    return Ok(0.);
                }
                let weight = scaled_exp(self.log_ratio(z, &[], -0.5)?);
                Ok(finite((weight * y).to_f64())?)
            }
        }
    }

    // log p(z)/p(h−z) for the reflected pair, or log p(h+z)/p(z)
    // for the translation. A large norm and dot can cancel exactly.
    fn log_ratio(&self, z: &[f64], tail: &[f64], sign_half: f64) -> Result<Wide> {
        let (dot, scale) = self.dot(z);
        let (low, extra) = self.dot(tail);
        let log = self.h2 * sign_half - dot - low;
        if !near_cancellation(log, scale + self.h2 + extra) {
            return Ok(log);
        }
        let q = &self.exact_h2 * rational(sign_half) - self.exact_dot(z) - self.exact_dot(tail);
        // Both the exponent and the low part can survive multiplication
        // by signed cash even when binary64 would round them away.
        let e = q.numer().bits() as i64 - q.denom().bits() as i64;
        let s = e.unsigned_abs() as usize;
        let norm = if e >= 0 {
            Q::new_raw(q.numer().clone(), q.denom() << s)
        } else {
            Q::new_raw(q.numer() << s, q.denom().clone())
        };
        let hi = norm.to_f64().ok_or(Error::Numerical)?;
        let lo = (norm - rational(hi)).to_f64().ok_or(Error::Numerical)?;
        Ok((Wide::from_f64(hi) + Wide::from_f64(lo)).scale_exp2(e))
    }
}

/// A mixture of unit-covariance normal proposals on one dated path.
/// Choose the shifts and masses before production, for example on an independent pilot.
/// Every weight uses the full mixture density, even when only one component is drawn.
/// Use the same economic payoff for every component and draw.
#[derive(Clone, Debug)]
pub struct DatedGaussianMixture<'a> {
    path: &'a DatedLognormalPath,
    components: Vec<(Wide, DatedGaussianTilt<'a>)>,
    total: Wide,
}

impl<'a> DatedGaussianMixture<'a> {
    /// Each pair gives a finite positive relative mass and an independent-coordinate
    /// shift. An economically null shift is replaced by zero in both sampling and
    /// the mixture density. Including zero bounds the likelihood by the reciprocal
    /// of its normalized mass.
    pub fn from_normal_shifts(
        path: &'a DatedLognormalPath,
        shifts: &[(f64, &[f64])],
    ) -> Result<Self> {
        if shifts.is_empty()
            || shifts
                .iter()
                .any(|&(mass, _)| !mass.is_finite() || mass <= 0.)
        {
            return Err(Error::Sampling);
        }
        let mut components = Vec::with_capacity(shifts.len());
        let mut total = Wide::ZERO;
        for &(mass, h) in shifts {
            let mut t = DatedGaussianTilt::from_normal_shift(path, h)?;
            if t.noop {
                t.h.fill(0.);
                t.h2 = Wide::ZERO;
            }
            let w = Wide::from_f64(mass);
            total = total + w;
            components.push((w, t));
        }
        Ok(Self {
            path,
            components,
            total,
        })
    }

    /// For an externally drawn label i and independent standard normals Z,
    /// return f(hᵢ+Z) times original density divided by mixture density.
    /// Draw i in proportion to its mass. Do not apply a second label weight.
    pub fn evaluate_component<E: From<Error>>(
        &self,
        i: usize,
        normals: &[f64],
        cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<f64, E> {
        if i >= self.components.len() {
            return Err(Error::Shape.into());
        }
        self.payoff(Some(i), cash)(normals)
    }

    /// Average over the label at fixed Z, evaluating one path per component in
    /// input order. This conditional expectation preserves the price even though
    /// all components share the same shocks.
    pub fn evaluate<E: From<Error>>(
        &self,
        normals: &[f64],
        cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<f64, E> {
        self.payoff(None, cash)(normals)
    }

    /// Stream [Self::evaluate]. Counts refer to base paths. A complete mixture
    /// average is one observation before antithetic or randomized-net aggregation.
    pub fn estimate<'s, E: From<Error>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'s>>,
        cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        let mut sample = self.payoff(None, cash);
        let [v] = self
            .path
            .run_normals(plan.into(), false, |z| sample(z).map(|p| [p]))?;
        Ok(v)
    }

    /// Deterministic-count stratified mixture importance sampling using the
    /// balance heuristic with mixture weights matched to the realized stratum
    /// base-path counts. Strata must use independent streams and total at most
    /// `2^53` paths.
    pub fn estimate_stratified<'s, E: From<Error>>(
        path: &'a DatedLognormalPath,
        strata: &[(EquitySamplingPlan<'s>, &[f64])],
        mut cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<EquityPathEstimate, E> {
        const MAX_EXACT_PATHS: u64 = 1 << 53;
        if strata.is_empty() {
            return Err(Error::Sampling.into());
        }
        let mut counts = Vec::with_capacity(strata.len());
        let mut weighted_shifts = Vec::with_capacity(strata.len());
        type QmcStreamKey = (u8, u8, u32, u8, u32);
        let mut philox_seeds = HashSet::new();
        let mut mt_seeds = HashSet::new();
        let mut qmc_windows: HashMap<QmcStreamKey, Vec<(u64, u64)>> = HashMap::new();
        let qmc_dim = path.normal_count();
        let mut register_qmc_window = |kind: u8,
                                       family: crate::SobolFamily,
                                       direction_seed: u32,
                                       ordering: crate::BridgeOrdering,
                                       scramble_seed: u32,
                                       qmc_skip: u32,
                                       paths: usize|
         -> bool {
            let eff_dir = if qmc_dim <= family.max_tabulated_dimension() {
                0
            } else {
                direction_seed
            };
            let start = u64::from(qmc_skip);
            let end = start + (paths as u64);
            let slots = qmc_windows
                .entry((kind, family as u8, eff_dir, ordering as u8, scramble_seed))
                .or_default();
            if slots.iter().any(|&(s, e)| start < e && s < end) {
                return false;
            }
            slots.push((start, end));
            true
        };
        let mut total_paths: usize = 0;

        for &(plan, h) in strata {
            let n_i = match plan {
                EquitySamplingPlan::Single(cfg) => {
                    let iid = matches!(
                        cfg.driver,
                        MultiAssetPathDriver::Philox { .. } | MultiAssetPathDriver::Mt19937 { .. }
                    );
                    if cfg.paths == 0
                        || (cfg.paths as u64) > MAX_EXACT_PATHS
                        || (iid && cfg.qmc_skip != 0)
                        || (!iid
                            && (cfg.paths as u128) + u128::from(cfg.qmc_skip)
                                > u128::from(u32::MAX))
                    {
                        return Err(Error::Sampling.into());
                    }
                    match cfg.driver {
                        MultiAssetPathDriver::Philox { antithetic } => {
                            if (antithetic && !cfg.paths.is_multiple_of(2))
                                || !philox_seeds.insert(cfg.seed)
                            {
                                return Err(Error::Sampling.into());
                            }
                        }
                        MultiAssetPathDriver::Mt19937 { antithetic } => {
                            if (antithetic && !cfg.paths.is_multiple_of(2))
                                || !mt_seeds.insert(cfg.seed)
                            {
                                return Err(Error::Sampling.into());
                            }
                        }
                        MultiAssetPathDriver::SobolBridge {
                            family,
                            direction_seed,
                            ordering,
                        } => {
                            if !register_qmc_window(
                                0,
                                family,
                                direction_seed,
                                ordering,
                                0,
                                cfg.qmc_skip,
                                cfg.paths,
                            ) {
                                return Err(Error::Sampling.into());
                            }
                        }
                        MultiAssetPathDriver::BurleyBridge {
                            family,
                            direction_seed,
                            scramble_seed,
                            ordering,
                        } => {
                            if !register_qmc_window(
                                1,
                                family,
                                direction_seed,
                                ordering,
                                scramble_seed.max(1),
                                cfg.qmc_skip,
                                cfg.paths,
                            ) {
                                return Err(Error::Sampling.into());
                            }
                        }
                    }
                    cfg.paths
                }
                EquitySamplingPlan::Scrambles { per_net, seeds } => {
                    let MultiAssetPathDriver::BurleyBridge {
                        family,
                        direction_seed,
                        ordering,
                        ..
                    } = per_net.driver
                    else {
                        return Err(Error::Sampling.into());
                    };
                    if per_net.paths == 0
                        || (per_net.paths as u128) + u128::from(per_net.qmc_skip)
                            > u128::from(u32::MAX)
                        || seeds.len() < 2
                    {
                        return Err(Error::Sampling.into());
                    }
                    let n = per_net
                        .paths
                        .checked_mul(seeds.len())
                        .ok_or(Error::Sampling)?;
                    if (n as u64) > MAX_EXACT_PATHS {
                        return Err(Error::Sampling.into());
                    }
                    for &s in seeds {
                        if !register_qmc_window(
                            1,
                            family,
                            direction_seed,
                            ordering,
                            s.max(1),
                            per_net.qmc_skip,
                            per_net.paths,
                        ) {
                            return Err(Error::Sampling.into());
                        }
                    }
                    n
                }
            };
            total_paths = total_paths.checked_add(n_i).ok_or(Error::Sampling)?;
            if (total_paths as u64) > MAX_EXACT_PATHS {
                return Err(Error::Sampling.into());
            }
            counts.push(n_i);
            weighted_shifts.push((n_i as f64, h));
        }

        let mix = Self::from_normal_shifts(path, &weighted_shifts)?;
        if path.is_deterministic() {
            if !path.cells().is_empty() {
                let n_assets = path.assets().len();
                let times: Vec<_> = path
                    .cells()
                    .iter()
                    .map(|c| {
                        (i64::from(c.end().days()) - i64::from(path.as_of().days())) as f64 / 365.
                    })
                    .collect();
                for &(plan, _) in strata {
                    match plan {
                        EquitySamplingPlan::Single(cfg) => {
                            crate::mc_multi_asset_stopping::NormalPathSource::try_new(
                                cfg.driver,
                                n_assets,
                                times.clone(),
                                cfg.seed,
                                cfg.qmc_skip,
                            )
                            .map_err(Error::from)?;
                        }
                        EquitySamplingPlan::Scrambles { per_net, seeds } => {
                            if let MultiAssetPathDriver::BurleyBridge {
                                family,
                                direction_seed,
                                ordering,
                                ..
                            } = per_net.driver
                            {
                                let driver = MultiAssetPathDriver::BurleyBridge {
                                    family,
                                    direction_seed,
                                    scramble_seed: seeds[0],
                                    ordering,
                                };
                                crate::mc_multi_asset_stopping::NormalPathSource::try_new(
                                    driver,
                                    n_assets,
                                    times.clone(),
                                    per_net.seed,
                                    per_net.qmc_skip,
                                )
                                .map_err(Error::from)?;
                            }
                        }
                    }
                }
            }
            return path.estimate_scenarios(strata[0].0, cash);
        }

        let total_wide = Wide::from_f64(total_paths as f64);
        let mut mean = Wide::ZERO;
        let mut var = Wide::ZERO;
        let mut total_indep: usize = 0;
        let mut all_iid = true;
        let mut can_estimate_se = true;

        for (i, (&(plan, _), &n_i)) in strata.iter().zip(&counts).enumerate() {
            let mut sample = mix.payoff(Some(i), &mut cash);
            let [est_i] = path.run_normals(plan, false, |z| sample(z).map(|p| [p]))?;
            let w_i = Wide::from_f64(n_i as f64) / total_wide;
            mean = mean + w_i * Wide::from_f64(est_i.mean);
            if let Some(indep_i) = est_i.independent_samples {
                if all_iid {
                    total_indep = total_indep.checked_add(indep_i).ok_or(Error::Sampling)?;
                }
                if let Some(se_i) = est_i.standard_error {
                    if can_estimate_se {
                        let ws = w_i * Wide::from_f64(se_i);
                        var = var + ws * ws;
                    }
                } else {
                    can_estimate_se = false;
                }
            } else {
                all_iid = false;
                can_estimate_se = false;
            }
        }

        let mean = finite(mean.to_f64())?;
        let standard_error = if can_estimate_se {
            let se = if var.is_zero() {
                0.
            } else {
                let e = var.exp2 / 2;
                let root = var.scale_exp2(-2 * e).to_f64().sqrt();
                Wide::from_f64(root).scale_exp2(e).to_f64()
            };
            Some(finite(se)?)
        } else {
            None
        };
        let independent_samples = all_iid.then_some(total_indep);

        Ok(EquityPathEstimate {
            mean,
            standard_error,
            paths: total_paths,
            independent_samples,
        })
    }

    fn payoff<E: From<Error>>(
        &self,
        selected: Option<usize>,
        mut cash: impl FnMut(EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> impl FnMut(&[f64]) -> std::result::Result<f64, E> {
        let mut shifted = vec![0.; self.path.normal_count()];
        let mut residual = vec![0.; shifted.len()];
        let mut rows = vec![0.; self.components[0].1.increments.len()];
        let mut low = vec![0.; self.path.assets().len()];
        let mut prices = Vec::with_capacity(self.components.len());
        move |z| {
            if z.len() != shifted.len() {
                return Err(Error::Shape.into());
            }
            prices.clear();
            let (mut value, mut scale) = (Wide::ZERO, Wide::ZERO);
            for (i, (mass, t)) in self.components.iter().enumerate() {
                if selected.is_some_and(|label| i != label) {
                    continue;
                }
                translate(z, &t.h, false, &mut shifted, &mut residual);
                let sc = self
                    .path
                    .scenario_with_residual(&shifted, &residual, &mut rows, &mut low)?;
                let y = finite(cash(sc)?)?;
                if y == 0. {
                    continue;
                }
                // D(x) = sum m_j q_j(x)/p(x). Keep relative masses and cash
                // scaled until after the division, including signed cancellation.
                let mut d = Wide::ZERO;
                for (m, other) in &self.components {
                    let log = other.log_ratio(&shifted, &residual, 0.5)?;
                    d = d + *m * scaled_exp(-log);
                }
                if d.is_zero() {
                    return Err(Error::Numerical.into());
                }
                let numerator = if selected.is_some() {
                    self.total
                } else {
                    *mass
                };
                let term = numerator / d * y;
                value = value + term;
                scale = scale + if term.hi < 0. { -term } else { term };
                prices.push((i, y));
            }
            if prices.len() > 1 && near_cancellation(value, scale) {
                return Ok(self.refine(z, &prices, scale.exp2)?);
            }
            Ok(finite(value.to_f64())?)
        }
    }

    // Severe signed cancellation can leave fewer than 53 useful bits in
    // reciprocal densities. Replay only the weights, never the callbacks.
    fn refine(&self, z: &[f64], prices: &[(usize, f64)], e: i64) -> Result<f64> {
        // Cover the largest term down to a subnormal result, plus guard
        // bits for range reduction. With sum |terms| <= 2^e, an omitted
        // density perturbs a reciprocal by at most 2^(2e+2148) times its
        // size, since both mass and nonzero cash are at least 2^-1074.
        // Accumulate outer terms in fixed point (141 guard bits below
        // subnormal half-ULP 2^-1075) so integer bit-lengths stay O(e + 1280)
        // independent of the component count.
        const OUT_BITS: usize = 1216;
        let e = e.max(0);
        let bits = e as usize + 1280;
        let mut total = Q::zero().to_integer();
        let floor = rational(-(2 * e + 4608) as f64);
        let ceiling = rational(4608.);
        let mut xs = Vec::with_capacity(self.components.len());
        'price: for &(i, y) in prices {
            let (mass, t) = &self.components[i];
            xs.clear();
            let mut max_log2 = f64::NEG_INFINITY;
            for (m, other) in &self.components {
                let x =
                    other.exact_dot(z) + other.exact_dot(&t.h) - &other.exact_h2 * rational(0.5);
                if x > ceiling {
                    continue 'price;
                }
                if x >= floor {
                    let xf = x.to_f64().ok_or(Error::Numerical)?;
                    let log2 = m.exp2 as f64 + xf * std::f64::consts::LOG2_E;
                    max_log2 = max_log2.max(log2);
                    xs.push((m, x, log2));
                }
            }
            if xs.is_empty() {
                return Err(Error::Numerical);
            }
            let min_keep = max_log2 - (bits as f64 + 128.);
            let mut d = Q::zero();
            for (m, x, log2) in xs.drain(..) {
                if log2 >= min_keep {
                    d += rational(m.to_f64()) * density_exp(&x, bits);
                }
            }
            if d.is_zero() {
                return Err(Error::Numerical);
            }
            let term = rational(mass.to_f64()) * rational(y) / d;
            total += (term.numer() << OUT_BITS) / term.denom();
        }
        let value = Q::new_raw(total, Q::one().to_integer() << OUT_BITS);
        finite(value.to_f64().ok_or(Error::Numerical)?)
    }
}

// Reduce by 2^64 so the fixed-point Taylor terms decay rapidly even
// for very large log ratios. Undo the scaling by repeated squaring,
// keeping the mantissa normalized to ~bits bits so large |x| stays O(bits).
fn density_exp(x: &Q, bits: usize) -> Q {
    if x.is_zero() {
        return Q::one();
    }
    let unit = Q::one().to_integer() << bits;
    let a = (x.numer().abs() << (bits - 64)) / x.denom();
    let mut term = unit.clone();
    let mut sum = unit.clone();
    for k in 1_u32.. {
        term = ((term * &a) >> bits) / k;
        if term.is_zero() {
            break;
        }
        sum += &term;
    }
    let mut exp2 = 0usize;
    let mut excess = (sum.bits() as usize).saturating_sub(bits + 1);
    if excess > 0 {
        sum >>= excess;
        exp2 += excess;
    }
    for _ in 0..64 {
        sum = (&sum * &sum) >> bits;
        exp2 *= 2;
        excess = (sum.bits() as usize).saturating_sub(bits + 1);
        if excess > 0 {
            sum >>= excess;
            exp2 += excess;
        }
    }
    if x.is_negative() {
        let shift = sum.bits() as usize;
        Q::new_raw(
            (unit << shift) / sum,
            Q::one().to_integer() << (shift + exp2),
        )
    } else if exp2 >= bits {
        Q::new_raw(sum << (exp2 - bits), Q::one().to_integer())
    } else {
        Q::new_raw(sum, Q::one().to_integer() << (bits - exp2))
    }
}
