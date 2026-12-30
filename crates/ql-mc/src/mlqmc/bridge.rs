//! Dyadic hierarchical Sobol coordinate tree and Owen-scrambled digital-net
//! streams with machine-exact prefix-coordinate telescoping.

use super::{MlqmcConfig, MlqmcError, MlqmcFixedAllocation};
use crate::rng::{hash_combine_u32, nested_uniform_scramble, sobol_word};
use crate::{
    BridgeOrdering, BridgeUnits, FactorBrownianBridge, QmcError, QuantLibBurleySobol, SobolFamily,
    SobolGenerator,
};
use ql_ad::F64x8;
use std::sync::Arc;

const UNIT_32: f64 = 1.0 / 4_294_967_296.0;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministically derive a nonzero `u32` Owen-scramble seed candidate for a given
/// `(base_seed, level, replicate)` tuple.
///
/// The MLQMC estimators resolve collisions in level and replicate order.
/// The QuantLib Burley mode also checks the first group of coordinate
/// scrambles after expanding each candidate through MT19937.
pub fn derive_mlqmc_scramble_seed(base_seed: u64, level: usize, replicate: usize) -> u32 {
    let mut h = splitmix64(base_seed ^ 0x517c_c1b7_2722_0a95);
    h = splitmix64(
        h ^ ((level as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    );
    h = splitmix64(
        h ^ ((replicate as u64)
            .wrapping_add(1)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)),
    );
    let s = ((h ^ (h >> 32)) as u32) ^ 0xa5a5_5a5a;
    if s == 0 { 1 } else { s }
}

// Replay earlier levels so adaptive, fixed and SIMD estimators use identical
// streams. A replacement must also avoid all later original draws.
pub(super) fn level_scrambles(
    base: u64,
    level: usize,
    replicates: usize,
    mode: MlqmcScrambleMode,
) -> impl Iterator<Item = u32> {
    use std::collections::HashSet;
    let key = move |seed| match mode {
        MlqmcScrambleMode::OwenDigitalNet => seed,
        MlqmcScrambleMode::QuantLibBurley => QuantLibBurleySobol::first_group(seed),
    };
    let mut used = HashSet::with_capacity((level + 1) * replicates);
    let mut reserved: Option<HashSet<u32>> = None;
    let mut assign = move |l, r| {
        let mut seed = derive_mlqmc_scramble_seed(base, l, r);
        if used.insert(key(seed)) {
            return seed;
        }
        let originals = reserved.get_or_insert_with(|| {
            (0..=super::MLQMC_MAX_LEVEL_CAP)
                .flat_map(|l| (0..replicates).map(move |r| derive_mlqmc_scramble_seed(base, l, r)))
                .map(key)
                .collect()
        });
        loop {
            seed = seed.wrapping_add(0x9e37_79b9);
            let candidate = key(seed);
            if seed != 0 && !originals.contains(&candidate) && used.insert(candidate) {
                return seed;
            }
        }
    };
    for l in 0..level {
        for r in 0..replicates {
            assign(l, r);
        }
    }
    (0..replicates).map(move |r| assign(level, r))
}

/// Scrambling strategy for Owen-randomized Sobol points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlqmcScrambleMode {
    /// Base-2 digital net built from [`SobolGenerator::try_with_family`] with
    /// [Burley's hash-based permutations](https://jcgt.org/published/0009/04/01/paper.pdf#page=15).
    /// Power-of-two prefixes include rank zero before permutation and preserve
    /// net stratification. Variance decay depends on the integrand and the
    /// pseudorandom scrambles.
    OwenDigitalNet,
    /// Direct delegation to [`QuantLibBurleySobol::try_with_family`] (C++
    /// QuantLib Burley 2020 hash-scrambled Sobol stream), also preserving
    /// bit-exact prefix coordinates across dimensions.
    QuantLibBurley,
}

#[derive(Clone, Debug)]
enum SobolBackend {
    OwenDigitalNet {
        directions: Arc<Vec<[u32; 32]>>,
        shuffle_seed: u32,
        coord_seeds: Vec<u32>,
    },
    QuantLibBurley(QuantLibBurleySobol),
}

/// Random-access Owen-scrambled Sobol normal generator supporting up to
/// `MAX_SOBOL_DIMENSION = 21_200` dimensions with prefix-coordinate invariance.
#[derive(Clone, Debug)]
pub struct HierarchicalSobolStream {
    dimension: usize,
    backend: SobolBackend,
}

impl HierarchicalSobolStream {
    /// Construct a new Owen-scrambled Sobol stream for `dimension` coordinates.
    pub fn try_new(
        dimension: usize,
        family: SobolFamily,
        direction_seed: u32,
        scramble_seed: u32,
        mode: MlqmcScrambleMode,
    ) -> Result<Self, MlqmcError> {
        if scramble_seed == 0 {
            return Err(MlqmcError::Qmc(QmcError::InvalidSeed));
        }
        let backend = match mode {
            MlqmcScrambleMode::OwenDigitalNet => {
                let directions =
                    SobolGenerator::try_with_family(dimension, family, direction_seed)?.dir_nums;
                SobolBackend::OwenDigitalNet {
                    directions: Arc::new(directions),
                    shuffle_seed: 0,
                    coord_seeds: Vec::with_capacity(dimension),
                }
            }
            MlqmcScrambleMode::QuantLibBurley => {
                SobolBackend::QuantLibBurley(QuantLibBurleySobol::try_with_family(
                    dimension,
                    family,
                    direction_seed,
                    scramble_seed,
                )?)
            }
        };
        let mut stream = Self { dimension, backend };
        if mode == MlqmcScrambleMode::OwenDigitalNet {
            stream.reseed(scramble_seed)?;
        }
        Ok(stream)
    }

    fn reseed(&mut self, seed: u32) -> Result<(), MlqmcError> {
        if seed == 0 {
            return Err(MlqmcError::Qmc(QmcError::InvalidSeed));
        }
        match &mut self.backend {
            SobolBackend::OwenDigitalNet {
                shuffle_seed,
                coord_seeds,
                ..
            } => {
                *shuffle_seed = hash_combine_u32(seed, 0x9e37_79b9);
                coord_seeds.clear();
                coord_seeds.extend((1..=self.dimension).map(|j| hash_combine_u32(seed, j as u32)));
            }
            SobolBackend::QuantLibBurley(ql) => ql.reseed(seed)?,
        }
        Ok(())
    }

    /// Number of Sobol coordinates produced per draw.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Write raw 32-bit scrambled words at `ordinal` into `out`.
    pub fn point_u32_at(&self, ordinal: u32, out: &mut [u32]) -> Result<(), MlqmcError> {
        if out.len() != self.dimension {
            return Err(MlqmcError::Qmc(QmcError::BufferLength));
        }
        if ordinal == u32::MAX {
            return Err(MlqmcError::Qmc(QmcError::Exhausted));
        }
        match &self.backend {
            SobolBackend::OwenDigitalNet {
                directions,
                shuffle_seed,
                coord_seeds,
            } => {
                let shuffled = nested_uniform_scramble(ordinal, *shuffle_seed);
                for ((slot, row), &seed) in out
                    .iter_mut()
                    .zip(directions.iter())
                    .zip(coord_seeds.iter())
                {
                    *slot = nested_uniform_scramble(sobol_word(row, shuffled), seed);
                }
                Ok(())
            }
            SobolBackend::QuantLibBurley(ql) => Ok(ql.point_u32_at(ordinal, out)?),
        }
    }

    /// Write midpoint-normalized uniform points in `(0, 1)^D` at `ordinal`.
    pub fn point_at(&self, ordinal: u32, out: &mut [f64]) -> Result<(), MlqmcError> {
        if out.len() != self.dimension {
            return Err(MlqmcError::Qmc(QmcError::BufferLength));
        }
        if ordinal == u32::MAX {
            return Err(MlqmcError::Qmc(QmcError::Exhausted));
        }
        match &self.backend {
            SobolBackend::OwenDigitalNet {
                directions,
                shuffle_seed,
                coord_seeds,
            } => {
                let shuffled = nested_uniform_scramble(ordinal, *shuffle_seed);
                for ((slot, row), &seed) in out
                    .iter_mut()
                    .zip(directions.iter())
                    .zip(coord_seeds.iter())
                {
                    let word = nested_uniform_scramble(sobol_word(row, shuffled), seed);
                    *slot = (f64::from(word) + 0.5) * UNIT_32;
                }
                Ok(())
            }
            SobolBackend::QuantLibBurley(ql) => Ok(ql.point_at(ordinal, out)?),
        }
    }

    /// Write inverse-normal standard Gaussian coordinates at `ordinal`.
    pub fn normal_point_at(&self, ordinal: u32, out: &mut [f64]) -> Result<(), MlqmcError> {
        if out.len() != self.dimension {
            return Err(MlqmcError::Qmc(QmcError::BufferLength));
        }
        if ordinal == u32::MAX {
            return Err(MlqmcError::Qmc(QmcError::Exhausted));
        }
        match &self.backend {
            SobolBackend::OwenDigitalNet {
                directions,
                shuffle_seed,
                coord_seeds,
            } => {
                let shuffled = nested_uniform_scramble(ordinal, *shuffle_seed);
                for ((slot, row), &seed) in out
                    .iter_mut()
                    .zip(directions.iter())
                    .zip(coord_seeds.iter())
                {
                    let word = nested_uniform_scramble(sobol_word(row, shuffled), seed);
                    let u = (f64::from(word) + 0.5) * UNIT_32;
                    *slot = ql_math::inv_norm_cdf_f64(u);
                }
                Ok(())
            }
            SobolBackend::QuantLibBurley(ql) => Ok(ql.normal_point_at(ordinal, out)?),
        }
    }
}

/// Borrowed view of coupled hierarchical Brownian increments at a single QMC point.
///
/// All buffers are time-major (`step * factors + factor`) in physical Brownian
/// units ($\mathrm{Var}(\Delta W_{j, f}) = \Delta t$).
#[derive(Clone, Copy, Debug)]
pub struct HierarchicalBrownianIncrements<'a> {
    /// Fine-level Brownian increments of length `fine_steps * factors`.
    pub fine_dw: &'a [f64],
    /// Coarse-level Brownian increments of length `coarse_steps * factors`
    /// (`None` at level 0). Constructed strictly from prefix Sobol coordinates
    /// `[0, d * M_{level - 1})`, matching level `level - 1`'s `fine_dw` bit-for-bit
    /// under a shared scramble seed.
    pub coarse_dw: Option<&'a [f64]>,
    /// Level-0 macro-step Brownian increments of length `base_steps * factors`.
    pub level0_dw: &'a [f64],
}

/// Dyadic hierarchical Brownian-bridge coordinate tree for MLQMC level $\ell$.
///
/// Maps Sobol coordinates `[0, d * M_0)` through the level-0 Brownian bridge and
/// refines each level $k = 1 \dots \ell$ using coordinates `[d * M_{k-1}, d * M_k)`
/// as orthogonal conditional Brownian-bridge midpoints:
///
/// $$\Delta W_{2j}^{(k)} = \frac{1}{2}\Delta W_j^{(k-1)} + \sqrt{\frac{\Delta t_k}{2}}\,Z_{k,j},
/// \qquad
/// \Delta W_{2j+1}^{(k)} = \frac{1}{2}\Delta W_j^{(k-1)} - \sqrt{\frac{\Delta t_k}{2}}\,Z_{k,j}.$$
#[derive(Clone, Debug)]
pub struct HierarchicalSobolTree {
    base_steps: usize,
    level: usize,
    factors: usize,
    maturity: f64,
    fine_steps: usize,
    coarse_steps: Option<usize>,
    stream: HierarchicalSobolStream,
    level0_bridge: Option<FactorBrownianBridge>,
    level0_scale: f64,
    normals: Vec<f64>,
    bridge_scratch: Vec<f64>,
    level0_dw: Vec<f64>,
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
}

impl HierarchicalSobolTree {
    /// Construct a dyadic hierarchical Sobol coordinate tree at `level`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        base_steps: usize,
        level: usize,
        factors: usize,
        maturity: f64,
        family: SobolFamily,
        direction_seed: u32,
        scramble_seed: u32,
        mode: MlqmcScrambleMode,
    ) -> Result<Self, MlqmcError> {
        let dim = MlqmcConfig::check_dimension(factors, base_steps, level)?;
        let stream =
            HierarchicalSobolStream::try_new(dim, family, direction_seed, scramble_seed, mode)?;
        Self::from_stream(base_steps, level, factors, maturity, stream)
    }

    pub(crate) fn from_stream(
        base_steps: usize,
        level: usize,
        factors: usize,
        maturity: f64,
        stream: HierarchicalSobolStream,
    ) -> Result<Self, MlqmcError> {
        if !maturity.is_finite() || maturity <= 0.0 {
            return Err(MlqmcError::InvalidInput(
                "maturity must be finite and strictly positive",
            ));
        }
        let dim = MlqmcConfig::check_dimension(factors, base_steps, level)?;
        if stream.dimension() != dim {
            return Err(MlqmcError::DimensionMismatch {
                expected: dim,
                actual: stream.dimension(),
                context: "HierarchicalSobolTree stream",
            });
        }
        let fine_steps = base_steps << level;
        let coarse_steps = (level > 0).then(|| base_steps << (level - 1));
        let level0_dim = base_steps * factors;
        // A subnormal spacing can round uniform dates to unequal or
        // duplicate times. Build on [0,1] and restore Brownian units.
        let unit_grid = maturity / (base_steps as f64) < f64::MIN_POSITIVE;
        let level0_scale = if unit_grid || base_steps == 1 {
            maturity.sqrt()
        } else {
            1.
        };
        let level0_bridge = if base_steps > 1 {
            let horizon = if unit_grid { 1. } else { maturity };
            let times: Vec<f64> = (1..=base_steps)
                .map(|j| {
                    let numerator = horizon * j as f64;
                    if numerator.is_finite() {
                        numerator / base_steps as f64
                    } else {
                        horizon * (j as f64 / base_steps as f64)
                    }
                })
                .collect();
            Some(FactorBrownianBridge::try_new(
                factors,
                times,
                BridgeOrdering::Steps,
            )?)
        } else {
            None
        };
        let bridge_scratch_len = level0_bridge
            .as_ref()
            .map_or(0, FactorBrownianBridge::scratch_len);
        Ok(Self {
            base_steps,
            level,
            factors,
            maturity,
            fine_steps,
            coarse_steps,
            stream,
            level0_bridge,
            level0_scale,
            normals: vec![0.0; dim],
            bridge_scratch: vec![0.0; bridge_scratch_len],
            level0_dw: vec![0.0; level0_dim],
            buf_a: vec![0.0; dim],
            buf_b: vec![0.0; dim],
        })
    }

    pub fn base_steps(&self) -> usize {
        self.base_steps
    }
    pub fn level(&self) -> usize {
        self.level
    }
    pub fn factors(&self) -> usize {
        self.factors
    }
    pub fn maturity(&self) -> f64 {
        self.maturity
    }
    pub fn fine_steps(&self) -> usize {
        self.fine_steps
    }
    pub fn coarse_steps(&self) -> Option<usize> {
        self.coarse_steps
    }
    pub fn dimension(&self) -> usize {
        self.stream.dimension()
    }
    pub fn stream(&self) -> &HierarchicalSobolStream {
        &self.stream
    }

    /// Generate coupled fine and coarse Brownian increments at Sobol `ordinal`.
    ///
    /// Coarse increments at level $\ell \ge 1$ depend solely on coordinates
    /// `[0, d * M_{\ell-1})` and match level $\ell - 1$'s fine increments
    /// identically under the same scramble seed.
    pub fn sample_increments_at(
        &mut self,
        ordinal: u32,
    ) -> Result<HierarchicalBrownianIncrements<'_>, MlqmcError> {
        self.stream.normal_point_at(ordinal, &mut self.normals)?;
        self.transform_normals_in_place()
    }

    /// Transform an externally supplied slice of standard normals (`len == dimension()`)
    /// through the dyadic hierarchical Brownian-bridge tree.
    pub fn transform_normals<'a>(
        &'a mut self,
        normals: &[f64],
    ) -> Result<HierarchicalBrownianIncrements<'a>, MlqmcError> {
        if normals.len() != self.normals.len() {
            return Err(MlqmcError::DimensionMismatch {
                expected: self.normals.len(),
                actual: normals.len(),
                context: "HierarchicalSobolTree normals",
            });
        }
        self.normals.copy_from_slice(normals);
        self.transform_normals_in_place()
    }

    fn transform_normals_in_place(
        &mut self,
    ) -> Result<HierarchicalBrownianIncrements<'_>, MlqmcError> {
        let d = self.factors;
        let m0 = self.base_steps;
        let level0_dim = m0 * d;

        if let Some(bridge) = &self.level0_bridge {
            bridge.transform_with_scratch(
                &self.normals[..level0_dim],
                &mut self.buf_a[..level0_dim],
                &mut self.bridge_scratch,
                BridgeUnits::Physical,
            )?;
            if self.level0_scale != 1. {
                for x in &mut self.buf_a[..level0_dim] {
                    *x *= self.level0_scale;
                }
            }
        } else {
            for f in 0..d {
                let dw = self.level0_scale * self.normals[f];
                if !dw.is_finite() {
                    return Err(MlqmcError::Bridge(crate::BridgeError::NonFinite));
                }
                self.buf_a[f] = dw;
            }
        }
        self.level0_dw.copy_from_slice(&self.buf_a[..level0_dim]);

        let mut src_is_a = true;
        for k in 1..=self.level {
            let prev_steps = m0 << (k - 1);
            let curr_steps = prev_steps << 1;
            let variance = 0.5 * (self.maturity / curr_steps as f64);
            let sigma_mid = if variance.is_normal() {
                variance.sqrt()
            } else {
                self.maturity.sqrt() / ((2 * curr_steps) as f64).sqrt()
            };
            let coord_offset = d * prev_steps;

            let (src, dst) = if src_is_a {
                (
                    &self.buf_a[..coord_offset],
                    &mut self.buf_b[..curr_steps * d],
                )
            } else {
                (
                    &self.buf_b[..coord_offset],
                    &mut self.buf_a[..curr_steps * d],
                )
            };

            for j in 0..prev_steps {
                let prev_row = j * d;
                let left_row = (2 * j) * d;
                let right_row = (2 * j + 1) * d;
                for f in 0..d {
                    let half_dw = 0.5 * src[prev_row + f];
                    let mid = sigma_mid * self.normals[coord_offset + prev_row + f];
                    let w0 = half_dw + mid;
                    let w1 = half_dw - mid;
                    if !w0.is_finite() || !w1.is_finite() {
                        return Err(MlqmcError::Bridge(crate::BridgeError::NonFinite));
                    }
                    dst[left_row + f] = w0;
                    dst[right_row + f] = w1;
                }
            }
            src_is_a = !src_is_a;
        }
        // If src_is_a is false after the loop, the finest result is in buf_b
        // and the coarse (level - 1) result remains intact in buf_a (and vice versa).
        let (fine, coarse) = if src_is_a {
            (&self.buf_a, &self.buf_b)
        } else {
            (&self.buf_b, &self.buf_a)
        };
        Ok(HierarchicalBrownianIncrements {
            fine_dw: fine,
            coarse_dw: self.coarse_steps.map(|steps| &coarse[..steps * d]),
            level0_dw: &self.level0_dw,
        })
    }

    /// Pack up to 8 consecutive QMC ordinals (`start_ordinal .. start_ordinal + valid_lanes`)
    /// into 8-lane [`F64x8`] increment arrays, filling inactive tail lanes with `0.0`.
    /// Invalid batch sizes, buffers and exhausted ordinal ranges leave outputs unchanged.
    pub fn sample_increments_batch8(
        &mut self,
        start_ordinal: u32,
        valid_lanes: usize,
        fine_out: &mut [F64x8],
        mut coarse_out: Option<&mut [F64x8]>,
        level0_out: &mut [F64x8],
    ) -> Result<(), MlqmcError> {
        if valid_lanes > 8 {
            return Err(MlqmcError::InvalidInput("valid_lanes must be in 0..=8"));
        }
        let fine_len = self.fine_steps * self.factors;
        let level0_len = self.base_steps * self.factors;
        if fine_out.len() != fine_len {
            return Err(MlqmcError::DimensionMismatch {
                expected: fine_len,
                actual: fine_out.len(),
                context: "SIMD batch fine_out",
            });
        }
        if level0_out.len() != level0_len {
            return Err(MlqmcError::DimensionMismatch {
                expected: level0_len,
                actual: level0_out.len(),
                context: "SIMD batch level0_out",
            });
        }
        let coarse_len = self.coarse_steps.unwrap_or(0) * self.factors;
        if let Some(c_out) = coarse_out.as_deref()
            && c_out.len() != coarse_len
        {
            return Err(MlqmcError::DimensionMismatch {
                expected: coarse_len,
                actual: c_out.len(),
                context: "SIMD batch coarse_out",
            });
        }
        start_ordinal
            .checked_add(valid_lanes as u32)
            .ok_or(MlqmcError::Qmc(QmcError::Exhausted))?;

        fine_out.fill(F64x8::splat(0.0));
        level0_out.fill(F64x8::splat(0.0));
        if let Some(c_out) = coarse_out.as_deref_mut() {
            c_out.fill(F64x8::splat(0.0));
        }

        for lane in 0..valid_lanes {
            let ordinal = start_ordinal + lane as u32;
            let inc = self.sample_increments_at(ordinal)?;
            for (dst, &val) in fine_out.iter_mut().zip(inc.fine_dw.iter()) {
                dst[lane] = val;
            }
            for (dst, &val) in level0_out.iter_mut().zip(inc.level0_dw.iter()) {
                dst[lane] = val;
            }
            if let (Some(c_out), Some(c_src)) = (coarse_out.as_deref_mut(), inc.coarse_dw) {
                for (dst, &val) in c_out.iter_mut().zip(c_src.iter()) {
                    dst[lane] = val;
                }
            }
        }
        Ok(())
    }
}

/// Random access needs no cursor per replicate. Reuse the direction
/// numbers, bridge plan and scratch buffers of one tree per visited level.
pub(super) struct SobolTreeCache {
    params: SobolLevelParams,
    trees: Vec<Option<HierarchicalSobolTree>>,
}

impl SobolTreeCache {
    pub(super) fn new(base_steps: usize, factors: usize, cfg: &MlqmcConfig) -> Self {
        Self {
            params: SobolLevelParams::from_cfg(base_steps, factors, cfg),
            trees: Vec::new(),
        }
    }

    pub(super) fn get_or_build(
        &mut self,
        level: usize,
        scramble_seed: u32,
    ) -> Result<&mut HierarchicalSobolTree, MlqmcError> {
        let p = self.params;
        if self.trees.len() <= level {
            MlqmcConfig::check_dimension(p.factors, p.base_steps, level)?;
            self.trees.resize_with(level + 1, || None);
        }
        let slot = &mut self.trees[level];
        match slot {
            Some(tree) => {
                tree.stream.reseed(scramble_seed)?;
                Ok(tree)
            }
            None => Ok(slot.insert(p.tree(level, scramble_seed)?)),
        }
    }
}

/// Level-sweep configuration for building one unit-maturity [`HierarchicalSobolTree`]
/// per Owen-scrambled replicate with shared level direction numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SobolLevelParams {
    pub(crate) base_steps: usize,
    pub(crate) factors: usize,
    pub(crate) replicates: usize,
    pub(crate) seed: u64,
    pub(crate) sobol_family: SobolFamily,
    pub(crate) direction_seed: u32,
    pub(crate) scramble_mode: MlqmcScrambleMode,
}

impl SobolLevelParams {
    fn tree(self, level: usize, seed: u32) -> Result<HierarchicalSobolTree, MlqmcError> {
        HierarchicalSobolTree::try_new(
            self.base_steps,
            level,
            self.factors,
            1.,
            self.sobol_family,
            self.direction_seed,
            seed,
            self.scramble_mode,
        )
    }

    pub(crate) fn from_alloc(
        base_steps: usize,
        factors: usize,
        alloc: &MlqmcFixedAllocation,
    ) -> Self {
        Self {
            base_steps,
            factors,
            replicates: alloc.replicates,
            seed: alloc.seed,
            sobol_family: alloc.sobol_family,
            direction_seed: alloc.direction_seed,
            scramble_mode: alloc.scramble_mode,
        }
    }

    pub(crate) fn from_cfg(base_steps: usize, factors: usize, cfg: &MlqmcConfig) -> Self {
        Self {
            base_steps,
            factors,
            replicates: cfg.replicates,
            seed: cfg.seed,
            sobol_family: cfg.sobol_family,
            direction_seed: cfg.direction_seed,
            scramble_mode: cfg.scramble_mode,
        }
    }
}

/// Iterate over all `params.replicates` independent Owen-scrambled replicate trees
/// at `level`, sharing a single level direction-number table.
pub(crate) fn for_each_replicate_tree(
    level: usize,
    params: SobolLevelParams,
    mut f: impl FnMut(&mut HierarchicalSobolTree) -> Result<(), MlqmcError>,
) -> Result<(), MlqmcError> {
    MlqmcConfig::check_dimension(params.factors, params.base_steps, level)?;
    let mut seeds = level_scrambles(params.seed, level, params.replicates, params.scramble_mode);
    let mut tree = params.tree(level, seeds.next().expect("nonempty allocation"))?;
    f(&mut tree)?;
    for seed in seeds {
        tree.stream.reseed(seed)?;
        f(&mut tree)?;
    }
    Ok(())
}
