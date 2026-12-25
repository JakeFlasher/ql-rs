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

/// Deterministically derive a nonzero `u32` Owen-scramble seed for a given
/// `(base_seed, level, replicate)` tuple.
///
/// Distinct levels and replicates receive independent scramble seeds so level
/// estimators $\hat Y_\ell$ and replicate means $\bar Y_{\ell, r}$ are
/// statistically independent.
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

/// Scrambling strategy for Owen-randomized Sobol points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlqmcScrambleMode {
    /// Exact Owen nested-uniform-scrambled $(t, m, s)$-net in base 2 built from
    /// [`SobolGenerator::try_with_family`]. For every power of two $N = 2^m$,
    /// ordinals `0..N` stratify every 1D and $(t, m, s)$ elementary interval
    /// without a skip-origin boundary break, achieving full $O(N^{-3+\varepsilon})$
    /// smooth RQMC variance decay while keeping prefix coordinates bit-exact
    /// across dimensions.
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
                let dirs =
                    SobolGenerator::try_with_family(dimension, family, direction_seed)?.dir_nums;
                Self::from_directions(Arc::new(dirs), scramble_seed)
            }
            MlqmcScrambleMode::QuantLibBurley => {
                let ql = QuantLibBurleySobol::try_with_family(
                    dimension,
                    family,
                    direction_seed,
                    scramble_seed,
                )?;
                SobolBackend::QuantLibBurley(ql)
            }
        };
        Ok(Self { dimension, backend })
    }

    /// Construct a stream reusing precomputed direction numbers across replicates
    /// at the same level (used internally to avoid redundant direction-table builds).
    pub(crate) fn from_shared_directions(
        dimension: usize,
        directions: Option<Arc<Vec<[u32; 32]>>>,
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
                let dirs = match directions {
                    Some(dirs) => {
                        if dirs.len() != dimension {
                            return Err(MlqmcError::DimensionMismatch {
                                expected: dimension,
                                actual: dirs.len(),
                                context: "shared Sobol directions",
                            });
                        }
                        dirs
                    }
                    None => Arc::new(
                        SobolGenerator::try_with_family(dimension, family, direction_seed)?
                            .dir_nums,
                    ),
                };
                Self::from_directions(dirs, scramble_seed)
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
        Ok(Self { dimension, backend })
    }

    fn from_directions(directions: Arc<Vec<[u32; 32]>>, scramble_seed: u32) -> SobolBackend {
        let dim = directions.len();
        let shuffle_seed = hash_combine_u32(scramble_seed, 0x9e37_79b9);
        let coord_seeds = (0..dim)
            .map(|j| hash_combine_u32(scramble_seed, (j as u32).wrapping_add(1)))
            .collect();
        SobolBackend::OwenDigitalNet {
            directions,
            shuffle_seed,
            coord_seeds,
        }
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
    level0_sqrt_dt: f64,
    normals: Vec<f64>,
    bridge_scratch: Vec<f64>,
    level0_dw: Vec<f64>,
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
    fine_in_b: bool,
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
        let level0_bridge = if base_steps > 1 {
            let times: Vec<f64> = (1..=base_steps)
                .map(|j| maturity * (j as f64) / (base_steps as f64))
                .collect();
            Some(FactorBrownianBridge::try_new(
                factors,
                times,
                BridgeOrdering::Steps,
            )?)
        } else {
            None
        };
        let level0_sqrt_dt = (maturity / (base_steps as f64)).sqrt();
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
            level0_sqrt_dt,
            normals: vec![0.0; dim],
            bridge_scratch: vec![0.0; bridge_scratch_len],
            level0_dw: vec![0.0; level0_dim],
            buf_a: vec![0.0; dim],
            buf_b: vec![0.0; dim],
            fine_in_b: false,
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
        self.transform_normals_in_place()?;
        let fine_len = self.fine_steps * self.factors;
        let coarse_len = self.coarse_steps.map(|s| s * self.factors);
        let (fine_dw, coarse_dw) = if self.level == 0 {
            (&self.buf_a[..fine_len], None)
        } else if self.fine_in_b {
            (
                &self.buf_b[..fine_len],
                Some(&self.buf_a[..coarse_len.unwrap()]),
            )
        } else {
            (
                &self.buf_a[..fine_len],
                Some(&self.buf_b[..coarse_len.unwrap()]),
            )
        };
        Ok(HierarchicalBrownianIncrements {
            fine_dw,
            coarse_dw,
            level0_dw: &self.level0_dw,
        })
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
        self.transform_normals_in_place()?;
        let fine_len = self.fine_steps * self.factors;
        let coarse_len = self.coarse_steps.map(|s| s * self.factors);
        let (fine_dw, coarse_dw) = if self.level == 0 {
            (&self.buf_a[..fine_len], None)
        } else if self.fine_in_b {
            (
                &self.buf_b[..fine_len],
                Some(&self.buf_a[..coarse_len.unwrap()]),
            )
        } else {
            (
                &self.buf_a[..fine_len],
                Some(&self.buf_b[..coarse_len.unwrap()]),
            )
        };
        Ok(HierarchicalBrownianIncrements {
            fine_dw,
            coarse_dw,
            level0_dw: &self.level0_dw,
        })
    }

    fn transform_normals_in_place(&mut self) -> Result<(), MlqmcError> {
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
        } else {
            for f in 0..d {
                let dw = self.level0_sqrt_dt * self.normals[f];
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
            let dt_k = self.maturity / (curr_steps as f64);
            let sigma_mid = (0.5 * dt_k).sqrt();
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
        self.fine_in_b = !src_is_a;
        Ok(())
    }

    /// Pack up to 8 consecutive QMC ordinals (`start_ordinal .. start_ordinal + valid_lanes`)
    /// into 8-lane [`F64x8`] increment arrays, filling inactive tail lanes with `0.0`.
    pub fn sample_increments_batch8(
        &mut self,
        start_ordinal: u32,
        valid_lanes: usize,
        fine_out: &mut [F64x8],
        mut coarse_out: Option<&mut [F64x8]>,
        level0_out: &mut [F64x8],
    ) -> Result<(), MlqmcError> {
        let lanes = valid_lanes.min(8);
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
        if let (Some(c_steps), Some(c_out)) = (self.coarse_steps, coarse_out.as_deref())
            && c_out.len() != c_steps * self.factors
        {
            return Err(MlqmcError::DimensionMismatch {
                expected: c_steps * self.factors,
                actual: c_out.len(),
                context: "SIMD batch coarse_out",
            });
        }

        fine_out.fill(F64x8::splat(0.0));
        level0_out.fill(F64x8::splat(0.0));
        if let Some(c_out) = coarse_out.as_deref_mut() {
            c_out.fill(F64x8::splat(0.0));
        }

        for lane in 0..lanes {
            let ordinal = start_ordinal
                .checked_add(lane as u32)
                .ok_or(MlqmcError::Qmc(QmcError::Exhausted))?;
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

/// Build shared Sobol direction numbers for a level so all $R$ replicates share
/// one direction-number table when using [`MlqmcScrambleMode::OwenDigitalNet`].
pub(crate) fn shared_sobol_directions(
    dimension: usize,
    family: SobolFamily,
    direction_seed: u32,
    mode: MlqmcScrambleMode,
) -> Result<Option<Arc<Vec<[u32; 32]>>>, MlqmcError> {
    match mode {
        MlqmcScrambleMode::OwenDigitalNet => {
            let dirs = SobolGenerator::try_with_family(dimension, family, direction_seed)?.dir_nums;
            Ok(Some(Arc::new(dirs)))
        }
        MlqmcScrambleMode::QuantLibBurley => {
            if !(1..=crate::MAX_SOBOL_DIMENSION).contains(&dimension) {
                return Err(MlqmcError::Qmc(QmcError::InvalidDimension));
            }
            Ok(None)
        }
    }
}

/// Shared per-level Sobol direction-number and per-replicate [`HierarchicalSobolTree`]
/// cache used by adaptive MLQMC level evaluators.
pub(crate) struct SobolTreeCache {
    base_steps: usize,
    factors: usize,
    sobol_family: SobolFamily,
    direction_seed: u32,
    scramble_mode: MlqmcScrambleMode,
    directions: Vec<Option<Arc<Vec<[u32; 32]>>>>,
    trees: Vec<Vec<Option<HierarchicalSobolTree>>>,
}

impl SobolTreeCache {
    pub(crate) fn new(base_steps: usize, factors: usize, cfg: &MlqmcConfig) -> Self {
        Self {
            base_steps,
            factors,
            sobol_family: cfg.sobol_family,
            direction_seed: cfg.direction_seed,
            scramble_mode: cfg.scramble_mode,
            directions: Vec::new(),
            trees: Vec::new(),
        }
    }

    pub(crate) fn get_or_build(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
    ) -> Result<&mut HierarchicalSobolTree, MlqmcError> {
        let dim = MlqmcConfig::check_dimension(self.factors, self.base_steps, level)?;
        if self.directions.len() <= level {
            self.directions.resize_with(level + 1, || None);
            self.trees.resize_with(level + 1, Vec::new);
        }
        let dirs = if let Some(existing) = &self.directions[level] {
            Some(Arc::clone(existing))
        } else {
            let built = shared_sobol_directions(
                dim,
                self.sobol_family,
                self.direction_seed,
                self.scramble_mode,
            )?;
            if let Some(arc) = &built {
                self.directions[level] = Some(Arc::clone(arc));
            }
            built
        };
        if self.trees[level].len() <= replicate {
            self.trees[level].resize_with(replicate + 1, || None);
        }
        if self.trees[level][replicate].is_none() {
            let stream = HierarchicalSobolStream::from_shared_directions(
                dim,
                dirs,
                self.sobol_family,
                self.direction_seed,
                scramble_seed,
                self.scramble_mode,
            )?;
            let tree = HierarchicalSobolTree::from_stream(
                self.base_steps,
                level,
                self.factors,
                1.0,
                stream,
            )?;
            self.trees[level][replicate] = Some(tree);
        }
        Ok(self.trees[level][replicate].as_mut().unwrap())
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
    let dim = MlqmcConfig::check_dimension(params.factors, params.base_steps, level)?;
    let dirs = shared_sobol_directions(
        dim,
        params.sobol_family,
        params.direction_seed,
        params.scramble_mode,
    )?;
    for r in 0..params.replicates {
        let scramble_seed = derive_mlqmc_scramble_seed(params.seed, level, r);
        let stream = HierarchicalSobolStream::from_shared_directions(
            dim,
            dirs.clone(),
            params.sobol_family,
            params.direction_seed,
            scramble_seed,
            params.scramble_mode,
        )?;
        let mut tree = HierarchicalSobolTree::from_stream(
            params.base_steps,
            level,
            params.factors,
            1.0,
            stream,
        )?;
        f(&mut tree)?;
    }
    Ok(())
}
