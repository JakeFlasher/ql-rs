pub use ql_math::PhiloxRng;
use ql_math::{inv_norm_cdf, scaled_math::mul_ratio};
use sobol::params::JoeKuoD6;
use std::sync::OnceLock;

/// Joe–Kuo D6 dimensions supported by the reference QuantLib build.
pub const MAX_SOBOL_DIMENSION: usize = 21_200;
const UNIT_32: f64 = 1. / 4_294_967_296.;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QmcError {
    InvalidDimension,
    BufferLength,
    InvalidState,
    Exhausted,
    InvalidSeed,
}

impl std::fmt::Display for QmcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidDimension => "unsupported QMC dimension",
            Self::BufferLength => "QMC buffer has the wrong length",
            Self::InvalidState => "inconsistent QMC state",
            Self::Exhausted => "32-bit QMC sequence exhausted",
            Self::InvalidSeed => "invalid QMC seed",
        })
    }
}
impl std::error::Error for QmcError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SobolOrder {
    /// XOR direction columns selected by rank ^ (rank >> 1), the sequential order.
    Gray,
    /// XOR columns selected directly by the binary rank (no Gray transform).
    Binary,
}

/// Conversion from an integer coordinate to a unit-interval coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SobolNormalization {
    /// word / 2^32, as in QuantLib SobolRsg.
    LeftEndpoint,
    /// (word + 0.5) / 2^32, always strictly between zero and one.
    Midpoint,
}

#[inline]
pub(crate) fn sobol_word(row: &[u32; 32], mut bits: u32) -> u32 {
    let mut value = 0;
    while bits != 0 {
        value ^= row[bits.trailing_zeros() as usize];
        bits &= bits - 1;
    }
    value
}

fn direction_rows(dim: usize) -> Vec<[u32; 32]> {
    // Use the packaged, licensed new-joe-kuo-6 data. Small requests need
    // not decompress the full 21k-dimensional table.
    static SMALL: OnceLock<Vec<[u32; 32]>> = OnceLock::new();
    static MEDIUM: OnceLock<Vec<[u32; 32]>> = OnceLock::new();
    static LARGE: OnceLock<Vec<[u32; 32]>> = OnceLock::new();
    let (cache, load): (_, fn() -> JoeKuoD6) = match dim {
        0 => return Vec::new(),
        1..=100 => (&SMALL, JoeKuoD6::minimal),
        101..=1000 => (&MEDIUM, JoeKuoD6::standard),
        _ => (&LARGE, JoeKuoD6::extended),
    };
    let rows = cache.get_or_init(|| {
        let params = load();
        sobol::Sobol::<u32>::init_direction_vals(
            params.max_dims.min(MAX_SOBOL_DIMENSION),
            32,
            &params,
        )
        .into_iter()
        .map(|r| r.try_into().expect("32 direction numbers per coordinate"))
        .collect()
    });
    rows[..dim].to_vec()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SobolGenerator {
    pub dimension: usize,
    /// Rank currently represented by state. A new generator starts at rank 0.
    pub index: u64,
    pub state: Vec<u32>,
    pub dir_nums: Vec<[u32; 32]>,
}

impl SobolGenerator {
    fn at_origin(dimension: usize) -> Self {
        Self {
            dimension,
            index: 0,
            state: vec![0; dimension],
            dir_nums: direction_rows(dimension),
        }
    }

    pub fn try_new(dimension: usize) -> Result<Self, QmcError> {
        if !(1..=MAX_SOBOL_DIMENSION).contains(&dimension) {
            return Err(QmcError::InvalidDimension);
        }
        Ok(Self::at_origin(dimension))
    }

    /// Infallible legacy constructor, including the empty generator.
    pub fn new(dimension: usize) -> Self {
        assert!(
            dimension <= MAX_SOBOL_DIMENSION,
            "unsupported Joe-Kuo D6 dimension"
        );
        Self::at_origin(dimension)
    }

    fn validate_shape(&self) -> Result<(), QmcError> {
        if self.dimension > MAX_SOBOL_DIMENSION
            || self.state.len() != self.dimension
            || self.dir_nums.len() != self.dimension
            || self.index > u64::from(u32::MAX)
        {
            Err(QmcError::InvalidState)
        } else {
            Ok(())
        }
    }

    fn require_buffer(&self, n: usize) -> Result<(), QmcError> {
        self.validate_shape()?;
        if self.dimension == 0 {
            Err(QmcError::InvalidDimension)
        } else if n != self.dimension {
            Err(QmcError::BufferLength)
        } else {
            Ok(())
        }
    }

    fn advance(&mut self) -> Result<(), QmcError> {
        self.validate_shape()?;
        if self.index == u64::from(u32::MAX) {
            return Err(QmcError::Exhausted);
        }
        self.index += 1;
        let col = self.index.trailing_zeros() as usize;
        for (value, row) in self.state.iter_mut().zip(&self.dir_nums) {
            *value ^= row[col];
        }
        Ok(())
    }

    /// Draw the next nonzero Gray rank, validating the output before advancing.
    pub fn try_next_u32(&mut self, out: &mut [u32]) -> Result<(), QmcError> {
        self.require_buffer(out.len())?;
        self.advance()?;
        out.copy_from_slice(&self.state);
        Ok(())
    }

    /// Mid-bin floating coordinates, strictly inside (0,1).
    pub fn try_next_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        self.try_next_uniform(SobolNormalization::Midpoint, out)
    }

    pub fn try_next_uniform(
        &mut self,
        normalization: SobolNormalization,
        out: &mut [f64],
    ) -> Result<(), QmcError> {
        self.require_buffer(out.len())?;
        self.write_next(normalization, out)
    }

    fn write_next(
        &mut self,
        normalization: SobolNormalization,
        out: &mut [f64],
    ) -> Result<(), QmcError> {
        self.advance()?;
        let offset = match normalization {
            SobolNormalization::LeftEndpoint => 0.,
            SobolNormalization::Midpoint => 0.5,
        };
        for (x, &word) in out.iter_mut().zip(&self.state) {
            *x = (f64::from(word) + offset) * UNIT_32;
        }
        Ok(())
    }

    /// Legacy prefix write. Every coordinate advances, even when not requested.
    pub fn next_point(&mut self, out: &mut [f64]) {
        self.write_next(SobolNormalization::Midpoint, out)
            .expect("valid Sobol sequence with a remaining point");
    }

    pub fn try_next_normal_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        self.try_next_point(out)?;
        for x in out {
            *x = inv_norm_cdf(*x);
        }
        Ok(())
    }

    pub fn next_normal_point(&mut self, out: &mut [f64]) {
        self.next_point(out);
        for x in out.iter_mut().take(self.dimension) {
            *x = inv_norm_cdf(*x);
        }
    }

    /// Set the sequential state to the specified Gray rank; the next draw
    /// produces rank + 1. Rank zero resets, and u32::MAX is exhausted.
    pub fn try_seek(&mut self, rank: u32) -> Result<(), QmcError> {
        self.require_buffer(self.dimension)?;
        let code = rank ^ (rank >> 1);
        for (s, row) in self.state.iter_mut().zip(&self.dir_nums) {
            *s = sobol_word(row, code);
        }
        self.index = u64::from(rank);
        Ok(())
    }

    /// Raw rank lookup (including rank zero), without changing the sequence state.
    pub fn try_point_u32_at(
        &self,
        rank: u32,
        order: SobolOrder,
        out: &mut [u32],
    ) -> Result<(), QmcError> {
        self.require_buffer(out.len())?;
        self.write_at(rank, order, out);
        Ok(())
    }

    fn write_at(&self, rank: u32, order: SobolOrder, out: &mut [u32]) {
        let code = match order {
            SobolOrder::Gray => rank ^ (rank >> 1),
            SobolOrder::Binary => rank,
        };
        for (v, row) in out.iter_mut().zip(&self.dir_nums) {
            *v = sobol_word(row, code);
        }
    }

    /// Legacy Gray-rank lookup; short buffers select a prefix.
    pub fn point_u32_at(&self, index: u32, out: &mut [u32]) {
        self.validate_shape().expect("valid Sobol state");
        self.write_at(index, SobolOrder::Gray, out);
    }
}

#[inline]
pub fn laine_karras_permutation(mut x: u32, seed: u32) -> u32 {
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x
}

#[inline]
pub fn nested_uniform_scramble(mut x: u32, seed: u32) -> u32 {
    x = x.reverse_bits();
    x = laine_karras_permutation(x, seed);
    x.reverse_bits()
}

#[inline]
pub fn hash_combine_u32(a: u32, b: u32) -> u32 {
    let mut h = a ^ b
        .wrapping_add(0x9e37_79b9)
        .wrapping_add(a << 6)
        .wrapping_add(a >> 2);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BurleyOwenSobol {
    sobol: SobolGenerator,
    seed: u32,
    index: u64,
    dim_seeds: Vec<u32>,
}
impl BurleyOwenSobol {
    pub fn new(dimension: usize, seed: u32) -> Self {
        Self {
            sobol: SobolGenerator::new(dimension),
            seed,
            index: 0,
            dim_seeds: (0..dimension)
                .map(|d| hash_combine_u32(seed, d as u32 + 1))
                .collect(),
        }
    }
    pub fn dimension(&self) -> usize {
        self.sobol.dimension
    }
    pub fn point_at(&self, index: u32, out: &mut [f64]) {
        let shuffled = nested_uniform_scramble(index, self.seed);
        let code = shuffled ^ (shuffled >> 1);
        for ((x, row), &seed) in out
            .iter_mut()
            .zip(&self.sobol.dir_nums)
            .zip(&self.dim_seeds)
        {
            let scrambled = nested_uniform_scramble(sobol_word(row, code), seed);
            *x = (f64::from(scrambled) + 0.5) * UNIT_32;
        }
    }
    pub fn normal_point_at(&self, index: u32, out: &mut [f64]) {
        self.point_at(index, out);
        let n = self.sobol.dimension.min(out.len());
        for x in &mut out[..n] {
            *x = ql_math::inv_norm_cdf((*x).clamp(1e-15, 1.0 - 1e-15));
        }
    }
    pub fn next_point(&mut self, out: &mut [f64]) {
        self.point_at(
            u32::try_from(self.index).expect("Burley sequence exhausted"),
            out,
        );
        self.index += 1;
    }
    pub fn next_normal_point(&mut self, out: &mut [f64]) {
        self.normal_point_at(
            u32::try_from(self.index).expect("Burley sequence exhausted"),
            out,
        );
        self.index += 1;
    }
}

// Each observation is a path, a complete pair mean or a scramble mean.
// Consume the full stream even if a user callback returns a nonfinite value.
pub(crate) fn sample_estimate(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut stats = crate::sample_moments::AntitheticStats::new(false);
    let mut valid = true;
    for value in values {
        valid &= stats.push(value).is_ok();
    }
    match stats.finish() {
        Ok(estimate) if valid => estimate,
        _ => (f64::NAN, f64::NAN),
    }
}

pub fn rqmc_estimate_with_stderr<F>(
    dimension: usize,
    points_per_scramble: u32,
    scrambles: u32,
    base_seed: u32,
    mut integrand: F,
) -> (f64, f64)
where
    F: FnMut(&[f64]) -> f64,
{
    let m = scrambles.max(2);
    let n = points_per_scramble.max(1);
    let mut sobol = BurleyOwenSobol::new(dimension, hash_combine_u32(base_seed, 0));
    let mut point = vec![0.0; dimension];
    let mut scrambles = crate::MonteCarloMoments::in_path_order();
    let mut valid = true;
    for s in 0..m {
        if s != 0 {
            sobol.seed = hash_combine_u32(base_seed, s);
            for (d, x) in sobol.dim_seeds.iter_mut().enumerate() {
                *x = hash_combine_u32(sobol.seed, d as u32 + 1);
            }
        }
        let mut net = crate::MonteCarloMoments::in_path_order();
        for i in 0..n {
            sobol.normal_point_at(i, &mut point);
            valid &= net.push(integrand(&point)).is_ok();
        }
        valid &= scrambles.push_replicate_mean(&net).is_ok();
    }
    match scrambles.estimate() {
        Ok(estimate) if valid => estimate,
        _ => (f64::NAN, f64::NAN),
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct BrownianBridge {
    pub times: Vec<f64>,
    terminal_time: f64,
    narrow_intervals: bool,
    steps: Vec<BridgeNode>,
}

#[derive(Clone, Debug, PartialEq)]
struct BridgeNode {
    left: Option<usize>,
    right: usize,
    mid: usize,
    time: f64,
    wl: f64,
    wr: f64,
    sigma: f64,
}

impl BrownianBridge {
    /// The legacy empty grid is an identity on an empty path.
    pub fn new(times: Vec<f64>) -> Self {
        if times.is_empty() {
            return Self {
                times,
                terminal_time: 0.,
                narrow_intervals: false,
                steps: Vec::new(),
            };
        }
        Self::try_new(times).expect("strictly increasing finite positive Brownian bridge times")
    }

    pub fn try_new(times: Vec<f64>) -> Result<Self, crate::BridgeError> {
        use crate::BridgeError;
        if times.is_empty()
            || times.iter().any(|&t| !t.is_finite() || t <= 0.)
            || times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(BridgeError::InvalidGrid);
        }
        let n = times.len();
        let mut steps = Vec::new();
        steps
            .try_reserve_exact(n - 1)
            .map_err(|_| BridgeError::InvalidDimension)?;
        // The steps themselves form the breadth-first queue. Only nonempty
        // ranges need an entry, and each step consumes one bridge variate.
        let append = |steps: &mut Vec<BridgeNode>, left: Option<usize>, right: usize| {
            let start = left.map_or(0, |x| x + 1);
            if start >= right {
                return;
            }
            let mid = start + (right - start - 1) / 2;
            let tl = left.map_or(0., |i| times[i]);
            let (tm, tr) = (times[mid], times[right]);
            let (a, b, span) = (tm - tl, tr - tm, tr - tl);
            let ab = a * b;
            // Preserve the usual midpoint arithmetic; otherwise scale before
            // taking the square root (even a representable sigma² may underflow).
            let var = ab / span;
            let sigma = if ab.is_normal() && var.is_normal() {
                var.sqrt()
            } else {
                a.min(b).sqrt() * (a.max(b) / span).sqrt()
            };
            steps.push(BridgeNode {
                left,
                right,
                mid,
                time: tm,
                wl: b / span,
                wr: a / span,
                sigma,
            });
        };
        append(&mut steps, None, n - 1);
        for i in 0..n - 1 {
            let (left, mid, right) = (steps[i].left, steps[i].mid, steps[i].right);
            append(&mut steps, left, mid);
            append(&mut steps, Some(mid), right);
        }
        // Avoid losing more than a third of the significand when
        // differencing nearby levels or splitting highly unequal children.
        let narrow = f64::EPSILON.cbrt();
        let narrow_intervals = times.windows(2).any(|w| w[1] - w[0] <= narrow * w[1])
            || steps.iter().any(|s| s.wl.min(s.wr) <= narrow);
        Ok(Self {
            terminal_time: times[n - 1],
            narrow_intervals,
            times,
            steps,
        })
    }

    // Normalize only when interval square roots are supplied. Midpoint times
    // bind the weights against mutation of the legacy public grid.
    pub(crate) fn increments(
        &self,
        normal: impl Fn(usize) -> f64,
        w: &mut [f64],
        sqrt_dt: Option<&[f64]>,
    ) -> Result<(), crate::BridgeError> {
        use crate::BridgeError;
        let n = self.times.len();
        if self.terminal_time == 0. {
            return if n == 0 {
                Ok(())
            } else {
                Err(BridgeError::InvalidGrid)
            };
        }
        if n != self.steps.len() + 1 || self.times.last() != Some(&self.terminal_time) {
            return Err(BridgeError::InvalidGrid);
        }
        let mut levels_finite = false;
        if !self.narrow_intervals {
            w[n - 1] = self.terminal_time.sqrt() * normal(0);
            for (k, s) in self.steps.iter().enumerate() {
                if self.times[s.mid] != s.time {
                    return Err(BridgeError::InvalidGrid);
                }
                let left = s.left.map_or(0., |i| w[i]);
                let mean = s.wl * left + s.wr * w[s.right];
                w[s.mid] = mean + s.sigma * normal(k + 1);
            }
            let mut tiny = w[0].abs() < f64::MIN_POSITIVE;
            for i in (1..n).rev() {
                w[i] -= w[i - 1];
                tiny |= w[i].abs() < f64::MIN_POSITIVE;
            }
            if let Some(roots) = sqrt_dt {
                for (v, dt) in w.iter_mut().zip(roots) {
                    *v /= dt;
                }
            }
            levels_finite = w.iter().all(|v| v.is_finite());
            if levels_finite && !tiny {
                return Ok(());
            }
        }
        // Avoid rounding the two parts of a subnormal increment separately.
        // A structural zero on an ordinary grid needs no second transform.
        let mut scale = 1.;
        let normalized = sqrt_dt.is_some();
        if (0..n).any(|k| {
            let z = normal(k).abs();
            z > 0. && z < f64::MIN_POSITIVE / f64::from_bits(1).sqrt()
        }) {
            let terminal = if normalized {
                1.
            } else {
                self.terminal_time.sqrt()
            };
            let cap = f64::MAX * f64::EPSILON / n as f64;
            if (0..n).all(|k| normal(k).abs() * terminal < cap) {
                scale = f64::EPSILON.recip();
            }
        } else if levels_finite {
            return Ok(());
        }
        self.split_increments(&normal, w, normalized, scale)?;
        if w.iter().any(|v| !v.is_finite()) {
            // A parent increment is a sum of at most n finite terminal
            // increments. Give that sum enough exponent range before splitting.
            scale = (n.next_power_of_two() as f64).recip();
            self.split_increments(&normal, w, normalized, scale)?;
        }
        if scale != 1. {
            for v in w.iter_mut() {
                *v /= scale;
            }
        }
        if w.iter().any(|v| !v.is_finite()) {
            return Err(BridgeError::NonFinite);
        }
        Ok(())
    }

    // Split each increment directly. In normalized units, the parent and
    // bridge shocks rotate with weights sqrt(dt_child / dt_parent).
    fn split_increments(
        &self,
        normal: impl Fn(usize) -> f64,
        w: &mut [f64],
        normalized: bool,
        scale: f64,
    ) -> Result<(), crate::BridgeError> {
        let terminal = if normalized {
            1.
        } else {
            self.terminal_time.sqrt()
        };
        w[self.times.len() - 1] = (scale * terminal) * normal(0);
        for (k, s) in self.steps.iter().enumerate() {
            if self.times[s.mid] != s.time {
                return Err(crate::BridgeError::InvalidGrid);
            }
            let tl = s.left.map_or(0., |i| self.times[i]);
            let tr = self.times[s.right];
            let (a, b, span) = (s.time - tl, tr - s.time, tr - tl);
            let (u, z) = (w[s.right], normal(k + 1));
            if normalized {
                let (a, b, span) = (a.sqrt(), b.sqrt(), span.sqrt());
                let z = z * scale;
                w[s.mid] = mul_ratio(u, a, span) + mul_ratio(z, b, span);
                w[s.right] = mul_ratio(u, b, span) - mul_ratio(z, a, span);
            } else {
                let noise = (s.sigma * scale) * z;
                w[s.mid] = mul_ratio(u, a, span) + noise;
                w[s.right] = mul_ratio(u, b, span) - noise;
            }
        }
        Ok(())
    }

    /// Transform to physical increments using caller-owned scratch. Writes
    /// only the first grid-length entries, and leaves output untouched on error.
    pub fn transform_with_scratch(
        &self,
        normals: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), crate::BridgeError> {
        let n = self.times.len();
        if normals.len() < n || out.len() < n || scratch.len() < n {
            return Err(crate::BridgeError::BufferLength);
        }
        self.increments(|k| normals[k], &mut scratch[..n], None)?;
        out[..n].copy_from_slice(&scratch[..n]);
        Ok(())
    }

    pub fn transform(&self, normals: &[f64], out: &mut [f64]) {
        let n = self.times.len();
        let mut stack = [0.; 64];
        let mut heap;
        let w = if n <= 64 {
            &mut stack[..n]
        } else {
            heap = vec![0.; n];
            &mut heap
        };
        self.transform_with_scratch(normals, out, w)
            .expect("valid Brownian bridge buffers, grid and increments");
    }
}
