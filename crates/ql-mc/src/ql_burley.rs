//! QuantLib's Burley 2020 stream with selectable direction numbers.
//! This differs from [`crate::BurleyOwenSobol`] in rank order and seed expansion.

use crate::rng::{QmcError, SobolGenerator, nested_uniform_scramble, sobol_word};
use crate::rng_qmc_ext::Mt19937UniformRng;

fn mix64(x: u64) -> u64 {
    const M: u64 = 0x0e98_46af_9b1a_615d;
    let x = (x ^ (x >> 32)).wrapping_mul(M);
    let x = (x ^ (x >> 32)).wrapping_mul(M);
    x ^ (x >> 28)
}

fn midpoint(word: u32) -> f64 {
    (f64::from(word) + 0.5) / 4294967296.0
}

/// Seeded, random-access hash-scrambled Sobol stream. Ordinal zero is the
/// first draw; `u32::MAX` is the exhausted cursor (not a drawable ordinal).
/// Output buffers must have exactly one element per dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantLibBurleySobol {
    directions: Vec<[u32; 32]>,
    shuffle_seed: u32,
    coordinate_seeds: Vec<u32>,
    next: u32,
}

impl QuantLibBurleySobol {
    // This word determines both the ordinal permutation and the first
    // four coordinate scrambles. Distinct MT seeds can share it.
    pub(crate) fn first_group(seed: u32) -> u32 {
        Mt19937UniformRng::new(u64::from(seed)).next_u32()
    }

    /// `scramble_seed` must be nonzero: QuantLib seeds MT nondeterministically
    /// at zero. The separate direction seed is irrelevant for tabulated D6.
    pub fn try_new(dimension: usize, scramble_seed: u32) -> Result<Self, QmcError> {
        Self::try_with_family(dimension, crate::SobolFamily::JoeKuoD6, 0, scramble_seed)
    }

    /// The direction seed initializes untabulated numerators (when required by
    /// the selected family); the independent scramble seed permutes the result.
    pub fn try_with_family(
        dimension: usize,
        family: crate::SobolFamily,
        direction_seed: u32,
        scramble_seed: u32,
    ) -> Result<Self, QmcError> {
        if scramble_seed == 0 {
            return Err(QmcError::InvalidSeed);
        }
        let directions =
            SobolGenerator::try_with_family(dimension, family, direction_seed)?.dir_nums;
        let mut generator = Self {
            directions,
            shuffle_seed: 0,
            coordinate_seeds: Vec::with_capacity(dimension),
            next: 0,
        };
        generator.reseed(scramble_seed)?;
        Ok(generator)
    }

    /// Restart the ordinal stream with the same direction numbers.
    pub(crate) fn reseed(&mut self, scramble_seed: u32) -> Result<(), QmcError> {
        if scramble_seed == 0 {
            return Err(QmcError::InvalidSeed);
        }
        let dimension = self.dimension();
        let mut mt = Mt19937UniformRng::new(u64::from(scramble_seed));
        self.next = 0;
        self.shuffle_seed = mt.next_u32();
        self.coordinate_seeds.clear();
        for group in std::iter::once(self.shuffle_seed)
            .chain(std::iter::from_fn(|| Some(mt.next_u32())))
            .take(dimension.div_ceil(4))
        {
            let mut h = u64::from(group);
            for offset in 0..4.min(dimension - self.coordinate_seeds.len()) {
                // QuantLib's 64-bit hash of the small offset is the offset itself.
                h = mix64(h.wrapping_add(0x9e37_79b9).wrapping_add(offset as u64));
                self.coordinate_seeds.push(h as u32);
            }
        }
        Ok(())
    }
    pub fn dimension(&self) -> usize {
        self.directions.len()
    }
    pub fn next_ordinal(&self) -> u32 {
        self.next
    }
    /// Set the ordinal returned by the next successful sequential draw.
    pub fn seek(&mut self, next_ordinal: u32) {
        self.next = next_ordinal;
    }

    fn fill_at<T>(
        &self,
        ordinal: u32,
        out: &mut [T],
        convert: impl Fn(u32) -> T,
    ) -> Result<(), QmcError> {
        if out.len() != self.dimension() {
            return Err(QmcError::BufferLength);
        }
        if ordinal == u32::MAX {
            return Err(QmcError::Exhausted);
        }
        // The reference shuffles the ordinal and then performs a non-Gray
        // skipTo: its raw direction rank is one higher, modulo 2^32.
        let rank = nested_uniform_scramble(ordinal, self.shuffle_seed).wrapping_add(1);
        for ((slot, row), seed) in out
            .iter_mut()
            .zip(&self.directions)
            .zip(&self.coordinate_seeds)
        {
            *slot = convert(nested_uniform_scramble(sobol_word(row, rank), *seed));
        }
        Ok(())
    }

    pub fn point_u32_at(&self, ordinal: u32, out: &mut [u32]) -> Result<(), QmcError> {
        self.fill_at(ordinal, out, |x| x)
    }
    pub fn point_at(&self, ordinal: u32, out: &mut [f64]) -> Result<(), QmcError> {
        self.fill_at(ordinal, out, midpoint)
    }
    pub fn normal_point_at(&self, ordinal: u32, out: &mut [f64]) -> Result<(), QmcError> {
        self.fill_at(ordinal, out, |x| ql_math::inv_norm_cdf(midpoint(x)))
    }
    pub fn next_u32(&mut self, out: &mut [u32]) -> Result<(), QmcError> {
        self.point_u32_at(self.next, out)?;
        self.next += 1;
        Ok(())
    }
    pub fn next_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        self.point_at(self.next, out)?;
        self.next += 1;
        Ok(())
    }
    pub fn next_normal_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        self.normal_point_at(self.next, out)?;
        self.next += 1;
        Ok(())
    }
}
