//! QuantLib's Burley 2020 stream with selectable direction numbers.
//! This differs from [`crate::BurleyOwenSobol`] in rank order and seed expansion.

use crate::rng::{QmcError, SobolGenerator, nested_uniform_scramble, sobol_word};

/// MT19937 (single-word initialization); only used at construction to seed
/// successive four-coordinate groups, never to generate the Sobol points.
pub(crate) fn mt_words(seed: u32) -> impl Iterator<Item = u32> {
    let mut state = [0u32; 624];
    state[0] = seed;
    for i in 1..624 {
        let x = state[i - 1];
        state[i] = 1812433253u32
            .wrapping_mul(x ^ (x >> 30))
            .wrapping_add(i as u32);
    }
    let mut i = 0usize;
    std::iter::from_fn(move || {
        let j = (i + 1) % 624;
        let pair = (state[i] & 0x8000_0000) | (state[j] & 0x7fff_ffff);
        let mut x =
            state[(i + 397) % 624] ^ (pair >> 1) ^ ((pair & 1).wrapping_neg() & 0x9908_b0df);
        state[i] = x;
        i = j;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c_5680;
        x ^= (x << 15) & 0xefc6_0000;
        Some(x ^ (x >> 18))
    })
}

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
        let mut words = mt_words(scramble_seed);
        let shuffle_seed = words.next().expect("unbounded MT stream");
        let mut coordinate_seeds = Vec::with_capacity(dimension);
        for group in std::iter::once(shuffle_seed)
            .chain(words)
            .take(dimension.div_ceil(4))
        {
            let mut h = u64::from(group);
            for offset in 0..4.min(dimension - coordinate_seeds.len()) {
                // QuantLib's 64-bit hash of the small offset is the offset itself.
                h = mix64(h.wrapping_add(0x9e37_79b9).wrapping_add(offset as u64));
                coordinate_seeds.push(h as u32);
            }
        }
        Ok(Self {
            directions,
            shuffle_seed,
            coordinate_seeds,
            next: 0,
        })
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
