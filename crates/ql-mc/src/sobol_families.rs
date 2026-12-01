//! Alternative 32-bit Sobol direction numbers and primitive-polynomial orderings
//! matching C++ QuantLib `SobolRsg::DirectionIntegers`.

use crate::rng_qmc_ext::Mt19937UniformRng;
use crate::{MAX_SOBOL_DIMENSION, QmcError, SobolGenerator};
use sobol::params::JoeKuoD6;

static PACKED_FAMILIES: &[u8] = include_bytes!("sobol_families.bin");

// Alternative primitive-polynomial interior bitmasks for dimensions 2..=52
// (k = 1..52 in QuantLib `sobolrsg.cpp`; k = 52 coincides with standard degree 8).
const ALT_PPMT_51: [u32; 51] = [
    0, 1, 1, 2, 1, 4, 2, 13, 7, 14, 11, 4, 1, 16, 13, 22, 19, 25, 1, 32, 4, 8, 7, 56, 14, 28, 19,
    50, 21, 42, 31, 62, 37, 41, 55, 59, 14, 56, 21, 22, 38, 47, 49, 50, 52, 67, 70, 84, 97, 103,
    115,
];

/// Direction-number family matching QuantLib `SobolRsg::DirectionIntegers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SobolFamily {
    /// Joe–Kuo D6 direction numbers (tabulated up to dimension 21,200).
    JoeKuoD6,
    /// Unit free direction numerators (`1` in every free slot).
    Unit,
    /// Jäckel's 32 tabulated dimensions, then deterministic MT-generated odd numerators.
    Jaeckel,
    /// Bratley–Fox / Sobol'–Levitan (40 tabulated dimensions, alternative primitive polynomials).
    SobolLevitan,
    /// Lemieux–Cieslak–Luttmer extension of Sobol'–Levitan (360 tabulated dimensions, alternative primitive polynomials).
    SobolLevitanLemieux,
    /// Joe–Kuo D5 two-dimensional projection direction numbers (2,000 tabulated dimensions).
    JoeKuoD5,
    /// Joe–Kuo D7 two-dimensional projection direction numbers (1,900 tabulated dimensions).
    JoeKuoD7,
    /// Kuo direction numbers (4,926 tabulated dimensions, alternative primitive polynomials).
    Kuo,
    /// Kuo2 direction numbers (3,947 tabulated dimensions, alternative primitive polynomials).
    Kuo2,
    /// Kuo3 direction numbers (4,587 tabulated dimensions, alternative primitive polynomials).
    Kuo3,
}

impl SobolFamily {
    /// Highest dimension initialized from tabulated direction integers before
    /// falling back to MT19937-generated free odd numerators.
    pub const fn max_tabulated_dimension(self) -> usize {
        match self {
            Self::Unit | Self::JoeKuoD6 => MAX_SOBOL_DIMENSION,
            Self::Jaeckel => 32,
            Self::SobolLevitan => 40,
            Self::SobolLevitanLemieux => 360,
            Self::JoeKuoD5 => 2_000,
            Self::JoeKuoD7 => 1_900,
            Self::Kuo => 4_926,
            Self::Kuo2 => 3_947,
            Self::Kuo3 => 4_587,
        }
    }

    /// Whether QuantLib `SobolRsg` uses `AltPrimitivePolynomials` for dimensions `2..=52`.
    pub const fn uses_alt_primitive_polynomials(self) -> bool {
        matches!(
            self,
            Self::SobolLevitan | Self::SobolLevitanLemieux | Self::Kuo | Self::Kuo2 | Self::Kuo3
        )
    }

    fn packed_stream(self) -> Option<(&'static [u8], usize)> {
        match self {
            Self::SobolLevitan => Some((&PACKED_FAMILIES[0..2_078], 39)),
            Self::SobolLevitanLemieux => Some((&PACKED_FAMILIES[0..2_078], 359)),
            Self::JoeKuoD5 => Some((&PACKED_FAMILIES[2_078..21_642], 1_999)),
            Self::JoeKuoD7 => Some((&PACKED_FAMILIES[21_642..39_893], 1_899)),
            Self::Kuo => Some((&PACKED_FAMILIES[39_893..100_221], 4_925)),
            Self::Kuo2 => Some((&PACKED_FAMILIES[100_221..145_864], 3_946)),
            Self::Kuo3 => Some((&PACKED_FAMILIES[145_864..201_107], 4_586)),
            Self::Unit | Self::Jaeckel | Self::JoeKuoD6 => None,
        }
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            acc: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn read_bits(&mut self, width: usize) -> u32 {
        let w = width as u32;
        if w == 0 {
            return 0;
        }
        while self.nbits < w {
            self.acc |= u64::from(self.bytes[self.pos]) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
        let val = (self.acc & ((1u64 << w) - 1)) as u32;
        self.acc >>= w;
        self.nbits -= w;
        val
    }
}

// Initial numerators for dimensions 2 through 32 (Jäckel, Monte Carlo Methods
// in Finance, §8.3, Table 8.3; see root THIRD_PARTY_NOTICES.md).
const JAECKEL: [&[u32]; 31] = [
    &[1],
    &[1, 1],
    &[1, 3, 7],
    &[1, 1, 5],
    &[1, 3, 1, 1],
    &[1, 1, 3, 7],
    &[1, 3, 3, 9, 9],
    &[1, 3, 7, 7, 21],
    &[1, 1, 5, 11, 27],
    &[1, 1, 7, 3, 29],
    &[1, 3, 7, 13, 3],
    &[1, 3, 5, 1, 15],
    &[1, 1, 1, 9, 23, 37],
    &[1, 1, 3, 13, 11, 7],
    &[1, 3, 3, 5, 19, 33],
    &[1, 1, 7, 13, 25, 5],
    &[1, 1, 1, 3, 13, 39],
    &[1, 3, 5, 11, 7, 11],
    &[1, 3, 1, 7, 3, 23, 79],
    &[1, 3, 1, 15, 17, 63, 13],
    &[1, 3, 3, 3, 25, 17, 115],
    &[1, 3, 7, 9, 31, 29, 17],
    &[1, 1, 3, 15, 29, 15, 41],
    &[1, 3, 1, 9, 5, 21, 119],
    &[1, 1, 5, 5, 1, 27, 33],
    &[1, 1, 3, 1, 23, 13, 75],
    &[1, 1, 7, 7, 19, 25, 105],
    &[1, 3, 5, 5, 21, 9, 7],
    &[1, 1, 1, 15, 5, 49, 59],
    &[1, 3, 5, 15, 17, 19, 21],
    &[1, 1, 7, 11, 13, 29, 3],
];

impl SobolGenerator {
    /// Choose the direction-number family matching QuantLib `SobolRsg::DirectionIntegers`.
    /// `seed` is used only for dimensions exceeding `family.max_tabulated_dimension()`;
    /// zero is rejected there rather than selecting QuantLib's nondeterministic clock seed.
    pub fn try_with_family(
        dimension: usize,
        family: SobolFamily,
        seed: u32,
    ) -> Result<Self, QmcError> {
        if family == SobolFamily::JoeKuoD6 {
            return Self::try_new(dimension);
        }
        if !(1..=MAX_SOBOL_DIMENSION).contains(&dimension) {
            return Err(QmcError::InvalidDimension);
        }
        if dimension > family.max_tabulated_dimension() && seed == 0 {
            return Err(QmcError::InvalidSeed);
        }

        let mut params = match dimension {
            1..=100 => JoeKuoD6::minimal(),
            101..=1000 => JoeKuoD6::standard(),
            _ => JoeKuoD6::extended(),
        };
        if family.uses_alt_primitive_polynomials() {
            for (row, &alt_a) in params
                .dim_params
                .iter_mut()
                .take(dimension - 1)
                .zip(&ALT_PPMT_51)
            {
                row.a = alt_a;
            }
        }

        let mut packed = family
            .packed_stream()
            .map(|(bytes, rows)| (BitReader::new(bytes), rows));
        let mut mt = Mt19937UniformRng::new(u64::from(seed));
        let mut random = std::iter::from_fn(move || Some(mt.next_u32()));
        for (i, row) in params.dim_params.iter_mut().take(dimension - 1).enumerate() {
            match family {
                SobolFamily::Unit => row.m.fill(1),
                SobolFamily::Jaeckel if i < JAECKEL.len() => row.m.copy_from_slice(JAECKEL[i]),
                SobolFamily::JoeKuoD6 => unreachable!(),
                _ => {
                    if let Some((reader, max_rows)) = &mut packed
                        && i < *max_rows
                    {
                        row.m[0] = 1;
                        for (j, slot) in row.m.iter_mut().enumerate().skip(1) {
                            *slot = (reader.read_bits(j) << 1) | 1;
                        }
                    } else {
                        for (j, v) in row.m.iter_mut().enumerate() {
                            // The top j+1 bits of the next midpoint uniform; rejecting
                            // even integers preserves the stream for later dimensions.
                            *v = random
                                .by_ref()
                                .map(|u| u >> (31 - j))
                                .find(|n| n & 1 != 0)
                                .unwrap();
                        }
                    }
                }
            }
        }
        let dir_nums = sobol::Sobol::<u32>::init_direction_vals(dimension, 32, &params)
            .into_iter()
            .map(|v| v.try_into().expect("32 direction numbers per coordinate"))
            .collect();
        Ok(Self {
            dimension,
            index: 0,
            state: vec![0; dimension],
            dir_nums,
        })
    }
}
