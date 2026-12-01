//! Alternative 32-bit Sobol direction numbers; independent of rank ordering.
use crate::ql_burley::mt_words;
use crate::{MAX_SOBOL_DIMENSION, QmcError, SobolGenerator};
use sobol::params::JoeKuoD6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SobolFamily {
    JoeKuoD6,
    Unit,
    /// Jäckel's 32 tabulated dimensions, then deterministic MT-generated odd numerators.
    Jaeckel,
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
    /// Choose the free direction numerators without changing the rank convention.
    /// The seed is used only for Jaeckel dimensions >32; zero is rejected there
    /// rather than selecting the reference library's nondeterministic seed.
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
        if family == SobolFamily::Jaeckel && dimension > JAECKEL.len() + 1 && seed == 0 {
            return Err(QmcError::InvalidSeed);
        }

        // The three families use the same ordered primitive polynomials.
        // Replace only their free numerators, then reuse the D6 recurrence.
        let mut params = match dimension {
            1..=100 => JoeKuoD6::minimal(),
            101..=1000 => JoeKuoD6::standard(),
            _ => JoeKuoD6::extended(),
        };
        let mut random = mt_words(seed);
        for (i, row) in params.dim_params.iter_mut().take(dimension - 1).enumerate() {
            match family {
                SobolFamily::Unit => row.m.fill(1),
                SobolFamily::Jaeckel if i < JAECKEL.len() => row.m.copy_from_slice(JAECKEL[i]),
                SobolFamily::Jaeckel => {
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
                SobolFamily::JoeKuoD6 => unreachable!(),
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
