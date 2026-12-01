//! QuantLib PRNGs (`Mt19937UniformRng`, `Xoshiro256StarStarRng`, `ZigguratGaussianRng`),
//! quasi-random `HaltonSequence` and `FaureSequence`, and Grzelak–Witteveen–Suárez-Taboada–Oosterlee
//! `StochasticCollocationInvCdf`.

use crate::QmcError;
use ql_ad::Real;
use ql_math::{inv_norm_cdf_f64, norm_cdf};
use std::sync::{OnceLock, RwLock};

const MT_N: usize = 624;
const MT_M: usize = 397;
const MT_MATRIX_A: u32 = 0x9908_b0df;
const MT_UPPER_MASK: u32 = 0x8000_0000;
const MT_LOWER_MASK: u32 = 0x7fff_ffff;
const INV_TWO_POW_32: f64 = 1.0 / 4_294_967_296.0;
const INV_TWO_POW_53: f64 = 1.0 / ((1u64 << 53) as f64);

fn primes_prefix(count: usize) -> Vec<u64> {
    static CACHE: OnceLock<RwLock<Vec<u64>>> = OnceLock::new();
    let lock = CACHE
        .get_or_init(|| RwLock::new(vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]));
    {
        let guard = lock.read().expect("prime cache lock poisoned");
        if guard.len() >= count {
            return guard[..count].to_vec();
        }
    }
    let mut guard = lock.write().expect("prime cache lock poisoned");
    while guard.len() < count {
        let mut m = *guard.last().expect("seeded primes");
        loop {
            m += 2;
            let limit = (m as f64).sqrt() as u64;
            let mut is_prime = true;
            for &p in guard.iter().skip(1) {
                if p > limit {
                    break;
                }
                if m.is_multiple_of(p) {
                    is_prime = false;
                    break;
                }
            }
            if is_prime {
                guard.push(m);
                break;
            }
        }
    }
    guard[..count].to_vec()
}

fn smallest_prime_at_least(target: usize) -> usize {
    if target <= 2 {
        return 2;
    }
    let mut idx = 1usize;
    loop {
        let batch = primes_prefix(idx + 16);
        for &p in &batch[idx..] {
            if p as usize >= target {
                return p as usize;
            }
        }
        idx = batch.len();
    }
}

/// Exact 32-bit MT19937 uniform generator on `(0, 1)` matching QuantLib `MersenneTwisterUniformRng`.
///
/// Each floating-point draw is `(next_u32() as f64 + 0.5) / 4294967296.0`, strictly inside `(0, 1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mt19937UniformRng {
    mt: [u32; MT_N],
    mti: usize,
}

impl Mt19937UniformRng {
    /// Fallible constructor matching QuantLib's deterministic nonzero seed contract
    /// (rejects `seed == 0` rather than invoking a clock-based seed generator).
    pub fn try_new(seed: u64) -> Result<Self, QmcError> {
        if seed == 0 {
            return Err(QmcError::InvalidSeed);
        }
        Ok(Self::from_word((seed & 0xffff_ffff) as u32))
    }

    /// Construct from a 64-bit seed (`seed == 0` uses the reference MT19937 default `5489`;
    /// nonzero seeds mask the lower 32 bits identically to QuantLib `MersenneTwisterUniformRng(seed)`).
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            5489
        } else {
            (seed & 0xffff_ffff) as u32
        };
        Self::from_word(s)
    }

    /// Construct from an array of seed words matching `MersenneTwisterUniformRng(const std::vector<unsigned long>&)`.
    pub fn from_seed_slice(seeds: &[u64]) -> Self {
        if seeds.is_empty() {
            return Self::from_word(5489);
        }
        let mut rng = Self::from_word(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        let k_init = MT_N.max(seeds.len());
        for _ in (1..=k_init).rev() {
            let prev = rng.mt[i - 1];
            rng.mt[i] = (rng.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(seeds[j] as u32)
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= MT_N {
                rng.mt[0] = rng.mt[MT_N - 1];
                i = 1;
            }
            if j >= seeds.len() {
                j = 0;
            }
        }
        for _ in (1..MT_N).rev() {
            let prev = rng.mt[i - 1];
            rng.mt[i] = (rng.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= MT_N {
                rng.mt[0] = rng.mt[MT_N - 1];
                i = 1;
            }
        }
        rng.mt[0] = MT_UPPER_MASK;
        rng
    }

    fn from_word(seed: u32) -> Self {
        let mut mt = [0u32; MT_N];
        mt[0] = seed;
        for i in 1..MT_N {
            let prev = mt[i - 1];
            mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, mti: MT_N }
    }

    fn twist(&mut self) {
        for kk in 0..(MT_N - MT_M) {
            let y = (self.mt[kk] & MT_UPPER_MASK) | (self.mt[kk + 1] & MT_LOWER_MASK);
            let mag = if y & 1 != 0 { MT_MATRIX_A } else { 0 };
            self.mt[kk] = self.mt[kk + MT_M] ^ (y >> 1) ^ mag;
        }
        for kk in (MT_N - MT_M)..(MT_N - 1) {
            let y = (self.mt[kk] & MT_UPPER_MASK) | (self.mt[kk + 1] & MT_LOWER_MASK);
            let mag = if y & 1 != 0 { MT_MATRIX_A } else { 0 };
            self.mt[kk] = self.mt[kk + MT_M - MT_N] ^ (y >> 1) ^ mag;
        }
        let y = (self.mt[MT_N - 1] & MT_UPPER_MASK) | (self.mt[0] & MT_LOWER_MASK);
        let mag = if y & 1 != 0 { MT_MATRIX_A } else { 0 };
        self.mt[MT_N - 1] = self.mt[MT_M - 1] ^ (y >> 1) ^ mag;
        self.mti = 0;
    }

    /// Next raw 32-bit unsigned integer (`MersenneTwisterUniformRng::nextInt32()`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.mti >= MT_N {
            self.twist();
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Next midpoint uniform in `(0.0, 1.0)` (`(u32 + 0.5) / 2^32`).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (f64::from(self.next_u32()) + 0.5) * INV_TWO_POW_32
    }

    /// Next standard normal variate via `inv_norm_cdf_f64(self.next_f64())`,
    /// matching QuantLib `PseudoRandom::urng_type` + `InverseCumulativeNormal`.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        inv_norm_cdf_f64(self.next_f64())
    }

    /// Fill `out` with sequential open-interval uniforms in `(0, 1)`.
    pub fn fill_uniform(&mut self, out: &mut [f64]) {
        for slot in out {
            *slot = self.next_f64();
        }
    }

    /// Fill `out` with sequential inverse-CDF standard normal variates.
    pub fn fill_normal(&mut self, out: &mut [f64]) {
        for slot in out {
            *slot = self.next_normal();
        }
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Blackman–Vigna `xoshiro256**` uniform generator matching QuantLib `Xoshiro256StarStarUniformRng`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xoshiro256StarStarRng {
    s: [u64; 4],
}

impl Xoshiro256StarStarRng {
    /// Fallible constructor rejecting `seed == 0` (QuantLib's nondeterministic clock sentinel).
    pub fn try_new(seed: u64) -> Result<Self, QmcError> {
        if seed == 0 {
            return Err(QmcError::InvalidSeed);
        }
        Ok(Self::new(seed))
    }

    /// Seed via `SplitMix64`, matching `Xoshiro256StarStarUniformRng(seed)` for every nonzero `seed`.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let s0 = splitmix64_next(&mut sm);
        let s1 = splitmix64_next(&mut sm);
        let s2 = splitmix64_next(&mut sm);
        let s3 = splitmix64_next(&mut sm);
        Self {
            s: [s0, s1, s2, s3],
        }
    }

    /// Construct from explicit 256-bit state; rejects the degenerate all-zero state.
    pub fn from_state(s0: u64, s1: u64, s2: u64, s3: u64) -> Result<Self, QmcError> {
        if (s0 | s1 | s2 | s3) == 0 {
            return Err(QmcError::InvalidState);
        }
        Ok(Self {
            s: [s0, s1, s2, s3],
        })
    }

    /// Raw 256-bit state words `[s0, s1, s2, s3]`.
    pub fn state(&self) -> [u64; 4] {
        self.s
    }

    /// Next raw 64-bit unsigned integer (`Xoshiro256StarStarUniformRng::nextInt64()`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Next 53-bit midpoint uniform in `(0.0, 1.0)` (`((next_u64() >> 11) + 0.5) / 2^53`),
    /// matching `Xoshiro256StarStarUniformRng::nextReal()`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * INV_TWO_POW_53
    }

    /// Next inverse-CDF standard normal variate.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        inv_norm_cdf_f64(self.next_f64())
    }

    /// Advance the state by $2^{128}$ steps for non-overlapping parallel streams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        self.apply_jump(&JUMP);
    }

    /// Advance the state by $2^{192}$ steps.
    pub fn long_jump(&mut self) {
        const LONG_JUMP: [u64; 4] = [
            0x76e1_5d3e_fefd_cbbf,
            0xc500_4e44_1c52_2fb3,
            0x7771_0069_854e_e241,
            0x3910_9bb0_2acb_e635,
        ];
        self.apply_jump(&LONG_JUMP);
    }

    fn apply_jump(&mut self, poly: &[u64; 4]) {
        let mut acc = [0u64; 4];
        for &word in poly {
            for b in 0..64 {
                if (word >> b) & 1 != 0 {
                    for k in 0..4 {
                        acc[k] ^= self.s[k];
                    }
                }
                let _ = self.next_u64();
            }
        }
        self.s = acc;
    }
}

/// Uniform source interface required by [`ZigguratGaussianRng`], matching QuantLib's
/// `nextInt64()` + `nextReal()` RNG concept.
pub trait UniformU64Source {
    /// Draw a 64-bit unsigned integer on `[0, u64::MAX]`.
    fn next_u64(&mut self) -> u64;
    /// Draw an open-interval uniform real in `(0.0, 1.0)`.
    fn next_f64(&mut self) -> f64;
}

impl UniformU64Source for Xoshiro256StarStarRng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        Self::next_u64(self)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        Self::next_f64(self)
    }
}

impl UniformU64Source for Mt19937UniformRng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let hi = u64::from(self.next_u32());
        let lo = u64::from(self.next_u32());
        (hi << 32) | lo
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        Self::next_f64(self)
    }
}

#[allow(clippy::excessive_precision)]
const ZIGGURAT_NORM_R: f64 = 3.654152885361008796;

#[allow(clippy::excessive_precision)]
const ZIGGURAT_NORM_X: [f64; 257] = [
    3.910757959537090045,
    3.654152885361008796,
    3.449278298560964462,
    3.320244733839166074,
    3.224575052047029100,
    3.147889289517149969,
    3.083526132001233044,
    3.027837791768635434,
    2.978603279880844834,
    2.934366867207854224,
    2.894121053612348060,
    2.857138730872132548,
    2.822877396825325125,
    2.790921174000785765,
    2.760944005278822555,
    2.732685359042827056,
    2.705933656121858100,
    2.680514643284522158,
    2.656283037575502437,
    2.633116393630324570,
    2.610910518487548515,
    2.589575986706995181,
    2.569035452680536569,
    2.549221550323460761,
    2.530075232158516929,
    2.511544441625342294,
    2.493583041269680667,
    2.476149939669143318,
    2.459208374333311298,
    2.442725318198956774,
    2.426670984935725972,
    2.411018413899685520,
    2.395743119780480601,
    2.380822795170626005,
    2.366237056715818632,
    2.351967227377659952,
    2.337996148795031370,
    2.324308018869623016,
    2.310888250599850036,
    2.297723348901329565,
    2.284800802722946056,
    2.272108990226823888,
    2.259637095172217780,
    2.247375032945807760,
    2.235313384928327984,
    2.223443340090905718,
    2.211756642882544366,
    2.200245546609647995,
    2.188902771624720689,
    2.177721467738641614,
    2.166695180352645966,
    2.155817819875063268,
    2.145083634046203613,
    2.134487182844320152,
    2.124023315687815661,
    2.113687150684933957,
    2.103474055713146829,
    2.093379631137050279,
    2.083399693996551783,
    2.073530263516978778,
    2.063767547809956415,
    2.054107931648864849,
    2.044547965215732788,
    2.035084353727808715,
    2.025713947862032960,
    2.016433734904371722,
    2.007240830558684852,
    1.998132471356564244,
    1.989106007615571325,
    1.980158896898598364,
    1.971288697931769640,
    1.962493064942461896,
    1.953769742382734043,
    1.945116560006753925,
    1.936531428273758904,
    1.928012334050718257,
    1.919557336591228847,
    1.911164563769282232,
    1.902832208548446369,
    1.894558525668710081,
    1.886341828534776388,
    1.878180486290977669,
    1.870072921069236838,
    1.862017605397632281,
    1.854013059758148119,
    1.846057850283119750,
    1.838150586580728607,
    1.830289919680666566,
    1.822474540091783224,
    1.814703175964167636,
    1.806974591348693426,
    1.799287584547580199,
    1.791640986550010028,
    1.784033659547276329,
    1.776464495522344977,
    1.768932414909077933,
    1.761436365316706665,
    1.753975320315455111,
    1.746548278279492994,
    1.739154261283669012,
    1.731792314050707216,
    1.724461502945775715,
    1.717160915015540690,
    1.709889657069006086,
    1.702646854797613907,
    1.695431651932238548,
    1.688243209434858727,
    1.681080704722823338,
    1.673943330923760353,
    1.666830296159286684,
    1.659740822855789499,
    1.652674147080648526,
    1.645629517902360339,
    1.638606196773111146,
    1.631603456932422036,
    1.624620582830568427,
    1.617656869570534228,
    1.610711622367333673,
    1.603784156023583041,
    1.596873794420261339,
    1.589979870021648534,
    1.583101723393471438,
    1.576238702733332886,
    1.569390163412534456,
    1.562555467528439657,
    1.555733983466554893,
    1.548925085471535512,
    1.542128153226347553,
    1.535342571438843118,
    1.528567729435024614,
    1.521803020758293101,
    1.515047842773992404,
    1.508301596278571965,
    1.501563685112706548,
    1.494833515777718391,
    1.488110497054654369,
    1.481394039625375747,
    1.474683555695025516,
    1.467978458615230908,
    1.461278162507407830,
    1.454582081885523293,
    1.447889631277669675,
    1.441200224845798017,
    1.434513276002946425,
    1.427828197027290358,
    1.421144398672323117,
    1.414461289772464658,
    1.407778276843371534,
    1.401094763676202559,
    1.394410150925071257,
    1.387723835686884621,
    1.381035211072741964,
    1.374343665770030531,
    1.367648583594317957,
    1.360949343030101844,
    1.354245316759430606,
    1.347535871177359290,
    1.340820365893152122,
    1.334098153216083604,
    1.327368577624624679,
    1.320630975217730096,
    1.313884673146868964,
    1.307128989027353860,
    1.300363230327433728,
    1.293586693733517645,
    1.286798664489786415,
    1.279998415710333237,
    1.273185207661843732,
    1.266358287014688333,
    1.259516886060144225,
    1.252660221891297887,
    1.245787495544997903,
    1.238897891102027415,
    1.231990574742445110,
    1.225064693752808020,
    1.218119375481726552,
    1.211153726239911244,
    1.204166830140560140,
    1.197157747875585931,
    1.190125515422801650,
    1.183069142678760732,
    1.175987612011489825,
    1.168879876726833800,
    1.161744859441574240,
    1.154581450355851802,
    1.147388505416733873,
    1.140164844363995789,
    1.132909248648336975,
    1.125620459211294389,
    1.118297174115062909,
    1.110938046009249502,
    1.103541679420268151,
    1.096106627847603487,
    1.088631390649514197,
    1.081114409698889389,
    1.073554065787871714,
    1.065948674757506653,
    1.058296483326006454,
    1.050595664586207123,
    1.042844313139370538,
    1.035040439828605274,
    1.027181966030751292,
    1.019266717460529215,
    1.011292417434978441,
    1.003256679539591412,
    0.995156999629943084,
    0.986990747093846266,
    0.978755155288937750,
    0.970447311058864615,
    0.962064143217605250,
    0.953602409875572654,
    0.945058684462571130,
    0.936429340280896860,
    0.927710533396234771,
    0.918898183643734989,
    0.909987953490768997,
    0.900975224455174528,
    0.891855070726792376,
    0.882622229578910122,
    0.873271068082494550,
    0.863795545546826915,
    0.854189171001560554,
    0.844444954902423661,
    0.834555354079518752,
    0.824512208745288633,
    0.814306670128064347,
    0.803929116982664893,
    0.793369058833152785,
    0.782615023299588763,
    0.771654424216739354,
    0.760473406422083165,
    0.749056662009581653,
    0.737387211425838629,
    0.725446140901303549,
    0.713212285182022732,
    0.700661841097584448,
    0.687767892786257717,
    0.674499822827436479,
    0.660822574234205984,
    0.646695714884388928,
    0.632072236375024632,
    0.616896989996235545,
    0.601104617743940417,
    0.584616766093722262,
    0.567338257040473026,
    0.549151702313026790,
    0.529909720646495108,
    0.509423329585933393,
    0.487443966121754335,
    0.463634336771763245,
    0.437518402186662658,
    0.408389134588000746,
    0.375121332850465727,
    0.335737519180459465,
    0.286174591747260509,
    0.215241895913273806,
    0.0,
];

#[allow(clippy::excessive_precision)]
const ZIGGURAT_NORM_F: [f64; 257] = [
    0.000477467764586655,
    0.001260285930498598,
    0.002609072746106363,
    0.004037972593371872,
    0.005522403299264754,
    0.007050875471392110,
    0.008616582769422917,
    0.010214971439731100,
    0.011842757857943104,
    0.013497450601780807,
    0.015177088307982072,
    0.016880083152595839,
    0.018605121275783350,
    0.020351096230109354,
    0.022117062707379922,
    0.023902203305873237,
    0.025705804008632656,
    0.027527235669693315,
    0.029365939758230111,
    0.031221417192023690,
    0.033093219458688698,
    0.034980941461833073,
    0.036884215688691151,
    0.038802707404656918,
    0.040736110656078753,
    0.042684144916619378,
    0.044646552251446536,
    0.046623094902089664,
    0.048613553216035145,
    0.050617723861121788,
    0.052635418276973649,
    0.054666461325077916,
    0.056710690106399467,
    0.058767952921137984,
    0.060838108349751806,
    0.062921024437977854,
    0.065016577971470438,
    0.067124653828023989,
    0.069245144397250269,
    0.071377949059141965,
    0.073522973714240991,
    0.075680130359194964,
    0.077849336702372207,
    0.080030515814947509,
    0.082223595813495684,
    0.084428509570654661,
    0.086645194450867782,
    0.088873592068594229,
    0.091113648066700734,
    0.093365311913026619,
    0.095628536713353335,
    0.097903279039215627,
    0.100189498769172020,
    0.102487158942306270,
    0.104796225622867056,
    0.107116667775072880,
    0.109448457147210021,
    0.111791568164245583,
    0.114145977828255210,
    0.116511665626037014,
    0.118888613443345698,
    0.121276805485235437,
    0.123676228202051403,
    0.126086870220650349,
    0.128508722280473636,
    0.130941777174128166,
    0.133386029692162844,
    0.135841476571757352,
    0.138308116449064322,
    0.140785949814968309,
    0.143274978974047118,
    0.145775208006537926,
    0.148286642733128721,
    0.150809290682410169,
    0.153343161060837674,
    0.155888264725064563,
    0.158444614156520225,
    0.161012223438117663,
    0.163591108232982951,
    0.166181285765110071,
    0.168782774801850333,
    0.171395595638155623,
    0.174019770082499359,
    0.176655321444406654,
    0.179302274523530397,
    0.181960655600216487,
    0.184630492427504539,
    0.187311814224516926,
    0.190004651671193070,
    0.192709036904328807,
    0.195425003514885592,
    0.198152586546538112,
    0.200891822495431333,
    0.203642749311121501,
    0.206405406398679298,
    0.209179834621935651,
    0.211966076307852941,
    0.214764175252008499,
    0.217574176725178370,
    0.220396127481011589,
    0.223230075764789593,
    0.226076071323264877,
    0.228934165415577484,
    0.231804410825248525,
    0.234686861873252689,
    0.237581574432173676,
    0.240488605941449107,
    0.243408015423711988,
    0.246339863502238771,
    0.249284212419516704,
    0.252241126056943765,
    0.255210669955677150,
    0.258192911338648023,
    0.261187919133763713,
    0.264195763998317568,
    0.267216518344631837,
    0.270250256366959984,
    0.273297054069675804,
    0.276356989296781264,
    0.279430141762765316,
    0.282516593084849388,
    0.285616426816658109,
    0.288729728483353931,
    0.291856585618280984,
    0.294997087801162572,
    0.298151326697901342,
    0.301319396102034120,
    0.304501391977896274,
    0.307697412505553769,
    0.310907558127563710,
    0.314131931597630143,
    0.317370638031222396,
    0.320623784958230129,
    0.323891482377732021,
    0.327173842814958593,
    0.330470981380537099,
    0.333783015832108509,
    0.337110066638412809,
    0.340452257045945450,
    0.343809713148291340,
    0.347182563958251478,
    0.350570941482881204,
    0.353974980801569250,
    0.357394820147290515,
    0.360830600991175754,
    0.364282468130549597,
    0.367750569780596226,
    0.371235057669821344,
    0.374736087139491414,
    0.378253817247238111,
    0.381788410875031348,
    0.385340034841733958,
    0.388908860020464597,
    0.392495061461010764,
    0.396098818517547080,
    0.399720314981931668,
    0.403359739222868885,
    0.407017284331247953,
    0.410693148271983222,
    0.414387534042706784,
    0.418100649839684591,
    0.421832709231353298,
    0.425583931339900579,
    0.429354541031341519,
    0.433144769114574058,
    0.436954852549929273,
    0.440785034667769915,
    0.444635565397727750,
    0.448506701509214067,
    0.452398706863882505,
    0.456311852680773566,
    0.460246417814923481,
    0.464202689050278838,
    0.468180961407822172,
    0.472181538469883255,
    0.476204732721683788,
    0.480250865911249714,
    0.484320269428911598,
    0.488413284707712059,
    0.492530263646148658,
    0.496671569054796314,
    0.500837575128482149,
    0.505028667945828791,
    0.509245245998136142,
    0.513487720749743026,
    0.517756517232200619,
    0.522052074674794864,
    0.526374847174186700,
    0.530725304406193921,
    0.535103932383019565,
    0.539511234259544614,
    0.543947731192649941,
    0.548413963257921133,
    0.552910490428519918,
    0.557437893621486324,
    0.561996775817277916,
    0.566587763258951771,
    0.571211506738074970,
    0.575868682975210544,
    0.580559996103683473,
    0.585286179266300333,
    0.590047996335791969,
    0.594846243770991268,
    0.599681752622167719,
    0.604555390700549533,
    0.609468064928895381,
    0.614420723892076803,
    0.619414360609039205,
    0.624450015550274240,
    0.629528779928128279,
    0.634651799290960050,
    0.639820277456438991,
    0.645035480824251883,
    0.650298743114294586,
    0.655611470583224665,
    0.660975147780241357,
    0.666391343912380640,
    0.671861719900766374,
    0.677388036222513090,
    0.682972161648791376,
    0.688616083008527058,
    0.694321916130032579,
    0.700091918140490099,
    0.705928501336797409,
    0.711834248882358467,
    0.717811932634901395,
    0.723864533472881599,
    0.729995264565802437,
    0.736207598131266683,
    0.742505296344636245,
    0.748892447223726720,
    0.755373506511754500,
    0.761953346841546475,
    0.768637315803334831,
    0.775431304986138326,
    0.782341832659861902,
    0.789376143571198563,
    0.796542330428254619,
    0.803849483176389490,
    0.811307874318219935,
    0.818929191609414797,
    0.826726833952094231,
    0.834716292992930375,
    0.842915653118441077,
    0.851346258465123684,
    0.860033621203008636,
    0.869008688043793165,
    0.878309655816146839,
    0.887984660763399880,
    0.898095921906304051,
    0.908726440060562912,
    0.919991505048360247,
    0.932060075968990209,
    0.945198953453078028,
    0.959879091812415930,
    0.977101701282731328,
    1.0,
];

/// Marsaglia–Tsang / Doornik Ziggurat normal variate generator matching QuantLib `ZigguratGaussianRng`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZigguratGaussianRng<R = Xoshiro256StarStarRng> {
    rng: R,
}

impl ZigguratGaussianRng<Xoshiro256StarStarRng> {
    /// Fallible constructor rejecting `seed == 0`.
    pub fn try_new(seed: u64) -> Result<Self, QmcError> {
        Ok(Self {
            rng: Xoshiro256StarStarRng::try_new(seed)?,
        })
    }

    /// Construct backed by `Xoshiro256StarStarRng::new(seed)`.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Xoshiro256StarStarRng::new(seed),
        }
    }
}

impl<R: UniformU64Source> ZigguratGaussianRng<R> {
    /// Wrap any uniform 64-bit source implementing [`UniformU64Source`].
    pub fn from_rng(rng: R) -> Self {
        Self { rng }
    }

    /// Borrow the underlying uniform RNG.
    pub fn inner(&self) -> &R {
        &self.rng
    }

    /// Mutably borrow the underlying uniform RNG.
    pub fn inner_mut(&mut self) -> &mut R {
        &mut self.rng
    }

    #[inline]
    fn zero_case(&mut self, u: f64) -> f64 {
        loop {
            let x = self.rng.next_f64().ln() / ZIGGURAT_NORM_R;
            let y = self.rng.next_f64().ln();
            if -2.0 * y >= x * x {
                return if u < 0.0 {
                    x - ZIGGURAT_NORM_R
                } else {
                    ZIGGURAT_NORM_R - x
                };
            }
        }
    }

    /// Draw a standard normal $\mathcal{N}(0, 1)$ variate (`ZigguratGaussianRng::nextReal()`).
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        loop {
            let r64 = self.rng.next_u64();
            let u = 2.0 * ((r64 >> 11) as f64 + 0.5) * INV_TWO_POW_53 - 1.0;
            let i = (r64 & 0xff) as usize;
            let x = u * ZIGGURAT_NORM_X[i];
            if x.abs() < ZIGGURAT_NORM_X[i + 1] {
                return x;
            }
            if i == 0 {
                return self.zero_case(u);
            }
            let fi = ZIGGURAT_NORM_F[i];
            let fi1 = ZIGGURAT_NORM_F[i + 1];
            let w = self.rng.next_f64();
            if fi1 + (fi - fi1) * w < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    /// Alias for [`Self::next_normal`].
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.next_normal()
    }

    /// Fill `out` with standard normal variates.
    pub fn fill_normal(&mut self, out: &mut [f64]) {
        for slot in out {
            *slot = self.next_normal();
        }
    }
}

#[inline]
fn radical_inverse(mut k: u64, base: u64) -> f64 {
    let b_f = base as f64;
    let mut h = 0.0;
    let mut f = 1.0;
    while k != 0 {
        f /= b_f;
        h += ((k % base) as f64) * f;
        k /= base;
    }
    h
}

/// Halton radical-inverse low-discrepancy sequence generator matching QuantLib `HaltonRsg`.
#[derive(Clone, Debug, PartialEq)]
pub struct HaltonSequence {
    dimension: usize,
    bases: Vec<u64>,
    starts: Vec<u64>,
    shifts: Vec<f64>,
    counter: u64,
}

impl HaltonSequence {
    /// Unshifted deterministic Halton sequence starting at counter `0` (first draw evaluates rank `1`),
    /// matching `HaltonRsg(dimension, 0, false, false)`.
    pub fn try_new(dimension: usize) -> Result<Self, QmcError> {
        Self::try_with_options(dimension, 0, false, false)
    }

    /// Infallible constructor for a positive dimension (`random_start = false`, `random_shift = false`).
    pub fn new(dimension: usize) -> Self {
        Self::try_new(dimension).expect("Halton dimension must be > 0")
    }

    /// Construct with optional MT19937-initialized coordinate starts and/or Cranley–Patterson shifts,
    /// matching QuantLib `HaltonRsg(dimensionality, seed, randomStart, randomShift)`.
    ///
    /// When `random_start || random_shift`, `seed == 0` is rejected with [`QmcError::InvalidSeed`].
    pub fn try_with_options(
        dimension: usize,
        seed: u64,
        random_start: bool,
        random_shift: bool,
    ) -> Result<Self, QmcError> {
        if dimension == 0 {
            return Err(QmcError::InvalidDimension);
        }
        let bases = primes_prefix(dimension);
        let mut starts = vec![0u64; dimension];
        let mut shifts = vec![0.0; dimension];
        if random_start || random_shift {
            let mut rng = Mt19937UniformRng::try_new(seed)?;
            if random_start {
                for s in &mut starts {
                    *s = u64::from(rng.next_u32());
                }
            }
            if random_shift {
                for sh in &mut shifts {
                    *sh = rng.next_f64();
                }
            }
        }
        Ok(Self {
            dimension,
            bases,
            starts,
            shifts,
            counter: 0,
        })
    }

    /// Construct with explicit per-coordinate start offsets and Cranley–Patterson modulo-1 shifts.
    pub fn try_with_shifts(
        dimension: usize,
        starts: Vec<u64>,
        shifts: Vec<f64>,
    ) -> Result<Self, QmcError> {
        if dimension == 0 {
            return Err(QmcError::InvalidDimension);
        }
        if starts.len() != dimension || shifts.len() != dimension {
            return Err(QmcError::BufferLength);
        }
        if shifts.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(QmcError::InvalidState);
        }
        Ok(Self {
            dimension,
            bases: primes_prefix(dimension),
            starts,
            shifts,
            counter: 0,
        })
    }

    /// Sequence dimensionality.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of points drawn so far (`sequenceCounter_`).
    pub fn index(&self) -> u64 {
        self.counter
    }

    /// Prime bases `p_0, ..., p_{d-1}` used by each coordinate.
    pub fn bases(&self) -> &[u64] {
        &self.bases
    }

    /// Reset or position the sequence counter so the next draw uses `rank + 1`.
    pub fn seek(&mut self, rank: u64) {
        self.counter = rank;
    }

    /// Compute the 1-based rank point without mutating the sequential counter.
    pub fn point_at(&self, rank_1based: u64, out: &mut [f64]) -> Result<(), QmcError> {
        if out.len() != self.dimension {
            return Err(QmcError::BufferLength);
        }
        if rank_1based == 0 {
            return Err(QmcError::InvalidState);
        }
        for i in 0..self.dimension {
            let k = rank_1based.wrapping_add(self.starts[i]);
            let mut val = radical_inverse(k, self.bases[i]) + self.shifts[i];
            val -= (val as i64) as f64;
            out[i] = val;
        }
        Ok(())
    }

    /// Advance the counter and write the next low-discrepancy point in `[0, 1)`.
    pub fn try_next_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        if out.len() != self.dimension {
            return Err(QmcError::BufferLength);
        }
        if self.counter == u64::MAX {
            return Err(QmcError::Exhausted);
        }
        let next_rank = self.counter + 1;
        self.point_at(next_rank, out)?;
        self.counter = next_rank;
        Ok(())
    }

    /// Infallible sequential draw.
    pub fn next_point(&mut self, out: &mut [f64]) {
        self.try_next_point(out)
            .expect("valid Halton buffer and non-exhausted counter");
    }

    /// Draw the next point and map interior coordinates through `inv_norm_cdf_f64`.
    pub fn try_next_normal_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        self.try_next_point(out)?;
        for x in out {
            *x = inv_norm_cdf_f64((*x).clamp(1e-16, 1.0 - 1e-16));
        }
        Ok(())
    }
}

/// Faure prime-base Pascal-matrix / $b$-ary Gray low-discrepancy sequence matching QuantLib `FaureRsg`.
#[derive(Clone, Debug, PartialEq)]
pub struct FaureSequence {
    dimension: usize,
    base: usize,
    mbit: usize,
    pow_base: Vec<Vec<i64>>,
    add_one: Vec<usize>,
    pascal_3d: Vec<Vec<Vec<usize>>>,
    normalization_factor: f64,
    bary: Vec<usize>,
    gray: Vec<Vec<usize>>,
    integer_sequence: Vec<i64>,
    counter: u64,
}

impl FaureSequence {
    /// Construct a `dimension`-dimensional Faure generator with prime base $b = \min\{p \text{ prime} : p \ge d\}$.
    pub fn try_new(dimension: usize) -> Result<Self, QmcError> {
        if dimension == 0 {
            return Err(QmcError::InvalidDimension);
        }
        let base = smallest_prime_at_least(dimension);
        let mbit = ((i64::MAX as f64).ln() / (base as f64).ln()) as usize;
        if mbit == 0 {
            return Err(QmcError::InvalidDimension);
        }

        let mut pow_base = vec![vec![0i64; 2 * base - 1]; mbit];
        pow_base[mbit - 1][base] = 1;
        for i2 in (0..(mbit - 1)).rev() {
            pow_base[i2][base] = pow_base[i2 + 1][base].wrapping_mul(base as i64);
        }
        for row in pow_base.iter_mut().take(mbit) {
            let step = row[base];
            for j1 in (base + 1)..(2 * base - 1) {
                row[j1] = row[j1 - 1].wrapping_add(step);
            }
            for j2 in (0..base).rev() {
                row[j2] = row[j2 + 1].wrapping_sub(step);
            }
        }

        let add_one = (0..base).map(|j| (j + 1) % base).collect::<Vec<_>>();

        let mut pascal_3d = Vec::with_capacity(mbit);
        for k in 0..mbit {
            let mut mm = vec![vec![0usize; k + 1]; dimension + 1];
            mm[0][k] = 1;
            mm[1][0] = 1;
            mm[1][k] = 1;
            pascal_3d.push(mm);
        }
        for k in 2..mbit {
            for i in 1..k {
                let p1 = pascal_3d[k - 1][1][i - 1];
                let p2 = pascal_3d[k - 1][1][i];
                pascal_3d[k][1][i] = (p1 + p2) % base;
            }
        }
        let mut fact = 1usize;
        for j in 2..dimension {
            for kk in (0..mbit).rev() {
                let diag = mbit - kk - 1;
                if diag == 0 {
                    fact = 1;
                } else {
                    fact = (fact * j) % base;
                }
                for ii in 0..=kk {
                    pascal_3d[diag + ii][j][ii] = (fact * pascal_3d[diag + ii][1][ii]) % base;
                }
            }
        }

        let normalization_factor = (base as f64) * (pow_base[0][base] as f64);

        Ok(Self {
            dimension,
            base,
            mbit,
            pow_base,
            add_one,
            pascal_3d,
            normalization_factor,
            bary: vec![0usize; mbit + 1],
            gray: vec![vec![0usize; mbit + 1]; dimension],
            integer_sequence: vec![0i64; dimension],
            counter: 0,
        })
    }

    /// Infallible constructor for a positive dimension.
    pub fn new(dimension: usize) -> Self {
        Self::try_new(dimension).expect("Faure dimension must be > 0")
    }

    /// Sequence dimensionality.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Prime base $b \ge d$.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Number of points drawn so far.
    pub fn index(&self) -> u64 {
        self.counter
    }

    fn advance(&mut self) -> Result<(), QmcError> {
        let mut bit = 0usize;
        self.bary[bit] = self.add_one[self.bary[bit]];
        while self.bary[bit] == 0 {
            bit += 1;
            if bit == self.mbit {
                return Err(QmcError::Exhausted);
            }
            self.bary[bit] = self.add_one[self.bary[bit]];
        }
        for i in 0..self.dimension {
            for j in 0..=bit {
                let tmp = self.gray[i][j];
                let g1 = (self.pascal_3d[bit][i][j] + tmp) % self.base;
                self.gray[i][j] = g1;
                let g2 = self.base - 1 + g1 - tmp;
                self.integer_sequence[i] =
                    self.integer_sequence[i].wrapping_add(self.pow_base[j][g2]);
            }
        }
        self.counter += 1;
        Ok(())
    }

    /// Draw the next raw base-$b$ integer sequence (`FaureRsg::nextIntSequence()`).
    pub fn try_next_int_sequence(&mut self, out: &mut [i64]) -> Result<(), QmcError> {
        if out.len() != self.dimension {
            return Err(QmcError::BufferLength);
        }
        self.advance()?;
        out.copy_from_slice(&self.integer_sequence);
        Ok(())
    }

    /// Draw the next normalized coordinate vector in `(0, 1)` (`FaureRsg::nextSequence()`).
    pub fn try_next_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        if out.len() != self.dimension {
            return Err(QmcError::BufferLength);
        }
        self.advance()?;
        for (slot, &v) in out.iter_mut().zip(&self.integer_sequence) {
            *slot = (v as f64) / self.normalization_factor;
        }
        Ok(())
    }

    /// Infallible sequential draw.
    pub fn next_point(&mut self, out: &mut [f64]) {
        self.try_next_point(out)
            .expect("valid Faure buffer and non-exhausted sequence");
    }

    /// Draw the next point and map coordinates through `inv_norm_cdf_f64`.
    pub fn try_next_normal_point(&mut self, out: &mut [f64]) -> Result<(), QmcError> {
        self.try_next_point(out)?;
        for x in out {
            *x = inv_norm_cdf_f64(*x);
        }
        Ok(())
    }
}

/// Interpolation mode on Gauss–Hermite collocation abscissas for [`StochasticCollocationInvCdf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollocationInterpKind {
    /// Berrut–Trefethen barycentric Lagrange polynomial interpolation matching QuantLib `StochasticCollocationInvCDF`.
    BarycentricLagrange,
    /// Shape-preserving Fritsch–Carlson monotonic cubic Hermite interpolation with linear tail extrapolation.
    MonotonicCubic,
}

/// Probabilists' Gauss–Hermite quadrature nodes $x_0 < \dots < x_{n-1}$ (`M_SQRT2 * GaussHermiteIntegration(n).x()`)
/// and normalized standard-normal weights $\tilde{w}_i$ summing to `1.0`, computed via Wilkinson-shifted
/// symmetric tridiagonal QR (`TqrEigenDecomposition`).
fn probabilist_gauss_hermite(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![0.0], vec![1.0]);
    }
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    for (i, slot) in e.iter_mut().enumerate().skip(1) {
        *slot = (i as f64).sqrt();
    }
    let mut ev0 = vec![0.0; n];
    ev0[0] = 1.0;

    let off_diag_zero = |k: usize, d: &[f64], e: &[f64]| -> bool {
        let scale = d[k - 1].abs() + d[k].abs();
        scale == scale + e[k].abs()
    };

    for k in (1..n).rev() {
        while !off_diag_zero(k, &d, &e) {
            let mut l = k;
            loop {
                l -= 1;
                if l == 0 || off_diag_zero(l, &d, &e) {
                    break;
                }
            }

            let mut q = d[l];
            let t1 = (0.25 * (d[k] * d[k] + d[k - 1] * d[k - 1]) - 0.5 * d[k - 1] * d[k]
                + e[k] * e[k])
                .sqrt();
            let t2 = 0.5 * (d[k] + d[k - 1]);
            let lambda = if (t2 + t1 - d[k]).abs() < (t2 - t1 - d[k]).abs() {
                t2 + t1
            } else {
                t2 - t1
            };
            q -= if k == n - 1 { 1.25 } else { 1.0 } * lambda;

            let mut sine = 1.0;
            let mut cosine = 1.0;
            let mut u = 0.0;
            let mut recover_underflow = false;
            for i in (l + 1)..=k {
                let h = cosine * e[i];
                let p = sine * e[i];
                e[i - 1] = p.hypot(q);
                if e[i - 1] != 0.0 {
                    sine = p / e[i - 1];
                    cosine = q / e[i - 1];
                    let g = d[i - 1] - u;
                    let t = (d[i] - g) * sine + 2.0 * cosine * h;
                    u = sine * t;
                    d[i - 1] = g + u;
                    q = cosine * t - h;
                    let tmp = ev0[i - 1];
                    ev0[i - 1] = sine * ev0[i] + cosine * tmp;
                    ev0[i] = cosine * ev0[i] - sine * tmp;
                } else {
                    d[i - 1] -= u;
                    e[l] = 0.0;
                    recover_underflow = true;
                    break;
                }
            }
            if !recover_underflow {
                d[k] -= u;
                e[k] = q;
                e[l] = 0.0;
            }
        }
    }

    let mut pairs: Vec<(f64, f64)> = d.into_iter().zip(ev0).map(|(x, v0)| (x, v0 * v0)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Symmetrize opposite nodes and normalize probability weights for exact odd-moment cancellation.
    for i in 0..(n / 2) {
        let j = n - 1 - i;
        let sym_x = 0.5 * (pairs[j].0 - pairs[i].0);
        let sym_w = 0.5 * (pairs[i].1 + pairs[j].1);
        pairs[i] = (-sym_x, sym_w);
        pairs[j] = (sym_x, sym_w);
    }
    if n % 2 == 1 {
        pairs[n / 2].0 = 0.0;
    }
    let w_sum: f64 = pairs.iter().map(|p| p.1).sum();
    let mut xs = Vec::with_capacity(n);
    let mut ws = Vec::with_capacity(n);
    for (x, w) in pairs {
        xs.push(x);
        ws.push(w / w_sum);
    }
    (xs, ws)
}

fn compute_barycentric_weights(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    let span = x[n - 1] - x[0];
    let c_m1 = if span > 0.0 { 4.0 / span } else { 1.0 };
    let mut lambda = vec![1.0; n];
    for i in 0..n {
        let xi = x[i];
        // Accumulate log-magnitude + sign so high collocation orders (e.g., n = 50+)
        // never overflow or underflow intermediate products.
        let mut log_mag = 0.0;
        let mut sign = 1.0;
        for (j, &xj) in x.iter().enumerate() {
            if i != j {
                let diff = c_m1 * (xi - xj);
                if diff < 0.0 {
                    sign = -sign;
                }
                log_mag += diff.abs().ln();
            }
        }
        lambda[i] = sign * (-log_mag).exp();
    }
    lambda
}

fn compute_fritsch_carlson_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n <= 1 {
        return vec![0.0; n];
    }
    if n == 2 {
        let s = (y[1] - y[0]) / (x[1] - x[0]);
        return vec![s, s];
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for k in 0..(n - 1) {
        let hk = x[k + 1] - x[k];
        h.push(hk);
        delta.push((y[k + 1] - y[k]) / hk);
    }
    let mut m = vec![0.0; n];
    for k in 1..(n - 1) {
        if delta[k - 1] * delta[k] > 0.0 {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        }
    }
    let end_slope = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
        let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if s * d0 <= 0.0 {
            s = 0.0;
        } else if d0 * d1 <= 0.0 && s.abs() > 3.0 * d0.abs() {
            s = 3.0 * d0;
        }
        s
    };
    m[0] = end_slope(h[0], h[1], delta[0], delta[1]);
    m[n - 1] = end_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
    m
}

/// Grzelak–Witteveen–Suárez-Taboada–Oosterlee Stochastic Collocation Monte Carlo (SCMC)
/// inverse-CDF sampler matching QuantLib `StochasticCollocationInvCDF`.
///
/// Evaluates the target quantile function $F^{-1}(\Phi(x_i / \sigma))$ only once at Construction
/// on $n$ Gauss–Hermite collocation nodes, then maps any standard normal variate
/// $Z \sim \mathcal{N}(0, 1) \mapsto Y = g(Z)$ via $O(n)$ barycentric Lagrange or monotonic
/// cubic polynomial evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticCollocationInvCdf {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    values: Vec<f64>,
    bary_weights: Vec<f64>,
    mono_slopes: Vec<f64>,
    sigma: f64,
    interp_kind: CollocationInterpKind,
}

impl StochasticCollocationInvCdf {
    /// Fallible constructor with default scaling (`sigma = 1.0`) and barycentric Lagrange interpolation.
    pub fn try_new<F>(inv_cdf: F, lagrange_order: usize) -> Result<Self, QmcError>
    where
        F: FnMut(f64) -> f64,
    {
        Self::try_with_interp(
            inv_cdf,
            lagrange_order,
            None,
            None,
            CollocationInterpKind::BarycentricLagrange,
        )
    }

    /// Infallible constructor with default scaling (`sigma = 1.0`) and barycentric Lagrange interpolation.
    pub fn new<F>(inv_cdf: F, lagrange_order: usize) -> Self
    where
        F: FnMut(f64) -> f64,
    {
        Self::try_new(inv_cdf, lagrange_order)
            .expect("valid StochasticCollocationInvCdf order and finite quantiles")
    }

    /// Construct with optional QuantLib tail probability bounds `p_max` / `p_min`
    /// (`StochasticCollocationInvCDF(invCDF, lagrangeOrder, pMax, pMin)`).
    pub fn try_with_tail_bounds<F>(
        inv_cdf: F,
        lagrange_order: usize,
        p_max: Option<f64>,
        p_min: Option<f64>,
    ) -> Result<Self, QmcError>
    where
        F: FnMut(f64) -> f64,
    {
        Self::try_with_interp(
            inv_cdf,
            lagrange_order,
            p_max,
            p_min,
            CollocationInterpKind::BarycentricLagrange,
        )
    }

    /// Construct with explicit tail probability scaling and interpolation mode (`BarycentricLagrange` or `MonotonicCubic`).
    pub fn try_with_interp<F>(
        mut inv_cdf: F,
        lagrange_order: usize,
        p_max: Option<f64>,
        p_min: Option<f64>,
        interp_kind: CollocationInterpKind,
    ) -> Result<Self, QmcError>
    where
        F: FnMut(f64) -> f64,
    {
        if lagrange_order < 2 {
            return Err(QmcError::InvalidDimension);
        }
        let (nodes, weights) = probabilist_gauss_hermite(lagrange_order);
        let sigma = if let Some(pm) = p_max {
            if !(0.5..1.0).contains(&pm) || pm == 0.5 {
                return Err(QmcError::InvalidState);
            }
            nodes[lagrange_order - 1] / inv_norm_cdf_f64(pm)
        } else if let Some(pm) = p_min {
            if !(0.0..0.5).contains(&pm) || pm == 0.0 {
                return Err(QmcError::InvalidState);
            }
            nodes[0] / inv_norm_cdf_f64(pm)
        } else {
            1.0
        };
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(QmcError::InvalidState);
        }

        let mut values = Vec::with_capacity(lagrange_order);
        for &xi in &nodes {
            let u = norm_cdf(xi / sigma).clamp(1e-16, 1.0 - 1e-16);
            let yi = inv_cdf(u);
            if !yi.is_finite() {
                return Err(QmcError::InvalidState);
            }
            values.push(yi);
        }

        let bary_weights = compute_barycentric_weights(&nodes);
        let mono_slopes = compute_fritsch_carlson_slopes(&nodes, &values);

        Ok(Self {
            nodes,
            weights,
            values,
            bary_weights,
            mono_slopes,
            sigma,
            interp_kind,
        })
    }

    /// Collocation order $n$.
    pub fn order(&self) -> usize {
        self.nodes.len()
    }

    /// Scaling factor $\sigma$ mapping standard normal $Z$ to collocation coordinate $x = \sigma Z$.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Probabilists' Gauss–Hermite collocation abscissas $x_0 < \dots < x_{n-1}$.
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Normalized standard-normal quadrature weights $\tilde{w}_i$ summing to `1.0`.
    pub fn quadrature_weights(&self) -> &[f64] {
        &self.weights
    }

    /// Collocation quantile ordinates $y_i = F^{-1}(\Phi(x_i / \sigma))$.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Map a standard normal variate $z \sim \mathcal{N}(0, 1)$ to $Y = g(z)$
    /// (`StochasticCollocationInvCDF::value(z)`).
    #[inline]
    pub fn value(&self, z: f64) -> f64 {
        let x = z * self.sigma;
        match self.interp_kind {
            CollocationInterpKind::BarycentricLagrange => self.eval_barycentric(x),
            CollocationInterpKind::MonotonicCubic => self.eval_monotonic(x),
        }
    }

    /// Map an open-interval uniform $u \in (0, 1)$ to $Y = g(\Phi^{-1}(u))$
    /// (`StochasticCollocationInvCDF::operator()(u)`).
    #[inline]
    pub fn quantile(&self, u: f64) -> f64 {
        self.value(inv_norm_cdf_f64(u))
    }

    /// Derivative $g'(z) = \frac{dY}{dz}$ with respect to the standard normal driver $z$.
    pub fn derivative(&self, z: f64) -> f64 {
        let x = z * self.sigma;
        let dy_dx = match self.interp_kind {
            CollocationInterpKind::BarycentricLagrange => self.deriv_barycentric(x),
            CollocationInterpKind::MonotonicCubic => self.deriv_monotonic(x),
        };
        dy_dx * self.sigma
    }

    /// `Real`-generic AD evaluation $Z \mapsto g(Z)$ preserving first/second-order AD jets.
    pub fn eval_ad<T: Real>(&self, z: T) -> T {
        let x = z * self.sigma;
        match self.interp_kind {
            CollocationInterpKind::BarycentricLagrange => {
                let xv = x.val();
                let eps = 32.0 * f64::EPSILON * xv.abs().max(1.0);
                for (i, &xi) in self.nodes.iter().enumerate() {
                    if (xv - xi).abs() <= eps {
                        // Exact desingularized barycentric form around collocation node `xi`:
                        // preserves primal, slope, and all higher-order AD jets (e.g. `Dual2`)
                        // without any 0/0 division.
                        let dx = x - T::from_f64(xi);
                        let inv_wi = 1.0 / self.bary_weights[i];
                        let yi = self.values[i];
                        let mut num_s = T::zero();
                        let mut den_s = T::from_f64(1.0);
                        for j in 0..self.nodes.len() {
                            if i != j {
                                let beta = dx * (self.bary_weights[j] * inv_wi)
                                    / (x - T::from_f64(self.nodes[j]));
                                num_s += beta * (self.values[j] - yi);
                                den_s += beta;
                            }
                        }
                        return T::from_f64(yi) + num_s / den_s;
                    }
                }
                let mut num = T::zero();
                let mut den = T::zero();
                for ((&xi, &yi), &wi) in self.nodes.iter().zip(&self.values).zip(&self.bary_weights)
                {
                    let alpha = T::from_f64(wi) / (x - T::from_f64(xi));
                    num += alpha * yi;
                    den += alpha;
                }
                num / den
            }
            CollocationInterpKind::MonotonicCubic => {
                let n = self.nodes.len();
                let xv = x.val();
                if xv <= self.nodes[0] {
                    return T::from_f64(self.values[0])
                        + (x - T::from_f64(self.nodes[0])) * self.mono_slopes[0];
                }
                if xv >= self.nodes[n - 1] {
                    return T::from_f64(self.values[n - 1])
                        + (x - T::from_f64(self.nodes[n - 1])) * self.mono_slopes[n - 1];
                }
                let idx = self
                    .nodes
                    .partition_point(|&xi| xi <= xv)
                    .saturating_sub(1)
                    .min(n - 2);
                let h = self.nodes[idx + 1] - self.nodes[idx];
                let t = (x - T::from_f64(self.nodes[idx])) / h;
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = t3 * 2.0 - t2 * 3.0 + 1.0;
                let h10 = t3 - t2 * 2.0 + t;
                let h01 = t2 * 3.0 - t3 * 2.0;
                let h11 = t3 - t2;
                h00 * self.values[idx]
                    + h10 * (h * self.mono_slopes[idx])
                    + h01 * self.values[idx + 1]
                    + h11 * (h * self.mono_slopes[idx + 1])
            }
        }
    }

    #[inline]
    fn eval_barycentric(&self, x: f64) -> f64 {
        let eps = 16.0 * f64::EPSILON * x.abs().max(1.0);
        let idx = self.nodes.partition_point(|&xi| xi < x - eps);
        if idx < self.nodes.len() && (self.nodes[idx] - x).abs() <= eps {
            return self.values[idx];
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for ((&xi, &yi), &wi) in self.nodes.iter().zip(&self.values).zip(&self.bary_weights) {
            let alpha = wi / (x - xi);
            num += alpha * yi;
            den += alpha;
        }
        num / den
    }

    fn deriv_barycentric(&self, x: f64) -> f64 {
        let eps = 16.0 * f64::EPSILON * x.abs().max(1.0);
        for (i, &xi) in self.nodes.iter().enumerate() {
            if (x - xi).abs() <= eps {
                let mut sum = 0.0;
                for j in 0..self.nodes.len() {
                    if i != j {
                        sum += self.bary_weights[j] / (xi - self.nodes[j])
                            * (self.values[j] - self.values[i]);
                    }
                }
                return sum / self.bary_weights[i];
            }
        }
        let mut n = 0.0;
        let mut d = 0.0;
        let mut nd = 0.0;
        let mut dd = 0.0;
        for ((&xi, &yi), &wi) in self.nodes.iter().zip(&self.values).zip(&self.bary_weights) {
            let inv = 1.0 / (x - xi);
            let alpha = wi * inv;
            let alphad = -alpha * inv;
            n += alpha * yi;
            d += alpha;
            nd += alphad * yi;
            dd += alphad;
        }
        (nd * d - n * dd) / (d * d)
    }

    #[inline]
    fn eval_monotonic(&self, x: f64) -> f64 {
        let n = self.nodes.len();
        if x <= self.nodes[0] {
            return self.values[0] + self.mono_slopes[0] * (x - self.nodes[0]);
        }
        if x >= self.nodes[n - 1] {
            return self.values[n - 1] + self.mono_slopes[n - 1] * (x - self.nodes[n - 1]);
        }
        let idx = self
            .nodes
            .partition_point(|&xi| xi <= x)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.nodes[idx + 1] - self.nodes[idx];
        let t = (x - self.nodes[idx]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.values[idx]
            + h10 * h * self.mono_slopes[idx]
            + h01 * self.values[idx + 1]
            + h11 * h * self.mono_slopes[idx + 1]
    }

    fn deriv_monotonic(&self, x: f64) -> f64 {
        let n = self.nodes.len();
        if x <= self.nodes[0] {
            return self.mono_slopes[0];
        }
        if x >= self.nodes[n - 1] {
            return self.mono_slopes[n - 1];
        }
        let idx = self
            .nodes
            .partition_point(|&xi| xi <= x)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.nodes[idx + 1] - self.nodes[idx];
        let t = (x - self.nodes[idx]) / h;
        let t2 = t * t;
        let dh00 = 6.0 * (t2 - t);
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = 6.0 * (t - t2);
        let dh11 = 3.0 * t2 - 2.0 * t;
        (dh00 * self.values[idx] + dh01 * self.values[idx + 1]) / h
            + dh10 * self.mono_slopes[idx]
            + dh11 * self.mono_slopes[idx + 1]
    }
}
