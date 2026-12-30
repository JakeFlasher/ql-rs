use ql_ad::{Dual, Dual2};
use ql_math::{inv_norm_cdf_f64, norm_cdf};
use ql_mc::{
    BridgeOrdering, BridgeUnits, BrownianSequence, CollocationInterpKind, FaureSequence,
    HaltonSequence, Mt19937UniformRng, QmcError, QuantLibBurleySobol, SobolBrownianGenerator,
    SobolFamily, SobolGenerator, SobolOrder, StochasticCollocationInvCdf, UniformU64Source,
    Xoshiro256StarStarRng, ZigguratGaussianRng,
};

#[test]
fn all_quantlib_sobol_families_match_cpp_sobolrsg_bit_for_bit() {
    struct Case {
        family: SobolFamily,
        dim: usize,
        seed: u32,
        gray_123456: [u32; 6],
        bin_fff0: [u32; 3],
    }

    // Exact raw uint32 coordinates emitted by C++ QuantLib 2bcbddf `SobolRsg::skipTo`:
    // gray_123456 = [v[0], v[1], v[min(39, d-1)], v[min(51, d-1)], v[d-2], v[d-1]]
    // bin_fff0    = [vb[1], vb[min(51, d-1)], vb[d-1]]
    let cases = [
        Case {
            family: SobolFamily::SobolLevitan,
            dim: 40,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                2_292_744_192,
                2_292_744_192,
                3_835_723_776,
                2_292_744_192,
            ],
            bin_fff0: [268_435_457, 1_263_306_037, 1_263_306_037],
        },
        Case {
            family: SobolFamily::SobolLevitan,
            dim: 64,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                2_292_744_192,
                2_525_921_280,
                2_569_502_720,
                2_714_599_424,
            ],
            bin_fff0: [268_435_457, 1_610_309_627, 897_904_833],
        },
        Case {
            family: SobolFamily::SobolLevitanLemieux,
            dim: 360,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                2_292_744_192,
                2_720_694_272,
                3_492_577_280,
                1_019_772_928,
            ],
            bin_fff0: [268_435_457, 261_820_315, 1_242_677_487],
        },
        Case {
            family: SobolFamily::SobolLevitanLemieux,
            dim: 370,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                2_292_744_192,
                2_720_694_272,
                145_653_760,
                2_862_645_248,
            ],
            bin_fff0: [268_435_457, 261_820_315, 2_327_432_161],
        },
        Case {
            family: SobolFamily::JoeKuoD5,
            dim: 2_000,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                4_267_212_800,
                3_660_742_656,
                847_282_176,
                310_411_264,
            ],
            bin_fff0: [268_435_457, 121_308_987, 1_888_322_015],
        },
        Case {
            family: SobolFamily::JoeKuoD5,
            dim: 2_005,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                4_267_212_800,
                3_660_742_656,
                1_946_255_360,
                50_429_952,
            ],
            bin_fff0: [268_435_457, 121_308_987, 3_413_314_565],
        },
        Case {
            family: SobolFamily::JoeKuoD7,
            dim: 1_900,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                4_208_492_544,
                2_718_597_120,
                4_114_120_704,
                1_125_679_104,
            ],
            bin_fff0: [268_435_457, 32_309_741, 398_207_943],
        },
        Case {
            family: SobolFamily::JoeKuoD7,
            dim: 1_905,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                4_208_492_544,
                2_718_597_120,
                2_884_206_592,
                3_907_616_768,
            ],
            bin_fff0: [268_435_457, 32_309_741, 1_056_874_693],
        },
        Case {
            family: SobolFamily::Kuo,
            dim: 4_926,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                1_757_970_432,
                3_739_648_000,
                4_283_924_480,
                373_653_504,
            ],
            bin_fff0: [268_435_457, 1_023_491_329, 1_513_094_193],
        },
        Case {
            family: SobolFamily::Kuo,
            dim: 4_930,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                1_757_970_432,
                3_739_648_000,
                1_437_564_928,
                3_606_806_528,
            ],
            bin_fff0: [268_435_457, 1_023_491_329, 1_961_991_023],
        },
        Case {
            family: SobolFamily::Kuo2,
            dim: 3_947,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                1_219_002_368,
                513_179_648,
                2_966_716_416,
                3_498_868_736,
            ],
            bin_fff0: [268_435_457, 1_606_639_555, 8_454_981],
        },
        Case {
            family: SobolFamily::Kuo2,
            dim: 3_952,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                1_219_002_368,
                513_179_648,
                1_657_569_280,
                989_626_368,
            ],
            bin_fff0: [268_435_457, 1_606_639_555, 2_728_957_449],
        },
        Case {
            family: SobolFamily::Kuo3,
            dim: 4_587,
            seed: 0,
            gray_123456: [
                113_803_264,
                784_891_904,
                3_901_259_776,
                3_461_775_360,
                3_521_544_192,
                2_702_344_192,
            ],
            bin_fff0: [268_435_457, 3_578_910_033, 1_293_609_693],
        },
        Case {
            family: SobolFamily::Kuo3,
            dim: 4_592,
            seed: 777,
            gray_123456: [
                113_803_264,
                784_891_904,
                3_901_259_776,
                3_461_775_360,
                3_213_787_136,
                2_488_958_976,
            ],
            bin_fff0: [268_435_457, 3_578_910_033, 4_264_917_669],
        },
    ];

    for c in cases {
        let g = SobolGenerator::try_with_family(c.dim, c.family, c.seed).unwrap();
        let mut buf = vec![0u32; c.dim];
        g.try_point_u32_at(123_456, SobolOrder::Gray, &mut buf)
            .unwrap();
        let got_gray = [
            buf[0],
            buf[1],
            buf[39.min(c.dim - 1)],
            buf[51.min(c.dim - 1)],
            buf[c.dim - 2],
            buf[c.dim - 1],
        ];
        assert_eq!(got_gray, c.gray_123456, "Gray mismatch for {:?}", c.family);

        g.try_point_u32_at(0xffff_fff0, SobolOrder::Binary, &mut buf)
            .unwrap();
        let got_bin = [buf[1], buf[51.min(c.dim - 1)], buf[c.dim - 1]];
        assert_eq!(got_bin, c.bin_fff0, "Binary mismatch for {:?}", c.family);
    }

    // Seed 0 must be rejected strictly above each family's max_tabulated_dimension.
    for fam in [
        SobolFamily::SobolLevitan,
        SobolFamily::SobolLevitanLemieux,
        SobolFamily::JoeKuoD5,
        SobolFamily::JoeKuoD7,
        SobolFamily::Kuo,
        SobolFamily::Kuo2,
        SobolFamily::Kuo3,
    ] {
        let max_d = fam.max_tabulated_dimension();
        assert_eq!(
            SobolGenerator::try_with_family(max_d + 1, fam, 0),
            Err(QmcError::InvalidSeed)
        );
    }

    // Verify Burley and SobolBrownianGenerator work cleanly with the extended families.
    let mut burley =
        QuantLibBurleySobol::try_with_family(12, SobolFamily::SobolLevitanLemieux, 0, 42).unwrap();
    let mut pt = [0.0; 12];
    burley.next_point(&mut pt).unwrap();
    assert!(pt.iter().all(|&u| u > 0.0 && u < 1.0));

    let mut sbg = SobolBrownianGenerator::try_new(
        3,
        vec![0.25, 0.5, 1.0],
        BridgeOrdering::Steps,
        BridgeUnits::Normalized,
        BrownianSequence::Sobol {
            family: SobolFamily::JoeKuoD7,
            direction_seed: 0,
        },
    )
    .unwrap();
    let path = sbg.next_path().unwrap();
    assert_eq!(path.len(), 9);
    assert!(path.iter().all(|z| z.is_finite()));
}

#[test]
fn halton_and_faure_match_cpp_quantlib_bit_for_bit() {
    // 1. Halton van der Corput base 2 & base 3 cycles + exact C++ bit patterns
    let mut h2 = HaltonSequence::new(2);
    let expected_b2 = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875];
    let expected_b3 = [
        1.0 / 3.0,
        2.0 / 3.0,
        1.0 / 9.0,
        4.0 / 9.0,
        7.0 / 9.0,
        2.0 / 9.0,
        5.0 / 9.0,
    ];
    let mut p2 = [0.0; 2];
    for i in 0..7 {
        h2.next_point(&mut p2);
        assert!((p2[0] - expected_b2[i]).abs() < 1e-15);
        assert!((p2[1] - expected_b3[i]).abs() < 1e-15);
    }

    let mut h_plain = HaltonSequence::try_with_options(5, 0, false, false).unwrap();
    let mut p5 = [0.0; 5];
    for _ in 0..4 {
        h_plain.next_point(&mut p5);
    }
    let expected_plain_bits: [u64; 5] = [
        0x3fc0000000000000,
        0x3fdc71c71c71c71c,
        0x3fe999999999999a,
        0x3fe2492492492492,
        0x3fd745d1745d1746,
    ];
    assert_eq!(p5.map(f64::to_bits), expected_plain_bits);

    let mut h_both = HaltonSequence::try_with_options(5, 999, true, true).unwrap();
    for _ in 0..10 {
        h_both.next_point(&mut p5);
    }
    let expected_both_bits: [u64; 5] = [
        0x3fe155cad2900000,
        0x3fd91d7db7388be0,
        0x3fdc7f8392e40b2b,
        0x3fb493fac305b280,
        0x3fb14c9a818e3a00,
    ];
    assert_eq!(p5.map(f64::to_bits), expected_both_bits);
    assert_eq!(
        HaltonSequence::try_with_options(5, 0, true, false),
        Err(QmcError::InvalidSeed)
    );

    // 2. Faure 3D Glasserman cycle + exact C++ integer & IEEE-754 bit patterns across dims 1, 2, 3, 5, 11
    let mut f3 = FaureSequence::new(3);
    let c1 = [
        1.0 / 3.0,
        2.0 / 3.0,
        7.0 / 9.0,
        1.0 / 9.0,
        4.0 / 9.0,
        5.0 / 9.0,
        8.0 / 9.0,
        2.0 / 9.0,
    ];
    let c2 = [
        1.0 / 3.0,
        2.0 / 3.0,
        1.0 / 9.0,
        4.0 / 9.0,
        7.0 / 9.0,
        2.0 / 9.0,
        5.0 / 9.0,
        8.0 / 9.0,
    ];
    let c3 = [
        1.0 / 3.0,
        2.0 / 3.0,
        4.0 / 9.0,
        7.0 / 9.0,
        1.0 / 9.0,
        8.0 / 9.0,
        2.0 / 9.0,
        5.0 / 9.0,
    ];
    let mut pf3 = [0.0; 3];
    for i in 0..8 {
        f3.next_point(&mut pf3);
        assert!((pf3[0] - c1[i]).abs() < 1e-15);
        assert!((pf3[1] - c2[i]).abs() < 1e-15);
        assert!((pf3[2] - c3[i]).abs() < 1e-15);
    }

    let check_faure_25th = |dim: usize, exp_ints: &[i64], exp_bits: &[u64]| {
        let mut f_int = FaureSequence::new(dim);
        let mut f_flt = FaureSequence::new(dim);
        let mut ibuf = vec![0i64; dim];
        let mut fbuf = vec![0.0f64; dim];
        for _ in 0..25 {
            f_int.try_next_int_sequence(&mut ibuf).unwrap();
            f_flt.try_next_point(&mut fbuf).unwrap();
        }
        assert_eq!(ibuf, exp_ints);
        let got_bits: Vec<u64> = fbuf.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, exp_bits);
    };

    check_faure_25th(1, &[6_052_837_899_185_946_624], &[0x3fe5000000000000]);
    check_faure_25th(
        2,
        &[6_052_837_899_185_946_624, 6_052_837_899_185_946_624],
        &[0x3fe5000000000000, 0x3fe5000000000000],
    );
    check_faure_25th(
        3,
        &[
            3_001_892_705_939_982_420,
            2_101_324_894_157_987_694,
            2_551_608_800_048_985_057,
        ],
        &[0x3fe7b425ed097b42, 0x3fe097b425ed097b, 0x3fe425ed097b425f],
    );
    check_faure_25th(
        5,
        &[
            1_251_697_540_283_203_125,
            357_627_868_652_343_750,
            3_933_906_555_175_781_250,
            1_549_720_764_160_156_250,
            3_635_883_331_298_828_125,
        ],
        &[
            0x3fc5810624dd2f1a,
            0x3fa89374bc6a7efa,
            0x3fe0e5604189374c,
            0x3fca9fbe76c8b439,
            0x3fdf3b645a1cac08,
        ],
    );
    check_faure_25th(
        11,
        &[
            597_346_488_226_438_093,
            1_608_240_545_225_025_635,
            2_619_134_602_223_613_177,
            3_630_028_659_222_200_719,
            4_640_922_716_220_788_261,
            91_899_459_727_144_322,
            1_102_793_516_725_731_864,
            2_113_687_573_724_319_406,
            3_124_581_630_722_906_948,
            4_135_475_687_721_494_490,
            5_146_369_744_720_082_032,
        ],
        &[
            0x3fbb810ecf56be6b,
            0x3fd2832c6e043b3d,
            0x3fde26152832c6e0,
            0x3fe4e47ef130a942,
            0x3feab5f34e47ef14,
            0x3f90ecf56be69c90,
            0x3fc9637021d9ead8,
            0x3fd854a0cb1b810f,
            0x3fe1fbc4c2a50659,
            0x3fe7cd391fbc4c2b,
            0x3fed9ead7cd391fc,
        ],
    );
}

struct ScriptedRng {
    ints: Vec<u64>,
    reals: Vec<f64>,
    ip: usize,
    rp: usize,
}

impl UniformU64Source for ScriptedRng {
    fn next_u64(&mut self) -> u64 {
        let v = self.ints[self.ip];
        self.ip += 1;
        v
    }
    fn next_f64(&mut self) -> f64 {
        let v = self.reals[self.rp];
        self.rp += 1;
        v
    }
}

#[test]
fn mt19937_xoshiro256_and_ziggurat_match_cpp_quantlib_bit_for_bit() {
    // 1. MT19937 single-seed & array-seed reference vectors
    let mut mt = Mt19937UniformRng::new(86_421);
    assert_eq!(mt.next_u32(), 710_307_208);
    assert_eq!(mt.next_u32(), 4_229_470_321);
    assert_eq!(mt.next_f64().to_bits(), 0x3fe956180e500000);

    let mut mt_arr = Mt19937UniformRng::from_seed_slice(&[0x123, 0x234, 0x345, 0x456]);
    let first5 = [
        mt_arr.next_u32(),
        mt_arr.next_u32(),
        mt_arr.next_u32(),
        mt_arr.next_u32(),
        mt_arr.next_u32(),
    ];
    assert_eq!(
        first5,
        [
            1_067_595_299,
            955_945_823,
            477_289_528,
            4_107_218_783,
            4_228_976_476
        ]
    );
    for _ in 5..999 {
        let _ = mt_arr.next_u32();
    }
    assert_eq!(mt_arr.next_u32(), 3_460_025_646);
    assert!((mt_arr.next_f64() - 0.76275443).abs() < 1e-8);

    // 2. Xoshiro256** seed, explicit state, and jump
    let mut xo = Xoshiro256StarStarRng::new(42);
    assert_eq!(xo.next_u64(), 1_546_998_764_402_558_742);
    assert_eq!(xo.next_u64(), 6_990_951_692_964_543_102);
    assert_eq!(xo.next_f64().to_bits(), 0x3fe5c2ea66473c94);

    let mut xo_seed = Xoshiro256StarStarRng::new(10_108_360_646_465_513_120);
    let mut xo_state = Xoshiro256StarStarRng::from_state(
        18_274_946_675_476_036_270,
        6_043_068_446_171_522_962,
        96_311_065_249_897_859,
        16_504_445_955_133_574_805,
    )
    .unwrap();
    for _ in 0..1_000 {
        assert_eq!(xo_seed.next_u64(), xo_state.next_u64());
    }
    assert_eq!(
        Xoshiro256StarStarRng::from_state(0, 0, 0, 0),
        Err(QmcError::InvalidState)
    );

    // 3. ZigguratGaussianRng bit-for-bit vs C++ + scripted wedge test + sample moments
    let mut zig = ZigguratGaussianRng::new(42);
    let first5_zig = [
        zig.next_normal().to_bits(),
        zig.next_normal().to_bits(),
        zig.next_normal().to_bits(),
        zig.next_normal().to_bits(),
        zig.next_normal().to_bits(),
    ];
    assert_eq!(
        first5_zig,
        [
            0xc0011ae9f6771a4d,
            0xbfd7fe60fa814d9b,
            0x3fde4779e3602b6e,
            0x3ff1db1dae73a00e,
            0x3ffb41250daed492,
        ]
    );
    for _ in 5..999 {
        let _ = zig.next_normal();
    }
    assert_eq!(zig.next_normal().to_bits(), 0x3fe29cfbf6a22f92);

    // QuantLib `zigguratgaussian.cpp` scripted wedge acceptance test (`wedgeX = 3.5`, `w = 0.5`)
    let draw_for = |layer: u64, u: f64| -> u64 {
        let two_pow_53 = (1u64 << 53) as f64;
        let bucket = ((u + 1.0) * 0.5 * two_pow_53 - 0.5).round() as u64;
        (bucket << 11) | layer
    };
    let norm_x1 = 3.654_152_885_361_009;
    let scripted = ScriptedRng {
        ints: vec![draw_for(1, 3.5 / norm_x1), draw_for(200, 0.1)],
        reals: vec![0.5],
        ip: 0,
        rp: 0,
    };
    let mut zig_wedge = ZigguratGaussianRng::from_rng(scripted);
    assert!((zig_wedge.next_normal() - 3.5).abs() < 1e-12);

    // Empirical Gaussian moments on 200,000 draws
    let n = 200_000usize;
    let mut zig_stats = ZigguratGaussianRng::new(7);
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for _ in 0..n {
        let x = zig_stats.next_normal();
        let x2 = x * x;
        m1 += x;
        m2 += x2;
        m3 += x2 * x;
        m4 += x2 * x2;
    }
    let nf = n as f64;
    m1 /= nf;
    m2 /= nf;
    m3 /= nf;
    m4 /= nf;
    assert!(m1.abs() < 0.01);
    assert!((m2 - 1.0).abs() < 0.015);
    assert!(m3.abs() < 0.03);
    assert!((m4 - 3.0).abs() < 0.06);
}

#[test]
fn rounding_the_top_uniform_bin_keeps_normal_draws_in_the_upper_tail() {
    let rng = || Xoshiro256StarStarRng::from_state(0, 0x4fc7_1c71_c71c_71c7, 0, 0).unwrap();
    assert_eq!(rng().next_u64(), u64::MAX);
    assert_eq!(rng().next_f64(), 1.0_f64.next_down());
    assert!(rng().next_normal() > 8.);

    // The base-2 radical inverse is 1 - 2^-54, which rounds to 1.
    let mut halton = HaltonSequence::new(1);
    halton.seek((1_u64 << 54) - 2);
    let mut draw = [0.];
    halton.try_next_normal_point(&mut draw).unwrap();
    assert!(draw[0].is_finite() && draw[0] > 8.);
    for (shift, expected) in [
        (0.5_f64.next_down(), 1.0_f64.next_down()),
        (0.5, 0.),
        (0.5_f64.next_up(), f64::EPSILON / 2.),
    ] {
        let mut shifted = HaltonSequence::try_with_shifts(1, vec![0], vec![shift]).unwrap();
        shifted.try_next_point(&mut draw).unwrap();
        assert_eq!(draw, [expected]);
    }
    // Both the inverse itself and its shifted sum may round onto the wrap.
    let gap = f64::EPSILON / 4.;
    for (shift, expected) in [
        (gap / 2., 1.0_f64.next_down()),
        (gap, 0.),
        (1.0_f64.next_down(), 1. - f64::EPSILON),
    ] {
        let shifted = HaltonSequence::try_with_shifts(1, vec![0], vec![shift]).unwrap();
        shifted.point_at((1 << 54) - 1, &mut draw).unwrap();
        assert_eq!(draw, [expected]);
    }
}

#[test]
fn qmc_constructors_reject_unrepresentable_dimensions() {
    assert_eq!(
        StochasticCollocationInvCdf::try_new(inv_norm_cdf_f64, usize::MAX),
        Err(QmcError::InvalidDimension)
    );
    assert_eq!(
        HaltonSequence::try_new(usize::MAX),
        Err(QmcError::InvalidDimension)
    );
    assert_eq!(
        FaureSequence::try_new(usize::MAX),
        Err(QmcError::InvalidDimension)
    );
}

#[test]
fn collocation_checks_both_supplied_tails() {
    for (hi, lo) in [(0.9, f64::NAN), (0.9, 0.), (0.9, 0.5), (1., 0.1)] {
        assert_eq!(
            StochasticCollocationInvCdf::try_with_tail_bounds(
                inv_norm_cdf_f64,
                5,
                Some(hi),
                Some(lo)
            ),
            Err(QmcError::InvalidState)
        );
    }
    let fit =
        |low| StochasticCollocationInvCdf::try_with_tail_bounds(|u| u, 5, Some(0.9), low).unwrap();
    assert_eq!(fit(Some(1e-20)), fit(None));
    assert_eq!(fit(None).values()[4], 0.9);
}

#[test]
fn failed_collocation_sampling_restores_the_callers_tape() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1.));
    TapeScope::set_mark();
    let mut draws = 0;
    let fit = StochasticCollocationInvCdf::try_new(
        |p| {
            draws += 1;
            let value = x * p;
            if draws == 3 { f64::NAN } else { value.val }
        },
        5,
    );
    assert_eq!(fit, Err(QmcError::InvalidState));
    assert_eq!(draws, 3);
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
}

#[test]
fn nonfinite_collocation_queries_have_no_value_or_slope() {
    for method in [
        CollocationInterpKind::BarycentricLagrange,
        CollocationInterpKind::MonotonicCubic,
    ] {
        let fit =
            StochasticCollocationInvCdf::try_with_interp(|p| p, 5, None, None, method).unwrap();
        for z in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(fit.value(z).is_nan());
            assert!(fit.derivative(z).is_nan());
        }
    }
}

#[test]
fn collocation_keeps_representable_lower_tail_probabilities() {
    for low in [1e-20, 1e-200, f64::from_bits(1)] {
        let sc =
            StochasticCollocationInvCdf::try_with_tail_bounds(|u| u, 5, None, Some(low)).unwrap();
        assert_eq!(sc.values()[0], low);
        assert!(sc.values().iter().all(|&u| u > 0. && u < 1.));
        let second = norm_cdf(sc.nodes()[1] / sc.sigma());
        assert_eq!(sc.values()[1], second);
    }
}

#[test]
fn normal_collocation_preserves_identity_and_its_jets_near_nodes() {
    let sc = StochasticCollocationInvCdf::new(inv_norm_cdf_f64, 5);
    for &node in sc.nodes() {
        for dx in [
            0.,
            f64::EPSILON,
            20. * f64::EPSILON,
            -64. * f64::EPSILON,
            1e-10,
        ] {
            let z = node + dx * node.abs().max(1.);
            let y = sc.eval_ad(Dual2::<1>::variable(z, 0));
            assert!((sc.value(z) - z).abs() < 1e-12);
            assert!((sc.derivative(z) - 1.).abs() < 1e-12);
            assert!((y.d1[0] - 1.).abs() < 1e-12);
            assert!(y.d2[0][0].abs() < 1e-11);
        }
    }
}

#[test]
fn stochastic_collocation_invcdf_matches_cpp_quantlib_and_moments() {
    let inv_lognormal = |u: f64| (0.5 * inv_norm_cdf_f64(u)).exp();

    let sc10 = StochasticCollocationInvCdf::new(inv_lognormal, 10);
    let sc30 =
        StochasticCollocationInvCdf::try_with_tail_bounds(inv_lognormal, 30, Some(0.9999999), None)
            .unwrap();

    // Exact barycentric Lagrange collocation value (and < 5e-10 vs C++ `probe_sc` Acklam inv_cdf)
    assert!((sc10.value(0.5) - 1.284_025_401_985_976_7).abs() < 1e-13);
    assert!((sc10.value(0.5) - 1.284_025_402_253_941_2).abs() < 5e-10);
    assert!((sc10.quantile(0.7) - 1.299_786_768_878_450_8).abs() < 5e-9);
    assert!((sc30.value(0.5) - 1.284_025_416_775_401_5).abs() < 5e-10);
    assert!((sc30.quantile(0.7) - 1.299_786_807_338_273).abs() < 5e-9);

    // High-order quantile accuracy across [-4, 4]
    for k in -40..=40 {
        let z = (k as f64) * 0.1;
        let u = norm_cdf(z);
        let exact = (0.5 * z).exp();
        assert!((sc30.value(z) - exact).abs() < 1e-8);
        assert!((sc30.quantile(u) - exact).abs() < 1e-8);
    }

    // Exact Gauss-Hermite collocation moments E[Y] = exp(0.5 * 0.25), E[Y^2] = exp(2 * 0.25)
    let mean_gh: f64 = sc10
        .quadrature_weights()
        .iter()
        .zip(sc10.values())
        .map(|(w, y)| w * y)
        .sum();
    let second_gh: f64 = sc10
        .quadrature_weights()
        .iter()
        .zip(sc10.values())
        .map(|(w, y)| w * y * y)
        .sum();
    assert!((mean_gh - 0.125_f64.exp()).abs() < 1e-13);
    assert!((second_gh - 0.5_f64.exp()).abs() < 5e-12);

    // Dual & Dual2 AD derivative agreement (including right at an exact collocation node!)
    let node_z = sc10.nodes()[3] / sc10.sigma();
    for &z in &[-1.35, 0.0, 0.72, node_z] {
        let y_ad = sc10.eval_ad(Dual::<1>::variable(z, 0));
        let y_ad2 = sc10.eval_ad(Dual2::<1>::variable(z, 0));
        assert!((y_ad.val - sc10.value(z)).abs() < 1e-14);
        assert!((y_ad.d[0] - sc10.derivative(z)).abs() < 1e-12);
        assert!((y_ad2.val - sc10.value(z)).abs() < 1e-14);
        assert!((y_ad2.d1[0] - sc10.derivative(z)).abs() < 1e-12);
        let h = 1e-5;
        let v_p = sc10.value(z + h);
        let v_0 = sc10.value(z);
        let v_m = sc10.value(z - h);
        let fd1 = (v_p - v_m) / (2.0 * h);
        let fd2 = (v_p - 2.0 * v_0 + v_m) / (h * h);
        assert!((y_ad.d[0] - fd1).abs() < 1e-8);
        assert!((y_ad2.d2[0][0] - fd2).abs() < 1e-5);
    }

    // MonotonicCubic preserves strict monotonicity even on steep cubic-normal tails
    let steep_inv = |u: f64| {
        let z = inv_norm_cdf_f64(u);
        z + 0.4 * z * z * z
    };
    let sc_mono = StochasticCollocationInvCdf::try_with_interp(
        steep_inv,
        16,
        None,
        None,
        CollocationInterpKind::MonotonicCubic,
    )
    .unwrap();
    let mut prev = sc_mono.value(-6.0);
    for step in -59..=60 {
        let z = (step as f64) * 0.1;
        let cur = sc_mono.value(z);
        assert!(cur > prev, "non-monotonic at z={z}: {cur} <= {prev}");
        prev = cur;
    }
}

#[test]
fn halton_try_with_shifts_enforces_unit_interval_invariant() {
    assert_eq!(
        HaltonSequence::try_with_shifts(1, vec![0], vec![1e20]),
        Err(QmcError::InvalidState)
    );
    assert_eq!(
        HaltonSequence::try_with_shifts(1, vec![0], vec![1.0]),
        Err(QmcError::InvalidState)
    );
    assert_eq!(
        HaltonSequence::try_with_shifts(1, vec![0], vec![-0.1]),
        Err(QmcError::InvalidState)
    );
    let mut seq =
        HaltonSequence::try_with_shifts(2, vec![0, 5], vec![0.0, 1.0 - f64::EPSILON]).unwrap();
    let mut pt = [0.0; 2];
    for _ in 0..64 {
        seq.try_next_point(&mut pt).unwrap();
        assert!(pt.iter().all(|&u| (0.0..1.0).contains(&u)), "pt = {pt:?}");
    }
}

#[test]
fn shifted_halton_wrap_uses_the_side_of_the_exact_radical_inverse() {
    // At base 3, 7/9 + shift rounds below one in the digit loop but
    // exceeds one by 5/(9 * 2^55). Base 5, 98/125 has the opposite error.
    let seq =
        HaltonSequence::try_with_shifts(3, vec![0; 3], vec![0., 0.222_222_222_222_222_24, 0.216])
            .unwrap();
    let mut draw = [0.; 3];
    seq.point_at(5, &mut draw).unwrap();
    assert_eq!(draw[1], 5. / (9. * 2f64.powi(55)));
    seq.point_at(98, &mut draw).unwrap();
    assert_eq!(draw[2], 1f64.next_down());
}

#[test]
fn tiny_halton_normals_keep_interior_quantiles_and_the_zero_boundary() {
    let mut seq = HaltonSequence::new(1);
    seq.seek((1_u64 << 63) - 1);
    let mut draw = [0.];
    seq.try_next_normal_point(&mut draw).unwrap();
    assert_eq!(draw, [inv_norm_cdf_f64(2f64.powi(-64))]);
    let mut wrap = HaltonSequence::try_with_shifts(1, vec![0], vec![0.5]).unwrap();
    wrap.try_next_normal_point(&mut draw).unwrap();
    assert_eq!(draw, [inv_norm_cdf_f64(1e-16)]);
}

#[test]
fn extreme_collocation_units_preserve_linear_and_constant_quantiles() {
    for method in [
        CollocationInterpKind::BarycentricLagrange,
        CollocationInterpKind::MonotonicCubic,
    ] {
        for unit in [1e-200, 3e307] {
            let sc = StochasticCollocationInvCdf::try_with_interp(
                |p| unit * inv_norm_cdf_f64(p),
                5,
                None,
                None,
                method,
            )
            .unwrap();
            for z in [0., 0.1, 0.5, 4.] {
                let v = sc.eval_ad(Dual::<1>::variable(z, 0));
                assert!(
                    (v.val / unit - z).abs() < 1e-12,
                    "{method:?} z={z} unit={unit} {v:?}"
                );
                assert!(
                    (v.d[0] / unit - 1.).abs() < 1e-12,
                    "{method:?} z={z} unit={unit} {v:?}"
                );
            }
        }
        let sc =
            StochasticCollocationInvCdf::try_with_interp(|_| 1e308, 5, None, None, method).unwrap();
        for z in [0., 0.1, 0.5, 2., 4.] {
            assert_eq!((sc.value(z), sc.derivative(z)), (1e308, 0.));
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn unallocatable_qmc_buffers_are_rejected_before_prime_generation() {
    // The Rust layout is valid, but the array exceeds addressable memory.
    let dimension = 1 << 56;
    assert_eq!(
        HaltonSequence::try_new(dimension),
        Err(QmcError::InvalidDimension)
    );
    assert_eq!(
        FaureSequence::try_new(dimension),
        Err(QmcError::InvalidDimension)
    );
    assert_eq!(
        HaltonSequence::try_with_options(dimension, 0, true, true),
        Err(QmcError::InvalidSeed)
    );
}

#[test]
fn extreme_two_node_collocation_preserves_forward_and_reverse_jets() {
    use ql_ad::TapeScope;
    let unit = 1e308;
    for method in [
        CollocationInterpKind::BarycentricLagrange,
        CollocationInterpKind::MonotonicCubic,
    ] {
        let sc = StochasticCollocationInvCdf::try_with_interp(
            |p| unit * inv_norm_cdf_f64(p),
            2,
            None,
            None,
            method,
        )
        .unwrap();
        let _guard = TapeScope::guard_with_hessian();
        let z = TapeScope::with_active(|t| t.input(0.1));
        let y = sc.eval_ad(z);
        let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&y, &[z]));
        let forward = sc.eval_ad(Dual2::<1>::variable(0.1, 0));
        for (price, grad, hess) in [
            (y.val, g[0], h[0][0]),
            (forward.val, forward.d1[0], forward.d2[0][0]),
        ] {
            assert!((price / unit - 0.1).abs() < 1e-14);
            assert!((grad / unit - 1.).abs() < 1e-14);
            assert!((hess / unit).abs() < 1e-14);
        }
    }
}
