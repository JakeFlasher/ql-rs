use ql_ad::{Dual2, Real};
use ql_math::{
    AliMikhailHaqCopula, GalambosCopula, HuslerReissCopula, IncrementalStatistics,
    IndependentCopula, MarshallOlkinCopula, MaxCopula, MinCopula, PlackettCopula, autocorrelations,
    autocovariances, binomial_cdf, binomial_pmf, chi_square_cdf, convolutions, incomplete_gamma_p,
    incomplete_gamma_q, inv_chi_square_cdf, inv_noncentral_chi_square_cdf, modified_bessel_i,
    modified_bessel_i_exp_weighted, modified_bessel_k, modified_bessel_k_exp_weighted,
    noncentral_chi_square_cdf, noncentral_chi_square_sankaran_cdf, normalized_autocorrelations,
    poisson_cdf, poisson_pmf,
};

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual:.17}, expected={expected:.17}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn all_seven_copulas_match_quantlib_oracle_frechet_bounds_and_dual2_jets() {
    // 1. Exact QuantLib 2bcbddf C++ oracle values at (u, v) = (0.3, 0.7).
    assert_close(
        PlackettCopula { theta: 2.5 }.cdf(0.3, 0.7),
        0.246_439_437_944_699_77,
        1e-15,
        "Plackett(2.5)",
    );
    assert_close(
        PlackettCopula { theta: 0.4 }.cdf(0.3, 0.7),
        0.167_776_545_945_763_63,
        1e-15,
        "Plackett(0.4)",
    );
    // Smooth removable singularity at theta = 1 (independence u * v = 0.21) and theta = 0 (MinCopula).
    assert_close(
        PlackettCopula { theta: 1.0 }.cdf(0.3, 0.7),
        0.21,
        1e-15,
        "Plackett(1.0) independence",
    );
    assert_close(
        PlackettCopula { theta: 0.0 }.cdf(0.6, 0.7),
        0.3,
        1e-15,
        "Plackett(0.0) MinCopula",
    );
    assert_close(
        AliMikhailHaqCopula { theta: 0.6 }.cdf(0.3, 0.7),
        0.240_274_599_542_334_1,
        1e-15,
        "AMH(0.6)",
    );
    assert_close(
        AliMikhailHaqCopula { theta: -0.7 }.cdf(0.3, 0.7),
        0.183_086_312_118_570_18,
        1e-15,
        "AMH(-0.7)",
    );
    assert_close(
        GalambosCopula { theta: 1.8 }.cdf(0.3, 0.7),
        0.293_936_903_655_084_85,
        1e-15,
        "Galambos(1.8)",
    );
    assert_close(
        HuslerReissCopula { theta: 1.4 }.cdf(0.3, 0.7),
        0.274_672_911_409_683_36,
        1e-15,
        "HuslerReiss(1.4)",
    );
    assert_close(IndependentCopula.cdf(0.3, 0.7), 0.21, 1e-15, "Independent");
    assert_close(MinCopula.cdf(0.6, 0.7), 0.3, 1e-15, "MinCopula");
    assert_close(MaxCopula.cdf(0.3, 0.7), 0.3, 1e-15, "MaxCopula");
    assert_close(
        MarshallOlkinCopula { a1: 0.4, a2: 0.6 }.cdf(0.3, 0.7),
        (0.7 * 0.3_f64.powf(0.6)).min(0.3 * 0.7_f64.powf(0.4)),
        1e-15,
        "MarshallOlkin",
    );

    // 2. Verify Fréchet-Hoeffding bounds, marginals, grounding, and 2-increasing volume across all 7 copulas!
    let eval_all = |u: f64, v: f64| -> [f64; 7] {
        [
            IndependentCopula.cdf(u, v),
            MinCopula.cdf(u, v),
            MaxCopula.cdf(u, v),
            PlackettCopula { theta: 3.2 }.cdf(u, v),
            AliMikhailHaqCopula { theta: -0.5 }.cdf(u, v),
            GalambosCopula { theta: 1.5 }.cdf(u, v),
            HuslerReissCopula { theta: 1.2 }.cdf(u, v),
        ]
    };

    let grid = [0.0, 0.15, 0.35, 0.5, 0.75, 0.9, 1.0];
    for &u in &grid {
        for (idx, &c_u0) in eval_all(u, 0.0).iter().enumerate() {
            assert_close(c_u0, 0.0, 1e-15, &format!("copula {idx} C(u,0)"));
        }
        for (idx, &c_0u) in eval_all(0.0, u).iter().enumerate() {
            assert_close(c_0u, 0.0, 1e-15, &format!("copula {idx} C(0,v)"));
        }
        for (idx, &c_u1) in eval_all(u, 1.0).iter().enumerate() {
            assert_close(c_u1, u, 1e-14, &format!("copula {idx} C(u,1)"));
        }
        for (idx, &c_1u) in eval_all(1.0, u).iter().enumerate() {
            assert_close(c_1u, u, 1e-14, &format!("copula {idx} C(1,v)"));
        }
    }

    for w_u in grid.windows(2) {
        for w_v in grid.windows(2) {
            let (u1, u2) = (w_u[0], w_u[1]);
            let (v1, v2) = (w_v[0], w_v[1]);
            let c11 = eval_all(u1, v1);
            let c12 = eval_all(u1, v2);
            let c21 = eval_all(u2, v1);
            let c22 = eval_all(u2, v2);
            let w_min = MinCopula.cdf(u2, v2);
            let m_max = MaxCopula.cdf(u2, v2);
            for k in 0..7 {
                assert!(
                    c22[k] >= w_min - 1e-14 && c22[k] <= m_max + 1e-14,
                    "Fréchet bound violated for copula {k}: {}",
                    c22[k]
                );
                let rect_vol = c22[k] - c21[k] - c12[k] + c11[k];
                assert!(
                    rect_vol >= -1e-14,
                    "2-increasing rectangle volume < 0 for copula {k}: {rect_vol}"
                );
            }
        }
    }

    // 3. Dual2<3> smoothness of Plackett right AT theta = 1.0 (independence) and Galambos on diagonal!
    let th = Dual2::<3>::variable(1.0, 0);
    let u = Dual2::<3>::variable(0.35, 1);
    let v = Dual2::<3>::variable(0.65, 2);
    let pl_ad = PlackettCopula { theta: th }.cdf(u, v);
    let h = 1e-5;
    let fd_th = (PlackettCopula { theta: 1.0 + h }.cdf(0.35, 0.65)
        - PlackettCopula { theta: 1.0 - h }.cdf(0.35, 0.65))
        / (2.0 * h);
    assert_close(pl_ad.d1[0], fd_th, 1e-10, "Plackett dC/dtheta at theta=1");
    assert_close(
        pl_ad.d2[1][2],
        1.0,
        1e-14,
        "Plackett copula density at theta=1",
    );

    let g_ad = GalambosCopula {
        theta: Dual2::<2>::from_value(2.0),
    }
    .cdf(Dual2::variable(0.45, 0), Dual2::variable(0.45, 1));
    assert!(g_ad.all_lanes_finite(), "Galambos Dual2 finite on diagonal");
    assert_close(
        g_ad.d2[0][0],
        g_ad.d2[1][1],
        1e-13,
        "Galambos diagonal symmetry",
    );
}

#[test]
fn incomplete_gamma_central_and_noncentral_chi_square_match_quantlib_and_dual2() {
    // 1. QuantLib testCumulativeGammaDistributionLargeShapes (up to a = 1_000_000!).
    let gamma_cases = [
        (2.0, 2.0, 0.593_994_150_290_161_9),
        (10.0, 9.0, 0.412_591_755_668_058_6),
        (500.0, 480.0, 0.186_281_973_190_324_6),
        (500.0, 500.0, 0.505_947_146_170_760_4),
        (1_000.0, 500.0, 3.298_272_797_067_1e-86),
        (1_000_000.0, 1_000_000.0, 0.500_132_980_760_872_6),
        (1_000_000.0, 1_002_000.0, 0.977_195_904_101_230_1),
        (10_000.0, 10_500.0, 0.999_999_572_412_754_5),
    ];
    for (a, x, expected) in gamma_cases {
        let p = incomplete_gamma_p(a, x);
        let q = incomplete_gamma_q(a, x);
        assert_close(p + q, 1.0, 1e-14, "P + Q == 1");
        assert!(
            ((p - expected) / expected).abs() <= 1e-12,
            "gamma_p({a}, {x}): got {p:.17e}, expected {expected:.17e}"
        );
    }

    // 2. Central chi-square & inverse round-trip + Dual2 jets.
    for df in [0.5, 2.0, 5.5, 100.0, 2000.0] {
        for p in [1e-6, 0.05, 0.5, 0.95, 1.0 - 1e-6] {
            let x = inv_chi_square_cdf(p, df);
            let p_back = chi_square_cdf(x, df);
            assert_close(p_back, p, 1e-12, "chi_square round-trip");
        }
    }

    let p_ad = Dual2::<2>::variable(0.35, 0);
    let df_ad = Dual2::<2>::variable(4.5, 1);
    let x_inv = inv_chi_square_cdf(p_ad, df_ad);
    let p_round = chi_square_cdf(x_inv, df_ad);
    assert_close(p_round.val, 0.35, 1e-13, "inv_chi_square AD val");
    assert_close(p_round.d1[0], 1.0, 1e-10, "dp/dp == 1");
    assert_close(p_round.d1[1], 0.0, 1e-9, "dp/ddf == 0");
    assert_close(p_round.d2[0][0], 0.0, 1e-8, "d2p/dp2 == 0");

    // 3. Non-central chi-square CDF vs QuantLib 2bcbddf C++ oracle (moderate + huge ncp = 20_000!).
    assert_close(
        noncentral_chi_square_cdf(5.2, 3.5, 2.8),
        0.477_824_409_181_624_9,
        5e-13,
        "ncx2(5.2, 3.5, 2.8) QuantLib oracle",
    );
    assert_close(
        noncentral_chi_square_cdf(20_150.0, 20.0, 20_000.0),
        0.678_063_006_200_049_3,
        1e-11,
        "ncx2(20150, 20, 20000) QuantLib large-ncp oracle",
    );
    assert_close(
        noncentral_chi_square_cdf(1.0e12, 20.0, 20_000.0),
        1.0,
        1e-15,
        "ncx2 Chernoff upper tail",
    );
    assert_close(
        noncentral_chi_square_sankaran_cdf(5.2, 3.5, 2.8),
        0.475_837_235_283_602_94,
        1e-14,
        "Sankaran oracle",
    );

    let x_q = inv_noncentral_chi_square_cdf(0.477_824_409_181_624_9, 3.5, 2.8, 1e-12, 200).unwrap();
    assert_close(x_q, 5.2, 1e-10, "inv_noncentral_chi_square_cdf");

    // Full 3-variable Dual2<3> gradient & Hessian of noncentral_chi_square_cdf wrt (x, df, ncp)!
    let (x0, df0, ncp0) = (5.2, 3.5, 2.8);
    let ncx_ad = noncentral_chi_square_cdf(
        Dual2::<3>::variable(x0, 0),
        Dual2::<3>::variable(df0, 1),
        Dual2::<3>::variable(ncp0, 2),
    );
    let h = 1e-5;
    let pts = [x0, df0, ncp0];
    let eval_pt = |p: [f64; 3]| noncentral_chi_square_cdf(p[0], p[1], p[2]);
    for a in 0..3 {
        let mut up = pts;
        let mut dn = pts;
        up[a] += h;
        dn[a] -= h;
        let g_fd = (eval_pt(up) - eval_pt(dn)) / (2.0 * h);
        assert_close(ncx_ad.d1[a], g_fd, 1e-9, &format!("ncx2 grad[{a}]"));
        let hh = 2e-4;
        for b in a..3 {
            let h_fd = if a == b {
                let (mut u2, mut d2) = (pts, pts);
                u2[a] += hh;
                d2[a] -= hh;
                (eval_pt(u2) - 2.0 * ncx_ad.val + eval_pt(d2)) / (hh * hh)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (pts, pts, pts, pts);
                pp[a] += hh;
                pp[b] += hh;
                pm[a] += hh;
                pm[b] -= hh;
                mp[a] -= hh;
                mp[b] += hh;
                mm[a] -= hh;
                mm[b] -= hh;
                (eval_pt(pp) - eval_pt(pm) - eval_pt(mp) + eval_pt(mm)) / (4.0 * hh * hh)
            };
            assert_close(ncx_ad.d2[a][b], h_fd, 1e-7, &format!("ncx2 hess[{a}][{b}]"));
        }
    }
}

#[test]
fn poisson_binomial_and_modified_bessel_match_quantlib_suites_and_ad() {
    // 1. Poisson & Binomial vs QuantLib 2bcbddf C++ oracle + exact PMF summation identity.
    assert_close(
        poisson_pmf(4, 3.2),
        0.178_092_786_661_747_16,
        1e-15,
        "pois_pmf",
    );
    assert_close(
        poisson_cdf(4, 3.2),
        0.780_612_511_067_305_9,
        1e-14,
        "pois_cdf",
    );
    let pois_sum: f64 = (0..=4).map(|k| poisson_pmf(k, 3.2)).sum();
    assert_close(pois_sum, poisson_cdf(4, 3.2), 1e-14, "pois sum == cdf");

    assert_close(
        binomial_pmf(3, 10, 0.35),
        0.252_219_624_972_656_3,
        1e-15,
        "binom_pmf",
    );
    // Exact rational sum 5_261_588_647_484 / 20^10 = 0.513827016355859375, plus QuantLib 1e-12 CF oracle.
    assert_close(
        binomial_cdf(3, 10, 0.35),
        5_261_588_647_484.0 / 10_240_000_000_000.0,
        2e-15,
        "binom_cdf exact rational",
    );
    assert_close(
        binomial_cdf(3, 10, 0.35),
        0.513_827_016_355_440_9,
        5e-13,
        "binom_cdf QuantLib 1e-12 CF oracle",
    );
    let binom_ad_sum: Dual2<1> = (0..=3)
        .map(|k| binomial_pmf(k, 10, Dual2::<1>::variable(0.35, 0)))
        .fold(Dual2::zero(), |acc, v| acc + v);
    let binom_ad_cdf = binomial_cdf(3, 10, Dual2::<1>::variable(0.35, 0));
    assert_close(binom_ad_cdf.val, binom_ad_sum.val, 1e-14, "binom AD val");
    assert_close(binom_ad_cdf.d1[0], binom_ad_sum.d1[0], 1e-13, "binom AD d1");
    assert_close(
        binom_ad_cdf.d2[0][0],
        binom_ad_sum.d2[0][0],
        1e-12,
        "binom AD d2",
    );

    // 2. Modified Bessel I_nu & K_nu across ALL QuantLib test-suite/functions.cpp benchmark regimes!
    let bessel_cases = [
        (-1.3, 2.0, 1.207_988_843_653_950_5, 0.160_824_363_611_043),
        (1.3, 2.0, 1.290_819_215_135_878_8, 0.160_824_363_611_043),
        (0.001, 2.0, 2.279_470_596_577_379_4, 0.113_893_896_360_336_2),
        (2.3, 0.1, 0.000_379_549_589_884_252, 572.096_866_928_290_2),
        (-10.0001, 1.1, 13_857.771_561_428_255, 69_288_858.947_442_34),
        // Integer & negative-integer orders + large arguments (regression cases):
        (0.0, 2.0, 2.279_585_302_336_067, 0.113_893_872_749_533_4),
        (1.0, 2.0, 1.590_636_854_637_329, 0.139_865_881_816_522_4),
        (-1.0, 2.0, 1.590_636_854_637_329, 0.139_865_881_816_522_4),
        (5.0, 2.0, 0.009_825_679_323_131_702, 9.431_049_100_596_468),
        (0.5, 13.0, 48_951.573_283_216_44, 7.857_058_697_340_969e-7),
        (2.3, 20.0, 38_035_457.612_159_77, 6.531_642_087_006_757e-10),
        (1.2, 30.0, 762_821_352_844.865_8, 2.183_426_121_339_329e-14),
    ];
    for (nu, x, exp_i, exp_k) in bessel_cases {
        let ci = modified_bessel_i(nu, x);
        let ck = modified_bessel_k(nu, x);
        assert!(
            ((ci - exp_i) / exp_i).abs() <= 2e-11,
            "I_{nu}({x}): got {ci}, expected {exp_i}"
        );
        assert!(
            ((ck - exp_k) / exp_k.max(exp_i * 1e-12)).abs() <= 2e-11,
            "K_{nu}({x}): got {ck}, expected {exp_k}"
        );
        // Exponentially weighted consistency.
        assert_close(
            modified_bessel_i_exp_weighted(nu, x),
            ci * (-x).exp(),
            1e-12 * (ci * (-x).exp()).abs().max(1.0),
            "I_exp_weighted",
        );
        assert_close(
            modified_bessel_k_exp_weighted(nu, x),
            ck * (-x).exp(),
            1e-12 * (ck * (-x).exp()).abs().max(1e-20),
            "K_exp_weighted",
        );
    }

    // Exact Wronskian identity: I_nu(x) K_{nu+1}(x) + I_{nu+1}(x) K_nu(x) = 1 / x, plus Dual2 ODE check!
    for (nu, x0) in [(0.75, 2.4), (2.0, 5.5), (1.3, 15.0), (2.0, 1.5), (0.3, 0.5)] {
        let wronskian = modified_bessel_i(nu, x0) * modified_bessel_k(nu + 1.0, x0)
            + modified_bessel_i(nu + 1.0, x0) * modified_bessel_k(nu, x0);
        assert_close(wronskian, 1.0 / x0, 1e-12, "Bessel Wronskian");

        // Modified Bessel differential equation: x^2 y'' + x y' - (x^2 + nu^2) y == 0!
        let x_ad = Dual2::<1>::variable(x0, 0);
        for y in [modified_bessel_i(nu, x_ad), modified_bessel_k(nu, x_ad)] {
            let residual = x0 * x0 * y.d2[0][0] + x0 * y.d1[0] - (x0 * x0 + nu * nu) * y.val;
            assert_close(
                residual / y.val.abs().max(1.0),
                0.0,
                1e-11,
                "Modified Bessel ODE residual via Dual2",
            );
        }
    }

    // Large integer/non-integer orders and smoothness across integer orders for 0 < x < 2.
    let k101 = modified_bessel_k(101.0, 1.5_f64);
    let k101_ref = 1.929_048_822_664_494e170_f64;
    assert!(
        ((k101 - k101_ref) / k101_ref).abs() < 1e-12,
        "K_101(1.5): got {k101:e}, expected {k101_ref:e}"
    );
    let k101_w = modified_bessel_k_exp_weighted(101.0, 1.5_f64);
    assert!(((k101_w - k101_ref * (-1.5_f64).exp()) / (k101_ref * (-1.5_f64).exp())).abs() < 1e-12);

    let k175 = modified_bessel_k(175.5, 1.5_f64);
    assert!(
        k175.is_infinite() && k175.is_sign_positive(),
        "K_175.5(1.5) should overflow to +inf, got {k175}"
    );

    let k2 = modified_bessel_k(2.0, 1.5_f64);
    let k2_a = modified_bessel_k(2.0 + 0.5e-8, 1.5_f64);
    let k2_b = modified_bessel_k(2.0 + 2.0e-8, 1.5_f64);
    let slope_a = (k2_a - k2) / 0.5e-8;
    let slope_b = (k2_b - k2) / 2.0e-8;
    assert!(
        ((slope_a - slope_b) / slope_b).abs() < 1e-5,
        "K_nu(1.5) must be smooth across nu = 2.0: slope_a={slope_a}, slope_b={slope_b}"
    );

    // Large-order, large-x Temme recurrence rescaling avoids intermediate overflow * underflow NaN.
    for (nu, x, expected) in [
        (1200.0_f64, 800.0_f64, 6.683_863_362_209_216e-6_f64),
        (1500.0_f64, 800.0_f64, 1.871_598_682_931_527e163_f64),
        (1100.0_f64, 720.0_f64, 4.557_221_329_072_375e5_f64),
    ] {
        let got = modified_bessel_k(nu, x);
        assert!(
            got.is_finite() && ((got - expected) / expected).abs() < 1e-11,
            "K_{nu}({x}): got {got:e}, expected {expected:e}"
        );
    }
    let kw_900 = modified_bessel_k_exp_weighted(900.0, 400.0_f64);
    let kw_900_ref = 1.136_784_798_336_369_4e3_f64;
    assert!(
        kw_900.is_finite() && ((kw_900 - kw_900_ref) / kw_900_ref).abs() < 1e-11,
        "exp(-400) K_900(400): got {kw_900:e}, expected {kw_900_ref:e}"
    );

    // Deep lower tail of binomial_cdf must not underflow to 0.0 via 1 - I_p(a, b).
    let bin_tail = binomial_cdf(10, 100, ql_ad::Dual::<1>::variable(0.5, 0));
    let expected_cdf: f64 = (0..=10).map(|j| binomial_pmf(j, 100, 0.5)).sum();
    assert!(
        ((bin_tail.val - expected_cdf) / expected_cdf).abs() < 1e-12,
        "binomial_cdf(10, 100, 0.5) got {:e}, expected {:e}",
        bin_tail.val,
        expected_cdf
    );
    assert!((expected_cdf - 1.531_645_087_718_992_6e-17).abs() < 1e-30);
    assert!(bin_tail.d[0] < -2.0e-15 && bin_tail.d[0].is_finite());
}

#[test]
fn incremental_statistics_and_autocovariances_match_quantlib_suites() {
    // 1. Unweighted dataset from QuantLib test-suite/stats.cpp.
    let data = [3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 7.0];
    let mut stats = IncrementalStatistics::new();
    stats.add_sequence(&data).unwrap();
    assert_eq!(stats.samples(), 10);
    assert_close(stats.weight_sum(), 10.0, 1e-15, "weight_sum");
    assert_close(stats.min().unwrap(), 2.0, 1e-15, "min");
    assert_close(stats.max().unwrap(), 7.0, 1e-15, "max");
    assert_close(stats.mean().unwrap(), 4.3, 1e-14, "mean");
    assert_close(
        stats.variance().unwrap(),
        2.233_333_333_333_333_4,
        1e-14,
        "variance",
    );
    assert_close(
        stats.standard_deviation().unwrap(),
        1.494_434_118_097_326_2,
        1e-14,
        "std",
    );
    assert_close(
        stats.skewness().unwrap(),
        0.359_543_071_406_797_9,
        1e-12,
        "skewness",
    );
    assert_close(
        stats.excess_kurtosis().unwrap(),
        -0.151_799_637_208_414,
        1e-12,
        "excess_kurtosis",
    );

    // Welford/Pébay shift-invariance at +1e8 offset!
    let mut shifted = IncrementalStatistics::new();
    for &x in &data {
        shifted.add(x + 1.0e8).unwrap();
    }
    assert_close(
        shifted.variance().unwrap(),
        stats.variance().unwrap(),
        5e-9,
        "shift var",
    );
    assert_close(
        shifted.skewness().unwrap(),
        stats.skewness().unwrap(),
        1e-8,
        "shift skew",
    );
    assert_close(
        shifted.excess_kurtosis().unwrap(),
        stats.excess_kurtosis().unwrap(),
        1e-7,
        "shift kurt",
    );

    // 2. Weighted dataset + downside risk matching C++ QuantLib 2bcbddf oracle!
    let vals = [-2.5, -1.2, -0.4, 0.8, 1.5, 2.9, 4.1];
    let wgts = [0.5, 1.5, 1.0, 2.0, 1.2, 0.8, 1.0];
    let mut wstats = IncrementalStatistics::new();
    wstats.add_weighted_sequence(&vals, &wgts).unwrap();
    assert_close(wstats.mean().unwrap(), 0.796_25, 1e-14, "wstats mean");
    assert_close(
        wstats.variance().unwrap(),
        4.067_421_093_75,
        1e-14,
        "wstats var",
    );
    assert_close(
        wstats.skewness().unwrap(),
        0.307_992_301_938_531_44,
        1e-13,
        "wstats skew",
    );
    assert_close(
        wstats.kurtosis().unwrap(),
        0.029_785_736_988_569_053,
        1e-13,
        "wstats kurt",
    );
    assert_close(
        wstats.downside_variance().unwrap(),
        2.7225,
        1e-14,
        "wstats dvar",
    );
    assert_close(
        wstats.semi_deviation().unwrap(),
        1.65,
        1e-14,
        "wstats semi_dev",
    );

    // 3. FFT convolutions, autocovariances, and autocorrelations from QuantLib test-suite/autocovariances.cpp!
    let seq: Vec<f64> = (1..=10).map(|i| i as f64).collect();
    let conv = convolutions(&seq, 5).unwrap();
    for (&c, &e) in conv.iter().zip(&[385.0, 330.0, 276.0, 224.0, 175.0, 130.0]) {
        assert_close(c, e, 1e-11, "convolutions");
    }

    let (mean_acov, acov) = autocovariances(&seq, 5).unwrap();
    assert_close(mean_acov, 5.5, 1e-14, "acov mean");
    let exp_acov = [
        8.25,
        6.416_666_666_666_667,
        4.25,
        1.75,
        -1.083_333_333_333_333_3,
        -4.25,
    ];
    for (&c, &e) in acov.iter().zip(&exp_acov) {
        assert_close(c, e, 1e-12, "autocovariances");
    }

    let (mean_acorf, acorf) = autocorrelations(&seq, 5).unwrap();
    assert_close(mean_acorf, 5.5, 1e-14, "acorf mean");
    let exp_acorf = [
        9.166_666_666_666_666,
        0.777_777_777_777_777_8,
        0.515_151_515_151_515_1,
        0.212_121_212_121_212_13,
        -0.131_313_131_313_131_33,
        -0.515_151_515_151_515_1,
    ];
    for (&c, &e) in acorf.iter().zip(&exp_acorf) {
        assert_close(c, e, 1e-12, "autocorrelations");
    }

    let norm_acorf = normalized_autocorrelations(&seq, 5).unwrap();
    assert_close(norm_acorf[0], 1.0, 1e-15, "norm_acorf[0]");
    assert_close(norm_acorf[1], exp_acorf[1], 1e-12, "norm_acorf[1]");
}

#[test]
fn temme_large_a_incomplete_gamma_and_boundary_ad_jets() {
    // Temme uniform asymptotic regime (a > 1e5, |x - a| <= 4*sqrt(a)) vs exact a = 99_999 series/CF recurrence:
    // P(a + 1, x) = P(a, x) - x^a e^{-x} / Gamma(a + 1).
    let a = 100_005.0_f64;
    let x = 98_898.0_f64;
    let p_temme = incomplete_gamma_p(a, x);
    // Cross-check continuity across the a = 1e5 threshold using exact forward recurrence from a_base = 99_995:
    let mut p_rec = incomplete_gamma_p(99_995.0, x);
    for k in 0..10 {
        let ak = 99_995.0 + k as f64;
        let term = (ak * x.ln() - x - libm::lgamma(ak + 1.0)).exp();
        p_rec -= term;
    }
    assert_close(
        p_temme,
        p_rec,
        1e-14,
        "Temme incomplete_gamma_p at a=100_005",
    );

    // Boundary AD derivatives on PlackettCopula(u=0, v=0.5), incomplete_gamma_p(1, x=0), and binomial_cdf(k=n-1, p=1):
    let pl = PlackettCopula {
        theta: Dual2::<2>::from_value(2.5),
    };
    let c_pl = pl.cdf(Dual2::variable(0.0, 0), Dual2::variable(0.5, 1));
    assert_close(c_pl.val, 0.0, 1e-15, "Plackett(0, 0.5)");
    assert_close(
        c_pl.d1[0],
        (2.5 * 0.5) / (1.0 + 1.5 * 0.5),
        1e-14,
        "dPlackett/du at u=0",
    );

    let ig0 = incomplete_gamma_p(Dual2::<1>::from_value(1.0), Dual2::variable(0.0, 0));
    assert_close(ig0.d1[0], 1.0, 1e-15, "dP(1,x)/dx at x=0");
    assert_close(ig0.d2[0][0], -1.0, 1e-15, "d2P(1,x)/dx2 at x=0");

    let bc1 = binomial_cdf(49, 50, Dual2::<1>::variable(1.0, 0));
    assert_close(bc1.val, 0.0, 1e-15, "binomial_cdf(49, 50, 1.0)");
    assert_close(
        bc1.d1[0],
        -50.0,
        1e-13,
        "d/dp binomial_cdf(49, 50, p) at p=1",
    );
}
