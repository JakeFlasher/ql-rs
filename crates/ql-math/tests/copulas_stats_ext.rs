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
fn gamma_cdf_jets_survive_underflow_and_subnormal_arguments() {
    for x in [1e-200, 1e-310] {
        let arg = Dual2::<1>::variable(x, 0);
        // Q(1,x) = exp(-x) and P'(2,x) = x exp(-x).
        let q = incomplete_gamma_q(Dual2::from_value(1.), arg);
        assert_eq!((q.d1[0], q.d2[0][0]), (-1., 1.));
        let p = incomplete_gamma_p(Dual2::from_value(2.), arg);
        assert_eq!((p.val, p.d2[0][0]), (0., 1.));
        assert_close(p.d1[0] / x, 1., 1e-13, "gamma tail slope");

        // With df=2 and ncp=1 the density begins exp(-1/2) (1/2 - x/8).
        let cdf = noncentral_chi_square_cdf(arg, Dual2::from_value(2.), Dual2::from_value(1.));
        let weight = (-0.5_f64).exp();
        assert_close(cdf.d1[0], weight / 2., 1e-15, "noncentral tail slope");
        assert_close(
            cdf.d2[0][0],
            -weight / 8.,
            1e-15,
            "noncentral tail curvature",
        );
    }
}

#[test]
fn noncentral_chi_square_tails_keep_subtraction_free_quantiles_and_shape_risk() {
    // At one degree of freedom X = (Z + m)^2.
    let tail = ql_math::try_noncentral_chi_square_sf_f64(39. * 39., 1., 4.).unwrap();
    assert_close(
        tail / 5.725_571_222_524_577e-300,
        1.,
        5e-13,
        "37-sigma tail",
    );
    let quantile = inv_noncentral_chi_square_cdf(1_f64.next_down(), 1., 100., 1e-12, 100).unwrap();
    assert_close(quantile, 331.587_206_856_477_85, 2e-12, "one-ulp tail");

    // Differentiate the individual regularized gamma integrals at 120 digits,
    // then sum with Poisson weights. Columns are F_df, F_df,df, F_x,df, F_df,ncp.
    let v = Dual2::<3>::variable;
    for (x, df, ncp, expected) in [
        (
            5.2,
            3.5,
            2.8,
            [
                -0.10346445616835474,
                0.003531394984631334,
                0.003969494724549352,
                0.00943530108975094,
            ],
        ),
        (
            0.2,
            0.25,
            0.,
            [
                -0.7844281627778429,
                0.5342244623686037,
                1.3702937073501638,
                0.3447793160055429,
            ],
        ),
        (
            110.,
            1.,
            1.,
            [
                -1.4175478560822787e-21,
                -1.6787352767060321e-21,
                6.456841109812721e-22,
                -6.488740739792241e-21,
            ],
        ),
    ] {
        let p = noncentral_chi_square_cdf(v(x, 0), v(df, 1), v(ncp, 2));
        let q = ql_math::noncentral_chi_square_sf(v(x, 0), v(df, 1), v(ncp, 2));
        assert_eq!((p + q).into_parts(), Dual2::from_value(1.).into_parts());
        for (actual, reference) in [p.d1[1], p.d2[1][1], p.d2[0][1], p.d2[1][2]]
            .into_iter()
            .zip(expected)
        {
            assert_close(actual / reference, 1., 2e-12, "analytic shape derivative");
        }
    }
}

#[test]
fn noncentral_chi_square_lower_tail_and_common_shift() {
    // At small x and df=1, F ~ sqrt(2x/pi) exp(-ncp/2).
    let c = Dual2::<1>::from_value;
    for x in [1e-180, 1e-300, f64::from_bits(1)] {
        let arg = Dual2::variable(1., 0) * x;
        let p = noncentral_chi_square_cdf(arg, c(1.), c(3.));
        let ref_p = x.sqrt() * std::f64::consts::FRAC_2_PI.sqrt() * (-1.5_f64).exp();
        assert_close(p.val / ref_p, 1., 1e-13, "lower tail");
        assert_close(p.d1[0] / ref_p, 0.5, 1e-13, "relative delta");
        assert_close(p.d2[0][0] / ref_p, -0.25, 1e-13, "relative gamma");
    }
    for (p, df, ncp) in [(0.45, 0.008, 1.), (1e-100, 1., 2.), (1e-300, 3., 1.)] {
        let x = inv_noncentral_chi_square_cdf(p, df, ncp, 1e-13, 100).unwrap();
        assert_close(
            noncentral_chi_square_cdf(x, df, ncp) / p,
            1.,
            3e-13,
            "inverse",
        );
    }
    // At df=3 and x=ncp=m², F=Φ(0)-Φ(-2m)-(φ(0)-φ(2m))/m.
    // The terms at 2m are negligible here.
    let x = Dual2::variable(1., 0) * 1e7;
    let p = noncentral_chi_square_cdf(x, c(3.), x);
    let d = 1. / (std::f64::consts::TAU * x.val).sqrt();
    assert_close(p.val, 0.5 - d, 4e-14, "common shift");
    assert_close(p.d1[0], 0.5 * d, 4e-14, "common slope");
    assert_close(p.d2[0][0], -0.75 * d, 4e-14, "common curvature");
}

#[test]
fn chi_square_extreme_tails_and_large_noncentrality() {
    for p in [1e-12, 1e-6, 0.01] {
        for df in [0.5, 1., 2., 3.5, 20., 200.] {
            let shape = Dual2::<1>::from_value(df);
            let q = inv_chi_square_cdf(Dual2::variable(p, 0), shape);
            let cdf = chi_square_cdf(q, shape);
            assert_close(cdf.val / p, 1., 1e-12, "small probability");
            assert_close(cdf.d1[0], 1., 1e-14, "inverse slope");
            assert_close(cdf.d2[0][0] * p, 0., 1e-12, "inverse scaled curvature");
        }
    }
    // Independent roots of the Poisson upper tail for even degrees of freedom.
    for (p, df, expected) in [
        (1e-100, 200., 7.901_597_617_080_129),
        (1e-300, 500., 12.064_381_876_567_975),
    ] {
        let x = inv_chi_square_cdf(p, df);
        assert_close(x, expected, 5e-14, "chi-square lower tail");
        assert_close(chi_square_cdf(x, df) / p, 1., 1e-12, "relative CDF");
    }
    let p = 1e-310;
    let tail = inv_chi_square_cdf(Dual2::<1>::variable(p, 0), Dual2::from_value(2.));
    assert_eq!((tail.val / p, tail.d1[0], tail.d2[0][0]), (2., 2., 2.));
    for p in [1e-155, 1e-310] {
        let q = inv_chi_square_cdf(Dual2::<1>::variable(p, 0), Dual2::from_value(1.));
        assert_eq!(q.val, p * (std::f64::consts::FRAC_PI_2 * p));
        assert_close(q.d1[0] / p, std::f64::consts::PI, 1e-13, "small χ² slope");
        assert_close(
            q.d2[0][0],
            std::f64::consts::PI,
            1e-13,
            "small χ² curvature",
        );
    }

    // With one degree of freedom X = (Z + sqrt(ncp))^2.
    for ncp in [1e12, 2e12, 1e40, 1e300] {
        let cdf = noncentral_chi_square_cdf(
            Dual2::<1>::variable(ncp, 0),
            Dual2::from_value(1.),
            Dual2::from_value(ncp),
        );
        assert_close(cdf.val, 0.5, 1e-14, "noncentral median");
        let pdf_at_zero = std::f64::consts::TAU.sqrt().recip();
        assert_close(
            cdf.d1[0] * (2. * ncp.sqrt()),
            pdf_at_zero,
            1e-14,
            "scaled density",
        );
        assert!(cdf.all_lanes_finite());
        assert_eq!(noncentral_chi_square_cdf(1., 1., ncp), 0.);
        assert_eq!(noncentral_chi_square_cdf(f64::MAX, 1., ncp), 1.);
    }
}

#[test]
fn large_gamma_tails_outside_four_standard_deviations_are_resolved() {
    // Independent integration of the density in standard-deviation units.
    let a: f64 = 1e12;
    for (z, lower, upper) in [
        (5., 2.866_396_783_250_204e-7, 2.866_634_658_372_596e-7),
        (
            12.,
            1.775_459_287_850_324_6e-33,
            1.777_505_507_114_341_6e-33,
        ),
    ] {
        let x = a - z * a.sqrt();
        assert_close(
            incomplete_gamma_p(a, x) / lower,
            1.,
            1e-12,
            "gamma lower tail",
        );
        assert_close(
            incomplete_gamma_q(a, a + z * a.sqrt()) / upper,
            1.,
            1e-12,
            "gamma upper tail",
        );
        assert_close(
            inv_chi_square_cdf(lower, 2. * a) / (2. * x),
            1.,
            2e-15,
            "large chi square",
        );
    }
    let x = Dual2::<1>::variable(1e308, 0);
    let p = incomplete_gamma_p(Dual2::from_value(x.val), x);
    assert_close(
        p.d1[0] * x.val.sqrt(),
        1. / std::f64::consts::TAU.sqrt(),
        1e-14,
        "central density",
    );
}

#[test]
fn poisson_masses_keep_zero_jets_and_representable_tails() {
    assert_eq!(poisson_cdf(u64::MAX, 1.), 1.);
    assert_eq!(poisson_pmf(2, 1e200), 0.);
    assert!(poisson_pmf(2, 750.) > 0.);
    let k = 1_000_000_000_000_000_000;
    let at_mode = poisson_pmf(k, Dual2::<1>::variable(k as f64, 0));
    assert_close(
        at_mode.val * (std::f64::consts::TAU * k as f64).sqrt(),
        1.,
        1e-14,
        "central Poisson mass",
    );
    assert_eq!(at_mode.d1[0], 0.);
    assert_close(
        at_mode.d2[0][0] / at_mode.val * k as f64,
        -1.,
        1e-14,
        "curvature",
    );
    for rate in [0., 1e-200, 1e-310] {
        let x = Dual2::<1>::variable(rate, 0);
        assert_eq!(poisson_pmf(1, x).d1[0], 1.);
        assert_eq!(poisson_pmf(2, x).d2[0][0], 1.);
        assert_eq!(poisson_cdf(0, x).d1[0], -1.);
        assert_eq!(poisson_cdf(1, x).d2[0][0], -1.);
    }
}

#[test]
fn adjacent_integer_poisson_counts_above_f64_precision_remain_distinct() {
    let k = 1_000_000_000_000_000_000_u64;
    let x = k as f64;
    let p = poisson_pmf(k, x);
    for j in [k - 1, k, k + 1] {
        let increment = poisson_cdf(j, x) - poisson_cdf(j - 1, x);
        assert_close(increment, p, 2e-16, "adjacent CDF cells");
    }
    let shifted = x + x.sqrt();
    let ratio = poisson_pmf(k + 1, shifted) / poisson_pmf(k, shifted);
    assert_close(ratio, shifted / x, 1e-15, "adjacent mass ratio");
}

#[test]
fn nested_poisson_risk_retains_the_shifted_counts_and_tail_scale() {
    use ql_ad::Jet1;
    for rate in [0., 1e-310, 1e-22, 0.125, 3.2, 20.] {
        let x: Jet1<Jet1<Dual2<1>>> = Jet1::variable(Jet1::variable(Dual2::variable(rate, 0)));
        // dP_k/dλ = P_{k-1} − P_k, dF_k/dλ = −P_k.
        let mut previous = Jet1::zero();
        for k in 0..=24 {
            let p = poisson_pmf(k, x);
            let f = poisson_cdf(k, x);
            for (slope, target) in [(p.dv, (previous - p).v), (f.dv, -p.v)] {
                assert_close(slope.v.d2[0][0], target.v.d2[0][0], 3e-14, "third");
                assert_close(slope.dv.d2[0][0], target.dv.d2[0][0], 3e-14, "fourth");
            }
            previous = p;
        }
    }
    let rate = Dual2::<1> {
        val: 800.,
        d1: [1e200],
        d2: [[0.]],
    };
    for p in [poisson_cdf(0, rate), poisson_pmf(0, rate)] {
        assert_eq!(p.val, 0.);
        let slope = (-800. + 1e200_f64.ln()).exp();
        assert_close(p.d1[0] / slope, -1., 1e-13, "scaled tail slope");
        assert_close(
            p.d2[0][0] / (slope * 1e200),
            1.,
            1e-13,
            "scaled tail Hessian",
        );
    }
}

#[test]
fn nested_modified_bessel_jets_match_adjacent_orders_and_exponential_weighting() {
    use ql_ad::Jet1;
    let t = Jet1::<Jet1<Dual2<1>>>::variable(Jet1::variable(Dual2::variable(1., 0)));
    // Independent 84-digit adjacent-order derivatives, with x scaled by t.
    for (out, third, fourth) in [
        (
            modified_bessel_k(1., t),
            -6.4993555945407095,
            25.155373501681424,
        ),
        (
            modified_bessel_k(1.3, t),
            -11.331798258142511,
            47.91356162899697,
        ),
        (
            modified_bessel_i_exp_weighted(20., t * 50.),
            -0.01268258438718067,
            -0.004800551069498949,
        ),
        (modified_bessel_i(3., t - 1.), 0.125, 0.),
        (modified_bessel_i_exp_weighted(0., t - 1.), -2.5, 4.375),
    ] {
        assert!(out.all_lanes_finite());
        assert_close(out.v.dv.d2[0][0], third, 2e-11, "third derivative");
        assert_close(out.dv.dv.d2[0][0], fourth, 2e-11, "fourth derivative");
    }
}

#[test]
fn modified_bessel_derivatives_keep_the_input_scale_through_the_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let t = Dual2::<1>::variable(1., 0);
    // K_{1/2}(x) = sqrt(π/(2x)) exp(−x) and the large-x limit of
    // exp(−x) I_{1/2}(x) is 1/sqrt(2πx).
    // Equal large argument and order decay exponentially.
    assert_eq!(modified_bessel_k(1e20, 1e20), 0.);
    let tiny = modified_bessel_k(0.5, t * 1e-160);
    let huge = modified_bessel_i_exp_weighted(0.5, t * 1e160);
    for a in [tiny, huge] {
        assert_close(a.d2[0][0] / a.val, 0.75, 2e-13, "relative curvature");
    }
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|g| g.input(1.));
    let y: TapeVar = modified_bessel_k(0.5, x * 1e-160);
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&y, &[x]);
    assert_close(g[0] / tiny.val, -0.5, 2e-13, "scaled adjoint");
    assert_close(h[0][0] / tiny.val, 0.75, 2e-13, "scaled Hessian");
    let far = modified_bessel_k(0.5, (t - 1.) * 1e95 + 820.);
    assert_eq!(far.val, 0.);
    assert_close(
        far.d2[0][0] / 3.312894761935822e-168,
        1.,
        2e-13,
        "underflowed K",
    );
    // At 84 decimal digits, the seed contracts K' and K'' back into
    // range even though K itself is greater than f64::MAX.
    let k = modified_bessel_k(80., (t - 1.) * 1e-250 + 1e-4);
    assert_eq!(k.val, f64::INFINITY);
    assert_close(k.d1[0] / -4.326108225817927e216, 1., 2e-13, "large K");
    assert_close(k.d2[0][0] / 3.5041476629151905e-28, 1., 2e-13, "large K");
    // Reflection brings the value back into range near an integer order.
    let i = modified_bessel_i(-56_f64.next_up(), t * 1e-4);
    assert_close(i.val / 6.500558516778183e299, 1., 2e-13, "reflected I");
    assert_close(
        i.d2[0][0] / 2.0749782785621562e303,
        1.,
        2e-13,
        "reflected I",
    );
}

#[test]
fn modified_bessel_transition_preserves_large_order_slopes_and_curvature() {
    use ql_ad::Jet1;
    // Near the zero of the Debye exponent both I and K remain finite.
    // In the last case one binary64 spacing exceeds one order.
    for x in [4096., 1e12, 1e16] {
        let order = 1.508_879_561_538_32 * x;
        let z = Dual2::<1>::variable(x, 0);
        let i = modified_bessel_i(order, z);
        let k = modified_bessel_k(order, z);
        assert_close(
            x * (i.d1[0] * k.val - i.val * k.d1[0]),
            1.,
            3e-13,
            "Wronskian",
        );
    }
    let z = Jet1::<Dual2<1>>::variable(Dual2::variable(4096., 0));
    // 84-digit differentiated power series.
    let i = modified_bessel_i(6180.370684060958, z);
    assert_close(i.dv.d2[0][0], 0.027471272259174697, 1e-14, "large-order I");
}

#[test]
fn bessel_i_origin_and_transition_jets() {
    let zero = Dual2::<1>::variable(0., 0);
    for (nu, value, first, second) in [
        (0., 1., 0., 0.5),
        (1., 0., 0.5, 0.),
        (-1., 0., 0.5, 0.),
        (2., 0., 0., 0.25),
    ] {
        let i = modified_bessel_i(nu, zero);
        assert_eq!((i.val, i.d1[0], i.d2[0][0]), (value, first, second));
        let w = modified_bessel_i_exp_weighted(nu, zero);
        assert_eq!(w.d1[0], first - value);
        assert_eq!(w.d2[0][0], second - 2. * first + value);
    }

    // High-precision exp(-x) I_nu(x) jets on both sides of the expansion switch.
    let check = |nu, x, value, first, second| {
        let w = modified_bessel_i_exp_weighted(nu, Dual2::<1>::variable(x, 0));
        for (v, r) in [(w.val, value), (w.d1[0], first), (w.d2[0][0], second)] {
            assert_close(v / r, 1., 5e-11, "scaled Bessel jet");
        }
    };
    // I_{-1/2}(x) = sqrt(2 / (π x)) cosh(x).
    let x = 1e8;
    let w = 1. / (std::f64::consts::TAU * x).sqrt();
    check(-0.5, x, w, -0.5 * w / x, 0.75 * w / x / x);
    check(
        20.,
        49.9999,
        1.049620108486e-3,
        7.179446753849e-5,
        1.922617662561e-6,
    );
    check(
        20.,
        50.,
        1.049627287943e-3,
        7.179465979975e-5,
        1.922607516498e-6,
    );
    check(
        50.,
        50.,
        3.404398250334e-12,
        1.393217265692e-12,
        5.220114086297e-13,
    );
    check(
        100.5,
        100.,
        1.108912885485e-22,
        4.605011881643e-23,
        1.833332200972e-23,
    );
    check(
        200.,
        4096.,
        4.724188546457e-5,
        5.052972674735e-8,
        2.797876813730e-11,
    );
    check(
        25000.,
        1e8,
        1.752830052689e-6,
        4.601178855306e-14,
        1.999321787989e-22,
    );
    check(
        30000.,
        1e8,
        4.431848467336e-7,
        1.772739361451e-14,
        3.323886267405e-22,
    );
    let small = 1e-310;
    assert_close(
        modified_bessel_k(0.5, small) * small.sqrt(),
        std::f64::consts::FRAC_PI_2.sqrt(),
        1e-13,
        "K half order",
    );
    for (nu, x, value) in [
        (0., 710., 3.345334558619656e306),
        (1200., 800., 51.86934383202861),
        (6144., 4096., 3.780_875_813_563_093e16),
    ] {
        assert_close(
            modified_bessel_i(nu, x) / value,
            1.,
            1e-11,
            "unscaled Bessel",
        );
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
fn statistics_ignore_common_weight_scale_and_detect_constant_series() {
    for weight in [1e-200, 1e200] {
        let mut stats = IncrementalStatistics::new();
        stats
            .add_weighted_sequence(&[1., 2., 3., 4.], &[weight; 4])
            .unwrap();
        assert_close(stats.kurtosis().unwrap(), -1.2, 1e-14, "scaled weights");
    }
    assert_eq!(
        normalized_autocorrelations(&[1.1; 24], 2),
        Err(ql_math::MathError::Singular)
    );
    let (_, cov) = autocovariances(&[1e16, 1e16 + 2.], 1).unwrap();
    assert_eq!(cov, [1., -1.]);
    let mut stats = IncrementalStatistics::new();
    stats.add_weighted(1.0, f64::MAX).unwrap();
    let before = stats.clone();
    assert!(stats.add_weighted(2.0, f64::MAX).is_err());
    assert_eq!(stats, before);
}

#[test]
fn weighted_moments_and_normalized_lags_preserve_scale_and_small_spreads() {
    let mut shifted = IncrementalStatistics::new();
    shifted.add_sequence(&[1e16, 1e16 + 2., 1e16 + 4.]).unwrap();
    assert_eq!(shifted.variance().unwrap(), 4.);
    assert_eq!(shifted.skewness().unwrap(), 0.);

    let data = [-2., -1., 1., 2.];
    let lags = normalized_autocorrelations(&data, 3).unwrap();
    for scale in [1e-200, 1e-100, 1e100, 1e200] {
        let values = data.map(|x| x * scale);
        let mut stats = IncrementalStatistics::new();
        stats.add_weighted_sequence(&values, &[scale; 4]).unwrap();
        assert_close(stats.mean().unwrap() / scale, 0., 1e-14, "scaled mean");
        assert_close(
            stats.standard_deviation().unwrap() / scale,
            (10_f64 / 3.).sqrt(),
            1e-14,
            "scaled stdev",
        );
        assert_close(
            stats.downside_deviation().unwrap() / scale,
            5_f64.sqrt(),
            1e-14,
            "scaled downside",
        );
        assert_close(stats.skewness().unwrap(), 0., 1e-14, "scaled skew");
        assert_close(stats.kurtosis().unwrap(), -3.3, 1e-13, "scaled kurtosis");
        for (lag, expected) in normalized_autocorrelations(&values, 3)
            .unwrap()
            .iter()
            .zip(&lags)
        {
            assert_close(*lag, *expected, 1e-13, "scaled correlation");
        }
    }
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
    // Temme uniform asymptotic regime vs exact a = 99_999 series/CF recurrence.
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

#[test]
fn lower_bound_keeps_binary_support_and_agrees_across_copulas() {
    use ql_math::GaussianCopula;
    let u = 0.5_f64.next_up();
    let v = 0.5_f64.next_down();
    for (a, b, exact) in [
        (1e-200, 1., 1e-200),
        (u, v, 2_f64.powi(-54)),
        (v, u, 2_f64.powi(-54)),
    ] {
        assert_eq!(MinCopula.try_cdf(a, b), Ok(exact));
        assert_eq!(MinCopula.cdf(a, b), exact);
        assert_eq!(GaussianCopula { rho: -1. }.try_cdf(a, b), Ok(exact));
        assert_eq!(PlackettCopula { theta: 0. }.try_cdf(a, b), Ok(exact));
    }
    let seed = Dual2::<1>::variable(0.5, 0);
    // The lower support is the closed, active side of max(u+v-1,0).
    for (v, slope) in [(v, 0.), (0.5, 1.), (u, 1.)] {
        let q = MinCopula.try_cdf(seed, Dual2::from_value(v)).unwrap();
        assert_eq!(q.d1, [slope]);
    }
}

#[test]
fn amh_and_fgm_retain_rare_joint_mass_and_mixed_risk() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_math::FarlieGumbelMorgensternCopula;
    for (u, v) in [(0.001, 1.), (1., 0.001)] {
        assert_eq!(AliMikhailHaqCopula { theta: 1. }.cdf(u, v), 0.001);
        assert_eq!(
            FarlieGumbelMorgensternCopula { theta: -1. }.cdf(u, v),
            0.001
        );
    }
    let tiny = FarlieGumbelMorgensternCopula { theta: 1. }.cdf(1.5e-162, 1.5e-162);
    assert_eq!(tiny, f64::from_bits(1));
    let p = 1e-200;
    let variable = Dual2::<3>::variable;
    let amh = AliMikhailHaqCopula {
        theta: variable(1., 0),
    };
    let out = amh.try_cdf(variable(p, 1), variable(p, 2)).unwrap();
    // At theta=1, C(p,p)=p/(2-p), C_theta=(1-p)^2/(2-p)^2.
    assert_eq!(out.val, p * 0.5);
    assert_eq!(out.d1, [0.25, 0.25, 0.25]);
    for (x, y) in [
        (out.d2[0][0] * p, 0.25),
        (out.d2[0][1], -0.125),
        (out.d2[1][1] * p, -0.25),
        (out.d2[1][2] * p, 0.25),
    ] {
        assert_close(x, y, 1e-15, "AMH Hessian");
    }
    let _guard = TapeScope::guard_with_capacity(128);
    let t = TapeScope::with_active(|t| t.input(1.));
    let r = AliMikhailHaqCopula { theta: t }
        .try_cdf(TapeVar::from_f64(p), TapeVar::from_f64(p))
        .unwrap();
    assert_eq!(TapeScope::gradient_from(r).gradient(t), 0.25);
    let p = 1e-80;
    let f = FarlieGumbelMorgensternCopula {
        theta: variable(-1., 0),
    }
    .cdf(variable(p, 1), variable(p, 2));
    assert_close(f.val / 2e-240, 1., 1e-15, "FGM tail");
    assert_close(f.d1[1] / 3e-160, 1., 1e-15, "FGM slope");
    assert_close(f.d2[1][2] / 4e-80, 1., 1e-15, "FGM density");
}

#[test]
fn clayton_coincident_logs_keep_the_raw_margin_gap() {
    use ql_math::ClaytonCopula;
    let t = Dual2::<1>::variable(1e16, 0);
    let c = Dual2::<1>::from_value;
    for (u, h, dh, d2h) in [
        (
            0.1_f64,
            0.8002374013812725,
            2.2184685035095502e-17,
            -1.848707904927604e-33,
        ),
        (
            1e-200,
            0.8100627193172923,
            2.2316288663641743e-17,
            -2.0072183866723884e-33,
        ),
    ] {
        let v = u.next_up();
        let cp = ClaytonCopula { theta: t };
        let got = cp.try_conditional_cdf_v_given_u(c(u), c(v)).unwrap();
        assert!(cp.try_cdf(c(u), c(v)).unwrap().val <= u);
        // High-precision evaluation of [1+(u/v)^theta*(1-v^theta)]^(-1-1/theta).
        assert_close(got.val, h, 5e-15, "Clayton conditional");
        assert_close(got.d1[0] / dh, 1., 2e-13, "Clayton theta risk");
        assert_close(got.d2[0][0] / d2h, 1., 2e-13, "Clayton theta curvature");
        let flipped = ClaytonCopula { theta: 1e18 }
            .try_conditional_cdf_v_given_u(v, u)
            .unwrap();
        assert!(flipped > 0. && flipped < 1e-60);
    }
}

#[test]
fn frank_extreme_dependence_resolves_the_transition_in_both_orientations() {
    use ql_math::FrankCopula;
    let x = Dual2::<2>::variable(0.5, 0);
    let y = Dual2::<2>::variable(0.5, 1);
    for t in [1e12, 1e16, 1e100, 1.7e308] {
        for theta in [t, -t] {
            let f = FrankCopula {
                theta: Dual2::<2>::from_value(theta),
            };
            let q = f.cdf(x, y);
            let h = f.conditional_cdf_v_given_u(x, y);
            assert!(
                q.all_lanes_finite() && h.all_lanes_finite(),
                "{theta} {q:?} {h:?}"
            );
            assert_eq!(h.val, 0.5);
            assert_close(q.d1[0], h.val, 1e-15, "Frank marginal");
            assert_close(q.d2[0][1] / t, 0.25, 1e-15, "Frank density");
            assert_close(h.d1[0] / theta, -0.25, 1e-15, "Frank diagonal slope");
            assert_eq!(h.d2[0][0], 0.);
        }
    }
    let f = FrankCopula { theta: -1.7e308 };
    assert_close(f.cdf(0.8, 0.9), 0.7, 2e-16, "negative Frank upper quadrant");
    assert_eq!(f.conditional_cdf_v_given_u(0.8, 0.9), 1.);
    let f = FrankCopula { theta: -1e16 };
    let delta = 1e16 * 2_f64.powi(-54);
    let (u, v) = (0.5_f64.next_up(), 0.5_f64.next_down());
    assert_close(
        f.conditional_cdf_v_given_u(u, v),
        1. / (1. + (-delta).exp()),
        2e-15,
        "negative Frank off the lower support",
    );
}

#[test]
fn gamma_shape_jets_match_expansion_and_preserve_both_tails() {
    // Independent high-precision differentiation of the regularized upper integral.
    for (a, x, q, da, daa, dax) in [
        (
            1e-20,
            0.1,
            1.8229239584193907e-20,
            1.8229239584193906,
            -1.8661373277379083,
            -9.048374180359597,
        ),
        (
            1e-20,
            2.,
            4.890051070806112e-22,
            0.04890051070806112,
            0.1527724554343462,
            -0.06766764161830635,
        ),
        (
            0.01,
            0.1,
            0.018135316050987345,
            1.8040788041768872,
            -1.902407544397261,
            -8.737980451010339,
        ),
        (
            1.,
            1.,
            0.36787944117144233,
            0.4317297106348987,
            -0.033618035299959194,
            -0.21234577623937842,
        ),
        (
            1.,
            2.,
            0.1353352832366127,
            0.2208254262118595,
            0.14856186245701777,
            -0.17192491550379838,
        ),
        (
            5.,
            15.,
            0.0008566412107753004,
            0.0010983446891486262,
            0.0012232898572016513,
            -0.0007755622400331172,
        ),
    ] {
        let arg = Dual2::<2>::variable(a, 0);
        let point = Dual2::variable(x, 1);
        let out = incomplete_gamma_q(arg, point);
        assert_close(out.val / q, 1., 2e-13, "upper gamma");
        assert_close(out.d1[0] / da, 1., 2e-12, "shape gradient");
        assert_close(out.d2[0][0] / daa, 1., 2e-12, "shape curvature");
        assert_close(out.d2[0][1] / dax, 1., 2e-12, "mixed derivative");
        let sum = out + incomplete_gamma_p(arg, point);
        assert_close(sum.val, 1., 1e-15, "gamma mass");
        assert_eq!(sum.d1, [0.; 2]);
        assert_eq!(sum.d2, [[0.; 2]; 2]);
    }
    for a in [1e12, 1e30, 1e308] {
        let q = incomplete_gamma_q(Dual2::<1>::variable(a, 0), Dual2::from_value(a));
        assert!(q.all_lanes_finite(), "{a} {q:?}");
        if a < 1e100 {
            let scaled = (q.d2[0][0] * a) * a * (a.sqrt() * std::f64::consts::TAU.sqrt());
            assert_close(scaled, -1. / 12., 1e-12, "central shape curvature");
        }
        assert_close(
            q.d1[0] * (a.sqrt() * std::f64::consts::TAU.sqrt()),
            1.,
            2e-12,
            "central shape slope",
        );
    }
}

#[test]
fn gamma_shape_curvature_retains_the_diagonal_cancellation() {
    // Differentiate the normalized integral twice in a at fixed x.
    for (a, expected) in [
        (1e4, 3.3246021083087075e-12),
        (1e5, 1.05130784574611e-14),
        (110000., 8.284152668510772e-15),
    ] {
        let p = incomplete_gamma_p(Dual2::<1>::variable(a, 0), Dual2::from_value(a));
        assert_close(p.d2[0][0] / expected, 1., 2e-12, "central shape curvature");
    }
}

#[test]
fn large_gamma_and_chi_square_jets_follow_the_moving_mean() {
    use ql_ad::Jet1;
    let t = Jet1::<Jet1<Dual2<1>>>::variable(Jet1::variable(Dual2::variable(1., 0)));
    let a = t * 1e6;
    let p = incomplete_gamma_p(a, a - 1. / 3.);
    let median = inv_chi_square_cdf(Jet1::from_f64(0.5), a);
    // Independent 112-digit integration in standard-deviation units,
    // differentiating at the exact binary64 displacement x−a.
    for (out, second, fourth) in [
        (p, -2.9562929370372436e-11, -4.6553520957186656e-10),
        (median, 1.5802503750747392e-7, 1.896303219286534e-6),
    ] {
        assert_close(out.v.v.d2[0][0] / second, 1., 1e-8, "joint curvature");
        assert_close(out.dv.dv.d2[0][0] / fourth, 1., 1e-8, "fourth derivative");
    }
    let back = chi_square_cdf(median, a);
    assert_close(back.dv.dv.d2[0][0], 0., 1e-12, "inverse round trip");
    let shape = Dual2::<2>::variable(1e30, 0);
    let fixed = incomplete_gamma_p(shape, Dual2::variable(shape.val, 1));
    let scaled = fixed.d2[0][0] * 1e75 * std::f64::consts::TAU.sqrt();
    assert_close(scaled, 1. / 12., 1e-13, "fixed observation");
}

#[test]
fn nested_gamma_derivatives_cover_moving_shape_and_integer_fraction_termination() {
    use ql_ad::Jet1;
    let t = Jet1::<Jet1<Dual2<1>>>::variable(Jet1::variable(Dual2::variable(0., 0)));
    // Independent 114-digit regularized incomplete gamma evaluations.
    for (a, x, da, dx, third, fourth) in [
        (
            0.6,
            2.4,
            0.15,
            0.25,
            -0.0004397909727315159,
            0.0001690730759756271,
        ),
        (1., 2., 1., 1., -0.0699001053812459, 0.11386624923137033),
        (0.1, 0.2, 0.3, 0.5, -2.2609575676981173, 14.499064902376562),
        (1., 2., 0., 1., (-2_f64).exp(), -(-2_f64).exp()),
        (1., 1e-250, 0., 1., 1., -1.),
        (3., 0., 0., 1., 1., -3.),
    ] {
        let (shape, point) = (t * da + a, t * dx + x);
        for (f, s) in [
            (incomplete_gamma_p(shape, point), 1.),
            (incomplete_gamma_q(shape, point), -1.),
        ] {
            assert!(f.all_lanes_finite());
            assert_close(f.v.dv.d2[0][0] / third, s, 3e-11, "gamma third derivative");
            assert_close(
                f.dv.dv.d2[0][0] / fourth,
                s,
                3e-11,
                "gamma fourth derivative",
            );
        }
    }
}

#[test]
fn nested_chi_square_quantile_preserves_boundaries_and_joint_inverse_risk() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let t = J::variable(Jet1::variable(Dual2::variable(0., 0)));
    let c = J::from_f64;
    let (p, df) = (t * 0.075 + 0.27, t * 1.71 + 5.7);
    let x = inv_chi_square_cdf(p, df);
    assert_close(
        x.v.dv.d2[0][0],
        -0.1079121182733184,
        2e-12,
        "inverse third derivative",
    );
    assert_close(
        x.dv.dv.d2[0][0],
        0.09871433289012951,
        2e-12,
        "inverse fourth derivative",
    );
    let r = chi_square_cdf(x, df) - p;
    assert!(r.v.dv.d2[0][0].abs() < 2e-12 && r.dv.dv.d2[0][0].abs() < 2e-12);
    // F⁻¹(p) = −2 log(1−p) at df=2. At df=1 the p⁴ term survives
    // even when the p² term underflows.
    for (df, d3, d4) in [(2., 4., 12.), (1., 0., 2. * std::f64::consts::PI.powi(2))] {
        let y = inv_chi_square_cdf(t + 1e-250, c(df));
        assert_close(y.v.dv.d2[0][0], d3, 1e-13, "tiny-p third derivative");
        assert_close(y.dv.dv.d2[0][0], d4, 1e-13, "tiny-p fourth derivative");
    }
    assert_eq!(inv_chi_square_cdf(t, df).val(), 0.);
    assert_eq!(inv_chi_square_cdf(t + 1., df).val(), f64::INFINITY);
    assert!(inv_chi_square_cdf(t - 1., df).val().is_nan());
    assert!(inv_chi_square_cdf(p, -df).val().is_nan());
}

#[test]
fn chi_square_inverse_keeps_tiny_and_mixed_shape_jets() {
    for (df, first, second) in [
        (1.2, 2.763007779394197e-200, 1.842005186262798e100),
        (1.5, 2.382843267780425e-100, 7.942810892601417e199),
    ] {
        let out = inv_chi_square_cdf(Dual2::<1>::variable(1e-300, 0), Dual2::from_value(df));
        assert_eq!(out.val, 0.);
        assert_close(out.d1[0] / first, 1., 5e-13, "tiny inverse slope");
        assert_close(out.d2[0][0] / second, 1., 5e-13, "tiny inverse curvature");
    }
    // A rerounded chi-square root has lost all quantile information.
    // Cornish–Fisher gives the finite limiting probability derivatives.
    for df in [1e40, f64::MAX] {
        let v = Dual2::<2>::variable;
        let y = inv_chi_square_cdf(v(0.9, 0), v(df, 1));
        assert_eq!(y.val, df);
        assert!(y.all_lanes_finite());
        let phi = ql_math::norm_pdf(ql_math::inv_norm_cdf_f64(0.9));
        let scale = df.sqrt() * std::f64::consts::SQRT_2;
        assert_close(y.d1[0] / scale * phi, 1., 2e-14, "large inverse slope");
        assert_close(y.d2[0][1] * scale * phi, 1., 2e-14, "large inverse mixed");
        let median = inv_chi_square_cdf(v(0.5, 0), v(df, 1));
        assert_close(
            median.d2[0][0],
            8. * std::f64::consts::PI / 3.,
            2e-14,
            "median curvature",
        );
    }
    for (p, df) in [(0.8, 0.04), (0.85, 2.), (0.35, 4.5), (0.6, 2e12)] {
        let d = Dual2::<2>::variable(df, 1);
        let x = inv_chi_square_cdf(Dual2::variable(p, 0), d);
        let back = chi_square_cdf(x, d);
        assert_close(back.d1[0], 1., 5e-13, "inverse slope");
        assert_close(back.d1[1], 0., 5e-13, "inverse shape");
        for row in back.d2 {
            for y in row {
                assert_close(y, 0., 1e-9, "inverse curvature");
            }
        }
    }
}

#[test]
fn binomial_large_counts_preserve_the_poisson_limit_and_central_mass() {
    use ql_math::try_incomplete_beta_f64;
    let tiny = Dual2::<1>::variable(1e-310, 0);
    let pk = binomial_pmf(1, 100, tiny);
    assert_eq!((pk.d1[0], pk.d2[0][0]), (100., -19800.));
    assert_eq!(binomial_cdf(1, 100, tiny).d2[0][0], -9900.);
    let small = binomial_pmf(2, 32, Dual2::<1>::variable(1e-162, 0));
    assert_eq!(small.val, 496. * 1e-162 * 1e-162);
    assert_eq!(small.d2[0][0], 992.);
    let n = 1_000_000_000_000_000_000_u64;
    let nf = n as f64;
    let p = Dual2::<1>::variable(1. / nf, 0);
    let p1 = binomial_pmf(1, n, p);
    let c0 = binomial_cdf(0, n, p);
    let c1 = binomial_cdf(1, n, p);
    let e = (-1_f64).exp();
    for x in [
        c0.val,
        p1.val,
        0.5 * c1.val,
        -c0.d1[0] / nf,
        c0.d2[0][0] / (nf * nf),
        -p1.d2[0][0] / (nf * nf),
    ] {
        assert_close(x, e, 2e-14, "Poisson limit");
    }
    assert!(p1.d1[0].abs() / nf < 1e-14);
    for a in [1e6, 1e12, 1e18, 1e308] {
        assert_eq!(try_incomplete_beta_f64(a, a, 0.5).unwrap(), 0.5);
    }
    // Resolve the mean offset in the supplied binary64 value of 1/3.
    let skewed = try_incomplete_beta_f64(1e12, 2e12, 1. / 3.).unwrap();
    assert_close(skewed, 0.500_000_054_262_045_1, 1e-14, "large skewed beta");
    // I_x(1/2,b) / b → 2 atanh(sqrt(x)).
    for b in [1e-20, 1e-300] {
        let q = try_incomplete_beta_f64(0.5, b, 0.75).unwrap();
        assert_close(q / b, 2. * 0.75_f64.sqrt().atanh(), 2e-14, "beta tail");
    }
    // Even n has a central atom. Odd n has none even above 2^53.
    let pk = binomial_pmf(n / 2, n, 0.5);
    assert_close(
        pk * (nf * std::f64::consts::FRAC_PI_2).sqrt(),
        1.,
        1e-13,
        "central binomial mass",
    );
    assert_close(
        binomial_cdf(n / 2, n, 0.5),
        0.5 + 0.5 * pk,
        2e-15,
        "even CDF",
    );
    assert_close(binomial_cdf(n / 2, n + 1, 0.5), 0.5, 2e-15, "odd CDF");
    assert_close(
        binomial_cdf(n / 2 - 1, n, 0.5),
        0.5 - 0.5 * pk,
        2e-15,
        "left CDF",
    );
}

#[test]
fn log_beta_edge_handles_concentrated_and_small_shapes() {
    use ql_math::{MathError, try_log_beta_edge_f64 as edge};
    for (a, b, x, expected) in [
        (1., 1., 0.1, 0.09),
        (3., 2., 0.25, 12. * 0.25_f64.powi(3) * 0.75_f64.powi(2)),
        (1e-20, 1., 0.5, 5e-21),
        (1., 1e-20, 0.5, 5e-21),
    ] {
        let value = edge(a, b, x).unwrap().exp();
        assert!((value / expected - 1.).abs() < 1e-14, "{a} {b} {x} {value}");
    }
    // At the symmetric peak the duplication formula gives
    // Gamma(a+1/2)/(2 sqrt(pi) Gamma(a)), with relative error O(1/a)
    // in the square-root limit.
    for a in [1.25e19, 1e100, 1e308] {
        let expected = 0.5 * (a / std::f64::consts::PI).sqrt();
        let value = edge(a, a, 0.5).unwrap().exp();
        assert!((value / expected - 1.).abs() < 2e-13, "{a:e} {value:e}");
    }
    for x in [0., 1., -0.5] {
        assert_eq!(edge(1., 1., x), Err(MathError::NotBracketed));
    }
    assert_eq!(edge(0., 1., 0.5), Err(MathError::NotBracketed));
    assert_eq!(edge(1., f64::NAN, 0.5), Err(MathError::NonFiniteEvaluation));
}

#[test]
fn incomplete_beta_pair_retains_sub_ulp_upper_and_lower_probabilities() {
    use ql_math::try_incomplete_beta_tails_f64 as pair;
    for (x, expected) in [(0., (0., 1.)), (1., (1., 0.))] {
        assert_eq!(pair(1e-20, 2., x).unwrap(), expected);
    }
    // I_x(a,2) = x^a [1 + a (1-x)]. At a = 1e-20 the linear term
    // of the complement is accurate to better than one rounding unit.
    let tail = 1e-20 * (2_f64.ln() - 0.5);
    for (a, b, upper) in [(1e-20, 2., true), (2., 1e-20, false)] {
        let (lo, hi) = pair(a, b, 0.5).unwrap();
        let (tiny, large) = if upper { (hi, lo) } else { (lo, hi) };
        assert_eq!(large, 1.);
        assert!((tiny / tail - 1.).abs() < 1e-13, "{tiny:e}");
    }
}
