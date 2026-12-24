#[macro_use]
mod common;

use common::assert_close;
use ql_ad::Real;
use ql_exotics::{
    AmericanMargrabeModel, AmericanMargrabeSpec, BarrierOptionSpec, BarrierType,
    ContinuousPartialFixedLookbackSpec, ContinuousPartialFloatingLookbackSpec, DigitalAmericanSpec,
    DigitalAmericanVariant, DigitalPayoffKind, MonitoringFrequency, OptionType,
    PartialBarrierRange, PartialTimeBarrierSpec, QdAmericanSpec, QdFpEquation, QdFpScheme,
    QdPlusConfig, QdSolverType, SoftBarrierSpec, TwoAssetBarrierSpec, price_american_margrabe,
    price_american_margrabe_with_model, price_analytic_digital_american,
    price_analytic_soft_barrier, price_barrier_option, price_continuous_partial_fixed_lookback,
    price_continuous_partial_floating_lookback, price_fixed_lookback_continuous,
    price_floating_lookback_continuous, price_partial_time_barrier, price_qd_fp_american,
    price_qd_plus_american, price_two_asset_barrier, qd_plus_put_exercise_boundary_at_tau,
};
use ql_vol::black_scholes_price;

// ============================================================================
// 1. Andersen--Lake QD+ and QD-FP American Engines
// ============================================================================

#[test]
fn qd_plus_boundary_values_and_solver_convergence() {
    // QuantLib `americanoption.cpp::testQdPlusBoundaryValues`
    let cfg = QdPlusConfig {
        interpolation_points: 10,
        ..QdPlusConfig::default()
    };
    let expected = [
        (4.9, 87.769_609_499_653_87),
        (4.0, 88.390_530_036_146_12),
        (2.5, 90.143_273_157_622_56),
        (1.0, 94.497_938_030_959_84),
        (0.1, 106.258_896_444_233_8),
    ];
    for (tau, exp_b) in expected {
        let (evals, b) =
            qd_plus_put_exercise_boundary_at_tau(100.0, 120.0, 0.10, 0.03, 0.25, 5.0, tau, cfg)
                .unwrap();
        assert_close(b, exp_b, 1e-12, &format!("QD+ boundary at tau={tau}"));
        assert!(evals <= 10, "QD+ Halley evaluations={evals} > 10");
    }

    // QuantLib `americanoption.cpp::testQdPlusBoundaryConvergence`
    let cases = [
        (0.10, 0.03, 120.0, 2000usize),
        (0.0001, 0.03, 120.0, 2000),
        (0.0001, 0.000002, 120.0, 2000),
        (0.01, 0.75, 120.0, 2000),
        (0.03, 0.0, 30.0, 2000),
        (0.03, 0.0, 1e7, 2500),
        (0.075, 0.0, 1e-8, 2000),
    ];
    let solvers = [
        QdSolverType::Brent,
        QdSolverType::Newton,
        QdSolverType::Ridder,
        QdSolverType::Halley,
        QdSolverType::SuperHalley,
    ];
    for (r, q, k, max_evals) in cases {
        for solver in solvers {
            let solver_cfg = QdPlusConfig {
                interpolation_points: 8,
                solver_type: solver,
                eps: 1e-8,
                max_iter: None,
            };
            let mut total_evals = 0usize;
            for step in 0..100 {
                let tau = step as f64 * 0.1;
                let (ev, b) = qd_plus_put_exercise_boundary_at_tau(
                    100.0, k, r, q, 0.25, 10.0, tau, solver_cfg,
                )
                .unwrap();
                assert!(b.is_finite() && b > 0.0 && b <= k);
                total_evals += ev;
            }
            let cap = match solver {
                QdSolverType::Halley | QdSolverType::SuperHalley => 750,
                _ => max_evals,
            };
            assert!(
                total_evals <= cap,
                "solver={solver:?} case=(r={r}, q={q}, K={k}) evals={total_evals} > {cap}"
            );
        }
    }
}

#[test]
fn qd_fp_andersen_lake_high_precision_and_standard_examples() {
    // QuantLib `testAndersenLakeHighPrecisionExample` (Andersen, Lake & Offengenden 2015)
    type AloCase = (usize, usize, usize, f64, [f64; 2], f64);
    let cases: &[AloCase] = &[
        (
            24,
            3,
            9,
            0.05,
            [0.106_952_812_589_847_6, 0.106_952_435_936_085_2],
            1e-6,
        ),
        (
            5,
            1,
            4,
            0.05,
            [0.107_023_778_762_529_9, 0.107_004_274_017_123_5],
            1e-3,
        ),
        (
            11,
            2,
            5,
            0.05,
            [0.106_938_750_864_602, 0.106_947_905_753_164_8],
            1e-4,
        ),
        (
            35,
            8,
            16,
            0.05,
            [0.106_952_703_238_171_4, 0.106_952_558_361_499],
            1e-9,
        ),
        (
            65,
            8,
            32,
            0.05,
            [0.106_952_702_824_754_6, 0.106_952_677_997_195_9],
            1e-11,
        ),
        (
            5,
            1,
            4,
            0.075,
            [0.367_442_029_919_610_4, 0.367_476_644_432_558_8],
            1e-3,
        ),
        (
            11,
            2,
            5,
            0.075,
            [0.367_105_676_678_747_3, 0.367_102_400_553_271_5],
            1e-4,
        ),
        (
            35,
            8,
            16,
            0.075,
            [0.367_111_675_842_041_4, 0.367_111_105_567_786_9],
            1e-9,
        ),
        (
            65,
            8,
            32,
            0.075,
            [0.367_111_230_906_257_2, 0.367_111_126_781_368_9],
            1e-11,
        ),
    ];

    for &(l, m, n, r, expected, tol) in cases {
        let spec = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: 100.0,
            strike: 100.0,
            rate: r,
            div_yield: 0.05,
            vol: 0.25,
            expiry: 1.0,
        };
        let scheme = QdFpScheme::LegendreTanhSinh { l, m, n, eps: tol };
        for (idx, eq) in [QdFpEquation::FpA, QdFpEquation::FpB]
            .into_iter()
            .enumerate()
        {
            let res = price_qd_fp_american(&spec, scheme, eq).unwrap();
            assert_close(
                res.early_exercise_premium,
                expected[idx],
                tol,
                &format!("ALO (l={l},m={m},n={n}) r={r} eq={eq:?}"),
            );
        }
    }

    // QuantLib `testQdEngineStandardExample` (tol = 7e-15!)
    let std_spec = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: 100.0,
        strike: 95.0,
        rate: 0.075,
        div_yield: 0.05,
        vol: 0.25,
        expiry: 1.0,
    };
    let std_scheme = QdFpScheme::Legendre {
        l: 32,
        m: 2,
        n: 15,
        p: 48,
    };
    let std_expected = [0.238_647_528_336_932_7, 0.238_659_696_273_760_6];
    for (idx, eq) in [QdFpEquation::FpA, QdFpEquation::FpB]
        .into_iter()
        .enumerate()
    {
        let res = price_qd_fp_american(&std_spec, std_scheme, eq).unwrap();
        assert_close(
            res.early_exercise_premium,
            std_expected[idx],
            1e-13,
            &format!("QD-FP standard Legendre(32,2,15,48) eq={eq:?}"),
        );
    }
}

#[test]
fn qd_american_quantlib_oracle_edge_cases_and_boundary_properties() {
    // Exact 17-digit C++ QuantLib 2bcbddf oracle across positive/zero/negative rates & yields
    #[allow(clippy::type_complexity)]
    let oracle_cases: &[(OptionType, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)] = &[
        (
            OptionType::Put,
            100.0,
            120.0,
            0.10,
            0.03,
            0.25,
            10.0,
            22.973_832_560_028_843,
            23.002_672_432_602_54,
            23.000_946_957_123_194,
            23.000_293_541_286_037,
        ),
        (
            OptionType::Call,
            120.0,
            100.0,
            0.03,
            0.10,
            0.25,
            10.0,
            22.973_832_560_028_843,
            23.002_672_432_602_54,
            23.000_946_957_123_194,
            23.000_293_541_286_037,
        ),
        (
            OptionType::Call,
            100.0,
            100.0,
            0.0,
            0.025,
            0.25,
            1.0,
            8.871_505_915_120_78,
            8.865_396_283_560_605,
            8.865_364_227_696_416,
            8.865_365_196_673_144,
        ),
        (
            OptionType::Call,
            100.0,
            100.0,
            0.05,
            0.0,
            0.25,
            1.0,
            12.335_998_930_368_724,
            12.335_998_930_368_724,
            12.335_998_930_368_724,
            12.335_998_930_368_724,
        ),
        (
            OptionType::Call,
            100.0,
            60.0,
            -0.10,
            0.06,
            0.40,
            10.0,
            40.0,
            40.018_951_904_934_035,
            40.001_904_464_419_624,
            40.0,
        ),
        (
            OptionType::Put,
            100.0,
            90.0,
            0.025,
            -0.05,
            0.40,
            547.0 / 365.0,
            10.648_685_780_157_084,
            10.634_019_874_904_777,
            10.633_931_574_188_741,
            10.633_934_657_476_413,
        ),
        (
            OptionType::Put,
            100.0,
            90.0,
            0.0,
            -0.10,
            0.40,
            547.0 / 365.0,
            10.105_352_372_333_02,
            10.088_085_379_512_854,
            10.087_855_463_848_5,
            10.087_854_764_329_682,
        ),
        (
            OptionType::Put,
            100.0,
            90.0,
            -0.02,
            0.03,
            0.30,
            1.0,
            8.836_020_110_736_445,
            8.836_020_110_736_445,
            8.836_020_110_736_445,
            8.836_020_110_736_445,
        ),
        (
            OptionType::Put,
            36.0,
            40.0,
            0.075,
            0.01,
            0.40,
            2.0,
            8.318_000_888_996_433,
            8.302_780_549_912_177,
            8.302_951_978_688_0,
            8.302_957_493_467_26,
        ),
        (
            OptionType::Call,
            110.0,
            100.0,
            0.04,
            0.08,
            0.30,
            1.0,
            15.737_477_877_216_765,
            15.718_036_270_198_718,
            15.718_090_994_528_872,
            15.718_097_656_519_596,
        ),
    ];

    for (idx, &(tp, s, k, r, q, v, t, exp_qdp, exp_fast, exp_acc, exp_hp)) in
        oracle_cases.iter().enumerate()
    {
        let spec = QdAmericanSpec {
            option_type: tp,
            spot: s,
            strike: k,
            rate: r,
            div_yield: q,
            vol: v,
            expiry: t,
        };
        let qdp = price_qd_plus_american(&spec, QdPlusConfig::default()).unwrap();
        let fast = price_qd_fp_american(&spec, QdFpScheme::Fast, QdFpEquation::Auto).unwrap();
        let acc = price_qd_fp_american(&spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
        let hp =
            price_qd_fp_american(&spec, QdFpScheme::HighPrecision, QdFpEquation::Auto).unwrap();

        assert_close(qdp.price, exp_qdp, 1e-7, &format!("case {idx} QdPlus"));
        assert_close(
            fast.price,
            exp_fast,
            1e-11,
            &format!("case {idx} QdFp Fast"),
        );
        assert_close(
            acc.price,
            exp_acc,
            1e-8,
            &format!("case {idx} QdFp Accurate"),
        );
        assert_close(hp.price, exp_hp, 1e-9, &format!("case {idx} QdFp HighPrec"));
    }

    // Check exercise boundary monotonicity and McDonald--Schroeder call-put boundary duality:
    // B_C(tau; K, r, q) * B_P(tau; K, q, r) == K^2.
    let put_spec = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: 100.0,
        strike: 100.0,
        rate: 0.08,
        div_yield: 0.04,
        vol: 0.30,
        expiry: 2.0,
    };
    let call_spec = QdAmericanSpec {
        option_type: OptionType::Call,
        spot: 100.0,
        strike: 100.0,
        rate: 0.04,
        div_yield: 0.08,
        vol: 0.30,
        expiry: 2.0,
    };
    let put_res =
        price_qd_fp_american(&put_spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    let call_res =
        price_qd_fp_american(&call_spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    let mut prev_bp = put_res.boundary.boundary_at_tau(0.0);
    let mut prev_bc = call_res.boundary.boundary_at_tau(0.0);
    assert_close(prev_bp, 100.0, 1e-12, "put terminal boundary");
    assert_close(prev_bc, 100.0, 1e-12, "call terminal boundary");
    for step in 1..=20 {
        let tau = step as f64 * 0.1;
        let bp = put_res.boundary.boundary_at_tau(tau);
        let bc = call_res.boundary.boundary_at_tau(tau);
        assert!(bp < prev_bp + 1e-10, "put boundary must decrease with tau");
        assert!(bc > prev_bc - 1e-10, "call boundary must increase with tau");
        assert_close(bp * bc, 10_000.0, 1e-10, &format!("symmetry at tau={tau}"));
        prev_bp = bp;
        prev_bc = bc;
    }

    // Extreme / degenerate cases from `testQdAmericanEngines`
    let edge_cases = [
        (
            OptionType::Put,
            100.0,
            0.0,
            1.0,
            0.25,
            0.02,
            0.02,
            0.0,
            1e-14,
        ),
        (
            OptionType::Call,
            100.0,
            0.0,
            1.0,
            0.25,
            0.05,
            0.01,
            100.0,
            1e-11,
        ),
        (
            OptionType::Call,
            100.0,
            50.0,
            1.0,
            0.0,
            0.05,
            0.01,
            51.443_512_149_881_11,
            1e-10,
        ),
        (
            OptionType::Put,
            100.0,
            120.0,
            40.0,
            0.0,
            0.01,
            0.50,
            108.980_904_561_184_6,
            1e-10,
        ),
        (
            OptionType::Put,
            0.0,
            120.0,
            1.0,
            0.25,
            -0.075,
            0.05,
            129.346_098_106_155_78,
            1e-10,
        ),
        (
            OptionType::Call,
            100.0,
            100.0,
            1.0,
            100.0,
            0.01,
            0.05,
            99.987_494_226_612_7,
            1e-8,
        ),
        (
            OptionType::Call,
            100.0,
            100.0,
            170.0,
            0.25,
            0.01,
            0.002,
            80.374_683_924_297_41,
            1e-8,
        ),
    ];
    for (tp, s, k, t, v, r, q, expected, tol) in edge_cases {
        let spec = QdAmericanSpec {
            option_type: tp,
            spot: s,
            strike: k,
            rate: r,
            div_yield: q,
            vol: v,
            expiry: t,
        };
        let cfg = QdPlusConfig {
            eps: 1e-10,
            ..QdPlusConfig::default()
        };
        let got = price_qd_plus_american(&spec, cfg).unwrap().price;
        assert_close(
            got,
            expected,
            tol,
            &format!("edge case {tp:?} s={s} k={k} v={v} t={t}"),
        );
    }

    // Double-boundary negative-rate support (`q < r < 0` for put, `r < q < 0` for call)
    let db_put = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: 100.0,
        strike: 100.0,
        rate: -0.02,
        div_yield: -0.05,
        vol: 0.25,
        expiry: 1.0,
    };
    let db_put_res =
        price_qd_fp_american(&db_put, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    assert!(db_put_res.boundary.is_double_boundary());
    assert!(db_put_res.price > db_put_res.european_price);
    assert!(db_put_res.early_exercise_premium > 0.1);
    let db_call = QdAmericanSpec {
        option_type: OptionType::Call,
        spot: 100.0,
        strike: 100.0,
        rate: -0.05,
        div_yield: -0.02,
        vol: 0.25,
        expiry: 1.0,
    };
    let db_call_fp =
        price_qd_fp_american(&db_call, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    assert!(db_call_fp.boundary.is_double_boundary());
    assert!((db_call_fp.price - db_put_res.price).abs() < 1e-12);
    let db_call_qd = price_qd_plus_american(&db_call, QdPlusConfig::default()).unwrap();
    assert!(db_call_qd.boundary.is_double_boundary());
    assert!(db_call_qd.price > db_call_qd.european_price);
}

#[test]
fn qd_american_dual_and_dual2_ad_vs_central_fd() {
    let x0 = [100.0, 105.0, 0.07, 0.03, 0.25, 1.2];
    let steps = [1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4];
    let scheme = QdFpScheme::Legendre {
        l: 16,
        m: 4,
        n: 9,
        p: 32,
    };
    check_ad_vs_fd!(
        x0,
        steps,
        |p| price_qd_fp_american(
            &QdAmericanSpec {
                option_type: OptionType::Put,
                spot: p[0],
                strike: p[1],
                rate: p[2],
                div_yield: p[3],
                vol: p[4],
                expiry: p[5],
            },
            scheme,
            QdFpEquation::FpB,
        )
        .unwrap()
        .price,
        1e-6,
        1e-4,
        "QdFp Put AD",
    );

    // Also verify `QdFpEquation::FpA` in the near-zero-carry Auto regime (|r - q| < 1e-3)
    // and `price_qd_plus_american` Call AD!
    let x0_eq = [100.0, 102.0, 0.0504, 0.05, 0.25, 1.0];
    check_ad_vs_fd!(
        x0_eq,
        steps,
        |p| price_qd_fp_american(
            &QdAmericanSpec {
                option_type: OptionType::Put,
                spot: p[0],
                strike: p[1],
                rate: p[2],
                div_yield: p[3],
                vol: p[4],
                expiry: p[5],
            },
            scheme,
            QdFpEquation::FpA,
        )
        .unwrap()
        .price,
        1e-6,
        1e-4,
        "QdFp FpA r==q AD",
    );

    let x0_qdp_call = [105.0, 100.0, 0.03, 0.07, 0.25, 1.0];
    let qdp_cfg = QdPlusConfig {
        eps: 1e-11,
        ..QdPlusConfig::default()
    };
    check_ad_vs_fd!(
        x0_qdp_call,
        steps,
        |p| price_qd_plus_american(
            &QdAmericanSpec {
                option_type: OptionType::Call,
                spot: p[0],
                strike: p[1],
                rate: p[2],
                div_yield: p[3],
                vol: p[4],
                expiry: p[5],
            },
            qdp_cfg,
        )
        .unwrap()
        .price,
        1e-6,
        1e-4,
        "QdPlus Call AD",
    );
}

// ============================================================================
// 2. Analytical Digital American Engine
// ============================================================================

#[test]
fn digital_american_quantlib_test_suite_and_parity() {
    // 17-digit C++ QuantLib 2bcbddf oracle values + ITM spot-past-strike cases + low-vol 50-digit values
    let cash15 = DigitalPayoffKind::CashOrNothing(15.0);
    let asset = DigitalPayoffKind::AssetOrNothing;
    let oracle = [
        (
            OptionType::Put,
            cash15,
            DigitalAmericanVariant::KnockInAtHit,
            105.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            9.726_393_830_820_774,
            1e-12,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockInAtHit,
            95.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            11.655_259_742_368_798,
            1e-12,
        ),
        (
            OptionType::Put,
            cash15,
            DigitalAmericanVariant::KnockInAtHit,
            105.0,
            100.0,
            0.20,
            0.10,
            0.5,
            0.20,
            12.271_544_304_548_5,
            1e-12,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockInAtHit,
            95.0,
            100.0,
            0.20,
            0.10,
            0.5,
            0.20,
            8.910_901_409_239_393,
            1e-12,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockInAtHit,
            105.0,
            100.0,
            0.20,
            0.10,
            0.5,
            0.20,
            15.0,
            1e-15,
        ),
        (
            OptionType::Put,
            cash15,
            DigitalAmericanVariant::KnockInAtHit,
            95.0,
            100.0,
            0.20,
            0.10,
            0.5,
            0.20,
            15.0,
            1e-15,
        ),
        (
            OptionType::Put,
            asset,
            DigitalAmericanVariant::KnockInAtHit,
            105.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            65.781_151_396_408_15,
            1e-11,
        ),
        (
            OptionType::Call,
            asset,
            DigitalAmericanVariant::KnockInAtHit,
            95.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            76.885_847_391_733_85,
            1e-11,
        ),
        (
            OptionType::Call,
            asset,
            DigitalAmericanVariant::KnockInAtHit,
            105.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            105.0,
            1e-14,
        ),
        (
            OptionType::Put,
            asset,
            DigitalAmericanVariant::KnockInAtHit,
            95.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            95.0,
            1e-14,
        ),
        (
            OptionType::Put,
            cash15,
            DigitalAmericanVariant::KnockInAtExpiry,
            105.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            9.360_355_912_059_974,
            1e-12,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockInAtExpiry,
            95.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            11.222_329_584_073_481,
            1e-12,
        ),
        (
            OptionType::Put,
            cash15,
            DigitalAmericanVariant::KnockOutAtExpiry,
            105.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            4.908_085_455_450_736,
            1e-12,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockOutAtExpiry,
            95.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            3.046_111_783_437_228,
            1e-12,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockInAtExpiry,
            105.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            15.0 * (-0.05_f64).exp(),
            1e-14,
        ),
        (
            OptionType::Call,
            cash15,
            DigitalAmericanVariant::KnockOutAtExpiry,
            105.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            0.0,
            1e-15,
        ),
        (
            OptionType::Put,
            asset,
            DigitalAmericanVariant::KnockInAtExpiry,
            105.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            65.529_074_802_719_05,
            1e-11,
        ),
        (
            OptionType::Call,
            asset,
            DigitalAmericanVariant::KnockInAtExpiry,
            95.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            76.595_100_596_691_75,
            1e-11,
        ),
        (
            OptionType::Put,
            asset,
            DigitalAmericanVariant::KnockOutAtExpiry,
            105.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            40.157_374_461_194_84,
            1e-11,
        ),
        (
            OptionType::Call,
            asset,
            DigitalAmericanVariant::KnockOutAtExpiry,
            95.0,
            100.0,
            0.00,
            0.10,
            0.5,
            0.20,
            17.298_268_384_208_05,
            1e-11,
        ),
        (
            OptionType::Call,
            asset,
            DigitalAmericanVariant::KnockInAtExpiry,
            105.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            105.0 * (-0.005_f64).exp(),
            1e-13,
        ),
        (
            OptionType::Put,
            asset,
            DigitalAmericanVariant::KnockInAtExpiry,
            95.0,
            100.0,
            0.01,
            0.10,
            0.5,
            0.20,
            95.0 * (-0.005_f64).exp(),
            1e-13,
        ),
    ];

    for (idx, &(tp, pf, var, s, k, q, r, t, v, exp_v, tol)) in oracle.iter().enumerate() {
        let got = price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: tp,
            payoff: pf,
            variant: var,
            spot: s,
            strike: k,
            rate: r,
            div_yield: q,
            vol: v,
            expiry: t,
        })
        .unwrap();
        assert_close(got, exp_v, tol, &format!("digital oracle {idx}"));
    }

    // 50-digit low-volatility test cases (`digitaloption.cpp` lines 446-449 and 732-736)
    let cash10 = DigitalPayoffKind::CashOrNothing(10.0);
    let low_vol_cases = [
        (
            OptionType::Call,
            DigitalAmericanVariant::KnockInAtExpiry,
            100.0,
            105.0,
            0.03,
            0.08,
            1.0,
            0.001,
            8.203_518_445_419_147,
        ),
        (
            OptionType::Put,
            DigitalAmericanVariant::KnockInAtExpiry,
            100.0,
            95.0,
            0.03,
            -0.02,
            1.0,
            0.001,
            1.017_636_552_585_290_1,
        ),
        (
            OptionType::Call,
            DigitalAmericanVariant::KnockInAtExpiry,
            100.0,
            115.0,
            0.00,
            0.03,
            5.0,
            0.003,
            8.082_019_022_925,
        ),
        (
            OptionType::Put,
            DigitalAmericanVariant::KnockInAtExpiry,
            100.0,
            85.0,
            0.03,
            0.00,
            5.0,
            0.003,
            0.327_507_230_189_317_9,
        ),
        (
            OptionType::Call,
            DigitalAmericanVariant::KnockInAtHit,
            100.0,
            105.0,
            0.03,
            0.08,
            1.0,
            0.01,
            5.476_515_201_457_13,
        ),
        (
            OptionType::Call,
            DigitalAmericanVariant::KnockInAtHit,
            100.0,
            105.0,
            0.03,
            0.08,
            1.0,
            0.003,
            6.187_488_326_995_30,
        ),
        (
            OptionType::Call,
            DigitalAmericanVariant::KnockInAtHit,
            100.0,
            100.0 * (0.03_f64).exp(),
            0.00,
            0.03,
            1.0,
            0.001,
            4.918_670_264_693_75,
        ),
        (
            OptionType::Put,
            DigitalAmericanVariant::KnockInAtHit,
            100.0,
            99.0,
            0.03,
            -0.02,
            1.0,
            0.0001,
            10.040_282_256_787_3,
        ),
    ];
    for (idx, &(tp, var, s, k, q, r, t, v, exp_v)) in low_vol_cases.iter().enumerate() {
        let got = price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: tp,
            payoff: cash10,
            variant: var,
            spot: s,
            strike: k,
            rate: r,
            div_yield: q,
            vol: v,
            expiry: t,
        })
        .unwrap();
        assert_close(got, exp_v, 1e-9, &format!("digital low-vol {idx}"));
    }

    // Exact In-Out Parity at Expiry: KnockInAtExpiry + KnockOutAtExpiry == PV(guaranteed payoff)
    for tp in [OptionType::Call, OptionType::Put] {
        let k = if tp.is_call() { 112.0 } else { 88.0 };
        let ki_c = price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: tp,
            payoff: DigitalPayoffKind::CashOrNothing(25.0),
            variant: DigitalAmericanVariant::KnockInAtExpiry,
            spot: 100.0,
            strike: k,
            rate: 0.06,
            div_yield: 0.02,
            vol: 0.25,
            expiry: 0.75,
        })
        .unwrap();
        let ko_c = price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: tp,
            payoff: DigitalPayoffKind::CashOrNothing(25.0),
            variant: DigitalAmericanVariant::KnockOutAtExpiry,
            spot: 100.0,
            strike: k,
            rate: 0.06,
            div_yield: 0.02,
            vol: 0.25,
            expiry: 0.75,
        })
        .unwrap();
        assert_close(
            ki_c + ko_c,
            25.0 * (-0.06_f64 * 0.75).exp(),
            1e-13,
            "cash digital parity",
        );

        let ki_a = price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: tp,
            payoff: DigitalPayoffKind::AssetOrNothing,
            variant: DigitalAmericanVariant::KnockInAtExpiry,
            spot: 100.0,
            strike: k,
            rate: 0.06,
            div_yield: 0.02,
            vol: 0.25,
            expiry: 0.75,
        })
        .unwrap();
        let ko_a = price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: tp,
            payoff: DigitalPayoffKind::AssetOrNothing,
            variant: DigitalAmericanVariant::KnockOutAtExpiry,
            spot: 100.0,
            strike: k,
            rate: 0.06,
            div_yield: 0.02,
            vol: 0.25,
            expiry: 0.75,
        })
        .unwrap();
        assert_close(
            ki_a + ko_a,
            100.0 * (-0.02_f64 * 0.75).exp(),
            1e-12,
            "asset digital parity",
        );
    }
}

#[test]
fn digital_american_dual_and_dual2_ad_vs_central_fd() {
    let x0 = [95.0, 105.0, 0.06, 0.02, 0.25, 0.8, 12.0];
    let steps = [1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4, 1e-3];
    for variant in [
        DigitalAmericanVariant::KnockInAtHit,
        DigitalAmericanVariant::KnockInAtExpiry,
        DigitalAmericanVariant::KnockOutAtExpiry,
    ] {
        check_ad_vs_fd!(
            x0,
            steps,
            |p| price_analytic_digital_american(&DigitalAmericanSpec {
                option_type: OptionType::Call,
                payoff: DigitalPayoffKind::CashOrNothing(p[6]),
                variant,
                spot: p[0],
                strike: p[1],
                rate: p[2],
                div_yield: p[3],
                vol: p[4],
                expiry: p[5],
            })
            .unwrap(),
            1e-6,
            1e-4,
            &format!("DigitalAmerican {variant:?} AD"),
        );
    }
}

// ============================================================================
// 3. Soft, Partial-Time & Two-Asset Barriers
// ============================================================================

#[test]
fn soft_barrier_haug_table_all_types_limits_and_ad() {
    // Subset of Haug table (`softbarrieroption.cpp`) including U == L degenerate rows + exact C++ Simpson oracle
    let haug_rows = [
        (95.0, 95.0, 0.5, 0.1, 3.8075),
        (95.0, 90.0, 0.5, 0.1, 4.0175),
        (95.0, 75.0, 0.5, 0.1, 4.0708),
        (95.0, 50.0, 0.5, 0.1, 4.0808),
        (95.0, 95.0, 0.5, 0.2, 4.5263),
        (95.0, 85.0, 0.5, 0.2, 6.0394),
        (95.0, 50.0, 0.5, 0.2, 6.5654),
        (95.0, 95.0, 0.5, 0.3, 4.7297),
        (95.0, 80.0, 0.5, 0.3, 7.8567),
        (95.0, 50.0, 0.5, 0.3, 8.8751),
        (95.0, 95.0, 1.0, 0.1, 5.4187),
        (95.0, 85.0, 1.0, 0.1, 6.2641),
        (95.0, 95.0, 1.0, 0.2, 5.3614),
        (95.0, 70.0, 1.0, 0.2, 9.0931),
        (95.0, 95.0, 1.0, 0.3, 5.2300),
        (95.0, 90.0, 1.0, 0.3, 7.204_364_348_337_804),
        (95.0, 50.0, 1.0, 0.3, 12.2036),
    ];
    for &(u, l, t, v, exp_v) in &haug_rows {
        let got = price_analytic_soft_barrier(&SoftBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: l,
            barrier_hi: u,
            rate: 0.10,
            div_yield: 0.05,
            vol: v,
            expiry: t,
        })
        .unwrap();
        assert_close(
            got,
            exp_v,
            1e-4,
            &format!("Soft Haug U={u}, L={l}, T={t}, v={v}"),
        );
    }

    // Exact 17-digit C++ 2000-panel Simpson single-barrier average across ALL directions & removable singularities!
    let simpson_oracle = [
        (
            BarrierType::DownIn,
            OptionType::Call,
            100.0,
            100.0,
            80.0,
            90.0,
            0.04,
            0.08,
            0.25,
            1.369_503_151_709_807,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            100.0,
            100.0,
            110.0,
            120.0,
            0.04,
            0.08,
            0.25,
            6.180_793_004_092_806,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            100.0,
            95.0,
            115.0,
            125.0,
            0.04,
            0.08,
            0.25,
            1.328_104_091_928_754,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            100.0,
            118.0,
            110.0,
            125.0,
            0.04,
            0.08,
            0.25,
            5.019_238_724_489_364,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            100.0,
            105.0,
            75.0,
            85.0,
            0.04,
            0.08,
            0.25,
            2.095_604_204_221_282,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            100.0,
            82.0,
            75.0,
            90.0,
            0.04,
            0.08,
            0.25,
            1.921_343_535_762_16,
        ),
        // Removable singularities: r == q (mu_QL = -0.5) and r - q == -sigma^2 (mu_QL = -1.5)
        (
            BarrierType::DownOut,
            OptionType::Call,
            100.0,
            100.0,
            80.0,
            90.0,
            0.06,
            0.06,
            0.25,
            8.164_843_246_327_923,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            100.0,
            100.0,
            80.0,
            90.0,
            0.1125,
            0.05,
            0.25,
            5.650_858_559_499_426,
        ),
    ];
    for (idx, &(bt, ot, s, x, l, u, q, r, v, exp_v)) in simpson_oracle.iter().enumerate() {
        let got = price_analytic_soft_barrier(&SoftBarrierSpec {
            option_type: ot,
            barrier_type: bt,
            spot: s,
            strike: x,
            barrier_lo: l,
            barrier_hi: u,
            rate: r,
            div_yield: q,
            vol: v,
            expiry: 1.0,
        })
        .unwrap();
        assert_close(got, exp_v, 1e-8, &format!("soft Simpson oracle {idx}"));
    }

    // In-out parity + smooth U -> L convergence to standard Reiner--Rubinstein barrier
    for (ot, in_bt, out_bt, h0) in [
        (
            OptionType::Call,
            BarrierType::DownIn,
            BarrierType::DownOut,
            85.0,
        ),
        (
            OptionType::Call,
            BarrierType::UpIn,
            BarrierType::UpOut,
            120.0,
        ),
        (
            OptionType::Put,
            BarrierType::DownIn,
            BarrierType::DownOut,
            80.0,
        ),
        (
            OptionType::Put,
            BarrierType::UpIn,
            BarrierType::UpOut,
            118.0,
        ),
    ] {
        let std_ko = price_barrier_option(&BarrierOptionSpec {
            option_type: ot,
            barrier_type: out_bt,
            spot: 100.0,
            strike: 100.0,
            barrier: h0,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.05, // exact r == q!
            vol: 0.25,
            expiry: 1.0,
            monitoring: MonitoringFrequency::Continuous,
        });
        let vanilla = black_scholes_price(100.0, 100.0, 0.25, 1.0, 0.05, 0.05, ot.is_call());
        for eps in [0.0, 1e-9, 1e-6, 1e-4] {
            let ko = price_analytic_soft_barrier(&SoftBarrierSpec {
                option_type: ot,
                barrier_type: out_bt,
                spot: 100.0,
                strike: 100.0,
                barrier_lo: h0,
                barrier_hi: h0 + eps,
                rate: 0.05,
                div_yield: 0.05,
                vol: 0.25,
                expiry: 1.0,
            })
            .unwrap();
            let ki = price_analytic_soft_barrier(&SoftBarrierSpec {
                option_type: ot,
                barrier_type: in_bt,
                spot: 100.0,
                strike: 100.0,
                barrier_lo: h0,
                barrier_hi: h0 + eps,
                rate: 0.05,
                div_yield: 0.05,
                vol: 0.25,
                expiry: 1.0,
            })
            .unwrap();
            assert_close(ko + ki, vanilla, 1e-12, "soft in-out parity");
            assert_close(
                ko,
                std_ko,
                5.0 * eps + 1e-12,
                &format!("soft U->L limit eps={eps}"),
            );
        }
    }

    // Dual & Dual2 AD at r == q removable singularity!
    let x0 = [100.0, 98.0, 78.0, 88.0, 0.05, 0.05, 0.25, 0.9];
    let steps = [1e-3, 1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4];
    check_ad_vs_fd!(
        x0,
        steps,
        |p| price_analytic_soft_barrier(&SoftBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot: p[0],
            strike: p[1],
            barrier_lo: p[2],
            barrier_hi: p[3],
            rate: p[4],
            div_yield: p[5],
            vol: p[6],
            expiry: p[7],
        })
        .unwrap(),
        1e-6,
        1e-4,
        "SoftBarrier r==q AD",
    );
}

#[test]
fn partial_time_barrier_quantlib_suite_parity_limits_and_ad() {
    // QuantLib `partialtimebarrieroption.cpp` Call EndB1 cases
    let call_cases = [
        (95.0, 90.0, 1.0, 0.0393),
        (95.0, 110.0, 1.0, 0.0000),
        (105.0, 90.0, 1.0, 9.8751),
        (105.0, 110.0, 1.0, 6.2303),
        (95.0, 90.0, 90.0, 6.2747),
        (105.0, 110.0, 90.0, 9.6812),
        (95.0, 90.0, 180.0, 10.3345),
        (105.0, 90.0, 180.0, 19.2896),
        (95.0, 110.0, 270.0, 7.1270),
        (105.0, 90.0, 359.0, 25.1488),
        (105.0, 110.0, 359.0, 13.1376),
    ];
    for &(s, k, days, exp_v) in &call_cases {
        let got = price_partial_time_barrier(&PartialTimeBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            barrier_range: PartialBarrierRange::EndB1,
            spot: s,
            strike: k,
            barrier: 100.0,
            cover_event_time: days / 360.0,
            expiry: 1.0,
            rate: 0.10,
            div_yield: 0.0,
            vol: 0.25,
        })
        .unwrap();
        assert_close(
            got,
            exp_v,
            1e-4,
            &format!("PTB Call EndB1 s={s} k={k} d={days}"),
        );
    }

    // QuantLib `partialtimebarrieroption.cpp` Put EndB1 cases
    let put_cases = [
        (95.0, 90.0, 1.0, 1.5551),
        (90.0, 95.0, 90.0, 5.0624),
        (95.0, 95.0, 180.0, 4.0617),
        (99.0, 90.0, 270.0, 2.6025),
        (90.0, 95.0, 359.0, 6.8782),
    ];
    for &(s, k, days, exp_v) in &put_cases {
        let got = price_partial_time_barrier(&PartialTimeBarrierSpec {
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            barrier_range: PartialBarrierRange::EndB1,
            spot: s,
            strike: k,
            barrier: 100.0,
            cover_event_time: days / 360.0,
            expiry: 1.0,
            rate: 0.10,
            div_yield: 0.0,
            vol: 0.25,
        })
        .unwrap();
        assert_close(
            got,
            exp_v,
            1e-4,
            &format!("PTB Put EndB1 s={s} k={k} d={days}"),
        );
    }

    // C++ QuantLib EndB2 & Start Put oracle: C++ `AnalyticPartialTimeBarrierOptionEngine` uses
    // 5-pt Drezner 1978 `Dr78` (~1.2e-5 quadrature error), whereas `ql_math::bivariate_normal_cdf`
    // uses 20-pt Genz/West `We04DP` (16-digit accuracy). Check against BOTH `Dr78` and `We04DP`.
    let end_b2_do = price_partial_time_barrier(&PartialTimeBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        barrier_range: PartialBarrierRange::EndB2,
        spot: 100.0,
        strike: 95.0,
        barrier: 110.0,
        cover_event_time: 0.5,
        expiry: 1.0,
        rate: 0.08,
        div_yield: 0.03,
        vol: 0.25,
    })
    .unwrap();
    assert_close(
        end_b2_do,
        6.466_961_880_816_262,
        2e-5,
        "EndB2 DownOut vs Dr78",
    );
    assert_close(
        end_b2_do,
        6.466_957_104_972_067,
        1e-13,
        "EndB2 DownOut vs We04DP",
    );

    let end_b2_uo = price_partial_time_barrier(&PartialTimeBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpOut,
        barrier_range: PartialBarrierRange::EndB2,
        spot: 100.0,
        strike: 95.0,
        barrier: 115.0,
        cover_event_time: 0.5,
        expiry: 1.0,
        rate: 0.08,
        div_yield: 0.03,
        vol: 0.25,
    })
    .unwrap();
    assert_close(
        end_b2_uo,
        0.800_459_786_264_046,
        2e-5,
        "EndB2 UpOut vs Dr78",
    );
    assert_close(
        end_b2_uo,
        0.800_471_980_449_124_5,
        1e-13,
        "EndB2 UpOut vs We04DP",
    );

    let start_di_put = price_partial_time_barrier(&PartialTimeBarrierSpec {
        option_type: OptionType::Put,
        barrier_type: BarrierType::DownIn,
        barrier_range: PartialBarrierRange::Start,
        spot: 100.0,
        strike: 100.0,
        barrier: 85.0,
        cover_event_time: 0.5,
        expiry: 1.0,
        rate: 0.08,
        div_yield: 0.03,
        vol: 0.25,
    })
    .unwrap();
    assert_close(
        start_di_put,
        4.810_584_409_914_049,
        3e-5,
        "Start DownIn Put vs Dr78",
    );
    assert_close(
        start_di_put,
        4.810_562_594_542_958,
        1e-13,
        "Start DownIn Put vs We04DP",
    );

    // In-out parity across Start, EndB1, EndB2 + degenerate T1 -> 0 / T2 limits
    let vanilla_call = black_scholes_price(100.0, 100.0, 0.25, 1.0, 0.08, 0.04, true);
    for range in [
        PartialBarrierRange::Start,
        PartialBarrierRange::EndB1,
        PartialBarrierRange::EndB2,
    ] {
        let ki = price_partial_time_barrier(&PartialTimeBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownIn,
            barrier_range: range,
            spot: 100.0,
            strike: 100.0,
            barrier: 85.0,
            cover_event_time: 0.5,
            expiry: 1.0,
            rate: 0.08,
            div_yield: 0.04,
            vol: 0.25,
        })
        .unwrap();
        let ko = price_partial_time_barrier(&PartialTimeBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            barrier_range: range,
            spot: 100.0,
            strike: 100.0,
            barrier: 85.0,
            cover_event_time: 0.5,
            expiry: 1.0,
            rate: 0.08,
            div_yield: 0.04,
            vol: 0.25,
        })
        .unwrap();
        assert_close(
            ki + ko,
            vanilla_call,
            1e-12,
            &format!("PTB parity {range:?}"),
        );
    }

    // Start at T1 == T2 equals full-time Reiner--Rubinstein barrier; at T1 == 0 equals vanilla
    let full_rr = price_barrier_option(&BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        spot: 100.0,
        strike: 100.0,
        barrier: 85.0,
        rebate: 0.0,
        rate: 0.08,
        div_yield: 0.04,
        vol: 0.25,
        expiry: 1.0,
        monitoring: MonitoringFrequency::Continuous,
    });
    let start_full = price_partial_time_barrier(&PartialTimeBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        barrier_range: PartialBarrierRange::Start,
        spot: 100.0,
        strike: 100.0,
        barrier: 85.0,
        cover_event_time: 1.0,
        expiry: 1.0,
        rate: 0.08,
        div_yield: 0.04,
        vol: 0.25,
    })
    .unwrap();
    assert_close(
        start_full,
        full_rr,
        1e-11,
        "PTB Start T1==T2 -> full barrier",
    );

    let start_zero = price_partial_time_barrier(&PartialTimeBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        barrier_range: PartialBarrierRange::Start,
        spot: 100.0,
        strike: 100.0,
        barrier: 85.0,
        cover_event_time: 0.0,
        expiry: 1.0,
        rate: 0.08,
        div_yield: 0.04,
        vol: 0.25,
    })
    .unwrap();
    assert_close(
        start_zero,
        vanilla_call,
        1e-12,
        "PTB Start T1==0 -> vanilla",
    );

    // Dual & Dual2 AD vs central FD
    let x0 = [100.0, 96.0, 84.0, 0.45, 1.0, 0.07, 0.03, 0.24];
    let steps = [1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-5, 1e-5, 1e-4];
    check_ad_vs_fd!(
        x0,
        steps,
        |p| price_partial_time_barrier(&PartialTimeBarrierSpec {
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            barrier_range: PartialBarrierRange::Start,
            spot: p[0],
            strike: p[1],
            barrier: (p[2] - 84.0) + 118.0,
            cover_event_time: p[3],
            expiry: p[4],
            rate: p[5],
            div_yield: p[6],
            vol: p[7],
        })
        .unwrap(),
        1e-6,
        1e-4,
        "PartialTimeBarrier AD",
    );
}

#[test]
fn two_asset_barrier_quantlib_oracle_parity_limits_and_ad() {
    // Exact 17-digit C++ QuantLib 2bcbddf oracle (`twoassetbarrieroption.cpp` + dividend KnockIn cases)
    let oracle = [
        (
            BarrierType::DownOut,
            OptionType::Call,
            95.0,
            90.0,
            100.0,
            0.0,
            0.2,
            100.0,
            0.0,
            0.2,
            0.5,
            0.08,
            6.660_887_401_432_078,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            105.0,
            90.0,
            100.0,
            0.0,
            0.2,
            100.0,
            0.0,
            0.2,
            -0.5,
            0.08,
            4.667_907_312_944_585,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            95.0,
            90.0,
            100.0,
            0.0,
            0.2,
            100.0,
            0.0,
            0.2,
            -0.5,
            0.08,
            0.622_241_985_122_634_8,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            105.0,
            100.0,
            100.0,
            0.0,
            0.2,
            100.0,
            0.0,
            0.2,
            0.0,
            0.08,
            0.827_561_915_515_710_6,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            90.0,
            110.0,
            100.0,
            0.04,
            0.2,
            100.0,
            0.02,
            0.3,
            -0.5,
            0.05,
            1.995_220_599_428_758,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            110.0,
            90.0,
            100.0,
            0.04,
            0.2,
            100.0,
            0.02,
            0.3,
            0.5,
            0.05,
            0.630_378_055_134_743_3,
        ),
    ];
    for (idx, &(bt, ot, h, k, s1, q1, v1, s2, q2, v2, rho, r, exp_v)) in oracle.iter().enumerate() {
        let got = price_two_asset_barrier(&TwoAssetBarrierSpec {
            option_type: ot,
            barrier_type: bt,
            spot1: s1,
            spot2: s2,
            strike: k,
            barrier: h,
            rate: r,
            div_yield1: q1,
            div_yield2: q2,
            vol1: v1,
            vol2: v2,
            correlation: rho,
            expiry: 0.5,
        })
        .unwrap();
        assert_close(
            got,
            exp_v,
            1e-5,
            &format!("TwoAssetBarrier Dr78 oracle {idx}"),
        );
    }
    // Exact 17-digit match against C++ QuantLib `We04DP` (20-point Genz/West):
    let got_we04 = price_two_asset_barrier(&TwoAssetBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        spot1: 100.0,
        spot2: 100.0,
        strike: 90.0,
        barrier: 95.0,
        rate: 0.08,
        div_yield1: 0.0,
        div_yield2: 0.0,
        vol1: 0.2,
        vol2: 0.2,
        correlation: 0.5,
        expiry: 0.5,
    })
    .unwrap();
    assert_close(
        got_we04,
        6.660_894_064_636_434,
        1e-14,
        "TwoAssetBarrier exact We04DP",
    );

    // Degenerate limit: rho == 1 and identical processes reduces to single-asset barrier
    let single = price_barrier_option(&BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        spot: 100.0,
        strike: 95.0,
        barrier: 85.0,
        rebate: 0.0,
        rate: 0.06,
        div_yield: 0.02,
        vol: 0.25,
        expiry: 1.0,
        monitoring: MonitoringFrequency::Continuous,
    });
    let two_identical = price_two_asset_barrier(&TwoAssetBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        spot1: 100.0,
        spot2: 100.0,
        strike: 95.0,
        barrier: 85.0,
        rate: 0.06,
        div_yield1: 0.02,
        div_yield2: 0.02,
        vol1: 0.25,
        vol2: 0.25,
        correlation: 1.0,
        expiry: 1.0,
    })
    .unwrap();
    assert_close(
        two_identical,
        single,
        1e-11,
        "TwoAsset rho=1 -> SingleAsset barrier",
    );

    // Dual & Dual2 AD vs central FD
    let x0 = [
        100.0, 102.0, 96.0, 88.0, 0.06, 0.02, 0.03, 0.22, 0.28, -0.35, 0.75,
    ];
    let steps = [
        1e-3, 1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4,
    ];
    check_ad_vs_fd!(
        x0,
        steps,
        |p| price_two_asset_barrier(&TwoAssetBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot1: p[0],
            spot2: p[1],
            strike: p[2],
            barrier: p[3],
            rate: p[4],
            div_yield1: p[5],
            div_yield2: p[6],
            vol1: p[7],
            vol2: p[8],
            correlation: p[9],
            expiry: p[10],
        })
        .unwrap(),
        1e-6,
        1e-4,
        "TwoAssetBarrier AD",
    );
}

// ============================================================================
// 4. Partial-Time Lookbacks & American Margrabe
// ============================================================================

#[test]
fn partial_lookbacks_quantlib_suite_zero_carry_limits_and_ad() {
    // QuantLib `lookbackoptions.cpp` Haug Partial Floating table
    let fl_rows = [
        (OptionType::Call, 90.0, 90.0, 0.1, 0.25, 8.6524),
        (OptionType::Call, 90.0, 90.0, 0.1, 0.75, 9.5567),
        (OptionType::Call, 110.0, 110.0, 0.2, 0.50, 17.7370),
        (OptionType::Call, 110.0, 110.0, 0.3, 0.75, 25.4825),
        (OptionType::Put, 90.0, 90.0, 0.1, 0.25, 2.7189),
        (OptionType::Put, 110.0, 110.0, 0.2, 0.50, 11.7119),
        (OptionType::Put, 110.0, 110.0, 0.3, 0.75, 22.4976),
    ];
    for &(tp, mm, s, v, t1, exp_v) in &fl_rows {
        let got =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: tp,
                spot: s,
                minmax: mm,
                lambda: 1.0,
                lookback_end: t1,
                expiry: 1.0,
                rate: 0.06,
                div_yield: 0.0,
                vol: v,
            })
            .unwrap();
        assert_close(
            got,
            exp_v,
            1e-4,
            &format!("PartialFloating {tp:?} s={s} v={v} t1={t1}"),
        );
    }

    // QuantLib `lookbackoptions.cpp` Haug Partial Fixed table
    let fx_rows = [
        (OptionType::Call, 90.0, 0.1, 0.25, 20.2845),
        (OptionType::Call, 110.0, 0.2, 0.50, 10.8995),
        (OptionType::Call, 110.0, 0.3, 0.75, 16.2976),
        (OptionType::Put, 90.0, 0.1, 0.25, 0.4973),
        (OptionType::Put, 110.0, 0.2, 0.50, 16.9433),
        (OptionType::Put, 110.0, 0.3, 0.75, 20.0566),
    ];
    for &(tp, k, v, t1, exp_v) in &fx_rows {
        let got = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: tp,
            spot: 100.0,
            strike: k,
            lookback_start: t1,
            expiry: 1.0,
            rate: 0.06,
            div_yield: 0.0,
            vol: v,
        })
        .unwrap();
        assert_close(
            got,
            exp_v,
            1e-4,
            &format!("PartialFixed {tp:?} k={k} v={v} t1={t1}"),
        );
    }

    // Exact 17-digit C++ QuantLib 2bcbddf zero-carry (r == q == 0.05) & fractional lambda != 1 oracle
    let c_fx_zc = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
        option_type: OptionType::Call,
        spot: 100.0,
        strike: 100.0,
        lookback_start: 0.5,
        expiry: 1.0,
        rate: 0.05,
        div_yield: 0.05,
        vol: 0.20,
    })
    .unwrap();
    assert_close(
        c_fx_zc,
        13.591_379_866_472_044,
        1e-11,
        "PartialFixed Call zero carry",
    );

    let p_fx_zc = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
        option_type: OptionType::Put,
        spot: 100.0,
        strike: 100.0,
        lookback_start: 0.5,
        expiry: 1.0,
        rate: 0.05,
        div_yield: 0.05,
        vol: 0.20,
    })
    .unwrap();
    assert_close(
        p_fx_zc,
        12.337_868_766_797_152,
        1e-11,
        "PartialFixed Put zero carry",
    );

    let c_fl_zc =
        price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Call,
            spot: 100.0,
            minmax: 90.0,
            lambda: 1.1,
            lookback_end: 0.5,
            expiry: 1.0,
            rate: 0.05,
            div_yield: 0.05,
            vol: 0.20,
        })
        .unwrap();
    assert_close(
        c_fl_zc,
        8.943_592_170_303_455,
        1e-11,
        "PartialFloating Call lambda=1.1 r==q",
    );

    let p_fl_zc =
        price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Put,
            spot: 100.0,
            minmax: 110.0,
            lambda: 0.9,
            lookback_end: 0.5,
            expiry: 1.0,
            rate: 0.05,
            div_yield: 0.05,
            vol: 0.20,
        })
        .unwrap();
    assert_close(
        p_fl_zc,
        8.225_220_656_536_896,
        1e-11,
        "PartialFloating Put lambda=0.9 r==q",
    );

    // Degenerate window limits t_lookback -> 0 and t_lookback -> T
    for tp in [OptionType::Call, OptionType::Put] {
        // Partial Fixed: t1 == T -> European vanilla; t1 == 0 -> full continuous fixed lookback
        let van = black_scholes_price(100.0, 98.0, 0.22, 1.0, 0.05, 0.05, tp.is_call());
        let pfx_t = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: tp,
            spot: 100.0,
            strike: 98.0,
            lookback_start: 1.0,
            expiry: 1.0,
            rate: 0.05,
            div_yield: 0.05,
            vol: 0.22,
        })
        .unwrap();
        assert_close(pfx_t, van, 1e-13, "PartialFixed t1==T -> vanilla");

        let full_fx =
            price_fixed_lookback_continuous(100.0, 100.0, 98.0, 0.05, 0.05, 0.22, 1.0, tp);
        let pfx_0 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: tp,
            spot: 100.0,
            strike: 98.0,
            lookback_start: 0.0,
            expiry: 1.0,
            rate: 0.05,
            div_yield: 0.05,
            vol: 0.22,
        })
        .unwrap();
        assert_close(
            pfx_0,
            full_fx,
            1e-12,
            "PartialFixed t1==0 -> full fixed lookback",
        );

        // Partial Floating: t1 == T (lambda=1) -> full floating lookback; t1 == 0 -> vanilla(K = lambda * minmax)
        let mm = if tp.is_call() { 92.0 } else { 108.0 };
        let full_fl = price_floating_lookback_continuous(100.0, mm, 0.05, 0.05, 0.22, 1.0, tp);
        let pfl_t =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: tp,
                spot: 100.0,
                minmax: mm,
                lambda: 1.0,
                lookback_end: 1.0,
                expiry: 1.0,
                rate: 0.05,
                div_yield: 0.05,
                vol: 0.22,
            })
            .unwrap();
        assert_close(
            pfl_t,
            full_fl,
            1e-12,
            "PartialFloating t1==T -> full floating lookback",
        );

        let lam = if tp.is_call() { 1.05 } else { 0.95 };
        let van_fl = black_scholes_price(100.0, lam * mm, 0.22, 1.0, 0.05, 0.05, tp.is_call());
        let pfl_0 =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: tp,
                spot: 100.0,
                minmax: mm,
                lambda: lam,
                lookback_end: 0.0,
                expiry: 1.0,
                rate: 0.05,
                div_yield: 0.05,
                vol: 0.22,
            })
            .unwrap();
        assert_close(
            pfl_0,
            van_fl,
            1e-13,
            "PartialFloating t1==0 -> vanilla(lambda*minmax)",
        );
    }

    // Dual & Dual2 AD vs central FD AT EXACT ZERO CARRY (r == q == 0.05) for BOTH partial lookbacks!
    let x0_fx = [100.0, 97.0, 0.4, 1.0, 0.05, 0.05, 0.22];
    let steps_fx = [1e-3, 1e-3, 1e-4, 1e-4, 1e-5, 1e-5, 1e-4];
    check_ad_vs_fd!(
        x0_fx,
        steps_fx,
        |p| price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: p[0],
            strike: p[1],
            lookback_start: p[2],
            expiry: p[3],
            rate: p[4],
            div_yield: p[5],
            vol: p[6],
        })
        .unwrap(),
        1e-6,
        1e-4,
        "PartialFixedLookback r==q AD",
    );

    let x0_fl = [100.0, 92.0, 1.08, 0.45, 1.0, 0.05, 0.05, 0.22];
    let steps_fl = [1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-4];
    check_ad_vs_fd!(
        x0_fl,
        steps_fl,
        |p| price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Call,
            spot: p[0],
            minmax: p[1],
            lambda: p[2],
            lookback_end: p[3],
            expiry: p[4],
            rate: p[5],
            div_yield: p[6],
            vol: p[7],
        })
        .unwrap(),
        1e-6,
        1e-4,
        "PartialFloatingLookback r==q AD",
    );
}

#[test]
fn american_margrabe_quantlib_suite_invariants_and_ad() {
    // All 18 rows of `margrabeoption.cpp::testAmericanExchangeTwoAssets`
    let rows = [
        (0.10, 0.20, 0.15, -0.50, 2.1357),
        (0.10, 0.20, 0.20, -0.50, 2.2074),
        (0.10, 0.20, 0.25, -0.50, 2.2902),
        (0.10, 0.20, 0.15, 0.00, 2.0592),
        (0.10, 0.20, 0.20, 0.00, 2.1032),
        (0.10, 0.20, 0.25, 0.00, 2.1618),
        (0.10, 0.20, 0.15, 0.50, 2.002_747_725_750_94),
        (0.10, 0.20, 0.20, 0.50, 2.012_388_213_576_542),
        (0.10, 0.20, 0.25, 0.50, 2.0359),
        (0.50, 0.20, 0.15, -0.50, 2.8051),
        (0.50, 0.20, 0.20, -0.50, 3.0288),
        (0.50, 0.20, 0.25, -0.50, 3.266_432_110_357_608),
        (0.50, 0.20, 0.15, 0.00, 2.5282),
        (0.50, 0.20, 0.20, 0.00, 2.6945),
        (0.50, 0.20, 0.25, 0.00, 2.8893),
        (0.50, 0.20, 0.15, 0.50, 2.205_288_457_572_686),
        (0.50, 0.20, 0.20, 0.50, 2.2906),
        (0.50, 0.20, 0.25, 0.50, 2.4261),
    ];

    for (idx, &(t, v1, v2, rho, exp_v)) in rows.iter().enumerate() {
        let spec = AmericanMargrabeSpec {
            spot1: 22.0,
            spot2: 20.0,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: 0.06,
            div_yield2: 0.04,
            rate: 0.10,
            vol1: v1,
            vol2: v2,
            correlation: rho,
            expiry: t,
        };
        let got = price_american_margrabe(&spec).unwrap();
        let tol = if [6usize, 7, 11, 15].contains(&idx) {
            1e-11
        } else {
            1e-3
        };
        assert_close(got, exp_v, tol, &format!("AmericanMargrabe row {idx}"));

        // Quantity scaling invariance: (s1/2, 2*Q1) and (s2/3, 3*Q2)
        let scaled = price_american_margrabe(&AmericanMargrabeSpec {
            spot1: 11.0,
            spot2: 20.0 / 3.0,
            quantity1: 2.0,
            quantity2: 3.0,
            ..spec
        })
        .unwrap();
        assert_close(scaled, got, 1e-12, "Margrabe quantity scaling invariance");

        // Bjerksund-Stensland 2002 variant also exceeds intrinsic and approximates QdFp closely
        let bs2002 = price_american_margrabe_with_model(
            &spec,
            AmericanMargrabeModel::BjerksundStensland2002,
        )
        .unwrap();
        assert!(bs2002 >= 2.0 && (bs2002 - got).abs() < 0.02);
    }

    // Deterministic ratio edge case: rho == 1, v1 == v2 -> no NaN!
    let det = price_american_margrabe(&AmericanMargrabeSpec {
        spot1: 110.0,
        spot2: 100.0,
        quantity1: 1.0,
        quantity2: 1.0,
        div_yield1: 0.03,
        div_yield2: 0.02,
        rate: 0.05,
        vol1: 0.20,
        vol2: 0.20,
        correlation: 1.0,
        expiry: 0.5,
    })
    .unwrap();
    assert_close(det, 10.0, 1e-12, "Margrabe deterministic ratio");

    // Dual & Dual2 AD vs central FD (including negative-carry optimalFlatTrigger case!)
    for rho_val in [-0.3, 0.5] {
        let x0 = [22.0, 20.0, 0.06, 0.04, 0.10, 0.20, 0.15, rho_val, 0.10];
        let steps = [1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4];
        check_ad_vs_fd!(
            x0,
            steps,
            |p| price_american_margrabe(&AmericanMargrabeSpec {
                spot1: p[0],
                spot2: p[1],
                quantity1: Real::one(),
                quantity2: Real::one(),
                div_yield1: p[2],
                div_yield2: p[3],
                rate: p[4],
                vol1: p[5],
                vol2: p[6],
                correlation: p[7],
                expiry: p[8],
            })
            .unwrap(),
            1e-6,
            1e-4,
            &format!("AmericanMargrabe rho={rho_val} AD"),
        );
    }
}

#[test]
fn qd_fp_low_vol_fpa_safeguards_tape_rollback_and_parisian_nonfinite_lanes() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_exotics::{
        ExcursionClockKind, ParisianBarrierOptionSpec, price_parisian_option_lattice,
        price_parisian_option_mc_ad,
    };
    use ql_instruments::BarrierType;

    // Low-vol, nonzero-carry put under FpA (Accurate and HighPrecision).
    let spec = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: 100.0,
        strike: 100.0,
        rate: 0.05,
        div_yield: 0.0,
        vol: 0.02,
        expiry: 1.0,
    };
    let ref_fpb =
        price_qd_fp_american(&spec, QdFpScheme::HighPrecision, QdFpEquation::FpB).unwrap();
    for scheme in [QdFpScheme::HighPrecision, QdFpScheme::Accurate] {
        let res = price_qd_fp_american(&spec, scheme, QdFpEquation::FpA).unwrap();
        assert!(
            (res.price - ref_fpb.price).abs() < 5e-4,
            "scheme={scheme:?}: fpa={} fpb={}",
            res.price,
            ref_fpb.price
        );
        assert!(res.early_exercise_premium > 0.10);
        let b_half = res.boundary.boundary_at_tau(0.5);
        assert!(b_half.is_finite() && b_half > 98.0 && b_half <= 100.0);
        for &node in &res.boundary.boundary_nodes {
            assert!(
                node.is_finite() && node > 98.0 && node <= 100.0,
                "scheme={scheme:?} bad boundary node {node}"
            );
        }
    }

    // TapeScope::rollback_on_err on qd_american entry points.
    let guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(100.0));
    let before = TapeScope::with_active(|t| t.len());
    let bad_spec = QdAmericanSpec {
        option_type: OptionType::Put,
        spot,
        strike: TapeVar::from_f64(100.0),
        rate: TapeVar::from_f64(-0.02),
        div_yield: TapeVar::from_f64(-0.05),
        vol: TapeVar::from_f64(-0.25),
        expiry: TapeVar::from_f64(1.0),
    };
    assert!(price_qd_plus_american(&bad_spec, QdPlusConfig::default()).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(price_qd_fp_american(&bad_spec, QdFpScheme::Fast, QdFpEquation::Auto).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        qd_plus_put_exercise_boundary_at_tau(
            100.0,
            100.0,
            -0.02,
            -0.05,
            -0.25,
            1.0,
            0.5,
            QdPlusConfig::default()
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());

    // Parisian option rejects non-finite AD expiry lanes instead of propagating NaN.
    let mut nan_expiry = Dual::<1>::from_value(1.0);
    nan_expiry.d[0] = f64::NAN;
    let p_spec = ParisianBarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpAndOut,
        clock_kind: ExcursionClockKind::ParisianConsecutive,
        spot: Dual::from_value(100.0),
        strike: Dual::from_value(100.0),
        barrier: Dual::from_value(120.0),
        rebate: Dual::from_value(0.0),
        window_duration: Dual::from_value(0.05),
        rate: Dual::from_value(0.03),
        div_yield: Dual::from_value(0.0),
        vol: Dual::from_value(0.2),
        expiry: nan_expiry,
    };
    let lat = price_parisian_option_lattice(&p_spec, 32);
    let mc = price_parisian_option_mc_ad(&p_spec, 64, 16, 1e-2, 42);
    assert!(lat.all_lanes_finite() && lat.val == 0.0);
    assert!(mc.all_lanes_finite() && mc.val == 0.0);
}

#[test]
fn digital_american_at_hit_rad_zero_dual2_negative_rate_and_tape_rollback() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};

    // Dual2 near rad = mu^2 + 2r/sigma^2 -> 0+ has no spurious sqrt singularity.
    let r0 = -0.005 + 1e-16;
    let ad = price_analytic_digital_american(&DigitalAmericanSpec {
        option_type: OptionType::Call,
        payoff: DigitalPayoffKind::CashOrNothing(Dual2::<1>::from_value(1.0)),
        variant: DigitalAmericanVariant::KnockInAtHit,
        spot: Dual2::from_value(100.0),
        strike: Dual2::from_value(110.0),
        rate: Dual2::<1>::variable(r0, 0),
        div_yield: Dual2::from_value(-0.005),
        vol: Dual2::from_value(0.20),
        expiry: Dual2::from_value(1.0),
    })
    .unwrap();
    let f_r = |r: f64| {
        price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: OptionType::Call,
            payoff: DigitalPayoffKind::CashOrNothing(1.0),
            variant: DigitalAmericanVariant::KnockInAtHit,
            spot: 100.0,
            strike: 110.0,
            rate: r,
            div_yield: -0.005,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap()
    };
    let h = 1e-4;
    let d1_fd = (f_r(r0 + h) - f_r(r0 - h)) / (2.0 * h);
    let d2_fd = (f_r(r0 + h) - 2.0 * f_r(r0) + f_r(r0 - h)) / (h * h);
    assert!(ad.all_lanes_finite());
    assert!(
        (ad.d1[0] - d1_fd).abs() < 1e-6,
        "d1 {} vs {d1_fd}",
        ad.d1[0]
    );
    assert!(
        (ad.d2[0][0] - d2_fd).abs() < 1e-4,
        "d2 {} vs {d2_fd}",
        ad.d2[0][0]
    );
    assert!((ad.d2[0][0] - (-1.650_668)).abs() < 1e-4);

    // Negative radicand (r = q = -0.01, rad = -0.25) prices smoothly with accurate Dual2.
    let neg_ad = price_analytic_digital_american(&DigitalAmericanSpec {
        option_type: OptionType::Call,
        payoff: DigitalPayoffKind::CashOrNothing(Dual2::<1>::from_value(1.0)),
        variant: DigitalAmericanVariant::KnockInAtHit,
        spot: Dual2::from_value(100.0),
        strike: Dual2::from_value(110.0),
        rate: Dual2::<1>::variable(-0.01, 0),
        div_yield: Dual2::from_value(-0.01),
        vol: Dual2::from_value(0.20),
        expiry: Dual2::from_value(1.0),
    })
    .unwrap();
    let f_neg = |r: f64| {
        price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: OptionType::Call,
            payoff: DigitalPayoffKind::CashOrNothing(1.0),
            variant: DigitalAmericanVariant::KnockInAtHit,
            spot: 100.0,
            strike: 110.0,
            rate: r,
            div_yield: -0.01,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap()
    };
    let d1_neg = (f_neg(-0.01 + h) - f_neg(-0.01 - h)) / (2.0 * h);
    let d2_neg = (f_neg(-0.01 + h) - 2.0 * f_neg(-0.01) + f_neg(-0.01 - h)) / (h * h);
    assert!(neg_ad.all_lanes_finite() && neg_ad.val > 0.0 && neg_ad.val <= (0.01_f64).exp());
    assert!((neg_ad.d1[0] - d1_neg).abs() < 1e-6);
    assert!((neg_ad.d2[0][0] - d2_neg).abs() < 1e-4);

    // Smooth continuity across the negative Taylor-ball boundary (|rad| * (l^2 + w) = 1e-3).
    let l2_plus_w = (110.0_f64 / 100.0).ln().powi(2) + 0.04;
    let rad_edge = -1e-3 / l2_plus_w;
    let r_in = 0.02 * (rad_edge * 0.999 - 0.25);
    let r_out = 0.02 * (rad_edge * 1.001 - 0.25);
    assert!((f_r(r_in) - f_r(r_out)).abs() < 1e-5);

    // TapeScope::rollback_on_err on invalid inputs leaves ArenaTape length unchanged.
    let guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.input(100.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        price_analytic_digital_american(&DigitalAmericanSpec {
            option_type: OptionType::Call,
            payoff: DigitalPayoffKind::CashOrNothing(TapeVar::from_f64(1.0)),
            variant: DigitalAmericanVariant::KnockInAtHit,
            spot: s_tv,
            strike: TapeVar::from_f64(110.0),
            rate: TapeVar::from_f64(0.05),
            div_yield: TapeVar::from_f64(0.0),
            vol: TapeVar::from_f64(-0.10),
            expiry: TapeVar::from_f64(1.0),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn analytic_barriers_ext_tape_rollback_dual2_large_log_power_and_qd_x_max_guards() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

    // 1. All 3 public entry points in analytic_barriers_ext roll back ArenaTape on late Err.
    let guard = TapeScope::guard();
    let (s_tv, v_tv) = TapeScope::with_active(|t| (t.input(100.0), t.input(0.20)));
    let before = TapeScope::with_active(|t| t.len());

    // Overflowing negative rate on a Put (K * exp(-r*T) -> +inf) triggers late non-finite output
    // after intermediate tape nodes are recorded; TapeScope::rollback_on_err must restore `before`.
    assert!(
        price_analytic_soft_barrier(&SoftBarrierSpec {
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            spot: s_tv,
            strike: TapeVar::from_f64(100.0),
            barrier_lo: TapeVar::from_f64(110.0),
            barrier_hi: TapeVar::from_f64(120.0),
            rate: TapeVar::from_f64(-1000.0),
            div_yield: TapeVar::zero(),
            vol: v_tv,
            expiry: TapeVar::from_f64(1.0),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        price_partial_time_barrier(&PartialTimeBarrierSpec {
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            barrier_range: PartialBarrierRange::Start,
            spot: s_tv,
            strike: TapeVar::from_f64(100.0),
            barrier: TapeVar::from_f64(120.0),
            cover_event_time: TapeVar::from_f64(0.5),
            expiry: TapeVar::from_f64(1.0),
            rate: TapeVar::from_f64(-1000.0),
            div_yield: TapeVar::zero(),
            vol: v_tv,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        price_two_asset_barrier(&TwoAssetBarrierSpec {
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            spot1: s_tv,
            spot2: s_tv,
            strike: TapeVar::from_f64(100.0),
            barrier: TapeVar::from_f64(120.0),
            rate: TapeVar::from_f64(-1000.0),
            div_yield1: TapeVar::zero(),
            div_yield2: TapeVar::zero(),
            vol1: v_tv,
            vol2: v_tv,
            correlation: TapeVar::from_f64(0.5),
            expiry: TapeVar::from_f64(1.0),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());

    // 2. safe_power_times_bvn large log_power (>= 300) and zero-weight Dual2 lanes stay finite (no NaN leak).
    let pt_d2 = price_partial_time_barrier(&PartialTimeBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpOut,
        barrier_range: PartialBarrierRange::Start,
        spot: Dual2::<2>::variable(100.0, 0),
        strike: Dual2::from_value(100.0),
        barrier: Dual2::from_value(145.0),
        cover_event_time: Dual2::from_value(0.5),
        expiry: Dual2::from_value(1.0),
        rate: Dual2::from_value(0.20),
        div_yield: Dual2::from_value(0.0),
        vol: Dual2::variable(0.02, 1),
    })
    .unwrap();
    assert!(
        pt_d2.all_lanes_finite(),
        "partial-time large log_power Dual2 leaked NaN: {pt_d2:?}"
    );

    let ta_d2 = price_two_asset_barrier(&TwoAssetBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpOut,
        spot1: Dual2::<2>::variable(100.0, 0),
        spot2: Dual2::from_value(100.0),
        strike: Dual2::from_value(100.0),
        barrier: Dual2::from_value(145.0),
        rate: Dual2::from_value(0.20),
        div_yield1: Dual2::from_value(0.0),
        div_yield2: Dual2::from_value(0.0),
        vol1: Dual2::variable(0.02, 1),
        vol2: Dual2::from_value(0.02),
        correlation: Dual2::from_value(0.5),
        expiry: Dual2::from_value(1.0),
    })
    .unwrap();
    assert!(
        ta_d2.all_lanes_finite(),
        "two-asset large log_power Dual2 leaked NaN: {ta_d2:?}"
    );

    // Also verify Dual2 against central FD in the moderate large-log_power regime.
    let eval_ta = |s1: f64, v1: f64| {
        price_two_asset_barrier(&TwoAssetBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpOut,
            spot1: s1,
            spot2: 100.0,
            strike: 100.0,
            barrier: 125.0,
            rate: 0.12,
            div_yield1: 0.0,
            div_yield2: 0.0,
            vol1: v1,
            vol2: 0.04,
            correlation: 0.5,
            expiry: 1.0,
        })
        .unwrap()
    };
    let ta_mod = price_two_asset_barrier(&TwoAssetBarrierSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpOut,
        spot1: Dual2::<2>::variable(100.0, 0),
        spot2: Dual2::from_value(100.0),
        strike: Dual2::from_value(100.0),
        barrier: Dual2::from_value(125.0),
        rate: Dual2::from_value(0.12),
        div_yield1: Dual2::from_value(0.0),
        div_yield2: Dual2::from_value(0.0),
        vol1: Dual2::variable(0.04, 1),
        vol2: Dual2::from_value(0.04),
        correlation: Dual2::from_value(0.5),
        expiry: Dual2::from_value(1.0),
    })
    .unwrap();
    assert!(ta_mod.all_lanes_finite());
    let h = 1e-4;
    let fd_s = (eval_ta(100.0 + h, 0.04) - eval_ta(100.0 - h, 0.04)) / (2.0 * h);
    assert!((ta_mod.d1[0] - fd_s).abs() < 1e-6);

    // 3. qd_put_x_max guards: reject negative strike and non-finite AD derivative lanes.
    use ql_exotics::qd_put_x_max;
    assert!(qd_put_x_max(-1.0_f64, 0.05, 0.02).is_err());
    assert!(
        qd_put_x_max(
            Dual::<1> {
                val: 100.0,
                d: [f64::NAN],
            },
            Dual::from_value(0.05),
            Dual::from_value(0.02),
        )
        .is_err()
    );
    assert!(
        qd_put_x_max(
            Dual::<1>::from_value(100.0),
            Dual {
                val: 0.05,
                d: [f64::INFINITY],
            },
            Dual::from_value(0.02),
        )
        .is_err()
    );
    let x_ok = qd_put_x_max(
        Dual::<1>::variable(100.0, 0),
        Dual::from_value(0.02),
        Dual::from_value(0.05),
    )
    .unwrap();
    assert!((x_ok.val - 40.0).abs() < 1e-13 && (x_ok.d[0] - 0.4).abs() < 1e-14);
}
