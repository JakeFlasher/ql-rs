mod common;
use common::{assert_close, fd2_first, fd2_second_diag};
use ql_ad::{Dual, Dual2, Real};
use ql_math::quadrature::gauss_legendre;
use ql_vol::{
    AbcdAtmVolCurve, AbcdCalibration, AbcdCalibrationConfig, AbcdError, AbcdFunction,
    KahaleSmileConfig, KahaleSmileSection, NoArbSabrConfig, NoArbSabrError, NoArbSabrParams,
    NoArbSabrSmile, NoArbSabrSmileSection, PiecewiseBlackVarianceSurface, PiecewiseSurfaceConfig,
    PiecewiseSurfaceError, SliceSmileInterpolation, SurfaceDate, abcd_black_volatility,
    black76_undiscounted, normal_sabr_vol,
};
use std::sync::Arc;

// ============================================================================
// 1. KahaleSmileSection Tests
// ============================================================================

#[test]
fn kahale_matches_quantlib_oracle_and_preserves_c1_wings_and_convexity() {
    let atm = 0.05;
    let t = 1.0;
    let strikes: Vec<f64> = (1..=10).map(|i| i as f64 * 0.01).collect();
    let vols: Vec<f64> = strikes
        .iter()
        .map(|&k| 0.40 - 1.5 * (k - atm) + 15.0 * (k - atm) * (k - atm))
        .collect();

    let k_nointerp = KahaleSmileSection::new(atm, t, &strikes, &vols, false, false).unwrap();
    let k_interp = KahaleSmileSection::new(atm, t, &strikes, &vols, true, false).unwrap();
    let k_interp_ql_core2 = KahaleSmileSection::from_black_vols(
        atm,
        t,
        &strikes,
        &vols,
        KahaleSmileConfig {
            interpolate_interior: true,
            forced_left_index: Some(2),
            ..KahaleSmileConfig::default()
        },
    )
    .unwrap();

    assert_close(
        k_nointerp.left_core_strike(),
        0.01,
        1e-12,
        "nointerp left core",
    );
    assert_close(
        k_nointerp.right_core_strike(),
        0.10,
        1e-12,
        "nointerp right core",
    );
    // Our cancellation-free left wing preserves all 10 arbitrage-free strikes [0.01 .. 0.10],
    // while forced_left_index = Some(2) matches C++ QuantLib's [0.02 .. 0.10] fallback core!
    assert_close(k_interp.left_core_strike(), 0.01, 1e-12, "interp left core");
    assert_close(
        k_interp.right_core_strike(),
        0.10,
        1e-12,
        "interp right core",
    );
    assert_close(
        k_interp_ql_core2.left_core_strike(),
        0.02,
        1e-12,
        "ql core2 left",
    );

    // Cross-check against C++ QuantLib 2bcbddf reference values.
    let ql_ref = [
        (0.002, 0.0480000000000799, 0.048),
        (0.005, 0.045000002745425, 0.0450000000041912),
        (0.01, 0.0400012189714134, 0.0400001222824168),
        (0.035, 0.016980903371183, 0.0169879192918726),
        (0.05, 0.0079259709439103, 0.0079259709439103),
        (0.085, 0.000776186871901997, 0.000773107575468894),
        (0.10, 0.000271066919913317, 0.000271066919913311),
        (0.15, 9.21199446890508e-6, 2.67928168043321e-5),
        (0.25, 2.38791791499902e-8, 6.08454578883499e-7),
    ];
    for &(k, ref_ni, ref_in) in &ql_ref {
        assert_close(
            k_nointerp.call_price(k),
            ref_ni,
            1e-10,
            "kahale nointerp call",
        );
        assert_close(
            k_interp_ql_core2.call_price(k),
            ref_in,
            1e-10,
            "kahale interp call (QL core 0.02..0.10)",
        );
        let iv_ni = k_nointerp.implied_vol(k).unwrap();
        let iv_in = k_interp.implied_vol(k).unwrap();
        assert!(iv_ni > 0.0 && iv_ni.is_finite());
        assert!(iv_in > 0.0 && iv_in.is_finite());
    }
    // Verify k_interp reproduces ALL 10 input implied volatilities at pillar strikes [0.01 .. 0.10].
    for (&k, &v) in strikes.iter().zip(&vols) {
        assert_close(
            k_interp.implied_vol(k).unwrap(),
            v,
            1e-11,
            "exact pillar vol repricing",
        );
    }

    // Boundary invariants: c(0) = F, lim_{K -> inf} c(K) = 0, and put-call parity.
    assert_close(k_interp.call_price(0.0), atm, 1e-15, "c(0) == F");
    assert!(k_interp.call_price(2.0) < 1e-15);

    // Exact C^1 matching across ALL knots of k_interp (0.02, 0.03, ..., 0.10).
    for i in 2..=10 {
        let knot = i as f64 * 0.01;
        let eps = 1e-10;
        let c_l = k_interp.call_price(knot - eps);
        let c_r = k_interp.call_price(knot + eps);
        assert_close(c_l, c_r, 2e-10, "C^0 continuity across knot");

        let d_l = k_interp.digital_call(knot - eps);
        let d_r = k_interp.digital_call(knot + eps);
        assert_close(d_l, d_r, 1e-7, "C^1 slope continuity across knot");
    }

    // Dense Breeden-Litzenberger check across left wing, interior, and right wing.
    let mut prev_dig = 1.0;
    for step in 1..=400 {
        let k = step as f64 * 0.0006;
        let call = k_interp.call_price(k);
        let put = k_interp.put_price(k);
        assert_close(call - put, atm - k, 1e-14, "put-call parity");

        let dig = k_interp.digital_call(k);
        let dens = k_interp.density(k);
        assert!(
            (0.0..=1.0).contains(&dig) && dig <= prev_dig + 1e-12,
            "monotone digital call in [0, 1] at k={k}: prev={prev_dig}, cur={dig}"
        );
        assert!(
            dens >= 0.0 && dens.is_finite(),
            "non-negative density at k={k}"
        );
        prev_dig = dig;
    }

    // Verify analytical Dual2 strike derivatives of option_price_ad and implied_vol_ad.
    for &k_test in &[0.008, 0.045, 0.14] {
        let k_d2 = Dual2::<1>::variable(k_test, 0);
        let c_d2 = k_interp.option_price_ad(k_d2, true, Dual2::from_f64(1.0));
        assert_close(
            -c_d2.d1[0],
            k_interp.digital_call(k_test),
            1e-11,
            "AD -dc/dK == digital",
        );
        assert_close(
            c_d2.d2[0][0],
            k_interp.density(k_test),
            1e-9,
            "AD d2c/dK2 == density",
        );

        let iv_d2 = k_interp.implied_vol_ad(k_d2).unwrap();
        let h1 = 1e-6;
        let fd_d1 = fd2_first(|k| k_interp.implied_vol(k).unwrap(), k_test, h1);
        let fd_d2 = fd2_first(
            |k| {
                k_interp
                    .implied_vol_ad(Dual::<1>::variable(k, 0))
                    .unwrap()
                    .d[0]
            },
            k_test,
            h1,
        );
        assert_close(
            iv_d2.d1[0],
            fd_d1,
            1e-7 * (1.0 + fd_d1.abs()),
            "Kahale iv d1",
        );
        assert_close(
            iv_d2.d2[0][0],
            fd_d2,
            1e-5 * (1.0 + fd_d2.abs()),
            "Kahale iv d2",
        );
    }
}

#[test]
fn kahale_arbitrage_point_deletion_and_exponential_wing_and_shifted_smile() {
    let atm = 0.05;
    let t = 1.0;
    let strikes: Vec<f64> = (1..=10).map(|i| i as f64 * 0.01).collect();
    let base_calls: Vec<f64> = strikes
        .iter()
        .map(|&k| black76_undiscounted(atm, k, 0.50, t, true))
        .collect();

    // 1. Leftmost call violates slope >= -1 from (0, F): calls[0] > F - k[0] is fine, wait:
    // in QuantLib markovfunctional.cpp line 759, calls1[0] = (atm - strikes[0]) + 0.0010 creates
    // a butterfly concavity at k=0.01 vs k=0.02!
    let mut calls_left_arb = base_calls.clone();
    calls_left_arb[0] = (atm - strikes[0]) + 0.0010;
    let sec_l_keep = KahaleSmileSection::from_call_prices(
        atm,
        t,
        &strikes,
        &calls_left_arb,
        1.0,
        KahaleSmileConfig::default(),
    )
    .unwrap();
    let sec_l_del = KahaleSmileSection::from_call_prices(
        atm,
        t,
        &strikes,
        &calls_left_arb,
        1.0,
        KahaleSmileConfig::default()
            .with_interpolate_interior(true)
            .with_delete_arbitrage_points(true),
    )
    .unwrap();
    assert_close(
        sec_l_keep.left_core_strike(),
        0.02,
        1e-10,
        "left arb core without deletion",
    );
    assert_close(
        sec_l_del.left_core_strike(),
        0.02,
        1e-10,
        "left arb core with deletion",
    );

    // 2. Interior/right butterfly violation at index 8 (strike = 0.09), matching QuantLib ksec31/ksec32.
    let mut calls_right_arb = base_calls.clone();
    calls_right_arb[8] = 0.9 * calls_right_arb[9] + 0.1 * calls_right_arb[8];
    let sec_r_keep = KahaleSmileSection::from_call_prices(
        atm,
        t,
        &strikes,
        &calls_right_arb,
        1.0,
        KahaleSmileConfig::default(),
    )
    .unwrap();
    let sec_r_del = KahaleSmileSection::from_call_prices(
        atm,
        t,
        &strikes,
        &calls_right_arb,
        1.0,
        KahaleSmileConfig::default()
            .with_interpolate_interior(true)
            .with_delete_arbitrage_points(true),
    )
    .unwrap();
    assert_close(
        sec_r_keep.right_core_strike(),
        0.08,
        1e-10,
        "right core stops before 0.09 without deletion",
    );
    assert_close(
        sec_r_del.right_core_strike(),
        0.10,
        1e-10,
        "deleting 0.09 restores 0.10 into AF core",
    );

    // Verify exponential right-wing and shifted lognormal rate smile (shift = 0.03, negative strikes!).
    let shift = 0.03;
    let fwd_neg = -0.005;
    let rate_strikes = [-0.02, -0.01, -0.005, 0.0, 0.01, 0.02, 0.03];
    let rate_vols = [0.45, 0.40, 0.38, 0.37, 0.375, 0.39, 0.41];
    let shifted_kahale = KahaleSmileSection::from_black_vols(
        fwd_neg,
        2.0,
        &rate_strikes,
        &rate_vols,
        KahaleSmileConfig::default()
            .with_shift(shift)
            .with_interpolate_interior(true)
            .with_exponential_right_wing(true)
            .with_discount(0.95),
    )
    .unwrap();
    assert_close(
        shifted_kahale.call_price(-shift),
        0.95 * (fwd_neg + shift),
        1e-14,
        "shifted boundary c(-shift) = D * (F + shift)",
    );
    for step in 1..=200 {
        let k = -shift + step as f64 * 0.0005;
        assert!(shifted_kahale.density(k) >= 0.0);
    }
}

// ============================================================================
// 2. NoArbSabrSmile Tests
// ============================================================================

#[test]
fn noarb_sabr_matches_doust_hagan_benchmark_and_exact_cev_absorption() {
    // 1. Exact CEV limit (nu = 0, beta = 0.5): gamma = 1 / (2*(1 - 0.5)) = 1,
    // so exact analytical zero-strike absorption probability is Q(1, z_F^2 / (2*tau)) = exp(-2*F / (alpha^2 * tau))!
    let f_cev = 0.02;
    let alpha_cev = 0.15;
    let tau_cev = 2.0;
    let cev_smile = NoArbSabrSmile::with_config(
        NoArbSabrParams {
            forward: f_cev,
            expiry: tau_cev,
            alpha: alpha_cev,
            beta: 0.5,
            nu: 0.0,
            rho: 0.0,
        },
        NoArbSabrConfig {
            left_intervals: 160,
            right_intervals: 260,
            time_steps: 80,
        },
    )
    .unwrap();
    let exact_cev_abs = (-2.0 * f_cev / (alpha_cev * alpha_cev * tau_cev)).exp();
    assert_close(
        cev_smile.absorption_probability(),
        exact_cev_abs,
        1.5e-3,
        "PDE CEV zero-strike absorption probability vs exact exp(-2F/(alpha^2*tau))",
    );
    assert_close(
        cev_smile.numerical_forward(),
        f_cev,
        1e-14,
        "CEV martingale forward",
    );

    // 2. Doust (2012) Figure 3 / QuantLib NoArbSabrTests::testConsistencyWithHagan
    let nas = NoArbSabrSmileSection::new(1.0, 0.0488, 0.026, 0.5, 0.4, -0.1).unwrap();
    assert!(nas.absorption_probability() >= 0.0 && nas.absorption_probability() < 1e-8);
    assert_close(
        nas.numerical_forward(),
        0.0488,
        1e-14,
        "Doust Fig 3 martingale forward",
    );
    assert_close(nas.call_price_undiscounted(0.0), 0.0488, 1e-14, "C(0) == F");

    for step in 1..=140 {
        let k = step as f64 * 0.001;
        let nvol_hagan = normal_sabr_vol(0.0488, k, 1.0, 0.026, 0.5, -0.1, 0.4);
        let hagan_call = ql_vol::bachelier_price(0.0488, k, nvol_hagan, 1.0, 1.0, true);
        let nas_call = nas.call_price_undiscounted(k);
        assert!(
            (nas_call - hagan_call).abs() < 2.5e-5,
            "Doust Fig 3 price parity at k={k}: nas={nas_call}, hagan={hagan_call}"
        );
        assert!(nas.density(k) >= 0.0);
    }
}

#[test]
fn noarb_sabr_eliminates_low_strike_negative_density_and_supports_dual2_sensitivities() {
    // Stressed low-strike high-vol regimes where standard Hagan expansion fails with negative density!
    let stressed_cases = [
        (5.0, 0.03, 0.06, 0.25, 0.6, -0.5),
        (2.0, 0.02, 0.05, 0.30, 0.5, -0.4),
        (10.0, 0.03, 0.04, 0.20, 0.5, -0.3),
    ];

    for &(tau, f, alpha, beta, nu, rho) in &stressed_cases {
        // Confirm standard Hagan normal/lognormal expansion produces negative butterfly second-differences near K -> 0.
        let dk = 0.0005;
        let mut min_hagan_d2c = f64::INFINITY;
        for m in 2..40 {
            let k = m as f64 * dk;
            let c_m = ql_vol::bachelier_price(
                f,
                k - dk,
                normal_sabr_vol(f, k - dk, tau, alpha, beta, rho, nu),
                tau,
                1.0,
                true,
            );
            let c_0 = ql_vol::bachelier_price(
                f,
                k,
                normal_sabr_vol(f, k, tau, alpha, beta, rho, nu),
                tau,
                1.0,
                true,
            );
            let c_p = ql_vol::bachelier_price(
                f,
                k + dk,
                normal_sabr_vol(f, k + dk, tau, alpha, beta, rho, nu),
                tau,
                1.0,
                true,
            );
            min_hagan_d2c = min_hagan_d2c.min((c_p - 2.0 * c_0 + c_m) / (dk * dk));
        }
        assert!(
            min_hagan_d2c < -1.0,
            "standard Hagan should exhibit negative density in stressed regime, got {min_hagan_d2c}"
        );

        let nas = NoArbSabrSmile::new(tau, f, alpha, beta, nu, rho).unwrap();
        let abs_p = nas.absorption_probability();
        assert!(
            abs_p > 0.05 && abs_p < 0.95,
            "expected material absorption probability in (0.05, 0.95), got {abs_p}"
        );
        // Probability + martingale conservation to machine precision!
        assert_close(
            abs_p + nas.digital_call_undiscounted(0.0),
            1.0,
            1e-12,
            "unit total probability conservation",
        );
        assert_close(
            nas.numerical_forward(),
            f,
            1e-13,
            "martingale forward conservation even under 30-50% zero-strike absorption",
        );
        assert_close(nas.call_price_undiscounted(0.0), f, 1e-13, "C(0) == F");

        let mut prev_call = f;
        let mut prev_dig = nas.digital_call_undiscounted(0.0);
        for step in 1..=250 {
            let k = step as f64 * (3.0 * f / 250.0);
            let c = nas.call_price_undiscounted(k);
            let p = nas.put_price_undiscounted(k);
            let dig = nas.digital_call_undiscounted(k);
            let dens = nas.density(k);

            assert!(c >= (f - k).max(0.0) - 1e-14 && c <= prev_call + 1e-14);
            assert_close(c - p, f - k, 1e-13, "NoArbSABR put-call parity");
            assert!(dig >= 0.0 && dig <= prev_dig + 1e-13);
            assert!(dens >= 0.0 && dens.is_finite());

            let iv_b = nas.implied_black_vol(k).unwrap();
            let iv_n = nas.implied_normal_vol(k).unwrap();
            assert!(iv_b > 0.0 && iv_b.is_finite());
            assert!(iv_n > 0.0 && iv_n.is_finite());

            prev_call = c;
            prev_dig = dig;
        }
    }

    // Verify generic Dual2 sensitivities wrt (forward, alpha) and validation guards.
    assert!(matches!(
        NoArbSabrSmile::new(1.0, 0.03, 0.04, 1.0, 0.4, -0.2),
        Err(NoArbSabrError::InvalidInput(_))
    ));

    let cfg_fast = NoArbSabrConfig {
        left_intervals: 50,
        right_intervals: 90,
        time_steps: 24,
    };
    let f0 = 0.03;
    let a0 = 0.045;
    let k0 = 0.025;
    let f_d2 = Dual2::<2>::variable(f0, 0);
    let a_d2 = Dual2::<2>::variable(a0, 1);
    let smile_d2 = NoArbSabrSmile::with_config(
        NoArbSabrParams {
            forward: f_d2,
            expiry: Dual2::from_f64(2.0),
            alpha: a_d2,
            beta: Dual2::from_f64(0.35),
            nu: Dual2::from_f64(0.45),
            rho: Dual2::from_f64(-0.35),
        },
        cfg_fast,
    )
    .unwrap();
    let iv_d2 = smile_d2.implied_black_vol(Dual2::from_f64(k0)).unwrap();

    let eps = 1e-5;
    let eval_iv = |df: f64, da: f64| -> f64 {
        NoArbSabrSmile::with_config(
            NoArbSabrParams {
                forward: f0 + df,
                expiry: 2.0,
                alpha: a0 + da,
                beta: 0.35,
                nu: 0.45,
                rho: -0.35,
            },
            cfg_fast,
        )
        .unwrap()
        .implied_black_vol(k0)
        .unwrap()
    };
    assert_close(
        iv_d2.d1[0],
        fd2_first(|df| eval_iv(df, 0.0), 0.0, eps),
        5e-6,
        "NoArbSABR Dual2 d(iv)/dF",
    );
    assert_close(
        iv_d2.d1[1],
        fd2_first(|da| eval_iv(0.0, da), 0.0, eps),
        5e-6,
        "NoArbSABR Dual2 d(iv)/dalpha",
    );
    assert_close(
        iv_d2.d2[1][1],
        fd2_second_diag(|da| eval_iv(0.0, da), 0.0, eps),
        5e-4,
        "NoArbSABR Dual2 d2(iv)/dalpha2",
    );
}

// ============================================================================
// 3. AbcdFunction, AbcdCalibration & AbcdAtmVolCurve Tests
// ============================================================================

#[test]
fn abcd_function_analytical_integrals_degenerate_limits_and_validation() {
    // 1. Validation guards: a + d > 0, c > 0, d >= 0, and interior stationary minimum >= 0.
    assert!(matches!(
        AbcdFunction::validate(-0.20, 0.10, 0.50, 0.20),
        Err(AbcdError::InvalidParameters(_))
    ));
    assert!(matches!(
        AbcdFunction::validate(0.10, 0.10, 0.0, 0.10),
        Err(AbcdError::InvalidParameters(_))
    ));
    assert!(matches!(
        AbcdFunction::validate(0.20, 0.10, 0.50, -0.01),
        Err(AbcdError::InvalidParameters(_))
    ));
    // b = -0.80 creates deep negative dip below d = 0.05 at u* = 1/c - a/b > 0.
    assert!(matches!(
        AbcdFunction::validate(0.10, -0.80, 0.50, 0.05),
        Err(AbcdError::InvalidParameters(_))
    ));

    // 2. Match C++ QuantLib 2bcbddf oracle values to machine precision.
    let fn_ql = AbcdFunction::new(-0.06, 0.17, 0.54, 0.17).unwrap();
    assert_close(fn_ql.maximum_location(), 2.20479302832244, 1e-13, "maxLoc");
    assert_close(
        fn_ql.maximum_volatility(),
        fn_ql.eval(fn_ql.maximum_location()),
        1e-15,
        "maxVol == f(maxLoc)",
    );
    assert_close(
        fn_ql.covariance(0.5, 2.5, 3.0, 5.0).unwrap(),
        0.123157914784899,
        1e-14,
        "QL covariance",
    );
    assert_close(
        fn_ql.variance(0.5, 2.5, 3.0).unwrap(),
        0.122965976501095,
        1e-14,
        "QL variance",
    );
    assert_close(
        fn_ql.volatility(0.0, 3.0, 3.0).unwrap(),
        0.237550348286244,
        1e-14,
        "QL volatility",
    );

    // 3. Cross-check analytical covariance, variance, primitive, and definite_integral against 32-pt Gauss-Legendre.
    let gl = gauss_legendre(32);
    for &(t1, t2, big_t, big_s) in &[
        (0.0, 1.5, 2.0, 4.0),
        (0.5, 2.5, 3.0, 5.0),
        (1.2, 3.8, 3.0, 5.0), // t2 exceeds min(T, S) = 3.0 -> cutoff at 3.0!
    ] {
        let hi = f64::min(t2, f64::min(big_t, big_s));
        let mid = 0.5 * (t1 + hi);
        let half = 0.5 * (hi - t1);
        let mut num_cov = 0.0;
        for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
            let u = mid + half * x;
            num_cov += w * half * fn_ql.instantaneous_covariance(u, big_t, big_s);
        }
        assert_close(
            fn_ql.covariance(t1, t2, big_t, big_s).unwrap(),
            num_cov,
            1e-14,
            "ABCD covariance vs 32-pt Gauss-Legendre",
        );
    }

    let mut num_int = 0.0;
    for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
        let u = 2.0 + 1.5 * x;
        num_int += w * 1.5 * fn_ql.eval(u);
    }
    assert_close(
        fn_ql.definite_integral(0.5, 3.5).unwrap(),
        num_int,
        1e-14,
        "ABCD definite_integral vs Gauss-Legendre",
    );

    // 4. Degenerate tiny-c and huge-c limits (no 0/0 cancellation, no exp(+c*T) overflow!).
    let f_tiny1 = AbcdFunction::new(0.0, 0.0, 1e-15, 1.0).unwrap();
    let f_tiny2 = AbcdFunction::new(1.0, 0.0, 1e-50, 0.0).unwrap();
    let f_huge = AbcdFunction::new(0.10, 0.20, 45.0, 0.15).unwrap();
    assert_close(
        f_tiny1.covariance(0.0, 1.0, 1.0, 1.0).unwrap(),
        1.0,
        1e-14,
        "tiny c #1",
    );
    assert_close(
        f_tiny2.covariance(0.0, 1.0, 1.0, 1.0).unwrap(),
        1.0,
        1e-14,
        "tiny c #2",
    );
    assert!(
        f_huge
            .covariance(0.0, 30.0, 30.0, 30.0)
            .unwrap()
            .is_finite()
    );
}

#[test]
fn abcd_calibration_parameter_recovery_atm_curve_and_ift_sensitivities() {
    let true_fn = AbcdFunction::new(-0.06, 0.17, 0.54, 0.17).unwrap();
    let tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
    let target_vols: Vec<f64> = tenors
        .iter()
        .map(|&t| abcd_black_volatility(t, true_fn.a, true_fn.b, true_fn.c, true_fn.d).unwrap())
        .collect();

    // Recover from perturbed guesses (both unweighted and vega-weighted).
    for vega_weighted in [false, true] {
        let cal = AbcdCalibration::fit_with_config(
            &tenors,
            &target_vols,
            AbcdCalibrationConfig::default()
                .with_guesses(-0.01, 0.08, 0.30, 0.14)
                .with_vega_weighted(vega_weighted),
        )
        .unwrap();
        assert!(cal.converged());
        assert_close(cal.a(), true_fn.a, 1e-10, "recovered a");
        assert_close(cal.b(), true_fn.b, 1e-10, "recovered b");
        assert_close(cal.c(), true_fn.c, 1e-10, "recovered c");
        assert_close(cal.d(), true_fn.d, 1e-10, "recovered d");
        assert!(cal.max_error() < 1e-12);
    }

    // AbcdAtmVolCurve exact pillar repricing via k(t) on noisy market quotes with an excluded tenor.
    let noisy_vols = [0.145, 0.168, 0.198, 0.228, 0.236, 0.231, 0.220, 0.208];
    let inc = [true, true, true, false, true, true, true, true];
    let curve = AbcdAtmVolCurve::new(
        &tenors,
        &noisy_vols,
        Some(&inc),
        AbcdCalibrationConfig::default().with_vega_weighted(true),
    )
    .unwrap();
    for (j, (&t, &mkt)) in tenors.iter().zip(&noisy_vols).enumerate() {
        if inc[j] {
            assert_close(
                curve.atm_vol(t).unwrap(),
                mkt,
                1e-14,
                "AbcdAtmVolCurve pillar repricing",
            );
            assert_close(
                curve.atm_variance(t).unwrap(),
                mkt * mkt * t,
                1e-14,
                "AbcdAtmVolCurve pillar variance",
            );
        }
    }
    assert_close(
        curve.atm_variance(0.0).unwrap(),
        0.0,
        1e-15,
        "zero-time ATM variance",
    );

    // Verify IFT sensitivities (Dual, Dual2, and IftSystemSensitivity) wrt input market vol quote #2!
    let mut vols_d2: Vec<Dual2<1>> = noisy_vols.iter().map(|&v| Dual2::from_f64(v)).collect();
    vols_d2[2] = Dual2::variable(noisy_vols[2], 0);
    let cal_d2 = AbcdCalibration::fit(&tenors, &vols_d2, false).unwrap();
    let cal_f64 = AbcdCalibration::fit(&tenors, &noisy_vols, false).unwrap();
    let ift_jac = cal_f64.ift_sensitivity().unwrap().jacobian_dtheta_dq();

    let h = 1e-6;
    let mut v_up = noisy_vols;
    v_up[2] += h;
    let mut v_dn = noisy_vols;
    v_dn[2] -= h;
    let cal_up = AbcdCalibration::fit(&tenors, &v_up, false).unwrap();
    let cal_dn = AbcdCalibration::fit(&tenors, &v_dn, false).unwrap();

    let fd_da = (cal_up.a() - cal_dn.a()) / (2.0 * h);
    let fd_db = (cal_up.b() - cal_dn.b()) / (2.0 * h);
    let fd_dc = (cal_up.c() - cal_dn.c()) / (2.0 * h);
    let fd_dd = (cal_up.d() - cal_dn.d()) / (2.0 * h);
    let mut vols_d1_up: Vec<Dual<1>> = noisy_vols.iter().map(|&v| Dual::from_f64(v)).collect();
    vols_d1_up[2] = Dual::variable(noisy_vols[2] + h, 0);
    let mut vols_d1_dn: Vec<Dual<1>> = noisy_vols.iter().map(|&v| Dual::from_f64(v)).collect();
    vols_d1_dn[2] = Dual::variable(noisy_vols[2] - h, 0);
    let cal_d1_up = AbcdCalibration::fit(&tenors, &vols_d1_up, false).unwrap();
    let cal_d1_dn = AbcdCalibration::fit(&tenors, &vols_d1_dn, false).unwrap();
    let fd_d2a = (cal_d1_up.a().d[0] - cal_d1_dn.a().d[0]) / (2.0 * h);

    assert_close(cal_d2.a().d1[0], fd_da, 1e-8, "IFT da/dq_2");
    assert_close(cal_d2.b().d1[0], fd_db, 1e-8, "IFT db/dq_2");
    assert_close(cal_d2.c().d1[0], fd_dc, 1e-8, "IFT dc/dq_2");
    assert_close(cal_d2.d().d1[0], fd_dd, 1e-8, "IFT dd/dq_2");
    assert_close(cal_d2.a().d2[0][0], fd_d2a, 1e-7, "IFT d2a/dq_2^2");

    assert_close(ift_jac[(0, 2)], fd_da, 1e-8, "IftSystemSensitivity da/dq_2");
    assert_close(ift_jac[(1, 2)], fd_db, 1e-8, "IftSystemSensitivity db/dq_2");
    assert_close(ift_jac[(2, 2)], fd_dc, 1e-8, "IftSystemSensitivity dc/dq_2");
    assert_close(ift_jac[(3, 2)], fd_dd, 1e-8, "IftSystemSensitivity dd/dq_2");
}

// ============================================================================
// 4. PiecewiseBlackVarianceSurface Tests
// ============================================================================

#[test]
fn piecewise_black_variance_surface_dated_grid_forward_moneyness_and_arbitrage_checks() {
    let ref_date = SurfaceDate::from_ymd(2026, 1, 15).unwrap();
    let d1 = SurfaceDate::from_ymd(2026, 7, 15).unwrap();
    let d2 = SurfaceDate::from_ymd(2027, 1, 15).unwrap();
    let d3 = SurfaceDate::from_ymd(2028, 1, 15).unwrap();
    let dates = [d1, d2, d3];

    let spot = 100.0;
    let carry = 0.03; // F(T) = 100 * exp(0.03 * T)
    let forwards: Vec<f64> = dates
        .iter()
        .map(|&d| spot * (carry * ref_date.year_fraction_act365f(d)).exp())
        .collect();
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    // Rows = strikes, Columns = dates
    let vols_grid = vec![
        vec![0.26, 0.25, 0.24],
        vec![0.23, 0.225, 0.22],
        vec![0.21, 0.21, 0.21],
        vec![0.20, 0.205, 0.208],
        vec![0.205, 0.21, 0.215],
    ];

    let surf = PiecewiseBlackVarianceSurface::from_dated_grid(
        ref_date,
        &dates,
        spot,
        &forwards,
        &strikes,
        &vols_grid,
        PiecewiseSurfaceConfig::default(),
    )
    .unwrap();

    assert_eq!(surf.max_date(), Some(d3));
    assert!(surf.min_calendar_variance_spread() > 0.0);
    assert_close(
        surf.black_variance(0.0, 100.0).unwrap(),
        0.0,
        1e-15,
        "w(0, K) == 0",
    );

    // 1. Exact pillar repricing on all dates & strikes.
    for (j, &d) in dates.iter().enumerate() {
        let t = ref_date.year_fraction_act365f(d);
        for (i, &k) in strikes.iter().enumerate() {
            assert_close(
                surf.black_vol_on_date(d, k).unwrap(),
                vols_grid[i][j],
                1e-13,
                "dated pillar vol repricing",
            );
            assert_close(
                surf.black_variance_on_date(d, k).unwrap(),
                vols_grid[i][j] * vols_grid[i][j] * t,
                1e-13,
                "dated pillar variance repricing",
            );
        }
    }

    // 2. Verify linear total-variance interpolation along constant forward log-moneyness y = ln(K / F(T))!
    let t1 = ref_date.year_fraction_act365f(d1);
    let t2 = ref_date.year_fraction_act365f(d2);
    let t3 = ref_date.year_fraction_act365f(d3);
    for &y in &[-0.20, -0.08, 0.0, 0.12, 0.22] {
        let w1 = surf.total_variance_at_log_moneyness(t1, y).unwrap();
        let w2 = surf.total_variance_at_log_moneyness(t2, y).unwrap();
        let w3 = surf.total_variance_at_log_moneyness(t3, y).unwrap();
        assert!(
            w1 < w2 && w2 < w3,
            "strictly increasing total variance along y={y}"
        );

        // Before first tenor: linear from (0, 0)
        let t_early = 0.4 * t1;
        let k_early = surf.forward_at(t_early).unwrap() * y.exp();
        assert_close(
            surf.black_variance(t_early, k_early).unwrap(),
            0.4 * w1,
            1e-14,
            "pre-first-tenor variance",
        );

        // Midpoint between t1 and t2 along constant forward log-moneyness y:
        let t_mid = 0.5 * (t1 + t2);
        let k_mid = surf.forward_at(t_mid).unwrap() * y.exp();
        assert_close(
            surf.black_variance(t_mid, k_mid).unwrap(),
            0.5 * (w1 + w2),
            1e-14,
            "inter-tenor forward-moneyness variance",
        );
        assert_close(
            surf.dw_dt(t_mid, k_mid).unwrap(),
            (w2 - w1) / (t2 - t1),
            1e-14,
            "dw/dT along forward log-moneyness",
        );

        // Beyond last tenor: flat annualized vol extrapolation w(T, y) = w_N(y) * T / T_N
        let t_late = 1.5 * t3;
        let k_late = surf.forward_at(t_late).unwrap() * y.exp();
        assert_close(
            surf.black_vol(t_late, k_late).unwrap(),
            (w3 / t3).sqrt(),
            1e-14,
            "flat-vol extrapolation beyond max_date",
        );

        // Dupire local vol is positive and finite!
        let lv = surf.dupire_local_vol(t_mid, k_mid).unwrap();
        assert!(
            lv > 0.05 && lv < 0.80,
            "Dupire local vol in sensible range: {lv}"
        );
    }

    // 3. Reject calendar arbitrage (when total variance decreases from tenor 1 to tenor 2).
    let bad_cal_vols = vec![
        vec![0.40, 0.20, 0.25],
        vec![0.40, 0.20, 0.25],
        vec![0.40, 0.20, 0.25],
        vec![0.40, 0.20, 0.25],
        vec![0.40, 0.20, 0.25],
    ];
    assert!(matches!(
        PiecewiseBlackVarianceSurface::from_dated_grid(
            ref_date,
            &dates,
            spot,
            &forwards,
            &strikes,
            &bad_cal_vols,
            PiecewiseSurfaceConfig::default(),
        ),
        Err(PiecewiseSurfaceError::CalendarArbitrage { .. })
    ));

    // 4. Reject butterfly arbitrage (sharp concave spike in implied vol at middle strike).
    let bad_bfly_vols = vec![
        vec![0.20, 0.22, 0.23],
        vec![0.20, 0.22, 0.23],
        vec![0.55, 0.55, 0.55], // massive concave vol hump violating call convexity!
        vec![0.20, 0.22, 0.23],
        vec![0.20, 0.22, 0.23],
    ];
    assert!(matches!(
        PiecewiseBlackVarianceSurface::from_dated_grid(
            ref_date,
            &dates,
            spot,
            &forwards,
            &strikes,
            &bad_bfly_vols,
            PiecewiseSurfaceConfig::default(),
        ),
        Err(PiecewiseSurfaceError::ButterflyArbitrage { .. })
    ));
}

#[test]
fn piecewise_black_variance_surface_kahale_slices_and_dual2_ad_sensitivities() {
    // 1. Build multi-tenor surface from Kahale-extrapolated slices and NoArbSabrSmile slices!
    let times = [0.5, 1.0, 2.0];
    let forwards = [100.0, 102.0, 106.0];
    let strikes_per_tenor = vec![
        vec![80.0, 90.0, 100.0, 110.0, 120.0],
        vec![75.0, 90.0, 102.0, 115.0, 130.0],
        vec![70.0, 90.0, 106.0, 125.0, 145.0],
    ];
    let vols_per_tenor = vec![
        vec![0.26, 0.23, 0.21, 0.205, 0.21],
        vec![0.26, 0.23, 0.21, 0.205, 0.21],
        vec![0.26, 0.23, 0.21, 0.205, 0.21],
    ];
    let kahale_surf = PiecewiseBlackVarianceSurface::from_kahale_slices(
        100.0,
        &times,
        &forwards,
        &strikes_per_tenor,
        &vols_per_tenor,
        KahaleSmileConfig::default().with_interpolate_interior(true),
        true,
    )
    .unwrap();

    // Query across extreme wings (K = 30 .. 220) and check Dupire local vol!
    for &k in &[40.0, 75.0, 103.0, 140.0, 180.0] {
        let w075 = kahale_surf.black_variance(0.75, k).unwrap();
        let w150 = kahale_surf.black_variance(1.50, k).unwrap();
        assert!(w075 > 0.0 && w150 > w075);
        let lv = kahale_surf.dupire_local_vol(0.75, k).unwrap();
        assert!(lv > 0.0 && lv.is_finite());
    }

    // Also verify SmileSectionSlice composition with NoArbSabrSmile sections.
    let sabr_sections: Vec<Arc<dyn ql_vol::SmileSectionSlice>> = vec![
        Arc::new(NoArbSabrSmile::new(0.5, 0.03, 0.035, 0.4, 0.35, -0.25).unwrap()),
        Arc::new(NoArbSabrSmile::new(1.5, 0.03, 0.035, 0.4, 0.35, -0.25).unwrap()),
    ];
    let sabr_surf = PiecewiseBlackVarianceSurface::from_smile_sections(
        0.03,
        &[0.5, 1.5],
        sabr_sections,
        PiecewiseSurfaceConfig::default(),
    )
    .unwrap();
    assert!(sabr_surf.min_calendar_variance_spread() > 0.0);
    assert!(sabr_surf.call_price(1.0, 0.025, 0.97).unwrap() > 0.0);

    // 2. Verify full generic Dual & Dual2 sensitivities of PiecewiseBlackVarianceSurface<Dual2<3>>
    // wrt (query_time, strike, ATM vol quote)!
    let t_q = 0.75;
    let k_q = 104.0;
    let v_atm1 = 0.21;

    let eval_primal = |dt: f64, dk: f64, dv: f64| -> f64 {
        let mut vols = vols_per_tenor.clone();
        vols[1][2] = v_atm1 + dv;
        let s = PiecewiseBlackVarianceSurface::from_tenor_slices(
            100.0,
            &times,
            &forwards,
            &strikes_per_tenor,
            &vols,
            PiecewiseSurfaceConfig::default()
                .with_smile_interpolation(SliceSmileInterpolation::SmoothLogMoneynessVariance),
        )
        .unwrap();
        s.call_price(t_q + dt, k_q + dk, 0.96).unwrap()
    };

    let times_d2: Vec<Dual2<3>> = times.iter().map(|&t| Dual2::from_f64(t)).collect();
    let fwds_d2: Vec<Dual2<3>> = forwards.iter().map(|&f| Dual2::from_f64(f)).collect();
    let strikes_d2: Vec<Vec<Dual2<3>>> = strikes_per_tenor
        .iter()
        .map(|row| row.iter().map(|&k| Dual2::from_f64(k)).collect())
        .collect();
    let mut vols_d2: Vec<Vec<Dual2<3>>> = vols_per_tenor
        .iter()
        .map(|row| row.iter().map(|&v| Dual2::from_f64(v)).collect())
        .collect();
    vols_d2[1][2] = Dual2::variable(v_atm1, 2);

    let surf_d2 = PiecewiseBlackVarianceSurface::from_tenor_slices(
        Dual2::from_f64(100.0),
        &times_d2,
        &fwds_d2,
        &strikes_d2,
        &vols_d2,
        PiecewiseSurfaceConfig::default()
            .with_smile_interpolation(SliceSmileInterpolation::SmoothLogMoneynessVariance),
    )
    .unwrap();

    let call_d2 = surf_d2
        .call_price(
            Dual2::variable(t_q, 0),
            Dual2::variable(k_q, 1),
            Dual2::from_f64(0.96),
        )
        .unwrap();

    // Also check Dual<3> first-order consistency!
    let times_d1: Vec<Dual<3>> = times.iter().map(|&t| Dual::from_f64(t)).collect();
    let fwds_d1: Vec<Dual<3>> = forwards.iter().map(|&f| Dual::from_f64(f)).collect();
    let strikes_d1: Vec<Vec<Dual<3>>> = strikes_per_tenor
        .iter()
        .map(|row| row.iter().map(|&k| Dual::from_f64(k)).collect())
        .collect();
    let mut vols_d1: Vec<Vec<Dual<3>>> = vols_per_tenor
        .iter()
        .map(|row| row.iter().map(|&v| Dual::from_f64(v)).collect())
        .collect();
    vols_d1[1][2] = Dual::variable(v_atm1, 2);
    let surf_d1 = PiecewiseBlackVarianceSurface::from_tenor_slices(
        Dual::from_f64(100.0),
        &times_d1,
        &fwds_d1,
        &strikes_d1,
        &vols_d1,
        PiecewiseSurfaceConfig::default(),
    )
    .unwrap();
    let call_d1 = surf_d1
        .call_price(
            Dual::variable(t_q, 0),
            Dual::variable(k_q, 1),
            Dual::from_f64(0.96),
        )
        .unwrap();

    let ht = 1e-5;
    let hk = 1e-4;
    let hv = 1e-5;
    let p0 = eval_primal(0.0, 0.0, 0.0);
    assert_close(call_d2.val, p0, 1e-14, "Dual2 primal call");
    assert_close(call_d1.val, p0, 1e-14, "Dual primal call");
    for lane in 0..3 {
        assert_close(
            call_d1.d[lane],
            call_d2.d1[lane],
            1e-13,
            "Dual vs Dual2 gradient",
        );
    }

    assert_close(
        call_d2.d1[0],
        fd2_first(|dt| eval_primal(dt, 0.0, 0.0), 0.0, ht),
        1e-7,
        "dCall/dT",
    );
    assert_close(
        call_d2.d1[1],
        fd2_first(|dk| eval_primal(0.0, dk, 0.0), 0.0, hk),
        1e-8,
        "dCall/dK",
    );
    assert_close(
        call_d2.d1[2],
        fd2_first(|dv| eval_primal(0.0, 0.0, dv), 0.0, hv),
        1e-7,
        "dCall/dVolQuote",
    );
    assert_close(
        call_d2.d2[1][1],
        fd2_second_diag(|dk| eval_primal(0.0, dk, 0.0), 0.0, hk),
        1e-6,
        "d2Call/dK2 (surface Breeden-Litzenberger gamma)",
    );
    assert_close(
        call_d2.d2[2][2],
        fd2_second_diag(|dv| eval_primal(0.0, 0.0, dv), 0.0, hv),
        1e-5,
        "d2Call/dVolQuote2 (surface quote volga)",
    );

    // 3. Verify Dual2 smooth evaluation at t = 0 on both AbcdFunction and PiecewiseBlackVarianceSurface,
    // and sticky-strike AD in non-interpolated KahaleSmileSection core!
    let abcd_d2 = AbcdFunction::new(
        Dual2::<1>::from_f64(-0.06),
        Dual2::from_f64(0.17),
        Dual2::from_f64(0.54),
        Dual2::from_f64(0.17),
    )
    .unwrap();
    let u0 = Dual2::<1>::variable(0.0, 0);
    let v_at_0 = abcd_d2.volatility(Dual2::zero(), u0, u0).unwrap();
    assert!(v_at_0.all_lanes_finite());
    assert_close(v_at_0.val, 0.11, 1e-15, "ABCD sigma(0) == a + d");
    assert_close(
        v_at_0.d1[0],
        0.5 * (0.17 - 0.54 * (-0.06)),
        1e-12,
        "ABCD sigma'(0) == (b - c*a)/2",
    );

    let bv_at_0 = surf_d2
        .black_vol(Dual2::variable(0.0, 0), Dual2::from_f64(100.0))
        .unwrap();
    assert!(bv_at_0.all_lanes_finite() && bv_at_0.val > 0.0);

    let kahale_noninterp = KahaleSmileSection::new(
        100.0,
        1.0,
        &[80.0, 90.0, 100.0, 110.0, 120.0],
        &[0.26, 0.23, 0.21, 0.205, 0.21],
        false,
        false,
    )
    .unwrap();
    let iv_core = kahale_noninterp
        .implied_vol_ad(Dual2::<1>::variable(95.0, 0))
        .unwrap();
    assert!(iv_core.all_lanes_finite() && iv_core.d1[0] < -1e-4);
}

#[test]
fn piecewise_surface_dw_dt_respects_allow_extrapolation_false() {
    let ref_date = SurfaceDate::from_ymd(2026, 1, 15).unwrap();
    let d1 = SurfaceDate::from_ymd(2026, 7, 15).unwrap();
    let d2 = SurfaceDate::from_ymd(2027, 1, 15).unwrap();
    let cfg = PiecewiseSurfaceConfig {
        allow_extrapolation: false,
        ..PiecewiseSurfaceConfig::default()
    };
    let surf = PiecewiseBlackVarianceSurface::from_dated_grid(
        ref_date,
        &[d1, d2],
        100.0,
        &[101.0, 102.0],
        &[90.0, 100.0, 110.0],
        &[vec![0.24, 0.23], vec![0.21, 0.21], vec![0.20, 0.205]],
        cfg,
    )
    .unwrap();
    let t_max = ref_date.year_fraction_act365f(d2);
    assert!(surf.dw_dt(t_max, 100.0).is_ok());
    assert!(surf.dw_dt(t_max + 0.25, 100.0).is_err());
    assert!(
        surf.total_variance_at_log_moneyness(t_max + 0.25, 0.0)
            .is_err()
    );
    let before = SurfaceDate::from_ymd(2026, 1, 14).unwrap();
    assert!(surf.black_variance_on_date(before, 100.).is_err());
    assert!(surf.black_vol_on_date(before, 100.).is_err());
    for dates in [[ref_date, d2], [d2, d1], [d1, d1]] {
        assert!(
            PiecewiseBlackVarianceSurface::from_dated_grid(
                ref_date,
                &dates,
                100.,
                &[100.; 2],
                &[100.],
                &[vec![0.2; 2]],
                cfg,
            )
            .is_err()
        );
    }
}

#[test]
fn piecewise_black_surface_requires_unshifted_quotes() {
    use ql_vol::{InterpolatedBlackSmileSlice, SmileSectionSlice};
    let strikes = vec![0.005, 0.01, 0.02];
    let vols = vec![0.2; 3];
    let section = |shift| {
        Arc::new(
            InterpolatedBlackSmileSlice::try_new(0.01, 1., shift, strikes.clone(), &vols).unwrap(),
        )
    };
    let build = |slice| {
        PiecewiseBlackVarianceSurface::from_smile_sections(
            0.01,
            &[1.],
            vec![slice],
            Default::default(),
        )
    };
    let control = section(0.);
    let price = control.option_price(0.01, true, 1.);
    assert_eq!(
        build(control).unwrap().call_price(1., 0.01, 1.).unwrap(),
        price
    );
    let shifted = section(0.03);
    assert_close(
        shifted.option_price(0.01, true, 1.),
        4. * price,
        1e-14,
        "shifted ATM price",
    );
    assert!(matches!(
        build(shifted),
        Err(PiecewiseSurfaceError::InvalidInput(_))
    ));
    assert!(matches!(
        PiecewiseBlackVarianceSurface::from_kahale_slices(
            0.01,
            &[1.],
            &[0.01],
            &[strikes],
            &[vols],
            KahaleSmileConfig::default().with_shift(0.03),
            true,
        ),
        Err(PiecewiseSurfaceError::InvalidInput(_))
    ));
}

#[test]
fn external_smiles_honor_the_same_butterfly_check_as_grid_quotes() {
    use ql_vol::InterpolatedBlackSmileSlice;

    let build = |check| {
        let section = InterpolatedBlackSmileSlice::try_new(
            100.,
            1.,
            0.,
            vec![80., 100., 120.],
            &[0.2, 0.05, 1.],
        )
        .unwrap();
        PiecewiseBlackVarianceSurface::from_smile_sections(
            100.,
            &[1.],
            vec![Arc::new(section)],
            PiecewiseSurfaceConfig::default().with_butterfly_check(check),
        )
    };
    let unchecked = build(false).unwrap();
    assert!(
        unchecked.call_price(1., 120., 1.).unwrap() > unchecked.call_price(1., 100., 1.).unwrap()
    );
    assert!(matches!(
        build(true),
        Err(PiecewiseSurfaceError::ButterflyArbitrage { .. })
    ));
}

#[test]
fn piecewise_surface_at_a_quoted_tenor_only_needs_that_smile() {
    let c = Dual::<1>::from_value;
    let surface = PiecewiseBlackVarianceSurface::from_tenor_slices(
        c(100.),
        &[c(1.), c(2.), c(3.)],
        &[c(100.); 3],
        &[
            vec![c(80.), c(120.)],
            vec![c(80.), c(120.)],
            vec![c(95.), c(105.)],
        ],
        &[vec![c(0.2); 2], vec![c(0.2); 2], vec![c(0.21); 2]],
        PiecewiseSurfaceConfig::default().with_extrapolation(false),
    )
    .unwrap();
    assert_close(
        surface.black_variance(c(2.), c(120.)).unwrap().val,
        0.08,
        1e-14,
        "quoted variance",
    );
    assert_close(
        surface.black_vol(c(2.), c(120.)).unwrap().val,
        0.2,
        1e-14,
        "quoted vol",
    );
    assert!(surface.call_price(c(2.), c(120.), c(0.97)).is_ok());
    assert!(surface.black_variance(c(2.01), c(120.)).is_err());
    assert!(surface.dw_dt(c(2.), c(120.)).is_err());
    let t = Dual::variable(2., 0);
    assert!(surface.black_variance(t, c(120.)).is_err());
    let w = surface.black_variance(t, c(100.)).unwrap();
    assert_close(w.d[0], 3. * 0.21 * 0.21 - 0.08, 1e-14, "time sensitivity");
}

#[test]
fn piecewise_surface_checks_two_strike_spreads_at_every_scale() {
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        for f in [1e-14, 100., 1e110] {
            let build = |vols: [f64; 2], cfg| {
                PiecewiseBlackVarianceSurface::from_tenor_slices(
                    f,
                    &[1.],
                    &[f],
                    &[vec![0.9 * f, 1.1 * f]],
                    &[vols.to_vec()],
                    cfg,
                )
            };
            for vols in [[0.2, 0.2], [0.21, 0.2]] {
                let surface = build(vols, config).unwrap();
                let call = surface.call_price(1., f, 0.97).unwrap();
                let put = surface.put_price(1., f, 0.97).unwrap();
                assert!(call > 0. && (call - put).abs() <= f * 1e-14);
            }
            assert!(matches!(
                build([0.01, 1.5], config),
                Err(PiecewiseSurfaceError::ButterflyArbitrage { .. })
            ));
            assert!(build([0.01, 1.5], config.with_butterfly_check(false)).is_ok());
        }
    }
}

#[test]
fn piecewise_dupire_preserves_the_short_time_smile_slope() {
    let surface = PiecewiseBlackVarianceSurface::make_from_grid(
        100.,
        &[1.],
        &[100.],
        &[90., 110.],
        &[vec![0.21], vec![0.20]],
        Default::default(),
    )
    .unwrap();
    let y = 0.05_f64;
    let strike = 100. * y.exp();
    let w = surface.black_variance(1., strike).unwrap();
    let slope = (0.20 * 0.20 - 0.21 * 0.21) / (110_f64 / 90.).ln();
    let expected = w.sqrt() / (1. - y * slope / (2. * w));
    assert_close(
        surface.dupire_local_vol(1e-200, strike).unwrap(),
        expected,
        1e-14,
        "Dupire limit",
    );
}

#[test]
fn piecewise_surface_rejects_bad_tolerance_shape_and_nonfinite_queries() {
    let cfg = PiecewiseSurfaceConfig::default();
    for tolerance in [f64::NAN, f64::INFINITY, -0.1] {
        let config = PiecewiseSurfaceConfig {
            arbitrage_tolerance: tolerance,
            ..cfg
        };
        assert!(matches!(
            PiecewiseBlackVarianceSurface::make_from_grid(
                100.,
                &[1., 2.],
                &[100.; 2],
                &[100.],
                &[vec![0.5, 0.1]],
                config,
            ),
            Err(PiecewiseSurfaceError::InvalidInput(_))
        ));
    }
    let grid = |vols: &[Vec<f64>]| {
        PiecewiseBlackVarianceSurface::make_from_grid(100., &[1.], &[200.], &[100.], vols, cfg)
    };
    assert!(grid(&[]).is_err());
    assert!(grid(&[vec![0.2, 0.2]]).is_err());
    assert!(grid(&[vec![f64::MAX]]).is_err());
    let surface = grid(&[vec![0.2]]).unwrap();
    assert_eq!(surface.black_vol(0., 50.).unwrap(), 0.2);
    assert_eq!(surface.call_price(0., 95., 0.9).unwrap(), 4.5);
    assert!(surface.forward_at(1024.).is_err());
    assert!(surface.call_price(0., -50., 1.).is_err());
    for discount in [0., -1., f64::NAN] {
        assert!(surface.put_price(1., 100., discount).is_err());
        assert!(surface.call_price(1., 100., discount).is_err());
    }
    assert!(surface.call_price(1., 100., f64::MAX).is_err());
    assert!(
        surface.slices()[0]
            .variance_at_log_moneyness(f64::NAN, true)
            .is_err()
    );
    let long = PiecewiseBlackVarianceSurface::make_from_grid(
        100.,
        &[1e200],
        &[100.],
        &[100.],
        &[vec![0.2]],
        cfg,
    )
    .unwrap();
    for t in [1e-200, 1e200] {
        assert_close(
            long.black_variance(t, 100.).unwrap() / t,
            0.04,
            1e-14,
            "annual variance",
        );
    }
}

#[test]
fn piecewise_surface_errors_restore_the_tape_and_preserve_successful_quote_risk() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_capacity(2048);
    let c = TapeVar::<f64>::from_f64;
    let vol = TapeScope::with_active(|t| t.input(0.2));
    let size = || TapeScope::with_active(|t| t.len());
    let build = |next| {
        PiecewiseBlackVarianceSurface::make_from_grid(
            c(100.),
            &[c(1.), c(2.)],
            &[c(101.), c(102.)],
            &[c(95.), c(105.)],
            &[vec![vol, next], vec![vol, next]],
            PiecewiseSurfaceConfig::default().with_extrapolation(false),
        )
    };
    let before = size();
    assert!(matches!(
        build(c(0.08)),
        Err(PiecewiseSurfaceError::CalendarArbitrage { .. })
    ));
    assert_eq!(size(), before);
    let surface = build(vol).unwrap();
    let before = size();
    assert!(surface.call_price(c(1.5), c(180.), c(1.)).is_err());
    assert_eq!(size(), before);
    let w = surface.black_variance(c(1.5), c(100.)).unwrap();
    assert_close(
        TapeScope::gradient_from(w).gradient(vol),
        0.6,
        1e-13,
        "surface vega",
    );
}
