use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_models::{HestonParams, heston_cos_price};
use ql_pde::{
    Fd2dAmericanHestonLcpEngine, Fd2dHestonEngine, Fd3dHestonHullWhiteEngine, HestonPdeParams,
    Hhw3dAdiParams, HhwDynamics, HhwFdConfig, PdeError, TrBdf2Stepper, TridiagOp1D,
    price_hhw_european, try_price_american_heston_lcp, try_price_hhw3d_adi,
};
use ql_time::Date;
use ql_vol::black_scholes_price;

#[test]
fn sinh_3d_axes_are_strict_and_respect_the_hhw_grid_budget() {
    use ql_pde::SinhGrid3D;
    for spot in [100., 1e-12, 1e-250, 1e250] {
        let grid = SinhGrid3D::new(27, 8, 6, spot, 0., -0.02).unwrap();
        for axis in [&grid.s, &grid.v, &grid.r] {
            assert!(axis.iter().all(|v| v.is_finite()));
            assert!(axis.windows(2).all(|p| p[0] < p[1]), "{axis:?}");
        }
        assert!(grid.s[0] < spot && spot < grid.s[26]);
        assert_eq!(grid.v[0], 0.);
    }
    for (s, v, r) in [(f64::MAX, 0., 0.), (1., f64::MAX, 0.), (1., 0., 1e20)] {
        assert_eq!(
            SinhGrid3D::new(7, 5, 5, s, v, r),
            Err(PdeError::InvalidGrid)
        );
    }
    for n in [200_000, usize::MAX] {
        assert_eq!(
            SinhGrid3D::new(n, 3, 3, 1., 0., 0.),
            Err(PdeError::InvalidGrid)
        );
    }
}

#[test]
fn hhw_validates_psd_correlation_and_terminal_payoff() {
    let mut p = Hhw3dAdiParams {
        expiry: 0.0,
        strike: 95.0,
        ..Default::default()
    };
    let r = try_price_hhw3d_adi(&p).unwrap();
    assert_eq!(r.price, 5.0);
    p.nx = 2;
    assert!(matches!(
        try_price_hhw3d_adi(&p),
        Err(PdeError::InvalidGrid)
    ));
    p.nx = 41;
    p.rho_sv = 1.0;
    p.rho_sr = 0.5;
    p.rho_vr = 0.5;
    assert!(try_price_hhw3d_adi(&p).is_ok());
    p.rho_sv = 1.0;
    p.rho_sr = 1.0;
    p.rho_vr = -1.0;
    assert!(matches!(
        try_price_hhw3d_adi(&p),
        Err(PdeError::NonPsdCorrelation)
    ));
}

#[test]
fn american_lcp_respects_intrinsic_and_zero_expiry() {
    let p = HestonPdeParams::default();
    let value = try_price_american_heston_lcp(&p, 110.0, 0.0, true).unwrap();
    assert_eq!(value, 0.0);
    let engine = Fd2dAmericanHestonLcpEngine::new(20, 12, 8, 1e-5).unwrap();
    let put = engine.price_put(&p, 110.0, 0.25).unwrap();
    assert!(put >= 10.0 && put.is_finite());
}

#[test]
fn american_lcp_has_a_real_exercise_premium() {
    // The old penalty wrapper returned the European price except at the
    // intrinsic floor.  An in-the-money put with positive carry should have a
    // strictly positive premium after the ADI obstacle projection.
    let p = HestonPdeParams {
        r: 0.05,
        q: 0.0,
        ..Default::default()
    };
    let engine = Fd2dAmericanHestonLcpEngine::new(28, 16, 12, 1e-5).unwrap();
    let hp = ql_models::HestonParams {
        v0: p.v0,
        kappa: p.kappa,
        theta: p.theta,
        sigma_v: p.sigma_v,
        rho: p.rho,
    };
    let adi = ql_pde::Fd2dHestonEngine {
        nx: engine.nx,
        nv: engine.nv,
        nt: engine.nt,
        theta: 0.5,
        scheme: ql_pde::AdiScheme::ModifiedCraigSneyd,
    };
    let european = adi.price_european(&hp, p.spot, 110.0, p.r, p.q, 0.5, false);
    let american = engine.price_put(&p, 110.0, 0.5).unwrap();
    assert!(american.is_finite() && european.is_finite());
    assert!(american >= european - 1e-8);
    assert!(
        american - european > 1e-4,
        "american={american} european={european}"
    );
}

#[test]
fn american_call_with_dividend_has_a_real_exercise_premium() {
    let p = HestonPdeParams {
        r: 0.02,
        q: 0.08,
        ..Default::default()
    };
    let engine = Fd2dAmericanHestonLcpEngine::new(28, 16, 12, 1e-5).unwrap();
    let hp = ql_models::HestonParams {
        v0: p.v0,
        kappa: p.kappa,
        theta: p.theta,
        sigma_v: p.sigma_v,
        rho: p.rho,
    };
    let adi = ql_pde::Fd2dHestonEngine {
        nx: engine.nx,
        nv: engine.nv,
        nt: engine.nt,
        theta: 0.5,
        scheme: ql_pde::AdiScheme::ModifiedCraigSneyd,
    };
    let european = adi.price_european(&hp, p.spot, 90.0, p.r, p.q, 0.5, true);
    let american = engine.price_call(&p, 90.0, 0.5).unwrap();
    assert!(american.is_finite() && european.is_finite());
    assert!(american >= european - 1e-8);
    assert!(
        american - european > 1e-4,
        "american={american} european={european}"
    );
}

#[test]
fn american_zero_volatility_limit_is_finite_and_near_european() {
    let p = HestonPdeParams {
        v0: 0.04,
        theta: 0.04,
        sigma_v: 0.0,
        rho: 0.0,
        r: 0.0,
        q: 0.0,
        ..Default::default()
    };
    let engine = Fd2dAmericanHestonLcpEngine::new(28, 16, 12, 1e-5).unwrap();
    let hp = ql_models::HestonParams {
        v0: p.v0,
        kappa: p.kappa,
        theta: p.theta,
        sigma_v: p.sigma_v,
        rho: p.rho,
    };
    let adi = ql_pde::Fd2dHestonEngine {
        nx: engine.nx,
        nv: engine.nv,
        nt: engine.nt,
        theta: 0.5,
        scheme: ql_pde::AdiScheme::ModifiedCraigSneyd,
    };
    let european = adi.price_european(&hp, p.spot, 100.0, p.r, p.q, 0.5, true);
    let american = engine.price_call(&p, 100.0, 0.5).unwrap();
    assert!(american.is_finite() && european.is_finite());
    assert!(american >= european - 1e-8);
    assert!(
        (american - european).abs() < 0.5,
        "american={american} european={european}"
    );
}

#[test]
fn hhw3d_rate_variance_matches_exact_formula_and_is_smooth_across_zero_mean_reversion() {
    let engine = Fd3dHestonHullWhiteEngine::default();
    let t = 2.0_f64;
    let sigma_r = 0.015_f64;

    // 1. At a_r = 0, exact Var(\int_0^T r_s ds) = sigma_r^2 * T^3 / 3.
    let mut p0 = Hhw3dAdiParams {
        expiry: t,
        a_r: 0.0,
        sigma_r,
        ..Default::default()
    };
    let rep0 = engine.solve(&p0).unwrap();
    let expected0 = sigma_r * sigma_r * t.powi(3) / 3.0;
    assert!((rep0.rate_variance - expected0).abs() < 1e-16);

    // 2. Exact analytical formula for a_r > 0 and smooth continuity across 0.05 crossover.
    // Cancellation-free reference: Var(\int_0^T r_s ds) = \sigma_r^2 \int_0^T B(u)^2 du via Simpson.
    let exact_ref = |a: f64| -> f64 {
        let n = 2_000_usize;
        let h = t / (n as f64);
        let b_sq = |u: f64| -> f64 {
            let x = a * u;
            let b = if x < 1e-6 {
                u * (1.0 - 0.5 * x + x * x / 6.0)
            } else {
                -(-x).exp_m1() / a
            };
            b * b
        };
        let mut s = b_sq(0.0) + b_sq(t);
        for k in 1..n {
            let w = if k % 2 == 1 { 4.0 } else { 2.0 };
            s += w * b_sq((k as f64) * h);
        }
        sigma_r * sigma_r * s * (h / 3.0)
    };
    for a in [1e-6_f64, 1e-4, 0.0499 / t, 0.0501 / t, 0.05, 0.25, 1.5] {
        p0.a_r = a;
        let rep = engine.solve(&p0).unwrap();
        let exact = exact_ref(a);
        assert!(
            (rep.rate_variance - exact).abs() / exact < 1e-11,
            "a={a}: got {:.15e} vs exact {:.15e}",
            rep.rate_variance,
            exact
        );
    }
    p0.a_r = 0.0499999 / t;
    let r_lo = engine.solve(&p0).unwrap().rate_variance;
    p0.a_r = 0.0500001 / t;
    let r_hi = engine.solve(&p0).unwrap().rate_variance;
    assert!((r_hi - r_lo).abs() / r_lo < 1e-6);

    // 3. Dual<1> AD tangent wrt a_r at a_r = 0 is finite and equals -sigma_r^2 * T^4 / 4.
    let p_dual = Hhw3dAdiParams {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::<1>::from_value(100.0),
        expiry: Dual::<1>::from_value(t),
        v0: Dual::<1>::from_value(0.04),
        kappa_v: Dual::<1>::from_value(1.5),
        theta_v: Dual::<1>::from_value(0.04),
        eta_v: Dual::<1>::from_value(0.3),
        sigma_v: Dual::<1>::from_value(0.3),
        r0: Dual::<1>::from_value(0.02),
        a_r: Dual::<1>::variable(0.0, 0),
        sigma_r: Dual::<1>::from_value(sigma_r),
        r_for: Dual::<1>::from_value(0.0),
        rho_sv: Dual::<1>::from_value(-0.7),
        rho_sr: Dual::<1>::from_value(0.0),
        rho_vr: Dual::<1>::from_value(0.0),
        is_call: true,
        nx: 41,
        nv: 21,
        nr: 15,
        nt: 30,
    };
    let rep_d = engine.solve(&p_dual).unwrap();
    let expected_da = -0.25 * sigma_r * sigma_r * t.powi(4);
    assert!(
        (rep_d.rate_variance.d[0] - expected_da).abs() < 1e-16,
        "d(rate_var)/da_r at 0: got {} vs {}",
        rep_d.rate_variance.d[0],
        expected_da
    );

    // 4. NaN strike/expiry and non-finite AD derivative lanes are rejected.
    let hp = HestonPdeParams::default();
    let am = Fd2dAmericanHestonLcpEngine::default();
    assert!(am.price(&hp, f64::NAN, 1.0, false).is_err());
    assert!(am.price(&hp, 100.0, f64::NAN, false).is_err());

    let mut bad_p = p_dual;
    bad_p.spot.d[0] = f64::NAN;
    assert!(engine.solve(&bad_p).is_err());

    // 5. TR-BDF2 rejects non-finite dt derivative lanes, and Fd2dHestonEngine::try_price_european
    // rolls back active tape on error.
    let stepper = TrBdf2Stepper::default();
    let mut u = [Dual::<1>::from_value(1.0); 3];
    let mut bad_dt = Dual::<1>::from_value(0.01);
    bad_dt.d[0] = f64::NAN;
    assert!(
        stepper
            .step_1d_with(&mut u, 0.0, bad_dt, |_t, _op| {})
            .is_err()
    );

    let guard = TapeScope::guard_with_capacity(256);
    let s_tv = TapeScope::with_active(|tape| tape.input(100.0));
    let snap = TapeScope::with_active(|tape| tape.len());
    let heston_tv = HestonParams {
        v0: TapeVar::from_f64(0.04),
        kappa: TapeVar::from_f64(1.5),
        theta: TapeVar::from_f64(0.04),
        sigma_v: TapeVar::from_f64(0.3),
        rho: TapeVar::from_f64(1.5), // invalid |rho| > 1
    };
    let fd2d = Fd2dHestonEngine {
        nx: 20,
        nv: 12,
        nt: 10,
        ..Default::default()
    };
    assert!(
        fd2d.try_price_european(
            &heston_tv,
            (
                s_tv,
                TapeVar::from_f64(100.0),
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(0.0),
                TapeVar::from_f64(1.0),
            ),
            true,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn hhw3d_phi1_continuity_american_grid_guards_and_trbdf2_atomic_rollback() {
    // 1. phi1 smooth across kt = 0.05 and exact AD tangent at kappa_v = 0.
    let engine = Fd3dHestonHullWhiteEngine::default();
    let t = 2.0_f64;
    let mut p = Hhw3dAdiParams {
        expiry: t,
        v0: 0.09,
        theta_v: 0.04,
        kappa_v: 0.0499999 / t,
        ..Default::default()
    };
    let iv_lo = engine.solve(&p).unwrap().integrated_variance;
    p.kappa_v = 0.0500001 / t;
    let iv_hi = engine.solve(&p).unwrap().integrated_variance;
    assert!((iv_hi - iv_lo).abs() / iv_lo < 1e-6);

    let p_dual = Hhw3dAdiParams {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::<1>::from_value(100.0),
        expiry: Dual::<1>::from_value(t),
        v0: Dual::<1>::from_value(0.09),
        kappa_v: Dual::<1>::variable(0.0, 0),
        theta_v: Dual::<1>::from_value(0.04),
        eta_v: Dual::<1>::from_value(0.3),
        sigma_v: Dual::<1>::from_value(0.3),
        r0: Dual::<1>::from_value(0.02),
        a_r: Dual::<1>::from_value(0.1),
        sigma_r: Dual::<1>::from_value(0.01),
        r_for: Dual::<1>::from_value(0.0),
        rho_sv: Dual::<1>::from_value(-0.7),
        rho_sr: Dual::<1>::from_value(0.0),
        rho_vr: Dual::<1>::from_value(0.0),
        is_call: true,
        nx: 41,
        nv: 21,
        nr: 15,
        nt: 30,
    };
    let rep_k0 = engine.solve(&p_dual).unwrap();
    let expected_dk = -0.5 * (0.09 - 0.04) * t * t;
    assert!((rep_k0.integrated_variance.d[0] - expected_dk).abs() < 1e-15);

    // 2. Fd2dAmericanHestonLcpEngine rejects invalid directly-constructed grids (nx<3, nv<3, nt<2).
    let hp = HestonPdeParams::default();
    for bad in [
        Fd2dAmericanHestonLcpEngine {
            nx: 2,
            nv: 10,
            nt: 10,
            penalty_delta: 1e-5,
        },
        Fd2dAmericanHestonLcpEngine {
            nx: 10,
            nv: 2,
            nt: 10,
            penalty_delta: 1e-5,
        },
        Fd2dAmericanHestonLcpEngine {
            nx: 10,
            nv: 10,
            nt: 1,
            penalty_delta: 1e-5,
        },
    ] {
        assert_eq!(
            bad.price(&hp, 100.0, 1.0, false),
            Err(PdeError::InvalidGrid)
        );
    }

    // 3. TrBdf2Stepper::{step_1d, step_1d_with}: atomic (no mutation of u on Err) + TapeVar rollback.
    let stepper = TrBdf2Stepper::default();
    let guard = TapeScope::guard_with_capacity(512);
    let u0 = TapeScope::with_active(|tape| tape.input(1.25));
    let u1 = TapeScope::with_active(|tape| tape.input(2.5));
    let dt = TapeScope::with_active(|tape| tape.input(1.0));
    let orig = [u0, u1];
    let state = |values: [TapeVar<f64>; 2]| values.map(|v| (v.val, v.idx, v.tape_id));
    let mut u = orig;

    // Singular pivot at Stage 2: (1 - beta_dt * diag[0]) == 0 => division by zero -> non-finite output!
    let beta = (1.0 - stepper.alpha) / (2.0 - stepper.alpha);
    let mut singular_op = TridiagOp1D::<TapeVar<f64>>::new(2);
    singular_op.diag[0] = TapeVar::from_f64(1.0 / beta);
    singular_op.diag[1] = TapeVar::from_f64(-1.0);
    let snap = TapeScope::with_active(|tape| tape.len());
    let err = stepper.step_1d(&mut u, dt, &singular_op).unwrap_err();
    assert!(matches!(err, PdeError::SolverFailed(_)));
    assert_eq!(state(u), state(orig), "a failed step changed the state");
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);

    let err_with = stepper
        .step_1d_with(&mut u, 0.0, dt, |_t, op| {
            op.diag[0] = TapeVar::from_f64(1.0 / beta);
            op.diag[1] = TapeVar::from_f64(-1.0);
        })
        .unwrap_err();
    assert!(matches!(err_with, PdeError::SolverFailed(_)));
    assert_eq!(state(u), state(orig), "a failed step changed the state");
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);

    // Non-finite input state rejected before stepping.
    let mut bad_u = [TapeVar::from_f64(f64::NAN), u1];
    assert!(stepper.step_1d(&mut bad_u, dt, &singular_op).is_err());
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn fd2d_heston_checked_european_and_american_validate_typed_errors_and_rollback() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let engine = Fd2dHestonEngine {
        nx: 40,
        nv: 20,
        nt: 20,
        ..Default::default()
    };

    // Checked European & American agree with unchecked entry points and satisfy American >= European.
    let eur_put = engine
        .try_price_european(&p, (100.0, 105.0, 0.05, 0.0, 0.5), false)
        .unwrap();
    let am_put = engine
        .try_price_american(&p, (100.0, 105.0, 0.05, 0.0, 0.5), false)
        .unwrap();
    assert!(am_put > eur_put + 0.05, "am_put={am_put} eur_put={eur_put}");

    // European put-call parity: C - P = S*exp(-qT) - K*exp(-rT).
    let eur_call = engine
        .try_price_european(&p, (100.0, 105.0, 0.05, 0.02, 0.5), true)
        .unwrap();
    let eur_put_q = engine
        .try_price_european(&p, (100.0, 105.0, 0.05, 0.02, 0.5), false)
        .unwrap();
    let parity_rhs = 100.0 * (-0.02 * 0.5_f64).exp() - 105.0 * (-0.05 * 0.5_f64).exp();
    assert!(
        ((eur_call - eur_put_q) - parity_rhs).abs() < 2e-2,
        "C-P={} rhs={parity_rhs}",
        eur_call - eur_put_q
    );

    // Zero expiry returns exact intrinsic.
    assert_eq!(
        engine
            .try_price_american(&p, (92.0, 100.0, 0.05, 0.0, 0.0), false)
            .unwrap(),
        8.0
    );

    // Typed error variants.
    assert_eq!(
        engine.try_price_american(&p, (0.0, 100.0, 0.05, 0.0, 1.0), false),
        Err(PdeError::InvalidParameters("spot/strike"))
    );
    assert_eq!(
        engine.try_price_american(&p, (100.0, -10.0, 0.05, 0.0, 1.0), false),
        Err(PdeError::InvalidParameters("spot/strike"))
    );
    assert_eq!(
        engine.try_price_american(&p, (100.0, 100.0, 0.05, 0.0, -0.1), false),
        Err(PdeError::InvalidParameters("expiry"))
    );
    let bad_rho = HestonParams { rho: 1.2, ..p };
    assert_eq!(
        engine.try_price_american(&bad_rho, (100.0, 100.0, 0.05, 0.0, 1.0), false),
        Err(PdeError::NonPsdCorrelation)
    );
    let bad_vol = HestonParams { sigma_v: -0.1, ..p };
    assert_eq!(
        engine.try_price_european(&bad_vol, (100.0, 100.0, 0.05, 0.0, 1.0), true),
        Err(PdeError::InvalidParameters("Heston domain"))
    );
    let bad_grid = Fd2dHestonEngine {
        nx: 2,
        nv: 20,
        nt: 20,
        ..Default::default()
    };
    assert_eq!(
        bad_grid.try_price_american(&p, (100.0, 100.0, 0.05, 0.0, 1.0), false),
        Err(PdeError::InvalidGrid)
    );

    // TapeVar rollback on error for try_price_american.
    let guard = TapeScope::guard_with_capacity(256);
    let s_tv = TapeScope::with_active(|t| t.input(100.0));
    let snap = TapeScope::with_active(|t| t.len());
    let p_tv = HestonParams {
        v0: TapeVar::from_f64(0.04),
        kappa: TapeVar::from_f64(1.5),
        theta: TapeVar::from_f64(0.04),
        sigma_v: TapeVar::from_f64(0.3),
        rho: TapeVar::from_f64(-0.7),
    };
    assert_eq!(
        engine.try_price_american(
            &p_tv,
            (
                s_tv,
                TapeVar::from_f64(100.0),
                TapeVar::from_f64(f64::NAN),
                TapeVar::from_f64(0.0),
                TapeVar::from_f64(1.0),
            ),
            false,
        ),
        Err(PdeError::InvalidParameters("non-finite"))
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn ikonen_toivanen_lcp_complementarity_dt_convergence_parity_and_ad() {
    // 1. Complementarity invariants: lambda >= 0, V >= Phi, lambda * (V - Phi) == 0.
    let p = HestonPdeParams {
        spot: 100.0,
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
        r: 0.06,
        q: 0.0,
    };
    let lcp = Fd2dAmericanHestonLcpEngine::new(50, 20, 24, 1e-6).unwrap();
    let rep = lcp.price_with_diagnostics(&p, 105.0, 1.0, false).unwrap();
    assert!(rep.min_lambda >= 0.0, "min_lambda={}", rep.min_lambda);
    assert!(
        rep.max_lambda > 0.0,
        "American ITM put must have active exercise multipliers"
    );
    assert!(
        rep.max_obstacle_violation <= 1e-13,
        "obstacle violation={}",
        rep.max_obstacle_violation
    );
    assert!(
        rep.max_complementarity_residual <= 1e-13,
        "complementarity residual={}",
        rep.max_complementarity_residual
    );
    assert_eq!(rep.price, lcp.price_put(&p, 105.0, 1.0).unwrap());

    // 2. European limit (American call with q = 0, r >= 0) + Put-Call parity.
    let hp = HestonParams {
        v0: p.v0,
        kappa: p.kappa,
        theta: p.theta,
        sigma_v: p.sigma_v,
        rho: p.rho,
    };
    let adi = Fd2dHestonEngine {
        nx: lcp.nx,
        nv: lcp.nv,
        nt: lcp.nt,
        theta: 0.5,
        scheme: ql_pde::AdiScheme::ModifiedCraigSneyd,
    };
    let am_call_rep = lcp.price_with_diagnostics(&p, 100.0, 0.5, true).unwrap();
    let eur_call = adi
        .try_price_european(&hp, (p.spot, 100.0, p.r, p.q, 0.5), true)
        .unwrap();
    let eur_put = adi
        .try_price_european(&hp, (p.spot, 100.0, p.r, p.q, 0.5), false)
        .unwrap();
    assert!(
        am_call_rep.price >= eur_call - 1e-12 && (am_call_rep.price - eur_call).abs() < 1e-4,
        "non-dividend American call must match European limit: am={} eur={eur_call}",
        am_call_rep.price
    );
    let parity = p.spot - 100.0 * (-p.r * 0.5_f64).exp();
    assert!(
        ((am_call_rep.price - eur_put) - parity).abs() < 2e-2,
        "European-limit put-call parity: C_am - P_eur = {} vs {parity}",
        am_call_rep.price - eur_put
    );

    // 3. Delta-t convergence vs naive post-step projection on fixed spatial grid.
    let nx = 44;
    let nv = 18;
    let ref_price = Fd2dAmericanHestonLcpEngine::new(nx, nv, 160, 1e-8)
        .unwrap()
        .price_put(&p, 105.0, 1.0)
        .unwrap();
    let ref_proj = Fd2dHestonEngine {
        nx,
        nv,
        nt: 160,
        theta: 0.5,
        scheme: ql_pde::AdiScheme::ModifiedCraigSneyd,
    }
    .price_american(&hp, p.spot, 105.0, p.r, p.q, 1.0, false);
    assert!(
        (ref_price - ref_proj).abs() < 2e-2,
        "fine-dt limits must agree: lcp={ref_price} proj={ref_proj}"
    );
    let err_lcp_8 = (Fd2dAmericanHestonLcpEngine::new(nx, nv, 8, 1e-7)
        .unwrap()
        .price_put(&p, 105.0, 1.0)
        .unwrap()
        - ref_price)
        .abs();
    let err_lcp_32 = (Fd2dAmericanHestonLcpEngine::new(nx, nv, 32, 1e-7)
        .unwrap()
        .price_put(&p, 105.0, 1.0)
        .unwrap()
        - ref_price)
        .abs();
    let err_proj_8 = (Fd2dHestonEngine {
        nx,
        nv,
        nt: 8,
        theta: 0.5,
        scheme: ql_pde::AdiScheme::ModifiedCraigSneyd,
    }
    .price_american(&hp, p.spot, 105.0, p.r, p.q, 1.0, false)
        - ref_price)
        .abs();
    assert!(
        err_lcp_32 < err_lcp_8 * 0.25,
        "LCP temporal refinement failed: err(8)={err_lcp_8:.6e}, err(32)={err_lcp_32:.6e}"
    );
    assert!(
        err_lcp_8 < err_proj_8,
        "Ikonen-Toivanen LCP must beat naive projection at coarse dt: lcp={err_lcp_8:.6e} vs proj={err_proj_8:.6e}"
    );

    // 4. Dual<3> and TapeVar AD vs central FD parity for (spot, v0, r).
    let ad_eng = Fd2dAmericanHestonLcpEngine::new(34, 16, 16, 1e-6).unwrap();
    let k_str = 105.0;
    let expiry = 0.5;
    let p_dual = HestonPdeParams {
        spot: Dual::<3>::variable(p.spot, 0),
        v0: Dual::<3>::variable(p.v0, 1),
        kappa: Dual::from_value(p.kappa),
        theta: Dual::from_value(p.theta),
        sigma_v: Dual::from_value(p.sigma_v),
        rho: Dual::from_value(p.rho),
        r: Dual::<3>::variable(p.r, 2),
        q: Dual::from_value(p.q),
    };
    let d_price = ad_eng
        .price_put(&p_dual, Dual::from_value(k_str), Dual::from_value(expiry))
        .unwrap();

    // TapeVar reverse-mode AAD must match Dual<3> to near machine precision.
    let guard = TapeScope::guard_with_capacity(65_536);
    let s_tv = TapeScope::with_active(|t| t.input(p.spot));
    let v0_tv = TapeScope::with_active(|t| t.input(p.v0));
    let r_tv = TapeScope::with_active(|t| t.input(p.r));
    let p_tv = HestonPdeParams {
        spot: s_tv,
        v0: v0_tv,
        kappa: TapeVar::from_f64(p.kappa),
        theta: TapeVar::from_f64(p.theta),
        sigma_v: TapeVar::from_f64(p.sigma_v),
        rho: TapeVar::from_f64(p.rho),
        r: r_tv,
        q: TapeVar::from_f64(p.q),
    };
    let tv_price = ad_eng
        .price_put(&p_tv, TapeVar::from_f64(k_str), TapeVar::from_f64(expiry))
        .unwrap();
    let adj = TapeScope::gradient_from(tv_price);
    let tv_grads = [adj.gradient(s_tv), adj.gradient(v0_tv), adj.gradient(r_tv)];
    if let Some(mut t) = guard.stop() {
        t.clear();
    }

    assert!((d_price.val - tv_price.val).abs() < 1e-13);
    for idx in 0..3 {
        assert!(
            (d_price.d[idx] - tv_grads[idx]).abs() <= 1e-11 * d_price.d[idx].abs().max(1.0),
            "Dual vs TapeVar mismatch at lane {idx}: dual={} tv={}",
            d_price.d[idx],
            tv_grads[idx]
        );
    }

    // Central FD checks for spot, v0, r.
    let fd_delta = {
        let h = 1e-3;
        let vp = ad_eng
            .price_put(
                &HestonPdeParams {
                    spot: p.spot + h,
                    ..p
                },
                k_str,
                expiry,
            )
            .unwrap();
        let vm = ad_eng
            .price_put(
                &HestonPdeParams {
                    spot: p.spot - h,
                    ..p
                },
                k_str,
                expiry,
            )
            .unwrap();
        (vp - vm) / (2.0 * h)
    };
    let fd_dv0 = {
        let h = 1e-5;
        let vp = ad_eng
            .price_put(&HestonPdeParams { v0: p.v0 + h, ..p }, k_str, expiry)
            .unwrap();
        let vm = ad_eng
            .price_put(&HestonPdeParams { v0: p.v0 - h, ..p }, k_str, expiry)
            .unwrap();
        (vp - vm) / (2.0 * h)
    };
    let fd_dr = {
        let h = 1e-5;
        let vp = ad_eng
            .price_put(&HestonPdeParams { r: p.r + h, ..p }, k_str, expiry)
            .unwrap();
        let vm = ad_eng
            .price_put(&HestonPdeParams { r: p.r - h, ..p }, k_str, expiry)
            .unwrap();
        (vp - vm) / (2.0 * h)
    };
    assert!(
        (d_price.d[0] - fd_delta).abs() < 1e-4,
        "Delta AD={} vs FD={fd_delta}",
        d_price.d[0]
    );
    assert!(
        (d_price.d[1] - fd_dv0).abs() < 1e-3 * fd_dv0.abs().max(1.0),
        "dv0 AD={} vs FD={fd_dv0}",
        d_price.d[1]
    );
    assert!(
        (d_price.d[2] - fd_dr).abs() < 1e-3 * fd_dr.abs().max(1.0),
        "dr AD={} vs FD={fd_dr}",
        d_price.d[2]
    );

    // 5. penalty_delta controls splitting defect & error path rolls back active ArenaTape.
    let rep_tight = Fd2dAmericanHestonLcpEngine::new(34, 16, 16, 1e-8)
        .unwrap()
        .price_with_diagnostics(&p, 105.0, 0.5, false)
        .unwrap();
    let rep_loose = Fd2dAmericanHestonLcpEngine::new(34, 16, 16, 1e-1)
        .unwrap()
        .price_with_diagnostics(&p, 105.0, 0.5, false)
        .unwrap();
    assert!(
        rep_tight.max_splitting_defect <= rep_loose.max_splitting_defect + 1e-12,
        "tight={} loose={}",
        rep_tight.max_splitting_defect,
        rep_loose.max_splitting_defect
    );

    let guard = TapeScope::guard_with_capacity(256);
    let s_tv = TapeScope::with_active(|t| t.input(p.spot));
    let snap = TapeScope::with_active(|t| t.len());
    let bad_tv = HestonPdeParams {
        spot: s_tv,
        v0: TapeVar::from_f64(p.v0),
        kappa: TapeVar::from_f64(p.kappa),
        theta: TapeVar::from_f64(p.theta),
        sigma_v: TapeVar::from_f64(p.sigma_v),
        rho: TapeVar::from_f64(1.5),
        r: TapeVar::from_f64(p.r),
        q: TapeVar::from_f64(p.q),
    };
    assert!(
        ad_eng
            .price_put(&bad_tv, TapeVar::from_f64(k_str), TapeVar::from_f64(expiry))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn hhw3d_adi_black_scholes_and_2d_heston_cos_limits_and_grid_refinement() {
    // 1. Black-Scholes exact limit: sigma_v = 0, eta_v = 0, sigma_r = 0, v0 = theta_v.
    let v0 = 0.04_f64;
    let vol = v0.sqrt();
    let r0 = 0.04;
    let r_for = 0.015;
    let expiry = 1.25;
    for &strike in &[85.0, 100.0, 115.0] {
        let mut call_p = Hhw3dAdiParams {
            spot: 100.0,
            strike,
            expiry,
            v0,
            kappa_v: 1.5,
            theta_v: v0,
            eta_v: 0.0,
            sigma_v: 0.0,
            r0,
            a_r: 0.1,
            sigma_r: 0.0,
            r_for,
            rho_sv: 0.0,
            rho_sr: 0.0,
            rho_vr: 0.0,
            is_call: true,
            nx: 81,
            nv: 5,
            nr: 5,
            nt: 40,
        };
        let put_p = Hhw3dAdiParams {
            is_call: false,
            ..call_p
        };
        let rep_c = try_price_hhw3d_adi(&call_p).unwrap();
        let rep_p = try_price_hhw3d_adi(&put_p).unwrap();
        let bs_c = black_scholes_price(100.0, strike, vol, expiry, r0, r_for, true);
        let bs_p = black_scholes_price(100.0, strike, vol, expiry, r0, r_for, false);
        let err_c = (rep_c.price - bs_c).abs();
        let err_p = (rep_p.price - bs_p).abs();
        assert!(
            err_c < 8e-3,
            "BS call limit K={strike}: got {} vs {bs_c} (err={err_c:.5})",
            rep_c.price
        );
        assert!(
            err_p < 8e-3,
            "BS put limit K={strike}: got {} vs {bs_p} (err={err_p:.5})",
            rep_p.price
        );
        assert!(rep_c.mass_error.is_finite() && rep_c.mass_error >= 0.0 && rep_c.mass_error < 1e-4);
        assert_eq!(rep_c.grid_nodes, call_p.nx);

        let parity = 100.0 * (-r_for * expiry).exp() - strike * (-r0 * expiry).exp();
        assert!(
            ((rep_c.price - rep_p.price) - parity).abs() < 2e-3,
            "BS put-call parity K={strike}: {} vs {parity}",
            rep_c.price - rep_p.price
        );

        // Refining nx/nt via try_price_hhw3d_adi must reduce Black-Scholes error by O(h^2).
        call_p.nx = 161;
        call_p.nt = 80;
        let rep_fine = try_price_hhw3d_adi(&call_p).unwrap();
        assert_eq!(rep_fine.grid_nodes, 161);
        let err_fine = (rep_fine.price - bs_c).abs();
        assert!(
            err_fine < 2e-3 && err_fine < err_c * 0.4,
            "BS refined call K={strike}: got {} vs {bs_c} (fine={err_fine:.5}, coarse={err_c:.5})",
            rep_fine.price
        );
    }

    // 2. 2D Heston COS exact limit: sigma_r = 0, nonzero rho_sv and sigma_v.
    let hp = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.05,
        sigma_v: 0.4,
        rho: -0.65,
    };
    let h_expiry = 1.5;
    let h_r0 = 0.03;
    let h_rfor = 0.01;
    for &(strike, is_call) in &[(90.0, true), (100.0, true), (115.0, false)] {
        let cos_ref = heston_cos_price(
            100.0, strike, h_expiry, h_r0, h_rfor, &hp, 512, 16.0, is_call,
        );
        let coarse = Hhw3dAdiParams {
            spot: 100.0,
            strike,
            expiry: h_expiry,
            v0: hp.v0,
            kappa_v: hp.kappa,
            theta_v: hp.theta,
            eta_v: hp.sigma_v,
            sigma_v: hp.sigma_v,
            r0: h_r0,
            a_r: 0.1,
            sigma_r: 0.0,
            r_for: h_rfor,
            rho_sv: hp.rho,
            rho_sr: 0.0,
            rho_vr: 0.0,
            is_call,
            nx: 41,
            nv: 15,
            nr: 5,
            nt: 20,
        };
        let fine = Hhw3dAdiParams {
            nx: 81,
            nv: 31,
            nr: 5,
            nt: 40,
            ..coarse
        };
        let err_coarse = (try_price_hhw3d_adi(&coarse).unwrap().price - cos_ref).abs();
        let rep_fine = try_price_hhw3d_adi(&fine).unwrap();
        let err_fine = (rep_fine.price - cos_ref).abs();
        assert_eq!(rep_fine.grid_nodes, fine.nx * fine.nv);
        assert!(
            err_fine < 2.5e-2,
            "2D Heston COS limit K={strike} call={is_call}: got {} vs {cos_ref} (err={err_fine:.5})",
            rep_fine.price
        );
        assert!(
            err_fine < err_coarse,
            "2D Heston refinement K={strike}: fine={err_fine:.5} should beat coarse={err_coarse:.5}"
        );
    }
}

#[test]
fn hhw3d_adi_3d_correlated_parity_with_hhw_fd_and_put_call_parity() {
    let hv_theta = 0.5 + 3.0_f64.sqrt() / 6.0;
    let r0 = 0.03;
    let r_for = 0.01;
    let expiry = 1.5;
    let r_curve = FlatForwardCurve::new(Date::EPOCH, r0);
    let q_curve = FlatForwardCurve::new(Date::EPOCH, r_for);
    let engine_hv = Fd3dHestonHullWhiteEngine {
        nx: 51,
        nv: 21,
        nr: 15,
        nt: 36,
        theta: hv_theta,
    };
    let engine_default = Fd3dHestonHullWhiteEngine::default();
    let cfg = HhwFdConfig {
        nx: engine_hv.nx,
        nv: engine_hv.nv,
        nr: engine_hv.nr,
        nt: engine_hv.nt,
        damping_steps: 2,
    };
    for &strike in &[90.0, 100.0, 115.0] {
        let base_call = Hhw3dAdiParams {
            spot: 100.0,
            strike,
            expiry,
            v0: 0.04,
            kappa_v: 1.5,
            theta_v: 0.05,
            eta_v: 0.35,
            sigma_v: 0.35,
            r0,
            a_r: 0.12,
            sigma_r: 0.025,
            r_for,
            rho_sv: -0.5,
            rho_sr: 0.35,
            rho_vr: -0.25,
            is_call: true,
            nx: 35,
            nv: 13,
            nr: 9,
            nt: 20,
        };
        let base_put = Hhw3dAdiParams {
            is_call: false,
            ..base_call
        };
        let dyn_m = HhwDynamics {
            spot: base_call.spot,
            v0: base_call.v0,
            kappa: base_call.kappa_v,
            theta: base_call.theta_v,
            vol_of_vol: base_call.sigma_v,
            rate_reversion: base_call.a_r,
            rate_vol: base_call.sigma_r,
            rho_sv: base_call.rho_sv,
            rho_sr: base_call.rho_sr,
            rho_vr: base_call.rho_vr,
        };

        // 1. Exact parity against price_hhw_european when HV theta and mesh match.
        let rep_c_hv = engine_hv.solve(&base_call).unwrap();
        let rep_p_hv = engine_hv.solve(&base_put).unwrap();
        let hhw_c =
            price_hhw_european(&dyn_m, &cfg, strike, expiry, true, &r_curve, &q_curve).unwrap();
        let hhw_p =
            price_hhw_european(&dyn_m, &cfg, strike, expiry, false, &r_curve, &q_curve).unwrap();
        assert!(
            (rep_c_hv.price - hhw_c.price).abs() < 1e-12,
            "3D HHW call parity K={strike}: {} vs {}",
            rep_c_hv.price,
            hhw_c.price
        );
        assert!(
            (rep_p_hv.price - hhw_p.price).abs() < 1e-12,
            "3D HHW put parity K={strike}: {} vs {}",
            rep_p_hv.price,
            hhw_p.price
        );
        assert_eq!(
            rep_c_hv.grid_nodes,
            engine_hv.nx * engine_hv.nv * engine_hv.nr
        );
        assert!(
            rep_c_hv.mass_error.is_finite()
                && rep_c_hv.mass_error >= 0.0
                && rep_c_hv.mass_error < 1e-3
        );

        // 2. Put-call parity C - P = S * exp(-r_for * T) - K * exp(-r0 * T).
        let parity = 100.0 * (-r_for * expiry).exp() - strike * (-r0 * expiry).exp();
        assert!(
            ((rep_c_hv.price - rep_p_hv.price) - parity).abs() < 5e-3,
            "3D HHW HV put-call parity K={strike}: {} vs {parity}",
            rep_c_hv.price - rep_p_hv.price
        );

        let rep_c_def = engine_default.solve(&base_call).unwrap();
        let rep_p_def = engine_default.solve(&base_put).unwrap();
        assert!(
            ((rep_c_def.price - rep_p_def.price) - parity).abs() < 8e-3,
            "3D HHW default-engine put-call parity K={strike}: {} vs {parity}",
            rep_c_def.price - rep_p_def.price
        );
        assert!(
            (rep_c_def.price - hhw_c.price).abs() < 2e-2,
            "default theta=0.5 vs HV theta: {} vs {}",
            rep_c_def.price,
            hhw_c.price
        );

        // 3. try_price_hhw3d_adi respects caller's params.{nx,nv,nr,nt}.
        let rep_custom = try_price_hhw3d_adi(&base_call).unwrap();
        assert_eq!(
            rep_custom.grid_nodes,
            base_call.nx * base_call.nv * base_call.nr
        );
    }

    // 4. Invalid engine theta is rejected.
    let valid_p = Hhw3dAdiParams::default();
    for bad_theta in [0.0, -0.5, 1.5, f64::NAN] {
        let bad_eng = Fd3dHestonHullWhiteEngine {
            theta: bad_theta,
            ..Default::default()
        };
        assert_eq!(
            bad_eng.solve(&valid_p),
            Err(PdeError::InvalidParameters("theta"))
        );
    }
}

#[test]
fn hhw3d_adi_dual_dual2_tapevar_ad_greeks_and_convenience_report_parity() {
    let engine = Fd3dHestonHullWhiteEngine {
        nx: 31,
        nv: 13,
        nr: 9,
        nt: 16,
        theta: 0.5 + 3.0_f64.sqrt() / 6.0,
    };
    let p = Hhw3dAdiParams {
        spot: 100.0,
        strike: 105.0,
        expiry: 1.0,
        v0: 0.04,
        kappa_v: 1.5,
        theta_v: 0.05,
        eta_v: 0.35,
        sigma_v: 0.35,
        r0: 0.03,
        a_r: 0.15,
        sigma_r: 0.02,
        r_for: 0.01,
        rho_sv: -0.6,
        rho_sr: 0.25,
        rho_vr: -0.15,
        is_call: true,
        nx: engine.nx,
        nv: engine.nv,
        nr: engine.nr,
        nt: engine.nt,
    };

    // 1. Convenience price_and_ad_greeks vs Dual<6> solve.
    let greeks = engine.price_and_ad_greeks(&p).unwrap();
    let p_dual = Hhw3dAdiParams {
        spot: Dual::<6>::variable(p.spot, 0),
        strike: Dual::from_value(p.strike),
        expiry: Dual::<6>::variable(p.expiry, 5),
        v0: Dual::<6>::variable(p.v0, 1),
        kappa_v: Dual::from_value(p.kappa_v),
        theta_v: Dual::from_value(p.theta_v),
        eta_v: Dual::from_value(p.eta_v),
        sigma_v: Dual::<6>::variable(p.sigma_v, 2),
        r0: Dual::<6>::variable(p.r0, 3),
        a_r: Dual::from_value(p.a_r),
        sigma_r: Dual::from_value(p.sigma_r),
        r_for: Dual::<6>::variable(p.r_for, 4),
        rho_sv: Dual::from_value(p.rho_sv),
        rho_sr: Dual::from_value(p.rho_sr),
        rho_vr: Dual::from_value(p.rho_vr),
        is_call: p.is_call,
        nx: p.nx,
        nv: p.nv,
        nr: p.nr,
        nt: p.nt,
    };
    let rep_d = engine.solve(&p_dual).unwrap();
    assert!((greeks.price - rep_d.price.val).abs() < 1e-13);
    assert!((greeks.delta - rep_d.price.d[0]).abs() < 1e-13);
    assert!((greeks.dv0 - rep_d.price.d[1]).abs() < 1e-13);
    assert!((greeks.vega - 2.0 * p.v0.sqrt() * greeks.dv0).abs() < 1e-13);
    assert!((greeks.vol_of_vol_vega - rep_d.price.d[2]).abs() < 1e-13);
    assert!((greeks.rho - rep_d.price.d[3]).abs() < 1e-13);
    assert!((greeks.foreign_rho - rep_d.price.d[4]).abs() < 1e-13);
    assert!((greeks.theta - (-rep_d.price.d[5])).abs() < 1e-13);

    // 2. TapeVar reverse-mode AAD must match Dual<6> to near machine precision on all 6 Greeks.
    let guard = TapeScope::guard_with_capacity(1 << 20);
    let (s_tv, v0_tv, sv_tv, r0_tv, rf_tv, t_tv) = TapeScope::with_active(|t| {
        (
            t.input(p.spot),
            t.input(p.v0),
            t.input(p.sigma_v),
            t.input(p.r0),
            t.input(p.r_for),
            t.input(p.expiry),
        )
    });
    let p_tv = Hhw3dAdiParams {
        spot: s_tv,
        strike: TapeVar::from_f64(p.strike),
        expiry: t_tv,
        v0: v0_tv,
        kappa_v: TapeVar::from_f64(p.kappa_v),
        theta_v: TapeVar::from_f64(p.theta_v),
        eta_v: TapeVar::from_f64(p.eta_v),
        sigma_v: sv_tv,
        r0: r0_tv,
        a_r: TapeVar::from_f64(p.a_r),
        sigma_r: TapeVar::from_f64(p.sigma_r),
        r_for: rf_tv,
        rho_sv: TapeVar::from_f64(p.rho_sv),
        rho_sr: TapeVar::from_f64(p.rho_sr),
        rho_vr: TapeVar::from_f64(p.rho_vr),
        is_call: p.is_call,
        nx: p.nx,
        nv: p.nv,
        nr: p.nr,
        nt: p.nt,
    };
    let rep_tv = engine.solve(&p_tv).unwrap();
    let adj = TapeScope::gradient_from(rep_tv.price);
    let tv_grads = [
        adj.gradient(s_tv),
        adj.gradient(v0_tv),
        adj.gradient(sv_tv),
        adj.gradient(r0_tv),
        adj.gradient(rf_tv),
        adj.gradient(t_tv),
    ];
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
    assert!((rep_tv.price.val - rep_d.price.val).abs() < 1e-13);
    for idx in 0..6 {
        assert!(
            (tv_grads[idx] - rep_d.price.d[idx]).abs() <= 1e-10 * rep_d.price.d[idx].abs().max(1.0),
            "TapeVar vs Dual mismatch at lane {idx}: tv={} dual={}",
            tv_grads[idx],
            rep_d.price.d[idx]
        );
    }

    // 3. Dual2<2> second-order jets (spot, v0) and direct price_hhw_european Dual2<1> gamma parity.
    let p_d2 = Hhw3dAdiParams {
        spot: Dual2::<2>::variable(p.spot, 0),
        strike: Dual2::from_value(p.strike),
        expiry: Dual2::from_value(p.expiry),
        v0: Dual2::<2>::variable(p.v0, 1),
        kappa_v: Dual2::from_value(p.kappa_v),
        theta_v: Dual2::from_value(p.theta_v),
        eta_v: Dual2::from_value(p.eta_v),
        sigma_v: Dual2::from_value(p.sigma_v),
        r0: Dual2::from_value(p.r0),
        a_r: Dual2::from_value(p.a_r),
        sigma_r: Dual2::from_value(p.sigma_r),
        r_for: Dual2::from_value(p.r_for),
        rho_sv: Dual2::from_value(p.rho_sv),
        rho_sr: Dual2::from_value(p.rho_sr),
        rho_vr: Dual2::from_value(p.rho_vr),
        is_call: p.is_call,
        nx: p.nx,
        nv: p.nv,
        nr: p.nr,
        nt: p.nt,
    };
    let rep_d2 = engine.solve(&p_d2).unwrap();
    assert!((rep_d2.price.d1[0] - greeks.delta).abs() < 1e-12);
    assert!((rep_d2.price.d1[1] - greeks.dv0).abs() < 1e-12);
    assert!(rep_d2.price.d2[0][0].is_finite() && rep_d2.price.d2[0][0] > 0.0);
    assert!(rep_d2.price.d2[1][1].is_finite() && rep_d2.price.d2[1][1] != 0.0);
    assert!(rep_d2.price.d2[0][1].is_finite());

    // Pure curvature in the variance, rate and carry coefficients must keep
    // each directional solve active even when every first derivative is zero.
    let small = Fd3dHestonHullWhiteEngine::new(13, 5, 5, 6).unwrap();
    let gradient = small.price_european(&p_dual).unwrap().d;
    let x = Dual2::<2>::variable(0., 0);
    let y = Dual2::<2>::variable(0., 1);
    let curvature = small
        .price_european(&Hhw3dAdiParams {
            spot: Dual2::from_value(p.spot),
            v0: Dual2::from_value(p.v0),
            sigma_v: p_d2.sigma_v + x * x,
            r0: p_d2.r0 + y * y,
            r_for: p_d2.r_for + x * y,
            ..p_d2
        })
        .unwrap();
    assert_eq!(curvature.d1, [0.; 2]);
    assert!((curvature.d2[0][0] - 2. * gradient[2]).abs() < 1e-11);
    assert!((curvature.d2[1][1] - 2. * gradient[3]).abs() < 1e-11);
    assert!((curvature.d2[0][1] - gradient[4]).abs() < 1e-11);

    // Direct price_hhw_european with Dual2<1> on spot must match HhwFdValue::delta and ::gamma.
    let cfg_fd = HhwFdConfig {
        nx: p.nx,
        nv: p.nv,
        nr: p.nr,
        nt: p.nt,
        damping_steps: 2,
    };
    let dyn_d2 = HhwDynamics {
        spot: Dual2::<1>::variable(p.spot, 0),
        v0: Dual2::from_value(p.v0),
        kappa: Dual2::from_value(p.kappa_v),
        theta: Dual2::from_value(p.theta_v),
        vol_of_vol: Dual2::from_value(p.sigma_v),
        rate_reversion: Dual2::from_value(p.a_r),
        rate_vol: Dual2::from_value(p.sigma_r),
        rho_sv: Dual2::from_value(p.rho_sv),
        rho_sr: Dual2::from_value(p.rho_sr),
        rho_vr: Dual2::from_value(p.rho_vr),
    };
    let r_d2 = FlatForwardCurve::new(Date::EPOCH, Dual2::<1>::from_value(p.r0));
    let q_d2 = FlatForwardCurve::new(Date::EPOCH, Dual2::<1>::from_value(p.r_for));
    let fd_d2 = price_hhw_european(
        &dyn_d2,
        &cfg_fd,
        Dual2::from_value(p.strike),
        p.expiry,
        p.is_call,
        &r_d2,
        &q_d2,
    )
    .unwrap();
    assert!((fd_d2.price.d1[0] - fd_d2.delta.val).abs() < 1e-12);
    assert!((fd_d2.price.d2[0][0] - fd_d2.gamma.val).abs() < 1e-12);
    assert!((fd_d2.price.d2[0][0] - rep_d2.price.d2[0][0]).abs() < 1e-12);

    // 4. Central finite-difference parity on finer mesh for all 6 AD Greeks + Gamma.
    let fine_eng = Fd3dHestonHullWhiteEngine {
        nx: 51,
        nv: 19,
        nr: 11,
        nt: 24,
        theta: 0.5 + 3.0_f64.sqrt() / 6.0,
    };
    let g_fine = fine_eng.price_and_ad_greeks(&p).unwrap();
    let fd = |bump: &dyn Fn(f64) -> Hhw3dAdiParams<f64>, h: f64| -> f64 {
        let up = fine_eng.price_european(&bump(h)).unwrap();
        let dn = fine_eng.price_european(&bump(-h)).unwrap();
        (up - dn) / (2.0 * h)
    };
    let fd_delta = fd(
        &|h| Hhw3dAdiParams {
            spot: p.spot + h,
            ..p
        },
        1e-2,
    );
    let fd_dv0 = fd(&|h| Hhw3dAdiParams { v0: p.v0 + h, ..p }, 1e-4);
    let fd_vov = fd(
        &|h| Hhw3dAdiParams {
            sigma_v: p.sigma_v + h,
            eta_v: p.eta_v + h,
            ..p
        },
        1e-3,
    );
    let fd_rho = fd(&|h| Hhw3dAdiParams { r0: p.r0 + h, ..p }, 1e-4);
    let fd_rf = fd(
        &|h| Hhw3dAdiParams {
            r_for: p.r_for + h,
            ..p
        },
        1e-4,
    );
    let fd_dexp = fd(
        &|h| Hhw3dAdiParams {
            expiry: p.expiry + h,
            ..p
        },
        1e-3,
    );

    assert!(
        (g_fine.delta - fd_delta).abs() < 1e-3,
        "delta AD={} vs FD={fd_delta}",
        g_fine.delta
    );
    assert!(
        (g_fine.dv0 - fd_dv0).abs() < 5e-2 * fd_dv0.abs().max(1.0),
        "dv0 AD={} vs FD={fd_dv0}",
        g_fine.dv0
    );
    assert!(
        (g_fine.vol_of_vol_vega - fd_vov).abs() < 2e-2 * fd_vov.abs().max(1.0),
        "vov AD={} vs FD={fd_vov}",
        g_fine.vol_of_vol_vega
    );
    assert!(
        (g_fine.rho - fd_rho).abs() < 5e-3 * fd_rho.abs().max(1.0),
        "rho AD={} vs FD={fd_rho}",
        g_fine.rho
    );
    assert!(
        (g_fine.foreign_rho - fd_rf).abs() < 5e-3 * fd_rf.abs().max(1.0),
        "foreign_rho AD={} vs FD={fd_rf}",
        g_fine.foreign_rho
    );
    assert!(
        (g_fine.theta - (-fd_dexp)).abs() < 2e-2 * fd_dexp.abs().max(1.0),
        "theta AD={} vs FD={}",
        g_fine.theta,
        -fd_dexp
    );
}

#[test]
fn hhw3d_adi_zero_reversion_zero_vol_ad_tangents_and_tape_rollback() {
    let engine = Fd3dHestonHullWhiteEngine {
        nx: 41,
        nv: 17,
        nr: 11,
        nt: 20,
        theta: 0.5 + 3.0_f64.sqrt() / 6.0,
    };

    // 1. Smooth AD tangents at a_r = 0 and kappa_v = 0 (no branch kink in decay_integral).
    let base_zero_rev = Hhw3dAdiParams {
        spot: 100.0,
        strike: 105.0,
        expiry: 1.5,
        v0: 0.06,
        kappa_v: 0.0,
        theta_v: 0.04,
        eta_v: 0.3,
        sigma_v: 0.3,
        r0: 0.03,
        a_r: 0.0,
        sigma_r: 0.03,
        r_for: 0.01,
        rho_sv: -0.5,
        rho_sr: 0.3,
        rho_vr: 0.0,
        is_call: true,
        nx: engine.nx,
        nv: engine.nv,
        nr: engine.nr,
        nt: engine.nt,
    };
    let p_zrev_d = Hhw3dAdiParams {
        spot: Dual::<2>::from_value(base_zero_rev.spot),
        strike: Dual::from_value(base_zero_rev.strike),
        expiry: Dual::from_value(base_zero_rev.expiry),
        v0: Dual::from_value(base_zero_rev.v0),
        kappa_v: Dual::<2>::variable(0.0, 1),
        theta_v: Dual::from_value(base_zero_rev.theta_v),
        eta_v: Dual::from_value(base_zero_rev.eta_v),
        sigma_v: Dual::from_value(base_zero_rev.sigma_v),
        r0: Dual::from_value(base_zero_rev.r0),
        a_r: Dual::<2>::variable(0.0, 0),
        sigma_r: Dual::from_value(base_zero_rev.sigma_r),
        r_for: Dual::from_value(base_zero_rev.r_for),
        rho_sv: Dual::from_value(base_zero_rev.rho_sv),
        rho_sr: Dual::from_value(base_zero_rev.rho_sr),
        rho_vr: Dual::from_value(base_zero_rev.rho_vr),
        is_call: true,
        nx: engine.nx,
        nv: engine.nv,
        nr: engine.nr,
        nt: engine.nt,
    };
    let rep_zrev = engine.solve(&p_zrev_d).unwrap();
    let v0_base = engine.price_european(&base_zero_rev).unwrap();
    let h_rev = 1e-3;
    let va1 = engine
        .price_european(&Hhw3dAdiParams {
            a_r: h_rev,
            ..base_zero_rev
        })
        .unwrap();
    let va2 = engine
        .price_european(&Hhw3dAdiParams {
            a_r: 2.0 * h_rev,
            ..base_zero_rev
        })
        .unwrap();
    let fd_da_r = (-3.0 * v0_base + 4.0 * va1 - va2) / (2.0 * h_rev);

    let vk1 = engine
        .price_european(&Hhw3dAdiParams {
            kappa_v: h_rev,
            ..base_zero_rev
        })
        .unwrap();
    let vk2 = engine
        .price_european(&Hhw3dAdiParams {
            kappa_v: 2.0 * h_rev,
            ..base_zero_rev
        })
        .unwrap();
    let fd_dkappa = (-3.0 * v0_base + 4.0 * vk1 - vk2) / (2.0 * h_rev);

    assert!(rep_zrev.price.d[0].is_finite() && rep_zrev.price.d[0].abs() > 1e-3);
    assert!(rep_zrev.price.d[1].is_finite() && rep_zrev.price.d[1].abs() > 1e-3);
    assert!(
        (rep_zrev.price.d[0] - fd_da_r).abs() < 5e-2 * fd_da_r.abs().max(1.0),
        "dV/da_r at a_r=0: AD={} vs FD={fd_da_r}",
        rep_zrev.price.d[0]
    );
    assert!(
        (rep_zrev.price.d[1] - fd_dkappa).abs() < 5e-2 * fd_dkappa.abs().max(1.0),
        "dV/dkappa_v at kappa_v=0: AD={} vs FD={fd_dkappa}",
        rep_zrev.price.d[1]
    );

    // Dual2<2> second-order jet at (a_r = 0, kappa_v = 0) stays finite and matches first-order Dual.
    let p_zrev_d2 = Hhw3dAdiParams {
        spot: Dual2::<2>::from_value(base_zero_rev.spot),
        strike: Dual2::from_value(base_zero_rev.strike),
        expiry: Dual2::from_value(base_zero_rev.expiry),
        v0: Dual2::from_value(base_zero_rev.v0),
        kappa_v: Dual2::<2>::variable(0.0, 1),
        theta_v: Dual2::from_value(base_zero_rev.theta_v),
        eta_v: Dual2::from_value(base_zero_rev.eta_v),
        sigma_v: Dual2::from_value(base_zero_rev.sigma_v),
        r0: Dual2::from_value(base_zero_rev.r0),
        a_r: Dual2::<2>::variable(0.0, 0),
        sigma_r: Dual2::from_value(base_zero_rev.sigma_r),
        r_for: Dual2::from_value(base_zero_rev.r_for),
        rho_sv: Dual2::from_value(base_zero_rev.rho_sv),
        rho_sr: Dual2::from_value(base_zero_rev.rho_sr),
        rho_vr: Dual2::from_value(base_zero_rev.rho_vr),
        is_call: true,
        nx: engine.nx,
        nv: engine.nv,
        nr: engine.nr,
        nt: engine.nt,
    };
    let rep_zrev_d2 = engine.solve(&p_zrev_d2).unwrap();
    assert!((rep_zrev_d2.price.d1[0] - rep_zrev.price.d[0]).abs() < 1e-12);
    assert!((rep_zrev_d2.price.d1[1] - rep_zrev.price.d[1]).abs() < 1e-12);
    assert!(rep_zrev_d2.price.d2[0][0].is_finite() && rep_zrev_d2.price.d2[1][1].is_finite());

    // Dual2<1> at sigma_v = 0 with rho_sv = 0: by Hull-White (1987) Jensen expansion,
    // dV/dsigma_v|_0 = 0 while d2V/dsigma_v^2|_0 has the sign of (d1*d2 - 1): negative near
    // ATM (K=115, d1*d2 < 1) and strictly positive in the far wing (K=135, d1*d2 > 1),
    // matching Heston COS 2*(V(h) - V(0))/h^2.
    for (strike_w, expected_sign) in [(115.0_f64, -1.0_f64), (135.0_f64, 1.0_f64)] {
        let p_sv0_d2 = Hhw3dAdiParams {
            spot: Dual2::<1>::from_value(100.0),
            strike: Dual2::from_value(strike_w),
            expiry: Dual2::from_value(1.0),
            v0: Dual2::from_value(0.04),
            kappa_v: Dual2::from_value(1.5),
            theta_v: Dual2::from_value(0.04),
            eta_v: Dual2::from_value(0.0),
            sigma_v: Dual2::<1>::variable(0.0, 0),
            r0: Dual2::from_value(0.03),
            a_r: Dual2::from_value(0.1),
            sigma_r: Dual2::from_value(0.0),
            r_for: Dual2::from_value(0.01),
            rho_sv: Dual2::from_value(0.0),
            rho_sr: Dual2::from_value(0.0),
            rho_vr: Dual2::from_value(0.0),
            is_call: true,
            nx: engine.nx,
            nv: engine.nv,
            nr: engine.nr,
            nt: engine.nt,
        };
        let rep_sv0_d2 = engine.solve(&p_sv0_d2).unwrap();
        assert_eq!(rep_sv0_d2.grid_nodes, engine.nx * engine.nv);
        assert!(rep_sv0_d2.price.d1[0].abs() < 1e-12);
        let d2_ad = rep_sv0_d2.price.d2[0][0];
        let h_w = 2e-2;
        let cos_h = heston_cos_price(
            100.0,
            strike_w,
            1.0,
            0.03,
            0.01,
            &HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: h_w,
                rho: 0.0,
            },
            512,
            16.0,
            true,
        );
        let bs_0 = black_scholes_price(100.0, strike_w, 0.2, 1.0, 0.03, 0.01, true);
        let d2_cos = 2.0 * (cos_h - bs_0) / (h_w * h_w);
        assert!(
            d2_ad.is_finite() && d2_ad * expected_sign > 0.0,
            "K={strike_w} d2V/dsigma_v^2|_0={d2_ad} expected sign {expected_sign}"
        );
        assert!(
            (d2_ad - d2_cos).abs() < 0.15 * d2_cos.abs().max(0.5),
            "K={strike_w} d2V/dsigma_v^2|_0: AD={d2_ad} vs COS={d2_cos}"
        );
    }

    // 2. Active AD lanes at zero primal sigma_v = 0 and sigma_r = 0 do NOT collapse nv/nr to 1.
    let p_sv0 = Hhw3dAdiParams {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::from_value(108.0),
        expiry: Dual::from_value(1.0),
        v0: Dual::from_value(0.04),
        kappa_v: Dual::from_value(1.5),
        theta_v: Dual::from_value(0.04),
        eta_v: Dual::from_value(0.0),
        sigma_v: Dual::<1>::variable(0.0, 0),
        r0: Dual::from_value(0.03),
        a_r: Dual::from_value(0.1),
        sigma_r: Dual::from_value(0.0),
        r_for: Dual::from_value(0.01),
        rho_sv: Dual::from_value(-0.7),
        rho_sr: Dual::from_value(0.0),
        rho_vr: Dual::from_value(0.0),
        is_call: true,
        nx: engine.nx,
        nv: engine.nv,
        nr: engine.nr,
        nt: engine.nt,
    };
    let rep_sv0 = engine.solve(&p_sv0).unwrap();
    assert_eq!(rep_sv0.grid_nodes, engine.nx * engine.nv);
    assert!(rep_sv0.price.d[0].is_finite() && rep_sv0.price.d[0].abs() > 1e-2);
    // Compare AD dV/d(sigma_v)|_{sigma_v=0} against Heston COS right finite difference.
    let cos_sv = |sv: f64| {
        heston_cos_price(
            100.0,
            108.0,
            1.0,
            0.03,
            0.01,
            &HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: sv,
                rho: -0.7,
            },
            512,
            16.0,
            true,
        )
    };
    let bs_ref_sv0 = black_scholes_price(100.0, 108.0, 0.2, 1.0, 0.03, 0.01, true);
    let h_sv = 2e-3;
    let fd_sv0 = (-3.0 * bs_ref_sv0 + 4.0 * cos_sv(h_sv) - cos_sv(2.0 * h_sv)) / (2.0 * h_sv);
    assert!(
        (rep_sv0.price.d[0] - fd_sv0).abs() < 0.08 * fd_sv0.abs().max(1.0),
        "dV/dsigma_v at sigma_v=0: AD={} vs COS-FD={fd_sv0}",
        rep_sv0.price.d[0]
    );

    let p_sr0 = Hhw3dAdiParams {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::from_value(105.0),
        expiry: Dual::from_value(1.5),
        v0: Dual::from_value(0.04),
        kappa_v: Dual::from_value(1.5),
        theta_v: Dual::from_value(0.04),
        eta_v: Dual::from_value(0.0),
        sigma_v: Dual::from_value(0.0),
        r0: Dual::from_value(0.03),
        a_r: Dual::from_value(0.0),
        sigma_r: Dual::<1>::variable(0.0, 0),
        r_for: Dual::from_value(0.01),
        rho_sv: Dual::from_value(0.0),
        rho_sr: Dual::from_value(0.5),
        rho_vr: Dual::from_value(0.0),
        is_call: true,
        nx: engine.nx,
        nv: engine.nv,
        nr: engine.nr,
        nt: engine.nt,
    };
    let rep_sr0 = engine.solve(&p_sr0).unwrap();
    assert_eq!(rep_sr0.grid_nodes, engine.nx * engine.nr);
    assert!(rep_sr0.price.d[0].is_finite() && rep_sr0.price.d[0].abs() > 1.0);
    // Exact Gaussian HHW at a_r=0, v0=theta_v=0.04, sigma_v=0:
    // var(sigma_r) = v0*T + sigma_r^2*T^3/3 + rho_sr*sqrt(v0)*sigma_r*T^2
    // d(var)/d(sigma_r)|_0 = rho_sr * sqrt(v0) * T^2 -> exact dV/d(sigma_r)|_0.
    let t_sr = 1.5_f64;
    let sd_sr0 = (0.04 * t_sr).sqrt();
    let dq_sr = (-0.01 * t_sr).exp();
    let dr_sr = (-0.03 * t_sr).exp();
    let d1_sr = ((100.0 * dq_sr) / (105.0 * dr_sr)).ln() / sd_sr0 + 0.5 * sd_sr0;
    let exact_dsr0 =
        100.0 * dq_sr * ql_math::norm_pdf(d1_sr) / (2.0 * sd_sr0) * (0.5 * 0.2 * t_sr * t_sr);
    assert!(
        (rep_sr0.price.d[0] - exact_dsr0).abs() < 0.03 * exact_dsr0.abs(),
        "dV/dsigma_r at sigma_r=0: AD={} vs exact={exact_dsr0}",
        rep_sr0.price.d[0]
    );

    // 3. price_and_ad_greeks in the Black-Scholes limit matches analytical BS Greeks.
    let bs_params = Hhw3dAdiParams {
        spot: 100.0,
        strike: 102.0,
        expiry: 1.0,
        v0: 0.04,
        kappa_v: 0.0,
        theta_v: 0.04,
        eta_v: 0.0,
        sigma_v: 0.0,
        r0: 0.04,
        a_r: 0.1,
        sigma_r: 0.0,
        r_for: 0.01,
        rho_sv: 0.0,
        rho_sr: 0.0,
        rho_vr: 0.0,
        is_call: true,
        nx: 81,
        nv: 21,
        nr: 5,
        nt: 40,
    };
    let bs_eng = Fd3dHestonHullWhiteEngine::new(81, 21, 5, 40).unwrap();
    let bs_g = bs_eng.price_and_ad_greeks(&bs_params).unwrap();
    let df_r = (-0.04_f64).exp();
    let df_q = (-0.01_f64).exp();
    let d1 = ((100.0 * df_q) / (102.0 * df_r)).ln() / 0.2 + 0.1;
    let d2 = d1 - 0.2;
    let bs_delta = df_q * ql_math::norm_cdf(d1);
    let bs_vega = 100.0 * df_q * ql_math::norm_pdf(d1);
    let bs_rho = 102.0 * df_r * ql_math::norm_cdf(d2);
    let bs_for_rho = -100.0 * df_q * ql_math::norm_cdf(d1);
    let bs_theta = -0.5 * 100.0 * df_q * ql_math::norm_pdf(d1) * 0.2
        - 0.04 * 102.0 * df_r * ql_math::norm_cdf(d2)
        + 0.01 * 100.0 * df_q * ql_math::norm_cdf(d1);
    assert!(
        (bs_g.delta - bs_delta).abs() < 1e-3,
        "BS delta: {} vs {bs_delta}",
        bs_g.delta
    );
    assert!(
        (bs_g.vega - bs_vega).abs() < 0.08,
        "BS vega: {} vs {bs_vega}",
        bs_g.vega
    );
    assert!(
        (bs_g.rho - bs_rho).abs() < 0.05,
        "BS rho: {} vs {bs_rho}",
        bs_g.rho
    );
    assert!(
        (bs_g.foreign_rho - bs_for_rho).abs() < 0.05,
        "BS foreign_rho: {} vs {bs_for_rho}",
        bs_g.foreign_rho
    );
    assert!(
        (bs_g.theta - bs_theta).abs() < 0.05,
        "BS theta: {} vs {bs_theta}",
        bs_g.theta
    );

    // 4. Tape rollback cleanliness on invalid/NaN inputs across Fd3dHestonHullWhiteEngine,
    //    try_price_hhw3d_adi, and price_hhw_european.
    let guard = TapeScope::guard_with_capacity(4096);
    let s_tv = TapeScope::with_active(|t| t.input(100.0));
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let snap = TapeScope::with_active(|t| t.len());
    let base_tv = Hhw3dAdiParams {
        spot: s_tv,
        strike: TapeVar::from_f64(100.0),
        expiry: TapeVar::from_f64(1.0),
        v0: TapeVar::from_f64(0.04),
        kappa_v: TapeVar::from_f64(1.5),
        theta_v: TapeVar::from_f64(0.04),
        eta_v: TapeVar::from_f64(0.3),
        sigma_v: TapeVar::from_f64(0.3),
        r0: r_tv,
        a_r: TapeVar::from_f64(0.1),
        sigma_r: TapeVar::from_f64(0.01),
        r_for: TapeVar::from_f64(0.0),
        rho_sv: TapeVar::from_f64(-0.5),
        rho_sr: TapeVar::from_f64(0.0),
        rho_vr: TapeVar::from_f64(0.0),
        is_call: true,
        nx: 21,
        nv: 9,
        nr: 7,
        nt: 10,
    };

    // Invalid NaN strike
    assert!(
        engine
            .solve(&Hhw3dAdiParams {
                strike: TapeVar::from_f64(f64::NAN),
                ..base_tv
            })
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Invalid non-PSD correlation
    assert_eq!(
        try_price_hhw3d_adi(&Hhw3dAdiParams {
            rho_sv: TapeVar::from_f64(1.0),
            rho_sr: TapeVar::from_f64(1.0),
            rho_vr: TapeVar::from_f64(-1.0),
            ..base_tv
        }),
        Err(PdeError::NonPsdCorrelation)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Invalid grid dimensions
    assert_eq!(
        try_price_hhw3d_adi(&Hhw3dAdiParams { nx: 2, ..base_tv }),
        Err(PdeError::InvalidGrid)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Invalid negative sigma_v
    assert!(
        engine
            .solve(&Hhw3dAdiParams {
                sigma_v: TapeVar::from_f64(-0.1),
                ..base_tv
            })
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Invalid price_hhw_european (NaN rate curve) rolls back tape cleanly.
    let dyn_tv = HhwDynamics {
        spot: s_tv,
        v0: TapeVar::from_f64(0.04),
        kappa: TapeVar::from_f64(1.5),
        theta: TapeVar::from_f64(0.04),
        vol_of_vol: TapeVar::from_f64(0.3),
        rate_reversion: TapeVar::from_f64(0.1),
        rate_vol: TapeVar::from_f64(0.01),
        rho_sv: TapeVar::from_f64(-0.5),
        rho_sr: TapeVar::from_f64(0.0),
        rho_vr: TapeVar::from_f64(0.0),
    };
    let bad_r = FlatForwardCurve::new(Date::EPOCH, TapeVar::from_f64(f64::NAN));
    let good_q = FlatForwardCurve::new(Date::EPOCH, TapeVar::from_f64(0.0));
    assert!(
        price_hhw_european(
            &dyn_tv,
            &HhwFdConfig {
                nx: 21,
                nv: 9,
                nr: 7,
                nt: 10,
                damping_steps: 2,
            },
            TapeVar::from_f64(100.0),
            1.0,
            true,
            &bad_r,
            &good_q,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn hhw3d_adi_adversarial_edge_invariants_and_boundaries() {
    let eng = Fd3dHestonHullWhiteEngine::default();

    // 1. Zero-variance deterministic limit: f64 vs Dual/price_and_ad_greeks primal invariance
    //    (strictly OTM/ITM succeeds with exact derivatives; ATM-forward kink rejects active AD).
    let otm_zero = Hhw3dAdiParams {
        spot: 100.0,
        strike: 140.0,
        expiry: 1.0,
        v0: 0.0,
        kappa_v: 1.5,
        theta_v: 0.0,
        eta_v: 0.0,
        sigma_v: 0.0,
        r0: 0.10,
        a_r: 0.1,
        sigma_r: 0.0,
        r_for: 0.0,
        rho_sv: 0.0,
        rho_sr: 0.0,
        rho_vr: 0.0,
        is_call: true,
        ..Default::default()
    };
    assert_eq!(eng.price_european(&otm_zero).unwrap(), 0.0);
    let g_otm = eng.price_and_ad_greeks(&otm_zero).unwrap();
    assert_eq!(g_otm.price, 0.0);
    assert_eq!(g_otm.delta, 0.0);
    assert_eq!(g_otm.dv0, 0.0);
    assert_eq!(g_otm.vol_of_vol_vega, 0.0);

    let itm_zero = Hhw3dAdiParams {
        strike: 90.0,
        ..otm_zero
    };
    let expected_itm = 100.0 - 90.0 * (-0.10_f64).exp();
    let g_itm = eng.price_and_ad_greeks(&itm_zero).unwrap();
    assert!((g_itm.price - expected_itm).abs() < 1e-13);
    assert!((g_itm.delta - 1.0).abs() < 1e-13);
    assert!((g_itm.rho - 90.0 * (-0.10_f64).exp()).abs() < 1e-12);
    assert_eq!(g_itm.dv0, 0.0);

    // Deterministic ATM-forward kink rejects active AD lanes cleanly.
    let atm_kink = Hhw3dAdiParams {
        strike: 100.0 * (0.10_f64).exp(),
        ..otm_zero
    };
    assert!(eng.price_and_ad_greeks(&atm_kink).is_err());

    // 2. Constant-variance BS limit with v0 != 0.04 and even nv/nr: primal Dual == f64!
    let even_eng = Fd3dHestonHullWhiteEngine::new(41, 20, 10, 20).unwrap();
    let bs_const = Hhw3dAdiParams {
        v0: 0.02,
        theta_v: 0.02,
        eta_v: 0.0,
        sigma_v: 0.0,
        sigma_r: 0.0,
        rho_sv: 0.0,
        rho_sr: 0.0,
        rho_vr: 0.0,
        nx: 41,
        nv: 20,
        nr: 10,
        nt: 20,
        ..Default::default()
    };
    let p_f64 = even_eng.price_european(&bs_const).unwrap();
    let g_even = even_eng.price_and_ad_greeks(&bs_const).unwrap();
    assert!(
        (g_even.price - p_f64).abs() < 1e-12,
        "even-grid BS primal mismatch: Dual={} vs f64={}",
        g_even.price,
        p_f64
    );
    // Active sigma_r lane on even nr = 10 matches f64 primally.
    let p_sr_even = Hhw3dAdiParams {
        spot: Dual::<1>::from_value(bs_const.spot),
        strike: Dual::from_value(bs_const.strike),
        expiry: Dual::from_value(bs_const.expiry),
        v0: Dual::from_value(bs_const.v0),
        kappa_v: Dual::from_value(bs_const.kappa_v),
        theta_v: Dual::from_value(bs_const.theta_v),
        eta_v: Dual::from_value(0.0),
        sigma_v: Dual::from_value(0.0),
        r0: Dual::from_value(bs_const.r0),
        a_r: Dual::from_value(bs_const.a_r),
        sigma_r: Dual::<1>::variable(0.0, 0),
        r_for: Dual::from_value(bs_const.r_for),
        rho_sv: Dual::from_value(0.0),
        rho_sr: Dual::from_value(0.0),
        rho_vr: Dual::from_value(0.0),
        is_call: true,
        nx: 41,
        nv: 20,
        nr: 10,
        nt: 20,
    };
    let p_sr_val = even_eng.price_european(&p_sr_even).unwrap().val;
    assert!((p_sr_val - p_f64).abs() < 1e-12);

    // 3. eta_v mismatch rejected; eta_v-only AD tangent routed cleanly.
    let mismatch_eta = Hhw3dAdiParams {
        eta_v: 0.6,
        sigma_v: 0.3,
        ..Default::default()
    };
    assert_eq!(
        eng.solve(&mismatch_eta),
        Err(PdeError::InvalidParameters("eta_v must match sigma_v"))
    );
    let eta_only_ad = Hhw3dAdiParams {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::from_value(105.0),
        expiry: Dual::from_value(1.0),
        v0: Dual::from_value(0.04),
        kappa_v: Dual::from_value(1.5),
        theta_v: Dual::from_value(0.04),
        eta_v: Dual::<1>::variable(0.3, 0),
        sigma_v: Dual::from_value(0.3),
        r0: Dual::from_value(0.02),
        a_r: Dual::from_value(0.1),
        sigma_r: Dual::from_value(0.01),
        r_for: Dual::from_value(0.0),
        rho_sv: Dual::from_value(-0.6),
        rho_sr: Dual::from_value(0.0),
        rho_vr: Dual::from_value(0.0),
        is_call: true,
        nx: 31,
        nv: 13,
        nr: 9,
        nt: 16,
    };
    let sig_only_ad = Hhw3dAdiParams {
        eta_v: Dual::from_value(0.3),
        sigma_v: Dual::<1>::variable(0.3, 0),
        ..eta_only_ad
    };
    let small_eng = Fd3dHestonHullWhiteEngine::new(31, 13, 9, 16).unwrap();
    let r_eta = small_eng.solve(&eta_only_ad).unwrap();
    let r_sig = small_eng.solve(&sig_only_ad).unwrap();
    assert!((r_eta.price.d[0] - r_sig.price.d[0]).abs() < 1e-14);

    // 4. Singular v0 = 0 Greek boundary with sigma_r > 0, rho_sr != 0 rejected cleanly.
    let sing_v0 = Hhw3dAdiParams {
        v0: 0.0,
        kappa_v: 0.0,
        theta_v: 0.0,
        eta_v: 0.0,
        sigma_v: 0.0,
        sigma_r: 0.05,
        rho_sr: 0.5,
        rho_sv: 0.0,
        rho_vr: 0.0,
        ..Default::default()
    };
    assert!(eng.price_and_ad_greeks(&sing_v0).is_err());

    // 5. expiry == 0 rejected by price_and_ad_greeks; unstable theta < 0.5 rejected;
    //    subnormal sigma_r = 1e-160 and expiry = 1e-308 stay finite; grid overflow rejected.
    assert!(
        eng.price_and_ad_greeks(&Hhw3dAdiParams {
            expiry: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    let unstable_eng = Fd3dHestonHullWhiteEngine {
        theta: 0.25,
        ..Default::default()
    };
    assert_eq!(
        unstable_eng.solve(&Hhw3dAdiParams::default()),
        Err(PdeError::InvalidParameters("theta"))
    );
    let tiny_sr = Hhw3dAdiParams {
        sigma_r: 1e-160,
        ..Default::default()
    };
    assert!(small_eng.price_european(&tiny_sr).unwrap().is_finite());
    let tiny_exp = Hhw3dAdiParams {
        expiry: 1e-308,
        ..Default::default()
    };
    assert!(small_eng.price_and_ad_greeks(&tiny_exp).is_ok());
    assert_eq!(
        Fd3dHestonHullWhiteEngine::new(usize::MAX, 21, 15, 30),
        Err(PdeError::InvalidGrid)
    );
    assert!(ql_pde::SinhGrid3D::new(5, 5, 5, 100.0, f64::NAN, 0.02).is_err());
    assert!(ql_pde::SinhGrid3D::new(5, 5, 5, 100.0, -0.01, 0.02).is_err());
}

#[test]
fn hhw_perfect_rate_variance_correlation_requires_matching_spot_loadings() {
    let p = Hhw3dAdiParams {
        rho_sv: 0.5,
        rho_sr: 0.500_000_001,
        rho_vr: 1.,
        ..Default::default()
    };
    assert_eq!(p.validate(), Err(PdeError::NonPsdCorrelation));
    let m = HhwDynamics {
        spot: p.spot,
        v0: p.v0,
        theta: p.theta_v,
        kappa: p.kappa_v,
        vol_of_vol: p.sigma_v,
        rate_reversion: p.a_r,
        rate_vol: p.sigma_r,
        rho_sv: p.rho_sv,
        rho_sr: p.rho_sr,
        rho_vr: p.rho_vr,
    };
    let flat = FlatForwardCurve::new(Date::EPOCH, 0.);
    assert_eq!(
        price_hhw_european(&m, &HhwFdConfig::default(), 100., 1., true, &flat, &flat),
        Err(PdeError::NonPsdCorrelation)
    );
}

#[test]
fn hhw_passive_zero_variance_allows_the_deterministic_atm_price() {
    let p = Hhw3dAdiParams {
        v0: 0.,
        theta_v: 0.,
        r0: 0.,
        r_for: 0.,
        sigma_r: 0.,
        ..Default::default()
    };
    let engine = Fd3dHestonHullWhiteEngine::new(21, 5, 5, 8).unwrap();
    assert_eq!(engine.price_european(&p).unwrap(), 0.);
    assert!(matches!(
        engine.price_and_ad_greeks(&p),
        Err(PdeError::InvalidParameters(_))
    ));
}

#[test]
fn hhw_expected_variance_keeps_small_initial_and_long_run_weights() {
    let e = Fd3dHestonHullWhiteEngine::new(21, 5, 5, 8).unwrap();
    for kappa in [0., 1e-16, 1e-12] {
        let p = Hhw3dAdiParams {
            v0: 1e-20,
            theta_v: 0.04,
            kappa_v: kappa,
            eta_v: 0.,
            sigma_v: 0.,
            sigma_r: 0.,
            r0: 0.,
            ..Default::default()
        };
        let report = e.solve(&p).unwrap();
        let expected = p.v0 + (p.theta_v - p.v0) * kappa * (0.5 - kappa / 6.);
        assert!((report.integrated_variance / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn terminal_hhw_diagnostics_do_not_square_unobserved_huge_volatility() {
    let report = try_price_hhw3d_adi(&Hhw3dAdiParams {
        sigma_r: 1e200,
        expiry: 0.,
        strike: 90.,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        (
            report.price,
            report.integrated_variance,
            report.rate_variance
        ),
        (10., 0., 0.)
    );
}

#[test]
fn rising_deterministic_variance_at_zero_has_a_finite_correlated_rate_greek() {
    // At v0=0 and kappa*theta>0, the 1/sqrt(v(t)) slope is integrable.
    // Independent Gaussian integral with t=u² and 20,000 midpoint panels.
    let p = Hhw3dAdiParams {
        v0: 0.,
        theta_v: 0.04,
        kappa_v: 1.5,
        eta_v: 0.,
        sigma_v: 0.,
        sigma_r: 0.05,
        a_r: 0.1,
        rho_sr: 0.5,
        rho_sv: 0.,
        rho_vr: 0.,
        r0: 0.03,
        nx: 81,
        nv: 17,
        nr: 17,
        nt: 40,
        ..Default::default()
    };
    let e = Fd3dHestonHullWhiteEngine::new(p.nx, p.nv, p.nr, p.nt).unwrap();
    let r = e.price_and_ad_greeks(&p).unwrap();
    assert!((r.price - 7.522_917_940_84).abs() < 0.01);
    assert!((r.dv0 - 79.473_279_45).abs() < 0.25, "{}", r.dv0);
    assert_eq!(r.vega, 0.);
    assert_eq!(r.price, e.price_european(&p).unwrap());
}
