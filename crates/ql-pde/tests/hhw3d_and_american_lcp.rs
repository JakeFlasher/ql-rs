use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_models::HestonParams;
use ql_pde::{
    Fd2dAmericanHestonLcpEngine, Fd2dHestonEngine, Fd3dHestonHullWhiteEngine, HestonPdeParams,
    Hhw3dAdiParams, PdeError, TrBdf2Stepper, TridiagOp1D, try_price_american_heston_lcp,
    try_price_hhw3d_adi,
};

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
    let mut u = orig;

    // Singular pivot at Stage 2: (1 - beta_dt * diag[0]) == 0 => division by zero -> non-finite output!
    let beta = (1.0 - stepper.alpha) / (2.0 - stepper.alpha);
    let mut singular_op = TridiagOp1D::<TapeVar<f64>>::new(2);
    singular_op.diag[0] = TapeVar::from_f64(1.0 / beta);
    singular_op.diag[1] = TapeVar::from_f64(-1.0);
    let snap = TapeScope::with_active(|tape| tape.len());
    let err = stepper.step_1d(&mut u, dt, &singular_op).unwrap_err();
    assert!(matches!(err, PdeError::SolverFailed(_)));
    assert_eq!(u, orig, "u must not be mutated on Err");
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);

    let err_with = stepper
        .step_1d_with(&mut u, 0.0, dt, |_t, op| {
            op.diag[0] = TapeVar::from_f64(1.0 / beta);
            op.diag[1] = TapeVar::from_f64(-1.0);
        })
        .unwrap_err();
    assert!(matches!(err_with, PdeError::SolverFailed(_)));
    assert_eq!(u, orig, "u must not be mutated on Err");
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);

    // Non-finite input state rejected before stepping.
    let mut bad_u = [TapeVar::from_f64(f64::NAN), u1];
    assert!(stepper.step_1d(&mut bad_u, dt, &singular_op).is_err());
    assert_eq!(TapeScope::with_active(|tape| tape.len()), snap);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}
