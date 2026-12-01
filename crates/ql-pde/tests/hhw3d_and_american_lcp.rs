use ql_pde::{
    Fd2dAmericanHestonLcpEngine, HestonPdeParams, Hhw3dAdiParams, PdeError,
    try_price_american_heston_lcp, try_price_hhw3d_adi,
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
