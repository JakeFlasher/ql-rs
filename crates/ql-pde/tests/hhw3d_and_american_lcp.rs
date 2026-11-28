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
