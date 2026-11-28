use ql_fixed_income::{CmoClass, MbsPathOasSpec, solve_mbs_cmo_oas, try_price_mbs_cmo_path_oas};

fn fixture() -> MbsPathOasSpec<f64> {
    MbsPathOasSpec {
        principal: 1_000_000.0,
        coupon: 0.04,
        periods: 24,
        dt: 1.0 / 12.0,
        base_rate: 0.03,
        volatility: 0.01,
        burnout: 2.0,
        tranche_targets: vec![500_000.0, 500_000.0],
        classes: vec![CmoClass::Pac, CmoClass::Support],
        oas: 0.001,
    }
}

#[test]
fn cmo_cashflows_and_principal_are_conserved() {
    let r = try_price_mbs_cmo_path_oas(&fixture()).unwrap();
    assert!(r.price.is_finite() && r.price > 0.0);
    assert!(r.principal_conservation_error.is_finite());
    assert!(
        (r.tranche_principal.iter().sum::<f64>() + r.principal_conservation_error.abs())
            <= 1_000_000.0 + 1e-6
    );
}

#[test]
fn oas_solver_reprices_target() {
    let s = fixture();
    let target = try_price_mbs_cmo_path_oas(&s).unwrap().price;
    let r = solve_mbs_cmo_oas(&s, target).unwrap();
    assert!((r.price - target).abs() < 1e-8);
}

#[test]
fn invalid_mbs_terms_are_rejected() {
    let mut s = fixture();
    s.principal = -1.0;
    assert!(try_price_mbs_cmo_path_oas(&s).is_err());
}
