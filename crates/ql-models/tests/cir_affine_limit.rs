use ql_ad::Dual2 as J;
use ql_curves::FlatForwardCurve;
use ql_models::{CirShortRateParams as Cir, ExtendedCirModel};
use ql_time::Date;

#[test]
fn nearly_static_cir_has_a_real_drift_and_zero_volatility_curvature() {
    // κτ=1e−7, but κθ∫B is not small: the deterministic CIR solution.
    let cir = Cir::new(0., 1e-14, 0.07, 0.);
    assert!((cir.a_factor(0., 1e7) - 0.9656054173841061).abs() < 3e-16);
    let at_origin = Cir::new(
        J::<2>::from_value(0.03),
        J::variable(0., 0),
        J::from_value(0.07),
        J::variable(0., 1),
    );
    let price = at_origin.discount_factor(2.);
    let p = (-0.06_f64).exp();
    assert_eq!(price.val, p);
    // ∂κP=−P(θ−x)τ²/2; ∂σσP=P x τ³/3.
    assert!((price.d1[0] + p * 0.08).abs() < 3e-16);
    assert!((price.d2[1][1] - p * 0.08).abs() < 3e-16);
    let curve = FlatForwardCurve::new(Date(0), J::from_value(0.041));
    let phi = ExtendedCirModel::from_cir(at_origin).shift_phi(&curve, 2.);
    assert!((phi.d2[1][1] - 0.12).abs() < 3e-16);
}

#[test]
fn only_the_requested_bond_terms_need_fit_the_public_rate_units() {
    let a = (-(-1.0_f64).exp()).exp();
    for tau in [1e-200, 1e200] {
        let k = 1. / tau;
        let cir = Cir::new(0., k, k, 0.);
        let (got, b) = cir.zcb_affine_coeffs(0., tau);
        // I alone underflows or overflows; κ=θ=1/τ gives exponent −e⁻¹.
        assert!((got - a).abs() < 4e-16);
        assert!((b / tau - (1. - (-1.0_f64).exp())).abs() < 3e-16);
    }
    let constant = Cir::new(0.04, 0., 0.07, 0.);
    assert_eq!(constant.zcb_affine_coeffs(0., 1e300), (1., 1e300));
    // The historic permissive negative-speed input is not a checked Cox law.
    let signed = Cir::new(0.035, -0.4, 0.06, -0.24);
    let (a, b) = signed.zcb_affine_coeffs(0., 2.);
    assert!((a - 1.0640728177481338).abs() < 7e-16);
    assert!((b - 2.898159002741789).abs() < 2e-15);
    assert_eq!(signed.zcb_affine_coeffs(3., 2.), (1., 0.));
}
