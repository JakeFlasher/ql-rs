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

#[test]
fn shifted_cir_preserves_the_market_curve_after_unshifted_bonds_underflow() {
    use ql_curves::YieldTermStructure;
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let model = ExtendedCirModel::new(10., 0.4, 10., 0.1);
    // 90-digit direct discount-ratio evaluation and noncentral chi-square
    // probabilities from the Poisson mixture of incomplete gamma functions.
    assert_eq!(model.base_cir().discount_factor(100.), 0.);
    assert_eq!(
        model.discount_factor(&curve, 100.),
        curve.discount_factor(100.)
    );
    let (a, b) = model.zcb_affine_coeffs(&curve, 100., 101.);
    assert!((a - 0.956_065_430_684_322).abs() < 4e-15);
    assert!((b - 0.823_075_621_710_324_3).abs() < 2e-15);
    let p = model.zcb_price(&curve, 100., 101., 0.03);
    assert!((p - 0.932_747_082_451_342_2).abs() < 4e-15);
    let c = model.zcb_call_put(&curve, 100., 101., 0.97, true);
    assert!((c - 0.005_408_600_280_769_635).abs() < 1e-14);
    let cp = model
        .coupon_bond_option(&curve, 100., &[101.], &[1.], 0.97, true)
        .unwrap();
    assert!((c - cp).abs() < 1e-15);
    let x = J::<1>::from_value;
    let r = J::variable(0.03, 0);
    let shifted = ExtendedCirModel::new(x(1000.), x(0.3), x(1000.), x(0.));
    let p = shifted.zcb_price(&FlatForwardCurve::new(Date(0), r), 1., 2., r);
    let df = (-0.03f64).exp();
    assert!(
        (p.val - df).abs() < 1e-15
            && (p.d1[0] + df).abs() < 1e-15
            && (p.d2[0][0] - df).abs() < 2e-15
    );
}

#[test]
fn cir_vanishing_carry_preserves_deterministic_payoffs_and_greeks() {
    let c = J::<1>::from_value;
    let r = J::variable(1e-18, 0);
    let model = Cir::new(r, c(0.3), r, c(0.));
    let curve = FlatForwardCurve::new(Date(0), r);
    let shifted = ExtendedCirModel::new(c(0.04), c(0.3), c(0.04), c(0.));
    for put in [
        model.zcb_call_put(1., 2., c(1.), false),
        model
            .coupon_bond_option(1., &[2.], &[c(1.)], c(1.), false)
            .unwrap(),
        shifted.zcb_call_put(&curve, 1., 2., c(1.), false),
        shifted
            .coupon_bond_option(&curve, 1., &[2.], &[c(1.)], c(1.), false)
            .unwrap(),
    ] {
        // exp(-r) - exp(-2r)
        assert!((put.val / 1e-18 - 1.).abs() < 1e-14);
        assert!((put.d1[0] - 1.).abs() < 1e-14 && (put.d2[0][0] + 3.).abs() < 1e-14);
    }
    let k = c(0.8e-18);
    let cap = model.caplet_floorlet(1., 2., 1., k, c(1.), true);
    let sw = model
        .swaption_jamshidian(1., &[2., 3.], &[], k, true)
        .unwrap();
    assert!((cap.val / 2e-19 - 1.).abs() < 1e-14);
    assert!((sw.val / 4e-19 - 1.).abs() < 1e-14);
    assert!((sw.d1[0] - 2.).abs() < 1e-14 && (sw.d2[0][0] + 8.).abs() < 1e-14);
    let absorbing = Cir::new(0., 0., 0., 1e-310);
    assert_eq!(absorbing.zcb_call_put(1., 2., 0.9, true), 1. - 0.9);
}

#[test]
fn shifted_cir_split_coupon_replicates_the_single_bond_even_with_large_log_a() {
    let c = J::<1>::from_value;
    let x = J::variable(1000., 0);
    let p = ExtendedCirModel::new(x, c(0.3), x, c(0.1));
    let curve = FlatForwardCurve::new(Date(0), c(0.03));
    let value = |times: &[f64], call| {
        p.coupon_bond_option(&curve, 1., times, &[c(0.25), c(0.75)], c(0.97), call)
            .unwrap()
    };
    let unit = p.zcb_call_put(&curve, 1., 2., c(0.97), true);
    let split = value(&[2., 2.], true);
    assert!((unit.val - split.val).abs() < 2e-13);
    assert!((unit.d1[0] - split.d1[0]).abs() < 5e-14);
    assert!((unit.d2[0][0] - split.d2[0][0]).abs() < 1e-13);
    let net = value(&[1.5, 2.], true) - value(&[1.5, 2.], false);
    let expected = 0.25 * (-0.045f64).exp() + 0.75 * (-0.06f64).exp() - 0.97 * (-0.03f64).exp();
    assert!((net.val - expected).abs() < 5e-13);
    assert!(net.d1[0].abs() < 2e-13 && net.d2[0][0].abs() < 2e-13);
}
