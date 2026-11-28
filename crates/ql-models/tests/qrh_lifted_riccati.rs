use ql_ad::Real;
use ql_models::contour_and_certified_cos::ComplexUnitLogCharFunc;
use ql_models::*;

#[test]
#[allow(clippy::field_reassign_with_default)]
fn lifted_qrh_martingale_and_vix_moments_are_stable() {
    let mut spec = QrhLiftedRiccatiSpec::default();
    spec.factor_weights = vec![0.6, 0.4];
    spec.factor_mean_reversions = vec![0.7, 2.0];
    spec.spot = 100.0;
    spec.strike = 100.0;
    let model = QrhLiftedRiccati::new(&spec).unwrap();
    let cf = model.ln_char_func_unit_forward(Complex::new(0.0, -1.0), spec.expiry);
    assert!(cf.re.val().abs() < 1e-12 && cf.im.val().abs() < 1e-12);
    let report = try_price_qrh_spx(&spec).unwrap();
    assert!(report.option_price.val().is_finite());
    assert!(report.integrated_variance.val() >= 0.0);
    assert!(report.vix2_mean.val().is_finite());
    assert_eq!(report.factor_weights.len(), 2);
}
