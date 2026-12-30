use ql_ad::{Dual2, Real, TapeScope, TapeVar};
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
    for sign in [-1., 1.] {
        let near =
            model.ln_char_func_unit_forward(Complex::new(0., -1. + sign * 1e-10), spec.expiry);
        assert!(near.abs() < 1e-10, "{near:?}");
    }
    let report = try_price_qrh_spx(&spec).unwrap();
    assert!(report.option_price.val().is_finite());
    assert!(report.integrated_variance.val() >= 0.0);
    assert!(report.vix2_mean.val().is_finite());
    assert_eq!(report.factor_weights.len(), 2);
    assert_eq!(
        try_qrh_vix2_moments(&spec).unwrap(),
        (report.vix2_mean, report.vix2_variance)
    );
}

#[test]
fn log_return_cumulants_match_the_transform_and_its_frequency_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let m = QrhLiftedRiccati::new(&QrhLiftedRiccatiSpec::<D>::default()).unwrap();
    let log_mgf = |u| {
        m.ln_char_func_unit_forward(Complex::new(c(0.), -D::variable(u, 0)), c(1.))
            .re
    };
    let k = m.log_return_cumulants_8(c(1.));
    let zero = log_mgf(0.);
    assert!((zero.d1[0] - k[0].val).abs() < 1e-14);
    assert!((zero.d2[0][0] - k[1].val).abs() < 1e-14);
    let h = 1e-5;
    let slope = (log_mgf(1. + h).val - log_mgf(1. - h).val) / (2. * h);
    assert!((log_mgf(1.).d1[0] - slope).abs() < 1e-10);
    for u in [-0.5_f64, 0.5] {
        let series = k
            .iter()
            .enumerate()
            .rev()
            .fold(0., |acc, (i, v)| (acc + v.val) * u / (i + 1) as f64);
        assert!((log_mgf(u).val - series).abs() < 1e-14);
    }
}

#[test]
fn zero_variance_and_expiry_have_no_time_value() {
    let s = QrhLiftedRiccatiSpec {
        spot: 100.,
        strike: 100.,
        ..Default::default()
    };
    for (expiry, initial_variance) in [(0., 0.04), (1., 0.), (0., 0.)] {
        let v = try_price_qrh_spx(&QrhLiftedRiccatiSpec {
            expiry,
            initial_variance,
            ..s.clone()
        })
        .unwrap();
        assert_eq!(v.integrated_variance, 0.);
        assert_eq!(v.option_price, 0.);
        assert_eq!(v.implied_volatility, initial_variance.sqrt());
    }
    let v = try_price_qrh_spx(&QrhLiftedRiccatiSpec { expiry: 1e-18, ..s }).unwrap();
    assert!((v.implied_volatility - 0.2).abs() < 1e-14);
}

#[test]
fn factor_weights_are_invariant_to_a_change_of_units() {
    for w in [1e-200, 1., 1e308] {
        let s = QrhLiftedRiccatiSpec {
            factor_weights: vec![w, w],
            factor_mean_reversions: vec![1., 1.],
            ..Default::default()
        };
        let v = try_price_qrh_spx(&s).unwrap();
        assert_eq!(v.factor_weights, vec![0.5; 2]);
        let expected = 0.04 * (1. - (-1.0_f64).exp()) * 1.125;
        assert!((v.integrated_variance - expected).abs() < 1e-14);
    }
}

#[test]
fn zero_decay_and_roughness_keep_the_initial_volatility() {
    let c = Dual2::<1>::from_value;
    let s = QrhLiftedRiccatiSpec {
        eta: c(0.),
        factor_mean_reversions: vec![Dual2::variable(0., 0)],
        expiry: c(30.),
        ..Default::default()
    };
    let v = try_price_qrh_spx(&s).unwrap();
    assert_eq!(v.factor_mean_reversions[0].val, 0.);
    assert_eq!(v.implied_volatility.val, 0.2);
    // At zero decay, differentiate the integral of v0 * exp(-g*t).
    let variance = v.integrated_variance;
    assert_eq!(variance.val, 1.2);
    assert!((variance.d1[0] + 18.).abs() < 1e-13);
    assert!((variance.d2[0][0] - 360.).abs() < 1e-12);
}

#[test]
fn primal_contour_selection_does_not_record_qrh_trial_nodes() {
    let _guard = TapeScope::guard_with_hessian();
    let model = QrhLiftedRiccati::new(&QrhLiftedRiccatiSpec {
        eta: TapeScope::with_active(|g| g.input(0.5)),
        ..Default::default()
    })
    .unwrap();
    let before = TapeScope::with_active(|g| g.len());
    let value = model.primal_ln_char_func_unit_forward(Complex::new(0.1, -0.5), 1.);
    assert!(value.abs().is_finite());
    assert_eq!(TapeScope::with_active(|g| g.len()), before);
}

#[test]
fn invalid_moments_do_not_commit_partial_risk_to_the_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let eta = TapeScope::with_active(|g| g.input(1e308));
    let s = QrhLiftedRiccatiSpec::<TapeVar> {
        eta,
        ..Default::default()
    };
    let before = TapeScope::with_active(|g| g.len());
    assert!(try_price_qrh_spx(&s).is_err());
    assert!(try_qrh_vix2_moments(&s).is_err());
    assert_eq!(TapeScope::with_active(|g| g.len()), before);
}

#[test]
fn zero_expiry_integrated_variance_keeps_mean_reversion_curvature() {
    type D = Dual2<1>;
    let c = D::from_value;
    let spec = QrhLiftedRiccatiSpec {
        initial_variance: c(0.04),
        factor_weights: vec![c(0.25), c(0.75)],
        factor_mean_reversions: vec![c(0.5), c(2.5)],
        ..Default::default()
    };
    let m = QrhLiftedRiccati::new(&spec).unwrap();
    let v = m.integrated_variance(D::variable(0., 0));
    assert_eq!(v.val, 0.);
    assert!((v.d1[0] - 0.04).abs() < 1e-16);
    assert!((v.d2[0][0] + 0.08).abs() < 1e-16);
}

#[test]
fn vix_polynomial_accumulates_weighted_terms_before_rounding() {
    for (beta, gamma, mean) in [
        (vec![1e18, 1., -1e18], vec![], 0.04),
        (vec![f64::MAX; 2], vec![], f64::MAX * 0.08),
        (vec![], vec![f64::MAX; 2], f64::MAX * 0.0032),
    ] {
        let spec = QrhLiftedRiccatiSpec::<f64> {
            vix_beta: beta,
            vix_gamma: gamma,
            ..Default::default()
        };
        let (m, v) = try_qrh_vix2_moments(&spec).unwrap();
        assert!((m / mean - 1.).abs() < 1e-15);
        assert!((v / mean - 0.25).abs() < 1e-15);
    }
}

#[test]
fn fast_lifted_decay_retains_the_finite_integral_and_transform() {
    let spec = QrhLiftedRiccatiSpec::<f64> {
        initial_variance: 1.,
        factor_mean_reversions: vec![1e308],
        eta: 0.,
        expiry: 10.,
        ..Default::default()
    };
    let m = QrhLiftedRiccati::new(&spec).unwrap();
    // At this speed the exponential tail vanishes, so the integral is 1/g.
    let r = try_price_qrh_spx(&spec).unwrap();
    assert!((m.integrated_variance(10.) * 1e308 - 1.).abs() < 1e-14);
    assert!((r.integrated_variance * 1e308 - 1.).abs() < 1e-14);
    assert_eq!(m.riccati_cf(Complex::one(), 10.), Complex::zero());
}
