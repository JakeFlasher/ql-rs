use nalgebra::DMatrix;
use ql_math::{
    MvnExpmAaaError, MvnQmcConfig, aaa_rational_approximation, expm_frechet1, expm_pade13,
    mvn_rectangle_cdf, mvt_rectangle_cdf, norm_cdf, student_t_cdf,
};

#[test]
fn normal_rectangle_and_student_t_domain_guards() {
    let corr = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    let p = mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &corr, &MvnQmcConfig::default()).unwrap();
    assert!((p - 0.4660649).abs() < 1e-6);
    assert!((student_t_cdf(0.0, 5.0).unwrap() - 0.5).abs() < 1e-8);
    assert!(matches!(
        student_t_cdf(0.0, 0.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    ));
    let t = mvt_rectangle_cdf(
        &[-1.0, -1.0],
        &[1.0, 1.0],
        &corr,
        7.0,
        &MvnQmcConfig::with_samples(2048),
    )
    .unwrap();
    assert!(t.is_finite() && (0.0..=1.0).contains(&t));
}

#[test]
fn expm_frechet_and_aaa_reproduce_scalar_values() {
    let a = DMatrix::from_row_slice(1, 1, &[1.0]);
    let e = expm_pade13(&a).unwrap();
    assert!((e[(0, 0)] - std::f64::consts::E).abs() < 1e-12);
    let (_, l) = expm_frechet1(&a, &DMatrix::from_element(1, 1, 1.0)).unwrap();
    assert!((l[(0, 0)] - std::f64::consts::E).abs() < 1e-8);
    let z = [-1.0, 0.0, 1.0];
    let f = [1.0, 0.0, 1.0];
    let r = aaa_rational_approximation(&z, &f, 1e-12, 2).unwrap();
    assert!((r.eval_f64(0.0)).abs() < 1e-12);
}

#[test]
fn mvn_3d_identity_rectangle_matches_independent_normal_product() {
    let eye3 = DMatrix::identity(3, 3);
    let p = mvn_rectangle_cdf(
        &[f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
        &[1.0, 1.0, 1.0],
        &eye3,
        &MvnQmcConfig::with_samples(65_536),
    )
    .unwrap();
    let expected = norm_cdf(1.0_f64).powi(3);
    assert!(
        (p - expected).abs() < 5e-3,
        "3D MVN (-inf, 1]^3 = {p}, expected {expected}"
    );
}
