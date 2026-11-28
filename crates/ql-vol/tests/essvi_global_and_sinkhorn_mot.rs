use ql_vol::{
    GlobalEssviSpec, SinkhornMotSpec, calibrate_global_essvi, positive_smooth_min,
    solve_sinkhorn_mot,
};

#[test]
fn positive_min_and_global_suffix_are_interior() {
    let m = positive_smooth_min(2.0, 3.0, 16.0).unwrap();
    assert!(m > 0.0 && m < 2.0);
    let s = GlobalEssviSpec {
        expiries: vec![0.5, 1.0],
        theta: vec![0.04, 0.08],
        rho: vec![-0.4, -0.3],
        psi: vec![0.2, 0.25],
        smooth_order: 16.0,
    };
    let r = calibrate_global_essvi(&s).unwrap();
    assert_eq!(r.slices.len(), 2);
    assert!(r.suffix_bounds.iter().all(|x| *x > 0.0 && x.is_finite()));
}

#[test]
fn sinkhorn_matches_marginals_on_symmetric_fixture() {
    let s = SinkhornMotSpec {
        x: vec![-1.0, 1.0],
        y: vec![-1.0, 1.0],
        source: vec![0.5, 0.5],
        target: vec![0.5, 0.5],
        epsilon: 0.1,
        iterations: 100,
        gauge_penalty: 1e-8,
    };
    let r = solve_sinkhorn_mot(&s).unwrap();
    assert!(r.marginal_error < 1e-8);
    assert!(
        r.coupling
            .iter()
            .flatten()
            .all(|x| *x >= 0.0 && x.is_finite())
    );
}

#[test]
fn invalid_positive_min_is_rejected() {
    assert!(positive_smooth_min(0.0, 1.0, 16.0).is_err());
}
