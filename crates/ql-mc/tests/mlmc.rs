use ql_mc::{MlmcConfig, adaptive_mlmc, unbiased_rmlmc};

#[test]
fn adaptive_and_unbiased_estimators_are_finite() {
    let c = MlmcConfig {
        tolerance: 0.1,
        max_level: 3,
        min_samples: 8,
        seed: 7,
    };
    let r = adaptive_mlmc(&c, |level, seed| {
        (seed as f64 * 1e-9).sin() + level as f64 * 0.01
    })
    .unwrap();
    assert!(r.estimate.is_finite() && r.standard_error.is_finite());
    let u = unbiased_rmlmc(&c, |level, seed| {
        (seed as f64 * 1e-9).cos() + level as f64 * 0.01
    })
    .unwrap();
    assert!(u.estimate.is_finite());
}
