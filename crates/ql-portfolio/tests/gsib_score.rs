use ql_portfolio::{GsibIndicator, GsibScoreError, GsibScoreSpec, try_evaluate_gsib_score};

fn indicator(bank_amount: f64, sample_total: f64) -> GsibIndicator {
    GsibIndicator {
        bank_amount,
        sample_total,
        category_weight: 1.0,
    }
}

fn spec() -> GsibScoreSpec {
    GsibScoreSpec {
        size: vec![indicator(0.03, 1.0)],
        cross_jurisdictional_activity: vec![indicator(0.03, 1.0)],
        interconnectedness: vec![indicator(0.03, 1.0)],
        substitutability: vec![indicator(0.03, 1.0)],
        complexity: vec![indicator(0.03, 1.0)],
    }
}

#[test]
fn category_weights_and_cutoff_are_applied() {
    let report = try_evaluate_gsib_score(&spec()).unwrap();
    assert_eq!(report.category_scores_bps, [300.0; 5]);
    assert_eq!(report.overall_score_bps, 300.0);
    assert!(report.is_gsib);
    assert_eq!(report.bucket, Some(2));
}

#[test]
fn substitutability_cap_is_reported() {
    let mut s = spec();
    s.substitutability = vec![indicator(0.20, 1.0)];
    let report = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(report.category_scores_bps[3], 500.0);
    assert!(report.substitutability_capped);
}

#[test]
fn cutoff_boundary_is_first_bucket() {
    let mut s = spec();
    for category in [
        &mut s.size,
        &mut s.cross_jurisdictional_activity,
        &mut s.interconnectedness,
        &mut s.substitutability,
        &mut s.complexity,
    ] {
        *category = vec![indicator(0.013, 1.0)];
    }
    let report = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(report.overall_score_bps, 130.0);
    assert_eq!(report.bucket, Some(1));
}

#[test]
fn invalid_indicator_inputs_are_typed() {
    let mut s = spec();
    s.size[0].sample_total = 0.0;
    assert_eq!(
        try_evaluate_gsib_score(&s),
        Err(GsibScoreError::ZeroSampleTotal("size"))
    );
    s.size[0].sample_total = 1.0;
    s.complexity.clear();
    assert_eq!(
        try_evaluate_gsib_score(&s),
        Err(GsibScoreError::EmptyCategory)
    );
}
