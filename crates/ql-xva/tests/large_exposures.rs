use ql_xva::{
    LargeExposureError, LargeExposureLine, LargeExposureSpec, try_evaluate_large_exposures,
};

fn line(id: &str, exposure: f64, pre: f64, gsib: bool) -> LargeExposureLine {
    LargeExposureLine {
        counterparty_id: id.into(),
        exposure_value: exposure,
        pre_mitigation_exposure: pre,
        counterparty_is_gsib: gsib,
    }
}

#[test]
fn general_limit_and_large_exposure_threshold_are_reported() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        lines: vec![
            line("corp-a", 26.0, 30.0, false),
            line("corp-b", 9.0, 12.0, false),
        ],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    let a = &report.entries[0];
    let b = &report.entries[1];
    assert_eq!(a.applicable_limit_ratio, 0.25);
    assert!(a.limit_breached);
    assert_eq!(a.headroom, -1.0);
    assert!(a.requires_reporting);
    assert!(!b.is_large_exposure);
    assert!(b.requires_reporting); // pre-mitigation value crosses 10%.
    assert_eq!(report.largest_exposure_index, Some(0));
}

#[test]
fn gsib_to_gsib_limit_is_fifteen_percent() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        reporting_bank_is_gsib: true,
        lines: vec![line("gsib", 16.0, 16.0, true)],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    let entry = &report.entries[0];
    assert_eq!(entry.applicable_limit_ratio, 0.15);
    assert_eq!(entry.limit_amount, 15.0);
    assert!(entry.limit_breached);
}

#[test]
fn duplicate_connected_lines_preserve_first_order_and_aggregate() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        lines: vec![
            line("a", 4.0, 5.0, false),
            line("b", 7.0, 7.0, false),
            line("a", 6.0, 8.0, false),
        ],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    assert_eq!(report.entries.len(), 2);
    assert_eq!(report.entries[0].counterparty_id, "a");
    assert_eq!(report.entries[0].exposure_value, 10.0);
    assert_eq!(report.entries[0].pre_mitigation_exposure, 13.0);
}

#[test]
fn invalid_capital_ids_and_classification_are_typed() {
    let mut spec = LargeExposureSpec {
        tier1_capital: 0.0,
        lines: vec![line("a", 1.0, 1.0, false)],
        ..LargeExposureSpec::default()
    };
    assert_eq!(
        try_evaluate_large_exposures(&spec),
        Err(LargeExposureError::InvalidTier1Capital)
    );
    spec.tier1_capital = 100.0;
    spec.lines = vec![line("", 1.0, 1.0, false)];
    assert_eq!(
        try_evaluate_large_exposures(&spec),
        Err(LargeExposureError::EmptyCounterpartyId)
    );
    spec.lines = vec![line("a", 1.0, 1.0, false), line("a", 2.0, 2.0, true)];
    assert_eq!(
        try_evaluate_large_exposures(&spec),
        Err(LargeExposureError::InconsistentClassification)
    );
}

#[test]
fn gsib_counterparty_uses_general_limit_for_non_gsib_reporting_bank() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        reporting_bank_is_gsib: false,
        lines: vec![line("gsib", 20.0, 20.0, true)],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    assert_eq!(report.entries[0].applicable_limit_ratio, 0.25);
    assert!(!report.entries[0].limit_breached);
}
