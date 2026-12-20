use ql_benches::ComparisonRow;

pub fn assert_valid_row(row: &ComparisonRow) {
    assert!(!row.id.is_empty() && !row.description.is_empty(), "{row:?}");
    for timing in [row.baseline_median_ns, row.sota_median_ns, row.speedup] {
        assert!(timing.is_finite() && timing > 0.0, "{row:?}");
    }
    for iqr in [row.baseline_iqr_ns, row.sota_iqr_ns] {
        assert!(iqr.is_finite() && iqr >= 0.0, "{row:?}");
    }
    assert!(row.parity_ok && row.parity_tol.is_finite(), "{row:?}");
    for error in [row.max_abs_diff, row.parity_diff] {
        assert!((0.0..=row.parity_tol).contains(&error), "{row:?}");
    }
}
