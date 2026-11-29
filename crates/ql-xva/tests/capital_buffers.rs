use ql_xva::{CapitalBufferError, CapitalBufferSpec, try_evaluate_capital_buffers};

fn spec() -> CapitalBufferSpec {
    CapitalBufferSpec {
        cet1_capital: 7.0,
        tier1_capital: 8.0,
        total_capital: 10.0,
        risk_weighted_assets: 100.0,
        leverage_exposure: 250.0,
        distributable_earnings: 4.0,
        ..CapitalBufferSpec::default()
    }
}

#[test]
fn basel_ccob_quartiles_and_distribution_cap() {
    let report = try_evaluate_capital_buffers(&spec()).unwrap();
    assert_eq!(report.cet1_ratio, 0.07);
    assert_eq!(report.bank_specific_buffer, 0.025);
    assert_eq!(report.conservation_ratio, 0.4);
    assert!((report.maximum_distribution_ratio - 0.6).abs() < 1e-12);
    assert!((report.maximum_distribution - 2.4).abs() < 1e-12);
    assert!(!report.minimum_capital_breached);
}

#[test]
fn top_of_buffer_uses_fourth_quartile_at_boundary() {
    let mut s = spec();
    s.cet1_capital = 7.0;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.conservation_ratio, 0.4);
    s.cet1_capital = 7.0000001;
    assert_eq!(
        try_evaluate_capital_buffers(&s).unwrap().conservation_ratio,
        0.0
    );
}

#[test]
fn additional_buffers_shift_ranges_and_leverage_buffer() {
    let mut s = spec();
    s.cet1_capital = 7.5;
    s.countercyclical_buffer = 0.025;
    s.gsib_buffer = 0.02;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.bank_specific_buffer, 0.07);
    assert_eq!(r.leverage_buffer_requirement, 0.04);
    assert_eq!(r.conservation_ratio, 0.8);
    assert!((r.maximum_distribution_ratio - 0.2).abs() < 1e-12);
    assert!(r.leverage_buffer_breached);
}

#[test]
fn validates_denominators_buffers_and_inputs() {
    let mut s = spec();
    s.risk_weighted_assets = 0.0;
    assert_eq!(
        try_evaluate_capital_buffers(&s),
        Err(CapitalBufferError::ZeroDenominator("risk_weighted_assets"))
    );
    s.risk_weighted_assets = 100.0;
    s.countercyclical_buffer = 1.1;
    assert_eq!(
        try_evaluate_capital_buffers(&s),
        Err(CapitalBufferError::InvalidBuffer("countercyclical_buffer"))
    );
    s.countercyclical_buffer = 0.0;
    s.cet1_capital = -1.0;
    assert_eq!(
        try_evaluate_capital_buffers(&s),
        Err(CapitalBufferError::InvalidInput("cet1_capital"))
    );
}

#[test]
fn detects_minimum_shortfalls() {
    let mut s = spec();
    s.cet1_capital = 4.0;
    s.tier1_capital = 5.0;
    s.total_capital = 7.0;
    s.leverage_exposure = 300.0;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert!(r.minimum_capital_breached);
    assert!(r.cet1_buffer_breached);
    assert!(r.leverage_buffer_breached);
    assert_eq!(r.conservation_ratio, 1.0);
    assert_eq!(r.maximum_distribution_ratio, 0.0);
}
