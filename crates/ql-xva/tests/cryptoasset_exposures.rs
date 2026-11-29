use ql_xva::{
    CryptoassetError, CryptoassetExposure, CryptoassetGroup, CryptoassetSpec,
    try_evaluate_cryptoasset_exposures,
};

fn spec() -> CryptoassetSpec {
    CryptoassetSpec {
        tier1_capital: 100.0,
        exposures: vec![
            CryptoassetExposure {
                group: CryptoassetGroup::Group1a,
                long_exposure: 12.0,
                short_exposure: 0.0,
                adjusted_notional: 0.0,
                replacement_cost: 0.0,
                maturity_factor: 1.0,
                hqla_eligible: true,
            },
            CryptoassetExposure {
                group: CryptoassetGroup::Group2a,
                long_exposure: 1.5,
                short_exposure: 0.0,
                adjusted_notional: 10.0,
                replacement_cost: 0.5,
                maturity_factor: 0.5,
                hqla_eligible: false,
            },
            CryptoassetExposure {
                group: CryptoassetGroup::Group2b,
                long_exposure: 3.0,
                short_exposure: 1.0,
                adjusted_notional: 0.0,
                replacement_cost: 0.0,
                maturity_factor: 1.0,
                hqla_eligible: false,
            },
        ],
        ..CryptoassetSpec::default()
    }
}

#[test]
fn group2b_uses_greater_gross_side_at_1250_percent() {
    let report = try_evaluate_cryptoasset_exposures(&spec()).unwrap();
    assert_eq!(report.group2b_exposure, 3.0);
    assert_eq!(report.group2b_rwa, 37.5);
    assert_eq!(report.group2a_soft_limit_excess, 1.5);
    assert!((report.group2a_soft_limit_excess_rwa - 17.25).abs() < 1e-12);
}

#[test]
fn group2a_sa_ccr_proxy_uses_sco60_parameters() {
    let report = try_evaluate_cryptoasset_exposures(&spec()).unwrap();
    let pfe = 0.32 * 1.20 * 10.0 * 0.5;
    let ead = 1.4 * (0.5 + pfe);
    assert!((report.group2a_pfe_add_on - pfe).abs() < 1e-12);
    assert!((report.group2a_ead - ead).abs() < 1e-12);
    assert!((report.group2a_rwa - ead).abs() < 1e-12);
}

#[test]
fn limits_and_hqla_treatment_are_reported() {
    let report = try_evaluate_cryptoasset_exposures(&spec()).unwrap();
    assert_eq!(report.group1a_hqla_value, 12.0);
    let mut short = spec();
    short.exposures[0].short_exposure = 20.0;
    let short_report = try_evaluate_cryptoasset_exposures(&short).unwrap();
    assert_eq!(short_report.group1a_hqla_value, 12.0);
    assert!(report.group2_soft_limit_breached);
    assert!(report.group2_hard_limit_breached);
    assert_eq!(report.group1_non_hqla_value, 0.0);
}

#[test]
fn group1b_and_group2_are_not_hqla() {
    let mut s = spec();
    s.exposures.push(CryptoassetExposure {
        group: CryptoassetGroup::Group1b,
        long_exposure: 2.0,
        short_exposure: 0.0,
        adjusted_notional: 0.0,
        replacement_cost: 0.0,
        maturity_factor: 1.0,
        hqla_eligible: true,
    });
    let report = try_evaluate_cryptoasset_exposures(&s).unwrap();
    assert_eq!(report.group1_non_hqla_value, 2.0);
    assert_eq!(report.group1a_hqla_value, 12.0);
}

#[test]
fn rejects_invalid_limits_and_maturity() {
    let mut s = spec();
    s.group2_soft_limit = 0.03;
    s.group2_hard_limit = 0.02;
    assert_eq!(
        try_evaluate_cryptoasset_exposures(&s),
        Err(CryptoassetError::InvalidLimits)
    );
    s.group2_soft_limit = 0.01;
    s.group2_hard_limit = 0.02;
    s.exposures[1].maturity_factor = 1.1;
    assert_eq!(
        try_evaluate_cryptoasset_exposures(&s),
        Err(CryptoassetError::InvalidParameter("maturity_factor"))
    );
}
