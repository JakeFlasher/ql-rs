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
    assert!(
        (report.group2a_soft_limit_excess_rwa - (1.5 * 12.5 - report.group2a_rwa)).abs() < 1e-12
    );
    assert_eq!(report.total_rwa, 4.5 * 12.5);
}

#[test]
fn group2a_sa_ccr_proxy_uses_sco60_parameters() {
    let report = try_evaluate_cryptoasset_exposures(&spec()).unwrap();
    let pfe = 0.32 * 10.0 * 0.5;
    let ead = 1.4 * (0.5 + pfe);
    assert!((report.group2a_pfe_add_on - pfe).abs() < 1e-12);
    assert!((report.group2a_ead - ead).abs() < 1e-12);
    assert!((report.group2a_rwa - ead).abs() < 1e-12);
    let mut option = spec();
    option.exposures[1].adjusted_notional *= 0.4;
    option.group2a_option_volatility = 0.7;
    let r = try_evaluate_cryptoasset_exposures(&option).unwrap();
    assert!((r.group2a_pfe_add_on - 0.4 * pfe).abs() < 1e-12);
}

#[test]
fn sco60_118_footnote_19_and_both_limits() {
    let mut s = spec();
    s.group2a_risk_weight = 10.;
    s.exposures[1].long_exposure = 20.;
    s.exposures[1].adjusted_notional = 0.;
    s.exposures[1].replacement_cost = 20. / 1.4;
    s.exposures[2].long_exposure = 80.;
    for tier1 in [
        10_000_f64.next_up(),
        10_000.,
        10_000_f64.next_down(),
        8500.,
        5000_f64.next_up(),
        5000.,
        5000_f64.next_down(),
        4000.,
    ] {
        s.tier1_capital = tier1;
        let r = try_evaluate_cryptoasset_exposures(&s).unwrap();
        let share = ((100. - 0.01 * tier1) / (0.01 * tier1)).clamp(0., 1.);
        assert_eq!(r.group2_soft_limit_breached, tier1 < 10_000.);
        assert_eq!(r.group2_hard_limit_breached, tier1 < 5000.);
        assert!((r.total_rwa - (1200. + 50. * share)).abs() < 1e-12);
        assert!((r.group2a_soft_limit_excess_rwa - 50. * share).abs() < 1e-12);
        if tier1 == 8500. {
            assert_eq!(r.group2a_soft_limit_excess, 15.);
            assert_eq!(r.total_rwa.round(), 1209.);
        }
    }
}

#[test]
fn sco60_split_group_2_lines_retain_the_cash_excess() {
    let mut s = spec();
    s.tier1_capital = 1e18;
    let mut line = s.exposures[1].clone();
    line.adjusted_notional = 0.;
    line.replacement_cost = 0.;
    line.long_exposure = 1.;
    for (limit, hard) in [(1e16, false), (2e16, true)] {
        for n in 1..=2 {
            for i in 0..=n {
                s.exposures = vec![line.clone(); n + 1];
                s.exposures[i].long_exposure = limit;
                let r = try_evaluate_cryptoasset_exposures(&s).unwrap();
                assert!(r.group2_soft_limit_breached);
                assert_eq!(r.group2_hard_limit_breached, hard);
                if !hard {
                    assert_eq!(r.group2a_soft_limit_excess, n as f64);
                    assert!((r.total_rwa - n as f64 * 12.5).abs() < 1e-13);
                }
            }
        }
    }
    // The limit applies across Group 2a and Group 2b.
    let mut b = line.clone();
    b.long_exposure = 1e16;
    b.group = CryptoassetGroup::Group2b;
    s.exposures = vec![b, line.clone(), line];
    let r = try_evaluate_cryptoasset_exposures(&s).unwrap();
    assert_eq!(r.group2a_soft_limit_excess, 2.);
    assert!(r.group2_soft_limit_breached);
}

#[test]
fn sco60_cash_thresholds_round_once_and_preserve_active_rates() {
    use ql_ad::Dual2;
    type D = Dual2<3>;
    let c = D::from_value;
    for limit in [0.35_f64, 0.70] {
        for gross in [limit.next_down(), limit, limit.next_up()] {
            let s = CryptoassetSpec {
                tier1_capital: D::variable(35., 0),
                group2_soft_limit: D::variable(0.01, 1),
                group2_hard_limit: D::variable(0.02, 2),
                exposures: vec![CryptoassetExposure {
                    group: CryptoassetGroup::Group2a,
                    long_exposure: c(gross),
                    short_exposure: c(0.),
                    adjusted_notional: c(0.),
                    replacement_cost: c(0.),
                    maturity_factor: c(1.),
                    hqla_eligible: false,
                }],
                ..Default::default()
            };
            let r = try_evaluate_cryptoasset_exposures(&s).unwrap();
            assert_eq!(r.group2_soft_limit_breached, gross > 0.35);
            assert_eq!(r.group2_hard_limit_breached, gross > 0.70);
            assert_eq!(r.group2_soft_limit.val, 0.35);
            assert_eq!(r.group2_hard_limit.val, 0.70);
            assert_eq!(r.group2_soft_limit.d1, [0.01, 35., 0.]);
            assert_eq!(r.group2_hard_limit.d1, [0.02, 0., 35.]);
            assert_eq!(r.group2_soft_limit.d2[0][1], 1.);
            assert_eq!(r.group2_hard_limit.d2[0][2], 1.);
        }
    }
    let mut custom = spec();
    custom.tier1_capital = 35.;
    custom.group2_soft_limit = 0.01_f64.next_up();
    custom.group2_hard_limit = 0.02_f64.next_down();
    let r = try_evaluate_cryptoasset_exposures(&custom).unwrap();
    assert_eq!(r.group2_soft_limit, 35. * custom.group2_soft_limit);
    assert_eq!(r.group2_hard_limit, 35. * custom.group2_hard_limit);
}

#[test]
fn sco60_interpolation_moves_between_actual_pre_cap_and_all_group_2b_rwa() {
    use ql_ad::Dual;
    let c = Dual::<3>::from_value;
    for gross in [0.5, 1., 1.5, 2., 2.5] {
        let s = CryptoassetSpec {
            tier1_capital: Dual::variable(100., 0),
            sa_ccr_alpha: c(1.),
            exposures: vec![CryptoassetExposure {
                group: CryptoassetGroup::Group2a,
                long_exposure: Dual::variable(gross, 1),
                short_exposure: c(0.),
                adjusted_notional: c(0.),
                replacement_cost: Dual::variable(30., 2),
                maturity_factor: c(1.),
                hqla_eligible: false,
            }],
            ..Default::default()
        };
        let r = try_evaluate_cryptoasset_exposures(&s).unwrap();
        let w = (gross - 1.).clamp(0., 1.);
        let diff = 12.5 * gross - 30.;
        let interior = gross > 1. && gross <= 2.;
        assert_eq!(r.total_rwa.val, 30. + diff * w);
        assert_eq!(r.group2a_soft_limit_excess_rwa.val, diff * w);
        assert_eq!(r.total_rwa.d[2], 1. - w);
        assert_eq!(
            r.total_rwa.d[1],
            12.5 * w + if interior { diff } else { 0. }
        );
        let dt = if interior { -0.01 * gross * diff } else { 0. };
        assert!((r.total_rwa.d[0] - dt).abs() < 1e-14);
    }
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
