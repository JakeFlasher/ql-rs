use ql_xva::{
    LcrHqlaSpec, LcrSpec, LiquidityRatioError, NsfrBucket, NsfrSpec, try_evaluate_lcr,
    try_evaluate_nsfr,
};

#[test]
fn lcr_applies_haircuts_and_both_caps() {
    let report = try_evaluate_lcr(&LcrSpec {
        hqla: LcrHqlaSpec::basel(100.0, 100.0, 100.0),
        gross_outflows: 100.0,
        contractual_inflows: 90.0,
        level2_cap: 0.40,
        level2b_cap: 0.15,
        floor: 1.0,
    })
    .unwrap();
    assert_eq!(report.adjusted_level1, 100.0);
    assert_eq!(report.adjusted_level2a, 85.0);
    assert_eq!(report.adjusted_level2b, 50.0);
    assert!(report.capped_level2a + report.capped_level2b <= 100.0 * 2.0 / 3.0 + 1e-12);
    assert!(report.capped_level2b <= 0.15 / 0.85 * (100.0 + 85.0) + 1e-12);
    assert_eq!(report.eligible_inflows, 75.0);
    assert_eq!(report.net_cash_outflows, 25.0);
    assert!(report.ratio >= 1.0);
}

#[test]
fn lcr_rejects_bad_inputs_and_flags_floor() {
    let mut s = LcrSpec::basel(LcrHqlaSpec::basel(10.0, 0.0, 0.0), 100.0, 0.0);
    s.floor = 2.0;
    let r = try_evaluate_lcr(&s).unwrap();
    assert!(r.floor_breached);
    s.hqla.level2a_haircut = 1.1;
    assert_eq!(
        try_evaluate_lcr(&s),
        Err(LiquidityRatioError::InvalidFactor("level2a_haircut"))
    );
    s.hqla.level2a_haircut = 0.15;
    s.level2_cap = 1.0;
    assert_eq!(
        try_evaluate_lcr(&s),
        Err(LiquidityRatioError::InvalidCap("level2_cap"))
    );
}

#[test]
fn nsfr_aggregates_explicit_factors_and_checks_floor() {
    let r = try_evaluate_nsfr(&NsfrSpec {
        available_stable_funding: vec![
            NsfrBucket {
                amount: 50.0,
                factor: 1.0,
            },
            NsfrBucket {
                amount: 100.0,
                factor: 0.5,
            },
        ],
        required_stable_funding: vec![
            NsfrBucket {
                amount: 100.0,
                factor: 1.0,
            },
            NsfrBucket {
                amount: 100.0,
                factor: 0.5,
            },
        ],
        floor: 1.0,
    })
    .unwrap();
    assert_eq!(r.available_stable_funding, 100.0);
    assert_eq!(r.required_stable_funding, 150.0);
    assert!((r.ratio - 2.0 / 3.0).abs() < 1e-14);
    assert!(r.floor_breached);
}

#[test]
fn nsfr_rejects_negative_amount_and_invalid_factor() {
    let mut s = NsfrSpec {
        available_stable_funding: vec![NsfrBucket {
            amount: -1.0,
            factor: 1.0,
        }],
        required_stable_funding: vec![NsfrBucket {
            amount: 1.0,
            factor: 1.0,
        }],
        floor: 1.0,
    };
    assert_eq!(
        try_evaluate_nsfr(&s),
        Err(LiquidityRatioError::Negative("ASF bucket"))
    );
    s.available_stable_funding[0].amount = 1.0;
    s.available_stable_funding[0].factor = 1.2;
    assert_eq!(
        try_evaluate_nsfr(&s),
        Err(LiquidityRatioError::InvalidFactor("ASF bucket"))
    );
}

#[test]
fn rejects_overflowing_finite_inputs_in_outputs() {
    let huge = try_evaluate_lcr(&LcrSpec::basel(
        LcrHqlaSpec::basel(f64::MAX, f64::MAX, 0.0),
        100.0,
        0.0,
    ));
    assert_eq!(huge, Err(LiquidityRatioError::NonFinite("LCR result")));
}
