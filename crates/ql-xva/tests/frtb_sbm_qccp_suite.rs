use ql_ad::{Dual2, Real};
use ql_xva::*;

fn bucket<T: ql_ad::Real>(class: FrtbSbmRiskClassV17, id: u32, d: Vec<T>) -> FrtbSbmBucketV17<T> {
    let n = d.len();
    FrtbSbmBucketV17 {
        risk_class: class,
        bucket_id: id,
        delta_sensitivities: d,
        delta_risk_weights: vec![1.0; n],
        vega_sensitivities: vec![],
        vega_risk_weights: vec![],
        curvature_up_pnl: vec![T::zero(); n],
        curvature_down_pnl: vec![T::zero(); n],
        curvature_shock_weights: vec![0.0; n],
        intra_bucket_corr: {
            let mut c = vec![T::zero(); n * n];
            for i in 0..n {
                c[i * n + i] = T::one();
            }
            c
        },
    }
}
fn spec<T: ql_ad::Real>(
    buckets: Vec<FrtbSbmBucketV17<T>>,
    inter_bucket_corr: Vec<FrtbSbmInterBucketCorrelationV17<T>>,
) -> FrtbSbmSpecV17<T> {
    FrtbSbmSpecV17 {
        profile: FrtbSbmRegulatoryProfileV17::BaselMar21,
        buckets,
        inter_bucket_corr,
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    }
}

#[test]
fn scenarios_and_rrao() {
    assert_eq!(
        scenario_correlation_v17(0.5, FrtbSbmScenarioV17::Low),
        0.375
    );
    assert_eq!(scenario_correlation_v17(0.8, FrtbSbmScenarioV17::High), 1.0);
    let s = spec(
        vec![bucket(FrtbSbmRiskClassV17::Girr, 1, vec![2.0])],
        vec![],
    );
    let mut s = s;
    s.exotic_residual_notionals = vec![100.0];
    s.other_residual_notionals = vec![100.0];
    let r = try_compute_frtb_sbm_v17(&s).unwrap();
    assert!((r.charge - 2.0).abs() < 1e-12);
    assert_eq!(r.rrao.total, 1.1);
}
#[test]
fn qccp_formula_and_mixed_accounts() {
    let q = QccpSpecV17 {
        profile: QccpRegulatoryProfileV17::BaselCre54,
        accounts: vec![
            QccpAccountEadV17 {
                account_id: "h".into(),
                member_id: "m".into(),
                identity: QccpSubAccountIdentityV17::House,
                ead: 100.0,
                client_protection: None,
            },
            QccpAccountEadV17 {
                account_id: "c".into(),
                member_id: "m".into(),
                identity: QccpSubAccountIdentityV17::Client,
                ead: 100.0,
                client_protection: Some(QccpClientProtectionV17::Unprotected),
            },
        ],
        default_funds: vec![QccpDefaultFundV17 {
            member_id: "m".into(),
            member_prefunded: 10.0,
            ccp_own_prefunded: 20.0,
        }],
        non_qccp_cap: None,
    };
    let r = try_compute_qccp_v17(&q).unwrap();
    assert!((r.k_ccp - 3.2).abs() < 1e-12);
    assert_eq!(r.members[0].trade_exposure_risk_weight.val(), 0.02);
    assert_eq!(r.members[1].trade_exposure_risk_weight.val(), 0.04);
    assert!((r.total_default_fund_capital.val() - 1.0666666666666667).abs() < 1e-12);
}
#[test]
fn dual2_seed_invariant_and_corr_derivative() {
    let x = Dual2::<2>::variable(2.0, 0);
    let y = Dual2::<2>::variable(3.0, 1);
    let b1 = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![x]);
    let b2 = bucket(FrtbSbmRiskClassV17::Girr, 2, vec![y]);
    let s = spec(
        vec![b1, b2],
        vec![FrtbSbmInterBucketCorrelationV17 {
            risk_class: FrtbSbmRiskClassV17::Girr,
            left_bucket: 1,
            right_bucket: 2,
            rho: Dual2::variable(0.5, 0),
        }],
    );
    let r = try_compute_frtb_sbm_v17(&s).unwrap();
    assert!(r.charge.val().is_finite());
    assert!(r.charge.d1.iter().all(|x| x.is_finite()));
}
#[test]
fn reject_reversed_duplicate_and_bad_matrix() {
    let b1 = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![1.0]);
    let b2 = bucket(FrtbSbmRiskClassV17::Girr, 2, vec![1.0]);
    let s = spec(
        vec![b1.clone(), b2.clone()],
        vec![
            FrtbSbmInterBucketCorrelationV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.5,
            },
            FrtbSbmInterBucketCorrelationV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
                left_bucket: 2,
                right_bucket: 1,
                rho: 0.5,
            },
        ],
    );
    assert!(matches!(
        try_compute_frtb_sbm_v17(&s),
        Err(FrtbSbmQccpErrorV17::InvalidCorrelation(_))
    ));
    let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![1.0, 1.0]);
    b.intra_bucket_corr = vec![1.0, 2.0, 2.0, 1.0];
    assert!(matches!(
        try_compute_frtb_sbm_v17(&spec(vec![b], vec![])),
        Err(FrtbSbmQccpErrorV17::InvalidCorrelation(_))
    ));
}
#[test]
fn quadratic_dual2_derivatives_match_high_branch() {
    let x = Dual2::<2>::variable(1.0, 0);
    let y = Dual2::<2>::variable(2.0, 1);
    let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![x, y]);
    b.intra_bucket_corr = vec![
        Dual2::from_value(1.0),
        Dual2::from_value(0.8),
        Dual2::from_value(0.8),
        Dual2::from_value(1.0),
    ];
    let r = try_compute_frtb_sbm_v17(&spec(vec![b], vec![])).unwrap();
    assert!((r.high.delta.val - 3.0).abs() < 1e-12);
    assert!((r.high.delta.d1[0] - 1.0).abs() < 1e-12);
    assert!((r.high.delta.d1[1] - 1.0).abs() < 1e-12);
}
#[test]
fn correlation_lane_hessian_matches_formula() {
    let x = Dual2::<3>::variable(2.0, 0);
    let y = Dual2::<3>::variable(3.0, 1);
    let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![x, y]);
    b.intra_bucket_corr = vec![
        Dual2::from_value(1.0),
        Dual2::variable(0.2, 2),
        Dual2::variable(0.2, 2),
        Dual2::from_value(1.0),
    ];
    let r = try_compute_frtb_sbm_v17(&spec(vec![b], vec![])).unwrap();
    let q = 15.4;
    let z = q.sqrt();
    let dx = (2.0 + 0.2 * 3.0) / z;
    let dy = (3.0 + 0.2 * 2.0) / z;
    let dc = (2.0 * 3.0) / z;
    assert!((r.medium.delta.val - z).abs() < 1e-12);
    assert!((r.medium.delta.d1[0] - dx).abs() < 1e-12);
    assert!((r.medium.delta.d1[1] - dy).abs() < 1e-12);
    assert!((r.medium.delta.d1[2] - dc).abs() < 1e-12);
    let hxy = (2.0 * 0.2) / (2.0 * z)
        - (2.0 * 2.0 + 2.0 * 0.2 * 3.0) * (2.0 * 3.0 + 2.0 * 0.2 * 2.0) / (4.0 * z.powi(3));
    assert!(
        (r.medium.delta.d2[0][1] - hxy).abs() < 1e-10,
        "{:?}",
        r.medium.delta.d2
    );
}
#[test]
fn curvature_signs_positive_part_and_psi() {
    let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![1.0, 1.0]);
    b.curvature_shock_weights = vec![2.0, 2.0];
    b.curvature_up_pnl = vec![0.0, 0.0];
    b.curvature_down_pnl = vec![0.0, 4.0];
    b.intra_bucket_corr = vec![1.0, 0.5, 0.5, 1.0];
    let r = try_compute_frtb_sbm_v17(&spec(vec![b], vec![])).unwrap();
    assert!((r.medium.curvature - ((4.0 + 4.0 + 2.0 * 0.25 * 4.0).sqrt())).abs() < 1e-12);
}

#[test]
fn qccp_subnormal_inv_b3_dual2_hessian_and_tiny_scale_sbm_root() {
    use ql_ad::{TapeScope, TapeVar};

    // 1. Subnormal inv_b3 at 1.23456789e107 must fall back to num/den and preserve exact Dual2 Hessian.
    let v = 1.23456789e107_f64;
    let q = QccpSpecV17 {
        profile: QccpRegulatoryProfileV17::BaselCre54,
        accounts: vec![QccpAccountEadV17 {
            account_id: "h".into(),
            member_id: "m".into(),
            identity: QccpSubAccountIdentityV17::House,
            ead: Dual2::<1>::from_f64(v),
            client_protection: None,
        }],
        default_funds: vec![QccpDefaultFundV17 {
            member_id: "m".into(),
            member_prefunded: Dual2::variable(v, 0),
            ccp_own_prefunded: Dual2::from_f64(v),
        }],
        non_qccp_cap: None,
    };
    let r = try_compute_qccp_v17(&q).unwrap();
    // f(x) = (0.016 * v) * x / (v + x) => f''(v) = -2 * 0.016 * v^2 / (2v)^3 = -0.004 / v.
    let exact_d2 = -0.004 / v;
    let got_d2 = r.members[0].default_fund_capital.d2[0][0];
    assert!(
        ((got_d2 - exact_d2) / exact_d2).abs() < 1e-12,
        "got_d2={got_d2:e} exact_d2={exact_d2:e}"
    );

    // 2. Tiny sensitivities (<= 1e-155) must not overflow Dual2 derivatives in mixed_root.
    let s0 = 1e-160_f64;
    let s1 = 2e-160_f64;
    let x = Dual2::<2>::variable(s0, 0);
    let y = Dual2::<2>::variable(s1, 1);
    let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![x, y]);
    b.intra_bucket_corr = vec![
        Dual2::from_f64(1.0),
        Dual2::from_f64(0.2),
        Dual2::from_f64(0.2),
        Dual2::from_f64(1.0),
    ];
    let r_tiny = try_compute_frtb_sbm_v17(&spec(vec![b], vec![])).unwrap();
    assert!(r_tiny.medium.delta.all_lanes_finite());
    let q_hat = 1.0_f64 + 4.0 + 2.0 * 0.2 * 2.0; // 5.8
    let z_hat = q_hat.sqrt();
    let expected_d1_0 = (1.0 + 0.2 * 2.0) / z_hat;
    let expected_d2_00 = (1.0 - expected_d1_0 * expected_d1_0) / (z_hat * s0);
    assert!((r_tiny.medium.delta.d1[0] - expected_d1_0).abs() < 1e-12);
    assert!(
        ((r_tiny.medium.delta.d2[0][0] - expected_d2_00) / expected_d2_00).abs() < 1e-12,
        "got={} expected={}",
        r_tiny.medium.delta.d2[0][0],
        expected_d2_00
    );

    // 3. TapeScope rollback on Err for SBM, QCCP, combined SBM+QCCP, DRC, and SA complete.
    let _guard = TapeScope::guard();
    let tv_max = TapeScope::with_active(|t| t.input(f64::MAX));
    let mut bad_sbm = spec(
        vec![bucket(FrtbSbmRiskClassV17::Girr, 1, vec![tv_max, tv_max])],
        vec![],
    );
    bad_sbm.buckets[0].delta_risk_weights = vec![10.0, 10.0];
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sbm_v17(&bad_sbm).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let bad_qccp = QccpSpecV17 {
        profile: QccpRegulatoryProfileV17::BaselCre54,
        accounts: vec![QccpAccountEadV17 {
            account_id: "h".into(),
            member_id: "m".into(),
            identity: QccpSubAccountIdentityV17::House,
            ead: tv_max,
            client_protection: None,
        }],
        default_funds: vec![QccpDefaultFundV17 {
            member_id: "m".into(),
            member_prefunded: tv_max,
            ccp_own_prefunded: tv_max,
        }],
        non_qccp_cap: None,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_qccp_v17(&bad_qccp).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let ok_sbm = spec(
        vec![bucket(
            FrtbSbmRiskClassV17::Girr,
            1,
            vec![TapeVar::from_f64(10.0)],
        )],
        vec![],
    );
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sbm_qccp_v17(&ok_sbm, Some(&bad_qccp)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let bad_drc = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![FrtbDrcPosition {
            position_id: "p1".into(),
            obligor_id: "ob1".into(),
            bucket: FrtbDrcBucket::Corporates,
            credit_quality: FrtbDrcCreditQuality::Defaulted,
            sovereign_zero_rw_exempt: false,
            maturity_years: 1.0,
            instrument: FrtbDrcInstrumentKind::CashEquity {
                is_long: true,
                market_value: tv_max,
                quarter_year_horizon: false,
            },
        }],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_drc(&bad_drc).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sa_complete(&ok_sbm, &bad_drc, None).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
