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
fn curvature_stresses_the_squared_baseline_correlation_within_and_across_buckets() {
    let c = Dual2::<1>::from_value;
    for (class, r, same) in [
        (FrtbSbmRiskClassV17::Equity, 0.15, true),
        (FrtbSbmRiskClassV17::Girr, 0.50, false),
    ] {
        let rho = Dual2::variable(r, 0);
        let mut buckets = vec![bucket(class, 1, vec![c(0.); if same { 2 } else { 1 }])];
        let mut inter = vec![];
        if same {
            buckets[0].intra_bucket_corr = vec![c(1.), rho, rho, c(1.)];
        } else {
            buckets.push(bucket(class, 2, vec![c(0.)]));
            inter.push(FrtbSbmInterBucketCorrelationV17 {
                risk_class: class,
                left_bucket: 1,
                right_bucket: 2,
                rho,
            });
        }
        for b in &mut buckets {
            b.curvature_up_pnl.fill(c(-100.));
            b.curvature_down_pnl.fill(c(-50.));
        }
        let report = try_compute_frtb_sbm_v17(&spec(buckets, inter)).unwrap();
        for (sc, scale) in [(report.low, 0.75), (report.medium, 1.), (report.high, 1.25)] {
            let root = (2. + 2. * scale * r * r).sqrt();
            assert!((sc.curvature.val - 100. * root).abs() < 1e-12);
            assert!((sc.curvature.d1[0] - 200. * scale * r / root).abs() < 1e-12);
            assert!((sc.curvature.d2[0][0] - 400. * scale / root.powi(3)).abs() < 1e-10);
        }
    }
}

#[test]
fn negative_inter_bucket_quadratic_after_capping_is_an_error_across_engines() {
    // Sui and Tang (RiskTrace, Lemma 61). The baseline is positive definite.
    // Under high stress S = (-2,1,1) already satisfies the cap, yet q = -17/40.
    let pairs = [(1, 2, 0.9), (1, 3, 0.9), (2, 3, 0.63)];
    for scale in [1., 1e-170, 1e160] {
        let exposures = [(1, -2. * scale), (2, scale), (3, scale)];
        let legacy = FrtbSaSpec {
            buckets: exposures
                .map(|(id, x)| FrtbSensitivityBucket {
                    risk_class: FrtbRiskClass::Girr,
                    bucket_id: id as usize,
                    delta_sensitivities: vec![x],
                    delta_risk_weights: vec![1.],
                    vega_sensitivities: vec![0.],
                    vega_risk_weights: vec![1.],
                    curvature_up_pnl: vec![0.],
                    curvature_down_pnl: vec![0.],
                    curvature_shock_weights: vec![0.],
                    intra_bucket_corr: vec![vec![1.]],
                })
                .to_vec(),
            inter_bucket_corr: pairs
                .iter()
                .flat_map(|&(i, j, v)| {
                    [
                        (FrtbRiskClass::Girr, i as usize, j as usize, v),
                        (FrtbRiskClass::Girr, j as usize, i as usize, v),
                    ]
                })
                .collect(),
            drc_obligors: vec![],
            exotic_residual_notionals: vec![],
            other_residual_notionals: vec![],
        };
        assert!(matches!(
            try_compute_frtb_sa(&legacy),
            Err(FrtbSaError::InvalidCorrelation(_))
        ));
        assert!(try_compute_frtb_sa_v16(&legacy).is_err());
        assert_eq!(compute_frtb_sa(&legacy).sbm_high, 0.);
        let sec = FrtbSecSbmSpec {
            risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
            buckets: exposures
                .map(|(id, x)| FrtbSecSbmBucket {
                    bucket_id: id,
                    delta_sensitivities: vec![],
                    delta_risk_weights: vec![],
                    vega_sensitivities: vec![x],
                    vega_risk_weights: vec![1.],
                    curvature_up_pnl: vec![],
                    curvature_down_pnl: vec![],
                    curvature_shock_weights: vec![],
                    intra_bucket_corr: vec![],
                    vega_intra_bucket_corr: None,
                })
                .to_vec(),
            custom_inter_bucket_corr: Some(pairs.to_vec()),
        };
        assert!(matches!(
            try_compute_frtb_sec_sbm(&sec),
            Err(FrtbSecCtpError::InvalidCorrelationMatrix(_))
        ));
    }

    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let class = FrtbSbmRiskClassV17::Girr;
    let mut sbm = spec(
        [-2., 1., 1.]
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                bucket(
                    class,
                    i as u32 + 1,
                    vec![TapeScope::with_active(|t| t.input(x))],
                )
            })
            .collect(),
        pairs
            .map(|(i, j, rho)| FrtbSbmInterBucketCorrelationV17 {
                risk_class: class,
                left_bucket: i.into(),
                right_bucket: j.into(),
                rho: TapeVar::from_f64(rho),
            })
            .to_vec(),
    );
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        try_compute_frtb_sbm(&sbm),
        Err(FrtbSbmQccpError::InvalidCorrelation(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    // An exactly singular high scenario or its one-ulp perturbation is valid.
    for rho in [0.8, 0.8_f64.next_down()] {
        sbm.inter_bucket_corr[2].rho = TapeVar::from_f64(rho);
        assert_eq!(try_compute_frtb_sbm(&sbm).unwrap().high.delta.val(), 0.);
    }
}

#[test]
fn perfectly_correlated_offsets_preserve_the_residual_price_and_greeks() {
    let x = Dual2::<1>::variable(1e9, 0);
    let y = Dual2::<1>::from_f64(-1e9 + 1.);
    let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, vec![x, y]);
    b.intra_bucket_corr.fill(Dual2::from_f64(1.));
    let r = try_compute_frtb_sbm(&spec(vec![b], vec![])).unwrap();
    assert_eq!(r.charge.into_parts(), Dual2::variable(1., 0).into_parts());
    let sec = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![FrtbSecSbmBucket {
            bucket_id: 1,
            delta_sensitivities: vec![x, y],
            delta_risk_weights: vec![1.; 2],
            vega_sensitivities: vec![],
            vega_risk_weights: vec![],
            curvature_up_pnl: vec![],
            curvature_down_pnl: vec![],
            curvature_shock_weights: vec![],
            intra_bucket_corr: vec![vec![1.; 2]; 2],
            vega_intra_bucket_corr: None,
        }],
        custom_inter_bucket_corr: None,
    };
    assert_eq!(
        try_compute_frtb_sec_sbm(&sec).unwrap().charge.into_parts(),
        r.charge.into_parts()
    );
}

#[test]
fn identical_factors_must_have_identical_correlations_with_a_third_factor() {
    let mut b = bucket(FrtbSbmRiskClassV17::Equity, 1, vec![1., -1., 0.8]);
    b.intra_bucket_corr = vec![1., 1., 0., 1., 1., 0.8, 0., 0.8, 1.];
    let mut s = spec(vec![b], vec![]);
    assert!(matches!(
        try_compute_frtb_sbm_v17(&s),
        Err(FrtbSbmQccpErrorV17::InvalidCorrelation(_))
    ));
    s.buckets[0].intra_bucket_corr = vec![1., 1., 0.8, 1., 1., 0.8, 0.8, 0.8, 1.];
    assert!(try_compute_frtb_sbm_v17(&s).is_ok());
    // Ordering the perfectly correlated pair last makes the negative
    // Cholesky pivot second order in the discrepancy.
    for r in [-1., 1.] {
        let z = r * 0.500_000_001;
        s.buckets[0].intra_bucket_corr = vec![1., 0.5, z, 0.5, 1., r, z, r, 1.];
        assert!(matches!(
            try_compute_frtb_sbm_v17(&s),
            Err(FrtbSbmQccpErrorV17::InvalidCorrelation(_))
        ));
    }
}

#[test]
fn legacy_sbm_keeps_extreme_units_through_both_curvature_aggregations() {
    for size in [1.0, 1e160, 1e-170] {
        let bucket = |id| FrtbSensitivityBucket {
            risk_class: FrtbRiskClass::Girr,
            bucket_id: id,
            delta_sensitivities: vec![size],
            delta_risk_weights: vec![1.],
            vega_sensitivities: vec![size],
            vega_risk_weights: vec![1.],
            curvature_up_pnl: vec![-size],
            curvature_down_pnl: vec![size],
            curvature_shock_weights: vec![0.],
            intra_bucket_corr: vec![vec![1.]],
        };
        let s = FrtbSaSpec {
            buckets: vec![bucket(1), bucket(2)],
            inter_bucket_corr: vec![
                (FrtbRiskClass::Girr, 1, 2, 0.5),
                (FrtbRiskClass::Girr, 2, 1, 0.5),
            ],
            drc_obligors: vec![],
            exotic_residual_notionals: vec![],
            other_residual_notionals: vec![],
        };
        let r = try_compute_frtb_sa(&s).unwrap();
        for (v, lambda) in [(r.sbm_low, 0.75), (r.sbm_med, 1.), (r.sbm_high, 1.25)] {
            let expected = 2. * (2.0_f64 + lambda).sqrt() + (2.0_f64 + 0.5 * lambda).sqrt();
            assert!((v / size - expected).abs() < 1e-13);
        }
    }
}

#[test]
fn mar21_equal_curvature_charge_and_sum_select_the_downward_sensitivity() {
    type D = Dual2<2>;
    let c = D::from_value;
    let check = |up: Vec<D>, down: Vec<D>, expected: [f64; 2]| {
        let n = up.len();
        let zero = vec![c(0.); n];
        let mut b = bucket(FrtbSbmRiskClassV17::Girr, 1, zero.clone());
        b.curvature_up_pnl = up.clone();
        b.curvature_down_pnl = down.clone();
        let corr: Vec<Vec<f64>> = b
            .intra_bucket_corr
            .chunks(n)
            .map(|row| row.iter().map(|x| x.val).collect())
            .collect();
        let standard = try_compute_frtb_sbm_v17(&spec(vec![b], vec![])).unwrap();
        assert!(
            standard
                .kinks
                .iter()
                .any(|k| k.kind == FrtbSbmKinkKindV17::CurvatureScenarioTie)
        );
        let legacy = try_compute_frtb_sa(&FrtbSaSpec {
            buckets: vec![FrtbSensitivityBucket {
                risk_class: FrtbRiskClass::Girr,
                bucket_id: 1,
                delta_sensitivities: zero.clone(),
                delta_risk_weights: vec![1.; n],
                vega_sensitivities: zero.clone(),
                vega_risk_weights: vec![1.; n],
                curvature_up_pnl: up.clone(),
                curvature_down_pnl: down.clone(),
                curvature_shock_weights: vec![0.; n],
                intra_bucket_corr: corr.clone(),
            }],
            inter_bucket_corr: vec![],
            drc_obligors: vec![],
            exotic_residual_notionals: vec![],
            other_residual_notionals: vec![],
        })
        .unwrap();
        let sec = |risk_class, bucket_id| {
            let r = try_compute_frtb_sec_sbm(&FrtbSecSbmSpec {
                risk_class,
                buckets: vec![FrtbSecSbmBucket {
                    bucket_id,
                    delta_sensitivities: zero.clone(),
                    delta_risk_weights: vec![1.; n],
                    vega_sensitivities: vec![],
                    vega_risk_weights: vec![],
                    curvature_up_pnl: up.clone(),
                    curvature_down_pnl: down.clone(),
                    curvature_shock_weights: vec![0.; n],
                    intra_bucket_corr: corr.clone(),
                    vega_intra_bucket_corr: None,
                }],
                custom_inter_bucket_corr: None,
            })
            .unwrap();
            [r.low, r.medium, r.high].map(|s| s.curvature)
        };
        use FrtbSecSbmRiskClass::{CsrSecCtp, CsrSecNonCtp};
        for selected in [standard.medium.curvature, legacy.sbm_med]
            .into_iter()
            .chain(sec(CsrSecCtp, 1))
            .chain(sec(CsrSecCtp, 16))
            .chain(sec(CsrSecNonCtp, 1))
            .chain(sec(CsrSecNonCtp, 25))
        {
            assert_eq!(selected.val, -up[0].val);
            assert_eq!(selected.d1, expected, "up={up:?}, down={down:?}");
        }
    };
    check(
        vec![D::variable(-100., 0)],
        vec![D::variable(-100., 1)],
        [0., -1.],
    );
    // The charges agree. Permuting an offset must not break the
    // signed-sum tie, even when both sums round to the same large value.
    for offset in [1e16, 2e15] {
        for (tail, expected) in [(1., [0., -1.]), (0.5, [-1., 0.]), (2., [0., -1.])] {
            check(
                vec![D::variable(-1e16, 0), c(tail), c(offset)],
                vec![D::variable(-1e16, 1), c(offset), c(1.)],
                expected,
            );
        }
    }
}

#[test]
fn legacy_curvature_tie_uses_the_larger_signed_bucket_sum() {
    let make = |id, up: Vec<f64>, down| {
        let n = up.len();
        FrtbSensitivityBucket {
            risk_class: FrtbRiskClass::Girr,
            bucket_id: id,
            delta_sensitivities: vec![0.; n],
            delta_risk_weights: vec![1.; n],
            vega_sensitivities: vec![0.; n],
            vega_risk_weights: vec![1.; n],
            curvature_up_pnl: up,
            curvature_down_pnl: down,
            curvature_shock_weights: vec![0.; n],
            intra_bucket_corr: if n == 2 {
                vec![vec![1., 0.], vec![0., 1.]]
            } else {
                vec![vec![1.]]
            },
        }
    };
    let s = FrtbSaSpec {
        buckets: vec![
            make(1, vec![-100., 200.], vec![-100., 20.]),
            make(2, vec![-100.], vec![-50.]),
        ],
        inter_bucket_corr: vec![
            (FrtbRiskClass::Girr, 1, 2, 0.5),
            (FrtbRiskClass::Girr, 2, 1, 0.5),
        ],
        drc_obligors: vec![],
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    };
    let value = try_compute_frtb_sa(&s).unwrap();
    // Both first-bucket charges equal 100. Down has S=80 versus up S=-100.
    for (amount, scale) in [
        (value.sbm_low, 0.75),
        (value.sbm_med, 1.),
        (value.sbm_high, 1.25),
    ] {
        let expected = (20_000.0_f64 + 2. * scale * 0.25 * 80. * 100.).sqrt();
        assert!((amount - expected).abs() < 1e-12);
    }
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
fn binary_scale_is_exact_at_subnormal_and_power_boundaries() {
    use ql_xva::frtb_sbm_qccp::power_two_scale;
    assert_eq!(power_two_scale(0.0), 1.);
    for bit in 0..52 {
        let base = 1u64 << bit;
        assert_eq!(
            power_two_scale(f64::from_bits(2 * base - 1)),
            f64::from_bits(base)
        );
    }
    for exponent in 1u64..=2046 {
        let base = f64::from_bits(exponent << 52);
        assert_eq!(power_two_scale(base), base);
        assert_eq!(power_two_scale(base.next_down()), base * 0.5);
    }
    assert_eq!(power_two_scale(f64::MAX), f64::from_bits(2046u64 << 52));
}

#[test]
fn qccp_subnormal_inv_b3_dual2_hessian_and_tiny_scale_sbm_root() {
    use ql_ad::{TapeScope, TapeVar};

    // Uniform scaling covers subnormal reciprocal cubes and out-of-range products.
    for v in [1.23456789e107_f64, 1e160, 1e-170] {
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
        let actual = r.members[0].default_fund_capital;
        assert!((actual.val / v - 0.008).abs() < 1e-15);
        assert!((actual.d1[0] - 0.004).abs() < 1e-15);
        let exact_d2 = -0.004 / v;
        let got_d2 = r.members[0].default_fund_capital.d2[0][0];
        assert!(
            ((got_d2 - exact_d2) / exact_d2).abs() < 1e-12,
            "got_d2={got_d2:e} exact_d2={exact_d2:e}"
        );
    }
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

fn single_bucket_charges<T: Real>(b: FrtbSbmBucketV17<T>) -> [T; 3] {
    let n = b.delta_sensitivities.len();
    let corr: Vec<Vec<_>> = b
        .intra_bucket_corr
        .chunks(n)
        .map(|row| row.iter().map(|v| v.val()).collect())
        .collect();
    let legacy = FrtbSaSpec {
        buckets: vec![FrtbSensitivityBucket {
            bucket_id: 1,
            risk_class: FrtbRiskClass::Girr,
            delta_sensitivities: b.delta_sensitivities.clone(),
            delta_risk_weights: vec![1.; n],
            vega_sensitivities: vec![T::zero(); n],
            vega_risk_weights: vec![1.; n],
            curvature_up_pnl: vec![T::zero(); n],
            curvature_down_pnl: vec![T::zero(); n],
            curvature_shock_weights: vec![0.; n],
            intra_bucket_corr: corr.clone(),
        }],
        inter_bucket_corr: vec![],
        drc_obligors: vec![],
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    };
    let sec = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![FrtbSecSbmBucket {
            bucket_id: 1,
            delta_sensitivities: b.delta_sensitivities.clone(),
            delta_risk_weights: vec![1.; n],
            vega_sensitivities: vec![],
            vega_risk_weights: vec![],
            curvature_up_pnl: vec![],
            curvature_down_pnl: vec![],
            curvature_shock_weights: vec![],
            intra_bucket_corr: corr,
            vega_intra_bucket_corr: None,
        }],
        custom_inter_bucket_corr: None,
    };
    [
        try_compute_frtb_sbm(&spec(vec![b], vec![])).unwrap().charge,
        try_compute_frtb_sa(&legacy).unwrap().sbm_charge,
        try_compute_frtb_sec_sbm(&sec).unwrap().charge,
    ]
}

#[test]
fn signed_hedges_retain_the_orthogonal_risk_and_its_greeks() {
    let x = Dual2::<1>::variable(1., 0);
    for cash in [1e10, 1e26, 1e200] {
        let n = Dual2::from_f64(cash);
        let mut b = bucket(FrtbSbmRiskClass::Girr, 1, vec![n, x, -n]);
        // The middle risk factor remains after two exactly offsetting exposures.
        b.intra_bucket_corr[2] = Dual2::one();
        b.intra_bucket_corr[6] = Dual2::one();
        for r in single_bucket_charges(b.clone()) {
            assert_eq!(r.into_parts(), x.into_parts());
        }
        b.intra_bucket_corr.fill(Dual2::one());
        for r in single_bucket_charges(b) {
            assert_eq!(r.into_parts(), x.into_parts());
        }
    }
}

#[test]
fn sbm_parallel_shocks_are_linear_at_all_cash_scales() {
    for size in [1., 1e-80, 1e-305] {
        let x = Dual2::<1>::variable(size, 0);
        let mut b = bucket(FrtbSbmRiskClass::Girr, 1, vec![x * 3., x * 4.]);
        b.intra_bucket_corr[1] = Dual2::from_f64(0.125);
        b.intra_bucket_corr[2] = Dual2::from_f64(0.125);
        // High scenario gives sqrt(3² + 4² + 2·3·4·0.125·1.25) x.
        for r in single_bucket_charges(b) {
            assert!((r.val / size - 28.75_f64.sqrt()).abs() < 2e-14);
            assert!((r.d1[0] - 28.75_f64.sqrt()).abs() < 2e-14);
            assert_eq!(r.d2[0][0], 0.);
        }
    }
}

#[test]
fn qccp_capital_is_payable_even_if_a_gross_or_share_does_not_fit() {
    let account = |id: &str, ead| QccpAccountEad {
        account_id: id.into(),
        member_id: "m".into(),
        identity: QccpSubAccountIdentity::House,
        ead,
        client_protection: None,
    };
    let x = Dual2::<1>::variable(1., 0);
    for (small, large) in [(1e308, 1e308), (1e-200, 1e200)] {
        let q = QccpSpec {
            profile: QccpRegulatoryProfile::BaselCre54,
            accounts: vec![
                account("first", x * small),
                account("second", Dual2::from_f64(large)),
            ],
            default_funds: vec![QccpDefaultFund {
                member_id: "m".into(),
                member_prefunded: Dual2::one(),
                ccp_own_prefunded: Dual2::one(),
            }],
            non_qccp_cap: None,
        };
        let report = try_compute_qccp(&q).unwrap();
        // One member owns half the prefunding. Its first account receives 0.008 times its EAD.
        let k = report.members[0].default_fund_capital;
        for v in [k.val, k.d1[0]] {
            assert!((v / small - 0.008).abs() < 2e-16);
        }
        assert!((k.d2[0][0] / small).abs() < 2e-16);
        assert!((report.k_ccp.val / large - 0.016 * (1. + small / large)).abs() < 2e-16);
    }
}

#[test]
fn high_scenario_caps_stressed_weights_only_at_the_upper_limit() {
    // MAR21.6(2) applied to a custom negative baseline. The high scenario
    // uses a stress weight of -1.125, after validating the baseline matrix.
    let mut b = bucket(FrtbSbmRiskClass::Girr, 1, vec![1., -1.]);
    b.intra_bucket_corr = vec![1., -0.9, -0.9, 1.];
    for r in single_bucket_charges(b) {
        assert_eq!(r, 4.25_f64.sqrt());
    }
}

#[test]
fn rrao_sums_gross_notionals_even_when_only_weighted_amounts_fit() {
    let n = Dual2::<1>::variable(1e308, 0);
    let mut sbm = spec(vec![], vec![]);
    sbm.exotic_residual_notionals = vec![n, -n];
    sbm.other_residual_notionals = vec![n, -n];
    let legacy = FrtbSaSpec {
        buckets: vec![],
        inter_bucket_corr: vec![],
        drc_obligors: vec![],
        exotic_residual_notionals: sbm.exotic_residual_notionals.clone(),
        other_residual_notionals: sbm.other_residual_notionals.clone(),
    };
    let expected = n * 0.02 + n * 0.002;
    assert_eq!(
        try_compute_frtb_sbm(&sbm).unwrap().rrao.total.into_parts(),
        expected.into_parts()
    );
    assert_eq!(
        try_compute_frtb_sa(&legacy)
            .unwrap()
            .rrao_charge
            .into_parts(),
        expected.into_parts()
    );
}
