use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_xva::*;

fn make_pos<T: Real>(
    id: &str,
    obligor: &str,
    bucket: FrtbDrcBucket,
    quality: FrtbDrcCreditQuality,
    maturity_years: f64,
    instrument: FrtbDrcInstrumentKind<T>,
) -> FrtbDrcPosition<T> {
    FrtbDrcPosition {
        position_id: id.into(),
        obligor_id: obligor.into(),
        bucket,
        credit_quality: quality,
        sovereign_zero_rw_exempt: false,
        maturity_years,
        instrument,
    }
}

fn debt_inst<T: Real>(
    is_long: bool,
    seniority: FrtbDrcSeniority,
    face_notional: T,
    mtm_pnl: T,
) -> FrtbDrcInstrumentKind<T> {
    FrtbDrcInstrumentKind::CreditOrDebt {
        is_long,
        seniority,
        face_notional,
        mtm_pnl,
    }
}

fn cb_inst<T: Real>(
    is_long: bool,
    debt_seniority: FrtbDrcSeniority,
    face_notional: T,
    dirty_market_value: T,
    embedded_conversion_option_value: T,
) -> FrtbDrcInstrumentKind<T> {
    FrtbDrcInstrumentKind::ConvertibleBond {
        is_long,
        debt_seniority,
        face_notional,
        dirty_market_value,
        embedded_conversion_option_value,
    }
}

fn eq_inst<T: Real>(
    is_long: bool,
    market_value: T,
    quarter_year_horizon: bool,
) -> FrtbDrcInstrumentKind<T> {
    FrtbDrcInstrumentKind::CashEquity {
        is_long,
        market_value,
        quarter_year_horizon,
    }
}

#[test]
fn drc_hedge_ratio_survives_large_exposures_and_rejects_gross_overflow() {
    let pos = |id: &str, issuer: &str, long, scale: Dual2<1>| {
        make_pos(
            id,
            issuer,
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Bbb,
            2.,
            eq_inst(long, scale, false),
        )
    };
    let size = 1e308;
    let x = Dual2::<1>::variable(1., 0);
    let mut spec = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            pos("l", "a", true, x * size),
            pos("s", "b", false, Dual2::from_f64(size)),
        ],
    };
    let report = try_compute_frtb_drc(&spec).unwrap();
    // HBR=x/(1+x), charge divided by size=0.06*x²/(1+x).
    let h = report.buckets[0].hedge_benefit_ratio_wts;
    assert!((h.val - 0.5).abs() < 1e-14);
    assert!((h.d1[0] - 0.25).abs() < 1e-14);
    assert!((h.d2[0][0] + 0.25).abs() < 1e-14);
    assert!((report.total_drc.val / size - 0.030).abs() < 1e-14);
    assert!((report.total_drc.d1[0] / size - 0.045).abs() < 1e-14);
    assert!((report.total_drc.d2[0][0] / size - 0.015).abs() < 1e-14);
    let mut imbalanced = spec.clone();
    imbalanced.positions[0] = pos("l", "a", true, x * 1e22);
    imbalanced.positions[1] = pos("s", "b", false, Dual2::from_f64(1e42));
    let small = try_compute_frtb_drc(&imbalanced).unwrap().total_drc;
    assert!((small.val - 6.).abs() < 1e-13);
    assert!((small.d1[0] - 12.).abs() < 1e-13);
    assert!((small.d2[0][0] - 12.).abs() < 1e-13);
    // Exact netting must not hide unrepresentable gross diagnostics.
    spec.positions[1].obligor_id = "a".into();
    spec.positions
        .push(pos("l2", "a", true, Dual2::from_f64(size)));
    spec.positions
        .push(pos("s2", "a", false, Dual2::from_f64(size)));
    assert!(matches!(
        try_compute_frtb_drc(&spec),
        Err(FrtbDrcError::Numerical(_))
    ));
}

#[test]
fn mar22_credit_quality_and_seniority_supervisory_tables() {
    assert_eq!(FrtbDrcCreditQuality::Aaa.base_risk_weight(), 0.005);
    assert_eq!(FrtbDrcCreditQuality::Aa.base_risk_weight(), 0.02);
    assert_eq!(FrtbDrcCreditQuality::A.base_risk_weight(), 0.03);
    assert_eq!(FrtbDrcCreditQuality::Bbb.base_risk_weight(), 0.06);
    assert_eq!(FrtbDrcCreditQuality::Bb.base_risk_weight(), 0.15);
    assert_eq!(FrtbDrcCreditQuality::B.base_risk_weight(), 0.30);
    assert_eq!(FrtbDrcCreditQuality::CccOrBelow.base_risk_weight(), 0.50);
    assert_eq!(FrtbDrcCreditQuality::Unrated.base_risk_weight(), 0.15);
    assert_eq!(FrtbDrcCreditQuality::Defaulted.base_risk_weight(), 1.00);

    assert_eq!(FrtbDrcSeniority::CoveredBond.lgd(), 0.25);
    assert_eq!(FrtbDrcSeniority::SeniorDebt.lgd(), 0.75);
    assert_eq!(FrtbDrcSeniority::NonSeniorDebt.lgd(), 1.00);
    assert_eq!(FrtbDrcSeniority::Equity.lgd(), 1.00);

    assert_eq!(FrtbDrcSeniority::CoveredBond.rank(), 3);
    assert_eq!(FrtbDrcSeniority::SeniorDebt.rank(), 2);
    assert_eq!(FrtbDrcSeniority::NonSeniorDebt.rank(), 1);
    assert_eq!(FrtbDrcSeniority::Equity.rank(), 0);
    assert!(FrtbDrcSeniority::CoveredBond > FrtbDrcSeniority::SeniorDebt);
    assert!(FrtbDrcSeniority::SeniorDebt > FrtbDrcSeniority::NonSeniorDebt);
    assert!(FrtbDrcSeniority::NonSeniorDebt > FrtbDrcSeniority::Equity);
}

#[test]
fn seniority_rank_bijection_and_effective_drc_risk_weight_schedule() {
    const CONST_EQ: Option<FrtbDrcSeniority> = FrtbDrcSeniority::from_rank(0);
    const CONST_OOB: Option<FrtbDrcSeniority> = FrtbDrcSeniority::from_rank(4);
    assert_eq!(CONST_EQ, Some(FrtbDrcSeniority::Equity));
    assert_eq!(CONST_OOB, None);

    let seniority_bijection = [
        (0_u8, FrtbDrcSeniority::Equity),
        (1_u8, FrtbDrcSeniority::NonSeniorDebt),
        (2_u8, FrtbDrcSeniority::SeniorDebt),
        (3_u8, FrtbDrcSeniority::CoveredBond),
    ];
    for (r, sen) in seniority_bijection {
        assert_eq!(FrtbDrcSeniority::from_rank(r), Some(sen));
        assert_eq!(sen.rank(), r);
        assert_eq!(FrtbDrcSeniority::from_rank(sen.rank()), Some(sen));
    }
    for r in 4..=u8::MAX {
        assert_eq!(FrtbDrcSeniority::from_rank(r), None);
    }

    let qualities = [
        (FrtbDrcCreditQuality::Aaa, 0.005),
        (FrtbDrcCreditQuality::Aa, 0.02),
        (FrtbDrcCreditQuality::A, 0.03),
        (FrtbDrcCreditQuality::Bbb, 0.06),
        (FrtbDrcCreditQuality::Bb, 0.15),
        (FrtbDrcCreditQuality::B, 0.30),
        (FrtbDrcCreditQuality::CccOrBelow, 0.50),
        (FrtbDrcCreditQuality::Unrated, 0.15),
        (FrtbDrcCreditQuality::Defaulted, 1.00),
    ];
    let profiles = [
        FrtbDrcRegulatoryProfile::BaselMar22,
        FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
    ];
    let buckets = [
        FrtbDrcBucket::Sovereigns,
        FrtbDrcBucket::LocalGovernmentsMunicipalities,
        FrtbDrcBucket::Corporates,
    ];

    for profile in profiles {
        for bucket in buckets {
            for (quality, expected_base_rw) in qualities {
                let rw = effective_drc_risk_weight(profile, bucket, quality, false).unwrap();
                assert_eq!(rw, expected_base_rw);
                assert_eq!(
                    ql_xva::frtb_drc::effective_drc_risk_weight(profile, bucket, quality, false),
                    Ok(expected_base_rw)
                );

                let exempt_res = effective_drc_risk_weight(profile, bucket, quality, true);
                if bucket == FrtbDrcBucket::Sovereigns
                    && profile == FrtbDrcRegulatoryProfile::NfraOrder4Annex14
                    && quality != FrtbDrcCreditQuality::Defaulted
                {
                    assert_eq!(exempt_res, Ok(0.0));
                } else {
                    assert!(matches!(
                        exempt_res,
                        Err(FrtbDrcError::InvalidSovereignExemption(_))
                    ));
                }
            }
        }
    }
}

#[test]
fn convertible_bond_option_stripping_jtd_long_and_short() {
    // Senior CB: face = 100, dirty = 132, embedded call = 42 => bond_floor = 90,
    // bond_mtm_pnl = -10, raw_jtd = 0.75 * 100 - 10 = 65 (NOT 0.75 * 100 + 32 = 107).
    let spec = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "cb_long",
                "iss_a",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.5,
                cb_inst(true, FrtbDrcSeniority::SeniorDebt, 100.0, 132.0, 42.0),
            ),
            make_pos(
                "cb_short",
                "iss_b",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                0.5,
                cb_inst(false, FrtbDrcSeniority::SeniorDebt, 100.0, 118.0, 28.0),
            ),
            // Exact zero floor boundary: raw_jtd = 0.25 * 100 + (75 - 100) = 0.0
            make_pos(
                "cb_zero_boundary",
                "iss_c",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                0.75,
                cb_inst(true, FrtbDrcSeniority::CoveredBond, 100.0, 85.0, 10.0),
            ),
        ],
    };

    let rep = try_compute_frtb_drc(&spec).unwrap();
    assert!((rep.positions[0].raw_jtd - 65.0).abs() < 1e-12);
    assert!((rep.positions[0].gross_jtd - 65.0).abs() < 1e-12);
    assert!((rep.positions[0].maturity_scaled_jtd - 65.0).abs() < 1e-12);

    assert!((rep.positions[1].raw_jtd - 65.0).abs() < 1e-12);
    assert!((rep.positions[1].gross_jtd + 65.0).abs() < 1e-12);
    assert!((rep.positions[1].maturity_scaled_jtd + 32.5).abs() < 1e-12);

    assert_eq!(rep.positions[2].raw_jtd, 0.0);
    assert_eq!(rep.positions[2].gross_jtd.to_bits(), 0.0_f64.to_bits());
    assert!(rep.non_differentiable);
    assert!(rep.kinks.iter().any(|k| {
        k.kind == FrtbDrcKinkKind::JtdZeroFloorBoundary
            && k.position_id.as_deref() == Some("cb_zero_boundary")
    }));
}

#[test]
fn seniority_hierarchy_netting_asymmetry_cb_vs_equity() {
    // 1. Long Senior CB (JTD = 100) + Short Cash Equity (JTD = -60) on same obligor:
    // rank(Equity = 0) <= rank(SeniorDebt = 2) => intra-obligor netting gives net_long = 40.
    let cb_hedged_by_eq = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "long_cb",
                "acme",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                2.0,
                cb_inst(true, FrtbDrcSeniority::SeniorDebt, 100.0, 150.0, 25.0),
            ),
            make_pos(
                "short_eq",
                "acme",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.0,
                eq_inst(false, 60.0, false),
            ),
        ],
    };
    let r1 = try_compute_frtb_drc(&cb_hedged_by_eq).unwrap();
    assert_eq!(r1.obligors.len(), 1);
    assert!((r1.obligors[0].net_long_jtd - 40.0).abs() < 1e-12);
    assert_eq!(r1.obligors[0].net_abs_short_jtd, 0.0);
    assert!((r1.total_drc - 0.06 * 40.0).abs() < 1e-12);

    // 2. Long Cash Equity (JTD = 100) + Short Senior Bond (JTD = -60) on same obligor:
    // rank(SeniorDebt = 2) > rank(Equity = 0) => intra-obligor netting is forbidden;
    // only bucket WtS = 100 / 160 = 0.625 applies, giving DRC = 3.75 > 2.40.
    let eq_with_senior_short = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "long_eq",
                "acme",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.0,
                eq_inst(true, 100.0, false),
            ),
            make_pos(
                "short_sen",
                "acme",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                2.0,
                debt_inst(false, FrtbDrcSeniority::SeniorDebt, 80.0, 0.0),
            ),
        ],
    };
    let r2 = try_compute_frtb_drc(&eq_with_senior_short).unwrap();
    assert!((r2.obligors[0].net_long_jtd - 100.0).abs() < 1e-12);
    assert!((r2.obligors[0].net_abs_short_jtd - 60.0).abs() < 1e-12);
    assert!((r2.buckets[0].hedge_benefit_ratio_wts - 0.625).abs() < 1e-12);
    assert!((r2.total_drc - 3.75).abs() < 1e-12);
    assert!(r2.total_drc > r1.total_drc);
}

#[test]
fn multi_tier_ferrers_seniority_netting_and_zero_tie_kink() {
    let positions = vec![
        make_pos(
            "cov_l",
            "bank_x",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Aa,
            2.0,
            debt_inst(true, FrtbDrcSeniority::CoveredBond, 400.0, 0.0),
        ),
        make_pos(
            "eq_l",
            "bank_x",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Aa,
            1.0,
            eq_inst(true, 100.0, false),
        ),
        make_pos(
            "sen_s",
            "bank_x",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Aa,
            2.0,
            debt_inst(false, FrtbDrcSeniority::SeniorDebt, 100.0, 25.0),
        ),
        make_pos(
            "eq_s",
            "bank_x",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Aa,
            1.0,
            eq_inst(false, 100.0, false),
        ),
    ];

    let mut rev_positions = positions.clone();
    rev_positions.reverse();

    let rep_fwd = try_compute_frtb_drc(&FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions,
    })
    .unwrap();
    let rep_rev = try_compute_frtb_drc(&FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: rev_positions,
    })
    .unwrap();

    assert_eq!(rep_fwd.total_drc, 0.0);
    assert_eq!(rep_rev.total_drc, 0.0);
    assert_eq!(rep_fwd.obligors[0].net_long_jtd, 0.0);
    assert_eq!(rep_fwd.obligors[0].net_abs_short_jtd, 0.0);
    assert!(rep_fwd.non_differentiable);
    assert!(
        rep_fwd
            .kinks
            .iter()
            .any(|k| k.kind == FrtbDrcKinkKind::ObligorNettingZeroTie)
    );
}

#[test]
fn maturity_scaling_clamp_and_equity_horizon_rules() {
    let spec = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "m_1m",
                "o1",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                0.10,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "m_3m_tie",
                "o2",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                0.25,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "m_6m",
                "o3",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                0.50,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "m_1y_tie",
                "o4",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                1.00,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "m_5y",
                "o5",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                5.00,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "eq_qtr",
                "o6",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                1.0,
                eq_inst(true, 100.0, true),
            ),
        ],
    };

    let rep = try_compute_frtb_drc(&spec).unwrap();
    let weights: Vec<f64> = rep.positions.iter().map(|p| p.maturity_weight).collect();
    assert_eq!(weights, vec![0.25, 0.25, 0.50, 1.0, 1.0, 0.25]);
    assert_eq!(
        rep.kinks
            .iter()
            .filter(|k| k.kind == FrtbDrcKinkKind::MaturityClampBoundary)
            .count(),
        2
    );
    assert!((rep.total_drc - 9.75).abs() < 1e-12);
}

#[test]
fn bucket_wts_hedge_benefit_ratio_and_zero_floor() {
    let spec = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "corp_aaa_l",
                "aaa_inc",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Aaa,
                1.5,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "corp_ccc_s",
                "ccc_inc",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::CccOrBelow,
                1.5,
                debt_inst(false, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "muni_bbb_l",
                "city_a",
                FrtbDrcBucket::LocalGovernmentsMunicipalities,
                FrtbDrcCreditQuality::Bbb,
                1.5,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 150.0, 0.0),
            ),
            make_pos(
                "muni_a_s",
                "city_b",
                FrtbDrcBucket::LocalGovernmentsMunicipalities,
                FrtbDrcCreditQuality::A,
                1.5,
                debt_inst(false, FrtbDrcSeniority::NonSeniorDebt, 50.0, 0.0),
            ),
        ],
    };

    let rep = try_compute_frtb_drc(&spec).unwrap();
    assert_eq!(rep.buckets.len(), 2);
    let muni = &rep.buckets[0];
    let corp = &rep.buckets[1];
    assert_eq!(muni.bucket, FrtbDrcBucket::LocalGovernmentsMunicipalities);
    assert_eq!(corp.bucket, FrtbDrcBucket::Corporates);
    assert!((corp.raw_drc + 24.5).abs() < 1e-12);
    assert_eq!(corp.drc_charge.to_bits(), 0.0_f64.to_bits());
    assert!((muni.hedge_benefit_ratio_wts - 0.75).abs() < 1e-12);
    assert!((muni.drc_charge - 7.875).abs() < 1e-12);
    assert!((rep.total_drc - 7.875).abs() < 1e-12);
    assert!((rep.total_rwa - 7.875 * 12.5).abs() < 1e-12);

    let tie_spec = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "tie_l",
                "ob_a",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                1.5,
                debt_inst(true, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "tie_s",
                "ob_b",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.5,
                debt_inst(false, FrtbDrcSeniority::NonSeniorDebt, 100.0, 0.0),
            ),
        ],
    };
    let tie_rep = try_compute_frtb_drc(&tie_spec).unwrap();
    assert_eq!(tie_rep.total_drc, 0.0);
    assert!(tie_rep.non_differentiable);
    assert!(
        tie_rep
            .kinks
            .iter()
            .any(|k| k.kind == FrtbDrcKinkKind::BucketZeroFloorTie)
    );
}

#[test]
fn sovereign_zero_rw_exemption_and_profile_validation() {
    let mut cgb_pos = make_pos(
        "cgb_10y",
        "prc_mof",
        FrtbDrcBucket::Sovereigns,
        FrtbDrcCreditQuality::A,
        2.0,
        debt_inst(true, FrtbDrcSeniority::SeniorDebt, 1_000.0, 20.0),
    );
    cgb_pos.sovereign_zero_rw_exempt = true;

    let nfra_rep = try_compute_frtb_drc(&FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
        positions: vec![cgb_pos.clone()],
    })
    .unwrap();
    assert_eq!(nfra_rep.obligors[0].default_risk_weight, 0.0);
    assert_eq!(nfra_rep.total_drc, 0.0);

    assert!(matches!(
        try_compute_frtb_drc(&FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![cgb_pos.clone()],
        }),
        Err(FrtbDrcError::InvalidSovereignExemption(_))
    ));

    for bad_bucket in [
        FrtbDrcBucket::LocalGovernmentsMunicipalities,
        FrtbDrcBucket::Corporates,
    ] {
        let mut bad = cgb_pos.clone();
        bad.bucket = bad_bucket;
        assert!(matches!(
            try_compute_frtb_drc(&FrtbDrcSpec {
                profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
                positions: vec![bad],
            }),
            Err(FrtbDrcError::InvalidSovereignExemption(_))
        ));
    }

    let mut defaulted_sov = cgb_pos;
    defaulted_sov.credit_quality = FrtbDrcCreditQuality::Defaulted;
    assert!(matches!(
        try_compute_frtb_drc(&FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
            positions: vec![defaulted_sov],
        }),
        Err(FrtbDrcError::InvalidSovereignExemption(_))
    ));
}

#[test]
fn inconsistent_obligor_rating_and_invalid_position_rejections() {
    let inconsistent = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "p1",
                "same_obligor",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::A,
                1.5,
                debt_inst(true, FrtbDrcSeniority::SeniorDebt, 100.0, 0.0),
            ),
            make_pos(
                "p2",
                "same_obligor",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.5,
                debt_inst(false, FrtbDrcSeniority::SeniorDebt, 50.0, 0.0),
            ),
        ],
    };
    assert!(matches!(
        try_compute_frtb_drc(&inconsistent),
        Err(FrtbDrcError::InconsistentObligorRating(_))
    ));

    let bad_debt_eq = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![make_pos(
            "p1",
            "ob1",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Bbb,
            1.5,
            debt_inst(true, FrtbDrcSeniority::Equity, 100.0, 0.0),
        )],
    };
    assert!(matches!(
        try_compute_frtb_drc(&bad_debt_eq),
        Err(FrtbDrcError::InvalidPosition(_))
    ));

    let bad_cb_sen = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![make_pos(
            "cb1",
            "ob1",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Bbb,
            1.5,
            cb_inst(true, FrtbDrcSeniority::Equity, 100.0, 110.0, 15.0),
        )],
    };
    assert!(matches!(
        try_compute_frtb_drc(&bad_cb_sen),
        Err(FrtbDrcError::InvalidPosition(_))
    ));

    let bad_cb_opt = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![make_pos(
            "cb1",
            "ob1",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Bbb,
            1.5,
            cb_inst(true, FrtbDrcSeniority::SeniorDebt, 100.0, 110.0, -1.0),
        )],
    };
    assert!(matches!(
        try_compute_frtb_drc(&bad_cb_opt),
        Err(FrtbDrcError::InvalidPosition(_))
    ));

    let bad_mat = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![make_pos(
            "p1",
            "ob1",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Bbb,
            0.0,
            debt_inst(true, FrtbDrcSeniority::SeniorDebt, 100.0, 0.0),
        )],
    };
    assert!(matches!(
        try_compute_frtb_drc(&bad_mat),
        Err(FrtbDrcError::InvalidPosition(_))
    ));

    let dup_id = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "dup",
                "ob1",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.0,
                eq_inst(true, 50.0, false),
            ),
            make_pos(
                "dup",
                "ob2",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.0,
                eq_inst(true, 50.0, false),
            ),
        ],
    };
    assert!(matches!(
        try_compute_frtb_drc(&dup_id),
        Err(FrtbDrcError::DuplicateOrEmptyIdentifier(_))
    ));

    let nan_pos = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![make_pos(
            "nan",
            "ob1",
            FrtbDrcBucket::Corporates,
            FrtbDrcCreditQuality::Bbb,
            1.0,
            eq_inst(true, f64::NAN, false),
        )],
    };
    assert!(matches!(
        try_compute_frtb_drc(&nan_pos),
        Err(FrtbDrcError::NonFiniteInput(_))
    ));
}

fn curved_drc_portfolio<T: Real>(x: [T; 4]) -> FrtbDrcSpec<T> {
    let cb_dirty = T::from_f64(128.0) + x[0] + x[0] * x[1] * 0.05;
    let cb_opt = T::from_f64(24.0) + x[1] + x[1] * x[1] * 0.02;
    let eq_hedge = T::from_f64(31.0) + x[2];
    let short_b_notional = T::from_f64(70.0) + x[3] + x[2] * x[3] * 0.01;

    FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![
            make_pos(
                "cb_a",
                "obligor_a",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bb,
                0.8,
                cb_inst(
                    true,
                    FrtbDrcSeniority::SeniorDebt,
                    T::from_f64(100.0),
                    cb_dirty,
                    cb_opt,
                ),
            ),
            make_pos(
                "eq_a_short",
                "obligor_a",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bb,
                1.0,
                eq_inst(false, eq_hedge, true),
            ),
            make_pos(
                "bond_b_short",
                "obligor_b",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                0.6,
                debt_inst(
                    false,
                    FrtbDrcSeniority::SeniorDebt,
                    short_b_notional,
                    T::from_f64(-3.5),
                ),
            ),
            make_pos(
                "sov_c_long",
                "ust",
                FrtbDrcBucket::Sovereigns,
                FrtbDrcCreditQuality::Aaa,
                2.0,
                debt_inst(
                    true,
                    FrtbDrcSeniority::SeniorDebt,
                    T::from_f64(200.0) + x[0] * 0.5,
                    T::from_f64(4.0),
                ),
            ),
        ],
    }
}

#[test]
fn zero_ulp_primal_and_second_order_jet_parity_across_all_ad_backends() {
    let base = [0.0_f64; 4];
    let rep_f64 = try_compute_frtb_drc(&curved_drc_portfolio(base)).unwrap();
    assert!(!rep_f64.non_differentiable);

    let x_dual: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(base[i], i));
    let rep_dual = try_compute_frtb_drc(&curved_drc_portfolio(x_dual)).unwrap();

    let x_dual2: [Dual2<4>; 4] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let rep_dual2 = try_compute_frtb_drc(&curved_drc_portfolio(x_dual2)).unwrap();

    let guard = TapeScope::guard_with_hessian();
    let x_tape: [TapeVar<f64>; 4] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(base[i])));
    let rep_tape = try_compute_frtb_drc(&curved_drc_portfolio(x_tape)).unwrap();
    let mut tape = guard.stop().unwrap();
    let (tape_val, tape_grad, tape_hess) =
        tape.value_grad_and_hessian(&rep_tape.total_drc, &x_tape);
    tape.clear();

    assert_eq!(
        rep_dual.total_drc.val.to_bits(),
        rep_f64.total_drc.to_bits()
    );
    assert_eq!(
        rep_dual2.total_drc.val.to_bits(),
        rep_f64.total_drc.to_bits()
    );
    assert_eq!(
        rep_tape.total_drc.val.to_bits(),
        rep_f64.total_drc.to_bits()
    );
    assert_eq!(tape_val.to_bits(), rep_f64.total_drc.to_bits());
    for (b, bucket_f64) in rep_f64.buckets.iter().enumerate() {
        assert_eq!(
            rep_dual.buckets[b].hedge_benefit_ratio_wts.val.to_bits(),
            bucket_f64.hedge_benefit_ratio_wts.to_bits()
        );
        assert_eq!(
            rep_dual2.buckets[b].hedge_benefit_ratio_wts.val.to_bits(),
            bucket_f64.hedge_benefit_ratio_wts.to_bits()
        );
        assert_eq!(
            rep_tape.buckets[b].hedge_benefit_ratio_wts.val.to_bits(),
            bucket_f64.hedge_benefit_ratio_wts.to_bits()
        );
    }

    let h_g = 1e-6;
    let h_h = 2e-4;
    let eval_f64 = |pt: [f64; 4]| {
        try_compute_frtb_drc(&curved_drc_portfolio(pt))
            .unwrap()
            .total_drc
    };
    for (i, (&tg_i, th_row)) in tape_grad.iter().zip(&tape_hess).enumerate() {
        assert!((rep_dual.total_drc.d[i] - rep_dual2.total_drc.d1[i]).abs() < 1e-13);
        assert!((tg_i - rep_dual2.total_drc.d1[i]).abs() < 1e-13);

        let mut g_up = base;
        let mut g_dn = base;
        g_up[i] += h_g;
        g_dn[i] -= h_g;
        let fd_g = (eval_f64(g_up) - eval_f64(g_dn)) / (2.0 * h_g);

        let mut p_up = base;
        let mut p_dn = base;
        p_up[i] += h_h;
        p_dn[i] -= h_h;
        let fd_hii = (eval_f64(p_up) - 2.0 * rep_f64.total_drc + eval_f64(p_dn)) / (h_h * h_h);
        assert!((rep_dual2.total_drc.d1[i] - fd_g).abs() < 1e-8);
        assert!((th_row[i] - rep_dual2.total_drc.d2[i][i]).abs() < 1e-12);
        assert!((rep_dual2.total_drc.d2[i][i] - fd_hii).abs() < 2e-6);

        for (j, &th_ij) in th_row.iter().enumerate().skip(i + 1) {
            assert!((th_ij - rep_dual2.total_drc.d2[i][j]).abs() < 1e-12);
            let mut pp = base;
            let mut pm = base;
            let mut mp = base;
            let mut mm = base;
            pp[i] += h_h;
            pp[j] += h_h;
            pm[i] += h_h;
            pm[j] -= h_h;
            mp[i] -= h_h;
            mp[j] += h_h;
            mm[i] -= h_h;
            mm[j] -= h_h;
            let fd_hij =
                (eval_f64(pp) - eval_f64(pm) - eval_f64(mp) + eval_f64(mm)) / (4.0 * h_h * h_h);
            assert!((rep_dual2.total_drc.d2[i][j] - fd_hij).abs() < 2e-6);
        }
    }
}

#[test]
fn complete_frtb_sa_wrapper_bilateral_and_qccp_parity() {
    fn build_inputs<T: Real>(
        delta_s: T,
        cb_dirty: T,
        ead: T,
    ) -> (FrtbSbmSpec<T>, FrtbDrcSpec<T>, QccpSpec<T>) {
        let sbm = FrtbSbmSpec {
            profile: FrtbSbmRegulatoryProfile::BaselMar21,
            buckets: vec![FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::CsrNonSec,
                bucket_id: 3,
                delta_sensitivities: vec![delta_s],
                delta_risk_weights: vec![1.5],
                vega_sensitivities: vec![],
                vega_risk_weights: vec![],
                curvature_up_pnl: vec![T::zero()],
                curvature_down_pnl: vec![T::zero()],
                curvature_shock_weights: vec![0.0],
                intra_bucket_corr: vec![T::one()],
            }],
            inter_bucket_corr: vec![],
            exotic_residual_notionals: vec![T::from_f64(250.0)],
            other_residual_notionals: vec![T::from_f64(500.0)],
        };
        let drc = FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![make_pos(
                "cb_main",
                "corp_1",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                1.5,
                cb_inst(
                    true,
                    FrtbDrcSeniority::SeniorDebt,
                    T::from_f64(100.0),
                    cb_dirty,
                    T::from_f64(20.0),
                ),
            )],
        };
        let qccp = QccpSpec {
            profile: QccpRegulatoryProfile::BaselCre54,
            accounts: vec![QccpAccountEad {
                account_id: "house_1".into(),
                member_id: "cm_1".into(),
                identity: QccpSubAccountIdentity::House,
                ead,
                client_protection: None,
            }],
            default_funds: vec![QccpDefaultFund {
                member_id: "cm_1".into(),
                member_prefunded: T::from_f64(15.0),
                ccp_own_prefunded: T::from_f64(35.0),
            }],
            non_qccp_cap: None,
        };
        (sbm, drc, qccp)
    }

    let (sbm_f, drc_f, qccp_f) = build_inputs(4.0, 125.0, 120.0);
    let bilateral = try_compute_frtb_sa_complete(&sbm_f, &drc_f, None).unwrap();
    assert!(bilateral.qccp_report.is_none());
    assert!((bilateral.market_risk_capital - 13.8).abs() < 1e-12);
    assert_eq!(bilateral.total_capital, bilateral.market_risk_capital);

    let cleared = try_compute_frtb_sa_complete(&sbm_f, &drc_f, Some(&qccp_f)).unwrap();
    let k_cm = cleared.qccp_report.as_ref().unwrap().total_k_cm;
    assert_eq!(cleared.market_risk_capital, bilateral.market_risk_capital);
    assert!((cleared.total_capital - (13.8 + k_cm)).abs() < 1e-12);

    let (sbm_d, drc_d, qccp_d) = build_inputs(
        Dual2::<3>::variable(4.0, 0),
        Dual2::<3>::variable(125.0, 1),
        Dual2::<3>::variable(120.0, 2),
    );
    let cleared_d = try_compute_frtb_sa_complete(&sbm_d, &drc_d, Some(&qccp_d)).unwrap();
    assert_eq!(
        cleared_d.total_capital.val.to_bits(),
        cleared.total_capital.to_bits()
    );
    assert!((cleared_d.total_capital.d1[0] - 1.5).abs() < 1e-12);
    assert!((cleared_d.total_capital.d1[1] - 0.06).abs() < 1e-12);
    assert!(cleared_d.total_capital.d1[2] > 0.0);

    // Verify component error propagation
    let mut bad_drc = drc_f.clone();
    bad_drc.positions[0].position_id.clear();
    let err = try_compute_frtb_sa_complete(&sbm_f, &bad_drc, None).unwrap_err();
    assert!(matches!(err, FrtbSaCompleteError::Drc(_)));
    assert!(!err.to_string().is_empty());
}

#[test]
fn empty_drc_portfolio_is_smooth_zero_and_composes_cleanly() {
    let empty = FrtbDrcSpec::<f64> {
        profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
        positions: vec![],
    };
    let rep = try_compute_frtb_drc(&empty).unwrap();
    assert_eq!(rep.total_drc.to_bits(), 0.0_f64.to_bits());
    assert_eq!(rep.total_rwa.to_bits(), 0.0_f64.to_bits());
    assert!(!rep.non_differentiable);
    assert!(rep.kinks.is_empty());
    assert!(rep.buckets.is_empty());
}

#[test]
fn version_free_domain_aliases_compile_and_preserve_parity() {
    let sbm_spec = FrtbSbmSpec {
        profile: FrtbSbmRegulatoryProfile::BaselMar21,
        buckets: vec![FrtbSbmBucket {
            risk_class: FrtbSbmRiskClass::Girr,
            bucket_id: 1,
            delta_sensitivities: vec![3.0],
            delta_risk_weights: vec![2.0],
            vega_sensitivities: vec![],
            vega_risk_weights: vec![],
            curvature_up_pnl: vec![0.0],
            curvature_down_pnl: vec![0.0],
            curvature_shock_weights: vec![0.0],
            intra_bucket_corr: vec![1.0],
        }],
        inter_bucket_corr: Vec::<FrtbSbmInterBucketCorrelation<f64>>::new(),
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    };
    let sbm_rep: FrtbSbmReport<f64> = try_compute_frtb_sbm(&sbm_spec).unwrap();
    let _: FrtbSbmScenarioCharge<f64> = sbm_rep.medium.clone();
    let _: FrtbRraoReport<f64> = sbm_rep.rrao.clone();
    assert_eq!(FrtbSbmScenario::Medium, FrtbSbmScenarioV17::Medium);
    assert_eq!(FrtbSbmRiskType::Delta, FrtbSbmRiskTypeV17::Delta);
    assert!((sbm_rep.charge - 6.0).abs() < 1e-12);

    let qccp_spec = QccpSpec {
        profile: QccpRegulatoryProfile::NfraOrder4Annex10V17,
        accounts: vec![QccpAccountEad {
            account_id: "cli_1".into(),
            member_id: "m1".into(),
            identity: QccpSubAccountIdentity::Client,
            ead: 50.0,
            client_protection: Some(QccpClientProtection::Protected),
        }],
        default_funds: vec![QccpDefaultFund {
            member_id: "m1".into(),
            member_prefunded: 5.0,
            ccp_own_prefunded: 15.0,
        }],
        non_qccp_cap: None,
    };
    let q_rep: QccpReport<f64> = try_compute_qccp(&qccp_spec).unwrap();
    let _: &QccpMemberCharge<f64> = &q_rep.members[0];
    let combined: Result<FrtbSbmQccpReport<f64>, FrtbSbmQccpError> =
        try_compute_frtb_sbm_qccp(&sbm_spec, Some(&qccp_spec));
    assert!(combined.is_ok());

    let cva_spec = SaCvaSpec::new("USD", vec![], vec![]);
    let prep: Result<PreparedSaCva, SaCvaError> = prepare_sa_cva(&cva_spec);
    let prep = prep.unwrap();
    let mut ws = SaCvaWorkspace::new(&prep);
    let cva_rep: SaCvaReport<f64> = try_evaluate_sa_cva(
        &prep,
        SaCvaInput {
            cva: &[],
            hedges: &[],
        },
        &mut ws,
    )
    .unwrap();
    assert_eq!(cva_rep.total, 0.0);

    let hc = supervisory_collateral_haircuts(
        CollateralProfile::NfraOrder4_2023,
        &CollateralTerms {
            kind: CollateralKind::SovereignCgb,
            treatment: CollateralTreatment::SovereignHighGradeOrZeroRw,
            collateral_currency: "CNY".into(),
            exposure_currency: "CNY".into(),
            residual_maturity_years: 2.0,
            remargin_interval_business_days: 1,
            minimum_holding_period_business_days: 10,
        },
    )
    .unwrap();
    assert!(hc.eligible && hc.h_c > 0.0 && hc.h_fx == 0.0);

    let ccr_spec = SaCcrCapitalSpec {
        profile: RegulatoryProfile::NfraOrder4_2023,
        capital_ratio_requirement: 0.08,
        kva_hurdle_rate: 0.10,
        kva_horizon_years: 1.0,
        kva_discount_factor: 0.95,
        netting_sets: vec![SaCcrNettingSetSpec {
            netting_set_id: "ns1".into(),
            counterparty_id: "cp1".into(),
            cva_bucket_risk_weight: 0.02,
            counterparty_rw_ccr: 0.65,
            effective_maturity_years: 2.0,
            margin: None,
            trades: vec![SaCcrCapitalTrade {
                trade_id: "t1".into(),
                netting_set_id: "ns1".into(),
                asset_class: SaCcrCapitalAssetClass::InterestRate,
                hedging_set: "CNY".into(),
                risk_factor_id: "CNY_IRS_5Y".into(),
                credit_or_equity_rating_bucket: 0,
                adjusted_notional_reporting: 1_000.0,
                supervisory_delta_sign: 1.0,
                option_kind: SaCcrOptionKind::Linear,
                option_underlying_price: 0.0,
                option_strike: 0.0,
                option_volatility_override: None,
                start_years: 0.0,
                end_years: 2.0,
                mtm_reporting: 10.0,
            }],
        }],
        frtb_positions: vec![],
        caps: SaCcrCapitalCaps {
            max_total_ead: None,
            max_total_rwa: None,
            max_leverage_exposure: None,
        },
    };
    let ccr_rep: SaCcrCapitalReport<f64> = try_evaluate_sa_ccr_capital(&ccr_spec).unwrap();
    assert!(ccr_rep.total_rwa > 0.0);
}

#[test]
fn matched_gross_jtd_keeps_the_small_unhedged_position() {
    let x = Dual2::<1>::variable(1., 0);
    let size = Dual2::from_f64(1e26);
    for side in [true, false] {
        let mut book = FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![],
        };
        let mut eligible = Vec::new();
        for (id, long, v) in [("a", true, size), ("b", side, x), ("c", false, size)] {
            book.positions.push(make_pos(
                id,
                "issuer",
                FrtbDrcBucket::Corporates,
                FrtbDrcCreditQuality::Bbb,
                2.,
                eq_inst(long, v, false),
            ));
            eligible.push(FrtbDrcPositionV16 {
                position_id: id.into(),
                obligor_id: "issuer".into(),
                seniority: "equity".into(),
                eligible_netting_set_id: Some("same".into()),
                exposure: FrtbDrcObligor {
                    bucket_id: 1,
                    notional: if long { v } else { -v },
                    mark_to_market_pnl: Dual2::zero(),
                    lgd: 1.,
                    maturity: 2.,
                    default_risk_weight: 0.06,
                },
            });
        }
        let r = try_compute_frtb_drc(&book).unwrap();
        let l = try_compute_frtb_drc_v16(&eligible).unwrap();
        assert_eq!(
            r.obligors[0].net_long_jtd.into_parts(),
            (if side { x } else { Dual2::zero() }).into_parts()
        );
        assert_eq!(
            r.obligors[0].net_abs_short_jtd.into_parts(),
            (if side { Dual2::zero() } else { x }).into_parts()
        );
        assert!(
            !r.kinks
                .iter()
                .any(|k| k.kind == FrtbDrcKinkKind::ObligorNettingZeroTie)
        );
        assert_eq!(
            r.total_drc.into_parts(),
            (if side { x * 0.06 } else { Dual2::zero() }).into_parts()
        );
        assert_eq!(l.capital.into_parts(), r.total_drc.into_parts());
    }
}

#[test]
fn residual_charge_survives_a_zero_or_small_different_rating() {
    let x = Dual2::<1>::variable(1., 0);
    let pos = |n: &str, quality, long, v| {
        make_pos(
            n,
            n,
            FrtbDrcBucket::Corporates,
            quality,
            2.,
            eq_inst(long, v, false),
        )
    };
    let bbb = FrtbDrcCreditQuality::Bbb;
    for offset in [0., 1.] {
        let book = FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![
                pos("a", bbb, true, x * 1e22),
                pos("b", bbb, false, Dual2::from_f64(1e42)),
                pos(
                    "c",
                    FrtbDrcCreditQuality::Defaulted,
                    true,
                    Dual2::from_f64(offset),
                ),
            ],
        };
        // At S >> L, WL − L WS/(L+S) = (1−.06) offset + .06 L²/(L+S).
        let r = try_compute_frtb_drc(&book).unwrap().total_drc;
        assert!((r.val - (6. + 0.94 * offset)).abs() < 1e-13);
        assert!((r.d1[0] - 12.).abs() < 1e-13);
        assert!((r.d2[0][0] - 12.).abs() < 1e-13);
    }
}

#[test]
fn convertible_default_loss_combines_stripped_debt_with_separate_equity_option() {
    // MAR22.14 FAQ 2. At 100% LGD the debt and option losses add to dirty value.
    let c = Dual2::<1>::from_f64;
    let option = Dual2::variable(2., 0);
    for face in [100., 1e26] {
        let instruments = [
            cb_inst(
                true,
                FrtbDrcSeniority::NonSeniorDebt,
                c(face),
                c(3.),
                option,
            ),
            eq_inst(true, option, false),
        ];
        let book = FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: instruments
                .into_iter()
                .enumerate()
                .map(|(i, inst)| {
                    make_pos(
                        &i.to_string(),
                        "issuer",
                        FrtbDrcBucket::Corporates,
                        FrtbDrcCreditQuality::Bbb,
                        2.,
                        inst,
                    )
                })
                .collect(),
        };
        let report = try_compute_frtb_drc(&book).unwrap();
        assert_eq!(
            report.positions[0].raw_jtd.into_parts(),
            (c(3.) - option).into_parts()
        );
        assert_eq!(
            report.obligors[0].net_long_jtd.into_parts(),
            c(3.).into_parts()
        );
        assert_eq!(report.total_drc.into_parts(), c(3. * 0.06).into_parts());
    }
}
