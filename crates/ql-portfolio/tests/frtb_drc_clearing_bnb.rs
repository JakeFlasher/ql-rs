mod common;

use ql_portfolio::*;
use ql_time::Date;
use ql_xva::{
    FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcInstrumentKind, FrtbDrcKinkKind, FrtbDrcPosition,
    FrtbDrcRegulatoryProfile, FrtbDrcSeniority, FrtbDrcSpec, FrtbSbmBucket,
    FrtbSbmInterBucketCorrelation, FrtbSbmRegulatoryProfile, FrtbSbmRiskClass, FrtbSbmSpec,
    QccpAccountEad, QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile, QccpSpec,
    QccpSubAccountIdentity,
};
use std::collections::BTreeSet;

fn base_context_2q() -> QccpClearingFrtbContext {
    QccpClearingFrtbContext {
        as_of: Date::from_ymd(2026, 3, 16).unwrap(),
        scenario_tag: "Medium".into(),
        reporting_currency: "USD".into(),
        parameter_version: "mar21-mar22-cre54".into(),
        quotes: vec![
            QccpClearingQuoteCoordinate {
                id: "csr-spread".into(),
                raw_value: 0.012,
                unit: 0.0001,
                display_bump: 1.0,
            },
            QccpClearingQuoteCoordinate {
                id: "eq-vol-spot".into(),
                raw_value: 0.018,
                unit: 0.0001,
                display_bump: 1.0,
            },
        ],
    }
}

fn base_sbm_spec() -> FrtbSbmSpec<f64> {
    let bucket_girr_1 = FrtbSbmBucket {
        risk_class: FrtbSbmRiskClass::Girr,
        bucket_id: 1,
        delta_sensitivities: vec![10.0, -4.0],
        delta_risk_weights: vec![0.015, 0.018],
        vega_sensitivities: vec![2.5, 1.2],
        vega_risk_weights: vec![0.20, 0.25],
        curvature_up_pnl: vec![-0.06, -0.02],
        curvature_down_pnl: vec![-0.10, -0.04],
        curvature_shock_weights: vec![0.015, 0.018],
        intra_bucket_corr: vec![1.0, 0.65, 0.65, 1.0],
    };
    let bucket_girr_2 = FrtbSbmBucket {
        risk_class: FrtbSbmRiskClass::Girr,
        bucket_id: 2,
        delta_sensitivities: vec![6.0],
        delta_risk_weights: vec![0.020],
        vega_sensitivities: vec![1.5],
        vega_risk_weights: vec![0.22],
        curvature_up_pnl: vec![-0.03],
        curvature_down_pnl: vec![-0.06],
        curvature_shock_weights: vec![0.020],
        intra_bucket_corr: vec![1.0],
    };
    let bucket_csr = FrtbSbmBucket {
        risk_class: FrtbSbmRiskClass::CsrNonSec,
        bucket_id: 1,
        delta_sensitivities: vec![7.0, 3.5],
        delta_risk_weights: vec![0.03, 0.04],
        vega_sensitivities: vec![1.0, 0.8],
        vega_risk_weights: vec![0.30, 0.30],
        curvature_up_pnl: vec![-0.05, -0.02],
        curvature_down_pnl: vec![-0.08, -0.04],
        curvature_shock_weights: vec![0.03, 0.04],
        intra_bucket_corr: vec![1.0, 0.45, 0.45, 1.0],
    };
    FrtbSbmSpec {
        profile: FrtbSbmRegulatoryProfile::BaselMar21,
        buckets: vec![bucket_girr_1, bucket_girr_2, bucket_csr],
        inter_bucket_corr: vec![FrtbSbmInterBucketCorrelation {
            risk_class: FrtbSbmRiskClass::Girr,
            left_bucket: 1,
            right_bucket: 2,
            rho: 0.35,
        }],
        exotic_residual_notionals: vec![30.0],
        other_residual_notionals: vec![80.0],
    }
}

fn base_qccp_spec() -> QccpSpec<f64> {
    QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: 100.0,
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-prot".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 90.0,
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprot".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 110.0,
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: 14.0,
                ccp_own_prefunded: 25.0,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: 11.0,
                ccp_own_prefunded: 25.0,
            },
        ],
        non_qccp_cap: None,
    }
}

fn base_fixture_2q() -> FrtbDrcClearingBnbSpec<2> {
    FrtbDrcClearingBnbSpec {
        context: base_context_2q(),
        sbm: base_sbm_spec(),
        drc: FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![
                FrtbDrcPosition {
                    position_id: "cb-corp-a".into(),
                    obligor_id: "corp-a".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.9,
                    instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                        is_long: true,
                        debt_seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 100.0,
                        dirty_market_value: 140.0,
                        embedded_conversion_option_value: 50.0,
                    },
                },
                FrtbDrcPosition {
                    position_id: "bond-corp-b".into(),
                    obligor_id: "corp-b".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.75,
                    instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                        is_long: true,
                        seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 80.0,
                        mtm_pnl: 2.0,
                    },
                },
            ],
        },
        drc_overlays: vec![
            FrtbDrcHedgeOverlay {
                overlay_id: "none".into(),
                legs: vec![],
                execution_carry_cost: 0.0,
            },
            FrtbDrcHedgeOverlay {
                overlay_id: "eq-put-a".into(),
                legs: vec![FrtbDrcHedgeLegSpec {
                    leg_id: "put-corp-a".into(),
                    obligor_id: "corp-a".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 0.9,
                    protection_notional: 65.0,
                }],
                execution_carry_cost: 1.10,
            },
            FrtbDrcHedgeOverlay {
                overlay_id: "heavy-cds-a".into(),
                legs: vec![FrtbDrcHedgeLegSpec {
                    leg_id: "cds-corp-a".into(),
                    obligor_id: "corp-a".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    maturity_years: 0.9,
                    protection_notional: 155.0,
                }],
                execution_carry_cost: 3.20,
            },
        ],
        qccp: base_qccp_spec(),
        axes: FrtbDrcClearingAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
            compression_lots: vec![0, 1, 2],
            drc_hedge_overlays: vec![0, 1, 2],
            quote_hedges: vec![
                vec![-0.012, -0.018],
                vec![0.0, 0.0],
                vec![0.04, 0.04],
                vec![0.18, 0.18],
            ],
            client_account_routes: vec![None, Some(0), Some(2)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    }
}

#[test]
fn same_risk_weight_and_extreme_hedges_preserve_leaf_charges_and_enclosures() {
    for (long, short, charge) in [(1e22, 1e42, 6.0), (1e308, 1e308, 3e306)] {
        let mut s = base_fixture_2q();
        for q in &mut s.context.quotes {
            q.unit = 1.0;
        }
        for (i, p) in s.drc.positions.iter_mut().enumerate() {
            p.credit_quality = FrtbDrcCreditQuality::Bbb;
            p.maturity_years = 1.;
            p.instrument = FrtbDrcInstrumentKind::CashEquity {
                is_long: i == 0,
                market_value: if i == 0 { long } else { short },
                quarter_year_horizon: false,
            };
        }
        s.axes.quote_hedges.truncate(1);
        s.axes.routes.truncate(1);
        s.axes.books.truncate(1);
        s.axes.compression_lots.truncate(1);
        s.axes.drc_hedge_overlays.truncate(1);
        s.drc_overlays.truncate(1);
        let prepared = prepare_frtb_drc_clearing_bnb(&s).unwrap();
        let ex = solve_frtb_drc_clearing_exhaustive(&prepared, usize::MAX).unwrap();
        let bnb = solve_frtb_drc_clearing_bnb(&prepared, usize::MAX).unwrap();
        let winner = bnb.winner.as_ref().unwrap();
        assert!((winner.drc.total_drc.val / charge - 1.).abs() < 1e-13);
        assert!(winner.drc_enclosure.contains(winner.drc.total_drc.val));
        assert!(
            compare_frtb_drc_clearing_reports(&ex, &bnb)
                .unwrap()
                .financial_bits_equal
        );
    }
}

#[test]
fn mar22_11_convertible_bond_option_stripping_changes_optimal_hedge_and_route() {
    // Deep ITM SeniorDebt CB: face=100, dirty=145, conversion_option=55 (maturity 1Y, Bb RW=15%).
    // MAR22.11 stripped floor = 90 -> mtm_pnl = -10 -> raw_jtd = 0.75*100 - 10 = 65.0.
    // Unstripped naive debt (mtm_pnl = +45) -> raw_jtd = 0.75*100 + 45 = 120.0.
    let mut stripped = base_fixture_2q();
    stripped.drc.positions = vec![FrtbDrcPosition {
        position_id: "cb-itm".into(),
        obligor_id: "cb-issuer".into(),
        bucket: FrtbDrcBucket::Corporates,
        credit_quality: FrtbDrcCreditQuality::Bb,
        sovereign_zero_rw_exempt: false,
        maturity_years: 1.0,
        instrument: FrtbDrcInstrumentKind::ConvertibleBond {
            is_long: true,
            debt_seniority: FrtbDrcSeniority::SeniorDebt,
            face_notional: 100.0,
            dirty_market_value: 145.0,
            embedded_conversion_option_value: 55.0,
        },
    }];
    stripped.drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "floor-sized-cds".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "cds-floor".into(),
                obligor_id: "cb-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::SeniorDebt,
                maturity_years: 1.0,
                protection_notional: 88.0, // short JTD = 66.0 >= 65.0 stripped long JTD
            }],
            execution_carry_cost: 0.90,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "dirty-sized-cds".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "cds-dirty".into(),
                obligor_id: "cb-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::SeniorDebt,
                maturity_years: 1.0,
                protection_notional: 162.0, // short JTD = 121.5 >= 120.0 unstripped JTD
            }],
            execution_carry_cost: 3.40,
        },
    ];
    stripped.axes = FrtbDrcClearingAxes {
        routes: vec![
            QccpClearingFrtbRoute::Bilateral,
            QccpClearingFrtbRoute::Qccp,
        ],
        books: vec![QccpClearingFrtbBook::Trading],
        compression_lots: vec![0],
        drc_hedge_overlays: vec![0, 1],
        quote_hedges: vec![vec![-0.012, -0.018], vec![0.0, 0.0]],
        client_account_routes: vec![None],
        default_fund_routes: vec![0],
    };

    let mut unstripped = stripped.clone();
    unstripped.drc.positions[0].instrument = FrtbDrcInstrumentKind::CreditOrDebt {
        is_long: true,
        seniority: FrtbDrcSeniority::SeniorDebt,
        face_notional: 100.0,
        mtm_pnl: 45.0,
    };

    let p_strip = prepare_frtb_drc_clearing_bnb(&stripped).unwrap();
    let ex_strip = solve_frtb_drc_clearing_exhaustive(&p_strip, usize::MAX).unwrap();
    let bnb_strip = solve_frtb_drc_clearing_bnb(&p_strip, usize::MAX).unwrap();
    assert!(
        compare_frtb_drc_clearing_reports(&ex_strip, &bnb_strip)
            .unwrap()
            .financial_bits_equal
    );

    let p_unstrip = prepare_frtb_drc_clearing_bnb(&unstripped).unwrap();
    let ex_unstrip = solve_frtb_drc_clearing_exhaustive(&p_unstrip, usize::MAX).unwrap();
    let bnb_unstrip = solve_frtb_drc_clearing_bnb(&p_unstrip, usize::MAX).unwrap();
    assert!(
        compare_frtb_drc_clearing_reports(&ex_unstrip, &bnb_unstrip)
            .unwrap()
            .financial_bits_equal
    );

    let w_strip = bnb_strip.winner.as_ref().unwrap();
    let w_unstrip = bnb_unstrip.winner.as_ref().unwrap();
    // Stripped CB selects lean floor-sized CDS; unstripped debt is forced into expensive dirty-sized CDS.
    assert_eq!(w_strip.decision.overlay_id, "floor-sized-cds");
    assert_eq!(w_unstrip.decision.overlay_id, "dirty-sized-cds");
    assert!((w_strip.drc_gross_long_jtd.val - 65.0).abs() < 1e-3);
    assert!((w_unstrip.drc_gross_long_jtd.val - 120.0).abs() < 1e-2);

    // Under a QCCP clearing mandate with only the floor-sized overlay and a regulatory capital cap,
    // MAR22.11 option-stripping renders QCCP clearing feasible whereas unstripped debt breaches the cap.
    let mut qccp_strip = stripped.clone();
    qccp_strip.axes.routes = vec![QccpClearingFrtbRoute::Qccp];
    qccp_strip.axes.drc_hedge_overlays = vec![0];
    let q_strip_val = solve_frtb_drc_clearing_bnb(
        &prepare_frtb_drc_clearing_bnb(&qccp_strip).unwrap(),
        usize::MAX,
    )
    .unwrap()
    .winner
    .unwrap()
    .qccp_capital
    .unwrap()
    .val;

    let mut qccp_unstrip = unstripped.clone();
    qccp_unstrip.axes.routes = vec![QccpClearingFrtbRoute::Qccp];
    qccp_unstrip.axes.drc_hedge_overlays = vec![0];
    let q_unstrip_val = solve_frtb_drc_clearing_bnb(
        &prepare_frtb_drc_clearing_bnb(&qccp_unstrip).unwrap(),
        usize::MAX,
    )
    .unwrap()
    .winner
    .unwrap()
    .qccp_capital
    .unwrap()
    .val;
    assert!(q_unstrip_val > q_strip_val + 7.5);

    let cap = 0.5 * (q_strip_val + q_unstrip_val);
    qccp_strip.capital_cap = Some(cap);
    qccp_unstrip.capital_cap = Some(cap);
    let r_q_strip = solve_frtb_drc_clearing_bnb(
        &prepare_frtb_drc_clearing_bnb(&qccp_strip).unwrap(),
        usize::MAX,
    )
    .unwrap();
    let r_q_unstrip = solve_frtb_drc_clearing_bnb(
        &prepare_frtb_drc_clearing_bnb(&qccp_unstrip).unwrap(),
        usize::MAX,
    )
    .unwrap();
    assert_eq!(
        r_q_strip.status,
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    );
    assert_eq!(
        r_q_unstrip.status,
        QccpClearingFrtbSearchStatus::InfeasibleGrid
    );
}

#[test]
fn mar22_21_ferrers_seniority_netting_selects_junior_short_and_rejects_senior_short_on_equity() {
    // 1. SeniorDebt CB long (rank 2, JTD = 75.0, Bb RW = 15% -> unhedged DRC = 11.25):
    //    - CoveredBond short (rank 3 > 2) CANNOT net intra-obligor, leaving net_long = 75, net_short = 75, WtS = 0.5, DRC = 5.625.
    //    - Equity short (rank 0 <= 2) nets 100% intra-obligor to net_long = 0, DRC = 0.0!
    let mut cb_spec = base_fixture_2q();
    cb_spec.drc.positions = vec![FrtbDrcPosition {
        position_id: "sr-cb".into(),
        obligor_id: "issuer-1".into(),
        bucket: FrtbDrcBucket::Corporates,
        credit_quality: FrtbDrcCreditQuality::Bb,
        sovereign_zero_rw_exempt: false,
        maturity_years: 1.0,
        instrument: FrtbDrcInstrumentKind::ConvertibleBond {
            is_long: true,
            debt_seniority: FrtbDrcSeniority::SeniorDebt,
            face_notional: 100.0,
            dirty_market_value: 120.0,
            embedded_conversion_option_value: 20.0,
        },
    }];
    cb_spec.drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "unhedged".into(),
            legs: vec![],
            execution_carry_cost: 0.0,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "covered-bond-short".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "cov-short".into(),
                obligor_id: "issuer-1".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::CoveredBond,
                maturity_years: 1.0,
                protection_notional: 300.0, // LGD 0.25 * 300 = 75.0
            }],
            execution_carry_cost: 0.80,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "equity-short".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "eq-short".into(),
                obligor_id: "issuer-1".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::Equity,
                maturity_years: 1.0,
                protection_notional: 76.0,
            }],
            execution_carry_cost: 1.20,
        },
    ];
    cb_spec.axes = FrtbDrcClearingAxes {
        routes: vec![QccpClearingFrtbRoute::Bilateral],
        books: vec![QccpClearingFrtbBook::Trading],
        compression_lots: vec![0],
        drc_hedge_overlays: vec![0, 1, 2],
        quote_hedges: vec![vec![-0.012, -0.018]],
        client_account_routes: vec![None],
        default_fund_routes: vec![0],
    };

    let p_cb = prepare_frtb_drc_clearing_bnb(&cb_spec).unwrap();
    let ex_cb = solve_frtb_drc_clearing_exhaustive(&p_cb, usize::MAX).unwrap();
    let bnb_cb = solve_frtb_drc_clearing_bnb(&p_cb, usize::MAX).unwrap();
    assert!(
        compare_frtb_drc_clearing_reports(&ex_cb, &bnb_cb)
            .unwrap()
            .financial_bits_equal
    );
    let w_cb = bnb_cb.winner.as_ref().unwrap();
    assert_eq!(w_cb.decision.overlay_id, "equity-short");
    assert_eq!(w_cb.drc.total_drc.val, 0.0);
    assert_eq!(w_cb.drc.obligors[0].net_long_jtd.val, 0.0);

    let cov_leaf = evaluate_frtb_drc_clearing_decision(&p_cb, 1)
        .unwrap()
        .unwrap();
    assert_eq!(cov_leaf.decision.overlay_id, "covered-bond-short");
    assert!((cov_leaf.drc.obligors[0].net_long_jtd.val - 75.0).abs() < 1e-12);
    assert!((cov_leaf.drc.total_drc.val - 5.625).abs() < 1e-12);

    // 2. CashEquity long (rank 0, MV = 100, B RW = 30% -> unhedged DRC = 30.0):
    //    - SeniorDebt CDS short (rank 2 > 0) CANNOT offset CashEquity long intra-obligor
    //      (net_long = 100, WtS = 0.5, DRC = 15.0 + carry 18.0 = 33.0 > 30.0 unhedged -> rejected!).
    let mut eq_spec = cb_spec.clone();
    eq_spec.drc.positions = vec![FrtbDrcPosition {
        position_id: "cash-eq-long".into(),
        obligor_id: "issuer-2".into(),
        bucket: FrtbDrcBucket::Corporates,
        credit_quality: FrtbDrcCreditQuality::B,
        sovereign_zero_rw_exempt: false,
        maturity_years: 1.0,
        instrument: FrtbDrcInstrumentKind::CashEquity {
            is_long: true,
            market_value: 100.0,
            quarter_year_horizon: false,
        },
    }];
    eq_spec.drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "unhedged".into(),
            legs: vec![],
            execution_carry_cost: 0.0,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "senior-cds-short".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "sr-cds-2".into(),
                obligor_id: "issuer-2".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::B,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::SeniorDebt,
                maturity_years: 1.0,
                protection_notional: 133.333_333_333_333_34, // short JTD = 100.0
            }],
            execution_carry_cost: 18.0,
        },
    ];
    eq_spec.axes.drc_hedge_overlays = vec![0, 1];

    let p_eq = prepare_frtb_drc_clearing_bnb(&eq_spec).unwrap();
    let ex_eq = solve_frtb_drc_clearing_exhaustive(&p_eq, usize::MAX).unwrap();
    let bnb_eq = solve_frtb_drc_clearing_bnb(&p_eq, usize::MAX).unwrap();
    assert!(
        compare_frtb_drc_clearing_reports(&ex_eq, &bnb_eq)
            .unwrap()
            .financial_bits_equal
    );
    // Optimizer rejects senior CDS overlay against CashEquity long because Ferrers seniority forbids netting.
    assert_eq!(
        bnb_eq.winner.as_ref().unwrap().decision.overlay_id,
        "unhedged"
    );
    let sr_cds_leaf = evaluate_frtb_drc_clearing_decision(&p_eq, 1)
        .unwrap()
        .unwrap();
    assert!((sr_cds_leaf.drc.obligors[0].net_long_jtd.val - 100.0).abs() < 1e-12);
    assert!((sr_cds_leaf.drc.total_drc.val - 15.0).abs() < 1e-12);
}

#[test]
fn nfra_order4_annex14_sovereign_zero_rw_exemption_vs_basel_mar22_rejection() {
    let mut nfra_spec = base_fixture_2q();
    nfra_spec.sbm.profile = FrtbSbmRegulatoryProfile::NfraOrder4Annex14V17;
    nfra_spec.qccp.profile = QccpRegulatoryProfile::NfraOrder4Annex10V17;
    nfra_spec.drc = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
        positions: vec![FrtbDrcPosition {
            position_id: "cgb-10y".into(),
            obligor_id: "central-govt".into(),
            bucket: FrtbDrcBucket::Sovereigns,
            credit_quality: FrtbDrcCreditQuality::Aa,
            sovereign_zero_rw_exempt: true,
            maturity_years: 1.0,
            instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                is_long: true,
                seniority: FrtbDrcSeniority::SeniorDebt,
                face_notional: 500.0,
                mtm_pnl: 0.0,
            },
        }],
    };
    nfra_spec.drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "no-sov-cds".into(),
            legs: vec![],
            execution_carry_cost: 0.0,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "sov-cds".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "sov-prot".into(),
                obligor_id: "central-govt".into(),
                bucket: FrtbDrcBucket::Sovereigns,
                credit_quality: FrtbDrcCreditQuality::Aa,
                sovereign_zero_rw_exempt: true,
                seniority: FrtbDrcSeniority::SeniorDebt,
                maturity_years: 1.0,
                protection_notional: 500.0,
            }],
            execution_carry_cost: 2.0,
        },
    ];
    nfra_spec.axes.drc_hedge_overlays = vec![0, 1];

    let p_nfra = prepare_frtb_drc_clearing_bnb(&nfra_spec).unwrap();
    let ex_nfra = solve_frtb_drc_clearing_exhaustive(&p_nfra, usize::MAX).unwrap();
    let bnb_nfra = solve_frtb_drc_clearing_bnb(&p_nfra, usize::MAX).unwrap();
    let parity = compare_frtb_drc_clearing_reports(&ex_nfra, &bnb_nfra).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    let mut relabeled = bnb_nfra.clone();
    relabeled.winner.as_mut().unwrap().sbm.profile = FrtbSbmRegulatoryProfile::BaselMar21;
    assert!(
        !compare_frtb_drc_clearing_reports(&ex_nfra, &relabeled)
            .unwrap()
            .financial_bits_equal
    );
    let w_nfra = bnb_nfra.winner.as_ref().unwrap();
    assert_eq!(w_nfra.decision.overlay_id, "no-sov-cds");
    assert_eq!(w_nfra.drc.obligors[0].default_risk_weight, 0.0);
    assert_eq!(w_nfra.drc.total_drc.val, 0.0);

    // Without the exemption (Aa = 2% RW on 375 JTD = 7.50 DRC), DRC is strictly positive and
    // sovereign CDS protection (carry 2.0 < 7.50 DRC saved) becomes optimal.
    let mut non_exempt = nfra_spec.clone();
    non_exempt.drc.positions[0].sovereign_zero_rw_exempt = false;
    non_exempt.drc_overlays[1].legs[0].sovereign_zero_rw_exempt = false;
    let p_non_ex = prepare_frtb_drc_clearing_bnb(&non_exempt).unwrap();
    let w_non_ex = solve_frtb_drc_clearing_bnb(&p_non_ex, usize::MAX)
        .unwrap()
        .winner
        .unwrap();
    assert_eq!(w_non_ex.decision.overlay_id, "sov-cds");

    // BaselMar22 rejects sovereign_zero_rw_exempt on base positions AND on active overlay legs.
    let mut basel_base = nfra_spec.clone();
    basel_base.drc.profile = FrtbDrcRegulatoryProfile::BaselMar22;
    let err_base = prepare_frtb_drc_clearing_bnb(&basel_base).unwrap_err();
    assert!(matches!(
        err_base,
        FrtbDrcClearingBnbError::InvalidInput(ref msg) if msg.contains("InvalidSovereignExemption")
    ));

    let mut basel_overlay_only = nfra_spec.clone();
    basel_overlay_only.drc.profile = FrtbDrcRegulatoryProfile::BaselMar22;
    basel_overlay_only.drc.positions.clear();
    basel_overlay_only.axes.drc_hedge_overlays = vec![1];
    let err_ov = prepare_frtb_drc_clearing_bnb(&basel_overlay_only).unwrap_err();
    assert!(matches!(
        err_ov,
        FrtbDrcClearingBnbError::InvalidInput(ref msg) if msg.contains("InvalidSovereignExemption")
    ));
}

#[test]
fn capital_cap_is_inclusive_at_the_exact_leaf_charge() {
    let mut s = base_fixture_2q();
    s.axes.routes = vec![QccpClearingFrtbRoute::Qccp];
    let p = prepare_frtb_drc_clearing_bnb(&s).unwrap();
    let w = evaluate_frtb_drc_clearing_decision(&p, 0).unwrap().unwrap();
    let charge = w.qccp_capital.unwrap().val;
    for (cap, feasible) in [(charge, true), (charge.next_down(), false)] {
        s.capital_cap = Some(cap);
        let p = prepare_frtb_drc_clearing_bnb(&s).unwrap();
        let leaf = evaluate_frtb_drc_clearing_decision(&p, 0).unwrap();
        let ex = solve_frtb_drc_clearing_exhaustive(&p, 1).unwrap();
        let bnb = solve_frtb_drc_clearing_bnb(&p, 1).unwrap();
        assert_eq!(leaf.is_some(), feasible);
        assert_eq!(ex.winner.is_some(), feasible);
        assert_eq!(bnb.winner.is_some(), feasible);
    }
}

#[test]
fn capital_cap_feasibility_infeasibility_and_budget_limited_prefix() {
    let spec = base_fixture_2q();
    let unhedged_cap = {
        let mut s = spec.clone();
        s.axes.drc_hedge_overlays = vec![0];
        let p = prepare_frtb_drc_clearing_bnb(&s).unwrap();
        solve_frtb_drc_clearing_bnb(&p, usize::MAX)
            .unwrap()
            .winner
            .unwrap()
            .market_risk_capital
            .val
    };
    let hedged_cap = {
        let mut s = spec.clone();
        s.axes.drc_hedge_overlays = vec![1];
        let p = prepare_frtb_drc_clearing_bnb(&s).unwrap();
        solve_frtb_drc_clearing_bnb(&p, usize::MAX)
            .unwrap()
            .winner
            .unwrap()
            .market_risk_capital
            .val
    };
    assert!(unhedged_cap > hedged_cap + 2.0);

    // 1. Selective capital_cap prunes unhedged subtrees and certifies a DRC-hedged GlobalGridOptimum.
    let mut capped = spec.clone();
    capped.capital_cap = Some(0.5 * (hedged_cap + unhedged_cap));
    let p_cap = prepare_frtb_drc_clearing_bnb(&capped).unwrap();
    let ex_cap = solve_frtb_drc_clearing_exhaustive(&p_cap, usize::MAX).unwrap();
    let bnb_cap = solve_frtb_drc_clearing_bnb(&p_cap, usize::MAX).unwrap();
    assert_eq!(
        bnb_cap.status,
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    );
    assert_ne!(
        bnb_cap.winner.as_ref().unwrap().decision.drc_hedge_overlay,
        0
    );
    let parity_cap = compare_frtb_drc_clearing_reports(&ex_cap, &bnb_cap).unwrap();
    assert_eq!(parity_cap.parity_diff, 0.0);
    assert!(parity_cap.financial_bits_equal);

    // 2. Tight capital_cap = Some(0.0) certifies InfeasibleGrid without fallback.
    let mut infeasible = spec.clone();
    infeasible.capital_cap = Some(0.0);
    let p_inf = prepare_frtb_drc_clearing_bnb(&infeasible).unwrap();
    let ex_inf = solve_frtb_drc_clearing_exhaustive(&p_inf, usize::MAX).unwrap();
    let bnb_inf = solve_frtb_drc_clearing_bnb(&p_inf, usize::MAX).unwrap();
    assert_eq!(bnb_inf.status, QccpClearingFrtbSearchStatus::InfeasibleGrid);
    assert!(bnb_inf.winner.is_none());
    assert_eq!(
        bnb_inf.priced_leaves + bnb_inf.pruned_leaves,
        bnb_inf.full_cardinality
    );
    assert_eq!(bnb_inf.uncertified_nodes, 0);
    assert!(bnb_inf.search_domain_lower_bound.unwrap() > 0.0);
    let parity_inf = compare_frtb_drc_clearing_reports(&ex_inf, &bnb_inf).unwrap();
    assert_eq!(parity_inf.parity_diff, 0.0);
    assert!(parity_inf.financial_bits_equal);

    // 3. BudgetLimited prefix search tracks uncertified_nodes and rejects global parity claims.
    let p_full = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
    let budget = 29;
    let pref_ex = solve_frtb_drc_clearing_exhaustive(&p_full, budget).unwrap();
    let pref_bnb = solve_frtb_drc_clearing_bnb(&p_full, budget).unwrap();
    assert_eq!(pref_bnb.status, QccpClearingFrtbSearchStatus::BudgetLimited);
    assert_eq!(pref_bnb.searched_prefix, budget);
    assert_eq!(pref_bnb.uncertified_nodes, p_full.cardinality() - budget);
    assert_eq!(
        pref_ex.winner.as_ref().unwrap().decision,
        pref_bnb.winner.as_ref().unwrap().decision
    );
    assert!(matches!(
        compare_frtb_drc_clearing_reports(&pref_ex, &pref_bnb).unwrap_err(),
        FrtbDrcClearingBnbError::UncertifiedBound(_)
    ));
}

#[test]
fn outward_rounded_leaf_and_subtree_enclosures_are_sound_across_all_feasible_leaves() {
    let mut spec = base_fixture_2q();
    spec.drc.positions.push(FrtbDrcPosition {
        position_id: "muni-bond".into(),
        obligor_id: "muni-1".into(),
        bucket: FrtbDrcBucket::LocalGovernmentsMunicipalities,
        credit_quality: FrtbDrcCreditQuality::A,
        sovereign_zero_rw_exempt: false,
        maturity_years: 0.6,
        instrument: FrtbDrcInstrumentKind::CreditOrDebt {
            is_long: true,
            seniority: FrtbDrcSeniority::CoveredBond,
            face_notional: 120.0,
            mtm_pnl: -1.5,
        },
    });
    spec.drc.positions.push(FrtbDrcPosition {
        position_id: "corp-eq".into(),
        obligor_id: "corp-c".into(),
        bucket: FrtbDrcBucket::Corporates,
        credit_quality: FrtbDrcCreditQuality::B,
        sovereign_zero_rw_exempt: false,
        maturity_years: 0.2,
        instrument: FrtbDrcInstrumentKind::CashEquity {
            is_long: true,
            market_value: 45.0,
            quarter_year_horizon: true,
        },
    });

    let prepared = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
    assert_eq!(prepared.cardinality(), 864);
    assert_eq!(
        prepared.topology_digest(),
        prepare_frtb_drc_clearing_bnb(&spec)
            .unwrap()
            .topology_digest()
    );

    let baseline = solve_frtb_drc_clearing_exhaustive(&prepared, usize::MAX).unwrap();
    let optimized = solve_frtb_drc_clearing_bnb(&prepared, usize::MAX).unwrap();
    assert_eq!(optimized.proof_scope, FRTB_DRC_CLEARING_PROOF_SCOPE);
    assert!(optimized.pruned_leaves > 700);
    let parity = compare_frtb_drc_clearing_reports(&baseline, &optimized).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);

    let domain_lo = optimized.search_domain_lower_bound.unwrap();
    let mut seen_decisions = BTreeSet::new();
    for rank in 0..prepared.cardinality() {
        let leaf = evaluate_frtb_drc_clearing_decision(&prepared, rank)
            .unwrap()
            .unwrap();
        assert!(leaf.financial_bits_equal);
        assert!(leaf.interval_proof.contains(leaf.objective.val));
        assert!(leaf.interval_proof.lo() < leaf.objective.val);
        assert!(leaf.objective.val < leaf.interval_proof.hi());
        assert_eq!(
            leaf.interval_proof.endpoints(),
            (leaf.interval_proof.lo(), leaf.interval_proof.hi())
        );
        assert!(
            leaf.market_risk_enclosure
                .contains(leaf.market_risk_capital.val)
        );
        assert!(leaf.drc_enclosure.contains(leaf.drc.total_drc.val));
        if let Some(ref qc) = leaf.qccp_capital {
            assert!(leaf.qccp_enclosure.unwrap().contains(qc.val));
        } else {
            assert!(leaf.qccp_enclosure.is_none());
        }
        assert!(
            domain_lo <= leaf.objective.val,
            "domain_lo={domain_lo} exceeded leaf {rank} objective={}",
            leaf.objective.val
        );
        let d = &leaf.decision;
        assert_eq!(d.rank, rank);
        let key = (
            d.route,
            d.book,
            d.compression_lot,
            d.drc_hedge_overlay,
            d.quote_hedge_coordinates
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            d.client_account_route,
            d.default_fund_route,
        );
        assert!(seen_decisions.insert(key));
    }
    assert_eq!(seen_decisions.len(), prepared.cardinality());
    assert!(evaluate_frtb_drc_clearing_decision(&prepared, prepared.cardinality()).is_err());
}

#[test]
fn dual2_4_winner_gradients_and_hessians_match_central_finite_differences() {
    let quotes: Vec<_> = (0..4)
        .map(|k| QccpClearingQuoteCoordinate {
            id: format!("q-{k}"),
            raw_value: 0.008 + 0.003 * (k as f64),
            unit: 0.0001,
            display_bump: 1.0,
        })
        .collect();

    let spec = FrtbDrcClearingBnbSpec::<4> {
        context: QccpClearingFrtbContext {
            quotes,
            ..base_context_2q()
        },
        sbm: base_sbm_spec(),
        drc: FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![
                FrtbDrcPosition {
                    position_id: "pos-debt-0".into(),
                    obligor_id: "ob-a".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.8,
                    instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                        is_long: true,
                        seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 90.0,
                        mtm_pnl: 3.0,
                    },
                },
                FrtbDrcPosition {
                    position_id: "pos-eq-1".into(),
                    obligor_id: "ob-b".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.7,
                    instrument: FrtbDrcInstrumentKind::CashEquity {
                        is_long: true,
                        market_value: 60.0,
                        quarter_year_horizon: false,
                    },
                },
                FrtbDrcPosition {
                    position_id: "pos-cb-2".into(),
                    obligor_id: "ob-c".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::B,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.85,
                    instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                        is_long: true,
                        debt_seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 100.0,
                        dirty_market_value: 122.0,
                        embedded_conversion_option_value: 28.0,
                    },
                },
                FrtbDrcPosition {
                    position_id: "pos-short-3".into(),
                    obligor_id: "ob-d".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.75,
                    instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                        is_long: false,
                        seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 40.0,
                        mtm_pnl: 1.0,
                    },
                },
            ],
        },
        drc_overlays: vec![FrtbDrcHedgeOverlay {
            overlay_id: "partial-overlay".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "leg-ob-c".into(),
                obligor_id: "ob-c".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::B,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::Equity,
                maturity_years: 0.85,
                protection_notional: 25.0,
            }],
            execution_carry_cost: 0.45,
        }],
        qccp: base_qccp_spec(),
        axes: FrtbDrcClearingAxes {
            routes: vec![QccpClearingFrtbRoute::Qccp],
            books: vec![QccpClearingFrtbBook::Trading],
            compression_lots: vec![1],
            drc_hedge_overlays: vec![0],
            quote_hedges: vec![
                vec![0.001, -0.001, 0.002, -0.0005],
                vec![0.05, 0.05, 0.05, 0.05],
            ],
            client_account_routes: vec![Some(2)],
            default_fund_routes: vec![0],
        },
        capital_cap: None,
    };

    let prep = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
    let rep = solve_frtb_drc_clearing_bnb(&prep, usize::MAX).unwrap();
    let w = rep.winner.as_ref().unwrap();
    assert!(!w.sbm.non_differentiable);
    assert!(!w.drc.non_differentiable);
    assert!(!w.qccp.as_ref().unwrap().non_differentiable);
    assert!(w.drc.total_drc.d1.iter().all(|g| g.abs() > 1e-6));

    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(w.objective.d2[i][j], w.objective.d2[j][i]);
            assert_eq!(
                w.market_risk_capital.d2[i][j],
                w.market_risk_capital.d2[j][i]
            );
            assert_eq!(w.drc.total_drc.d2[i][j], w.drc.total_drc.d2[j][i]);
        }
    }

    let eval_at = |qs: [f64; 4]| -> [f64; 4] {
        let mut s = spec.clone();
        for (k, &v) in qs.iter().enumerate() {
            s.context.quotes[k].raw_value = v;
        }
        let p = prepare_frtb_drc_clearing_bnb(&s).unwrap();
        let leaf = evaluate_frtb_drc_clearing_decision(&p, w.decision.rank)
            .unwrap()
            .unwrap();
        [
            leaf.objective.val,
            leaf.market_risk_capital.val,
            leaf.drc.total_drc.val,
            leaf.qccp_capital.unwrap().val,
        ]
    };

    let base_q = [
        spec.context.quotes[0].raw_value,
        spec.context.quotes[1].raw_value,
        spec.context.quotes[2].raw_value,
        spec.context.quotes[3].raw_value,
    ];
    common::assert_dual2_jets_match_central_fd(
        eval_at,
        base_q,
        [
            &w.objective,
            &w.market_risk_capital,
            &w.drc.total_drc,
            w.qccp_capital.as_ref().unwrap(),
        ],
        &common::Dual2FdCheck {
            d2_count: 3,
            h1: 1.0e-6,
            h2: 2.0e-5,
            d1_tol: |_| 1e-6,
            d2_tol: |_| 1e-4,
        },
    );
}

#[test]
fn kink_and_non_differentiable_flags_propagate_at_zero_jtd_and_obligor_netting_ties() {
    // 1. Exact intra-obligor netting tie (75.0 long JTD == 75.0 short JTD) and bucket zero floor tie.
    let mut tie_spec = base_fixture_2q();
    tie_spec.drc.positions = vec![FrtbDrcPosition {
        position_id: "par-bond".into(),
        obligor_id: "tie-corp".into(),
        bucket: FrtbDrcBucket::Corporates,
        credit_quality: FrtbDrcCreditQuality::Bb,
        sovereign_zero_rw_exempt: false,
        maturity_years: 0.75,
        instrument: FrtbDrcInstrumentKind::CreditOrDebt {
            is_long: true,
            seniority: FrtbDrcSeniority::SeniorDebt,
            face_notional: 100.0,
            mtm_pnl: 0.0,
        },
    }];
    tie_spec.drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "exact-tie-cds".into(),
            legs: vec![FrtbDrcHedgeLegSpec {
                leg_id: "tie-cds".into(),
                obligor_id: "tie-corp".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                seniority: FrtbDrcSeniority::SeniorDebt,
                maturity_years: 0.75,
                protection_notional: 100.0,
            }],
            execution_carry_cost: 0.20,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "unhedged".into(),
            legs: vec![],
            execution_carry_cost: 0.0,
        },
    ];
    tie_spec.axes = FrtbDrcClearingAxes {
        routes: vec![QccpClearingFrtbRoute::Bilateral],
        books: vec![QccpClearingFrtbBook::Trading],
        compression_lots: vec![0],
        drc_hedge_overlays: vec![0, 1],
        quote_hedges: vec![vec![-0.012, -0.018], vec![0.005, 0.005]],
        client_account_routes: vec![None],
        default_fund_routes: vec![0],
    };

    let p_tie = prepare_frtb_drc_clearing_bnb(&tie_spec).unwrap();
    let ex_tie = solve_frtb_drc_clearing_exhaustive(&p_tie, usize::MAX).unwrap();
    let bnb_tie = solve_frtb_drc_clearing_bnb(&p_tie, usize::MAX).unwrap();
    let parity_tie = compare_frtb_drc_clearing_reports(&ex_tie, &bnb_tie).unwrap();
    assert_eq!(parity_tie.parity_diff, 0.0);
    assert!(parity_tie.financial_bits_equal);

    let w_tie = bnb_tie.winner.as_ref().unwrap();
    assert_eq!(w_tie.decision.overlay_id, "exact-tie-cds");
    assert!(w_tie.drc.non_differentiable);
    assert!(
        w_tie
            .drc
            .kinks
            .iter()
            .any(|k| k.kind == FrtbDrcKinkKind::ObligorNettingZeroTie)
    );
    assert!(
        w_tie
            .drc
            .kinks
            .iter()
            .any(|k| k.kind == FrtbDrcKinkKind::BucketZeroFloorTie)
    );

    // 2. Exact JtdZeroFloorBoundary (0.75 * 100 + (-75) == 0.0) and MaturityClampBoundary (1.0Y).
    let mut jtd_zero = tie_spec.clone();
    jtd_zero.drc.positions = vec![FrtbDrcPosition {
        position_id: "deep-discount".into(),
        obligor_id: "distressed-corp".into(),
        bucket: FrtbDrcBucket::Corporates,
        credit_quality: FrtbDrcCreditQuality::CccOrBelow,
        sovereign_zero_rw_exempt: false,
        maturity_years: 1.0,
        instrument: FrtbDrcInstrumentKind::CreditOrDebt {
            is_long: true,
            seniority: FrtbDrcSeniority::SeniorDebt,
            face_notional: 100.0,
            mtm_pnl: -75.0,
        },
    }];
    jtd_zero.axes.drc_hedge_overlays = vec![1];

    let p_jz = prepare_frtb_drc_clearing_bnb(&jtd_zero).unwrap();
    let ex_jz = solve_frtb_drc_clearing_exhaustive(&p_jz, usize::MAX).unwrap();
    let bnb_jz = solve_frtb_drc_clearing_bnb(&p_jz, usize::MAX).unwrap();
    assert!(
        compare_frtb_drc_clearing_reports(&ex_jz, &bnb_jz)
            .unwrap()
            .financial_bits_equal
    );
    let w_jz = bnb_jz.winner.as_ref().unwrap();
    assert!(w_jz.drc.non_differentiable);
    assert!(
        w_jz.drc
            .kinks
            .iter()
            .any(|k| k.kind == FrtbDrcKinkKind::JtdZeroFloorBoundary)
    );
    assert!(
        w_jz.drc
            .kinks
            .iter()
            .any(|k| k.kind == FrtbDrcKinkKind::MaturityClampBoundary)
    );
}

#[test]
fn fail_closed_input_validation_rejects_identifiers_ratings_axes_and_dimensions() {
    let base = base_fixture_2q();

    // 1. DuplicateOrEmptyIdentifier on overlay_id, leg_id, and base position_id collision.
    let mut dup_ov = base.clone();
    dup_ov.drc_overlays[2].overlay_id = dup_ov.drc_overlays[1].overlay_id.clone();
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&dup_ov).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(ref s) if s.contains("DuplicateOrEmptyIdentifier")
    ));

    let mut empty_leg = base.clone();
    empty_leg.drc_overlays[1].legs[0].leg_id = "   ".into();
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&empty_leg).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(ref s) if s.contains("DuplicateOrEmptyIdentifier")
    ));

    let mut collide_leg = base.clone();
    collide_leg.drc_overlays[1].legs[0].leg_id = "cb-corp-a".into();
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&collide_leg).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(ref s) if s.contains("DuplicateOrEmptyIdentifier")
    ));

    // 2. InconsistentObligorRating between base DRC and active overlay, and across active overlays.
    let mut bad_rating = base.clone();
    bad_rating.drc_overlays[1].legs[0].credit_quality = FrtbDrcCreditQuality::Aaa;
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&bad_rating).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(ref s) if s.contains("InconsistentObligorRating")
    ));

    let mut cross_overlay_conflict = base.clone();
    cross_overlay_conflict.drc_overlays[1].legs[0].obligor_id = "new-obligor".into();
    cross_overlay_conflict.drc_overlays[1].legs[0].credit_quality = FrtbDrcCreditQuality::A;
    cross_overlay_conflict.drc_overlays[2].legs[0].obligor_id = "new-obligor".into();
    cross_overlay_conflict.drc_overlays[2].legs[0].credit_quality = FrtbDrcCreditQuality::Bb;
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&cross_overlay_conflict).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(ref s) if s.contains("InconsistentObligorRating")
    ));

    // 3. Out-of-range drc_hedge_overlays, empty axis, negative carry/notional, invalid debt maturity.
    let mut oob_overlay = base.clone();
    oob_overlay.axes.drc_hedge_overlays = vec![0, 99];
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&oob_overlay).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(_)
    ));

    let mut empty_axis = base.clone();
    empty_axis.axes.drc_hedge_overlays.clear();
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&empty_axis).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(_)
    ));

    let mut bad_debt_mat = base.clone();
    bad_debt_mat.drc_overlays[2].legs[0].maturity_years = 0.0;
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&bad_debt_mat).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(_)
    ));

    // Equity hedge leg with maturity_years == 0.0 is valid (quarter_year_horizon = true).
    let mut zero_eq_mat = base.clone();
    zero_eq_mat.drc_overlays[1].legs[0].maturity_years = 0.0;
    assert!(prepare_frtb_drc_clearing_bnb(&zero_eq_mat).is_ok());

    // 4. Dimension mismatch, non-finite input, and CardinalityOverflow.
    let mut dim_mismatch = base.clone();
    dim_mismatch.axes.quote_hedges.push(vec![0.0]);
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&dim_mismatch).unwrap_err(),
        FrtbDrcClearingBnbError::InvalidInput(ref s) if s.contains("dimension mismatch")
    ));

    let mut nan_carry = base.clone();
    nan_carry.drc_overlays[1].execution_carry_cost = f64::NAN;
    assert!(matches!(
        prepare_frtb_drc_clearing_bnb(&nan_carry).unwrap_err(),
        FrtbDrcClearingBnbError::NonFiniteInput(_)
    ));

    let mut overflow = base;
    overflow.axes.routes = vec![QccpClearingFrtbRoute::Bilateral];
    overflow.axes.compression_lots = (0..2_097_152).collect();
    overflow.axes.quote_hedges = (0..2048).map(|i| vec![f64::from(i) * 1e-6, 0.0]).collect();
    overflow.qccp.accounts = (0..1024)
        .map(|i| QccpAccountEad {
            account_id: format!("a-{i}"),
            member_id: "cm-a".into(),
            identity: QccpSubAccountIdentity::House,
            ead: 1.0,
            client_protection: None,
        })
        .collect();
    overflow.axes.client_account_routes = (0..1024).map(Some).collect();
    overflow.qccp.default_funds.clear();
    overflow.axes.default_fund_routes = (0..2_097_152).collect();
    assert_eq!(
        prepare_frtb_drc_clearing_bnb(&overflow).unwrap_err(),
        FrtbDrcClearingBnbError::CardinalityOverflow
    );
}

#[test]
fn twenty_four_quote_1536_candidate_topology_parity_pruning_and_stack_safety() {
    let handle = std::thread::Builder::new()
        .name("drc-bnb-2mib-stack".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let quotes: Vec<_> = (0..24)
                .map(|k| QccpClearingQuoteCoordinate {
                    id: format!("q-{k:02}"),
                    raw_value: 0.004 + (k as f64) * 0.0004,
                    unit: 0.0001,
                    display_bump: 1.0,
                })
                .collect();

            let mut quote_hedges = Vec::with_capacity(16);
            quote_hedges.push(vec![0.0; 24]);
            for h in 1..16 {
                let shift = if h == 1 {
                    -0.002
                } else {
                    0.025 + (h as f64) * 0.015
                };
                quote_hedges.push(
                    (0..24)
                        .map(|k| shift * (1.0 + 0.015 * (k as f64)))
                        .collect(),
                );
            }

            let mut sbm = base_sbm_spec();
            sbm.buckets.push(FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::Equity,
                bucket_id: 1,
                delta_sensitivities: vec![4.5, -2.0],
                delta_risk_weights: vec![0.30, 0.35],
                vega_sensitivities: vec![1.0, 0.7],
                vega_risk_weights: vec![0.55, 0.55],
                curvature_up_pnl: vec![-0.08, -0.03],
                curvature_down_pnl: vec![-0.12, -0.05],
                curvature_shock_weights: vec![0.30, 0.35],
                intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
            });
            sbm.buckets.push(FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::Fx,
                bucket_id: 1,
                delta_sensitivities: vec![6.0, -3.0],
                delta_risk_weights: vec![0.15, 0.15],
                vega_sensitivities: vec![1.5, 0.8],
                vega_risk_weights: vec![0.40, 0.40],
                curvature_up_pnl: vec![-0.05, -0.02],
                curvature_down_pnl: vec![-0.09, -0.04],
                curvature_shock_weights: vec![0.15, 0.15],
                intra_bucket_corr: vec![1.0, 0.60, 0.60, 1.0],
            });

            let spec = FrtbDrcClearingBnbSpec::<24> {
                context: QccpClearingFrtbContext {
                    quotes,
                    ..base_context_2q()
                },
                sbm,
                drc: FrtbDrcSpec {
                    profile: FrtbDrcRegulatoryProfile::BaselMar22,
                    positions: vec![
                        FrtbDrcPosition {
                            position_id: "cb-24q".into(),
                            obligor_id: "corp-cb".into(),
                            bucket: FrtbDrcBucket::Corporates,
                            credit_quality: FrtbDrcCreditQuality::Bb,
                            sovereign_zero_rw_exempt: false,
                            maturity_years: 0.9,
                            instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                                is_long: true,
                                debt_seniority: FrtbDrcSeniority::SeniorDebt,
                                face_notional: 100.0,
                                dirty_market_value: 112.0,
                                embedded_conversion_option_value: 8.0,
                            },
                        },
                        FrtbDrcPosition {
                            position_id: "eq-24q".into(),
                            obligor_id: "corp-eq".into(),
                            bucket: FrtbDrcBucket::Corporates,
                            credit_quality: FrtbDrcCreditQuality::B,
                            sovereign_zero_rw_exempt: false,
                            maturity_years: 0.8,
                            instrument: FrtbDrcInstrumentKind::CashEquity {
                                is_long: true,
                                market_value: 60.0,
                                quarter_year_horizon: false,
                            },
                        },
                        FrtbDrcPosition {
                            position_id: "sov-24q".into(),
                            obligor_id: "sov-1".into(),
                            bucket: FrtbDrcBucket::Sovereigns,
                            credit_quality: FrtbDrcCreditQuality::Aa,
                            sovereign_zero_rw_exempt: false,
                            maturity_years: 0.85,
                            instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                                is_long: true,
                                seniority: FrtbDrcSeniority::SeniorDebt,
                                face_notional: 150.0,
                                mtm_pnl: 2.0,
                            },
                        },
                    ],
                },
                drc_overlays: vec![
                    FrtbDrcHedgeOverlay {
                        overlay_id: "unhedged".into(),
                        legs: vec![],
                        execution_carry_cost: 0.0,
                    },
                    FrtbDrcHedgeOverlay {
                        overlay_id: "junior-matched".into(),
                        legs: vec![
                            FrtbDrcHedgeLegSpec {
                                leg_id: "put-cb".into(),
                                obligor_id: "corp-cb".into(),
                                bucket: FrtbDrcBucket::Corporates,
                                credit_quality: FrtbDrcCreditQuality::Bb,
                                sovereign_zero_rw_exempt: false,
                                seniority: FrtbDrcSeniority::Equity,
                                maturity_years: 0.9,
                                protection_notional: 72.0,
                            },
                            FrtbDrcHedgeLegSpec {
                                leg_id: "put-eq".into(),
                                obligor_id: "corp-eq".into(),
                                bucket: FrtbDrcBucket::Corporates,
                                credit_quality: FrtbDrcCreditQuality::B,
                                sovereign_zero_rw_exempt: false,
                                seniority: FrtbDrcSeniority::Equity,
                                maturity_years: 0.8,
                                protection_notional: 55.0,
                            },
                        ],
                        execution_carry_cost: 1.50,
                    },
                    FrtbDrcHedgeOverlay {
                        overlay_id: "senior-mismatched".into(),
                        legs: vec![FrtbDrcHedgeLegSpec {
                            leg_id: "sr-cds-eq".into(),
                            obligor_id: "corp-eq".into(),
                            bucket: FrtbDrcBucket::Corporates,
                            credit_quality: FrtbDrcCreditQuality::B,
                            sovereign_zero_rw_exempt: false,
                            seniority: FrtbDrcSeniority::SeniorDebt,
                            maturity_years: 0.8,
                            protection_notional: 120.0,
                        }],
                        execution_carry_cost: 4.50,
                    },
                ],
                qccp: base_qccp_spec(),
                axes: FrtbDrcClearingAxes {
                    routes: vec![
                        QccpClearingFrtbRoute::Bilateral,
                        QccpClearingFrtbRoute::Qccp,
                    ],
                    books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
                    compression_lots: vec![0, 1],
                    drc_hedge_overlays: vec![0, 1, 2],
                    quote_hedges,
                    client_account_routes: vec![None, Some(2)],
                    default_fund_routes: vec![0, 1],
                },
                capital_cap: None,
            };

            let prepared = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
            assert_eq!(prepared.cardinality(), 1536);

            let ex = solve_frtb_drc_clearing_exhaustive(&prepared, usize::MAX).unwrap();
            let bnb = solve_frtb_drc_clearing_bnb(&prepared, usize::MAX).unwrap();
            assert_eq!(bnb.priced_leaves + bnb.pruned_leaves, 1536);
            assert!(
                bnb.pruned_leaves > 1400,
                "expected pruned_leaves > 1400, got pruned={} priced={}",
                bnb.pruned_leaves,
                bnb.priced_leaves
            );

            let parity = compare_frtb_drc_clearing_reports(&ex, &bnb).unwrap();
            assert_eq!(parity.parity_diff, 0.0);
            assert!(parity.financial_bits_equal);
            assert!(bnb.winner.as_ref().unwrap().financial_bits_equal);
        })
        .unwrap();

    handle.join().unwrap();
}

#[test]
fn drc_certificate_reconciles_winner_and_market_capital() {
    let grid = prepare_frtb_drc_clearing_bnb(&base_fixture_2q()).unwrap();
    let report = solve_frtb_drc_clearing_bnb(&grid, usize::MAX).unwrap();
    compare_frtb_drc_clearing_reports(&report, &report).unwrap();
    for case in 0..4 {
        let mut bad = report.clone();
        let winner = bad.winner.as_mut().unwrap();
        match case {
            0 => winner.decision.rank = bad.full_cardinality,
            1 => winner.sbm.rrao.total.val += 1.,
            2 => winner.decision.quote_hedge_coordinates.clear(),
            _ => winner.drc_gross_long_jtd.val += 1.,
        }
        assert!(
            compare_frtb_drc_clearing_reports(&bad, &bad).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn finite_credit_mark_and_quote_cost_survive_an_extreme_raw_quote() {
    let mut s = base_fixture_2q();
    s.axes.routes = vec![QccpClearingFrtbRoute::Bilateral];
    s.axes.books = vec![QccpClearingFrtbBook::Trading];
    s.axes.compression_lots = vec![0];
    s.axes.drc_hedge_overlays = vec![0];
    s.axes.quote_hedges = vec![vec![0., 0.]];
    s.sbm.buckets.clear();
    s.sbm.inter_bucket_corr.clear();
    s.sbm.exotic_residual_notionals.clear();
    s.sbm.other_residual_notionals.clear();
    s.drc.positions.truncate(1);
    s.drc.positions[0].instrument = FrtbDrcInstrumentKind::CashEquity {
        is_long: true,
        market_value: 1.,
        quarter_year_horizon: false,
    };
    for q in &mut s.context.quotes {
        q.raw_value = 0.;
        q.unit = 1.;
    }
    s.context.quotes[0].raw_value = 1e155;
    let p = prepare_frtb_drc_clearing_bnb(&s).unwrap();
    let ex = solve_frtb_drc_clearing_exhaustive(&p, usize::MAX).unwrap();
    let opt = solve_frtb_drc_clearing_bnb(&p, usize::MAX).unwrap();
    assert!(
        compare_frtb_drc_clearing_reports(&ex, &opt)
            .unwrap()
            .financial_bits_equal
    );
    let x = opt.winner.unwrap();
    // BB equity adds a 15% default charge to the quadratic hedge cost.
    assert!((x.drc.total_drc.val / 1e304 - 0.15).abs() < 2e-15);
    assert!((x.objective.val / 1e304 - 1.15).abs() < 2e-15);
    assert!((x.objective.d2[0][0] / 2e-6 - 1.15).abs() < 2e-15);
}
