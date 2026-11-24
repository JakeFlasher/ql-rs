use ql_terminal::prelude::*;
use ql_terminal::{DeskWorkstation, ScenarioKind};
use std::sync::Arc;

const PARAM_VERSION: &str = "basel-ctp-ima-nmrf-cre54";

fn rates_plus_50bp_market(desk: &DeskWorkstation) -> MarketSnapshot {
    let mut m = desk.base_market.clone();
    m.ois_quotes.iter_mut().for_each(|x| *x += 0.005);
    m.fwd_quotes.iter_mut().for_each(|x| *x += 0.005);
    m
}

fn build_ctp_ima_spec(
    desk: &DeskWorkstation,
    routes: Vec<QccpClearingFrtbRoute>,
) -> FrtbCtpImaBnbSpec<2> {
    let context = QccpClearingFrtbContext {
        as_of: desk.base_market.ref_date,
        scenario_tag: format!("{:?}", desk.scenario),
        reporting_currency: "USD".into(),
        parameter_version: PARAM_VERSION.into(),
        quotes: vec![
            QccpClearingQuoteCoordinate {
                id: "ois.2y".into(),
                raw_value: desk.base_market.ois_quotes[0],
                unit: 1e-4,
                display_bump: 1.0,
            },
            QccpClearingQuoteCoordinate {
                id: "fwd.5y".into(),
                raw_value: desk.base_market.fwd_quotes[1],
                unit: 1e-4,
                display_bump: 1.0,
            },
        ],
    };

    let ctp_drc = FrtbCtpDrcSpec {
        positions: vec![
            FrtbCtpPosition {
                position_id: "cdx-ig-eq-0-3".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: 0.0,
                    detachment: 0.03,
                    pool_notional: 100.0,
                    market_value: 22.0,
                    approach: SecTrancheCapitalApproach::SecIrba {
                        pool_segment: SecIrbaPoolSegment::Wholesale,
                        k_irb: 0.035,
                        pool_lgd: 0.45,
                        effective_pool_n: 125.0,
                        is_senior: false,
                        is_stc: false,
                    },
                },
            },
            FrtbCtpPosition {
                position_id: "cdx-ig-mezz-3-7".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: 0.03,
                    detachment: 0.07,
                    pool_notional: 100.0,
                    market_value: 14.0,
                    approach: SecTrancheCapitalApproach::SecErba {
                        rating: SecErbaRating::Bbb,
                        is_senior: false,
                        is_stc: false,
                    },
                },
            },
            FrtbCtpPosition {
                position_id: "cdx-ig-sr-7-100".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: 0.07,
                    detachment: 1.0,
                    pool_notional: 100.0,
                    market_value: 64.0,
                    approach: SecTrancheCapitalApproach::SecSa {
                        k_sa: 0.03,
                        delinquent_ratio_w: 0.0,
                        is_senior: true,
                        is_stc: false,
                        is_resecuritization: false,
                    },
                },
            },
        ],
    };

    let b1_factors = vec![
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.0,
            tranche_detachment: 0.03,
            name_id: "CDX.NA.IG".into(),
            tenor_years: 5.0,
            curve_id: "CDX.IG.5Y".into(),
        },
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.03,
            tranche_detachment: 0.07,
            name_id: "CDX.NA.IG".into(),
            tenor_years: 5.0,
            curve_id: "CDX.IG.5Y".into(),
        },
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.0,
            tranche_detachment: 1.0,
            name_id: "CDX.NA.IG".into(),
            tenor_years: 5.0,
            curve_id: "CDX.IG.5Y".into(),
        },
    ];
    let rw1 = csr_sec_ctp_default_risk_weight(1).unwrap();
    let corr1 = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecCtp, &b1_factors);

    let b9_factors = vec![FrtbSecSbmFactorMeta {
        tranche_attachment: 0.0,
        tranche_detachment: 0.15,
        name_id: "CDX.NA.HY".into(),
        tenor_years: 5.0,
        curve_id: "CDX.HY.5Y".into(),
    }];
    let rw9 = csr_sec_ctp_default_risk_weight(9).unwrap();
    let corr9 = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecCtp, &b9_factors);

    let ctp_sbm = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![
            FrtbSecSbmBucket {
                bucket_id: 1,
                delta_sensitivities: vec![85.0, 45.0, 30.0],
                delta_risk_weights: vec![rw1, rw1, rw1],
                vega_sensitivities: vec![6.0, 4.0, 2.0],
                vega_risk_weights: vec![0.35, 0.35, 0.35],
                curvature_up_pnl: vec![-2.4, -1.2, -0.8],
                curvature_down_pnl: vec![-3.8, -1.9, -1.1],
                curvature_shock_weights: vec![rw1, rw1, rw1],
                intra_bucket_corr: corr1,
                vega_intra_bucket_corr: None,
            },
            FrtbSecSbmBucket {
                bucket_id: 9,
                delta_sensitivities: vec![24.0],
                delta_risk_weights: vec![rw9],
                vega_sensitivities: vec![2.5],
                vega_risk_weights: vec![0.45],
                curvature_up_pnl: vec![-1.1],
                curvature_down_pnl: vec![-1.8],
                curvature_shock_weights: vec![rw9],
                intra_bucket_corr: corr9,
                vega_intra_bucket_corr: None,
            },
        ],
        custom_inter_bucket_corr: None,
    };

    let ctp_hedges = vec![
        FrtbCtpHedgeLotSpec {
            hedge_id: "cdx-ig-index-short".into(),
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "ig-idx-overlay".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: false,
                    index_notional: 50.0,
                    mtm_pnl: 0.0,
                    lgd: 0.60,
                    default_risk_weight: 0.02,
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 1,
                delta_per_lot: vec![-35.0, -20.0, -20.0],
                vega_per_lot: vec![-2.0, -1.5, -1.0],
                curvature_up_pnl_per_lot: vec![0.9, 0.5, 0.3],
                curvature_down_pnl_per_lot: vec![1.5, 0.8, 0.5],
            }],
        },
        FrtbCtpHedgeLotSpec {
            hedge_id: "cdx-hy-tranche-short".into(),
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "hy-tr-overlay".into(),
                bucket_id: 9,
                pool_id: "CDX.NA.HY".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: false,
                    attachment: 0.0,
                    detachment: 0.15,
                    pool_notional: 40.0,
                    market_value: 8.0,
                    approach: SecTrancheCapitalApproach::SecSa {
                        k_sa: 0.08,
                        delinquent_ratio_w: 0.05,
                        is_senior: false,
                        is_stc: false,
                        is_resecuritization: false,
                    },
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 9,
                delta_per_lot: vec![-18.0],
                vega_per_lot: vec![-1.8],
                curvature_up_pnl_per_lot: vec![0.8],
                curvature_down_pnl_per_lot: vec![1.3],
            }],
        },
    ];
    let ctp_hedge_unit_costs = vec![0.15, 0.10];

    let num_trades = 6;
    let num_scenarios = 24;
    let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|rc| {
        std::array::from_fn(|lh| {
            std::array::from_fn(|pr| {
                let p_mult = match pr {
                    0 => 1.05,
                    1 => 0.95,
                    _ => 1.15,
                };
                (0..num_scenarios)
                    .map(|s| {
                        (0..num_trades)
                            .map(|m| {
                                let angle = (s as f64) * 0.31
                                    + (rc as f64) * 0.47
                                    + (lh as f64) * 0.19
                                    + (m as f64) * 0.73;
                                let tail_spike = if s < 2 {
                                    0.75 + 0.15 * ((m + rc) % 3) as f64
                                } else {
                                    0.0
                                };
                                p_mult * ((0.55 + 0.10 * (m as f64)) * angle.sin() + tail_spike)
                            })
                            .collect()
                    })
                    .collect()
            })
        })
    });

    let desks = vec![
        FrtbImaDeskSpec {
            desk_id: "g10-rates-green".into(),
            plat_zone: PlatZone::Green,
            standalone_sa_capital: 68.0,
            drc_ima_contribution: 4.0,
            trade_indices: vec![0, 1],
        },
        FrtbImaDeskSpec {
            desk_id: "index-eq-amber".into(),
            plat_zone: PlatZone::Amber,
            standalone_sa_capital: 54.0,
            drc_ima_contribution: 3.0,
            trade_indices: vec![2, 3],
        },
        FrtbImaDeskSpec {
            desk_id: "structured-red".into(),
            plat_zone: PlatZone::Red,
            standalone_sa_capital: 15.0,
            drc_ima_contribution: 2.0,
            trade_indices: vec![4],
        },
        FrtbImaDeskSpec {
            desk_id: "disq-desk".into(),
            plat_zone: PlatZone::BacktestDisqualified,
            standalone_sa_capital: 11.0,
            drc_ima_contribution: 1.5,
            trade_indices: vec![5],
        },
    ];

    let nmrf_options = vec![
        FrtbNmrfVendorOption {
            bucket_id: "nmrf-xccy-basis".into(),
            contribution: TradeNmrfContribution::NonIdiosyncratic(vec![
                5.0, 4.0, 2.5, 2.0, 1.0, 0.5,
            ]),
            modellable_imcc_impact_scale: 0.10,
            vendor_subscription_cost: 0.25,
        },
        FrtbNmrfVendorOption {
            bucket_id: "nmrf-bespoke-csr".into(),
            contribution: TradeNmrfContribution::IdiosyncraticCsr(vec![
                1.5, 1.0, 2.0, 1.5, 0.5, 0.5,
            ]),
            modellable_imcc_impact_scale: 0.18,
            vendor_subscription_cost: 9.50,
        },
    ];

    let qccp = QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: 120.0,
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-prot-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 95.0,
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprot-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 130.0,
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: 16.0,
                ccp_own_prefunded: 28.0,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: 12.0,
                ccp_own_prefunded: 28.0,
            },
        ],
        non_qccp_cap: None,
    };

    FrtbCtpImaBnbSpec {
        context,
        ctp_drc,
        ctp_sbm,
        ctp_hedges,
        ctp_hedge_unit_costs,
        num_trades,
        risk_class_blocks,
        desks,
        nmrf_options,
        bank_wide_var_99_exceptions: 5,
        prior_59_days_imcc_ses: Some(vec![(11.0, 4.2); 59]),
        qccp,
        axes: FrtbCtpImaBnbAxes {
            routes,
            ctp_hedge_lots: vec![vec![0.0, 0.0], vec![1.0, 1.0]],
            desk_ima_masks: vec![0b0000, 0b0001, 0b0011, 0b1111],
            nmrf_subscription_masks: vec![0b00, 0b01, 0b11],
            quote_hedges: vec![vec![0.0, 0.0], vec![0.005, -0.003]],
            client_account_routes: vec![None, Some(2)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    }
}

fn assert_jet_matches_dual2<const Q: usize>(jet: &FrtbCtpImaOutputJet, expected: &Dual2<Q>) {
    assert!((jet.value() - expected.val).abs() <= 1e-12);
    assert_eq!(jet.gradient().len(), Q);
    assert_eq!(jet.hessian().len(), Q);
    for (i, (&exp_g, exp_row)) in expected.d1.iter().zip(&expected.d2).enumerate() {
        assert!((jet.gradient()[i] - exp_g).abs() <= 1e-12);
        assert_eq!(jet.hessian()[i].len(), Q);
        for (j, &exp_h) in exp_row.iter().enumerate() {
            assert!((jet.hessian()[i][j] - exp_h).abs() <= 1e-12);
            assert!((jet.hessian()[i][j] - jet.hessian()[j][i]).abs() <= 1e-12);
        }
    }
}

#[test]
fn snapshot_validates_qccp_and_bilateral_winners_22_jets_and_all_rendered_sections() {
    let desk = DeskWorkstation::new();

    // 1. QCCP route winner (also with CRE54.40 cap active to test CapApplied).
    let mut qccp_spec = build_ctp_ima_spec(&desk, vec![QccpClearingFrtbRoute::Qccp]);
    qccp_spec.qccp.non_qccp_cap = Some(2.5);
    let prepared_q = prepare_frtb_ctp_ima_bnb(&qccp_spec).unwrap();
    let report_q = solve_frtb_ctp_ima_bnb(&prepared_q).unwrap();
    assert_eq!(
        report_q.status,
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    );

    let snap_q = FrtbCtpImaQuoteSnapshot::from_solved(
        &prepared_q,
        &report_q,
        desk.base_market.clone(),
        desk.scenario,
    )
    .unwrap();
    let snap_q_explicit = FrtbCtpImaQuoteSnapshot::from_report(
        &prepared_q,
        &report_q,
        desk.base_market.clone(),
        desk.scenario,
        PARAM_VERSION,
    )
    .unwrap();
    assert_eq!(snap_q, snap_q_explicit);

    assert_eq!(snap_q.proof_scope(), FRTB_CTP_IMA_QCCP_PROOF_SCOPE);
    assert_eq!(snap_q.parameter_version(), PARAM_VERSION);
    assert_eq!(snap_q.scenario(), ScenarioKind::Normal);
    assert!(snap_q.branch_local_smooth());
    assert_eq!(snap_q.cap_status(), QccpClearingFrtbCapStatus::CapApplied);
    assert!(snap_q.qccp().unwrap().cap_applied);
    assert_eq!(snap_q.outputs().len(), 22);
    assert_eq!(
        snap_q
            .outputs()
            .iter()
            .map(FrtbCtpImaOutputJet::id)
            .collect::<Vec<_>>(),
        FRTB_CTP_IMA_OUTPUT_NAMES.to_vec()
    );

    let w_q = report_q.winner.as_ref().unwrap();
    let binding_sc = if w_q.ctp_sbm.low.total.val >= w_q.ctp_sbm.medium.total.val
        && w_q.ctp_sbm.low.total.val >= w_q.ctp_sbm.high.total.val
    {
        &w_q.ctp_sbm.low
    } else if w_q.ctp_sbm.medium.total.val >= w_q.ctp_sbm.high.total.val {
        &w_q.ctp_sbm.medium
    } else {
        &w_q.ctp_sbm.high
    };
    let expected_q_jets: [(&str, &Dual2<2>); 22] = [
        ("ctp_sbm_delta", &binding_sc.delta),
        ("ctp_sbm_vega", &binding_sc.vega),
        ("ctp_sbm_curvature", &binding_sc.curvature),
        ("ctp_sbm_low", &w_q.ctp_sbm.low.total),
        ("ctp_sbm_medium", &w_q.ctp_sbm.medium.total),
        ("ctp_sbm_high", &w_q.ctp_sbm.high.total),
        ("ctp_sbm_charge", &w_q.ctp_sbm_capital),
        ("ctp_drc_long_jtd", &w_q.ctp_drc.total_long_jtd),
        ("ctp_drc_abs_short_jtd", &w_q.ctp_drc.total_abs_short_jtd),
        ("ctp_drc_charge", &w_q.ctp_drc_capital),
        ("ctp_drc_rwa", &w_q.ctp_drc.total_rwa),
        ("ima_c_a", &w_q.ima_c_a),
        ("amber_plat_surcharge_h", &w_q.amber_plat_surcharge_h),
        ("nmrf_ses_capital", &w_q.nmrf_ses_capital),
        ("drc_ima_capital", &w_q.drc_ima_capital),
        ("sa_fallback_capital", &w_q.sa_fallback_capital),
        ("ima_acr_capital", &w_q.ima_acr_capital),
        ("market_risk_capital", &w_q.market_risk_capital),
        ("qccp_capital", w_q.qccp_capital.as_ref().unwrap()),
        ("total_regulatory_capital", &w_q.total_regulatory_capital),
        ("execution_and_vendor_cost", &w_q.execution_and_vendor_cost),
        ("objective", &w_q.objective),
    ];
    for (name, dual_jet) in expected_q_jets {
        let out = snap_q.output(name).unwrap();
        assert_eq!(out.quote_ids(), &["ois.2y".to_owned(), "fwd.5y".to_owned()]);
        assert_eq!(out.parameter_version(), PARAM_VERSION);
        assert_eq!(out.proof_scope(), FRTB_CTP_IMA_QCCP_PROOF_SCOPE);
        assert!(out.branch_local_smooth());
        assert!(out.unit().starts_with("USD "));
        assert_jet_matches_dual2(out, dual_jet);
    }

    // Verify nontrivial Dual2 gradients & Hessians and statutory negative-bucket 0.5 floor.
    let obj_jet = snap_q.output("objective").unwrap();
    assert!(obj_jet.gradient().iter().any(|g| g.abs() > 1e-9));
    assert!(obj_jet.hessian().iter().flatten().any(|h| h.abs() > 1e-9));
    let b9 = snap_q
        .ctp_drc()
        .buckets
        .iter()
        .find(|b| b.bucket_id == 9)
        .expect("bucket 9 present when short HY overlay lot is active");
    assert!(b9.raw_weighted_net < 0.0);
    assert!((b9.drc_b - 0.5 * b9.raw_weighted_net).abs() <= 1e-12);
    assert!(snap_q.output("amber_plat_surcharge_h").unwrap().value() > 0.0);

    // Verify all 6 outward-rounded enclosures contain their primal scalars.
    assert!(snap_q.interval_proof().contains(w_q.objective.val));
    assert!(
        snap_q
            .market_risk_enclosure()
            .contains(w_q.market_risk_capital.val)
    );
    assert!(snap_q.ctp_drc_enclosure().contains(w_q.ctp_drc_capital.val));
    assert!(snap_q.ctp_sbm_enclosure().contains(w_q.ctp_sbm_capital.val));
    assert!(snap_q.ima_acr_enclosure().contains(w_q.ima_acr_capital.val));
    assert!(
        snap_q
            .qccp_enclosure()
            .unwrap()
            .contains(w_q.qccp_capital.unwrap().val)
    );

    // Verify rendered panel contains all 6 required sections and all 22 output names.
    let panel_q = snap_q.render_panel();
    assert!(panel_q.contains("FRTB-CTP/IMA/QCCP — proposal only"));
    assert!(panel_q.contains("interval_proof=["));
    assert!(panel_q.contains("market_risk_enclosure=["));
    assert!(panel_q.contains("ctp_drc_enclosure=["));
    assert!(panel_q.contains("ctp_sbm_enclosure=["));
    assert!(panel_q.contains("ima_acr_enclosure=["));
    assert!(panel_q.contains("qccp_enclosure=["));
    assert!(panel_q.contains("[PLAT Desk Election & Euler ACR]"));
    assert!(panel_q.contains("plat=Green | election=IMA"));
    assert!(panel_q.contains("plat=Amber | election=IMA"));
    assert!(panel_q.contains("plat=Red | election=SA"));
    assert!(panel_q.contains("plat=BacktestDisqualified | election=SA"));
    assert!(panel_q.contains("[NMRF Vendor Feed Subscriptions]"));
    assert!(panel_q.contains("nmrf-xccy-basis | status=Subscribed (RFET)"));
    assert!(panel_q.contains("nmrf-bespoke-csr | status=Unsubscribed (SES)"));
    assert!(panel_q.contains("[CTP HBR & 0.5-Floored Bucket DRC]"));
    assert!(panel_q.contains("drc_b(0.5-floor)="));
    assert!(panel_q.contains("[DAG Euler Attribution Summary]"));
    assert!(panel_q.contains("euler_conservation_residual="));
    assert!(panel_q.contains("[QCCP Clearing Member Breakdown]"));
    assert!(panel_q.contains("account=house-cm-a"));
    for &name in &FRTB_CTP_IMA_OUTPUT_NAMES {
        assert!(panel_q.contains(name), "panel missing output jet {name}");
    }

    // 2. Bilateral route winner: qccp_capital jet is identically zero and QCCP enclosures/reports are None.
    let bilat_spec = build_ctp_ima_spec(&desk, vec![QccpClearingFrtbRoute::Bilateral]);
    let prepared_b = prepare_frtb_ctp_ima_bnb(&bilat_spec).unwrap();
    let report_b = solve_frtb_ctp_ima_bnb(&prepared_b).unwrap();
    let snap_b = FrtbCtpImaQuoteSnapshot::from_solved(
        &prepared_b,
        &report_b,
        desk.base_market.clone(),
        desk.scenario,
    )
    .unwrap();
    assert!(snap_b.qccp().is_none());
    assert!(snap_b.qccp_enclosure().is_none());
    assert_eq!(
        snap_b.cap_status(),
        QccpClearingFrtbCapStatus::NotApplicable
    );
    let q_jet_b = snap_b.output("qccp_capital").unwrap();
    assert_eq!(q_jet_b.value(), 0.0);
    assert_eq!(q_jet_b.gradient(), &[0.0, 0.0]);
    assert_eq!(q_jet_b.hessian(), &[vec![0.0, 0.0], vec![0.0, 0.0]]);
    assert!(
        (snap_b.output("market_risk_capital").unwrap().value()
            - snap_b.output("total_regulatory_capital").unwrap().value())
        .abs()
            <= 1e-12
    );
    let panel_b = snap_b.render_panel();
    assert!(panel_b.contains("qccp_enclosure=N/A (Bilateral)"));
    assert!(panel_b.contains("route=Bilateral (no QCCP clearing charge)"));
}

#[test]
fn from_report_rejects_hessian_euler_enclosure_statutory_and_context_tampering() {
    let desk = DeskWorkstation::new();
    let spec = build_ctp_ima_spec(
        &desk,
        vec![
            QccpClearingFrtbRoute::Bilateral,
            QccpClearingFrtbRoute::Qccp,
        ],
    );
    let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    let valid_report = solve_frtb_ctp_ima_bnb(&prepared).unwrap();
    let market = desk.base_market.clone();

    // 1. Nonsymmetric Hessian on winner / CTP / IMA / QCCP jets.
    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ima_acr_capital.d2[0][1] = 2.0;
    r.winner.as_mut().unwrap().ima_acr_capital.d2[1][0] = -1.0;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ctp_drc.total_drc.d2[0][1] = 0.75;
    r.winner.as_mut().unwrap().ctp_drc.total_drc.d2[1][0] = -0.25;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    // 2. Broken DAG Euler conservation (residual out of tolerance & broken desk Euler sum).
    let mut r = valid_report.clone();
    r.winner
        .as_mut()
        .unwrap()
        .ima_dag_attribution
        .euler_conservation_residual = 1e-4;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().desk_euler_attributions[0].3 += 5.0;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    // 3. Broken IMA statutory decomposition & CTP statutory RWA / 0.5-floor / HBR identities.
    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ima_c_a.val += 2.0;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ctp_drc.total_rwa = Dual2::from_value(1.0);
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ctp_drc.buckets[0].drc_b.val += 1.0;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ctp_drc.portfolio_hbr = Dual2::from_value(1.25);
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    // 4. Broken outward-rounded enclosures (disjoint enclosure copied onto IMA ACR / CTP DRC).
    let mut r = valid_report.clone();
    let obj_bound = r.winner.as_ref().unwrap().interval_proof;
    assert!(
        !obj_bound.contains(r.winner.as_ref().unwrap().ima_acr_capital.val),
        "full objective bound must exclude standalone IMA ACR scalar"
    );
    r.winner.as_mut().unwrap().ima_acr_enclosure = obj_bound;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut r = valid_report.clone();
    r.winner.as_mut().unwrap().ctp_sbm_enclosure = obj_bound;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    // 5. Broken leaf accounting, infeasible status, topology mismatch, and date/scenario/version mismatch.
    let mut r = valid_report.clone();
    r.pruned_by_bound = r.pruned_by_bound.saturating_add(1);
    assert!(
        FrtbCtpImaQuoteSnapshot::from_report(
            &prepared,
            &r,
            market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .is_err()
    );

    let mut inf_spec = spec.clone();
    inf_spec.capital_cap = Some(0.0);
    let prepared_inf = prepare_frtb_ctp_ima_bnb(&inf_spec).unwrap();
    let inf_report = solve_frtb_ctp_ima_bnb(&prepared_inf).unwrap();
    assert_eq!(
        inf_report.status,
        QccpClearingFrtbSearchStatus::InfeasibleGrid
    );
    assert!(
        FrtbCtpImaQuoteSnapshot::from_solved(
            &prepared_inf,
            &inf_report,
            market.clone(),
            desk.scenario
        )
        .is_err()
    );
    assert!(
        FrtbCtpImaQuoteSnapshot::from_solved(
            &prepared_inf,
            &valid_report,
            market.clone(),
            desk.scenario
        )
        .is_err()
    );

    let mut bad_date_market = market.clone();
    bad_date_market.ref_date = bad_date_market.ref_date.add_days(1);
    assert!(
        FrtbCtpImaQuoteSnapshot::from_solved(
            &prepared,
            &valid_report,
            bad_date_market,
            desk.scenario
        )
        .is_err()
    );
    assert!(
        FrtbCtpImaQuoteSnapshot::from_solved(
            &prepared,
            &valid_report,
            market.clone(),
            ScenarioKind::RatesPlus50Bp,
        )
        .is_err()
    );
    for bad_ver in ["", "   ", "wrong-version"] {
        assert!(
            FrtbCtpImaQuoteSnapshot::from_report(
                &prepared,
                &valid_report,
                market.clone(),
                desk.scenario,
                bad_ver,
            )
            .is_err()
        );
    }

    let mut nan_market = market;
    nan_market.eq_spot = f64::NAN;
    assert!(
        FrtbCtpImaQuoteSnapshot::from_solved(&prepared, &valid_report, nan_market, desk.scenario)
            .is_err()
    );
}

#[test]
fn frtb_ctp_ima_workstation_invalidates_unconditionally_across_ticks_scenarios_and_mutations() {
    let desk = DeskWorkstation::new();
    let before_dag = (
        desk.dag.total_curve_recomputes,
        desk.dag.total_trade_recomputes,
        desk.dag.cached_trade_count(),
    );
    let spec = build_ctp_ima_spec(
        &desk,
        vec![
            QccpClearingFrtbRoute::Bilateral,
            QccpClearingFrtbRoute::Qccp,
        ],
    );
    let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    let report = solve_frtb_ctp_ima_bnb(&prepared).unwrap();
    let snap = FrtbCtpImaQuoteSnapshot::from_solved(
        &prepared,
        &report,
        desk.base_market.clone(),
        desk.scenario,
    )
    .unwrap();

    // 1. Normal tick invalidation & DAG cache non-interference.
    let mut ws = desk.with_frtb_ctp_ima_context(spec.context.clone());
    assert!(ws.snapshot().is_none());
    assert_eq!(ws.current_context(), &spec.context);
    ws.install(snap.clone()).unwrap();
    assert_eq!(ws.snapshot(), Some(&snap));
    assert_eq!(
        (
            ws.inner().dag.total_curve_recomputes,
            ws.inner().dag.total_trade_recomputes,
            ws.inner().dag.cached_trade_count(),
        ),
        before_dag
    );

    let normal_frame = ws.step_tick();
    assert_eq!(
        normal_frame.availability,
        FrtbCtpImaAvailability::Unavailable
    );
    assert!(normal_frame.snapshot.is_none());
    assert!(ws.snapshot().is_none());
    let unavail_dash = ws.render_dashboard(&normal_frame, false);
    assert!(
        unavail_dash
            .contains("FRTB-CTP/IMA/QCCP proposal unavailable (not installed or invalidated)")
    );

    // 2. Stressed scenario tick invalidation & Proposal dashboard rendering.
    let mut stress_desk = DeskWorkstation::new();
    stress_desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    let stress_spec = build_ctp_ima_spec(&stress_desk, vec![QccpClearingFrtbRoute::Qccp]);
    let stress_prep = prepare_frtb_ctp_ima_bnb(&stress_spec).unwrap();
    let stress_rep = solve_frtb_ctp_ima_bnb(&stress_prep).unwrap();
    let stressed_market = rates_plus_50bp_market(&stress_desk);
    let stress_snap = FrtbCtpImaQuoteSnapshot::from_solved(
        &stress_prep,
        &stress_rep,
        stressed_market,
        stress_desk.scenario,
    )
    .unwrap();

    let mut stress_ws = stress_desk.with_frtb_ctp_ima_context(stress_spec.context.clone());
    assert!(stress_ws.install(snap.clone()).is_err());
    stress_ws.install(stress_snap.clone()).unwrap();
    assert!(stress_ws.snapshot().is_some());

    let mut frame_desk = DeskWorkstation::new();
    frame_desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    let proposal_frame = FrtbCtpImaWorkstationFrame {
        legacy: frame_desk.step_tick(),
        snapshot: Some(Arc::new(stress_snap.clone())),
        availability: FrtbCtpImaAvailability::Proposal,
    };
    let prop_dash = stress_ws.render_dashboard(&proposal_frame, false);
    assert!(prop_dash.contains("FRTB-CTP/IMA/QCCP — proposal only"));

    let stressed_tick_frame = stress_ws.step_tick();
    assert_eq!(
        stressed_tick_frame.availability,
        FrtbCtpImaAvailability::Unavailable
    );
    assert!(stressed_tick_frame.snapshot.is_none());
    assert!(stress_ws.snapshot().is_none());

    // 3. replace_context, update_workstation (even no-op!), set_scenario (even same!), clear, into_inner.
    stress_ws.install(stress_snap.clone()).unwrap();
    let mut alt_ctx = stress_spec.context.clone();
    alt_ctx.quotes[0].raw_value += 0.001;
    stress_ws.replace_context(alt_ctx);
    assert!(stress_ws.snapshot().is_none());
    assert!(stress_ws.install(stress_snap.clone()).is_err());

    stress_ws.replace_context(stress_spec.context.clone());
    stress_ws.install(stress_snap.clone()).unwrap();
    // No-op mutation still clears unconditionally BEFORE calling closure.
    stress_ws.update_workstation(|_inner| {});
    assert!(stress_ws.snapshot().is_none());

    stress_ws.install(stress_snap.clone()).unwrap();
    stress_ws.update_workstation(|inner| inner.base_market.eq_spot += 1.0);
    assert!(stress_ws.snapshot().is_none());
    assert!(stress_ws.install(stress_snap.clone()).is_err());

    stress_ws.update_workstation(|inner| inner.base_market.eq_spot -= 1.0);
    stress_ws.install(stress_snap.clone()).unwrap();
    stress_ws.set_scenario(ScenarioKind::RatesPlus50Bp);
    assert!(stress_ws.snapshot().is_none());

    stress_ws.install(stress_snap.clone()).unwrap();
    stress_ws.clear();
    assert!(stress_ws.snapshot().is_none());

    stress_ws.install(stress_snap).unwrap();
    stress_ws.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    assert!(stress_ws.snapshot().is_none());

    let recovered = stress_ws.into_inner();
    assert_eq!(recovered.scenario, ScenarioKind::EquityCrashMinus15Pct);
}

#[test]
fn prelude_umbrella_smoke_exercises_certified_cos_four_factor_pdv_and_ctp_ima_workstation() {
    // 1. Junike-Pankrashkin certified COS strip pricer re-exported via ql_terminal::prelude::*
    let heston = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.70,
    };
    let strikes = [90.0_f64, 100.0, 110.0];
    let (prices, diag) = try_certified_cos_price_strip(
        &heston,
        100.0,
        &strikes,
        0.03,
        0.01,
        1.0,
        true,
        &CertifiedCosConfig::default(),
    )
    .unwrap();
    assert_eq!(prices.len(), 3);
    assert!(prices[0] > prices[1] && prices[1] > prices[2] && prices[2] > 0.0);
    assert!(diag.certified_trunc_error <= 5e-9 + 1e-15);
    assert!(diag.certified_series_error <= 5e-9 + 1e-15);

    // 2. Gazzani-Guyon 4-Factor Path-Dependent Volatility (4FPDV) re-exported via prelude
    let pdv_params = FourFactorPdvParams {
        beta0: 0.08,
        beta1: -0.12,
        beta2: 0.55,
        beta12: 0.0,
        lambda10: 45.0,
        lambda11: 8.0,
        theta1: 0.35,
        lambda20: 35.0,
        lambda21: 5.0,
        theta2: 0.40,
    };
    let returns = [-0.012_f64, 0.004, -0.008, 0.006, -0.003];
    let state = init_pdv_state_from_returns(&pdv_params, &returns, 1.0 / 252.0);
    let inst_vol = state.instantaneous_vol(&pdv_params, 1e-3);
    let vix_var = pdv_vix_var_analytical_ode_beta12_zero(&pdv_params, &state, 30.0 / 365.0);
    assert!(inst_vol.is_finite() && inst_vol > 0.0);
    assert!(vix_var.is_finite() && vix_var > 0.0);

    // 3. FrtbCtpImaQuoteSnapshot & FrtbCtpImaWorkstation re-exported via prelude
    let desk = DeskWorkstation::new();
    let spec = build_ctp_ima_spec(&desk, vec![QccpClearingFrtbRoute::Qccp]);
    let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    let report = solve_frtb_ctp_ima_bnb(&prepared).unwrap();
    let snapshot = FrtbCtpImaQuoteSnapshot::from_solved(
        &prepared,
        &report,
        desk.base_market.clone(),
        desk.scenario,
    )
    .unwrap();
    let mut ws: FrtbCtpImaWorkstation = desk.with_frtb_ctp_ima_context(spec.context);
    ws.install(snapshot).unwrap();
    assert!(ws.snapshot().is_some());
    let frame = ws.step_tick();
    assert_eq!(frame.availability, FrtbCtpImaAvailability::Unavailable);
}
