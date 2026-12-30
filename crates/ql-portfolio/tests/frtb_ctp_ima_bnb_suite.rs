mod common;

use ql_portfolio::*;
use ql_time::Date;
use ql_xva::{
    BaselFrtbImaError, FrtbCtpBucketSensitivityDelta, FrtbCtpDrcSpec, FrtbCtpHedgeLotSpec,
    FrtbCtpInstrumentKind, FrtbCtpPosition, FrtbSecCtpError, FrtbSecSbmBucket,
    FrtbSecSbmFactorMeta, FrtbSecSbmRiskClass, FrtbSecSbmSpec, PlatZone, QccpAccountEad,
    QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile, QccpSpec, QccpSubAccountIdentity,
    SecErbaRating, SecIrbaPoolSegment, SecTrancheCapitalApproach, TradeNmrfContribution,
    build_csr_sec_intra_corr_matrix, csr_sec_ctp_default_risk_weight,
};
use std::error::Error;
use std::time::Instant;

fn make_quotes<const Q: usize>() -> Vec<QccpClearingQuoteCoordinate> {
    (0..Q)
        .map(|k| QccpClearingQuoteCoordinate {
            id: format!("quote-{k:02}"),
            raw_value: 0.0075 + 0.0012 * (k as f64),
            unit: 0.0001,
            display_bump: 1.0,
        })
        .collect()
}

fn make_context<const Q: usize>() -> QccpClearingFrtbContext {
    QccpClearingFrtbContext {
        as_of: Date::from_ymd(2026, 4, 15).unwrap(),
        scenario_tag: "Medium".into(),
        reporting_currency: "USD".into(),
        parameter_version: "basel-mar21-mar22-mar33-cre54".into(),
        quotes: make_quotes::<Q>(),
    }
}

fn make_ctp_components() -> (
    FrtbCtpDrcSpec<f64>,
    FrtbSecSbmSpec<f64>,
    Vec<FrtbCtpHedgeLotSpec>,
    Vec<f64>,
) {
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
    let ctp_hedge_unit_costs = vec![0.65, 0.55];

    (ctp_drc, ctp_sbm, ctp_hedges, ctp_hedge_unit_costs)
}

fn make_scenario_blocks(num_trades: usize, num_scenarios: usize) -> [[[Vec<Vec<f64>>; 3]; 5]; 5] {
    std::array::from_fn(|rc| {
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
                                    1.4 + 0.25 * ((m + rc) % 3) as f64
                                } else {
                                    0.0
                                };
                                p_mult * ((0.9 + 0.18 * (m as f64)) * angle.sin() + tail_spike)
                            })
                            .collect()
                    })
                    .collect()
            })
        })
    })
}

fn make_qccp_spec() -> QccpSpec<f64> {
    QccpSpec {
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
    }
}

fn base_fixture<const Q: usize>() -> FrtbCtpImaBnbSpec<Q> {
    let (ctp_drc, ctp_sbm, ctp_hedges, ctp_hedge_unit_costs) = make_ctp_components();
    let num_trades = 6;
    let risk_class_blocks = make_scenario_blocks(num_trades, 24);

    let desks = vec![
        FrtbImaDeskSpec {
            desk_id: "g10-rates-green".into(),
            plat_zone: PlatZone::Green,
            standalone_sa_capital: 58.0,
            drc_ima_contribution: 4.0,
            trade_indices: vec![0, 1],
        },
        FrtbImaDeskSpec {
            desk_id: "index-eq-amber".into(),
            plat_zone: PlatZone::Amber,
            standalone_sa_capital: 46.0,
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
                4.5, 3.5, 2.0, 1.5, 1.0, 0.5,
            ]),
            modellable_imcc_impact_scale: 0.15,
            vendor_subscription_cost: 1.20,
        },
        FrtbNmrfVendorOption {
            bucket_id: "nmrf-bespoke-csr".into(),
            contribution: TradeNmrfContribution::IdiosyncraticCsr(vec![
                2.0, 1.0, 3.5, 2.5, 0.5, 0.5,
            ]),
            modellable_imcc_impact_scale: 0.18,
            vendor_subscription_cost: 1.10,
        },
    ];

    let quote_hedges = vec![
        (0..Q).map(|k| -0.0075 - 0.0012 * (k as f64)).collect(),
        vec![0.0; Q],
        vec![0.025; Q],
    ];

    FrtbCtpImaBnbSpec {
        context: make_context::<Q>(),
        ctp_drc,
        ctp_sbm,
        ctp_hedges,
        ctp_hedge_unit_costs,
        num_trades,
        risk_class_blocks,
        desks,
        nmrf_options,
        bank_wide_var_99_exceptions: 5,
        prior_59_days_imcc_ses: None,
        qccp: make_qccp_spec(),
        axes: FrtbCtpImaBnbAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            ctp_hedge_lots: vec![vec![0.0, 0.0], vec![1.0, 0.5], vec![2.0, 1.0]],
            desk_ima_masks: vec![0b0000, 0b0001, 0b0011, 0b1111],
            nmrf_subscription_masks: vec![0b00, 0b01, 0b11],
            quote_hedges,
            client_account_routes: vec![None, Some(2)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    }
}

fn assert_symmetric_bitwise_parity<const Q: usize>(
    ex: &FrtbCtpImaBnbReport<Q>,
    bnb: &FrtbCtpImaBnbReport<Q>,
) {
    assert_eq!(ex.proof_scope, FRTB_CTP_IMA_PROOF_SCOPE);
    assert_eq!(bnb.proof_scope, FRTB_CTP_IMA_PROOF_SCOPE);
    assert_eq!(bnb.visited_leaves + bnb.pruned_leaves, bnb.full_cardinality);
    assert_eq!(bnb.pruned_by_cap + bnb.pruned_by_bound, bnb.pruned_leaves);
    assert_eq!(ex.visited_leaves, ex.full_cardinality);
    assert_eq!(ex.pruned_leaves, 0);

    for parity in [
        compare_frtb_ctp_ima_reports(ex, bnb).unwrap(),
        compare_frtb_ctp_ima_reports(bnb, ex).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
}

fn single_ima_decision() -> FrtbCtpImaBnbSpec<2> {
    let mut s = base_fixture::<2>();
    s.axes.routes.truncate(1);
    s.axes.desk_ima_masks = vec![3];
    s.axes.nmrf_subscription_masks.truncate(1);
    s.axes.quote_hedges.truncate(1);
    s.axes.ctp_hedge_lots.truncate(1);
    s.axes.client_account_routes.truncate(1);
    s.axes.default_fund_routes.truncate(1);
    s
}

#[test]
fn mar32_backtest_count_is_validated_before_preparing_ima_masks() {
    let mut spec = single_ima_decision();
    spec.bank_wide_var_99_exceptions = 250;
    prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    spec.bank_wide_var_99_exceptions = 251;
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&spec),
        Err(FrtbCtpImaBnbError::ImaError(
            BaselFrtbImaError::InvalidParameter(_)
        ))
    ));
}

#[test]
fn capital_cap_is_inclusive_at_the_exact_leaf_charge() {
    let mut s = single_ima_decision();
    let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
    let w = evaluate_frtb_ctp_ima_decision(&p, 0).unwrap().unwrap();
    let charge = w.total_regulatory_capital.val;
    for (cap, feasible) in [(charge, true), (charge.next_down(), false)] {
        s.capital_cap = Some(cap);
        let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
        let leaf = evaluate_frtb_ctp_ima_decision(&p, 0).unwrap();
        let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
        let bnb = solve_frtb_ctp_ima_bnb(&p).unwrap();
        assert_eq!(leaf.is_some(), feasible);
        assert_symmetric_bitwise_parity(&ex, &bnb);
        assert_eq!(bnb.winner.is_some(), feasible);
        p.validate_report_cap(&bnb).unwrap();
        if let Some(w) = &bnb.winner {
            assert_eq!(w.cap_status, QccpClearingFrtbCapStatus::NotApplicable);
            assert_eq!(bnb.cap_status, QccpClearingFrtbCapStatus::NotCapped);
            let mut bad = bnb.clone();
            bad.cap_status = w.cap_status;
            assert!(p.validate_report_cap(&bad).is_err());
            let mut bad = bnb.clone();
            bad.winner.as_mut().unwrap().total_regulatory_capital.val = cap.next_up();
            assert!(p.validate_report_cap(&bad).is_err());
        }
    }
}

#[test]
fn finite_discrete_hedges_use_their_prepared_charges() {
    let mut s = single_ima_decision();
    s.ctp_hedge_unit_costs[0] = 1e-307;
    s.ctp_hedges[0].unit_drc_positions.clear();
    let delta = &mut s.ctp_hedges[0].unit_sbm_deltas[0];
    delta.delta_per_lot.fill(-1e-307);
    delta.vega_per_lot.clear();
    delta.curvature_up_pnl_per_lot.clear();
    delta.curvature_down_pnl_per_lot.clear();
    s.axes.ctp_hedge_lots = vec![vec![1e308, 0.], vec![1.2e308, 0.]];
    let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
    let bnb = solve_frtb_ctp_ima_bnb(&p).unwrap();
    assert_symmetric_bitwise_parity(&ex, &bnb);
    assert_eq!(bnb.winner.unwrap().decision.rank, 0);
}

#[test]
fn large_ima_charges_allow_roundoff_and_compare_all_attributions() {
    let mut s = single_ima_decision();
    let scale = 1e7;
    for loss in s
        .risk_class_blocks
        .iter_mut()
        .flatten()
        .flatten()
        .flatten()
        .flatten()
    {
        *loss *= scale;
    }
    for desk in &mut s.desks {
        desk.standalone_sa_capital *= scale;
        desk.drc_ima_contribution *= scale;
    }
    for option in &mut s.nmrf_options {
        let (TradeNmrfContribution::NonIdiosyncratic(v)
        | TradeNmrfContribution::IdiosyncraticCsr(v)
        | TradeNmrfContribution::IdiosyncraticEquity(v)) = &mut option.contribution;
        for value in v {
            *value *= scale;
        }
    }
    let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
    let mut bnb = solve_frtb_ctp_ima_bnb(&p).unwrap();
    assert_symmetric_bitwise_parity(&ex, &bnb);
    let dag = &mut bnb.winner.as_mut().unwrap().ima_dag_attribution;
    assert!(dag.euler_conservation_residual <= 4.0 * f64::EPSILON * dag.acr_total);
    dag.scenario_date_adjoints[0][0][0][0] += 1.;
    assert!(
        !compare_frtb_ctp_ima_reports(&ex, &bnb)
            .unwrap()
            .financial_bits_equal
    );
    bnb.winner
        .as_mut()
        .unwrap()
        .ima_dag_attribution
        .euler_conservation_residual = -1.;
    assert!(compare_frtb_ctp_ima_reports(&ex, &bnb).is_err());
}

#[test]
fn rolling_average_at_large_finite_charge_keeps_enclosure_and_euler_sum() {
    let mut spec = single_ima_decision();
    let amount = 4e306;
    spec.prior_59_days_imcc_ses = Some(vec![(amount, amount); 59]);
    spec.bank_wide_var_99_exceptions = 7;
    let p = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
    let bnb = solve_frtb_ctp_ima_bnb(&p).unwrap();
    assert_symmetric_bitwise_parity(&ex, &bnb);
    let winner = bnb.winner.unwrap();
    let expected = (59. / 60.) * (1.83 + 1.);
    assert!((winner.ima_acr_capital.val / amount - expected).abs() < 2e-14);
    assert!(
        winner
            .ima_acr_enclosure
            .contains(winner.ima_acr_capital.val)
    );
    assert!(winner.ima_dag_attribution.euler_conservation_residual / amount < 2e-14);
}

#[test]
fn unconstrained_cap_binding_cap_infeasible_and_tie_breaking_parity() {
    // 1. Unconstrained fixture (also verifies Red & BacktestDisqualified mask deduplication:
    //    0b1111 & 0b0011 == 0b0011 -> 3 unique desk masks -> 2 * 3 * 3 * 3 * 3 * 2 * 2 = 648 leaves).
    let spec = base_fixture::<2>();
    let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    assert_eq!(prepared.axes().desk_ima_masks, vec![0b0000, 0b0001, 0b0011]);
    assert_eq!(prepared.cardinality(), 648);
    assert_eq!(
        prepared.topology_digest(),
        prepare_frtb_ctp_ima_bnb(&spec).unwrap().topology_digest()
    );

    let ex = solve_frtb_ctp_ima_exhaustive(&prepared).unwrap();
    let bnb = solve_frtb_ctp_ima_bnb(&prepared).unwrap();
    assert_eq!(bnb.status, QccpClearingFrtbSearchStatus::GlobalGridOptimum);
    assert!(
        bnb.pruned_leaves > 400,
        "expected aggressive interval pruning, got pruned={} visited={}",
        bnb.pruned_leaves,
        bnb.visited_leaves
    );
    assert_symmetric_bitwise_parity(&ex, &bnb);

    // Check leaf enclosures and domain lower bound across sampled & boundary ranks.
    let domain_lo = bnb.search_domain_lower_bound.unwrap();
    for rank in (0..prepared.cardinality()).step_by(17) {
        let w = evaluate_frtb_ctp_ima_decision(&prepared, rank)
            .unwrap()
            .unwrap();
        assert!(w.financial_bits_equal);
        assert!(w.interval_proof.contains(w.objective.val));
        assert!(w.interval_proof.lo() < w.objective.val);
        assert!(w.objective.val < w.interval_proof.hi());
        assert_eq!(
            w.interval_proof.endpoints(),
            (w.interval_proof.lo(), w.interval_proof.hi())
        );
        assert!(w.market_risk_enclosure.contains(w.market_risk_capital.val));
        assert!(w.ctp_drc_enclosure.contains(w.ctp_drc_capital.val));
        assert!(w.ctp_sbm_enclosure.contains(w.ctp_sbm_capital.val));
        assert!(w.ima_acr_enclosure.contains(w.ima_acr_capital.val));
        if let Some(ref qk) = w.qccp_capital {
            assert!(w.qccp_enclosure.unwrap().contains(qk.val));
        } else {
            assert!(w.qccp_enclosure.is_none());
        }
        assert!(domain_lo <= w.objective.val);
    }

    // 2. Cap-binding fixture: choose `capital_cap` strictly below unhedged CTP regulatory capital
    //    and strictly above hedged `[2.0, 1.0]` regulatory capital, with steep CTP hedge unit costs
    //    so unconstrained prefers `[0.0, 0.0]` while `capital_cap` forces `[2.0, 1.0]` and prunes by cap!
    let mut cap_spec = spec.clone();
    cap_spec.ctp_hedge_unit_costs = vec![80.0, 60.0];
    let unhedged_reg_cap = {
        let mut s = cap_spec.clone();
        s.axes.ctp_hedge_lots = vec![vec![0.0, 0.0]];
        s.axes.routes = vec![QccpClearingFrtbRoute::Bilateral];
        let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
        solve_frtb_ctp_ima_bnb(&p)
            .unwrap()
            .winner
            .unwrap()
            .total_regulatory_capital
            .val
    };
    let fully_hedged_reg_cap = {
        let mut s = cap_spec.clone();
        s.axes.ctp_hedge_lots = vec![vec![2.0, 1.0]];
        s.axes.routes = vec![QccpClearingFrtbRoute::Bilateral];
        let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
        solve_frtb_ctp_ima_bnb(&p)
            .unwrap()
            .winner
            .unwrap()
            .total_regulatory_capital
            .val
    };
    assert!(unhedged_reg_cap > fully_hedged_reg_cap + 5.0);

    let p_uncapped_expensive = prepare_frtb_ctp_ima_bnb(&cap_spec).unwrap();
    let w_uncapped_expensive = solve_frtb_ctp_ima_bnb(&p_uncapped_expensive)
        .unwrap()
        .winner
        .unwrap();
    assert_eq!(w_uncapped_expensive.decision.ctp_hedge_lots, vec![0.0, 0.0]);

    cap_spec.capital_cap = Some(0.5 * (unhedged_reg_cap + fully_hedged_reg_cap));
    let p_capped = prepare_frtb_ctp_ima_bnb(&cap_spec).unwrap();
    let ex_capped = solve_frtb_ctp_ima_exhaustive(&p_capped).unwrap();
    let bnb_capped = solve_frtb_ctp_ima_bnb(&p_capped).unwrap();
    assert_eq!(
        bnb_capped.status,
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    );
    assert!(bnb_capped.pruned_by_cap > 0);
    assert!(bnb_capped.pruned_leaves > 0);
    assert_ne!(
        bnb_capped.winner.as_ref().unwrap().decision.ctp_hedge_lots,
        vec![0.0, 0.0]
    );
    assert!(
        bnb_capped
            .winner
            .as_ref()
            .unwrap()
            .total_regulatory_capital
            .val
            <= cap_spec.capital_cap.unwrap()
    );
    assert_symmetric_bitwise_parity(&ex_capped, &bnb_capped);

    // 3. Cap-infeasible fixture (`capital_cap = Some(0.0)`): root-pruned in 0 visited leaves!
    let mut inf_spec = spec.clone();
    inf_spec.capital_cap = Some(0.0);
    let p_inf = prepare_frtb_ctp_ima_bnb(&inf_spec).unwrap();
    let ex_inf = solve_frtb_ctp_ima_exhaustive(&p_inf).unwrap();
    let bnb_inf = solve_frtb_ctp_ima_bnb(&p_inf).unwrap();
    assert_eq!(bnb_inf.status, QccpClearingFrtbSearchStatus::InfeasibleGrid);
    assert_eq!(bnb_inf.cap_status, QccpClearingFrtbCapStatus::CapInfeasible);
    assert!(bnb_inf.winner.is_none());
    assert_eq!(bnb_inf.visited_leaves, 0);
    assert_eq!(bnb_inf.pruned_by_cap, p_inf.cardinality());
    assert_symmetric_bitwise_parity(&ex_inf, &bnb_inf);

    // 4. Tie-breaking fixture: Bilateral route has exact objective ties across multiple
    //    `(client_account_route, default_fund_route)` combinations AND symmetric quote hedges;
    //    both BnB and Exhaustive must pick the smallest canonical rank while still pruning suboptimal subtrees.
    let mut tie_spec = spec;
    tie_spec.axes.routes = vec![
        QccpClearingFrtbRoute::Bilateral,
        QccpClearingFrtbRoute::Qccp,
    ];
    tie_spec.axes.client_account_routes = vec![None, Some(0), Some(1), Some(2)];
    tie_spec.axes.default_fund_routes = vec![0, 1];
    let p_tie = prepare_frtb_ctp_ima_bnb(&tie_spec).unwrap();
    let ex_tie = solve_frtb_ctp_ima_exhaustive(&p_tie).unwrap();
    let bnb_tie = solve_frtb_ctp_ima_bnb(&p_tie).unwrap();
    assert!(bnb_tie.pruned_leaves > 0);
    assert_symmetric_bitwise_parity(&ex_tie, &bnb_tie);
    let w_tie = bnb_tie.winner.as_ref().unwrap();
    assert_eq!(w_tie.decision.route, QccpClearingFrtbRoute::Bilateral);
    assert_eq!(
        w_tie.decision.client_account_route,
        p_tie.axes().client_account_routes[0]
    );
    assert_eq!(w_tie.decision.default_fund_route, 0);
}

#[test]
fn mar33_43_amber_plat_cliff_selects_sa_for_amber_desk_and_keeps_green_on_ima() {
    // The aligned Amber desk increases C_A by less than its standalone charge.
    // Including its share of the Green desk savings in H reverses that ranking.
    let mut spec = base_fixture::<2>();
    spec.num_trades = 3;
    let s_count = 40;
    spec.risk_class_blocks = std::array::from_fn(|rc| {
        std::array::from_fn(|_lh| {
            std::array::from_fn(|_pr| {
                (0..s_count)
                    .map(|s| {
                        let base_tail = if s == 0 { 1.0 } else { -0.02 };
                        let scale = if rc == 0 { 1.0 } else { 0.1 };
                        // Trade 0 (Green): modest loss; Trade 1 (Amber): aligned tail loss; Trade 2 (Red): small.
                        vec![
                            scale * 3.2 * base_tail,
                            scale * 2.6 * base_tail,
                            scale * 0.5 * base_tail,
                        ]
                    })
                    .collect()
            })
        })
    });
    spec.desks = vec![
        FrtbImaDeskSpec {
            desk_id: "green-core".into(),
            plat_zone: PlatZone::Green,
            standalone_sa_capital: 160.0,
            drc_ima_contribution: 0.0,
            trade_indices: vec![0],
        },
        FrtbImaDeskSpec {
            desk_id: "amber-cliff".into(),
            plat_zone: PlatZone::Amber,
            standalone_sa_capital: 26.0,
            drc_ima_contribution: 0.0,
            trade_indices: vec![1],
        },
        FrtbImaDeskSpec {
            desk_id: "red-mandatory-sa".into(),
            plat_zone: PlatZone::Red,
            standalone_sa_capital: 10.0,
            drc_ima_contribution: 5.0,
            trade_indices: vec![2],
        },
    ];
    spec.nmrf_options.clear();
    spec.bank_wide_var_99_exceptions = 0; // m_c = 1.50
    spec.axes = FrtbCtpImaBnbAxes {
        routes: vec![QccpClearingFrtbRoute::Bilateral],
        ctp_hedge_lots: vec![vec![1.0, 0.5]],
        desk_ima_masks: vec![0b000, 0b001, 0b010, 0b011, 0b111],
        nmrf_subscription_masks: vec![0],
        quote_hedges: vec![vec![-0.0075, -0.0087], vec![0.02, 0.02]],
        client_account_routes: vec![None],
        default_fund_routes: vec![0],
    };

    let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    // `0b111` masks off Red bit 2 -> deduplicates to `[0b000, 0b001, 0b010, 0b011]`.
    assert_eq!(
        prepared.axes().desk_ima_masks,
        vec![0b000, 0b001, 0b010, 0b011]
    );

    let ex = solve_frtb_ctp_ima_exhaustive(&prepared).unwrap();
    let bnb = solve_frtb_ctp_ima_bnb(&prepared).unwrap();
    assert!(bnb.pruned_leaves > 0);
    assert_symmetric_bitwise_parity(&ex, &bnb);

    let winner = bnb.winner.as_ref().unwrap();
    // Certified winner elects IMA (`1`) for `green-core` and SA (`0`) for `amber-cliff` (`0b001`)!
    assert_eq!(winner.decision.desk_ima_mask, 0b001);
    assert_eq!(winner.amber_plat_surcharge_h.val, 0.0);
    assert!((winner.sa_fallback_capital.val - 36.0).abs() < 1e-9);

    // Compare directly against leaf where both Green and Amber elect IMA (`0b011`, rank = 3 * 2 + 0 = 6):
    let both_ima_rank = (0..prepared.cardinality())
        .find(|&r| {
            let w = evaluate_frtb_ctp_ima_decision(&prepared, r)
                .unwrap()
                .unwrap();
            w.decision.desk_ima_mask == 0b011
                && w.decision.quote_hedge_coordinates == vec![-0.0075, -0.0087]
        })
        .unwrap();
    let both_ima = evaluate_frtb_ctp_ima_decision(&prepared, both_ima_rank)
        .unwrap()
        .unwrap();
    // Verify that `amber-cliff`'s standalone SA (26.0) is LARGER than its marginal C_A addition,
    // YET `both_ima` has higher total ACR strictly because `amber_plat_surcharge_h > 0` taxes Green's surplus!
    let marginal_c_a = both_ima.ima_c_a.val - winner.ima_c_a.val;
    assert!(
        marginal_c_a < 26.0,
        "marginal C_A ({marginal_c_a}) must be < standalone SA_A (26.0) to prove pure H-cliff dominance"
    );
    assert!(both_ima.amber_plat_surcharge_h.val > 10.0);
    assert!(both_ima.ima_acr_capital.val > winner.ima_acr_capital.val + 1.5);
}

#[test]
fn mar31_13_nmrf_vendor_feed_subscription_flips_between_low_and_high_data_fees() {
    // Two systematic `NonIdiosyncratic` NMRF buckets (`rho_SES = 0.6` -> punitive cross-bucket charge):
    let mut low_fee_spec = base_fixture::<2>();
    low_fee_spec.nmrf_options = vec![
        FrtbNmrfVendorOption {
            bucket_id: "sys-cms-10y30y".into(),
            contribution: TradeNmrfContribution::NonIdiosyncratic(vec![
                8.0, 6.0, 4.0, 2.0, 0.0, 0.0,
            ]),
            modellable_imcc_impact_scale: 0.12,
            vendor_subscription_cost: 0.75,
        },
        FrtbNmrfVendorOption {
            bucket_id: "sys-infl-zc".into(),
            contribution: TradeNmrfContribution::NonIdiosyncratic(vec![
                7.0, 5.0, 3.0, 1.0, 0.0, 0.0,
            ]),
            modellable_imcc_impact_scale: 0.10,
            vendor_subscription_cost: 0.85,
        },
    ];
    low_fee_spec.axes.desk_ima_masks = vec![0b0011];
    low_fee_spec.axes.nmrf_subscription_masks = vec![0b00, 0b01, 0b10, 0b11];

    // 1. Low vendor fee: subscribes to both feeds (`0b11`), eliminating `nmrf_ses_capital -> 0.0`!
    let p_low = prepare_frtb_ctp_ima_bnb(&low_fee_spec).unwrap();
    let ex_low = solve_frtb_ctp_ima_exhaustive(&p_low).unwrap();
    let bnb_low = solve_frtb_ctp_ima_bnb(&p_low).unwrap();
    assert!(bnb_low.pruned_leaves > 0);
    assert_symmetric_bitwise_parity(&ex_low, &bnb_low);
    let w_low = bnb_low.winner.as_ref().unwrap();
    assert_eq!(w_low.decision.nmrf_subscription_mask, 0b11);
    assert_eq!(w_low.nmrf_ses_capital.val, 0.0);

    // 2. High vendor fee: leaves both feeds unsubscribed (`0b00`), absorbing `rho_SES = 0.6` SES!
    let mut high_fee_spec = low_fee_spec.clone();
    high_fee_spec.nmrf_options[0].vendor_subscription_cost = 60.0;
    high_fee_spec.nmrf_options[1].vendor_subscription_cost = 65.0;
    let p_high = prepare_frtb_ctp_ima_bnb(&high_fee_spec).unwrap();
    let ex_high = solve_frtb_ctp_ima_exhaustive(&p_high).unwrap();
    let bnb_high = solve_frtb_ctp_ima_bnb(&p_high).unwrap();
    assert!(bnb_high.pruned_leaves > 0);
    assert_symmetric_bitwise_parity(&ex_high, &bnb_high);
    let w_high = bnb_high.winner.as_ref().unwrap();
    assert_eq!(w_high.decision.nmrf_subscription_mask, 0b00);
    assert!(w_high.nmrf_ses_capital.val > 25.0);

    // 3. Asymmetric vendor fees: cheap feed 0 (`0.75`), expensive feed 1 (`65.0`) -> selects `0b01`!
    let mut split_fee_spec = low_fee_spec;
    split_fee_spec.nmrf_options[1].vendor_subscription_cost = 65.0;
    let p_split = prepare_frtb_ctp_ima_bnb(&split_fee_spec).unwrap();
    let ex_split = solve_frtb_ctp_ima_exhaustive(&p_split).unwrap();
    let bnb_split = solve_frtb_ctp_ima_bnb(&p_split).unwrap();
    assert_symmetric_bitwise_parity(&ex_split, &bnb_split);
    assert_eq!(
        bnb_split
            .winner
            .as_ref()
            .unwrap()
            .decision
            .nmrf_subscription_mask,
        0b01
    );
}

#[test]
fn dual2_4_winner_gradients_and_hessians_match_central_fd_and_euler_conservation() {
    let mut spec = base_fixture::<4>();
    spec.prior_59_days_imcc_ses = Some(
        (0..59)
            .map(|u| (26.0 + 0.08 * (u as f64), 10.0 + 0.03 * (u as f64)))
            .collect(),
    );
    spec.desks[0].standalone_sa_capital = 120.0;
    spec.desks[1].standalone_sa_capital = 90.0;
    spec.qccp.accounts.push(QccpAccountEad {
        account_id: "house-cm-b".into(),
        member_id: "cm-b".into(),
        identity: QccpSubAccountIdentity::House,
        ead: 85.0,
        client_protection: None,
    });
    spec.qccp.non_qccp_cap = Some(500.0); // NotCapped smooth QCCP branch
    spec.ctp_hedge_unit_costs = vec![0.20, 0.20];
    spec.axes = FrtbCtpImaBnbAxes {
        routes: vec![QccpClearingFrtbRoute::Qccp],
        ctp_hedge_lots: vec![vec![0.25, 0.0], vec![0.0, 0.0]],
        desk_ima_masks: vec![0b0011],
        nmrf_subscription_masks: vec![0b01],
        quote_hedges: vec![vec![0.001, -0.0005, 0.0015, -0.001], vec![0.04; 4]],
        client_account_routes: vec![Some(2)],
        default_fund_routes: vec![0],
    };

    let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
    let ex = solve_frtb_ctp_ima_exhaustive(&prepared).unwrap();
    let bnb = solve_frtb_ctp_ima_bnb(&prepared).unwrap();
    assert_symmetric_bitwise_parity(&ex, &bnb);

    let w = bnb.winner.as_ref().unwrap();
    assert!(w.ctp_drc_capital.val > 0.0);
    assert!(w.ctp_sbm_capital.val > 0.0);
    assert!(w.ima_acr_capital.val > 0.0);
    // Both eligible desks share the same quote scale as their DRC (4+3).
    let eligible_sa = w.drc_ima_capital.val * (210.0 / 7.0);
    let ima = w.ima_c_a.val + w.drc_ima_capital.val;
    let h = 0.5 * (90.0 / 210.0) * (eligible_sa - ima);
    assert!(h > 0.0);
    assert!((w.amber_plat_surcharge_h.val - h).abs() < 1e-11);
    assert!((w.ima_acr_capital.val - (ima + h + w.sa_fallback_capital.val)).abs() < 1e-11);
    assert!((w.ima_dag_attribution.acr_total - w.ima_acr_capital.val).abs() < 1e-10);
    assert!(w.nmrf_ses_capital.val > 0.0);
    assert!(w.qccp_capital.as_ref().unwrap().val > 0.0);

    // Verify exact DAG Euler conservation (`< 1e-11`) and per-desk Euler aggregation.
    assert!(
        w.ima_dag_attribution.euler_conservation_residual < 1e-11,
        "Euler residual = {}",
        w.ima_dag_attribution.euler_conservation_residual
    );
    assert!((w.ima_dag_attribution.acr_total - w.ima_acr_capital.val).abs() < 1e-11);
    let desk_sum: f64 = w.desk_euler_attributions.iter().map(|d| d.3).sum();
    let recon = desk_sum + w.ima_dag_attribution.frozen_prior_history_acr;
    assert!(
        (recon - w.ima_acr_capital.val).abs() < 1e-11,
        "desk Euler sum + frozen history ({recon}) != ima_acr_capital ({})",
        w.ima_acr_capital.val
    );
    assert!(w.desk_euler_attributions[0].2); // Green elected IMA
    assert!(w.desk_euler_attributions[1].2); // Amber elected IMA
    assert!(!w.desk_euler_attributions[2].2); // Red forced SA
    assert!(!w.desk_euler_attributions[3].2); // BacktestDisqualified forced SA

    // Verify Hessian symmetry across all jets.
    for jet in [
        &w.objective,
        &w.total_regulatory_capital,
        &w.market_risk_capital,
        &w.ctp_drc_capital,
        &w.ctp_sbm_capital,
        &w.ima_acr_capital,
        w.qccp_capital.as_ref().unwrap(),
    ] {
        assert!(jet.d1.iter().all(|g| g.abs() > 1e-6));
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(jet.d2[i][j], jet.d2[j][i]);
            }
        }
    }

    let eval_at = |qs: [f64; 4]| -> [f64; 6] {
        let mut s = spec.clone();
        for (k, &v) in qs.iter().enumerate() {
            s.context.quotes[k].raw_value = v;
        }
        let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
        let leaf = evaluate_frtb_ctp_ima_decision(&p, w.decision.rank)
            .unwrap()
            .unwrap();
        [
            leaf.objective.val,
            leaf.market_risk_capital.val,
            leaf.ctp_drc_capital.val,
            leaf.ctp_sbm_capital.val,
            leaf.ima_acr_capital.val,
            leaf.qccp_capital.unwrap().val,
        ]
    };

    let base_q = [
        spec.context.quotes[0].raw_value,
        spec.context.quotes[1].raw_value,
        spec.context.quotes[2].raw_value,
        spec.context.quotes[3].raw_value,
    ];
    let target_jets = [
        &w.objective,
        &w.market_risk_capital,
        &w.ctp_drc_capital,
        &w.ctp_sbm_capital,
        &w.ima_acr_capital,
        w.qccp_capital.as_ref().unwrap(),
    ];

    common::assert_dual2_jets_match_central_fd(
        eval_at,
        base_q,
        target_jets,
        &common::Dual2FdCheck {
            d2_count: target_jets.len(),
            h1: 1.0e-7,
            h2: 1.0e-4,
            d1_tol: |d| 1e-6 * d.abs().max(1.0),
            d2_tol: |d| 1e-5 * d.abs().max(1.0),
        },
    );
}

#[test]
fn q24_two_mib_stack_safety_pruning_and_speedup() {
    let handle = std::thread::Builder::new()
        .name("ctp-ima-bnb-2mib".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let mut spec = base_fixture::<24>();
            spec.axes.quote_hedges = (0..6)
                .map(|h| {
                    if h == 0 {
                        (0..24).map(|k| -0.0075 - 0.0012 * (k as f64)).collect()
                    } else {
                        vec![0.015 * (h as f64); 24]
                    }
                })
                .collect();
            let prepared = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
            assert_eq!(prepared.cardinality(), 1296);

            let t0 = Instant::now();
            let ex = Box::new(solve_frtb_ctp_ima_exhaustive(&prepared).unwrap());
            let dt_ex = t0.elapsed();

            let t1 = Instant::now();
            let bnb = Box::new(solve_frtb_ctp_ima_bnb(&prepared).unwrap());
            let dt_bnb = t1.elapsed();

            assert_symmetric_bitwise_parity(&ex, &bnb);
            assert!(
                bnb.pruned_leaves > 1000,
                "expected > 1000 pruned leaves at Q=24, got pruned={} visited={}",
                bnb.pruned_leaves,
                bnb.visited_leaves
            );
            let speedup = dt_ex.as_secs_f64() / dt_bnb.as_secs_f64().max(1e-9);
            assert!(
                speedup >= 3.0,
                "expected >= 3.0x speedup at Q=24, got {speedup:.2}x (ex={dt_ex:?}, bnb={dt_bnb:?})"
            );
        })
        .unwrap();

    handle.join().unwrap();
}

#[test]
fn validation_guards_cover_all_frtb_ctp_ima_bnb_error_variants() {
    let base = base_fixture::<2>();

    // 1. InvalidInput cases.
    let mut wrong_q = base.clone();
    wrong_q.context.quotes.pop();
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&wrong_q).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    let mut bad_ccy = base.clone();
    bad_ccy.context.reporting_currency = "us".into();
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&bad_ccy).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    let mut neg_cost = base.clone();
    neg_cost.ctp_hedge_unit_costs[0] = -0.1;
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&neg_cost).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    let mut overlap_trade = base.clone();
    overlap_trade.desks[1].trade_indices.push(0);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&overlap_trade).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));
    let mut missing_trade = base.clone();
    missing_trade.desks[0].trade_indices.pop();
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&missing_trade),
        Err(FrtbCtpImaBnbError::InvalidInput(_))
    ));

    let mut oob_desk_mask = base.clone();
    oob_desk_mask.axes.desk_ima_masks.push(1 << 6);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&oob_desk_mask).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    let mut oob_nmrf_mask = base.clone();
    oob_nmrf_mask.axes.nmrf_subscription_masks.push(1 << 4);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&oob_nmrf_mask).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    let mut empty_axis = base.clone();
    empty_axis.axes.ctp_hedge_lots.clear();
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&empty_axis).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    let mut neg_cap = base.clone();
    neg_cap.capital_cap = Some(-1.0);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&neg_cap).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));

    // 2. NonFinite cases.
    let mut nan_quote = base.clone();
    nan_quote.context.quotes[0].raw_value = f64::NAN;
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&nan_quote).unwrap_err(),
        FrtbCtpImaBnbError::NonFinite(_)
    ));

    let mut inf_scen = base.clone();
    inf_scen.risk_class_blocks[0][0][0][0][0] = f64::INFINITY;
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&inf_scen).unwrap_err(),
        FrtbCtpImaBnbError::NonFinite(_)
    ));

    let mut nan_nmrf_cost = base.clone();
    nan_nmrf_cost.nmrf_options[0].vendor_subscription_cost = f64::NAN;
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&nan_nmrf_cost).unwrap_err(),
        FrtbCtpImaBnbError::NonFinite(_)
    ));
    let mut overflowing_nmrf = base.clone();
    overflowing_nmrf.nmrf_options[0].contribution =
        TradeNmrfContribution::NonIdiosyncratic(vec![f64::MAX; 6]);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&overflowing_nmrf),
        Err(FrtbCtpImaBnbError::NonFinite(_))
    ));

    // 3. CtpError cases (and std::error::Error::source()).
    let mut bad_tranche = base.clone();
    bad_tranche.ctp_drc.positions[0].instrument = FrtbCtpInstrumentKind::Tranche {
        is_long: true,
        attachment: 0.20,
        detachment: 0.05,
        pool_notional: 100.0,
        market_value: 10.0,
        approach: SecTrancheCapitalApproach::SecSa {
            k_sa: 0.04,
            delinquent_ratio_w: 0.0,
            is_senior: false,
            is_stc: false,
            is_resecuritization: false,
        },
    };
    let ctp_err = prepare_frtb_ctp_ima_bnb(&bad_tranche).unwrap_err();
    assert!(matches!(
        ctp_err,
        FrtbCtpImaBnbError::CtpError(FrtbSecCtpError::InvalidTrancheBounds(_))
    ));
    assert!(ctp_err.source().is_some());
    assert!(!ctp_err.to_string().is_empty());

    // 4. ImaError cases (InsufficientScenarios, DuplicateDeskId, wrong prior_59 len, negative NMRF).
    let mut few_scen = base.clone();
    few_scen.risk_class_blocks[0][0][0].truncate(10);
    let ima_err = prepare_frtb_ctp_ima_bnb(&few_scen).unwrap_err();
    assert!(matches!(
        ima_err,
        FrtbCtpImaBnbError::ImaError(BaselFrtbImaError::InsufficientScenarios { .. })
    ));
    assert!(ima_err.source().is_some());

    let mut dup_desk = base.clone();
    dup_desk.desks[1].desk_id = dup_desk.desks[0].desk_id.clone();
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&dup_desk).unwrap_err(),
        FrtbCtpImaBnbError::ImaError(BaselFrtbImaError::DuplicateDeskId(_))
    ));

    let mut bad_prior = base.clone();
    bad_prior.prior_59_days_imcc_ses = Some(vec![(20.0, 5.0); 12]);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&bad_prior).unwrap_err(),
        FrtbCtpImaBnbError::ImaError(BaselFrtbImaError::InvalidDimension(_))
    ));

    let mut neg_nmrf = base.clone();
    neg_nmrf.nmrf_options[0].contribution =
        TradeNmrfContribution::NonIdiosyncratic(vec![-10.0, -5.0, 1.0, 1.0, 0.0, 0.0]);
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&neg_nmrf).unwrap_err(),
        FrtbCtpImaBnbError::ImaError(BaselFrtbImaError::InvalidParameter(_))
    ));

    // 5. CardinalityOverflow case (`2^16 * 2^16 * 2^12 * 2^12 * 2^10 = 2^66 > u64::MAX`).
    let mut overflow = base.clone();
    overflow.num_trades = 16;
    overflow.risk_class_blocks = make_scenario_blocks(16, 20);
    overflow.desks = (0..16)
        .map(|d| FrtbImaDeskSpec {
            desk_id: format!("d-{d}"),
            plat_zone: PlatZone::Green,
            standalone_sa_capital: 10.0,
            drc_ima_contribution: 1.0,
            trade_indices: vec![d],
        })
        .collect();
    overflow.nmrf_options = (0..16)
        .map(|b| FrtbNmrfVendorOption {
            bucket_id: format!("b-{b}"),
            contribution: TradeNmrfContribution::IdiosyncraticCsr(vec![1.0; 16]),
            modellable_imcc_impact_scale: 0.0,
            vendor_subscription_cost: 1.0,
        })
        .collect();
    overflow.axes.routes = vec![QccpClearingFrtbRoute::Bilateral];
    overflow.axes.desk_ima_masks = (0..65_536).collect();
    overflow.axes.nmrf_subscription_masks = (0..65_536).collect();
    overflow.axes.ctp_hedge_lots = (0..4096).map(|i| vec![f64::from(i) * 1e-4, 0.0]).collect();
    overflow.axes.quote_hedges = (0..4096).map(|i| vec![f64::from(i) * 1e-5, 0.0]).collect();
    overflow.axes.client_account_routes = vec![None];
    overflow.qccp.default_funds.clear();
    overflow.axes.default_fund_routes = (0..1024).collect();
    assert!(matches!(
        prepare_frtb_ctp_ima_bnb(&overflow),
        Err(FrtbCtpImaBnbError::CardinalityOverflow)
    ));

    // 6. Decision out-of-range and topology mismatch guards.
    let p_valid = prepare_frtb_ctp_ima_bnb(&base).unwrap();
    assert!(matches!(
        evaluate_frtb_ctp_ima_decision(&p_valid, p_valid.cardinality()).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));
    let mut other_spec = base;
    other_spec.bank_wide_var_99_exceptions = 9;
    let p_other = prepare_frtb_ctp_ima_bnb(&other_spec).unwrap();
    let r1 = solve_frtb_ctp_ima_bnb(&p_valid).unwrap();
    let r2 = solve_frtb_ctp_ima_bnb(&p_other).unwrap();
    assert!(matches!(
        compare_frtb_ctp_ima_reports(&r1, &r2).unwrap_err(),
        FrtbCtpImaBnbError::InvalidInput(_)
    ));
}

#[test]
fn ctp_certificate_reconciles_routing_capital_and_execution_cost() {
    let grid = prepare_frtb_ctp_ima_bnb(&single_ima_decision()).unwrap();
    let report = solve_frtb_ctp_ima_bnb(&grid).unwrap();
    compare_frtb_ctp_ima_reports(&report, &report).unwrap();
    for case in 0..5 {
        let mut bad = report.clone();
        let winner = bad.winner.as_mut().unwrap();
        match case {
            0 => winner.decision.rank = bad.full_cardinality,
            1 => winner.total_regulatory_capital.val += 1.,
            2 => winner.execution_and_vendor_cost.val += 1.,
            3 => winner.decision.quote_hedge_coordinates.clear(),
            _ => bad.incumbent_enclosure = None,
        }
        assert!(
            compare_frtb_ctp_ima_reports(&bad, &bad).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn large_normalized_quote_retains_finite_ima_scale_and_hedge_penalty() {
    let mut s = single_ima_decision();
    s.axes.desk_ima_masks = vec![0];
    s.axes.quote_hedges = vec![vec![0., 0.]];
    for q in &mut s.context.quotes {
        q.raw_value = 0.;
        q.unit = 1.;
    }
    s.context.quotes[0].raw_value = 1e155;
    s.ctp_drc.positions.clear();
    s.ctp_sbm.buckets.clear();
    s.ctp_sbm.custom_inter_bucket_corr = None;
    s.ctp_hedges.clear();
    s.ctp_hedge_unit_costs.clear();
    s.axes.ctp_hedge_lots = vec![vec![]];
    for d in &mut s.desks {
        d.standalone_sa_capital = 0.25;
    }
    let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
    let opt = solve_frtb_ctp_ima_bnb(&p).unwrap();
    assert_symmetric_bitwise_parity(&ex, &opt);
    let w = opt.winner.unwrap();
    // One dollar of fallback capital receives the direct diagonal and
    // squared linear IMA shocks on the first of two quote coordinates.
    let rate = 0.9 * 1.4 + 0.11 * 0.56 * 0.56;
    assert!((w.ima_acr_capital.val / 1e304 - rate).abs() < 2e-15);
    assert!((w.objective.val / 1e304 - 1. - rate).abs() < 2e-15);
    assert!((w.objective.d2[0][0] / 2e-6 - 1. - rate).abs() < 2e-15);
}

#[test]
fn desk_splits_and_quote_loading_preserve_an_offsetting_scenario_book() {
    for shock in [0., 0.015] {
        let solve = |large: f64| {
            let mut s = single_ima_decision();
            s.axes.quote_hedges[0][0] += shock;
            for mat in s.risk_class_blocks.iter_mut().flatten().flatten() {
                for row in mat {
                    row.copy_from_slice(&[large, 25., -large, 0., 0., 0.]);
                }
            }
            let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
            let a = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
            let b = solve_frtb_ctp_ima_bnb(&p).unwrap();
            assert_symmetric_bitwise_parity(&a, &b);
            b.winner.unwrap()
        };
        let direct = solve(0.);
        let hedged = solve(1e17);
        assert_eq!(
            hedged.ima_acr_capital.into_parts(),
            direct.ima_acr_capital.into_parts()
        );
        assert!((hedged.ima_acr_capital.val - hedged.ima_dag_attribution.acr_total).abs() < 2e-11);
        assert!(hedged.has_valid_euler_residual());
        let mut bad = hedged;
        bad.ima_dag_attribution.trade_acr_attributions[1] += 1e6;
        assert!(!bad.has_valid_euler_residual());
    }
}

#[test]
fn signed_nmrf_is_validated_on_each_actual_elected_mask() {
    let make = |values: Vec<f64>| {
        let mut s = single_ima_decision();
        s.nmrf_options[0].contribution = TradeNmrfContribution::NonIdiosyncratic(values);
        prepare_frtb_ctp_ima_bnb(&s)
    };
    for row in [
        vec![1e26, 1., -1e26, -2., 0., 0.],
        vec![-1e-15, 0., 0., 0., 0., 0.],
    ] {
        assert!(matches!(
            make(row),
            Err(FrtbCtpImaBnbError::ImaError(
                BaselFrtbImaError::InvalidParameter(_)
            ))
        ));
    }
    let p = make(vec![1e26, 1., -1e26, 0., 0., 0.]).unwrap();
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
    let opt = solve_frtb_ctp_ima_bnb(&p).unwrap();
    assert_symmetric_bitwise_parity(&ex, &opt);
    let winner = opt.winner.unwrap();
    // The remaining non-idiosyncratic dollar adds to nine standalone CSR.
    assert_eq!(winner.nmrf_ses_capital.val, 10.);
    assert_eq!(winner.ima_dag_attribution.ses_current, 10.);
    assert!(winner.has_valid_euler_residual());
}

#[test]
fn signed_nmrf_migration_preserves_base_scenarios_and_derivatives() {
    let solve = |large: f64, net: f64| {
        let mut s = single_ima_decision();
        s.axes.nmrf_subscription_masks = vec![1];
        s.axes.quote_hedges[0][0] += 0.015;
        s.nmrf_options[0].contribution =
            TradeNmrfContribution::NonIdiosyncratic(vec![large, net, -large, 0., 0., 0.]);
        let p = prepare_frtb_ctp_ima_bnb(&s).unwrap();
        let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
        let opt = solve_frtb_ctp_ima_bnb(&p).unwrap();
        assert_symmetric_bitwise_parity(&ex, &opt);
        let w = opt.winner.unwrap();
        assert!(w.has_valid_euler_residual());
        assert_eq!(
            w.ima_dag_attribution.trade_acr_attributions.len(),
            s.num_trades
        );
        w
    };
    for net in [0., 1.] {
        let direct = solve(0., net);
        let hedged = solve(1e26, net);
        assert_eq!(
            direct.ima_acr_capital.into_parts(),
            hedged.ima_acr_capital.into_parts()
        );
        assert!((hedged.ima_dag_attribution.acr_total - direct.ima_acr_capital.val).abs() < 2e-11);
        let euler = hedged.ima_dag_attribution.trade_acr_attributions;
        assert_eq!(euler[0], -euler[2]);
        let bump = 1e-4;
        let up = solve(0., net + bump);
        let slope = (up.ima_acr_capital.val - direct.ima_acr_capital.val) / bump;
        assert!(slope.abs() > 1e-6);
        assert!((euler[0] / 1e26 - slope).abs() < 1e-6);
    }
}

#[test]
fn an_overflowing_trial_enclosure_defers_to_checked_ima_prices() {
    let make = |row: [f64; 6]| {
        let mut s = single_ima_decision();
        s.axes.quote_hedges.push(vec![0., 0.]);
        for (i, rc) in s.risk_class_blocks.iter_mut().enumerate() {
            for mat in rc.iter_mut().flatten() {
                for x in mat {
                    x.fill(0.);
                    if i == 0 {
                        x.copy_from_slice(&row);
                    }
                }
            }
        }
        prepare_frtb_ctp_ima_bnb(&s).unwrap()
    };
    let zero = solve_frtb_ctp_ima_bnb(&make([0.; 6]))
        .unwrap()
        .winner
        .unwrap();
    let p = make([1e308, 1e308, -1e308, -1e308, 0., 0.]);
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap();
    let bnb = solve_frtb_ctp_ima_bnb(&p).unwrap();
    assert_symmetric_bitwise_parity(&ex, &bnb);
    assert_eq!(
        bnb.winner.unwrap().objective.into_parts(),
        zero.objective.into_parts()
    );
    let p = make([1e308, 0., 0., 0., 0., 0.]);
    let ex = solve_frtb_ctp_ima_exhaustive(&p).unwrap_err();
    assert!(matches!(
        ex,
        FrtbCtpImaBnbError::ImaError(BaselFrtbImaError::NonFiniteInput(_))
    ));
    assert_eq!(solve_frtb_ctp_ima_bnb(&p).unwrap_err(), ex);
}
