//! Suite 183: Basel MAR21/MAR22/MAR30-MAR33 FRTB-CTP, IMA/SA desk election,
//! NMRF vendor feed subscription, and CRE54 QCCP interval branch-and-bound
//! with complete winner `Dual2` quote risk and single-reverse-pass DAG attribution.

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_portfolio::{
    FrtbCtpImaBnbAxes, FrtbCtpImaBnbSpec, FrtbImaDeskSpec, FrtbNmrfVendorOption,
    PreparedFrtbCtpImaBnb, QccpClearingFrtbContext, QccpClearingFrtbRoute,
    QccpClearingQuoteCoordinate, compare_frtb_ctp_ima_reports, prepare_frtb_ctp_ima_bnb,
    solve_frtb_ctp_ima_bnb, solve_frtb_ctp_ima_exhaustive,
};
use ql_time::Date;
use ql_xva::{
    FrtbCtpBucketSensitivityDelta, FrtbCtpDrcSpec, FrtbCtpHedgeLotSpec, FrtbCtpInstrumentKind,
    FrtbCtpPosition, FrtbSecSbmBucket, FrtbSecSbmFactorMeta, FrtbSecSbmRiskClass, FrtbSecSbmSpec,
    PlatZone, QccpAccountEad, QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile,
    QccpSpec, QccpSubAccountIdentity, SecErbaRating, SecIrbaPoolSegment, SecTrancheCapitalApproach,
    TradeNmrfContribution, build_csr_sec_intra_corr_matrix, csr_sec_ctp_default_risk_weight,
};

fn fixture<const Q: usize>(wide: bool) -> FrtbCtpImaBnbSpec<Q> {
    let as_of = Date::from_ymd(2026, 4, 15).unwrap();
    let (quote_names, raw_values): (Vec<&str>, Vec<f64>) = if wide {
        (
            vec![
                "usd-ois-1y",
                "usd-ois-2y",
                "usd-ois-5y",
                "usd-ois-10y",
                "eur-ois-1y",
                "eur-ois-2y",
                "eur-ois-5y",
                "eur-ois-10y",
                "jpy-ois-2y",
                "jpy-ois-5y",
                "eur-usd-xccy-2y",
                "eur-usd-xccy-5y",
                "cdx-ig-5y",
                "cdx-ig-eq-tranche",
                "cdx-ig-mezz-tranche",
                "cdx-hy-5y",
                "itx-main-5y",
                "itx-xover-5y",
                "bank-sr-cds-5y",
                "corp-bbb-cds-5y",
                "spx-spot",
                "sx5e-spot",
                "spx-atm-vol",
                "eur-usd-fx-vol",
            ],
            (0..24).map(|k| 0.0060 + 0.0008 * (k as f64)).collect(),
        )
    } else {
        (
            vec!["usd-ois-5y", "eur-usd-xccy-5y", "cdx-ig-5y", "spx-atm-vol"],
            vec![0.0085, 0.0110, 0.0095, 0.0145],
        )
    };
    assert_eq!(quote_names.len(), Q);
    assert_eq!(raw_values.len(), Q);

    let quotes = quote_names
        .into_iter()
        .zip(raw_values.iter().copied())
        .map(|(id, raw_value)| QccpClearingQuoteCoordinate {
            id: id.into(),
            raw_value,
            unit: 1.0e-4,
            display_bump: 1.0,
        })
        .collect();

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
            FrtbCtpPosition {
                position_id: "cdx-hy-eq-0-15".into(),
                bucket_id: 9,
                pool_id: "CDX.NA.HY".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: 0.0,
                    detachment: 0.15,
                    pool_notional: 45.0,
                    market_value: 11.0,
                    approach: SecTrancheCapitalApproach::SecSa {
                        k_sa: 0.075,
                        delinquent_ratio_w: 0.04,
                        is_senior: false,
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
                delta_sensitivities: vec![26.0],
                delta_risk_weights: vec![rw9],
                vega_sensitivities: vec![2.8],
                vega_risk_weights: vec![0.45],
                curvature_up_pnl: vec![-1.2],
                curvature_down_pnl: vec![-2.0],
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
                delta_per_lot: vec![-35.0, -20.0, -14.0],
                vega_per_lot: vec![-2.2, -1.5, -0.9],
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
                        k_sa: 0.075,
                        delinquent_ratio_w: 0.04,
                        is_senior: false,
                        is_stc: false,
                        is_resecuritization: false,
                    },
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 9,
                delta_per_lot: vec![-20.0],
                vega_per_lot: vec![-2.0],
                curvature_up_pnl_per_lot: vec![0.9],
                curvature_down_pnl_per_lot: vec![1.5],
            }],
        },
    ];
    let ctp_hedge_unit_costs = vec![0.55, 0.45];

    let num_trades = 5;
    let num_scenarios = 20;
    let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|rc| {
        std::array::from_fn(|lh| {
            std::array::from_fn(|pr| {
                let p_mult = match pr {
                    0 => 1.06,
                    1 => 0.96,
                    _ => 1.14,
                };
                let rc_scale = if rc == 0 {
                    1.0
                } else {
                    0.22 + 0.05 * (rc as f64)
                };
                let lh_scale = 1.0 - 0.08 * (lh as f64);
                let scale = p_mult * rc_scale * lh_scale;
                (0..num_scenarios)
                    .map(|s| {
                        let tail = if s == 0 { 1.0 } else { -0.025 };
                        let osc0 = ((s as f64) * 0.37 + (rc + lh) as f64 * 0.29).sin();
                        let osc1 = ((s as f64) * 0.53 + (rc + pr) as f64 * 0.41).cos();
                        vec![
                            scale * (1.55 * tail + 0.35 * osc0),
                            scale * (1.25 * tail + 0.30 * osc1),
                            scale * (1.30 * tail + 0.22 * osc0),
                            scale * (1.05 * tail + 0.18 * osc1),
                            scale * (0.65 * tail + 0.15 * osc0),
                        ]
                    })
                    .collect()
            })
        })
    });

    let desks = vec![
        FrtbImaDeskSpec {
            desk_id: "g10-rates-fx-green".into(),
            plat_zone: PlatZone::Green,
            standalone_sa_capital: 195.0,
            drc_ima_contribution: 3.5,
            trade_indices: vec![0, 1],
        },
        FrtbImaDeskSpec {
            desk_id: "index-credit-amber".into(),
            plat_zone: PlatZone::Amber,
            standalone_sa_capital: 25.0,
            drc_ima_contribution: 2.5,
            trade_indices: vec![2, 3],
        },
        FrtbImaDeskSpec {
            desk_id: "bespoke-corr-red".into(),
            plat_zone: PlatZone::Red,
            standalone_sa_capital: 14.0,
            drc_ima_contribution: 2.0,
            trade_indices: vec![4],
        },
    ];

    let nmrf_options = vec![
        FrtbNmrfVendorOption {
            bucket_id: "nmrf-xccy-basis-5y".into(),
            contribution: TradeNmrfContribution::NonIdiosyncratic(vec![7.5, 5.5, 3.0, 2.0, 1.0]),
            modellable_imcc_impact_scale: 0.10,
            vendor_subscription_cost: 0.80,
        },
        FrtbNmrfVendorOption {
            bucket_id: "nmrf-cms-spread-10s30s".into(),
            contribution: TradeNmrfContribution::NonIdiosyncratic(vec![6.5, 4.5, 2.5, 1.5, 0.5]),
            modellable_imcc_impact_scale: 0.10,
            vendor_subscription_cost: 0.90,
        },
    ];

    let prior_59_days_imcc_ses = Some(
        (0..59)
            .map(|u| (15.0 + 0.04 * (u as f64), 2.0 + 0.02 * (u as f64)))
            .collect(),
    );

    let qccp = QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: 95.0,
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-protected-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 75.0,
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprotected-cm-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 90.0,
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: 18.0,
                ccp_own_prefunded: 24.0,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: 14.0,
                ccp_own_prefunded: 24.0,
            },
        ],
        non_qccp_cap: Some(10.0),
    };

    let axes = if wide {
        let mut quote_hedges = Vec::with_capacity(8);
        quote_hedges.push(raw_values.iter().map(|&v| -0.92 * v).collect());
        for m in 1..8 {
            let scale = -0.68 + 0.24 * (m as f64);
            let shift = 0.0006 * (m as f64);
            quote_hedges.push(
                raw_values
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| scale * v + shift * (1.0 + 0.15 * ((j % 4) as f64)))
                    .collect(),
            );
        }
        FrtbCtpImaBnbAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            ctp_hedge_lots: vec![vec![0.0, 0.0], vec![1.0, 0.5], vec![2.0, 1.0]],
            desk_ima_masks: vec![0b000, 0b001, 0b011, 0b111],
            nmrf_subscription_masks: vec![0b00, 0b11],
            quote_hedges,
            client_account_routes: vec![None, Some(2)],
            default_fund_routes: vec![0, 1],
        }
    } else {
        FrtbCtpImaBnbAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            ctp_hedge_lots: vec![vec![0.0, 0.0], vec![2.0, 1.0]],
            desk_ima_masks: vec![0b000, 0b001, 0b011, 0b111],
            nmrf_subscription_masks: vec![0b00, 0b11],
            quote_hedges: vec![
                raw_values.iter().map(|&v| -0.92 * v).collect(),
                vec![0.0550; Q],
            ],
            client_account_routes: vec![None, Some(2)],
            default_fund_routes: vec![0],
        }
    };

    FrtbCtpImaBnbSpec {
        context: QccpClearingFrtbContext {
            as_of,
            scenario_tag: "Medium".into(),
            reporting_currency: "USD".into(),
            parameter_version: "basel-mar21-mar22-mar33-cre54".into(),
            quotes,
        },
        ctp_drc,
        ctp_sbm,
        ctp_hedges,
        ctp_hedge_unit_costs,
        num_trades,
        risk_class_blocks,
        desks,
        nmrf_options,
        bank_wide_var_99_exceptions: 2,
        prior_59_days_imcc_ses,
        qccp,
        axes,
        capital_cap: Some(135.0),
    }
}

#[inline(never)]
fn verify_pre_timing_parity<const Q: usize>(p: &PreparedFrtbCtpImaBnb<Q>) {
    let a = Box::new(solve_frtb_ctp_ima_exhaustive(p).unwrap());
    let b = Box::new(solve_frtb_ctp_ima_bnb(p).unwrap());
    for parity in [
        compare_frtb_ctp_ima_reports(&a, &b).unwrap(),
        compare_frtb_ctp_ima_reports(&b, &a).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
}

fn measured<const Q: usize>(spec: FrtbCtpImaBnbSpec<Q>, reversed: bool) -> ComparisonRow {
    let p = prepare_frtb_ctp_ima_bnb(&spec).expect("Suite 183 common topology preparation");
    verify_pre_timing_parity(&p);
    let (warmup_iters, samples) = configured_counts(2, 7);
    let mut row = run_comparison_ordered(
        "183_frtb_sec_ctp_ima_dag_bnb",
        "Prepared Basel MAR21/22/30-33 FRTB-CTP + IMA/SA + NMRF + CRE54 QCCP interval BnB + winner Dual2 & DAG attribution",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        0.0,
        reversed,
        || {
            let report = Box::new(solve_frtb_ctp_ima_exhaustive(&p).unwrap());
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().objective.val
        },
        || {
            let report = Box::new(solve_frtb_ctp_ima_bnb(&p).unwrap());
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().objective.val
        },
    );
    row.category = "8".to_owned();
    row
}

pub fn benchmark_frtb_sec_ctp_ima_dag_bnb(scale: usize) -> ComparisonRow {
    benchmark_frtb_sec_ctp_ima_dag_bnb_ordered(scale, false)
}

pub fn benchmark_frtb_sec_ctp_ima_dag_bnb_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    if scale >= 5 {
        measured(fixture::<24>(true), reversed)
    } else {
        measured(fixture::<4>(false), reversed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::with_config_override;

    #[test]
    fn compact_and_wide_fixtures_have_expected_cardinalities_pruning_and_symmetric_parity() {
        let small = prepare_frtb_ctp_ima_bnb(&fixture::<4>(false)).unwrap();
        assert_eq!(small.cardinality(), 96);
        let a = Box::new(solve_frtb_ctp_ima_exhaustive(&small).unwrap());
        let b = Box::new(solve_frtb_ctp_ima_bnb(&small).unwrap());
        for parity in [
            compare_frtb_ctp_ima_reports(&a, &b).unwrap(),
            compare_frtb_ctp_ima_reports(&b, &a).unwrap(),
        ] {
            assert_eq!(parity.parity_diff, 0.0);
            assert!(parity.financial_bits_equal);
        }
        assert!(a.winner.is_some());
        assert!(b.pruned_leaves > 0);
        assert!(b.pruned_by_cap > 0);
        assert!(b.pruned_by_bound > 0);
        let small_winner = b.winner.as_ref().unwrap();
        assert_eq!(small_winner.decision.desk_ima_mask, 0b001);
        assert_eq!(small_winner.decision.nmrf_subscription_mask, 0b11);

        let wide = prepare_frtb_ctp_ima_bnb(&fixture::<24>(true)).unwrap();
        assert_eq!(wide.cardinality(), 1_152);
        let wide_bnb = Box::new(solve_frtb_ctp_ima_bnb(&wide).unwrap());
        assert!(wide_bnb.winner.is_some());
        assert!(wide_bnb.pruned_by_cap > 0);
        assert!(wide_bnb.pruned_by_bound > 0);
        assert!(
            wide_bnb.pruned_leaves * 100 > wide.cardinality() * 85,
            "expected > 85% pruning on wide topology, got pruned={} / {}",
            wide_bnb.pruned_leaves,
            wide.cardinality()
        );
        let wide_winner = wide_bnb.winner.as_ref().unwrap();
        assert_eq!(wide_winner.decision.desk_ima_mask, 0b001);
        assert_eq!(wide_winner.decision.nmrf_subscription_mask, 0b11);

        let row = with_config_override(0, 1, || benchmark_frtb_sec_ctp_ima_dag_bnb(1));
        assert_eq!(row.id, "183_frtb_sec_ctp_ima_dag_bnb");
        assert_eq!(row.category, "8");
        assert!(row.parity_ok);
        assert_eq!(row.parity_diff, 0.0);
        assert_eq!(row.max_abs_diff, 0.0);
    }
}
