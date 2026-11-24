//! Suite 167: Basel MAR21/MAR22/MAR23 FRTB-SA (`SbM + RRAO + DRC`) and CRE54 QCCP
//! 7-axis outward-rounded interval branch-and-bound with complete winner `Dual2` quote risk.

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_portfolio::{
    FrtbDrcClearingAxes, FrtbDrcClearingBnbSpec, FrtbDrcHedgeLegSpec, FrtbDrcHedgeOverlay,
    PreparedFrtbDrcClearingBnb, QccpClearingFrtbBook, QccpClearingFrtbContext,
    QccpClearingFrtbRoute, QccpClearingQuoteCoordinate, compare_frtb_drc_clearing_reports,
    prepare_frtb_drc_clearing_bnb, solve_frtb_drc_clearing_bnb, solve_frtb_drc_clearing_exhaustive,
};
use ql_time::Date;
use ql_xva::{
    FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcInstrumentKind, FrtbDrcPosition,
    FrtbDrcRegulatoryProfile, FrtbDrcSeniority, FrtbDrcSpec, FrtbSbmBucket,
    FrtbSbmInterBucketCorrelation, FrtbSbmRegulatoryProfile, FrtbSbmRiskClass, FrtbSbmSpec,
    QccpAccountEad, QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile, QccpSpec,
    QccpSubAccountIdentity,
};

fn fixture<const Q: usize>(wide: bool) -> FrtbDrcClearingBnbSpec<Q> {
    let as_of = Date::from_ymd(2026, 1, 2).unwrap();
    let (quote_names, raw_values): (Vec<&str>, Vec<f64>) = if wide {
        (
            vec![
                "cny-ois-1y",
                "cny-ois-2y",
                "cny-ois-5y",
                "cnh-ois-1y",
                "cnh-ois-2y",
                "cnh-ois-5y",
                "usd-ois-1y",
                "usd-ois-2y",
                "usd-ois-5y",
                "hkd-ois-1y",
                "hkd-ois-2y",
                "hkd-ois-5y",
                "cnh-usd-fx",
                "hkd-usd-fx",
                "cny-usd-basis",
                "hkd-usd-basis",
                "bank-cds-1y",
                "bank-cds-5y",
                "corp-cds-1y",
                "corp-cds-5y",
                "csi300-spot",
                "hscei-spot",
                "csi300-vol",
                "cnh-fx-vol",
            ],
            (0..24).map(|i| 0.015 + 0.0018 * (i as f64)).collect(),
        )
    } else {
        (
            vec!["cny-ois-2y", "cnh-usd-fx", "bank-cds-5y", "csi300-vol"],
            vec![0.022, 0.030, 0.018, 0.042],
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
            unit: 0.01,
            display_bump: 1.0e-4,
        })
        .collect();

    let sbm = FrtbSbmSpec {
        profile: FrtbSbmRegulatoryProfile::BaselMar21,
        buckets: vec![
            FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::Girr,
                bucket_id: 1,
                delta_sensitivities: vec![4.2, 1.8, 2.6],
                delta_risk_weights: vec![0.017, 0.017, 0.017],
                vega_sensitivities: vec![1.4, 0.9, 1.1],
                vega_risk_weights: vec![0.25, 0.25, 0.25],
                curvature_up_pnl: vec![-0.18, -0.09, -0.13],
                curvature_down_pnl: vec![-0.11, -0.05, -0.07],
                curvature_shock_weights: vec![0.017, 0.017, 0.017],
                intra_bucket_corr: vec![1.0, 0.45, 0.30, 0.45, 1.0, 0.40, 0.30, 0.40, 1.0],
            },
            FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::Girr,
                bucket_id: 2,
                delta_sensitivities: vec![3.1, 1.2],
                delta_risk_weights: vec![0.017, 0.017],
                vega_sensitivities: vec![0.8, 0.6],
                vega_risk_weights: vec![0.25, 0.25],
                curvature_up_pnl: vec![-0.14, -0.07],
                curvature_down_pnl: vec![-0.08, -0.04],
                curvature_shock_weights: vec![0.017, 0.017],
                intra_bucket_corr: vec![1.0, 0.40, 0.40, 1.0],
            },
            FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::CsrNonSec,
                bucket_id: 1,
                delta_sensitivities: vec![2.8, 1.5],
                delta_risk_weights: vec![0.030, 0.035],
                vega_sensitivities: vec![0.7, 0.5],
                vega_risk_weights: vec![0.30, 0.30],
                curvature_up_pnl: vec![-0.22, -0.14],
                curvature_down_pnl: vec![-0.12, -0.08],
                curvature_shock_weights: vec![0.030, 0.035],
                intra_bucket_corr: vec![1.0, 0.35, 0.35, 1.0],
            },
            FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::CsrNonSec,
                bucket_id: 2,
                delta_sensitivities: vec![1.9, 0.8],
                delta_risk_weights: vec![0.040, 0.045],
                vega_sensitivities: vec![0.5, 0.4],
                vega_risk_weights: vec![0.30, 0.30],
                curvature_up_pnl: vec![-0.18, -0.10],
                curvature_down_pnl: vec![-0.11, -0.06],
                curvature_shock_weights: vec![0.040, 0.045],
                intra_bucket_corr: vec![1.0, 0.30, 0.30, 1.0],
            },
            FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::Equity,
                bucket_id: 1,
                delta_sensitivities: vec![2.4, 0.9],
                delta_risk_weights: vec![0.30, 0.35],
                vega_sensitivities: vec![0.9, 0.7],
                vega_risk_weights: vec![0.40, 0.40],
                curvature_up_pnl: vec![-1.35, -0.65],
                curvature_down_pnl: vec![-0.90, -0.42],
                curvature_shock_weights: vec![0.30, 0.35],
                intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
            },
            FrtbSbmBucket {
                risk_class: FrtbSbmRiskClass::Fx,
                bucket_id: 1,
                delta_sensitivities: vec![3.0, 1.4],
                delta_risk_weights: vec![0.15, 0.15],
                vega_sensitivities: vec![0.8, 0.6],
                vega_risk_weights: vec![0.35, 0.35],
                curvature_up_pnl: vec![-0.85, -0.45],
                curvature_down_pnl: vec![-0.58, -0.30],
                curvature_shock_weights: vec![0.15, 0.15],
                intra_bucket_corr: vec![1.0, 0.50, 0.50, 1.0],
            },
        ],
        inter_bucket_corr: vec![
            FrtbSbmInterBucketCorrelation {
                risk_class: FrtbSbmRiskClass::Girr,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.35,
            },
            FrtbSbmInterBucketCorrelation {
                risk_class: FrtbSbmRiskClass::CsrNonSec,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.25,
            },
        ],
        exotic_residual_notionals: vec![8.0, 5.0],
        other_residual_notionals: vec![20.0, 12.0],
    };

    let drc = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
        positions: vec![
            FrtbDrcPosition {
                position_id: "prc-cgb-5y".into(),
                obligor_id: "prc-sovereign".into(),
                bucket: FrtbDrcBucket::Sovereigns,
                credit_quality: FrtbDrcCreditQuality::Aa,
                sovereign_zero_rw_exempt: true,
                maturity_years: 5.0,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    face_notional: 120.0,
                    mtm_pnl: 2.0,
                },
            },
            FrtbDrcPosition {
                position_id: "asia-sov-3y".into(),
                obligor_id: "asia-sovereign".into(),
                bucket: FrtbDrcBucket::Sovereigns,
                credit_quality: FrtbDrcCreditQuality::A,
                sovereign_zero_rw_exempt: false,
                maturity_years: 3.0,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    face_notional: 60.0,
                    mtm_pnl: 1.2,
                },
            },
            FrtbDrcPosition {
                position_id: "shanghai-lgm-2y".into(),
                obligor_id: "shanghai-lgm".into(),
                bucket: FrtbDrcBucket::LocalGovernmentsMunicipalities,
                credit_quality: FrtbDrcCreditQuality::Aa,
                sovereign_zero_rw_exempt: false,
                maturity_years: 2.0,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::CoveredBond,
                    face_notional: 90.0,
                    mtm_pnl: 1.5,
                },
            },
            FrtbDrcPosition {
                position_id: "tech-cb-3y".into(),
                obligor_id: "corp-cb-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                maturity_years: 0.85,
                instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                    is_long: true,
                    debt_seniority: FrtbDrcSeniority::SeniorDebt,
                    face_notional: 100.0,
                    dirty_market_value: 126.0,
                    embedded_conversion_option_value: 30.0,
                },
            },
            FrtbDrcPosition {
                position_id: "bank-sub-2y".into(),
                obligor_id: "corp-fin-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bbb,
                sovereign_zero_rw_exempt: false,
                maturity_years: 0.80,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::NonSeniorDebt,
                    face_notional: 80.0,
                    mtm_pnl: -2.0,
                },
            },
            FrtbDrcPosition {
                position_id: "ev-maker-eq".into(),
                obligor_id: "corp-eq-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::B,
                sovereign_zero_rw_exempt: false,
                maturity_years: 1.5,
                instrument: FrtbDrcInstrumentKind::CashEquity {
                    is_long: true,
                    market_value: 45.0,
                    quarter_year_horizon: false,
                },
            },
        ],
    };

    let drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "unhedged".into(),
            legs: vec![],
            execution_carry_cost: 0.0,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "senior-cds-pack".into(),
            legs: vec![
                FrtbDrcHedgeLegSpec {
                    leg_id: "cds-sr-cb".into(),
                    obligor_id: "corp-cb-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    maturity_years: 0.85,
                    protection_notional: 64.0,
                },
                FrtbDrcHedgeLegSpec {
                    leg_id: "cds-sr-fin".into(),
                    obligor_id: "corp-fin-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    maturity_years: 0.80,
                    protection_notional: 40.0,
                },
            ],
            execution_carry_cost: 1.80,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "cb-equity-and-sub-pack".into(),
            legs: vec![
                FrtbDrcHedgeLegSpec {
                    leg_id: "eq-put-cb".into(),
                    obligor_id: "corp-cb-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 0.85,
                    protection_notional: 42.0,
                },
                FrtbDrcHedgeLegSpec {
                    leg_id: "sub-cds-fin".into(),
                    obligor_id: "corp-fin-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::NonSeniorDebt,
                    maturity_years: 0.80,
                    protection_notional: 50.0,
                },
                FrtbDrcHedgeLegSpec {
                    leg_id: "eq-collar-ev".into(),
                    obligor_id: "corp-eq-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::B,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 1.5,
                    protection_notional: 28.0,
                },
            ],
            execution_carry_cost: 2.60,
        },
    ];

    let qccp = QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: 45.0,
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-protected-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 60.0,
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprotected-cm-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 40.0,
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: 25.0,
                ccp_own_prefunded: 15.0,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: 18.0,
                ccp_own_prefunded: 15.0,
            },
        ],
        non_qccp_cap: Some(4.0),
    };

    let axes = if wide {
        let mut quote_hedges = Vec::with_capacity(16);
        quote_hedges.push(vec![0.0; Q]);
        quote_hedges.push(raw_values.iter().map(|&v| -0.90 * v).collect());
        for m in 0..14 {
            quote_hedges.push(
                (0..Q)
                    .map(|j| 0.08 + 0.035 * (m as f64) + 0.0005 * ((j % 5) as f64))
                    .collect(),
            );
        }
        FrtbDrcClearingAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
            compression_lots: vec![0, 2],
            drc_hedge_overlays: vec![0, 1, 2],
            quote_hedges,
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0, 1],
        }
    } else {
        FrtbDrcClearingAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
            compression_lots: vec![0, 2],
            drc_hedge_overlays: vec![0, 1, 2],
            quote_hedges: vec![vec![0.0; Q], vec![0.20, 0.25, 0.30, 0.35]],
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0],
        }
    };

    FrtbDrcClearingBnbSpec {
        context: QccpClearingFrtbContext {
            as_of,
            scenario_tag: "Normal".into(),
            reporting_currency: "CNY".into(),
            parameter_version: "mar21-mar22-mar23-cre54".into(),
            quotes,
        },
        sbm,
        drc,
        drc_overlays,
        qccp,
        axes,
        capital_cap: Some(100.0),
    }
}

#[inline(never)]
fn verify_pre_timing_parity<const Q: usize>(p: &PreparedFrtbDrcClearingBnb<Q>) {
    let a = Box::new(solve_frtb_drc_clearing_exhaustive(p, usize::MAX).unwrap());
    let b = Box::new(solve_frtb_drc_clearing_bnb(p, usize::MAX).unwrap());
    for parity in [
        compare_frtb_drc_clearing_reports(&a, &b).unwrap(),
        compare_frtb_drc_clearing_reports(&b, &a).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
}

fn measured<const Q: usize>(spec: FrtbDrcClearingBnbSpec<Q>, reversed: bool) -> ComparisonRow {
    let p = prepare_frtb_drc_clearing_bnb(&spec).expect("Suite 167 common topology preparation");
    verify_pre_timing_parity(&p);
    let (warmup_iters, samples) = configured_counts(2, 7);
    let mut row = run_comparison_ordered(
        "167_frtb_sa_drc_qccp_clearing_bnb",
        "Prepared Basel MAR21/MAR22/MAR23 FRTB-SA (SbM + RRAO + DRC) + CRE54 QCCP 7-axis interval BnB + full winner Dual2 risk",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        0.0,
        reversed,
        || {
            let report = Box::new(solve_frtb_drc_clearing_exhaustive(&p, usize::MAX).unwrap());
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().objective.val
        },
        || {
            let report = Box::new(solve_frtb_drc_clearing_bnb(&p, usize::MAX).unwrap());
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().objective.val
        },
    );
    row.category = "8".to_owned();
    row
}

pub fn benchmark_frtb_drc_clearing_bnb(scale: usize) -> ComparisonRow {
    benchmark_frtb_drc_clearing_bnb_ordered(scale, false)
}

pub fn benchmark_frtb_drc_clearing_bnb_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    if scale >= 5 {
        measured(fixture::<24>(true), reversed)
    } else {
        measured(fixture::<4>(false), reversed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_and_wide_fixtures_have_expected_cardinalities_and_symmetric_parity() {
        let small = prepare_frtb_drc_clearing_bnb(&fixture::<4>(false)).unwrap();
        assert_eq!(small.cardinality(), 96);
        let a = solve_frtb_drc_clearing_exhaustive(&small, small.cardinality()).unwrap();
        let b = solve_frtb_drc_clearing_bnb(&small, small.cardinality()).unwrap();
        for parity in [
            compare_frtb_drc_clearing_reports(&a, &b).unwrap(),
            compare_frtb_drc_clearing_reports(&b, &a).unwrap(),
        ] {
            assert_eq!(parity.parity_diff, 0.0);
            assert!(parity.financial_bits_equal);
        }
        assert!(a.winner.is_some());
        assert!(b.pruned_leaves > 0);

        let wide = prepare_frtb_drc_clearing_bnb(&fixture::<24>(true)).unwrap();
        assert_eq!(wide.cardinality(), 1_536);
    }
}
