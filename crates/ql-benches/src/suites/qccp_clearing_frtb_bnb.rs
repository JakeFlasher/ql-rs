//! Suite 166: Basel MAR21/MAR23 FRTB-SbM and CRE54 QCCP clearing capital
//! outward-rounded interval branch-and-bound with complete winner `Dual2` quote risk.

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_portfolio::{
    QccpClearingFrtbAxesV17, QccpClearingFrtbBnbSpecV17, QccpClearingFrtbBookV17,
    QccpClearingFrtbContextV17, QccpClearingFrtbRouteV17, QccpClearingQuoteCoordinateV17,
    compare_qccp_clearing_frtb_reports_v17, prepare_qccp_clearing_frtb_bnb_v17,
    solve_qccp_clearing_frtb_bnb_v17, solve_qccp_clearing_frtb_exhaustive_v17,
};
use ql_time::Date;
use ql_xva::{
    FRTB_SBM_QCCP_VERSION_V17, FrtbSbmBucketV17, FrtbSbmInterBucketCorrelationV17,
    FrtbSbmRegulatoryProfileV17, FrtbSbmRiskClassV17, FrtbSbmSpecV17, QccpAccountEadV17,
    QccpClientProtectionV17, QccpDefaultFundV17, QccpRegulatoryProfileV17, QccpSpecV17,
    QccpSubAccountIdentityV17,
};

fn fixture<const Q: usize>(wide: bool) -> QccpClearingFrtbBnbSpecV17<Q> {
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
        .map(|(id, raw_value)| QccpClearingQuoteCoordinateV17 {
            id: id.into(),
            raw_value,
            unit: 0.01,
            display_bump: 1.0e-4,
        })
        .collect();

    let sbm = FrtbSbmSpecV17 {
        profile: FrtbSbmRegulatoryProfileV17::BaselMar21,
        buckets: vec![
            FrtbSbmBucketV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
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
            FrtbSbmBucketV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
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
            FrtbSbmBucketV17 {
                risk_class: FrtbSbmRiskClassV17::CsrNonSec,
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
            FrtbSbmBucketV17 {
                risk_class: FrtbSbmRiskClassV17::CsrNonSec,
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
            FrtbSbmBucketV17 {
                risk_class: FrtbSbmRiskClassV17::Equity,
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
            FrtbSbmBucketV17 {
                risk_class: FrtbSbmRiskClassV17::Fx,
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
            FrtbSbmInterBucketCorrelationV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.35,
            },
            FrtbSbmInterBucketCorrelationV17 {
                risk_class: FrtbSbmRiskClassV17::CsrNonSec,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.25,
            },
        ],
        exotic_residual_notionals: vec![8.0, 5.0],
        other_residual_notionals: vec![20.0, 12.0],
    };

    let qccp = QccpSpecV17 {
        profile: QccpRegulatoryProfileV17::BaselCre54,
        accounts: vec![
            QccpAccountEadV17 {
                account_id: "house-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentityV17::House,
                ead: 45.0,
                client_protection: None,
            },
            QccpAccountEadV17 {
                account_id: "client-protected-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentityV17::Client,
                ead: 60.0,
                client_protection: Some(QccpClientProtectionV17::Protected),
            },
            QccpAccountEadV17 {
                account_id: "client-unprotected-cm-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentityV17::Client,
                ead: 40.0,
                client_protection: Some(QccpClientProtectionV17::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFundV17 {
                member_id: "cm-a".into(),
                member_prefunded: 25.0,
                ccp_own_prefunded: 15.0,
            },
            QccpDefaultFundV17 {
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
                    .map(|j| 0.05 + 0.032 * (m as f64) + 0.0005 * ((j % 5) as f64))
                    .collect(),
            );
        }
        QccpClearingFrtbAxesV17 {
            routes: vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
            books: vec![
                QccpClearingFrtbBookV17::Trading,
                QccpClearingFrtbBookV17::Banking,
            ],
            compression_lots: vec![0, 1, 2, 3],
            quote_hedges,
            client_account_routes: vec![None, Some(1), Some(2)],
            default_fund_routes: vec![0, 1],
        }
    } else {
        QccpClearingFrtbAxesV17 {
            routes: vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
            books: vec![
                QccpClearingFrtbBookV17::Trading,
                QccpClearingFrtbBookV17::Banking,
            ],
            compression_lots: vec![0, 2],
            quote_hedges: vec![vec![0.0; Q], vec![0.20, 0.25, 0.30, 0.35]],
            client_account_routes: vec![None, Some(1), Some(2)],
            default_fund_routes: vec![0],
        }
    };

    QccpClearingFrtbBnbSpecV17 {
        context: QccpClearingFrtbContextV17 {
            as_of,
            scenario_tag: "Normal".into(),
            reporting_currency: "CNY".into(),
            parameter_version: FRTB_SBM_QCCP_VERSION_V17.into(),
            quotes,
        },
        sbm,
        qccp,
        axes,
        capital_cap: Some(100.0),
    }
}

#[inline(never)]
fn verify_pre_timing_parity<const Q: usize>(p: &ql_portfolio::PreparedQccpClearingFrtbBnbV17<Q>) {
    let a = Box::new(solve_qccp_clearing_frtb_exhaustive_v17(p, usize::MAX).unwrap());
    let b = Box::new(solve_qccp_clearing_frtb_bnb_v17(p, usize::MAX).unwrap());
    for parity in [
        compare_qccp_clearing_frtb_reports_v17(&a, &b).unwrap(),
        compare_qccp_clearing_frtb_reports_v17(&b, &a).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
}

fn measured<const Q: usize>(spec: QccpClearingFrtbBnbSpecV17<Q>, reversed: bool) -> ComparisonRow {
    let p =
        prepare_qccp_clearing_frtb_bnb_v17(&spec).expect("Suite 166 common topology preparation");
    verify_pre_timing_parity(&p);
    let (warmup_iters, samples) = configured_counts(2, 7);
    let mut row = run_comparison_ordered(
        "166_frtb_sbm_qccp_clearing_bnb_v17",
        "Prepared Basel MAR21/MAR23 FRTB-SbM + CRE54 QCCP clearing/book/compression/quote-hedge interval BnB + full winner Dual2 risk",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        0.0,
        reversed,
        || {
            let report = Box::new(solve_qccp_clearing_frtb_exhaustive_v17(&p, usize::MAX).unwrap());
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().objective.val
        },
        || {
            let report = Box::new(solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX).unwrap());
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().objective.val
        },
    );
    row.category = "8".to_owned();
    row
}

pub fn benchmark_qccp_clearing_frtb_bnb_v17(scale: usize) -> ComparisonRow {
    benchmark_qccp_clearing_frtb_bnb_v17_ordered(scale, false)
}

pub fn benchmark_qccp_clearing_frtb_bnb_v17_ordered(scale: usize, reversed: bool) -> ComparisonRow {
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
        let small = prepare_qccp_clearing_frtb_bnb_v17(&fixture::<4>(false)).unwrap();
        assert_eq!(small.cardinality(), 48);
        let a = solve_qccp_clearing_frtb_exhaustive_v17(&small, small.cardinality()).unwrap();
        let b = solve_qccp_clearing_frtb_bnb_v17(&small, small.cardinality()).unwrap();
        for parity in [
            compare_qccp_clearing_frtb_reports_v17(&a, &b).unwrap(),
            compare_qccp_clearing_frtb_reports_v17(&b, &a).unwrap(),
        ] {
            assert_eq!(parity.parity_diff, 0.0);
            assert!(parity.financial_bits_equal);
        }
        assert!(a.winner.is_some());
        assert!(b.pruned_leaves > 0);

        let wide = prepare_qccp_clearing_frtb_bnb_v17(&fixture::<24>(true)).unwrap();
        assert_eq!(wide.cardinality(), 1_536);
    }
}
