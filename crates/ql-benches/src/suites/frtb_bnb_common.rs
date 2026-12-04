//! Shared MAR21/CRE54 fixtures and Category-8 interval BnB entrypoints.

use ql_portfolio::QccpClearingQuoteCoordinate;
use ql_xva::{
    FrtbSbmBucket, FrtbSbmInterBucketCorrelation, FrtbSbmRegulatoryProfile, FrtbSbmRiskClass,
    FrtbSbmSpec, QccpAccountEad, QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile,
    QccpSpec, QccpSubAccountIdentity,
};

pub(super) fn build_qccp_quotes<const Q: usize>(
    names: &[&str],
    raw_values: &[f64],
    unit: f64,
    display_bump: f64,
) -> Vec<QccpClearingQuoteCoordinate> {
    assert_eq!(names.len(), Q);
    assert_eq!(raw_values.len(), Q);
    names
        .iter()
        .zip(raw_values.iter().copied())
        .map(|(&id, raw_value)| QccpClearingQuoteCoordinate {
            id: id.into(),
            raw_value,
            unit,
            display_bump,
        })
        .collect()
}

pub(super) fn cny_qccp_quotes<const Q: usize>(
    wide: bool,
) -> (Vec<QccpClearingQuoteCoordinate>, Vec<f64>) {
    const WIDE_NAMES: [&str; 24] = [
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
    ];
    const COMPACT_NAMES: [&str; 4] = ["cny-ois-2y", "cnh-usd-fx", "bank-cds-5y", "csi300-vol"];
    let (names, raw_values): (&[&str], Vec<f64>) = if wide {
        (
            &WIDE_NAMES,
            (0..24).map(|i| 0.015 + 0.0018 * (i as f64)).collect(),
        )
    } else {
        (&COMPACT_NAMES, vec![0.022, 0.030, 0.018, 0.042])
    };
    let quotes = build_qccp_quotes::<Q>(names, &raw_values, 0.01, 1.0e-4);
    (quotes, raw_values)
}

pub(super) fn mar21_sbm_spec() -> FrtbSbmSpec {
    FrtbSbmSpec {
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
    }
}

pub(super) fn cre54_qccp_spec(
    eads: [f64; 3],
    df_member: [f64; 2],
    ccp_own: f64,
    non_qccp_cap: f64,
) -> QccpSpec {
    QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: eads[0],
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-protected-cm-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: eads[1],
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprotected-cm-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: eads[2],
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: df_member[0],
                ccp_own_prefunded: ccp_own,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: df_member[1],
                ccp_own_prefunded: ccp_own,
            },
        ],
        non_qccp_cap: Some(non_qccp_cap),
    }
}

pub(super) fn default_cre54_qccp_spec() -> QccpSpec {
    cre54_qccp_spec([45.0, 60.0, 40.0], [25.0, 18.0], 15.0, 4.0)
}

macro_rules! def_bnb_category8_entrypoints {
    (
        id: $id:literal,
        desc: $desc:literal,
        prep_msg: $prep_msg:literal,
        spec: $spec_ty:ident,
        prepared: $prep_ty:ident,
        bench: $bench_fn:ident,
        ordered: $ordered_fn:ident,
        fixture_pub: $fixture_pub:ident,
        prepare: $prepare:path,
        exhaustive: |$p1:ident| $exhaustive:expr,
        bnb: |$p2:ident| $bnb:expr,
        compare: $compare:path,
        symmetric: $symmetric:tt,
        objective: |$r:ident| $objective:expr $(,)?
    ) => {
        #[inline(never)]
        fn verify_pre_timing_parity<const Q: usize>(p: &$prep_ty<Q>) {
            let a = {
                let $p1 = p;
                $exhaustive
            };
            let b = {
                let $p2 = p;
                $bnb
            };
            $crate::suites::frtb_bnb_common::def_bnb_category8_entrypoints!(
                @cmp $symmetric, $compare, &a, &b
            );
            assert!(a.winner.is_some());
            assert!(b.pruned_leaves > 0);
        }

        fn measured<const Q: usize>(
            spec: $spec_ty<Q>,
            reversed: bool,
        ) -> $crate::harness::ComparisonRow {
            let p = $prepare(&spec).expect($prep_msg);
            verify_pre_timing_parity(&p);
            let (warmup_iters, samples) = $crate::harness::configured_counts(2, 7);
            let mut row = $crate::harness::run_comparison_ordered(
                $id,
                $desc,
                $crate::harness::BenchConfig {
                    warmup_iters,
                    samples,
                    iters_per_sample: 1,
                },
                0.0,
                reversed,
                || {
                    let $p1 = &p;
                    let $r = $exhaustive;
                    std::hint::black_box(&$r);
                    $objective
                },
                || {
                    let $p2 = &p;
                    let $r = $bnb;
                    std::hint::black_box(&$r);
                    $objective
                },
            );
            row.category = "8".to_owned();
            row
        }

        pub fn $bench_fn(scale: usize) -> $crate::harness::ComparisonRow {
            $ordered_fn(scale, false)
        }

        pub fn $ordered_fn(scale: usize, reversed: bool) -> $crate::harness::ComparisonRow {
            if scale >= 5 {
                measured(fixture::<24>(true), reversed)
            } else {
                measured(fixture::<4>(false), reversed)
            }
        }

        #[doc(hidden)]
        pub fn $fixture_pub<const Q: usize>(wide: bool) -> $spec_ty<Q> {
            fixture::<Q>(wide)
        }
    };
    (@cmp true, $compare:path, $a:expr, $b:expr) => {
        for parity in [$compare($a, $b).unwrap(), $compare($b, $a).unwrap()] {
            assert_eq!(parity.parity_diff, 0.0);
            assert!(parity.financial_bits_equal);
        }
    };
    (@cmp false, $compare:path, $a:expr, $b:expr) => {
        let parity = $compare($a, $b).unwrap();
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    };
}

pub(super) use def_bnb_category8_entrypoints;
