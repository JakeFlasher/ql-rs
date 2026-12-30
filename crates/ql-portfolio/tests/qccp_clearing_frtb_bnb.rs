mod common;

use ql_portfolio::*;
use ql_time::Date;
use ql_xva::{
    FrtbSbmBucketV17, FrtbSbmInterBucketCorrelationV17, FrtbSbmRegulatoryProfileV17,
    FrtbSbmRiskClassV17, FrtbSbmSpecV17, QccpAccountEadV17, QccpClientProtectionV17,
    QccpDefaultFundV17, QccpRegulatoryProfileV17, QccpSpecV17, QccpSubAccountIdentityV17,
};
use std::collections::BTreeSet;

fn fixture() -> QccpClearingFrtbBnbSpecV17<2> {
    let bucket_girr_1 = FrtbSbmBucketV17 {
        risk_class: FrtbSbmRiskClassV17::Girr,
        bucket_id: 1,
        delta_sensitivities: vec![12.0, -5.0],
        delta_risk_weights: vec![0.015, 0.018],
        vega_sensitivities: vec![3.0, 1.5],
        vega_risk_weights: vec![0.20, 0.25],
        curvature_up_pnl: vec![-0.08, -0.03],
        curvature_down_pnl: vec![-0.12, -0.05],
        curvature_shock_weights: vec![0.015, 0.018],
        intra_bucket_corr: vec![1.0, 0.65, 0.65, 1.0],
    };
    let bucket_girr_2 = FrtbSbmBucketV17 {
        risk_class: FrtbSbmRiskClassV17::Girr,
        bucket_id: 2,
        delta_sensitivities: vec![8.0],
        delta_risk_weights: vec![0.020],
        vega_sensitivities: vec![2.0],
        vega_risk_weights: vec![0.22],
        curvature_up_pnl: vec![-0.04],
        curvature_down_pnl: vec![-0.07],
        curvature_shock_weights: vec![0.020],
        intra_bucket_corr: vec![1.0],
    };
    let bucket_csr = FrtbSbmBucketV17 {
        risk_class: FrtbSbmRiskClassV17::CsrNonSec,
        bucket_id: 1,
        delta_sensitivities: vec![6.0, 4.0],
        delta_risk_weights: vec![0.03, 0.04],
        vega_sensitivities: vec![1.0, 0.8],
        vega_risk_weights: vec![0.30, 0.30],
        curvature_up_pnl: vec![-0.05, -0.02],
        curvature_down_pnl: vec![-0.09, -0.04],
        curvature_shock_weights: vec![0.03, 0.04],
        intra_bucket_corr: vec![1.0, 0.45, 0.45, 1.0],
    };
    QccpClearingFrtbBnbSpecV17 {
        context: QccpClearingFrtbContextV17 {
            as_of: Date::from_ymd(2026, 1, 2).unwrap(),
            scenario_tag: "Medium".into(),
            reporting_currency: "USD".into(),
            parameter_version: "v17".into(),
            quotes: vec![
                QccpClearingQuoteCoordinateV17 {
                    id: "xcy-1".into(),
                    raw_value: 0.01,
                    unit: 0.0001,
                    display_bump: 1.0,
                },
                QccpClearingQuoteCoordinateV17 {
                    id: "xcy-2".into(),
                    raw_value: 0.02,
                    unit: 0.0001,
                    display_bump: 1.0,
                },
            ],
        },
        sbm: FrtbSbmSpecV17 {
            profile: FrtbSbmRegulatoryProfileV17::BaselMar21,
            buckets: vec![bucket_girr_1, bucket_girr_2, bucket_csr],
            inter_bucket_corr: vec![FrtbSbmInterBucketCorrelationV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.35,
            }],
            exotic_residual_notionals: vec![50.0],
            other_residual_notionals: vec![100.0],
        },
        qccp: QccpSpecV17 {
            profile: QccpRegulatoryProfileV17::BaselCre54,
            accounts: vec![
                QccpAccountEadV17 {
                    account_id: "house-a".into(),
                    member_id: "cm-a".into(),
                    identity: QccpSubAccountIdentityV17::House,
                    ead: 100.0,
                    client_protection: None,
                },
                QccpAccountEadV17 {
                    account_id: "client-prot".into(),
                    member_id: "cm-a".into(),
                    identity: QccpSubAccountIdentityV17::Client,
                    ead: 100.0,
                    client_protection: Some(QccpClientProtectionV17::Protected),
                },
                QccpAccountEadV17 {
                    account_id: "client-unprot".into(),
                    member_id: "cm-b".into(),
                    identity: QccpSubAccountIdentityV17::Client,
                    ead: 100.0,
                    client_protection: Some(QccpClientProtectionV17::Unprotected),
                },
            ],
            default_funds: vec![
                QccpDefaultFundV17 {
                    member_id: "cm-a".into(),
                    member_prefunded: 15.0,
                    ccp_own_prefunded: 25.0,
                },
                QccpDefaultFundV17 {
                    member_id: "cm-b".into(),
                    member_prefunded: 10.0,
                    ccp_own_prefunded: 25.0,
                },
            ],
            non_qccp_cap: None,
        },
        axes: QccpClearingFrtbAxesV17 {
            routes: vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
            books: vec![
                QccpClearingFrtbBookV17::Trading,
                QccpClearingFrtbBookV17::Banking,
            ],
            compression_lots: vec![0, 1, 2],
            quote_hedges: vec![
                vec![-0.01, -0.02],
                vec![0.0, 0.0],
                vec![0.05, 0.05],
                vec![0.25, 0.25],
            ],
            client_account_routes: vec![None, Some(0), Some(1), Some(2)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    }
}

#[test]
fn large_finite_mixed_partials_survive_hessian_symmetrization() {
    let mut s = fixture();
    s.axes.routes = vec![QccpClearingFrtbRouteV17::Bilateral];
    s.axes.books = vec![QccpClearingFrtbBookV17::Trading];
    s.axes.compression_lots = vec![0];
    s.axes.client_account_routes.truncate(1);
    s.axes.default_fund_routes.truncate(1);
    s.axes.quote_hedges = vec![vec![0., 0.]];
    for q in &mut s.context.quotes {
        q.unit = 1e-150;
        q.raw_value = 0.;
    }
    // Independent equal-weight deltas give the Euclidean norm. At (d,d)
    // the mixed derivative is minus the diagonal, scaled by the squared quote slope.
    let d = 3.5e-17;
    s.sbm.buckets.truncate(1);
    s.sbm.inter_bucket_corr.clear();
    let b = &mut s.sbm.buckets[0];
    b.delta_sensitivities.fill(d);
    b.delta_risk_weights.fill(1.);
    b.intra_bucket_corr = vec![1., 0., 0., 1.];
    b.vega_sensitivities.clear();
    b.vega_risk_weights.clear();
    b.curvature_up_pnl.fill(0.);
    b.curvature_down_pnl.fill(0.);
    b.curvature_shock_weights.fill(0.);
    let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
    for solve in [
        solve_qccp_clearing_frtb_exhaustive_v17,
        solve_qccp_clearing_frtb_bnb_v17,
    ] {
        let w = solve(&p, usize::MAX).unwrap().winner.unwrap();
        let h = w.bilateral_capital.d2;
        let expected = 1e292 / (2. * 2_f64.sqrt() * d);
        assert!((h[0][0] / expected - 1.).abs() < 1e-14);
        assert!((h[0][1] / expected + 1.).abs() < 1e-14);
        assert_eq!(h[0][1], h[1][0]);
    }
}

#[test]
fn tight_cap_retains_high_curvature_winner_at_squared_baseline_correlations() {
    let mut s = fixture();
    s.axes.routes = vec![QccpClearingFrtbRouteV17::Bilateral];
    s.axes.books = vec![QccpClearingFrtbBookV17::Trading];
    s.axes.compression_lots = vec![0];
    s.sbm.buckets.truncate(2);
    s.sbm.exotic_residual_notionals.clear();
    s.sbm.other_residual_notionals.clear();
    for b in &mut s.sbm.buckets {
        b.vega_sensitivities.clear();
        b.vega_risk_weights.clear();
        b.delta_risk_weights.fill(0.);
        b.curvature_up_pnl.fill(-100.);
        b.curvature_down_pnl.fill(-50.);
        b.curvature_shock_weights.fill(0.);
    }
    // K1² + K2² + 2 * gamma * S1 * S2 where S1=200 and S2=100.
    let expected = (30_000.0_f64 + 25_000. * 0.65 * 0.65 + 50_000. * 0.35 * 0.35).sqrt();
    s.capital_cap = Some(expected + 1e-8);
    let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
    let ex = solve_qccp_clearing_frtb_exhaustive_v17(&p, usize::MAX).unwrap();
    let bnb = solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX).unwrap();
    let w = bnb.winner.as_ref().unwrap();
    assert!((w.bilateral_capital.val - expected).abs() < 1e-12);
    assert!(w.interval_proof.contains(w.objective.val));
    assert!(
        compare_qccp_clearing_frtb_reports_v17(&ex, &bnb)
            .unwrap()
            .financial_bits_equal
    );
}

#[test]
fn exhaustive_and_bnb_have_bit_exact_financial_parity() {
    let prepared = prepare_qccp_clearing_frtb_bnb_v17(&fixture()).unwrap();
    assert_eq!(prepared.cardinality(), 384);
    let baseline = solve_qccp_clearing_frtb_exhaustive_v17(&prepared, usize::MAX).unwrap();
    let optimized = solve_qccp_clearing_frtb_bnb_v17(&prepared, usize::MAX).unwrap();
    assert!(
        optimized.pruned_leaves > 300,
        "expected strong interval pruning, got pruned={} priced={}",
        optimized.pruned_leaves,
        optimized.priced_leaves
    );
    assert_eq!(
        optimized.priced_leaves + optimized.pruned_leaves,
        optimized.full_cardinality
    );
    for (lhs, rhs) in [(&baseline, &optimized), (&optimized, &baseline)] {
        let parity = compare_qccp_clearing_frtb_reports_v17(lhs, rhs).unwrap();
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    let winner = optimized.winner.as_ref().unwrap();
    assert!(winner.financial_bits_equal);
    assert!(winner.interval_proof.contains(winner.objective.val));
    assert!(
        winner
            .bilateral_enclosure
            .contains(winner.bilateral_capital.val)
    );
}

#[test]
fn mixed_radix_rank_decoding_is_bijective_and_fnv1a_digest_is_deterministic() {
    let spec = fixture();
    let p1 = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
    let p2 = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
    assert_eq!(p1.topology_digest(), p2.topology_digest());
    assert_ne!(p1.topology_digest(), 0);

    let mut mutated = spec.clone();
    mutated.context.scenario_tag = "High".into();
    let p_mut = prepare_qccp_clearing_frtb_bnb_v17(&mutated).unwrap();
    assert_ne!(p1.topology_digest(), p_mut.topology_digest());

    let mut seen_tuples = BTreeSet::new();
    for rank in 0..p1.cardinality() {
        let eval = evaluate_qccp_clearing_frtb_decision_v17(&p1, rank)
            .unwrap()
            .unwrap();
        let d = &eval.decision;
        assert_eq!(d.rank, rank);
        let key = (
            d.route,
            d.book,
            d.compression_lot,
            d.quote_hedge_coordinates
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            d.client_account_route,
            d.default_fund_route,
        );
        assert!(seen_tuples.insert(key), "duplicate decoded tuple at {rank}");
    }
    assert_eq!(seen_tuples.len(), p1.cardinality());
    assert!(evaluate_qccp_clearing_frtb_decision_v17(&p1, p1.cardinality()).is_err());
}

#[test]
fn cardinality_overflow_is_rejected_explicitly() {
    let mut spec = fixture();
    spec.axes.routes = vec![QccpClearingFrtbRouteV17::Bilateral];
    spec.axes.books = vec![
        QccpClearingFrtbBookV17::Trading,
        QccpClearingFrtbBookV17::Banking,
    ];
    spec.axes.compression_lots = (0..2_097_152).collect();
    spec.axes.quote_hedges = (0..2048).map(|i| vec![f64::from(i) * 1e-6, 0.0]).collect();
    spec.qccp.accounts = (0..1024)
        .map(|i| QccpAccountEadV17 {
            account_id: format!("acct-{i}"),
            member_id: "cm-a".into(),
            identity: QccpSubAccountIdentityV17::House,
            ead: 1.0,
            client_protection: None,
        })
        .collect();
    spec.axes.client_account_routes = (0..1024).map(Some).collect();
    spec.qccp.default_funds.clear();
    spec.axes.default_fund_routes = (0..2_097_152).collect();

    let err = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap_err();
    assert_eq!(err, QccpClearingFrtbBnbErrorV17::CardinalityOverflow);
}

#[test]
fn qccp_routing_distinguishes_house_protected_unprotected_books_and_default_funds() {
    let mut spec = fixture();
    spec.axes.routes = vec![QccpClearingFrtbRouteV17::Qccp];
    spec.axes.compression_lots = vec![0];
    spec.axes.quote_hedges = vec![vec![0.0, 0.0]];
    spec.axes.client_account_routes = vec![Some(0), Some(1), Some(2)];
    spec.axes.default_fund_routes = vec![0, 1];
    let prepared = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
    assert_eq!(prepared.cardinality(), 12);

    let house_df0 = evaluate_qccp_clearing_frtb_decision_v17(&prepared, 0)
        .unwrap()
        .unwrap();
    let house_df1 = evaluate_qccp_clearing_frtb_decision_v17(&prepared, 1)
        .unwrap()
        .unwrap();
    let prot_df0 = evaluate_qccp_clearing_frtb_decision_v17(&prepared, 2)
        .unwrap()
        .unwrap();
    let unprot_df0 = evaluate_qccp_clearing_frtb_decision_v17(&prepared, 4)
        .unwrap()
        .unwrap();
    let banking_house = evaluate_qccp_clearing_frtb_decision_v17(&prepared, 6)
        .unwrap()
        .unwrap();

    let q_house = house_df0.qccp.as_ref().unwrap();
    let q_prot = prot_df0.qccp.as_ref().unwrap();
    let q_unprot = unprot_df0.qccp.as_ref().unwrap();
    assert_eq!(q_house.members[0].trade_exposure_risk_weight.val, 0.02);
    assert_eq!(q_prot.members[1].trade_exposure_risk_weight.val, 0.02);
    assert_eq!(q_unprot.members[2].trade_exposure_risk_weight.val, 0.04);

    // Unprotected 4% RW strictly increases trade-exposure capital by ~0.112 over 2% RW routes.
    assert!(
        q_unprot.total_trade_exposure_capital.val > q_prot.total_trade_exposure_capital.val + 0.10
    );
    assert!(
        q_unprot.total_trade_exposure_capital.val > q_house.total_trade_exposure_capital.val + 0.10
    );
    assert!(
        (q_house.total_trade_exposure_capital.val - q_prot.total_trade_exposure_capital.val).abs()
            < 1e-3
    );
    // Higher default-fund route increases prefunded member contribution and default-fund capital.
    assert!(
        house_df1
            .qccp
            .as_ref()
            .unwrap()
            .total_default_fund_capital
            .val
            > q_house.total_default_fund_capital.val
    );
    // Trading vs Banking book produces distinct regulatory capital AND distinct Dual2 quote jets.
    assert_ne!(
        house_df0.bilateral_capital.val,
        banking_house.bilateral_capital.val
    );
    assert_ne!(
        house_df0.bilateral_capital.d1,
        banking_house.bilateral_capital.d1
    );
}

#[test]
fn dual2_quote_derivatives_match_central_finite_differences_and_symmetric_hessian() {
    let mut spec = fixture();
    spec.axes.routes = vec![QccpClearingFrtbRouteV17::Qccp];
    spec.axes.books = vec![QccpClearingFrtbBookV17::Trading];
    spec.axes.compression_lots = vec![1];
    spec.axes.quote_hedges = vec![vec![0.002, -0.001]];
    spec.axes.client_account_routes = vec![Some(2)];
    spec.axes.default_fund_routes = vec![0];

    let base_prep = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
    let w = evaluate_qccp_clearing_frtb_decision_v17(&base_prep, 0)
        .unwrap()
        .unwrap();

    // Non-zero quote sensitivities on SbM, QCCP, and total objective.
    assert!(w.sbm.charge.d1.iter().all(|x| x.abs() > 1e-6));
    let q_rep = w.qccp.as_ref().unwrap();
    assert!(q_rep.total_k_cm.d1.iter().all(|x| x.abs() > 1e-8));
    assert_eq!(w.objective.d2[0][1], w.objective.d2[1][0]);

    let eval_at = |q: [f64; 2]| -> [f64; 3] {
        let mut s = spec.clone();
        s.context.quotes[0].raw_value = q[0];
        s.context.quotes[1].raw_value = q[1];
        let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
        let leaf = evaluate_qccp_clearing_frtb_decision_v17(&p, 0)
            .unwrap()
            .unwrap();
        [
            leaf.objective.val,
            leaf.bilateral_capital.val,
            leaf.qccp_capital.unwrap().val,
        ]
    };

    let base_q = [
        spec.context.quotes[0].raw_value,
        spec.context.quotes[1].raw_value,
    ];
    common::assert_dual2_jets_match_central_fd(
        eval_at,
        base_q,
        [
            &w.objective,
            &w.bilateral_capital,
            w.qccp_capital.as_ref().unwrap(),
        ],
        &common::Dual2FdCheck::first_order(1.0e-6, |_| 1e-7),
    );
    let d2_00_fd =
        common::central_fd_hessian_2nd(|q| eval_at(*q)[0], &base_q, w.objective.val, 0, 0, 5.0e-5);
    assert!(
        (d2_00_fd - w.objective.d2[0][0]).abs() < 1e-3 * w.objective.d2[0][0].abs().max(1.0),
        "fd={d2_00_fd} ad={}",
        w.objective.d2[0][0]
    );
}

#[test]
fn capital_cap_is_inclusive_at_the_exact_leaf_charge() {
    let mut s = fixture();
    let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
    let w = evaluate_qccp_clearing_frtb_decision_v17(&p, 0)
        .unwrap()
        .unwrap();
    let charge = w.qccp_capital.unwrap_or(w.bilateral_capital).val;
    for (cap, feasible) in [(charge, true), (charge.next_down(), false)] {
        s.capital_cap = Some(cap);
        let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
        let leaf = evaluate_qccp_clearing_frtb_decision_v17(&p, 0).unwrap();
        let ex = solve_qccp_clearing_frtb_exhaustive_v17(&p, 1).unwrap();
        let bnb = solve_qccp_clearing_frtb_bnb_v17(&p, 1).unwrap();
        assert_eq!(leaf.is_some(), feasible);
        assert_eq!(ex.winner.is_some(), feasible);
        assert_eq!(bnb.winner.is_some(), feasible);
    }
}

#[test]
fn cre54_40_cap_and_hard_capital_cap_are_separated_and_certified() {
    // 1. CRE54.40 cap (`non_qccp_cap`) caps K_CM without making QCCP leaves infeasible.
    let mut capped_qccp = fixture();
    capped_qccp.axes.routes = vec![QccpClearingFrtbRouteV17::Qccp];
    capped_qccp.qccp.non_qccp_cap = Some(0.05);
    let p_cre = prepare_qccp_clearing_frtb_bnb_v17(&capped_qccp).unwrap();
    let r_cre_ex = solve_qccp_clearing_frtb_exhaustive_v17(&p_cre, usize::MAX).unwrap();
    let r_cre_bnb = solve_qccp_clearing_frtb_bnb_v17(&p_cre, usize::MAX).unwrap();
    let parity = compare_qccp_clearing_frtb_reports_v17(&r_cre_ex, &r_cre_bnb).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    let w_cre = r_cre_bnb.winner.as_ref().unwrap();
    assert_eq!(w_cre.cap_status, QccpClearingFrtbCapStatusV17::CapApplied);
    assert!((w_cre.qccp.as_ref().unwrap().total_k_cm.val - 0.05).abs() < 1e-15);

    // 2. Hard `capital_cap` between Bilateral and QCCP capital prunes QCCP while selecting Bilateral.
    let base_p = prepare_qccp_clearing_frtb_bnb_v17(&fixture()).unwrap();
    let bilat_only = {
        let mut s = fixture();
        s.axes.routes = vec![QccpClearingFrtbRouteV17::Bilateral];
        let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
        solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX)
            .unwrap()
            .winner
            .unwrap()
            .bilateral_capital
            .val
    };
    let qccp_min = {
        let mut s = fixture();
        s.axes.routes = vec![QccpClearingFrtbRouteV17::Qccp];
        let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
        solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX)
            .unwrap()
            .winner
            .unwrap()
            .qccp_capital
            .unwrap()
            .val
    };
    assert!(qccp_min > bilat_only + 1e-3);

    let mut selective_cap = fixture();
    selective_cap.capital_cap = Some(0.5 * (bilat_only + qccp_min));
    let p_sel = prepare_qccp_clearing_frtb_bnb_v17(&selective_cap).unwrap();
    let ex_sel = solve_qccp_clearing_frtb_exhaustive_v17(&p_sel, usize::MAX).unwrap();
    let bnb_sel = solve_qccp_clearing_frtb_bnb_v17(&p_sel, usize::MAX).unwrap();
    let sel_parity = compare_qccp_clearing_frtb_reports_v17(&ex_sel, &bnb_sel).unwrap();
    assert_eq!(sel_parity.parity_diff, 0.0);
    assert!(sel_parity.financial_bits_equal);
    assert_eq!(
        bnb_sel.winner.as_ref().unwrap().decision.route,
        QccpClearingFrtbRouteV17::Bilateral
    );

    // 3. Hard `capital_cap = Some(0.0)` makes the entire grid certified infeasible without fallback.
    let mut infeasible = fixture();
    infeasible.capital_cap = Some(0.0);
    let p_inf = prepare_qccp_clearing_frtb_bnb_v17(&infeasible).unwrap();
    let ex_inf = solve_qccp_clearing_frtb_exhaustive_v17(&p_inf, usize::MAX).unwrap();
    let bnb_inf = solve_qccp_clearing_frtb_bnb_v17(&p_inf, usize::MAX).unwrap();
    assert_eq!(
        bnb_inf.status,
        QccpClearingFrtbSearchStatusV17::InfeasibleGrid
    );
    assert!(bnb_inf.winner.is_none());
    assert_eq!(
        bnb_inf.priced_leaves + bnb_inf.pruned_leaves,
        bnb_inf.full_cardinality
    );
    let inf_parity = compare_qccp_clearing_frtb_reports_v17(&ex_inf, &bnb_inf).unwrap();
    assert_eq!(inf_parity.parity_diff, 0.0);
    assert!(inf_parity.financial_bits_equal);
    let _ = base_p;
}

#[test]
fn budget_limited_prefix_and_hidden_module_aliases_are_preserved() {
    use ql_portfolio::cb_ascot_xva::qccp_clearing_frtb_bnb_v17::solve_qccp_clearing_frtb_bnb_v17 as alias_solve;
    use ql_xva::frtb_sbm_qccp_v17::FRTB_SBM_PROOF_SCOPE_V17;

    assert!(!FRTB_SBM_PROOF_SCOPE_V17.is_empty());
    let prepared = prepare_qccp_clearing_frtb_bnb_v17(&fixture()).unwrap();
    let partial_ex = solve_qccp_clearing_frtb_exhaustive_v17(&prepared, 17).unwrap();
    let partial_bnb = alias_solve(&prepared, 17).unwrap();
    assert_eq!(
        partial_bnb.status,
        QccpClearingFrtbSearchStatusV17::BudgetLimited
    );
    assert_eq!(partial_bnb.searched_prefix, 17);
    assert_eq!(partial_bnb.uncertified_nodes, prepared.cardinality() - 17);
    assert_eq!(
        partial_ex.winner.as_ref().unwrap().decision,
        partial_bnb.winner.as_ref().unwrap().decision
    );
    assert!(compare_qccp_clearing_frtb_reports_v17(&partial_ex, &partial_bnb).is_err());
}

#[test]
fn multi_class_24_quote_topology_parity_and_pruning() {
    fn build_suite166_shape<const Q: usize>(n_hedges: usize) -> QccpClearingFrtbBnbSpecV17<Q> {
        let base = fixture();
        let bucket_eq = FrtbSbmBucketV17 {
            risk_class: FrtbSbmRiskClassV17::Equity,
            bucket_id: 1,
            delta_sensitivities: vec![5.0, -2.5],
            delta_risk_weights: vec![0.30, 0.35],
            vega_sensitivities: vec![1.2, 0.9],
            vega_risk_weights: vec![0.55, 0.55],
            curvature_up_pnl: vec![-0.10, -0.04],
            curvature_down_pnl: vec![-0.15, -0.06],
            curvature_shock_weights: vec![0.30, 0.35],
            intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
        };
        let bucket_fx = FrtbSbmBucketV17 {
            risk_class: FrtbSbmRiskClassV17::Fx,
            bucket_id: 1,
            delta_sensitivities: vec![9.0, -4.0],
            delta_risk_weights: vec![0.15, 0.15],
            vega_sensitivities: vec![2.0, 1.0],
            vega_risk_weights: vec![0.40, 0.40],
            curvature_up_pnl: vec![-0.06, -0.03],
            curvature_down_pnl: vec![-0.11, -0.05],
            curvature_shock_weights: vec![0.15, 0.15],
            intra_bucket_corr: vec![1.0, 0.60, 0.60, 1.0],
        };
        let mut buckets = base.sbm.buckets;
        buckets.push(bucket_eq);
        buckets.push(bucket_fx);

        let quotes: Vec<_> = (0..Q)
            .map(|k| QccpClearingQuoteCoordinateV17 {
                id: format!("q-{k:02}"),
                raw_value: 0.005 + (k as f64) * 0.0005,
                unit: 0.0001,
                display_bump: 1.0,
            })
            .collect();
        let mut quote_hedges = Vec::with_capacity(n_hedges);
        quote_hedges.push(vec![0.0; Q]);
        for h in 1..n_hedges {
            let shift = if h == 1 {
                -0.002
            } else {
                0.05 + (h as f64) * 0.03
            };
            quote_hedges.push((0..Q).map(|k| shift * (1.0 + 0.02 * (k as f64))).collect());
        }
        QccpClearingFrtbBnbSpecV17 {
            context: QccpClearingFrtbContextV17 {
                quotes,
                ..base.context
            },
            sbm: FrtbSbmSpecV17 {
                buckets,
                ..base.sbm
            },
            qccp: base.qccp,
            axes: QccpClearingFrtbAxesV17 {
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
            },
            capital_cap: None,
        }
    }

    if cfg!(debug_assertions) {
        let spec = build_suite166_shape::<4>(2);
        let p = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
        assert_eq!(p.cardinality(), 192);
        let ex = solve_qccp_clearing_frtb_exhaustive_v17(&p, usize::MAX).unwrap();
        let bnb = solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX).unwrap();
        assert!(bnb.pruned_leaves > 150);
        let parity = compare_qccp_clearing_frtb_reports_v17(&ex, &bnb).unwrap();
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    } else {
        let spec = build_suite166_shape::<24>(16);
        let p = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
        assert_eq!(p.cardinality(), 1536);
        let t0 = std::time::Instant::now();
        let ex = solve_qccp_clearing_frtb_exhaustive_v17(&p, usize::MAX).unwrap();
        let dt_ex = t0.elapsed();
        let t1 = std::time::Instant::now();
        let bnb = solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX).unwrap();
        let dt_bnb = t1.elapsed();
        assert!(bnb.pruned_leaves > 1400);
        let parity = compare_qccp_clearing_frtb_reports_v17(&ex, &bnb).unwrap();
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
        eprintln!(
            "Q=24 1536-leaf release timing: exhaustive={dt_ex:?}, bnb={dt_bnb:?}, speedup={:.1}x, priced={}, pruned={}",
            dt_ex.as_secs_f64() / dt_bnb.as_secs_f64().max(1e-9),
            bnb.priced_leaves,
            bnb.pruned_leaves,
        );
    }
}

#[test]
fn version_free_domain_aliases_resolve_and_execute_cleanly() {
    // Verify clean aliases across curve_quote, upfront_novation, xcy_curve_quote,
    // capital_margin_bnb, sa_cva_collateral_bnb, and qccp_clearing_frtb_bnb.
    let _: usize = core::mem::size_of::<ConvertibleCurveQuoteSpec>();
    let _: usize = core::mem::size_of::<ConvertibleCurveBootstrapConfig>();
    let _: usize = core::mem::size_of::<ConvertibleCurveSet<f64>>();
    let _: usize = core::mem::size_of::<ConvertibleCurveQuotePullback<2>>();
    let _: usize = core::mem::size_of::<ConvertibleCurveQuoteError>();
    let _ = bootstrap_convertible_curve_quotes::<2>;
    let _ = |m: &ConvertibleCurveQuotePullback<2>| {
        evaluate_convertible_curve_quote_risk(
            m,
            |_curves: &ConvertibleCurveSet<ql_ad::Dual2<2>>| {
                Err::<ConvertibleCurveQuoteRiskV14<2>, _>(
                    ConvertibleCurveQuoteError::NonDifferentiable,
                )
            },
        )
    };

    let _: usize = core::mem::size_of::<ConvertibleUpfrontHedgeAxis>();
    let _: usize = core::mem::size_of::<ConvertibleCurveQuoteSearchError>();
    let _ = |req: &ConvertibleCurveQuoteUpfrontRequest<'_, 2>,
             grid: &PreparedConvertibleCurveQuoteUpfrontGrid<'_, 2>| {
        let _ = (req, grid);
    };
    let _ = price_upfront_hedge_unit_tapes::<2>;
    let _ = |req: &ConvertibleCurveQuoteUpfrontRequest<'_, 2>| {
        prepare_convertible_curve_quote_upfront_grid(req, |_req| Ok(Vec::new())).map(|_| ())
    };
    let _ = verify_convertible_curve_quote_upfront_enclosures::<2>;

    assert_eq!(XcyCurrency::try_from_code("USD").unwrap(), XcyCurrency::Usd);
    let _: usize = core::mem::size_of::<XcyCurveQuoteSpec>();
    let _: usize = core::mem::size_of::<XcyCurveQuotePullback<2>>();
    let _: usize = core::mem::size_of::<XcyCurveQuoteError>();
    let _: usize = core::mem::size_of::<XcyScheduledCurveSpec>();
    let _ = try_bootstrap_xcy_curve_quotes::<2>;
    let _ = bootstrap_xcy_curve_quotes::<2>;
    let _ = try_bootstrap_xcy_scheduled_curve::<2>;
    let _ = xcy_scheduled_discount::<f64>;

    assert!(CapitalCertifiedInterval::point(1.25).contains(1.25));
    let _: usize = core::mem::size_of::<CapitalMarginBnbSpec>();
    let _: usize = core::mem::size_of::<PreparedCapitalMarginGrid>();
    let _: usize = core::mem::size_of::<CapitalMarginReport>();
    let _: usize = core::mem::size_of::<CapitalMarginBnbError>();
    let _ = prepare_capital_margin_grid;
    let _ = solve_capital_margin_exhaustive;
    let _ = solve_capital_margin_bnb;
    let _ = solve_capital_margin_bnb_prepared;

    let _: usize = core::mem::size_of::<SaCvaCollateralContext>();
    let _: usize = core::mem::size_of::<SaCvaCollateralBnbSpec<2>>();
    let _: usize = core::mem::size_of::<PreparedSaCvaCollateralGrid<2>>();
    let _: usize = core::mem::size_of::<SaCvaCollateralWinner<2>>();
    let _: usize = core::mem::size_of::<SaCvaCollateralReport<2>>();
    let _: usize = core::mem::size_of::<SaCvaCollateralParity>();
    let _ = prepare_sa_cva_collateral_grid::<2>;
    let _ = solve_sa_cva_collateral_exhaustive::<2>;
    let _ = solve_sa_cva_collateral_bnb::<2>;
    let _ = compare_sa_cva_collateral_reports::<2>;
    let _ = evaluate_sa_cva_collateral_decision::<2>;

    let mut spec: QccpClearingFrtbBnbSpec<2> = fixture();
    spec.axes = QccpClearingFrtbAxes {
        routes: vec![
            QccpClearingFrtbRoute::Bilateral,
            QccpClearingFrtbRoute::Qccp,
        ],
        books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
        compression_lots: vec![0, 1],
        quote_hedges: vec![vec![0.0, 0.0], vec![0.04, 0.04]],
        client_account_routes: vec![None, Some(1)],
        default_fund_routes: vec![0, 1],
    };
    let _: &[QccpClearingQuoteCoordinate] = &spec.context.quotes;
    let _: &QccpClearingFrtbContext = &spec.context;
    let prepared: PreparedQccpClearingFrtbBnb<2> = prepare_qccp_clearing_frtb_bnb(&spec).unwrap();
    let ex: QccpClearingFrtbBnbReport<2> =
        solve_qccp_clearing_frtb_exhaustive(&prepared, usize::MAX).unwrap();
    let bnb: QccpClearingFrtbBnbReport<2> =
        solve_qccp_clearing_frtb_bnb(&prepared, usize::MAX).unwrap();
    assert_eq!(bnb.status, QccpClearingFrtbSearchStatus::GlobalGridOptimum);
    let parity: QccpClearingFrtbParity = compare_qccp_clearing_frtb_reports(&ex, &bnb).unwrap();
    assert!(parity.financial_bits_equal);
    let winner: QccpClearingFrtbWinner<2> = bnb.winner.unwrap();
    let bound: QccpClearingFrtbBound = winner.interval_proof;
    let decision: &QccpClearingFrtbDecision = &winner.decision;
    let _: QccpClearingFrtbCapStatus = winner.cap_status;
    assert!(bound.contains(winner.objective.val));
    let replayed = evaluate_qccp_clearing_frtb_decision(&prepared, decision.rank)
        .unwrap()
        .unwrap();
    assert_eq!(
        replayed.objective.val.to_bits(),
        winner.objective.val.to_bits()
    );
    let err: QccpClearingFrtbBnbError =
        evaluate_qccp_clearing_frtb_decision(&prepared, prepared.cardinality()).unwrap_err();
    assert!(matches!(err, QccpClearingFrtbBnbError::InvalidInput(_)));
}

#[test]
fn clearing_certificate_rejects_overflowing_external_counts() {
    let grid = prepare_qccp_clearing_frtb_bnb_v17(&fixture()).unwrap();
    let mut report = solve_qccp_clearing_frtb_bnb_v17(&grid, usize::MAX).unwrap();
    report.priced_leaves = usize::MAX;
    report.pruned_leaves = report.full_cardinality + 1;
    assert!(compare_qccp_clearing_frtb_reports_v17(&report, &report).is_err());
}

#[test]
fn clearing_parity_includes_the_regulatory_profiles_and_member_amounts() {
    let mut input = fixture();
    input.axes.routes = vec![QccpClearingFrtbRouteV17::Qccp];
    input.axes.books.truncate(1);
    input.axes.compression_lots.truncate(1);
    input.axes.quote_hedges.truncate(1);
    input.axes.client_account_routes.truncate(1);
    input.axes.default_fund_routes.truncate(1);

    for nfra in [false, true] {
        let sbm = |local| {
            if local {
                FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17
            } else {
                FrtbSbmRegulatoryProfileV17::BaselMar21
            }
        };
        let qccp = |local| {
            if local {
                QccpRegulatoryProfileV17::NfraOrder4Annex10V17
            } else {
                QccpRegulatoryProfileV17::BaselCre54
            }
        };
        input.sbm.profile = sbm(nfra);
        input.qccp.profile = qccp(nfra);
        let grid = prepare_qccp_clearing_frtb_bnb_v17(&input).unwrap();
        let report = solve_qccp_clearing_frtb_bnb_v17(&grid, usize::MAX).unwrap();
        let winner = report.winner.as_ref().unwrap();
        assert_eq!(winner.sbm.profile, input.sbm.profile);
        assert_eq!(winner.qccp.as_ref().unwrap().profile, input.qccp.profile);
        for case in 0..3 {
            let mut changed = report.clone();
            let w = changed.winner.as_mut().unwrap();
            let cleared = w.qccp.as_mut().unwrap();
            match case {
                0 => w.sbm.profile = sbm(!nfra),
                1 => cleared.profile = qccp(!nfra),
                _ => cleared.members[0].ead.d1[0] += 1.,
            }
            let parity = compare_qccp_clearing_frtb_reports_v17(&report, &changed).unwrap();
            assert_eq!(parity.parity_diff, 0.);
            assert!(!parity.financial_bits_equal, "case {case}, NFRA {nfra}");
        }
    }
}

#[test]
fn clearing_certificate_reconciles_winner_and_route_metadata() {
    let mut input = fixture();
    input.axes.routes = vec![QccpClearingFrtbRouteV17::Qccp];
    let grid = prepare_qccp_clearing_frtb_bnb_v17(&input).unwrap();
    let report = solve_qccp_clearing_frtb_bnb_v17(&grid, usize::MAX).unwrap();
    compare_qccp_clearing_frtb_reports_v17(&report, &report).unwrap();
    for case in 0..7 {
        let mut bad = report.clone();
        let winner = bad.winner.as_mut().unwrap();
        match case {
            0 => winner.decision.rank = bad.full_cardinality,
            1 => winner.cap_status = QccpClearingFrtbCapStatusV17::NotApplicable,
            2 => winner.qccp = None,
            3 => winner.sbm.charge.val += 1.,
            4 => winner.decision.quote_hedge_coordinates.clear(),
            5 => bad.search_domain_lower_bound = None,
            _ => winner.qccp.as_mut().unwrap().total_k_cm.val += 1.,
        }
        assert!(
            compare_qccp_clearing_frtb_reports_v17(&bad, &bad).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn quote_cost_and_derivatives_fit_even_when_unweighted_terms_do_not() {
    // One uncapped trading route, no market charges. Cost is 1e-6 times the
    // squared normalized quote, so the Hessian is 2e-6 per squared unit.
    for (raw, shift, unit, price, delta, gamma) in [
        (1e155, 0., 1., 1e304, 2e149, 2e-6),
        (1e308, 1e308, 1e308, 4e-6, 4e-314, 0.),
        (0., 0., 1e-155, 0., 0., 2e304),
    ] {
        let mut s = fixture();
        s.axes.routes = vec![QccpClearingFrtbRouteV17::Bilateral];
        s.axes.books = vec![QccpClearingFrtbBookV17::Trading];
        s.axes.compression_lots = vec![0];
        s.axes.quote_hedges = vec![vec![shift, 0.]];
        s.sbm.buckets.clear();
        s.sbm.inter_bucket_corr.clear();
        s.sbm.exotic_residual_notionals.clear();
        s.sbm.other_residual_notionals.clear();
        for q in &mut s.context.quotes {
            q.raw_value = 0.;
            q.unit = 1.;
        }
        s.context.quotes[0].raw_value = raw;
        s.context.quotes[0].unit = unit;
        let p = prepare_qccp_clearing_frtb_bnb_v17(&s).unwrap();
        let ex = solve_qccp_clearing_frtb_exhaustive_v17(&p, usize::MAX).unwrap();
        let opt = solve_qccp_clearing_frtb_bnb_v17(&p, usize::MAX).unwrap();
        assert!(
            compare_qccp_clearing_frtb_reports_v17(&ex, &opt)
                .unwrap()
                .financial_bits_equal
        );
        let x = opt.winner.unwrap().objective;
        for (v, expected) in [(x.val, price), (x.d1[0], delta), (x.d2[0][0], gamma)] {
            assert!((v - expected).abs() <= 3e-15 * expected + f64::from_bits(1));
        }
    }
}
