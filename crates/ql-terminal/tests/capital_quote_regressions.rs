use ql_portfolio::MarketSnapshot;
use ql_portfolio::{
    CapitalCertifiedIntervalV15, CapitalMarginReportV15, CapitalMarginSearchStatusV15,
};
use ql_terminal::*;
use ql_time::Date;
use ql_xva::sa_ccr_capital_v15::{RegulatoryProfileV15, SaCcrNettingSetReportV15};
fn market() -> MarketSnapshot {
    MarketSnapshot {
        ref_date: Date::from_ymd(2024, 1, 1).expect("valid test date"),
        ois_quotes: [0.02, 0.021, 0.022],
        fwd_quotes: [0.025, 0.026, 0.027],
        inflation_quotes: vec![("CPI".to_owned(), 0.023)],
        heston_params: ql_models::HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.7,
        },
        eq_spot: 100.0,
        eq_vol: 0.2,
    }
}
fn report() -> CapitalMarginReportV15 {
    let profile = RegulatoryProfileV15::BaselIII2023;
    let alpha = profile.alpha();
    let set_data = [("csa-a", 10.0, 5.0, 10.0), ("csa-b", 20.0, 10.0, 20.0)];
    let netting_sets = set_data
        .into_iter()
        .map(|(id, replacement_cost, pfe, ccr_rwa)| {
            let ead = alpha * (replacement_cost + pfe);
            SaCcrNettingSetReportV15 {
                netting_set_id: id.to_owned(),
                net_mtm_v: replacement_cost,
                net_collateral_c: 0.0,
                replacement_cost,
                addon_aggregate: pfe,
                multiplier: 1.0,
                pfe,
                ead,
                ccr_rwa,
                non_differentiable: false,
            }
        })
        .collect::<Vec<_>>();
    let total_rc = 30.0;
    let total_pfe = 15.0;
    let total_ead = alpha * (total_rc + total_pfe);
    let ccr_rwa = 30.0;
    let capital_ratio_requirement = 0.08;
    let ba_cva_capital = 3.0;
    let frtb_drc_capital = 4.0;
    let frtb_rrao_capital = 2.0;
    let cva_rwa = 12.5 * ba_cva_capital;
    let market_rwa = 12.5 * (frtb_drc_capital + frtb_rrao_capital);
    let required_capital = (ccr_rwa + cva_rwa + market_rwa) * capital_ratio_requirement;
    let kva_charge = 6.5;
    CapitalMarginReportV15 {
        status: CapitalMarginSearchStatusV15::GlobalGridOptimum,
        total_points: 1,
        priced_leaves: 1,
        pruned_points: 0,
        uncertified_nodes: 0,
        winning_rank: Some(0),
        winner_rank: Some(0),
        winning_decision: None,
        objective_total: Some(required_capital),
        scalar_leaf_capital: Some(required_capital),
        interval_proof: CapitalCertifiedIntervalV15::point(required_capital),
        per_csa_capital: vec![0.8, 1.6],
        per_csa_cva_capital: vec![1.0, 2.0],
        per_csa_frtb_capital: vec![2.0, 4.0],
        per_csa_lower_bounds: vec![
            CapitalCertifiedIntervalV15::point(0.8),
            CapitalCertifiedIntervalV15::point(1.6),
        ],
        parity_diff: 0.0,
        financial_bits_equal: true,
        netting_sets,
        total_rc,
        total_pfe,
        total_ead,
        ccr_rwa,
        ba_cva_capital,
        cva_rwa,
        frtb_drc_capital,
        frtb_rrao_capital,
        market_rwa,
        required_capital,
        kva_charge,
        profile,
        cap_status: (true, true, true),
        leverage_exposure: total_ead + frtb_drc_capital + frtb_rrao_capital,
        capital_ratio_requirement,
    }
}

fn build(report: &CapitalMarginReportV15) -> Result<CapitalQuoteSnapshotV15, &'static str> {
    let market = market();
    CapitalQuoteSnapshotV15::from_report(CapitalQuoteSnapshotBuildV15 {
        as_of: market.ref_date,
        scenario: ScenarioKind::Normal,
        market_binding: market,
        report,
        quote_ids: vec!["a".into(), "b".into()],
        quote_values: vec![1.0, 2.0],
        quote_gradients: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        quote_hessians: vec![vec![vec![0.0; 2]; 2]; 2],
        spec_key: 0,
    })
}
#[test]
fn zero_ccr_kva_is_conserved_over_all_capital_sources() {
    let mut r = report();
    r.ccr_rwa = 0.0;
    for set in &mut r.netting_sets {
        set.ccr_rwa = 0.0;
    }
    r.per_csa_capital.fill(0.0);
    r.per_csa_lower_bounds
        .fill(CapitalCertifiedIntervalV15::point(0.0));
    r.required_capital = (r.cva_rwa + r.market_rwa) * r.capital_ratio_requirement;
    r.scalar_leaf_capital = Some(r.required_capital);
    r.objective_total = Some(r.required_capital + 10.0);
    r.interval_proof = CapitalCertifiedIntervalV15::point(r.objective_total.unwrap());
    let out = build(&r).unwrap();
    assert_eq!(
        out.netting_sets.iter().map(|s| s.kva).sum::<f64>(),
        r.kva_charge
    );
    assert!(out.netting_sets[0].kva > 0.0);
    r.capital_ratio_requirement = 0.0;
    r.required_capital = 0.0;
    r.scalar_leaf_capital = Some(0.0);
    r.kva_charge = 0.0;
    assert!(build(&r).is_ok());
}
#[test]
fn source_objective_proof_and_attribution_are_checked_before_snapshot() {
    let mut r = report();
    r.interval_proof = CapitalCertifiedIntervalV15::point(0.0);
    assert!(build(&r).is_err());
    r = report();
    r.per_csa_cva_capital.pop();
    assert!(build(&r).is_err());
    r = report();
    r.netting_sets[0].pfe += 1.0;
    assert!(build(&r).is_err());
    r = report();
    r.netting_sets[1].netting_set_id = r.netting_sets[0].netting_set_id.clone();
    assert!(build(&r).is_err());
    let mut out = build(&report()).unwrap();
    out.quote_hessians[0][0][1] = 1.0;
    assert!(out.validate().is_err());
    let mut out = build(&report()).unwrap();
    out.netting_sets[0].ccr_rwa += 1.0;
    assert!(out.validate().is_err());
}

#[test]
fn market_only_kva_remains_unallocated_without_a_synthetic_csa() {
    let mut r = report();
    r.netting_sets.clear();
    r.per_csa_capital.clear();
    r.per_csa_cva_capital.clear();
    r.per_csa_frtb_capital.clear();
    r.per_csa_lower_bounds.clear();
    r.ccr_rwa = 0.0;
    r.ba_cva_capital = 0.0;
    r.cva_rwa = 0.0;
    r.total_rc = 0.0;
    r.total_pfe = 0.0;
    r.total_ead = 0.0;
    r.leverage_exposure = r.frtb_drc_capital + r.frtb_rrao_capital;
    r.required_capital = r.market_rwa * r.capital_ratio_requirement;
    r.scalar_leaf_capital = Some(r.required_capital);
    r.objective_total = Some(r.required_capital);
    r.interval_proof = CapitalCertifiedIntervalV15::point(r.required_capital);
    let snapshot = build(&r).unwrap();
    assert!(snapshot.netting_sets.is_empty());
    assert_eq!(snapshot.kva, r.kva_charge);
}
