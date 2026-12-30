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
        winning_decision: Some(Default::default()),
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
    r.winning_decision.as_mut().unwrap().objective_total = 10.;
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
    r.objective_total = Some(10.);
    r.interval_proof = CapitalCertifiedIntervalV15::point(10.);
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
fn capital_quotes_require_a_feasible_winner_even_with_a_limited_budget() {
    let mut source = report();
    source.status = CapitalMarginSearchStatusV15::BudgetLimitedBestFound;
    assert!(build(&source).is_ok());
    source.cap_status.2 = false;
    assert!(build(&source).is_err());
}

#[test]
fn invalid_capital_quotes_cannot_replace_the_installed_snapshot() {
    let mut desk = DeskWorkstation::new();
    let valid = snapshot(desk.base_market.clone(), ScenarioKind::Normal);
    desk.try_install_convertible_capital_quote_snapshot(valid.clone())
        .unwrap();
    let mut rejects = |corrupt: fn(&mut CapitalQuoteSnapshotV15)| {
        let mut bad = valid.clone();
        corrupt(&mut bad);
        assert!(bad.validate().is_err());
        assert!(
            desk.try_install_convertible_capital_quote_snapshot(bad)
                .is_err()
        );
        assert_eq!(desk.convertible_capital_quote_snapshot(), Some(&valid));
    };
    rejects(|q| q.leverage_exposure += 1.0);
    rejects(|q| q.winning_rank = None);
    rejects(|q| q.proof_status = CapitalMarginSearchStatusV15::InfeasibleGrid);
    rejects(|q| q.cap_status.0 = false);
    rejects(|q| q.cap_status.1 = false);
    rejects(|q| q.cap_status.2 = false);
    rejects(|q| {
        q.interval_proof = CapitalCertifiedIntervalV15::point(q.required_capital.next_down())
    });
    rejects(|q| {
        let set = &mut q.netting_sets[0];
        set.multiplier = q.profile.pfe_floor() * 0.5;
        set.addon_aggregate = set.pfe / set.multiplier;
    });
    rejects(|q| {
        let set = &mut q.netting_sets[1];
        set.multiplier = 1.0_f64.next_up();
        set.addon_aggregate = set.pfe / set.multiplier;
    });
    rejects(|q| q.market_binding.eq_spot = f64::NAN);
    rejects(|q| {
        q.capital_ratio_requirement = 0.0;
        q.required_capital = 0.0;
    });
}

#[test]
fn capital_install_retires_a_stale_desk_panel_only_after_validation() {
    let mut desk = DeskWorkstation::new();
    let scenario = ScenarioKind::CreditWideningPlus100Bp;
    desk.set_scenario(scenario);
    let original = desk.base_market.clone();
    let panel = ConvertibleDeskSnapshot::new(
        original.ref_date,
        scenario,
        "AFV",
        "IFT",
        ccb::Currency::Cny,
        1_000.0,
        1_000_000.0,
        101.0,
        1.25,
        -0.42,
    );
    desk.try_install_convertible_desk_snapshot(panel.clone())
        .unwrap();
    let first = snapshot(original.clone(), scenario);
    desk.try_install_convertible_capital_quote_snapshot(first.clone())
        .unwrap();

    desk.base_market.eq_spot += 1.0;
    let replacement = snapshot(desk.base_market.clone(), scenario);
    let mut bad = replacement.clone();
    bad.winning_rank = None;
    assert!(
        desk.try_install_convertible_capital_quote_snapshot(bad)
            .is_err()
    );
    assert!(
        desk.try_install_convertible_capital_quote_snapshot(first.clone())
            .is_err()
    );
    desk.base_market = original;
    assert_eq!(desk.convertible_desk_snapshot(), Some(&panel));
    assert_eq!(desk.convertible_capital_quote_snapshot(), Some(&first));

    desk.base_market = replacement.market_binding.clone();
    desk.try_install_convertible_capital_quote_snapshot(replacement.clone())
        .unwrap();
    assert!(desk.step_tick().convertible_desk_snapshot().is_none());
    assert_eq!(
        desk.convertible_capital_quote_snapshot(),
        Some(&replacement)
    );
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

    // Market risk can produce KVA on its own. BA-CVA requires a counterparty.
    r.ba_cva_capital = 3.0;
    r.cva_rwa = 12.5 * r.ba_cva_capital;
    r.required_capital = (r.market_rwa + r.cva_rwa) * r.capital_ratio_requirement;
    r.scalar_leaf_capital = Some(r.required_capital);
    r.objective_total = Some(r.required_capital);
    r.interval_proof = CapitalCertifiedIntervalV15::point(r.required_capital);
    assert!(build(&r).is_err());
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-10 * (1.0 + a.abs().max(b.abs()))
}

fn snapshot(market_binding: MarketSnapshot, scenario: ScenarioKind) -> CapitalQuoteSnapshotV15 {
    let report = report();
    CapitalQuoteSnapshotV15::from_report(CapitalQuoteSnapshotBuildV15 {
        as_of: market_binding.ref_date,
        scenario,
        market_binding,
        report: &report,
        quote_ids: vec!["spot".to_owned()],
        quote_values: vec![100.0],
        quote_gradients: vec![vec![1.0]],
        quote_hessians: vec![vec![vec![0.0]]],
        spec_key: 17,
    })
    .expect("valid capital quote snapshot")
}

#[test]
fn multi_csa_cva_frtb_and_kva_are_attributed_and_validate() {
    let snapshot = snapshot(market(), ScenarioKind::Normal);
    assert_eq!(snapshot.netting_sets.len(), 2);
    assert_eq!(
        snapshot
            .netting_sets
            .iter()
            .map(|set| set.cva)
            .collect::<Vec<_>>(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        snapshot
            .netting_sets
            .iter()
            .map(|set| set.frtb)
            .collect::<Vec<_>>(),
        vec![2.0, 4.0]
    );
    assert!(near(
        snapshot.netting_sets.iter().map(|set| set.cva).sum(),
        snapshot.k_ba_cva
    ));
    assert!(near(
        snapshot
            .netting_sets
            .iter()
            .map(|set| set.frtb)
            .sum::<f64>()
            * 12.5,
        snapshot.market_rwa
    ));
    let set_kva: f64 = snapshot.netting_sets.iter().map(|set| set.kva).sum();
    assert!(near(set_kva, snapshot.kva));
    assert!(near(snapshot.netting_sets[0].kva, snapshot.kva / 3.0));
    assert!(near(snapshot.netting_sets[1].kva, snapshot.kva * 2.0 / 3.0));
    snapshot.validate().expect("pro-rata KVA identity");
}

#[test]
fn capital_quote_cache_tracks_normal_ticks_and_stressed_scenario_identity() {
    let mut workstation = DeskWorkstation::new();
    workstation.base_market.heston_params.rho = 0.0;
    let normal = snapshot(workstation.base_market.clone(), ScenarioKind::Normal);
    workstation
        .try_install_convertible_capital_quote_snapshot_v15(normal.clone())
        .expect("install normal capital quote");
    workstation.base_market.heston_params.rho = -0.0;
    assert_eq!(
        workstation.convertible_capital_quote_snapshot(),
        Some(&normal)
    );
    workstation.base_market.heston_params.rho = f64::MIN_POSITIVE;
    assert!(workstation.convertible_capital_quote_snapshot().is_none());
    workstation.base_market.heston_params.rho = 0.0;
    workstation.base_market.inflation_quotes[0].0.push('X');
    assert!(workstation.convertible_capital_quote_snapshot().is_none());
    workstation.base_market.inflation_quotes[0].0.pop();
    assert_eq!(
        workstation.convertible_capital_quote_snapshot(),
        Some(&normal)
    );

    // Cancel the normal spot drift to isolate tick expiry from market changes.
    workstation.base_market.eq_spot -= 0.0001;
    workstation.step_tick();
    assert!(
        workstation
            .convertible_capital_quote_snapshot_v15()
            .is_none()
    );
    workstation
        .try_install_convertible_capital_quote_snapshot_v15(normal)
        .expect("same market permits a new installation at the new tick");

    workstation.set_scenario(ScenarioKind::RatesPlus50Bp);
    let mut stressed_market = workstation.base_market.clone();
    stressed_market
        .ois_quotes
        .iter_mut()
        .for_each(|quote| *quote += 0.005);
    stressed_market
        .fwd_quotes
        .iter_mut()
        .for_each(|quote| *quote += 0.005);
    let stressed = snapshot(stressed_market, ScenarioKind::RatesPlus50Bp);
    workstation
        .try_install_convertible_capital_quote_snapshot_v15(stressed)
        .expect("install stressed capital quote");
    workstation.step_tick();
    assert!(
        workstation
            .convertible_capital_quote_snapshot_v15()
            .is_some()
    );

    workstation.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    assert!(
        workstation
            .convertible_capital_quote_snapshot_v15()
            .is_none()
    );
}

#[test]
fn capital_quote_validation_rejects_corrupted_ead_and_uncertified_interval() {
    let valid = snapshot(market(), ScenarioKind::Normal);

    let mut corrupted_ead = valid.clone();
    corrupted_ead.netting_sets[0].ead += 1.0;
    assert_eq!(
        corrupted_ead.validate(),
        Err("invalid capital total identity")
    );

    for corrupt_cva in [true, false] {
        let mut corrupted = valid.clone();
        if corrupt_cva {
            corrupted.netting_sets[0].cva += 1.0;
        } else {
            corrupted.netting_sets[0].frtb += 1.0;
        }
        assert_eq!(corrupted.validate(), Err("invalid capital total identity"));
        for set in &mut corrupted.netting_sets {
            if corrupt_cva {
                set.cva = f64::MAX;
            } else {
                set.frtb = f64::MAX;
            }
        }
        assert_eq!(corrupted.validate(), Err("invalid capital total identity"));
    }

    let mut uncertified = valid;
    uncertified.interval_proof = CapitalCertifiedIntervalV15::Uncertified;
    assert_eq!(
        uncertified.validate(),
        Err("capital quote interval is uncertified")
    );
}
