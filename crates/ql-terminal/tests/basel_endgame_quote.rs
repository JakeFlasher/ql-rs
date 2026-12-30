use ql_portfolio::solve_basel_endgame_pillar1_bnb;
use ql_terminal::{
    BaselEndgamePillar1Spec, BaselEndgameQuoteSnapshot, BaselEndgameSpec, DeskWorkstation,
};

#[test]
fn incomplete_endgame_reports_never_borrow_metrics_from_a_different_winner() {
    let mut spec = BaselEndgamePillar1Spec {
        candidates: vec![BaselEndgameSpec {
            rwa_model: 100.,
            total_exposure: 200.,
            hqla_level1: 15.,
            outflows: 10.,
            asf: 25.,
            rsf: 20.,
            ..Default::default()
        }],
        capital_cap: 100.,
        reversed: false,
    };
    let r = solve_basel_endgame_pillar1_bnb::<4>(&spec).unwrap();
    let partial = BaselEndgameQuoteSnapshot::from_report(&r);
    assert_eq!(partial.candidate_index, Some(0));
    assert_eq!(partial.channels[0], ("rwa_floor", 0.));
    assert_eq!(partial.channels[4], ("hqla", 15.));
    assert_eq!(partial.channels[5], ("lcr", 1.5));
    assert_eq!(partial.channels[6], ("nsfr", 1.25));
    assert_eq!(partial.channels[9], ("capital_requirement", 16.));

    spec.candidates[0].rwa_model = 500.;
    assert_eq!(
        BaselEndgameQuoteSnapshot::from_report_and_spec(&r, &spec),
        partial
    );
    spec.candidates.clear();
    assert_eq!(
        BaselEndgameQuoteSnapshot::from_report_and_spec(&r, &spec),
        partial
    );
}

#[test]
fn an_infeasible_cap_does_not_install_a_zero_quote() {
    let spec = BaselEndgamePillar1Spec {
        candidates: vec![BaselEndgameSpec {
            rwa_model: 100.,
            ..Default::default()
        }],
        capital_cap: 8.0_f64.next_down(),
        reversed: false,
    };
    let ws = DeskWorkstation::new()
        .with_basel_endgame_context::<4>(&spec)
        .unwrap();
    assert!(ws.snapshot().is_none());
}

#[test]
fn endgame_snapshot_uses_the_same_eligible_net_set_as_the_search() {
    for (vm, tem) in [(10., 128.), (-5., 149.)] {
        let spec = BaselEndgamePillar1Spec {
            candidates: vec![BaselEndgameSpec {
                rwa_model: 100.,
                tier1_capital: 5.,
                total_exposure: 100.,
                derivative_asset: 30.,
                derivative_liability: 5.,
                collateral_vm: vm,
                pfe: 5.,
                ccp_client_cleared: true,
                leverage_min: 0.1,
                ..Default::default()
            }],
            capital_cap: 100.,
            reversed: false,
        };
        let ws = DeskWorkstation::new()
            .with_basel_endgame_context::<4>(&spec)
            .unwrap();
        let snap = ws.snapshot().unwrap();
        let c = &snap.channels;
        assert_eq!(c[13], ("tem", tem));
        assert_eq!(c[2], ("leverage_ratio", 5. / tem));
        assert!((c[3].1 - (tem * 0.1 - 5.)).abs() < 1e-14);
        assert!((c[10].1 - 0.0016 * (tem - 100.)).abs() < 1e-14);
        assert_eq!(c[0], ("rwa_floor", 100.));
    }
}

#[test]
fn workstation_can_install_endgame_snapshot() {
    let spec = BaselEndgamePillar1Spec {
        candidates: vec![BaselEndgameSpec {
            rwa_standard: 100.0,
            rwa_model: 80.0,
            tier1_capital: 10.0,
            total_exposure: 100.0,
            hqla_level1: 40.0,
            hqla_level2a: 10.0,
            hqla_level2b: 5.0,
            outflows: 50.0,
            inflows: 10.0,
            asf: 120.0,
            rsf: 100.0,
            pfe: 0.0,
            derivative_asset: 3.0,
            derivative_liability: 3.0,
            collateral_vm: 2.0,
            ccp_client_cleared: false,
            floor: 0.725,
            leverage_min: 0.04,
        }],
        capital_cap: 100.0,
        reversed: false,
    };
    let ws = DeskWorkstation::new()
        .with_basel_endgame_context::<4>(&spec)
        .unwrap();
    let snap = ws.snapshot().expect("snapshot installed");
    assert_eq!(snap.channels[0].0, "rwa_floor");
    assert!((snap.channels[0].1 - 80.0).abs() < 1e-12);
    assert_eq!(snap.channels[1], ("output_floor_binding", 0.0));
    assert_eq!(snap.channels[2].0, "leverage_ratio");
    assert!((snap.channels[2].1 - 0.10).abs() < 1e-12);
    assert_eq!(snap.channels[3], ("leverage_deficit", 0.0));
    assert!((snap.channels[7].1 - 100.0).abs() < 1e-12); // nsfr_asset
    assert!((snap.channels[8].1 - 120.0).abs() < 1e-12); // nsfr_liability
    assert_eq!(snap.channels[9].0, "capital_requirement");
    assert!((snap.channels[9].1 - 6.4).abs() < 1e-12);
    assert!((snap.channels[11].1 - 8.0).abs() < 1e-12); // rbc_standard
    assert!((snap.channels[12].1 - 6.4).abs() < 1e-12); // rbc_model
    assert!((snap.channels[13].1 - 100.0).abs() < 1e-12); // tem
    assert!((snap.channels[14].1 - 40.0).abs() < 1e-12); // hqla_level1
    assert!((snap.channels[15].1 - 10.0).abs() < 1e-12); // hqla_level2a
    assert!((snap.channels[16].1 - 5.0).abs() < 1e-12); // hqla_level2b
    assert!((snap.channels[17].1 - 50.0).abs() < 1e-12); // outflows
    assert!((snap.channels[18].1 - 10.0).abs() < 1e-12); // inflows
    assert!((snap.channels[19].1 - 120.0).abs() < 1e-12); // asf
    assert!((snap.channels[20].1 - 100.0).abs() < 1e-12); // rsf
    assert!((snap.channels[22].1 - 3.0).abs() < 1e-12); // derivative_asset
    assert!((snap.channels[23].1 - 3.0).abs() < 1e-12); // derivative_liability
    assert!((snap.channels[24].1 - 2.0).abs() < 1e-12); // collateral_vm
    assert!((snap.channels[25].1 - 3.6).abs() < 1e-12); // capital_buffer

    // Binding output-floor + positive leverage deficit case.
    let binding_spec = BaselEndgamePillar1Spec {
        candidates: vec![BaselEndgameSpec {
            rwa_standard: 100.0,
            rwa_model: 50.0,
            tier1_capital: 2.0,
            total_exposure: 100.0,
            floor: 0.725,
            leverage_min: 0.04,
            ..Default::default()
        }],
        capital_cap: 100.0,
        reversed: false,
    };
    let ws2 = DeskWorkstation::new()
        .with_basel_endgame_context::<4>(&binding_spec)
        .unwrap();
    let snap2 = ws2.snapshot().expect("binding snapshot");
    assert!((snap2.channels[0].1 - 72.5).abs() < 1e-12);
    assert_eq!(snap2.channels[1].1, 1.0);
    assert!((snap2.channels[2].1 - 0.02).abs() < 1e-12);
    assert!((snap2.channels[3].1 - 2.0).abs() < 1e-12);
    assert!((snap2.channels[9].1 - (72.5 * 0.08 + 2.0)).abs() < 1e-12);
}
