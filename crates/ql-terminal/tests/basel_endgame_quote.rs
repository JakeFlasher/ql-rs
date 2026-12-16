use ql_terminal::{BaselEndgamePillar1Spec, BaselEndgameSpec, DeskWorkstation};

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
