use ql_terminal::{BaselEndgamePillar1Spec, BaselEndgameSpec, DeskWorkstation};

#[test]
fn workstation_can_install_endgame_snapshot() {
    let spec = BaselEndgamePillar1Spec {
        candidates: vec![BaselEndgameSpec {
            rwa_standard: 100.0,
            rwa_model: 80.0,
            tier1_capital: 10.0,
            total_exposure: 100.0,
            ..Default::default()
        }],
        capital_cap: 100.0,
        reversed: false,
    };
    let ws = DeskWorkstation::new()
        .with_basel_endgame_context::<4>(&spec)
        .unwrap();
    assert!(ws.snapshot().is_some());
}
