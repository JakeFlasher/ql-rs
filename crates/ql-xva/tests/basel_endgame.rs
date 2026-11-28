use ql_xva::{BaselEndgameSpec, hqla_branches, try_evaluate_basel_endgame};

#[test]
fn output_floor_and_liquidity_are_checked() {
    let s = BaselEndgameSpec {
        rwa_standard: 100.0,
        rwa_model: 60.0,
        tier1_capital: 10.0,
        total_exposure: 100.0,
        hqla_level1: 80.0,
        hqla_level2a: 10.0,
        hqla_level2b: 5.0,
        outflows: 30.0,
        inflows: 10.0,
        asf: 100.0,
        rsf: 80.0,
        ..Default::default()
    };
    let r = try_evaluate_basel_endgame(&s).unwrap();
    assert_eq!(r.rwa_floor, 72.5);
    assert!(r.lcr.is_finite() && r.nsfr.is_finite());
    assert!(
        hqla_branches(80.0, 10.0, 5.0, 30.0, 0.0, 0.0)
            .iter()
            .all(|x| x.is_finite())
    );
}
