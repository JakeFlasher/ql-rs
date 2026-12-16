use ql_ad::{Dual, TapeScope};
use ql_xva::{BaselEndgameError, BaselEndgameSpec, hqla_branches, try_evaluate_basel_endgame};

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

#[test]
fn validates_all_inputs_ad_lanes_and_tape_rollback() {
    let base = BaselEndgameSpec {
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
        collateral_vm: -5.0, // signed VM allowed
        pfe: 2.0,
        ..Default::default()
    };
    assert!(try_evaluate_basel_endgame(&base).is_ok());

    for mutate in [
        (|s: &mut BaselEndgameSpec| s.hqla_level1 = f64::NAN) as fn(&mut BaselEndgameSpec),
        |s| s.hqla_level2a = f64::NAN,
        |s| s.hqla_level2b = f64::INFINITY,
        |s| s.collateral_vm = f64::NAN,
        |s| s.pfe = f64::NAN,
    ] {
        let mut s = base.clone();
        mutate(&mut s);
        assert_eq!(
            try_evaluate_basel_endgame(&s).unwrap_err(),
            BaselEndgameError::NonFinite
        );
    }

    for mutate in [
        (|s: &mut BaselEndgameSpec| s.hqla_level1 = -1.0) as fn(&mut BaselEndgameSpec),
        |s| s.hqla_level2a = -50.0,
        |s| s.hqla_level2b = -1.0,
        |s| s.pfe = -1.0,
    ] {
        let mut s = base.clone();
        mutate(&mut s);
        assert!(matches!(
            try_evaluate_basel_endgame(&s),
            Err(BaselEndgameError::InvalidInput(_))
        ));
    }

    // NaN derivative lane in Dual must be rejected.
    let bad_dual = BaselEndgameSpec {
        rwa_standard: Dual {
            val: 100.0,
            d: [f64::NAN],
        },
        ..Default::default()
    };
    assert_eq!(
        try_evaluate_basel_endgame(&bad_dual).unwrap_err(),
        BaselEndgameError::NonFinite
    );

    // TapeScope rollback on output overflow / error.
    let _guard = TapeScope::guard();
    let big = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = TapeScope::with_active(|t| t.len());
    let ovf_tv = BaselEndgameSpec {
        rwa_standard: big,
        rwa_model: big,
        total_exposure: big,
        pfe: big,
        ..Default::default()
    };
    assert_eq!(
        try_evaluate_basel_endgame(&ovf_tv).unwrap_err(),
        BaselEndgameError::NonFinite
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
