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

#[test]
fn lev30_counts_net_asset_and_eligible_signed_vm_before_alpha() {
    for (asset, liability, vm, pfe, exposure) in [
        (10., 0., 0., 0., 114.),
        (0., 10., 0., 0., 100.),
        (10., 0., 5., 4., 112.6),
        (10., 0., -5., 4., 126.6),
        (5., 3., 4., 4., 105.6),
        (1., 1e20, -1e20, 0., 101.4),
    ] {
        for cleared in [false, true] {
            let c = Dual::<4>::from_value;
            let s = BaselEndgameSpec {
                tier1_capital: c(1.),
                leverage_min: c(0.03),
                total_exposure: c(100.),
                derivative_asset: Dual::variable(asset, 0),
                derivative_liability: Dual::variable(liability, 1),
                collateral_vm: Dual::variable(vm, 2),
                pfe: Dual::variable(pfe, 3),
                ccp_client_cleared: cleared,
                ..Default::default()
            };
            let r = try_evaluate_basel_endgame(&s).unwrap();
            assert!((r.leverage_ratio.val * exposure - 1.).abs() < 1e-14);
            assert!((r.leverage_deficit.val - (0.03 * exposure - 1.)).abs() < 1e-14);
            let d = if asset > liability + vm { 1.4 } else { 0. };
            for (i, slope) in [d, -d, -d, 1.4].into_iter().enumerate() {
                assert!((r.leverage_deficit.d[i] - 0.03 * slope).abs() < 1e-14);
                assert!((r.leverage_ratio.d[i] * exposure * exposure + slope).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn lcr_caps_use_post_haircut_assets_independent_of_cash_flow_scale() {
    use ql_xva::{LcrHqlaSpec, LcrSpec, try_evaluate_lcr};
    for (a, b) in [(0., 0.), (100., 100.), (10., 100.), (100., 0.), (5., 2.)] {
        for out in [1e-20, 1., 100., 1e3] {
            let reference =
                try_evaluate_lcr(&LcrSpec::basel(LcrHqlaSpec::basel(100., a, b), out, 0.)).unwrap();
            let c = Dual::<1>::from_value;
            let s = BaselEndgameSpec {
                hqla_level1: c(100.),
                hqla_level2a: c(reference.adjusted_level2a),
                hqla_level2b: c(reference.adjusted_level2b),
                outflows: Dual::variable(out, 0),
                ..Default::default()
            };
            let r = try_evaluate_basel_endgame(&s).unwrap();
            assert!((r.hqla.val / reference.hqla - 1.).abs() < 1e-14);
            assert_eq!(r.hqla.d[0], 0.);
            assert!((r.lcr.val / reference.ratio - 1.).abs() < 1e-14);
            assert!((r.lcr.d[0] * out / reference.ratio + 1.).abs() < 1e-14);
        }
    }
    let empty = try_evaluate_basel_endgame(&BaselEndgameSpec::<f64>::default()).unwrap();
    assert_eq!((empty.lcr, empty.nsfr), (0., 0.));
    for (hqla, asf) in [(1., 0.), (0., 1.)] {
        let s = BaselEndgameSpec {
            hqla_level1: hqla,
            asf,
            ..Default::default()
        };
        assert!(matches!(
            try_evaluate_basel_endgame(&s),
            Err(BaselEndgameError::InvalidInput(_))
        ));
    }
}

#[test]
fn strictly_binding_l2_cap_excludes_extra_2b_even_at_zero_or_large_balances() {
    use ql_xva::BaselEndgameBranch;
    for (l1, a, b) in [(100., 85., 0.), (1e308, 6e307, 4e307)] {
        let c = Dual::<1>::from_value;
        let s = BaselEndgameSpec {
            hqla_level1: c(l1),
            hqla_level2a: c(a),
            hqla_level2b: Dual::variable(b, 0),
            outflows: c(100.),
            ..Default::default()
        };
        let report = try_evaluate_basel_endgame(&s).unwrap();
        assert_eq!(report.branch, BaselEndgameBranch::T40);
        assert!((report.hqla.val / l1 - 5. / 3.).abs() < 1e-14);
        assert_eq!(report.hqla.d[0], 0.);
        let (stock, branch) = ql_xva::hqla_minimax(hqla_branches(
            s.hqla_level1,
            s.hqla_level2a,
            s.hqla_level2b,
            c(0.),
            c(0.),
            c(0.),
        ));
        assert_eq!(branch, report.branch);
        assert!((stock.val / report.hqla.val - 1.).abs() < 1e-14);
        assert_eq!(stock.d[0], 0.);
    }
}

#[test]
fn lcr30_unwind_retains_uncapped_ties_and_small_offsets() {
    use ql_xva::{BaselEndgameBranch, hqla_minimax};
    let c = Dual::<1>::from_value;
    let v = |x| Dual::<1>::variable(x, 0);
    // After unwind 2B = 12 = 3/17 * (53 + 15). No reduction applies.
    let (stock, branch) = hqla_minimax(hqla_branches(
        c(38.),
        c(30.),
        v(10.),
        c(15.),
        c(-15.),
        c(2.),
    ));
    assert_eq!(branch, BaselEndgameBranch::T0);
    assert_eq!(stock.val, 78.);
    assert_eq!(stock.d, [1.]);
    // All Level 1 becomes 2B on unwind, leaving only the original
    // unencumbered 2A balance after cap adjustments.
    let (stock, branch) = hqla_minimax(hqla_branches(
        c(1e20),
        v(1.),
        c(0.),
        c(-1e20),
        -v(1.),
        c(1e20),
    ));
    assert_eq!(branch, BaselEndgameBranch::T40);
    assert_eq!(stock.val, 1.);
    assert_eq!(stock.d, [1.]);
}

#[test]
fn post_haircut_stock_and_cap_risk_agree_at_nearby_quotes() {
    use ql_xva::{
        BaselEndgameBranch::{T0, T40},
        LcrHqlaSpec, LcrSpec, try_evaluate_lcr,
    };
    let c = Dual::<3>::from_value;
    let v = Dual::<3>::variable;
    // 1/6 rounded to binary64 is slightly below the exact 2B balance
    // left by the 40% cap. The next quote is strictly above it.
    for (l1, a, b, branch) in [
        (1., 0.5, 1. / 6., T0),
        (1., 0.5, (1. / 6_f64).next_up(), T40),
        (100., 66.66666666666666, 1e-14, T40),
        (1e16, 1., 1., T0),
    ] {
        let x = v(l1, 0);
        let y = v(a, 1);
        let z = v(b, 2);
        let mut hqla = LcrHqlaSpec::basel(x, y, z);
        hqla.level2a_haircut = c(0.);
        hqla.level2b_haircut = c(0.);
        let standalone = try_evaluate_lcr(&LcrSpec::basel(hqla, c(1.), c(0.))).unwrap();
        let end = try_evaluate_basel_endgame(&BaselEndgameSpec {
            hqla_level1: x,
            hqla_level2a: y,
            hqla_level2b: z,
            outflows: c(1.),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(end.branch, branch);
        assert_eq!(end.hqla.into_parts(), standalone.hqla.into_parts());
        assert_eq!(
            end.hqla.d,
            if branch == T0 {
                [1., 1., 1.]
            } else {
                [5. / 3., 0., 0.]
            }
        );
        assert_eq!(
            standalone.capped_level2b.val,
            b.min(((-3_f64).mul_add(a, 2. * l1)) / 3.)
        );
    }
}

#[test]
fn lcr30_unwind_single_unit_survives_large_collateral_legs() {
    use ql_xva::{
        BaselEndgameBranch::{T15, T40},
        hqla_minimax,
    };
    let c = Dual::<1>::from_value;
    for (l1, a, u_a, u_b, branch, rate) in [
        (3e20, 3e20, 5e20, 0., T40, 2. / 3.),
        (17e20, 0., 0., 20e20, T15, 3. / 17.),
    ] {
        let (stock, which) = hqla_minimax(hqla_branches(
            c(l1),
            c(a),
            c(0.),
            Dual::variable(1., 0),
            c(u_a),
            c(u_b),
        ));
        assert_eq!(which, branch);
        assert_eq!(stock.into_parts(), (rate, [rate]));
    }
}

#[test]
fn capital_only_lcr_requires_all_liquidity_inputs_to_be_absent() {
    let empty = BaselEndgameSpec {
        rwa_standard: 100.,
        tier1_capital: 10.,
        total_exposure: 200.,
        ..Default::default()
    };
    assert_eq!(try_evaluate_basel_endgame(&empty).unwrap().lcr, 0.);
    for s in [
        BaselEndgameSpec {
            inflows: 1.,
            ..empty.clone()
        },
        BaselEndgameSpec {
            hqla_level2a: 1.,
            ..empty.clone()
        },
        BaselEndgameSpec {
            hqla_level2b: 1.,
            ..empty.clone()
        },
        // A positive gross outflow can still leave no representable net
        // outflow under the 75% cap.
        BaselEndgameSpec {
            outflows: f64::from_bits(1),
            inflows: 1.,
            ..empty.clone()
        },
    ] {
        assert_eq!(
            try_evaluate_basel_endgame(&s),
            Err(BaselEndgameError::InvalidInput("zero LCR net outflows"))
        );
    }
    let no_assets = BaselEndgameSpec {
        outflows: 1.,
        ..empty
    };
    assert_eq!(try_evaluate_basel_endgame(&no_assets).unwrap().lcr, 0.);
}
