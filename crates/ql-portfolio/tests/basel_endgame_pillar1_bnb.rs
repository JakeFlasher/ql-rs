use ql_portfolio::{
    BaselEndgameBnbError, BaselEndgamePillar1Spec, BaselEndgameWinner, EndgameInterval,
    prepare_basel_endgame_pillar1_bnb, solve_basel_endgame_pillar1_bnb,
    solve_basel_endgame_pillar1_exhaustive, solve_prepared_basel_endgame_pillar1_bnb,
};
use ql_xva::BaselEndgameSpec;

fn assert_same_winner<const Q: usize>(a: &BaselEndgameWinner<Q>, b: &BaselEndgameWinner<Q>) {
    assert_eq!(a, b);
    assert_eq!(
        a.capital_requirement.val.to_bits(),
        b.capital_requirement.val.to_bits()
    );
    for (x, y) in [
        (a.capital_requirement, b.capital_requirement),
        (a.hqla, b.hqla),
        (a.lcr, b.lcr),
        (a.nsfr, b.nsfr),
    ] {
        assert_eq!(x.into_parts(), y.into_parts());
    }
}

#[test]
fn finite_endgame_bounds_keep_their_midpoint_in_the_interval() {
    for (lo, hi) in [
        (f64::MAX, f64::MAX),
        (1e308, 1.5e308),
        (-f64::MAX, f64::MAX),
        (0., f64::from_bits(1)),
    ] {
        let b = EndgameInterval::new(lo, hi).unwrap();
        assert!((lo..=hi).contains(&b.midpoint()));
    }
}

#[test]
fn prepared_bounds_keep_net_asset_risk_and_caller_ties() {
    let high = BaselEndgameSpec {
        rwa_model: 100.,
        total_exposure: 100.,
        derivative_asset: 60.,
        derivative_liability: 5.,
        collateral_vm: 10.,
        pfe: 5.,
        leverage_min: 0.1,
        ..Default::default()
    };
    let low = BaselEndgameSpec {
        derivative_asset: 30.,
        collateral_vm: -5.,
        ..high.clone()
    };
    let mut candidates = vec![high; 32];
    candidates[8] = low.clone();
    candidates[20] = low;
    for (reversed, expected) in [(false, 8), (true, 20)] {
        let spec = BaselEndgamePillar1Spec {
            candidates: candidates.clone(),
            capital_cap: 23.,
            reversed,
        };
        let prepared = prepare_basel_endgame_pillar1_bnb(&spec).unwrap();
        let fast = solve_prepared_basel_endgame_pillar1_bnb::<17>(&prepared).unwrap();
        let full = solve_basel_endgame_pillar1_exhaustive::<17>(&spec).unwrap();
        assert!(fast.nodes_visited < full.nodes_visited);
        let w = fast.winner.unwrap();
        assert_same_winner(&w, full.winner.as_ref().unwrap());
        assert_eq!(w.candidate_index, expected);
        // 8 + 0.1 * (100 + 1.4 * (30 - 5 + 5 + 5)).
        assert!((w.capital_requirement.val - 22.9).abs() < 1e-13);
        for (i, sign) in [(11, -1.), (12, 1.), (13, -1.), (14, 1.)] {
            assert!((w.capital_requirement.d1[i] - sign * 0.14).abs() < 1e-14);
            assert!((w.capital_requirement.d2[i][16] - sign * 1.4).abs() < 1e-14);
        }
        assert!(fast.certified_lower <= full.certified_lower);
        assert!(fast.certified_upper >= full.certified_upper);
        assert!((fast.certified_upper - 25.).abs() < 1e-12);
    }
}

#[test]
fn bnb_matches_single_candidate_and_is_stack_safe() {
    let spec = BaselEndgamePillar1Spec {
        candidates: vec![BaselEndgameSpec {
            rwa_standard: 100.0,
            rwa_model: 60.0,
            tier1_capital: 10.0,
            total_exposure: 100.0,
            ..Default::default()
        }],
        capital_cap: 100.0,
        reversed: false,
    };
    let h = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let r = solve_basel_endgame_pillar1_bnb::<24>(&spec).unwrap();
            assert_eq!(r.winner.unwrap().candidate_index, 0);
        })
        .unwrap();
    h.join().unwrap();
}

#[test]
fn bnb_validates_capital_cap_and_honors_reversed_order() {
    let cand = BaselEndgameSpec {
        rwa_standard: 100.0,
        rwa_model: 60.0,
        tier1_capital: 10.0,
        total_exposure: 100.0,
        ..Default::default()
    };
    for bad_cap in [f64::NAN, f64::INFINITY, -1.0] {
        let spec = BaselEndgamePillar1Spec {
            candidates: vec![cand.clone()],
            capital_cap: bad_cap,
            reversed: false,
        };
        assert_eq!(
            solve_basel_endgame_pillar1_bnb::<4>(&spec).unwrap_err(),
            BaselEndgameBnbError::InvalidInput("invalid capital_cap")
        );
    }

    let fwd = solve_basel_endgame_pillar1_bnb::<4>(&BaselEndgamePillar1Spec {
        candidates: vec![cand.clone(), cand.clone()],
        capital_cap: 100.0,
        reversed: false,
    })
    .unwrap();
    assert_eq!(fwd.winner.unwrap().candidate_index, 0);

    let rev = solve_basel_endgame_pillar1_bnb::<4>(&BaselEndgamePillar1Spec {
        candidates: vec![cand.clone(), cand],
        capital_cap: 100.0,
        reversed: true,
    })
    .unwrap();
    assert_eq!(rev.winner.unwrap().candidate_index, 1);
}

#[test]
fn bnb_prunes_dominated_subtrees_matches_exhaustive_and_lifts_exact_dual2_sensitivities() {
    let candidates: Vec<BaselEndgameSpec<f64>> = (0..128)
        .map(|i| {
            let bump = ((i as f64) - 43.0).abs();
            BaselEndgameSpec {
                rwa_standard: 100.0 + 3.0 * bump,
                rwa_model: 80.0 + 2.5 * bump,
                tier1_capital: 12.0,
                total_exposure: 160.0 + 4.0 * bump,
                hqla_level1: 95.0,
                hqla_level2a: 15.0,
                hqla_level2b: 6.0,
                outflows: 60.0,
                inflows: 15.0,
                asf: 120.0,
                rsf: 110.0,
                ..Default::default()
            }
        })
        .collect();
    let spec = BaselEndgamePillar1Spec {
        candidates,
        capital_cap: 1.0e12,
        reversed: false,
    };
    let prepared = prepare_basel_endgame_pillar1_bnb(&spec).unwrap();
    let bnb = solve_prepared_basel_endgame_pillar1_bnb::<17>(&prepared).unwrap();
    let exh = solve_basel_endgame_pillar1_exhaustive::<17>(&spec).unwrap();

    assert_eq!(exh.nodes_visited, 128);
    assert!(
        bnb.nodes_visited < exh.nodes_visited / 2,
        "certified BnB must prune >50% of candidates: visited {} / {}",
        bnb.nodes_visited,
        exh.nodes_visited
    );
    let w_bnb = bnb.winner.as_ref().unwrap();
    let w_exh = exh.winner.as_ref().unwrap();
    assert_eq!(w_bnb.candidate_index, 43);
    assert_same_winner(w_bnb, w_exh);
    assert!(bnb.certified_lower <= w_exh.capital_requirement.val);
    assert!(bnb.certified_upper >= w_exh.capital_requirement.val);

    // Exact Dual2 sensitivities: at candidate 43, rwa_model = 80 > 0.725 * 100 = 72.5, so
    // d(cap)/d(rwa_model) == 0.08, d(lcr)/d(outflows) == -hqla / (outflows - inflows)^2,
    // and d(nsfr)/d(asf) == 1 / rsf, d^2(nsfr)/d(rsf)^2 == 2 * asf / rsf^3!
    assert!((w_bnb.capital_requirement.d1[1] - 0.08).abs() < 1e-13);
    assert!((w_bnb.nsfr.d1[9] - (1.0 / 110.0)).abs() < 1e-13);
    let expected_d2_nsfr_rsf = 2.0 * 120.0 / (110.0_f64.powi(3));
    assert!((w_bnb.nsfr.d2[10][10] - expected_d2_nsfr_rsf).abs() < 1e-13);
}

#[test]
fn bnb_matches_exhaustive_failure_contract_on_pruned_ratio_overflow_and_cross_candidate_box_overflow()
 {
    // 1. A dominated/pruned candidate whose `lcr` overflows f64::MAX must be rejected by
    //    `prepare_basel_endgame_pillar1_bnb` just like `solve_basel_endgame_pillar1_exhaustive`.
    let good = BaselEndgameSpec {
        rwa_standard: 100.0,
        rwa_model: 80.0,
        tier1_capital: 20.0,
        total_exposure: 100.0,
        hqla_level1: 50.0,
        outflows: 40.0,
        ..Default::default()
    };
    let mut bad_lcr_pruned = BaselEndgameSpec {
        rwa_standard: 10_000.0,
        rwa_model: 10_000.0,
        tier1_capital: 20.0,
        total_exposure: 100.0,
        hqla_level1: 1.0e308,
        outflows: 0.0, // Positive HQLA without a denominator is invalid.
        ..Default::default()
    };
    let mut cands = vec![good.clone(); 16];
    cands[15] = bad_lcr_pruned.clone();
    let spec_bad = BaselEndgamePillar1Spec {
        candidates: cands,
        capital_cap: 100.0, // candidate 15 has capital ~800 > cap so BnB would prune it
        reversed: false,
    };
    assert_eq!(
        prepare_basel_endgame_pillar1_bnb(&spec_bad).unwrap_err(),
        BaselEndgameBnbError::InvalidInput("invalid candidate")
    );
    assert_eq!(
        solve_basel_endgame_pillar1_exhaustive::<4>(&spec_bad).unwrap_err(),
        BaselEndgameBnbError::InvalidInput("invalid candidate")
    );

    // Also test overflowing `nsfr` (`asf / rsf`) in a pruned candidate:
    bad_lcr_pruned.hqla_level1 = 50.0;
    bad_lcr_pruned.outflows = 40.0;
    bad_lcr_pruned.asf = 1.0e308;
    bad_lcr_pruned.rsf = 1.0e-100;
    let mut cands_nsfr = vec![good; 16];
    cands_nsfr[15] = bad_lcr_pruned;
    let spec_nsfr = BaselEndgamePillar1Spec {
        candidates: cands_nsfr,
        capital_cap: 100.0,
        reversed: false,
    };
    assert_eq!(
        prepare_basel_endgame_pillar1_bnb(&spec_nsfr).unwrap_err(),
        BaselEndgameBnbError::InvalidInput("invalid candidate")
    );
    assert_eq!(
        solve_basel_endgame_pillar1_exhaustive::<4>(&spec_nsfr).unwrap_err(),
        BaselEndgameBnbError::InvalidInput("invalid candidate")
    );

    // 2. Two individually valid candidates in the same leaf block whose cross-candidate outer-box
    //    product `lmin_hi * tot_exp_hi` overflows f64::MAX must still succeed and match exhaustive.
    let c_big_exp = BaselEndgameSpec {
        rwa_standard: 100.0,
        rwa_model: 80.0,
        tier1_capital: 5.0,
        total_exposure: 1.0e200,
        leverage_min: 1.0e-200, // lmin * exp = 1.0 (finite!)
        ..Default::default()
    };
    let c_big_lmin = BaselEndgameSpec {
        rwa_standard: 100.0,
        rwa_model: 90.0,
        tier1_capital: 5.0,
        total_exposure: 1.0,
        leverage_min: 1.0e200, // lmin * exp = 1e200 (finite!), while lmin_hi * exp_hi = 1e400 = inf
        ..Default::default()
    };
    let spec_box_overflow = BaselEndgamePillar1Spec {
        candidates: vec![c_big_exp, c_big_lmin],
        capital_cap: 1.0e250,
        reversed: false,
    };
    let bnb = solve_basel_endgame_pillar1_bnb::<4>(&spec_box_overflow).unwrap();
    let exh = solve_basel_endgame_pillar1_exhaustive::<4>(&spec_box_overflow).unwrap();
    assert_same_winner(bnb.winner.as_ref().unwrap(), exh.winner.as_ref().unwrap());
    assert!(bnb.certified_lower.is_finite() && bnb.certified_upper.is_finite());
    assert!(bnb.certified_lower <= exh.winner.as_ref().unwrap().capital_requirement.val);
    assert!(bnb.certified_upper >= exh.certified_upper);
}
