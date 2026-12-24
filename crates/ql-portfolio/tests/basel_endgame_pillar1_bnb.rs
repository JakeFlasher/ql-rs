use ql_portfolio::{
    BaselEndgameBnbError, BaselEndgamePillar1Spec, prepare_basel_endgame_pillar1_bnb,
    solve_basel_endgame_pillar1_bnb, solve_basel_endgame_pillar1_exhaustive,
    solve_prepared_basel_endgame_pillar1_bnb,
};
use ql_xva::BaselEndgameSpec;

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
    assert_eq!(w_bnb.candidate_index, w_exh.candidate_index);
    assert_eq!(
        w_bnb.capital_requirement.val.to_bits(),
        w_exh.capital_requirement.val.to_bits()
    );
    assert_eq!(w_bnb.branch, w_exh.branch);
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
