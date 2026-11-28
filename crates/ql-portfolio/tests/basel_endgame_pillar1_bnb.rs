use ql_portfolio::{BaselEndgamePillar1Spec, solve_basel_endgame_pillar1_bnb};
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
