//! Suite 199: certified Basel Endgame pillar-1 interval BnB and workstation
//! quote snapshot.
use crate::harness::{ComparisonRow, run_single_sample_row};

pub fn benchmark_basel_endgame_pillar1_bnb(scale: usize) -> ComparisonRow {
    run_single_sample_row(
        "199_basel_endgame_pillar1_bnb",
        "Certified four-branch Pillar-1 interval BnB and boxed Dual2 winner",
        scale,
        1e-10,
        || {
            let a = ql_xva::BaselEndgameSpec {
                rwa_standard: 100.0,
                rwa_model: 70.0,
                tier1_capital: 12.0,
                total_exposure: 160.0,
                hqla_level1: 100.0,
                hqla_level2a: 10.0,
                hqla_level2b: 5.0,
                outflows: 60.0,
                inflows: 15.0,
                asf: 120.0,
                rsf: 110.0,
                ..Default::default()
            };
            let mut b = a.clone();
            b.rwa_model = 75.0;
            let p = ql_portfolio::BaselEndgamePillar1Spec {
                candidates: vec![a, b],
                capital_cap: 1.0e12,
                reversed: false,
            };
            ql_portfolio::solve_basel_endgame_pillar1_bnb::<24>(&p)
                .unwrap()
                .winner
                .unwrap()
                .capital_requirement
                .val
        },
    )
}
