use crate::harness::{ComparisonRow, batched_config, run_comparison};

pub fn benchmark_basel_endgame_pillar1_bnb(scale: usize) -> ComparisonRow {
    let candidates: Vec<ql_xva::BaselEndgameSpec<f64>> = (0..256)
        .map(|i| {
            let bump = ((i as f64) - 91.0).abs();
            ql_xva::BaselEndgameSpec {
                rwa_standard: 100.0 + 3.0 * bump,
                rwa_model: 80.0 + 2.5 * bump,
                tier1_capital: 12.0,
                total_exposure: 160.0 + 4.0 * bump,
                hqla_level1: 100.0,
                hqla_level2a: 10.0,
                hqla_level2b: 5.0,
                outflows: 60.0,
                inflows: 15.0,
                asf: 120.0,
                rsf: 110.0,
                ..Default::default()
            }
        })
        .collect();
    let spec = ql_portfolio::BaselEndgamePillar1Spec {
        candidates,
        capital_cap: 1.0e12,
        reversed: false,
    };
    let prepared = ql_portfolio::prepare_basel_endgame_pillar1_bnb(&spec).unwrap();
    let summarize = |r: ql_portfolio::BaselEndgameBnbReport<8>| -> f64 {
        let w = r.winner.unwrap();
        w.capital_requirement.val
            + w.capital_requirement.d1[1]
            + w.hqla.val * 1e-3
            + w.lcr.val
            + w.nsfr.val
    };
    run_comparison(
        "199_basel_endgame_pillar1_bnb",
        "256-candidate Basel Endgame Pillar-1 exhaustive scan vs certified interval BnB + Dual2<8>",
        batched_config(scale),
        1e-12,
        || summarize(ql_portfolio::solve_basel_endgame_pillar1_exhaustive::<8>(&spec).unwrap()),
        || {
            summarize(
                ql_portfolio::solve_prepared_basel_endgame_pillar1_bnb::<8>(&prepared).unwrap(),
            )
        },
    )
}
