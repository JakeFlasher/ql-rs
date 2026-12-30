use std::hint::black_box;

use crate::harness::{
    ComparisonRow, batched_config, max_abs_diff, patch_row_parity, run_comparison,
};

fn flatten_winner(w: &ql_portfolio::BaselEndgameWinner<8>) -> Vec<f64> {
    let mut out = Vec::with_capacity(4 * (1 + 8 + 64));
    for d in [&w.capital_requirement, &w.hqla, &w.lcr, &w.nsfr] {
        out.push(d.val);
        out.extend_from_slice(&d.d1);
        for row in &d.d2 {
            out.extend_from_slice(row);
        }
    }
    out
}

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
    let id = "199_basel_endgame_pillar1_bnb";
    let tol = 1e-12;
    let cfg = batched_config(scale);
    let mut row = run_comparison(
        id,
        "256-candidate Basel Endgame Pillar-1 exhaustive scan vs prepared score intervals + Dual2<8>",
        cfg,
        tol,
        || {
            summarize(
                ql_portfolio::solve_basel_endgame_pillar1_exhaustive::<8>(black_box(&spec))
                    .unwrap(),
            )
        },
        || {
            summarize(
                ql_portfolio::solve_prepared_basel_endgame_pillar1_bnb::<8>(black_box(&prepared))
                    .unwrap(),
            )
        },
    );
    if cfg.samples > 0 && cfg.iters_per_sample > 0 {
        let ex_w = ql_portfolio::solve_basel_endgame_pillar1_exhaustive::<8>(&spec)
            .unwrap()
            .winner
            .unwrap();
        let bnb_w = ql_portfolio::solve_prepared_basel_endgame_pillar1_bnb::<8>(&prepared)
            .unwrap()
            .winner
            .unwrap();
        assert_eq!(ex_w.candidate_index, bnb_w.candidate_index);
        assert_eq!(ex_w.branch, bnb_w.branch);
        let comp_diff = max_abs_diff(id, &flatten_winner(&ex_w), &flatten_winner(&bnb_w));
        assert!(
            comp_diff <= tol,
            "benchmark {id} componentwise winner parity failed: comp_diff={comp_diff:.3e}, tol={tol:.3e}"
        );
        patch_row_parity(&mut row, comp_diff);
    }
    row
}
