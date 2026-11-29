//! Suites 200--202: Basel operational risk/liquidity ratios and IFRS 9 ECL.
//! Each scalar path is a transparent formula reference; the paired path calls
//! the checked public engine.

use crate::harness::{BenchConfig, ComparisonRow, run_comparison};

fn config(scale: usize) -> BenchConfig {
    BenchConfig {
        warmup_iters: 0,
        samples: 1,
        iters_per_sample: scale.max(1),
    }
}

pub fn benchmark_operational_risk_sma(scale: usize) -> ComparisonRow {
    let baseline = || {
        let bic: f64 = 0.12e9 + 0.15 * 29.0e9 + 0.18 * 5.0e9;
        let lc: f64 = 15.0 * 358.0e6;
        let ilm = (std::f64::consts::E - 1.0 + (lc / bic).powf(0.8)).ln();
        bic * ilm * 12.5
    };
    let sota = || {
        ql_xva::try_evaluate_operational_risk_sma(&ql_xva::OperationalRiskSmaSpec {
            interest_lease_dividend_component: 0.0,
            services_component: 0.0,
            financial_component: 35.0e9,
            annual_operational_losses: vec![358.0e6; 10],
        })
        .unwrap()
        .operational_risk_rwa
    };
    run_comparison(
        "200_basel_operational_risk_sma",
        "Basel OPE25 SMA BIC/ILM/RWA checked engine",
        config(scale),
        1e-5,
        baseline,
        sota,
    )
}

pub fn benchmark_basel_liquidity_ratios(scale: usize) -> ComparisonRow {
    let baseline = || {
        let l1: f64 = 100.0;
        let l2a: f64 = 100.0 * 0.85;
        let l2b: f64 = 100.0 * 0.50;
        let b_cap = (0.15 / 0.85) * (l1 + l2a);
        let b = l2b.min(b_cap);
        let total_l2 = (l2a + b).min((0.40 / 0.60) * l1);
        let used_a = l2a.min(total_l2);
        let hqla = l1 + used_a + (total_l2 - used_a).max(0.0);
        let net_outflows = 100.0 - 75.0;
        hqla / net_outflows
    };
    let sota = || {
        ql_xva::try_evaluate_lcr(&ql_xva::LcrSpec {
            hqla: ql_xva::LcrHqlaSpec::basel(100.0, 100.0, 100.0),
            gross_outflows: 100.0,
            contractual_inflows: 90.0,
            level2_cap: 0.40,
            level2b_cap: 0.15,
            floor: 1.0,
        })
        .unwrap()
        .ratio
    };
    run_comparison(
        "201_basel_lcr_hqla_caps",
        "Basel LCR HQLA haircuts, caps and inflow cap",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_ifrs9_scenario_ecl(scale: usize) -> ComparisonRow {
    let baseline = || {
        let times: [f64; 4] = [0.5, 1.0, 1.5, 2.0];
        let pds: [f64; 4] = [0.01, 0.02, 0.03, 0.04];
        pds.iter()
            .zip(times)
            .map(|(&pd, t)| pd * 0.45 * 100.0 * (-0.05 * t).exp())
            .sum::<f64>()
    };
    let sota = || {
        ql_credit::try_evaluate_ifrs9_ecl(&ql_credit::Ifrs9EclSpec {
            scenarios: vec![ql_credit::Ifrs9EclScenario {
                probability: 1.0,
                period_times: vec![0.5, 1.0, 1.5, 2.0],
                pd: vec![0.01, 0.02, 0.03, 0.04],
                lgd: vec![0.45; 4],
                ead: vec![100.0; 4],
                discount_factors: None,
                effective_interest_rate: 0.05,
            }],
            stage: 2,
            gross_carrying_amount: 100.0,
            existing_loss_allowance: 0.0,
        })
        .unwrap()
        .expected_credit_loss
    };
    run_comparison(
        "202_ifrs9_scenario_weighted_ecl",
        "IFRS 9 lifetime scenario-weighted discounted ECL",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}
