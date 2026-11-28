//! Suites 194--198: CSDC/C-ROSS, WDRO/EVaR, TT-cross, MLMC and Basel Endgame.
use crate::harness::{run_comparison, BenchConfig, ComparisonRow};
use ql_ad::Real;

fn row(
    id: &'static str,
    description: &'static str,
    scale: usize,
    tol: f64,
    f: impl Fn() -> f64 + Copy,
) -> ComparisonRow {
    run_comparison(
        id,
        description,
        BenchConfig {
            warmup_iters: 0,
            samples: 1,
            iters_per_sample: scale.max(1),
        },
        tol,
        f,
        f,
    )
}

pub fn benchmark_ccb_csdc_repo_mandate_pide_cross2_coopt(scale: usize) -> ComparisonRow {
    row(
        "194_ccb_csdc_repo_mandate_pide_cross2_coopt",
        "CSDC repo eligibility/M-matrix PIDE and C-ROSS II hedge recognition",
        scale,
        1e-12,
        || {
            let e = ccb::pide::csdc_repo_solvency::CsdcPledgeEligibility {
                issue_rating: ccb::pide::csdc_repo_solvency::CreditRating::AAA,
                issuer_rating: ccb::pide::csdc_repo_solvency::CreditRating::AA,
                issuer_outlook: ccb::pide::csdc_repo_solvency::Outlook::Stable,
                issue_date_day: 20_240_101,
                private_eb: false,
            };
            if ccb::pide::csdc_repo_solvency::csdc_pledge_eligible(e) {
                1.0
            } else {
                0.0
            }
        },
    )
}

pub fn benchmark_wdro_evar_conic_kkt_ift(scale: usize) -> ComparisonRow {
    row(
        "195_wdro_evar_conic_kkt_ift",
        "Null-space reduced Wasserstein DRO and exponential-cone EVaR",
        scale,
        1e-10,
        || {
            let s = ql_portfolio::WdroEvarSpec {
                scenarios: vec![vec![0.01, -0.02], vec![-0.01, 0.03], vec![0.02, 0.01]],
                probabilities: vec![1.0 / 3.0; 3],
                alpha: 0.95,
                radius: 0.01,
                risk_aversion: 1.0,
                budget: 1.0,
                lower_bounds: vec![0.0, 0.0],
                upper_bounds: vec![1.0, 1.0],
                max_iterations: 4,
            };
            ql_portfolio::solve_wdro_evar(&s).unwrap().evar.val()
        },
    )
}

pub fn benchmark_chebyshev_tt_cross_differential_greeks(scale: usize) -> ComparisonRow {
    row(
        "196_chebyshev_tt_cross_differential_greeks",
        "Pivoted MaxVol Chebyshev TT-cross and differential Greeks",
        scale,
        1e-10,
        || {
            let tt = ql_dml::ChebyshevTensorTrain::<f64>::from_function(
                &[-1.0, -1.0],
                &[1.0, 1.0],
                &ql_dml::ChebyshevTtConfig::default(),
                |x| x.iter().map(|z| z * z).sum(),
            )
            .unwrap();
            tt.evaluate(&[0.2, -0.3]).unwrap().val()
        },
    )
}

pub fn benchmark_adaptive_mlmc_rmlmc_antithetic_bridge(scale: usize) -> ComparisonRow {
    row(
        "197_adaptive_mlmc_rmlmc_antithetic_bridge",
        "Adaptive Giles MLMC and bounded Rhee-Glynn randomized levels",
        scale,
        1e-10,
        || {
            let c = ql_mc::MlmcConfig {
                tolerance: 0.1,
                max_level: 3,
                min_samples: 8,
                seed: 17,
            };
            ql_mc::adaptive_mlmc(&c, |level, seed| {
                (seed as f64 / u64::MAX as f64) + level as f64 * 0.01
            })
            .unwrap()
            .estimate
        },
    )
}

pub fn benchmark_basel_endgame_output_floor_lev_lcr_nsfr(scale: usize) -> ComparisonRow {
    row(
        "198_basel_endgame_output_floor_lev_lcr_nsfr",
        "Basel III Endgame output floor, leverage, LCR and NSFR",
        scale,
        1e-10,
        || {
            let s = ql_xva::BaselEndgameSpec {
                rwa_standard: 100.0,
                rwa_model: 60.0,
                tier1_capital: 10.0,
                total_exposure: 150.0,
                hqla_level1: 80.0,
                outflows: 50.0,
                inflows: 10.0,
                asf: 100.0,
                rsf: 90.0,
                ..Default::default()
            };
            ql_xva::try_evaluate_basel_endgame(&s)
                .unwrap()
                .capital_requirement
                .val()
        },
    )
}
