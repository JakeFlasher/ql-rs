//! Suites 194--198: CSDC/C-ROSS, WDRO/EVaR, TT-cross, MLMC and Basel Endgame.
use crate::harness::{ComparisonRow, run_single_sample_row as row};
use ql_ad::Real;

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
    fn evar<T: Real>(alpha: T) -> T {
        let c = T::from_f64;
        ql_portfolio::solve_wdro_evar(&ql_portfolio::WdroEvarSpec {
            scenarios: vec![
                vec![c(0.01), c(-0.02)],
                vec![c(-0.01), c(0.03)],
                vec![c(0.02), c(0.01)],
            ],
            probabilities: vec![c(0.2), c(0.3), c(0.5)],
            alpha,
            radius: c(0.01),
            risk_aversion: T::one(),
            budget: T::one(),
            lower_bounds: vec![T::zero(); 2],
            upper_bounds: vec![T::one(); 2],
            max_iterations: 4,
        })
        .unwrap()
        .evar
    }
    let h = 1e-5;
    crate::harness::run_single_sample_pair(
        "195_wdro_evar_conic_kkt_ift",
        "Weighted Wasserstein EVaR confidence sensitivity via centered differences and AD",
        scale,
        1e-10,
        || (evar(0.4 + h) - evar(0.4 - h)) / (2. * h),
        || evar(ql_ad::Dual::<1>::variable(0.4, 0)).d[0],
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
    use ql_mc::{BrownianBridge, MlmcConfig, PhiloxRng, randomized_mlmc, unbiased_rmlmc};
    let cfg = MlmcConfig {
        max_level: 5,
        min_samples: 128,
        seed: 17,
        ..Default::default()
    };
    let bridges: Vec<_> = (0..=cfg.max_level)
        .map(|l| {
            let n = 1_usize << l;
            BrownianBridge::new((1..=n).map(|i| i as f64 / n as f64).collect())
        })
        .collect();
    // Breadth-first bridge normals on a dyadic grid have the coarse path
    // as a prefix in normal space. Its fixings are the even fine fixings.
    let asian = |l: usize, seed, difference: bool| {
        let rng = PhiloxRng::new(seed);
        let n = 1_usize << l;
        let mut z = [0.; 32];
        for b in 0..n.div_ceil(4) {
            z[4 * b..4 * b + 4].copy_from_slice(&rng.normal4(0, b as u32));
        }
        let mut dw = [0.; 32];
        bridges[l].transform(&z, &mut dw);
        let mut w = 0.;
        let (mut fine, mut coarse) = ([0.; 2], [0.; 2]);
        for (i, &increment) in dw[..n].iter().enumerate() {
            w += increment;
            for (j, z) in [w, -w].into_iter().enumerate() {
                let s = (0.2 * z - 0.02 * (i + 1) as f64 / n as f64).exp();
                fine[j] += s;
                if difference && i % 2 == 1 {
                    coarse[j] += s;
                }
            }
        }
        let call = |s: [f64; 2], weight: f64| {
            let [a, b] = s.map(|x| (x * weight / n as f64 - 1_f64).max(0.));
            0.5 * (a + b)
        };
        call(fine, 1.) - call(coarse, 2.)
    };
    crate::harness::run_single_sample_pair(
        "197_adaptive_mlmc_rmlmc_antithetic_bridge",
        "Randomized MLMC Asian call with recomputed and shared antithetic bridges",
        scale,
        1e-10,
        || {
            unbiased_rmlmc(&cfg, |l, s| asian(l, s, false))
                .unwrap()
                .estimate
        },
        || {
            randomized_mlmc(&cfg, |l, s| asian(l, s, true))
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
