use std::hint::black_box;

use crate::harness::{
    ComparisonRow, batched_config, light_config, max_abs_diff, patch_row_parity, run_comparison,
    run_dual_fd_comparison, zero_sample_row,
};
use ql_ad::{Dual, Real};

pub fn benchmark_ccb_csdc_repo_mandate_pide_cross2_coopt(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 6]) -> [T; 4] {
        let c = T::from_f64;
        let hedge = ccb::pide::csdc_repo_solvency::CrossRossHedge {
            cb_equity_exposure: x[0],
            eb_equity_exposure: x[1],
            ic_exposure: x[2],
            im_exposure: c(12.0),
            etf_option_exposure: c(8.0),
            hedge_notional: x[3],
            hedge_maturity_months: 6,
            effectiveness: c(0.85),
        };
        let cr = ccb::pide::csdc_repo_solvency::evaluate_cross_ross_phase2(&hedge).unwrap();
        let pide = ccb::pide::csdc_repo_solvency::CsdcRepoPideSpec {
            grid: (0..8).map(|i| c(80.0 + i as f64 * 6.0)).collect(),
            dt: c(0.50),
            rate: x[4],
            loss_rate: x[5],
            loan_to_value: c(0.70),
            eligibility: ccb::pide::csdc_repo_solvency::CsdcPledgeEligibility {
                issue_rating: ccb::pide::csdc_repo_solvency::CreditRating::AAA,
                issuer_rating: ccb::pide::csdc_repo_solvency::CreditRating::AA,
                issuer_outlook: ccb::pide::csdc_repo_solvency::Outlook::Stable,
                issue_date_day: 20_240_101,
                private_eb: false,
            },
            initial: (0..8).map(|i| c(95.0 + i as f64 * 2.5)).collect(),
        };
        let pr = ccb::pide::csdc_repo_solvency::solve_csdc_repo_solvency(&pide).unwrap();
        [
            cr.total_market_capital,
            cr.recognized_hedge,
            pr.values[4],
            pr.conversion_ratio,
        ]
    }
    let x0 = [45.0, 25.0, 18.0, 30.0, 0.80, 0.15];
    let h = [1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5];
    run_dual_fd_comparison(
        "194_ccb_csdc_repo_mandate_pide_cross2_coopt",
        "Stationary repo grid and C-ROSS II gross capital scenario, 6-param central FD vs Dual<6> AD",
        batched_config(scale),
        1e-6,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<6>>,
    )
}

pub fn benchmark_wdro_evar_conic_kkt_ift(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_portfolio::WdroEvarSpec<T> {
        let c = T::from_f64;
        ql_portfolio::WdroEvarSpec {
            scenarios: vec![
                vec![c(-0.18), c(0.05), c(0.02)],
                vec![c(0.06), c(-0.22), c(0.04)],
                vec![c(0.04), c(0.03), c(-0.15)],
                vec![c(0.10), c(0.09), c(0.08)],
            ],
            probabilities: vec![c(0.20), c(0.25), c(0.25), c(0.30)],
            alpha: c(0.60),
            radius: c(0.02),
            risk_aversion: c(1.5),
            budget: T::one(),
            lower_bounds: vec![T::zero(); 3],
            upper_bounds: vec![T::one(); 3],
            max_iterations: 256,
        }
    }
    fn eval<T: Real>(spec: &mut ql_portfolio::WdroEvarSpec<T>, x: [T; 6]) -> [T; 5] {
        spec.alpha = x[0];
        spec.radius = x[1];
        spec.risk_aversion = x[2];
        spec.scenarios[0][0] = x[3];
        spec.scenarios[1][1] = x[4];
        spec.scenarios[2][2] = x[5];
        let r = ql_portfolio::solve_wdro_evar(spec).unwrap();
        assert!(
            r.duality_gap.val() < 1e-10,
            "WDRO-EVaR KKT IFT benchmark must converge (got duality_gap={})",
            r.duality_gap.val()
        );
        [
            r.evar,
            r.robust_mean,
            r.weights[0],
            r.weights[1],
            r.weights[2],
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<ql_ad::Dual<6>>();
    let x0 = [0.60, 0.02, 1.5, -0.18, -0.22, -0.15];
    let h = [1e-6; 6];
    run_dual_fd_comparison(
        "195_wdro_evar_conic_kkt_ift",
        "WDRO-EVaR conic KKT IFT 6-param central FD vs single-pass Dual<6> AD",
        light_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_chebyshev_tt_cross_differential_greeks(scale: usize) -> ComparisonRow {
    let id = "196_chebyshev_tt_cross_differential_greeks";
    let desc =
        "4D Chebyshev Tensor-Train full Hessian central FD vs single-pass analytical TT Greeks";
    let tol = 1e-5;
    let cfg = batched_config(scale);
    if cfg.samples == 0 || cfg.iters_per_sample == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let tt = ql_dml::ChebyshevTensorTrain::<f64>::from_function(
        &[-1.0, -1.0, -1.0, -1.0],
        &[1.0, 1.0, 1.0, 1.0],
        &ql_dml::ChebyshevTtConfig {
            degree: 7,
            max_rank: 6,
            ..Default::default()
        },
        |x| {
            x[0] * x[0]
                + 0.7 * x[1] * x[1]
                + 0.4 * x[0] * x[1]
                + 0.5 * x[2] * x[2]
                + 0.3 * x[1] * x[2]
                + 0.25 * x[3] * x[3]
                + 0.2 * x[0] * x[3]
        },
    )
    .unwrap();
    let x0 = [0.2, -0.3, 0.15, -0.25];
    let h = 1e-4;
    let eval_fd = |x: [f64; 4], step: f64| -> [f64; 15] {
        let v0 = tt.evaluate(&x).unwrap();
        let mut out = [0.0; 15];
        out[0] = v0;
        for i in 0..4 {
            let mut xp = x;
            let mut xm = x;
            xp[i] += step;
            xm[i] -= step;
            let fp = tt.evaluate(&xp).unwrap();
            let fm = tt.evaluate(&xm).unwrap();
            out[1 + 2 * i] = (fp - fm) / (2.0 * step);
            out[2 + 2 * i] = (fp - 2.0 * v0 + fm) / (step * step);
        }
        let mut idx = 9;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let (mut xpp, mut xpm, mut xmp, mut xmm) = (x, x, x, x);
                xpp[i] += step;
                xpp[j] += step;
                xpm[i] += step;
                xpm[j] -= step;
                xmp[i] -= step;
                xmp[j] += step;
                xmm[i] -= step;
                xmm[j] -= step;
                out[idx] = (tt.evaluate(&xpp).unwrap()
                    - tt.evaluate(&xpm).unwrap()
                    - tt.evaluate(&xmp).unwrap()
                    + tt.evaluate(&xmm).unwrap())
                    / (4.0 * step * step);
                idx += 1;
            }
        }
        out
    };
    let eval_tt = |x: [f64; 4]| -> [f64; 15] {
        let rep = tt.eval_value_delta_gamma_generic(&x).unwrap();
        let mut out = [0.0; 15];
        out[0] = rep.value;
        for i in 0..4 {
            out[1 + 2 * i] = rep.delta[i];
            out[2 + 2 * i] = rep.cross_gamma[i][i];
        }
        let mut idx = 9;
        for (i, row) in rep.cross_gamma.iter().enumerate().take(4) {
            for &gij in row.iter().take(4).skip(i + 1) {
                out[idx] = gij;
                idx += 1;
            }
        }
        out
    };
    let combine = |v: [f64; 15]| -> f64 {
        let mut sum = v[0];
        for i in 0..4 {
            sum += v[1 + 2 * i] + 0.1 * v[2 + 2 * i];
        }
        for &cross in &v[9..] {
            sum += 0.1 * cross;
        }
        sum
    };
    let mut fd_greeks = || combine(eval_fd(black_box(x0), black_box(h)));
    let mut tt_analytic = || combine(eval_tt(black_box(x0)));
    let mut row = run_comparison(id, desc, cfg, tol, &mut fd_greeks, &mut tt_analytic);

    // Componentwise parity across value, 4 deltas, 4 diagonal gammas, and 6 cross-gammas.
    let comp_diff = max_abs_diff(id, &eval_fd(x0, h), &eval_tt(x0));
    assert!(
        comp_diff <= tol,
        "benchmark {id} componentwise parity failed: comp_diff={comp_diff:.3e}, tol={tol:.3e}"
    );
    patch_row_parity(&mut row, comp_diff);
    row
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
    fn make_spec<T: Real>() -> ql_xva::BaselEndgameSpec<T> {
        let c = T::from_f64;
        ql_xva::BaselEndgameSpec {
            rwa_standard: c(100.0),
            rwa_model: c(60.0),
            tier1_capital: c(10.0),
            total_exposure: c(150.0),
            hqla_level1: c(80.0),
            hqla_level2a: c(12.0),
            hqla_level2b: c(5.0),
            outflows: c(50.0),
            inflows: c(10.0),
            asf: c(100.0),
            rsf: c(90.0),
            ..Default::default()
        }
    }
    fn eval<T: Real>(spec: &mut ql_xva::BaselEndgameSpec<T>, x: [T; 6]) -> [T; 5] {
        spec.rwa_standard = x[0];
        spec.tier1_capital = x[1];
        spec.total_exposure = x[2];
        spec.hqla_level1 = x[3];
        spec.outflows = x[4];
        spec.asf = x[5];
        let r = ql_xva::try_evaluate_basel_endgame(spec).unwrap();
        [
            r.capital_requirement,
            r.leverage_ratio,
            r.hqla,
            r.lcr,
            r.nsfr,
        ]
    }
    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [100.0, 10.0, 150.0, 80.0, 50.0, 100.0];
    let h = [1e-4; 6];
    run_dual_fd_comparison(
        "198_basel_endgame_output_floor_lev_lcr_nsfr",
        "Basel III Endgame Pillar-1 ratios 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}
