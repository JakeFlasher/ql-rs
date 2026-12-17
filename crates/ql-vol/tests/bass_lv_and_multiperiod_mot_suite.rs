use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_vol::{
    BassCalibrationConfig, BassLocalVolSurface, BassMarginalSlice, BassMotError, CliquetSpec,
    DiscreteMarginal, MultiPeriodMotPayoff, MultiPeriodMotSpec, black76_undiscounted,
    solve_multiperiod_mot_bounds, solve_multiperiod_mot_bounds_with_payoff,
};

/// Builds discrete symmetric binomial/multinomial-like marginals in strict convex order
/// with common mean `forward` (for 2- and 3-period MOT tests).
fn strict_convex_order_marginals_3p<T: Real>(
    forward: T,
    p_mid_shift: T,
) -> Vec<DiscreteMarginal<T>> {
    // All 3 marginals share exact mean = forward:
    // Period 1 (3 atoms): F * {0.90, 1.00, 1.10}, probs = {0.25, 0.50, 0.25}
    // Period 2 (5 atoms): F * {0.75, 0.88, 1.00, 1.12, 1.25}, symmetric with shiftable mass
    // Period 3 (5 atoms): F * {0.55, 0.80, 1.00, 1.20, 1.45}, wider spread
    let c = T::from_f64;
    let m1 = DiscreteMarginal {
        support: vec![forward * 0.90, forward, forward * 1.10],
        probabilities: vec![c(0.25), c(0.50), c(0.25)],
    };
    let p_wing2 = c(0.10) + p_mid_shift * 0.5;
    let p_inner2 = c(0.25);
    let p_center2 = c(0.30) - p_mid_shift;
    let m2 = DiscreteMarginal {
        support: vec![
            forward * 0.75,
            forward * 0.88,
            forward,
            forward * 1.12,
            forward * 1.25,
        ],
        probabilities: vec![p_wing2, p_inner2, p_center2, p_inner2, p_wing2],
    };
    let m3 = DiscreteMarginal {
        support: vec![
            forward * 0.55,
            forward * 0.80,
            forward,
            forward * 1.20,
            forward * 1.45,
        ],
        probabilities: vec![c(0.12), c(0.23), c(0.30), c(0.23), c(0.12)],
    };
    vec![m1, m2, m3]
}

fn check_all_path_hedges(
    marginals: &[DiscreteMarginal<f64>],
    payoff: &dyn Fn(&[f64]) -> f64,
    lower_hedge: &ql_vol::MultiPeriodMotDualHedge<f64>,
    upper_hedge: &ql_vol::MultiPeriodMotDualHedge<f64>,
    tol: f64,
) {
    let m = marginals.len();
    let dims: Vec<usize> = marginals.iter().map(|d| d.support.len()).collect();
    let mut idx = vec![0usize; m];
    loop {
        let spots: Vec<f64> = (0..m).map(|t| marginals[t].support[idx[t]]).collect();
        let phi = payoff(&spots);
        let lo = lower_hedge.evaluate_path(marginals, &idx);
        let hi = upper_hedge.evaluate_path(marginals, &idx);
        assert!(
            lo <= phi + tol,
            "sub-replication violated at path {idx:?}: lo={lo} > phi={phi}"
        );
        assert!(
            hi + tol >= phi,
            "super-replication violated at path {idx:?}: hi={hi} < phi={phi}"
        );
        // Increment multi-index.
        let mut pos = m;
        while pos > 0 {
            pos -= 1;
            idx[pos] += 1;
            if idx[pos] < dims[pos] {
                break;
            }
            idx[pos] = 0;
            if pos == 0 {
                return;
            }
        }
    }
}

#[test]
fn bass_lv_flat_vol_exact_recovery_and_forward_start() {
    let forward = 100.0;
    let sigma = 0.25;
    // Include both T_{k-1} <= dt_k (0.25 <= 0.25, 0.5 <= 0.5) and T_{k-1} > dt_k (1.0 > 0.25).
    let slices = vec![
        BassMarginalSlice::FlatVol {
            expiry: 0.25,
            vol: sigma,
        },
        BassMarginalSlice::FlatVol {
            expiry: 0.50,
            vol: sigma,
        },
        BassMarginalSlice::FlatVol {
            expiry: 1.00,
            vol: sigma,
        },
        BassMarginalSlice::FlatVol {
            expiry: 1.25,
            vol: sigma,
        },
    ];
    let surf = BassLocalVolSurface::calibrate(forward, &slices, &BassCalibrationConfig::default())
        .expect("flat-vol Bass calibration should succeed");

    for diag in surf.diagnostics() {
        assert!(
            diag.fixed_point_residual < 1e-11,
            "residual too large: {diag:?}"
        );
        assert!(
            diag.max_call_repricing_error < 1e-8,
            "flat-vol call repricing error too large: {diag:?}"
        );
        assert!(
            diag.max_martingale_error < 1e-10,
            "flat-vol martingale error too large: {diag:?}"
        );
    }

    // Check sigma_Bass(t, S) == sigma across all intervals and spot moneyness levels.
    for &t in &[0.10, 0.25, 0.37, 0.50, 0.75, 1.00, 1.12, 1.25] {
        for &spot in &[65.0, 80.0, 100.0, 120.0, 145.0] {
            let lv = surf.local_vol(t, spot).unwrap();
            assert!(
                (lv - sigma).abs() < 1e-8,
                "flat-vol recovery failed at t={t}, S={spot}: lv={lv}, expected={sigma}"
            );
        }
    }

    // Check forward-start call against closed-form Black-76 formula across adjacent slices.
    for (s_idx, e_idx, dt) in [(0, 1, 0.25), (1, 2, 0.50), (2, 3, 0.25)] {
        for &kappa in &[0.90, 1.00, 1.10] {
            let bass_fs = surf.price_forward_start_call(s_idx, e_idx, kappa).unwrap();
            let bs_fs = black76_undiscounted(1.0, kappa, sigma, dt, true);
            assert!(
                (bass_fs - bs_fs).abs() < 1e-7,
                "forward-start mismatch [{s_idx}->{e_idx}] k={kappa}: bass={bass_fs}, bs={bs_fs}"
            );
        }
    }
}

#[test]
fn bass_lv_multi_slice_skewed_essvi_repricing_martingale_and_cliquet() {
    let forward = 100.0;
    // 3 strictly increasing arbitrage-free negatively skewed eSSVI smiles in strict convex order.
    let slices = vec![
        BassMarginalSlice::Essvi {
            expiry: 0.25,
            theta: 0.015,
            rho: -0.45,
            psi: 0.14,
        },
        BassMarginalSlice::Essvi {
            expiry: 0.75,
            theta: 0.048,
            rho: -0.40,
            psi: 0.24,
        },
        BassMarginalSlice::Essvi {
            expiry: 1.50,
            theta: 0.105,
            rho: -0.35,
            psi: 0.34,
        },
    ];
    let surf = BassLocalVolSurface::calibrate(forward, &slices, &BassCalibrationConfig::default())
        .expect("3-slice skewed eSSVI Bass calibration should succeed");

    for (k, diag) in surf.diagnostics().iter().enumerate() {
        assert!(
            diag.fixed_point_residual < 1e-10,
            "slice {k} residual: {}",
            diag.fixed_point_residual
        );
        assert!(
            diag.max_call_repricing_error < 1e-3,
            "slice {k} call repricing error too high: {}",
            diag.max_call_repricing_error
        );
        assert!(
            diag.max_martingale_error < 1e-10,
            "slice {k} martingale error too high: {}",
            diag.max_martingale_error
        );
    }

    // Direct martingale conditional expectation check across slices and spot levels.
    for k in 1..slices.len() {
        for &s_prev in &[75.0, 90.0, 100.0, 115.0, 130.0] {
            let cond = surf.martingale_conditional_mean(k, s_prev).unwrap();
            assert!(
                (cond - s_prev).abs() < 1e-10,
                "martingale property failed slice {k} s={s_prev}: cond={cond}"
            );
        }
    }

    // Negative equity skew should produce downward-sloping local vol near ATM.
    let lv_low = surf.local_vol(0.50, 85.0).unwrap();
    let lv_atm = surf.local_vol(0.50, 100.0).unwrap();
    let lv_high = surf.local_vol(0.50, 115.0).unwrap();
    assert!(
        lv_low > lv_atm && lv_atm > lv_high && lv_high > 0.0,
        "expected negative local-vol skew: low={lv_low}, atm={lv_atm}, high={lv_high}"
    );

    // Forward-start quadrature vs exact Bass Monte Carlo consistency.
    let fs_quad = surf.price_forward_start_call(0, 1, 1.0).unwrap();
    let fs_mc = surf
        .price_payoff_mc(|p| (p[1] / p[0] - 1.0).max(0.0), 40_000, 1337)
        .unwrap();
    assert!(
        (fs_quad - fs_mc.price).abs() < 4.0 * fs_mc.std_error + 1e-4,
        "forward-start quad={fs_quad} vs mc={} ± {}",
        fs_mc.price,
        fs_mc.std_error
    );

    // Capped/floored cliquet pricing via exact Bass MC lies cleanly inside global bounds.
    let cliquet = CliquetSpec {
        local_floor: -0.05,
        local_cap: 0.08,
        global_floor: 0.0,
        global_cap: 0.18,
    };
    let cli_res = surf.price_cliquet_mc(&cliquet, 20_000, 4242).unwrap();
    assert!(
        cli_res.price > 0.0 && cli_res.price < cliquet.global_cap && cli_res.std_error < 2e-3,
        "cliquet result out of expected range: {cli_res:?}"
    );
}

#[test]
fn bass_lv_call_and_iv_strips_and_arbitrage_rejection() {
    let forward = 100.0;
    let strikes = vec![65.0, 75.0, 85.0, 92.5, 100.0, 107.5, 115.0, 125.0, 140.0];
    let iv1 = vec![0.25, 0.23, 0.21, 0.20, 0.19, 0.184, 0.180, 0.182, 0.188];
    let iv2 = vec![0.27, 0.25, 0.23, 0.22, 0.21, 0.204, 0.200, 0.202, 0.208];
    let c1: Vec<f64> = strikes
        .iter()
        .zip(&iv1)
        .map(|(&k, &v)| black76_undiscounted(forward, k, v, 0.5, true))
        .collect();
    let c2: Vec<f64> = strikes
        .iter()
        .zip(&iv2)
        .map(|(&k, &v)| black76_undiscounted(forward, k, v, 1.0, true))
        .collect();

    let surf = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::ImpliedVolStrip {
                expiry: 0.5,
                strikes: strikes.clone(),
                implied_vols: iv1,
            },
            BassMarginalSlice::CallPriceStrip {
                expiry: 1.0,
                strikes: strikes.clone(),
                call_prices: c2.clone(),
            },
        ],
        &BassCalibrationConfig {
            grid_size: 45,
            ..BassCalibrationConfig::default()
        },
    )
    .expect("arbitrage-free strips should calibrate cleanly");

    for (j, &k) in strikes.iter().enumerate() {
        let m0 = surf.marginal_call_price(0, k).unwrap();
        let m1 = surf.marginal_call_price(1, k).unwrap();
        assert!(
            (m0 - c1[j]).abs() < 2e-2,
            "strip 0 call mismatch at K={k}: model={m0}, target={}",
            c1[j]
        );
        assert!(
            (m1 - c2[j]).abs() < 2e-2,
            "strip 1 call mismatch at K={k}: model={m1}, target={}",
            c2[j]
        );
    }

    // 1) Convex-order violation in FlatVol (decreasing total variance).
    let bad_cx = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::FlatVol {
                expiry: 0.5,
                vol: 0.35,
            },
            BassMarginalSlice::FlatVol {
                expiry: 1.0,
                vol: 0.20,
            },
        ],
        &BassCalibrationConfig::default(),
    );
    assert_eq!(bad_cx.unwrap_err(), BassMotError::ConvexOrderViolation);

    // 2) Convex-order violation in CallPriceStrip (calendar crossing at ATM).
    let mut bad_c2 = c2.clone();
    bad_c2[4] = c1[4] - 0.5;
    let bad_strip_cx = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::CallPriceStrip {
                expiry: 0.5,
                strikes: strikes.clone(),
                call_prices: c1.clone(),
            },
            BassMarginalSlice::CallPriceStrip {
                expiry: 1.0,
                strikes: strikes.clone(),
                call_prices: bad_c2,
            },
        ],
        &BassCalibrationConfig::default(),
    );
    assert!(matches!(
        bad_strip_cx.unwrap_err(),
        BassMotError::ConvexOrderViolation | BassMotError::StaticArbitrageViolation
    ));

    // 3) Butterfly violation in CallPriceStrip (non-convex call prices).
    let mut bad_bfly = c1.clone();
    bad_bfly[4] = 0.5 * (c1[3] + c1[5]) + 0.5;
    let err_bfly = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::CallPriceStrip {
                expiry: 0.5,
                strikes: strikes.clone(),
                call_prices: bad_bfly,
            },
            BassMarginalSlice::CallPriceStrip {
                expiry: 1.0,
                strikes,
                call_prices: c2,
            },
        ],
        &BassCalibrationConfig::default(),
    );
    assert_eq!(
        err_bfly.unwrap_err(),
        BassMotError::StaticArbitrageViolation
    );
}

#[test]
fn multiperiod_mot_2p_and_3p_all_payoffs_lp_certification_and_eps_convergence() {
    let forward = 100.0;
    let marginals_3p = strict_convex_order_marginals_3p(forward, 0.0);
    let marginals_2p = marginals_3p[0..2].to_vec();

    // Test all four built-in payoffs on M = 3 (and ForwardStart on M = 2).
    type PayoffCase<'a> = (&'a str, MultiPeriodMotPayoff<f64>, fn(&[f64]) -> f64);
    let payoffs_3p: Vec<PayoffCase<'_>> = vec![
        (
            "ForwardStartCall(0->2)",
            MultiPeriodMotPayoff::ForwardStartCall {
                start_period: 0,
                end_period: 2,
                rel_strike: 1.02,
            },
            |p| (p[2] / p[0] - 1.02).max(0.0),
        ),
        (
            "CliquetCapped",
            MultiPeriodMotPayoff::CliquetCapped {
                local_floor: -0.08,
                local_cap: 0.12,
                global_floor: 0.0,
                global_cap: 0.20,
            },
            |p| {
                let r0 = (p[0] / 100.0 - 1.0).clamp(-0.08, 0.12);
                let r1 = (p[1] / p[0] - 1.0).clamp(-0.08, 0.12);
                let r2 = (p[2] / p[1] - 1.0).clamp(-0.08, 0.12);
                (r0 + r1 + r2).clamp(0.0, 0.20)
            },
        ),
        (
            "DiscreteLookbackCall",
            MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 105.0 },
            |p| (p[0].max(p[1]).max(p[2]) - 105.0).max(0.0),
        ),
        (
            "ArithmeticAsianCall",
            MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 102.0 },
            |p| ((p[0] + p[1] + p[2]) / 3.0 - 102.0).max(0.0),
        ),
    ];

    for (label, payoff_enum, payoff_fn) in &payoffs_3p {
        let spec = MultiPeriodMotSpec {
            marginals: marginals_3p.clone(),
            epsilon: 0.02,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        };
        let rep = solve_multiperiod_mot_bounds(&spec, payoff_enum)
            .unwrap_or_else(|e| panic!("3-period MOT failed for {label}: {e:?}"));
        let lp = rep.lp_certification.as_ref().expect("LP cert requested");

        assert!(rep.max_marginal_error < 1e-9, "{label} entropic marg err");
        assert!(rep.max_martingale_error < 1e-8, "{label} entropic mart err");
        assert!(lp.lower_duality_gap < 1e-8, "{label} LP lower duality gap");
        assert!(lp.upper_duality_gap < 1e-8, "{label} LP upper duality gap");
        assert!(lp.max_marginal_error < 1e-9, "{label} LP marg err");
        assert!(lp.max_martingale_error < 1e-8, "{label} LP mart err");
        assert!(
            lp.max_sub_replication_violation < 1e-8,
            "{label} LP sub-rep viol: {}",
            lp.max_sub_replication_violation
        );
        assert!(
            lp.max_super_replication_violation < 1e-8,
            "{label} LP sup-rep viol: {}",
            lp.max_super_replication_violation
        );

        // Exact conservative sandwich: entropic_lower <= exact_lower <= exact_upper <= entropic_upper.
        assert!(
            rep.entropic_lower_bound <= lp.exact_lower_bound + 1e-8
                && lp.exact_lower_bound <= rep.lower_primal_expectation + 1e-8
                && rep.lower_primal_expectation <= rep.upper_primal_expectation + 1e-8
                && rep.upper_primal_expectation <= lp.exact_upper_bound + 1e-8
                && lp.exact_upper_bound <= rep.entropic_upper_bound + 1e-8,
            "{label} sandwich failed: ent_lo={} lp_lo={} prim_lo={} prim_up={} lp_up={} ent_up={}",
            rep.entropic_lower_bound,
            lp.exact_lower_bound,
            rep.lower_primal_expectation,
            rep.upper_primal_expectation,
            lp.exact_upper_bound,
            rep.entropic_upper_bound,
        );

        // Pointwise static+dynamic hedge inequalities on EVERY path for both LP and entropic hedges.
        check_all_path_hedges(
            &marginals_3p,
            payoff_fn,
            &lp.lower_hedge,
            &lp.upper_hedge,
            1e-7,
        );
        check_all_path_hedges(
            &marginals_3p,
            payoff_fn,
            &rep.lower_hedge,
            &rep.upper_hedge,
            1e-7,
        );
    }

    // Custom path-dependent payoff closure on M = 2 (log-return variance spread).
    let custom_rep = solve_multiperiod_mot_bounds_with_payoff(
        &MultiPeriodMotSpec {
            marginals: marginals_2p.clone(),
            epsilon: 0.01,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        |p| (p[1] - p[0]).abs(),
    )
    .expect("custom payoff 2-period MOT should succeed");
    let custom_lp = custom_rep.lp_certification.as_ref().unwrap();
    assert!(custom_rep.entropic_lower_bound <= custom_lp.exact_lower_bound + 1e-8);
    assert!(custom_lp.exact_upper_bound <= custom_rep.entropic_upper_bound + 1e-8);
    check_all_path_hedges(
        &marginals_2p,
        &|p| (p[1] - p[0]).abs(),
        &custom_lp.lower_hedge,
        &custom_lp.upper_hedge,
        1e-7,
    );

    // Entropic convergence as epsilon -> 0 monotonically tightens to exact LP bounds on M = 3.
    let eps_grid = [0.5, 0.1, 0.02, 0.005];
    let mut prev_lo = f64::NEG_INFINITY;
    let mut prev_up = f64::INFINITY;
    let mut lp_lo = 0.0;
    let mut lp_up = 0.0;
    for &eps in &eps_grid {
        let rep = solve_multiperiod_mot_bounds(
            &MultiPeriodMotSpec {
                marginals: marginals_3p.clone(),
                epsilon: eps,
                max_iterations: 250,
                tolerance: 1e-11,
                certify_lp: true,
            },
            &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 100.0 },
        )
        .unwrap();
        let lp = rep.lp_certification.as_ref().unwrap();
        lp_lo = lp.exact_lower_bound;
        lp_up = lp.exact_upper_bound;
        assert!(
            rep.entropic_lower_bound > prev_lo && rep.entropic_upper_bound < prev_up,
            "bounds should tighten monotonically with smaller eps={eps}"
        );
        prev_lo = rep.entropic_lower_bound;
        prev_up = rep.entropic_upper_bound;
    }
    assert!((lp_lo - prev_lo).abs() < 0.05 && (prev_up - lp_up).abs() < 0.05);
}

#[test]
fn bass_lv_prices_bracketed_inside_exact_mot_bounds() {
    // Calibrate a 3-slice skewed Bass LV model and build matched-mean discrete marginals
    // via Gauss-Hermite quantization of the exact Bass marginals; verify that Bass LV
    // forward-start, cliquet, lookback, and Asian prices lie inside [exact_lower, exact_upper].
    let forward = 100.0;
    let slices = vec![
        BassMarginalSlice::FlatVol {
            expiry: 0.25,
            vol: 0.20,
        },
        BassMarginalSlice::FlatVol {
            expiry: 0.75,
            vol: 0.22,
        },
        BassMarginalSlice::FlatVol {
            expiry: 1.50,
            vol: 0.25,
        },
    ];
    let surf = BassLocalVolSurface::calibrate(forward, &slices, &BassCalibrationConfig::default())
        .unwrap();

    // 7-point Gauss-Hermite discretization of each lognormal marginal matches exact mean F
    // and preserves strict convex order across T_1 < T_2 < T_3.
    let gh = ql_math::probabilist_gauss_hermite(7).unwrap();
    let discrete_marginals: Vec<DiscreteMarginal<f64>> = [(0.25, 0.20), (0.75, 0.22), (1.50, 0.25)]
        .iter()
        .map(|&(t, v)| {
            let s = v * t.sqrt();
            let raw: Vec<f64> = gh
                .nodes()
                .iter()
                .map(|&z| forward * (-0.5 * s * s + s * z).exp())
                .collect();
            let mean: f64 = raw.iter().zip(gh.weights()).map(|(x, w)| x * w).sum();
            let support: Vec<f64> = raw.iter().map(|&x| x * (forward / mean)).collect();
            DiscreteMarginal {
                support,
                probabilities: gh.weights().to_vec(),
            }
        })
        .collect();

    // 1) Forward-start call (period 1 -> period 2)
    let fs_bass = surf.price_forward_start_call(1, 2, 1.0).unwrap();
    let fs_mot = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: discrete_marginals.clone(),
            epsilon: 0.005,
            max_iterations: 200,
            tolerance: 1e-10,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::ForwardStartCall {
            start_period: 1,
            end_period: 2,
            rel_strike: 1.0,
        },
    )
    .unwrap();
    let fs_lp = fs_mot.lp_certification.unwrap();
    assert!(
        fs_bass > fs_lp.exact_lower_bound && fs_bass < fs_lp.exact_upper_bound,
        "Bass forward-start {fs_bass} not bracketed in [{}, {}]",
        fs_lp.exact_lower_bound,
        fs_lp.exact_upper_bound
    );

    // 2) Capped cliquet across all 3 dates
    let cliquet = CliquetSpec {
        local_floor: -0.10,
        local_cap: 0.15,
        global_floor: 0.0,
        global_cap: 0.25,
    };
    let cli_bass = surf.price_cliquet_mc(&cliquet, 30_000, 999).unwrap().price;
    let cli_mot = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: discrete_marginals.clone(),
            epsilon: 0.005,
            max_iterations: 200,
            tolerance: 1e-10,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::CliquetCapped {
            local_floor: cliquet.local_floor,
            local_cap: cliquet.local_cap,
            global_floor: cliquet.global_floor,
            global_cap: cliquet.global_cap,
        },
    )
    .unwrap();
    let cli_lp = cli_mot.lp_certification.unwrap();
    assert!(
        cli_bass > cli_lp.exact_lower_bound && cli_bass < cli_lp.exact_upper_bound,
        "Bass cliquet {cli_bass} not bracketed in [{}, {}]",
        cli_lp.exact_lower_bound,
        cli_lp.exact_upper_bound
    );

    // 3) Discrete lookback call across all 3 dates
    let lb_bass = surf
        .price_payoff_mc(|p| (p[0].max(p[1]).max(p[2]) - 105.0).max(0.0), 30_000, 777)
        .unwrap()
        .price;
    let lb_mot = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: discrete_marginals.clone(),
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-10,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 105.0 },
    )
    .unwrap();
    let lb_lp = lb_mot.lp_certification.unwrap();
    assert!(
        lb_bass > lb_lp.exact_lower_bound && lb_bass < lb_lp.exact_upper_bound,
        "Bass lookback {lb_bass} not bracketed in [{}, {}]",
        lb_lp.exact_lower_bound,
        lb_lp.exact_upper_bound
    );

    // 4) Arithmetic Asian call across all 3 dates
    let asian_bass = surf
        .price_payoff_mc(
            |p| ((p[0] + p[1] + p[2]) / 3.0 - 100.0).max(0.0),
            30_000,
            555,
        )
        .unwrap()
        .price;
    let asian_mot = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: discrete_marginals,
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-10,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 100.0 },
    )
    .unwrap();
    let asian_lp = asian_mot.lp_certification.unwrap();
    assert!(
        asian_bass > asian_lp.exact_lower_bound && asian_bass < asian_lp.exact_upper_bound,
        "Bass Asian {asian_bass} not bracketed in [{}, {}]",
        asian_lp.exact_lower_bound,
        asian_lp.exact_upper_bound
    );
}

#[test]
fn multiperiod_mot_shared_grid_contacts_and_infeasible_rejection() {
    // Shared 3-point grid where outer endpoints touch (weak convex order with endpoint contacts).
    let m1 = DiscreteMarginal {
        support: vec![80.0, 100.0, 120.0],
        probabilities: vec![0.15, 0.70, 0.15],
    };
    let m2 = DiscreteMarginal {
        support: vec![80.0, 100.0, 120.0],
        probabilities: vec![0.30, 0.40, 0.30],
    };
    let rep = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: vec![m1.clone(), m2.clone()],
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::ForwardStartCall {
            start_period: 0,
            end_period: 1,
            rel_strike: 1.0,
        },
    )
    .expect("shared-grid weak convex order MOT should succeed");
    let lp = rep.lp_certification.unwrap();
    assert!(rep.entropic_lower_bound <= lp.exact_lower_bound + 1e-8);
    assert!(lp.exact_upper_bound <= rep.entropic_upper_bound + 1e-8);

    // Reversed order violates convex order and must be rejected.
    let bad = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: vec![m2, m1],
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 100.0 },
    );
    assert_eq!(bad.unwrap_err(), BassMotError::ConvexOrderViolation);
}

#[test]
fn bass_lv_ift_ad_parity_dual_dual2_and_tapevar() {
    fn eval_bass<T: Real>(theta2: T, rho2: T) -> [T; 3] {
        let c = T::from_f64;
        let slices = vec![
            BassMarginalSlice::Essvi {
                expiry: c(0.5),
                theta: c(0.03),
                rho: c(-0.35),
                psi: c(0.18),
            },
            BassMarginalSlice::Essvi {
                expiry: c(1.0),
                theta: theta2,
                rho: rho2,
                psi: c(0.28),
            },
        ];
        let cfg = BassCalibrationConfig {
            grid_size: 21,
            z_max: 4.2,
            quad_order: 25,
            ..BassCalibrationConfig::default()
        };
        let surf = BassLocalVolSurface::calibrate(c(100.0), &slices, &cfg).unwrap();
        let lv = surf.local_vol(c(0.75), c(95.0)).unwrap();
        let call = surf.marginal_call_price(1, c(105.0)).unwrap();
        let fs = surf.price_forward_start_call(0, 1, c(1.02)).unwrap();
        [lv, call, fs]
    }

    let th0 = 0.075;
    let rh0 = -0.30;
    let h1 = 1e-5;
    let h2 = 5e-4;
    let base = eval_bass(th0, rh0);
    let up_th = eval_bass(th0 + h1, rh0);
    let dn_th = eval_bass(th0 - h1, rh0);
    let up_rh = eval_bass(th0, rh0 + h1);
    let dn_rh = eval_bass(th0, rh0 - h1);
    let up_th2 = eval_bass(th0 + h2, rh0);
    let dn_th2 = eval_bass(th0 - h2, rh0);
    let up_rh2 = eval_bass(th0, rh0 + h2);
    let dn_rh2 = eval_bass(th0, rh0 - h2);
    let pp = eval_bass(th0 + h2, rh0 + h2);
    let pm = eval_bass(th0 + h2, rh0 - h2);
    let mp = eval_bass(th0 - h2, rh0 + h2);
    let mm = eval_bass(th0 - h2, rh0 - h2);

    // 1) Forward Dual<2> (and micro-step FD of exact Dual<2> first derivatives to verify
    //    local Dual2 curvature without straddling C^1 PCHIP knots)
    let h_d1 = 1e-6;
    let d_out = eval_bass(Dual::<2>::variable(th0, 0), Dual::<2>::variable(rh0, 1));
    let d_th_up = eval_bass(
        Dual::<2>::variable(th0 + h_d1, 0),
        Dual::<2>::variable(rh0, 1),
    );
    let d_th_dn = eval_bass(
        Dual::<2>::variable(th0 - h_d1, 0),
        Dual::<2>::variable(rh0, 1),
    );
    let d_rh_up = eval_bass(
        Dual::<2>::variable(th0, 0),
        Dual::<2>::variable(rh0 + h_d1, 1),
    );
    let d_rh_dn = eval_bass(
        Dual::<2>::variable(th0, 0),
        Dual::<2>::variable(rh0 - h_d1, 1),
    );
    // 2) Second-order Dual2<2>
    let d2_out = eval_bass(Dual2::<2>::variable(th0, 0), Dual2::<2>::variable(rh0, 1));

    for i in 0..3 {
        let fd_th = (up_th[i] - dn_th[i]) / (2.0 * h1);
        let fd_rh = (up_rh[i] - dn_rh[i]) / (2.0 * h1);
        let d1fd_thth = (d_th_up[i].d[0] - d_th_dn[i].d[0]) / (2.0 * h_d1);
        let d1fd_rhrh = (d_rh_up[i].d[1] - d_rh_dn[i].d[1]) / (2.0 * h_d1);
        let d1fd_thrh = (d_rh_up[i].d[0] - d_rh_dn[i].d[0]) / (2.0 * h_d1);

        assert!(
            (d_out[i].d[0] - fd_th).abs() < 1e-6 * (1.0 + fd_th.abs()),
            "Bass Dual d/dtheta[{i}]: ad={}, fd={fd_th}",
            d_out[i].d[0]
        );
        assert!(
            (d_out[i].d[1] - fd_rh).abs() < 1e-6 * (1.0 + fd_rh.abs()),
            "Bass Dual d/drho[{i}]: ad={}, fd={fd_rh}",
            d_out[i].d[1]
        );
        assert!(
            (d2_out[i].d1[0] - fd_th).abs() < 1e-6 * (1.0 + fd_th.abs()),
            "Bass Dual2 d1/dtheta[{i}]: ad={}, fd={fd_th}",
            d2_out[i].d1[0]
        );
        assert!(
            (d2_out[i].d2[0][0] - d1fd_thth).abs() < 1e-5 * (1.0 + d1fd_thth.abs()),
            "Bass Dual2 d2/dtheta2[{i}]: ad={}, d1fd={d1fd_thth}",
            d2_out[i].d2[0][0]
        );
        assert!(
            (d2_out[i].d2[1][1] - d1fd_rhrh).abs() < 1e-5 * (1.0 + d1fd_rhrh.abs()),
            "Bass Dual2 d2/drho2[{i}]: ad={}, d1fd={d1fd_rhrh}",
            d2_out[i].d2[1][1]
        );
        assert!(
            (d2_out[i].d2[0][1] - d1fd_thrh).abs() < 1e-5 * (1.0 + d1fd_thrh.abs()),
            "Bass Dual2 d2/dtheta_drho[{i}]: ad={}, d1fd={d1fd_thrh}",
            d2_out[i].d2[0][1]
        );
        // Also cross-check primal 2nd-order central FD on local_vol & marginal_call_price.
        if i < 2 {
            let fd_thth = (up_th2[i] - 2.0 * base[i] + dn_th2[i]) / (h2 * h2);
            let fd_rhrh = (up_rh2[i] - 2.0 * base[i] + dn_rh2[i]) / (h2 * h2);
            let fd_thrh = (pp[i] - pm[i] - mp[i] + mm[i]) / (4.0 * h2 * h2);
            assert!((d2_out[i].d2[0][0] - fd_thth).abs() < 2e-4 * (1.0 + fd_thth.abs()));
            assert!((d2_out[i].d2[1][1] - fd_rhrh).abs() < 2e-4 * (1.0 + fd_rhrh.abs()));
            assert!((d2_out[i].d2[0][1] - fd_thrh).abs() < 2e-4 * (1.0 + fd_thrh.abs()));
        }
    }

    // 3) Reverse-mode TapeVar adjoints
    let _guard = TapeScope::guard_with_capacity(131_072);
    let v_th = TapeScope::with_active(|t| t.input(th0));
    let v_rh = TapeScope::with_active(|t| t.input(rh0));
    let t_out = eval_bass(v_th, v_rh);
    for i in 0..3 {
        let adj = TapeScope::gradient_from(t_out[i]);
        let g_th = adj.gradient(v_th);
        let g_rh = adj.gradient(v_rh);
        assert!(
            (g_th - d_out[i].d[0]).abs() < 1e-9 * (1.0 + d_out[i].d[0].abs()),
            "Bass TapeVar d/dtheta[{i}]: tape={g_th}, dual={}",
            d_out[i].d[0]
        );
        assert!(
            (g_rh - d_out[i].d[1]).abs() < 1e-9 * (1.0 + d_out[i].d[1].abs()),
            "Bass TapeVar d/drho[{i}]: tape={g_rh}, dual={}",
            d_out[i].d[1]
        );
    }
}

#[test]
fn multiperiod_mot_ift_ad_parity_dual_dual2_and_tapevar() {
    fn eval_mot<T: Real>(strike: T, p_shift: T, eps: T) -> [T; 4] {
        let marginals = strict_convex_order_marginals_3p(T::from_f64(100.0), p_shift);
        let spec = MultiPeriodMotSpec {
            marginals,
            epsilon: eps,
            max_iterations: 200,
            tolerance: 1e-12,
            certify_lp: false,
        };
        let rep = solve_multiperiod_mot_bounds(
            &spec,
            &MultiPeriodMotPayoff::ArithmeticAsianCall { strike },
        )
        .unwrap();
        [
            rep.entropic_lower_bound,
            rep.entropic_upper_bound,
            rep.lower_primal_expectation,
            rep.upper_primal_expectation,
        ]
    }

    let k0 = 101.0;
    let ps0 = 0.0;
    let e0 = 0.15;
    let h_k = 1e-4;
    let h_p = 1e-5;
    let h_e = 1e-5;
    let h2_k = 2e-3;
    let h2_p = 5e-4;
    let h2_e = 5e-4;

    let base = eval_mot(k0, ps0, e0);
    let up_k = eval_mot(k0 + h_k, ps0, e0);
    let dn_k = eval_mot(k0 - h_k, ps0, e0);
    let up_p = eval_mot(k0, ps0 + h_p, e0);
    let dn_p = eval_mot(k0, ps0 - h_p, e0);
    let up_e = eval_mot(k0, ps0, e0 + h_e);
    let dn_e = eval_mot(k0, ps0, e0 - h_e);
    let up_k2 = eval_mot(k0 + h2_k, ps0, e0);
    let dn_k2 = eval_mot(k0 - h2_k, ps0, e0);
    let up_p2 = eval_mot(k0, ps0 + h2_p, e0);
    let dn_p2 = eval_mot(k0, ps0 - h2_p, e0);
    let up_e2 = eval_mot(k0, ps0, e0 + h2_e);
    let dn_e2 = eval_mot(k0, ps0, e0 - h2_e);
    let kp_pp = eval_mot(k0 + h2_k, ps0 + h2_p, e0);
    let kp_pm = eval_mot(k0 + h2_k, ps0 - h2_p, e0);
    let kp_mp = eval_mot(k0 - h2_k, ps0 + h2_p, e0);
    let kp_mm = eval_mot(k0 - h2_k, ps0 - h2_p, e0);

    // 1) Forward Dual<3>
    let d_out = eval_mot(
        Dual::<3>::variable(k0, 0),
        Dual::<3>::variable(ps0, 1),
        Dual::<3>::variable(e0, 2),
    );
    // 2) Second-order Dual2<3>
    let d2_out = eval_mot(
        Dual2::<3>::variable(k0, 0),
        Dual2::<3>::variable(ps0, 1),
        Dual2::<3>::variable(e0, 2),
    );

    for i in 0..4 {
        let fd_k = (up_k[i] - dn_k[i]) / (2.0 * h_k);
        let fd_p = (up_p[i] - dn_p[i]) / (2.0 * h_p);
        let fd_e = (up_e[i] - dn_e[i]) / (2.0 * h_e);
        let fd_kk = (up_k2[i] - 2.0 * base[i] + dn_k2[i]) / (h2_k * h2_k);
        let fd_pp = (up_p2[i] - 2.0 * base[i] + dn_p2[i]) / (h2_p * h2_p);
        let fd_ee = (up_e2[i] - 2.0 * base[i] + dn_e2[i]) / (h2_e * h2_e);
        let fd_kp = (kp_pp[i] - kp_pm[i] - kp_mp[i] + kp_mm[i]) / (4.0 * h2_k * h2_p);

        assert!(
            (d_out[i].d[0] - fd_k).abs() < 1e-6 * (1.0 + fd_k.abs()),
            "MOT Dual d/dK[{i}]: ad={}, fd={fd_k}",
            d_out[i].d[0]
        );
        assert!(
            (d_out[i].d[1] - fd_p).abs() < 1e-6 * (1.0 + fd_p.abs()),
            "MOT Dual d/dp[{i}]: ad={}, fd={fd_p}",
            d_out[i].d[1]
        );
        assert!(
            (d_out[i].d[2] - fd_e).abs() < 1e-6 * (1.0 + fd_e.abs()),
            "MOT Dual d/deps[{i}]: ad={}, fd={fd_e}",
            d_out[i].d[2]
        );
        assert!(
            (d2_out[i].d2[0][0] - fd_kk).abs() < 2e-4 * (1.0 + fd_kk.abs()),
            "MOT Dual2 d2/dK2[{i}]: ad={}, fd={fd_kk}",
            d2_out[i].d2[0][0]
        );
        assert!(
            (d2_out[i].d2[1][1] - fd_pp).abs() < 2e-4 * (1.0 + fd_pp.abs()),
            "MOT Dual2 d2/dp2[{i}]: ad={}, fd={fd_pp}",
            d2_out[i].d2[1][1]
        );
        assert!(
            (d2_out[i].d2[2][2] - fd_ee).abs() < 2e-4 * (1.0 + fd_ee.abs()),
            "MOT Dual2 d2/deps2[{i}]: ad={}, fd={fd_ee}",
            d2_out[i].d2[2][2]
        );
        assert!(
            (d2_out[i].d2[0][1] - fd_kp).abs() < 2e-4 * (1.0 + fd_kp.abs()),
            "MOT Dual2 d2/dK_dp[{i}]: ad={}, fd={fd_kp}",
            d2_out[i].d2[0][1]
        );
    }

    // 3) Reverse-mode TapeVar adjoints
    let _guard = TapeScope::guard_with_capacity(131_072);
    let vk = TapeScope::with_active(|t| t.input(k0));
    let vp = TapeScope::with_active(|t| t.input(ps0));
    let ve = TapeScope::with_active(|t| t.input(e0));
    let t_out = eval_mot(vk, vp, ve);
    for i in 0..4 {
        let adj = TapeScope::gradient_from(t_out[i]);
        assert!((adj.gradient(vk) - d_out[i].d[0]).abs() < 1e-9 * (1.0 + d_out[i].d[0].abs()));
        assert!((adj.gradient(vp) - d_out[i].d[1]).abs() < 1e-9 * (1.0 + d_out[i].d[1].abs()));
        assert!((adj.gradient(ve) - d_out[i].d[2]).abs() < 1e-9 * (1.0 + d_out[i].d[2].abs()));
    }
}

#[test]
fn tape_scope_rollback_on_err_preserves_reverse_tape_on_both_solvers() {
    let _guard = TapeScope::guard_with_capacity(65_536);
    let x = TapeScope::with_active(|t| t.input(100.0));
    let y = x * 2.0 + 5.0;

    // 1) Failing Bass calibration: slice 0 is an ImpliedVolStrip (which records Black-76 ops
    //    on the reverse tape) before slice 1 triggers a convex-order rejection.
    let ops_before_bass = TapeScope::with_active(|t| t.ops.len());
    let bad_bass = BassLocalVolSurface::calibrate(
        x,
        &[
            BassMarginalSlice::ImpliedVolStrip {
                expiry: TapeVar::from_f64(0.5),
                strikes: vec![
                    TapeVar::from_f64(80.0),
                    TapeVar::from_f64(100.0),
                    TapeVar::from_f64(120.0),
                ],
                implied_vols: vec![
                    TapeVar::from_f64(0.35),
                    TapeVar::from_f64(0.35),
                    TapeVar::from_f64(0.35),
                ],
            },
            BassMarginalSlice::FlatVol {
                expiry: TapeVar::from_f64(1.0),
                vol: TapeVar::from_f64(0.15),
            },
        ],
        &BassCalibrationConfig::default(),
    );
    assert_eq!(bad_bass.unwrap_err(), BassMotError::ConvexOrderViolation);
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        ops_before_bass,
        "Bass error leaked tape nodes"
    );

    // 2) Failing multi-period MOT: CliquetCapped computes forward_t on the active reverse
    //    tape inside the solver before MotTopology rejects the reversed marginals.
    let mut bad_margs = strict_convex_order_marginals_3p(x, TapeVar::from_f64(0.0));
    bad_margs.reverse();
    let ops_before_mot = TapeScope::with_active(|t| t.ops.len());
    let bad_mot = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: bad_margs,
            epsilon: TapeVar::from_f64(0.1),
            max_iterations: 100,
            tolerance: 1e-11,
            certify_lp: false,
        },
        &MultiPeriodMotPayoff::CliquetCapped {
            local_floor: TapeVar::from_f64(-0.1),
            local_cap: TapeVar::from_f64(0.1),
            global_floor: TapeVar::from_f64(0.0),
            global_cap: TapeVar::from_f64(0.2),
        },
    );
    assert_eq!(bad_mot.unwrap_err(), BassMotError::ConvexOrderViolation);
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        ops_before_mot,
        "MOT error leaked tape nodes"
    );

    // Tape recorded before the errors remains intact and differentiates cleanly.
    let adj = TapeScope::gradient_from(y);
    assert!((adj.gradient(x) - 2.0).abs() < 1e-14);
}

#[test]
fn bass_lv_strip_ift_ad_parity_dual_and_tapevar() {
    fn eval_strip<T: Real>(atm_iv2: T) -> [T; 2] {
        let c = T::from_f64;
        let strikes = vec![c(75.0), c(88.0), c(100.0), c(112.0), c(125.0)];
        let iv1 = vec![c(0.22), c(0.20), c(0.19), c(0.185), c(0.19)];
        let iv2 = vec![c(0.25), c(0.23), atm_iv2, c(0.215), c(0.22)];
        let cfg = BassCalibrationConfig {
            grid_size: 21,
            z_max: 4.2,
            quad_order: 25,
            ..BassCalibrationConfig::default()
        };
        let surf = BassLocalVolSurface::calibrate(
            c(100.0),
            &[
                BassMarginalSlice::ImpliedVolStrip {
                    expiry: c(0.5),
                    strikes: strikes.clone(),
                    implied_vols: iv1,
                },
                BassMarginalSlice::ImpliedVolStrip {
                    expiry: c(1.0),
                    strikes,
                    implied_vols: iv2,
                },
            ],
            &cfg,
        )
        .unwrap();
        [
            surf.local_vol(c(0.75), c(100.0)).unwrap(),
            surf.price_forward_start_call(0, 1, c(1.0)).unwrap(),
        ]
    }
    let v0 = 0.22;
    let h = 1e-5;
    let up = eval_strip(v0 + h);
    let dn = eval_strip(v0 - h);
    let d_out = eval_strip(Dual::<1>::variable(v0, 0));

    let _guard = TapeScope::guard_with_capacity(131_072);
    let tv = TapeScope::with_active(|t| t.input(v0));
    let t_out = eval_strip(tv);

    for i in 0..2 {
        let fd = (up[i] - dn[i]) / (2.0 * h);
        assert!(
            (d_out[i].d[0] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "Bass strip Dual[{i}]: ad={}, fd={fd}",
            d_out[i].d[0]
        );
        let adj = TapeScope::gradient_from(t_out[i]);
        assert!(
            (adj.gradient(tv) - d_out[i].d[0]).abs() < 1e-9 * (1.0 + d_out[i].d[0].abs()),
            "Bass strip TapeVar[{i}] vs Dual mismatch"
        );
    }
}

#[test]
fn multiperiod_mot_dual_hedge_potentials_ift_ad_parity() {
    // Verify IFT AD propagates exact 1st & 2nd derivatives to BOTH bounds and dual hedge potentials.
    fn eval_hedges<T: Real>(rel_strike: T) -> [T; 4] {
        let margs = strict_convex_order_marginals_3p(T::from_f64(100.0), T::zero());
        let rep = solve_multiperiod_mot_bounds(
            &MultiPeriodMotSpec {
                marginals: margs[0..2].to_vec(),
                epsilon: T::from_f64(0.05),
                max_iterations: 200,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &MultiPeriodMotPayoff::ForwardStartCall {
                start_period: 0,
                end_period: 1,
                rel_strike,
            },
        )
        .unwrap();
        [
            rep.entropic_lower_bound,
            rep.entropic_upper_bound,
            rep.lower_hedge.static_potentials[0][1],
            rep.upper_hedge.dynamic_hedges[0][1],
        ]
    }
    let k0 = 1.03;
    let h1 = 1e-5;
    let h2 = 5e-4;
    let base = eval_hedges(k0);
    let up1 = eval_hedges(k0 + h1);
    let dn1 = eval_hedges(k0 - h1);
    let up2 = eval_hedges(k0 + h2);
    let dn2 = eval_hedges(k0 - h2);
    let d1 = eval_hedges(Dual::<1>::variable(k0, 0));
    let d2 = eval_hedges(Dual2::<1>::variable(k0, 0));

    let _guard = TapeScope::guard_with_capacity(65_536);
    let vk = TapeScope::with_active(|t| t.input(k0));
    let tv = eval_hedges(vk);

    for i in 0..4 {
        let fd1 = (up1[i] - dn1[i]) / (2.0 * h1);
        let fd2 = (up2[i] - 2.0 * base[i] + dn2[i]) / (h2 * h2);
        assert!(
            (d1[i].d[0] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
            "MOT hedge Dual[{i}]: ad={}, fd={fd1}",
            d1[i].d[0]
        );
        assert!(
            (d2[i].d2[0][0] - fd2).abs() < 5e-4 * (1.0 + fd2.abs()),
            "MOT hedge Dual2[{i}]: ad={}, fd={fd2}",
            d2[i].d2[0][0]
        );
        let adj = TapeScope::gradient_from(tv[i]);
        assert!((adj.gradient(vk) - d1[i].d[0]).abs() < 1e-9 * (1.0 + d1[i].d[0].abs()));
    }
}

#[test]
fn edge_cases_local_vol_t_s_ad_nonfinite_lanes_and_constant_payoff() {
    // 1) local_vol(t, S) AD wrt (t, S) on skewed eSSVI Bass surface + boundary t = T_k.
    let slices = vec![
        BassMarginalSlice::Essvi {
            expiry: 0.5,
            theta: 0.03,
            rho: -0.35,
            psi: 0.18,
        },
        BassMarginalSlice::Essvi {
            expiry: 1.0,
            theta: 0.075,
            rho: -0.30,
            psi: 0.28,
        },
    ];
    let surf_f64 =
        BassLocalVolSurface::calibrate(100.0, &slices, &BassCalibrationConfig::default()).unwrap();
    let slices_d: Vec<BassMarginalSlice<Dual<2>>> = vec![
        BassMarginalSlice::Essvi {
            expiry: Dual::from_value(0.5),
            theta: Dual::from_value(0.03),
            rho: Dual::from_value(-0.35),
            psi: Dual::from_value(0.18),
        },
        BassMarginalSlice::Essvi {
            expiry: Dual::from_value(1.0),
            theta: Dual::from_value(0.075),
            rho: Dual::from_value(-0.30),
            psi: Dual::from_value(0.28),
        },
    ];
    let surf_d = BassLocalVolSurface::calibrate(
        Dual::from_value(100.0),
        &slices_d,
        &BassCalibrationConfig::default(),
    )
    .unwrap();
    let (t0, s0, ht, hs) = (0.75, 95.0, 1e-5, 1e-4);
    let lv_d = surf_d
        .local_vol(Dual::variable(t0, 0), Dual::variable(s0, 1))
        .unwrap();
    let fd_t = (surf_f64.local_vol(t0 + ht, s0).unwrap()
        - surf_f64.local_vol(t0 - ht, s0).unwrap())
        / (2.0 * ht);
    let fd_s = (surf_f64.local_vol(t0, s0 + hs).unwrap()
        - surf_f64.local_vol(t0, s0 - hs).unwrap())
        / (2.0 * hs);
    assert!((lv_d.d[0] - fd_t).abs() < 1e-5 * (1.0 + fd_t.abs()));
    assert!((lv_d.d[1] - fd_s).abs() < 1e-5 * (1.0 + fd_s.abs()));
    // Exact boundary t = T_2 with active Dual lanes stays finite.
    let lv_bnd = surf_d
        .local_vol(Dual::variable(1.0, 0), Dual::variable(100.0, 1))
        .unwrap();
    assert!(lv_bnd.all_lanes_finite() && lv_bnd.val() > 0.0);

    // 2) Reject out-of-range queries & non-finite AD derivative lanes cleanly.
    assert!(surf_f64.local_vol(0.0, 100.0).is_err());
    assert!(surf_f64.local_vol(1.5, 100.0).is_err());
    assert!(surf_f64.local_vol(0.5, -1.0).is_err());
    let bad_vol = Dual::<1> {
        val: 0.25,
        d: [f64::NAN],
    };
    let bad_bass = BassLocalVolSurface::calibrate(
        Dual::from_value(100.0),
        &[
            BassMarginalSlice::FlatVol {
                expiry: Dual::from_value(0.5),
                vol: bad_vol,
            },
            BassMarginalSlice::FlatVol {
                expiry: Dual::from_value(1.0),
                vol: Dual::from_value(0.30),
            },
        ],
        &BassCalibrationConfig::default(),
    );
    assert!(bad_bass.is_err());

    let bad_mot = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: strict_convex_order_marginals_3p(Dual::<1>::from_value(100.0), Dual::zero()),
            epsilon: Dual {
                val: 0.1,
                d: [f64::INFINITY],
            },
            max_iterations: 100,
            tolerance: 1e-11,
            certify_lp: false,
        },
        &MultiPeriodMotPayoff::ArithmeticAsianCall {
            strike: Dual::from_value(100.0),
        },
    );
    assert!(bad_mot.is_err());

    // 3) Constant payoff on M = 3 MOT certifies exact_lower == exact_upper == const.
    let const_rep = solve_multiperiod_mot_bounds_with_payoff(
        &MultiPeriodMotSpec {
            marginals: strict_convex_order_marginals_3p(100.0, 0.0),
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        |_| 5.0,
    )
    .unwrap();
    let lp = const_rep.lp_certification.unwrap();
    assert!((lp.exact_lower_bound - 5.0).abs() < 1e-10);
    assert!((lp.exact_upper_bound - 5.0).abs() < 1e-10);
    assert!(const_rep.entropic_lower_bound <= 5.0 + 1e-10);
    assert!(const_rep.entropic_upper_bound >= 5.0 - 1e-10);
}

// ============================================================================
// Adversarial & Edge-Case Regression Tests
// ============================================================================

#[test]
fn regression_f1_reducible_mot_per_component_gauge_and_svd_ift_ad() {
    // Reducible 2-component martingale topology:
    // M = 2, mu_0 = {90, 110} ([1/2, 1/2]),
    // mu_1(delta) = {80 - 2*delta, 95 + delta, 105, 120} ([1/6, 1/3, 1/3, 1/6]),
    // interior contacts at 95 and 105 split step 0 into 2 disconnected irreducible components.
    // Unique martingale coupling pi* = [1/6, 1/3, 1/3, 1/6] (constant in delta):
    //   d/ddelta E[AsianCall(90)] = +1/6, d^2/ddelta^2 = 0.
    fn eval_reducible<T: Real>(delta: T) -> [T; 6] {
        let c = T::from_f64;
        let m0 = DiscreteMarginal {
            support: vec![c(90.0), c(110.0)],
            probabilities: vec![c(0.5), c(0.5)],
        };
        let m1 = DiscreteMarginal {
            support: vec![c(80.0) - delta * 2.0, c(95.0) + delta, c(105.0), c(120.0)],
            probabilities: vec![c(1.0 / 6.0), c(1.0 / 3.0), c(1.0 / 3.0), c(1.0 / 6.0)],
        };
        let spec = MultiPeriodMotSpec {
            marginals: vec![m0, m1],
            epsilon: c(0.01),
            max_iterations: 200,
            tolerance: 1e-12,
            certify_lp: false,
        };
        let rep = solve_multiperiod_mot_bounds(
            &spec,
            &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: c(90.0) },
        )
        .expect("reducible 2-component MOT must succeed");
        [
            rep.lower_primal_expectation,
            rep.upper_primal_expectation,
            rep.entropic_lower_bound,
            rep.entropic_upper_bound,
            rep.lower_hedge.static_potentials[0][0],
            rep.lower_hedge.dynamic_hedges[0][0],
        ]
    }

    let expected_val = 65.0 / 6.0;
    let expected_d1 = 1.0 / 6.0;
    let h1 = 1e-5;
    let h2 = 1e-3;
    let base = eval_reducible(0.0);
    let up1 = eval_reducible(h1);
    let dn1 = eval_reducible(-h1);
    let up2 = eval_reducible(h2);
    let dn2 = eval_reducible(-h2);

    assert!((base[0] - expected_val).abs() < 1e-10);
    assert!((base[1] - expected_val).abs() < 1e-10);

    // 1) Forward Dual<1>
    let d1 = eval_reducible(Dual::<1>::variable(0.0, 0));
    assert!(
        (d1[0].d[0] - expected_d1).abs() < 1e-6,
        "Dual lower_primal d/ddelta = {}, expected {expected_d1}",
        d1[0].d[0]
    );
    assert!((d1[2].d[0] - expected_d1).abs() < 1e-6);

    // 2) Second-order Dual2<1>
    let d2 = eval_reducible(Dual2::<1>::variable(0.0, 0));
    assert!(
        (d2[0].d1[0] - expected_d1).abs() < 1e-6,
        "Dual2 lower_primal d1 = {}",
        d2[0].d1[0]
    );
    assert!(
        d2[0].d2[0][0].abs() < 1e-5,
        "Dual2 lower_primal d2 = {}, expected 0",
        d2[0].d2[0][0]
    );
    assert!(
        d2[2].d2[0][0].abs() < 1e-5,
        "Dual2 entropic_lower d2 = {}, expected 0",
        d2[2].d2[0][0]
    );
    assert!(
        d2[3].d2[0][0].abs() < 1e-5,
        "Dual2 entropic_upper d2 = {}, expected 0",
        d2[3].d2[0][0]
    );
    // Verify hedge potentials themselves have finite, accurate 1st & 2nd derivatives.
    for i in 4..6 {
        let fd1 = (up1[i] - dn1[i]) / (2.0 * h1);
        let fd2 = (up2[i] - 2.0 * base[i] + dn2[i]) / (h2 * h2);
        assert!(
            (d1[i].d[0] - fd1).abs() < 1e-5 * (1.0 + fd1.abs()),
            "hedge[{i}] Dual mismatch: ad={}, fd={fd1}",
            d1[i].d[0]
        );
        assert!(
            (d2[i].d2[0][0] - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
            "hedge[{i}] Dual2 mismatch: ad={}, fd={fd2}",
            d2[i].d2[0][0]
        );
    }

    // 3) Reverse-mode TapeVar
    let _guard = TapeScope::guard_with_capacity(65_536);
    let vd = TapeScope::with_active(|t| t.input(0.0));
    let tv = eval_reducible(vd);
    let g_prim = TapeScope::gradient_from(tv[0]).gradient(vd);
    let g_ent = TapeScope::gradient_from(tv[2]).gradient(vd);
    assert!(
        (g_prim - expected_d1).abs() < 1e-6,
        "TapeVar lower_primal d/ddelta = {g_prim}, expected {expected_d1}"
    );
    assert!(
        (g_ent - expected_d1).abs() < 1e-6,
        "TapeVar entropic_lower d/ddelta = {g_ent}, expected {expected_d1}"
    );

    // 4) Additional reducible topologies:
    // (a) Shared interior contact at 100: mu_0 = {90, 110}, mu_1 = {80, 100, 120}.
    let shared_contact = |k: Dual2<1>| {
        let c = Dual2::<1>::from_f64;
        solve_multiperiod_mot_bounds(
            &MultiPeriodMotSpec {
                marginals: vec![
                    DiscreteMarginal {
                        support: vec![c(90.0), c(110.0)],
                        probabilities: vec![c(0.5), c(0.5)],
                    },
                    DiscreteMarginal {
                        support: vec![c(80.0), c(100.0), c(120.0)],
                        probabilities: vec![c(0.25), c(0.50), c(0.25)],
                    },
                ],
                epsilon: c(0.02),
                max_iterations: 200,
                tolerance: 1e-12,
                certify_lp: true,
            },
            &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: k },
        )
        .expect("shared-contact reducible MOT must succeed")
    };
    let sc_rep = shared_contact(Dual2::variable(98.0, 0));
    assert!(sc_rep.lower_primal_expectation.all_lanes_finite());
    assert!(sc_rep.entropic_lower_bound.all_lanes_finite());
    // Unique coupling gives (90,80)[.25]->0, (90,100)[.25]->0, (110,100)[.25]->7, (110,120)[.25]->17,
    // so d/dK = -0.5, d^2/dK^2 = 0 around K = 98.
    assert!((sc_rep.lower_primal_expectation.d1[0] + 0.5).abs() < 1e-6);
    assert!(sc_rep.entropic_lower_bound.d2[0][0].abs() < 1e-5);

    // (b) Identical marginals (degenerate dx == 0 on every state, zero dynamic hedges).
    let ident_rep = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: vec![
                DiscreteMarginal {
                    support: vec![
                        Dual2::<1>::from_f64(80.0),
                        Dual2::from_f64(100.0),
                        Dual2::from_f64(120.0),
                    ],
                    probabilities: vec![
                        Dual2::from_f64(0.25),
                        Dual2::from_f64(0.50),
                        Dual2::from_f64(0.25),
                    ],
                },
                DiscreteMarginal {
                    support: vec![
                        Dual2::from_f64(80.0),
                        Dual2::from_f64(100.0),
                        Dual2::from_f64(120.0),
                    ],
                    probabilities: vec![
                        Dual2::from_f64(0.25),
                        Dual2::from_f64(0.50),
                        Dual2::from_f64(0.25),
                    ],
                },
            ],
            epsilon: Dual2::from_f64(0.05),
            max_iterations: 100,
            tolerance: 1e-12,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall {
            strike: Dual2::variable(95.0, 0),
        },
    )
    .expect("identical-marginal degenerate MOT must succeed");
    // Only states 100 (p=0.5) and 120 (p=0.25) are ITM at K=95 => d/dK = -0.75, d2 = 0.
    assert!((ident_rep.lower_primal_expectation.d1[0] + 0.75).abs() < 1e-8);
    assert!(ident_rep.entropic_lower_bound.d2[0][0].abs() < 1e-8);

    // (c) 3-period mixed reducible MOT: 2 disconnected components at t=0->1,
    //     1 single coupled component at t=1->2 (40 product paths, 20 admissible).
    fn eval_3p_reducible<T: Real>(strike: T) -> [T; 2] {
        let c = T::from_f64;
        let rep = solve_multiperiod_mot_bounds(
            &MultiPeriodMotSpec {
                marginals: vec![
                    DiscreteMarginal {
                        support: vec![c(90.0), c(110.0)],
                        probabilities: vec![c(0.5), c(0.5)],
                    },
                    DiscreteMarginal {
                        support: vec![c(80.0), c(95.0), c(105.0), c(120.0)],
                        probabilities: vec![c(1.0 / 6.0), c(1.0 / 3.0), c(1.0 / 3.0), c(1.0 / 6.0)],
                    },
                    DiscreteMarginal {
                        support: vec![c(70.0), c(90.0), c(100.0), c(110.0), c(130.0)],
                        probabilities: vec![
                            c(1.0 / 6.0),
                            c(1.0 / 6.0),
                            c(1.0 / 3.0),
                            c(1.0 / 6.0),
                            c(1.0 / 6.0),
                        ],
                    },
                ],
                epsilon: c(0.05),
                max_iterations: 200,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &MultiPeriodMotPayoff::ArithmeticAsianCall { strike },
        )
        .expect("3-period mixed reducible MOT must succeed");
        [rep.entropic_lower_bound, rep.lower_primal_expectation]
    }
    let k0 = 101.0;
    let hk1 = 1e-4;
    let hk2 = 2e-3;
    let b3 = eval_3p_reducible(k0);
    let u1 = eval_3p_reducible(k0 + hk1);
    let d1_f = eval_3p_reducible(k0 - hk1);
    let u2 = eval_3p_reducible(k0 + hk2);
    let d2_f = eval_3p_reducible(k0 - hk2);
    let r3_d2 = eval_3p_reducible(Dual2::<1>::variable(k0, 0));
    for i in 0..2 {
        let fd1 = (u1[i] - d1_f[i]) / (2.0 * hk1);
        let fd2 = (u2[i] - 2.0 * b3[i] + d2_f[i]) / (hk2 * hk2);
        assert!((r3_d2[i].d1[0] - fd1).abs() < 1e-5 * (1.0 + fd1.abs()));
        assert!((r3_d2[i].d2[0][0] - fd2).abs() < 5e-4 * (1.0 + fd2.abs()));
    }
}

#[test]
fn regression_f2_lp_dual_hedges_dominate_all_product_grid_paths() {
    // Reducible 2-component topology with contact-crossing product-grid paths:
    // Same reducible (mu_0, mu_1) with DiscreteLookbackCall { strike: 100.0 }, certify_lp: true.
    // Path [0, 3] = (90, 120) crosses contacts 95 and 105 and has Phi(90, 120) = 20.0.
    let marginals = vec![
        DiscreteMarginal {
            support: vec![90.0, 110.0],
            probabilities: vec![0.5, 0.5],
        },
        DiscreteMarginal {
            support: vec![80.0, 95.0, 105.0, 120.0],
            probabilities: vec![1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
        },
    ];
    let rep = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: marginals.clone(),
            epsilon: 0.01,
            max_iterations: 200,
            tolerance: 1e-12,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 100.0 },
    )
    .expect("reducible lookback MOT with LP certification must succeed");
    let lp = rep.lp_certification.as_ref().expect("LP cert requested");

    let exact_bound = 20.0 / 3.0;
    assert!((lp.exact_lower_bound - exact_bound).abs() < 1e-9);
    assert!((lp.exact_upper_bound - exact_bound).abs() < 1e-9);
    assert!(lp.lower_duality_gap < 1e-9);
    assert!(lp.upper_duality_gap < 1e-9);
    assert!(lp.max_sub_replication_violation < 1e-9);
    assert!(lp.max_super_replication_violation < 1e-9);

    // Explicit contact-crossing path [0, 3] = (90, 120): Phi = 20.0.
    let hi_03 = lp.upper_hedge.evaluate_path(&marginals, &[0, 3]);
    assert!(
        hi_03 >= 20.0 - 1e-9,
        "upper_hedge violated contact-crossing path (90, 120): got {hi_03} < 20.0"
    );
    // Every single path in the full product grid satisfies pointwise sub-/super-replication.
    check_all_path_hedges(
        &marginals,
        &|p| (p[0].max(p[1]) - 100.0).max(0.0),
        &lp.lower_hedge,
        &lp.upper_hedge,
        1e-8,
    );

    // Also verify full product-grid dominance on shared-grid boundary-contact marginals.
    let shared_margs = vec![
        DiscreteMarginal {
            support: vec![80.0, 100.0, 120.0],
            probabilities: vec![0.15, 0.70, 0.15],
        },
        DiscreteMarginal {
            support: vec![80.0, 100.0, 120.0],
            probabilities: vec![0.30, 0.40, 0.30],
        },
    ];
    let rep_sh = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: shared_margs.clone(),
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 100.0 },
    )
    .expect("shared-grid lookback LP certification must succeed");
    let lp_sh = rep_sh.lp_certification.unwrap();
    assert!(lp_sh.max_sub_replication_violation < 1e-9);
    assert!(lp_sh.max_super_replication_violation < 1e-9);
    check_all_path_hedges(
        &shared_margs,
        &|p| (p[0].max(p[1]) - 100.0).max(0.0),
        &lp_sh.lower_hedge,
        &lp_sh.upper_hedge,
        1e-8,
    );

    // 3-period mixed reducible MOT: verify LP dual hedges dominate ALL 40 product-grid paths.
    let margs_3p_red = vec![
        DiscreteMarginal {
            support: vec![90.0, 110.0],
            probabilities: vec![0.5, 0.5],
        },
        DiscreteMarginal {
            support: vec![80.0, 95.0, 105.0, 120.0],
            probabilities: vec![1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
        },
        DiscreteMarginal {
            support: vec![70.0, 90.0, 100.0, 110.0, 130.0],
            probabilities: vec![1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        },
    ];
    let rep_3p_red = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: margs_3p_red.clone(),
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 100.0 },
    )
    .expect("3-period mixed reducible LP certification must succeed");
    let lp_3p_red = rep_3p_red.lp_certification.unwrap();
    assert!(lp_3p_red.max_sub_replication_violation < 1e-8);
    assert!(lp_3p_red.max_super_replication_violation < 1e-8);
    check_all_path_hedges(
        &margs_3p_red,
        &|p| (p[0].max(p[1]).max(p[2]) - 100.0).max(0.0),
        &lp_3p_red.lower_hedge,
        &lp_3p_red.upper_hedge,
        1e-7,
    );
}

#[test]
fn regression_f3_contact_masking_tolerances_and_near_contact_marginals() {
    // (a) Small mean rounding within accepted 1e-9 tolerance must not
    // drop outer support boundaries from contacts.
    let margs_a = vec![
        DiscreteMarginal {
            support: vec![90.0, 100.0, 110.0],
            probabilities: vec![0.25, 0.50, 0.25],
        },
        DiscreteMarginal {
            support: vec![80.0, 100.0, 120.0 + 2e-9],
            probabilities: vec![0.25, 0.50, 0.25],
        },
    ];
    let rep_a = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: margs_a.clone(),
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 100.0 },
    )
    .expect("near-equal-mean marginals must succeed");
    let lp_a = rep_a.lp_certification.unwrap();
    assert!(rep_a.entropic_lower_bound <= lp_a.exact_lower_bound + 1e-8);
    assert!(lp_a.exact_upper_bound <= rep_a.entropic_upper_bound + 1e-8);
    check_all_path_hedges(
        &margs_a,
        &|p| (0.5 * (p[0] + p[1]) - 100.0).max(0.0),
        &lp_a.lower_hedge,
        &lp_a.upper_hedge,
        1e-7,
    );

    // (b) Tiny 1e-10 split around atom 100 with strictly positive gap
    // C_b(100) - C_a(100) = 2.5e-11 > 0 must NOT falsely mask out 100 -> 100 ± 1e-10.
    let margs_b = vec![
        DiscreteMarginal {
            support: vec![50.0, 100.0, 150.0],
            probabilities: vec![0.25, 0.50, 0.25],
        },
        DiscreteMarginal {
            support: vec![50.0, 100.0 - 1e-10, 100.0 + 1e-10, 150.0],
            probabilities: vec![0.25, 0.25, 0.25, 0.25],
        },
    ];
    let rep_b = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: margs_b.clone(),
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::DiscreteLookbackCall { strike: 100.0 },
    )
    .expect("near-contact split marginals must succeed");
    let lp_b = rep_b.lp_certification.unwrap();
    // Exact bound: 0.25 * 50 (from 150->150) + 0.25 * 1e-10 (from 100->100+1e-10) = 12.5 + 2.5e-11.
    let expected_b = 12.5 + 0.25 * 1e-10;
    assert!((lp_b.exact_lower_bound - expected_b).abs() < 1e-9);
    assert!((lp_b.exact_upper_bound - expected_b).abs() < 1e-9);
    assert!(rep_b.max_marginal_error < 1e-10);
    assert!(rep_b.max_martingale_error < 1e-10);
    check_all_path_hedges(
        &margs_b,
        &|p| (p[0].max(p[1]) - 100.0).max(0.0),
        &lp_b.lower_hedge,
        &lp_b.upper_hedge,
        1e-8,
    );

    // (c) Shared-grid tiny tail atoms (p ~ 1e-12) with positive gap
    // must not be falsely masked into infeasible stay-put transitions.
    let margs_c = vec![
        DiscreteMarginal {
            support: vec![80.0, 90.0, 100.0, 110.0, 120.0],
            probabilities: vec![1e-13, 1e-12, 1.0 - 2.2e-12, 1e-12, 1e-13],
        },
        DiscreteMarginal {
            support: vec![80.0, 90.0, 100.0, 110.0, 120.0],
            probabilities: vec![3.5e-13, 5e-13, 1.0 - 1.7e-12, 5e-13, 3.5e-13],
        },
    ];
    let rep_c = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: margs_c,
            epsilon: 0.05,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: false,
        },
        &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 100.0 },
    )
    .expect("shared-grid tiny tail-atom marginals must succeed");
    assert!(rep_c.max_marginal_error < 1e-10);
    assert!(rep_c.max_martingale_error < 1e-10);
}

#[test]
fn regression_f4_bass_variance_scale_convolution_switching_and_w_grid() {
    let forward = 100.0;
    let cfg = BassCalibrationConfig::default();

    // (a) Low-to-high forward vol jump: FlatVol(1.0, 0.02) -> FlatVol(1.1, sqrt(0.0364/1.1)),
    // where T_prev = 1.0 > dt = 0.1 but sigma_fwd = 0.60 >> sigma_prev = 0.02.
    let sigma_fwd_jump = 0.60;
    let v2_jump = 0.02_f64 * 0.02 * 1.0 + sigma_fwd_jump * sigma_fwd_jump * 0.1; // 0.0364
    let surf_jump = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::FlatVol {
                expiry: 1.0,
                vol: 0.02,
            },
            BassMarginalSlice::FlatVol {
                expiry: 1.1,
                vol: (v2_jump / 1.1).sqrt(),
            },
        ],
        &cfg,
    )
    .expect("low-to-high forward vol Bass calibration must converge");
    for diag in surf_jump.diagnostics() {
        assert!(
            diag.fixed_point_residual < 1e-10,
            "low-to-high residual: {diag:?}"
        );
        assert!(
            diag.max_call_repricing_error < 1e-9,
            "low-to-high call error: {diag:?}"
        );
        assert!(
            diag.max_martingale_error < 1e-9,
            "low-to-high martingale error: {diag:?}"
        );
    }
    for &spot in &[85.0, 100.0, 115.0] {
        let lv = surf_jump.local_vol(1.05, spot).unwrap();
        assert!(
            (lv - sigma_fwd_jump).abs() < 1e-9,
            "low-to-high local_vol(1.05, {spot}) = {lv}, expected {sigma_fwd_jump}"
        );
    }

    // (b) High-to-low forward vol drops: FlatVol(0.1, 0.60) -> FlatVol(1.1, sqrt(v2/1.1))
    // with sigma_fwd = 0.01 and sigma_fwd = 0.005 (T_prev = 0.1 < dt = 1.0, yet psi_std >> sqrt(dt)).
    for &sigma_fwd_drop in &[0.01_f64, 0.005_f64] {
        let v2_drop = 0.60_f64 * 0.60 * 0.1 + sigma_fwd_drop * sigma_fwd_drop * 1.0;
        let surf_drop = BassLocalVolSurface::calibrate(
            forward,
            &[
                BassMarginalSlice::FlatVol {
                    expiry: 0.1,
                    vol: 0.60,
                },
                BassMarginalSlice::FlatVol {
                    expiry: 1.1,
                    vol: (v2_drop / 1.1).sqrt(),
                },
            ],
            &cfg,
        )
        .unwrap_or_else(|e| panic!("high-to-low (sigma_fwd={sigma_fwd_drop}) failed: {e:?}"));
        for diag in surf_drop.diagnostics() {
            assert!(
                diag.fixed_point_residual < 1e-10,
                "drop(sigma_fwd={sigma_fwd_drop}) residual: {diag:?}"
            );
            assert!(
                diag.max_call_repricing_error < 1e-9,
                "drop(sigma_fwd={sigma_fwd_drop}) call error: {diag:?}"
            );
            assert!(
                diag.max_martingale_error < 1e-9,
                "drop(sigma_fwd={sigma_fwd_drop}) martingale error: {diag:?}"
            );
        }
        for &spot in &[80.0, 100.0, 120.0] {
            let lv = surf_drop.local_vol(0.60, spot).unwrap();
            assert!(
                (lv - sigma_fwd_drop).abs() < 1e-9,
                "drop(sigma_fwd={sigma_fwd_drop}) local_vol(0.60, {spot}) = {lv}"
            );
        }
        // Verify marginal_call_price uses the same variance-scale z0-split branch.
        for &strike in &[80.0, 100.0, 120.0] {
            let model = surf_drop.marginal_call_price(1, strike).unwrap();
            let exact = black76_undiscounted(forward, strike, (v2_drop / 1.1).sqrt(), 1.1, true);
            assert!(
                (model - exact).abs() < 1e-9,
                "drop(sigma_fwd={sigma_fwd_drop}) call({strike}): model={model}, exact={exact}"
            );
        }
    }

    // (c) Skewed eSSVI high-to-low vol drop (T_prev = 0.1 < dt = 1.0, yet psi_std >> sqrt(dt)).
    let essvi_drop = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::Essvi {
                expiry: 0.1,
                theta: 0.036,
                rho: -0.30,
                psi: 0.12,
            },
            BassMarginalSlice::Essvi {
                expiry: 1.1,
                theta: 0.037,
                rho: -0.28,
                psi: 0.13,
            },
        ],
        &cfg,
    )
    .expect("skewed eSSVI high-to-low vol drop must converge cleanly");
    for diag in essvi_drop.diagnostics() {
        assert!(diag.fixed_point_residual < 1e-10);
        assert!(diag.max_call_repricing_error < 1e-3);
        assert!(diag.max_martingale_error < 1e-9);
    }
}

#[test]
fn regression_f5_essvi_butterfly_and_dense_convex_order_arbitrage_rejection() {
    let forward = 100.0;
    let cfg = BassCalibrationConfig::default();

    // (a) Short-expiry eSSVI butterfly arbitrage: theta = 0.0005, psi = 0.20 => psi^2 > 4*theta
    // and g(-0.0092) = -1.176 < 0 (slipped past unscaled k = idx * 0.1).
    let err_bfly = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::Essvi {
                expiry: 0.01,
                theta: 0.0005,
                rho: 0.0,
                psi: 0.20,
            },
            BassMarginalSlice::FlatVol {
                expiry: 0.50,
                vol: 0.30,
            },
        ],
        &cfg,
    );
    assert_eq!(
        err_bfly.unwrap_err(),
        BassMotError::StaticArbitrageViolation
    );

    // (b) Interior calendar crossing between xi = 1 and xi = 2 (K ≈ 148.884).
    let err_interior = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::Essvi {
                expiry: 1.0,
                theta: 0.04,
                rho: 0.55,
                psi: 0.16,
            },
            BassMarginalSlice::Essvi {
                expiry: 1.2,
                theta: 0.0615,
                rho: -0.25,
                psi: 0.36,
            },
        ],
        &cfg,
    );
    assert_eq!(
        err_interior.unwrap_err(),
        BassMotError::ConvexOrderViolation
    );

    // (c) In-grid wing calendar crossing (xi = 3.8, K ≈ 487, and wing slope inversion).
    let err_wing = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::Essvi {
                expiry: 1.0,
                theta: 0.04,
                rho: 0.0,
                psi: 0.25,
            },
            BassMarginalSlice::Essvi {
                expiry: 1.2,
                theta: 0.12,
                rho: 0.0,
                psi: 0.01,
            },
        ],
        &cfg,
    );
    assert_eq!(err_wing.unwrap_err(), BassMotError::ConvexOrderViolation);

    // (d) SchumakerStrip tail-decay inversion (right wing steeper in slice 2 than slice 1).
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    let c1: Vec<f64> = strikes
        .iter()
        .map(|&k| black76_undiscounted(forward, k, if k == 120.0 { 0.30 } else { 0.20 }, 0.5, true))
        .collect();
    let c2: Vec<f64> = strikes
        .iter()
        .map(|&k| black76_undiscounted(forward, k, if k == 120.0 { 0.18 } else { 0.22 }, 1.0, true))
        .collect();
    let err_tail = BassLocalVolSurface::calibrate(
        forward,
        &[
            BassMarginalSlice::CallPriceStrip {
                expiry: 0.5,
                strikes: strikes.clone(),
                call_prices: c1,
            },
            BassMarginalSlice::CallPriceStrip {
                expiry: 1.0,
                strikes,
                call_prices: c2,
            },
        ],
        &cfg,
    );
    assert!(matches!(
        err_tail.unwrap_err(),
        BassMotError::ConvexOrderViolation | BassMotError::StaticArbitrageViolation
    ));
}

#[test]
fn regression_f6_local_vol_small_tau_ad_forward_start_zero_strike_and_tape_rollback() {
    let slices_f64 = vec![
        BassMarginalSlice::Essvi {
            expiry: 0.5,
            theta: 0.03,
            rho: -0.35,
            psi: 0.18,
        },
        BassMarginalSlice::Essvi {
            expiry: 1.0,
            theta: 0.075,
            rho: -0.30,
            psi: 0.28,
        },
    ];
    let cfg = BassCalibrationConfig::default();
    let surf_f64 = BassLocalVolSurface::calibrate(100.0, &slices_f64, &cfg).unwrap();

    let make_slices = |c: fn(f64) -> Dual<2>| {
        vec![
            BassMarginalSlice::Essvi {
                expiry: c(0.5),
                theta: c(0.03),
                rho: c(-0.35),
                psi: c(0.18),
            },
            BassMarginalSlice::Essvi {
                expiry: c(1.0),
                theta: c(0.075),
                rho: c(-0.30),
                psi: c(0.28),
            },
        ]
    };
    let surf_d1 = BassLocalVolSurface::calibrate(
        Dual::<2>::from_f64(100.0),
        &make_slices(Dual::from_f64),
        &cfg,
    )
    .unwrap();
    let surf_d2 = BassLocalVolSurface::calibrate(
        Dual2::<2>::from_f64(100.0),
        &[
            BassMarginalSlice::Essvi {
                expiry: Dual2::from_f64(0.5),
                theta: Dual2::from_f64(0.03),
                rho: Dual2::from_f64(-0.35),
                psi: Dual2::from_f64(0.18),
            },
            BassMarginalSlice::Essvi {
                expiry: Dual2::from_f64(1.0),
                theta: Dual2::from_f64(0.075),
                rho: Dual2::from_f64(-0.30),
                psi: Dual2::from_f64(0.28),
            },
        ],
        &cfg,
    )
    .unwrap();

    // (a) Smooth local_vol AD as tau = T_2 - t -> 0+ (down to tau = 1e-16 and exact tau = 0).
    let s0 = 93.0;
    let lv_at_t2_d2 = surf_d2
        .local_vol(Dual2::variable(1.0, 0), Dual2::variable(s0, 1))
        .unwrap();
    let lv_at_t2_d1 = surf_d1
        .local_vol(Dual::variable(1.0, 0), Dual::variable(s0, 1))
        .unwrap();
    // Skewed smile has strictly nonzero left time-derivative d/dt sigma_Bass(T_2-, S).
    assert!(
        lv_at_t2_d1.d[0].abs() > 1e-4,
        "expected nonzero d/dt sigma_Bass at t = T_2, got {}",
        lv_at_t2_d1.d[0]
    );
    assert!((lv_at_t2_d2.d1[0] - lv_at_t2_d1.d[0]).abs() < 1e-12);
    assert!((lv_at_t2_d2.d1[1] - lv_at_t2_d1.d[1]).abs() < 1e-12);

    // One-sided FD from t = T_2 - h matches exact t = T_2 Dual and Dual2 derivatives.
    let h = 1e-7;
    let v0 = surf_f64.local_vol(1.0, s0).unwrap();
    let v1 = surf_f64.local_vol(1.0 - h, s0).unwrap();
    let v2 = surf_f64.local_vol(1.0 - 2.0 * h, s0).unwrap();
    let fd_t_left = (3.0 * v0 - 4.0 * v1 + v2) / (2.0 * h);
    assert!(
        (lv_at_t2_d1.d[0] - fd_t_left).abs() < 1e-5 * (1.0 + fd_t_left.abs()),
        "t=T_2 Dual d/dt={} vs 2nd-order left FD={fd_t_left}",
        lv_at_t2_d1.d[0]
    );
    let h_d1 = 1e-7;
    let d1_prev = surf_d1
        .local_vol(Dual::variable(1.0 - h_d1, 0), Dual::variable(s0, 1))
        .unwrap();
    let fd_tt = (lv_at_t2_d1.d[0] - d1_prev.d[0]) / h_d1;
    let fd_ts = (lv_at_t2_d1.d[1] - d1_prev.d[1]) / h_d1;
    assert!(
        (lv_at_t2_d2.d2[0][0] - fd_tt).abs() < 1e-4 * (1.0 + fd_tt.abs()),
        "t=T_2 Dual2 d2/dt2={} vs FD={fd_tt}",
        lv_at_t2_d2.d2[0][0]
    );
    assert!(
        (lv_at_t2_d2.d2[0][1] - fd_ts).abs() < 1e-4 * (1.0 + fd_ts.abs()),
        "t=T_2 Dual2 d2/dtdS={} vs FD={fd_ts}",
        lv_at_t2_d2.d2[0][1]
    );

    // Continuity down to tau = 1e-12 and tau = 1e-16: NO tau^(-3/2) Dual2 blowup!
    for &tau in &[1e-8_f64, 1e-12_f64, 1e-16_f64] {
        let t_q = 1.0 - tau;
        let q_d2 = surf_d2
            .local_vol(Dual2::variable(t_q, 0), Dual2::variable(s0, 1))
            .unwrap();
        assert!(q_d2.all_lanes_finite());
        assert!(
            (q_d2.d1[0] - lv_at_t2_d2.d1[0]).abs() < 1e-4 * (1.0 + lv_at_t2_d2.d1[0].abs()),
            "tau={tau} d1/dt discontinuity: {} vs {}",
            q_d2.d1[0],
            lv_at_t2_d2.d1[0]
        );
        assert!(
            (q_d2.d2[0][0] - lv_at_t2_d2.d2[0][0]).abs()
                < 1e-3 * (1.0 + lv_at_t2_d2.d2[0][0].abs()),
            "tau={tau} d2/dt2 blowup: {} vs {}",
            q_d2.d2[0][0],
            lv_at_t2_d2.d2[0][0]
        );
    }

    // Reverse-mode TapeVar parity at tau = 1e-16 and tau = 0.
    {
        let _guard = TapeScope::guard_with_capacity(65_536);
        let surf_tv = BassLocalVolSurface::calibrate(
            TapeVar::from_f64(100.0),
            &[
                BassMarginalSlice::Essvi {
                    expiry: TapeVar::from_f64(0.5),
                    theta: TapeVar::from_f64(0.03),
                    rho: TapeVar::from_f64(-0.35),
                    psi: TapeVar::from_f64(0.18),
                },
                BassMarginalSlice::Essvi {
                    expiry: TapeVar::from_f64(1.0),
                    theta: TapeVar::from_f64(0.075),
                    rho: TapeVar::from_f64(-0.30),
                    psi: TapeVar::from_f64(0.28),
                },
            ],
            &cfg,
        )
        .unwrap();
        for &t_q in &[1.0 - 1e-16, 1.0] {
            let vt = TapeScope::with_active(|t| t.input(t_q));
            let vs = TapeScope::with_active(|t| t.input(s0));
            let lv_tv = surf_tv.local_vol(vt, vs).unwrap();
            let adj = TapeScope::gradient_from(lv_tv);
            assert!(
                (adj.gradient(vt) - lv_at_t2_d1.d[0]).abs() < 1e-7 * (1.0 + lv_at_t2_d1.d[0].abs()),
                "TapeVar d/dt at t={t_q}: {} vs {}",
                adj.gradient(vt),
                lv_at_t2_d1.d[0]
            );
            assert!(
                (adj.gradient(vs) - lv_at_t2_d1.d[1]).abs() < 1e-7 * (1.0 + lv_at_t2_d1.d[1].abs())
            );
        }
    }

    // Verify d/dT_2 sigma_Bass(T_2, S) includes +d_tau sigma|_{0+} (not dropped at tau = 0).
    let eval_at_t2 = |t2: f64| -> f64 {
        let s = BassLocalVolSurface::calibrate(
            100.0,
            &[
                BassMarginalSlice::Essvi {
                    expiry: 0.5,
                    theta: 0.03,
                    rho: -0.35,
                    psi: 0.18,
                },
                BassMarginalSlice::Essvi {
                    expiry: t2,
                    theta: 0.075,
                    rho: -0.30,
                    psi: 0.28,
                },
            ],
            &cfg,
        )
        .unwrap();
        s.local_vol(1.0, s0).unwrap()
    };
    let ht2 = 1e-6;
    let fd_t2 = (-3.0 * eval_at_t2(1.0) + 4.0 * eval_at_t2(1.0 + ht2)
        - eval_at_t2(1.0 + 2.0 * ht2))
        / (2.0 * ht2);
    let surf_t2_d1 = BassLocalVolSurface::calibrate(
        Dual::<1>::from_f64(100.0),
        &[
            BassMarginalSlice::Essvi {
                expiry: Dual::from_f64(0.5),
                theta: Dual::from_f64(0.03),
                rho: Dual::from_f64(-0.35),
                psi: Dual::from_f64(0.18),
            },
            BassMarginalSlice::Essvi {
                expiry: Dual::variable(1.0, 0),
                theta: Dual::from_f64(0.075),
                rho: Dual::from_f64(-0.30),
                psi: Dual::from_f64(0.28),
            },
        ],
        &cfg,
    )
    .unwrap();
    let lv_t2_d1 = surf_t2_d1
        .local_vol(Dual::from_f64(1.0), Dual::from_f64(s0))
        .unwrap();
    assert!(
        (lv_t2_d1.d[0] - fd_t2).abs() < 1e-4 * (1.0 + fd_t2.abs()),
        "d/dT_2 sigma_Bass(T_2, S) mismatch: ad={}, fd={fd_t2}",
        lv_t2_d1.d[0]
    );

    // (b) price_forward_start_call at rel_strike = 0.0: exact value = 1.0, d/dkappa = -1.0, d2 = 0.0.
    let fs_d1 = surf_d1
        .price_forward_start_call(0, 1, Dual::variable(0.0, 0))
        .unwrap();
    let fs_d2 = surf_d2
        .price_forward_start_call(0, 1, Dual2::variable(0.0, 0))
        .unwrap();
    assert!((fs_d1.val - 1.0).abs() < 1e-12);
    assert!(
        (fs_d1.d[0] + 1.0).abs() < 1e-12,
        "forward-start d/dkappa at k=0: {}, expected -1.0",
        fs_d1.d[0]
    );
    assert!((fs_d2.d1[0] + 1.0).abs() < 1e-12);
    assert!(fs_d2.d2[0][0].abs() < 1e-12);

    // (c) TapeScope::rollback_on_err on ALL public fallible BassLocalVolSurface methods.
    {
        let _guard = TapeScope::guard_with_capacity(65_536);
        let vt_exp2 = TapeScope::with_active(|t| t.input(1.0));
        let surf_tv = BassLocalVolSurface::calibrate(
            TapeVar::from_f64(100.0),
            &[
                BassMarginalSlice::FlatVol {
                    expiry: TapeVar::from_f64(0.5),
                    vol: TapeVar::from_f64(0.20),
                },
                BassMarginalSlice::FlatVol {
                    expiry: vt_exp2,
                    vol: TapeVar::from_f64(0.22),
                },
            ],
            &cfg,
        )
        .unwrap();
        let fk = TapeScope::with_active(|t| t.input(0.0));
        let fs_tv = surf_tv.price_forward_start_call(0, 1, fk).unwrap();
        assert!((TapeScope::gradient_from(fs_tv).gradient(fk) + 1.0).abs() < 1e-12);

        let before = TapeScope::with_active(|t| t.ops.len());
        assert!(
            surf_tv
                .local_vol(TapeVar::from_f64(0.0), TapeVar::from_f64(100.0))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);

        assert!(
            surf_tv
                .martingale_conditional_mean(0, TapeVar::from_f64(100.0))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);

        assert!(
            surf_tv
                .marginal_call_price(1, TapeVar::from_f64(-1.0))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);

        assert!(
            surf_tv
                .price_forward_start_call(0, 1, TapeVar::from_f64(-0.1))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);

        // Mid-computation error inside price_payoff_mc (simulates path on tape before payoff returns NaN).
        let mc_err = surf_tv.price_payoff_mc(|path| path[1] * TapeVar::from_f64(f64::NAN), 8, 123);
        assert_eq!(mc_err.unwrap_err(), BassMotError::NonFinite);
        assert_eq!(
            TapeScope::with_active(|t| t.ops.len()),
            before,
            "price_payoff_mc leaked tape nodes on mid-computation error"
        );

        let cli_err = surf_tv.price_cliquet_mc(
            &CliquetSpec {
                local_floor: TapeVar::from_f64(0.1),
                local_cap: TapeVar::from_f64(-0.1),
                global_floor: TapeVar::from_f64(0.0),
                global_cap: TapeVar::from_f64(0.2),
            },
            8,
            123,
        );
        assert!(cli_err.is_err());
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    }
}

#[test]
fn regression_f7_honest_solver_tolerance_enforcement() {
    // (a) Bass calibration must reject stalled residuals strictly inside (1e-11, 1e-7)
    // when config.tolerance = 1e-11 (no silent relaxation to 1e-7).
    let slices = vec![
        BassMarginalSlice::Essvi {
            expiry: 0.5,
            theta: 0.03,
            rho: -0.45,
            psi: 0.18,
        },
        BassMarginalSlice::Essvi {
            expiry: 1.0,
            theta: 0.075,
            rho: -0.35,
            psi: 0.28,
        },
    ];
    // Find a Picard-only iteration count whose residual lies in (1e-10, 1e-7):
    // accepted when tolerance = 1e-7, MUST be rejected when tolerance = 1e-11.
    let mut mid_iters = None;
    for k in 1..=60 {
        let probe = BassLocalVolSurface::calibrate(
            100.0,
            &slices,
            &BassCalibrationConfig {
                max_picard_iters: k,
                max_newton_iters: 0,
                tolerance: 1e-7,
                ..BassCalibrationConfig::default()
            },
        );
        if let Ok(surf) = probe {
            let res = surf.diagnostics()[1].fixed_point_residual;
            if res > 1e-10 && res <= 1e-7 {
                mid_iters = Some(k);
                break;
            }
        }
    }
    let k_mid = mid_iters.expect("expected a Picard iterate with residual in (1e-10, 1e-7]");
    let strict_fail = BassLocalVolSurface::calibrate(
        100.0,
        &slices,
        &BassCalibrationConfig {
            max_picard_iters: k_mid,
            max_newton_iters: 0,
            tolerance: 1e-11,
            ..BassCalibrationConfig::default()
        },
    );
    assert_eq!(strict_fail.unwrap_err(), BassMotError::NotConverged);

    // (b) Multi-period MOT must reject stalled KKT gradient above requested spec.tolerance
    // (strictly inside (1e-11, 1e-7), never relaxing 1e-11 to 1e-7).
    let margs = strict_convex_order_marginals_3p(100.0, 0.0);
    let mut mot_mid = None;
    for iters in 1..=25 {
        let loose = solve_multiperiod_mot_bounds(
            &MultiPeriodMotSpec {
                marginals: margs.clone(),
                epsilon: 0.005,
                max_iterations: iters,
                tolerance: 1e-7,
                certify_lp: false,
            },
            &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 100.0 },
        );
        if loose.is_ok() {
            let strict = solve_multiperiod_mot_bounds(
                &MultiPeriodMotSpec {
                    marginals: margs.clone(),
                    epsilon: 0.005,
                    max_iterations: iters,
                    tolerance: 1e-12,
                    certify_lp: false,
                },
                &MultiPeriodMotPayoff::ArithmeticAsianCall { strike: 100.0 },
            );
            if matches!(strict, Err(BassMotError::NotConverged)) {
                mot_mid = Some(iters);
                break;
            }
        }
    }
    assert!(
        mot_mid.is_some(),
        "expected an iteration budget accepted at tol=1e-7 and rejected at tol=1e-12"
    );
}
