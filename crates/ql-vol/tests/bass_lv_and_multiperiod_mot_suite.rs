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
fn bass_mc_preserves_raw_path_counts_weights_and_antithetic_error() {
    let c = Dual2::<1>::from_value;
    let slices = [0.25, 0.5].map(|t| BassMarginalSlice::FlatVol {
        expiry: c(t),
        vol: c(0.25),
    });
    let surf = BassLocalVolSurface::calibrate(c(100.), &slices, &BassCalibrationConfig::default())
        .unwrap();
    let x = Dual2::variable(1., 0);
    // Payoffs 1, 2, … give pair means 1.5 and 3.5, each with half-difference −0.5.
    for (n, variance) in [(1, 0_f64), (2, 0.), (3, 7. / 12.), (4, 1.), (5, 0.73)] {
        let calls = std::cell::Cell::new(0);
        let result = surf
            .price_payoff_mc(
                |_| {
                    calls.set(calls.get() + 1);
                    x * x * calls.get() as f64
                },
                n,
                42,
            )
            .unwrap();
        assert_eq!(calls.get(), n);
        let mean = (n + 1) as f64 * 0.5;
        assert_eq!(result.price.val, mean);
        assert_eq!(result.price.d1[0], 2. * mean);
        assert_eq!(result.price.d2[0][0], 2. * mean);
        assert!((result.std_error - variance.sqrt()).abs() < 1e-14);
    }

    for amount in [f64::from_bits(1), f64::MAX] {
        for n in [1, 4, 5] {
            let result = surf.price_payoff_mc(|_| c(amount), n, 42).unwrap();
            assert_eq!(result.price.val, amount);
            assert_eq!(result.std_error, 0.);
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
    // Cover both convolution directions without crossing PCHIP knots.
    type J = ql_ad::Jet1<Dual2<1>>;
    for theta in [th0, 0.051] {
        let nested = eval_bass(J::variable(Dual2::variable(theta, 0)), J::from_f64(rh0));
        let [up, dn] = [theta + h_d1, theta - h_d1]
            .map(|th| eval_bass(Dual2::<1>::variable(th, 0), Dual2::from_value(rh0)));
        for i in 0..3 {
            let third = nested[i].dv.d2[0][0];
            let fd = (up[i].d2[0][0] - dn[i].d2[0][0]) / (2. * h_d1);
            assert!(
                (third - fd).abs() < 1e-5 * (1. + fd.abs()),
                "{theta} {i} {third} {fd}"
            );
        }
    }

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
            assert!(
                (d2_out[i].d2[0][0] - fd_thth).abs() < 2e-4 * (1.0 + fd_thth.abs()),
                "Bass Dual2 primal fd d2/dtheta2[{i}]: ad={}, fd={fd_thth}",
                d2_out[i].d2[0][0]
            );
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
fn changing_middle_mass_preserves_terminal_call_through_third_order() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let shift = J::variable(Dual2::variable(0., 0));
    let spec = MultiPeriodMotSpec {
        marginals: strict_convex_order_marginals_3p(J::from_f64(100.), shift),
        epsilon: J::one(),
        max_iterations: 200,
        tolerance: 1e-12,
        certify_lp: false,
    };
    let report =
        solve_multiperiod_mot_bounds_with_payoff(&spec, |path| (path[2] - 100.).max_val(J::zero()))
            .unwrap();
    // The terminal call is worth 20 × .23 + 45 × .12 under every plan.
    for pv in [
        report.lower_primal_expectation,
        report.upper_primal_expectation,
    ] {
        assert!((pv.val() - 10.).abs() < 1e-10);
        assert!(pv.dv.d2[0][0].abs() < 1e-8, "{pv:?}");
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
fn essvi_bass_requires_strict_calendar_order_between_and_beyond_grid_knots() {
    let cfg = BassCalibrationConfig {
        grid_size: 15,
        quad_order: 17,
        z_max: 4.,
        ..Default::default()
    };
    let smile = |expiry, theta, rho, psi| BassMarginalSlice::Essvi {
        expiry,
        theta,
        rho,
        psi,
    };
    let flat = |expiry: f64, theta: f64| BassMarginalSlice::FlatVol {
        expiry,
        vol: (theta / expiry).sqrt(),
    };
    let calibrate = |a, b| BassLocalVolSurface::calibrate(1., &[a, b], &cfg);
    // At k = -0.162 the second slice is below the first by 7.98e-8,
    // despite increasing ATM variance and both asymptotic wing slopes.
    let rho = 0.256_730_226_302_825_6;
    let w = |theta: f64, rho: f64, x: f64| {
        0.5 * (theta
            + rho * x
            + ((x + rho * theta).powi(2) + (1. - rho * rho) * theta * theta).sqrt())
    };
    assert!(w(0.044, rho, -0.162 * 0.2) < w(0.04, 0., -0.162 * 0.1) - 7e-8);
    let first = smile(0.5, 1. / 32., 0.5, 1. / 256.);
    let second = |rho| smile(1., 1. / 16., rho, 10. / 256.);
    // Θ = 2 and Φ = 5. At rho2 = 3/4 the squared skew change is
    // (10 rho2 - 1/2)^2 = (Θ - 1)(Θ Φ² - 1) = 49, a tangency.
    calibrate(first.clone(), second(0.75_f64.next_down())).unwrap();
    calibrate(flat(0.5, 0.04), smile(1., 0.08, 0.3, 0.002)).unwrap();
    for (a, b) in [
        (smile(0.5, 0.04, 0., 0.1), smile(1., 0.044, rho, 0.2)),
        (first.clone(), second(0.75)),
        (first, second(0.75_f64.next_up())),
        // A flat terminal smile cannot dominate a positive wing slope.
        (smile(0.5, 0.04, 0., 0.002), flat(1., 0.08)),
        // The second smile reaches theta (1-rho²) = 0.0728 at k = -24.
        (flat(0.5, 0.0729), smile(1., 0.08, 0.3, 0.002)),
    ] {
        assert_eq!(
            calibrate(a, b).unwrap_err(),
            BassMotError::ConvexOrderViolation
        );
    }
}

#[test]
fn bass_strip_calendars_check_interior_minima_and_tail_orders() {
    let cfg = BassCalibrationConfig {
        grid_size: 15,
        quad_order: 17,
        z_max: 4.,
        ..Default::default()
    };
    let calibrate = |a, b| BassLocalVolSurface::calibrate(1., &[a, b], &cfg);
    let strip = |expiry, strikes: Vec<f64>| BassMarginalSlice::ImpliedVolStrip {
        expiry,
        implied_vols: vec![0.2; strikes.len()],
        strikes,
    };
    let strikes = vec![0.7, 0.8, 0.9, 1., 1.1, 1.2, 1.3];
    let prices = vec![
        0.30322095009684724,
        0.21109114475890522,
        0.12007245728652217,
        0.056709814709169575,
        0.02890568957030766,
        0.015204125178557341,
        0.00499700106318703,
    ];
    for (&k, &c) in strikes.iter().zip(&prices) {
        assert!(c > black76_undiscounted(1., k, 0.2, 0.5, true));
    }
    // Integrating the two linear CDFs to their intersection at 0.9749000147
    // gives a negative calendar spread of -3.01224e-7.
    let earlier = strip(0.5, strikes.clone());
    let later = BassMarginalSlice::CallPriceStrip {
        expiry: 1.,
        strikes,
        call_prices: prices,
    };
    assert_eq!(
        calibrate(earlier, later).unwrap_err(),
        BassMotError::ConvexOrderViolation
    );

    let flat = |expiry| BassMarginalSlice::FlatVol { expiry, vol: 0.2 };
    let smile = |expiry, psi| BassMarginalSlice::Essvi {
        expiry,
        theta: expiry * 0.04,
        rho: -0.2,
        psi,
    };
    let wide = |expiry| strip(expiry, vec![0.6, 0.8, 1., 1.2, 1.4]);
    // At K=50 the earlier Black log-call is -390.16, the later exponential
    // wing is -463.63. At K=0.01 the earlier power-law log-put is -207.73
    // and the later Black log-put is -276.21.
    for (a, b) in [
        (flat(0.5), wide(1.)),
        (wide(0.5), flat(1.)),
        (smile(0.5, 0.001), wide(1.)),
        (wide(0.5), smile(1., 0.001)),
    ] {
        assert_eq!(
            calibrate(a, b).unwrap_err(),
            BassMotError::ConvexOrderViolation
        );
    }
    calibrate(wide(0.5), smile(1., 0.1)).unwrap();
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

#[test]
fn regression_r6_deep_itm_low_vol_put_call_parity_and_seam_smoothness() {
    let forward = 100.0;
    let cfg = BassCalibrationConfig::default();

    // 1. Marginal call prices across vol = 20% and low-vol 2% on all three branches:
    //    slice 0 (None), slice 1 (Some, use_z0_split = false: T_prev=0.25 < dt=0.75),
    //    slice 2 (Some, use_z0_split = true: T_prev=1.00 > dt=0.25).
    let strikes = [
        1e-12, 1e-6, 1.0, 30.0, 80.0, 95.0, 97.0, 99.9, 100.0, 100.1, 150.0,
    ];
    for &vol in &[0.20_f64, 0.02_f64] {
        let expiries = [0.25_f64, 1.00_f64, 1.25_f64];
        let slices: Vec<_> = expiries
            .iter()
            .map(|&expiry| BassMarginalSlice::FlatVol { expiry, vol })
            .collect();
        let surf = BassLocalVolSurface::calibrate(forward, &slices, &cfg)
            .expect("flat-vol calibration must succeed");

        for (slice_idx, &expiry) in expiries.iter().enumerate() {
            let mut prices = Vec::with_capacity(strikes.len());
            for &k in &strikes {
                let c = surf.marginal_call_price(slice_idx, k).unwrap();
                let bs = black76_undiscounted(forward, k, vol, expiry, true);
                let intrinsic = (forward - k).max(0.0);
                assert!(
                    c.is_finite()
                        && c >= intrinsic - 1e-11 * forward
                        && c <= forward + 1e-11 * forward,
                    "call bound violated vol={vol} slice={slice_idx} K={k}: c={c}, intrinsic={intrinsic}"
                );
                assert!(
                    (c - bs).abs() < 1e-8 * forward.max(1.0),
                    "BS mismatch vol={vol} slice={slice_idx} K={k}: bass={c}, bs={bs}"
                );
                prices.push(c);
            }
            // Monotonicity dC/dK in [-1, 0] and discrete convexity d2C/dK2 >= 0.
            let mut slopes = Vec::with_capacity(strikes.len() - 1);
            for i in 0..strikes.len() - 1 {
                let dk = strikes[i + 1] - strikes[i];
                let slope = (prices[i + 1] - prices[i]) / dk;
                // Account for f64 ulp(forward) / dk cancellation when dk = 1e-6.
                let slope_tol = (1e-9_f64).max(1e-13 * forward / dk);
                assert!(
                    (-1.0 - slope_tol..=slope_tol).contains(&slope),
                    "monotone violation vol={vol} slice={slice_idx} K=[{}, {}]: slope={slope}",
                    strikes[i],
                    strikes[i + 1]
                );
                slopes.push(slope);
            }
            for i in 0..slopes.len() - 1 {
                let dk_min = (strikes[i + 1] - strikes[i]).min(strikes[i + 2] - strikes[i + 1]);
                let cvx_tol = (1e-8_f64).max(2e-13 * forward / dk_min);
                assert!(
                    slopes[i + 1] >= slopes[i] - cvx_tol,
                    "convexity violation vol={vol} slice={slice_idx} idx={i}: {} < {}",
                    slopes[i + 1],
                    slopes[i]
                );
            }

            // Smooth C^2 transition across both z_star == 0.0 and z_star == -3.0 (put-call parity seam).
            let surf_d2 = BassLocalVolSurface::calibrate(
                Dual2::<1>::from_f64(forward),
                &expiries
                    .iter()
                    .map(|&e| BassMarginalSlice::FlatVol {
                        expiry: Dual2::from_f64(e),
                        vol: Dual2::from_f64(vol),
                    })
                    .collect::<Vec<_>>(),
                &cfg,
            )
            .unwrap();
            for &z_seam in &[0.0_f64, -3.0_f64] {
                let k_seam =
                    forward * (-0.5 * vol * vol * expiry + vol * expiry.sqrt() * z_seam).exp();
                let eps = 1e-5 * k_seam;
                let c_lo = surf_d2
                    .marginal_call_price(slice_idx, Dual2::variable(k_seam - eps, 0))
                    .unwrap();
                let c_at = surf_d2
                    .marginal_call_price(slice_idx, Dual2::variable(k_seam, 0))
                    .unwrap();
                let c_hi = surf_d2
                    .marginal_call_price(slice_idx, Dual2::variable(k_seam + eps, 0))
                    .unwrap();
                let fd_d1 = (c_hi.val - c_lo.val) / (2.0 * eps);
                let fd_d2 = (c_hi.val - 2.0 * c_at.val + c_lo.val) / (eps * eps);
                assert!(
                    (c_at.d1[0] - fd_d1).abs() < 1e-7 * (1.0 + fd_d1.abs()),
                    "seam z={z_seam} d1 jump vol={vol} slice={slice_idx}: ad={}, fd={fd_d1}",
                    c_at.d1[0]
                );
                assert!(
                    (c_at.d2[0][0] - fd_d2).abs() < 1e-4 * (1.0 + fd_d2.abs()),
                    "seam z={z_seam} d2 jump vol={vol} slice={slice_idx}: ad={}, fd={fd_d2}",
                    c_at.d2[0][0]
                );
                assert!(
                    c_lo.d2[0][0] >= -1e-12 && c_at.d2[0][0] >= -1e-12 && c_hi.d2[0][0] >= -1e-12,
                    "negative gamma near seam z={z_seam} vol={vol} slice={slice_idx}"
                );
            }
        }

        // 2. Forward-start calls across kappa in [0.0, 1e-8, 1e-4, 0.05, 0.10, 0.50, 1.0, 1.5]
        //    on both (0->1, dt=0.75, use_z0_split=false) and (1->2, dt=0.25, use_z0_split=true).
        let kappas = [0.0, 1e-8, 1e-4, 0.05, 0.10, 0.50, 1.0, 1.5];
        for (s_idx, e_idx, dt) in [(0, 1, 0.75_f64), (1, 2, 0.25_f64)] {
            let mut fs_prices = Vec::with_capacity(kappas.len());
            for &kappa in &kappas {
                let c = surf.price_forward_start_call(s_idx, e_idx, kappa).unwrap();
                let bs = if kappa == 0.0 {
                    1.0
                } else {
                    black76_undiscounted(1.0, kappa, vol, dt, true)
                };
                let intrinsic = (1.0 - kappa).max(0.0);
                assert!(
                    c.is_finite() && c >= intrinsic - 1e-12 && c <= 1.0 + 1e-12,
                    "forward-start bound violated vol={vol} [{s_idx}->{e_idx}] k={kappa}: c={c}"
                );
                assert!(
                    (c - bs).abs() < 1e-8,
                    "forward-start BS mismatch vol={vol} [{s_idx}->{e_idx}] k={kappa}: bass={c}, bs={bs}"
                );
                if kappa <= 1e-4 {
                    assert!(
                        (c - (1.0 - kappa)).abs() < 1e-12,
                        "forward-start 1-kappa limit failed vol={vol} [{s_idx}->{e_idx}] k={kappa}: c={c}"
                    );
                }
                fs_prices.push(c);
            }
            for i in 0..kappas.len() - 1 {
                let dk = kappas[i + 1] - kappas[i];
                let slope = (fs_prices[i + 1] - fs_prices[i]) / dk;
                let slope_tol = (1e-9_f64).max(1e-13 / dk);
                assert!(
                    (-1.0 - slope_tol..=slope_tol).contains(&slope),
                    "forward-start monotone violation vol={vol} [{s_idx}->{e_idx}] k=[{}, {}]: slope={slope}",
                    kappas[i],
                    kappas[i + 1]
                );
            }
        }
    }

    // 3. Skewed non-linear eSSVI seam smoothness across z_star == -3.0 and z_star == 0.0
    //    (slices 0, 1, 2 & forward-start), strict convexity, and strict (F - K)^+ <= C <= F bounds.
    let essvi_slices = [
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
            expiry: 1.00,
            theta: 0.064,
            rho: -0.38,
            psi: 0.28,
        },
    ];
    let essvi_d1 = BassLocalVolSurface::calibrate(
        Dual::<1>::from_f64(forward),
        &[
            BassMarginalSlice::Essvi {
                expiry: Dual::from_f64(0.25),
                theta: Dual::from_f64(0.015),
                rho: Dual::from_f64(-0.45),
                psi: Dual::from_f64(0.14),
            },
            BassMarginalSlice::Essvi {
                expiry: Dual::from_f64(0.75),
                theta: Dual::from_f64(0.048),
                rho: Dual::from_f64(-0.40),
                psi: Dual::from_f64(0.24),
            },
            BassMarginalSlice::Essvi {
                expiry: Dual::from_f64(1.00),
                theta: Dual::from_f64(0.064),
                rho: Dual::from_f64(-0.38),
                psi: Dual::from_f64(0.28),
            },
        ],
        &cfg,
    )
    .unwrap();
    let essvi_f64 = BassLocalVolSurface::calibrate(forward, &essvi_slices, &cfg).unwrap();
    // Calibrate Dual2<2> with lane 0 = slice-0 theta (0.015) and lane 1 = strike to check
    // continuity of dC/dK, d2C/dK2, dC/dtheta, d2C/dtheta2 across z_star = -3.0 and z_star = 0.0.
    let essvi_d2_th0 = BassLocalVolSurface::calibrate(
        Dual2::<2>::from_f64(forward),
        &[
            BassMarginalSlice::Essvi {
                expiry: Dual2::from_f64(0.25),
                theta: Dual2::variable(0.015, 0),
                rho: Dual2::from_f64(-0.45),
                psi: Dual2::from_f64(0.14),
            },
            BassMarginalSlice::Essvi {
                expiry: Dual2::from_f64(0.75),
                theta: Dual2::from_f64(0.048),
                rho: Dual2::from_f64(-0.40),
                psi: Dual2::from_f64(0.24),
            },
            BassMarginalSlice::Essvi {
                expiry: Dual2::from_f64(1.00),
                theta: Dual2::from_f64(0.064),
                rho: Dual2::from_f64(-0.38),
                psi: Dual2::from_f64(0.28),
            },
        ],
        &cfg,
    )
    .unwrap();
    let find_strike_for_delta = |slice_idx: usize, target_d1: f64| -> f64 {
        let (mut lo_k, mut hi_k) = (10.0_f64, 140.0_f64);
        for _ in 0..64 {
            let mid = 0.5 * (lo_k + hi_k);
            let d1 = essvi_d1
                .marginal_call_price(slice_idx, Dual::variable(mid, 0))
                .unwrap()
                .d[0];
            if d1 < target_d1 {
                lo_k = mid;
            } else {
                hi_k = mid;
            }
        }
        0.5 * (lo_k + hi_k)
    };
    let k0_essvi = find_strike_for_delta(0, -0.5);
    let km3_essvi = find_strike_for_delta(0, -1.0 + (-3.0_f64).norm_cdf());
    for &(label, k_seam) in &[
        ("z=-3", km3_essvi),
        ("K=37.006578055927", 37.006578055927_f64),
        ("z=0", k0_essvi),
        ("K=forward", forward),
    ] {
        let step = 1e-9 * k_seam;
        let c_lo = essvi_d2_th0
            .marginal_call_price(0, Dual2::variable(k_seam - step, 1))
            .unwrap();
        let c_at = essvi_d2_th0
            .marginal_call_price(0, Dual2::variable(k_seam, 1))
            .unwrap();
        let c_hi = essvi_d2_th0
            .marginal_call_price(0, Dual2::variable(k_seam + step, 1))
            .unwrap();
        assert!(
            (c_hi.d1[1] - c_lo.d1[1]).abs() < 1e-6 * (1.0 + c_at.d1[1].abs()),
            "eSSVI {label} dC/dK jump: lo={}, hi={}",
            c_lo.d1[1],
            c_hi.d1[1]
        );
        assert!(
            (c_hi.d1[0] - c_lo.d1[0]).abs() < 1e-6 * (1.0 + c_at.d1[0].abs()),
            "eSSVI {label} dC/dtheta jump: lo={}, hi={}",
            c_lo.d1[0],
            c_hi.d1[0]
        );
        assert!(
            (c_hi.d2[0][0] - c_lo.d2[0][0]).abs() < 1e-6 * (1.0 + c_at.d2[0][0].abs()),
            "eSSVI {label} d2C/dtheta2 jump: lo={}, hi={}",
            c_lo.d2[0][0],
            c_hi.d2[0][0]
        );
        assert!(
            (c_hi.d2[1][1] - c_lo.d2[1][1]).abs() < 1e-6 * (1.0 + c_at.d2[1][1].abs()),
            "eSSVI {label} d2C/dK2 jump: lo={}, hi={}",
            c_lo.d2[1][1],
            c_hi.d2[1][1]
        );
        let eps_fd = 1e-5 * k_seam;
        let p_m = essvi_f64.marginal_call_price(0, k_seam - eps_fd).unwrap();
        let p_0 = essvi_f64.marginal_call_price(0, k_seam).unwrap();
        let p_p = essvi_f64.marginal_call_price(0, k_seam + eps_fd).unwrap();
        let fd1 = (p_p - p_m) / (2.0 * eps_fd);
        let fd2 = (p_p - 2.0 * p_0 + p_m) / (eps_fd * eps_fd);
        assert!(
            (c_at.d1[1] - fd1).abs() < 1e-7 * (1.0 + fd1.abs()),
            "eSSVI {label} d1 FD mismatch: ad={}, fd={fd1}",
            c_at.d1[1]
        );
        assert!(
            (c_at.d2[1][1] - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
            "eSSVI {label} d2 FD mismatch (gamma spike): ad={}, fd={fd2}",
            c_at.d2[1][1]
        );
        assert!(
            c_at.d2[1][1] >= 0.0 && fd2 >= 0.0,
            "eSSVI {label} negative gamma: ad={}, fd={fd2}",
            c_at.d2[1][1]
        );
    }
    // Check seam z_star = 0.0 on slices 1 & 2, strict convexity at counterexample strikes,
    // and strict (F - K)^+ <= C <= F bounds down to K = 1e-12 across slices 0, 1, 2.
    let essvi_counterexample_strikes: [&[f64]; 3] = [
        &[1e-12, 1e-6, 5.0, 10.0, 37.006578055927, 38.6970],
        &[1e-12, 1e-6, 4.0545, 5.0, 10.0],
        &[1e-12, 1e-6, 5.0, 8.5990, 10.0],
    ];
    for (slice_idx, ks) in essvi_counterexample_strikes.iter().enumerate() {
        let k_med = find_strike_for_delta(slice_idx, -0.5);
        for &k_seam in &[k_med, forward] {
            let step = 1e-9 * k_seam;
            let c_lo = essvi_d2_th0
                .marginal_call_price(slice_idx, Dual2::variable(k_seam - step, 1))
                .unwrap();
            let c_at = essvi_d2_th0
                .marginal_call_price(slice_idx, Dual2::variable(k_seam, 1))
                .unwrap();
            let c_hi = essvi_d2_th0
                .marginal_call_price(slice_idx, Dual2::variable(k_seam + step, 1))
                .unwrap();
            assert!(
                (c_hi.d1[1] - c_lo.d1[1]).abs() < 1e-6 * (1.0 + c_at.d1[1].abs())
                    && (c_hi.d2[1][1] - c_lo.d2[1][1]).abs() < 1e-6 * (1.0 + c_at.d2[1][1].abs())
                    && (c_hi.d1[0] - c_lo.d1[0]).abs() < 1e-6 * (1.0 + c_at.d1[0].abs())
                    && (c_hi.d2[0][0] - c_lo.d2[0][0]).abs() < 1e-6 * (1.0 + c_at.d2[0][0].abs()),
                "eSSVI slice {slice_idx} K={k_seam} seam jump"
            );
        }
        for &k in *ks {
            let c_d2 = essvi_d2_th0
                .marginal_call_price(slice_idx, Dual2::variable(k, 1))
                .unwrap();
            let intrinsic = (forward - k).max(0.0);
            assert!(
                c_d2.val.is_finite() && c_d2.val >= intrinsic && c_d2.val <= forward,
                "eSSVI slice {slice_idx} K={k} bound violated: c={}, intrinsic={intrinsic}, F={forward}",
                c_d2.val
            );
            assert!(
                (-1.0 - 1e-12..=1e-12).contains(&c_d2.d1[1]),
                "eSSVI slice {slice_idx} K={k} dC/dK out of [-1,0]: {}",
                c_d2.d1[1]
            );
            assert!(
                c_d2.d2[1][1] >= 0.0,
                "eSSVI slice {slice_idx} K={k} negative Dual2 gamma: {}",
                c_d2.d2[1][1]
            );
            if k >= 1.0 {
                let h = 1e-4 * k;
                let pm = essvi_f64.marginal_call_price(slice_idx, k - h).unwrap();
                let p0 = essvi_f64.marginal_call_price(slice_idx, k).unwrap();
                let pp = essvi_f64.marginal_call_price(slice_idx, k + h).unwrap();
                let fd2 = (pp - 2.0 * p0 + pm) / (h * h);
                assert!(
                    fd2 >= -1e-9,
                    "eSSVI slice {slice_idx} K={k} negative primal FD gamma: {fd2}"
                );
            }
        }
    }
    // Deep-ITM & full-grid eSSVI forward-start monotonicity, bounds, and kappa = 1.0 seam.
    let fs_kappas = [0.0, 1e-8, 1e-4, 0.05, 0.50, 0.99, 1.0, 1.01, 1.5];
    let mut prev_fs = f64::INFINITY;
    for &kappa in &fs_kappas {
        let c = essvi_f64.price_forward_start_call(0, 1, kappa).unwrap();
        assert!(
            c.is_finite() && c >= (1.0 - kappa).max(0.0) && c <= 1.0,
            "eSSVI forward-start bound violated k={kappa}: c={c}"
        );
        assert!(c <= prev_fs + 1e-12);
        prev_fs = c;
    }
    {
        let step = 1e-9_f64;
        let fs_lo = essvi_d2_th0
            .price_forward_start_call(0, 1, Dual2::variable(1.0 - step, 1))
            .unwrap();
        let fs_at = essvi_d2_th0
            .price_forward_start_call(0, 1, Dual2::variable(1.0, 1))
            .unwrap();
        let fs_hi = essvi_d2_th0
            .price_forward_start_call(0, 1, Dual2::variable(1.0 + step, 1))
            .unwrap();
        assert!(
            (fs_hi.d1[1] - fs_lo.d1[1]).abs() < 1e-6 * (1.0 + fs_at.d1[1].abs())
                && (fs_hi.d2[1][1] - fs_lo.d2[1][1]).abs() < 1e-6 * (1.0 + fs_at.d2[1][1].abs())
                && (fs_hi.d1[0] - fs_lo.d1[0]).abs() < 1e-6 * (1.0 + fs_at.d1[0].abs())
                && (fs_hi.d2[0][0] - fs_lo.d2[0][0]).abs() < 1e-6 * (1.0 + fs_at.d2[0][0].abs()),
            "eSSVI forward-start kappa=1.0 seam jump"
        );
    }

    // 3b. High-vol skewed eSSVI: vol = 0.80 marginal_call_price (strict d2C/dK2 >= 0 down to 1e-12)
    //     and vol = 0.60 price_forward_start_call (dC/dkappa in [-1, 0], d2C/dkappa2 >= 0, C >= (1-k)^+).
    {
        let expiries_hv = [0.25_f64, 1.00_f64, 1.25_f64];
        let make_hv_essvi = |vol: f64| -> Vec<BassMarginalSlice<Dual2<1>>> {
            expiries_hv
                .iter()
                .map(|&t| {
                    let th = vol * vol * t;
                    BassMarginalSlice::Essvi {
                        expiry: Dual2::from_f64(t),
                        theta: Dual2::from_f64(th),
                        rho: Dual2::from_f64(-0.45),
                        psi: Dual2::from_f64(0.8 * th.sqrt()),
                    }
                })
                .collect()
        };
        let surf_hv80 = BassLocalVolSurface::calibrate(
            Dual2::<1>::from_f64(forward),
            &make_hv_essvi(0.80),
            &cfg,
        )
        .unwrap();
        for slice_idx in 0..3 {
            for &k in &[1e-12_f64, 1e-6, 0.60, 1.00, 100.0] {
                let c = surf_hv80
                    .marginal_call_price(slice_idx, Dual2::variable(k, 0))
                    .unwrap();
                let intrinsic = (forward - k).max(0.0);
                assert!(
                    c.val.is_finite() && c.val >= intrinsic && c.val <= forward,
                    "hv80 eSSVI slice {slice_idx} K={k} bound violated: c={}, intrinsic={intrinsic}",
                    c.val
                );
                assert!(
                    (-1.0 - 1e-12..=1e-12).contains(&c.d1[0]),
                    "hv80 eSSVI slice {slice_idx} K={k} delta out of [-1,0]: {}",
                    c.d1[0]
                );
                assert!(
                    c.d2[0][0] >= 0.0,
                    "hv80 eSSVI slice {slice_idx} K={k} negative gamma: {}",
                    c.d2[0][0]
                );
                if k >= 0.5 {
                    let h = 1e-4 * k;
                    let cm = surf_hv80
                        .marginal_call_price(slice_idx, Dual2::from_f64(k - h))
                        .unwrap()
                        .val;
                    let cp = surf_hv80
                        .marginal_call_price(slice_idx, Dual2::from_f64(k + h))
                        .unwrap()
                        .val;
                    let fd2 = (cp - 2.0 * c.val + cm) / (h * h);
                    assert!(
                        fd2 >= -1e-9 && (c.d2[0][0] - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
                        "hv80 eSSVI slice {slice_idx} K={k} FD gamma mismatch: ad={}, fd={fd2}",
                        c.d2[0][0]
                    );
                }
            }
        }

        let surf_hv60 = BassLocalVolSurface::calibrate(
            Dual2::<1>::from_f64(forward),
            &make_hv_essvi(0.60),
            &cfg,
        )
        .unwrap();
        for (s_idx, e_idx) in [(0, 1), (1, 2)] {
            for &kappa in &[1e-4_f64, 0.020, 0.50, 1.0] {
                let fs = surf_hv60
                    .price_forward_start_call(s_idx, e_idx, Dual2::variable(kappa, 0))
                    .unwrap();
                let intrinsic = (1.0 - kappa).max(0.0);
                assert!(
                    fs.val.is_finite() && fs.val >= intrinsic && fs.val <= 1.0,
                    "hv60 eSSVI FS [{s_idx}->{e_idx}] k={kappa} bound violated: c={}",
                    fs.val
                );
                assert!(
                    (-1.0 - 1e-12..=1e-12).contains(&fs.d1[0]),
                    "hv60 eSSVI FS [{s_idx}->{e_idx}] k={kappa} dC/dkappa out of [-1,0]: {}",
                    fs.d1[0]
                );
                assert!(
                    fs.d2[0][0] >= 0.0,
                    "hv60 eSSVI FS [{s_idx}->{e_idx}] k={kappa} negative gamma: {}",
                    fs.d2[0][0]
                );
                let hk = (1e-4 * kappa).max(1e-6);
                let fm = surf_hv60
                    .price_forward_start_call(s_idx, e_idx, Dual2::from_f64(kappa - hk))
                    .unwrap()
                    .val;
                let fp = surf_hv60
                    .price_forward_start_call(s_idx, e_idx, Dual2::from_f64(kappa + hk))
                    .unwrap()
                    .val;
                let fd1 = (fp - fm) / (2.0 * hk);
                let fd2 = (fp - 2.0 * fs.val + fm) / (hk * hk);
                assert!(
                    (fs.d1[0] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
                    "hv60 eSSVI FS [{s_idx}->{e_idx}] k={kappa} d1 FD mismatch: ad={}, fd={fd1}",
                    fs.d1[0]
                );
                if kappa >= 0.01 {
                    assert!(
                        fd2 >= -1e-9 && (fs.d2[0][0] - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
                        "hv60 eSSVI FS [{s_idx}->{e_idx}] k={kappa} d2 FD mismatch: ad={}, fd={fd2}",
                        fs.d2[0][0]
                    );
                }
            }
        }
    }

    // 3c. ImpliedVolStrip (strikes = [70..135]): strict (F - K)^+ <= C <= F and d2C/dK2 >= 0 at K = 1e-12.
    {
        let strip_k: Vec<Dual2<1>> = [70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 135.0]
            .into_iter()
            .map(Dual2::from_f64)
            .collect();
        let iv0: Vec<Dual2<1>> = [0.25, 0.23, 0.21, 0.20, 0.195, 0.195, 0.20]
            .into_iter()
            .map(Dual2::from_f64)
            .collect();
        let iv1: Vec<Dual2<1>> = [0.27, 0.25, 0.23, 0.22, 0.215, 0.215, 0.22]
            .into_iter()
            .map(Dual2::from_f64)
            .collect();
        let strip_surf = BassLocalVolSurface::calibrate(
            Dual2::<1>::from_f64(forward),
            &[
                BassMarginalSlice::ImpliedVolStrip {
                    expiry: Dual2::from_f64(0.5),
                    strikes: strip_k.clone(),
                    implied_vols: iv0,
                },
                BassMarginalSlice::ImpliedVolStrip {
                    expiry: Dual2::from_f64(1.0),
                    strikes: strip_k,
                    implied_vols: iv1,
                },
            ],
            &cfg,
        )
        .unwrap();
        for slice_idx in 0..2 {
            for &k in &[1e-12_f64, 1e-6, 1.0, 100.0] {
                let c = strip_surf
                    .marginal_call_price(slice_idx, Dual2::variable(k, 0))
                    .unwrap();
                let intrinsic = (forward - k).max(0.0);
                assert!(
                    c.val.is_finite() && c.val >= intrinsic && c.val <= forward,
                    "ImpliedVolStrip slice {slice_idx} K={k} bound violated: c={}, intrinsic={intrinsic}",
                    c.val
                );
                assert!(
                    (-1.0 - 1e-12..=1e-12).contains(&c.d1[0]) && c.d2[0][0] >= 0.0,
                    "ImpliedVolStrip slice {slice_idx} K={k} invalid derivs: d1={}, d2={}",
                    c.d1[0],
                    c.d2[0][0]
                );
            }
        }
    }

    // 3d. High-vol long-expiry FlatVol (vol = 0.80 and 1.20, expiries = [1.0, 4.0, 5.0]):
    //     adaptive upper tail z_hi = max(upper_slope_z + 10, 10) avoids clipping, matching Black-76 < 1e-11.
    for &vol_hi in &[0.80_f64, 1.20_f64] {
        let expiries_long = [1.0_f64, 4.0_f64, 5.0_f64];
        let slices_long: Vec<_> = expiries_long
            .iter()
            .map(|&expiry| BassMarginalSlice::FlatVol {
                expiry,
                vol: vol_hi,
            })
            .collect();
        let surf_long = BassLocalVolSurface::calibrate(forward, &slices_long, &cfg).unwrap();
        for (slice_idx, &expiry) in expiries_long.iter().enumerate() {
            for &k in &[1e-12_f64, 1e-6, 1.0, 50.0, 100.0, 200.0, 500.0] {
                let c = surf_long.marginal_call_price(slice_idx, k).unwrap();
                let bs = black76_undiscounted(forward, k, vol_hi, expiry, true);
                let intrinsic = (forward - k).max(0.0);
                assert!(
                    c.is_finite() && c >= intrinsic && c <= forward,
                    "high-vol FlatVol vol={vol_hi} slice={slice_idx} K={k} bound violated: c={c}, intrinsic={intrinsic}"
                );
                assert!(
                    (c - bs).abs() < 1e-11,
                    "high-vol FlatVol vol={vol_hi} slice={slice_idx} K={k} Black-76 mismatch: bass={c}, bs={bs}, diff={:+.3e}",
                    c - bs
                );
            }
        }
    }

    // 3e. Skewed eSSVI Dual, Dual2, and TapeVar AD parity wrt (expiry, theta, rho, psi, strike)
    //     at z_star = -3.0 (slice 0) and deep-ITM K = 1e-6 (slice 1).
    {
        let eval_essvi_call =
            |t0_v: f64, th0_v: f64, rh0_v: f64, ps0_v: f64, k_v: f64| -> [f64; 2] {
                let s = BassLocalVolSurface::calibrate(
                    forward,
                    &[
                        BassMarginalSlice::Essvi {
                            expiry: t0_v,
                            theta: th0_v,
                            rho: rh0_v,
                            psi: ps0_v,
                        },
                        BassMarginalSlice::Essvi {
                            expiry: 0.75,
                            theta: 0.048,
                            rho: -0.40,
                            psi: 0.24,
                        },
                    ],
                    &cfg,
                )
                .unwrap();
                [
                    s.marginal_call_price(0, k_v).unwrap(),
                    s.marginal_call_price(1, 1e-6).unwrap(),
                ]
            };
        let (t0_v, th0_v, rh0_v, ps0_v, k_v) = (
            0.25_f64,
            0.015_f64,
            -0.45_f64,
            0.14_f64,
            37.006578055927_f64,
        );
        let surf_e_d1 = BassLocalVolSurface::calibrate(
            Dual::<5>::from_f64(forward),
            &[
                BassMarginalSlice::Essvi {
                    expiry: Dual::variable(t0_v, 0),
                    theta: Dual::variable(th0_v, 1),
                    rho: Dual::variable(rh0_v, 2),
                    psi: Dual::variable(ps0_v, 3),
                },
                BassMarginalSlice::Essvi {
                    expiry: Dual::from_f64(0.75),
                    theta: Dual::from_f64(0.048),
                    rho: Dual::from_f64(-0.40),
                    psi: Dual::from_f64(0.24),
                },
            ],
            &cfg,
        )
        .unwrap();
        let e_d1 = [
            surf_e_d1
                .marginal_call_price(0, Dual::variable(k_v, 4))
                .unwrap(),
            surf_e_d1
                .marginal_call_price(1, Dual::from_f64(1e-6))
                .unwrap(),
        ];
        let surf_e_d2 = BassLocalVolSurface::calibrate(
            Dual2::<5>::from_f64(forward),
            &[
                BassMarginalSlice::Essvi {
                    expiry: Dual2::variable(t0_v, 0),
                    theta: Dual2::variable(th0_v, 1),
                    rho: Dual2::variable(rh0_v, 2),
                    psi: Dual2::variable(ps0_v, 3),
                },
                BassMarginalSlice::Essvi {
                    expiry: Dual2::from_f64(0.75),
                    theta: Dual2::from_f64(0.048),
                    rho: Dual2::from_f64(-0.40),
                    psi: Dual2::from_f64(0.24),
                },
            ],
            &cfg,
        )
        .unwrap();
        let e_d2 = [
            surf_e_d2
                .marginal_call_price(0, Dual2::variable(k_v, 4))
                .unwrap(),
            surf_e_d2
                .marginal_call_price(1, Dual2::from_f64(1e-6))
                .unwrap(),
        ];
        let hs = [1e-4, 1e-5, 1e-4, 1e-4, 1e-4];
        let up = [
            eval_essvi_call(t0_v + hs[0], th0_v, rh0_v, ps0_v, k_v),
            eval_essvi_call(t0_v, th0_v + hs[1], rh0_v, ps0_v, k_v),
            eval_essvi_call(t0_v, th0_v, rh0_v + hs[2], ps0_v, k_v),
            eval_essvi_call(t0_v, th0_v, rh0_v, ps0_v + hs[3], k_v),
            eval_essvi_call(t0_v, th0_v, rh0_v, ps0_v, k_v + hs[4]),
        ];
        let dn = [
            eval_essvi_call(t0_v - hs[0], th0_v, rh0_v, ps0_v, k_v),
            eval_essvi_call(t0_v, th0_v - hs[1], rh0_v, ps0_v, k_v),
            eval_essvi_call(t0_v, th0_v, rh0_v - hs[2], ps0_v, k_v),
            eval_essvi_call(t0_v, th0_v, rh0_v, ps0_v - hs[3], k_v),
            eval_essvi_call(t0_v, th0_v, rh0_v, ps0_v, k_v - hs[4]),
        ];
        let _guard = TapeScope::guard_with_capacity(262_144);
        let vt = TapeScope::with_active(|t| t.input(t0_v));
        let vth = TapeScope::with_active(|t| t.input(th0_v));
        let vrh = TapeScope::with_active(|t| t.input(rh0_v));
        let vps = TapeScope::with_active(|t| t.input(ps0_v));
        let vk = TapeScope::with_active(|t| t.input(k_v));
        let surf_e_tv = BassLocalVolSurface::calibrate(
            TapeVar::from_f64(forward),
            &[
                BassMarginalSlice::Essvi {
                    expiry: vt,
                    theta: vth,
                    rho: vrh,
                    psi: vps,
                },
                BassMarginalSlice::Essvi {
                    expiry: TapeVar::from_f64(0.75),
                    theta: TapeVar::from_f64(0.048),
                    rho: TapeVar::from_f64(-0.40),
                    psi: TapeVar::from_f64(0.24),
                },
            ],
            &cfg,
        )
        .unwrap();
        let e_tv = [
            surf_e_tv.marginal_call_price(0, vk).unwrap(),
            surf_e_tv
                .marginal_call_price(1, TapeVar::from_f64(1e-6))
                .unwrap(),
        ];
        let tv_vars = [vt, vth, vrh, vps, vk];
        for out_i in 0..2 {
            let adj = TapeScope::gradient_from(e_tv[out_i]);
            for lane in 0..5 {
                let fd = (up[lane][out_i] - dn[lane][out_i]) / (2.0 * hs[lane]);
                assert!(
                    (e_d1[out_i].d[lane] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                    "eSSVI Dual[{out_i}] lane {lane}: ad={}, fd={fd}",
                    e_d1[out_i].d[lane]
                );
                assert!(
                    (e_d2[out_i].d1[lane] - e_d1[out_i].d[lane]).abs() < 1e-10,
                    "eSSVI Dual2 d1[{out_i}] lane {lane} mismatch"
                );
                assert!(
                    (adj.gradient(tv_vars[lane]) - e_d1[out_i].d[lane]).abs()
                        < 1e-8 * (1.0 + e_d1[out_i].d[lane].abs()),
                    "eSSVI TapeVar[{out_i}] lane {lane}: tape={}, dual={}",
                    adj.gradient(tv_vars[lane]),
                    e_d1[out_i].d[lane]
                );
            }
        }
    }

    // 4. Full <T: Real> AD (Dual, Dual2, TapeVar) parity vs central FD at deep-ITM (K=10, kappa=0.05)
    //    and near z_star == 0 (for both marginal_call_price and price_forward_start_call),
    //    plus TapeScope::rollback_on_err with 0 leaked ops.
    let vol_ad = 0.20_f64;
    let t0 = 0.25_f64;
    let t1 = 1.00_f64;
    let k_seam = forward * (-0.5 * vol_ad * vol_ad * t1).exp() - 1e-3;
    let kappa_seam = (-0.5 * vol_ad * vol_ad * (t1 - t0)).exp() - 1e-4;

    let eval_call_primal = |f: f64, v: f64, k: f64| -> f64 {
        let s = BassLocalVolSurface::calibrate(
            f,
            &[
                BassMarginalSlice::FlatVol { expiry: t0, vol: v },
                BassMarginalSlice::FlatVol { expiry: t1, vol: v },
            ],
            &cfg,
        )
        .unwrap();
        s.marginal_call_price(1, k).unwrap()
    };
    let eval_fs_primal = |v: f64, kappa: f64| -> f64 {
        let s = BassLocalVolSurface::calibrate(
            forward,
            &[
                BassMarginalSlice::FlatVol { expiry: t0, vol: v },
                BassMarginalSlice::FlatVol { expiry: t1, vol: v },
            ],
            &cfg,
        )
        .unwrap();
        s.price_forward_start_call(0, 1, kappa).unwrap()
    };

    // Dual<3> & Dual2<3> wrt (forward, vol, strike) at deep-ITM K=10.0 and near z_star=0.
    for &k_test in &[10.0_f64, k_seam] {
        let surf_d1 = BassLocalVolSurface::calibrate(
            Dual::<3>::variable(forward, 0),
            &[
                BassMarginalSlice::FlatVol {
                    expiry: Dual::from_f64(t0),
                    vol: Dual::variable(vol_ad, 1),
                },
                BassMarginalSlice::FlatVol {
                    expiry: Dual::from_f64(t1),
                    vol: Dual::variable(vol_ad, 1),
                },
            ],
            &cfg,
        )
        .unwrap();
        let c_d1 = surf_d1
            .marginal_call_price(1, Dual::variable(k_test, 2))
            .unwrap();

        let surf_d2 = BassLocalVolSurface::calibrate(
            Dual2::<3>::variable(forward, 0),
            &[
                BassMarginalSlice::FlatVol {
                    expiry: Dual2::from_f64(t0),
                    vol: Dual2::variable(vol_ad, 1),
                },
                BassMarginalSlice::FlatVol {
                    expiry: Dual2::from_f64(t1),
                    vol: Dual2::variable(vol_ad, 1),
                },
            ],
            &cfg,
        )
        .unwrap();
        let c_d2 = surf_d2
            .marginal_call_price(1, Dual2::variable(k_test, 2))
            .unwrap();

        let hf = 1e-4;
        let hv = 1e-4;
        let hk = 1e-4;
        let c0 = eval_call_primal(forward, vol_ad, k_test);
        let fd_df = (eval_call_primal(forward + hf, vol_ad, k_test)
            - eval_call_primal(forward - hf, vol_ad, k_test))
            / (2.0 * hf);
        let fd_dv = (eval_call_primal(forward, vol_ad + hv, k_test)
            - eval_call_primal(forward, vol_ad - hv, k_test))
            / (2.0 * hv);
        let fd_dk = (eval_call_primal(forward, vol_ad, k_test + hk)
            - eval_call_primal(forward, vol_ad, k_test - hk))
            / (2.0 * hk);
        let fd_d2k = (eval_call_primal(forward, vol_ad, k_test + hk) - 2.0 * c0
            + eval_call_primal(forward, vol_ad, k_test - hk))
            / (hk * hk);

        assert!((c_d1.d[0] - fd_df).abs() < 1e-6 * (1.0 + fd_df.abs()));
        assert!((c_d1.d[1] - fd_dv).abs() < 1e-5 * (1.0 + fd_dv.abs()));
        assert!((c_d1.d[2] - fd_dk).abs() < 1e-6 * (1.0 + fd_dk.abs()));
        assert!((c_d2.d1[0] - c_d1.d[0]).abs() < 1e-10);
        assert!((c_d2.d1[1] - c_d1.d[1]).abs() < 1e-10);
        assert!((c_d2.d1[2] - c_d1.d[2]).abs() < 1e-10);
        assert!(
            (c_d2.d2[2][2] - fd_d2k).abs() < 1e-4 * (1.0 + fd_d2k.abs()),
            "marginal_call_price d2/dK2 mismatch at K={k_test}: ad={}, fd={fd_d2k}",
            c_d2.d2[2][2]
        );
        if (k_test - 10.0).abs() < 1e-12 {
            assert!((c_d1.d[0] - 1.0).abs() < 1e-10);
            assert!((c_d1.d[2] + 1.0).abs() < 1e-10);
            assert!(c_d2.d2[2][2].abs() < 1e-10);
        }

        // Reverse-mode TapeVar parity.
        let _guard = TapeScope::guard_with_capacity(131_072);
        let vf = TapeScope::with_active(|t| t.input(forward));
        let vv = TapeScope::with_active(|t| t.input(vol_ad));
        let vk = TapeScope::with_active(|t| t.input(k_test));
        let surf_tv = BassLocalVolSurface::calibrate(
            vf,
            &[
                BassMarginalSlice::FlatVol {
                    expiry: TapeVar::from_f64(t0),
                    vol: vv,
                },
                BassMarginalSlice::FlatVol {
                    expiry: TapeVar::from_f64(t1),
                    vol: vv,
                },
            ],
            &cfg,
        )
        .unwrap();
        let c_tv = surf_tv.marginal_call_price(1, vk).unwrap();
        let adj = TapeScope::gradient_from(c_tv);
        assert!((adj.gradient(vf) - c_d1.d[0]).abs() < 1e-8 * (1.0 + c_d1.d[0].abs()));
        assert!((adj.gradient(vv) - c_d1.d[1]).abs() < 1e-8 * (1.0 + c_d1.d[1].abs()));
        assert!((adj.gradient(vk) - c_d1.d[2]).abs() < 1e-8 * (1.0 + c_d1.d[2].abs()));
    }

    // Forward-start Dual<2>, Dual2<2>, TapeVar parity at deep-ITM kappa=0.05 and near z_star=0.
    for &kappa_test in &[0.05_f64, kappa_seam] {
        let surf_d1 = BassLocalVolSurface::calibrate(
            Dual::<2>::from_f64(forward),
            &[
                BassMarginalSlice::FlatVol {
                    expiry: Dual::from_f64(t0),
                    vol: Dual::variable(vol_ad, 0),
                },
                BassMarginalSlice::FlatVol {
                    expiry: Dual::from_f64(t1),
                    vol: Dual::variable(vol_ad, 0),
                },
            ],
            &cfg,
        )
        .unwrap();
        let fs_d1 = surf_d1
            .price_forward_start_call(0, 1, Dual::variable(kappa_test, 1))
            .unwrap();

        let surf_d2 = BassLocalVolSurface::calibrate(
            Dual2::<2>::from_f64(forward),
            &[
                BassMarginalSlice::FlatVol {
                    expiry: Dual2::from_f64(t0),
                    vol: Dual2::variable(vol_ad, 0),
                },
                BassMarginalSlice::FlatVol {
                    expiry: Dual2::from_f64(t1),
                    vol: Dual2::variable(vol_ad, 0),
                },
            ],
            &cfg,
        )
        .unwrap();
        let fs_d2 = surf_d2
            .price_forward_start_call(0, 1, Dual2::variable(kappa_test, 1))
            .unwrap();

        let hv = 1e-4;
        let hk = 1e-4;
        let f0 = eval_fs_primal(vol_ad, kappa_test);
        let fd_dv = (eval_fs_primal(vol_ad + hv, kappa_test)
            - eval_fs_primal(vol_ad - hv, kappa_test))
            / (2.0 * hv);
        let fd_dk = (eval_fs_primal(vol_ad, kappa_test + hk)
            - eval_fs_primal(vol_ad, kappa_test - hk))
            / (2.0 * hk);
        let fd_d2k = (eval_fs_primal(vol_ad, kappa_test + hk) - 2.0 * f0
            + eval_fs_primal(vol_ad, kappa_test - hk))
            / (hk * hk);

        assert!((fs_d1.d[0] - fd_dv).abs() < 1e-5 * (1.0 + fd_dv.abs()));
        assert!((fs_d1.d[1] - fd_dk).abs() < 1e-6 * (1.0 + fd_dk.abs()));
        assert!((fs_d2.d1[0] - fs_d1.d[0]).abs() < 1e-10);
        assert!((fs_d2.d1[1] - fs_d1.d[1]).abs() < 1e-10);
        assert!(
            (fs_d2.d2[1][1] - fd_d2k).abs() < 1e-4 * (1.0 + fd_d2k.abs()),
            "forward_start d2/dkappa2 mismatch at kappa={kappa_test}: ad={}, fd={fd_d2k}",
            fs_d2.d2[1][1]
        );
        if (kappa_test - 0.05).abs() < 1e-12 {
            assert!((fs_d1.d[1] + 1.0).abs() < 1e-10);
            assert!(fs_d2.d2[1][1].abs() < 1e-10);
        }

        let _guard = TapeScope::guard_with_capacity(131_072);
        let vv = TapeScope::with_active(|t| t.input(vol_ad));
        let vk = TapeScope::with_active(|t| t.input(kappa_test));
        let surf_tv = BassLocalVolSurface::calibrate(
            TapeVar::from_f64(forward),
            &[
                BassMarginalSlice::FlatVol {
                    expiry: TapeVar::from_f64(t0),
                    vol: vv,
                },
                BassMarginalSlice::FlatVol {
                    expiry: TapeVar::from_f64(t1),
                    vol: vv,
                },
            ],
            &cfg,
        )
        .unwrap();
        let fs_tv = surf_tv.price_forward_start_call(0, 1, vk).unwrap();
        let adj = TapeScope::gradient_from(fs_tv);
        assert!((adj.gradient(vv) - fs_d1.d[0]).abs() < 1e-8 * (1.0 + fs_d1.d[0].abs()));
        assert!((adj.gradient(vk) - fs_d1.d[1]).abs() < 1e-8 * (1.0 + fs_d1.d[1].abs()));

        // TapeScope::rollback_on_err leaves 0 leaked ops on invalid inputs.
        let before = TapeScope::with_active(|t| t.ops.len());
        assert!(
            surf_tv
                .marginal_call_price(1, TapeVar::from_f64(f64::NAN))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
        assert!(
            surf_tv
                .marginal_call_price(9, TapeVar::from_f64(10.0))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
        assert!(
            surf_tv
                .price_forward_start_call(0, 1, TapeVar::from_f64(f64::NAN))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
        assert!(
            surf_tv
                .price_forward_start_call(1, 1, TapeVar::from_f64(0.05))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    }
}

#[test]
fn heat_kernel_small_tau_dual2_has_zero_blowup() {
    let slices_d1 = vec![
        BassMarginalSlice::Essvi {
            expiry: Dual::<1>::from_f64(0.5),
            theta: Dual::<1>::from_f64(0.025),
            rho: Dual::<1>::from_f64(-0.40),
            psi: Dual::<1>::from_f64(0.16),
        },
        BassMarginalSlice::Essvi {
            expiry: Dual::<1>::from_f64(1.0),
            theta: Dual::<1>::from_f64(0.065),
            rho: Dual::<1>::from_f64(-0.35),
            psi: Dual::<1>::from_f64(0.26),
        },
    ];
    let slices_d2 = vec![
        BassMarginalSlice::Essvi {
            expiry: Dual2::<1>::from_f64(0.5),
            theta: Dual2::<1>::from_f64(0.025),
            rho: Dual2::<1>::from_f64(-0.40),
            psi: Dual2::<1>::from_f64(0.16),
        },
        BassMarginalSlice::Essvi {
            expiry: Dual2::<1>::from_f64(1.0),
            theta: Dual2::<1>::from_f64(0.065),
            rho: Dual2::<1>::from_f64(-0.35),
            psi: Dual2::<1>::from_f64(0.26),
        },
    ];
    let cfg = BassCalibrationConfig::default();
    let surf_d1 =
        BassLocalVolSurface::calibrate(Dual::<1>::from_f64(100.0), &slices_d1, &cfg).unwrap();
    let surf_d2 =
        BassLocalVolSurface::calibrate(Dual2::<1>::from_f64(100.0), &slices_d2, &cfg).unwrap();

    // Compare Dual2 d/dt and d^2/dt^2 as tau = T - t -> 0+ against micro-step Dual<1> FD.
    let spot = 92.0_f64;
    let h_d1 = 1e-6_f64;
    let d1_0 = surf_d1
        .local_vol(Dual::variable(1.0, 0), Dual::from_f64(spot))
        .unwrap();
    let d1_m = surf_d1
        .local_vol(Dual::variable(1.0 - h_d1, 0), Dual::from_f64(spot))
        .unwrap();
    let lv_fd_d1 = d1_0.d[0];
    let lv_fd_d2 = (d1_0.d[0] - d1_m.d[0]) / h_d1;

    for &tau in &[1e-8_f64, 1e-12_f64, 1e-16_f64, 1e-23_f64, 0.0_f64] {
        let t_d2 = Dual2::<1>::variable(1.0 - tau, 0);
        let lv = surf_d2.local_vol(t_d2, Dual2::from_f64(spot)).unwrap();
        assert!(lv.all_lanes_finite(), "non-finite local_vol at tau={tau}");
        assert!(
            (lv.d1[0] - lv_fd_d1).abs() < 1e-5 * (1.0 + lv_fd_d1.abs()),
            "lv tau={tau}: d1={} vs {lv_fd_d1}",
            lv.d1[0]
        );
        assert!(
            (lv.d2[0][0] - lv_fd_d2).abs() < 1e-3 * (1.0 + lv_fd_d2.abs()),
            "lv tau={tau}: d2={} vs {lv_fd_d2}",
            lv.d2[0][0]
        );
    }
}
#[test]
fn transport_support_units_preserve_the_unique_law_and_reject_wrong_means() {
    // At 2 or 4 a martingale on {1, 5} has conditional up probability 1/4 or 3/4.
    for scale in [1., 1e-10, 1e-80, 1e80] {
        let marginal = |x: [f64; 2]| DiscreteMarginal {
            support: x.map(|a| a * scale).to_vec(),
            probabilities: vec![0.5; 2],
        };
        let mut spec = MultiPeriodMotSpec {
            marginals: vec![marginal([2., 4.]), marginal([1., 5.])],
            epsilon: 0.1,
            max_iterations: 200,
            tolerance: 1e-11,
            certify_lp: true,
        };
        let payoff = |x: &[f64]| f64::from(x[0] < 3. * scale && x[1] > 3. * scale);
        let price = solve_multiperiod_mot_bounds_with_payoff(&spec, payoff).unwrap();
        let entropy = -0.75 * 0.375_f64.ln() - 0.25 * 0.125_f64.ln();
        assert!((price.lower_primal_expectation - 0.125).abs() < 1e-11);
        assert!((price.upper_primal_expectation - 0.125).abs() < 1e-11);
        assert!((price.entropic_lower_bound - 0.125 + spec.epsilon * entropy).abs() < 1e-11);
        assert!((price.entropic_upper_bound - 0.125 - spec.epsilon * entropy).abs() < 1e-11);
        let lp = price.lp_certification.unwrap();
        assert!((lp.exact_lower_bound - 0.125).abs() < 1e-11);
        assert!((lp.exact_upper_bound - 0.125).abs() < 1e-11);
        check_all_path_hedges(
            &spec.marginals,
            &payoff,
            &lp.lower_hedge,
            &lp.upper_hedge,
            1e-11,
        );
        spec.marginals[1] = marginal([1., 4.]);
        assert_eq!(
            solve_multiperiod_mot_bounds_with_payoff(&spec, payoff).unwrap_err(),
            BassMotError::ConvexOrderViolation
        );
    }
}

#[test]
fn transport_certificate_covers_zero_probability_paths_and_dense_prefix_limits() {
    let a = DiscreteMarginal {
        support: vec![1., 2., 3.],
        probabilities: vec![0.5, 0., 0.5],
    };
    let mut spec = MultiPeriodMotSpec {
        marginals: vec![a.clone(); 3],
        epsilon: 0.1,
        max_iterations: 100,
        tolerance: 1e-11,
        certify_lp: true,
    };
    for periods in [3, 2] {
        spec.marginals.truncate(periods);
        let payoff = |x: &[f64]| if x.contains(&2.) { x[0] - x[1] } else { 0. };
        let price = solve_multiperiod_mot_bounds_with_payoff(&spec, payoff).unwrap();
        let lp = price.lp_certification.unwrap();
        assert_eq!(lp.exact_lower_bound, 0.);
        assert_eq!(lp.exact_upper_bound, 0.);
        check_all_path_hedges(
            &spec.marginals,
            &payoff,
            &lp.lower_hedge,
            &lp.upper_hedge,
            1e-11,
        );
    }
    spec.certify_lp = false;
    spec.marginals = vec![a; usize::BITS as usize + 1];
    assert!(matches!(
        solve_multiperiod_mot_bounds_with_payoff(&spec, |_| 0.),
        Err(BassMotError::InvalidInput(_))
    ));
}

#[test]
fn positive_one_tick_mass_crosses_the_adjacent_contact_exactly() {
    // All states except X=1 are absorbing. The tiny wing increments
    // are exactly representable and fix both prices and entropy.
    let a = 2_f64.powi(-7);
    for e in [a * f64::EPSILON, 2_f64.powi(-45)] {
        let m = |w| DiscreteMarginal {
            support: vec![0., 1., 2., 3.],
            probabilities: vec![a + w, 2. * a - 2. * w, a + w, 1. - 4. * a],
        };
        let spec = MultiPeriodMotSpec {
            marginals: vec![m(0.), m(e)],
            epsilon: 0.1,
            max_iterations: 300,
            tolerance: 1e-12,
            certify_lp: true,
        };
        let payoff = |x: &[f64]| if x[0] == 1. { (x[1] - 1.).abs() } else { 0. };
        let r = solve_multiperiod_mot_bounds_with_payoff(&spec, payoff).unwrap();
        let lp = r.lp_certification.unwrap();
        for price in [
            lp.exact_lower_bound,
            lp.exact_upper_bound,
            r.lower_primal_expectation,
            r.upper_primal_expectation,
        ] {
            assert!((price / e - 2.).abs() < 1e-10, "price={price}, e={e}");
        }
        check_all_path_hedges(
            &spec.marginals,
            &payoff,
            &lp.lower_hedge,
            &lp.upper_hedge,
            1e-12,
        );
    }
}

#[test]
fn flat_bass_uses_total_variance_increments_and_the_original_philox_pairs() {
    // Uneven adjacent times distinguish forward vol from the quoted terminal vol.
    let f = 100.;
    let times = [0.125, 0.75, 1.25, 1.5, 2.];
    let vols = [0.16, 0.19, 0.21, 0.20, 0.22];
    let slices = std::array::from_fn::<_, 5, _>(|i| BassMarginalSlice::FlatVol {
        expiry: times[i],
        vol: vols[i],
    });
    let surface =
        BassLocalVolSurface::calibrate(f, &slices, &BassCalibrationConfig::default()).unwrap();
    let mut previous_time = 0.;
    let mut previous_var = 0.;
    let mut stds = Vec::new();
    for (i, (&t, &vol)) in times.iter().zip(&vols).enumerate() {
        let v = t * vol * vol;
        let dt: f64 = t - previous_time;
        let std = (v - previous_var).sqrt();
        stds.push(std);
        let sigma = std / dt.sqrt();
        let actual = surface.local_vol(t, f * 1.2).unwrap();
        assert!((actual - sigma).abs() < 1e-14);
        if i > 0 {
            let price = surface.price_forward_start_call(i - 1, i, 1.).unwrap();
            assert!((price - black76_undiscounted(1., 1., sigma, dt, true)).abs() < 1e-14);
        }
        previous_time = t;
        previous_var = v;
    }
    let seed = 431;
    let rng = ql_math::PhiloxRng::new(seed);
    let count = std::cell::Cell::new(0);
    surface
        .price_payoff_mc(
            |path| {
                let n = count.get();
                let mut spot = f;
                for (k, &std) in stds.iter().enumerate() {
                    let z = rng.normal4(n / 2, (k / 4) as u32)[k % 4]
                        * if n % 2 == 0 { 1. } else { -1. };
                    spot *= (std * z - 0.5 * std * std).exp();
                    assert!((path[k] / spot - 1.).abs() < 1e-14);
                }
                count.set(n + 1);
                spot
            },
            5,
            seed,
        )
        .unwrap();
    assert_eq!(count.get(), 5);
    assert_eq!(surface.price_forward_start_call(1, 4, 0.).unwrap(), 1.);
}

#[test]
fn flat_bass_preserves_tiny_positive_variance_and_wide_gap_zero_strike_risk() {
    let c = Dual2::<1>::from_value;
    let slices = [0.25, 0.5, 1.].map(|t| BassMarginalSlice::FlatVol {
        expiry: c(t),
        vol: c(1e-8),
    });
    let f = c(1e150);
    let config = BassCalibrationConfig::default();
    let result = BassLocalVolSurface::calibrate(f, &slices, &config).unwrap();
    assert!((result.local_vol(c(0.75), f).unwrap().val / 1e-8 - 1.).abs() < 1e-13);
    let c_atm = result.marginal_call_price(2, f).unwrap().val;
    let expected = 1e142 / (2. * std::f64::consts::PI).sqrt();
    assert!((c_atm / expected - 1.).abs() < 1e-14);
    let price = result
        .price_forward_start_call(0, 2, Dual2::variable(0., 0))
        .unwrap();
    assert_eq!((price.val, price.d1[0], price.d2[0][0]), (1., -1., 0.));
    let huge = BassCalibrationConfig {
        grid_size: usize::MAX,
        ..config
    };
    assert!(matches!(
        BassLocalVolSurface::calibrate(f, &slices, &huge),
        Err(BassMotError::InvalidInput(_))
    ));
}

#[test]
fn transport_sure_cash_keeps_the_coupling_and_unit_delta() {
    let c = Dual::<1>::from_value;
    let m = |x: &[f64], p: &[f64]| DiscreteMarginal {
        support: x.iter().copied().map(c).collect(),
        probabilities: p.iter().copied().map(c).collect(),
    };
    let spec = MultiPeriodMotSpec {
        marginals: vec![
            m(&[2., 4.], &[0.5; 2]),
            m(&[1., 3., 5.], &[0.375, 0.25, 0.375]),
        ],
        epsilon: c(0.1),
        max_iterations: 250,
        tolerance: 1e-11,
        certify_lp: true,
    };
    let value = |cash: f64| {
        solve_multiperiod_mot_bounds_with_payoff(&spec, |x| {
            Dual::variable(cash, 0) + f64::from(x[0].val < 3. && x[1].val > 3.)
        })
        .unwrap()
    };
    let base = value(0.);
    for cash in [1e10, -1e10] {
        let shifted = value(cash);
        for (u, v) in [
            (shifted.entropic_lower_bound, base.entropic_lower_bound),
            (shifted.entropic_upper_bound, base.entropic_upper_bound),
            (
                shifted.lower_primal_expectation,
                base.lower_primal_expectation,
            ),
            (
                shifted.upper_primal_expectation,
                base.upper_primal_expectation,
            ),
        ] {
            assert!((u.val - cash - v.val).abs() < 3e-6);
            assert!((u.d[0] - 1.).abs() < 1e-9);
        }
        let lp = shifted.lp_certification.unwrap();
        assert_eq!(lp.exact_lower_bound, cash);
        assert_eq!(lp.exact_upper_bound, cash + 0.125);
    }
}

#[test]
fn unresolved_one_sided_lp_residue_has_no_certificate() {
    // Decimal rounding leaves a negative smaller-wing charge at 2.
    // A one-sided transfer from this absorbing state would drop the
    // lower price to zero while meeting an absolute LP tolerance.
    let a = 2_f64.powi(-7);
    let m = |w| DiscreteMarginal {
        support: vec![0., 1., 2., 3.],
        probabilities: vec![a + w, 2. * a - 2. * w, a + w, 1. - 4. * a],
    };
    let spec = MultiPeriodMotSpec {
        marginals: vec![m(0.), m(1e-15)],
        epsilon: 0.1,
        max_iterations: 300,
        tolerance: 1e-12,
        certify_lp: true,
    };
    let payoff = |x: &[f64]| if x[0] == 1. { (x[1] - 1.).abs() } else { 0. };
    match solve_multiperiod_mot_bounds_with_payoff(&spec, payoff) {
        Ok(r) => {
            let lp = r.lp_certification.unwrap();
            assert!(lp.exact_lower_bound > 1.99e-15 && lp.max_martingale_error < 1e-17);
        }
        Err(BassMotError::Numerical(_) | BassMotError::ConvexOrderViolation) => {}
        other => panic!("unexpected failure {other:?}"),
    }
}

#[test]
fn forward_start_one_tick_price_and_active_strike_are_scale_invariant() {
    let c = Dual2::<1>::from_value;
    for s in [100., 100. * 2_f64.powi(-750)] {
        let dx = s.next_up() - s;
        let mut spec = MultiPeriodMotSpec {
            marginals: vec![
                DiscreteMarginal {
                    support: vec![c(s), c(2. * s)],
                    probabilities: vec![c(1.), c(0.)],
                },
                DiscreteMarginal {
                    support: vec![c(s - dx), c(s + dx)],
                    probabilities: vec![c(0.5); 2],
                },
            ],
            epsilon: c(0.01),
            max_iterations: 100,
            tolerance: 1e-11,
            certify_lp: true,
        };
        let payoff = MultiPeriodMotPayoff::ForwardStartCall {
            start_period: 0,
            end_period: 1,
            rel_strike: Dual2::variable(1., 0),
        };
        for expected in [0.5 * dx / s, 1.] {
            let r = solve_multiperiod_mot_bounds(&spec, &payoff).unwrap();
            let lp = r.lp_certification.unwrap();
            assert!((lp.exact_lower_bound / expected - 1.).abs() < 1e-13);
            assert!((lp.exact_upper_bound / expected - 1.).abs() < 1e-13);
            for p in [r.lower_primal_expectation, r.upper_primal_expectation] {
                assert!((p.val / expected - 1.).abs() < 1e-13);
                assert_eq!((p.d1[0], p.d2[0][0]), (-0.5, 0.));
            }
            spec.marginals[1].support = vec![c(-s), c(3. * s)];
        }
    }
}

#[test]
fn flat_bass_local_vol_has_the_forward_variance_mixed_partial() {
    let c = Dual2::<2>::from_value;
    let (a, b) = (0.25, 0.75);
    let slices = [
        BassMarginalSlice::FlatVol {
            expiry: c(a),
            vol: Dual2::variable(0.20, 0),
        },
        BassMarginalSlice::FlatVol {
            expiry: c(b),
            vol: Dual2::variable(0.23, 1),
        },
    ];
    let surface =
        BassLocalVolSurface::calibrate(c(100.), &slices, &BassCalibrationConfig::default())
            .unwrap();
    let x = surface.local_vol(c(0.5), c(95.)).unwrap();
    let f = ((b * 0.23_f64.powi(2) - a * 0.20_f64.powi(2)) / (b - a)).sqrt();
    let expected = a * b * 0.20 * 0.23 / ((b - a).powi(2) * f.powi(3));
    assert!((x.d1[0] + a * 0.20 / ((b - a) * f)).abs() < 1e-13);
    assert!((x.d1[1] - b * 0.23 / ((b - a) * f)).abs() < 1e-13);
    assert!((x.d2[0][1] - expected).abs() < 1e-12);
    assert_eq!(x.d2[0][1], x.d2[1][0]);
}
