use ql_ad::{Dual, Real};
use ql_instruments::{BarrierOption, BarrierType, OptionType};
use ql_models::{DupireLocalVol, HestonParams, heston_cos_price};
use ql_pde::{
    AdiOperator2D, AdiScheme, BsmRnd, CevRnd, HestonRnd, HestonSlvFdmConfig,
    LocalVolFokkerPlanck1dRnd, PdeError, RiskNeutralDensity, SquareRootCirRnd,
    TRBDF2_DEFAULT_ALPHA, TrBdf2Stepper, TridiagOp1D, calibrate_heston_slv_fdm,
    price_heston_slv_fdm_barrier, price_heston_slv_fdm_vanilla,
};
use ql_vol::{black_scholes_price, implied_black_vol};

#[test]
fn trbdf2_preserves_constants_and_time_dependent_dirichlet_data() {
    // u' = v, v(t) = t on the boundary, so u(1) = 1/2.
    struct Driven;
    impl AdiOperator2D for Driven {
        fn len(&self) -> usize {
            2
        }
        fn apply_parts(&self, _: f64, u: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]) {
            a0.copy_from_slice(&[u[1], 0.]);
            a1.fill(0.);
            a2.fill(0.);
        }
        fn solve_direction(&self, _: usize, _: f64, _: f64, rhs: &[f64], out: &mut [f64]) {
            out.copy_from_slice(rhs);
        }
        fn enforce_boundaries(&self, t: f64, u: &mut [f64]) {
            u[1] = t;
        }
    }
    let mut u = [0., 0.];
    TrBdf2Stepper::default()
        .step_2d_adi(&Driven, &mut u, 0., 1.)
        .unwrap();
    assert!((u[0] - 0.5).abs() < 1e-14 && u[1] == 1., "u={u:?}");
    for alpha in [TRBDF2_DEFAULT_ALPHA, 1e-17] {
        let mut u = [1., 1.7e308];
        TrBdf2Stepper::new(alpha)
            .unwrap()
            .step_1d(&mut u, 1., &TridiagOp1D::new(2))
            .unwrap();
        assert_eq!(u, [1., 1.7e308]);
    }
}

#[test]
fn trbdf2_is_l_stable_second_order_and_propagates_dual_jets() {
    let stepper = TrBdf2Stepper::default();
    assert!((stepper.alpha - (2.0 - std::f64::consts::SQRT_2)).abs() < 1e-15);
    assert!((TRBDF2_DEFAULT_ALPHA - stepper.alpha).abs() < 1e-15);

    // 1. L-stability on ultra-stiff negative eigenvalue lambda * dt = -1e6:
    let mut op_stiff = TridiagOp1D::new(1);
    op_stiff.diag[0] = -1e6;
    let mut u_stiff = vec![1.0];
    stepper.step_1d(&mut u_stiff, 1.0, &op_stiff).unwrap();
    assert!(
        u_stiff[0].abs() < 1e-5,
        "L-stable TR-BDF2 must damp stiff modes, got {}",
        u_stiff[0]
    );

    // 2. 2nd-order O(dt^2) temporal convergence on du/dt = -lambda * u + sin(t):
    let solve_ode = |nt: usize| -> f64 {
        let dt = 1.0 / nt as f64;
        let mut u = vec![1.0];
        for k in 0..nt {
            let t0 = k as f64 * dt;
            stepper
                .step_1d_with(&mut u, t0, dt, |tau, op| {
                    op.diag[0] = -2.5;
                    op.forcing[0] = tau.sin();
                })
                .unwrap();
        }
        u[0]
    };
    // Exact solution of u' + a u = sin(t), u(0)=1 at t=1 (a=2.5):
    let a = 2.5_f64;
    let exact = (-a).exp() * (1.0 + 1.0 / (a * a + 1.0))
        + (a * 1.0_f64.sin() - 1.0_f64.cos()) / (a * a + 1.0);
    let e20 = (solve_ode(20) - exact).abs();
    let e40 = (solve_ode(40) - exact).abs();
    let ratio = e20 / e40;
    assert!(
        ratio > 3.85 && ratio < 4.15,
        "expected 2nd-order ratio ~4.0, got {ratio} (e20={e20}, e40={e40})"
    );

    // 3. Forward-mode Dual derivative propagation on 1D tridiagonal step:
    let lam = Dual::<1>::variable(1.7, 0);
    let mut op_ad = TridiagOp1D::new(1);
    op_ad.diag[0] = -lam;
    let mut u_ad = vec![Dual::<1>::from_f64(1.0)];
    let n_steps = 80;
    let dt_ad = Dual::<1>::from_f64(1.0 / n_steps as f64);
    for _ in 0..n_steps {
        stepper.step_1d(&mut u_ad, dt_ad, &op_ad).unwrap();
    }
    let exact_val = (-1.7_f64).exp();
    let exact_deriv = -exact_val;
    assert!((u_ad[0].val - exact_val).abs() < 2e-4);
    assert!((u_ad[0].d[0] - exact_deriv).abs() < 2e-4);

    // 4. 2D ADI operator with non-zero mixed coupling via ADI-preconditioned BiCGSTAB:
    struct Toy2dOp;
    impl AdiOperator2D for Toy2dOp {
        fn len(&self) -> usize {
            2
        }
        fn apply_parts(&self, _t: f64, u: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]) {
            a1[0] = -1.2 * u[0];
            a1[1] = -0.8 * u[1];
            a2[0] = -0.5 * u[0] + 0.2 * u[1];
            a2[1] = 0.1 * u[0] - 0.9 * u[1];
            a0[0] = -0.3 * u[1];
            a0[1] = -0.25 * u[0];
        }
        fn solve_direction(&self, dir: usize, _t: f64, s: f64, rhs: &[f64], out: &mut [f64]) {
            if dir == 1 {
                out[0] = rhs[0] / (1.0 + 1.2 * s);
                out[1] = rhs[1] / (1.0 + 0.8 * s);
            } else {
                let m00 = 1.0 + 0.5 * s;
                let m01 = -0.2 * s;
                let m10 = -0.1 * s;
                let m11 = 1.0 + 0.9 * s;
                let det = m00 * m11 - m01 * m10;
                out[0] = (m11 * rhs[0] - m01 * rhs[1]) / det;
                out[1] = (-m10 * rhs[0] + m00 * rhs[1]) / det;
            }
        }
    }
    let run_2d = |nt: usize| -> [f64; 2] {
        let dt = 0.5 / nt as f64;
        let mut u = [1.0, -0.5];
        for m in 0..nt {
            stepper
                .step_2d_adi(&Toy2dOp, &mut u, m as f64 * dt, dt)
                .unwrap();
        }
        u
    };
    let u16 = run_2d(16);
    let u32 = run_2d(32);
    let u256 = run_2d(256);
    let err16 = ((u16[0] - u256[0]).powi(2) + (u16[1] - u256[1]).powi(2)).sqrt();
    let err32 = ((u32[0] - u256[0]).powi(2) + (u32[1] - u256[1]).powi(2)).sqrt();
    assert!(
        err16 / err32 > 3.7,
        "2D ADI TR-BDF2 should converge at 2nd order, ratio={}",
        err16 / err32
    );

    // Neither an iteration cap nor a tiny residual in absolute units certifies convergence.
    let mut u = [1., -0.5];
    let limited = TrBdf2Stepper {
        max_iter: 1,
        ..stepper
    };
    assert!(matches!(
        limited.step_2d_adi(&Toy2dOp, &mut u, 0., 0.5),
        Err(PdeError::SolverFailed(_))
    ));
    assert_eq!(u, [1., -0.5]);
    let expected = run_2d(1);
    for scale in [1e-180, 1e180] {
        let mut u = [scale, -0.5 * scale];
        stepper.step_2d_adi(&Toy2dOp, &mut u, 0., 0.5).unwrap();
        for i in 0..2 {
            assert!((u[i] / scale - expected[i]).abs() < 1e-10);
        }
    }
}

#[test]
fn trbdf2_checks_every_operator_stage_before_indexing() {
    let stepper = TrBdf2Stepper::default();
    let mut u = [1., -0.5];
    let mut malformed = TridiagOp1D::new(2);
    malformed.forcing.pop();
    assert_eq!(
        stepper.step_1d(&mut u, 0.1, &malformed),
        Err(PdeError::InvalidGrid)
    );
    for stage in 0..3 {
        let mut count = 0;
        let result = stepper.step_1d_with(&mut u, 0., 0.1, |_, op| {
            if count == stage {
                op.upper.clear();
            }
            count += 1;
        });
        assert_eq!(result, Err(PdeError::InvalidGrid));
        assert_eq!(count, stage + 1);
        assert_eq!(u, [1., -0.5]);
    }
}

#[test]
fn trbdf2_does_not_evaluate_operators_at_infinite_time() {
    let mut u = [1.];
    let mut calls = 0;
    let result =
        TrBdf2Stepper::default().step_1d_with(&mut u, f64::MAX, f64::MAX, |_, _| calls += 1);
    assert!(matches!(result, Err(PdeError::InvalidParameters(_))));
    assert_eq!(calls, 0);
    assert_eq!(u, [1.]);
}

#[test]
fn rnd_calculators_match_quantlib_2bcbddf_and_round_trip() {
    // 1. BsmRnd: exact normal log-spot density, Breeden-Litzenberger, and round-trip
    let bsm = BsmRnd::new(100.0, 0.075, 0.04, 0.27).unwrap();
    for &t in &[0.5, 1.0, 2.0] {
        for &p in &[1e-5, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0 - 1e-5] {
            let x = bsm.invcdf(p, t);
            assert!((bsm.cdf(x, t) - p).abs() < 1e-13);
            let h = 1e-6;
            let fd_pdf = (bsm.cdf(x + h, t) - bsm.cdf(x - h, t)) / (2.0 * h);
            assert!((bsm.pdf(x, t) - fd_pdf).abs() < 1e-9);
        }
    }

    // 2. CevRnd: exact match against compiled C++ QuantLib 2bcbddf CEVRNDCalculator
    let cev_sub = CevRnd::new(2.1, 0.75, 0.45).unwrap();
    assert!((cev_sub.mass_at_zero(1.0) - 0.001_018_093_708).abs() < 1e-10);
    assert!((cev_sub.pdf(2.3, 1.0) - 0.344_574_086_813).abs() < 1e-10);
    assert!((cev_sub.cdf(2.3, 1.0) - 0.617_091_339_447).abs() < 1e-10);
    assert!((cev_sub.invcdf(0.7, 1.0) - 2.556_895_638_675).abs() < 1e-8);
    assert!((cev_sub.cdf(cev_sub.invcdf(0.35, 1.0), 1.0) - 0.35).abs() < 1e-10);

    let cev_sup = CevRnd::new(2.1, 0.75, 1.45).unwrap();
    assert_eq!(cev_sup.mass_at_zero(1.0), 0.0);
    assert!((cev_sup.pdf(2.3, 1.0) - 0.130_105_091_221).abs() < 1e-10);
    assert!((cev_sup.cdf(2.3, 1.0) - 0.812_852_548_942).abs() < 1e-10);
    assert!((cev_sup.invcdf(0.7, 1.0) - 1.686_648_047_214).abs() < 1e-8);
    assert!((cev_sup.cdf(cev_sup.invcdf(0.4, 1.0), 1.0) - 0.4).abs() < 1e-10);

    // 3. SquareRootCirRnd: exact match against C++ QuantLib SquareRootProcessRNDCalculator
    let cir = SquareRootCirRnd::new(0.17, 1.0, 0.09, 0.5).unwrap();
    assert!((cir.pdf(0.12, 0.75) - 3.244_358_449_677).abs() < 1e-10);
    assert!((cir.cdf(0.12, 0.75) - 0.583_103_884_792).abs() < 1e-10);
    assert!((cir.invcdf(0.6, 0.75) - 0.125_295_093_440).abs() < 1e-10);
    assert!((cir.stationary_pdf(0.12) - 2.444_514_478_945).abs() < 1e-10);
    assert!((cir.stationary_cdf(0.12) - 0.740_819_717_830).abs() < 1e-10);
    assert!((cir.stationary_invcdf(0.6) - 0.075_131_659_543).abs() < 1e-10);
    // Long-horizon convergence to stationary Gamma:
    assert!((cir.pdf(0.12, 65.0) - cir.stationary_pdf(0.12)).abs() < 1e-10);
    assert!((cir.cdf(0.12, 65.0) - cir.stationary_cdf(0.12)).abs() < 1e-10);
    assert!((cir.invcdf(0.6, 65.0) - cir.stationary_invcdf(0.6)).abs() < 1e-10);

    // 4. HestonRnd: exact match against C++ QuantLib HestonRNDCalculator
    let hp = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let hrnd = HestonRnd::new(100.0, 0.05, 0.02, hp).unwrap();
    assert!((hrnd.pdf(4.65, 1.0) - 2.165_806_515_815).abs() < 1e-6);
    assert!((hrnd.cdf(4.65, 1.0) - 0.502_767_428_177).abs() < 1e-6);
    assert!((hrnd.invcdf(0.25, 1.0) - 4.506_289_781_170).abs() < 1e-5);
    assert!((hrnd.invcdf(0.75, 1.0) - 4.759_362_523_891).abs() < 1e-5);
    for &q in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        let xq = hrnd.invcdf(q, 0.5);
        assert!((hrnd.cdf(xq, 0.5) - q).abs() < 1e-7);
    }

    // 5. LocalVolFokkerPlanck1dRnd: mass conservation, non-negativity, BSM match, and smile pricing
    let lv_const =
        LocalVolFokkerPlanck1dRnd::new(100.0, 0.03, 0.01, 1.0, |_, _| 0.25, 201, 100).unwrap();
    for m in 0..lv_const.slices.len() {
        assert!(
            (lv_const.slice_mass(m) - 1.0).abs() < 1e-12,
            "mass at slice {m} = {}",
            lv_const.slice_mass(m)
        );
        assert!(
            lv_const.slice_min_density(m) >= 0.0,
            "negative density at slice {m}: {}",
            lv_const.slice_min_density(m)
        );
    }
    let bsm_ref = BsmRnd::new(100.0, 0.03, 0.01, 0.25).unwrap();
    for &t in &[0.25, 0.5, 1.0] {
        for &s in &[80.0_f64, 95.0, 100.0, 110.0, 130.0] {
            let x = s.ln();
            assert!(
                (lv_const.pdf(x, t) - bsm_ref.pdf(x, t)).abs() < 2.5e-3,
                "t={t}, s={s}: fp_pdf={}, bsm_pdf={}",
                lv_const.pdf(x, t),
                bsm_ref.pdf(x, t)
            );
            assert!(
                (lv_const.cdf(x, t) - bsm_ref.cdf(x, t)).abs() < 1.5e-3,
                "t={t}, s={s}: fp_cdf={}, bsm_cdf={}",
                lv_const.cdf(x, t),
                bsm_ref.cdf(x, t)
            );
        }
        for &q in &[0.05, 0.25, 0.5, 0.75, 0.95] {
            let xq = lv_const.invcdf(q, t);
            assert!((lv_const.cdf(xq, t) - q).abs() < 1e-12);
            assert!((xq - bsm_ref.invcdf(q, t)).abs() < 2.5e-3);
        }
    }
}

#[test]
fn heston_slv_fdm_pure_heston_identity_and_market_smile_repricing() {
    let spot = 100.0;
    let rate = 0.04;
    let div = 0.01;
    let expiry = 1.0;

    // Part A: Pure-Heston Dupire local vol -> L(t, S) == 1 identity & COS price match!
    let heston_pure = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.25,
        rho: -0.6,
    };
    // Build smooth Dupire local volatility of the pure Heston surface via COS total variance:
    let heston_total_var = |t: f64, y: f64| -> f64 {
        let t_eff = t.max(5e-3);
        let fwd = spot * ((rate - div) * t_eff).exp();
        let strike = fwd * y.exp();
        let is_call = y >= 0.0;
        let price = heston_cos_price(
            spot,
            strike,
            t_eff,
            rate,
            div,
            &heston_pure,
            192,
            12.0,
            is_call,
        );
        let undisc = price * (rate * t_eff).exp();
        let iv = implied_black_vol(fwd, strike, t_eff, undisc, is_call).unwrap_or(0.2);
        iv * iv * t_eff
    };
    let dupire_heston = |t: f64, s: f64| -> f64 {
        let t_eff = t.clamp(0.02, expiry);
        let fwd = spot * ((rate - div) * t_eff).exp();
        let y = (s / fwd).ln().clamp(-0.6, 0.6);
        let lv = DupireLocalVol::dupire_local_vol(heston_total_var, t_eff, y);
        if lv.is_finite() && lv > 0.02 {
            lv
        } else {
            heston_pure.v0.sqrt()
        }
    };

    let cfg = HestonSlvFdmConfig {
        nx: 81,
        nv: 41,
        nt: 50,
        rannacher_steps: 2,
        predictor_corrector_steps: 2,
        leverage_prob_eps: 1e-3,
        mixing_factor: 1.0,
        scheme: AdiScheme::HundsdorferVerwer,
    };
    let cal_pure =
        calibrate_heston_slv_fdm(spot, rate, div, expiry, &heston_pure, dupire_heston, &cfg)
            .unwrap();
    assert!((cal_pure.total_mass - 1.0).abs() < 1e-10);
    for &t_probe in &[0.25, 0.5, 0.9] {
        for &s_probe in &[90.0, 100.0, 110.0] {
            let l_val = cal_pure.leverage(t_probe, s_probe);
            assert!(
                (l_val - 1.0).abs() < 0.04,
                "pure Heston SLV leverage at (t={t_probe}, S={s_probe}) should be ~1.0, got {l_val}"
            );
        }
    }
    for &k in &[85.0, 100.0, 115.0] {
        let slv_call =
            price_heston_slv_fdm_vanilla(&cal_pure, k, expiry, true, false, 91, 41, 60).unwrap();
        let cos_call = heston_cos_price(spot, k, expiry, rate, div, &heston_pure, 192, 12.0, true);
        assert!(
            (slv_call - cos_call).abs() < 3.5e-2,
            "pure Heston SLV call at K={k}: slv={slv_call}, cos={cos_call}"
        );
    }

    // Part B: Non-trivial SLV calibration of strongly skewed Heston (sigma_v=0.45, rho=-0.75)
    // onto a flat 22% Black-Scholes market smile AND onto a skewed local-vol market smile!
    let heston_strong = HestonParams {
        v0: 0.0625,
        kappa: 1.8,
        theta: 0.04,
        sigma_v: 0.45,
        rho: -0.75,
    };
    let target_flat_vol = 0.22;
    let cal_flat = calibrate_heston_slv_fdm(
        spot,
        rate,
        div,
        expiry,
        &heston_strong,
        |_, _| target_flat_vol,
        &cfg,
    )
    .unwrap();
    assert!((cal_flat.total_mass - 1.0).abs() < 1e-10);

    // Without leverage (pure Heston), ATM/OTM prices differ by > 0.30-0.80 from 22% BS;
    // with calibrated SLV leverage L(t, S), backward 2D ADI reprices 22% BS across strikes!
    for &(k, is_call) in &[
        (80.0, false),
        (90.0, false),
        (100.0, true),
        (110.0, true),
        (120.0, true),
    ] {
        let slv_px =
            price_heston_slv_fdm_vanilla(&cal_flat, k, expiry, is_call, false, 101, 45, 60)
                .unwrap();
        let mkt_px = black_scholes_price(spot, k, target_flat_vol, expiry, rate, div, is_call);
        let uncal_px = heston_cos_price(
            spot,
            k,
            expiry,
            rate,
            div,
            &heston_strong,
            160,
            12.0,
            is_call,
        );
        assert!(
            (slv_px - mkt_px).abs() < 4e-2,
            "SLV failed to reprice flat-smile target at K={k}: slv={slv_px}, mkt={mkt_px}, uncal={uncal_px}"
        );
    }

    // Check American >= European and Barrier in-out parity under calibrated SLV:
    let eur_put =
        price_heston_slv_fdm_vanilla(&cal_flat, 105.0, expiry, false, false, 91, 41, 50).unwrap();
    let am_put =
        price_heston_slv_fdm_vanilla(&cal_flat, 105.0, expiry, false, true, 91, 41, 50).unwrap();
    assert!(
        am_put > eur_put + 0.25,
        "am_put={am_put}, eur_put={eur_put}"
    );

    let vanilla_call =
        price_heston_slv_fdm_vanilla(&cal_flat, 100.0, expiry, true, false, 91, 41, 50).unwrap();
    let do_call = price_heston_slv_fdm_barrier(
        &cal_flat,
        &BarrierOption::new(
            spot,
            100.0,
            82.0,
            expiry,
            target_flat_vol,
            rate,
            OptionType::Call,
            BarrierType::DownAndOut,
        ),
        expiry,
        91,
        41,
        50,
    )
    .unwrap();
    let di_call = price_heston_slv_fdm_barrier(
        &cal_flat,
        &BarrierOption::new(
            spot,
            100.0,
            82.0,
            expiry,
            target_flat_vol,
            rate,
            OptionType::Call,
            BarrierType::DownAndIn,
        ),
        expiry,
        91,
        41,
        50,
    )
    .unwrap();
    assert!(do_call > 0.0 && do_call < vanilla_call);
    assert!((do_call + di_call - vanilla_call).abs() < 1e-10);

    // Part C: Skewed Dupire local-vol market smile repricing vs 1D Fokker-Planck RND quadrature!
    let skewed_lv = |_t: f64, s: f64| -> f64 {
        let m = (s / spot).ln().clamp(-1.0, 1.0);
        (0.22 - 0.09 * m.tanh() + 0.03 * m * m).max(0.05)
    };
    let lv_fp =
        LocalVolFokkerPlanck1dRnd::new(spot, rate, div, expiry, skewed_lv, 251, 100).unwrap();
    let cal_skew =
        calibrate_heston_slv_fdm(spot, rate, div, expiry, &heston_strong, skewed_lv, &cfg).unwrap();
    let df_r = (-rate * expiry).exp();
    let p_term = lv_fp.slices.last().unwrap();
    for &(k, is_call) in &[(85.0, false), (100.0, true), (115.0, true)] {
        let mkt_fp_px: f64 = df_r
            * lv_fp
                .x_nodes
                .iter()
                .zip(p_term.iter())
                .zip(lv_fp.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| {
                    let st = xi.exp();
                    let pay = if is_call {
                        (st - k).max(0.0)
                    } else {
                        (k - st).max(0.0)
                    };
                    pay * pi * dxi
                })
                .sum::<f64>();
        let slv_px =
            price_heston_slv_fdm_vanilla(&cal_skew, k, expiry, is_call, false, 101, 45, 60)
                .unwrap();
        assert!(
            (slv_px - mkt_fp_px).abs() < 4e-2,
            "SLV skewed-smile repricing at K={k}: slv={slv_px}, fp_mkt={mkt_fp_px}"
        );
    }

    // Input validation guards:
    assert!(BsmRnd::new(0.0, 0.05, 0.0, 0.2).is_err());
    assert!(BsmRnd::new(100.0, 0.05, 0.0, -0.2).is_err());
    assert!(CevRnd::new(-1.0, 0.3, 0.5).is_err());
    assert!(SquareRootCirRnd::new(0.04, 0.0, 0.04, 0.3).is_err());
    assert!(
        HestonRnd::new(
            100.0,
            0.05,
            0.0,
            HestonParams {
                rho: 1.0,
                ..heston_pure
            }
        )
        .is_err()
    );
    assert!(LocalVolFokkerPlanck1dRnd::new(100.0, 0.05, 0.0, 0.0, |_, _| 0.2, 51, 20).is_err());
    assert!(
        calibrate_heston_slv_fdm(0.0, rate, div, expiry, &heston_pure, |_, _| 0.2, &cfg).is_err()
    );
}

#[test]
fn forward_densities_reject_invalid_surface_values_after_startup() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 2.,
        theta: 0.04,
        sigma_v: 0.2,
        rho: -0.3,
    };
    let cfg = HestonSlvFdmConfig {
        nx: 15,
        nv: 9,
        nt: 4,
        ..Default::default()
    };
    for bad in [f64::NAN, -0.1, f64::INFINITY] {
        let surface = |t, _| if t > 0.75 { bad } else { 0.2 };
        assert!(matches!(
            LocalVolFokkerPlanck1dRnd::new(100., 0.03, 0., 1., surface, 15, 4),
            Err(PdeError::InvalidParameters(_))
        ));
        assert!(matches!(
            calibrate_heston_slv_fdm(100., 0.03, 0., 1., &p, surface, &cfg),
            Err(PdeError::InvalidParameters(_))
        ));
    }
}

#[test]
fn forward_densities_check_storage_before_allocation() {
    assert!(matches!(
        LocalVolFokkerPlanck1dRnd::new(100., 0.03, 0., 1., |_, _| 0.2, 15, usize::MAX),
        Err(PdeError::InvalidGrid)
    ));
    let p = HestonParams {
        v0: 0.04,
        kappa: 2.,
        theta: 0.04,
        sigma_v: 0.2,
        rho: -0.3,
    };
    for (nx, nv, nt) in [(usize::MAX, 9, 4), (15, usize::MAX, 4), (15, 9, usize::MAX)] {
        let cfg = HestonSlvFdmConfig {
            nx,
            nv,
            nt,
            ..Default::default()
        };
        assert!(matches!(
            calibrate_heston_slv_fdm(100., 0.03, 0., 1., &p, |_, _| 0.2, &cfg),
            Err(PdeError::InvalidGrid)
        ));
    }
}

#[test]
fn slv_forward_grid_includes_exact_expiry_for_short_and_fine_intervals() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 2.,
        theta: 0.04,
        sigma_v: 0.2,
        rho: -0.3,
    };
    for (nt, expiry) in [(1751, 1.), (4, 1e-14)] {
        let cfg = HestonSlvFdmConfig {
            nx: 15,
            nv: 9,
            nt,
            ..Default::default()
        };
        let cal = calibrate_heston_slv_fdm(100., 0.03, 0., expiry, &p, |_, _| 0.2, &cfg).unwrap();
        assert_eq!(cal.times.last(), Some(&expiry));
        assert!(cal.times.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(cal.times.len(), cal.leverage_slices.len());
        assert!((cal.total_mass - 1.).abs() < 1e-12);
    }
}

#[test]
fn slv_backward_hv_stays_stable_in_constant_variance_limit() {
    let x = 100.0_f64.ln();
    let cal = ql_pde::HestonSlvFdmCalibration {
        spot: 100.,
        rate: 0.03,
        div: 0.,
        expiry: 25.,
        heston: HestonParams {
            v0: 0.04,
            theta: 0.04,
            kappa: 2.,
            sigma_v: 0.,
            rho: 0.,
        },
        mixing_factor: 1.,
        times: vec![0., 25.],
        log_spot_grid: vec![x - 3., x + 3.],
        spot_grid: vec![(x - 3.).exp(), (x + 3.).exp()],
        v_grid: vec![0., 0.6],
        leverage_slices: vec![vec![1., 1.]; 2],
        terminal_density: vec![0.; 4],
        marginal_log_spot_density: vec![0.; 2],
        conditional_variance_terminal: vec![0.04; 2],
        total_mass: 1.,
    };
    let expected = black_scholes_price(100., 100., 0.2, 25., 0.03, 0., true);
    for (nx, nv) in [(80, 40), (81, 41)] {
        let actual =
            price_heston_slv_fdm_vanilla(&cal, 100., 25., true, false, nx, nv, 60).unwrap();
        assert!((actual - expected).abs() < 0.3, "{actual} vs {expected}");
    }
}

#[test]
fn slv_pricing_checks_mutated_surfaces_and_small_cash_units() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 2.,
        theta: 0.04,
        sigma_v: 0.2,
        rho: -0.3,
    };
    let cfg = HestonSlvFdmConfig {
        nx: 31,
        nv: 15,
        nt: 12,
        ..Default::default()
    };
    let mut cal = calibrate_heston_slv_fdm(100., 0.03, 0., 1., &p, |_, _| 0.2, &cfg).unwrap();
    let remote = |kind| {
        let o = BarrierOption::new(100., 100., 50., 1., 0.2, 0.03, OptionType::Call, kind);
        price_heston_slv_fdm_barrier(&cal, &o, 1., 31, 15, 12).unwrap()
    };
    let vanilla = price_heston_slv_fdm_vanilla(&cal, 100., 1., true, false, 31, 15, 12).unwrap();
    let (ki, ko) = (
        remote(BarrierType::DownAndIn),
        remote(BarrierType::DownAndOut),
    );
    assert!(ki >= 0. && (ki + ko - vanilla).abs() < 1e-12);
    let price = |cal: &ql_pde::HestonSlvFdmCalibration, unit: f64| {
        let o = BarrierOption::new(
            100. * unit,
            100. * unit,
            85. * unit,
            1.,
            0.2,
            0.03,
            OptionType::Call,
            BarrierType::DownAndOut,
        );
        price_heston_slv_fdm_barrier(cal, &o, 1., 31, 15, 12).map(|p| p / unit)
    };
    let reference = price(&cal, 1.).unwrap();
    let unit: f64 = 1e-16;
    cal.spot *= unit;
    for x in &mut cal.log_spot_grid {
        *x += unit.ln();
    }
    for x in &mut cal.spot_grid {
        *x *= unit;
    }
    let small = price(&cal, unit).unwrap();
    assert!(
        reference > 0. && (small - reference).abs() < 1e-9,
        "{small} vs {reference}"
    );
    assert!(matches!(
        price_heston_slv_fdm_vanilla(&cal, cal.spot, 1., true, false, 21, 11, usize::MAX),
        Err(PdeError::InvalidGrid)
    ));
    cal.leverage_slices.pop();
    assert!(matches!(price(&cal, unit), Err(PdeError::InvalidGrid)));
}

#[test]
fn slv_american_bc_and_trbdf2_2d_nan_guard_regressions() {
    struct DummyOp2D {
        produce_nan: bool,
    }
    impl AdiOperator2D for DummyOp2D {
        fn len(&self) -> usize {
            4
        }
        fn apply_parts(&self, _t: f64, u: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]) {
            a0.fill(0.0);
            for k in 0..u.len() {
                a1[k] = if self.produce_nan {
                    f64::NAN
                } else {
                    -0.5 * u[k]
                };
                a2[k] = -0.5 * u[k];
            }
        }
        fn solve_direction(&self, _dir: usize, _t: f64, c: f64, rhs: &[f64], out: &mut [f64]) {
            for k in 0..rhs.len() {
                out[k] = rhs[k] / (1.0 + 0.5 * c);
            }
        }
    }

    let stepper = TrBdf2Stepper::default();
    let ok_op = DummyOp2D { produce_nan: false };
    let mut u_nan = [1.0, f64::NAN, 1.0, 1.0];
    assert!(stepper.step_2d_adi(&ok_op, &mut u_nan, 0.0, 0.1).is_err());

    let mut u_ok = [1.0, 1.0, 1.0, 1.0];
    assert!(
        stepper
            .step_2d_adi(&ok_op, &mut u_ok, f64::NAN, 0.1)
            .is_err()
    );
    assert_eq!(u_ok, [1.0, 1.0, 1.0, 1.0]);

    let bad_op = DummyOp2D { produce_nan: true };
    assert!(stepper.step_2d_adi(&bad_op, &mut u_ok, 0.0, 0.1).is_err());
    assert_eq!(u_ok, [1.0, 1.0, 1.0, 1.0]);

    // SLV negative-rate American Put >= European Put & >= intrinsic:
    let hp = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.2,
        rho: -0.3,
    };
    let cfg = HestonSlvFdmConfig {
        nx: 41,
        nv: 15,
        nt: 20,
        mixing_factor: 0.5,
        ..HestonSlvFdmConfig::default()
    };
    let cal_neg = calibrate_heston_slv_fdm(10.0, -0.05, 0.0, 2.0, &hp, |_, _| 0.2, &cfg).unwrap();
    let slv_eu =
        price_heston_slv_fdm_vanilla(&cal_neg, 100.0, 2.0, false, false, 61, 15, 40).unwrap();
    let slv_am =
        price_heston_slv_fdm_vanilla(&cal_neg, 100.0, 2.0, false, true, 61, 15, 40).unwrap();
    assert!(
        slv_am >= slv_eu - 1e-9 && slv_am >= 90.0 - 1e-9,
        "SLV negative-rate Put: am={slv_am}, eu={slv_eu}"
    );

    // SLV dividend-paying American Call >= European Call and >= intrinsic:
    let cal_div = calibrate_heston_slv_fdm(150.0, 0.02, 0.12, 2.0, &hp, |_, _| 0.3, &cfg).unwrap();
    let call_eu =
        price_heston_slv_fdm_vanilla(&cal_div, 100.0, 2.0, true, false, 61, 15, 40).unwrap();
    let call_am =
        price_heston_slv_fdm_vanilla(&cal_div, 100.0, 2.0, true, true, 61, 15, 40).unwrap();
    assert!(
        call_am >= call_eu - 1e-9 && call_am >= 50.0 - 1e-9,
        "SLV dividend American Call: am={call_am}, eu={call_eu}"
    );
}

#[test]
fn cev_absorption_is_an_atom_at_zero_and_quantiles_respect_cash_units() {
    let absorbed = CevRnd::new(1., 2., 0.5).unwrap();
    assert_eq!(absorbed.cdf(-0.1, 1.), 0.);
    assert_eq!(absorbed.cdf(0., 1.), (-0.5_f64).exp());
    assert_eq!(absorbed.invcdf(0.1, 1.), 0.);
    for beta in [0., 0.5, 1., 1.5, 2.] {
        let base = CevRnd::new(1., 0.2, beta).unwrap();
        for f in [1e-180_f64, 1e-20, 1e180] {
            let rnd = CevRnd::new(f, 0.2 * f.powf(1. - beta), beta).unwrap();
            assert!((rnd.pdf(f, 1.) * f - base.pdf(1., 1.)).abs() < 2e-11);
            assert!((rnd.cdf(f, 1.) - base.cdf(1., 1.)).abs() < 2e-12);
            for q in [0.01, 0.5, 0.99] {
                let x = rnd.invcdf(q, 1.);
                assert!(
                    (x / f - base.invcdf(q, 1.)).abs() < 2e-11,
                    "{beta} {f:e} {q} {x:e}"
                );
                assert!((rnd.cdf(x, 1.) - q).abs() < 2e-11);
            }
        }
    }
}

#[test]
fn cir_quantiles_resolve_the_lower_tail_and_finite_time_noncentrality() {
    // The discrete Poisson mixture gives CDF near zero proportional
    // to v^0.01. No fixed absolute quantile tolerance resolves this tail.
    let cir = SquareRootCirRnd::new(0.02, 1., 0.005, 1.).unwrap();
    for (q, want) in [
        (0.01, 1.8350169287186155e-200),
        (0.5, 1.4475731154843414e-30),
        (0.99, 0.3386225946621686),
    ] {
        let x = cir.invcdf(q, 1.);
        assert!((x / want - 1.).abs() < 1e-10, "{q} {x:e} {want:e}");
        assert!((cir.cdf(x, 1.) - q).abs() < 2e-12);
    }
    // e^60 at t=0 leaves unit conditional mean above the stationary
    // contribution at t=60. Quantiles from chi-squared(df=.64,ncp=16)/16.
    let cir = SquareRootCirRnd::new(60_f64.exp(), 1., 0.04, 0.5).unwrap();
    assert!((cir.cdf(1., 60.) - 0.5181405776748398).abs() < 2e-13);
    assert!((cir.pdf(1., 60.) - 0.7924308190044943).abs() < 2e-13);
    assert!((cir.invcdf(0.5, 60.) - 0.9772532587559284).abs() < 2e-12);
}

#[test]
fn heston_and_bsm_short_horizons_use_total_standard_deviation() {
    let huge = BsmRnd::new(1., 0., 0., 1e155).unwrap();
    assert!((huge.invcdf(0.5, 1e-310) + 0.5).abs() < 1e-13);
    let bsm = BsmRnd::new(1., 0., 0., 0.2).unwrap();
    for sigma_v in [0., 0.3] {
        let heston = HestonRnd::new(
            1.,
            0.,
            0.,
            HestonParams {
                v0: 0.04,
                kappa: 1.,
                theta: 0.04,
                sigma_v,
                rho: -0.7,
            },
        )
        .unwrap();
        let t = 1e-10;
        for q in [0.1, 0.5, 0.9] {
            let x = bsm.invcdf(q, t);
            assert!((heston.pdf(x, t) / bsm.pdf(x, t) - 1.).abs() < 5e-5);
            assert!((heston.cdf(x, t) - q).abs() < 1e-5);
            assert!((heston.invcdf(q, t) - x).abs() < 1e-10);
        }
    }
}

#[test]
fn local_vol_mesh_resolves_short_time_without_losing_the_forward() {
    for spot in [1., 100.] {
        let t = 1e-10;
        let bsm = BsmRnd::new(spot, 0.04, 0.01, 0.2).unwrap();
        let density =
            LocalVolFokkerPlanck1dRnd::new(spot, 0.04, 0.01, t, |_, _| 0.2, 201, 100).unwrap();
        let j = density.times.len() - 1;
        let e: f64 = density
            .x_nodes
            .iter()
            .zip(&density.cell_widths)
            .zip(&density.slices[j])
            .map(|((&x, &dx), &p)| x.exp() * dx * p)
            .sum();
        assert!((density.slice_mass(j) - 1.).abs() < 1e-13);
        assert!((e / spot - (0.03 * t).exp()).abs() < 1e-12);
        for q in [0.1, 0.5, 0.9] {
            let x = bsm.invcdf(q, t);
            assert!((density.pdf(x, t) / bsm.pdf(x, t) - 1.).abs() < 0.005);
            assert!((density.cdf(x, t) - q).abs() < 0.001);
            assert!((density.invcdf(q, t) - x).abs() < 0.001 * t.sqrt());
        }
    }
}

#[test]
fn cir_origin_uses_the_right_density_limit() {
    // With v0=0 and df=2 the finite-time distribution is exponential.
    let exp = SquareRootCirRnd::new(0., 2., 0.25, 1.).unwrap();
    assert!((exp.pdf(0., 0.5) - 4. / (-(-1_f64).exp_m1())).abs() < 1e-14);
    assert_eq!(exp.stationary_pdf(0.), 4.);
    let low = SquareRootCirRnd::new(0., 2., 0.1, 1.).unwrap();
    assert_eq!(low.pdf(0., 1.), f64::INFINITY);
    assert_eq!(low.stationary_pdf(0.), f64::INFINITY);
}

#[test]
fn cir_density_resolves_large_order_and_argument_together() {
    // Both df and noncentrality are O(sigma^-2). Values from the
    // noncentral chi-squared density with a separate Poisson sum.
    for (sigma, want) in [
        (1e-3, 3033.6866921114834),
        (1e-4, 30336.899611659366),
        (1e-5, 303368.99938540795),
    ] {
        let d = SquareRootCirRnd::new(0.04, 1., 0.04, sigma).unwrap();
        let observed = d.pdf(0.04, 1.);
        assert!((observed / want - 1.).abs() < 1e-10, "{sigma} {observed}");
    }
}

#[test]
fn cev_cdf_retains_the_gaussian_and_inverse_bessel_tails() {
    // Killed Brownian motion. The reflected lower tail is at -28.
    let normal = CevRnd::new(1., 0.05, 0.).unwrap();
    let p = ql_math::norm_cdf(-12.) + ql_math::norm_cdf(-28.);
    assert!((normal.cdf(0.4, 1.) / p - 1.).abs() < 1e-10);
    assert!((normal.invcdf(p, 1.) - 0.4).abs() < 1e-12);
    // For beta=2, 1/(alpha F) is the radius of a 3D unit Gaussian
    // whose center is at radius 5. Integrate its tail from radius 17.
    let bessel = CevRnd::new(1., 0.2, 2.).unwrap();
    let p = ql_math::norm_cdf(-12.)
        + ql_math::norm_cdf(-22.)
        + (ql_math::norm_pdf(12.) - ql_math::norm_pdf(22.)) / 5.;
    assert!((bessel.cdf(5. / 17., 1.) / p - 1.).abs() < 1e-10);
    assert!((bessel.invcdf(p, 1.) - 5. / 17.).abs() < 1e-12);
}

#[test]
fn narrow_local_vol_density_transports_the_forward_before_diffusion() {
    let t = 5.;
    let rate = 0.08;
    let sigma = 0.001;
    let d = LocalVolFokkerPlanck1dRnd::new(1., rate, 0., t, |_, _| sigma, 201, 100).unwrap();
    let normal = BsmRnd::new(1., rate, 0., sigma).unwrap();
    for (i, p) in d.slices.iter().enumerate() {
        let moment: f64 = p
            .iter()
            .zip(&d.cell_widths)
            .zip(&d.x_nodes)
            .map(|((&p, &dx), &x)| p * dx * x.exp())
            .sum();
        assert!(
            (moment / ((rate * d.times[i]).exp()) - 1.).abs() < 1e-8,
            "{i} {moment}"
        );
    }
    for t in [0.5, 2.25, 4.975, 5.] {
        let x = normal.invcdf(0.5, t);
        assert!((d.pdf(x, t) / normal.pdf(x, t) - 1.).abs() < 0.01);
        assert!((d.invcdf(0.5, t) - x).abs() < 1e-6);
    }
}

#[test]
fn local_vol_density_is_continuous_across_the_first_slice() {
    let normal = BsmRnd::new(1., 0.03, 0.01, 0.2).unwrap();
    let d = LocalVolFokkerPlanck1dRnd::new(1., 0.03, 0.01, 1., |_, _| 0.2, 201, 100).unwrap();
    let t = d.times[1];
    assert_eq!(d.cdf(f64::MAX, 0.5 * t), 1.);
    assert_eq!(d.cdf(-f64::MAX, 0.5 * t), 0.);
    for q in [0.1, 0.5, 0.9] {
        let x = normal.invcdf(q, t);
        assert!((d.pdf(x, t.next_down()) / d.pdf(x, t) - 1.).abs() < 1e-10);
        assert!((d.pdf(x, t) / normal.pdf(x, t) - 1.).abs() < 0.02);
        for f in [0.01, 0.5, 0.99999, 1., 2., 4.] {
            let y = d.invcdf(q, f * t);
            assert!((d.cdf(y, f * t) - q).abs() < 2e-10);
        }
    }
}

fn slv_constant_market(
    unit: f64,
    xi: f64,
    rho: f64,
    t: f64,
    vol: f64,
) -> ql_pde::HestonSlvFdmCalibration {
    let h = HestonParams {
        v0: 0.01 * unit * unit,
        theta: 0.16 * unit * unit,
        kappa: 1.8,
        sigma_v: xi * unit,
        rho,
    };
    calibrate_heston_slv_fdm(
        100.,
        0.03,
        0.01,
        t,
        &h,
        |_, _| vol,
        &HestonSlvFdmConfig::default(),
    )
    .unwrap()
}

#[test]
fn slv_deterministic_variance_is_a_single_atom_independent_of_correlation() {
    let cal = slv_constant_market(1., 0., -0.8, 1., 0.22);
    let other = slv_constant_market(1., 0., 0.8, 1., 0.22);
    assert_eq!(cal.times, other.times);
    for (&t, row) in cal.times.iter().zip(&cal.leverage_slices) {
        let v = 0.16 - 0.15 * (-1.8 * t).exp();
        assert!(
            row.iter().all(|l| (l * v.sqrt() - 0.22).abs() < 2e-14),
            "{t}"
        );
    }
    assert!(cal.terminal_density == other.terminal_density);
    let v = 0.16 - 0.15 * (-1.8_f64).exp();
    let nv = cal.v_grid.len();
    let j = cal
        .v_grid
        .iter()
        .position(|&x| (x - v).abs() < 1e-14)
        .unwrap();
    for row in cal.terminal_density.chunks_exact(nv) {
        assert!(row.iter().enumerate().all(|(m, &p)| p == 0. || m == j));
    }
}

#[test]
fn slv_terminal_conditionals_match_the_published_joint_density() {
    let vol = 0.22;
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.8,
        sigma_v: 0.45,
        rho: -0.75,
    };
    let d = calibrate_heston_slv_fdm(
        100.,
        0.03,
        0.01,
        1.,
        &h,
        |_, _| vol,
        &HestonSlvFdmConfig::default(),
    )
    .unwrap();
    let width = |x: &[f64], i: usize| 0.5 * (x[(i + 1).min(x.len() - 1)] - x[i.saturating_sub(1)]);
    let mut ev = 0.;
    let mut fwd = 0.;
    let mut mass = 0.;
    for (i, p) in d.terminal_density.chunks_exact(d.v_grid.len()).enumerate() {
        let mut px = 0.;
        let mut vp = 0.;
        for (j, &pv) in p.iter().enumerate() {
            let w = pv * width(&d.v_grid, j);
            px += w;
            vp += w * d.v_grid[j];
        }
        let dx = width(&d.log_spot_grid, i);
        assert!((d.marginal_log_spot_density[i] - px).abs() < 1e-12);
        if px * dx > 0.001 {
            assert!((d.conditional_variance_terminal[i] - vp / px).abs() < 1e-12);
            assert!((d.leverage(1., d.spot_grid[i]) * (vp / px).sqrt() - vol).abs() < 1e-12);
        }
        ev += dx * vp;
        mass += dx * px;
        fwd += dx * px * d.spot_grid[i];
    }
    assert!((mass - 1.).abs() < 1e-12);
    assert!((ev - 0.04).abs() < 1e-4, "{ev}");
    assert!((fwd / 100. - 0.02_f64.exp()).abs() < 1e-4, "{fwd}");
}

#[test]
fn slv_variance_units_leave_the_leveraged_process_unchanged() {
    let mut prices = Vec::new();
    for u in [1., 0.001, 1000.] {
        let c = slv_constant_market(u, 0.3, -0.6, 1., 0.22);
        assert!((c.leverage(0., 100.) * 0.1 * u - 0.22).abs() < 1e-12);
        let price = price_heston_slv_fdm_vanilla(&c, 100., 1., true, false, 81, 41, 60).unwrap();
        prices.push(price);
    }
    assert!(
        prices.iter().all(|&x| (x - prices[0]).abs() < 1e-8),
        "{prices:?}"
    );
}

#[test]
fn slv_short_and_narrow_markets_do_not_inherit_a_mesh_volatility() {
    for (t, vol) in [(1e-6, 0.2), (1., 0.001)] {
        let c = slv_constant_market(1., 0., -0.6, t, vol);
        let k = 100. * (0.02 * t).exp();
        let pv = price_heston_slv_fdm_vanilla(&c, k, t, true, false, 81, 41, 60).unwrap();
        let exact = black_scholes_price(100., k, vol, t, 0.03, 0.01, true);
        assert!((pv / exact - 1.).abs() < 0.01, "{t} {pv} {exact}");
    }
}

#[test]
fn slv_stiff_variance_boundary_preserves_the_local_volatility_marginal() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.01,
        kappa: 0.5,
        sigma_v: 0.75,
        rho: -0.95,
    };
    let d = calibrate_heston_slv_fdm(
        100.,
        0.04,
        0.01,
        3.,
        &h,
        |_, _| 0.05,
        &HestonSlvFdmConfig::default(),
    )
    .unwrap();
    let f = 100. * 0.09_f64.exp();
    let call = price_heston_slv_fdm_vanilla(&d, f, 3., true, false, 81, 41, 60).unwrap();
    let reference = black_scholes_price(100., f, 0.05, 3., 0.04, 0.01, true);
    let mut rolled = 0.;
    let mut forward = 0.;
    for i in 0..d.spot_grid.len() {
        let n = d.spot_grid.len();
        let dx = 0.5 * (d.log_spot_grid[(i + 1).min(n - 1)] - d.log_spot_grid[i.saturating_sub(1)]);
        let mass = d.marginal_log_spot_density[i] * dx;
        rolled += mass * (d.spot_grid[i] - f).max(0.);
        forward += mass * d.spot_grid[i];
    }
    assert!((forward / f - 1.).abs() < 1e-4, "{forward} {f}");
    assert!(
        (rolled * (-0.12_f64).exp() / reference - 1.).abs() < 0.01,
        "{rolled}"
    );
    assert!((call / reference - 1.).abs() < 0.05, "{call} {reference}");
}

#[test]
fn slv_terminal_cell_average_is_homogeneous_in_spot_and_strike() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.8,
        sigma_v: 0.,
        rho: -0.65,
    };
    let config = HestonSlvFdmConfig {
        nx: 101,
        nv: 21,
        nt: 60,
        ..Default::default()
    };
    let f = 0.03_f64.exp();
    for spot in [1e-170, 1., 1e170] {
        let c = calibrate_heston_slv_fdm(spot, 0.04, 0.01, 1., &h, |_, _| 0.2, &config).unwrap();
        for call in [true, false] {
            let exact = black_scholes_price(1., f, 0.2, 1., 0.04, 0.01, call);
            let pv =
                price_heston_slv_fdm_vanilla(&c, spot * f, 1., call, false, 101, 21, 60).unwrap();
            assert!(
                (pv / spot / exact - 1.).abs() < 0.001,
                "{spot} {pv} {exact}"
            );
        }
    }
}
