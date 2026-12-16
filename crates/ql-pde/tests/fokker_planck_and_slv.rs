use ql_ad::{Dual, Real};
use ql_instruments::{BarrierOption, BarrierType, OptionType};
use ql_models::{DupireLocalVol, HestonParams, heston_cos_price};
use ql_pde::{
    AdiOperator2D, AdiScheme, BsmRnd, CevRnd, HestonRnd, HestonSlvFdmConfig,
    LocalVolFokkerPlanck1dRnd, RiskNeutralDensity, SquareRootCirRnd, TRBDF2_DEFAULT_ALPHA,
    TrBdf2Stepper, TridiagOp1D, calibrate_heston_slv_fdm, price_heston_slv_fdm_barrier,
    price_heston_slv_fdm_vanilla,
};
use ql_vol::{black_scholes_price, implied_black_vol};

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
