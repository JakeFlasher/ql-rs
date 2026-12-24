//! Integration suite for `ql_exotics::ctmc_parisian` (Zhang & Li `arXiv:2107.06605`
//! and Liu, Yang & Zhang `arXiv:2503.11053`).

use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_exotics::{
    BarrierOptionSpec, BarrierType, CtmcAmericanParisianSpec, CtmcDoubleParisianSide,
    CtmcDoubleParisianSpec, CtmcEulerConfig, CtmcMarkovDynamics, CtmcParisianError,
    CtmcParisianSide, CtmcParisianSpec, CtmcSolverMode, MonitoringFrequency, OptionType,
    price_barrier_option, price_ctmc_american_parisian, price_ctmc_double_parisian,
    price_ctmc_parisian, price_ctmc_parisian_richardson, validate_conservative_generator,
};

fn base_parisian_spec<T: Real>(
    dynamics: CtmcMarkovDynamics<T>,
    side: CtmcParisianSide,
    grid_states: usize,
) -> CtmcParisianSpec<T> {
    CtmcParisianSpec {
        option_type: OptionType::Call,
        side,
        spot: T::from_f64(90.0),
        strike: T::from_f64(95.0),
        barrier: T::from_f64(90.0),
        rebate: T::zero(),
        window_duration: T::from_f64(1.0 / 12.0),
        rate: T::from_f64(0.05),
        div_yield: T::zero(),
        expiry: T::one(),
        dynamics,
        grid_states,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    }
}

#[test]
fn in_out_parity_holds_to_machine_precision_across_all_dynamics() {
    let models = [
        CtmcMarkovDynamics::BlackScholes { vol: 0.25 },
        CtmcMarkovDynamics::Cev {
            alpha: 0.9,
            beta: 0.75,
        },
        CtmcMarkovDynamics::KouJump {
            sigma: 0.25,
            lambda: 3.0,
            p_up: 0.5,
            eta_up: 10.0,
            eta_down: 10.0,
        },
        CtmcMarkovDynamics::VarianceGamma {
            sigma: 0.1213,
            theta: -0.1436,
            nu: 0.1686,
        },
        CtmcMarkovDynamics::RegimeSwitchingBs {
            vols: [0.3, 0.5],
            q01: 0.75,
            q10: 0.25,
            initial_regime: 0,
        },
    ];

    for dyn_model in models {
        for (in_side, out_side, barrier) in [
            (
                CtmcParisianSide::DownAndIn,
                CtmcParisianSide::DownAndOut,
                88.0,
            ),
            (CtmcParisianSide::UpAndIn, CtmcParisianSide::UpAndOut, 98.0),
        ] {
            let mut spec_in = base_parisian_spec(dyn_model, in_side, 64);
            spec_in.spot = 92.0;
            spec_in.barrier = barrier;

            let spec_out = CtmcParisianSpec {
                side: out_side,
                ..spec_in
            };

            let rep_in = price_ctmc_parisian(&spec_in).expect("knock-in price");
            let rep_out = price_ctmc_parisian(&spec_out).expect("knock-out price");

            assert!(rep_in.knock_in_price >= -1e-12);
            assert!(rep_out.knock_out_price >= -1e-12);
            assert!(
                (rep_in.ctmc_european_price - rep_out.ctmc_european_price).abs() < 1e-14,
                "European price mismatch on {dyn_model:?}"
            );
            let parity_err = (rep_in.price + rep_out.price - rep_in.ctmc_european_price).abs();
            assert!(
                parity_err < 1e-12,
                "In-Out parity violated ({parity_err:.3e}) on {dyn_model:?}, {in_side:?}"
            );

            // Richardson-extrapolated In-Out parity must also hold identically
            let rich = price_ctmc_parisian_richardson(&spec_in).expect("richardson");
            let rich_err =
                (rich.knock_in_price + rich.knock_out_price - rich.ctmc_european_price).abs();
            assert!(
                rich_err < 1e-12,
                "Richardson parity violated ({rich_err:.3e}) on {dyn_model:?}"
            );
        }
    }
}

#[test]
fn tridiagonal_schur_matches_dense_pade_lu_on_bs_cev_and_cir() {
    // 1. Black-Scholes (both DownAndIn and UpAndIn)
    for (side, barrier) in [
        (CtmcParisianSide::DownAndIn, 88.0),
        (CtmcParisianSide::UpAndIn, 104.0),
    ] {
        let mut s_schur =
            base_parisian_spec(CtmcMarkovDynamics::BlackScholes { vol: 0.22 }, side, 72);
        s_schur.spot = 95.0;
        s_schur.barrier = barrier;
        s_schur.solver_mode = CtmcSolverMode::TridiagonalSchur {
            resolvent_steps: 48,
        };
        let s_dense = CtmcParisianSpec {
            solver_mode: CtmcSolverMode::DenseJumpDiffusion,
            ..s_schur
        };
        let r_schur = price_ctmc_parisian(&s_schur).unwrap();
        let r_dense = price_ctmc_parisian(&s_dense).unwrap();
        assert!(r_schur.used_schur_reduction);
        assert!(!r_dense.used_schur_reduction);
        assert!(
            (r_schur.knock_in_price - r_dense.knock_in_price).abs() < 5e-7,
            "BS {side:?} Schur={} vs Dense={}",
            r_schur.knock_in_price,
            r_dense.knock_in_price
        );
        assert!(
            (r_schur.ctmc_european_price - r_dense.ctmc_european_price).abs() < 5e-7,
            "BS European Schur={} vs Dense={}",
            r_schur.ctmc_european_price,
            r_dense.ctmc_european_price
        );
    }

    // 2. CEV local-vol diffusion (beta = 0.65 and exact beta = 1.0 BS equivalence)
    let mut cev_schur = base_parisian_spec(
        CtmcMarkovDynamics::Cev {
            alpha: 1.15,
            beta: 0.65,
        },
        CtmcParisianSide::DownAndIn,
        72,
    );
    cev_schur.spot = 92.0;
    cev_schur.barrier = 86.0;
    cev_schur.solver_mode = CtmcSolverMode::TridiagonalSchur {
        resolvent_steps: 48,
    };
    let cev_dense = CtmcParisianSpec {
        solver_mode: CtmcSolverMode::DenseJumpDiffusion,
        ..cev_schur
    };
    let rc_s = price_ctmc_parisian(&cev_schur).unwrap();
    let rc_d = price_ctmc_parisian(&cev_dense).unwrap();
    assert!((rc_s.price - rc_d.price).abs() < 5e-7);

    // Exact beta = 1.0 CEV == Black-Scholes oracle
    let cev_bs = base_parisian_spec(
        CtmcMarkovDynamics::Cev {
            alpha: 0.24,
            beta: 1.0,
        },
        CtmcParisianSide::DownAndIn,
        80,
    );
    let pure_bs = base_parisian_spec(
        CtmcMarkovDynamics::BlackScholes { vol: 0.24 },
        CtmcParisianSide::DownAndIn,
        80,
    );
    assert!(
        (price_ctmc_parisian(&cev_bs).unwrap().price
            - price_ctmc_parisian(&pure_bs).unwrap().price)
            .abs()
            < 1e-12
    );

    // 3. CIR Short-Rate Parisian caplet (Zhang & Li §A.3)
    let cir_schur = CtmcParisianSpec {
        option_type: OptionType::Call,
        side: CtmcParisianSide::UpAndIn,
        spot: 0.04,
        strike: 0.045,
        barrier: 0.055,
        rebate: 0.002,
        window_duration: 1.0 / 12.0,
        rate: 0.0,
        div_yield: 0.0,
        expiry: 1.0,
        dynamics: CtmcMarkovDynamics::CirShortRate {
            kappa: 0.6,
            theta: 0.045,
            sigma: 0.08,
        },
        grid_states: 72,
        solver_mode: CtmcSolverMode::TridiagonalSchur {
            resolvent_steps: 48,
        },
        euler: CtmcEulerConfig::default(),
    };
    let cir_dense = CtmcParisianSpec {
        solver_mode: CtmcSolverMode::DenseJumpDiffusion,
        ..cir_schur
    };
    let r_cir_s = price_ctmc_parisian(&cir_schur).unwrap();
    let r_cir_d = price_ctmc_parisian(&cir_dense).unwrap();
    assert!(r_cir_s.used_schur_reduction && !r_cir_d.used_schur_reduction);
    assert!(
        (r_cir_s.knock_in_price - r_cir_d.knock_in_price).abs() < 5e-7,
        "CIR KI Schur={} vs Dense={}",
        r_cir_s.knock_in_price,
        r_cir_d.knock_in_price
    );
    assert!(
        (r_cir_s.knock_out_price - r_cir_d.knock_out_price).abs() < 5e-7,
        "CIR KO+rebate Schur={} vs Dense={}",
        r_cir_s.knock_out_price,
        r_cir_d.knock_out_price
    );
}

#[test]
fn zhang_li_2021_tables_1_to_4_benchmarks_reproduced() {
    // Zhang & Li (2021, arXiv:2107.06605) Section 5, Tables 1-4:
    // S0 = L = 90, K = 95, r = 0.05, d = 0, D = 1/12, T = 1, Down-and-In Parisian Call.

    // Table 1: Black-Scholes (sigma = 0.20, Exact = 1.97866)
    let bs_spec = base_parisian_spec(
        CtmcMarkovDynamics::BlackScholes { vol: 0.20 },
        CtmcParisianSide::DownAndIn,
        200,
    );
    let bs_rep = price_ctmc_parisian_richardson(&bs_spec).unwrap();
    assert!(
        (bs_rep.price - 1.97866).abs() < 1.0e-3,
        "Table 1 BS Richardson={} vs 1.97866",
        bs_rep.price
    );

    // Table 2: Kou jump-diffusion (sigma = 0.30, lambda = 3.0, p = 0.5, eta+ = eta- = 10.0, Exact = 4.55552)
    let kou_spec = base_parisian_spec(
        CtmcMarkovDynamics::KouJump {
            sigma: 0.30,
            lambda: 3.0,
            p_up: 0.5,
            eta_up: 10.0,
            eta_down: 10.0,
        },
        CtmcParisianSide::DownAndIn,
        130,
    );
    let kou_rep = price_ctmc_parisian_richardson(&kou_spec).unwrap();
    assert!(
        (kou_rep.price - 4.55552).abs() < 3.5e-3,
        "Table 2 Kou Richardson={} vs 4.55552",
        kou_rep.price
    );

    // Table 3: Variance Gamma (sigma = 0.1213, theta = -0.1436, nu = 0.1686, Exact = 1.05872)
    let vg_spec = base_parisian_spec(
        CtmcMarkovDynamics::VarianceGamma {
            sigma: 0.1213,
            theta: -0.1436,
            nu: 0.1686,
        },
        CtmcParisianSide::DownAndIn,
        160,
    );
    let vg_rep = price_ctmc_parisian_richardson(&vg_spec).unwrap();
    assert!(
        (vg_rep.price - 1.05872).abs() < 6.0e-3,
        "Table 3 VG Richardson={} vs 1.05872",
        vg_rep.price
    );

    // Table 4: 2-State Regime-Switching BS (vols = [0.3, 0.5], q01 = 0.75, q10 = 0.25, regime 0, Exact = 4.30229)
    let rs_spec = base_parisian_spec(
        CtmcMarkovDynamics::RegimeSwitchingBs {
            vols: [0.30, 0.50],
            q01: 0.75,
            q10: 0.25,
            initial_regime: 0,
        },
        CtmcParisianSide::DownAndIn,
        120,
    );
    let rs_rep = price_ctmc_parisian_richardson(&rs_spec).unwrap();
    assert!(
        (rs_rep.price - 4.30229).abs() < 4.0e-3,
        "Table 4 RS-BS Richardson={} vs 4.30229",
        rs_rep.price
    );
}

#[test]
fn vanishing_window_limit_double_parisian_monotonicity_and_american_parisian() {
    // 1. As D -> 0^+, CTMC Parisian Down-and-In converges monotonically up toward standard continuous barrier
    let cont_barrier = price_barrier_option(&BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownAndIn,
        spot: 100.0,
        strike: 100.0,
        barrier: 90.0,
        rebate: 0.0,
        rate: 0.05,
        div_yield: 0.0,
        vol: 0.20,
        expiry: 1.0,
        monitoring: MonitoringFrequency::Continuous,
    });

    let mut prev_ki = 0.0;
    for &(d_win, gs) in &[
        (0.12, 160usize),
        (0.04, 160),
        (0.01, 200),
        (1e-4, 480),
        (1e-5, 900),
    ] {
        let mut s = base_parisian_spec(
            CtmcMarkovDynamics::BlackScholes { vol: 0.20 },
            CtmcParisianSide::DownAndIn,
            gs,
        );
        s.spot = 100.0;
        s.strike = 100.0;
        s.barrier = 90.0;
        s.window_duration = d_win;
        let p = price_ctmc_parisian_richardson(&s).unwrap().price;
        assert!(
            p > prev_ki,
            "DI price must increase as window D shrinks: D={d_win}, p={p}, prev={prev_ki}"
        );
        assert!(
            p <= cont_barrier + 1e-3,
            "Parisian DI must not exceed continuous barrier: p={p} vs cont={cont_barrier}"
        );
        prev_ki = p;
    }
    // By Chesney-Jeanblanc-Picqué-Yor, Brownian Parisian convergence to continuous barrier
    // has leading O(sqrt(D)) barrier shift L_eff = L * exp(-sigma * sqrt(pi * D / 2)).
    let chesney_yor_barrier = price_barrier_option(&BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownAndIn,
        spot: 100.0,
        strike: 100.0,
        barrier: 90.0 * (-0.20 * (std::f64::consts::PI * 1e-5 / 2.0).sqrt()).exp(),
        rebate: 0.0,
        rate: 0.05,
        div_yield: 0.0,
        vol: 0.20,
        expiry: 1.0,
        monitoring: MonitoringFrequency::Continuous,
    });
    assert!(
        (prev_ki - cont_barrier).abs() < 0.045,
        "D=1e-5 Parisian DI ({prev_ki}) should converge to continuous DI ({cont_barrier})"
    );
    assert!(
        (prev_ki - chesney_yor_barrier).abs() < 0.015,
        "D=1e-5 Parisian DI ({prev_ki}) vs Chesney-Yor asymptotic ({chesney_yor_barrier})"
    );

    // 2. Two-Sided Double Parisian monotonicity & Schur-vs-Dense agreement
    let mk_double = |d_lo: f64, d_hi: f64, mode: CtmcSolverMode| CtmcDoubleParisianSpec {
        option_type: OptionType::Call,
        side: CtmcDoubleParisianSide::KnockOut,
        spot: 100.0,
        strike: 100.0,
        lower_barrier: 85.0,
        upper_barrier: 120.0,
        lower_window: d_lo,
        upper_window: d_hi,
        rebate: 0.0,
        rate: 0.05,
        div_yield: 0.01,
        expiry: 1.0,
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: 0.22 },
        grid_states: 80,
        solver_mode: mode,
        euler: CtmcEulerConfig::default(),
    };

    let d_short = price_ctmc_double_parisian(&mk_double(0.04, 0.04, CtmcSolverMode::Auto)).unwrap();
    let d_long = price_ctmc_double_parisian(&mk_double(0.12, 0.12, CtmcSolverMode::Auto)).unwrap();
    let d_dense =
        price_ctmc_double_parisian(&mk_double(0.04, 0.04, CtmcSolverMode::DenseJumpDiffusion))
            .unwrap();

    assert!(d_short.used_schur_reduction && !d_dense.used_schur_reduction);
    assert!((d_short.price - d_dense.price).abs() < 1e-6);
    assert!(
        (d_short.knock_in_price + d_short.knock_out_price - d_short.ctmc_european_price).abs()
            < 1e-12
    );
    // Longer excursion windows make knock-out harder => higher KO price, lower KI price
    assert!(d_long.knock_out_price > d_short.knock_out_price);
    assert!(d_long.knock_in_price < d_short.knock_in_price);

    // Single-sided knock-out upper-bounds two-sided knock-out on the same barrier
    let single_do = price_ctmc_parisian(&CtmcParisianSpec {
        option_type: OptionType::Call,
        side: CtmcParisianSide::DownAndOut,
        spot: 100.0,
        strike: 100.0,
        barrier: 85.0,
        rebate: 0.0,
        window_duration: 0.04,
        rate: 0.05,
        div_yield: 0.01,
        expiry: 1.0,
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: 0.22 },
        grid_states: 80,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    })
    .unwrap();
    assert!(d_short.knock_out_price < single_do.knock_out_price);

    // 3. Liu-Yang-Zhang (2503.11053) American Down-and-In Parisian:
    // (a) Non-dividend Call (d = 0, r = 0.05 > 0): American DI Call == European DI Call!
    let am_call = price_ctmc_american_parisian(&CtmcAmericanParisianSpec {
        option_type: OptionType::Call,
        side: CtmcParisianSide::DownAndIn,
        spot: 95.0,
        strike: 95.0,
        barrier: 90.0,
        window_duration: 1.0 / 12.0,
        rate: 0.05,
        div_yield: 0.0,
        expiry: 1.0,
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: 0.25 },
        grid_states: 96,
        exercise_steps: 64,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    })
    .unwrap();
    assert!(
        (am_call.price - am_call.european_parisian_price).abs() < 1e-12,
        "Non-dividend American DI call ({}) must equal European DI call ({})",
        am_call.price,
        am_call.european_parisian_price
    );

    // (b) Positive-rate Put (r = 0.06, d = 0): American DI Put > European DI Put strictly!
    let am_put_spec = CtmcAmericanParisianSpec {
        option_type: OptionType::Put,
        side: CtmcParisianSide::DownAndIn,
        spot: 95.0,
        strike: 100.0,
        barrier: 90.0,
        window_duration: 1.0 / 12.0,
        rate: 0.06,
        div_yield: 0.0,
        expiry: 1.0,
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: 0.25 },
        grid_states: 80,
        exercise_steps: 64,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    let am_put = price_ctmc_american_parisian(&am_put_spec).unwrap();
    let am_put_dense = price_ctmc_american_parisian(&CtmcAmericanParisianSpec {
        solver_mode: CtmcSolverMode::DenseJumpDiffusion,
        ..am_put_spec
    })
    .unwrap();
    assert!(
        am_put.price > am_put.european_parisian_price + 0.15,
        "American DI put ({}) must strictly exceed European DI put ({})",
        am_put.price,
        am_put.european_parisian_price
    );
    assert!(am_put.price <= am_put.vanilla_american_price + 1e-10);
    assert!(
        (am_put.price - am_put_dense.price).abs() < 5e-6,
        "American DI Schur ({}) vs Dense ({})",
        am_put.price,
        am_put_dense.price
    );
}

#[test]
fn dual2_and_tape_greeks_match_central_finite_differences_and_errors_reject_invalid_inputs() {
    let s0 = 96.0_f64;
    let v0 = 0.24_f64;
    let eval_primal = |spot: f64, vol: f64| {
        let spec = CtmcParisianSpec {
            option_type: OptionType::Call,
            side: CtmcParisianSide::DownAndOut,
            spot,
            strike: 95.0,
            barrier: 88.0,
            rebate: 1.5,
            window_duration: 1.0 / 12.0,
            rate: 0.05,
            div_yield: 0.01,
            expiry: 1.0,
            dynamics: CtmcMarkovDynamics::BlackScholes { vol },
            grid_states: 96,
            solver_mode: CtmcSolverMode::Auto,
            euler: CtmcEulerConfig::default(),
        };
        price_ctmc_parisian(&spec).unwrap().price
    };

    // Dual2<2> for simultaneous (Delta, Gamma, Vega, Volga, Vanna)
    let spot_d2 = Dual2::<2>::variable(s0, 0);
    let vol_d2 = Dual2::<2>::variable(v0, 1);
    let spec_d2 = CtmcParisianSpec {
        option_type: OptionType::Call,
        side: CtmcParisianSide::DownAndOut,
        spot: spot_d2,
        strike: Dual2::from_value(95.0),
        barrier: Dual2::from_value(88.0),
        rebate: Dual2::from_value(1.5),
        window_duration: Dual2::from_value(1.0 / 12.0),
        rate: Dual2::from_value(0.05),
        div_yield: Dual2::from_value(0.01),
        expiry: Dual2::from_value(1.0),
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: vol_d2 },
        grid_states: 96,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    let rep_d2 = price_ctmc_parisian(&spec_d2).unwrap();
    let p0 = eval_primal(s0, v0);
    assert!((rep_d2.price.val - p0).abs() < 1e-12);

    let hs = 1e-4;
    let fd_delta = (eval_primal(s0 + hs, v0) - eval_primal(s0 - hs, v0)) / (2.0 * hs);
    let hs_gamma = 2e-3;
    let fd_gamma = (eval_primal(s0 + hs_gamma, v0) - 2.0 * p0 + eval_primal(s0 - hs_gamma, v0))
        / (hs_gamma * hs_gamma);

    let hv = 1e-5;
    let fd_vega = (eval_primal(s0, v0 + hv) - eval_primal(s0, v0 - hv)) / (2.0 * hv);

    assert!(
        (rep_d2.price.d1[0] - fd_delta).abs() < 1e-6,
        "Dual2 Delta={} vs FD={}",
        rep_d2.price.d1[0],
        fd_delta
    );
    assert!(
        (rep_d2.price.d2[0][0] - fd_gamma).abs() < 1e-6,
        "Dual2 Gamma={} vs FD={}",
        rep_d2.price.d2[0][0],
        fd_gamma
    );
    assert!(
        (rep_d2.price.d1[1] - fd_vega).abs() < 1e-6,
        "Dual2 Vega={} vs FD={}",
        rep_d2.price.d1[1],
        fd_vega
    );

    // Reverse-mode TapeVar gradient check (including Kou jump parameter differentiation)
    let _guard = TapeScope::guard();
    let t_spot = TapeScope::with_active(|t| t.input(s0));
    let t_vol = TapeScope::with_active(|t| t.input(v0));
    let t_lam = TapeScope::with_active(|t| t.input(2.0));
    let kou_tape = CtmcParisianSpec {
        option_type: OptionType::Put,
        side: CtmcParisianSide::DownAndIn,
        spot: t_spot,
        strike: ql_ad::TapeVar::from_f64(95.0),
        barrier: ql_ad::TapeVar::from_f64(88.0),
        rebate: ql_ad::TapeVar::zero(),
        window_duration: ql_ad::TapeVar::from_f64(1.0 / 12.0),
        rate: ql_ad::TapeVar::from_f64(0.05),
        div_yield: ql_ad::TapeVar::zero(),
        expiry: ql_ad::TapeVar::one(),
        dynamics: CtmcMarkovDynamics::KouJump {
            sigma: t_vol,
            lambda: t_lam,
            p_up: ql_ad::TapeVar::from_f64(0.5),
            eta_up: ql_ad::TapeVar::from_f64(10.0),
            eta_down: ql_ad::TapeVar::from_f64(10.0),
        },
        grid_states: 40,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    let tape_out = price_ctmc_parisian(&kou_tape).unwrap().price;
    let grads = TapeScope::gradient_from(tape_out);
    let kou_d1 = CtmcParisianSpec {
        option_type: OptionType::Put,
        side: CtmcParisianSide::DownAndIn,
        spot: Dual::<3>::variable(s0, 0),
        strike: Dual::from_value(95.0),
        barrier: Dual::from_value(88.0),
        rebate: Dual::from_value(0.0),
        window_duration: Dual::from_value(1.0 / 12.0),
        rate: Dual::from_value(0.05),
        div_yield: Dual::from_value(0.0),
        expiry: Dual::from_value(1.0),
        dynamics: CtmcMarkovDynamics::KouJump {
            sigma: Dual::variable(v0, 1),
            lambda: Dual::variable(2.0, 2),
            p_up: Dual::from_value(0.5),
            eta_up: Dual::from_value(10.0),
            eta_down: Dual::from_value(10.0),
        },
        grid_states: 40,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    let rep_kou_d1 = price_ctmc_parisian(&kou_d1).unwrap();
    assert!((grads.gradient(t_spot) - rep_kou_d1.price.d[0]).abs() < 1e-10);
    assert!((grads.gradient(t_vol) - rep_kou_d1.price.d[1]).abs() < 1e-10);
    assert!((grads.gradient(t_lam) - rep_kou_d1.price.d[2]).abs() < 1e-10);

    // Input validation & conservative generator rejection contracts
    let valid = base_parisian_spec(
        CtmcMarkovDynamics::BlackScholes { vol: 0.2 },
        CtmcParisianSide::DownAndIn,
        32,
    );
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            window_duration: 0.0,
            ..valid
        }),
        Err(CtmcParisianError::InvalidParameter {
            field: "window_duration",
            ..
        })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            expiry: -0.5,
            ..valid
        }),
        Err(CtmcParisianError::InvalidParameter {
            field: "expiry",
            ..
        })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec { spot: 0.0, ..valid }),
        Err(CtmcParisianError::InvalidParameter { field: "spot", .. })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            strike: -1.0,
            ..valid
        }),
        Err(CtmcParisianError::InvalidParameter {
            field: "strike",
            ..
        })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            barrier: 0.0,
            ..valid
        }),
        Err(CtmcParisianError::InvalidParameter {
            field: "barrier",
            ..
        })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            grid_states: 15,
            ..valid
        }),
        Err(CtmcParisianError::GridTooSmall { grid_states: 15 })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            spot: f64::NAN,
            ..valid
        }),
        Err(CtmcParisianError::NonFiniteInput { field: "spot" })
    ));
    assert!(matches!(
        price_ctmc_parisian(&CtmcParisianSpec {
            dynamics: CtmcMarkovDynamics::KouJump {
                sigma: 0.2,
                lambda: 1.0,
                p_up: 0.5,
                eta_up: 5.0,
                eta_down: 5.0,
            },
            solver_mode: CtmcSolverMode::TridiagonalSchur {
                resolvent_steps: 16
            },
            ..valid
        }),
        Err(CtmcParisianError::IncompatibleSolverMode { .. })
    ));
    assert!(matches!(
        validate_conservative_generator(&[vec![-1.0, 0.8], vec![0.5, -0.5]]),
        Err(CtmcParisianError::NonConservativeGenerator { row: 0, .. })
    ));
}

#[test]
fn ctmc_parisian_all_four_entry_points_roll_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let (s_tv, v_tv) = TapeScope::with_active(|t| (t.input(1e308), t.input(0.20)));
    let before = TapeScope::with_active(|t| t.len());

    // Trigger a late numerical failure (spot/strike at 1e308 overflows grid payoffs after
    // recording CTMC matrix & solver nodes on the active ArenaTape).
    let overflow_single = CtmcParisianSpec {
        option_type: OptionType::Call,
        side: CtmcParisianSide::DownAndIn,
        spot: s_tv,
        strike: TapeVar::from_f64(1e308),
        barrier: TapeVar::from_f64(9e307),
        rebate: TapeVar::zero(),
        window_duration: TapeVar::from_f64(1.0 / 12.0),
        rate: TapeVar::from_f64(0.05),
        div_yield: TapeVar::zero(),
        expiry: TapeVar::from_f64(1.0),
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: v_tv },
        grid_states: 24,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    assert!(price_ctmc_parisian(&overflow_single).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(price_ctmc_parisian_richardson(&overflow_single).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let overflow_double = CtmcDoubleParisianSpec {
        option_type: OptionType::Call,
        side: CtmcDoubleParisianSide::KnockOut,
        spot: s_tv,
        strike: TapeVar::from_f64(1e308),
        lower_barrier: TapeVar::from_f64(8.5e307),
        upper_barrier: TapeVar::from_f64(1.2e308),
        lower_window: TapeVar::from_f64(0.05),
        upper_window: TapeVar::from_f64(0.05),
        rebate: TapeVar::zero(),
        rate: TapeVar::from_f64(0.05),
        div_yield: TapeVar::zero(),
        expiry: TapeVar::from_f64(1.0),
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: v_tv },
        grid_states: 24,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    assert!(price_ctmc_double_parisian(&overflow_double).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let overflow_american = CtmcAmericanParisianSpec {
        option_type: OptionType::Put,
        side: CtmcParisianSide::DownAndOut,
        spot: s_tv,
        strike: TapeVar::from_f64(1e308),
        barrier: TapeVar::from_f64(8.5e307),
        window_duration: TapeVar::from_f64(0.05),
        rate: TapeVar::from_f64(0.05),
        div_yield: TapeVar::zero(),
        expiry: TapeVar::from_f64(1.0),
        dynamics: CtmcMarkovDynamics::BlackScholes { vol: v_tv },
        grid_states: 24,
        exercise_steps: 4,
        solver_mode: CtmcSolverMode::Auto,
        euler: CtmcEulerConfig::default(),
    };
    assert!(price_ctmc_american_parisian(&overflow_american).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}
