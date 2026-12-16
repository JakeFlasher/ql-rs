use ql_instruments::{Fd1dBlackScholesEngine, OptionType};
use ql_mc::*;
use ql_models::*;
use ql_vol::black76_greeks;

#[test]
fn qmc_sobol_bridge_and_simd_gbm_match_black_scholes() {
    let sim = GbmSoaSimulator::new(100.0, 0.2, 0.03, 0.01, 1.0, 8_192, 16, 42);
    let exact = sim.analytical(100.0, true);
    let qmc = sim.price_european_qmc(100.0, true);
    let (mc, se) = sim.price_european(100.0, true);

    assert!((qmc - exact).abs() < 1e-2, "qmc={qmc} exact={exact}");
    assert!(
        (mc - exact).abs() < 3.5 * se + 2e-2,
        "mc={mc} exact={exact} se={se}"
    );
}

#[test]
fn heston_qe_matches_cos_in_feller_violating_regime() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 1.0,
        theta: 0.04,
        sigma_v: 0.5,
        rho: -0.7,
    };
    assert!(!p.satisfies_feller());
    let sim = HestonQeSimulator::new(p, 100.0, 0.02, 0.0, 1.0, 16_384, 32, 7);
    let (mc_price, se) = sim.price_european(100.0, true);
    let cos_price = CosHestonEngine::default().price(&p, 100.0, 100.0, 0.02, 0.0, 1.0, true);
    assert!(
        (mc_price - cos_price).abs() < 3.5 * se + 2e-2,
        "mc={mc_price} cos={cos_price} se={se}"
    );
}

#[test]
fn tape_checkpoint_pathwise_greeks_and_constant_memory() {
    let spot: f64 = 100.0;
    let vol: f64 = 0.2;
    let rate: f64 = 0.03;
    let div: f64 = 0.0;
    let strike: f64 = 100.0;
    let expiry: f64 = 1.0;

    let (p, delta, vega, _rho, len) =
        mc_gbm_pathwise_tape(spot, vol, rate, div, strike, expiry, 16_384, 42);
    let fwd = spot * ((rate - div) * expiry).exp();
    let df = (-rate * expiry).exp();
    let (bs_p, bs_d_fwd, _, bs_vega, _, _, _, _) =
        black76_greeks(fwd, strike, vol, expiry, df, true);
    let bs_delta = bs_d_fwd * ((rate - div) * expiry).exp();

    assert!((p - bs_p).abs() < 1e-1, "p={p} bs_p={bs_p}");
    assert!(
        (delta - bs_delta).abs() < 2e-2,
        "delta={delta} bs_delta={bs_delta}"
    );
    assert!(
        (vega - bs_vega).abs() < 6e-1,
        "vega={vega} bs_vega={bs_vega}"
    );
    assert!(len <= 20, "peak tape len={len}");
}

#[test]
fn two_pass_amc_matches_1d_pde_american_put() {
    let amc = AmcEngine {
        n_calibration_paths: 8_192,
        n_valuation_paths: 16_384,
        n_steps: 32,
        basis_degree: 3,
        seed: 123,
    };
    let (amc_put, se) = amc.price_american(105.0, 100.0, 0.20, 0.05, 1.0, false);
    let pde_put = Fd1dBlackScholesEngine::new(200, 200).price_american_ad(
        100.0,
        105.0,
        1.0,
        0.20,
        0.05,
        OptionType::Put,
    );
    let eur_put = ql_vol::black_scholes_price(100.0, 105.0, 0.20, 1.0, 0.05, 0.0, false);

    assert!(amc_put > eur_put + 0.3, "amc={amc_put} eur={eur_put}");
    assert!(
        (amc_put - pde_put).abs() < 3.5 * se + 8e-2,
        "amc={amc_put} pde={pde_put} se={se}"
    );
}

#[test]
fn amc_policy_pays_at_maturity_when_not_exercised_early() {
    let amc = AmcEngine {
        n_calibration_paths: 1,
        n_valuation_paths: 1,
        n_steps: 1,
        basis_degree: 0,
        seed: 7,
    };
    let policy = ExerciseBoundaryPolicy {
        coeffs: vec![Vec::new()],
        spot_scale: 100.0,
        in_sample_continuation: f64::INFINITY,
        is_call: true,
    };
    let (value, _) = amc.price_with_policy(&policy, 90.0, 100.0, 0.0, 0.01, 1.0, true);
    assert!((value - (100.0 - 90.0 * (-0.01_f64).exp())).abs() < 1e-12);
}

#[test]
fn burley_owen_points_are_stratified() {
    let g = BurleyOwenSobol::new(3, 17);
    let mut bins = vec![vec![0u32; 1024]; 3];
    let mut point = vec![0.0; 3];
    for i in 0..1024u32 {
        g.point_at(i, &mut point);
        for d in 0..3 {
            let b = (point[d] * 1024.0).floor() as usize;
            bins[d][b.min(1023)] += 1;
        }
    }
    assert!(bins.iter().all(|v| v.iter().all(|&x| x == 1)));
    let mut oversized = [42.0; 8];
    g.normal_point_at(0, &mut oversized);
    assert_eq!(oversized[3..], [42.0; 5]);
}

#[test]
fn rqmc_asian_returns_finite_stderr() {
    let fixing_times = (1..=16).map(|i| i as f64 / 16.0).collect::<Vec<_>>();
    let spec = AsianArithmeticRqmcSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.03,
        div: 0.0,
        vol: 0.2,
        fixing_times: &fixing_times,
        expiry: 1.0,
        is_call: true,
        points_per_scramble: 128,
        scrambles: 4,
        seed: 19,
    };
    let (price, se) = try_price_asian_arithmetic_rqmc(&spec).expect("valid RQMC Asian inputs");
    assert!(price > 0.0 && se > 0.0 && se < price);
    let mut samples = Vec::with_capacity(2048);
    let rng = PhiloxRng::new(19);
    for p in 0..2048u64 {
        let mut log_s = 100.0f64.ln();
        let mut prev = 0.0;
        let mut sum = 0.0;
        for (j, tm) in (1..=16).map(|i| i as f64 / 16.0).enumerate() {
            let dt = tm - prev;
            log_s += (0.03 - 0.5 * 0.2 * 0.2) * dt + 0.2 * dt.sqrt() * rng.normal4(p, j as u32)[0];
            sum += log_s.exp();
            prev = tm;
        }
        samples.push(((sum / 16.0) - 100.0).max(0.0) * (-0.03f64).exp());
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let mc_se = (samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
        / (samples.len() as f64 * (samples.len() - 1) as f64))
        .sqrt();
    assert!(mc_se > se * 5.0, "rqmc_se={se} mc_se={mc_se}");
    assert!(price > 0.0, "price={price}");
}

#[test]
fn amc_rank_deficient_design_preserves_deterministic_continuations() {
    let engine = ql_mc::AmcEngine {
        n_calibration_paths: 16,
        n_valuation_paths: 16,
        n_steps: 4,
        basis_degree: 5,
        seed: 11,
    };
    let policy = engine.calibrate_policy(100.0, 80.0, 0.0, 0.0, 1.0, false);
    assert!(policy.coeffs.iter().flatten().all(|x| x.is_finite()));
    let (value, se) = engine.price_with_policy(&policy, 100.0, 80.0, 0.0, 0.0, 1.0, false);
    assert!((value - 20.0).abs() < 2e-13);
    assert!(se.abs() < 1e-13);
    assert_eq!(
        policy,
        engine.calibrate_policy(100.0, 80.0, 0.0, 0.0, 1.0, false)
    );
}

#[test]
fn amc_t0_exercise_empty_coeffs_ad_parity_and_call_policy_flag() {
    use ql_ad::{Dual, Real};

    // 1. Deep-ITM put exercises deterministically at t = 0 with exact AD Greeks.
    let deep = AmcEngine {
        n_calibration_paths: 1_024,
        n_valuation_paths: 4_096,
        n_steps: 4,
        basis_degree: 2,
        seed: 42,
    };
    let (price, se) = deep.price_american(100.0, 10.0, 0.01, 0.20, 5.0, false);
    assert!((price - 90.0).abs() < 1e-12, "got {price}");
    assert_eq!(se, 0.0);

    let deep_policy = deep.calibrate_policy(100.0, 10.0, 0.01, 0.20, 5.0, false);
    let deep_ad = deep.price_with_policy_ad(
        &deep_policy,
        Dual::<3>::variable(10.0, 0),
        Dual::<3>::from_f64(100.0),
        Dual::<3>::variable(0.20, 1),
        Dual::<3>::from_f64(0.0),
        Dual::<3>::variable(0.01, 2),
        Dual::<3>::from_f64(5.0),
    );
    assert!((deep_ad.val - 90.0).abs() < 1e-12);
    assert!((deep_ad.d[0] - (-1.0)).abs() < 1e-12);
    assert!(deep_ad.d[1].abs() < 1e-12);
    assert!(deep_ad.d[2].abs() < 1e-12);

    // 2. OTM call with empty early regression steps: f64 and AD paths match identically and preserve is_call.
    let otm_call = AmcEngine {
        n_calibration_paths: 256,
        n_valuation_paths: 4_096,
        n_steps: 10,
        basis_degree: 3,
        seed: 7,
    };
    let call_policy = otm_call.calibrate_policy_with_div(125.0, 100.0, 0.25, 0.02, 0.06, 1.0, true);
    assert!(call_policy.is_call);
    assert!(
        call_policy.coeffs.iter().skip(1).any(|c| c.is_empty()),
        "expected empty early steps for OTM call calibration"
    );
    let (p_f64, _) =
        otm_call.price_with_policy_and_div(&call_policy, 125.0, 100.0, 0.25, 0.02, 0.06, 1.0, true);
    let p_ad_div = otm_call.price_with_policy_ad_and_div(
        &call_policy,
        100.0,
        125.0,
        0.02,
        0.06,
        0.25,
        1.0,
        true,
    );
    let p_ad = otm_call.price_with_policy_ad(&call_policy, 100.0, 125.0, 0.02, 0.06, 0.25, 1.0);
    assert!(
        (p_f64 - p_ad_div).abs() < 1e-12,
        "f64={p_f64} vs ad_div={p_ad_div}"
    );
    assert!((p_f64 - p_ad).abs() < 1e-12, "f64={p_f64} vs ad={p_ad}");
}

#[test]
fn andersen_broadie_upper_bound_ad_matches_crn_fd() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};

    let amc = AmcEngine {
        n_calibration_paths: 2_048,
        n_valuation_paths: 1_024,
        n_steps: 8,
        basis_degree: 3,
        seed: 42,
    };
    let (s0, k0, r0, q0, v0, t0) = (98.0, 100.0, 0.05, 0.0, 0.25, 1.0);
    let policy = amc.calibrate_policy_with_div(k0, s0, v0, r0, q0, t0, false);

    let ad = amc.andersen_broadie_primal_dual_bounds(
        &policy,
        Dual::<4>::variable(s0, 0),
        Dual::<4>::variable(k0, 3),
        Dual::<4>::variable(r0, 1),
        Dual::<4>::from_f64(q0),
        Dual::<4>::variable(v0, 2),
        Dual::<4>::from_f64(t0),
        false,
        16,
    );

    let hs = 1e-5;
    let hk = 1e-5;
    let hr = 1e-6;
    let hv = 1e-6;
    let up_s =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0 + hs, k0, r0, q0, v0, t0, false, 16);
    let dn_s =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0 - hs, k0, r0, q0, v0, t0, false, 16);
    let up_k =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0 + hk, r0, q0, v0, t0, false, 16);
    let dn_k =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0 - hk, r0, q0, v0, t0, false, 16);
    let up_r =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0 + hr, q0, v0, t0, false, 16);
    let dn_r =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0 - hr, q0, v0, t0, false, 16);
    let up_v =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0, q0, v0 + hv, t0, false, 16);
    let dn_v =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0, q0, v0 - hv, t0, false, 16);

    let fd_hi_s = (up_s.upper_bound - dn_s.upper_bound) / (2.0 * hs);
    let fd_hi_k = (up_k.upper_bound - dn_k.upper_bound) / (2.0 * hk);
    let fd_hi_r = (up_r.upper_bound - dn_r.upper_bound) / (2.0 * hr);
    let fd_hi_v = (up_v.upper_bound - dn_v.upper_bound) / (2.0 * hv);
    assert!(
        (ad.upper_bound.d[0] - fd_hi_s).abs() < 1e-5,
        "AB upper d/dS AD={} vs FD={fd_hi_s}",
        ad.upper_bound.d[0]
    );
    assert!(
        (ad.upper_bound.d[3] - fd_hi_k).abs() < 1e-5,
        "AB upper d/dK AD={} vs FD={fd_hi_k}",
        ad.upper_bound.d[3]
    );
    assert!(
        (ad.upper_bound.d[1] - fd_hi_r).abs() < 1e-4,
        "AB upper d/dr AD={} vs FD={fd_hi_r}",
        ad.upper_bound.d[1]
    );
    assert!(
        (ad.upper_bound.d[2] - fd_hi_v).abs() < 1e-4,
        "AB upper d/dvol AD={} vs FD={fd_hi_v}",
        ad.upper_bound.d[2]
    );

    // Reverse-mode TapeVar agrees with Dual<4> to machine precision.
    let guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.input(s0));
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let r_tv = TapeScope::with_active(|t| t.input(r0));
    let v_tv = TapeScope::with_active(|t| t.input(v0));
    let tv_bounds = amc.andersen_broadie_primal_dual_bounds(
        &policy,
        s_tv,
        k_tv,
        r_tv,
        TapeVar::from_f64(q0),
        v_tv,
        TapeVar::from_f64(t0),
        false,
        16,
    );
    let tape = guard.stop().expect("active ArenaTape");
    let adj = tape.gradient_from(tv_bounds.upper_bound);
    assert!((tv_bounds.upper_bound.val() - ad.upper_bound.val).abs() < 1e-12);
    assert!((adj.gradient(s_tv) - ad.upper_bound.d[0]).abs() < 1e-10);
    assert!((adj.gradient(r_tv) - ad.upper_bound.d[1]).abs() < 1e-10);
    assert!((adj.gradient(v_tv) - ad.upper_bound.d[2]).abs() < 1e-10);
    assert!((adj.gradient(k_tv) - ad.upper_bound.d[3]).abs() < 1e-10);

    // Deep-ITM put respects t = 0 exercise in both lower and upper bounds.
    let deep_policy = amc.calibrate_policy(100.0, 10.0, 0.01, 0.20, 5.0, false);
    let deep_ab = amc.andersen_broadie_primal_dual_bounds(
        &deep_policy,
        10.0,
        100.0,
        0.20,
        0.0,
        0.01,
        5.0,
        false,
        8,
    );
    assert!((deep_ab.lower_bound - 90.0).abs() < 1e-12);
    assert!(deep_ab.lower_se.abs() < 1e-12);
    assert!(deep_ab.upper_bound >= 90.0 - 1e-12);
}

#[test]
fn heston_qe_simulator_is_accurate_in_low_variance_regime() {
    let p = HestonParams {
        v0: 1e-12,
        kappa: 1.0,
        theta: 1e-12,
        sigma_v: 1e-6,
        rho: -0.5,
    };
    let sim = HestonQeSimulator::new(p, 100.0, 0.0, 0.0, 1.0, 4_096, 16, 42);
    let (price, se) = sim.price_european(100.0, true);
    let exact = ql_vol::black_scholes_price(100.0, 100.0, 1e-6, 1.0, 0.0, 0.0, true);
    assert!(
        (price - exact).abs() < 3.5 * se + 1e-7,
        "low-variance Heston QE price={price:.6e} +/- {se:.3e} vs exact={exact:.6e}"
    );
}
