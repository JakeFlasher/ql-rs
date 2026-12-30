use ql_commodities::*;

#[test]
#[allow(clippy::field_reassign_with_default)]
fn carma_cos_and_storage_dual_bounds_are_finite() {
    let mut option = LevyCarmaCosSpec::default();
    option.spot = 50.0;
    option.strike = 50.0;
    option.jump_intensity = 0.2;
    option.jump_volatility = 0.1;
    let priced = try_price_levy_carma_cos(&option).unwrap();
    assert!(priced.price.is_finite() && priced.forward.is_finite());
    assert!(priced.martingale_error.abs() < 1e-14);

    let mut s = PrimalDualBessStorageSpec::default();
    s.decision_times = vec![0.25, 0.5, 0.75, 1.0];
    s.prices = vec![30.0, 60.0, 20.0, 70.0];
    s.max_soc = 10.0;
    s.initial_soc = 5.0;
    s.max_charge = 2.0;
    s.max_discharge = 2.0;
    let report = solve_primal_dual_bess_storage(&s).unwrap();
    assert!(report.lower_bound <= report.value && report.value <= report.upper_bound);
    assert!(report.duality_gap >= 0.0);
    assert_eq!(report.regimes.len(), s.decision_times.len());
}

#[test]
fn levy_carma_cos_uses_discount_factor_and_ou_convexity() {
    use ql_ad::{Dual, Real};

    let kappa = 1.0_f64;
    let t = 1.0_f64;
    let vol = 0.20_f64;
    let ou_var = vol * vol * (1.0 - (-2.0 * kappa * t).exp()) / (2.0 * kappa);

    for &rate in &[0.0, 0.05, -0.02] {
        let df = (-rate * t).exp();
        let expected_fwd = 100.0 * (rate * t + 0.5 * ou_var).exp();
        for is_call in [true, false] {
            let spec = LevyCarmaCosSpec {
                spot: 100.0,
                strike: 100.0,
                maturity: t,
                rate,
                long_run_mean: 100.0_f64.ln(),
                volatility: vol,
                is_call,
                ..Default::default()
            };
            let rep = try_price_levy_carma_cos(&spec).unwrap();
            let b76 = ql_vol::black76_price(expected_fwd, 100.0, ou_var.sqrt(), t, df, is_call);
            assert!(
                (rep.forward - expected_fwd).abs() < 1e-12,
                "rate={rate}: fwd {} vs {expected_fwd}",
                rep.forward
            );
            assert!(
                (rep.price - b76).abs() < 1e-6,
                "rate={rate} call={is_call}: price {} vs b76 {b76}",
                rep.price
            );
            assert!(rep.price > 0.0);
        }
    }

    // Compensated jumps preserve the martingale forward while raising total variance & option value.
    let no_jump = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: 100.0,
        strike: 100.0,
        maturity: t,
        rate: 0.03,
        long_run_mean: 100.0_f64.ln(),
        volatility: vol,
        ..Default::default()
    })
    .unwrap();
    let with_jump = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: 100.0,
        strike: 100.0,
        maturity: t,
        rate: 0.03,
        long_run_mean: 100.0_f64.ln(),
        volatility: vol,
        jump_intensity: 0.5,
        jump_mean: 0.05,
        jump_volatility: 0.15,
        ..Default::default()
    })
    .unwrap();
    assert!((with_jump.forward - no_jump.forward).abs() < 1e-12);
    assert!(with_jump.price > no_jump.price);

    // Dual sensitivities w.r.t. spot and rate match central finite differences.
    let eval = |spot: f64, rate: f64| {
        try_price_levy_carma_cos(&LevyCarmaCosSpec {
            spot,
            strike: 100.0,
            maturity: 1.0,
            rate,
            long_run_mean: 100.0_f64.ln(),
            volatility: 0.20,
            ..Default::default()
        })
        .unwrap()
        .price
    };
    let ad = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: Dual::<2>::variable(100.0, 0),
        strike: Dual::from_value(100.0),
        maturity: Dual::from_value(1.0),
        rate: Dual::<2>::variable(0.05, 1),
        long_run_mean: Dual::from_value(100.0_f64.ln()),
        volatility: Dual::from_value(0.20),
        ..Default::default()
    })
    .unwrap();
    let h = 1e-6;
    let fd_s = (eval(100.0 + h, 0.05) - eval(100.0 - h, 0.05)) / (2.0 * h);
    let fd_r = (eval(100.0, 0.05 + h) - eval(100.0, 0.05 - h)) / (2.0 * h);
    assert!((ad.price.d[0] - fd_s).abs() < 1e-6);
    assert!((ad.price.d[1] - fd_r).abs() < 1e-6);
    assert!(ad.price.all_lanes_finite());
}

#[test]
fn levy_carma_cos_exact_fourier_parity_poisson_oracle_kappa_zero_and_ad() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

    let spot = 100.0_f64;
    let t = 1.25_f64;
    let rate = 0.045_f64;
    let cy = 0.02_f64;
    let kappa = 0.85_f64;
    let mu_bar = 95.0_f64.ln();
    let vol = 0.24_f64;
    let lambda = 0.9_f64;
    let mu_j = -0.06_f64;
    let sig_j = 0.18_f64;

    let df = (-rate * t).exp();
    let ou_var = vol * vol * (1.0 - (-2.0 * kappa * t).exp()) / (2.0 * kappa);
    let mu_ou = spot.ln() * (-kappa * t).exp() + mu_bar * (1.0 - (-kappa * t).exp());
    let expected_fwd = ((rate - cy) * t + mu_ou + 0.5 * ou_var).exp();

    // Independent analytical oracle: Merton/Poisson-weighted Black-76 series.
    let jump_m = (mu_j + 0.5 * sig_j * sig_j).exp() - 1.0;
    let lt = lambda * t;
    let poisson_black76 = |strike: f64, is_call: bool| -> f64 {
        let mut price = 0.0;
        let mut weight = (-lt).exp();
        for n in 0..=45 {
            let fn_val =
                expected_fwd * (-lt * jump_m + (n as f64) * (mu_j + 0.5 * sig_j * sig_j)).exp();
            let var_n = ou_var + (n as f64) * sig_j * sig_j;
            let vol_n = (var_n / t).sqrt();
            price += weight * ql_vol::black76_price(fn_val, strike, vol_n, t, df, is_call);
            weight *= lt / ((n + 1) as f64);
        }
        price
    };

    for &k in &[65.0, 85.0, 100.0, 115.0, 145.0] {
        let base = LevyCarmaCosSpec {
            spot,
            strike: k,
            maturity: t,
            rate,
            convenience_yield: cy,
            mean_reversion: kappa,
            long_run_mean: mu_bar,
            volatility: vol,
            jump_intensity: lambda,
            jump_mean: mu_j,
            jump_volatility: sig_j,
            cos_terms: 192,
            truncation_width: 12.0,
            is_call: true,
        };
        let call = try_price_levy_carma_cos(&base).unwrap();
        let put = try_price_levy_carma_cos(&LevyCarmaCosSpec {
            is_call: false,
            ..base
        })
        .unwrap();

        // True phi(0) == 1 and martingale_error == |phi(-i) - F| / F < 1e-12.
        assert!((call.characteristic_at_zero - 1.0).abs() < 1e-15);
        assert!(call.martingale_error < 1e-12);
        assert!((call.forward - expected_fwd).abs() < 1e-12);

        // Exact put-call parity: C - P == e^{-rT} (F - K).
        let parity_err = (call.price - put.price - df * (call.forward - k)).abs();
        assert!(parity_err < 1e-12, "strike={k} parity_err={parity_err}");

        // Exact agreement with independent Poisson-weighted Black-76 series!
        let ref_call = poisson_black76(k, true);
        let ref_put = poisson_black76(k, false);
        assert!(
            (call.price - ref_call).abs() < 1e-10,
            "strike={k} call={} ref={ref_call}",
            call.price
        );
        assert!(
            (put.price - ref_put).abs() < 1e-10,
            "strike={k} put={} ref={ref_put}",
            put.price
        );
    }

    // Zero mean-reversion limit (kappa == 0) reduces smoothly to Merton jump-diffusion.
    let spec_k0 = LevyCarmaCosSpec {
        spot,
        strike: 105.0,
        maturity: t,
        rate,
        convenience_yield: cy,
        mean_reversion: 0.0,
        long_run_mean: mu_bar,
        volatility: vol,
        jump_intensity: lambda,
        jump_mean: mu_j,
        jump_volatility: sig_j,
        cos_terms: 192,
        truncation_width: 12.0,
        is_call: true,
    };
    let rep_k0 = try_price_levy_carma_cos(&spec_k0).unwrap();
    let rep_keps = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        mean_reversion: 1e-8,
        ..spec_k0
    })
    .unwrap();
    assert!((rep_k0.price - rep_keps.price).abs() < 1e-5);
    assert!(rep_k0.martingale_error < 1e-12);

    // Zero jump limit matches Black-76 to < 1e-12.
    let no_j = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot,
        strike: 105.0,
        maturity: t,
        rate,
        convenience_yield: cy,
        mean_reversion: kappa,
        long_run_mean: mu_bar,
        volatility: vol,
        jump_intensity: 0.0,
        jump_mean: 0.0,
        jump_volatility: 0.0,
        cos_terms: 192,
        truncation_width: 12.0,
        is_call: true,
    })
    .unwrap();
    let b76_ref = ql_vol::black76_price(expected_fwd, 105.0, (ou_var / t).sqrt(), t, df, true);
    assert!((no_j.price - b76_ref).abs() < 1e-12);

    // Dual<6>, Dual2<2>, TapeVar AD parity wrt parameters + rollback on error.
    let p0 = [spot, 102.0, rate, cy, vol, lambda];
    let eval_p = |p: [f64; 6]| {
        try_price_levy_carma_cos(&LevyCarmaCosSpec {
            spot: p[0],
            strike: p[1],
            maturity: t,
            rate: p[2],
            convenience_yield: p[3],
            mean_reversion: kappa,
            long_run_mean: mu_bar,
            volatility: p[4],
            jump_intensity: p[5],
            jump_mean: mu_j,
            jump_volatility: sig_j,
            cos_terms: 192,
            truncation_width: 12.0,
            is_call: true,
        })
        .unwrap()
        .price
    };
    let d1 = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: Dual::<6>::variable(p0[0], 0),
        strike: Dual::variable(p0[1], 1),
        maturity: Dual::from_value(t),
        rate: Dual::variable(p0[2], 2),
        convenience_yield: Dual::variable(p0[3], 3),
        mean_reversion: Dual::from_value(kappa),
        long_run_mean: Dual::from_value(mu_bar),
        volatility: Dual::variable(p0[4], 4),
        jump_intensity: Dual::variable(p0[5], 5),
        jump_mean: Dual::from_value(mu_j),
        jump_volatility: Dual::from_value(sig_j),
        cos_terms: 192,
        truncation_width: Dual::from_value(12.0),
        is_call: true,
    })
    .unwrap();
    let h = 1e-6;
    for i in 0..6 {
        let mut up = p0;
        let mut dn = p0;
        up[i] += h;
        dn[i] -= h;
        let fd = (eval_p(up) - eval_p(dn)) / (2.0 * h);
        assert!(
            (d1.price.d[i] - fd).abs() < 1e-6 * fd.abs().max(1.0),
            "COS Dual[{i}]={} vs fd={fd}",
            d1.price.d[i]
        );
    }

    // Dual2<2> in (spot, volatility) matches 2nd-order central FD.
    let d2 = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: Dual2::<2>::variable(p0[0], 0),
        strike: Dual2::from_value(p0[1]),
        maturity: Dual2::from_value(t),
        rate: Dual2::from_value(p0[2]),
        convenience_yield: Dual2::from_value(p0[3]),
        mean_reversion: Dual2::from_value(kappa),
        long_run_mean: Dual2::from_value(mu_bar),
        volatility: Dual2::variable(p0[4], 1),
        jump_intensity: Dual2::from_value(p0[5]),
        jump_mean: Dual2::from_value(mu_j),
        jump_volatility: Dual2::from_value(sig_j),
        cos_terms: 192,
        truncation_width: Dual2::from_value(12.0),
        is_call: true,
    })
    .unwrap();
    let h_s = 1e-3;
    let h_v = 1e-4;
    let c0 = eval_p(p0);
    let mut ps_u = p0;
    let mut ps_d = p0;
    ps_u[0] += h_s;
    ps_d[0] -= h_s;
    let fd_ss = (eval_p(ps_u) - 2.0 * c0 + eval_p(ps_d)) / (h_s * h_s);
    let mut pv_u = p0;
    let mut pv_d = p0;
    pv_u[4] += h_v;
    pv_d[4] -= h_v;
    let fd_vv = (eval_p(pv_u) - 2.0 * c0 + eval_p(pv_d)) / (h_v * h_v);
    assert!((d2.price.d1[0] - d1.price.d[0]).abs() < 1e-12);
    assert!((d2.price.d1[1] - d1.price.d[4]).abs() < 1e-12);
    assert!((d2.price.d2[0][0] - fd_ss).abs() < 1e-5);
    assert!((d2.price.d2[1][1] - fd_vv).abs() < 1e-4);

    // TapeVar reverse mode + rollback on invalid input.
    let guard = TapeScope::guard();
    let tv_in: [TapeVar; 6] = TapeScope::with_active(|tp| std::array::from_fn(|i| tp.input(p0[i])));
    let tv_rep = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: tv_in[0],
        strike: tv_in[1],
        maturity: TapeVar::from_f64(t),
        rate: tv_in[2],
        convenience_yield: tv_in[3],
        mean_reversion: TapeVar::from_f64(kappa),
        long_run_mean: TapeVar::from_f64(mu_bar),
        volatility: tv_in[4],
        jump_intensity: tv_in[5],
        jump_mean: TapeVar::from_f64(mu_j),
        jump_volatility: TapeVar::from_f64(sig_j),
        cos_terms: 192,
        truncation_width: TapeVar::from_f64(12.0),
        is_call: true,
    })
    .unwrap();
    let grad = TapeScope::gradient_from(tv_rep.price);
    for i in 0..6 {
        assert!((grad.gradient(tv_in[i]) - d1.price.d[i]).abs() < 1e-10);
    }
    let before = TapeScope::with_active(|tp| tp.len());
    assert!(
        try_price_levy_carma_cos(&LevyCarmaCosSpec {
            spot: TapeVar::from_f64(-1.0),
            ..Default::default()
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|tp| tp.len()), before);
    drop(guard.stop());
}

#[test]
fn deterministic_bess_storage_exact_pwl_value_renewable_credit_and_ad() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

    // 4-step arbitrage schedule (unit dt = 1.0 per step for clean analytical basis):
    // prices = [20, 80, 15, 90], times = [1.0, 2.0, 3.0, 4.0], r = 0.04
    // min_soc = 1.0, max_soc = 5.0, initial_soc = 2.0, max_charge = 1.7, max_discharge = 2.3
    // eta_c = 0.90, eta_d = 0.85, degradation_cost = 1.5
    // Notice discharge convention in solver: delta_soc = -d * dt / eta_d, cash = (p - deg) * d * dt,
    // and charge convention: delta_soc = +eta_c * c * dt, cash = -(p + deg) * c * dt.
    // Optimal continuous dispatch:
    //   t=0 (p=20): charge full c0 = 1.7 -> SoC = 2.0 + 0.90*1.7 = 3.53
    //   t=1 (p=80): discharge max d1 = min(2.3, (3.53 - 1.0)*0.85) = 2.1505 -> SoC = 1.0
    //   t=2 (p=15): charge full c2 = 1.7 -> SoC = 1.0 + 0.90*1.7 = 2.53
    //   t=3 (p=90): discharge max d3 = min(2.3, (2.53 - 1.0)*0.85) = 1.3005 -> terminal_soc = 1.0!
    let times = vec![1.0, 2.0, 3.0, 4.0];
    let prices = vec![20.0, 80.0, 15.0, 90.0];
    let renew = vec![0.4, 0.2, 0.6, 0.3];
    let reserve = vec![0.5, 0.5, 0.5, 0.5];
    let r = 0.04;
    let eta_c = 0.90;
    let eta_d = 0.85;
    let deg = 1.5;
    let mc = 1.7;
    let md = 2.3;

    let spec = PrimalDualBessStorageSpec {
        decision_times: times.clone(),
        prices: prices.clone(),
        renewable_generation: renew.clone(),
        reserve_capacity: reserve.clone(),
        min_soc: 1.0,
        max_soc: 5.0,
        initial_soc: 2.0,
        max_charge: mc,
        max_discharge: md,
        charge_efficiency: eta_c,
        discharge_efficiency: eta_d,
        degradation_cost: deg,
        discount_rate: r,
        soc_grid_points: 11, // exact PWL ignores coarse grid discretization!
    };
    let rep = solve_primal_dual_bess_storage(&spec).unwrap();

    // Check exact step-by-step continuous LP optimum (including interior partial discharge at t=1):
    // Since df3 * m_d(3) = e^{-0.16} * 0.85 * 88.5 = 64.102 > df1 * m_d(1) = e^{-0.08} * 0.85 * 78.5 = 61.595,
    // it is strictly optimal to hold enough energy at t=1 so that after full charge at t=2 (+eta_c * mc),
    // the battery enters t=3 at `min_soc + md / eta_d` and discharges the FULL `md = 2.3` at $90!
    //   t=0 (p=20): full charge c0 = mc -> s1 = 2.0 + eta_c * mc = 3.53
    //   t=1 (p=80): partial discharge to s2 = (1.0 + md / eta_d) - eta_c * mc = 2.175882...
    //               => d1_opt = (s1 - s2) * eta_d = (1.0 + 2*eta_c*mc)*eta_d - md
    //   t=2 (p=15): full charge c2 = mc -> s3 = 1.0 + md / eta_d = 3.705882...
    //   t=3 (p=90): full discharge d3_opt = md = 2.3 -> terminal_soc = 1.0!
    let dfs: Vec<f64> = times.iter().map(|&t| (-r * t).exp()).collect();
    let c0 = mc;
    let s1 = 2.0 + eta_c * c0;
    let s3 = 1.0 + md / eta_d;
    let s2 = s3 - eta_c * mc;
    let d1_opt = (s1 - s2) * eta_d; // interior partial discharge (< md = 2.3, s2 > 1.0)!
    let c2 = mc;
    let d3_opt = md;
    let exo = |k: usize| prices[k] * renew[k] + 0.01 * reserve[k];
    let expected_val = dfs[0] * (exo(0) - (prices[0] + deg) * c0)
        + dfs[1] * (exo(1) + (prices[1] - deg) * d1_opt)
        + dfs[2] * (exo(2) - (prices[2] + deg) * c2)
        + dfs[3] * (exo(3) + (prices[3] - deg) * d3_opt);

    assert!(
        (rep.value - expected_val).abs() < 1e-11,
        "BESS value={} expected={expected_val}",
        rep.value
    );
    assert!(
        (rep.terminal_soc - 1.0).abs() < 1e-12,
        "terminal_soc={}",
        rep.terminal_soc
    );
    assert!(rep.duality_gap < 1e-11, "gap={}", rep.duality_gap);
    assert!(rep.lower_bound <= rep.value + 1e-12 && rep.value <= rep.upper_bound + 1e-12);
    // Regimes: Charge (2=full), Discharge (3=interior partial!), Charge (2=full), Discharge (4=full).
    assert_eq!(rep.regimes, vec![2u8, 3u8, 2u8, 4u8]);

    // Renewable generation is credited consistently on BOTH charge and discharge steps!
    for step in 0..4 {
        let mut bumped = spec.clone();
        bumped.renewable_generation[step] += 1.0;
        let rep_b = solve_primal_dual_bess_storage(&bumped).unwrap();
        let expected_delta = dfs[step] * prices[step];
        assert!(
            ((rep_b.value - rep.value) - expected_delta).abs() < 1e-11,
            "step={step}: delta={} expected={expected_delta}",
            rep_b.value - rep.value
        );
    }

    // Dual<4>, Dual2<2>, and TapeVar AD wrt (eta_c, eta_d, max_charge, prices[3]) match analytical derivatives!
    let d1 = solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
        decision_times: times.iter().map(|&x| Dual::<4>::from_value(x)).collect(),
        prices: vec![
            Dual::<4>::from_value(prices[0]),
            Dual::from_value(prices[1]),
            Dual::from_value(prices[2]),
            Dual::variable(prices[3], 3),
        ],
        renewable_generation: renew.iter().map(|&x| Dual::from_value(x)).collect(),
        reserve_capacity: reserve.iter().map(|&x| Dual::from_value(x)).collect(),
        min_soc: Dual::from_value(1.0),
        max_soc: Dual::from_value(5.0),
        initial_soc: Dual::from_value(2.0),
        max_charge: Dual::variable(mc, 2),
        max_discharge: Dual::from_value(md),
        charge_efficiency: Dual::variable(eta_c, 0),
        discharge_efficiency: Dual::variable(eta_d, 1),
        degradation_cost: Dual::from_value(deg),
        discount_rate: Dual::from_value(r),
        soc_grid_points: 11,
    })
    .unwrap();
    // Exact analytical derivatives on this optimal LP basis:
    // d1_opt = (1.0 + 2*eta_c*mc)*eta_d - md, d3_opt = md (constant wrt eta_c, eta_d, mc!).
    let d_eta_c = dfs[1] * (prices[1] - deg) * (2.0 * mc * eta_d);
    let d_eta_d = dfs[1] * (prices[1] - deg) * (1.0 + 2.0 * eta_c * mc);
    let d_mc = -dfs[0] * (prices[0] + deg) - dfs[2] * (prices[2] + deg)
        + dfs[1] * (prices[1] - deg) * (2.0 * eta_c * eta_d);
    let d_p3 = dfs[3] * (renew[3] + d3_opt);
    assert!((d1.value.d[0] - d_eta_c).abs() < 1e-11);
    assert!((d1.value.d[1] - d_eta_d).abs() < 1e-11);
    assert!((d1.value.d[2] - d_mc).abs() < 1e-11);
    assert!((d1.value.d[3] - d_p3).abs() < 1e-11);

    // Dual2<2> cross-derivative d^2 V / (d eta_c d eta_d) == dfs[1] * (prices[1] - deg) * 2 * mc!
    let d2 = solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
        decision_times: times.iter().map(|&x| Dual2::<2>::from_value(x)).collect(),
        prices: prices.iter().map(|&x| Dual2::<2>::from_value(x)).collect(),
        renewable_generation: renew.iter().map(|&x| Dual2::from_value(x)).collect(),
        reserve_capacity: reserve.iter().map(|&x| Dual2::from_value(x)).collect(),
        min_soc: Dual2::from_value(1.0),
        max_soc: Dual2::from_value(5.0),
        initial_soc: Dual2::from_value(2.0),
        max_charge: Dual2::from_value(mc),
        max_discharge: Dual2::from_value(md),
        charge_efficiency: Dual2::variable(eta_c, 0),
        discharge_efficiency: Dual2::variable(eta_d, 1),
        degradation_cost: Dual2::from_value(deg),
        discount_rate: Dual2::from_value(r),
        soc_grid_points: 11,
    })
    .unwrap();
    let expected_d2_cd = dfs[1] * (prices[1] - deg) * (2.0 * mc);
    assert!((d2.value.d2[0][1] - expected_d2_cd).abs() < 1e-11);

    // TapeVar reverse mode + rollback on invalid input.
    let guard = TapeScope::guard();
    let (ec_tv, ed_tv, mc_tv, p3_tv) = TapeScope::with_active(|tp| {
        (
            tp.input(eta_c),
            tp.input(eta_d),
            tp.input(mc),
            tp.input(prices[3]),
        )
    });
    let tv_rep = solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
        decision_times: times.iter().map(|&x| TapeVar::from_f64(x)).collect(),
        prices: vec![
            TapeVar::from_f64(prices[0]),
            TapeVar::from_f64(prices[1]),
            TapeVar::from_f64(prices[2]),
            p3_tv,
        ],
        renewable_generation: renew.iter().map(|&x| TapeVar::from_f64(x)).collect(),
        reserve_capacity: reserve.iter().map(|&x| TapeVar::from_f64(x)).collect(),
        min_soc: TapeVar::from_f64(1.0),
        max_soc: TapeVar::from_f64(5.0),
        initial_soc: TapeVar::from_f64(2.0),
        max_charge: mc_tv,
        max_discharge: TapeVar::from_f64(md),
        charge_efficiency: ec_tv,
        discharge_efficiency: ed_tv,
        degradation_cost: TapeVar::from_f64(deg),
        discount_rate: TapeVar::from_f64(r),
        soc_grid_points: 11,
    })
    .unwrap();
    let grad = TapeScope::gradient_from(tv_rep.value);
    assert!((grad.gradient(ec_tv) - d_eta_c).abs() < 1e-11);
    assert!((grad.gradient(ed_tv) - d_eta_d).abs() < 1e-11);
    assert!((grad.gradient(mc_tv) - d_mc).abs() < 1e-11);
    assert!((grad.gradient(p3_tv) - d_p3).abs() < 1e-11);
    let before = TapeScope::with_active(|tp| tp.len());
    assert!(
        solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
            decision_times: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.25)],
            prices: vec![TapeVar::from_f64(30.0), TapeVar::from_f64(40.0)],
            ..Default::default()
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|tp| tp.len()), before);
    drop(guard.stop());
}

#[test]
fn stochastic_bess_storage_brown_smith_sun_dual_bounds_zero_gap_and_danskin_ad() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};

    // 1. Deterministic limit (volatility = 0, jump_intensity = 0): zero duality gap matching
    //    exact deterministic `solve_primal_dual_bess_storage` along the deterministic OU trajectory!
    let times = vec![0.25, 0.50, 0.75, 1.00];
    let p0 = 35.0_f64;
    let kappa = 2.0_f64;
    let long_run_log = 65.0_f64.ln();
    let det_stoch_spec = StochasticBessStorageSpec {
        decision_times: times.clone(),
        initial_price: p0,
        mean_reversion: kappa,
        long_run_log_price: long_run_log,
        volatility: 0.0,
        jump_intensity: 0.0,
        jump_mean: 0.0,
        jump_volatility: 0.0,
        min_soc: 0.0,
        max_soc: 10.0,
        initial_soc: 4.0,
        max_charge: 3.0,
        max_discharge: 3.0,
        charge_efficiency: 0.92,
        discharge_efficiency: 0.90,
        degradation_cost: 1.0,
        discount_rate: 0.03,
        soc_grid_points: 17,
        training_paths: 32,
        evaluation_paths: 32,
        basis_degree: 2,
        seed: 7,
    };
    let rep0 = solve_stochastic_primal_dual_bess_storage(&det_stoch_spec).unwrap();
    // Deterministic OU log-price path: x_t = e^{-kappa t} ln(p0) + (1 - e^{-kappa t}) long_run_log.
    let det_prices: Vec<f64> = times
        .iter()
        .map(|&t| {
            let decay = (-kappa * t).exp();
            (decay * p0.ln() + (1.0 - decay) * long_run_log).exp()
        })
        .collect();
    let ref_det = solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
        decision_times: times.clone(),
        prices: det_prices,
        min_soc: det_stoch_spec.min_soc,
        max_soc: det_stoch_spec.max_soc,
        initial_soc: det_stoch_spec.initial_soc,
        max_charge: det_stoch_spec.max_charge,
        max_discharge: det_stoch_spec.max_discharge,
        charge_efficiency: det_stoch_spec.charge_efficiency,
        discharge_efficiency: det_stoch_spec.discharge_efficiency,
        degradation_cost: det_stoch_spec.degradation_cost,
        discount_rate: det_stoch_spec.discount_rate,
        soc_grid_points: 17,
        ..Default::default()
    })
    .unwrap();
    assert!(rep0.duality_gap < 1e-10, "sigma=0 gap={}", rep0.duality_gap);
    assert!(
        (rep0.lower_bound - ref_det.value).abs() < 1e-10,
        "L0={} det={}",
        rep0.lower_bound,
        ref_det.value
    );
    assert!(
        (rep0.upper_bound - ref_det.value).abs() < 1e-10,
        "U0={} det={}",
        rep0.upper_bound,
        ref_det.value
    );

    // 2. Stochastic OU + compound jumps: certifies E[L_0] <= V_0^* <= E[U_0], tight gap,
    //    real-options volatility value above deterministic trajectory.
    let stoch_spec = StochasticBessStorageSpec {
        volatility: 0.45,
        jump_intensity: 1.5,
        jump_mean: 0.05,
        jump_volatility: 0.18,
        soc_grid_points: 17,
        training_paths: 192,
        evaluation_paths: 256,
        basis_degree: 3,
        seed: 42,
        ..det_stoch_spec.clone()
    };
    let rep = solve_stochastic_primal_dual_bess_storage(&stoch_spec).unwrap();
    assert!(
        rep.lower_bound <= rep.upper_bound + 1e-9,
        "L={} U={}",
        rep.lower_bound,
        rep.upper_bound
    );
    assert!(rep.duality_gap >= 0.0);
    assert!(rep.lower_bound_std_err > 0.0 && rep.upper_bound_std_err > 0.0);
    assert!(
        rep.expected_terminal_soc >= stoch_spec.min_soc - 1e-9
            && rep.expected_terminal_soc <= stoch_spec.max_soc + 1e-9
    );
    assert!(
        rep.lower_bound > ref_det.value,
        "stochastic lower={} should exceed deterministic value={}",
        rep.lower_bound,
        ref_det.value
    );
    let rel_gap = rep.duality_gap / rep.upper_bound.abs().max(1.0);
    assert!(
        rel_gap < 0.15,
        "rel_gap={rel_gap} L={} U={}",
        rep.lower_bound,
        rep.upper_bound
    );

    // 3. <T: Real> Danskin sensitivities (Dual and TapeVar) match central FD on primal/dual bounds.
    let small_spec = StochasticBessStorageSpec {
        volatility: 0.35,
        jump_intensity: 0.0,
        soc_grid_points: 11,
        training_paths: 64,
        evaluation_paths: 64,
        basis_degree: 2,
        seed: 11,
        ..det_stoch_spec.clone()
    };
    let eval_s = |ip: f64, ec: f64, mc_v: f64| {
        let r = solve_stochastic_primal_dual_bess_storage(&StochasticBessStorageSpec {
            initial_price: ip,
            charge_efficiency: ec,
            max_charge: mc_v,
            ..small_spec.clone()
        })
        .unwrap();
        (r.lower_bound, r.upper_bound)
    };
    let ad_rep = solve_stochastic_primal_dual_bess_storage(&StochasticBessStorageSpec {
        decision_times: times.iter().map(|&x| Dual::<3>::from_value(x)).collect(),
        initial_price: Dual::variable(small_spec.initial_price, 0),
        mean_reversion: Dual::from_value(small_spec.mean_reversion),
        long_run_log_price: Dual::from_value(small_spec.long_run_log_price),
        volatility: Dual::from_value(small_spec.volatility),
        jump_intensity: Dual::from_value(small_spec.jump_intensity),
        jump_mean: Dual::from_value(small_spec.jump_mean),
        jump_volatility: Dual::from_value(small_spec.jump_volatility),
        min_soc: Dual::from_value(small_spec.min_soc),
        max_soc: Dual::from_value(small_spec.max_soc),
        initial_soc: Dual::from_value(small_spec.initial_soc),
        max_charge: Dual::variable(small_spec.max_charge, 2),
        max_discharge: Dual::from_value(small_spec.max_discharge),
        charge_efficiency: Dual::variable(small_spec.charge_efficiency, 1),
        discharge_efficiency: Dual::from_value(small_spec.discharge_efficiency),
        degradation_cost: Dual::from_value(small_spec.degradation_cost),
        discount_rate: Dual::from_value(small_spec.discount_rate),
        soc_grid_points: small_spec.soc_grid_points,
        training_paths: small_spec.training_paths,
        evaluation_paths: small_spec.evaluation_paths,
        basis_degree: small_spec.basis_degree,
        seed: small_spec.seed,
    })
    .unwrap();
    assert!(ad_rep.lower_bound.all_lanes_finite());
    assert!(ad_rep.upper_bound.all_lanes_finite());
    let h = 1e-6;
    let fd_p0 = (
        (eval_s(p0 + h, 0.92, 3.0).0 - eval_s(p0 - h, 0.92, 3.0).0) / (2.0 * h),
        (eval_s(p0 + h, 0.92, 3.0).1 - eval_s(p0 - h, 0.92, 3.0).1) / (2.0 * h),
    );
    let fd_ec = (
        (eval_s(p0, 0.92 + h, 3.0).0 - eval_s(p0, 0.92 - h, 3.0).0) / (2.0 * h),
        (eval_s(p0, 0.92 + h, 3.0).1 - eval_s(p0, 0.92 - h, 3.0).1) / (2.0 * h),
    );
    let fd_mc = (
        (eval_s(p0, 0.92, 3.0 + h).0 - eval_s(p0, 0.92, 3.0 - h).0) / (2.0 * h),
        (eval_s(p0, 0.92, 3.0 + h).1 - eval_s(p0, 0.92, 3.0 - h).1) / (2.0 * h),
    );
    // Danskin's envelope theorem: frozen LSMC coefficients match bump-and-retrain FD closely
    // (small O(beta-drift) difference on lower_bound/upper_bound).
    assert!(
        (ad_rep.lower_bound.d[0] - fd_p0.0).abs() < 5e-2 * fd_p0.0.abs().max(1.0),
        "dL/dp0 ad={} fd={}",
        ad_rep.lower_bound.d[0],
        fd_p0.0
    );
    assert!(
        (ad_rep.lower_bound.d[1] - fd_ec.0).abs() < 5e-2 * fd_ec.0.abs().max(1.0),
        "dL/dec ad={} fd={}",
        ad_rep.lower_bound.d[1],
        fd_ec.0
    );
    assert!(
        (ad_rep.lower_bound.d[2] - fd_mc.0).abs() < 5e-2 * fd_mc.0.abs().max(1.0),
        "dL/dmc ad={} fd={}",
        ad_rep.lower_bound.d[2],
        fd_mc.0
    );
    assert!(
        (ad_rep.upper_bound.d[0] - fd_p0.1).abs() < 5e-2 * fd_p0.1.abs().max(1.0),
        "dU/dp0 ad={} fd={}",
        ad_rep.upper_bound.d[0],
        fd_p0.1
    );
    assert!(
        (ad_rep.upper_bound.d[1] - fd_ec.1).abs() < 5e-2 * fd_ec.1.abs().max(1.0),
        "dU/dec ad={} fd={}",
        ad_rep.upper_bound.d[1],
        fd_ec.1
    );
    assert!(
        (ad_rep.upper_bound.d[2] - fd_mc.1).abs() < 5e-2 * fd_mc.1.abs().max(1.0),
        "dU/dmc ad={} fd={}",
        ad_rep.upper_bound.d[2],
        fd_mc.1
    );

    // TapeVar reverse mode matches Dual to machine precision + rollback on invalid input.
    let guard = TapeScope::guard();
    let (p0_tv, ec_tv, mc_tv) =
        TapeScope::with_active(|tp| (tp.input(p0), tp.input(0.92), tp.input(3.0)));
    let tv_rep = solve_stochastic_primal_dual_bess_storage(&StochasticBessStorageSpec {
        decision_times: times.iter().map(|&x| TapeVar::from_f64(x)).collect(),
        initial_price: p0_tv,
        mean_reversion: TapeVar::from_f64(small_spec.mean_reversion),
        long_run_log_price: TapeVar::from_f64(small_spec.long_run_log_price),
        volatility: TapeVar::from_f64(small_spec.volatility),
        jump_intensity: TapeVar::from_f64(small_spec.jump_intensity),
        jump_mean: TapeVar::from_f64(small_spec.jump_mean),
        jump_volatility: TapeVar::from_f64(small_spec.jump_volatility),
        min_soc: TapeVar::from_f64(small_spec.min_soc),
        max_soc: TapeVar::from_f64(small_spec.max_soc),
        initial_soc: TapeVar::from_f64(small_spec.initial_soc),
        max_charge: mc_tv,
        max_discharge: TapeVar::from_f64(small_spec.max_discharge),
        charge_efficiency: ec_tv,
        discharge_efficiency: TapeVar::from_f64(small_spec.discharge_efficiency),
        degradation_cost: TapeVar::from_f64(small_spec.degradation_cost),
        discount_rate: TapeVar::from_f64(small_spec.discount_rate),
        soc_grid_points: small_spec.soc_grid_points,
        training_paths: small_spec.training_paths,
        evaluation_paths: small_spec.evaluation_paths,
        basis_degree: small_spec.basis_degree,
        seed: small_spec.seed,
    })
    .unwrap();
    let grad_l = TapeScope::gradient_from(tv_rep.lower_bound);
    let grad_u = TapeScope::gradient_from(tv_rep.upper_bound);
    assert!((grad_l.gradient(p0_tv) - ad_rep.lower_bound.d[0]).abs() < 1e-10);
    assert!((grad_l.gradient(ec_tv) - ad_rep.lower_bound.d[1]).abs() < 1e-10);
    assert!((grad_l.gradient(mc_tv) - ad_rep.lower_bound.d[2]).abs() < 1e-10);
    assert!((grad_u.gradient(p0_tv) - ad_rep.upper_bound.d[0]).abs() < 1e-10);
    assert!((grad_u.gradient(ec_tv) - ad_rep.upper_bound.d[1]).abs() < 1e-10);
    assert!((grad_u.gradient(mc_tv) - ad_rep.upper_bound.d[2]).abs() < 1e-10);
    let before = TapeScope::with_active(|tp| tp.len());
    assert!(
        solve_stochastic_primal_dual_bess_storage(&StochasticBessStorageSpec::<TapeVar> {
            training_paths: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|tp| tp.len()), before);
    drop(guard.stop());
}

#[test]
fn bess_storage_handles_coarse_grid_dual_bound_and_negative_price_non_concavity() {
    // 1. Coarse 2-point SOC grid must still preserve exact continuous-action dual upper bound
    //    E[U_0] >= V_0^* (no secant underestimation below V_0^* ~= 171.6).
    let coarse = StochasticBessStorageSpec::<f64> {
        decision_times: vec![0.01, 1.01],
        initial_price: 40.0,
        mean_reversion: 5.0,
        long_run_log_price: 100.0_f64.ln(),
        volatility: 1e-9,
        jump_intensity: 0.0,
        jump_mean: 0.0,
        jump_volatility: 0.0,
        initial_soc: 0.0,
        min_soc: 0.0,
        max_soc: 10.0,
        max_charge: 300.0,
        max_discharge: 3.0,
        charge_efficiency: 1.0,
        discharge_efficiency: 1.0,
        degradation_cost: 0.0,
        discount_rate: 0.0,
        soc_grid_points: 2,
        training_paths: 32,
        evaluation_paths: 32,
        basis_degree: 1,
        seed: 7,
    };
    let coarse_rep = solve_stochastic_primal_dual_bess_storage(&coarse).unwrap();
    assert!(
        coarse_rep.upper_bound >= 170.0,
        "coarse-grid dual upper bound violated V_0* ~= 171.6: ub={}",
        coarse_rep.upper_bound
    );
    assert!(coarse_rep.upper_bound >= coarse_rep.lower_bound - 1e-9);
    assert!((coarse_rep.upper_bound - coarse_rep.lower_bound).abs() < 1e-10);

    // 2. Negative electricity prices with eta_c * eta_d < 1 produce non-concave continuation;
    //    propagating non-concavity keeps deterministic Bellman value and rollout zero-gap.
    let neg_spec = PrimalDualBessStorageSpec::<f64> {
        decision_times: vec![1.0, 1.01, 2.01, 3.01],
        prices: vec![-150.0, 1.0, -101.0, -201.0],
        initial_soc: 10.0,
        min_soc: 0.0,
        max_soc: 10.0,
        max_charge: 6.0,
        max_discharge: 2.5,
        charge_efficiency: 0.5,
        discharge_efficiency: 0.5,
        degradation_cost: 1.0,
        discount_rate: 0.0,
        soc_grid_points: 21,
        renewable_generation: vec![],
        reserve_capacity: vec![],
    };
    let neg_rep = solve_primal_dual_bess_storage(&neg_spec).unwrap();
    assert!(
        neg_rep.duality_gap < 1e-8,
        "non-concave negative-price rollout gap={}",
        neg_rep.duality_gap
    );
    assert!((neg_rep.value - neg_rep.lower_bound).abs() < 1e-8);

    // 3. Negative degradation cost must be rejected.
    let mut bad_deg = neg_spec;
    bad_deg.degradation_cost = -0.5;
    assert!(solve_primal_dual_bess_storage(&bad_deg).is_err());
}

#[test]
fn battery_actions_use_the_actual_interval_and_preserve_grid_cash() {
    for (time, capacity) in [(0., 1.), (1e-12, 1.), (1., 1e-14), (1., 1.)] {
        let s = PrimalDualBessStorageSpec {
            decision_times: vec![time],
            prices: vec![50.],
            initial_soc: capacity * 0.5,
            min_soc: 0.,
            max_soc: capacity,
            max_charge: 0.,
            max_discharge: capacity,
            charge_efficiency: 1.,
            discharge_efficiency: 1.,
            soc_grid_points: 5,
            ..Default::default()
        };
        let p = solve_primal_dual_bess_storage(&s).unwrap();
        let movement = capacity * time.min(0.5_f64);
        assert!((p.value - 50. * movement).abs() <= 1e-13 * movement);
        assert_eq!(p.lower_bound, p.upper_bound);
        assert_eq!(p.charge_policy, [0.]);
        assert_eq!(p.discharge_policy[0] * time, movement);
        assert_eq!(p.terminal_soc, s.initial_soc - movement);
    }
    let s = PrimalDualBessStorageSpec {
        decision_times: vec![0., 0.],
        prices: vec![50., 70.],
        initial_soc: 1.,
        reserve_capacity: vec![100., 200.],
        renewable_generation: vec![10.; 2],
        ..Default::default()
    };
    let p = solve_primal_dual_bess_storage(&s).unwrap();
    assert_eq!(p.value, 3.);
    assert_eq!(p.terminal_soc, 1.);
    assert_eq!(p.regimes, [0, 0]);
    for times in [vec![1.], vec![-1., 1.], vec![1., 2., 3.]] {
        assert!(matches!(
            solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
                decision_times: times,
                ..s.clone()
            }),
            Err(LevyCarmaStorageError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
            soc_grid_points: usize::MAX,
            ..s
        }),
        Err(LevyCarmaStorageError::InvalidInput(_))
    ));
}

#[test]
fn stochastic_battery_samples_and_integrates_the_full_jump_count() {
    // At zero opening time the entire position sells one year later.
    // The hedge removes path noise, leaving the Poisson generating function.
    for (lambda, mu) in [(50., 0.01), (750., 0.001)] {
        let mut s = StochasticBessStorageSpec {
            decision_times: vec![0., 1.],
            initial_price: 50.,
            mean_reversion: 0.,
            volatility: 0.,
            jump_intensity: lambda,
            jump_mean: mu,
            jump_volatility: 0.,
            initial_soc: 1.,
            max_soc: 1.,
            max_charge: 0.,
            max_discharge: 1.,
            charge_efficiency: 1.,
            discharge_efficiency: 1.,
            soc_grid_points: 3,
            training_paths: 16,
            evaluation_paths: 4,
            basis_degree: 1,
            seed: 7,
            ..Default::default()
        };
        let expected = 50. * (lambda * mu.exp_m1()).exp();
        let p = solve_stochastic_primal_dual_bess_storage(&s).unwrap();
        assert!((p.lower_bound - expected).abs() < 2e-11);
        assert!((p.upper_bound - expected).abs() < 2e-11);
        assert_eq!(p.expected_terminal_soc, 0.);
        // Without an earlier decision the same payoff is estimated by
        // simulation. Both antithetic paths share the jump count.
        s.decision_times = vec![1.];
        s.evaluation_paths = 1024;
        let p = solve_stochastic_primal_dual_bess_storage(&s).unwrap();
        assert!(p.lower_bound_std_err > 0.);
        assert!((p.value - expected).abs() < 5. * p.lower_bound_std_err);
    }
}

#[test]
fn negative_price_storage_keeps_internal_switches_between_grid_knots() {
    // At 4 MWh it pays to discharge 0.5 grid MWh for -60 to make room
    // for a 4 MWh charge for +320. Filling immediately would earn 240.
    for grid in [2, 3, 7, 48] {
        let s = PrimalDualBessStorageSpec {
            decision_times: vec![1., 2.],
            prices: vec![-120., -80.],
            initial_soc: 4.,
            max_soc: 5.,
            max_charge: 4.,
            max_discharge: 1.5,
            charge_efficiency: 0.5,
            discharge_efficiency: 0.5,
            soc_grid_points: grid,
            ..Default::default()
        };
        let p = solve_primal_dual_bess_storage(&s).unwrap();
        assert_eq!(p.value, 260.);
        assert_eq!(p.charge_policy, [0., 4.]);
        assert_eq!(p.discharge_policy, [0.5, 0.]);
        assert_eq!(p.terminal_soc, 5.);
        assert_eq!(p.duality_gap, 0.);
    }
}

#[test]
fn independent_reserve_cash_does_not_change_storage_dispatch() {
    let mut s = PrimalDualBessStorageSpec {
        decision_times: vec![1., 2.],
        prices: vec![5., 10.],
        initial_soc: 0.,
        max_soc: 1.,
        max_charge: 1.,
        max_discharge: 1.,
        charge_efficiency: 1.,
        discharge_efficiency: 1.,
        soc_grid_points: 3,
        ..Default::default()
    };
    let p = solve_primal_dual_bess_storage(&s).unwrap();
    s.reserve_capacity = vec![0., 1e22];
    let q = solve_primal_dual_bess_storage(&s).unwrap();
    assert_eq!(q.charge_policy, p.charge_policy);
    assert_eq!(q.discharge_policy, p.discharge_policy);
    assert_eq!(q.water_values, p.water_values);
}

#[test]
fn terminal_storage_martingale_integrates_the_lognormal_sale() {
    // No power at the opening decision. At t=1, sell the unit only
    // above degradation cost. The conditional payoff is a Black call.
    for sigma in [0.2_f64, 0.6, 4., 8.] {
        for cost in [0., 36., 50., 80.] {
            let p = solve_stochastic_primal_dual_bess_storage(&StochasticBessStorageSpec {
                decision_times: vec![0., 1.],
                initial_price: 50.,
                mean_reversion: 0.,
                volatility: sigma,
                initial_soc: 1.,
                max_soc: 1.,
                max_charge: 0.,
                max_discharge: 1.,
                charge_efficiency: 1.,
                discharge_efficiency: 1.,
                degradation_cost: cost,
                soc_grid_points: 3,
                training_paths: 16,
                evaluation_paths: 32,
                basis_degree: 1,
                seed: 7,
                ..Default::default()
            })
            .unwrap();
            let f = 50. * (0.5 * sigma * sigma).exp();
            let expected = ql_vol::black76_price(f, cost, sigma, 1., 1., true);
            for v in [p.lower_bound, p.upper_bound] {
                assert!(
                    (v - expected).abs() < 2e-13 * expected.abs().max(1.),
                    "{sigma} {cost} {v} vs {expected}"
                );
            }
            assert!(p.lower_bound_std_err < 1e-13 * expected.abs().max(1.));
        }
    }
}

#[test]
fn storage_rejects_out_of_range_opening_inventory() {
    for initial in [-1e-14, 1.0001] {
        let s = PrimalDualBessStorageSpec {
            decision_times: vec![1.],
            prices: vec![7.],
            initial_soc: initial,
            ..Default::default()
        };
        assert!(matches!(
            solve_primal_dual_bess_storage(&s),
            Err(LevyCarmaStorageError::InvalidInput(_))
        ));
        let t = StochasticBessStorageSpec {
            initial_soc: initial,
            max_soc: 1.,
            ..Default::default()
        };
        assert!(matches!(
            solve_stochastic_primal_dual_bess_storage(&t),
            Err(LevyCarmaStorageError::InvalidInput(_))
        ));
    }
}

#[test]
fn storage_penalty_majorizes_the_forward_policy_across_inventory_cells() {
    // One training seed and both bounds evaluated on the same antithetic paths.
    let s = StochasticBessStorageSpec {
        decision_times: vec![
            0.0178632, 0.031834, 0.0334194, 0.0351058, 0.0531828, 0.0700896, 0.0721768,
        ],
        initial_price: 188.464,
        mean_reversion: 1.25277,
        long_run_log_price: 4.648852087074232,
        volatility: 0.96899,
        initial_soc: 0.1369,
        max_soc: 1.,
        max_charge: 4.7911,
        max_discharge: 1.8801,
        charge_efficiency: 0.73972,
        discharge_efficiency: 0.884005,
        degradation_cost: 76.614,
        discount_rate: 0.25,
        soc_grid_points: 8,
        training_paths: 8,
        evaluation_paths: 10,
        basis_degree: 2,
        seed: 9623,
        ..Default::default()
    };
    let p = solve_stochastic_primal_dual_bess_storage(&s).unwrap();
    assert!(p.upper_bound >= p.lower_bound, "{p:?}");
}

#[test]
fn storage_power_and_terminal_risk_survive_sub_ulp_movements() {
    use ql_ad::Dual2 as J;
    let c = J::<1>::from_value;
    for dt in [1e-12_f64, 1e-20, 1e-180] {
        for side in [-1., 1.] {
            let s = PrimalDualBessStorageSpec {
                decision_times: vec![dt],
                prices: vec![side / dt],
                initial_soc: 0.5,
                charge_efficiency: 1.,
                discharge_efficiency: 1.,
                ..Default::default()
            };
            let p = solve_primal_dual_bess_storage(&s).unwrap();
            assert!((p.value - 1.).abs() < 1e-14);
            assert!((p.charge_policy[0] + p.discharge_policy[0] - 1.).abs() < 1e-14);
        }
        let s = StochasticBessStorageSpec {
            decision_times: vec![c(0.), c(1.)],
            initial_price: c(50.),
            mean_reversion: c(0.),
            volatility: J::variable(dt, 0),
            initial_soc: c(1.),
            max_soc: c(1.),
            max_charge: c(0.),
            max_discharge: c(1.),
            charge_efficiency: c(1.),
            discharge_efficiency: c(1.),
            degradation_cost: c(50.),
            soc_grid_points: 2,
            training_paths: 2,
            evaluation_paths: 2,
            ..Default::default()
        };
        let p = solve_stochastic_primal_dual_bess_storage(&s).unwrap();
        let vega = 50. / std::f64::consts::TAU.sqrt();
        assert!((p.value.val / dt - vega).abs() < 1e-10, "{p:?}");
        assert!((p.value.d1[0] - vega).abs() < 1e-10, "{p:?}");
        assert!((p.value.d2[0][0] - 25.).abs() < 1e-9, "{p:?}");
    }
}

#[test]
fn opening_water_value_uses_the_same_stencil_in_the_deterministic_limit() {
    for sigma in [0., 1e-14] {
        let p = solve_stochastic_primal_dual_bess_storage(&StochasticBessStorageSpec {
            decision_times: vec![0., 1.],
            initial_price: 50.,
            mean_reversion: 0.,
            volatility: sigma,
            max_charge: 0.,
            max_discharge: 2.,
            initial_soc: 0.4,
            max_soc: 1.,
            discharge_efficiency: 0.75,
            soc_grid_points: 2,
            training_paths: 2,
            evaluation_paths: 2,
            ..Default::default()
        })
        .unwrap();
        assert!((p.water_value_at_initial_soc - 37.5).abs() < 1e-12);
    }
}

#[test]
fn storage_checks_combined_shapes_and_workspace_before_allocating() {
    let extra = PrimalDualBessStorageSpec {
        decision_times: vec![1.],
        prices: vec![1.],
        reserve_capacity: vec![0., 1.],
        ..Default::default()
    };
    assert!(matches!(
        solve_primal_dual_bess_storage(&extra),
        Err(LevyCarmaStorageError::InvalidInput(_))
    ));
    let excessive = StochasticBessStorageSpec::<f64> {
        evaluation_paths: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        solve_stochastic_primal_dual_bess_storage(&excessive),
        Err(LevyCarmaStorageError::InvalidInput(_))
    ));
}
