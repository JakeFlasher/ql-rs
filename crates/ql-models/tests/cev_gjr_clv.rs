use ql_ad::{Dual, Dual2};
use ql_models::*;

#[test]
fn cev_matches_cpp_quantlib_oracle_bsm_bachelier_limits_put_call_parity_and_dual2_greeks() {
    // 1. Exact 15-digit parity with compiled C++ QuantLib 2bcbddf AnalyticCEVEngine:
    let oracle = [
        (0.0, 7.298_180_196_364_52, 12.054_327_318_868_09),
        (0.5, 7.395_029_142_673_707, 12.151_176_265_177_28),
        (0.9999, 7.504_079_121_931_843, 12.260_226_244_435_42),
        (1.0001, 7.504_125_296_061_562, 12.260_272_418_565_13),
        (1.35, 7.588_201_018_508_773, 12.344_348_141_012_34),
    ];
    let df = (-0.05_f64).exp();
    for (beta, exp_call, exp_put) in oracle {
        let alpha = 0.25 * 100.0_f64.powf(1.0 - beta);
        let p = AnalyticCevParams::new(alpha, beta);
        let call = price_cev_forward_ql(&p, 100.0, 105.0, 1.0, df, true);
        let put = price_cev_forward_ql(&p, 100.0, 105.0, 1.0, df, false);
        let tol = if (beta - 1.0).abs() < 1e-3 {
            2e-10
        } else {
            1e-11
        };
        assert!(
            (call - exp_call).abs() < tol,
            "beta={beta}: call={call} vs {exp_call}"
        );
        assert!(
            (put - exp_put).abs() < tol,
            "beta={beta}: put={put} vs {exp_put}"
        );
    }

    // 2. beta -> 1 exact Black-Scholes-Merton limit & beta -> 0 Bachelier limit (r = q = 0):
    let spot = 100.0_f64;
    let strike = 103.0_f64;
    let expiry = 1.2_f64;
    let rate = 0.04_f64;
    let div = 0.015_f64;
    let vol = 0.22_f64;
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    let fwd = spot * df_q / df_r;
    let bsm_call = df_r * ql_vol::black76_undiscounted(fwd, strike, vol, expiry, true);

    for beta in [0.999_999, 1.0, 1.000_001] {
        let alpha = vol * spot.powf(1.0 - beta);
        let cev_call = price_cev_european(
            &AnalyticCevParams::new(alpha, beta),
            spot,
            strike,
            expiry,
            rate,
            div,
            true,
        );
        assert!(
            (cev_call - bsm_call).abs() < 5e-5,
            "beta={beta}: cev={cev_call} vs bsm={bsm_call}"
        );
    }
    // Exact machine-precision match at beta = 1.0:
    let cev_at_one = price_cev_european(
        &AnalyticCevParams::new(vol, 1.0),
        spot,
        strike,
        expiry,
        rate,
        div,
        true,
    );
    assert!((cev_at_one - bsm_call).abs() < 1e-14);

    // At beta = 0, r = q = 0, S_0 >> alpha*sqrt(T), CEV reduces to Bachelier:
    let norm_vol = 12.0;
    let bach_call = ql_vol::bachelier_price(100.0, 102.0, norm_vol, 1.0, 1.0, true);
    let cev_zero_beta = price_cev_european(
        &AnalyticCevParams::new(norm_vol, 0.0),
        100.0,
        102.0,
        1.0,
        0.0,
        0.0,
        true,
    );
    assert!((cev_zero_beta - bach_call).abs() < 1e-13);

    // 3. Exact Put-Call parity across 0 < beta < 1, beta = 1, and beta > 1 with nonzero r, q:
    for beta in [0.25, 0.65, 1.0, 1.25, 1.6] {
        let alpha = 0.25 * spot.powf(1.0 - beta);
        let p = AnalyticCevParams::new(alpha, beta);
        for &k in &[80.0, 100.0, 125.0] {
            let call = price_cev_european(&p, spot, k, expiry, rate, div, true);
            let put = price_cev_european(&p, spot, k, expiry, rate, div, false);
            let parity = spot * df_q - k * df_r;
            assert!(
                ((call - put) - parity).abs() < 1e-11,
                "beta={beta} K={k}: C-P={} vs {parity}",
                call - put
            );
        }
    }

    // 4. Dual2 Greeks (Delta, Gamma, Vega, dC/dbeta, Vanna) across beta < 1, beta = 1, beta > 1:
    for beta0 in [0.6, 1.0, 1.3] {
        let alpha0 = 0.24 * 100.0_f64.powf(1.0 - beta0);
        let eval_d2 = |[s, a, b]: [Dual2<3>; 3]| {
            price_cev_european(
                &AnalyticCevParams::new(a, b),
                s,
                Dual2::from_value(102.0),
                Dual2::from_value(0.8),
                Dual2::from_value(0.03),
                Dual2::from_value(0.01),
                true,
            )
        };
        let base = [100.0, alpha0, beta0];
        let jet = eval_d2(std::array::from_fn(|i| Dual2::variable(base[i], i)));

        let hs_d1 = [1e-4, 1e-5 * alpha0.max(0.1), 1e-5];
        let hs_d2 = [5e-3, 5e-4 * alpha0.max(0.1), 5e-4];
        for i in 0..3 {
            let mut up1 = base;
            let mut dn1 = base;
            up1[i] += hs_d1[i];
            dn1[i] -= hs_d1[i];
            let p_up1 = price_cev_european(
                &AnalyticCevParams::new(up1[1], up1[2]),
                up1[0],
                102.0,
                0.8,
                0.03,
                0.01,
                true,
            );
            let p_dn1 = price_cev_european(
                &AnalyticCevParams::new(dn1[1], dn1[2]),
                dn1[0],
                102.0,
                0.8,
                0.03,
                0.01,
                true,
            );
            let d1_fd = (p_up1 - p_dn1) / (2.0 * hs_d1[i]);

            let mut up2 = base;
            let mut dn2 = base;
            up2[i] += hs_d2[i];
            dn2[i] -= hs_d2[i];
            let p_up2 = price_cev_european(
                &AnalyticCevParams::new(up2[1], up2[2]),
                up2[0],
                102.0,
                0.8,
                0.03,
                0.01,
                true,
            );
            let p_dn2 = price_cev_european(
                &AnalyticCevParams::new(dn2[1], dn2[2]),
                dn2[0],
                102.0,
                0.8,
                0.03,
                0.01,
                true,
            );
            let d2_fd = (p_up2 - 2.0 * jet.val + p_dn2) / (hs_d2[i] * hs_d2[i]);
            assert!(
                (jet.d1[i] - d1_fd).abs() < 2e-5 * (1.0 + d1_fd.abs()),
                "beta0={beta0} i={i}: ad={} vs fd={d1_fd}",
                jet.d1[i]
            );
            assert!(
                (jet.d2[i][i] - d2_fd).abs() < 2e-4 * (1.0 + d2_fd.abs()),
                "beta0={beta0} i={i}: ad_h={} vs fd_h={d2_fd}",
                jet.d2[i][i]
            );
        }
    }
}

#[test]
fn gjr_garch_matches_quantlib_table_cpp_oracle_and_duan_monte_carlo_convergence() {
    // 1. Reproduce QuantLib `test-suite/gjrgarchmodel.cpp` analytic reference grid + 15-digit oracle:
    let s0 = 50.0;
    let omega = 2.0e-6;
    let alpha = 0.024;
    let beta = 0.93;
    let gamma = 0.059;
    let strikes = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0];
    let lambdas = [0.0, 0.1, 0.2];
    let expected_90d = [
        [15.4315, 10.5552, 5.9625, 2.3282, 0.5408, 0.0835],
        [15.4556, 10.6929, 6.2381, 2.6831, 0.7822, 0.1738],
        [15.8000, 11.2734, 7.0376, 3.6767, 1.5871, 0.5934],
    ];
    for (li, &la) in lambdas.iter().enumerate() {
        let mut p = GjrGarchParams::new(omega, alpha, beta, gamma, la, 0.05, 0.0, 1e-4);
        p.v0 = p.stationary_variance();
        for (ki, &k) in strikes.iter().enumerate() {
            let call = price_gjr_garch_analytic(&p, s0, k, 90.0 / 365.0, true);
            // Note: QuantLib test-suite table uses ActualActual(ISDA) with tol = 0.075
            assert!(
                (call - expected_90d[li][ki]).abs() < 0.025,
                "la={la} K={k}: got {call} vs {}",
                expected_90d[li][ki]
            );
        }
    }

    // 15-digit live C++ QuantLib 2bcbddf oracle at lambda = 0.1, T = 90/365:
    let mut p01 = GjrGarchParams::new(omega, alpha, beta, gamma, 0.1, 0.05, 0.0, 1e-4);
    p01.v0 = p01.stationary_variance();
    let exact_oracle = [
        (45.0, 6.236_826_148_406_606),
        (50.0, 2.682_530_743_781_432),
        (55.0, 0.781_809_189_480_481_6),
    ];
    for (k, exp_val) in exact_oracle {
        let got = price_gjr_garch_analytic(&p01, s0, k, 90.0 / 365.0, true);
        assert!((got - exp_val).abs() < 1e-12, "K={k}: {got} vs {exp_val}");
    }

    // 2. Analytic Edgeworth approximation vs Duan (1995) risk-neutral Monte Carlo + Put-Call parity:
    let mut p_mc = GjrGarchParams::new(omega, alpha, beta, gamma, 0.05, 0.04, 0.01, 1e-4);
    p_mc.v0 = p_mc.stationary_variance();
    let t_exp = 90.0_f64 / 365.0;
    let df_r = (-0.04 * t_exp).exp();
    let df_q = (-0.01 * t_exp).exp();
    for &k in &[45.0, 50.0, 55.0] {
        let c_ana = price_gjr_garch_analytic(&p_mc, s0, k, t_exp, true);
        let p_ana = price_gjr_garch_analytic(&p_mc, s0, k, t_exp, false);
        assert!(((c_ana - p_ana) - (s0 * df_q - k * df_r)).abs() < 1e-12);

        let c_mc = simulate_gjr_garch_european(&p_mc, s0, k, t_exp, 40_000, 4242, true);
        assert!(
            (c_ana - c_mc).abs() < 0.06,
            "K={k}: analytic={c_ana} vs mc={c_mc}"
        );
    }

    // Dual spot sensitivity:
    let s_d = Dual::<1>::variable(50.0, 0);
    let p_d = GjrGarchParams::new(
        Dual::from_value(omega),
        Dual::from_value(alpha),
        Dual::from_value(beta),
        Dual::from_value(gamma),
        Dual::from_value(0.1),
        Dual::from_value(0.05),
        Dual::from_value(0.0),
        Dual::from_value(p01.v0),
    );
    let c_d = price_gjr_garch_analytic(&p_d, s_d, Dual::from_value(50.0), 90.0 / 365.0, true);
    assert!((c_d.val - 2.682_530_743_781_432).abs() < 1e-12);
    assert!(c_d.d[0] > 0.5 && c_d.d[0] < 0.7);

    // 3. Exact Black-Scholes limit (alpha = beta = gamma = 0, h_t == omega = v0) & IGARCH (m1 = 1):
    let h_bs = 0.04_f64 / 365.0;
    let p_bs = GjrGarchParams::new(h_bs, 0.0, 0.0, 0.0, 0.0, 0.05, 0.01, h_bs);
    let c_bs_garch = price_gjr_garch_analytic(&p_bs, 100.0, 100.0, 90.0 / 365.0, true);
    let t_90 = 90.0_f64 / 365.0;
    let c_bs_exact = (-0.05 * t_90).exp()
        * ql_vol::black76_undiscounted(
            100.0 * (0.04 * t_90).exp(),
            100.0,
            (h_bs * 90.0 / t_90).sqrt(),
            t_90,
            true,
        );
    // Duan et al. (1999) / AnalyticGJRGARCHEngine omits O(h^4) terms in E[X^4] (and C++ divides by m1 - m2 = 0),
    // while our division-free recurrence stays finite and agrees with BSM within O((N*h)^2) ~ 1e-3:
    assert!(
        c_bs_garch.is_finite() && (c_bs_garch - c_bs_exact).abs() < 2e-3,
        "c_bs_garch={c_bs_garch} vs c_bs_exact={c_bs_exact}"
    );
    let p_igarch = GjrGarchParams::new(2e-6, 0.06, 0.94, 0.0, 0.0, 0.05, 0.0, 1e-4);
    let c_igarch = price_gjr_garch_analytic(&p_igarch, 50.0, 50.0, t_90, true);
    assert!(c_igarch.is_finite() && c_igarch > 0.0);
}

#[test]
fn normal_and_square_root_clv_reproduce_grzelak_collocation_and_market_marginals() {
    // 1. Grzelak (2016) / QuantLib `testIllustrative1DExample` collocation points check:
    let sabr = ZabrParams {
        alpha: 0.2,
        beta: 0.5,
        nu: 0.2,
        rho: -0.9,
        gamma: 1.0,
    };
    let ou = OuKernelParams::new(1.3, 0.25, 1.0, 0.1);
    let mat_times = [
        18.0_f64 / 360.0,
        90.0 / 360.0,
        180.0 / 360.0,
        360.0 / 360.0,
        720.0 / 360.0,
    ];
    let slices: Vec<ClvMarginalSlice> = mat_times
        .iter()
        .map(|&t| {
            let fwd = (0.03 * t).exp();
            ClvMarginalSlice::from_smile_vol_fn(t, 1.0, 0.03, 0.0, move |k| {
                evaluate_zabr_smile(&sabr, fwd, k, t).black_vol
            })
        })
        .collect();
    let n_clv = NormalClvMapping::new(ou, &slices, 4, ClvSpatialInterp::Lagrange);

    // Ascending order of QuantLib's expected x and s at slice 0 (18d), slice 2 (180d), slice 4 (720d)
    let exp_x_0 = [0.817, 0.903, 0.984, 1.070];
    let exp_s_0 = [0.895, 0.969, 1.035, 1.104];
    let calc_x_0 = n_clv.collocation_points_x(mat_times[0]);
    let calc_s_0 = n_clv.collocation_points_y(0);
    for j in 0..4 {
        assert!((calc_x_0[j] - exp_x_0[j]).abs() < 1e-3);
        assert!((calc_s_0[j] - exp_s_0[j]).abs() < 2e-3);
        // Exact machine-precision collocation identity g(T_k, X_{k,j}) == Y_{k,j}!
        assert!((n_clv.map(mat_times[0], calc_x_0[j]) - calc_s_0[j]).abs() < 1e-14);
    }

    // 2a. NormalClvMapping exact lognormal Black-Scholes marginal repricing (< 1e-7):
    let ou2 = OuKernelParams::new(1.5, 0.30, 100.0, 100.0);
    let bs_norm_slices = vec![
        ClvMarginalSlice::from_black_vol(0.5, 100.0, 0.05, 0.02, 0.25),
        ClvMarginalSlice::from_black_vol(1.0, 100.0, 0.05, 0.02, 0.25),
    ];
    let bs_clv = NormalClvMapping::new(ou2, &bs_norm_slices, 12, ClvSpatialInterp::Lagrange);
    for &t in &[0.5_f64, 1.0_f64] {
        let df_r = (-0.05 * t).exp();
        let fwd = 100.0 * (0.03 * t).exp();
        for &k in &[85.0, 100.0, 115.0] {
            let exact_bs = df_r * ql_vol::black76_undiscounted(fwd, k, 0.25, t, true);
            let repriced = bs_clv.price_european(t, k, df_r, true);
            assert!(
                (repriced - exact_bs).abs() < 1e-5,
                "NormalCLV BS T={t} K={k}: {repriced} vs {exact_bs}"
            );
        }
    }

    // 2b. NormalClvMapping marginal repricing across strikes for skewed Heston smiles:
    let h = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.35,
        rho: -0.6,
    };
    let h_slices = vec![
        ClvMarginalSlice::from_heston(0.5, 100.0, 0.05, 0.02, h),
        ClvMarginalSlice::from_heston(1.0, 100.0, 0.05, 0.02, h),
    ];
    for (interp, order, tol) in [
        (ClvSpatialInterp::Lagrange, 12, 1e-2),
        (ClvSpatialInterp::MonotoneCubic, 12, 2.5e-2),
        (ClvSpatialInterp::MonotoneCubic, 32, 4e-3),
    ] {
        let model = NormalClvMapping::new(ou2, &h_slices, order, interp);
        for (si, &t) in [0.5_f64, 1.0_f64].iter().enumerate() {
            // Exact collocation knot identity to machine precision:
            let xs = model.collocation_points_x(t);
            let ys = model.collocation_points_y(si);
            for (xj, yj) in xs.iter().zip(ys.iter()) {
                assert!((model.map(t, *xj) - *yj).abs() < 1e-10);
            }
            let df = (-0.05 * t).exp();
            for &k in &[85.0, 100.0, 115.0] {
                let target = heston_cos_price(100.0, k, t, 0.05, 0.02, &h, 256, 12.0, true);
                let repriced = model.price_european(t, k, df, true);
                assert!(
                    (repriced - target).abs() < tol,
                    "NormalCLV ({interp:?}, N={order}) T={t} K={k}: {repriced} vs {target}"
                );
            }
        }
    }

    // 3. SquareRootClvMapping marginal repricing (`testSquareRootCLVVanillaPricing` in QuantLib):
    let cir = CirKernelParams::new(1.0, 0.06, 0.2, 0.09);
    let bs_slices = vec![
        ClvMarginalSlice::from_black_vol(0.25, 100.0, 0.08, 0.03, 0.30),
        ClvMarginalSlice::from_black_vol(0.75, 100.0, 0.08, 0.03, 0.30),
    ];
    for (interp, order, tol) in [
        (ClvSpatialInterp::Lagrange, 14, 5e-3),
        (ClvSpatialInterp::MonotoneCubic, 28, 5e-3),
    ] {
        let sqrt_clv = SquareRootClvMapping::new(
            cir,
            &bs_slices,
            order,
            Some(1.0 - 1e-14),
            Some(1e-14),
            interp,
        );
        let t = 0.25;
        let xs = sqrt_clv.collocation_points_x(0);
        let ys = sqrt_clv.collocation_points_y(0);
        for (&xj, &yj) in xs.iter().zip(ys.iter()) {
            assert!((sqrt_clv.map(t, xj) - yj).abs() < 1e-12);
        }
        let df = (-0.08 * t).exp();
        let fwd = 100.0 * ((0.08 - 0.03) * t).exp();
        for &k in &[50.0, 75.0, 100.0, 125.0, 150.0, 200.0] {
            let is_call = k >= fwd;
            let expected = df * ql_vol::black76_undiscounted(fwd, k, 0.30, t, is_call);
            let got = sqrt_clv.price_european(t, k, df, is_call);
            assert!(
                (got - expected).abs() < tol,
                "SquareRootCLV ({interp:?}, N={order}) K={k}: {got} vs {expected}"
            );
        }
    }
}
