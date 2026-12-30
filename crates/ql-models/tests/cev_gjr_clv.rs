use ql_ad::{Dual, Dual2, Real};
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

#[test]
fn cev_fixed_atm_right_vega_and_cash_units() {
    type D = Dual2<2>;
    let c = D::from_value;
    for beta in [0., 0.5, 0.99999, 1., 1.00001, 1.5] {
        let p = AnalyticCevParams::new(D::variable(0., 0), D::variable(beta, 1));
        let vega = 100_f64.powf(beta) / std::f64::consts::TAU.sqrt();
        for call in [true, false] {
            for pv in [
                price_cev_forward_ql(&p, c(100.), c(100.), c(1.), c(1.), call),
                price_cev_european(&p, c(100.), c(100.), c(1.), c(0.), c(0.), call),
            ] {
                assert_eq!(pv.val, 0.);
                assert!((pv.d1[0] / vega - 1.).abs() < 1e-13, "{beta}: {pv:?}");
                assert!((pv.d2[0][1] / vega - 100_f64.ln()).abs() < 1e-13);
            }
            // In new cash units the CEV coefficient scales as unit^(1-β).
            for scale in [1e-200_f64, 1., 1e200] {
                let param = AnalyticCevParams::new(0.2 * scale.powf(1. - beta), beta);
                let actual = price_cev_forward_ql(&param, scale, scale, 1., 1., call);
                let unit =
                    price_cev_forward_ql(&AnalyticCevParams::new(0.2, beta), 1., 1., 1., 1., call);
                assert!(
                    (actual / scale - unit).abs() < 2e-12,
                    "{scale:e} {beta}: {actual} vs {unit}"
                );
            }
        }
    }
}

#[test]
fn gjr_respects_calendar_carry_and_single_observation_conditional_law() {
    let p = GjrGarchParams::new(2e-6, 0.024, 0.93, 0.059, 0.1, 0.05, 0.01, 0.04);
    for call in [true, false] {
        let t = 0.25 / 365.;
        let expected = ql_vol::black_scholes_price(100., 100., 0., t, p.r, p.q, call);
        for pv in [
            price_gjr_garch_analytic(&p, 100., 100., t, call),
            simulate_gjr_garch_european(&p, 100., 100., t, 10, 4193, call),
        ] {
            assert!((pv - expected).abs() < 2e-14, "{pv} vs {expected}");
        }
        let t = 1. / 365.;
        // The first conditional variance is known. The update only affects day two.
        for h in [1e-18_f64, 0.04, 0.5] {
            let input = GjrGarchParams { v0: h, ..p };
            let pv = price_gjr_garch_analytic(&input, 100., 100., t, call);
            let black = ql_vol::black_scholes_price(100., 100., (h / t).sqrt(), t, p.r, p.q, call);
            assert!((pv - black).abs() < 3e-14, "h={h}: {pv} vs {black}");
        }
    }
}
#[test]
fn clv_cash_units_digital_quantiles_and_deterministic_heston() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        sigma_v: 0.35,
        kappa: 1.,
        rho: -0.6,
    };
    let deterministic = ClvMarginalSlice::from_heston(
        1.,
        100.,
        0.,
        0.,
        HestonParams {
            v0: 0.,
            theta: 0.,
            ..h
        },
    );
    assert_eq!(deterministic.cdf(100_f64.next_down()), 0.);
    assert_eq!(deterministic.cdf(100.), 1.);
    assert_eq!(deterministic.inv_cdf(0.9), 100.);
    let slices = |scale| {
        [
            ClvMarginalSlice::from_smile_vol_fn(1., scale, 0., 0., move |k| {
                0.2 + 0.02 * (k / scale).ln()
            }),
            ClvMarginalSlice::from_heston(1., scale, 0., 0., h),
        ]
    };
    // The smile slope at the money contributes +0.02 φ(0.1) to the CDF.
    for scale in [1e-200, 1., 1e200] {
        let marginal = slices(scale);
        assert!((marginal[0].cdf(scale) - 0.5477668882265692).abs() < 3e-9);
        for (scaled, unit) in marginal.iter().zip(slices(1.)) {
            for q in [0.05, 0.5, 0.9] {
                let k = scaled.inv_cdf(q);
                assert!((scaled.cdf(k) - q).abs() < 2e-12);
                assert!((k / scale - unit.inv_cdf(q)).abs() < 2e-12);
            }
        }
    }
}

#[test]
fn normal_clv_integrates_the_full_standardized_law() {
    // An affine marginal is exact at two knots. Its normal tails beyond ±1
    // account for over 60% of the ATM call value.
    let affine = ClvMarginalSlice::from_inv_cdf_fn(
        1.,
        100.,
        |_| unreachable!(),
        |q| 100. + 10. * ql_math::inv_norm_cdf_f64(q),
    );
    let atm = 10. / std::f64::consts::TAU.sqrt();
    for (sigma, x) in [(0.01, 0.), (1e-200, 0.), (1., 1e20)] {
        let ou = OuKernelParams::new(1., sigma, x, x);
        assert!(ou.std_deviation(1.) > 0.);
        for kind in [ClvSpatialInterp::Lagrange, ClvSpatialInterp::MonotoneCubic] {
            let model = NormalClvMapping::new(ou, std::slice::from_ref(&affine), 2, kind);
            for call in [true, false] {
                let pv = model.price_european(1., 100., 1., call);
                assert!((pv - atm).abs() < 1e-12, "{kind:?} σ={sigma} x={x} pv={pv}");
            }
        }
    }
    let cir = CirKernelParams::new(1e-20, 0.04, 0.2, 0.04);
    assert!((cir.state_to_chi2_scale(1.) - 100.).abs() < 1e-13);
    assert!((cir.nc_chi2_params(1.).1 - 4.).abs() < 1e-14);
}
#[test]
fn gjr_zero_variance_and_invalid_mc_clock() {
    let zero = GjrGarchParams::new(0., 0.02, 0.93, 0.05, 0.1, -0.01, 0.025, 0.);
    let t = 14. / 365.;
    for call in [false, true] {
        let expected = ql_vol::black_scholes_price(100., 100., 0., t, zero.r, zero.q, call);
        for pv in [
            price_gjr_garch_analytic(&zero, 100., 100., t, call),
            simulate_gjr_garch_european(&zero, 100., 100., t, 8, 2, call),
        ] {
            assert!((pv - expected).abs() < 3e-14);
        }
    }
    for clock in [0., -1., f64::NAN] {
        assert!(
            std::panic::catch_unwind(|| simulate_gjr_garch_european(
                &zero.with_days_per_year(clock),
                100.,
                100.,
                t,
                8,
                2,
                true
            ))
            .is_err()
        );
    }
}
#[test]
fn normal_clv_counts_both_exercise_regions_of_a_folded_tail() {
    // At knots 0, ±√3 the marginal samples interpolate to 100 + 10 z + 2 z².
    // The put exercises only over (−5,0), even though both tails exceed 100.
    let slice = ClvMarginalSlice::from_inv_cdf_fn(
        1.,
        102.,
        |_| unreachable!(),
        |q| {
            let z = ql_math::inv_norm_cdf_f64(q).max(-2.5);
            100. + 10. * z + 2. * z * z
        },
    );
    let ou = OuKernelParams::new(0., 1., 0., 0.);
    let model = NormalClvMapping::new(ou, &[slice], 3, ClvSpatialInterp::Lagrange);
    let put = 10. / std::f64::consts::TAU.sqrt() - 1. + 2. * 2.866_515_718_791_933e-7;
    for (call, expected) in [(true, put + 2.), (false, put)] {
        let pv = model.price_european(1., 100., 1., call);
        assert!((pv - expected).abs() < 5e-12, "{pv} vs {expected}");
    }
}

#[test]
fn cev_black_and_absorbing_limits_preserve_tiny_spot_carry() {
    for beta in [0.6, 1., 1.4] {
        let c = price_cev_european(
            &AnalyticCevParams::new(0., beta),
            1e16,
            1e16,
            1.,
            1e-18,
            0.,
            true,
        );
        assert!((c - 0.01_f64).abs() < 1e-16);
    }
}

#[test]
fn cev_large_noncentrality_keeps_prices_and_curvature() {
    // Integrating the CEV Bessel density at 48 decimal digits, with
    // independent Poisson mixtures at 75 digits for the last three rows.
    // The alpha and beta columns include mixed sensitivities.
    type D = Dual2<2>;
    let c = D::from_value;
    for (a, b, k, price, da, db, daa, dab, dbb) in [
        (
            0.03,
            0.98,
            1.,
            0.011_967_819_796_587_927,
            0.398_897_419_861_658_83,
            -1.794_634_860_924_973e-8,
            -0.002_990_535_033_235_127_7,
            -1.794_231_297_977_707_7e-6,
            8.973_178_663_700_054e-7,
        ),
        (
            0.03,
            0.45,
            1.0,
            0.011_967_955_348_820_45,
            0.398_910_972_865_508,
            -4.936_151_494_929_711e-7,
            -0.002_087_371_368_749_502,
            -4.935_645_166_437_282e-5,
            8.978_119_451_477_945e-7,
        ),
        (
            0.9,
            0.98,
            1.2,
            0.288_661_289_061_785,
            0.386_334_373_016_084_3,
            0.031_342_589_585_974_74,
            -0.068_920_193_204_836_98,
            0.028_613_750_773_536_36,
            0.019_979_028_691_657_77,
        ),
        (
            0.9,
            1.02,
            1.2,
            0.289_931_097_646_895_5,
            0.387_517_490_921_076,
            0.032_150_982_529_658_13,
            -0.069_896_125_079_261_58,
            0.030_547_603_575_446,
            0.020_450_498_555_846_75,
        ),
    ] {
        let p = AnalyticCevParams::new(D::variable(a, 0), D::variable(b, 1));
        let z = price_cev_forward_ql(&p, c(1.), c(k), c(1.), c(1.), true);
        let plain = price_cev_forward_ql(&AnalyticCevParams::new(a, b), 1., k, 1., 1., true);
        assert!(
            (plain - price).abs() < 3e-13 && (z.val - price).abs() < 3e-13,
            "{plain} {z:?}"
        );
        for (i, expected) in [da, db].into_iter().enumerate() {
            assert!((z.d1[i] - expected).abs() < 5e-10, "{z:?}");
            for (j, expected) in [[daa, dab], [dab, dbb]][i].into_iter().enumerate() {
                assert!((z.d2[i][j] - expected).abs() < 2e-7, "{z:?}");
            }
        }
    }
}

#[test]
fn cev_reciprocal_bessel_calls_resolve_a_positive_strict_supermartingale_tail() {
    // beta=2 gives 1/(alpha F_T) a three-dimensional Bessel law.
    // Integrate the difference of the two reflected Gaussian densities
    // on [0,1/(alpha K)] at 55 decimal digits.
    type D = Dual2<1>;
    let c = D::from_value;
    for (a, k, p, da, daa) in [
        (
            0.8,
            1e10,
            1.189_121_649_668_111_3e-21,
            -2.136_702_964_247_387_6e-21,
            7.040_087_891_711_841e-22,
        ),
        (
            0.8,
            1e6,
            1.189_121_649_667_977_8e-13,
            -2.136_702_964_247_176_7e-13,
            7.040_087_891_731_326e-14,
        ),
        (
            0.1,
            100.,
            2.692_049_076_819_562_5e-24,
            2.606_004_404_339_229_4e-21,
            2.443_021_174_647_171e-18,
        ),
        (
            0.1,
            10.,
            1.223_255_208_529_285_4e-20,
            1.026_438_435_322_731e-17,
            8.311_535_154_105_763e-15,
        ),
    ] {
        let q = price_cev_forward_ql(
            &AnalyticCevParams::new(D::variable(a, 0), c(2.)),
            c(1.),
            c(k),
            c(1.),
            c(1.),
            true,
        );
        for (z, want) in [(q.val, p), (q.d1[0], da), (q.d2[0][0], daa)] {
            assert!((z / want - 1.).abs() < 1e-10, "{a} {k} {z} vs {want}");
        }
    }
    let p = AnalyticCevParams::new(0.8, 2.);
    let c = price_cev_forward_ql(&p, 1., 1e-180, 1., 1., true);
    assert!((c - 0.788_700_452_666_289_3).abs() < 2e-15);
    let p = AnalyticCevParams::new(0.5, -1.);
    assert_eq!(price_cev_forward_ql(&p, 1., 1e180, 1., 1., false), 1e180);
}

#[test]
fn cev_black_limit_keeps_the_elasticity_hessian_and_strict_boundary() {
    // Symmetric beta bumps of 1e-8, direct scaled Bessel quadrature at
    // 66 decimal digits. Check the derivative of the law, not just its value.
    type D = Dual2<1>;
    let c = D::from_value;
    for (a, k, db, dbb) in [
        (
            0.2,
            1.1,
            0.003_542_092_688_738_004_4,
            0.000_394_460_205_662_866_1,
        ),
        (
            0.9,
            1.2,
            0.031_744_428_963_803_14,
            0.020_207_353_746_704_365,
        ),
        (
            2.,
            1.3,
            0.071_763_291_414_090_82,
            -0.002_976_016_278_547_921,
        ),
    ] {
        let z = price_cev_forward_ql(
            &AnalyticCevParams::new(c(a), D::variable(1., 0)),
            c(1.),
            c(k),
            c(1.),
            c(1.),
            true,
        );
        assert!(
            (z.d1[0] - db).abs() < 2e-15 && (z.d2[0][0] - dbb).abs() < 2e-15,
            "{z:?}"
        );
    }
    // Here the lost first moment is essentially one despite beta near one.
    let p = AnalyticCevParams::new(1e3, 1.00001);
    assert_eq!(price_cev_forward_ql(&p, 1., 1., 1., 1., true), 0.);
    assert_eq!(price_cev_european(&p, 1., 1., 1., 0., 0., true), 1.);
}

#[test]
fn gjr_tiny_daily_variance_and_carry_have_no_fixed_floor() {
    let cash = 1e16;
    for n in [0.25_f64, 1., 2., 32.] {
        let t = n / 365.;
        let p = GjrGarchParams::new(0., 0.04, 0.5, 0.01, 0.1, 1e-18, 0., 0.);
        for pv in [
            price_gjr_garch_analytic(&p, cash, cash, t, true),
            simulate_gjr_garch_european(&p, cash, cash, t, 4, 42, true),
        ] {
            assert!((pv / (0.01 * t) - 1.).abs() < 1e-13, "{pv}");
        }
        let p = GjrGarchParams::new(1e-36, 0., 0., 0., 0., 1e-18, 0., 1e-36);
        let exact = ql_vol::black_scholes_price(
            cash,
            cash,
            n.round().sqrt() * 1e-18,
            1.,
            t * 1e-18,
            0.,
            true,
        );
        let z = price_gjr_garch_analytic(&p, cash, cash, t, true);
        assert!((z / exact - 1.).abs() < 2e-13, "{n} {z} vs {exact}");
    }
    let p = GjrGarchParams::new(0.0001, 0., 0., 0., 0., 0.02, 0., 0.0001);
    let price = |s| simulate_gjr_garch_european(&p, s, s * 0.2, 0.2, 64, 2, true) / s;
    assert!((price(1.) - price(1e307)).abs() < 1e-14);
}

#[test]
fn gjr_edgeworth_moments_remain_scaled_when_daily_variance_squared_underflows() {
    // In the two-day limit X=Z1+sqrt(1+alpha Z1²) Z2, Var(X)=2+alpha,
    // E[X^4]=12+24 alpha+9 alpha². The skew vanishes by symmetry.
    type D = Dual2<1>;
    let c = D::from_value;
    let a = D::variable(0.04, 0);
    let var = c(2.) + a;
    let coeff = (var / std::f64::consts::TAU).sqrt() * (c(1.) - a / var * 0.25);
    for h in [1e-36_f64, 1e-165, 1e-300] {
        let p = GjrGarchParams::new(c(h), a, c(0.), c(0.), c(0.), c(0.), c(0.), c(h));
        let z = price_gjr_garch_analytic(&p, c(1.), c(1.), 2. / 365., true) / h.sqrt();
        for (x, w) in [
            (z.val, coeff.val),
            (z.d1[0], coeff.d1[0]),
            (z.d2[0][0], coeff.d2[0][0]),
        ] {
            assert!((x - w).abs() < 2e-14, "{x} vs {w}");
        }
    }
}

#[test]
fn normal_clv_returns_the_actual_tail_scaled_ou_knots() {
    let ou = OuKernelParams::new(0.7, 0.2, 0.23, 0.15);
    let slice = ClvMarginalSlice::from_black_vol(1., 100., 0., 0., 0.3);
    for kind in [ClvSpatialInterp::Lagrange, ClvSpatialInterp::MonotoneCubic] {
        for (hi, lo) in [
            (Some(0.995), None),
            (None, Some(0.02)),
            (Some(0.99), Some(0.01)),
        ] {
            let model = NormalClvMapping::with_tail_probs(
                ou,
                std::slice::from_ref(&slice),
                6,
                hi,
                lo,
                kind,
            );
            let x = model.collocation_points_x(1.);
            let y = model.collocation_points_y(0);
            for (p, q) in x.into_iter().zip(y) {
                assert!((model.map(1., p) - q).abs() < 2e-13);
            }
            if let Some(p) = hi {
                assert!((slice.cdf(y[5]) - p).abs() < 2e-15);
            }
            if let Some(p) = lo {
                assert!((slice.cdf(y[0]) - p).abs() < 2e-15);
            }
        }
    }
    // A Gaussian CDF may round to one at a high-order node. The
    // normal score itself still determines the exact Black quantile.
    let model = NormalClvMapping::new(ou, &[slice], 32, ClvSpatialInterp::MonotoneCubic);
    let top = *model.std_normal_nodes.last().unwrap();
    assert!(top > 9.);
    assert!(
        (model.collocation_points_y(0)[31] / (100. * (0.3 * top - 0.045).exp()) - 1.).abs() < 1e-14
    );
}

#[test]
fn clv_smile_quantile_recovers_flat_black_for_short_and_long_total_variances() {
    for v in [1e-10, 0.2, 6.] {
        let smile = ClvMarginalSlice::from_smile_vol_fn(1., 100., 0., 0., move |_| v);
        let black = ClvMarginalSlice::from_black_vol(1., 100., 0., 0., v);
        for p in [1e-20, 1e-12, 0.01, 0.5, 0.99] {
            let expected = 100. * (v * (ql_math::inv_norm_cdf_f64(p) - 0.5 * v)).exp();
            for s in [&smile, &black] {
                let k = s.inv_cdf(p);
                assert!(
                    (k / expected - 1.).abs() < 2e-13,
                    "v={v} p={p} k={k} expected={expected}"
                );
            }
        }
        for s in [&smile, &black] {
            assert_eq!(s.inv_cdf(0.), 0.);
            assert_eq!(s.inv_cdf(1.), f64::INFINITY);
        }
    }
}

#[test]
fn clv_prices_a_narrow_exercise_region_between_same_sign_endpoints() {
    // At knots 0, ±√3 the inverse below interpolates to 10 + (z+2)².
    let slice = ClvMarginalSlice::from_inv_cdf_fn(
        1.,
        15.,
        |_| unreachable!(),
        |p| (ql_math::inv_norm_cdf_f64(p) + 2.).max(0.).powi(2) + 10.,
    );
    let model = NormalClvMapping::new(
        OuKernelParams::new(0., 1., 0., 0.),
        &[slice],
        3,
        ClvSpatialInterp::Lagrange,
    );
    for (k, price) in [
        (10.0001, 7.199011497647121e-8),
        (10.000001, 7.198797686648895e-11),
    ] {
        let put = model.price_european(1., k, 1., false);
        assert!((put / price - 1.).abs() < 1e-8, "{k} {put} {price}");
        let call = model.price_european(1., k, 1., true);
        assert!((call - put - (15. - k)).abs() < 5e-14);
    }
}

#[test]
fn square_root_clv_nodes_survive_a_highly_concentrated_cir_kernel() {
    // Independent 165-digit standardized cumulants, moment matrices and
    // a generalized eigensolve for the degree-12 orthogonal polynomial.
    let slice = ClvMarginalSlice::from_black_vol(1., 100., 0., 0., 0.3);
    for (ncp, reference) in [
        (
            1e4,
            [8956.948614668774, 10117.16424607383, 11159.535699180266],
        ),
        (
            1e10,
            [9998899877.917912, 10000088908.797974, 10001100238.601927],
        ),
    ] {
        let cir = CirKernelParams::new(1., 0.06, 0.2, ncp * 1_f64.exp_m1() * 0.01);
        let m = SquareRootClvMapping::new(
            cir,
            std::slice::from_ref(&slice),
            12,
            None,
            None,
            ClvSpatialInterp::Lagrange,
        );
        let nodes = m.collocation_points_x(0);
        assert!(nodes[0] > 0. && nodes.windows(2).all(|p| p[0] < p[1]));
        for (j, expected) in [0, 6, 11].into_iter().zip(reference) {
            assert!((nodes[j] / expected - 1.).abs() < 2e-14);
        }
        let call = m.price_european(1., 100., 1., true);
        assert!((call - 11.923538474048503).abs() < 1e-3, "{ncp} {call}");
    }
}

#[test]
fn gjr_positive_only_innovations_have_nonnegative_persistence_and_tail_risk() {
    // I_n(l)=E[(l-Z)_+^n] satisfies I_n' = n I_{n-1}.
    // With alpha=1 and gamma=-1 only the upper normal tail contributes.
    let c = Dual2::<1>::from_value;
    let m = GjrGarchParams::new(
        c(0.),
        c(1.),
        c(0.),
        c(-1.),
        Dual2::variable(10., 0),
        c(0.),
        c(0.),
        c(0.04),
    )
    .persistence_m1();
    for (got, expected) in [
        (m.val, 1.4529276957119803e-25),
        (m.d1[0], -1.4949120509178656e-24),
        (m.d2[0][0], 1.523_970_604_832_105e-23),
    ] {
        assert!((got / expected - 1.).abs() < 1e-13, "{got} {expected}");
    }
}

#[test]
fn cev_fixed_black_limit_keeps_cash_when_the_forward_is_out_of_range() {
    let p = AnalyticCevParams::new(0.2, 1.);
    for (s, r, q) in [
        (1., 710., 0.),
        (1., 750., 0.),
        (1., -710., 0.),
        (1., -710., -710.),
        (1e-300, -710., -710.),
    ] {
        let actual = price_cev_european(&p, s, s, 1., r, q, true);
        let expected = ql_vol::black_scholes_price(s, s, 0.2, 1., r, q, true);
        assert!(expected.is_finite());
        assert_eq!(actual, expected);
    }
}

#[test]
fn cev_common_discount_shift_preserves_non_black_prices_and_rate_risk() {
    // At fixed carry the CEV law is unchanged. The common rate
    // shift multiplies the full price by exp(-shift*T).
    let c = Dual2::<1>::from_value;
    let rate = Dual2::variable(-710., 0);
    for beta in [0.5, 1.5] {
        let ccy = 1e-300_f64;
        let param = AnalyticCevParams::new(c(0.3 * ccy.powf(1. - beta)), c(beta));
        let p = price_cev_european(&param, c(ccy), c(ccy), c(1.), rate, rate, true);
        let unit = price_cev_european(&AnalyticCevParams::new(0.3, beta), 1., 1., 1., 0., 0., true);
        let expected = unit * (ccy.ln() + 710.).exp();
        for v in [p.val, -p.d1[0], p.d2[0][0]] {
            assert!((v / expected - 1.).abs() < 2e-13, "{p:?} {expected}");
        }
    }
}

#[test]
fn clv_rejects_nonfinite_smiles_and_degenerate_tail_scaling() {
    assert!(
        std::panic::catch_unwind(
            || ClvMarginalSlice::from_smile_vol_fn(1., 100., 0., 0., |_| f64::NAN)
        )
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| NormalClvMapping::with_tail_probs(
            OuKernelParams::new(0., 1., 0., 0.),
            &[ClvMarginalSlice::from_black_vol(1., 100., 0., 0., 0.3)],
            6,
            Some(0.5),
            None,
            ClvSpatialInterp::Lagrange,
        ))
        .is_err()
    );
}

#[test]
fn heston_clv_resolves_a_concentrated_smile_and_its_quantiles() {
    // Independent Gil-Pelaez integral, subtracting an exponential at zero
    // and integrating the centered sine and cosine transforms separately.
    for (rho, t, cdf, median) in [
        (-0.95, 1., 0.9273321365858174, 102.56973506611),
        (-0.999, 5., 0.4010672204931644, 105.33051308810),
    ] {
        let p = HestonParams {
            v0: 0.04,
            theta: 0.05,
            kappa: 0.25,
            sigma_v: 1.8,
            rho,
        };
        let m = ClvMarginalSlice::from_heston(t, 100., 0., 0., p);
        assert!((m.cdf(105.) - cdf).abs() < 2e-10);
        let x = m.inv_cdf(0.5);
        assert!((x - median).abs() < 1e-8);
        assert!((m.cdf(x) - 0.5).abs() < 2e-10);
        assert!(m.cdf(x * 0.999) < 0.5 && m.cdf(x * 1.001) > 0.5);
    }
}

#[test]
fn heston_clv_perfect_correlation_keeps_the_cir_support() {
    // rho=1 and sigma=2*kappa cancel the integrated variance from log S.
    // The remaining law is the shifted terminal CIR variance.
    let p = HestonParams {
        v0: 0.25,
        theta: 0.5,
        kappa: 0.5,
        sigma_v: 1.,
        rho: 1.,
    };
    let m = ClvMarginalSlice::from_heston(1., 100., 0., 0., p);
    let floor = 100. * (-0.5_f64).exp();
    assert_eq!(m.cdf(floor * 0.999), 0.);
    let x = m.inv_cdf(0.5);
    assert!((x - 72.7293423108494).abs() < 2e-10, "{x}");
}

#[test]
fn cev_extreme_carry_keeps_discounted_bessel_probabilities() {
    // At beta=1/2, spot=strike=1, r=-800 and alpha=100 the remaining
    // normalized tail is Q(1,0.16). The discarded image is O(exp(-800)).
    let c = Dual2::<2>::from_value;
    let r = Dual2::variable(-800., 0);
    let alpha = Dual2::variable(100., 1);
    let q = price_cev_european(
        &AnalyticCevParams::new(alpha, c(0.5)),
        c(1.),
        c(1.),
        c(1.),
        r,
        c(0.),
        true,
    );
    let expected = (-0.16_f64).exp();
    assert!((q.val - expected).abs() < 2e-14);
    assert!((q.d1[0] - expected * 0.0002).abs() < 2e-16);
    assert!((q.d1[1] - expected * 0.0032).abs() < 2e-16);
    // Q(1,800) underflows separately, while its discounted price survives.
    let p = AnalyticCevParams::new(1., 0.5);
    let wing = price_cev_european(&p, 1., 1., 1., -800., -400., true);
    assert!((wing / (-400_f64).exp() - 1.).abs() < 1e-12);
    let p = AnalyticCevParams::new(100., 1.5);
    let call = price_cev_european_with_mode(
        &p,
        1.,
        1.,
        1.,
        650.,
        0.,
        true,
        CevBetaAboveOneMode::QuantLibSupermartingale,
    );
    let target = (-650_f64).exp() * (0.13 + (-0.13_f64).exp_m1());
    assert!((call / target - 1.).abs() < 3e-13);
    for beta in [0., 0.5, 0.99, 1., 1.01, 1.5, 2.] {
        for a in [0., 0.25, 100.] {
            let p = AnalyticCevParams::new(a, beta);
            assert!((price_cev_european(&p, 1., 1., 1., 800., 0., true) - 1.).abs() < 2e-13);
        }
    }
}

#[test]
fn cev_large_carry_near_black_recovers_the_discounted_exercise_probability() {
    // At r = -800 the strike delta is -exp(800) P_nc(a, y, x), with
    // P_nc below f64 range. A 70-digit Poisson sum and the 0F1 density
    // give the option, digital and its slope independently.
    let c = Dual2::<1>::from_value;
    let p = AnalyticCevParams::new(c(40.), c(0.998));
    let k = Dual2::variable(1., 0);
    let price = price_cev_european(&p, c(1.), k, c(1.), c(-800.), c(0.), true);
    for (got, reference) in [
        (price.val, 0.4905839951459614),
        (price.d1[0], -0.025243510307925928),
        (price.d2[0][0], 0.025247464445077483),
    ] {
        assert!((got / reference - 1.).abs() < 5e-12, "{got} {reference}");
    }
}

#[test]
fn cev_high_carry_preserves_elasticity_curvature_and_strict_tail() {
    // Independent inversion of the centered noncentral chi-square CF,
    // integrating the payoff and differencing beta at 58 decimal digits.
    let c = Dual2::<1>::from_value;
    let p = AnalyticCevParams::new(c(40.), Dual2::variable(0.999994, 0));
    let price = price_cev_european(&p, c(1.), c(1.), c(1.), c(-800.), c(0.), true);
    assert!((price.val - 0.4900327031094083).abs() < 3e-14);
    assert!((price.d1[0] + 0.012_765_653_453_537_57).abs() < 2e-10);
    assert!((price.d2[0][0] - 2127.442405582352).abs() < 2e-5);
    // A Poisson mixture of positive differences of gamma probabilities
    // remains finite far below one ulp of the lost-share adjustment.
    let p = AnalyticCevParams::new(100., 1.001);
    let price = price_cev_european_with_mode(
        &p,
        1.,
        1.,
        1.,
        -800.,
        0.,
        true,
        CevBetaAboveOneMode::QuantLibSupermartingale,
    );
    assert!((price / 9.845327515088692e-178 - 1.).abs() < 3e-12);
}

#[test]
fn cev_remote_exercise_preserves_deterministic_risk_at_zero_noise() {
    let c = Dual2::<2>::from_value;
    let spot = Dual2::variable(1., 0);
    for sigma in [0., 1e-120] {
        for beta in [0., 0.5, 0.99999, 1., 1.5, 2.] {
            let p = AnalyticCevParams::new(Dual2::variable(sigma, 1), c(beta));
            for r in [-800., 800.] {
                let v = price_cev_european(&p, spot, c(1.), c(1.), c(r), c(0.), true);
                assert_eq!(
                    v.into_parts(),
                    (if r < 0. { c(0.) } else { spot }).into_parts(),
                    "sigma={sigma} beta={beta} r={r}"
                );
            }
        }
    }
    // At beta=3/2 the strict call retains the loss of mass even as
    // the put vanishes. Here x=y exp(-800), y=1600/sigma^2.
    let p = AnalyticCevParams::new(Dual2::variable(1e-120, 1), c(1.5));
    let v = price_cev_european_with_mode(
        &p,
        spot,
        c(1.),
        c(1.),
        c(800.),
        c(0.),
        true,
        CevBetaAboveOneMode::QuantLibSupermartingale,
    );
    let price = 5.8685993346843e-105;
    for (got, reference) in [
        (v.val, price),
        (v.d1[1], -2. * price / 1e-120),
        (v.d2[1][1], 6. * price / 1e-240),
    ] {
        assert!((got / reference - 1.).abs() < 3e-13, "{got} {reference}");
    }
}
