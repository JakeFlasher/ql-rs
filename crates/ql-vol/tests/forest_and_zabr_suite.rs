use ql_ad::{Dual2, Real};
use ql_math::PhiloxRng;
use ql_vol::*;

// 6th-order 7-point central finite-difference helpers so oracle truncation + roundoff < 5e-11.
fn fd4_first<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    ((f(x + 3.0 * h) - f(x - 3.0 * h)) - 9.0 * (f(x + 2.0 * h) - f(x - 2.0 * h))
        + 45.0 * (f(x + h) - f(x - h)))
        / (60.0 * h)
}

fn fd4_second_diag<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (-9.0 * (f(x + 4.0 * h) + f(x - 4.0 * h)) + 128.0 * (f(x + 3.0 * h) + f(x - 3.0 * h))
        - 1008.0 * (f(x + 2.0 * h) + f(x - 2.0 * h))
        + 8064.0 * (f(x + h) + f(x - h))
        - 14350.0 * f(x))
        / (5040.0 * h * h)
}

fn fd4_second_mixed<F: Fn(f64, f64) -> f64>(f: F, x: f64, y: f64, hx: f64, hy: f64) -> f64 {
    let dy = |xv: f64| {
        (-f(xv, y + 2.0 * hy) + 8.0 * f(xv, y + hy) - 8.0 * f(xv, y - hy) + f(xv, y - 2.0 * hy))
            / (12.0 * hy)
    };
    (-dy(x + 2.0 * hx) + 8.0 * dy(x + hx) - 8.0 * dy(x - hx) + dy(x - 2.0 * hx)) / (12.0 * hx)
}

// ============================================================================
// 1. Bourgey-Gatheral Order-6 Forest Smile Expansion Tests
// ============================================================================

#[test]
fn forest_table_exact_rational_pde_and_literature_prefactors() {
    let table = ForestPolynomialTable::order_6();
    assert_eq!(table.max_order(), 6);
    table
        .verify_all()
        .expect("exact PDE, boundary, degree, and moment-matching checks must pass");

    let expected_tree_counts = [1_usize, 1, 2, 3, 6, 11, 23];
    for (ell, &expected_cnt) in expected_tree_counts.iter().enumerate() {
        let trees = table.trees_at_order(ell).unwrap();
        assert_eq!(
            trees.len(),
            expected_cnt,
            "tree count mismatch at order {ell}"
        );
    }

    for ell in 1..=6 {
        let residual = table.pde_residual_at_order(ell).unwrap();
        assert!(
            residual.is_empty(),
            "exact rational heat PDE residual must be identically zero at order {ell}"
        );
    }

    // Build canonical trees to verify exact rational prefactors against Appendix A & aBG.m.
    let m = DiamondTree::variance();
    let mxd = DiamondTree::unary(m.clone());
    let mmd = DiamondTree::binary(m.clone(), m.clone());
    let mxdxd = DiamondTree::unary(mxd.clone());

    assert_eq!(mxd.postfix_name(), "MXd");
    assert_eq!(mmd.postfix_name(), "MMd");
    assert_eq!(mxdxd.postfix_name(), "MXdXd");

    // Order 1: a_1 = zeta * MXd
    let c1 = table.coefficients_at_order(1).unwrap();
    let p_mxd = &c1[&ForestMonomial::single(mxd.clone())];
    assert_eq!(p_mxd.coeff(1, 0), ForestRational::ONE);
    assert_eq!(p_mxd.terms().len(), 1);

    // Order 2: MXdXd -> zeta^2 - theta; MMd -> 1/4*(zeta^2 - zeta - theta);
    // MXd^2 -> 1/4*theta*(-5*zeta^2 + 3*zeta + 3*theta)
    let c2 = table.coefficients_at_order(2).unwrap();
    let p_mxdxd = &c2[&ForestMonomial::single(mxdxd)];
    assert_eq!(p_mxdxd.coeff(2, 0), ForestRational::ONE);
    assert_eq!(p_mxdxd.coeff(0, 1), ForestRational::from_int(-1));
    assert_eq!(p_mxdxd.terms().len(), 2);

    let p_mmd = &c2[&ForestMonomial::single(mmd.clone())];
    assert_eq!(p_mmd.coeff(2, 0), ForestRational::new(1, 4));
    assert_eq!(p_mmd.coeff(1, 0), ForestRational::new(-1, 4));
    assert_eq!(p_mmd.coeff(0, 1), ForestRational::new(-1, 4));

    let p_mxd2 = &c2[&ForestMonomial::new(vec![mxd.clone(), mxd.clone()])];
    assert_eq!(p_mxd2.coeff(2, 1), ForestRational::new(-5, 4));
    assert_eq!(p_mxd2.coeff(1, 1), ForestRational::new(3, 4));
    assert_eq!(p_mxd2.coeff(0, 2), ForestRational::new(3, 4));

    // Order 3: (MXd)^3 -> 1/8*theta^2*(26*zeta^3 - 24*zeta^2 - 32*zeta*theta + 5*zeta + 10*theta)
    let c3 = table.coefficients_at_order(3).unwrap();
    let p_mxd3 = &c3[&ForestMonomial::new(vec![mxd.clone(), mxd.clone(), mxd.clone()])];
    assert_eq!(p_mxd3.coeff(3, 2), ForestRational::new(13, 4));
    assert_eq!(p_mxd3.coeff(2, 2), ForestRational::from_int(-3));
    assert_eq!(p_mxd3.coeff(1, 3), ForestRational::from_int(-4));
    assert_eq!(p_mxd3.coeff(1, 2), ForestRational::new(5, 8));
    assert_eq!(p_mxd3.coeff(0, 3), ForestRational::new(5, 4));

    // Order 4: (MXd)^4 leading coefficient -692/64 * zeta^4 * theta^3 = -173/16
    let c4 = table.coefficients_at_order(4).unwrap();
    let p_mxd4 = &c4[&ForestMonomial::new(vec![mxd.clone(); 4])];
    assert_eq!(p_mxd4.coeff(4, 3), ForestRational::new(-173, 16));
    assert_eq!(p_mxd4.coeff(0, 5), ForestRational::new(-153, 32));
    assert_eq!(p_mxd4.coeff(0, 4), ForestRational::new(105, 64));

    // Order 5 (aBG.m): (MXd)^5 leading zeta^5 * theta^4 coefficient 10480 / 256 = 655 / 16
    let c5 = table.coefficients_at_order(5).unwrap();
    let p_mxd5 = &c5[&ForestMonomial::new(vec![mxd; 5])];
    assert_eq!(p_mxd5.coeff(5, 4), ForestRational::new(655, 16));

    // Order 6 (aBG.m): (MMd)^3 leading zeta^6 * theta^2 coefficient 3264 / 12288 = 17 / 64
    let c6 = table.coefficients_at_order(6).unwrap();
    let p_mmd3 = &c6[&ForestMonomial::new(vec![mmd; 3])];
    assert_eq!(p_mmd3.coeff(6, 2), ForestRational::new(17, 64));
}

#[test]
fn forest_h_half_identity_and_smile_convergence_2f_and_rough_bergomi() {
    let table = ForestPolynomialTable::order_6();

    // 1. Exact H = 0.5 Rough Bergomi == k1 = 0 1F Bergomi equivalence across orders 1..=6.
    let b1f = Bergomi2FDiamondModel::one_factor(0.04, 0.45, 0.0, -0.65);
    let rb_half = RoughBergomiDiamondModel {
        xi0: 0.04,
        eta: 0.45,
        rho: -0.65,
        hurst: 0.5,
    };
    let ks = [-0.15, -0.075, 0.0, 0.075, 0.15];
    for ord in 1..=6 {
        let w_b1f = evaluate_forest_total_variance(&b1f, 0.5, &ks, ord, table).unwrap();
        let w_rb = evaluate_forest_total_variance(&rb_half, 0.5, &ks, ord, table).unwrap();
        for (a, b) in w_b1f.iter().zip(w_rb.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "H=0.5 RoughBergomi vs k1=0 Bergomi1F mismatch at order {ord}: {a} vs {b}"
            );
        }
    }

    // 2. 2F-Bergomi convergence against Romano-Touzi conditional BS + martingale-CV Monte Carlo.
    let b2f = Bergomi2FDiamondModel {
        xi0: 0.04,
        omega: 0.55,
        theta: 0.35,
        k1: 4.0,
        k2: 0.5,
        rho12: 0.2,
        rho_s1: -0.7,
        rho_s2: -0.4,
    };
    let t_exp = 0.5;
    let ks_test = [-0.12, -0.06, 0.0, 0.06, 0.12];
    let mc_vols_2f = mc_bergomi_2f_implied_vols(&b2f, t_exp, &ks_test, 180, 50_000, 20260917);

    let iv_ord1 = evaluate_forest_implied_vol(&b2f, t_exp, &ks_test, 1, table).unwrap();
    let iv_ord2 = evaluate_forest_implied_vol(&b2f, t_exp, &ks_test, 2, table).unwrap();
    let iv_ord4 = evaluate_forest_implied_vol(&b2f, t_exp, &ks_test, 4, table).unwrap();
    let iv_ord6 = evaluate_forest_implied_vol(&b2f, t_exp, &ks_test, 6, table).unwrap();

    let max_diff = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    };
    let err1 = max_diff(&iv_ord1, &mc_vols_2f);
    let err2 = max_diff(&iv_ord2, &mc_vols_2f);
    let err4 = max_diff(&iv_ord4, &mc_vols_2f);
    let err6 = max_diff(&iv_ord6, &mc_vols_2f);
    assert!(
        err2 < err1 && err6 < err2 && err6 < 4e-4 && (iv_ord6[2] - iv_ord4[2]).abs() < 5e-5,
        "2F-Bergomi forest smile failed to converge: err1={err1:.2e}, err2={err2:.2e}, err4={err4:.2e}, err6={err6:.2e}"
    );

    // 3. Rough-Bergomi (H = 0.25) convergence against exact Cholesky Volterra Romano-Touzi MC.
    let rb = RoughBergomiDiamondModel {
        xi0: 0.04,
        eta: 0.50,
        rho: -0.65,
        hurst: 0.25,
    };
    let t_rb = 0.25;
    let ks_rb = [-0.08, -0.04, 0.0, 0.04, 0.08];
    let mc_vols_rb = mc_rough_bergomi_implied_vols(&rb, t_rb, &ks_rb, 96, 40_000, 20261124);

    let rb_ord1 = evaluate_forest_implied_vol(&rb, t_rb, &ks_rb, 1, table).unwrap();
    let rb_ord2 = evaluate_forest_implied_vol(&rb, t_rb, &ks_rb, 2, table).unwrap();
    let rb_ord4 = evaluate_forest_implied_vol(&rb, t_rb, &ks_rb, 4, table).unwrap();
    let rb_ord6 = evaluate_forest_implied_vol(&rb, t_rb, &ks_rb, 6, table).unwrap();

    let r_err1 = max_diff(&rb_ord1, &mc_vols_rb);
    let r_err2 = max_diff(&rb_ord2, &mc_vols_rb);
    let r_err6 = max_diff(&rb_ord6, &mc_vols_rb);
    assert!(
        r_err2 < r_err1
            && r_err6 < r_err2
            && r_err6 < 6e-4
            && (rb_ord6[2] - rb_ord4[2]).abs() < 1e-4,
        "Rough-Bergomi forest smile failed to converge: r_err1={r_err1:.2e}, r_err2={r_err2:.2e}, r_err6={r_err6:.2e}"
    );
}

#[test]
fn forest_dual2_ad_matches_central_fd_to_1e9() {
    let table = ForestPolynomialTable::order_6();

    // Part A: 2F-Bergomi order-6 Dual2<5> wrt (xi0, omega, theta, k1, k)
    let p0 = [0.04_f64, 0.50, 0.30, 2.5, -0.07];
    let t0 = 0.6;
    let eval_b2f_ad = |p: [Dual2<5>; 5]| -> Dual2<5> {
        let model = Bergomi2FDiamondModel {
            xi0: p[0],
            omega: p[1],
            theta: p[2],
            k1: p[3],
            k2: Dual2::from_value(0.6),
            rho12: Dual2::from_value(0.25),
            rho_s1: Dual2::from_value(-0.65),
            rho_s2: Dual2::from_value(-0.35),
        };
        evaluate_forest_implied_vol(&model, Dual2::from_value(t0), &[p[4]], 6, table).unwrap()[0]
    };
    let eval_b2f_f64 = |p: [f64; 5]| -> f64 {
        let model = Bergomi2FDiamondModel {
            xi0: p[0],
            omega: p[1],
            theta: p[2],
            k1: p[3],
            k2: 0.6,
            rho12: 0.25,
            rho_s1: -0.65,
            rho_s2: -0.35,
        };
        evaluate_forest_implied_vol(&model, t0, &[p[4]], 6, table).unwrap()[0]
    };

    let vars_b2f = std::array::from_fn(|i| Dual2::<5>::variable(p0[i], i));
    let jet_b2f = eval_b2f_ad(vars_b2f);
    assert!((jet_b2f.val - eval_b2f_f64(p0)).abs() < 1e-14);

    for i in 0..5 {
        let h1 = 1e-4 * p0[i].abs().max(0.2);
        let h2 = if i == 0 {
            7e-4
        } else {
            1.2e-3 * p0[i].abs().max(0.8)
        };
        let d1_fd = fd4_first(
            |x| {
                let mut q = p0;
                q[i] = x;
                eval_b2f_f64(q)
            },
            p0[i],
            h1,
        );
        let d2_fd = fd4_second_diag(
            |x| {
                let mut q = p0;
                q[i] = x;
                eval_b2f_f64(q)
            },
            p0[i],
            h2,
        );
        assert!(
            (jet_b2f.d1[i] - d1_fd).abs() < 1e-9,
            "2F-Bergomi d1[{i}] mismatch: AD={} vs FD={d1_fd}",
            jet_b2f.d1[i]
        );
        assert!(
            (jet_b2f.d2[i][i] - d2_fd).abs() < 1e-9,
            "2F-Bergomi d2[{i}][{i}] mismatch: AD={} vs FD={d2_fd}",
            jet_b2f.d2[i][i]
        );
        for j in (i + 1)..5 {
            let hm_i = if i == 0 {
                3.5e-4
            } else {
                1.0e-3 * p0[i].abs().max(0.6)
            };
            let hm_j = if j == 0 {
                3.5e-4
            } else {
                1.0e-3 * p0[j].abs().max(0.6)
            };
            let d2_mix = fd4_second_mixed(
                |xi, xj| {
                    let mut q = p0;
                    q[i] = xi;
                    q[j] = xj;
                    eval_b2f_f64(q)
                },
                p0[i],
                p0[j],
                hm_i,
                hm_j,
            );
            assert!(
                (jet_b2f.d2[i][j] - d2_mix).abs() < 1e-9,
                "2F-Bergomi d2[{i}][{j}] mismatch: AD={} vs FD={d2_mix}",
                jet_b2f.d2[i][j]
            );
        }
    }

    // Part B: Rough-Bergomi order-4 Dual2<4> wrt (xi0, eta, rho, hurst)
    let r0 = [0.04_f64, 0.60, -0.60, 0.22];
    let k_fixed = 0.05_f64;
    let eval_rb_ad = |r: [Dual2<4>; 4]| -> Dual2<4> {
        let model = RoughBergomiDiamondModel {
            xi0: r[0],
            eta: r[1],
            rho: r[2],
            hurst: r[3],
        };
        evaluate_forest_total_variance(
            &model,
            Dual2::from_value(0.35),
            &[Dual2::from_value(k_fixed)],
            4,
            table,
        )
        .unwrap()[0]
    };
    let eval_rb_f64 = |r: [f64; 4]| -> f64 {
        let model = RoughBergomiDiamondModel {
            xi0: r[0],
            eta: r[1],
            rho: r[2],
            hurst: r[3],
        };
        evaluate_forest_total_variance(&model, 0.35, &[k_fixed], 4, table).unwrap()[0]
    };

    let vars_rb = std::array::from_fn(|i| Dual2::<4>::variable(r0[i], i));
    let jet_rb = eval_rb_ad(vars_rb);
    for i in 0..4 {
        let h1 = 1e-4 * r0[i].abs().max(0.2);
        let h2 = match i {
            0 => 6e-4,
            3 => 4e-4,
            _ => 1.0e-3,
        };
        let d1_fd = fd4_first(
            |x| {
                let mut q = r0;
                q[i] = x;
                eval_rb_f64(q)
            },
            r0[i],
            h1,
        );
        let d2_fd = fd4_second_diag(
            |x| {
                let mut q = r0;
                q[i] = x;
                eval_rb_f64(q)
            },
            r0[i],
            h2,
        );
        assert!(
            (jet_rb.d1[i] - d1_fd).abs() < 1e-9,
            "RoughBergomi d1[{i}] mismatch: AD={} vs FD={d1_fd}",
            jet_rb.d1[i]
        );
        assert!(
            (jet_rb.d2[i][i] - d2_fd).abs() < 1e-9,
            "RoughBergomi d2[{i}][{i}] mismatch: AD={} vs FD={d2_fd}",
            jet_rb.d2[i][i]
        );
    }
}

// ============================================================================
// 2. Order-5 Magic-Strike Variance, Gamma & Power Swap Fixed-Point Tests
// ============================================================================

#[test]
fn magic_strike_heston_convergence_across_orders_1_to_5() {
    // Classical Heston fixture (Feller-satisfying, negative equity skew):
    let h_params = HestonTestParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        nu: 0.16,
        rho: -0.45,
    };
    let t_mat = 0.25;
    let smile = |k: f64| heston_total_implied_variance(&h_params, k, t_mat);
    let atm_guess = smile(0.0);

    let exact_var = h_params.exact_variance_swap(t_mat);
    let exact_gam = h_params.exact_gamma_swap(t_mat);
    let exact_pow_03 = h_params.exact_power_swap(t_mat, 0.3);
    let exact_pow_07 = h_params.exact_power_swap(t_mat, 0.7);

    let mut var_errs = [0.0; 5];
    let mut gam_errs = [0.0; 5];
    let mut pow_errs = [0.0; 5];
    for ord in 1..=5 {
        let v_est =
            solve_magic_strike_swap(smile, MagicSwapKind::VarianceSwap, ord, atm_guess).unwrap();
        let g_est =
            solve_magic_strike_swap(smile, MagicSwapKind::GammaSwap, ord, atm_guess).unwrap();
        let p_est =
            solve_magic_strike_swap(smile, MagicSwapKind::PowerSwap(0.3), ord, atm_guess).unwrap();
        var_errs[ord - 1] = (v_est - exact_var).abs();
        gam_errs[ord - 1] = (g_est - exact_gam).abs();
        pow_errs[ord - 1] = (p_est - exact_pow_03).abs();

        // Endpoint identities: PowerSwap(0.0) == VarianceSwap and PowerSwap(1.0) == GammaSwap
        let p0_est =
            solve_magic_strike_swap(smile, MagicSwapKind::PowerSwap(0.0), ord, atm_guess).unwrap();
        let p1_est =
            solve_magic_strike_swap(smile, MagicSwapKind::PowerSwap(1.0), ord, atm_guess).unwrap();
        assert!((p0_est - v_est).abs() < 1e-13);
        assert!((p1_est - g_est).abs() < 1e-13);
    }

    assert!(
        var_errs[4] < var_errs[1] && var_errs[4] < var_errs[0] && var_errs[4] < 2e-6,
        "variance swap magic-strike errors should decay rapidly: {var_errs:?}"
    );
    assert!(
        gam_errs[4] < gam_errs[1] && gam_errs[4] < gam_errs[0] && gam_errs[4] < 5e-6,
        "gamma swap magic-strike errors should decay rapidly: {gam_errs:?}"
    );
    assert!(
        pow_errs[4] < pow_errs[1] && pow_errs[4] < pow_errs[0] && pow_errs[4] < 2e-6,
        "power swap (p=0.3) magic-strike errors should decay rapidly: {pow_errs:?}"
    );

    let p07_ord5 =
        solve_magic_strike_swap(smile, MagicSwapKind::PowerSwap(0.7), 5, atm_guess).unwrap();
    assert!((p07_ord5 - exact_pow_07).abs() < 3e-6);

    // Zero share-measure mean reversion (kappa - rho * nu == 0) Heston gamma swap check:
    let h_zero_share = HestonTestParams {
        v0: 0.04,
        kappa: 0.10,
        theta: 0.05,
        nu: 0.20,
        rho: 0.50,
    };
    let smile_zs = |k: f64| heston_total_implied_variance(&h_zero_share, k, 0.25);
    let g_zs_exact = h_zero_share.exact_gamma_swap(0.25);
    let g_zs_magic =
        solve_magic_strike_swap(smile_zs, MagicSwapKind::GammaSwap, 5, smile_zs(0.0)).unwrap();
    assert!((g_zs_magic - g_zs_exact).abs() < 2e-6);
}

#[test]
fn magic_strike_dual2_ift_lift_matches_central_fd_to_1e9() {
    // Differentiate order-5 Variance, Gamma, and Power swaps wrt SVI smile parameters AND power `p`!
    // w(k; a, b, rho, sigma, p) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
    let base = [0.032_f64, 0.11, -0.55, 0.22, 0.35]; // [a, b, rho, sigma, p]
    let m_shift = 0.02_f64;

    let eval_svi_smile = |k: Dual2<5>, q: [Dual2<5>; 5]| -> Dual2<5> {
        let km = k - m_shift;
        q[0] + q[1] * (q[2] * km + (km * km + q[3] * q[3]).sqrt())
    };
    let eval_svi_f64 = |k: f64, q: [f64; 5]| -> f64 {
        let km = k - m_shift;
        q[0] + q[1] * (q[2] * km + (km * km + q[3] * q[3]).sqrt())
    };
    let atm_guess = eval_svi_f64(0.0, base);

    for mode in 0..3 {
        let vars = std::array::from_fn(|i| Dual2::<5>::variable(base[i], i));
        let kind_ad = match mode {
            0 => MagicSwapKind::VarianceSwap,
            1 => MagicSwapKind::GammaSwap,
            _ => MagicSwapKind::PowerSwap(vars[4]),
        };
        let jet =
            solve_magic_strike_swap(|k| eval_svi_smile(k, vars), kind_ad, 5, atm_guess).unwrap();

        let eval_primal = |q: [f64; 5]| -> f64 {
            let kind_f = match mode {
                0 => MagicSwapKind::VarianceSwap,
                1 => MagicSwapKind::GammaSwap,
                _ => MagicSwapKind::PowerSwap(q[4]),
            };
            solve_magic_strike_swap(|k| eval_svi_f64(k, q), kind_f, 5, eval_svi_f64(0.0, q))
                .unwrap()
        };

        assert!((jet.val - eval_primal(base)).abs() < 1e-13);

        let active_dims = if mode == 2 { 5 } else { 4 };
        for i in 0..active_dims {
            let h1 = 1e-4 * base[i].abs().max(0.2);
            let h2 = if i == 0 { 5e-4 } else { 8e-4 };
            let d1_fd = fd4_first(
                |x| {
                    let mut q = base;
                    q[i] = x;
                    eval_primal(q)
                },
                base[i],
                h1,
            );
            let d2_fd = fd4_second_diag(
                |x| {
                    let mut q = base;
                    q[i] = x;
                    eval_primal(q)
                },
                base[i],
                h2,
            );
            assert!(
                (jet.d1[i] - d1_fd).abs() < 1e-9,
                "mode {mode} d1[{i}] mismatch: AD={} vs FD={d1_fd}",
                jet.d1[i]
            );
            assert!(
                (jet.d2[i][i] - d2_fd).abs() < 1e-9,
                "mode {mode} d2[{i}][{i}] mismatch: AD={} vs FD={d2_fd}",
                jet.d2[i][i]
            );
            for j in (i + 1)..active_dims {
                let hm_i = if i == 0 { 1.5e-4 } else { 3e-4 };
                let hm_j = if j == 0 { 1.5e-4 } else { 3e-4 };
                let d2_mix = fd4_second_mixed(
                    |xi, xj| {
                        let mut q = base;
                        q[i] = xi;
                        q[j] = xj;
                        eval_primal(q)
                    },
                    base[i],
                    base[j],
                    hm_i,
                    hm_j,
                );
                assert!(
                    (jet.d2[i][j] - d2_mix).abs() < 1e-9,
                    "mode {mode} d2[{i}][{j}] mismatch: AD={} vs FD={d2_mix}",
                    jet.d2[i][j]
                );
            }
        }
    }
}

// ============================================================================
// 3. Arbitrage-Free ZABR Exact ODE & 1-Step Implicit Dupire PDE Tests
// ============================================================================

#[test]
fn zabr_dupire_low_rate_high_nu_convexity_where_hagan_sabr_fails() {
    // Low-rate / high vol-of-vol swaption smile where Hagan lognormal SABR produces negative
    // butterfly density near zero strike.
    let forward = 0.008;
    let expiry = 3.0;
    let alpha = 0.035;
    let beta = 0.5;
    let nu = 0.95;
    let rho = -0.55;

    let strikes: Vec<f64> = (1..=45).map(|i| 0.0005 * (i as f64)).collect();

    // Confirm Hagan SABR violates butterfly convexity in the low-strike wing:
    let hagan_smile = AdSabrSmile::<f64>::new(forward, expiry, alpha, beta, rho, nu);
    let hagan_calls: Vec<f64> = strikes
        .iter()
        .map(|&k| {
            let vol = hagan_smile.vol(k);
            black76_undiscounted(forward, k, vol, expiry, true)
        })
        .collect();
    let min_hagan_d2 = hagan_calls
        .windows(3)
        .map(|w| w[2] - 2.0 * w[1] + w[0])
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_hagan_d2 < -1e-6,
        "expected Hagan SABR butterfly arbitrage in stressed low-rate regime, got {min_hagan_d2}"
    );

    // ZABR Dupire solver (both gamma = 1.0 classic SABR and gamma = 0.65 general ZABR):
    for gamma in [1.0, 0.65, 1.25] {
        let params = ZabrFullParams {
            alpha,
            beta,
            nu,
            rho,
            gamma,
            shift: 0.0,
        };
        let res = solve_zabr_dupire_smile(&params, forward, expiry, &strikes, 301).unwrap();
        assert!(
            res.min_butterfly_second_diff >= -1e-14,
            "grid min_butterfly_second_diff violated for gamma={gamma}: {}",
            res.min_butterfly_second_diff
        );
        let min_strip_d2 = res
            .undiscounted_calls
            .windows(3)
            .map(|w| w[2] - 2.0 * w[1] + w[0])
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_strip_d2 >= -1e-14,
            "interpolated call strip butterfly convexity violated for gamma={gamma}: {min_strip_d2}"
        );
        assert!(res.normal_vols.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(
            res.shifted_black_vols
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );
    }

    // Negative-rate displaced ZABR (F = -0.004, strikes down to -0.018, shift = 0.03):
    let neg_strikes: Vec<f64> = (0..25).map(|i| -0.018 + 0.0015 * (i as f64)).collect();
    let shifted_params = ZabrFullParams {
        alpha: 0.04,
        beta: 0.6,
        nu: 0.85,
        rho: -0.5,
        gamma: 0.75,
        shift: 0.03,
    };
    let shifted_res =
        solve_zabr_dupire_smile(&shifted_params, -0.004, 2.0, &neg_strikes, 251).unwrap();
    assert!(shifted_res.min_butterfly_second_diff >= -1e-14);
    let min_neg_d2 = shifted_res
        .undiscounted_calls
        .windows(3)
        .map(|w| w[2] - 2.0 * w[1] + w[0])
        .fold(f64::INFINITY, f64::min);
    assert!(min_neg_d2 >= -1e-14);
}

#[test]
fn zabr_dupire_nu_to_zero_cev_limit() {
    let forward = 0.03;
    let shift = 0.01;
    let expiry = 0.5;
    let alpha = 0.06;
    let beta = 0.6;
    let strikes = [0.015, 0.022, 0.03, 0.038, 0.048];

    for gamma in [1.0, 0.55] {
        let p_zero = ZabrFullParams {
            alpha,
            beta,
            nu: 0.0,
            rho: -0.4,
            gamma,
            shift,
        };
        let p_tiny = ZabrFullParams { nu: 1e-8, ..p_zero };

        let r_zero = solve_zabr_dupire_smile(&p_zero, forward, expiry, &strikes, 251).unwrap();
        let r_tiny = solve_zabr_dupire_smile(&p_tiny, forward, expiry, &strikes, 251).unwrap();

        for (i, &k) in strikes.iter().enumerate() {
            // Exact CEV local volatility: alpha * (K + shift)^beta
            let exact_cev_lv = alpha * (k + shift).powf(beta);
            assert!(
                (r_zero.effective_local_vols[i] - exact_cev_lv).abs() < 1e-13,
                "CEV local vol mismatch at gamma={gamma}, k={k}"
            );
            // Exact CEV short-time normal vol: (F - K) / int_{K+d}^{F+d} (alpha^-1 s^-beta) ds
            let exact_cev_nvol = if (k - forward).abs() < 1e-14 {
                alpha * (forward + shift).powf(beta)
            } else {
                let int_s = ((forward + shift).powf(1.0 - beta) - (k + shift).powf(1.0 - beta))
                    / (1.0 - beta);
                alpha * (forward - k) / int_s
            };
            assert!(
                (r_zero.ode_normal_vols[i] - exact_cev_nvol).abs() < 1e-12,
                "CEV ODE normal vol mismatch at gamma={gamma}, k={k}"
            );
            // Smooth continuity as nu -> 0:
            assert!((r_tiny.normal_vols[i] - r_zero.normal_vols[i]).abs() < 1e-7);
            assert!((r_tiny.shifted_black_vols[i] - r_zero.shifted_black_vols[i]).abs() < 1e-7);
        }
    }

    // Also verify multi-step Dupire at nu = 0, beta = 0 recovers flat Bachelier vol == alpha:
    let bachelier_params = ZabrFullParams {
        alpha: 0.012,
        beta: 0.0,
        nu: 0.0,
        rho: 0.0,
        gamma: 1.0,
        shift: 0.02,
    };
    let bach_res =
        solve_zabr_dupire_smile_steps(&bachelier_params, 0.03, 0.5, &[0.025, 0.03, 0.035], 301, 80)
            .unwrap();
    assert!(bach_res.min_butterfly_second_diff >= -1e-14);
    for &nv in &bach_res.normal_vols {
        assert!(
            (nv - 0.012).abs() < 5e-5,
            "expected flat Bachelier vol 0.012, got {nv}"
        );
    }
}

#[test]
fn zabr_dupire_dual2_greeks_match_central_fd_to_1e8() {
    // Test both gamma = 1.0 (closed-form ODE) and gamma = 0.70 (RK4 ODE) across ITM and OTM strikes!
    for gamma_val in [1.0_f64, 0.70] {
        // [forward, alpha, beta, nu, rho, gamma]
        let q0 = [0.40_f64, 0.15, 0.55, 0.35, -0.35, gamma_val];
        let shift0 = 0.10_f64;
        let exp0 = 1.0_f64;
        let grid_n = 69_usize;
        let probe = solve_zabr_dupire_smile(
            &ZabrFullParams {
                alpha: q0[1],
                beta: q0[2],
                nu: q0[3],
                rho: q0[4],
                gamma: q0[5],
                shift: shift0,
            },
            q0[0],
            exp0,
            &[0.32, 0.48],
            grid_n,
        )
        .unwrap();
        let dk0 = probe.grid_strikes[1] - probe.grid_strikes[0];
        let test_strikes = [q0[0] - 2.5 * dk0, q0[0] + 2.5 * dk0];

        let vars: [Dual2<6>; 6] = std::array::from_fn(|i| Dual2::<6>::variable(q0[i], i));
        let params_ad = ZabrFullParams {
            alpha: vars[1],
            beta: vars[2],
            nu: vars[3],
            rho: vars[4],
            gamma: vars[5],
            shift: Dual2::from_value(shift0),
        };
        let strikes_ad: Vec<Dual2<6>> =
            test_strikes.iter().map(|&k| Dual2::from_value(k)).collect();
        let res_ad = solve_zabr_dupire_smile(
            &params_ad,
            vars[0],
            Dual2::from_value(exp0),
            &strikes_ad,
            grid_n,
        )
        .unwrap();

        let eval_primal = |q: [f64; 6]| -> ([f64; 2], [f64; 2]) {
            let p = ZabrFullParams {
                alpha: q[1],
                beta: q[2],
                nu: q[3],
                rho: q[4],
                gamma: q[5],
                shift: shift0,
            };
            let r = solve_zabr_dupire_smile(&p, q[0], exp0, &test_strikes, grid_n).unwrap();
            (
                [r.normal_vols[0], r.normal_vols[1]],
                [r.shifted_black_vols[0], r.shifted_black_vols[1]],
            )
        };

        // For gamma == 1.0, active dimensions are 0..5 (since gamma==1 uses closed-form branch);
        // for gamma == 0.70, all 6 dimensions including gamma are active!
        let n_dims = if (gamma_val - 1.0).abs() < 1e-12 {
            5
        } else {
            6
        };
        for i in 0..n_dims {
            let h1 = if i == 0 {
                4e-4
            } else {
                1e-4 * q0[i].abs().max(0.2)
            };
            let h2 = if i == 0 { 2.8e-3 } else { 8e-4 };
            for s_idx in 0..2 {
                let nvol_d1 = fd4_first(
                    |x| {
                        let mut q = q0;
                        q[i] = x;
                        eval_primal(q).0[s_idx]
                    },
                    q0[i],
                    h1,
                );
                let nvol_d2 = fd4_second_diag(
                    |x| {
                        let mut q = q0;
                        q[i] = x;
                        eval_primal(q).0[s_idx]
                    },
                    q0[i],
                    h2,
                );
                let bvol_d1 = fd4_first(
                    |x| {
                        let mut q = q0;
                        q[i] = x;
                        eval_primal(q).1[s_idx]
                    },
                    q0[i],
                    h1,
                );
                let bvol_d2 = fd4_second_diag(
                    |x| {
                        let mut q = q0;
                        q[i] = x;
                        eval_primal(q).1[s_idx]
                    },
                    q0[i],
                    h2,
                );

                assert!(
                    (res_ad.normal_vols[s_idx].d1[i] - nvol_d1).abs() < 1e-8,
                    "ZABR gamma={gamma_val} strike={s_idx} normal_vol d1[{i}] mismatch: AD={} vs FD={nvol_d1}",
                    res_ad.normal_vols[s_idx].d1[i]
                );
                assert!(
                    (res_ad.normal_vols[s_idx].d2[i][i] - nvol_d2).abs() < 1e-8,
                    "ZABR gamma={gamma_val} strike={s_idx} normal_vol d2[{i}][{i}] mismatch: AD={} vs FD={nvol_d2}",
                    res_ad.normal_vols[s_idx].d2[i][i]
                );
                assert!(
                    (res_ad.shifted_black_vols[s_idx].d1[i] - bvol_d1).abs() < 1e-8,
                    "ZABR gamma={gamma_val} strike={s_idx} black_vol d1[{i}] mismatch: AD={} vs FD={bvol_d1}",
                    res_ad.shifted_black_vols[s_idx].d1[i]
                );
                assert!(
                    (res_ad.shifted_black_vols[s_idx].d2[i][i] - bvol_d2).abs() < 1e-8,
                    "ZABR gamma={gamma_val} strike={s_idx} black_vol d2[{i}][{i}] mismatch: AD={} vs FD={bvol_d2}",
                    res_ad.shifted_black_vols[s_idx].d2[i][i]
                );
            }
        }
        // Check cross-Hessian d2[0][1] (forward x alpha) and d2[1][3] (alpha x nu):
        for &(i, j, hi, hj) in &[(0_usize, 1_usize, 3e-4_f64, 5e-4_f64), (1, 3, 5e-4, 5e-4)] {
            for (s_idx, nvol_jet) in res_ad.normal_vols.iter().enumerate() {
                let nvol_mix = fd4_second_mixed(
                    |xi, xj| {
                        let mut q = q0;
                        q[i] = xi;
                        q[j] = xj;
                        eval_primal(q).0[s_idx]
                    },
                    q0[i],
                    q0[j],
                    hi,
                    hj,
                );
                assert!(
                    (nvol_jet.d2[i][j] - nvol_mix).abs() < 1e-8,
                    "ZABR gamma={gamma_val} strike={s_idx} normal_vol d2[{i}][{j}] mismatch: AD={} vs FD={nvol_mix}",
                    nvol_jet.d2[i][j]
                );
            }
        }
    }
}

#[test]
fn validation_and_error_contracts() {
    assert_eq!(
        ForestPolynomialTable::generate(0),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        ForestPolynomialTable::generate(9),
        Err(VolError::InvalidInput)
    );

    let table = ForestPolynomialTable::order_6();
    let m = Bergomi2FDiamondModel::one_factor(0.04, 0.3, 1.0, -0.5);
    assert_eq!(
        evaluate_forest_total_variance(&m, 0.0, &[0.0], 2, table),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        evaluate_forest_total_variance(&m, 1.0, &[0.0], 7, table),
        Err(VolError::InvalidInput)
    );

    assert_eq!(
        solve_magic_strike_swap(|_| 0.04, MagicSwapKind::VarianceSwap, 0, 0.04),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        solve_magic_strike_swap(|_| 0.04, MagicSwapKind::VarianceSwap, 6, 0.04),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        solve_magic_strike_swap(|_| 0.04, MagicSwapKind::PowerSwap(1.2), 3, 0.04),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        solve_magic_strike_swap(|_| 0.04, MagicSwapKind::VarianceSwap, 3, -0.01),
        Err(VolError::InvalidInput)
    );

    let bad_zabr = ZabrFullParams {
        alpha: 0.02,
        beta: 0.5,
        nu: 0.3,
        rho: 1.0, // invalid |rho| == 1
        gamma: 1.0,
        shift: 0.0,
    };
    assert_eq!(
        solve_zabr_dupire_smile(&bad_zabr, 0.03, 1.0, &[0.03], 101),
        Err(VolError::InvalidInput)
    );
    let ok_zabr = ZabrFullParams {
        rho: -0.3,
        ..bad_zabr
    };
    assert_eq!(
        solve_zabr_dupire_smile(&ok_zabr, 0.03, 1.0, &[-0.01], 101),
        Err(VolError::InvalidInput)
    );
}

// ============================================================================
// Reference Analytical Heston & Antithetic Monte Carlo Oracles (Test-Only)
// ============================================================================

#[derive(Clone, Copy)]
struct HestonTestParams {
    v0: f64,
    kappa: f64,
    theta: f64,
    nu: f64,
    rho: f64,
}

#[derive(Clone, Copy)]
struct Cplx(f64, f64);

impl Cplx {
    fn add(self, r: Self) -> Self {
        Self(self.0 + r.0, self.1 + r.1)
    }
    fn sub(self, r: Self) -> Self {
        Self(self.0 - r.0, self.1 - r.1)
    }
    fn mul(self, r: Self) -> Self {
        Self(self.0 * r.0 - self.1 * r.1, self.0 * r.1 + self.1 * r.0)
    }
    fn div(self, r: Self) -> Self {
        let d = r.0 * r.0 + r.1 * r.1;
        Self(
            (self.0 * r.0 + self.1 * r.1) / d,
            (self.1 * r.0 - self.0 * r.1) / d,
        )
    }
    fn scale(self, s: f64) -> Self {
        Self(self.0 * s, self.1 * s)
    }
    fn exp(self) -> Self {
        let e = self.0.exp();
        Self(e * self.1.cos(), e * self.1.sin())
    }
    fn ln(self) -> Self {
        Self(self.0.hypot(self.1).ln(), self.1.atan2(self.0))
    }
    fn sqrt(self) -> Self {
        let r = self.0.hypot(self.1);
        let re = ((r + self.0) * 0.5).max(0.0).sqrt();
        let im = ((r - self.0) * 0.5).max(0.0).sqrt().copysign(self.1);
        Self(re, im)
    }
}

impl HestonTestParams {
    /// Cancellation-free Lord-Kahl / Albrecher characteristic function `E[exp(i * z * X_T)]`.
    fn char_func(&self, z: Cplx, t: f64) -> Cplx {
        // u2_iu = z^2 + i * z
        let z2 = z.mul(z);
        let iz = Cplx(-z.1, z.0);
        let u2_iu = z2.add(iz);
        let alpha = u2_iu.scale(-0.5);
        let beta = Cplx(self.kappa, 0.0).sub(iz.scale(self.rho * self.nu));
        let gam = 0.5 * self.nu * self.nu;
        let mut d = beta.mul(beta).sub(alpha.scale(4.0 * gam)).sqrt();
        if beta.0 * d.0 + beta.1 * d.1 < 0.0 {
            d = d.scale(-1.0);
        }
        let rp = beta.add(d).scale(0.5 / gam);
        let rm = beta.sub(d).scale(0.5 / gam);
        let g = rm.div(rp);
        let ed = d.scale(-t).exp();
        let one = Cplx(1.0, 0.0);
        let one_m_ged = one.sub(g.mul(ed));
        let d_term = rm.mul(one.sub(ed)).div(one_m_ged);
        let log_ratio = one_m_ged.div(one.sub(g)).ln();
        let c_term = rm
            .scale(t)
            .sub(log_ratio.scale(2.0 / (self.nu * self.nu)))
            .scale(self.kappa);
        c_term.scale(self.theta).add(d_term.scale(self.v0)).exp()
    }

    fn exact_variance_swap(&self, t: f64) -> f64 {
        if self.kappa.abs() < 1e-14 {
            self.v0 * t
        } else {
            self.theta * t + (self.v0 - self.theta) * (1.0 - (-self.kappa * t).exp()) / self.kappa
        }
    }

    fn exact_gamma_swap(&self, t: f64) -> f64 {
        let kp = self.kappa - self.rho * self.nu;
        if kp.abs() < 1e-14 {
            self.v0 * t + 0.5 * self.kappa * self.theta * t * t
        } else {
            let vp = self.kappa * self.theta / kp;
            vp * t + (self.v0 - vp) * (1.0 - (-kp * t).exp()) / kp
        }
    }

    fn exact_power_swap(&self, t: f64, p: f64) -> f64 {
        if p == 0.0 {
            return self.exact_variance_swap(t);
        }
        if p == 1.0 {
            return self.exact_gamma_swap(t);
        }
        let lambda_p = 0.5 * p * (p - 1.0);
        let mgf = self.char_func(Cplx(0.0, -p), t).0;
        mgf.ln() / lambda_p
    }
}

/// High-precision Lewis + Black-Scholes control-variate OTM pricer for Heston total implied variance.
fn heston_total_implied_variance(p: &HestonTestParams, k: f64, t: f64) -> f64 {
    let v_cv = p.exact_variance_swap(t) / t;
    let sig_cv = v_cv.sqrt();
    let strike = k.exp();
    let is_call = k >= 0.0;
    let bs_cv = black76_undiscounted(1.0, strike, sig_cv, t, is_call);

    // Composite 8-point Gauss-Legendre quadrature on uniform panels over u in [0, 240] along
    // shifted Lewis contour z = u - i/2 (completely free of exponential Fourier aliasing!).
    let gl8_n = [
        0.019855071751231884,
        0.10166676129318663,
        0.2372337950418355,
        0.4082826787521751,
        0.591_717_321_247_825,
        0.7627662049581645,
        0.8983332387068134,
        0.9801449282487681,
    ];
    let gl8_w = [
        0.05061426814518813,
        0.11119051722668723,
        0.15685332293894364,
        0.181341891689181,
        0.181341891689181,
        0.15685332293894364,
        0.11119051722668723,
        0.05061426814518813,
    ];
    let panel_w = 5.0_f64;
    let mut integral = 0.0_f64;
    for panel in 0..48 {
        let u0 = (panel as f64) * panel_w;
        let mut panel_sum = 0.0_f64;
        for (&zn, &zw) in gl8_n.iter().zip(gl8_w.iter()) {
            let u = u0 + panel_w * zn;
            let phi = p.char_func(Cplx(u, -0.5), t);
            let phi_cv = (-0.5 * v_cv * t * (u * u + 0.25)).exp();
            let diff = Cplx(phi.0 - phi_cv, phi.1);
            let phase = Cplx((u * k).cos(), -(u * k).sin());
            let re_part = diff.mul(phase).0;
            panel_sum += re_part / (u * u + 0.25) * zw;
        }
        integral += panel_sum * panel_w;
    }
    let otm_price = bs_cv - (0.5 * k).exp() * integral / std::f64::consts::PI;
    let mut iv = implied_black_vol(1.0, strike, t, otm_price, is_call)
        .expect("Heston Lewis OTM price must invert cleanly");
    let sq_t = t.sqrt();
    for _ in 0..3 {
        let err = black76_undiscounted(1.0, strike, iv, t, is_call) - otm_price;
        let d1 = (-k + 0.5 * iv * iv * t) / (iv * sq_t);
        let vega = d1.norm_pdf() * sq_t;
        if vega > 1e-18 {
            iv -= err / vega;
        }
    }
    iv * iv * t
}

fn mc_bergomi_2f_implied_vols(
    m: &Bergomi2FDiamondModel<f64>,
    t: f64,
    ks: &[f64],
    n_steps: usize,
    n_half_paths: usize,
    seed: u64,
) -> Vec<f64> {
    // Romano-Touzi conditional Black-Scholes + martingale delta control variate for 2F-Bergomi!
    let dt = t / (n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let one_m_th = 1.0 - m.theta;
    let norm =
        (one_m_th * one_m_th + m.theta * m.theta + 2.0 * m.rho12 * m.theta * one_m_th).sqrt();
    let w1 = m.omega * one_m_th / norm;
    let w2 = m.omega * m.theta / norm;

    let j_fn = |a: f64, tau: f64| -> f64 {
        let x = a * tau;
        if x.abs() < 1e-5 {
            tau * (1.0 - 0.5 * x + x * x / 6.0)
        } else {
            (1.0 - (-x).exp()) / a
        }
    };
    let e1 = (-m.k1 * dt).exp();
    let e2 = (-m.k2 * dt).exp();
    // Exact 4x4 Cholesky of (dx1_ou, dx2_ou, dW1, dW2) on a step of length `dt`:
    // First put (dW1, dW2) so z1, z2 span the exact step Brownian drivers, then (dx1_ou, dx2_ou):
    // Order: [dW1, dW2, dx1_ou, dx2_ou]
    let c_step = [
        [dt, m.rho12 * dt, j_fn(m.k1, dt), m.rho12 * j_fn(m.k2, dt)],
        [m.rho12 * dt, dt, m.rho12 * j_fn(m.k1, dt), j_fn(m.k2, dt)],
        [
            j_fn(m.k1, dt),
            m.rho12 * j_fn(m.k1, dt),
            j_fn(2.0 * m.k1, dt),
            m.rho12 * j_fn(m.k1 + m.k2, dt),
        ],
        [
            m.rho12 * j_fn(m.k2, dt),
            j_fn(m.k2, dt),
            m.rho12 * j_fn(m.k1 + m.k2, dt),
            j_fn(2.0 * m.k2, dt),
        ],
    ];
    let mut l4 = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..=r {
            let mut s = c_step[r][c];
            for p in 0..c {
                s -= l4[r][p] * l4[c][p];
            }
            if r == c {
                l4[r][r] = s.max(0.0).sqrt();
            } else if l4[c][c] > 1e-18 {
                l4[r][c] = s / l4[c][c];
            }
        }
    }

    // Project spot Brownian driver dW_S onto orthonormalized (z1, z2) of (dW1, dW2):
    let c1_par = m.rho_s1;
    let c2_par = (m.rho_s2 - m.rho12 * m.rho_s1) / (1.0 - m.rho12 * m.rho12).sqrt();
    let rho_par2 = c1_par * c1_par + c2_par * c2_par;
    let rho_perp = (1.0 - rho_par2).max(0.0).sqrt();

    let var_y: Vec<f64> = (0..=n_steps)
        .map(|s| {
            let ts = dt * (s as f64);
            w1 * w1 * j_fn(2.0 * m.k1, ts)
                + w2 * w2 * j_fn(2.0 * m.k2, ts)
                + 2.0 * w1 * w2 * m.rho12 * j_fn(m.k1 + m.k2, ts)
        })
        .collect();

    let rng = PhiloxRng::new(seed);
    let strikes: Vec<f64> = ks.iter().map(|&k| k.exp()).collect();
    let base_sig = m.xi0.sqrt();
    let cv_deltas: Vec<f64> = ks
        .iter()
        .zip(strikes.iter())
        .map(|(&k_log, &k_str)| {
            black_scholes_delta(1.0, k_str, base_sig, t, 0.0, 0.0, k_log >= 0.0)
        })
        .collect();
    let mut sum_prices = vec![0.0_f64; ks.len()];

    for pid in 0..n_half_paths {
        for sgn in [1.0_f64, -1.0_f64] {
            let mut x1 = 0.0_f64;
            let mut x2 = 0.0_f64;
            let mut v_prev = m.xi0;
            let mut int_sv_dw_par = 0.0_f64;
            let mut int_v_left = 0.0_f64;
            let mut int_v_trap = 0.0_f64;
            for step in 0..n_steps {
                let draws = rng.normal4(pid as u64, step as u32);
                let z = [
                    draws[0] * sgn,
                    draws[1] * sgn,
                    draws[2] * sgn,
                    draws[3] * sgn,
                ];
                let dw_par = sqrt_dt * (c1_par * z[0] + c2_par * z[1]);
                let dx1 = l4[2][0] * z[0] + l4[2][1] * z[1] + l4[2][2] * z[2];
                let dx2 = l4[3][0] * z[0] + l4[3][1] * z[1] + l4[3][2] * z[2] + l4[3][3] * z[3];

                int_sv_dw_par += v_prev.sqrt() * dw_par;
                int_v_left += v_prev * dt;

                x1 = x1 * e1 + dx1;
                x2 = x2 * e2 + dx2;
                let v_next = m.xi0 * (w1 * x1 + w2 * x2 - 0.5 * var_y[step + 1]).exp();
                int_v_trap += 0.5 * dt * (v_prev + v_next);
                v_prev = v_next;
            }
            // Exact discrete Itô martingale E[f_cond] == 1 + Romano-Touzi conditional BS:
            let f_cond = (int_sv_dw_par - 0.5 * rho_par2 * int_v_left).exp();
            let vol_cond = rho_perp * (int_v_trap / t).sqrt();
            let cv_err = f_cond - 1.0;
            for (idx, (&k_log, &k_str)) in ks.iter().zip(strikes.iter()).enumerate() {
                let bs_p = black76_undiscounted(f_cond, k_str, vol_cond, t, k_log >= 0.0);
                sum_prices[idx] += bs_p - cv_deltas[idx] * cv_err;
            }
        }
    }
    let total_paths = (2 * n_half_paths) as f64;
    ks.iter()
        .enumerate()
        .map(|(i, &k_log)| {
            implied_black_vol(
                1.0,
                strikes[i],
                t,
                sum_prices[i] / total_paths,
                k_log >= 0.0,
            )
            .unwrap()
        })
        .collect()
}

fn mc_rough_bergomi_implied_vols(
    m: &RoughBergomiDiamondModel<f64>,
    t: f64,
    ks: &[f64],
    n_steps: usize,
    n_half_paths: usize,
    seed: u64,
) -> Vec<f64> {
    // Exact 2*n_steps Cholesky covariance of (V_1..V_n, dW_1..dW_n) where
    // V_j = int_0^{t_j} sqrt(2H) (t_j - s)^(H - 1/2) dW_s and Cov(dW_i, dB_i) = rho * dt.
    let dt = t / (n_steps as f64);
    let h = m.hurst;
    let dim = 2 * n_steps;
    let mut cov = vec![0.0_f64; dim * dim];

    // Exact Volterra covariance Cov(V_i, V_j) for t_i <= t_j:
    for i in 0..n_steps {
        let ti = ((i + 1) as f64) * dt;
        cov[i * dim + i] = ti.powf(2.0 * h);
        for j in (i + 1)..n_steps {
            let tj = ((j + 1) as f64) * dt;
            // Integrate 2H * int_0^{ti} (ti - s)^(H - 1/2) (tj - s)^(H - 1/2) ds via 12-pt singularity-removed GL
            let hp = h + 0.5;
            let hm = h - 0.5;
            let mut acc = 0.0_f64;
            let gl8_n = [
                0.019855071751231884,
                0.10166676129318663,
                0.2372337950418355,
                0.4082826787521751,
                0.591_717_321_247_825,
                0.7627662049581645,
                0.8983332387068134,
                0.9801449282487681,
            ];
            let gl8_w = [
                0.05061426814518813,
                0.11119051722668723,
                0.15685332293894364,
                0.181341891689181,
                0.181341891689181,
                0.15685332293894364,
                0.11119051722668723,
                0.05061426814518813,
            ];
            for (&z, &wz) in gl8_n.iter().zip(gl8_w.iter()) {
                let w = ti * z.powf(1.0 / hp);
                acc += ((tj - ti) + w).powf(hm) * wz;
            }
            let cij = 2.0 * h * (ti.powf(hp) / hp) * acc;
            cov[i * dim + j] = cij;
            cov[j * dim + i] = cij;
        }
    }
    // Cov(V_j, dW_k) for k <= j: sqrt(2H) * ((t_j - t_{k-1})^(H+1/2) - (t_j - t_k)^(H+1/2)) / (H + 1/2)
    let sqrt_2h = (2.0 * h).sqrt();
    let hp = h + 0.5;
    for j in 0..n_steps {
        let tj = ((j + 1) as f64) * dt;
        for k in 0..=j {
            let tk_lo = (k as f64) * dt;
            let tk_hi = ((k + 1) as f64) * dt;
            let c = sqrt_2h * ((tj - tk_lo).powf(hp) - (tj - tk_hi).max(0.0).powf(hp)) / hp;
            cov[j * dim + (n_steps + k)] = c;
            cov[(n_steps + k) * dim + j] = c;
        }
    }
    for k in 0..n_steps {
        cov[(n_steps + k) * dim + (n_steps + k)] = dt;
    }

    // Cholesky factorization L * L^T = cov:
    let mut chol = vec![0.0_f64; dim * dim];
    for r in 0..dim {
        for c in 0..=r {
            let mut s = cov[r * dim + c];
            for p in 0..c {
                s -= chol[r * dim + p] * chol[c * dim + p];
            }
            if r == c {
                chol[r * dim + r] = s.max(1e-24).sqrt();
            } else {
                chol[r * dim + c] = s / chol[c * dim + c];
            }
        }
    }

    // Romano-Touzi conditional Black-Scholes Monte Carlo: conditional on W,
    // log(S_T / S_0) | W ~ N(-1/2 * I_perp + rho * int sqrt(V) dW - 1/2 * rho^2 * I_tot, (1 - rho^2) * I_tot)!
    let rng = PhiloxRng::new(seed);
    let strikes: Vec<f64> = ks.iter().map(|&k| k.exp()).collect();
    let base_sig = m.xi0.sqrt();
    let cv_deltas: Vec<f64> = ks
        .iter()
        .zip(strikes.iter())
        .map(|(&k_log, &k_str)| {
            black_scholes_delta(1.0, k_str, base_sig, t, 0.0, 0.0, k_log >= 0.0)
        })
        .collect();
    let mut sum_prices = vec![0.0_f64; ks.len()];
    let mut z_vec = vec![0.0_f64; dim];
    let mut g_vec = vec![0.0_f64; dim];
    let rho_perp = (1.0 - m.rho * m.rho).sqrt();

    let drifts: Vec<f64> = (0..=n_steps)
        .map(|j| -0.5 * m.eta * m.eta * ((j as f64) * dt).powf(2.0 * h))
        .collect();

    for pid in 0..n_half_paths {
        let chunks = dim.div_ceil(4);
        for c in 0..chunks {
            let draws = rng.normal4(pid as u64, c as u32);
            for lane in 0..4 {
                if 4 * c + lane < dim {
                    z_vec[4 * c + lane] = draws[lane];
                }
            }
        }
        for sgn in [1.0_f64, -1.0_f64] {
            for r in 0..dim {
                let mut acc = 0.0_f64;
                for c in 0..=r {
                    acc += chol[r * dim + c] * (z_vec[c] * sgn);
                }
                g_vec[r] = acc;
            }
            let mut int_v_left = 0.0_f64;
            let mut int_v_dt = 0.0_f64;
            let mut int_sv_dw = 0.0_f64;
            let mut v_prev = m.xi0;
            for step in 0..n_steps {
                let v_next = m.xi0 * (m.eta * g_vec[step] + drifts[step + 1]).exp();
                let dw = g_vec[n_steps + step];
                int_sv_dw += v_prev.sqrt() * dw;
                int_v_left += v_prev * dt;
                int_v_dt += 0.5 * dt * (v_prev + v_next);
                v_prev = v_next;
            }
            let f_cond = (m.rho * int_sv_dw - 0.5 * m.rho * m.rho * int_v_left).exp();
            let vol_cond = rho_perp * (int_v_dt / t).sqrt();
            let cv_err = f_cond - 1.0;
            for (idx, (&k_log, &k_str)) in ks.iter().zip(strikes.iter()).enumerate() {
                sum_prices[idx] += black76_undiscounted(f_cond, k_str, vol_cond, t, k_log >= 0.0)
                    - cv_deltas[idx] * cv_err;
            }
        }
    }
    let total_paths = (2 * n_half_paths) as f64;
    ks.iter()
        .enumerate()
        .map(|(i, &k_log)| {
            implied_black_vol(
                1.0,
                strikes[i],
                t,
                sum_prices[i] / total_paths,
                k_log >= 0.0,
            )
            .unwrap()
        })
        .collect()
}
