use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure, ZeroCurve};
use ql_math::PhiloxRng;
use ql_math::quadrature::gauss_legendre;
use ql_models::*;
use ql_time::Date;
use ql_vol::black_scholes_price;

/// Probabilists' Gauss-Hermite nodes and weights for $\mathbb{E}_{Z \sim \mathcal{N}(0, 1)}[f(Z)]$
/// via Golub-Welsch tridiagonal eigendecomposition.
fn probabilists_gauss_hermite(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut jacobi = DMatrix::<f64>::zeros(n, n);
    for i in 0..(n - 1) {
        let off = ((i + 1) as f64).sqrt();
        jacobi[(i, i + 1)] = off;
        jacobi[(i + 1, i)] = off;
    }
    let eig = SymmetricEigen::new(jacobi);
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|j| {
            let x = eig.eigenvalues[j];
            let v0 = eig.eigenvectors[(0, j)];
            (x, v0 * v0)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    (nodes, weights)
}

/// Evaluates $\mathbb{E}_{X \sim \mathcal{N}(\mu, \Sigma)}[f(X)]$ on a selected subset of state indices
/// `subset` from `(full_mean, full_cov, full_dim)` via pivoted Cholesky + tensor Gauss-Hermite.
fn subset_gaussian_expectation(
    full_mean: &[f64],
    full_cov: &[f64],
    full_dim: usize,
    subset: &[usize],
    order: usize,
    mut payoff: impl FnMut(&[f64]) -> f64,
) -> f64 {
    let k = subset.len();
    let sub_mean: Vec<f64> = subset.iter().map(|&i| full_mean[i]).collect();
    let mut sub_cov = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..k {
            sub_cov[a * k + b] = full_cov[subset[a] * full_dim + subset[b]];
        }
    }

    // Complete-pivoting Cholesky of sub_cov:
    let mut work = sub_cov;
    let mut perm: Vec<usize> = (0..k).collect();
    let mut l_mat = vec![0.0; k * k];
    let mut rank = 0;
    for c in 0..k {
        let mut best = c;
        let mut best_d = work[perm[c] * k + perm[c]];
        for (p, &r) in perm.iter().enumerate().skip(c) {
            if work[r * k + r] > best_d {
                best_d = work[r * k + r];
                best = p;
            }
        }
        if best_d <= 1e-28 {
            break;
        }
        perm.swap(c, best);
        let piv = perm[c];
        let l_cc = best_d.sqrt();
        l_mat[piv * k + c] = l_cc;
        for &r in &perm[(c + 1)..k] {
            l_mat[r * k + c] = work[r * k + piv] / l_cc;
        }
        for a in (c + 1)..k {
            let ra = perm[a];
            for &rb in &perm[a..k] {
                let v = work[ra * k + rb] - l_mat[ra * k + c] * l_mat[rb * k + c];
                work[ra * k + rb] = v;
                work[rb * k + ra] = v;
            }
        }
        rank = c + 1;
    }

    if rank == 0 {
        return payoff(&sub_mean);
    }

    let (nodes, weights) = probabilists_gauss_hermite(order);
    let total_pts = order.pow(rank as u32);
    let mut state = vec![0.0; k];
    let mut acc = 0.0;

    for idx in 0..total_pts {
        let mut rem = idx;
        let mut w_prod = 1.0;
        state.copy_from_slice(&sub_mean);
        for c in 0..rank {
            let q = rem % order;
            rem /= order;
            let xi = nodes[q];
            w_prod *= weights[q];
            for r in 0..k {
                state[r] += l_mat[r * k + c] * xi;
            }
        }
        acc += w_prod * payoff(&state);
    }
    acc
}

#[test]
fn lgm1f_matches_hull_white_1f_across_positive_zero_and_negative_kappa_and_ad_limits() {
    let curve = ZeroCurve::new(
        Date(0),
        vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0],
        vec![0.025, 0.027, 0.030, 0.033, 0.035, 0.038, 0.040, 0.041],
    );
    let sigma = 0.0115;
    let payment_times = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0];
    let accruals = [0.5; 6];

    for &kappa in &[0.07, 1e-8, 0.0, -1e-8, -0.04] {
        let hw = HullWhite1F { a: kappa, sigma };
        let lgm = IrLgm1fParametrization::from_hull_white_constant(kappa, sigma).unwrap();

        // 1. Conditional bond reconstruction P(t, T; z_t) == P_HW(t, T; r(t, z_t)):
        for &(t, big_t, z_t) in &[
            (0.0, 3.0, 0.0),
            (0.75, 2.5, -0.02),
            (1.5, 5.0, 0.0),
            (2.0, 7.5, 0.035),
        ] {
            let r_t = lgm.short_rate(&curve, t, z_t);
            let p_lgm = lgm.discount_bond(&curve, t, big_t, z_t);
            let p_hw = hw.zcb_price(&curve, t, big_t, r_t);
            assert!(
                (p_lgm - p_hw).abs() < 1e-13,
                "kappa={kappa}, t={t}, T={big_t}, z={z_t}: lgm={p_lgm} vs hw={p_hw}"
            );
        }

        // 2. ZCB call & put options match HullWhite1F:
        for &(strike, is_call) in &[(0.86, true), (0.86, false), (0.91, true), (0.91, false)] {
            let opt_lgm = price_lgm1f_zcb_option(&lgm, &curve, 1.5, 4.5, strike, is_call).unwrap();
            let opt_hw = hw.zcb_call_put(&curve, 1.5, 4.5, strike, is_call);
            assert!(
                (opt_lgm - opt_hw).abs() < 1e-13,
                "ZCB option kappa={kappa}, K={strike}, call={is_call}: lgm={opt_lgm} vs hw={opt_hw}"
            );
        }

        // 3. European swaption Jamshidian matches HullWhite1F across payer/receiver and strikes:
        for &(fixed_rate, is_payer) in
            &[(0.036, true), (0.036, false), (0.045, true), (0.028, false)]
        {
            let swpn_lgm = price_lgm1f_european_swaption(
                &lgm,
                &curve,
                2.0,
                2.0,
                &payment_times,
                &accruals,
                fixed_rate,
                is_payer,
            )
            .unwrap();
            let swpn_hw = hw
                .swaption_jamshidian(&curve, 2.0, &payment_times, &accruals, fixed_rate, is_payer)
                .unwrap();
            assert!(
                (swpn_lgm - swpn_hw).abs() < 1e-12,
                "Swaption kappa={kappa}, K={fixed_rate}, payer={is_payer}: lgm={swpn_lgm} vs hw={swpn_hw}"
            );
        }

        // 4. Coupon-bond option call-put parity & HullWhite1F match (for kappa >= 0):
        let cf_times = [2.5, 3.5, 4.5];
        let cf_amts = [0.04, 0.04, 1.04];
        let cb_strike = 0.99;
        let cb_call = price_lgm1f_coupon_bond_option(
            &lgm, &curve, 1.5, 1.5, &cf_times, &cf_amts, cb_strike, true,
        )
        .unwrap();
        let cb_put = price_lgm1f_coupon_bond_option(
            &lgm, &curve, 1.5, 1.5, &cf_times, &cf_amts, cb_strike, false,
        )
        .unwrap();
        let pv_flows: f64 = cf_times
            .iter()
            .zip(cf_amts.iter())
            .map(|(&ti, &ci)| ci * curve.discount_factor(ti))
            .sum();
        let parity_rhs = pv_flows - cb_strike * curve.discount_factor(1.5);
        assert!(
            ((cb_call - cb_put) - parity_rhs).abs() < 1e-13,
            "CB parity kappa={kappa}"
        );
        if kappa >= 0.0 {
            let hw_flows: Vec<HwBondCashflow<f64>> = cf_times
                .iter()
                .zip(cf_amts.iter())
                .map(|(&ti, &ci)| HwBondCashflow {
                    payment_time: ti,
                    discount: curve.discount_factor(ti),
                    amount: ci,
                })
                .collect();
            let hw_cb = hw
                .forward_coupon_bond_option(
                    1.5,
                    1.5,
                    curve.discount_factor(1.5),
                    &hw_flows,
                    cb_strike,
                    true,
                )
                .unwrap();
            assert!((cb_call - hw_cb).abs() < 1e-13);
        }
    }

    // 5. Direct (h_knots, alpha_values) parameterization:
    let knots = vec![1.0, 2.5, 5.0];
    let alphas = vec![0.009, 0.011, 0.013, 0.012];
    let lgm_h =
        IrLgm1fParametrization::from_h_knots(knots.clone(), knots.clone(), alphas.clone()).unwrap();
    let lgm_zero_k =
        IrLgm1fParametrization::from_lgm_piecewise(knots, vec![0.0; 4], alphas).unwrap();
    for &t in &[0.4, 1.0, 1.8, 2.5, 4.2, 6.5] {
        assert!((lgm_h.h(t) - lgm_zero_k.h(t)).abs() < 1e-15);
        assert!((lgm_h.zeta(t) - lgm_zero_k.zeta(t)).abs() < 1e-15);
    }

    // 6. Smooth Dual / Dual2 / TapeVar derivatives across kappa = 0 and alpha -> 0:
    fn eval_swpn<T: Real>(kappa: T, sig: T, pay: &[f64], acc: &[f64]) -> T {
        let c = FlatForwardCurve::new(Date(0), T::from_f64(0.035));
        let m = IrLgm1fParametrization::from_hull_white_piecewise(
            vec![1.0, 2.0],
            vec![kappa, kappa * T::from_f64(0.5), -kappa],
            vec![sig, sig * T::from_f64(1.1), sig * T::from_f64(0.9)],
        )
        .unwrap();
        price_lgm1f_european_swaption(&m, &c, 2.0, 2.0, pay, acc, T::from_f64(0.036), true).unwrap()
    }

    for &k0 in &[0.0, 5e-8, -5e-8] {
        let s0 = 0.011;
        let eps = 1e-5;
        let fd_k = (eval_swpn(k0 + eps, s0, &payment_times, &accruals)
            - eval_swpn(k0 - eps, s0, &payment_times, &accruals))
            / (2.0 * eps);
        let fd_s = (eval_swpn(k0, s0 + eps, &payment_times, &accruals)
            - eval_swpn(k0, s0 - eps, &payment_times, &accruals))
            / (2.0 * eps);
        let fd_kk = (eval_swpn(k0 + eps, s0, &payment_times, &accruals)
            - 2.0 * eval_swpn(k0, s0, &payment_times, &accruals)
            + eval_swpn(k0 - eps, s0, &payment_times, &accruals))
            / (eps * eps);
        let fd_ks = (eval_swpn(k0 + eps, s0 + eps, &payment_times, &accruals)
            - eval_swpn(k0 + eps, s0 - eps, &payment_times, &accruals)
            - eval_swpn(k0 - eps, s0 + eps, &payment_times, &accruals)
            + eval_swpn(k0 - eps, s0 - eps, &payment_times, &accruals))
            / (4.0 * eps * eps);

        let d1 = eval_swpn(
            Dual::<2>::variable(k0, 0),
            Dual::<2>::variable(s0, 1),
            &payment_times,
            &accruals,
        );
        assert!(
            (d1.d[0] - fd_k).abs() < 1e-8,
            "Dual dk at k0={k0}: {} vs {fd_k}",
            d1.d[0]
        );
        assert!(
            (d1.d[1] - fd_s).abs() < 1e-8,
            "Dual ds at k0={k0}: {} vs {fd_s}",
            d1.d[1]
        );

        let d2 = eval_swpn(
            Dual2::<2>::variable(k0, 0),
            Dual2::<2>::variable(s0, 1),
            &payment_times,
            &accruals,
        );
        assert!((d2.d1[0] - fd_k).abs() < 1e-8);
        assert!(
            (d2.d2[0][0] - fd_kk).abs() < 1e-5,
            "Dual2 dkk at k0={k0}: {} vs {fd_kk}",
            d2.d2[0][0]
        );
        assert!(
            (d2.d2[0][1] - fd_ks).abs() < 1e-5,
            "Dual2 dks at k0={k0}: {} vs {fd_ks}",
            d2.d2[0][1]
        );

        let guard = TapeScope::guard_with_hessian();
        let [kv, sv] = TapeScope::with_active(|t| [t.input(k0), t.input(s0)]);
        let out = {
            let c = FlatForwardCurve::new(Date(0), ql_ad::TapeVar::from_f64(0.035));
            let m = IrLgm1fParametrization::from_hull_white_piecewise(
                vec![1.0, 2.0],
                vec![kv, kv * 0.5, -kv],
                vec![sv, sv * 1.1, sv * 0.9],
            )
            .unwrap();
            price_lgm1f_european_swaption(
                &m,
                &c,
                2.0,
                2.0,
                &payment_times,
                &accruals,
                ql_ad::TapeVar::from_f64(0.036),
                true,
            )
            .unwrap()
        };
        let mut tape = guard.stop().unwrap();
        let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[kv, sv]);
        assert!((grad[0] - d2.d1[0]).abs() < 1e-12);
        assert!((grad[1] - d2.d1[1]).abs() < 1e-12);
        assert!((hess[0][0] - d2.d2[0][0]).abs() < 1e-10);
        assert!((hess[0][1] - d2.d2[0][1]).abs() < 1e-10);
        tape.clear();
    }

    // Right-hand ATM vega limit at alpha = 0 (dyadic discounts ensure exact F == K):
    let dyadic_c = DiscountCurve::new(
        Date(0),
        vec![1.0, 3.0],
        vec![
            Dual::<1>::from_f64(0.9375),
            Dual::<1>::from_f64(0.9375 * 0.875),
        ],
    );
    let lgm_zero_alpha =
        IrLgm1fParametrization::from_lgm_constant(Dual::from_f64(0.04), Dual::variable(0.0, 0))
            .unwrap();
    let atm_strike = Dual::<1>::from_f64(0.875);
    let atm_zcb_zero_vol =
        price_lgm1f_zcb_option(&lgm_zero_alpha, &dyadic_c, 1.0, 3.0, atm_strike, true).unwrap();
    let expected_right_vega = dyadic_c.discount_factor(3.0).val()
        * (lgm_zero_alpha.h(3.0).val() - lgm_zero_alpha.h(1.0).val())
        / std::f64::consts::TAU.sqrt();
    assert!(
        (atm_zcb_zero_vol.d[0] - expected_right_vega).abs() < 1e-14,
        "got {} vs {expected_right_vega}",
        atm_zcb_zero_vol.d[0]
    );
}

#[test]
fn cam_numeraire_deflated_martingale_suite_single_step_five_step_and_simulation() {
    let dom_curve = DiscountCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 7.0],
        vec![0.985, 0.968, 0.931, 0.892, 0.815, 0.742],
    );
    let for_curve = DiscountCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 7.0],
        vec![0.991, 0.980, 0.955, 0.928, 0.871, 0.816],
    );
    let inf_dom_curve = ZeroCurve::new(Date(0), vec![1.0, 3.0, 6.0], vec![0.021, 0.023, 0.024]);
    let inf_for_curve = ZeroCurve::new(Date(0), vec![1.0, 3.0, 6.0], vec![0.017, 0.019, 0.020]);
    let cr_dom_surv = ZeroCurve::new(Date(0), vec![1.0, 3.0, 6.0], vec![0.012, 0.015, 0.018]);
    let cr_for_surv = ZeroCurve::new(Date(0), vec![1.0, 3.0, 6.0], vec![0.020, 0.024, 0.027]);

    let ir_dom = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 2.2],
        vec![0.03, 0.05, 0.04],
        vec![0.009, 0.011, 0.010],
    )
    .unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_piecewise(
        vec![0.8, 1.9],
        vec![0.02, -0.01, 0.03],
        vec![0.008, 0.010, 0.009],
    )
    .unwrap();
    let fx_eur = FxBsComponent::piecewise(1.12, vec![0.9, 2.0], vec![0.11, 0.13, 0.12]).unwrap();

    let inf_dom = InfDkComponent::from_lgm_piecewise(
        0,
        100.0,
        vec![1.2],
        vec![0.04, 0.03],
        vec![0.007, 0.008],
    )
    .unwrap();
    let inf_for = InfDkComponent::from_hull_white_constant(1, 105.0, 0.03, 0.0065).unwrap();

    let cr_dom = CrLgm1fComponent::from_hull_white_constant(0, 0.08, 0.009).unwrap();
    let cr_for =
        CrLgm1fComponent::from_lgm_piecewise(1, vec![1.5], vec![0.06, 0.05], vec![0.011, 0.010])
            .unwrap();

    let eq_dom = EqBsComponent::piecewise(
        0,
        4200.0,
        DividendYieldSpec::Flat(0.018),
        vec![1.0, 2.0],
        vec![0.18, 0.21, 0.19],
    )
    .unwrap();
    let eq_for = EqBsComponent::piecewise(
        1,
        3500.0,
        DividendYieldSpec::Zero(ZeroCurve::new(
            Date(0),
            vec![1.0, 3.0, 6.0],
            vec![0.022, 0.025, 0.026],
        )),
        vec![1.1],
        vec![0.20, 0.22],
    )
    .unwrap();

    let com_dom =
        ComSchwartzComponent::piecewise(0, 0.35, vec![1.0, 2.0], vec![0.24, 0.27, 0.25]).unwrap();
    let com_for = ComSchwartzComponent::constant(1, 0.25, 0.22).unwrap();

    // Strictly PD 11x11 factor correlation matrix generated from normalized factor loadings:
    let loadings: [[f64; 4]; 11] = [
        [0.85, 0.20, 0.10, 0.05],   // ir_dom
        [0.55, 0.60, 0.15, -0.10],  // ir_for
        [-0.35, 0.50, 0.45, 0.20],  // fx_eur
        [0.30, 0.15, 0.55, -0.25],  // inf_dom
        [0.20, 0.45, 0.40, 0.30],   // inf_for
        [-0.25, -0.15, 0.35, 0.60], // cr_dom
        [-0.20, -0.30, 0.25, 0.55], // cr_for
        [0.40, -0.30, 0.50, -0.35], // eq_dom
        [0.30, 0.35, -0.45, 0.40],  // eq_for
        [0.25, -0.40, 0.30, 0.35],  // com_dom
        [0.15, 0.25, 0.35, -0.45],  // com_for
    ];
    let corr: Vec<Vec<f64>> = (0..11)
        .map(|i| {
            (0..11)
                .map(|j| {
                    if i == j {
                        1.0
                    } else {
                        let dot: f64 = (0..4).map(|f| loadings[i][f] * loadings[j][f]).sum();
                        dot * 0.8
                    }
                })
                .collect()
        })
        .collect();

    let cam = CrossAssetModel::try_new(
        vec![ir_dom, ir_for],
        vec![fx_eur],
        vec![inf_dom, inf_for],
        vec![cr_dom, cr_for],
        vec![eq_dom, eq_for],
        vec![com_dom, com_for],
        corr,
    )
    .unwrap();

    let curves: [&dyn YieldTermStructure<f64>; 2] = [&dom_curve, &for_curve];
    let t = 2.5;
    let big_t = 5.0;

    let prop_1 = CrossAssetStepPropagator::new(&cam, &curves, &[0.0, t]).unwrap();
    let prop_5 =
        CrossAssetStepPropagator::new(&cam, &curves, &[0.0, 0.35, 0.85, 1.35, 1.95, t]).unwrap();

    let (mean_1, cov_1) = prop_1.terminal_mean_and_covariance();
    let (mean_5, cov_5) = prop_5.terminal_mean_and_covariance();
    let dim = cam.state_dim();
    for i in 0..dim {
        assert!(
            (mean_1[i] - mean_5[i]).abs() < 1e-13,
            "5-step vs 1-step mean mismatch at state {i}: {} vs {}",
            mean_1[i],
            mean_5[i]
        );
        for j in 0..dim {
            assert!(
                (cov_1[i * dim + j] - cov_5[i * dim + j]).abs() < 1e-13,
                "5-step vs 1-step cov mismatch at ({i}, {j})"
            );
        }
    }

    // Verify all martingale identities on BOTH 1-step AND 5-step propagated distributions:
    for (label, mean, cov) in [("1-step", &mean_1, &cov_1), ("5-step", &mean_5, &cov_5)] {
        // 1. Domestic bond E[P_0(t, T) / N_0(t)] = P_0(0, T) and E[1 / N_0(t)] = P_0(0, t):
        let exp_dom_bond =
            subset_gaussian_expectation(mean, cov, dim, &[cam.ir_state_idx(0)], 10, |s| {
                let z0 = s[0];
                cam.ir[0].discount_bond(&dom_curve, t, big_t, z0)
                    / cam.ir[0].numeraire(&dom_curve, t, z0)
            });
        assert!(
            (exp_dom_bond - dom_curve.discount_factor(big_t)).abs() < 1e-13,
            "{label} dom bond martingale: {exp_dom_bond} vs {}",
            dom_curve.discount_factor(big_t)
        );

        let exp_inv_num =
            subset_gaussian_expectation(mean, cov, dim, &[cam.ir_state_idx(0)], 10, |s| {
                1.0 / cam.ir[0].numeraire(&dom_curve, t, s[0])
            });
        assert!((exp_inv_num - dom_curve.discount_factor(t)).abs() < 1e-13);

        // 2. Foreign bond E[S_FX(t) P_1(t, T) / N_0(t)] = S_FX(0) P_1(0, T):
        let target_for_bond = cam.fx[0].spot0() * for_curve.discount_factor(big_t);
        let exp_for_bond = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[
                cam.ir_state_idx(0),
                cam.ir_state_idx(1),
                cam.fx_state_idx(0),
            ],
            9,
            |s| {
                let (z0, z1, x1) = (s[0], s[1], s[2]);
                let s_fx = x1.exp();
                let p1 = cam.ir[1].discount_bond(&for_curve, t, big_t, z1);
                let n0 = cam.ir[0].numeraire(&dom_curve, t, z0);
                s_fx * p1 / n0
            },
        );
        assert!(
            (exp_for_bond - target_for_bond).abs() < 1e-13,
            "{label} for bond martingale: {exp_for_bond} vs {target_for_bond}"
        );

        // 3. FX forward E[S_FX(t) / N_0(t)] = S_FX(0) P_1(0, t):
        let target_fx_fwd = cam.fx[0].spot0() * for_curve.discount_factor(t);
        let exp_fx_fwd = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[cam.ir_state_idx(0), cam.fx_state_idx(0)],
            10,
            |s| s[1].exp() / cam.ir[0].numeraire(&dom_curve, t, s[0]),
        );
        assert!(
            (exp_fx_fwd - target_fx_fwd).abs() < 1e-13,
            "{label} FX forward martingale: {exp_fx_fwd} vs {target_fx_fwd}"
        );

        // 4. Domestic & foreign-currency equity martingales:
        let target_eq_dom = cam.eq[0].spot0() * cam.eq[0].dividend_discount(t);
        let exp_eq_dom = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[cam.ir_state_idx(0), cam.eq_state_idx(0)],
            10,
            |s| s[1].exp() / cam.ir[0].numeraire(&dom_curve, t, s[0]),
        );
        assert!(
            (exp_eq_dom - target_eq_dom).abs() < 1e-11 * target_eq_dom,
            "{label} dom equity martingale: {exp_eq_dom} vs {target_eq_dom}"
        );

        let target_eq_for = cam.fx[0].spot0() * cam.eq[1].spot0() * cam.eq[1].dividend_discount(t);
        let exp_eq_for = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[
                cam.ir_state_idx(0),
                cam.fx_state_idx(0),
                cam.eq_state_idx(1),
            ],
            9,
            |s| (s[1].exp() * s[2].exp()) / cam.ir[0].numeraire(&dom_curve, t, s[0]),
        );
        assert!(
            (exp_eq_for - target_eq_for).abs() < 1e-11 * target_eq_for,
            "{label} foreign quanto equity martingale: {exp_eq_for} vs {target_eq_for}"
        );

        // 5. Domestic & foreign Dodgson-Kainth CPI bond martingales E[S_FX(t) P_I(t, T) / N_0(t)]:
        let (iz0, iy0) = cam.inf_state_indices(0);
        let target_inf_dom =
            dom_curve.discount_factor(big_t) / inf_dom_curve.discount_factor(big_t);
        let exp_inf_dom =
            subset_gaussian_expectation(mean, cov, dim, &[cam.ir_state_idx(0), iz0, iy0], 8, |s| {
                let pi = cam
                    .inf_dk_cpi_zero_bond(0, &dom_curve, &inf_dom_curve, t, big_t, s[1], s[2], s[0])
                    .unwrap();
                pi / cam.ir[0].numeraire(&dom_curve, t, s[0])
            });
        assert!(
            (exp_inf_dom - target_inf_dom).abs() < 1e-12,
            "{label} dom CPI bond martingale: {exp_inf_dom} vs {target_inf_dom}"
        );

        let (iz1, iy1) = cam.inf_state_indices(1);
        let target_inf_for = cam.fx[0].spot0() * for_curve.discount_factor(big_t)
            / inf_for_curve.discount_factor(big_t);
        let exp_inf_for = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[
                cam.ir_state_idx(0),
                cam.ir_state_idx(1),
                cam.fx_state_idx(0),
                iz1,
                iy1,
            ],
            6,
            |s| {
                let pi = cam
                    .inf_dk_cpi_zero_bond(1, &for_curve, &inf_for_curve, t, big_t, s[3], s[4], s[1])
                    .unwrap();
                (s[2].exp() * pi) / cam.ir[0].numeraire(&dom_curve, t, s[0])
            },
        );
        assert!(
            (exp_inf_for - target_inf_for).abs() < 1e-12,
            "{label} for CPI bond martingale: {exp_inf_for} vs {target_inf_for}"
        );

        // 6. Domestic & foreign LGM1F credit defaultable zero-bond martingales:
        let (cz0, cy0) = cam.cr_state_indices(0);
        let target_cr_dom = dom_curve.discount_factor(big_t) * cr_dom_surv.discount_factor(big_t);
        let exp_cr_dom =
            subset_gaussian_expectation(mean, cov, dim, &[cam.ir_state_idx(0), cz0, cy0], 8, |s| {
                let p_def = cam
                    .cr_lgm1f_defaultable_zero_bond(
                        0,
                        &dom_curve,
                        &cr_dom_surv,
                        t,
                        big_t,
                        s[1],
                        s[2],
                        s[0],
                    )
                    .unwrap();
                p_def / cam.ir[0].numeraire(&dom_curve, t, s[0])
            });
        assert!(
            (exp_cr_dom - target_cr_dom).abs() < 1e-12,
            "{label} dom credit bond martingale: {exp_cr_dom} vs {target_cr_dom}"
        );

        let (cz1, cy1) = cam.cr_state_indices(1);
        let target_cr_for = cam.fx[0].spot0()
            * for_curve.discount_factor(big_t)
            * cr_for_surv.discount_factor(big_t);
        let exp_cr_for = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[
                cam.ir_state_idx(0),
                cam.ir_state_idx(1),
                cam.fx_state_idx(0),
                cz1,
                cy1,
            ],
            6,
            |s| {
                let p_def = cam
                    .cr_lgm1f_defaultable_zero_bond(
                        1,
                        &for_curve,
                        &cr_for_surv,
                        t,
                        big_t,
                        s[3],
                        s[4],
                        s[1],
                    )
                    .unwrap();
                (s[2].exp() * p_def) / cam.ir[0].numeraire(&dom_curve, t, s[0])
            },
        );
        assert!(
            (exp_cr_for - target_cr_for).abs() < 1e-12,
            "{label} for credit bond martingale: {exp_cr_for} vs {target_cr_for}"
        );

        // 7. Domestic & foreign Schwartz 1F commodity forward martingales:
        let f0_com_dom = 78.5;
        let target_com_dom = dom_curve.discount_factor(big_t) * f0_com_dom;
        let exp_com_dom = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[cam.ir_state_idx(0), cam.com_state_idx(0)],
            9,
            |s| {
                let p0 = cam.ir[0].discount_bond(&dom_curve, t, big_t, s[0]);
                let f_com = cam
                    .commodity_forward_price(0, f0_com_dom, t, big_t, s[1])
                    .unwrap();
                (p0 * f_com) / cam.ir[0].numeraire(&dom_curve, t, s[0])
            },
        );
        assert!(
            (exp_com_dom - target_com_dom).abs() < 1e-12 * f0_com_dom,
            "{label} dom commodity forward martingale: {exp_com_dom} vs {target_com_dom}"
        );

        let f0_com_for = 64.0;
        let target_com_for = cam.fx[0].spot0() * for_curve.discount_factor(big_t) * f0_com_for;
        let exp_com_for = subset_gaussian_expectation(
            mean,
            cov,
            dim,
            &[
                cam.ir_state_idx(0),
                cam.ir_state_idx(1),
                cam.fx_state_idx(0),
                cam.com_state_idx(1),
            ],
            7,
            |s| {
                let p1 = cam.ir[1].discount_bond(&for_curve, t, big_t, s[1]);
                let f_com = cam
                    .commodity_forward_price(1, f0_com_for, t, big_t, s[3])
                    .unwrap();
                (s[2].exp() * p1 * f_com) / cam.ir[0].numeraire(&dom_curve, t, s[0])
            },
        );
        assert!(
            (exp_com_for - target_com_for).abs() < 1e-12 * f0_com_for,
            "{label} for commodity forward martingale: {exp_com_for} vs {target_com_for}"
        );
    }

    // Direct 5-step Monte Carlo path simulation verification using CrossAssetStepPropagator::propagate_terminal:
    let rng = PhiloxRng::new(0x00C0_FFEE_2026);
    let n_pairs = 4_000_u64;
    let total_draws = prop_5.num_steps() * dim;
    let mut flat_pos = vec![0.0; total_draws];
    let mut flat_neg = vec![0.0; total_draws];
    let mut mc_for_bond_sum = 0.0;
    let mut mc_for_bond_sq = 0.0;

    for path_id in 0..n_pairs {
        let mut offset = 0;
        let mut block = 0_u32;
        while offset < total_draws {
            let n4 = rng.normal4(path_id, block);
            block += 1;
            for &z in &n4 {
                if offset < total_draws {
                    flat_pos[offset] = z;
                    flat_neg[offset] = -z;
                    offset += 1;
                }
            }
        }
        let st_pos = prop_5.propagate_terminal(&flat_pos).unwrap();
        let st_neg = prop_5.propagate_terminal(&flat_neg).unwrap();
        let eval_fb = |st: &[f64]| {
            let z0 = st[cam.ir_state_idx(0)];
            let z1 = st[cam.ir_state_idx(1)];
            let x1 = st[cam.fx_state_idx(0)];
            x1.exp() * cam.ir[1].discount_bond(&for_curve, t, big_t, z1)
                / cam.ir[0].numeraire(&dom_curve, t, z0)
        };
        let pair_avg = 0.5 * (eval_fb(&st_pos) + eval_fb(&st_neg));
        mc_for_bond_sum += pair_avg;
        mc_for_bond_sq += pair_avg * pair_avg;
    }
    let mc_mean = mc_for_bond_sum / (n_pairs as f64);
    let mc_var = (mc_for_bond_sq / (n_pairs as f64) - mc_mean * mc_mean).max(0.0);
    let mc_se = (mc_var / (n_pairs as f64)).sqrt();
    let exact_fb = cam.fx[0].spot0() * for_curve.discount_factor(big_t);
    assert!(
        (mc_mean - exact_fb).abs() < 3.5 * mc_se,
        "5-step antithetic MC foreign bond: mean={mc_mean}, exact={exact_fb}, se={mc_se}"
    );
    // Also verify standalone credit survival reconstruction:
    let standalone_s = cam.cr[0]
        .try_conditional_survival_probability(&cr_dom_surv, t, big_t, 0.01)
        .unwrap();
    assert!(standalone_s > 0.0 && standalone_s < 1.0);
}

#[test]
fn analytic_cc_lgm_fx_option_engine_matches_3d_quadrature_and_garman_kohlhagen() {
    let dom_curve = ZeroCurve::new(
        Date(0),
        vec![0.5, 1.5, 3.0, 5.0],
        vec![0.032, 0.035, 0.038, 0.040],
    );
    let for_curve = ZeroCurve::new(
        Date(0),
        vec![0.5, 1.5, 3.0, 5.0],
        vec![0.018, 0.021, 0.024, 0.026],
    );

    let ir_dom = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![0.7, 1.8],
        vec![0.03, 0.05, 0.04],
        vec![0.010, 0.012, 0.011],
    )
    .unwrap();
    let ir_for = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.1, 2.2],
        vec![0.02, 0.04, 0.03],
        vec![0.009, 0.011, 0.010],
    )
    .unwrap();
    let fx = FxBsComponent::piecewise(1.15, vec![0.9, 1.9], vec![0.11, 0.135, 0.125]).unwrap();

    let (rho_01, rho_0x, rho_1x) = (0.42, -0.33, 0.28);
    let corr = vec![
        vec![1.0, rho_01, rho_0x],
        vec![rho_01, 1.0, rho_1x],
        vec![rho_0x, rho_1x, 1.0],
    ];
    let cam = CrossAssetModel::try_ir_fx(vec![ir_dom, ir_for], vec![fx], corr).unwrap();
    let engine = AnalyticCcLgmFxOptionEngine::from_cam(&cam, 0).unwrap();

    let expiry = 2.5;
    let curves: [&dyn YieldTermStructure<f64>; 2] = [&dom_curve, &for_curve];
    let prop = CrossAssetStepPropagator::new(&cam, &curves, &[0.0, expiry]).unwrap();
    let step = prop.step(0);
    let x0 = prop.initial_state();

    // Rotate 3D standard normal coordinates so coordinate 0 aligns with log-FX diffusion row u_x,
    // placing the call/put payoff kink on a single coordinate hyperplane eta_0 = eta_star:
    let mut m0 = [0.0; 3];
    for r in 0..3 {
        m0[r] = step.drift[r]
            + (0..3)
                .map(|c| step.a_matrix[r * 3 + c] * x0[c])
                .sum::<f64>();
    }
    let ux = [
        step.diffusion_sqrt[2 * 3],
        step.diffusion_sqrt[2 * 3 + 1],
        step.diffusion_sqrt[2 * 3 + 2],
    ];
    let norm_ux = (ux[0] * ux[0] + ux[1] * ux[1] + ux[2] * ux[2]).sqrt();
    let e0 = [ux[0] / norm_ux, ux[1] / norm_ux, ux[2] / norm_ux];
    let seed = if e0[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let dot0 = seed[0] * e0[0] + seed[1] * e0[1] + seed[2] * e0[2];
    let mut e1 = [
        seed[0] - dot0 * e0[0],
        seed[1] - dot0 * e0[1],
        seed[2] - dot0 * e0[2],
    ];
    let n1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    e1 = [e1[0] / n1, e1[1] / n1, e1[2] / n1];
    let e2 = [
        e0[1] * e1[2] - e0[2] * e1[1],
        e0[2] * e1[0] - e0[0] * e1[2],
        e0[0] * e1[1] - e0[1] * e1[0],
    ];
    // q_cols[:, j] = e_j
    let q_mat = [
        [e0[0], e1[0], e2[0]],
        [e0[1], e1[1], e2[1]],
        [e0[2], e1[2], e2[2]],
    ];

    let (gh_nodes, gh_weights) = probabilists_gauss_hermite(12);
    let gl = gauss_legendre(32);

    for &(strike, is_call) in &[(1.05, true), (1.18, true), (1.30, true), (1.20, false)] {
        let analytic_pv = engine
            .price(&dom_curve, &for_curve, expiry, strike, is_call)
            .unwrap();

        let eta_star = (strike.ln() - m0[2]) / norm_ux;
        let (a_int, b_int) = if is_call {
            (eta_star, (eta_star + 13.0).max(13.0))
        } else {
            ((eta_star - 13.0).min(-13.0), eta_star)
        };
        let mid = 0.5 * (a_int + b_int);
        let half = 0.5 * (b_int - a_int);

        let mut quad_pv = 0.0;
        for (&gx, &gw) in gl.nodes().iter().zip(gl.weights().iter()) {
            let eta0 = mid + half * gx;
            let w0 = half * gw * eta0.norm_pdf();
            for (&eta1, &w1) in gh_nodes.iter().zip(gh_weights.iter()) {
                for (&eta2, &w2) in gh_nodes.iter().zip(gh_weights.iter()) {
                    let xi = [
                        q_mat[0][0] * eta0 + q_mat[0][1] * eta1 + q_mat[0][2] * eta2,
                        q_mat[1][0] * eta0 + q_mat[1][1] * eta1 + q_mat[1][2] * eta2,
                        q_mat[2][0] * eta0 + q_mat[2][1] * eta1 + q_mat[2][2] * eta2,
                    ];
                    let st = step.advance_vec(x0, &xi);
                    let z0 = st[0];
                    let s_fx = st[2].exp();
                    let payoff = if is_call {
                        (s_fx - strike).max(0.0)
                    } else {
                        (strike - s_fx).max(0.0)
                    };
                    let n0 = cam.ir[0].numeraire(&dom_curve, expiry, z0);
                    quad_pv += w0 * w1 * w2 * (payoff / n0);
                }
            }
        }

        assert!(
            (analytic_pv - quad_pv).abs() < 1e-12,
            "CC-LGM FX option K={strike}, call={is_call}: analytic={analytic_pv} vs 3D quad={quad_pv}"
        );
    }

    // Reduction to Garman-Kohlhagen when alpha_0 = alpha_i = 0:
    let r_d = 0.035;
    let r_f = 0.018;
    let flat_dom = FlatForwardCurve::new(Date(0), r_d);
    let flat_for = FlatForwardCurve::new(Date(0), r_f);
    let zero_dom = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
    let zero_for = IrLgm1fParametrization::from_lgm_constant(0.02, 0.0).unwrap();
    let const_fx = FxBsComponent::constant(1.12, 0.14).unwrap();
    let gk_engine =
        AnalyticCcLgmFxOptionEngine::try_new(&zero_dom, &zero_for, &const_fx, 0.3, -0.2, 0.25)
            .unwrap();
    for &(strike, is_call) in &[(1.08, true), (1.16, false)] {
        let cc_pv = gk_engine
            .price(&flat_dom, &flat_for, 2.0, strike, is_call)
            .unwrap();
        let gk_pv = black_scholes_price(1.12, strike, 0.14, 2.0, r_d, r_f, is_call);
        assert!(
            (cc_pv - gk_pv).abs() < 1e-14,
            "Garman-Kohlhagen limit mismatch: {cc_pv} vs {gk_pv}"
        );
    }

    // Reject indefinite 3x3 correlation matrix cleanly:
    let bad_corr = vec![
        vec![1.0, 0.9, 0.9],
        vec![0.9, 1.0, -0.9],
        vec![0.9, -0.9, 1.0],
    ];
    assert_eq!(
        CrossAssetModel::try_ir_fx(vec![zero_dom, zero_for], vec![const_fx], bad_corr),
        Err(CrossAssetError::NonPsdCorrelation)
    );
}

#[test]
fn sequential_cam_swaption_and_fx_calibration_repricing_arbitrage_and_ad_sensitivities() {
    let dom_quotes = [0.0085_f64, 0.0092, 0.0098];
    let for_quotes = [0.0075_f64, 0.0082, 0.0088];
    let fx_mkt_vols = [0.115_f64, 0.122, 0.128];
    let rhos = [0.35_f64, -0.25, 0.20]; // [rho_dom_for, rho_dom_fx, rho_for_fx]

    // End-to-end generic pipeline: swaption bootstrap (dom + for) -> FX strip bootstrap -> exotic forward-start FX option PV!
    fn pipeline<T: Real>(p: &[T; 9]) -> Result<(T, [T; 3]), CrossAssetError> {
        let dom_curve = FlatForwardCurve::new(Date(0), T::from_f64(0.034));
        let for_curve = FlatForwardCurve::new(Date(0), T::from_f64(0.021));

        let swpn_dom = vec![
            LgmSwaptionQuote::atm_normal_vol(1.0, vec![2.0, 3.0, 4.0], vec![1.0; 3], p[0]),
            LgmSwaptionQuote::atm_normal_vol(2.0, vec![3.0, 4.0], vec![1.0; 2], p[1]),
            LgmSwaptionQuote::atm_normal_vol(3.0, vec![4.0, 5.0], vec![1.0; 2], p[2]),
        ];
        let swpn_for = vec![
            LgmSwaptionQuote::atm_normal_vol(1.0, vec![2.0, 3.0, 4.0], vec![1.0; 3], p[3]),
            LgmSwaptionQuote::atm_normal_vol(2.0, vec![3.0, 4.0], vec![1.0; 2], p[4]),
            LgmSwaptionQuote::atm_normal_vol(3.0, vec![4.0, 5.0], vec![1.0; 2], p[5]),
        ];

        let ir_dom =
            calibrate_cam_ir_lgm1f_swaptions(&dom_curve, &[], &[T::from_f64(0.03)], &swpn_dom)?;
        let ir_for =
            calibrate_cam_ir_lgm1f_swaptions(&for_curve, &[], &[T::from_f64(0.02)], &swpn_for)?;

        let fx_quotes = vec![
            FxOptionQuote::new(1.0, p[6]),
            FxOptionQuote::new(2.0, p[7]),
            FxOptionQuote::new(3.0, p[8]),
        ];
        let fx = calibrate_cam_fx_vols(
            T::from_f64(1.10),
            &ir_dom,
            &ir_for,
            T::from_f64(0.35),
            T::from_f64(-0.25),
            T::from_f64(0.20),
            &fx_quotes,
        )?;

        let engine = AnalyticCcLgmFxOptionEngine::try_new(
            &ir_dom,
            &ir_for,
            &fx,
            T::from_f64(0.35),
            T::from_f64(-0.25),
            T::from_f64(0.20),
        )?;
        // Evaluate off-pillar 2.5Y FX call PV (sensitive to all calibrated strips):
        let pv_2y5 = engine.price(&dom_curve, &for_curve, 2.5, T::from_f64(1.14), true)?;
        let strips = [fx.vols()[0], fx.vols()[1], fx.vols()[2]];
        Ok((pv_2y5, strips))
    }

    // 1. Verify exact repricing of ALL swaption quotes AND ALL FX option quotes to < 1e-13:
    let dom_curve_f64 = FlatForwardCurve::new(Date(0), 0.034);
    let for_curve_f64 = FlatForwardCurve::new(Date(0), 0.021);
    let swpn_dom_q = vec![
        LgmSwaptionQuote::atm_normal_vol(1.0, vec![2.0, 3.0, 4.0], vec![1.0; 3], dom_quotes[0]),
        LgmSwaptionQuote::atm_normal_vol(2.0, vec![3.0, 4.0], vec![1.0; 2], dom_quotes[1]),
        LgmSwaptionQuote::atm_normal_vol(3.0, vec![4.0, 5.0], vec![1.0; 2], dom_quotes[2]),
    ];
    let ir_dom_cal =
        calibrate_cam_ir_lgm1f_swaptions(&dom_curve_f64, &[], &[0.03], &swpn_dom_q).unwrap();
    for q in &swpn_dom_q {
        let p_s = dom_curve_f64.discount_factor(q.swap_start);
        let p_e = dom_curve_f64.discount_factor(*q.payment_times.last().unwrap());
        let ann: f64 = q
            .payment_times
            .iter()
            .zip(q.accruals.iter())
            .map(|(&t, &tau)| tau * dom_curve_f64.discount_factor(t))
            .sum();
        let par = (p_s - p_e) / ann;
        let SwaptionQuoteKind::NormalVol(vn) = q.quote else {
            unreachable!()
        };
        let mkt_pv = ann * ql_vol::bachelier_price(par, par, vn, q.expiry, 1.0, true);
        let mdl_pv = price_lgm1f_european_swaption(
            &ir_dom_cal,
            &dom_curve_f64,
            q.expiry,
            q.swap_start,
            &q.payment_times,
            &q.accruals,
            par,
            true,
        )
        .unwrap();
        assert!(
            (mdl_pv - mkt_pv).abs() < 1e-13,
            "swaption repricing at T={}: mdl={mdl_pv} vs mkt={mkt_pv}",
            q.expiry
        );
    }

    // Also verify Black76 swaption calibration repricing:
    let swpn_black_q = vec![
        LgmSwaptionQuote::atm_black_vol(1.0, vec![2.0, 3.0], vec![1.0; 2], 0.24),
        LgmSwaptionQuote::atm_black_vol(2.0, vec![3.0, 4.0], vec![1.0; 2], 0.26),
    ];
    let ir_black_cal =
        calibrate_cam_ir_lgm1f_swaptions(&for_curve_f64, &[], &[0.02], &swpn_black_q).unwrap();
    for q in &swpn_black_q {
        let p_s = for_curve_f64.discount_factor(q.swap_start);
        let p_e = for_curve_f64.discount_factor(*q.payment_times.last().unwrap());
        let ann: f64 = q
            .payment_times
            .iter()
            .map(|&t| for_curve_f64.discount_factor(t))
            .sum();
        let par = (p_s - p_e) / ann;
        let SwaptionQuoteKind::BlackVol(vb) = q.quote else {
            unreachable!()
        };
        let mkt_pv = ann * ql_vol::black76_undiscounted(par, par, vb, q.expiry, true);
        let mdl_pv = price_lgm1f_european_swaption(
            &ir_black_cal,
            &for_curve_f64,
            q.expiry,
            q.swap_start,
            &q.payment_times,
            &q.accruals,
            par,
            true,
        )
        .unwrap();
        assert!((mdl_pv - mkt_pv).abs() < 1e-13);
    }

    let swpn_for_q = vec![
        LgmSwaptionQuote::atm_normal_vol(1.0, vec![2.0, 3.0, 4.0], vec![1.0; 3], for_quotes[0]),
        LgmSwaptionQuote::atm_normal_vol(2.0, vec![3.0, 4.0], vec![1.0; 2], for_quotes[1]),
        LgmSwaptionQuote::atm_normal_vol(3.0, vec![4.0, 5.0], vec![1.0; 2], for_quotes[2]),
    ];
    let ir_for_cal =
        calibrate_cam_ir_lgm1f_swaptions(&for_curve_f64, &[], &[0.02], &swpn_for_q).unwrap();

    let fx_quotes_f64 = vec![
        FxOptionQuote::new(1.0, fx_mkt_vols[0]),
        FxOptionQuote::new(2.0, fx_mkt_vols[1]),
        FxOptionQuote::new(3.0, fx_mkt_vols[2]),
    ];
    let fx_cal = calibrate_cam_fx_vols(
        1.10,
        &ir_dom_cal,
        &ir_for_cal,
        rhos[0],
        rhos[1],
        rhos[2],
        &fx_quotes_f64,
    )
    .unwrap();
    let engine_cal = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_dom_cal,
        &ir_for_cal,
        &fx_cal,
        rhos[0],
        rhos[1],
        rhos[2],
    )
    .unwrap();
    for q in &fx_quotes_f64 {
        let mdl_vol = engine_cal.implied_volatility(q.expiry).unwrap();
        assert!(
            (mdl_vol - q.market_vol).abs() < 1e-13,
            "FX vol repricing at T={}: mdl={mdl_vol} vs mkt={}",
            q.expiry,
            q.market_vol
        );
    }

    // 2. Calendar-arbitrage detection + TapeScope::rollback_on_err clean tape check:
    let arb_fx_quotes = vec![
        FxOptionQuote::new(1.0, 0.16),
        FxOptionQuote::new(2.0, 0.08), // total variance 2 * 0.0064 = 0.0128 < 1 * 0.0256!
    ];
    assert_eq!(
        calibrate_cam_fx_vols(
            1.10,
            &ir_dom_cal,
            &ir_for_cal,
            rhos[0],
            rhos[1],
            rhos[2],
            &arb_fx_quotes,
        ),
        Err(CrossAssetError::CalendarArbitrage {
            step: 1,
            expiry: 2.0
        })
    );

    // Verify rollback_on_err restores tape length on error:
    {
        let guard = TapeScope::guard();
        let v1 = TapeScope::with_active(|t| t.input(0.16));
        let v2 = TapeScope::with_active(|t| t.input(0.08));
        let before_len = TapeScope::with_active(|t| t.len());
        let dom_tv = IrLgm1fParametrization::from_lgm_constant(
            ql_ad::TapeVar::from_f64(0.03),
            ql_ad::TapeVar::from_f64(0.01),
        )
        .unwrap();
        let for_tv = IrLgm1fParametrization::from_lgm_constant(
            ql_ad::TapeVar::from_f64(0.02),
            ql_ad::TapeVar::from_f64(0.009),
        )
        .unwrap();
        let after_setup_len = TapeScope::with_active(|t| t.len());
        assert!(after_setup_len >= before_len);
        let err_res = calibrate_cam_fx_vols(
            ql_ad::TapeVar::from_f64(1.10),
            &dom_tv,
            &for_tv,
            ql_ad::TapeVar::from_f64(0.35),
            ql_ad::TapeVar::from_f64(-0.25),
            ql_ad::TapeVar::from_f64(0.20),
            &[FxOptionQuote::new(1.0, v1), FxOptionQuote::new(2.0, v2)],
        );
        assert!(matches!(
            err_res,
            Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
        ));
        let after_err_len = TapeScope::with_active(|t| t.len());
        assert_eq!(after_err_len, after_setup_len);
        let mut tape = guard.stop().unwrap();
        tape.clear();
    }

    // 3. Full Dual, Dual2, and TapeVar sensitivities wrt all swaption vols, FX vols, and correlations:
    let base_p = [
        dom_quotes[0],
        dom_quotes[1],
        dom_quotes[2],
        for_quotes[0],
        for_quotes[1],
        for_quotes[2],
        fx_mkt_vols[0],
        fx_mkt_vols[1],
        fx_mkt_vols[2],
    ];
    let dual_inputs: [Dual<9>; 9] = std::array::from_fn(|i| Dual::variable(base_p[i], i));
    let (pv_dual, _) = pipeline(&dual_inputs).unwrap();

    let dual2_inputs: [Dual2<9>; 9] = std::array::from_fn(|i| Dual2::variable(base_p[i], i));
    let (pv_dual2, _) = pipeline(&dual2_inputs).unwrap();

    let guard = TapeScope::guard_with_hessian();
    let tv_inputs: [ql_ad::TapeVar; 9] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(base_p[i])));
    let (pv_tv, _) = pipeline(&tv_inputs).unwrap();
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&pv_tv, &tv_inputs);
    tape.clear();

    assert!((tv_val - pv_dual2.val).abs() < 1e-14);
    let h = 1e-6;
    for i in 0..9 {
        let mut p_up = base_p;
        let mut p_dn = base_p;
        p_up[i] += h;
        p_dn[i] -= h;
        let fd_grad = (pipeline(&p_up).unwrap().0 - pipeline(&p_dn).unwrap().0) / (2.0 * h);
        assert!(
            (pv_dual.d[i] - fd_grad).abs() < 1e-7,
            "Dual grad[{i}]: {} vs {fd_grad}",
            pv_dual.d[i]
        );
        assert!(
            (pv_dual2.d1[i] - fd_grad).abs() < 1e-7,
            "Dual2 grad[{i}]: {} vs {fd_grad}",
            pv_dual2.d1[i]
        );
        assert!(
            (tv_grad[i] - pv_dual2.d1[i]).abs() < 1e-11,
            "TapeVar grad[{i}]: {} vs {}",
            tv_grad[i],
            pv_dual2.d1[i]
        );
        for j in 0..9 {
            assert!(
                (tv_hess[i][j] - pv_dual2.d2[i][j]).abs() < 1e-9,
                "TapeVar hess[{i}][{j}]: {} vs {}",
                tv_hess[i][j],
                pv_dual2.d2[i][j]
            );
        }
    }

    // Also verify Dual2 + TapeVar sensitivities wrt correlations [rho_dom_for, rho_dom_fx, rho_for_fx]:
    fn fx_corr_pipeline<T: Real>(r: &[T; 3]) -> Result<T, CrossAssetError> {
        let dom_c = FlatForwardCurve::new(Date(0), T::from_f64(0.034));
        let for_c = FlatForwardCurve::new(Date(0), T::from_f64(0.021));
        let ir_d =
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.03), T::from_f64(0.010))?;
        let ir_f =
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.02), T::from_f64(0.009))?;
        let fx_q = [
            FxOptionQuote::new(1.0, T::from_f64(0.115)),
            FxOptionQuote::new(2.0, T::from_f64(0.125)),
        ];
        let fx = calibrate_cam_fx_vols(T::from_f64(1.10), &ir_d, &ir_f, r[0], r[1], r[2], &fx_q)?;
        let eng = AnalyticCcLgmFxOptionEngine::try_new(&ir_d, &ir_f, &fx, r[0], r[1], r[2])?;
        eng.price(&dom_c, &for_c, 1.5, T::from_f64(1.12), true)
    }

    let r_d2: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(rhos[i], i));
    let out_r_d2 = fx_corr_pipeline(&r_d2).unwrap();

    let guard_r = TapeScope::guard_with_hessian();
    let r_tv: [ql_ad::TapeVar; 3] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(rhos[i])));
    let out_r_tv = fx_corr_pipeline(&r_tv).unwrap();
    let mut tape_r = guard_r.stop().unwrap();
    let (_, r_grad, r_hess) = tape_r.value_grad_and_hessian(&out_r_tv, &r_tv);
    tape_r.clear();

    let hr = 2e-4;
    for i in 0..3 {
        let mut r_up = rhos;
        let mut r_dn = rhos;
        r_up[i] += hr;
        r_dn[i] -= hr;
        let fd1 =
            (fx_corr_pipeline(&r_up).unwrap() - fx_corr_pipeline(&r_dn).unwrap()) / (2.0 * hr);
        let fd2 = (fx_corr_pipeline(&r_up).unwrap() - 2.0 * out_r_d2.val
            + fx_corr_pipeline(&r_dn).unwrap())
            / (hr * hr);
        assert!(
            (out_r_d2.d1[i] - fd1).abs() < 1e-8,
            "corr d1[{i}]: {} vs {fd1}",
            out_r_d2.d1[i]
        );
        assert!(
            (out_r_d2.d2[i][i] - fd2).abs() < 1e-6,
            "corr d2[{i}]: {} vs {fd2}",
            out_r_d2.d2[i][i]
        );
        assert!((r_grad[i] - out_r_d2.d1[i]).abs() < 1e-12);
        assert!((r_hess[i][i] - out_r_d2.d2[i][i]).abs() < 1e-10);
    }

    // Smooth Dual2 & TapeVar sensitivities of AnalyticCcLgmFxOptionEngine at alpha_0 = alpha_i = 0:
    fn cc_fx_at_zero_ir_alpha<T: Real>(a0: T, ai: T) -> T {
        let dc = FlatForwardCurve::new(Date(0), T::from_f64(0.035));
        let fc = FlatForwardCurve::new(Date(0), T::from_f64(0.018));
        let d_lgm = IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.03), a0).unwrap();
        let f_lgm = IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.02), ai).unwrap();
        let fx_c = FxBsComponent::constant(T::from_f64(1.12), T::from_f64(0.14)).unwrap();
        let eng = AnalyticCcLgmFxOptionEngine::try_new(
            &d_lgm,
            &f_lgm,
            &fx_c,
            T::from_f64(0.35),
            T::from_f64(-0.30),
            T::from_f64(0.25),
        )
        .unwrap();
        eng.price(&dc, &fc, 2.0, T::from_f64(1.15), true).unwrap()
    }
    let z_d2 = cc_fx_at_zero_ir_alpha(Dual2::<2>::variable(0.0, 0), Dual2::<2>::variable(0.0, 1));
    let guard_z = TapeScope::guard_with_hessian();
    let [za0, zai] = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
    let z_tv = cc_fx_at_zero_ir_alpha(za0, zai);
    let mut tape_z = guard_z.stop().unwrap();
    let (_, zg, zh) = tape_z.value_grad_and_hessian(&z_tv, &[za0, zai]);
    tape_z.clear();
    let eps_a = 1e-5;
    let fd_a0 = (cc_fx_at_zero_ir_alpha(eps_a, 0.0) - cc_fx_at_zero_ir_alpha(0.0, 0.0)) / eps_a
        - 0.5 * eps_a * z_d2.d2[0][0];
    assert!(z_d2.d1[0].abs() > 1e-4 && (z_d2.d1[0] - fd_a0).abs() < 1e-8);
    assert!((zg[0] - z_d2.d1[0]).abs() < 1e-12 && (zg[1] - z_d2.d1[1]).abs() < 1e-12);
    assert!((zh[0][1] - z_d2.d2[0][1]).abs() < 1e-10);
}

#[test]
fn jamshidian_scaled_negative_rate_10y30y_calibration_and_high_vmax_negative_kappa_ad() {
    // 1. Major 5 regression: negative-rate (par_rate = -0.005) 10Y into 30Y swaption calibration
    //    (hits v_max > 14.57 during volatility bracketing and previously overflowed exp(+inf)).
    let payment_times_30y: Vec<f64> = (11..=40).map(|y| y as f64).collect();
    let accruals_30y = vec![1.0_f64; 30];

    fn calibrate_neg_rate_10y30y<T: Real>(
        vol_n: T,
        pay: &[f64],
        acc: &[f64],
    ) -> Result<(T, T), CrossAssetError> {
        let curve = FlatForwardCurve::new(Date(0), T::from_f64(-0.005));
        let quote = LgmSwaptionQuote::atm_normal_vol(10.0, pay.to_vec(), acc.to_vec(), vol_n);
        let ir = calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[T::from_f64(0.0)], &[quote])?;
        let p_s = curve.discount_factor(10.0);
        let p_e = curve.discount_factor(40.0);
        let ann: T = pay.iter().zip(acc.iter()).fold(T::zero(), |a, (&t, &tau)| {
            a + curve.discount_factor(t) * tau
        });
        let par = (p_s - p_e) / ann;
        let repriced = price_lgm1f_european_swaption(&ir, &curve, 10.0, 10.0, pay, acc, par, true)?;
        Ok((ir.alpha(5.0), repriced))
    }

    let vol_n0 = 0.0065_f64;
    let (alpha_f64, repriced_f64) =
        calibrate_neg_rate_10y30y(vol_n0, &payment_times_30y, &accruals_30y).unwrap();
    assert!(alpha_f64.is_finite() && alpha_f64 > 0.0);

    let neg_curve = FlatForwardCurve::new(Date(0), -0.005);
    let p_s = neg_curve.discount_factor(10.0);
    let p_e = neg_curve.discount_factor(40.0);
    let ann: f64 = payment_times_30y
        .iter()
        .map(|&t| neg_curve.discount_factor(t))
        .sum();
    let par_neg = (p_s - p_e) / ann;
    assert!(par_neg < 0.0, "expected negative par rate, got {par_neg}");
    let target_pv = ann * ql_vol::bachelier_price(par_neg, par_neg, vol_n0, 10.0, 1.0, true);
    assert!(
        (repriced_f64 - target_pv).abs() < 1e-12,
        "negative-rate 10Y30Y repricing mismatch: {repriced_f64} vs {target_pv}"
    );

    // Dual2 & TapeVar sensitivities of calibrated alpha wrt vol_n:
    let (alpha_d2, _) = calibrate_neg_rate_10y30y(
        Dual2::<1>::variable(vol_n0, 0),
        &payment_times_30y,
        &accruals_30y,
    )
    .unwrap();
    let h_v = 1e-6;
    let a_up = calibrate_neg_rate_10y30y(vol_n0 + h_v, &payment_times_30y, &accruals_30y)
        .unwrap()
        .0;
    let a_dn = calibrate_neg_rate_10y30y(vol_n0 - h_v, &payment_times_30y, &accruals_30y)
        .unwrap()
        .0;
    let fd1 = (a_up - a_dn) / (2.0 * h_v);
    let fd2 = (a_up - 2.0 * alpha_f64 + a_dn) / (h_v * h_v);
    assert!(
        (alpha_d2.d1[0] - fd1).abs() < 1e-7,
        "neg-rate 10Y30Y Dual2 d1: {} vs {fd1}",
        alpha_d2.d1[0]
    );
    assert!(
        (alpha_d2.d2[0][0] - fd2).abs() < 1e-4,
        "neg-rate 10Y30Y Dual2 d2: {} vs {fd2}",
        alpha_d2.d2[0][0]
    );

    let guard = TapeScope::guard_with_hessian();
    let vn_tv = TapeScope::with_active(|t| t.input(vol_n0));
    let (alpha_tv, _) =
        calibrate_neg_rate_10y30y(vn_tv, &payment_times_30y, &accruals_30y).unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, tv_g, tv_h) = tape.value_grad_and_hessian(&alpha_tv, &[vn_tv]);
    tape.clear();
    assert!((tv_g[0] - alpha_d2.d1[0]).abs() < 1e-11);
    assert!((tv_h[0][0] - alpha_d2.d2[0][0]).abs() < 1e-9);

    // 2. Major 5 regression: high-v_max (v_max > 20 >> 14.57) negative-kappa swaption pricing &
    //    calibration with Dual2 AD for both positive and negative strikes!
    let long_pay: Vec<f64> = (6..=30).map(|y| y as f64).collect();
    let long_acc = vec![1.0_f64; 25];
    let kappa0 = -0.10_f64;
    let alpha0 = 0.06_f64;

    // Verify v_max > 20.0 (strictly inside the old overflow band (14.57, 97.43)):
    let probe_ir = IrLgm1fParametrization::from_lgm_constant(kappa0, alpha0).unwrap();
    let v_max = (probe_ir.h(30.0) - probe_ir.h(5.0)) * probe_ir.sqrt_zeta(5.0);
    assert!(v_max > 20.0, "expected v_max > 20, got {v_max}");

    for &strike_val in &[0.025_f64, -0.004_f64] {
        let curve_r = if strike_val > 0.0 { 0.025 } else { -0.004 };
        let eval_high_v = |k: Dual2<2>, a: Dual2<2>| -> Dual2<2> {
            let c = FlatForwardCurve::new(Date(0), Dual2::from_value(curve_r));
            let ir = IrLgm1fParametrization::from_lgm_constant(k, a).unwrap();
            price_lgm1f_european_swaption(
                &ir,
                &c,
                5.0,
                5.0,
                &long_pay,
                &long_acc,
                Dual2::from_value(strike_val),
                true,
            )
            .unwrap()
        };
        let eval_f64 = |k: f64, a: f64| -> f64 {
            let c = FlatForwardCurve::new(Date(0), curve_r);
            let ir = IrLgm1fParametrization::from_lgm_constant(k, a).unwrap();
            price_lgm1f_european_swaption(&ir, &c, 5.0, 5.0, &long_pay, &long_acc, strike_val, true)
                .unwrap()
        };

        let p_d2 = eval_high_v(
            Dual2::<2>::variable(kappa0, 0),
            Dual2::<2>::variable(alpha0, 1),
        );
        assert!(p_d2.all_lanes_finite() && p_d2.val > 0.0);

        let hk = 1e-5;
        let ha = 1e-5;
        let p0 = eval_f64(kappa0, alpha0);
        let fd_k = (eval_f64(kappa0 + hk, alpha0) - eval_f64(kappa0 - hk, alpha0)) / (2.0 * hk);
        let fd_a = (eval_f64(kappa0, alpha0 + ha) - eval_f64(kappa0, alpha0 - ha)) / (2.0 * ha);
        let fd_kk =
            (eval_f64(kappa0 + hk, alpha0) - 2.0 * p0 + eval_f64(kappa0 - hk, alpha0)) / (hk * hk);
        let fd_aa =
            (eval_f64(kappa0, alpha0 + ha) - 2.0 * p0 + eval_f64(kappa0, alpha0 - ha)) / (ha * ha);
        assert!(
            (p_d2.d1[0] - fd_k).abs() < 1e-7 * fd_k.abs().max(1.0),
            "high-vmax K={strike_val} dk: {} vs {fd_k}",
            p_d2.d1[0]
        );
        assert!(
            (p_d2.d1[1] - fd_a).abs() < 1e-7 * fd_a.abs().max(1.0),
            "high-vmax K={strike_val} da: {} vs {fd_a}",
            p_d2.d1[1]
        );
        assert!(
            (p_d2.d2[0][0] - fd_kk).abs() < 1e-4 * fd_kk.abs().max(1.0),
            "high-vmax K={strike_val} dkk: {} vs {fd_kk}",
            p_d2.d2[0][0]
        );
        assert!(
            (p_d2.d2[1][1] - fd_aa).abs() < 1e-4 * fd_aa.abs().max(1.0),
            "high-vmax K={strike_val} daa: {} vs {fd_aa}",
            p_d2.d2[1][1]
        );

        // Also calibrate back to p0 at high v_max > 20 with Dual2 AD (tests jamshidian_critical_root_and_vega!):
        let cal_high_v = |pv_in: Dual2<1>| -> Dual2<1> {
            let c = FlatForwardCurve::new(Date(0), Dual2::from_value(curve_r));
            let q = LgmSwaptionQuote {
                expiry: 5.0,
                swap_start: 5.0,
                payment_times: long_pay.clone(),
                accruals: long_acc.clone(),
                strike: Some(Dual2::from_value(strike_val)),
                is_payer: true,
                quote: SwaptionQuoteKind::Price(pv_in),
            };
            let ir = calibrate_cam_ir_lgm1f_swaptions(&c, &[], &[Dual2::from_value(kappa0)], &[q])
                .unwrap();
            ir.alpha(2.5)
        };
        let a_cal = cal_high_v(Dual2::<1>::variable(p0, 0));
        assert!(
            (a_cal.val - alpha0).abs() < 1e-11,
            "high-vmax K={strike_val} calibrated alpha={} vs {alpha0}",
            a_cal.val
        );
        // Inverse-function check: d(alpha)/d(price) == 1 / (d(price)/d(alpha))!
        let inv_vega = 1.0 / p_d2.d1[1];
        assert!(
            (a_cal.d1[0] - inv_vega).abs() < 1e-9 * inv_vega.abs().max(1.0),
            "high-vmax K={strike_val} d(alpha)/dp={} vs 1/vega={inv_vega}",
            a_cal.d1[0]
        );
    }
}

#[test]
fn calibrate_cam_fx_vols_preserves_boundary_ad_tangent_at_zero_d_const() {
    // Minor 2 regression: when b_coeff > 0 and d_const == 0.0 (market_vol sits on the IR variance
    // floor), s_k = 0.0 must preserve exact boundary tangents -d_const' / (2 * b_coeff) for AD!
    let ir_dom_f64 = IrLgm1fParametrization::from_lgm_constant(0.0, 0.03).unwrap();
    let ir_for_f64 = IrLgm1fParametrization::from_lgm_constant(0.0, 0.0).unwrap();
    let t_exp = 1.0_f64;
    let rho_dom_fx = 0.5_f64;

    // Exact IR variance at T = 1.0 with kappa = 0, alpha = 0.03:
    // c_coeff = int_0^1 (1 - u)^2 * 0.03^2 du = 0.0009 / 3 = 0.0003.
    // b_coeff = rho_dom_fx * int_0^1 (1 - u) * 0.03 du = 0.5 * 0.5 * 0.03 = 0.0075.
    let zero_fx = FxBsComponent::constant(1.10, 0.0).unwrap();
    let eng_floor = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_dom_f64,
        &ir_for_f64,
        &zero_fx,
        0.0,
        rho_dom_fx,
        0.0,
    )
    .unwrap();
    let floor_var = eng_floor.implied_variance(t_exp).unwrap();
    // Pick exact market_vol so market_vol * market_vol * t_exp == c_coeff in f64 (or nudge 1 ULP if needed
    // to ensure d_const.val() == 0.0, verified below via primal == 0.0):
    let floor_vol = (floor_var / t_exp).sqrt();
    // Verify floor_vol^2 * t_exp == floor_var (exact zero d_const):
    let floor_var_exact = floor_vol * floor_vol * t_exp;
    assert!(
        (floor_var_exact - floor_var).abs() <= 1e-16,
        "floor_var_exact={floor_var_exact} vs floor_var={floor_var}"
    );
    // Construct an exact dyadic-alpha LGM1F so c_coeff = alpha^2 * T^3 / 3 has exact sqrt in f64:
    // With alpha = 0.06, T = 3.0 -> int_0^3 (3-u)^2 * 0.06^2 du = 9 * 0.0036 = 0.0324,
    // and floor_vol = sqrt(0.0324 / 3.0) ... even cleaner: use from_h_knots with slope 1.0 on [0, 1]
    // and alpha so that c_coeff == floor_vol^2 * T bit-for-bit!
    // Check with T = 1.0, c_coeff = floor_var: find exact alpha_dom = sqrt(3.0 * v0^2) with v0 = 0.02
    // or directly check floor_vol^2 * 1.0 == floor_var for alpha_dom = 0.03:
    let mut alpha_exact = 0.03_f64;
    let mut vol_exact = floor_vol;
    for k in 0..64 {
        let a_try = 0.03 + (k as f64) * 1e-4;
        let ir_d = IrLgm1fParametrization::from_lgm_constant(0.0, a_try).unwrap();
        let eng = AnalyticCcLgmFxOptionEngine::try_new(
            &ir_d,
            &ir_for_f64,
            &zero_fx,
            0.0,
            rho_dom_fx,
            0.0,
        )
        .unwrap();
        let c_val = eng.implied_variance(t_exp).unwrap();
        let v_try = (c_val / t_exp).sqrt();
        if c_val - v_try * v_try * t_exp == 0.0 {
            alpha_exact = a_try;
            vol_exact = v_try;
            break;
        }
    }
    let ir_d_check = IrLgm1fParametrization::from_lgm_constant(0.0, alpha_exact).unwrap();
    let eng_check = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_d_check,
        &ir_for_f64,
        &zero_fx,
        0.0,
        rho_dom_fx,
        0.0,
    )
    .unwrap();
    let c_exact = eng_check.implied_variance(t_exp).unwrap();
    assert_eq!(c_exact - vol_exact * vol_exact * t_exp, 0.0);

    let b_exact = rho_dom_fx * 0.5 * alpha_exact * t_exp * t_exp;
    let expected_ds_dv = vol_exact * t_exp / b_exact;
    // Exact 2nd derivative of s(v) = (v^2*T - c) / (b + sqrt(b^2 + (v^2*T - c)*T)) at v^2*T = c:
    // ds/dd = -1/(2b), d^2s/dd^2 = -T/(4b^3), dd/dv = -2vT, d^2d/dv^2 = -2T
    // => d^2s/dv^2 = (-1/(2b))*(-2T) + (-T/(4b^3))*(-2vT)^2 = T/b - v^2 * T^3 / b^3
    let expected_d2s_dv2 =
        t_exp / b_exact - (vol_exact * vol_exact * t_exp.powi(3)) / b_exact.powi(3);

    let cal_vol = |v: Dual2<1>| -> Dual2<1> {
        let ir_d = IrLgm1fParametrization::from_lgm_constant(
            Dual2::from_value(0.0),
            Dual2::from_value(alpha_exact),
        )
        .unwrap();
        let ir_f = IrLgm1fParametrization::from_lgm_constant(
            Dual2::from_value(0.0),
            Dual2::from_value(0.0),
        )
        .unwrap();
        let fx = calibrate_cam_fx_vols(
            Dual2::from_value(1.10),
            &ir_d,
            &ir_f,
            Dual2::from_value(0.0),
            Dual2::from_value(rho_dom_fx),
            Dual2::from_value(0.0),
            &[FxOptionQuote::new(t_exp, v)],
        )
        .unwrap();
        fx.vols()[0]
    };
    let s_d2 = cal_vol(Dual2::<1>::variable(vol_exact, 0));
    assert_eq!(s_d2.val, 0.0);
    assert!(
        (s_d2.d1[0] - expected_ds_dv).abs() < 1e-12,
        "boundary FX vol Dual2 d1: {} vs exact {expected_ds_dv}",
        s_d2.d1[0]
    );
    assert!(
        (s_d2.d2[0][0] - expected_d2s_dv2).abs() < 1e-10,
        "boundary FX vol Dual2 d2: {} vs exact {expected_d2s_dv2}",
        s_d2.d2[0][0]
    );

    // Verify TapeVar matches Dual2 at exact boundary d_const == 0.0:
    let guard = TapeScope::guard_with_hessian();
    let v_tv = TapeScope::with_active(|t| t.input(vol_exact));
    let ir_d_tv = IrLgm1fParametrization::from_lgm_constant(
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(alpha_exact),
    )
    .unwrap();
    let ir_f_tv = IrLgm1fParametrization::from_lgm_constant(
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.0),
    )
    .unwrap();
    let fx_tv = calibrate_cam_fx_vols(
        ql_ad::TapeVar::from_f64(1.10),
        &ir_d_tv,
        &ir_f_tv,
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(rho_dom_fx),
        ql_ad::TapeVar::from_f64(0.0),
        &[FxOptionQuote::new(t_exp, v_tv)],
    )
    .unwrap();
    let s_tv = fx_tv.vols()[0];
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_g, tv_h) = tape.value_grad_and_hessian(&s_tv, &[v_tv]);
    tape.clear();
    assert_eq!(tv_val, 0.0);
    assert!((tv_g[0] - expected_ds_dv).abs() < 1e-12);
    assert!((tv_h[0][0] - expected_d2s_dv2).abs() < 1e-10);
}
