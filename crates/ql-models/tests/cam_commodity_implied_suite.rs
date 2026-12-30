use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_math::{PhiloxRng, inv_norm_cdf_f64};
use ql_models::*;
use ql_time::Date;
use ql_vol::{black76_price, implied_black_vol};

const PRIMES: [usize; 24] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
];

#[inline]
fn halton(mut idx: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let inv_b = 1.0 / (base as f64);
    while idx > 0 {
        f *= inv_b;
        r += f * ((idx % base) as f64);
        idx /= base;
    }
    r
}

/// 4th-order central finite difference for first derivative: `O(h^4)`.
fn fd4_first(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

/// 4th-order central finite difference for second derivative: `O(h^4)`.
fn fd4_second(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
        / (12.0 * h * h)
}

/// 4th-order central finite difference for mixed partial `d^2 f / (dx dy)`.
fn fd4_mixed(f: impl Fn(f64, f64) -> f64, x: f64, y: f64, h: f64) -> f64 {
    let d1 = |yv: f64| fd4_first(|xv| f(xv, yv), x, h);
    fd4_first(d1, y, h)
}

/// Generates `16 * 2 * pairs_per_shift` Cranley-Patterson shifted antithetic Halton QMC paths
/// through `prop`, returning `(mean, std_error)` per payoff channel.
fn run_rqmc<const M: usize>(
    prop: &CrossAssetStepPropagator<f64>,
    seed: u64,
    pairs_per_shift: usize,
    eval_payoffs: impl Fn(&[f64]) -> [f64; M],
) -> ([f64; M], [f64; M]) {
    const N_SHIFTS: usize = 16;
    let n_steps = prop.num_steps();
    let d = prop.state_dim();
    let total_dim: usize = prop.steps().iter().map(|s| s.active_rank).sum();
    assert!(
        total_dim <= PRIMES.len(),
        "total QMC dimension {total_dim} exceeds prime table"
    );

    let rng = PhiloxRng::new(seed);
    let mut shifts = vec![0.0_f64; N_SHIFTS * total_dim];
    for (idx, slot) in shifts.iter_mut().enumerate() {
        let u4 = rng.uniform4((idx / 4) as u64, 0);
        *slot = u4[idx % 4];
    }

    let mut shift_means = [[0.0_f64; M]; N_SHIFTS];
    let mut z_pos = vec![0.0_f64; d];
    let mut z_neg = vec![0.0_f64; d];
    let mut curr_p = vec![0.0_f64; d];
    let mut next_p = vec![0.0_f64; d];
    let mut curr_n = vec![0.0_f64; d];
    let mut next_n = vec![0.0_f64; d];

    for (sh, sh_mean) in shift_means.iter_mut().enumerate() {
        let sh_off = sh * total_dim;
        let mut acc = [0.0_f64; M];
        for p in 0..pairs_per_shift {
            let h_idx = p + 1;
            curr_p.copy_from_slice(prop.initial_state());
            curr_n.copy_from_slice(prop.initial_state());
            let mut dim_cursor = 0;
            for s in 0..n_steps {
                let rank = prop.step(s).active_rank;
                for r in 0..rank {
                    let u = (halton(h_idx, PRIMES[dim_cursor]) + shifts[sh_off + dim_cursor])
                        .fract()
                        .clamp(1e-12, 1.0 - 1e-12);
                    let g = inv_norm_cdf_f64(u);
                    z_pos[r] = g;
                    z_neg[r] = -g;
                    dim_cursor += 1;
                }
                prop.advance_step(s, &curr_p, &z_pos, &mut next_p);
                prop.advance_step(s, &curr_n, &z_neg, &mut next_n);
                std::mem::swap(&mut curr_p, &mut next_p);
                std::mem::swap(&mut curr_n, &mut next_n);
            }
            let pp = eval_payoffs(&curr_p);
            let pn = eval_payoffs(&curr_n);
            for m in 0..M {
                acc[m] += 0.5 * (pp[m] + pn[m]);
            }
        }
        for m in 0..M {
            sh_mean[m] = acc[m] / (pairs_per_shift as f64);
        }
    }

    let mut mean = [0.0_f64; M];
    let mut se = [0.0_f64; M];
    for m in 0..M {
        let avg = shift_means.iter().map(|s| s[m]).sum::<f64>() / (N_SHIFTS as f64);
        let var = shift_means
            .iter()
            .map(|s| (s[m] - avg).powi(2))
            .sum::<f64>()
            / ((N_SHIFTS - 1) as f64);
        mean[m] = avg;
        se[m] = (var / (N_SHIFTS as f64)).sqrt();
    }
    (mean, se)
}

/// 16 shifts * 2,048 antithetic pairs = 65,536 (64k) RQMC paths.
fn run_rqmc_64k<const M: usize>(
    prop: &CrossAssetStepPropagator<f64>,
    seed: u64,
    eval_payoffs: impl Fn(&[f64]) -> [f64; M],
) -> ([f64; M], [f64; M]) {
    run_rqmc(prop, seed, 2_048, eval_payoffs)
}

fn sample_dom_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.032, 0.035, 0.037, 0.039, 0.041, 0.043]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_for_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.017, 0.019, 0.021, 0.023, 0.025, 0.027]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_gbp_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.042, 0.043, 0.044, 0.045, 0.046, 0.047]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_com_curve_dom<T: Real>() -> PiecewiseComForwardCurve<T> {
    PiecewiseComForwardCurve::try_new(
        vec![0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
        [75.0, 76.8, 78.2, 80.5, 81.9, 84.0]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
    .unwrap()
}

fn sample_com_curve_for<T: Real>() -> PiecewiseComForwardCurve<T> {
    PiecewiseComForwardCurve::try_new(
        vec![0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
        [62.0, 61.2, 60.5, 59.4, 58.9, 58.2]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
    .unwrap()
}

/// 2-ccy (USD=0, EUR=1) + 1 FX + 2 Commodities (COM 0 in USD, COM 1 in EUR) CAM.
fn sample_cam_ir_fx_com<T: Real>(
    com_vol_scale: T,
    fx_vol_scale: T,
    kappa_for: T,
    rho_fx_com_for: T,
) -> CrossAssetModel<T> {
    let ir_usd = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 3.0],
        vec![T::from_f64(0.04), T::from_f64(0.03), T::from_f64(0.025)],
        vec![T::from_f64(0.011), T::from_f64(0.013), T::from_f64(0.012)],
    )
    .unwrap();
    let ir_eur = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.25, 3.5],
        vec![T::from_f64(0.05), T::from_f64(0.035), T::from_f64(0.03)],
        vec![T::from_f64(0.010), T::from_f64(0.012), T::from_f64(0.011)],
    )
    .unwrap();
    let fx_eurusd = FxBsComponent::piecewise(
        T::from_f64(1.14),
        vec![1.0, 2.5],
        vec![
            fx_vol_scale * 0.90,
            fx_vol_scale * 1.12,
            fx_vol_scale * 1.00,
        ],
    )
    .unwrap();
    let com_usd = ComSchwartzComponent::piecewise(
        0,
        T::from_f64(0.45),
        vec![0.8, 2.0],
        vec![
            com_vol_scale * 0.95,
            com_vol_scale * 1.12,
            com_vol_scale * 1.00,
        ],
    )
    .unwrap();
    let com_eur = ComSchwartzComponent::piecewise(
        1,
        kappa_for,
        vec![1.0, 2.25],
        vec![
            com_vol_scale * 1.08,
            com_vol_scale * 0.92,
            com_vol_scale * 1.02,
        ],
    )
    .unwrap();

    // Factors: [ir_usd(0), ir_eur(1), fx_eurusd(2), com_usd(3), com_eur(4)]
    let o = T::one();
    let corr = vec![
        vec![
            o,
            T::from_f64(0.42),
            T::from_f64(0.22),
            T::from_f64(0.28),
            T::from_f64(0.18),
        ],
        vec![
            T::from_f64(0.42),
            o,
            T::from_f64(-0.24),
            T::from_f64(0.15),
            T::from_f64(0.32),
        ],
        vec![
            T::from_f64(0.22),
            T::from_f64(-0.24),
            o,
            T::from_f64(-0.18),
            rho_fx_com_for,
        ],
        vec![
            T::from_f64(0.28),
            T::from_f64(0.15),
            T::from_f64(-0.18),
            o,
            T::from_f64(0.50),
        ],
        vec![
            T::from_f64(0.18),
            T::from_f64(0.32),
            rho_fx_com_for,
            T::from_f64(0.50),
            o,
        ],
    ];

    CrossAssetModel::try_new(
        vec![ir_usd, ir_eur],
        vec![fx_eurusd],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![com_usd, com_eur],
        corr,
    )
    .unwrap()
}

/// 3-ccy (USD=0, EUR=1, GBP=2) + 2 FX + 1 EUR commodity CAM for non-domestic settlement verification.
fn sample_cam_3ccy_com() -> CrossAssetModel<f64> {
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.035, 0.011).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.045, 0.010).unwrap();
    let ir2 = IrLgm1fParametrization::from_hull_white_constant(0.030, 0.012).unwrap();
    let fx1 = FxBsComponent::constant(1.12, 0.11).unwrap(); // EURUSD
    let fx2 = FxBsComponent::constant(1.28, 0.12).unwrap(); // GBPUSD
    let com1 = ComSchwartzComponent::constant(1, 0.35, 0.28).unwrap(); // EUR commodity
    // Factors: [ir0, ir1, ir2, fx1, fx2, com1]
    let corr = vec![
        vec![1.00, 0.45, 0.40, 0.15, 0.10, 0.20],
        vec![0.45, 1.00, 0.50, -0.20, -0.10, 0.28],
        vec![0.40, 0.50, 1.00, -0.10, -0.22, 0.18],
        vec![0.15, -0.20, -0.10, 1.00, 0.55, -0.35],
        vec![0.10, -0.10, -0.22, 0.55, 1.00, -0.15],
        vec![0.20, 0.28, 0.18, -0.35, -0.15, 1.00],
    ];
    CrossAssetModel::try_new(
        vec![ir0, ir1, ir2],
        vec![fx1, fx2],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![com1],
        corr,
    )
    .unwrap()
}

/// Exact expectation of `exp(c + sum_j w_j X_j)` for a multivariate Gaussian state `X ~ N(mu, cov)`.
fn exact_log_affine_expectation(
    mu: &[f64],
    cov: &[f64],
    dim: usize,
    c_const: f64,
    weights: &[(usize, f64)],
) -> f64 {
    let lin_mean: f64 = weights.iter().map(|&(i, w)| w * mu[i]).sum();
    let mut lin_var = 0.0;
    for &(ia, wa) in weights {
        for &(ib, wb) in weights {
            lin_var += wa * wb * cov[ia * dim + ib];
        }
    }
    (c_const + lin_mean + 0.5 * lin_var).exp()
}

#[test]
fn cam_com_implied_t0_recovery_short_expiry_and_martingale_identities() {
    let dom = sample_dom_curve::<f64>();
    let for_c = sample_for_curve::<f64>();
    let curves: [&dyn YieldTermStructure<f64>; 2] = [&dom, &for_c];
    let f_dom = sample_com_curve_dom::<f64>();
    let f_for = sample_com_curve_for::<f64>();
    let cam = sample_cam_ir_fx_com::<f64>(0.26, 0.12, 0.30, -0.38);
    let ts = CrossAssetImpliedTermStructures::from_model(cam.clone()).unwrap();

    // 1. t = 0 exact forward curve recovery, move_state, zero-mean parity, and CrossAssetModel parity:
    let mut fc0 = ts.com_forward_curve(0, &f_dom, 0.0, 0.0).unwrap();
    for &t_mat in &[0.0, 0.5, 1.25, 2.5, 4.0] {
        let f_imp = fc0.forward_price(t_mat).unwrap();
        let f_mkt = f_dom.forward(t_mat);
        assert!((f_imp - f_mkt).abs() < 1e-14, "t=0 F mismatch at T={t_mat}");
        assert!((fc0.forward(t_mat) - f_mkt).abs() < 1e-14);
    }
    let (t_h, big_t, z_test) = (1.4, 3.1, 0.17);
    fc0.move_state(t_h, z_test).unwrap();
    let fc_fresh = CamImpliedComForwardCurve::try_new(&cam, 0, &f_dom, t_h, z_test).unwrap();
    let f_moved = fc0.forward_price(big_t).unwrap();
    let f_fresh = fc_fresh.forward_price(big_t).unwrap();
    let f_rel = fc_fresh.forward(big_t - t_h);
    let f_cam = cam
        .commodity_forward_price(0, f_dom.forward(big_t), t_h, big_t, z_test)
        .unwrap();
    assert!((f_moved - f_fresh).abs() < 1e-14);
    assert!((f_rel - f_fresh).abs() < 1e-14);
    assert!((f_cam - f_fresh).abs() < 1e-12);

    // Zero-mean OU state representation matches shifted CAM state identically:
    let mu_z = fc_fresh.numeraire_state_mean();
    let f_zm = fc_fresh
        .forward_price_from_zero_mean_state(big_t, z_test - mu_z)
        .unwrap();
    assert!((f_zm - f_fresh).abs() < 1e-13);
    let tot_drift = fc_fresh.total_numeraire_drift(big_t).unwrap();
    let expected_tot =
        fc_fresh.beta(big_t).unwrap() * mu_z + fc_fresh.ir_convexity_drift(big_t).unwrap();
    assert!((tot_drift - expected_tot).abs() < 1e-14);

    // 2. Smooth short-expiry limit & AD (Dual, Dual2, TapeVar) for CamImpliedComVol + kappa=0 smoothness:
    let cv = ts.com_vol(1, 1.5).unwrap();
    let spot_v = cv.spot_vol();
    let del_fwd = 2.6;
    let inst_fwd_v = cv.forward_instantaneous_vol(del_fwd).unwrap();
    for &dt in &[1e-4, 1e-7, 1e-10, 1e-13, 0.0] {
        let v_spot = cv.implied_vol(1.5 + dt).unwrap();
        let v_fwd = cv.implied_vol_for_delivery(1.5 + dt, del_fwd).unwrap();
        assert!(v_spot.is_finite() && v_fwd.is_finite());
        let tol = (1e-1 * dt.max(1e-10)).max(1e-8);
        assert!((v_spot - spot_v).abs() < tol);
        assert!((v_fwd - inst_fwd_v).abs() < tol);
    }

    // Zero-vol single-strip right-hand tangent preservation (no NaN derivative at sigma = 0):
    {
        let ir0 = IrLgm1fParametrization::from_hull_white_constant(
            Dual::<1>::from_f64(0.03),
            Dual::<1>::from_f64(0.01),
        )
        .unwrap();
        let com0 =
            ComSchwartzComponent::constant(0, Dual::<1>::from_f64(0.4), Dual::variable(0.0, 0))
                .unwrap();
        let m0 = CrossAssetModel::try_new(
            vec![ir0],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![com0],
            CrossAssetModel::identity_correlation(2),
        )
        .unwrap();
        let iv = CamImpliedComVol::try_new(&m0, 0, 0.5)
            .unwrap()
            .implied_vol_for_delivery(1.5, 2.0)
            .unwrap();
        assert!(iv.all_lanes_finite());
        assert_eq!(iv.val(), 0.0);
        assert!(iv.d[0] > 0.0);
    }

    // Smoothness across kappa = 0 in Dual2:
    {
        let eval_k = |k: f64| -> f64 {
            let m = sample_cam_ir_fx_com::<f64>(0.26, 0.12, k, -0.38);
            CamImpliedComVol::try_new(&m, 1, 0.5)
                .unwrap()
                .implied_vol_for_delivery(1.75, 2.5)
                .unwrap()
        };
        let d2 = {
            let m = sample_cam_ir_fx_com::<Dual2<1>>(
                Dual2::from_f64(0.26),
                Dual2::from_f64(0.12),
                Dual2::variable(0.0, 0),
                Dual2::from_f64(-0.38),
            );
            CamImpliedComVol::try_new(&m, 1, 0.5)
                .unwrap()
                .implied_vol_for_delivery(1.75, 2.5)
                .unwrap()
        };
        assert!(d2.all_lanes_finite());
        assert!((d2.d1[0] - fd4_first(eval_k, 0.0, 1e-4)).abs() < 1e-9);
        assert!((d2.d2[0][0] - fd4_second(eval_k, 0.0, 1e-4)).abs() < 1e-7);
    }

    // 3. EXACT analytical Gaussian moment martingale checks under CrossAssetStepPropagator:
    //    (a) Intermediate horizon t_h < big_t:
    //        E^{Q^{N0}}[P_0(t_h, T) F_0(t_h, T) / N_0(t_h)] == P_0(0, T) F_0(0, T)
    //        E^{Q^{N0}}[X_1(t_h) P_1(t_h, T) F_1(t_h, T) / N_0(t_h)] == X_1(0) P_1(0, T) F_1(0, T)
    //    (b) Delivery horizon t = big_t (spot F(T, T)):
    //        E^{Q^{N0}}[F_0(T, T) / N_0(T)] == P_0(0, T) F_0(0, T)
    //        E^{Q^{N0}}[X_1(T) F_1(T, T) / N_0(T)] == X_1(0) P_1(0, T) F_1(0, T)
    let prop_mid = CrossAssetStepPropagator::new(&cam, &curves, &[0.0, 0.6, 1.0, t_h]).unwrap();
    let prop_del = CrossAssetStepPropagator::new(&cam, &curves, &[0.0, 0.8, 1.8, big_t]).unwrap();
    let d = cam.state_dim();
    let (i_z0, i_z1, i_fx, i_c0, i_c1) = (
        cam.ir_state_idx(0),
        cam.ir_state_idx(1),
        cam.fx_state_idx(0),
        cam.com_state_idx(0),
        cam.com_state_idx(1),
    );
    let f0_dom = f_dom.forward(big_t);
    let f0_for = f_for.forward(big_t);
    let target_dom = dom.discount_factor(big_t) * f0_dom;
    let target_for = cam.fx[0].spot0() * for_c.discount_factor(big_t) * f0_for;

    // Exact Gaussian moments at intermediate horizon t_h:
    let (mu_m, cov_m) = prop_mid.terminal_mean_and_covariance();
    {
        let fc_d = CamImpliedComForwardCurve::try_new(&cam, 0, &f_dom, t_h, 0.0).unwrap();
        let beta0 = fc_d.beta(big_t).unwrap();
        let v0 = cam.com[0].integrated_forward_variance(0.0, t_h, big_t);
        let mu_ir0 = fc_d.ir_convexity_drift(big_t).unwrap();
        let h0_big = cam.ir[0].h(big_t);
        let z0_th = cam.ir[0].zeta(t_h);
        let c0 = dom.discount_factor(big_t).ln() + f0_dom.ln()
            - 0.5 * h0_big * h0_big * z0_th
            - 0.5 * v0
            + mu_ir0;
        let e_dom =
            exact_log_affine_expectation(&mu_m, &cov_m, d, c0, &[(i_z0, -h0_big), (i_c0, beta0)]);
        assert!(
            (e_dom - target_dom).abs() < 1e-11 * f0_dom,
            "exact mid dom martingale: {e_dom} vs {target_dom}"
        );

        let fc_f = CamImpliedComForwardCurve::try_new(&cam, 1, &f_for, t_h, 0.0).unwrap();
        let beta1 = fc_f.beta(big_t).unwrap();
        let v1 = cam.com[1].integrated_forward_variance(0.0, t_h, big_t);
        let mu_ir1 = fc_f.ir_convexity_drift(big_t).unwrap();
        let (h0_th, h1_th, h1_big) = (cam.ir[0].h(t_h), cam.ir[1].h(t_h), cam.ir[1].h(big_t));
        let z1_th = cam.ir[1].zeta(t_h);
        let c1 = (for_c.discount_factor(big_t) / for_c.discount_factor(t_h)).ln()
            + dom.discount_factor(t_h).ln()
            + f0_for.ln()
            - 0.5 * (h1_big * h1_big - h1_th * h1_th) * z1_th
            - 0.5 * h0_th * h0_th * z0_th
            - 0.5 * v1
            + mu_ir1;
        let e_for = exact_log_affine_expectation(
            &mu_m,
            &cov_m,
            d,
            c1,
            &[
                (i_fx, 1.0),
                (i_z1, -(h1_big - h1_th)),
                (i_z0, -h0_th),
                (i_c1, beta1),
            ],
        );
        assert!(
            (e_for - target_for).abs() < 1e-11 * f0_for,
            "exact mid for martingale: {e_for} vs {target_for}"
        );
    }

    // 4. Direct 64k RQMC path verification of ALL martingale identities (intermediate + delivery + conditional option):
    let eng_dom = AnalyticCrossAssetLgmComEngine::try_native(cam.clone(), 0).unwrap();
    let opt_exp = 2.25;
    let opt_del = 3.1;
    let opt_k = 80.0;
    let opt_pv0 = eng_dom
        .price(
            &curves,
            f0_dom,
            opt_exp,
            opt_del,
            opt_k,
            true,
            CrossAssetLgmComPayoffMode::Native,
        )
        .unwrap();

    // Intermediate horizon t_h (64k RQMC paths for forward curves + 4k RQMC direct move_state & conditional option):
    let fc_mid_d = CamImpliedComForwardCurve::try_new(&cam, 0, &f_dom, t_h, 0.0).unwrap();
    let fc_mid_f = CamImpliedComForwardCurve::try_new(&cam, 1, &f_for, t_h, 0.0).unwrap();
    let (beta0_m, v0_m, mu0_m) = (
        fc_mid_d.beta(big_t).unwrap(),
        cam.com[0].integrated_forward_variance(0.0, t_h, big_t),
        fc_mid_d.ir_convexity_drift(big_t).unwrap(),
    );
    let (beta1_m, v1_m, mu1_m) = (
        fc_mid_f.beta(big_t).unwrap(),
        cam.com[1].integrated_forward_variance(0.0, t_h, big_t),
        fc_mid_f.ir_convexity_drift(big_t).unwrap(),
    );
    let (mid_mean, mid_se) = run_rqmc_64k(&prop_mid, 2026_1101, |st| {
        let inv_n0 = 1.0 / cam.ir[0].numeraire(&dom, t_h, st[i_z0]);
        let p0 = cam.ir[0].discount_bond(&dom, t_h, big_t, st[i_z0]);
        let p1 = cam.ir[1].discount_bond(&for_c, t_h, big_t, st[i_z1]);
        let fd = f0_dom * (beta0_m * st[i_c0] - 0.5 * v0_m + mu0_m).exp();
        let ff = f0_for * (beta1_m * st[i_c1] - 0.5 * v1_m + mu1_m).exp();
        [p0 * fd * inv_n0, st[i_fx].exp() * p1 * ff * inv_n0]
    });
    for (label, m, se, exact) in [
        ("RQMC 64k mid dom F", mid_mean[0], mid_se[0], target_dom),
        ("RQMC 64k mid for X*F", mid_mean[1], mid_se[1], target_for),
    ] {
        let err = (m - exact).abs();
        assert!(
            err < (4.0 * se).max(1e-3 * exact),
            "{label} failed: mc={m}, exact={exact}, err={err}, se={se}"
        );
    }

    // Direct CamImpliedComForwardCurve::move_state & AnalyticCrossAssetLgmComEngine::price_conditional
    // martingale check along 4,096 RQMC paths:
    let (opt_mean, opt_se) = run_rqmc(&prop_mid, 2026_1103, 128, |st| {
        let inv_n0 = 1.0 / cam.ir[0].numeraire(&dom, t_h, st[i_z0]);
        let mut fc_d = fc_mid_d;
        fc_d.move_state(t_h, st[i_c0]).unwrap();
        let fd_direct = fc_d.forward_price(big_t).unwrap();
        let fd_fast = f0_dom * (beta0_m * st[i_c0] - 0.5 * v0_m + mu0_m).exp();
        assert!((fd_direct - fd_fast).abs() < 1e-12 * fd_fast);
        let opt_t = eng_dom
            .price_conditional(
                &curves,
                f0_dom,
                t_h,
                opt_exp,
                opt_del,
                st,
                opt_k,
                true,
                CrossAssetLgmComPayoffMode::Native,
            )
            .unwrap();
        [opt_t * inv_n0]
    });
    assert!(
        (opt_mean[0] - opt_pv0).abs() < (4.0 * opt_se[0]).max(2e-3 * opt_pv0),
        "RQMC cond option failed: mc={}, exact={opt_pv0}, se={}",
        opt_mean[0],
        opt_se[0]
    );

    // Delivery horizon t = big_t (64k RQMC paths): E^{Q^{N0}}[F_0(T,T)/N_0(T)] == P_0(0,T) F_0(0,T)
    // and E^{Q^{N0}}[X_1(T) F_1(T,T)/N_0(T)] == X_1(0) P_1(0,T) F_1(0,T):
    let fc_del_d = CamImpliedComForwardCurve::try_new(&cam, 0, &f_dom, big_t, 0.0).unwrap();
    let fc_del_f = CamImpliedComForwardCurve::try_new(&cam, 1, &f_for, big_t, 0.0).unwrap();
    let (v0_d, mu0_d) = (
        fc_del_d.state_variance(),
        fc_del_d.ir_convexity_drift(big_t).unwrap(),
    );
    let (v1_d, mu1_d) = (
        fc_del_f.state_variance(),
        fc_del_f.ir_convexity_drift(big_t).unwrap(),
    );
    // Verify spot_price() matches closed-form exponent to machine precision:
    let mut fc_chk = fc_del_d;
    fc_chk.move_state(big_t, 0.23).unwrap();
    assert!(
        (fc_chk.spot_price().unwrap() - f0_dom * (0.23 - 0.5 * v0_d + mu0_d).exp()).abs()
            < 1e-12 * f0_dom
    );
    let (del_mean, del_se) = run_rqmc_64k(&prop_del, 2026_1102, |st| {
        let inv_n0 = 1.0 / cam.ir[0].numeraire(&dom, big_t, st[i_z0]);
        let s0 = f0_dom * (st[i_c0] - 0.5 * v0_d + mu0_d).exp();
        let s1 = f0_for * (st[i_c1] - 0.5 * v1_d + mu1_d).exp();
        [s0 * inv_n0, st[i_fx].exp() * s1 * inv_n0]
    });
    for (label, m, se, exact) in [
        (
            "RQMC 64k del dom F(T,T)/N0(T)",
            del_mean[0],
            del_se[0],
            target_dom,
        ),
        (
            "RQMC 64k del for X*F(T,T)/N0(T)",
            del_mean[1],
            del_se[1],
            target_for,
        ),
    ] {
        let err = (m - exact).abs();
        assert!(
            err < (4.0 * se).max(1e-3 * exact),
            "{label} failed: mc={m}, exact={exact}, err={err}, se={se}"
        );
    }
}

#[test]
fn analytic_cross_asset_lgm_com_64k_qmc_parity_native_composite_quanto() {
    let dom = sample_dom_curve::<f64>();
    let for_c = sample_for_curve::<f64>();
    let curves: [&dyn YieldTermStructure<f64>; 2] = [&dom, &for_c];
    let f_dom = sample_com_curve_dom::<f64>();
    let f_for = sample_com_curve_for::<f64>();
    let cam = sample_cam_ir_fx_com::<f64>(0.27, 0.13, 0.30, -0.42);

    let eng_dom = AnalyticCrossAssetLgmComEngine::try_native(cam.clone(), 0).unwrap();
    let eng_usd = AnalyticCrossAssetLgmComEngine::try_new(cam.clone(), 1, 0).unwrap();

    // Test BOTH spot/at-delivery (T_e = T_f = 2.0) AND forward/futures (T_e = 1.75, T_f = 2.75):
    let cases = [(2.0_f64, 2.0_f64, 2026_2101_u64), (1.75, 2.75, 2026_2102)];
    for (expiry, delivery, seed) in cases {
        let f0_d = f_dom.forward(delivery);
        let f0_f = f_for.forward(delivery);
        let k_dom = f0_d * 1.03;
        let k_for = f0_f * 0.96;
        let k_comp = cam.fx[0].spot0() * f0_f * 1.04;
        let quanto_fx = 1.25;

        let modes_val = [
            eng_dom
                .valuation(
                    &curves,
                    f0_d,
                    expiry,
                    delivery,
                    k_dom,
                    true,
                    CrossAssetLgmComPayoffMode::Native,
                )
                .unwrap(),
            eng_dom
                .valuation(
                    &curves,
                    f0_d,
                    expiry,
                    delivery,
                    k_dom,
                    false,
                    CrossAssetLgmComPayoffMode::Native,
                )
                .unwrap(),
            eng_usd
                .valuation(
                    &curves,
                    f0_f,
                    expiry,
                    delivery,
                    k_for,
                    true,
                    CrossAssetLgmComPayoffMode::Native,
                )
                .unwrap(),
            eng_usd
                .valuation(
                    &curves,
                    f0_f,
                    expiry,
                    delivery,
                    k_for,
                    false,
                    CrossAssetLgmComPayoffMode::Native,
                )
                .unwrap(),
            eng_usd
                .valuation(
                    &curves,
                    f0_f,
                    expiry,
                    delivery,
                    k_comp,
                    true,
                    CrossAssetLgmComPayoffMode::Composite,
                )
                .unwrap(),
            eng_usd
                .valuation(
                    &curves,
                    f0_f,
                    expiry,
                    delivery,
                    k_comp,
                    false,
                    CrossAssetLgmComPayoffMode::Composite,
                )
                .unwrap(),
            eng_usd
                .valuation(
                    &curves,
                    f0_f,
                    expiry,
                    delivery,
                    k_for,
                    true,
                    CrossAssetLgmComPayoffMode::Quanto {
                        fx_conversion_rate: quanto_fx,
                    },
                )
                .unwrap(),
            eng_usd
                .valuation(
                    &curves,
                    f0_f,
                    expiry,
                    delivery,
                    k_for,
                    false,
                    CrossAssetLgmComPayoffMode::Quanto {
                        fx_conversion_rate: quanto_fx,
                    },
                )
                .unwrap(),
        ];

        // Exact algebraic identities:
        let p_usd = dom.discount_factor(expiry);
        let p_eur = for_c.discount_factor(expiry);
        let fx0 = cam.fx[0].spot0();

        // Put-call parity across all 4 groups:
        assert!(
            ((modes_val[0].price - modes_val[1].price)
                - p_usd * (modes_val[0].effective_forward - k_dom))
                .abs()
                < 1e-11
        );
        assert!(
            ((modes_val[2].price - modes_val[3].price)
                - fx0 * p_eur * (modes_val[2].effective_forward - k_for))
                .abs()
                < 1e-11
        );
        assert!(
            ((modes_val[4].price - modes_val[5].price)
                - p_usd * (modes_val[4].effective_forward - k_comp))
                .abs()
                < 1e-11
        );
        assert!(
            ((modes_val[6].price - modes_val[7].price)
                - quanto_fx * p_usd * (modes_val[6].effective_forward - k_for))
                .abs()
                < 1e-11
        );

        // Composite variance decomposition: V_comp == V_com + V_FX + 2 * Cov_quanto:
        let v_com = eng_usd
            .forward_commodity_variance(0.0, expiry, delivery)
            .unwrap();
        let v_fx = AnalyticCcLgmFxOptionEngine::from_cam(&cam, 0)
            .unwrap()
            .implied_variance(expiry)
            .unwrap();
        let cov_q = eng_usd.quanto_covariance(0.0, expiry, delivery).unwrap();
        let v_comp = eng_usd.composite_variance(0.0, expiry, delivery).unwrap();
        assert!(
            (v_comp - (v_com + v_fx + 2.0 * cov_q)).abs() < 1e-12,
            "composite variance identity mismatch: {v_comp} vs {}",
            v_com + v_fx + 2.0 * cov_q
        );

        // Timing & quanto adjustments sanity:
        if delivery == expiry {
            assert!((modes_val[0].timing_adjustment - 1.0).abs() < 1e-15);
            assert!((modes_val[2].timing_adjustment - 1.0).abs() < 1e-15);
        } else {
            assert!(modes_val[0].timing_adjustment > 1.0);
            assert!(modes_val[2].timing_adjustment > 1.0);
        }
        assert!(modes_val[6].quanto_adjustment > 1.0);

        // price_from_forward & valuation_from_curve consistency:
        let p_ff = eng_dom
            .price_from_forward(0.0, expiry, delivery, f0_d, p_usd, k_dom, true)
            .unwrap();
        assert!((p_ff - modes_val[0].price).abs() < 1e-13);
        let v_fc = eng_usd
            .valuation_from_curve(
                &curves,
                &f_for,
                expiry,
                delivery,
                k_comp,
                true,
                CrossAssetLgmComPayoffMode::Composite,
            )
            .unwrap();
        assert!((v_fc.price - modes_val[4].price).abs() < 1e-14);

        // 64k RQMC parity under multi-step CrossAssetStepPropagator:
        let grid = [0.0, expiry * 0.35, expiry * 0.72, expiry];
        let prop = CrossAssetStepPropagator::new(&cam, &curves, &grid).unwrap();
        let (i_z0, i_fx, i_c0, i_c1) = (
            cam.ir_state_idx(0),
            cam.fx_state_idx(0),
            cam.com_state_idx(0),
            cam.com_state_idx(1),
        );
        // Precompute deterministic expiry-level convexity terms for fast path evaluation:
        let fc0_base = CamImpliedComForwardCurve::try_new(&cam, 0, &f_dom, expiry, 0.0).unwrap();
        let fc1_base = CamImpliedComForwardCurve::try_new(&cam, 1, &f_for, expiry, 0.0).unwrap();
        let (beta0, v0, mu0) = (
            fc0_base.beta(delivery).unwrap(),
            cam.com[0].integrated_forward_variance(0.0, expiry, delivery),
            fc0_base.ir_convexity_drift(delivery).unwrap(),
        );
        let (beta1, v1, mu1) = (
            fc1_base.beta(delivery).unwrap(),
            cam.com[1].integrated_forward_variance(0.0, expiry, delivery),
            fc1_base.ir_convexity_drift(delivery).unwrap(),
        );

        let (mc_mean, mc_se) = run_rqmc_64k(&prop, seed, |st| {
            let inv_n0 = 1.0 / cam.ir[0].numeraire(&dom, expiry, st[i_z0]);
            let fx_t = st[i_fx].exp();
            let f0_t = f0_d * (beta0 * st[i_c0] - 0.5 * v0 + mu0).exp();
            let f1_t = f0_f * (beta1 * st[i_c1] - 0.5 * v1 + mu1).exp();
            let comp_t = fx_t * f1_t;
            [
                (f0_t - k_dom).max(0.0) * inv_n0,
                (k_dom - f0_t).max(0.0) * inv_n0,
                fx_t * (f1_t - k_for).max(0.0) * inv_n0,
                fx_t * (k_for - f1_t).max(0.0) * inv_n0,
                (comp_t - k_comp).max(0.0) * inv_n0,
                (k_comp - comp_t).max(0.0) * inv_n0,
                quanto_fx * (f1_t - k_for).max(0.0) * inv_n0,
                quanto_fx * (k_for - f1_t).max(0.0) * inv_n0,
            ]
        });

        let labels = [
            "dom_call",
            "dom_put",
            "for_nat_call",
            "for_nat_put",
            "comp_call",
            "comp_put",
            "quanto_call",
            "quanto_put",
        ];
        for m in 0..8 {
            let exact = modes_val[m].price;
            let err = (mc_mean[m] - exact).abs();
            assert!(
                err < (4.0 * mc_se[m]).max(5e-3),
                "64k QMC parity failed ({labels_m}, Te={expiry}, Tf={delivery}): analytic={exact}, qmc={}, err={err}, se={}",
                mc_mean[m],
                mc_se[m],
                labels_m = labels[m]
            );
        }
    }

    // 3-currency non-domestic settlement (EUR commodity settled in GBP under USD numeraire):
    {
        let gbp = sample_gbp_curve::<f64>();
        let curves3: [&dyn YieldTermStructure<f64>; 3] = [&dom, &for_c, &gbp];
        let cam3 = sample_cam_3ccy_com();
        let eng_gbp = AnalyticCrossAssetLgmComEngine::try_new(cam3.clone(), 0, 2).unwrap();
        let (te, tf) = (1.5, 2.25);
        let f0 = 65.0;
        let k_eur = 64.0;
        let k_comp_gbp = (cam3.fx[0].spot0() / cam3.fx[1].spot0()) * f0 * 1.02;
        let q_fx = 0.88;

        let p_nat = eng_gbp
            .price(
                &curves3,
                f0,
                te,
                tf,
                k_eur,
                true,
                CrossAssetLgmComPayoffMode::Native,
            )
            .unwrap();
        let p_comp = eng_gbp
            .price(
                &curves3,
                f0,
                te,
                tf,
                k_comp_gbp,
                true,
                CrossAssetLgmComPayoffMode::Composite,
            )
            .unwrap();
        let p_qnt = eng_gbp
            .price(
                &curves3,
                f0,
                te,
                tf,
                k_eur,
                false,
                CrossAssetLgmComPayoffMode::Quanto {
                    fx_conversion_rate: q_fx,
                },
            )
            .unwrap();

        let prop3 = CrossAssetStepPropagator::new(&cam3, &curves3, &[0.0, 0.75, te]).unwrap();
        let (iz0, ifx1, ifx2, ic0) = (
            cam3.ir_state_idx(0),
            cam3.fx_state_idx(0),
            cam3.fx_state_idx(1),
            cam3.com_state_idx(0),
        );
        let flat3 = FlatComForwardCurve::try_new(f0).unwrap();
        let fc = CamImpliedComForwardCurve::try_new(&cam3, 0, &flat3, te, 0.0).unwrap();
        let (beta, var0, mu_ir) = (
            fc.beta(tf).unwrap(),
            cam3.com[0].integrated_forward_variance(0.0, te, tf),
            fc.ir_convexity_drift(tf).unwrap(),
        );
        let fx_gbpusd0 = cam3.fx[1].spot0();
        let (q_mean, q_se) = run_rqmc_64k(&prop3, 2026_3301, |st| {
            let inv_n0 = 1.0 / cam3.ir[0].numeraire(&dom, te, st[iz0]);
            let eurusd = st[ifx1].exp();
            let gbpusd = st[ifx2].exp();
            let eurgbp = eurusd / gbpusd;
            let f_t = f0 * (beta * st[ic0] - 0.5 * var0 + mu_ir).exp();
            // Discount GBP payoff via GBPUSD / N_0, then convert USD PV to GBP by dividing by GBPUSD(0):
            [
                (eurusd * (f_t - k_eur).max(0.0) * inv_n0) / fx_gbpusd0,
                (gbpusd * (eurgbp * f_t - k_comp_gbp).max(0.0) * inv_n0) / fx_gbpusd0,
                (gbpusd * q_fx * (k_eur - f_t).max(0.0) * inv_n0) / fx_gbpusd0,
            ]
        });
        for (lbl, mc, se, ex) in [
            ("3ccy Native", q_mean[0], q_se[0], p_nat),
            ("3ccy Composite", q_mean[1], q_se[1], p_comp),
            ("3ccy Quanto", q_mean[2], q_se[2], p_qnt),
        ] {
            let err = (mc - ex).abs();
            assert!(
                err < (4.0 * se).max(5e-3),
                "{lbl}: analytic={ex}, qmc={mc}, err={err}, se={se}"
            );
        }
    }

    // AD verification (Dual<1>, Dual2<1>, TapeVar) of Composite + Quanto engine sensitivities vs 4th-order FD:
    {
        let (cv0, fv0, kp0, rho0) = (0.27, 0.13, 0.30, -0.42);
        let (te, tf) = (1.75, 2.75);
        let (f0_f, k_comp, k_qnt, qfx) = (59.0, 69.0, 57.0, 1.25);

        let eval_f = |cv: f64, fv: f64, kp: f64, rho: f64| -> f64 {
            let dc = sample_dom_curve::<f64>();
            let fc = sample_for_curve::<f64>();
            let cs: [&dyn YieldTermStructure<f64>; 2] = [&dc, &fc];
            let eng = AnalyticCrossAssetLgmComEngine::try_new(
                sample_cam_ir_fx_com::<f64>(cv, fv, kp, rho),
                1,
                0,
            )
            .unwrap();
            eng.price(
                &cs,
                f0_f,
                te,
                tf,
                k_comp,
                true,
                CrossAssetLgmComPayoffMode::Composite,
            )
            .unwrap()
                + eng
                    .price(
                        &cs,
                        f0_f,
                        te,
                        tf,
                        k_qnt,
                        false,
                        CrossAssetLgmComPayoffMode::Quanto {
                            fx_conversion_rate: qfx,
                        },
                    )
                    .unwrap()
        };
        let h = 1e-4;
        let fd_cv = fd4_first(|x| eval_f(x, fv0, kp0, rho0), cv0, h);
        let fd_cv2 = fd4_second(|x| eval_f(x, fv0, kp0, rho0), cv0, h);
        let fd_fv = fd4_first(|x| eval_f(cv0, x, kp0, rho0), fv0, h);
        let fd_kp = fd4_first(|x| eval_f(cv0, fv0, x, rho0), kp0, h);
        let fd_rho = fd4_first(|x| eval_f(cv0, fv0, kp0, x), rho0, h);

        // Dual2<1> for com_vol:
        let d2_cv = {
            let dc = sample_dom_curve::<Dual2<1>>();
            let fc = sample_for_curve::<Dual2<1>>();
            let cs: [&dyn YieldTermStructure<Dual2<1>>; 2] = [&dc, &fc];
            let eng = AnalyticCrossAssetLgmComEngine::try_new(
                sample_cam_ir_fx_com::<Dual2<1>>(
                    Dual2::variable(cv0, 0),
                    Dual2::from_f64(fv0),
                    Dual2::from_f64(kp0),
                    Dual2::from_f64(rho0),
                ),
                1,
                0,
            )
            .unwrap();
            eng.price(
                &cs,
                Dual2::from_f64(f0_f),
                te,
                tf,
                Dual2::from_f64(k_comp),
                true,
                CrossAssetLgmComPayoffMode::Composite,
            )
            .unwrap()
                + eng
                    .price(
                        &cs,
                        Dual2::from_f64(f0_f),
                        te,
                        tf,
                        Dual2::from_f64(k_qnt),
                        false,
                        CrossAssetLgmComPayoffMode::Quanto {
                            fx_conversion_rate: Dual2::from_f64(qfx),
                        },
                    )
                    .unwrap()
        };
        assert!((d2_cv.d1[0] - fd_cv).abs() < 1e-8);
        assert!((d2_cv.d2[0][0] - fd_cv2).abs() < 1e-6);

        // TapeVar reverse AD across all 4 parameters simultaneously:
        let guard = TapeScope::guard();
        let [cv_t, fv_t, kp_t, rho_t] =
            TapeScope::with_active(|t| [t.input(cv0), t.input(fv0), t.input(kp0), t.input(rho0)]);
        let dc = sample_dom_curve::<TapeVar>();
        let fc = sample_for_curve::<TapeVar>();
        let cs: [&dyn YieldTermStructure<TapeVar>; 2] = [&dc, &fc];
        let eng = AnalyticCrossAssetLgmComEngine::try_new(
            sample_cam_ir_fx_com::<TapeVar>(cv_t, fv_t, kp_t, rho_t),
            1,
            0,
        )
        .unwrap();
        let out = eng
            .price(
                &cs,
                TapeVar::from_f64(f0_f),
                te,
                tf,
                TapeVar::from_f64(k_comp),
                true,
                CrossAssetLgmComPayoffMode::Composite,
            )
            .unwrap()
            + eng
                .price(
                    &cs,
                    TapeVar::from_f64(f0_f),
                    te,
                    tf,
                    TapeVar::from_f64(k_qnt),
                    false,
                    CrossAssetLgmComPayoffMode::Quanto {
                        fx_conversion_rate: TapeVar::from_f64(qfx),
                    },
                )
                .unwrap();
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(out);
        assert!((adj.gradient(cv_t) - fd_cv).abs() < 1e-8);
        assert!((adj.gradient(fv_t) - fd_fv).abs() < 1e-8);
        assert!((adj.gradient(kp_t) - fd_kp).abs() < 1e-8);
        assert!((adj.gradient(rho_t) - fd_rho).abs() < 1e-8);
        tape.clear();
    }
}

#[test]
fn calibrate_cam_com_vols_repricing_ift_jacobians_and_tape_rollback() {
    let dom = sample_dom_curve::<f64>();
    let ir_dom = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 3.0],
        vec![0.04, 0.03, 0.025],
        vec![0.011, 0.013, 0.012],
    )
    .unwrap();
    let kappa0 = 0.42_f64;
    let rho0 = 0.34_f64;

    // -------------------------------------------------------------------------
    // 1. Spot/at-delivery (delivery == expiry) 4-pillar calibration + Dual/Dual2/TapeVar IFT Jacobian
    // -------------------------------------------------------------------------
    let spot_expiries = [0.5, 1.25, 2.5, 4.0];
    let spot_fwds = [76.0, 78.5, 81.0, 83.5];
    let spot_mkt_vols = [0.24, 0.27, 0.255, 0.28];
    let spot_quotes: Vec<ComOptionQuote<f64>> = (0..4)
        .map(|i| {
            if i % 2 == 0 {
                ComOptionQuote::atm_black_vol(
                    spot_expiries[i],
                    spot_expiries[i],
                    spot_fwds[i],
                    spot_mkt_vols[i],
                )
            } else {
                ComOptionQuote::black_vol(
                    spot_expiries[i],
                    spot_expiries[i],
                    spot_fwds[i],
                    spot_fwds[i] * 1.08,
                    false,
                    spot_mkt_vols[i],
                )
            }
        })
        .collect();

    let cal_spot = calibrate_cam_com_vols(0, kappa0, &dom, &ir_dom, rho0, &spot_quotes).unwrap();
    assert_eq!(cal_spot.knot_times(), &[0.5, 1.25, 2.5]);
    assert_eq!(cal_spot.vols().len(), 4);

    // Exact repricing (< 1e-12) via AnalyticCrossAssetLgmComEngine:
    let cam_spot = CrossAssetModel::try_new(
        vec![ir_dom.clone()],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![cal_spot.clone()],
        vec![vec![1.0, rho0], vec![rho0, 1.0]],
    )
    .unwrap();
    let eng_spot = AnalyticCrossAssetLgmComEngine::try_native(cam_spot.clone(), 0).unwrap();
    for q in &spot_quotes {
        let k = q.strike.unwrap_or(q.forward);
        let ComOptionQuoteKind::BlackVol(v_mkt) = q.quote else {
            unreachable!()
        };
        let pv_mkt = black76_price(
            q.forward,
            k,
            v_mkt,
            q.expiry,
            dom.discount_factor(q.expiry),
            q.is_call,
        );
        let val = eng_spot
            .valuation(
                &[&dom],
                q.forward,
                q.expiry,
                q.delivery,
                k,
                q.is_call,
                CrossAssetLgmComPayoffMode::Native,
            )
            .unwrap();
        assert!((val.implied_vol - v_mkt).abs() < 1e-13);
        assert!(
            (val.price - pv_mkt).abs() < 1e-12,
            "spot repricing error at T={}: {} vs {}",
            q.expiry,
            val.price,
            pv_mkt
        );
    }

    // -------------------------------------------------------------------------
    // 2. Forward/futures (delivery > expiry) coupled IR-COM calibration (ATM, OTM call, ITM put, Price)
    // -------------------------------------------------------------------------
    let fwd_expiries = [0.5, 1.25, 2.25, 3.5];
    let fwd_deliveries = [1.0, 2.0, 3.25, 4.75];
    let fwd_levels = [76.5, 79.0, 81.5, 84.0];
    let fwd_strikes = [None, Some(84.0), Some(77.0), Some(86.0)];
    let fwd_calls = [true, true, false, true];
    let fwd_mkt_vols = [0.22, 0.25, 0.24, 0.26];

    let build_fwd_quotes =
        |vols: [f64; 4], price3_override: Option<f64>| -> Vec<ComOptionQuote<f64>> {
            (0..4)
                .map(|i| {
                    let k = fwd_strikes[i].unwrap_or(fwd_levels[i]);
                    if i == 3 {
                        let pv = price3_override.unwrap_or_else(|| {
                            black76_price(
                                fwd_levels[i],
                                k,
                                vols[i],
                                fwd_expiries[i],
                                dom.discount_factor(fwd_expiries[i]),
                                fwd_calls[i],
                            )
                        });
                        ComOptionQuote::price(
                            fwd_expiries[i],
                            fwd_deliveries[i],
                            fwd_levels[i],
                            fwd_strikes[i],
                            fwd_calls[i],
                            pv,
                        )
                    } else {
                        ComOptionQuote {
                            expiry: fwd_expiries[i],
                            delivery: fwd_deliveries[i],
                            forward: fwd_levels[i],
                            strike: fwd_strikes[i],
                            is_call: fwd_calls[i],
                            quote: ComOptionQuoteKind::BlackVol(vols[i]),
                        }
                    }
                })
                .collect()
        };

    // Test both positive and negative IR-COM correlation:
    for rho_test in [rho0, -0.35] {
        let quotes = build_fwd_quotes(fwd_mkt_vols, None);
        let cal_fwd = calibrate_cam_com_vols(0, kappa0, &dom, &ir_dom, rho_test, &quotes).unwrap();

        // Also verify calibrate_cam_com_vols_in_place:
        let mut cam_ip = CrossAssetModel::try_new(
            vec![ir_dom.clone()],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![ComSchwartzComponent::constant(0, kappa0, 0.20).unwrap()],
            vec![vec![1.0, rho_test], vec![rho_test, 1.0]],
        )
        .unwrap();
        calibrate_cam_com_vols_in_place(&mut cam_ip, 0, &dom, &quotes).unwrap();
        assert_eq!(cam_ip.com[0], cal_fwd);

        let eng_fwd = AnalyticCrossAssetLgmComEngine::try_native(cam_ip, 0).unwrap();
        for q in &quotes {
            let k = q.strike.unwrap_or(q.forward);
            let target_pv = match q.quote {
                ComOptionQuoteKind::BlackVol(v) => black76_price(
                    q.forward,
                    k,
                    v,
                    q.expiry,
                    dom.discount_factor(q.expiry),
                    q.is_call,
                ),
                ComOptionQuoteKind::Price(p) => p,
            };
            let model_pv = eng_fwd
                .price(
                    &[&dom],
                    q.forward,
                    q.expiry,
                    q.delivery,
                    k,
                    q.is_call,
                    CrossAssetLgmComPayoffMode::Native,
                )
                .unwrap();
            assert!(
                (model_pv - target_pv).abs() < 1e-12,
                "fwd repricing failed (rho={rho_test}, Te={}, Tf={}): model={model_pv}, target={target_pv}",
                q.expiry,
                q.delivery
            );
        }
    }

    // -------------------------------------------------------------------------
    // 3. Full Dual<4>, Dual2<4>, and TapeVar IFT Vega Jacobian & Hessian vs 4th-order central FD
    //    for BOTH spot (Branch 1) and coupled forward/futures (Branch 2)!
    // -------------------------------------------------------------------------
    let eval_cal_generic = |is_fwd: bool, v_in: [Dual2<4>; 4]| -> Vec<Dual2<4>> {
        let dom_g = sample_dom_curve::<Dual2<4>>();
        let ir_g = IrLgm1fParametrization::from_hull_white_piecewise(
            vec![1.0, 3.0],
            vec![
                Dual2::from_f64(0.04),
                Dual2::from_f64(0.03),
                Dual2::from_f64(0.025),
            ],
            vec![
                Dual2::from_f64(0.011),
                Dual2::from_f64(0.013),
                Dual2::from_f64(0.012),
            ],
        )
        .unwrap();
        let qs: Vec<ComOptionQuote<Dual2<4>>> = if !is_fwd {
            (0..4)
                .map(|i| {
                    ComOptionQuote::atm_black_vol(
                        spot_expiries[i],
                        spot_expiries[i],
                        Dual2::from_f64(spot_fwds[i]),
                        v_in[i],
                    )
                })
                .collect()
        } else {
            (0..4)
                .map(|i| {
                    let f = Dual2::from_f64(fwd_levels[i]);
                    let k = fwd_strikes[i].map(Dual2::from_f64);
                    if i == 3 {
                        let pv = black76_price(
                            f,
                            k.unwrap(),
                            v_in[i],
                            Dual2::from_f64(fwd_expiries[i]),
                            dom_g.discount_factor(fwd_expiries[i]),
                            fwd_calls[i],
                        );
                        ComOptionQuote::price(
                            fwd_expiries[i],
                            fwd_deliveries[i],
                            f,
                            k,
                            fwd_calls[i],
                            pv,
                        )
                    } else {
                        ComOptionQuote {
                            expiry: fwd_expiries[i],
                            delivery: fwd_deliveries[i],
                            forward: f,
                            strike: k,
                            is_call: fwd_calls[i],
                            quote: ComOptionQuoteKind::BlackVol(v_in[i]),
                        }
                    }
                })
                .collect()
        };
        calibrate_cam_com_vols(
            0,
            Dual2::from_f64(kappa0),
            &dom_g,
            &ir_g,
            Dual2::from_f64(rho0),
            &qs,
        )
        .unwrap()
        .vols()
        .to_vec()
    };

    for is_fwd in [false, true] {
        let base_vols = if is_fwd { fwd_mkt_vols } else { spot_mkt_vols };
        let eval_primal = |vols: [f64; 4]| -> Vec<f64> {
            let qs: Vec<ComOptionQuote<f64>> = if !is_fwd {
                (0..4)
                    .map(|i| {
                        ComOptionQuote::atm_black_vol(
                            spot_expiries[i],
                            spot_expiries[i],
                            spot_fwds[i],
                            vols[i],
                        )
                    })
                    .collect()
            } else {
                build_fwd_quotes(vols, None)
            };
            calibrate_cam_com_vols(0, kappa0, &dom, &ir_dom, rho0, &qs)
                .unwrap()
                .vols()
                .to_vec()
        };

        // Dual<4> Jacobian:
        let dual_vols = {
            let dom_d = sample_dom_curve::<Dual<4>>();
            let ir_d = IrLgm1fParametrization::from_hull_white_piecewise(
                vec![1.0, 3.0],
                vec![
                    Dual::from_f64(0.04),
                    Dual::from_f64(0.03),
                    Dual::from_f64(0.025),
                ],
                vec![
                    Dual::from_f64(0.011),
                    Dual::from_f64(0.013),
                    Dual::from_f64(0.012),
                ],
            )
            .unwrap();
            let v_d = [
                Dual::variable(base_vols[0], 0),
                Dual::variable(base_vols[1], 1),
                Dual::variable(base_vols[2], 2),
                Dual::variable(base_vols[3], 3),
            ];
            let qs: Vec<ComOptionQuote<Dual<4>>> = if !is_fwd {
                (0..4)
                    .map(|i| {
                        ComOptionQuote::atm_black_vol(
                            spot_expiries[i],
                            spot_expiries[i],
                            Dual::from_f64(spot_fwds[i]),
                            v_d[i],
                        )
                    })
                    .collect()
            } else {
                (0..4)
                    .map(|i| {
                        let f = Dual::from_f64(fwd_levels[i]);
                        let k = fwd_strikes[i].map(Dual::from_f64);
                        if i == 3 {
                            let pv = black76_price(
                                f,
                                k.unwrap(),
                                v_d[i],
                                Dual::from_f64(fwd_expiries[i]),
                                dom_d.discount_factor(fwd_expiries[i]),
                                fwd_calls[i],
                            );
                            ComOptionQuote::price(
                                fwd_expiries[i],
                                fwd_deliveries[i],
                                f,
                                k,
                                fwd_calls[i],
                                pv,
                            )
                        } else {
                            ComOptionQuote {
                                expiry: fwd_expiries[i],
                                delivery: fwd_deliveries[i],
                                forward: f,
                                strike: k,
                                is_call: fwd_calls[i],
                                quote: ComOptionQuoteKind::BlackVol(v_d[i]),
                            }
                        }
                    })
                    .collect()
            };
            calibrate_cam_com_vols(
                0,
                Dual::from_f64(kappa0),
                &dom_d,
                &ir_d,
                Dual::from_f64(rho0),
                &qs,
            )
            .unwrap()
            .vols()
            .to_vec()
        };

        // Dual2<4> Jacobian & Hessian:
        let d2_vols = eval_cal_generic(
            is_fwd,
            [
                Dual2::variable(base_vols[0], 0),
                Dual2::variable(base_vols[1], 1),
                Dual2::variable(base_vols[2], 2),
                Dual2::variable(base_vols[3], 3),
            ],
        );

        // TapeVar reverse-mode Jacobian:
        let mut tape_jac = [[0.0_f64; 4]; 4];
        for (row, jac_row) in tape_jac.iter_mut().enumerate() {
            let guard = TapeScope::guard();
            let v_t = TapeScope::with_active(|t| {
                [
                    t.input(base_vols[0]),
                    t.input(base_vols[1]),
                    t.input(base_vols[2]),
                    t.input(base_vols[3]),
                ]
            });
            let dom_t = sample_dom_curve::<TapeVar>();
            let ir_t = IrLgm1fParametrization::from_hull_white_piecewise(
                vec![1.0, 3.0],
                vec![
                    TapeVar::from_f64(0.04),
                    TapeVar::from_f64(0.03),
                    TapeVar::from_f64(0.025),
                ],
                vec![
                    TapeVar::from_f64(0.011),
                    TapeVar::from_f64(0.013),
                    TapeVar::from_f64(0.012),
                ],
            )
            .unwrap();
            let qs: Vec<ComOptionQuote<TapeVar>> = if !is_fwd {
                (0..4)
                    .map(|i| {
                        ComOptionQuote::atm_black_vol(
                            spot_expiries[i],
                            spot_expiries[i],
                            TapeVar::from_f64(spot_fwds[i]),
                            v_t[i],
                        )
                    })
                    .collect()
            } else {
                (0..4)
                    .map(|i| {
                        let f = TapeVar::from_f64(fwd_levels[i]);
                        let k = fwd_strikes[i].map(TapeVar::from_f64);
                        if i == 3 {
                            let pv = black76_price(
                                f,
                                k.unwrap(),
                                v_t[i],
                                TapeVar::from_f64(fwd_expiries[i]),
                                dom_t.discount_factor(fwd_expiries[i]),
                                fwd_calls[i],
                            );
                            ComOptionQuote::price(
                                fwd_expiries[i],
                                fwd_deliveries[i],
                                f,
                                k,
                                fwd_calls[i],
                                pv,
                            )
                        } else {
                            ComOptionQuote {
                                expiry: fwd_expiries[i],
                                delivery: fwd_deliveries[i],
                                forward: f,
                                strike: k,
                                is_call: fwd_calls[i],
                                quote: ComOptionQuoteKind::BlackVol(v_t[i]),
                            }
                        }
                    })
                    .collect()
            };
            let out = calibrate_cam_com_vols(
                0,
                TapeVar::from_f64(kappa0),
                &dom_t,
                &ir_t,
                TapeVar::from_f64(rho0),
                &qs,
            )
            .unwrap()
            .vols()[row];
            let mut tape = guard.stop().unwrap();
            let adj = tape.gradient_from(out);
            for (col, slot) in jac_row.iter_mut().enumerate() {
                *slot = adj.gradient(v_t[col]);
            }
            tape.clear();
        }

        // Compare every entry of the 4x4 Jacobian and 4x4x4 Hessian against 4th-order central FD:
        let h1 = 1e-4;
        let h2 = 5e-4;
        for row in 0..4 {
            for col in 0..4 {
                let fd1 = fd4_first(
                    |x| {
                        let mut v = base_vols;
                        v[col] = x;
                        eval_primal(v)[row]
                    },
                    base_vols[col],
                    h1,
                );
                if col > row {
                    // Strictly lower triangular:
                    assert_eq!(dual_vols[row].d[col], 0.0);
                    assert_eq!(d2_vols[row].d1[col], 0.0);
                    assert_eq!(tape_jac[row][col], 0.0);
                }
                assert!(
                    (dual_vols[row].d[col] - fd1).abs() < 1e-8,
                    "Dual J[{row},{col}] (fwd={is_fwd}): {} vs {fd1}",
                    dual_vols[row].d[col]
                );
                assert!(
                    (d2_vols[row].d1[col] - fd1).abs() < 1e-8,
                    "Dual2 d1[{row},{col}] (fwd={is_fwd}): {} vs {fd1}",
                    d2_vols[row].d1[col]
                );
                assert!(
                    (tape_jac[row][col] - dual_vols[row].d[col]).abs() < 1e-11,
                    "TapeVar J[{row},{col}] (fwd={is_fwd}): {} vs {}",
                    tape_jac[row][col],
                    dual_vols[row].d[col]
                );

                // Diagonal & off-diagonal second derivatives in Dual2:
                for col2 in col..=row {
                    let fd2 = if col == col2 {
                        fd4_second(
                            |x| {
                                let mut v = base_vols;
                                v[col] = x;
                                eval_primal(v)[row]
                            },
                            base_vols[col],
                            h2,
                        )
                    } else {
                        fd4_mixed(
                            |x, y| {
                                let mut v = base_vols;
                                v[col] = x;
                                v[col2] = y;
                                eval_primal(v)[row]
                            },
                            base_vols[col],
                            base_vols[col2],
                            h2,
                        )
                    };
                    assert!(
                        (d2_vols[row].d2[col][col2] - fd2).abs() < 1e-5,
                        "Dual2 H[{row}][{col},{col2}] (fwd={is_fwd}): {} vs {fd2}",
                        d2_vols[row].d2[col][col2]
                    );
                }
            }
        }
    }

    // Sensitivity wrt rho at rho = 0.0 (must stay exact even when primal rho == 0):
    {
        let qs_f = build_fwd_quotes(fwd_mkt_vols, None);
        let fd_rho0 = fd4_first(
            |r| {
                calibrate_cam_com_vols(0, kappa0, &dom, &ir_dom, r, &qs_f)
                    .unwrap()
                    .vols()[1]
            },
            0.0,
            1e-4,
        );
        let dom_d = sample_dom_curve::<Dual<1>>();
        let ir_d = IrLgm1fParametrization::from_hull_white_piecewise(
            vec![1.0, 3.0],
            vec![
                Dual::from_f64(0.04),
                Dual::from_f64(0.03),
                Dual::from_f64(0.025),
            ],
            vec![
                Dual::from_f64(0.011),
                Dual::from_f64(0.013),
                Dual::from_f64(0.012),
            ],
        )
        .unwrap();
        let qs_d: Vec<ComOptionQuote<Dual<1>>> = (0..2)
            .map(|i| ComOptionQuote {
                expiry: fwd_expiries[i],
                delivery: fwd_deliveries[i],
                forward: Dual::from_f64(fwd_levels[i]),
                strike: fwd_strikes[i].map(Dual::from_f64),
                is_call: fwd_calls[i],
                quote: ComOptionQuoteKind::BlackVol(Dual::from_f64(fwd_mkt_vols[i])),
            })
            .collect();
        let d_rho0 = calibrate_cam_com_vols(
            0,
            Dual::from_f64(kappa0),
            &dom_d,
            &ir_d,
            Dual::variable(0.0, 0),
            &qs_d,
        )
        .unwrap()
        .vols()[1];
        assert!(fd_rho0.abs() > 1e-4);
        assert!((d_rho0.d[0] - fd_rho0).abs() < 1e-8);
    }

    // -------------------------------------------------------------------------
    // 4. Calendar arbitrage, extreme-state / NaN-lane guards, and TapeScope::rollback_on_err leak test
    // -------------------------------------------------------------------------
    // Calendar arbitrage on both spot (Branch 1) and forward (Branch 2):
    let arb_spot = vec![
        ComOptionQuote::atm_black_vol(1.0, 1.0, 80.0, 0.30),
        ComOptionQuote::atm_black_vol(2.0, 2.0, 80.0, 0.12),
    ];
    assert_eq!(
        calibrate_cam_com_vols(0, kappa0, &dom, &ir_dom, rho0, &arb_spot),
        Err(CrossAssetError::CalendarArbitrage {
            step: 1,
            expiry: 2.0
        })
    );
    let arb_fwd = vec![
        ComOptionQuote::atm_black_vol(1.0, 1.5, 80.0, 0.32),
        ComOptionQuote::atm_black_vol(2.0, 2.5, 80.0, 0.10),
    ];
    assert_eq!(
        calibrate_cam_com_vols(0, kappa0, &dom, &ir_dom, rho0, &arb_fwd),
        Err(CrossAssetError::CalendarArbitrage {
            step: 1,
            expiry: 2.0
        })
    );

    // Non-finite Dual tangent lane guard:
    let nan_lane = Dual::<1> {
        val: 0.25,
        d: [f64::NAN],
    };
    let dom_d = sample_dom_curve::<Dual<1>>();
    let ir_d = IrLgm1fParametrization::from_hull_white_constant(
        Dual::from_f64(0.03),
        Dual::from_f64(0.01),
    )
    .unwrap();
    assert!(matches!(
        calibrate_cam_com_vols(
            0,
            Dual::from_f64(0.4),
            &dom_d,
            &ir_d,
            Dual::from_f64(0.2),
            &[ComOptionQuote::atm_black_vol(
                1.0,
                1.0,
                Dual::from_f64(80.0),
                nan_lane
            )],
        ),
        Err(CrossAssetError::NegativeVolatility(_) | CrossAssetError::NonFiniteInput(_))
    ));

    // Active TapeScope::rollback_on_err leak test across calibrator, forward curve, vol, and engine:
    {
        let guard = TapeScope::guard();
        let [v1, v2, k_t, r_t, z_t] = TapeScope::with_active(|t| {
            [
                t.input(0.32),
                t.input(0.10),
                t.input(kappa0),
                t.input(rho0),
                t.input(0.15),
            ]
        });
        let dom_t = sample_dom_curve::<TapeVar>();
        let ir_t = IrLgm1fParametrization::from_hull_white_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
        )
        .unwrap();
        let com_t = ComSchwartzComponent::constant(0, k_t, v1).unwrap();
        let cam_t = CrossAssetModel::try_new(
            vec![ir_t.clone()],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![com_t],
            vec![vec![TapeVar::one(), r_t], vec![r_t, TapeVar::one()]],
        )
        .unwrap();
        let fc_init = FlatComForwardCurve::try_new(TapeVar::from_f64(80.0)).unwrap();
        let fc_t = CamImpliedComForwardCurve::try_new(&cam_t, 0, &fc_init, 1.0, z_t).unwrap();
        let cv_t = CamImpliedComVol::try_new(&cam_t, 0, 1.0).unwrap();
        let eng_t = AnalyticCrossAssetLgmComEngine::try_native(cam_t.clone(), 0).unwrap();

        let before_len = TapeScope::with_active(|t| t.len());

        // (a) Calibrator fails at step 1 AFTER step 0 allocates tape ops (both Branch 1 and Branch 2):
        assert!(matches!(
            calibrate_cam_com_vols(
                0,
                k_t,
                &dom_t,
                &ir_t,
                r_t,
                &[
                    ComOptionQuote::atm_black_vol(1.0, 1.0, TapeVar::from_f64(80.0), v1),
                    ComOptionQuote::atm_black_vol(2.0, 2.0, TapeVar::from_f64(80.0), v2),
                ],
            ),
            Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before_len);

        assert!(matches!(
            calibrate_cam_com_vols(
                0,
                k_t,
                &dom_t,
                &ir_t,
                r_t,
                &[
                    ComOptionQuote::atm_black_vol(1.0, 1.6, TapeVar::from_f64(80.0), v1),
                    ComOptionQuote::atm_black_vol(2.0, 2.6, TapeVar::from_f64(80.0), v2),
                ],
            ),
            Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before_len);

        let mut unchanged = cam_t.clone();
        let quotes = [
            ComOptionQuote::atm_black_vol(1., 1.6, TapeVar::from_f64(80.), v1),
            ComOptionQuote::atm_black_vol(2., 2.6, TapeVar::from_f64(80.), v2),
        ];
        assert!(matches!(
            calibrate_cam_com_vols_in_place(&mut unchanged, 0, &dom_t, &quotes),
            Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
        ));
        assert_eq!(unchanged.com, cam_t.com);
        assert!(unchanged.com[0].kappa().shares_recorded_node(&k_t));
        assert!(unchanged.com[0].vols()[0].shares_recorded_node(&v1));
        assert_eq!(TapeScope::with_active(|t| t.len()), before_len);

        // (b) Forward curve rejects maturity < horizon and extreme non-representable state_z:
        assert!(fc_t.forward_price(0.5).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before_len);

        let extreme_fc =
            CamImpliedComForwardCurve::try_new(&cam_t, 0, &fc_init, 1.0, z_t + 1000.0).unwrap();
        let len_after_extreme_ctor = TapeScope::with_active(|t| t.len());
        assert!(extreme_fc.forward_price(1.5).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), len_after_extreme_ctor);

        // (c) Implied vol rejects delivery < expiry:
        assert!(cv_t.implied_vol_for_delivery(2.0, 1.5).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), len_after_extreme_ctor);

        // (d) Engine rejects invalid quanto fx_conversion_rate and extreme state:
        assert!(
            eng_t
                .price(
                    &[&dom_t],
                    TapeVar::from_f64(80.0),
                    1.5,
                    2.0,
                    TapeVar::from_f64(80.0),
                    true,
                    CrossAssetLgmComPayoffMode::Quanto {
                        fx_conversion_rate: TapeVar::from_f64(-1.0),
                    },
                )
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_after_extreme_ctor);

        for shift in [2000.0_f64, -2000.0_f64] {
            let mut bad_state = cam_t.initial_state();
            bad_state[cam_t.com_state_idx(0)] = z_t + shift;
            let len_after_bad_state = TapeScope::with_active(|t| t.len());
            assert!(
                eng_t
                    .price_conditional(
                        &[&dom_t],
                        TapeVar::from_f64(80.0),
                        1.0,
                        1.5,
                        2.0,
                        &bad_state,
                        TapeVar::from_f64(80.0),
                        true,
                        CrossAssetLgmComPayoffMode::Native,
                    )
                    .is_err()
            );
            assert_eq!(TapeScope::with_active(|t| t.len()), len_after_bad_state);
        }

        let mut tape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn cam_com_calibration_dip_zero_strip_high_kappa_and_nan_forward_regressions() {
    let dom = sample_dom_curve::<f64>();

    // Helper: generate exact native CAM option prices (discounted) for given true Schwartz vols.
    let model_prices = |ir: &IrLgm1fParametrization<f64>,
                        kappa: f64,
                        rho: f64,
                        knots: Vec<f64>,
                        vols: Vec<f64>,
                        specs: &[(f64, f64, f64, f64, bool)]|
     -> Vec<f64> {
        let com = ComSchwartzComponent::piecewise(0, kappa, knots, vols).unwrap();
        let cam = CrossAssetModel::try_new(
            vec![ir.clone()],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![com],
            vec![vec![1.0, rho], vec![rho, 1.0]],
        )
        .unwrap();
        let eng = AnalyticCrossAssetLgmComEngine::try_native(cam, 0).unwrap();
        specs
            .iter()
            .map(|&(te, tf, fwd, k, is_call)| {
                eng.price(
                    &[&dom],
                    fwd,
                    te,
                    tf,
                    k,
                    is_call,
                    CrossAssetLgmComPayoffMode::Native,
                )
                .unwrap()
            })
            .collect()
    };

    // -------------------------------------------------------------------------
    // 2-pillar ATM Call (rho < 0) and ATM Put (rho > 0) inside the
    // initial timing-convexity dip (s_1 > s_min, P(s_1) < P(0)).
    // -------------------------------------------------------------------------
    let ir_dip2 = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.018).unwrap();
    for (is_call, rho, true_vols) in [
        (true, -0.45_f64, vec![0.35_f64, 0.006]),
        (false, 0.45_f64, vec![0.32_f64, 0.006]),
    ] {
        let specs = [
            (1.0, 2.5, 80.0, 80.0, is_call),
            (2.0, 3.5, 80.0, 80.0, is_call),
        ];
        let pvs = model_prices(&ir_dip2, 0.20, rho, vec![1.0], true_vols.clone(), &specs);
        let quotes: Vec<ComOptionQuote<f64>> = specs
            .iter()
            .zip(&pvs)
            .map(|(&(te, tf, fwd, k, call), &pv)| {
                let iv = implied_black_vol(fwd, k, te, pv / dom.discount_factor(te), call).unwrap();
                ComOptionQuote::black_vol(te, tf, fwd, k, call, iv)
            })
            .collect();
        let cal = calibrate_cam_com_vols(0, 0.20, &dom, &ir_dip2, rho, &quotes).unwrap();
        assert!(
            (cal.vols()[0] - true_vols[0]).abs() < 1e-12,
            "step-0 mismatch (call={is_call}): {} vs {}",
            cal.vols()[0],
            true_vols[0]
        );
        assert!(
            (cal.vols()[1] - true_vols[1]).abs() < 1e-11,
            "step-1 dip mismatch (call={is_call}): {} vs {}",
            cal.vols()[1],
            true_vols[1]
        );
        let repriced = model_prices(&ir_dip2, 0.20, rho, vec![1.0], cal.vols().to_vec(), &specs);
        for (a, b) in repriced.iter().zip(&pvs) {
            assert!((a - b).abs() < 1e-12);
        }

        // Verify Dual<2> IFT Jacobian on the dip root matches 4th-order central FD:
        let iv0 = match quotes[0].quote {
            ComOptionQuoteKind::BlackVol(v) => v,
            _ => unreachable!(),
        };
        let iv1 = match quotes[1].quote {
            ComOptionQuoteKind::BlackVol(v) => v,
            _ => unreachable!(),
        };
        let dom_d = sample_dom_curve::<Dual<2>>();
        let ir_d = IrLgm1fParametrization::from_hull_white_constant(
            Dual::from_f64(0.03),
            Dual::from_f64(0.018),
        )
        .unwrap();
        let qs_d = vec![
            ComOptionQuote::black_vol(
                1.0,
                2.5,
                Dual::from_f64(80.0),
                Dual::from_f64(80.0),
                is_call,
                Dual::variable(iv0, 0),
            ),
            ComOptionQuote::black_vol(
                2.0,
                3.5,
                Dual::from_f64(80.0),
                Dual::from_f64(80.0),
                is_call,
                Dual::variable(iv1, 1),
            ),
        ];
        let cal_d = calibrate_cam_com_vols(
            0,
            Dual::from_f64(0.20),
            &dom_d,
            &ir_d,
            Dual::from_f64(rho),
            &qs_d,
        )
        .unwrap();
        let fd_d1 = fd4_first(
            |v1| {
                let mut qs = quotes.clone();
                qs[1].quote = ComOptionQuoteKind::BlackVol(v1);
                calibrate_cam_com_vols(0, 0.20, &dom, &ir_dip2, rho, &qs)
                    .unwrap()
                    .vols()[1]
            },
            iv1,
            1e-7,
        );
        assert!(
            (cal_d.vols()[1].d[1] - fd_d1).abs() < 1e-4 * cal_d.vols()[1].d[1].abs().max(1.0),
            "Dual dip sensitivity mismatch (call={is_call}): {} vs {fd_d1}",
            cal_d.vols()[1].d[1]
        );
    }

    // Confirm true calendar arbitrage strictly below P(s_min) and degenerate vega at P(s_min):
    {
        let specs = [(1.0, 2.5, 80.0, 80.0, true), (2.0, 3.5, 80.0, 80.0, true)];
        let pvs = model_prices(&ir_dip2, 0.20, -0.45, vec![1.0], vec![0.35, 0.0045], &specs);
        let arb_quotes = vec![
            ComOptionQuote::price(1.0, 2.5, 80.0, Some(80.0), true, pvs[0]),
            ComOptionQuote::price(2.0, 3.5, 80.0, Some(80.0), true, pvs[1] - 1e-2),
        ];
        assert_eq!(
            calibrate_cam_com_vols(0, 0.20, &dom, &ir_dip2, -0.45, &arb_quotes),
            Err(CrossAssetError::CalendarArbitrage {
                step: 1,
                expiry: 2.0
            })
        );

        // Locate s_min via golden-section search on model price and verify degenerate-vega guard:
        let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let (mut a, mut b) = (0.0_f64, 0.02_f64);
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let mut fc = model_prices(&ir_dip2, 0.20, -0.45, vec![1.0], vec![0.35, c], &specs)[1];
        let mut fd = model_prices(&ir_dip2, 0.20, -0.45, vec![1.0], vec![0.35, d], &specs)[1];
        for _ in 0..80 {
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = model_prices(&ir_dip2, 0.20, -0.45, vec![1.0], vec![0.35, c], &specs)[1];
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = model_prices(&ir_dip2, 0.20, -0.45, vec![1.0], vec![0.35, d], &specs)[1];
            }
        }
        let pv_min = fc.min(fd);
        let deg_quotes = vec![
            ComOptionQuote::price(1.0, 2.5, 80.0, Some(80.0), true, pvs[0]),
            ComOptionQuote::price(2.0, 3.5, 80.0, Some(80.0), true, pv_min),
        ];
        assert_eq!(
            calibrate_cam_com_vols(0, 0.20, &dom, &ir_dip2, -0.45, &deg_quotes),
            Err(CrossAssetError::CalibrationFailed {
                step: 1,
                reason: "degenerate commodity option vega at calibrated root",
            })
        );
    }

    // High prior variance call dip where h(u_d1min) < 0 < h(u_peak) (exercises psi(u) == vp0):
    {
        let ir_hi = IrLgm1fParametrization::from_hull_white_constant(0.01, 0.02).unwrap();
        let specs = [(1.0, 2.0, 80.0, 80.0, true), (2.0, 3.0, 80.0, 80.0, true)];
        let true_vols = vec![2.2, 0.25];
        let pvs = model_prices(&ir_hi, 0.02, -0.40, vec![1.0], true_vols.clone(), &specs);
        let quotes: Vec<ComOptionQuote<f64>> = specs
            .iter()
            .zip(&pvs)
            .map(|(&(te, tf, fwd, k, call), &pv)| {
                ComOptionQuote::price(te, tf, fwd, Some(k), call, pv)
            })
            .collect();
        let cal = calibrate_cam_com_vols(0, 0.02, &dom, &ir_hi, -0.40, &quotes).unwrap();
        assert!((cal.vols()[0] - true_vols[0]).abs() < 1e-11);
        assert!((cal.vols()[1] - true_vols[1]).abs() < 1e-11);
    }

    // Deep ITM call with strong negative rho where P'(s) <= 0 everywhere rejects cleanly:
    {
        let ir_neg = IrLgm1fParametrization::from_hull_white_constant(0.01, 0.08).unwrap();
        let q = [ComOptionQuote::price(
            1.0,
            8.0,
            500.0,
            Some(60.0),
            true,
            300.0 * dom.discount_factor(1.0),
        )];
        assert!(matches!(
            calibrate_cam_com_vols(0, 0.02, &dom, &ir_neg, -0.95, &q),
            Err(CrossAssetError::CalibrationFailed { step: 0, .. })
        ));
    }

    // -------------------------------------------------------------------------
    // 1-pillar (step = 0) ITM Call Price quote inside the dip
    // (P_undisc(0.35) < P(0) = F - K = 20.0).
    // -------------------------------------------------------------------------
    let ir_itm = IrLgm1fParametrization::from_hull_white_constant(0.01, 0.035).unwrap();
    {
        let specs = [(1.0, 6.0, 80.0, 60.0, true)];
        let pv = model_prices(&ir_itm, 0.02, -0.80, vec![], vec![0.35], &specs)[0];
        let undisc = pv / dom.discount_factor(1.0);
        assert!(
            undisc < 20.0,
            "expected ITM call inside dip: undisc={undisc}"
        );
        let q = [ComOptionQuote::price(1.0, 6.0, 80.0, Some(60.0), true, pv)];
        let cal = calibrate_cam_com_vols(0, 0.02, &dom, &ir_itm, -0.80, &q).unwrap();
        assert!(
            (cal.vols()[0] - 0.35).abs() < 1e-12,
            "step-0 ITM dip recovery: {}",
            cal.vols()[0]
        );
    }

    // -------------------------------------------------------------------------
    // Unique root above P(0) where base_guess < s_min (no premature dip abort).
    // -------------------------------------------------------------------------
    {
        let specs = [(1.0, 6.0, 80.0, 60.0, true)];
        let pv = model_prices(&ir_itm, 0.02, -0.80, vec![], vec![0.415], &specs)[0];
        let undisc = pv / dom.discount_factor(1.0);
        assert!(
            undisc > 20.0,
            "expected ITM call above P(0): undisc={undisc}"
        );
        let iv = implied_black_vol(80.0, 60.0, 1.0, undisc, true).unwrap();
        let q = [ComOptionQuote::black_vol(1.0, 6.0, 80.0, 60.0, true, iv)];
        let cal = calibrate_cam_com_vols(0, 0.02, &dom, &ir_itm, -0.80, &q).unwrap();
        assert!(
            (cal.vols()[0] - 0.415).abs() < 1e-12,
            "dip-abort unique root recovery: {}",
            cal.vols()[0]
        );
    }

    // -------------------------------------------------------------------------
    // Zero second strip sigma = [0.30, 0.0] with b0 != 0.
    // -------------------------------------------------------------------------
    for (is_call, rho) in [(true, 0.40_f64), (false, -0.40_f64)] {
        let specs = [
            (1.0, 2.0, 80.0, 80.0, is_call),
            (2.0, 3.0, 80.0, 80.0, is_call),
        ];
        let pvs = model_prices(&ir_dip2, 0.25, rho, vec![1.0], vec![0.30, 0.0], &specs);
        let quotes: Vec<ComOptionQuote<f64>> = specs
            .iter()
            .zip(&pvs)
            .map(|(&(te, tf, fwd, k, call), &pv)| {
                let iv = implied_black_vol(fwd, k, te, pv / dom.discount_factor(te), call).unwrap();
                ComOptionQuote::black_vol(te, tf, fwd, k, call, iv)
            })
            .collect();
        let cal = calibrate_cam_com_vols(0, 0.25, &dom, &ir_dip2, rho, &quotes).unwrap();
        assert!((cal.vols()[0] - 0.30).abs() < 1e-12);
        assert_eq!(cal.vols()[1], 0.0);
    }

    // -------------------------------------------------------------------------
    // Large mean reversion (kappa = 5.0, Tf = 1.75 & 2.0) across rho
    // and quote types (BlackVol & Price), plus Dual AD sensitivity.
    // -------------------------------------------------------------------------
    let ir_hk = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.012).unwrap();
    for (tf, rhos, min_expected_s) in [
        (1.75_f64, vec![-0.30_f64, 0.30], 20.0_f64),
        (2.00_f64, vec![-0.30_f64, 0.0, 0.30], 100.0_f64),
    ] {
        for rho in rhos {
            let q_vol = [ComOptionQuote::atm_black_vol(1.0, tf, 80.0, 0.25)];
            let cal_vol = calibrate_cam_com_vols(0, 5.0, &dom, &ir_hk, rho, &q_vol).unwrap();
            assert!(
                cal_vol.vols()[0] > min_expected_s,
                "expected scaled raw vol > {min_expected_s} at Tf={tf}, rho={rho}: {}",
                cal_vol.vols()[0]
            );

            let pv_target = black76_price(80.0, 80.0, 0.25, 1.0, dom.discount_factor(1.0), true);
            let q_px = [ComOptionQuote::price(1.0, tf, 80.0, None, true, pv_target)];
            let cal_px = calibrate_cam_com_vols(0, 5.0, &dom, &ir_hk, rho, &q_px).unwrap();
            assert!((cal_vol.vols()[0] - cal_px.vols()[0]).abs() < 1e-10);

            let repriced = model_prices(
                &ir_hk,
                5.0,
                rho,
                vec![],
                cal_vol.vols().to_vec(),
                &[(1.0, tf, 80.0, 80.0, true)],
            )[0];
            assert!(
                (repriced - pv_target).abs() < 1e-12,
                "high-kappa repricing mismatch at Tf={tf}, rho={rho}: {repriced} vs {pv_target}"
            );
        }
    }
    // Verify Dual<1> IFT derivative under large vol_scale (kappa = 5.0, Tf = 2.0, rho = -0.30):
    {
        let dom_d = sample_dom_curve::<Dual<1>>();
        let ir_d = IrLgm1fParametrization::from_hull_white_constant(
            Dual::from_f64(0.03),
            Dual::from_f64(0.012),
        )
        .unwrap();
        let cal_d = calibrate_cam_com_vols(
            0,
            Dual::from_f64(5.0),
            &dom_d,
            &ir_d,
            Dual::from_f64(-0.30),
            &[ComOptionQuote::atm_black_vol(
                1.0,
                2.0,
                Dual::from_f64(80.0),
                Dual::variable(0.25, 0),
            )],
        )
        .unwrap();
        let fd_hk = fd4_first(
            |v| {
                calibrate_cam_com_vols(
                    0,
                    5.0,
                    &dom,
                    &ir_hk,
                    -0.30,
                    &[ComOptionQuote::atm_black_vol(1.0, 2.0, 80.0, v)],
                )
                .unwrap()
                .vols()[0]
            },
            0.25,
            1e-4,
        );
        assert!(
            (cal_d.vols()[0].d[0] - fd_hk).abs() < 1e-6 * cal_d.vols()[0].val(),
            "high-kappa Dual sensitivity mismatch: {} vs {fd_hk}",
            cal_d.vols()[0].d[0]
        );
    }

    // -------------------------------------------------------------------------
    // NaN / non-finite forward queries must return NaN without panicking
    // or fabricating a finite spot price.
    // -------------------------------------------------------------------------
    let pw2 = PiecewiseComForwardCurve::try_new(vec![0.0, 1.0], vec![75.0, 80.0]).unwrap();
    assert!(pw2.forward(f64::NAN).is_nan());
    let pw1 = PiecewiseComForwardCurve::try_new(vec![0.0], vec![75.0]).unwrap();
    assert!(pw1.forward(f64::NAN).is_nan());
    let pw_d = PiecewiseComForwardCurve::try_new(
        vec![0.0, 1.0],
        vec![Dual::<1>::variable(75.0, 0), Dual::from_f64(80.0)],
    )
    .unwrap();
    assert!(pw_d.forward(f64::NAN).val().is_nan());

    let cam = sample_cam_ir_fx_com::<f64>(0.26, 0.12, 0.30, -0.38);
    let fc = CamImpliedComForwardCurve::try_new(&cam, 0, &pw2, 0.5, 0.1).unwrap();
    assert!(fc.forward(f64::NAN).is_nan());
    assert!(fc.forward(f64::INFINITY).is_nan());
    assert!(fc.forward(f64::NEG_INFINITY).is_nan());
}

#[test]
fn commodity_price_quotes_preserve_cash_scale_and_small_timing_drift() {
    // When κc=κr=0, αr=.25, and delivery=T+1, the log forward
    // adjustment is ρ ασT. A Black–Scholes yield of −ρ ασ gives
    // the same distribution independently of CAM calibration.
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date(1), c(0.));
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.25)).unwrap();
    for (forward, sigma) in [(1e-180, 0.2), (1., 1e-20), (1e180, 1e-100), (1., 1e-200)] {
        for rho in [-0.5, 0.5] {
            for call in [true, false] {
                let v = D::variable(1., 0) * sigma;
                let quotes = [1., 2.].map(|t| {
                    let pv = ql_vol::black_scholes_price(
                        c(forward),
                        c(forward),
                        v,
                        c(t),
                        c(0.),
                        -v * (0.25 * rho),
                        call,
                    );
                    ComOptionQuote::price(t, t + 1., c(forward), None, call, pv)
                });
                let com = calibrate_cam_com_vols(0, c(0.), &curve, &ir, c(rho), &quotes).unwrap();
                for &width in com.vols() {
                    let fit = width / sigma;
                    assert!(
                        (fit.val - 1.).abs() < 1e-12
                            && (fit.d1[0] - 1.).abs() < 1e-12
                            && fit.d2[0][0].abs() < 1e-11,
                        "{forward} {sigma} {rho} {call} {fit:?}"
                    );
                }
            }
        }
        let q = ComOptionQuote::atm_black_vol(1., 1., c(forward), D::variable(1., 0) * sigma);
        let com = calibrate_cam_com_vols(0, c(0.), &curve, &ir, c(0.), &[q]).unwrap();
        let fit = com.vols()[0] / sigma;
        assert!((fit.val - 1.).abs() < 1e-14 && (fit.d1[0] - 1.).abs() < 1e-14);
    }
}

#[test]
fn commodity_strip_and_forward_width_remain_finite_outside_variance_range() {
    type D = Dual2<2>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date(1), c(0.));
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.25)).unwrap();
    // With no timing drift the Black quote is the RMS forward volatility.
    // Two equal strips telescope into the same flat-sigma variance integral.
    for scale in [1e-200, 1e160] {
        for delay in [0., 1.] {
            let k = D::variable(0.2, 0);
            let sigma = D::variable(1., 1) * scale;
            let vol = |t: f64| {
                sigma * (-k * delay).exp() * ((-(-k * (2. * t)).exp_m1()) / (k * (2. * t))).sqrt()
            };
            let quotes =
                [1., 2.].map(|t| ComOptionQuote::atm_black_vol(t, t + delay, c(1.), vol(t)));
            let com = calibrate_cam_com_vols(0, k, &curve, &ir, c(0.), &quotes).unwrap();
            let fitted = com.vols()[1] / scale;
            assert!(
                (fitted.val - 1.).abs() < 1e-13
                    && fitted.d1[0].abs() < 1e-13
                    && (fitted.d1[1] - 1.).abs() < 1e-13
                    && fitted.d2.iter().flatten().all(|v| v.abs() < 1e-12),
                "{scale} {delay} {fitted:?}"
            );
            let model = CrossAssetModel::try_new(
                vec![ir.clone()],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![com],
                CrossAssetModel::identity_correlation(2),
            )
            .unwrap();
            let e = AnalyticCrossAssetLgmComEngine::try_native(model, 0).unwrap();
            let actual = e
                .implied_volatility(0., 2., 2. + delay, CrossAssetLgmComPayoffMode::Native)
                .unwrap();
            let err = (actual - vol(2.)) / scale;
            assert!(
                err.val.abs() < 1e-13
                    && err.d1.iter().all(|v| v.abs() < 1e-13)
                    && err.d2.iter().flatten().all(|v| v.abs() < 1e-12),
                "{scale} {delay} {err:?}"
            );
        }
    }
}

#[test]
fn adjacent_commodity_quotes_retain_parallel_and_decay_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date(1), c(0.));
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    // Differentiate T v² − exp(−2κ ΔT) (T−ΔT) v² as ΔT ↓ 0.
    for kappa in [-0.3, 0., 0.2, 1.3] {
        let k = D::variable(kappa, 0);
        let v = D::variable(1., 1) * 0.2;
        let quotes = [1., 1_f64.next_up()].map(|t| ComOptionQuote::atm_black_vol(t, t, c(1.), v));
        let com = calibrate_cam_com_vols(0, k, &curve, &ir, c(0.), &quotes).unwrap();
        let err = com.vols()[1] - v * (k * 2. + 1.).sqrt();
        assert!(
            err.val.abs() < 1e-14
                && err.d1.iter().all(|v| v.abs() < 1e-13)
                && err.d2.iter().flatten().all(|v| v.abs() < 1e-12),
            "{kappa} {err:?}"
        );
    }
}

#[test]
fn commodity_variance_uses_discounted_loadings_and_the_requested_interval() {
    type D = Dual2<1>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    // At kappa = 400, variance is (sigma exp(-400))²/800 up to
    // exp(-800) relative error. With zero kappa it is sigma² T.
    let damped = 1e180 * (-400_f64).exp();
    for (kappa, sigma, t, delivery, variance) in [
        (400., 1e180, 1., 2., damped * damped / 800.),
        (
            -400.,
            1e-180,
            1.,
            1.,
            (1e-180 * 400_f64.exp()).powi(2) / 800.,
        ),
        (0., 1e160, 1e-40, 1., 1e280),
        (0., 1e-170, 1e40, 1e40, 1e-300),
    ] {
        let v = D::variable(1., 0) * sigma;
        let com = ComSchwartzComponent::constant(0, c(kappa), v).unwrap();
        let direct = com.integrated_forward_variance(0., t, delivery);
        let model = CrossAssetModel::try_new(
            vec![ir.clone()],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![com],
            CrossAssetModel::identity_correlation(2),
        )
        .unwrap();
        let engine = AnalyticCrossAssetLgmComEngine::try_native(model, 0).unwrap();
        for value in [
            direct,
            engine.forward_commodity_variance(0., t, delivery).unwrap(),
            engine.composite_variance(0., t, delivery).unwrap(),
        ] {
            let x = value / variance;
            assert!(
                (x.val - 1.).abs() < 1e-13
                    && (x.d1[0] - 2.).abs() < 1e-13
                    && (x.d2[0][0] - 2.).abs() < 1e-13,
                "{kappa} {sigma} {x:?}"
            );
        }
        if kappa > 0. {
            let av = engine.average_commodity_variance(0., t, delivery).unwrap();
            assert!((av.val / variance - 1.).abs() < 1e-13);
            let surface = CamImpliedComVol::try_new(engine.model(), 0, 0.).unwrap();
            let inst = surface.forward_instantaneous_vol(delivery).unwrap();
            assert!((inst.val / (damped * (-400_f64).exp()) - 1.).abs() < 1e-13);
        }
    }
    let com = ComSchwartzComponent::piecewise(0, c(0.), vec![1.], vec![D::variable(0., 0), c(0.)])
        .unwrap();
    let model = CrossAssetModel::try_new(
        vec![ir],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![com],
        CrossAssetModel::identity_correlation(2),
    )
    .unwrap();
    let surface = CamImpliedComVol::try_new(&model, 0, 0.).unwrap();
    assert_eq!(surface.forward_variance(2.).unwrap().d2[0][0], 2.);
    assert_eq!(surface.average_variance(2.).unwrap().d2[0][0], 1.);
}
