use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_models::HullWhite1F;
use ql_rates::*;
use ql_time::Date;

fn sample_ois_curve<T: Real>(shift: T) -> DiscountCurve<T> {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let pillars = vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
    let rates = [0.028, 0.029, 0.030, 0.0315, 0.0325, 0.034, 0.035, 0.036];
    let dfs = pillars
        .iter()
        .zip(rates)
        .map(|(&t, r)| (-(T::from_f64(r) + shift) * t).exp())
        .collect();
    DiscountCurve::new(ref_date, pillars, dfs)
}

// ---------------------------------------------------------------------------
// 1. 1F/2F Cheyette Exact 3rd-Order Local Volatility & Swaption Density Tests
// ---------------------------------------------------------------------------

#[test]
fn cheyette_1f_and_2f_exact_local_variance_invariants_and_dual2_ad() {
    // 1. Flat 1F total-variance surface w(T, k) = sigma^2 * B(2*mu, T):
    //    dw_dT = sigma^2 - 2*mu*w, dw_dk = 0, d2w_dk2 = 0 => sigma_loc^2 == sigma^2.
    let mu = 0.07_f64;
    let sigma = 0.012_f64;
    let t = 2.5_f64;
    let w_flat = sigma * sigma * (1.0 - (-2.0 * mu * t).exp()) / (2.0 * mu);
    let dw_dt_flat = sigma * sigma - 2.0 * mu * w_flat;
    let loc_var_1f =
        explicit_cheyette_1f_local_variance_exact(mu, 0.015, w_flat, dw_dt_flat, 0.0, 0.0).unwrap();
    assert!((loc_var_1f - sigma * sigma).abs() < 1e-15);

    // 2. Verify the exact unscaled +(dw_dk)^3 third-order contribution vs first-order base.
    let k = 0.008_f64;
    let w = 4.2e-4_f64;
    let dw_dt = 1.9e-4_f64;
    let dw_dk = -0.025_f64;
    let d2w_dk2 = 0.45_f64;
    let exact_3rd =
        explicit_cheyette_1f_local_variance_exact(mu, k, w, dw_dt, dw_dk, d2w_dk2).unwrap();
    let alpha = 1.0 - k * dw_dk / (2.0 * w);
    let den = alpha * alpha + 0.5 * (d2w_dk2 - dw_dk * dw_dk / (2.0 * w));
    let expected = (dw_dt + (2.0 * mu + dw_dk) * w * alpha) / den + dw_dk.powi(3);
    assert!((exact_3rd - expected).abs() < 1e-16);

    // 3. 2F Cheyette invariants:
    //    (a) Equal mean reversions mu1 == mu2 == mu => mu_eff(T) == mu for any (sigma1, sigma2, rho).
    let eq_mr = Cheyette2FLocalVol {
        mu1: 0.06,
        mu2: 0.06,
        sigma1: 0.009,
        sigma2: 0.013,
        rho: -0.65,
    };
    assert!((eq_mr.effective_mean_reversion(3.0).unwrap() - 0.06).abs() < 1e-15);

    //    (b) 1F collapse sigma2 = 0 => mu_eff(T) == mu1 and matches 1F local variance.
    let one_f = Cheyette2FLocalVol::from_1f(mu, sigma);
    let rep_1f =
        explicit_cheyette_2f_local_variance(&one_f, t, k, w, dw_dt, dw_dk, d2w_dk2).unwrap();
    assert!((rep_1f.mu_eff - mu).abs() < 1e-15);
    assert!((rep_1f.conditional_y - (w + 0.5 * dw_dk * dw_dk)).abs() < 1e-16);
    assert!((rep_1f.total_local_variance - exact_3rd).abs() < 1e-15);

    //    (c) Flat 2F baseline variance V_0(T): dV_0/dT + 2*mu_eff(T)*V_0(T) == sigma1^2 + sigma2^2 + 2*rho*sigma1*sigma2.
    let two_f = Cheyette2FLocalVol {
        mu1: 0.03,
        mu2: 0.28,
        sigma1: 0.011,
        sigma2: 0.014,
        rho: -0.55,
    };
    let v0_t = two_f.baseline_total_variance(t).unwrap();
    let h_t = 1e-6;
    let dv0_dt = (two_f.baseline_total_variance(t + h_t).unwrap()
        - two_f.baseline_total_variance(t - h_t).unwrap())
        / (2.0 * h_t);
    let rep_flat_2f =
        explicit_cheyette_2f_local_variance(&two_f, t, 0.01, v0_t, dv0_dt, 0.0, 0.0).unwrap();
    let inst_tot_var = two_f.sigma1 * two_f.sigma1
        + two_f.sigma2 * two_f.sigma2
        + 2.0 * two_f.rho * two_f.sigma1 * two_f.sigma2;
    assert!((rep_flat_2f.total_local_variance - inst_tot_var).abs() < 1e-11);

    //    (d) Validation rejects negative w or butterfly arbitrage.
    assert!(
        explicit_cheyette_1f_local_variance_exact(mu, k, -1e-4, dw_dt, dw_dk, d2w_dk2).is_err()
    );
    assert!(explicit_cheyette_1f_local_variance_exact(mu, k, w, dw_dt, dw_dk, -10.0).is_err());

    // 4. Dual2 1st & 2nd order AD vs central FD on 2F local variance.
    let base = [0.03, 0.28, 0.011, 0.014, -0.55, w, dw_dk];
    let eval_f64 = |p: [f64; 7]| -> f64 {
        let m = Cheyette2FLocalVol {
            mu1: p[0],
            mu2: p[1],
            sigma1: p[2],
            sigma2: p[3],
            rho: p[4],
        };
        explicit_cheyette_2f_local_variance(&m, t, k, p[5], dw_dt, p[6], d2w_dk2)
            .unwrap()
            .total_local_variance
    };
    let d2_vars: [Dual2<7>; 7] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let m_d2 = Cheyette2FLocalVol {
        mu1: d2_vars[0],
        mu2: d2_vars[1],
        sigma1: d2_vars[2],
        sigma2: d2_vars[3],
        rho: d2_vars[4],
    };
    let jet = explicit_cheyette_2f_local_variance(
        &m_d2,
        t,
        Dual2::from_value(k),
        d2_vars[5],
        Dual2::from_value(dw_dt),
        d2_vars[6],
        Dual2::from_value(d2w_dk2),
    )
    .unwrap()
    .total_local_variance;

    let eval_grad = |p: [f64; 7]| -> [f64; 7] {
        let dv: [Dual<7>; 7] = std::array::from_fn(|i| Dual::variable(p[i], i));
        let m = Cheyette2FLocalVol {
            mu1: dv[0],
            mu2: dv[1],
            sigma1: dv[2],
            sigma2: dv[3],
            rho: dv[4],
        };
        explicit_cheyette_2f_local_variance(
            &m,
            t,
            Dual::from_value(k),
            dv[5],
            Dual::from_value(dw_dt),
            dv[6],
            Dual::from_value(d2w_dk2),
        )
        .unwrap()
        .total_local_variance
        .d
    };
    for i in 0..7 {
        let eps = 1e-3 * base[i].abs().max(1e-3);
        let bump = |step: f64| {
            let mut q = base;
            q[i] += step;
            q
        };
        let fd1 = (-eval_f64(bump(2.0 * eps)) + 8.0 * eval_f64(bump(eps))
            - 8.0 * eval_f64(bump(-eps))
            + eval_f64(bump(-2.0 * eps)))
            / (12.0 * eps);
        assert!(
            (jet.d1[i] - fd1).abs() <= 1e-9 * fd1.abs().max(1.0),
            "grad mismatch i={i}: ad={} fd={fd1}",
            jet.d1[i]
        );

        let g_p2 = eval_grad(bump(2.0 * eps));
        let g_p1 = eval_grad(bump(eps));
        let g_m1 = eval_grad(bump(-eps));
        let g_m2 = eval_grad(bump(-2.0 * eps));
        for j in 0..7 {
            let fd2 = (-g_p2[j] + 8.0 * g_p1[j] - 8.0 * g_m1[j] + g_m2[j]) / (12.0 * eps);
            assert!(
                (jet.d2[j][i] - fd2).abs() <= 1e-9 * fd2.abs().max(1.0),
                "hess mismatch ({j},{i}): ad={} fd={fd2}",
                jet.d2[j][i]
            );
        }
    }
}

#[test]
fn cheyette_short_rate_density_normalization_repricing_and_ift_ad() {
    let curve = sample_ois_curve(0.0);
    let model = Cheyette2FLocalVol {
        mu1: 0.04,
        mu2: 0.25,
        sigma1: 0.0085,
        sigma2: 0.0075,
        rho: -0.40,
    };
    let expiry = 2.0;
    let swap_times = vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let smile = CheyetteBachelierSabrSmile {
        alpha: 0.0085,
        rho: -0.35,
        nu: 0.45,
    };

    // Build a wide strike grid [-30%, +30%] covering > 6.5 fat-tailed SABR std devs on both wings.
    let n_grid = 481;
    let strikes: Vec<f64> = (0..n_grid)
        .map(|i| -0.30 + (0.60 * i as f64) / (n_grid - 1) as f64)
        .collect();
    let cal = calibrate_cheyette_short_rate_density(
        &model,
        &curve,
        expiry,
        &swap_times,
        &smile,
        &strikes,
        None,
    )
    .unwrap();

    // 1. Normalization int p_x(T, x) dx == 1.
    let mass = cal.integrate_density();
    assert!(
        (mass - 1.0).abs() < 2e-4,
        "short-rate density mass={mass} deviated from 1.0"
    );
    assert!(
        cal.nodes
            .iter()
            .all(|n| n.short_rate_density >= 0.0 && n.swap_rate_slope > 0.0)
    );

    // 2. Swaption smile repricing across payer and receiver strikes.
    for (k_test, is_payer) in [
        (cal.forward_swap_rate - 0.015, false),
        (cal.forward_swap_rate - 0.005, false),
        (cal.forward_swap_rate, true),
        (cal.forward_swap_rate + 0.0075, true),
        (cal.forward_swap_rate + 0.015, true),
    ] {
        let mkt = smile
            .swaption_price(
                cal.forward_swap_rate,
                k_test,
                expiry,
                cal.initial_annuity,
                1e6,
                is_payer,
            )
            .unwrap();
        let repriced = cal.reprice_swaption(k_test, 1e6, is_payer);
        assert!(
            (repriced - mkt).abs() <= 2e-3 * mkt.abs().max(1.0),
            "swaption smile reprice mismatch at K={k_test}: repriced={repriced}, mkt={mkt}"
        );
    }

    // 3. Dual2 AD through Brent + try_ift_lift_1d density calibration vs central FD.
    let k_probe = 0.041_f64;
    let base = [0.04, 0.0085, -0.35, 0.45, 0.0];
    let eval_density = |p: [f64; 5]| -> (f64, f64) {
        let c = sample_ois_curve(p[4]);
        let m = Cheyette2FLocalVol {
            mu1: p[0],
            mu2: 0.25,
            sigma1: 0.0085,
            sigma2: 0.0075,
            rho: -0.40,
        };
        let sm = CheyetteBachelierSabrSmile {
            alpha: p[1],
            rho: p[2],
            nu: p[3],
        };
        let res = calibrate_cheyette_short_rate_density(
            &m,
            &c,
            expiry,
            &swap_times,
            &sm,
            &[k_probe],
            None,
        )
        .unwrap();
        (res.nodes[0].state_x, res.nodes[0].short_rate_density)
    };

    let d2_vars: [Dual2<5>; 5] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let c_d2 = sample_ois_curve(d2_vars[4]);
    let m_d2 = Cheyette2FLocalVol {
        mu1: d2_vars[0],
        mu2: Dual2::from_value(0.25),
        sigma1: Dual2::from_value(0.0085),
        sigma2: Dual2::from_value(0.0075),
        rho: Dual2::from_value(-0.40),
    };
    let sm_d2 = CheyetteBachelierSabrSmile {
        alpha: d2_vars[1],
        rho: d2_vars[2],
        nu: d2_vars[3],
    };
    let cal_d2 = calibrate_cheyette_short_rate_density(
        &m_d2,
        &c_d2,
        expiry,
        &swap_times,
        &sm_d2,
        &[Dual2::from_value(k_probe)],
        None,
    )
    .unwrap();
    let x_jet = cal_d2.nodes[0].state_x;
    let px_jet = cal_d2.nodes[0].short_rate_density;

    let eval_density_grad = |p: [f64; 5]| -> ([f64; 5], [f64; 5]) {
        let dv: [Dual<5>; 5] = std::array::from_fn(|i| Dual::variable(p[i], i));
        let c = sample_ois_curve(dv[4]);
        let m = Cheyette2FLocalVol {
            mu1: dv[0],
            mu2: Dual::from_value(0.25),
            sigma1: Dual::from_value(0.0085),
            sigma2: Dual::from_value(0.0075),
            rho: Dual::from_value(-0.40),
        };
        let sm = CheyetteBachelierSabrSmile {
            alpha: dv[1],
            rho: dv[2],
            nu: dv[3],
        };
        let res = calibrate_cheyette_short_rate_density(
            &m,
            &c,
            expiry,
            &swap_times,
            &sm,
            &[Dual::from_value(k_probe)],
            None,
        )
        .unwrap();
        (res.nodes[0].state_x.d, res.nodes[0].short_rate_density.d)
    };

    for i in 0..5 {
        let h1 = if matches!(i, 1 | 4) { 1e-5 } else { 1e-4 };
        let h2 = if matches!(i, 1 | 4) { 1.5e-5 } else { 3e-4 };
        let bump = |step: f64| {
            let mut q = base;
            q[i] += step;
            q
        };
        let (x_p2, px_p2) = eval_density(bump(2.0 * h1));
        let (x_p1, px_p1) = eval_density(bump(h1));
        let (x_m1, px_m1) = eval_density(bump(-h1));
        let (x_m2, px_m2) = eval_density(bump(-2.0 * h1));
        let fd_x = (-x_p2 + 8.0 * x_p1 - 8.0 * x_m1 + x_m2) / (12.0 * h1);
        let fd_px = (-px_p2 + 8.0 * px_p1 - 8.0 * px_m1 + px_m2) / (12.0 * h1);
        assert!(
            (x_jet.d1[i] - fd_x).abs() < 1e-9,
            "x_K d1[{i}] mismatch: ad={} fd={fd_x}",
            x_jet.d1[i]
        );
        assert!(
            (px_jet.d1[i] - fd_px).abs() <= 1e-9 * fd_px.abs().max(1.0),
            "p_x d1[{i}] mismatch: ad={} fd={fd_px}",
            px_jet.d1[i]
        );

        let (gx_p2, gpx_p2) = eval_density_grad(bump(2.0 * h2));
        let (gx_p1, gpx_p1) = eval_density_grad(bump(h2));
        let (gx_m1, gpx_m1) = eval_density_grad(bump(-h2));
        let (gx_m2, gpx_m2) = eval_density_grad(bump(-2.0 * h2));
        for j in 0..5 {
            let fd2_x = (-gx_p2[j] + 8.0 * gx_p1[j] - 8.0 * gx_m1[j] + gx_m2[j]) / (12.0 * h2);
            let fd2_px = (-gpx_p2[j] + 8.0 * gpx_p1[j] - 8.0 * gpx_m1[j] + gpx_m2[j]) / (12.0 * h2);
            assert!(
                (x_jet.d2[j][i] - fd2_x).abs() <= 1e-9 * fd2_x.abs().max(1.0),
                "x_K d2[{j}][{i}] mismatch: ad={} fd={fd2_x}",
                x_jet.d2[j][i]
            );
            assert!(
                (px_jet.d2[j][i] - fd2_px).abs() <= 1e-9 * fd2_px.abs().max(px_jet.val.abs()),
                "p_x d2[{j}][{i}] mismatch: ad={} fd={fd2_px}",
                px_jet.d2[j][i]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Randomized Hull-White (`rHW`) Collapse, Fokker-Planck MC, Dual2 & IFT Calibration
// ---------------------------------------------------------------------------

#[test]
fn rhw_collapses_to_hw1f_and_matches_dual2_jamshidian_greeks() {
    let curve = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), 0.032);
    let a = 0.055_f64;
    let sigma = 0.0095_f64;
    let hw = HullWhite1F { a, sigma };

    let expiry = 2.0;
    let swap_times = vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let payment_times = vec![3.0, 4.0, 5.0, 6.0, 7.0];
    let accruals = vec![1.0; 5];
    let strikes = vec![0.018, 0.026, 0.032, 0.038, 0.046];

    for is_payer in [true, false] {
        let strip = SwaptionSmileStripSpec {
            notional: 1e6,
            expiry,
            swap_times: swap_times.clone(),
            strikes: strikes.clone(),
            is_payer,
        };
        let rhw_b0 = RandomizedHullWhite::new(a, 0.0, vec![(5.0, sigma)], 7);
        let rhw_n1 = RandomizedHullWhite::new(a, 0.035, vec![(5.0, sigma)], 1);
        let pv_b0 = price_rhw_swaption_strip(&rhw_b0, &curve, &strip).unwrap();
        let pv_n1 = price_rhw_swaption_strip(&rhw_n1, &curve, &strip).unwrap();

        for (idx, &k) in strikes.iter().enumerate() {
            let hw_pv = 1e6
                * hw.swaption_jamshidian(&curve, expiry, &payment_times, &accruals, k, is_payer)
                    .unwrap();
            assert!(
                (pv_b0[idx] - hw_pv).abs() < 1e-12 * hw_pv.abs().max(1.0),
                "b_hat=0 mismatch at K={k}: rhw={} hw={hw_pv}",
                pv_b0[idx]
            );
            assert!(
                (pv_n1[idx] - hw_pv).abs() < 1e-12 * hw_pv.abs().max(1.0),
                "n_quad=1 mismatch at K={k}: rhw={} hw={hw_pv}",
                pv_n1[idx]
            );
        }
    }

    // Dual2 1st & 2nd order Jamshidian ift_lift_1d Greeks vs central FD (< 1e-9).
    // Use notional = 1.0 for direct unit-notional derivative accuracy (< 1e-9 absolute & relative).
    let base = [0.06, 0.025, 0.0085, 0.0110, 0.032, 0.035];
    let eval_unit = |p: [f64; 6]| -> f64 {
        let c = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), p[4]);
        let m = RandomizedHullWhite::new(p[0], p[1], vec![(1.0, p[2]), (3.0, p[3])], 5);
        let sp = SwaptionSmileStripSpec {
            notional: 1.0,
            expiry: 2.0,
            swap_times: swap_times.clone(),
            strikes: vec![p[5]],
            is_payer: true,
        };
        price_rhw_swaption_strip(&m, &c, &sp).unwrap()[0]
    };

    let vars: [Dual2<6>; 6] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let c_d2 = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), vars[4]);
    let m_d2 = RandomizedHullWhite::new(vars[0], vars[1], vec![(1.0, vars[2]), (3.0, vars[3])], 5);
    let sp_d2 = SwaptionSmileStripSpec {
        notional: Dual2::from_value(1.0),
        expiry: 2.0,
        swap_times: swap_times.clone(),
        strikes: vec![vars[5]],
        is_payer: true,
    };
    let jet = price_rhw_swaption_strip(&m_d2, &c_d2, &sp_d2).unwrap()[0];

    let h = 5e-5;
    for i in 0..6 {
        let bump = |step: f64| {
            let mut q = base;
            q[i] += step;
            q
        };
        let fd = (-eval_unit(bump(2.0 * h)) + 8.0 * eval_unit(bump(h)) - 8.0 * eval_unit(bump(-h))
            + eval_unit(bump(-2.0 * h)))
            / (12.0 * h);
        assert!(
            (jet.d1[i] - fd).abs() < 1e-10,
            "rHW Dual2 d1[{i}] mismatch: ad={} fd={fd}",
            jet.d1[i]
        );
    }

    // Verify cross-Hessians via 4th-order Dual<6> central FD (< 1e-10).
    let eval_grad = |p: [f64; 6]| -> [f64; 6] {
        let dv: [Dual<6>; 6] = std::array::from_fn(|i| Dual::variable(p[i], i));
        let c = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), dv[4]);
        let m = RandomizedHullWhite::new(dv[0], dv[1], vec![(1.0, dv[2]), (3.0, dv[3])], 5);
        let sp = SwaptionSmileStripSpec {
            notional: Dual::from_value(1.0),
            expiry: 2.0,
            swap_times: swap_times.clone(),
            strikes: vec![dv[5]],
            is_payer: true,
        };
        price_rhw_swaption_strip(&m, &c, &sp).unwrap()[0].d
    };
    for j in 0..6 {
        let bump = |step: f64| {
            let mut q = base;
            q[j] += step;
            q
        };
        let g_p2 = eval_grad(bump(2.0 * h));
        let g_p1 = eval_grad(bump(h));
        let g_m1 = eval_grad(bump(-h));
        let g_m2 = eval_grad(bump(-2.0 * h));
        for i in 0..6 {
            let fd_hess = (-g_p2[i] + 8.0 * g_p1[i] - 8.0 * g_m1[i] + g_m2[i]) / (12.0 * h);
            assert!(
                (jet.d2[i][j] - fd_hess).abs() <= 1e-9 * fd_hess.abs().max(1.0),
                "rHW Dual2 d2[{i}][{j}] mismatch: ad={} fd={fd_hess}",
                jet.d2[i][j]
            );
        }
    }

    // Also verify ArenaTape reverse-mode gradient matches Dual2.
    {
        let _guard = TapeScope::guard();
        let tv: [TapeVar; 6] = TapeScope::with_active(|t| base.map(|x| t.input(x)));
        let c_tv = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), tv[4]);
        let m_tv = RandomizedHullWhite::new(tv[0], tv[1], vec![(1.0, tv[2]), (3.0, tv[3])], 5);
        let sp_tv = SwaptionSmileStripSpec {
            notional: TapeVar::from_f64(1.0),
            expiry: 2.0,
            swap_times: swap_times.clone(),
            strikes: vec![tv[5]],
            is_payer: true,
        };
        let out = price_rhw_swaption_strip(&m_tv, &c_tv, &sp_tv).unwrap()[0];
        let adj = TapeScope::gradient_from(out);
        for i in 0..6 {
            assert!((adj.gradient(tv[i]) - jet.d1[i]).abs() < 1e-12);
        }
    }
}

#[test]
fn rhw_fokker_planck_softmax_drift_and_mc_zcb_swaption_parity() {
    let curve = sample_ois_curve(0.0);
    let model = RandomizedHullWhite::new(0.06, 0.035, vec![(1.0, 0.009), (2.0, 0.011)], 5);

    // 1. Check softmax partition of unity, positivity, and extreme-state overflow immunity + Dual2 AD.
    for y_val in [-0.25, 0.03, 0.35] {
        let y_d2 = Dual2::<1>::variable(y_val, 0);
        let curve_d2 = sample_ois_curve(Dual2::<1>::zero());
        let model_d2 = RandomizedHullWhite::new(
            Dual2::from_value(0.06),
            Dual2::from_value(0.035),
            vec![
                (1.0, Dual2::from_value(0.009)),
                (2.0, Dual2::from_value(0.011)),
            ],
            5,
        );
        let (drift, lambdas) =
            rhw_fokker_planck_drift(&model_d2, &curve_d2, 1.25, y_d2, Dual2::zero()).unwrap();
        assert!(drift.all_lanes_finite());
        let sum_lam: f64 = lambdas.iter().map(|l| l.val).sum();
        assert!((sum_lam - 1.0).abs() < 1e-14);
        assert!(lambdas.iter().all(|l| l.val >= 0.0 && l.all_lanes_finite()));
    }

    // 2. Fokker-Planck MC ZCB & European swaption smile parity within 3 SE.
    let spec = SwaptionSmileStripSpec {
        notional: 1.0,
        expiry: 1.5,
        swap_times: vec![1.5, 2.5, 3.5, 4.5, 5.5],
        strikes: vec![0.024, 0.033, 0.042],
        is_payer: true,
    };
    let analytic = price_rhw_swaption_strip(&model, &curve, &spec).unwrap();
    let mc = simulate_rhw_fokker_planck_mc(
        &model,
        &curve,
        &spec,
        &RhwFokkerPlanckMcConfig {
            n_paths: 12_000,
            n_steps: 90,
            seed: 20261124,
        },
    )
    .unwrap();

    let exact_zcb = curve.discount_factor(spec.expiry);
    assert!(
        (mc.expiry_zcb_price - exact_zcb).abs() <= 3.0 * mc.expiry_zcb_std_error.max(1e-7),
        "MC ZCB={} vs exact={} (SE={})",
        mc.expiry_zcb_price,
        exact_zcb,
        mc.expiry_zcb_std_error
    );
    for (idx, (&mc_pv, &an_pv)) in mc.swaption_prices.iter().zip(&analytic).enumerate() {
        let se = mc.swaption_std_errors[idx];
        assert!(
            (mc_pv - an_pv).abs() <= 3.0 * se,
            "MC swaption[{idx}]={mc_pv} vs analytic={an_pv} (3*SE={})",
            3.0 * se
        );
    }
}

#[test]
fn rhw_coterminal_smile_calibration_and_ift_sensitivity() {
    let curve = sample_ois_curve(0.0);
    let true_model = RandomizedHullWhite::new(0.065, 0.032, vec![(1.0, 0.0085), (2.0, 0.0105)], 5);
    let expiries_and_schedules = [
        (1.0, vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        (2.0, vec![2.0, 3.0, 4.0, 5.0]),
    ];
    let offsets = [-0.010, 0.0, 0.010];

    let mut quotes = Vec::new();
    for (exp, sched) in &expiries_and_schedules {
        let mut ann = 0.0;
        for w in sched.windows(2) {
            ann += (w[1] - w[0]) * curve.discount_factor(w[1]);
        }
        let s0 =
            (curve.discount_factor(sched[0]) - curve.discount_factor(*sched.last().unwrap())) / ann;
        let strikes: Vec<f64> = offsets.iter().map(|&dk| s0 + dk).collect();
        let strip = SwaptionSmileStripSpec {
            notional: 100.0,
            expiry: *exp,
            swap_times: sched.clone(),
            strikes: strikes.clone(),
            is_payer: true,
        };
        let prices = price_rhw_swaption_strip(&true_model, &curve, &strip).unwrap();
        for (&k, &p) in strikes.iter().zip(&prices) {
            quotes.push(RhwCoterminalSmileQuote {
                notional: 100.0,
                expiry: *exp,
                swap_times: sched.clone(),
                strike: k,
                market_price: p,
                weight: 1.0,
                is_payer: true,
            });
        }
    }

    let cfg = RhwCalibrationConfig {
        initial_a_hat: 0.045,
        initial_b_hat: 0.018,
        initial_sigmas: vec![0.010, 0.009],
        theta_min: 1e-4,
        n_quad: 5,
        tol: 1e-11,
        max_iter: 120,
    };
    let pillar_times = [1.0, 2.0];
    let cal = calibrate_rhw_coterminal_smiles(&curve, &pillar_times, &quotes, &cfg).unwrap();

    assert!(cal.rmse < 1e-9, "calibration rmse={}", cal.rmse);
    assert!((cal.model.a_hat - true_model.a_hat).abs() < 1e-6);
    assert!((cal.model.b_hat - true_model.b_hat).abs() < 1e-6);
    assert!((cal.model.sigma_pillars[0].1 - 0.0085).abs() < 1e-6);
    assert!((cal.model.sigma_pillars[1].1 - 0.0105).abs() < 1e-6);

    // Verify IftSystemSensitivity JVP & VJP against bumped-quote recalibration FD.
    let bump_dir = [0.4, -0.3, 0.5, -0.2, 0.35, -0.25];
    let jvp = cal.sensitivity.jvp(&bump_dir);
    let h = 1e-5;
    let mut quotes_up = quotes.clone();
    let mut quotes_dn = quotes.clone();
    for i in 0..quotes.len() {
        quotes_up[i].market_price += h * bump_dir[i];
        quotes_dn[i].market_price -= h * bump_dir[i];
    }
    let warm_cfg = RhwCalibrationConfig {
        initial_a_hat: cal.model.a_hat,
        initial_b_hat: cal.model.b_hat,
        initial_sigmas: vec![cal.model.sigma_pillars[0].1, cal.model.sigma_pillars[1].1],
        tol: 1e-13,
        ..cfg
    };
    let up_cal =
        calibrate_rhw_coterminal_smiles(&curve, &pillar_times, &quotes_up, &warm_cfg).unwrap();
    let dn_cal =
        calibrate_rhw_coterminal_smiles(&curve, &pillar_times, &quotes_dn, &warm_cfg).unwrap();
    let fd_theta = [
        (up_cal.model.a_hat - dn_cal.model.a_hat) / (2.0 * h),
        (up_cal.model.b_hat - dn_cal.model.b_hat) / (2.0 * h),
        (up_cal.model.sigma_pillars[0].1 - dn_cal.model.sigma_pillars[0].1) / (2.0 * h),
        (up_cal.model.sigma_pillars[1].1 - dn_cal.model.sigma_pillars[1].1) / (2.0 * h),
    ];
    for p in 0..4 {
        assert!(
            (jvp[p] - fd_theta[p]).abs() <= 1e-5 * fd_theta[p].abs().max(1.0),
            "IFT jvp[{p}]={} vs fd={}",
            jvp[p],
            fd_theta[p]
        );
    }

    // Adjoint consistency: <v, jvp(u)> == <vjp(v), u> within H_opt conditioning (~1e7 * eps).
    let bar_theta = [1.2, -0.7, 0.9, 0.4];
    let vjp = cal.sensitivity.vjp(&bar_theta);
    let lhs: f64 = bar_theta.iter().zip(&jvp).map(|(a, b)| a * b).sum();
    let rhs: f64 = vjp.iter().zip(&bump_dir).map(|(a, b)| a * b).sum();
    assert!(
        (lhs - rhs).abs() <= 1e-8 * lhs.abs().max(1.0),
        "IFT adjoint mismatch: lhs={lhs} rhs={rhs}"
    );
}

// ---------------------------------------------------------------------------
// 3. Fontana Affine Backward-Looking & Term-Basis RFR Caplet Tests
// ---------------------------------------------------------------------------

#[test]
fn fontana_gaussian_hw_matches_closed_form_rfr_and_term_basis_caplets() {
    let curve = sample_ois_curve(0.0);
    let a = 0.08_f64;
    let sigma = 0.0115_f64;
    let hw_proc = GaussianHullWhiteProcess::new(a, sigma);
    let s = 0.75_f64;
    let t = 1.25_f64;
    let strikes = vec![0.015, 0.025, 0.031, 0.038, 0.050];

    let fwd_caps = price_affine_rfr_caplet_strip(
        &hw_proc,
        &curve,
        AffineRfrOptionKind::ForwardLookingCaplet,
        0.0,
        s,
        t,
        &strikes,
        None,
    )
    .unwrap();
    let fwd_flrs = price_affine_rfr_caplet_strip(
        &hw_proc,
        &curve,
        AffineRfrOptionKind::ForwardLookingFloorlet,
        0.0,
        s,
        t,
        &strikes,
        None,
    )
    .unwrap();
    let bwd_caps = price_affine_rfr_caplet_strip(
        &hw_proc,
        &curve,
        AffineRfrOptionKind::BackwardLookingCaplet,
        0.0,
        s,
        t,
        &strikes,
        None,
    )
    .unwrap();
    let bwd_flrs = price_affine_rfr_caplet_strip(
        &hw_proc,
        &curve,
        AffineRfrOptionKind::BackwardLookingFloorlet,
        0.0,
        s,
        t,
        &strikes,
        None,
    )
    .unwrap();

    for (idx, &k) in strikes.iter().enumerate() {
        let cf_fc = hw1f_rfr_caplet_price(
            &curve,
            a,
            sigma,
            s,
            t,
            k,
            1.0,
            true,
            RfrRateType::ForwardLooking,
        );
        let cf_ff = hw1f_rfr_caplet_price(
            &curve,
            a,
            sigma,
            s,
            t,
            k,
            1.0,
            false,
            RfrRateType::ForwardLooking,
        );
        let cf_bc = hw1f_rfr_caplet_price(
            &curve,
            a,
            sigma,
            s,
            t,
            k,
            1.0,
            true,
            RfrRateType::BackwardLooking,
        );
        let cf_bf = hw1f_rfr_caplet_price(
            &curve,
            a,
            sigma,
            s,
            t,
            k,
            1.0,
            false,
            RfrRateType::BackwardLooking,
        );

        assert!(
            (fwd_caps[idx] - cf_fc).abs() < 1e-13,
            "fwd cap idx={idx}: {} vs {cf_fc}",
            fwd_caps[idx]
        );
        assert!(
            (fwd_flrs[idx] - cf_ff).abs() < 1e-13,
            "fwd flr idx={idx}: {} vs {cf_ff}",
            fwd_flrs[idx]
        );
        assert!(
            (bwd_caps[idx] - cf_bc).abs() < 1e-13,
            "bwd cap idx={idx}: {} vs {cf_bc}",
            bwd_caps[idx]
        );
        assert!(
            (bwd_flrs[idx] - cf_bf).abs() < 1e-13,
            "bwd flr idx={idx}: {} vs {cf_bf}",
            bwd_flrs[idx]
        );
    }

    // Closed-form Gaussian Term-Basis Caplet verification:
    // Y_{S,T} - Z_S ~ N(0.5 * Sigma_ZZ, Sigma_ZZ), where Sigma_ZZ = sigma^2 * int_0^(T-S) B(a, u)^2 du.
    let dt = t - s;
    let sigma_zz = sigma
        * sigma
        * ((dt - 2.0 * (1.0 - (-a * dt).exp()) / a + (1.0 - (-2.0 * a * dt).exp()) / (2.0 * a))
            / (a * a));
    let std_zz = sigma_zz.sqrt();
    let basis_strikes = vec![-0.005, 0.0, 0.005];
    let tb_caps = price_affine_rfr_caplet_strip(
        &hw_proc,
        &curve,
        AffineRfrOptionKind::TermBasisCaplet,
        0.0,
        s,
        t,
        &basis_strikes,
        None,
    )
    .unwrap();
    let ps = curve.discount_factor(s);
    for (idx, &ks) in basis_strikes.iter().enumerate() {
        let k_tilde = 1.0 + dt * ks;
        let d1 = (-k_tilde.ln() + 0.5 * sigma_zz) / std_zz;
        let d2 = d1 - std_zz;
        let exact_tb = ps * (ql_math::norm_cdf(d1) - k_tilde * ql_math::norm_cdf(d2));
        assert!(
            (tb_caps[idx] - exact_tb).abs() < 1e-13,
            "term-basis caplet idx={idx}: {} vs {exact_tb}",
            tb_caps[idx]
        );
    }
}

#[test]
fn fontana_jcirpp_jensen_parity_in_accrual_intrinsic_and_dual2_greeks() {
    let curve = sample_ois_curve(0.0);
    let jcir = CirPlusPlusJumpProcess::new(0.025, 0.006, 0.25, 0.065, 0.8, 0.008);

    // 1. Exact fit to initial YieldTermStructure at t = 0 across all maturities.
    for u in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0] {
        let p_mod = jcir.zero_coupon_bond(&curve, 0.0, u).unwrap();
        let p_mkt = curve.discount_factor(u);
        assert!((p_mod - p_mkt).abs() < 1e-14, "ZCB mismatch at u={u}");
    }

    // 2. Pre-accrual Jensen inequality pi^{c,F} <= pi^{c,B}, put-call parity (< 1e-12),
    //    and positive jump pickup on backward-looking and term-basis caplets.
    let val_t = 0.20;
    let s = 0.75;
    let end_t = 1.25;
    let tau = end_t - s;
    let strikes = vec![0.015, 0.025, 0.032, 0.042, 0.055];

    let fc = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::ForwardLookingCaplet,
        val_t,
        s,
        end_t,
        &strikes,
        None,
    )
    .unwrap();
    let ff = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::ForwardLookingFloorlet,
        val_t,
        s,
        end_t,
        &strikes,
        None,
    )
    .unwrap();
    let bc = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::BackwardLookingCaplet,
        val_t,
        s,
        end_t,
        &strikes,
        None,
    )
    .unwrap();
    let bf = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::BackwardLookingFloorlet,
        val_t,
        s,
        end_t,
        &strikes,
        None,
    )
    .unwrap();

    let p_ts = jcir.zero_coupon_bond(&curve, val_t, s).unwrap();
    let p_tt = jcir.zero_coupon_bond(&curve, val_t, end_t).unwrap();
    for (idx, &k) in strikes.iter().enumerate() {
        assert!(
            fc[idx] <= bc[idx] + 1e-14 && bc[idx] > fc[idx],
            "Jensen violated at K={k}: fc={} bc={}",
            fc[idx],
            bc[idx]
        );
        let expected_fwd = p_ts - (1.0 + tau * k) * p_tt;
        assert!((fc[idx] - ff[idx] - expected_fwd).abs() < 1e-13);
        assert!((bc[idx] - bf[idx] - expected_fwd).abs() < 1e-13);
    }

    // Jump intensity monotonicity on TermBasisCaplet.
    let cir_no_jump = CirPlusPlusJumpProcess::new(0.025, 0.006, 0.25, 0.065, 0.0, 0.008);
    let tb_no_jump = price_affine_rfr_caplet_strip(
        &cir_no_jump,
        &curve,
        AffineRfrOptionKind::TermBasisCaplet,
        0.0,
        s,
        end_t,
        &[0.0],
        None,
    )
    .unwrap()[0];
    let tb_with_jump = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::TermBasisCaplet,
        0.0,
        s,
        end_t,
        &[0.0],
        None,
    )
    .unwrap()[0];
    assert!(tb_with_jump > tb_no_jump && tb_no_jump > 0.0);

    // 3. In-accrual (S < t <= T): put-call parity, monotonicity in A_{S,t}, and t -> T^- intrinsic limit.
    let t_mid = 1.0;
    let k_in = [0.030_f64];
    let bc_low = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::BackwardLookingCaplet,
        t_mid,
        s,
        end_t,
        &k_in,
        Some(1.006),
    )
    .unwrap()[0];
    let bc_high = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::BackwardLookingCaplet,
        t_mid,
        s,
        end_t,
        &k_in,
        Some(1.012),
    )
    .unwrap()[0];
    let bf_high = price_affine_rfr_caplet_strip(
        &jcir,
        &curve,
        AffineRfrOptionKind::BackwardLookingFloorlet,
        t_mid,
        s,
        end_t,
        &k_in,
        Some(1.012),
    )
    .unwrap()[0];
    assert!(bc_high > bc_low);
    let p_mid_end = jcir.zero_coupon_bond(&curve, t_mid, end_t).unwrap();
    assert!((bc_high - bf_high - (1.012 - (1.0 + tau * k_in[0]) * p_mid_end)).abs() < 1e-13);

    // Intrinsic limit as valuation_t -> T^- for both ITM and OTM accrued compounding.
    for a_realized in [1.005_f64, 1.022_f64] {
        let intrinsic = (a_realized - (1.0 + tau * k_in[0])).max(0.0);
        let near_end = price_affine_rfr_caplet_strip(
            &jcir,
            &curve,
            AffineRfrOptionKind::BackwardLookingCaplet,
            end_t - 1e-6,
            s,
            end_t,
            &k_in,
            Some(a_realized),
        )
        .unwrap()[0];
        let at_end = price_affine_rfr_caplet_strip(
            &jcir,
            &curve,
            AffineRfrOptionKind::BackwardLookingCaplet,
            end_t,
            s,
            end_t,
            &k_in,
            Some(a_realized),
        )
        .unwrap()[0];
        assert!((at_end - intrinsic).abs() < 1e-15);
        assert!(
            (near_end - intrinsic).abs() < 2e-7,
            "t -> T^- limit mismatch: near_end={near_end}, intrinsic={intrinsic}"
        );
    }

    // 4. Dual2 1st & 2nd order Greeks vs central FD (< 1e-9) on JCIR++ backward-looking caplet.
    let base = [0.025, 0.006, 0.25, 0.065, 0.8, 0.008, 0.032, 0.0];
    let eval_jcir = |p: [f64; 8]| -> f64 {
        let c = sample_ois_curve(p[7]);
        let proc = CirPlusPlusJumpProcess::new(p[0], p[1], p[2], p[3], p[4], p[5]);
        price_affine_rfr_caplet_strip(
            &proc,
            &c,
            AffineRfrOptionKind::BackwardLookingCaplet,
            0.0,
            s,
            end_t,
            &[p[6]],
            None,
        )
        .unwrap()[0]
    };
    let d2_vars: [Dual2<8>; 8] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let c_d2 = sample_ois_curve(d2_vars[7]);
    let proc_d2 = CirPlusPlusJumpProcess::new(
        d2_vars[0], d2_vars[1], d2_vars[2], d2_vars[3], d2_vars[4], d2_vars[5],
    );
    let jet = price_affine_rfr_caplet_strip(
        &proc_d2,
        &c_d2,
        AffineRfrOptionKind::BackwardLookingCaplet,
        0.0,
        s,
        end_t,
        &[d2_vars[6]],
        None,
    )
    .unwrap()[0];

    let h = 5e-5;
    for i in 0..8 {
        let bump = |step: f64| {
            let mut q = base;
            q[i] += step;
            q
        };
        let fd = (-eval_jcir(bump(2.0 * h)) + 8.0 * eval_jcir(bump(h)) - 8.0 * eval_jcir(bump(-h))
            + eval_jcir(bump(-2.0 * h)))
            / (12.0 * h);
        assert!(
            (jet.d1[i] - fd).abs() < 1e-10,
            "JCIR++ Dual2 d1[{i}] mismatch: ad={} fd={fd}",
            jet.d1[i]
        );
    }

    let eval_jcir_grad = |p: [f64; 8]| -> [f64; 8] {
        let dv: [Dual<8>; 8] = std::array::from_fn(|i| Dual::variable(p[i], i));
        let c = sample_ois_curve(dv[7]);
        let proc = CirPlusPlusJumpProcess::new(dv[0], dv[1], dv[2], dv[3], dv[4], dv[5]);
        price_affine_rfr_caplet_strip(
            &proc,
            &c,
            AffineRfrOptionKind::BackwardLookingCaplet,
            0.0,
            s,
            end_t,
            &[dv[6]],
            None,
        )
        .unwrap()[0]
            .d
    };
    for j in 0..8 {
        let hj = 1e-3 * base[j].abs().max(1e-2);
        let bump = |step: f64| {
            let mut q = base;
            q[j] += step;
            q
        };
        let g_p2 = eval_jcir_grad(bump(2.0 * hj));
        let g_p1 = eval_jcir_grad(bump(hj));
        let g_m1 = eval_jcir_grad(bump(-hj));
        let g_m2 = eval_jcir_grad(bump(-2.0 * hj));
        for i in 0..8 {
            let fd_hess = (-g_p2[i] + 8.0 * g_p1[i] - 8.0 * g_m1[i] + g_m2[i]) / (12.0 * hj);
            assert!(
                (jet.d2[i][j] - fd_hess).abs() <= 1e-9 * fd_hess.abs().max(1.0),
                "JCIR++ Dual2 d2[{i}][{j}] mismatch: ad={} fd={fd_hess}",
                jet.d2[i][j]
            );
        }
    }
}
