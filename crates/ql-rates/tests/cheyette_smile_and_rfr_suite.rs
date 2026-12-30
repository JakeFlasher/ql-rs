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

#[derive(Clone, Copy)]
enum FdTol {
    Abs(f64),
    RelOne(f64),
    RelVal(f64),
}

impl FdTol {
    fn passes(self, err: f64, fd: f64, val: f64) -> bool {
        match self {
            Self::Abs(t) => err < t,
            Self::RelOne(t) => err <= t * fd.abs().max(1.0),
            Self::RelVal(t) => err <= t * fd.abs().max(val.abs()),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_dual2_vs_fd4<const N: usize, const M: usize>(
    label: &str,
    base: [f64; N],
    h1: [f64; N],
    h2: [f64; N],
    d1_tol: [FdTol; M],
    d2_tol: [FdTol; M],
    eval_d2: impl FnOnce([Dual2<N>; N]) -> [Dual2<N>; M],
    mut eval_f64: impl FnMut([f64; N]) -> [f64; M],
    mut eval_dual: impl FnMut([Dual<N>; N]) -> [Dual<N>; M],
) -> [Dual2<N>; M] {
    let d2_vars: [Dual2<N>; N] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let jets = eval_d2(d2_vars);
    let bump = |axis: usize, step: f64| {
        let mut q = base;
        q[axis] += step;
        q
    };
    let mut eval_grad = |p: [f64; N]| -> [[f64; N]; M] {
        let dv: [Dual<N>; N] = std::array::from_fn(|i| Dual::variable(p[i], i));
        eval_dual(dv).map(|x| x.d)
    };
    for axis in 0..N {
        let p2 = eval_f64(bump(axis, 2.0 * h1[axis]));
        let p1 = eval_f64(bump(axis, h1[axis]));
        let m1 = eval_f64(bump(axis, -h1[axis]));
        let m2 = eval_f64(bump(axis, -2.0 * h1[axis]));
        for k in 0..M {
            let fd1 = (-p2[k] + 8.0 * p1[k] - 8.0 * m1[k] + m2[k]) / (12.0 * h1[axis]);
            let err = (jets[k].d1[axis] - fd1).abs();
            assert!(
                d1_tol[k].passes(err, fd1, jets[k].val),
                "{label}[{k}] d1[{axis}] mismatch: ad={} fd={fd1}",
                jets[k].d1[axis]
            );
        }

        let g_p2 = eval_grad(bump(axis, 2.0 * h2[axis]));
        let g_p1 = eval_grad(bump(axis, h2[axis]));
        let g_m1 = eval_grad(bump(axis, -h2[axis]));
        let g_m2 = eval_grad(bump(axis, -2.0 * h2[axis]));
        for k in 0..M {
            for row in 0..N {
                let fd2 = (-g_p2[k][row] + 8.0 * g_p1[k][row] - 8.0 * g_m1[k][row] + g_m2[k][row])
                    / (12.0 * h2[axis]);
                let err = (jets[k].d2[row][axis] - fd2).abs();
                assert!(
                    d2_tol[k].passes(err, fd2, jets[k].val),
                    "{label}[{k}] d2[{row}][{axis}] mismatch: ad={} fd={fd2}",
                    jets[k].d2[row][axis]
                );
            }
        }
    }
    jets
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
    // Eq. 12 evaluated with rational inputs before rounding.
    let expected = 65_097_527. / 391_144_000_000.;
    let legacy =
        ql_rates::Cheyette1F::explicit_local_variance_third_order(mu, k, w, dw_dt, dw_dk, d2w_dk2);
    assert!((exact_3rd - expected).abs() < 1e-16);
    assert!((legacy - expected).abs() < 1e-16);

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
    fn eval_2f<T: Real>(p: [T; 7], t: f64, k: f64, dw_dt: f64, d2w_dk2: f64) -> [T; 1] {
        let m = Cheyette2FLocalVol {
            mu1: p[0],
            mu2: p[1],
            sigma1: p[2],
            sigma2: p[3],
            rho: p[4],
        };
        [explicit_cheyette_2f_local_variance(
            &m,
            t,
            T::from_f64(k),
            p[5],
            T::from_f64(dw_dt),
            p[6],
            T::from_f64(d2w_dk2),
        )
        .unwrap()
        .total_local_variance]
    }
    let base = [0.03, 0.28, 0.011, 0.014, -0.55, w, dw_dk];
    let h = base.map(|x| 1e-3 * x.abs().max(1e-3));
    check_dual2_vs_fd4(
        "cheyette_2f_local_var",
        base,
        h,
        h,
        [FdTol::RelOne(1e-9)],
        [FdTol::RelOne(1e-9)],
        |p| eval_2f(p, t, k, dw_dt, d2w_dk2),
        |p| eval_2f(p, t, k, dw_dt, d2w_dk2),
        |p| eval_2f(p, t, k, dw_dt, d2w_dk2),
    );
}

#[test]
fn projected_reversion_is_invariant_to_common_volatility_units() {
    let m = |size| Cheyette2FLocalVol {
        mu1: 0.03,
        mu2: 0.28,
        sigma1: 0.011 * size,
        sigma2: 0.014 * size,
        rho: -0.55,
    };
    let reference = m(1.).effective_mean_reversion(2.).unwrap();
    for scale in [1e-200, 1e-16, 1e180] {
        assert!((m(scale).effective_mean_reversion(2.).unwrap() - reference).abs() < 1e-14);
    }
    let rho = (-1_f64).next_up();
    let equal = Cheyette2FLocalVol {
        mu1: 0.03,
        mu2: 0.03,
        sigma1: 0.01,
        sigma2: 0.01,
        rho,
    };
    let expected = 2. * (1. + rho) * 0.01_f64.powi(2) * (-0.12_f64).exp_m1() / -0.06;
    assert!((equal.baseline_total_variance(2.).unwrap() / expected - 1.).abs() < 1e-13);
    assert!((equal.effective_mean_reversion(2.).unwrap() - 0.03).abs() < 1e-14);
    let big = Cheyette2FLocalVol::from_1f(0.05, 1e160);
    assert!((big.baseline_total_variance(1e-100).unwrap() / 1e220 - 1.).abs() < 1e-13);
    assert!(big.baseline_total_variance(1.).is_err());
}

#[test]
fn normal_smile_prices_and_densities_keep_their_cash_units_and_check_inputs() {
    let m = CheyetteBachelierSabrSmile {
        alpha: 0.01,
        rho: 0.,
        nu: 0.,
    };
    let expected = 9.128344722912466e-54;
    let p = m.swaption_price(0., 0.4, 1., 1., 1e300, true).unwrap();
    assert!((p / expected - 1.).abs() < 2e-12);
    assert!(m.swaption_price(0., 0., 1., 1., f64::NAN, true).is_err());
    assert!(m.swaption_price(0., 0., 1., -1., 100., true).is_err());
    let tiny = CheyetteBachelierSabrSmile { alpha: 1e-16, ..m };
    let density = tiny.breeden_litzenberger_density(0., 0., 1.).unwrap();
    assert!((density * tiny.alpha - 0_f64.norm_pdf()).abs() < 1e-14);
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let make = |end| {
        RhwCoterminalSmileQuote::from_bachelier_vol(
            &curve,
            1e300,
            1.,
            vec![1., end],
            0.4,
            0.01,
            true,
        )
    };
    assert!((make(2.).unwrap().market_price / expected - 1.).abs() < 2e-12);
    assert!(make(f64::NAN).is_err());
}

#[test]
fn cheyette_normal_smile_keeps_the_left_wing_and_strike_greeks_near_minus_one() {
    let smile = CheyetteBachelierSabrSmile {
        alpha: 0.01,
        rho: -0.999_999_999_999,
        nu: 0.5,
    };
    let (vol, slope, curvature) = smile
        .normal_vol_and_strike_derivatives(0.03, -0.2, 2.)
        .unwrap();
    // Independent 92-digit log formula with central strike bumps of 1e-19.
    assert!((vol - 0.044_582_844_210_290_1).abs() < 1e-15);
    assert!((slope + 0.123_232_540_120_087_04).abs() < 1e-14);
    assert!((curvature + 0.107_903_441_729_633_15).abs() < 1e-13);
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
    fn eval_density<T: Real>(p: [T; 5], expiry: f64, swap_times: &[f64], k_probe: f64) -> [T; 2] {
        let c = sample_ois_curve(p[4]);
        let m = Cheyette2FLocalVol {
            mu1: p[0],
            mu2: T::from_f64(0.25),
            sigma1: T::from_f64(0.0085),
            sigma2: T::from_f64(0.0075),
            rho: T::from_f64(-0.40),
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
            swap_times,
            &sm,
            &[T::from_f64(k_probe)],
            None,
        )
        .unwrap();
        [res.nodes[0].state_x, res.nodes[0].short_rate_density]
    }
    let k_probe = 0.041_f64;
    let base = [0.04, 0.0085, -0.35, 0.45, 0.0];
    let h1 = std::array::from_fn(|i| if matches!(i, 1 | 4) { 1e-5 } else { 1e-4 });
    let h2 = std::array::from_fn(|i| if matches!(i, 1 | 4) { 1.5e-5 } else { 3e-4 });
    let jets = check_dual2_vs_fd4(
        "cheyette_density",
        base,
        h1,
        h2,
        [FdTol::Abs(1e-9), FdTol::RelOne(1e-9)],
        [FdTol::RelOne(1e-9), FdTol::RelVal(1e-9)],
        |p| eval_density(p, expiry, &swap_times, k_probe),
        |p| eval_density(p, expiry, &swap_times, k_probe),
        |p| eval_density(p, expiry, &swap_times, k_probe),
    );
    // 102-digit Bachelier price differences in strike, nu and curve shift.
    assert!((jets[1].d2[4][3] - 366.377_504_710_268_8).abs() < 1e-8);
}

// ---------------------------------------------------------------------------
// 2. Randomized Hull-White (`rHW`) Collapse, Fokker-Planck MC, Dual2 & IFT Calibration
// ---------------------------------------------------------------------------

#[test]
fn rhw_atm_right_vega_and_delayed_negative_rate_bond_exchange() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let sd = ((-0.1_f64).exp_m1() / -0.1).sqrt() * ((-0.05_f64).exp_m1() / -0.05);
    for v in [0., 1e-200, 1e-16, 1e-12] {
        let model = RandomizedHullWhite::new(c(0.05), c(0.), vec![(1., D::variable(v, 0))], 1);
        let strip = SwaptionSmileStripSpec {
            notional: c(1.),
            expiry: 1.,
            swap_times: vec![1., 2.],
            strikes: vec![c(0.)],
            is_payer: true,
        };
        let q = price_rhw_swaption_strip(&model, &curve, &strip).unwrap()[0];
        let vega = 0_f64.norm_pdf() * sd;
        if v > 0. {
            assert!((q.val / v - vega).abs() < 1e-13);
            // Differentiate 2 Phi(sd*v/2) - 1 before squaring the tiny width.
            assert!((q.d2[0][0] / v + 0.25 * sd * sd * vega).abs() < 1e-13);
        }
        assert!((q.d1[0] - vega).abs() < 1e-13);
    }
    let curve = FlatForwardCurve::new(Date::EPOCH, -0.015);
    let model = RandomizedHullWhite::new(0.05, 0., vec![(1., 0.01)], 1);
    let p0 = curve.discount_factor(2.);
    let f = p0 / curve.discount_factor(3.) - 1.;
    assert!(f < 0.);
    // At a one-year delay the bond-ratio loading gains exp(-a).
    let std_dev = 0.01 * sd * (-0.05_f64).exp();
    let expected = p0 * (2. * (0.5 * std_dev).norm_cdf() - 1.);
    for is_payer in [true, false] {
        let strip = SwaptionSmileStripSpec {
            notional: 1.,
            expiry: 1.,
            swap_times: vec![2., 3.],
            strikes: vec![f, 0., 0.03],
            is_payer,
        };
        let p = price_rhw_swaption_strip(&model, &curve, &strip).unwrap();
        assert!((p[0] - expected).abs() < 2e-15);
        for (&strike, &value) in strip.strikes.iter().zip(&p) {
            let bond = ql_vol::black76_price(
                curve.discount_factor(3.) / p0,
                1. / (1. + strike),
                std_dev,
                1.,
                p0 * (1. + strike),
                !is_payer,
            );
            assert!((value - bond).abs() < 2e-15);
        }
    }
}

#[test]
fn rhw_rejects_an_unidentified_quadrature_spread() {
    // A one-node quadrature never sees b_hat.
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let model = RandomizedHullWhite::new(0.05, 0.02, vec![(1., 0.01)], 1);
    let strip = SwaptionSmileStripSpec {
        notional: 100.,
        expiry: 1.,
        swap_times: vec![1., 2., 3.],
        strikes: vec![-0.005, 0., 0.005],
        is_payer: true,
    };
    let prices = price_rhw_swaption_strip(&model, &curve, &strip).unwrap();
    let quotes: Vec<_> = strip
        .strikes
        .iter()
        .zip(prices)
        .map(|(&strike, market_price)| RhwCoterminalSmileQuote {
            notional: 100.,
            expiry: 1.,
            swap_times: strip.swap_times.clone(),
            strike,
            market_price,
            weight: 1.,
            is_payer: true,
        })
        .collect();
    let cfg = RhwCalibrationConfig {
        n_quad: 1,
        ..Default::default()
    };
    assert!(calibrate_rhw_coterminal_smiles(&curve, &[1.], &quotes, &cfg).is_err());
}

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
    fn eval_rhw<T: Real>(p: [T; 6], swap_times: &[f64]) -> [T; 1] {
        let c = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), p[4]);
        let m = RandomizedHullWhite::new(p[0], p[1], vec![(1.0, p[2]), (3.0, p[3])], 5);
        let sp = SwaptionSmileStripSpec {
            notional: T::from_f64(1.0),
            expiry: 2.0,
            swap_times: swap_times.to_vec(),
            strikes: vec![p[5]],
            is_payer: true,
        };
        [price_rhw_swaption_strip(&m, &c, &sp).unwrap()[0]]
    }
    let base = [0.06, 0.025, 0.0085, 0.0110, 0.032, 0.035];
    let h = [5e-5; 6];
    let [jet] = check_dual2_vs_fd4(
        "rHW Dual2",
        base,
        h,
        h,
        [FdTol::Abs(1e-10)],
        [FdTol::RelOne(1e-9)],
        |p| eval_rhw(p, &swap_times),
        |p| eval_rhw(p, &swap_times),
        |p| eval_rhw(p, &swap_times),
    );

    // Also verify ArenaTape reverse-mode gradient matches Dual2.
    {
        let _guard = TapeScope::guard();
        let tv: [TapeVar; 6] = TapeScope::with_active(|t| base.map(|x| t.input(x)));
        let [out] = eval_rhw(tv, &swap_times);
        let adj = TapeScope::gradient_from(out);
        for i in 0..6 {
            assert!((adj.gradient(tv[i]) - jet.d1[i]).abs() < 1e-12);
        }
    }
}

fn rhw_single_coupon_mc(
    model: &RandomizedHullWhite<Dual<2>>,
    n_paths: usize,
    n_steps: usize,
) -> Result<RhwFokkerPlanckMcReport<Dual<2>>, RatesError> {
    let curve = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), Dual::variable(0.03, 0));
    let spec = SwaptionSmileStripSpec {
        notional: Dual::variable(1., 1),
        expiry: 1.,
        swap_times: vec![1., 2.],
        strikes: vec![Dual::from_value(0.025), Dual::from_value(0.04)],
        is_payer: true,
    };
    let cfg = RhwFokkerPlanckMcConfig {
        n_paths,
        n_steps,
        seed: 42,
    };
    simulate_rhw_fokker_planck_mc(model, &curve, &spec, &cfg)
}

#[test]
fn rhw_mc_prices_the_requested_draws_and_measures_pair_error() {
    // Three identical mixture branches reduce to one constant-parameter process.
    let c = Dual::<2>::from_value;
    let theta = 0.1_f64;
    let sigma = 0.02;
    let model = RandomizedHullWhite::new(c(theta), c(0.), vec![(1., c(sigma))], 3);

    // One Heun step from zero centered rate, then a single annual swap payment.
    let v = sigma * sigma * (1. - (-2. * theta).exp()) / (2. * theta);
    let b = (1. - (-theta).exp()) / theta;
    let rng = ql_math::PhiloxRng::new(42);
    let paths: [[f64; 2]; 5] = std::array::from_fn(|i| {
        let dw = sigma * rng.normal4((i / 2) as u64, 0)[0] * if i % 2 == 0 { 1. } else { -1. };
        let x = dw + 0.5 * (v - theta * dw);
        let df = (-0.03 - 0.5 * x).exp();
        let bond = (-0.03 - b * x - 0.5 * b * b * v).exp();
        [df, df * (1. - 1.025 * bond).max(0.)]
    });
    for n in 2..=5 {
        let report = rhw_single_coupon_mc(&model, n, 1).unwrap();
        let estimates = [
            (report.expiry_zcb_price.val, report.expiry_zcb_std_error),
            (report.swaption_prices[0].val, report.swaption_std_errors[0]),
        ];
        for (i, (mean, se)) in estimates.into_iter().enumerate() {
            let expected = paths[..n].iter().map(|p| p[i]).sum::<f64>() / n as f64;
            assert!(
                (mean - expected).abs() < 1e-14,
                "{n} paths: {mean} vs {expected}"
            );
            assert!(se.is_finite() && se >= 0.);
            if n == 2 {
                assert_eq!(se, 0.);
            }
            if n == 4 {
                let [a, b, c, d, _] = paths.map(|p| p[i]);
                assert!((se - (a + b - c - d).abs() / 4.).abs() < 1e-14);
            }
        }
        assert_eq!(
            report.swaption_prices[0].d[1],
            report.swaption_prices[0].val
        );
    }
    for (n, steps) in [(1, 1), (2, 0), (usize::MAX, 1), (2, usize::MAX)] {
        assert!(rhw_single_coupon_mc(&model, n, steps).is_err());
    }
}

#[test]
fn rhw_mc_zero_volatility_reduces_to_discounted_intrinsic() {
    let c = Dual::<2>::from_value;
    let price = |sigma, spread| {
        let model = RandomizedHullWhite::new(c(0.06), c(spread), vec![(1., c(sigma))], 5);
        rhw_single_coupon_mc(&model, 5, 4)
    };
    let mc = price(0., 0.035).unwrap();
    let df = (-0.03_f64).exp();
    let terminal = 1.025 * (-0.06_f64).exp();
    assert!((mc.expiry_zcb_price.val - df).abs() < 1e-14);
    assert!((mc.swaption_prices[0].val - (df - terminal)).abs() < 1e-14);
    assert!((mc.swaption_prices[0].d[0] - (2. * terminal - df)).abs() < 1e-14);
    assert_eq!(mc.swaption_prices[1].into_parts(), c(0.).into_parts());
    assert_eq!(mc.expiry_zcb_std_error, 0.);
    assert_eq!(mc.swaption_std_errors, [0.; 2]);
    assert!(price(f64::MAX, 0.035).is_err());
    // Positive variance in some branches, underflow to zero in others.
    assert!(price(1e-153, 1e20).is_err());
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
    for scale in [1e-90, 1e170] {
        let mut scaled = quotes.clone();
        for q in &mut scaled {
            q.weight *= scale;
        }
        let fit = calibrate_rhw_coterminal_smiles(&curve, &pillar_times, &scaled, &cfg).unwrap();
        assert!((fit.model.a_hat - cal.model.a_hat).abs() < 1e-10);
        assert!((fit.model.b_hat - cal.model.b_hat).abs() < 1e-10);
        assert!((fit.rmse / scale - cal.rmse).abs() < 1e-12);
    }
    let mut invalid = quotes.clone();
    invalid[1].market_price = -1.;
    assert!(calibrate_rhw_coterminal_smiles(&curve, &pillar_times, &invalid, &cfg).is_err());
    let mut short = cfg.clone();
    short.max_iter = 1;
    assert!(calibrate_rhw_coterminal_smiles(&curve, &pillar_times, &quotes, &short).is_err());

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
    fn eval_jcir<T: Real>(p: [T; 8], s: f64, end_t: f64) -> [T; 1] {
        let c = sample_ois_curve(p[7]);
        let proc = CirPlusPlusJumpProcess::new(p[0], p[1], p[2], p[3], p[4], p[5]);
        [price_affine_rfr_caplet_strip(
            &proc,
            &c,
            AffineRfrOptionKind::BackwardLookingCaplet,
            0.0,
            s,
            end_t,
            &[p[6]],
            None,
        )
        .unwrap()[0]]
    }
    let base = [0.025, 0.006, 0.25, 0.065, 0.8, 0.008, 0.032, 0.0];
    let h1 = [5e-5; 8];
    let h2 = base.map(|x| 1e-3 * x.abs().max(1e-2));
    check_dual2_vs_fd4(
        "JCIR++ Dual2",
        base,
        h1,
        h2,
        [FdTol::Abs(1e-10)],
        [FdTol::RelOne(1e-9)],
        |p| eval_jcir(p, s, end_t),
        |p| eval_jcir(p, s, end_t),
        |p| eval_jcir(p, s, end_t),
    );
}

#[test]
fn cheyette_rhw_and_rfr_tape_rollback_on_err_leaves_zero_leaked_ops() {
    let guard = TapeScope::guard();
    let shift = TapeScope::with_active(|t| t.input(0.0));
    let mu1 = TapeScope::with_active(|t| t.input(0.05));
    let mu2 = TapeScope::with_active(|t| t.input(0.12));
    let sig1 = TapeScope::with_active(|t| t.input(0.01));
    let sig2 = TapeScope::with_active(|t| t.input(0.008));
    let rho = TapeScope::with_active(|t| t.input(-0.3));
    let curve = sample_ois_curve(shift);
    let chey2f = Cheyette2FLocalVol {
        mu1,
        mu2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
    };
    let smile = CheyetteBachelierSabrSmile {
        alpha: TapeScope::with_active(|t| t.input(0.008)),
        rho: TapeScope::with_active(|t| t.input(-0.2)),
        nu: TapeScope::with_active(|t| t.input(0.35)),
    };

    // 1. explicit_cheyette_1f_local_variance_exact fails on negative local variance after recording ops.
    let w_tv = TapeScope::with_active(|t| t.input(1e-4));
    let dw_dt_tv = TapeScope::with_active(|t| t.input(-1.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        explicit_cheyette_1f_local_variance_exact(
            mu1,
            TapeVar::from_f64(0.01),
            w_tv,
            dw_dt_tv,
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(0.0),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. calibrate_cheyette_short_rate_density fails on 2nd strike below the terminal accrual bound after 1st strike records ops.
    let swap_times = [1.0, 2.0, 3.0, 4.0, 5.0];
    let k_ok = TapeScope::with_active(|t| t.input(0.032));
    let k_bad = TapeScope::with_active(|t| t.input(-1.5));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        calibrate_cheyette_short_rate_density(
            &chey2f,
            &curve,
            1.0,
            &swap_times,
            &smile,
            &[k_ok, k_bad],
            None,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. price_rhw_swaption_strip fails after quadrature_branches records ops.
    let rhw = RandomizedHullWhite::new(
        TapeScope::with_active(|t| t.input(0.04)),
        TapeScope::with_active(|t| t.input(0.01)),
        vec![(5.0, TapeScope::with_active(|t| t.input(0.009)))],
        5,
    );
    let bad_strip = SwaptionSmileStripSpec {
        notional: TapeVar::from_f64(1.0),
        expiry: 1.0,
        swap_times: swap_times.to_vec(),
        strikes: vec![k_ok, k_bad],
        is_payer: true,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(price_rhw_swaption_strip(&rhw, &curve, &bad_strip).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. rhw_fokker_planck_drift fails on zero branch variance after quadrature_branches & forward ops.
    let zero_vol_rhw = RandomizedHullWhite::new(
        TapeScope::with_active(|t| t.input(0.04)),
        TapeScope::with_active(|t| t.input(0.01)),
        vec![(5.0, TapeScope::with_active(|t| t.input(0.0)))],
        3,
    );
    let y_tv = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        rhw_fokker_planck_drift(&zero_vol_rhw, &curve, 1.0, y_tv, TapeVar::from_f64(0.0)).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 5. simulate_rhw_fokker_planck_mc fails validation cleanly (and invalid n_quad in quadrature_branches).
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        simulate_rhw_fokker_planck_mc(
            &rhw,
            &curve,
            &bad_strip,
            &RhwFokkerPlanckMcConfig {
                n_paths: 1,
                n_steps: 4,
                seed: 7,
            },
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 6. price_affine_rfr_caplet_strip fails mid-execution (in-accrual missing accrued_compound after zero_coupon_bond ops).
    let jcir = CirPlusPlusJumpProcess::new(
        TapeScope::with_active(|t| t.input(0.025)),
        TapeScope::with_active(|t| t.input(0.006)),
        TapeScope::with_active(|t| t.input(0.25)),
        TapeScope::with_active(|t| t.input(0.06)),
        TapeScope::with_active(|t| t.input(0.5)),
        TapeScope::with_active(|t| t.input(0.008)),
    );
    let k_rfr = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        price_affine_rfr_caplet_strip(
            &jcir,
            &curve,
            AffineRfrOptionKind::BackwardLookingCaplet,
            1.1,
            1.0,
            1.5,
            &[k_rfr],
            None,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn rhw_posterior_respects_rate_units_and_extreme_state_limits() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let posterior = |sigma: f64, spread, x| {
        let model = RandomizedHullWhite::new(0.06, spread, vec![(1., sigma)], 5);
        let (drift, weights) = rhw_fokker_planck_drift(&model, &curve, 1., x, 0.).unwrap();
        assert!(drift.is_finite() && weights.iter().all(|w| w.is_finite() && *w >= 0.));
        assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
        (drift, weights, model.quadrature_branches().unwrap())
    };
    let (_, reference, _) = posterior(0.01, 0.02, 0.01);
    for sigma in [0.01, 1e-14, 1e-200] {
        let (_, weights, _) = posterior(sigma, 0.02, sigma);
        for (w, expected) in weights.iter().zip(&reference) {
            assert!((w - expected).abs() < 5e-14);
        }
        let (drift, weights, branches) = posterior(sigma, 0.02, 1e200);
        let (i, &(_, slow)) = branches
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
            .unwrap();
        assert_eq!(weights[i], 1.);
        assert!((drift / 1e200 + slow).abs() < 1e-15);
        let (_, tied, priors) = posterior(sigma, 0., -1e200);
        for (weight, (prior, _)) in tied.into_iter().zip(priors) {
            assert!((weight - prior).abs() < 5e-14);
        }
    }
}

#[test]
fn legacy_affine_bond_keeps_representable_price_and_state_risk() {
    type D = Dual2<1>;
    let m = Cheyette1F { mu: D::zero() };
    let curve = FlatForwardCurve::new(Date::EPOCH, D::from_value(200. * 10_f64.ln()));
    let price = m.discount_bond(&curve, 0., 1., D::variable(-720., 0), D::zero());
    let expected = (720. - 200. * 10_f64.ln()).exp();
    for x in [price.val, -price.d1[0], price.d2[0][0]] {
        assert!((x / expected - 1.).abs() < 1e-13);
    }
}

#[test]
fn short_rate_density_uses_the_terminal_accrual_limit_and_keeps_strike_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let smile = CheyetteBachelierSabrSmile {
        alpha: c(0.6),
        rho: c(0.),
        nu: c(0.),
    };
    let invert = |mu, times: &[f64], k| {
        let model = Cheyette2FLocalVol::from_1f(c(mu), c(0.01));
        calibrate_cheyette_short_rate_density(
            &model,
            &curve,
            1.,
            times,
            &smile,
            &[D::variable(k, 0)],
            Some(c(0.)),
        )
    };
    // Two coupons, 2y then 6m. The lower asymptote is -2.
    let x = -2_f64;
    let k = (2.5 * x).exp_m1() / (2. * (0.5 * x).exp() + 0.5);
    let irregular = invert(0., &[1., 3., 3.5], k).unwrap().nodes[0];
    assert!((irregular.state_x.val - x).abs() < 1e-13);
    assert!(invert(0., &[1., 3., 3.5], -2.).is_err());

    for scale in [1e-200, 1., 1e200] {
        let scaled = DiscountCurve::new(Date::EPOCH, vec![1., 2.], vec![c(scale); 2]);
        let model = Cheyette2FLocalVol::from_1f(c(0.), c(0.01));
        let n = calibrate_cheyette_short_rate_density(
            &model,
            &scaled,
            1.,
            &[1., 2.],
            &smile,
            &[c(0.01)],
            Some(c(0.)),
        )
        .unwrap()
        .nodes[0];
        let expected = 1.01_f64.powi(2) * (0.01_f64 / 0.6).norm_pdf() / 0.6;
        assert!((n.short_rate_density.val / expected - 1.).abs() < 1e-13);
        assert!((n.deflated_annuity.val / scale * 1.01 - 1.).abs() < 1e-13);
    }
    for k in [1e-20, -1e-20] {
        let n = invert(0., &[1., 2.], k).unwrap().nodes[0];
        assert!((n.state_x.val / k - 1.).abs() < 1e-13);
        assert!((n.state_x.d2[0][0] + 1.).abs() < 1e-13);
    }
    // A one-coupon swap has S(x) = exp(G x) - 1. This root is below -100.
    let k = -1. + 1e-9;
    let g = -(-5_f64).exp_m1() / 5.;
    let n = invert(5., &[1., 2.], k).unwrap().nodes[0];
    assert!((n.state_x.val * g - k.ln_1p()).abs() < 1e-13);
    assert!((n.state_x.d1[0] * g * (1. + k) - 1.).abs() < 1e-13);
    assert!((n.state_x.d2[0][0] * g * (1. + k).powi(2) + 1.).abs() < 1e-13);
    assert!((n.swap_rate_slope.val / (g * (1. + k)) - 1.).abs() < 1e-13);
}

#[test]
fn gaussian_affine_rfr_atm_retains_the_exact_small_width_and_right_vega() {
    use AffineRfrOptionKind::*;
    type D = Dual<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    for v in [0., 1e-200, 1e-12, 1e-8] {
        let model = GaussianHullWhiteProcess::new(c(0.), D::variable(v, 0));
        for (kind, time) in [
            (ForwardLookingCaplet, 1_f64),
            (ForwardLookingFloorlet, 1.),
            (BackwardLookingCaplet, 4. / 3.),
            (BackwardLookingFloorlet, 4. / 3.),
            (TermBasisCaplet, 1. / 3.),
        ] {
            let p = price_affine_rfr_caplet_strip(&model, &curve, kind, 0., 1., 2., &[c(0.)], None)
                .unwrap()[0];
            let vega = time.sqrt() * 0_f64.norm_pdf();
            assert!((p.d[0] - vega).abs() < 1e-14, "{kind:?}, sigma={v}, {p:?}");
            if v > 0. {
                assert!((p.val / v - vega).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn affine_optionlets_use_the_observed_fixing_and_remaining_clock() {
    use AffineRfrOptionKind::*;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let flat = GaussianHullWhiteProcess::new(0., 0.);
    for kind in [ForwardLookingFloorlet, BackwardLookingFloorlet] {
        let option =
            |t, acc| price_affine_rfr_caplet_strip(&flat, &curve, kind, t, 1., 2., &[1e-20], acc);
        assert!(option(1_f64.next_up(), None).is_err());
        assert!(option(2_f64.next_up(), Some(1.)).is_err());
        assert_eq!(option(1.5, Some(1.)).unwrap()[0], 1e-20);
        assert_eq!(option(2., Some(1.)).unwrap()[0], 1e-20);
    }

    let tiny = FlatForwardCurve::new(Date::EPOCH, 1e-20);
    let price =
        price_affine_rfr_caplet_strip(&flat, &tiny, ForwardLookingCaplet, 0., 1., 2., &[0.], None)
            .unwrap()[0];
    assert!((price / 1e-20 - 1.).abs() < 1e-14);

    let observed = GaussianHullWhiteProcess::with_state(0., 0., 1e-20);
    for (t, remaining) in [(0.5, 1.), (1., 1.), (1.5, 0.5)] {
        let p = price_affine_rfr_caplet_strip(
            &observed,
            &tiny,
            BackwardLookingCaplet,
            t,
            1.,
            2.,
            &[0.],
            Some(1.),
        )
        .unwrap()[0];
        assert!((p / 2e-20 - remaining).abs() < 1e-14);
    }

    // At a=0, P(t,u) follows directly from Var(int_0^u W_s ds)=u^3/3.
    let sigma = 0.012_f64;
    let x = 0.02;
    let model = GaussianHullWhiteProcess::with_state(0., sigma, x);
    let bond = |t: f64, u: f64| {
        let dt = u - t;
        (-x * dt + sigma * sigma * (dt.powi(3) - u.powi(3) + t.powi(3)) / 6.).exp()
    };
    for (t, p0, time, acc) in [
        (0.25, bond(0.25, 1.), 0.75 + 1. / 3., None),
        (1.5, 1.012, 0.5_f64.powi(3) / 3., Some(1.012)),
    ] {
        let k = p0 / bond(t, 2.) - 1.;
        let expected = p0 * (2. * (0.5 * sigma * time.sqrt()).norm_cdf() - 1.);
        let price = price_affine_rfr_caplet_strip(
            &model,
            &curve,
            BackwardLookingCaplet,
            t,
            1.,
            2.,
            &[k],
            acc,
        )
        .unwrap()[0];
        assert!((price - expected).abs() < 1e-14);
    }
    let short = FlatForwardCurve::new(Date::EPOCH, 1e15);
    let p = flat.zero_coupon_bond(&short, 0., 1e-16).unwrap();
    assert!((p - (-0.1_f64).exp()).abs() < 1e-14);
}
