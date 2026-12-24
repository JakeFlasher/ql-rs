use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_math::ou_moments::decay_ratio;
use ql_models::{CosHestonEngine, HestonParams};
use ql_rates::{
    CheyetteCirSmileSpec, G2BermudanFftSpec, try_price_cheyette_cir_smile,
    try_price_g2_bermudan_fft,
};
use ql_vol::black76_undiscounted;

fn g2_european_closed_form(s: &G2BermudanFftSpec<f64>, tk: f64) -> (f64, f64) {
    let rem = (s.maturity - tk).max(0.0);
    let wa = decay_ratio(s.mean_reversion_a * rem);
    let wb = decay_ratio(s.mean_reversion_b * rem);
    let vx = s.sigma_a * s.sigma_a * tk * decay_ratio(2.0 * s.mean_reversion_a * tk);
    let vy = s.sigma_b * s.sigma_b * tk * decay_ratio(2.0 * s.mean_reversion_b * tk);
    let cxy = s.correlation
        * s.sigma_a
        * s.sigma_b
        * tk
        * decay_ratio((s.mean_reversion_a + s.mean_reversion_b) * tk);
    let sd = (wa * wa * vx + wb * wb * vy + 2.0 * wa * wb * cxy).sqrt();
    let diff = s.forward - s.strike;
    let d = diff / sd;
    let price = s.discount * (diff * d.norm_cdf() + sd * d.norm_pdf());
    (price, d.norm_cdf())
}

#[test]
fn bermudan_fft_fixture_is_finite_and_nonnegative() {
    let s = G2BermudanFftSpec {
        forward: 0.03,
        strike: 0.03,
        maturity: 5.0,
        exercise_times: vec![1.0, 2.0, 3.0],
        mean_reversion_a: 0.1,
        mean_reversion_b: 0.2,
        sigma_a: 0.01,
        sigma_b: 0.015,
        correlation: 0.3,
        grid_size: 32,
        grid_width: 8.0,
        discount: 0.9,
    };
    let r = try_price_g2_bermudan_fft(&s).unwrap();
    assert!(r.price.is_finite() && r.price >= 0.0);
    assert_eq!(r.exercise_probability.len(), 3);
    assert!(r.used_bluestein);

    // Genuine survival-conditioned exercise probabilities: 0 <= p_k <= 1 and sum_k p_k <= 1.
    let mut sum_p = 0.0;
    for &pk in &r.exercise_probability {
        assert!((0.0..=1.0).contains(&pk), "invalid prob {pk}");
        sum_p += pk;
    }
    assert!(sum_p > 0.0 && sum_p <= 1.0 + 1e-12, "sum_p={sum_p}");

    // Bermudan price >= max individual European price (strictly greater under positive mean reversion).
    let max_eu = s
        .exercise_times
        .iter()
        .map(|&tk| g2_european_closed_form(&s, tk).0)
        .fold(0.0_f64, f64::max);
    assert!(
        r.price > max_eu,
        "Bermudan {} must strictly exceed max European {max_eu}",
        r.price
    );
}

#[test]
fn g2_bermudan_single_exercise_1f_limit_grid_convergence_and_ad() {
    let base = G2BermudanFftSpec {
        forward: 0.035,
        strike: 0.03,
        maturity: 5.0,
        exercise_times: vec![1.0, 2.5, 4.0],
        mean_reversion_a: 0.12,
        mean_reversion_b: 0.25,
        sigma_a: 0.01,
        sigma_b: 0.014,
        correlation: -0.35,
        grid_size: 32,
        grid_width: 8.0,
        discount: 0.88,
    };

    // 1. Single-exercise matches exact 2F European closed form to machine precision.
    for &tk in &[1.0, 2.5, 4.0] {
        let single = G2BermudanFftSpec {
            exercise_times: vec![tk],
            ..base.clone()
        };
        let r = try_price_g2_bermudan_fft(&single).unwrap();
        let (eu_price, eu_prob) = g2_european_closed_form(&single, tk);
        assert!(
            (r.price - eu_price).abs() < 1e-13,
            "tk={tk}: got {} vs exact {eu_price}",
            r.price
        );
        assert!((r.exercise_probability[0] - eu_prob).abs() < 1e-13);
    }

    // 2. 1F limit (sigma_b -> 0): smooth convergence from sigma_b = 1e-7 to sigma_b = 0.0,
    // independent of correlation and mean_reversion_b.
    let s_1f_zero = G2BermudanFftSpec {
        sigma_b: 0.0,
        ..base.clone()
    };
    let s_1f_tiny = G2BermudanFftSpec {
        sigma_b: 1e-7,
        ..base.clone()
    };
    let s_1f_diff_b = G2BermudanFftSpec {
        sigma_b: 0.0,
        mean_reversion_b: 0.8,
        correlation: 0.7,
        ..base.clone()
    };
    let r_zero = try_price_g2_bermudan_fft(&s_1f_zero).unwrap();
    let r_tiny = try_price_g2_bermudan_fft(&s_1f_tiny).unwrap();
    let r_diff_b = try_price_g2_bermudan_fft(&s_1f_diff_b).unwrap();
    assert!((r_zero.price - r_tiny.price).abs() < 1e-6);
    assert!((r_zero.price - r_diff_b.price).abs() < 1e-6);

    // 3. Grid convergence across power-of-2 and non-power-of-2 sizes.
    let p24 = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        grid_size: 24,
        ..base.clone()
    })
    .unwrap()
    .price;
    let p32 = try_price_g2_bermudan_fft(&base).unwrap().price;
    let p48 = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        grid_size: 48,
        ..base.clone()
    })
    .unwrap()
    .price;
    assert!((p24 - p48).abs() < 5e-4, "p24={p24} p48={p48}");
    assert!((p32 - p48).abs() < 2e-4, "p32={p32} p48={p48}");

    // 4. Dual, Dual2, and TapeVar AD parity against central finite differences.
    let small = G2BermudanFftSpec {
        grid_size: 20,
        exercise_times: vec![1.0, 2.5],
        ..base.clone()
    };
    let rep_d2 = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        forward: Dual2::<2>::variable(small.forward, 0),
        strike: Dual2::from_value(small.strike),
        maturity: Dual2::from_value(small.maturity),
        exercise_times: small
            .exercise_times
            .iter()
            .map(|&t| Dual2::from_value(t))
            .collect(),
        mean_reversion_a: Dual2::from_value(small.mean_reversion_a),
        mean_reversion_b: Dual2::from_value(small.mean_reversion_b),
        sigma_a: Dual2::variable(small.sigma_a, 1),
        sigma_b: Dual2::from_value(small.sigma_b),
        correlation: Dual2::from_value(small.correlation),
        grid_size: small.grid_size,
        grid_width: Dual2::from_value(small.grid_width),
        discount: Dual2::from_value(small.discount),
    })
    .unwrap();
    let rep_d1 = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        forward: Dual::<2>::variable(small.forward, 0),
        strike: Dual::from_value(small.strike),
        maturity: Dual::from_value(small.maturity),
        exercise_times: small
            .exercise_times
            .iter()
            .map(|&t| Dual::from_value(t))
            .collect(),
        mean_reversion_a: Dual::from_value(small.mean_reversion_a),
        mean_reversion_b: Dual::from_value(small.mean_reversion_b),
        sigma_a: Dual::variable(small.sigma_a, 1),
        sigma_b: Dual::from_value(small.sigma_b),
        correlation: Dual::from_value(small.correlation),
        grid_size: small.grid_size,
        grid_width: Dual::from_value(small.grid_width),
        discount: Dual::from_value(small.discount),
    })
    .unwrap();

    let hf = 1e-6;
    let hs = 1e-6;
    let p0 = try_price_g2_bermudan_fft(&small).unwrap().price;
    let pf_up = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        forward: small.forward + hf,
        ..small.clone()
    })
    .unwrap()
    .price;
    let pf_dn = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        forward: small.forward - hf,
        ..small.clone()
    })
    .unwrap()
    .price;
    let ps_up = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        sigma_a: small.sigma_a + hs,
        ..small.clone()
    })
    .unwrap()
    .price;
    let ps_dn = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        sigma_a: small.sigma_a - hs,
        ..small.clone()
    })
    .unwrap()
    .price;

    let fd_f = (pf_up - pf_dn) / (2.0 * hf);
    let fd_s = (ps_up - ps_dn) / (2.0 * hs);
    let fd_ff = (pf_up - 2.0 * p0 + pf_dn) / (hf * hf);
    assert!(
        (rep_d1.price.d[0] - fd_f).abs() < 1e-5,
        "dF: {} vs {fd_f}",
        rep_d1.price.d[0]
    );
    assert!(
        (rep_d1.price.d[1] - fd_s).abs() < 1e-5,
        "dSa: {} vs {fd_s}",
        rep_d1.price.d[1]
    );
    assert!((rep_d2.price.d1[0] - fd_f).abs() < 1e-5);
    assert!((rep_d2.price.d1[1] - fd_s).abs() < 1e-5);
    assert!(
        (rep_d2.price.d2[0][0] - fd_ff).abs() < 5e-3 * fd_ff.abs().max(1.0),
        "d2F: {} vs {fd_ff}",
        rep_d2.price.d2[0][0]
    );

    let guard = TapeScope::guard();
    let [f_tv, sa_tv] =
        TapeScope::with_active(|t| [t.input(small.forward), t.input(small.sigma_a)]);
    let rep_tv = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
        forward: f_tv,
        strike: TapeVar::from_f64(small.strike),
        maturity: TapeVar::from_f64(small.maturity),
        exercise_times: small
            .exercise_times
            .iter()
            .map(|&t| TapeVar::from_f64(t))
            .collect(),
        mean_reversion_a: TapeVar::from_f64(small.mean_reversion_a),
        mean_reversion_b: TapeVar::from_f64(small.mean_reversion_b),
        sigma_a: sa_tv,
        sigma_b: TapeVar::from_f64(small.sigma_b),
        correlation: TapeVar::from_f64(small.correlation),
        grid_size: small.grid_size,
        grid_width: TapeVar::from_f64(small.grid_width),
        discount: TapeVar::from_f64(small.discount),
    })
    .unwrap();
    let grad = TapeScope::gradient_from(rep_tv.price);
    assert!((grad.gradient(f_tv) - rep_d1.price.d[0]).abs() < 1e-10);
    assert!((grad.gradient(sa_tv) - rep_d1.price.d[1]).abs() < 1e-10);

    // Tape rollback on invalid input.
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_price_g2_bermudan_fft(&G2BermudanFftSpec {
            forward: f_tv,
            strike: TapeVar::from_f64(small.strike),
            maturity: TapeVar::from_f64(small.maturity),
            exercise_times: vec![TapeVar::from_f64(2.0), TapeVar::from_f64(1.0)],
            mean_reversion_a: TapeVar::from_f64(small.mean_reversion_a),
            mean_reversion_b: TapeVar::from_f64(small.mean_reversion_b),
            sigma_a: sa_tv,
            sigma_b: TapeVar::from_f64(small.sigma_b),
            correlation: TapeVar::from_f64(small.correlation),
            grid_size: small.grid_size,
            grid_width: TapeVar::from_f64(small.grid_width),
            discount: TapeVar::from_f64(small.discount),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn cheyette_cir_smile_has_positive_gamma() {
    let s = CheyetteCirSmileSpec {
        forward: 0.03,
        strike: 0.03,
        maturity: 2.0,
        rate_vol: 0.01,
        variance_mean_reversion: 0.3,
        variance_long_run: 0.02,
        variance_vol_of_vol: 0.2,
        correlation: -0.25,
    };
    let r = try_price_cheyette_cir_smile(&s).unwrap();
    assert!(r.price.is_finite() && r.gamma > 0.0);
    assert!(r.implied_volatility.is_finite() && r.implied_volatility > 0.0);
    assert!(r.delta > 0.0 && r.delta < 1.0);
}

#[test]
fn cheyette_cir_smile_skew_curvature_black_limit_heston_parity_and_ad() {
    let base = CheyetteCirSmileSpec {
        forward: 0.04,
        strike: 0.04,
        maturity: 2.0,
        rate_vol: 0.20,
        variance_mean_reversion: 1.2,
        variance_long_run: 0.04,
        variance_vol_of_vol: 0.35,
        correlation: -0.50,
    };

    // 1. Exact Black-76 reduction at variance_vol_of_vol == 0 and smooth xi -> 0 limit.
    let s_black = CheyetteCirSmileSpec {
        variance_vol_of_vol: 0.0,
        strike: 0.045,
        ..base
    };
    let r_black = try_price_cheyette_cir_smile(&s_black).unwrap();
    let expected_b76 = black76_undiscounted(0.04, 0.045, 0.20, 2.0, true);
    assert!((r_black.price - expected_b76).abs() < 1e-14);
    assert!((r_black.implied_volatility - 0.20).abs() < 1e-14);
    let r_tiny_xi = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        variance_vol_of_vol: 1e-6,
        ..s_black
    })
    .unwrap();
    assert!(
        (r_tiny_xi.price - expected_b76).abs() < 1e-8,
        "tiny_xi={} b76={expected_b76}",
        r_tiny_xi.price
    );
    assert!((r_tiny_xi.implied_volatility - 0.20).abs() < 1e-6);

    // 2. Price matches high-order CosHestonEngine across strikes to < 1e-11.
    let engine = CosHestonEngine {
        n_terms: 512,
        l_trunc: 14.0,
    };
    let hp = HestonParams {
        v0: base.rate_vol * base.rate_vol,
        kappa: base.variance_mean_reversion,
        theta: base.variance_long_run,
        sigma_v: base.variance_vol_of_vol,
        rho: base.correlation,
    };
    for k in [0.03, 0.035, 0.04, 0.045, 0.05] {
        let r = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec { strike: k, ..base }).unwrap();
        let ref_p = engine.price(&hp, base.forward, k, 0.0, 0.0, base.maturity, true);
        assert!(
            (r.price - ref_p).abs() < 1e-11,
            "k={k}: got {} vs Heston COS {ref_p}",
            r.price
        );
    }

    // 3. Real skew driven by correlation and smile curvature driven by variance_vol_of_vol.
    let iv_low_neg = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        strike: 0.032,
        ..base
    })
    .unwrap()
    .implied_volatility;
    let iv_atm_neg = try_price_cheyette_cir_smile(&base)
        .unwrap()
        .implied_volatility;
    let iv_hi_neg = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        strike: 0.048,
        ..base
    })
    .unwrap()
    .implied_volatility;
    assert!(
        iv_low_neg > iv_atm_neg && iv_atm_neg > iv_hi_neg,
        "negative correlation must yield downward skew: {iv_low_neg} > {iv_atm_neg} > {iv_hi_neg}"
    );
    let butterfly = iv_low_neg + iv_hi_neg - 2.0 * iv_atm_neg;
    assert!(
        butterfly > 1e-4,
        "vol-of-vol must generate positive smile curvature: {butterfly}"
    );

    let iv_low_pos = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        strike: 0.032,
        correlation: 0.50,
        ..base
    })
    .unwrap()
    .implied_volatility;
    let iv_hi_pos = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        strike: 0.048,
        correlation: 0.50,
        ..base
    })
    .unwrap()
    .implied_volatility;
    assert!(
        iv_hi_pos > iv_low_pos,
        "positive correlation must invert skew: {iv_hi_pos} > {iv_low_pos}"
    );

    // 4. Exact term-by-term Delta & Gamma parity with Dual2 price derivatives, plus IFT IV AD.
    let s_d2 = CheyetteCirSmileSpec {
        forward: Dual2::<2>::variable(base.forward, 0),
        strike: Dual2::from_value(0.036),
        maturity: Dual2::from_value(base.maturity),
        rate_vol: Dual2::from_value(base.rate_vol),
        variance_mean_reversion: Dual2::from_value(base.variance_mean_reversion),
        variance_long_run: Dual2::from_value(base.variance_long_run),
        variance_vol_of_vol: Dual2::variable(base.variance_vol_of_vol, 1),
        correlation: Dual2::from_value(base.correlation),
    };
    let r_d2 = try_price_cheyette_cir_smile(&s_d2).unwrap();
    assert!((r_d2.delta.val - r_d2.price.d1[0]).abs() < 1e-11);
    assert!((r_d2.gamma.val - r_d2.price.d2[0][0]).abs() < 1e-9);

    let h = 1e-6;
    let s_f = CheyetteCirSmileSpec {
        strike: 0.036,
        ..base
    };
    let iv_up = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        variance_vol_of_vol: s_f.variance_vol_of_vol + h,
        ..s_f
    })
    .unwrap()
    .implied_volatility;
    let iv_dn = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        variance_vol_of_vol: s_f.variance_vol_of_vol - h,
        ..s_f
    })
    .unwrap()
    .implied_volatility;
    let fd_iv_xi = (iv_up - iv_dn) / (2.0 * h);
    assert!(
        (r_d2.implied_volatility.d1[1] - fd_iv_xi).abs() < 1e-6,
        "dIV/dxi ad={} fd={fd_iv_xi}",
        r_d2.implied_volatility.d1[1]
    );

    let guard = TapeScope::guard();
    let [f_tv, xi_tv] =
        TapeScope::with_active(|t| [t.input(s_f.forward), t.input(s_f.variance_vol_of_vol)]);
    let r_tv = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        forward: f_tv,
        strike: TapeVar::from_f64(s_f.strike),
        maturity: TapeVar::from_f64(s_f.maturity),
        rate_vol: TapeVar::from_f64(s_f.rate_vol),
        variance_mean_reversion: TapeVar::from_f64(s_f.variance_mean_reversion),
        variance_long_run: TapeVar::from_f64(s_f.variance_long_run),
        variance_vol_of_vol: xi_tv,
        correlation: TapeVar::from_f64(s_f.correlation),
    })
    .unwrap();
    let grad_iv = TapeScope::gradient_from(r_tv.implied_volatility);
    assert!((grad_iv.gradient(xi_tv) - fd_iv_xi).abs() < 1e-6);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
            forward: f_tv,
            strike: TapeVar::from_f64(-0.01),
            maturity: TapeVar::from_f64(s_f.maturity),
            rate_vol: TapeVar::from_f64(s_f.rate_vol),
            variance_mean_reversion: TapeVar::from_f64(s_f.variance_mean_reversion),
            variance_long_run: TapeVar::from_f64(s_f.variance_long_run),
            variance_vol_of_vol: xi_tv,
            correlation: TapeVar::from_f64(s_f.correlation),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn invalid_g2_grid_is_rejected() {
    let s = G2BermudanFftSpec {
        forward: 0.03,
        strike: 0.03,
        maturity: 5.0,
        exercise_times: vec![1.0],
        mean_reversion_a: 0.1,
        mean_reversion_b: 0.2,
        sigma_a: 0.01,
        sigma_b: 0.015,
        correlation: 0.3,
        grid_size: 2,
        grid_width: 8.0,
        discount: 0.9,
    };
    assert!(try_price_g2_bermudan_fft(&s).is_err());
}
