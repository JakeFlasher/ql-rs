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
    for exercise_times in [vec![1., 2.5], base.exercise_times.clone()] {
        check_exercise_risk(G2BermudanFftSpec {
            grid_size: 20,
            exercise_times,
            ..base.clone()
        });
    }
}

fn exercise_spec<T: Real>(s: &G2BermudanFftSpec, forward: T, sigma_a: T) -> G2BermudanFftSpec<T> {
    let c = T::from_f64;
    G2BermudanFftSpec {
        forward,
        strike: c(s.strike),
        maturity: c(s.maturity),
        exercise_times: s.exercise_times.iter().copied().map(c).collect(),
        mean_reversion_a: c(s.mean_reversion_a),
        mean_reversion_b: c(s.mean_reversion_b),
        sigma_a,
        sigma_b: c(s.sigma_b),
        correlation: c(s.correlation),
        grid_size: s.grid_size,
        grid_width: c(s.grid_width),
        discount: c(s.discount),
    }
}

fn check_exercise_risk(small: G2BermudanFftSpec) {
    let (f, sa) = (small.forward, small.sigma_a);
    let rep_d2 = try_price_g2_bermudan_fft(&exercise_spec(
        &small,
        Dual2::<2>::variable(f, 0),
        Dual2::variable(sa, 1),
    ))
    .unwrap();
    let rep_d1 = try_price_g2_bermudan_fft(&exercise_spec(
        &small,
        Dual::<2>::variable(f, 0),
        Dual::variable(sa, 1),
    ))
    .unwrap();
    let price = |x, y| {
        try_price_g2_bermudan_fft(&exercise_spec(&small, x, y))
            .unwrap()
            .price
    };
    let hf = 1e-6;
    let hs = 1e-6;
    let p0 = price(f, sa);
    let (pf_up, pf_dn) = (price(f + hf, sa), price(f - hf, sa));
    let (ps_up, ps_dn) = (price(f, sa + hs), price(f, sa - hs));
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
    let mut taped = exercise_spec(&small, f_tv, sa_tv);
    let rep_tv = try_price_g2_bermudan_fft(&taped).unwrap();
    let grad = TapeScope::gradient_from(rep_tv.price);
    assert!((grad.gradient(f_tv) - rep_d1.price.d[0]).abs() < 1e-10);
    assert!((grad.gradient(sa_tv) - rep_d1.price.d[1]).abs() < 1e-10);

    // Tape rollback on invalid input.
    let before = TapeScope::with_active(|t| t.len());
    taped.exercise_times = vec![TapeVar::from_f64(2.0), TapeVar::from_f64(1.0)];
    assert!(try_price_g2_bermudan_fft(&taped).is_err());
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

fn scaled_g2(unit: f64) -> G2BermudanFftSpec {
    G2BermudanFftSpec {
        forward: 3. * unit,
        strike: 3. * unit,
        maturity: 4.,
        exercise_times: vec![1., 2., 3.],
        mean_reversion_a: 0.1,
        mean_reversion_b: 0.3,
        sigma_a: unit,
        sigma_b: unit * 0.7,
        correlation: -0.5,
        grid_size: 12,
        grid_width: 6.,
        discount: 0.9,
    }
}

#[test]
fn single_exercise_keeps_small_or_offsetting_gaussian_factors() {
    for s in [1e-18, 1e-200, 1., 1e160] {
        let rho = (-1.0_f64).next_up();
        let spec = G2BermudanFftSpec {
            sigma_b: s,
            mean_reversion_a: 0.,
            mean_reversion_b: 0.,
            correlation: rho,
            exercise_times: vec![1.],
            ..scaled_g2(s)
        };
        let report = try_price_g2_bermudan_fft(&spec).unwrap();
        let scaled = spec.discount * ((1. + rho) / std::f64::consts::PI).sqrt();
        assert!(
            (report.price / s / scaled - 1.).abs() < 1e-14,
            "{s:e} {report:?}"
        );
        assert_eq!(report.exercise_probability, [0.5]);
        assert!(!report.used_bluestein);
    }
}

#[test]
fn exercise_policy_is_invariant_to_rate_and_discount_units() {
    let base = try_price_g2_bermudan_fft(&scaled_g2(1.)).unwrap();
    for unit in [1e-200, 1., 1e160] {
        for discount in [0., 1e-20, 0.9, 10.] {
            let mut s = scaled_g2(unit);
            s.discount = discount;
            let r = try_price_g2_bermudan_fft(&s).unwrap();
            if discount == 0. {
                assert_eq!(r.price, 0.);
            } else {
                assert!(
                    (r.price / unit / discount - base.price / 0.9).abs() < 2e-13,
                    "{unit:e} {discount} {r:?}"
                );
            }
            for (p, q) in base
                .exercise_probability
                .iter()
                .zip(&r.exercise_probability)
            {
                assert!((p - q).abs() < 2e-12, "{unit:e} {discount} {p} != {q}");
            }
        }
    }
}

#[test]
fn martingale_with_a_common_discount_exercises_only_at_the_last_date() {
    let spec = G2BermudanFftSpec {
        mean_reversion_a: 0.,
        mean_reversion_b: 0.,
        ..scaled_g2(1.)
    };
    let (price, prob) = g2_european_closed_form(&spec, 3.);
    let r = try_price_g2_bermudan_fft(&spec).unwrap();
    assert!((r.price - price).abs() < 1e-14, "{r:?} expected {price}");
    assert_eq!(r.exercise_probability, [0., 0., prob]);
}

#[test]
fn deterministic_cheyette_does_not_lose_small_variance_or_charge_the_unused_target() {
    for rate_vol in [0.2, 1e-16, 1e-200] {
        let s = CheyetteCirSmileSpec {
            forward: 1.,
            strike: 1.,
            maturity: 1.,
            rate_vol,
            variance_mean_reversion: 0.,
            variance_long_run: 1e40,
            variance_vol_of_vol: 0.,
            correlation: 0.5,
        };
        let r = try_price_cheyette_cir_smile(&s).unwrap();
        assert_eq!(r.implied_volatility, rate_vol);
        let price = black76_undiscounted(1., 1., rate_vol, 1., true);
        assert!((r.price / price - 1.).abs() < 2e-15);
        assert!((r.gamma * rate_vol - (0.5 * rate_vol).norm_pdf()).abs() < 2e-15);
    }
}

#[test]
fn stochastic_cheyette_prices_and_greeks_have_consistent_units() {
    let price = |unit| {
        try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
            forward: unit,
            strike: unit,
            maturity: 2.,
            rate_vol: 0.2,
            variance_mean_reversion: 1.2,
            variance_long_run: 0.04,
            variance_vol_of_vol: 0.35,
            correlation: -0.5,
        })
        .unwrap()
    };
    let base = price(1.);
    for unit in [1e-180, 1e180] {
        let r = price(unit);
        assert!((r.price / unit - base.price).abs() < 1e-13);
        assert!((r.implied_volatility - base.implied_volatility).abs() < 1e-13);
        assert!((r.delta - base.delta).abs() < 1e-13);
        assert!((r.gamma * unit - base.gamma).abs() < 1e-13);
    }
}

#[test]
fn cheyette_cir_resolves_slowly_decaying_density_terms() {
    // M4 of Junike & Pankrashkin (2021). Independent Fourier integration
    // of the cash and share tail probabilities and the return density.
    let r = try_price_cheyette_cir_smile(&CheyetteCirSmileSpec {
        forward: 100.,
        strike: 100.,
        maturity: 0.5,
        rate_vol: 0.1,
        variance_mean_reversion: 1.,
        variance_long_run: 0.05,
        variance_vol_of_vol: 2.,
        correlation: -0.75,
    })
    .unwrap();
    assert!((r.price - 1.73893719370231).abs() < 2e-8, "{r:?}");
    assert!((r.delta - 0.746785486156307).abs() < 2e-8, "{r:?}");
    assert!((r.gamma - 0.127691787235409).abs() < 2e-8, "{r:?}");
}

#[test]
fn near_offsetting_bermudan_matches_its_one_factor_law() {
    // When the two reversions agree, the sum is itself an OU process.
    for rho in [(-1.0_f64).next_up(), -0.99999] {
        let s = G2BermudanFftSpec {
            sigma_a: 0.01,
            sigma_b: 0.01,
            correlation: rho,
            mean_reversion_a: 0.1,
            mean_reversion_b: 0.1,
            grid_size: 32,
            ..scaled_g2(0.01)
        };
        let single = G2BermudanFftSpec {
            sigma_a: 0.01 * (2. * (1. + rho)).sqrt(),
            sigma_b: 0.,
            correlation: 0.,
            ..s.clone()
        };
        let p = try_price_g2_bermudan_fft(&s).unwrap();
        let q = try_price_g2_bermudan_fft(&single).unwrap();
        assert!((p.price / q.price - 1.).abs() < 2e-6, "{p:?} {q:?}");
        let e = try_price_g2_bermudan_fft(&G2BermudanFftSpec {
            exercise_times: vec![3.],
            ..s
        })
        .unwrap();
        assert!(p.price >= e.price);
    }
}

#[test]
fn nearly_equal_ou_speeds_preserve_the_small_independent_variance() {
    // At T=1 the variance is integral_0^1 exp(-2au) + exp(-2bu)
    // + 2 rho exp(-(a+b)u) du. Differentiate the 90-decimal integral in b.
    let c = Dual2::<1>::from_value;
    for (a, price, slope, curvature) in [
        (
            0.,
            6.375316542254931e-9,
            0.08321413668695389,
            7_235_257.050_117_599,
        ),
        (
            1.,
            4.069996491006091e-9,
            0.03160846994734285,
            2_915_368.856_865_621,
        ),
        (
            35.,
            7.105932388490181e-10,
            0.000013059748189690567,
            1305.7351969357626,
        ),
    ] {
        let s = G2BermudanFftSpec {
            forward: c(1.),
            strike: c(1.),
            maturity: c(1.),
            exercise_times: vec![c(1.)],
            mean_reversion_a: c(a),
            mean_reversion_b: Dual2::variable(a + 1e-8, 0),
            sigma_a: c(1.),
            sigma_b: c(1.),
            correlation: c((-1.0_f64).next_up()),
            grid_size: 12,
            grid_width: c(6.),
            discount: c(1.),
        };
        let p = try_price_g2_bermudan_fft(&s).unwrap().price;
        for (x, y) in [(p.val, price), (p.d1[0], slope), (p.d2[0][0], curvature)] {
            assert!((x / y - 1.).abs() < 1e-11, "a={a} {x} != {y}");
        }
    }
}

#[test]
fn two_date_exercise_probabilities_match_independent_normal_quadrature() {
    // Integrate over the forecast of the second rate. At fixed forecast,
    // condition the first payoff directly using the 2x2 yield covariance.
    let s = G2BermudanFftSpec {
        forward: 0.031,
        strike: 0.03,
        maturity: 4.,
        exercise_times: vec![1., 2.],
        mean_reversion_a: 0.1,
        mean_reversion_b: 0.2,
        sigma_a: 0.01,
        sigma_b: 0.015,
        correlation: 0.3,
        grid_size: 16,
        grid_width: 7.,
        discount: 0.92,
    };
    let r = try_price_g2_bermudan_fft(&s).unwrap();
    assert!((r.price - 0.008387389509134278).abs() < 2e-15, "{r:?}");
    assert!((r.exercise_probability[0] - 0.13515099096221575).abs() < 1e-12);
    assert!((r.exercise_probability[1] - 0.3957465237018398).abs() < 1e-12);
    assert!(!r.used_bluestein);
}

#[test]
fn exercise_boundary_keeps_the_curvature_of_an_independent_factor() {
    // At zero loading the second factor has no first-order effect.
    // The second derivative includes the change in the exercise region.
    let c = Dual2::<1>::from_value;
    let s = G2BermudanFftSpec {
        forward: c(0.035),
        strike: c(0.03),
        maturity: c(5.),
        exercise_times: vec![c(1.), c(2.5)],
        mean_reversion_a: c(0.15),
        mean_reversion_b: c(0.65),
        sigma_a: c(0.01),
        sigma_b: Dual2::variable(0., 0),
        correlation: c(0.),
        grid_size: 16,
        grid_width: c(7.),
        discount: c(0.88),
    };
    let base = try_price_g2_bermudan_fft(&s).unwrap();
    let bumped = |h| {
        try_price_g2_bermudan_fft(&G2BermudanFftSpec {
            sigma_b: c(h),
            ..s.clone()
        })
        .unwrap()
    };
    let h = 0.00005;
    let (near, far) = (bumped(h), bumped(2. * h));
    for (x, y, z) in [
        (base.price, near.price, far.price),
        (
            base.exercise_probability[0],
            near.exercise_probability[0],
            far.exercise_probability[0],
        ),
        (
            base.exercise_probability[1],
            near.exercise_probability[1],
            far.exercise_probability[1],
        ),
    ] {
        let fd = (16. * (y.val - x.val) - (z.val - x.val)) / (6. * h * h);
        assert!(x.d1[0].abs() < 1e-12);
        assert!((x.d2[0][0] / fd - 1.).abs() < 1e-6, "{x:?} versus {fd}");
    }
}
