use ql_models::{
    ForwardStartError, ForwardStartIntegration, ForwardStartUnits, GeometricHestonAverageStrike,
    HestonForwardStart, HestonParams,
};

fn base<'a>(times: &'a [f64], carries: &'a [f64]) -> GeometricHestonAverageStrike<'a> {
    GeometricHestonAverageStrike {
        spot: 99.,
        multiplier: 1.,
        terminal_log_carry: (0.992_f64 / 0.956).ln(),
        expiry_time: 370. / 365.,
        payment_time: 383. / 365.,
        discount_expiry: 0.956,
        discount_payment: 0.953,
        observed_count: 0,
        observed_log_sum: 0.,
        fixing_times: times,
        fixing_log_carries: carries,
    }
}
fn p() -> HestonParams<f64> {
    HestonParams {
        v0: 0.057,
        kappa: 1.75,
        theta: 0.051,
        sigma_v: 0.53,
        rho: -0.72,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.16e} != {y:.16e} tol {t:.2e}");
}

#[test]
fn irregular_seasoned_joint_models_match_affine_and_path_controls() {
    let cfg = ForwardStartIntegration::default();
    let times = [43. / 365., 43. / 365., 142. / 365., 291. / 365.];
    let carries = [
        (0.987_f64 / 0.992).ln(),
        (0.987_f64 / 0.992).ln(),
        (0.986_f64 / 0.997).ln(),
        (0.991_f64 / 0.981).ln(),
    ];
    let trade = GeometricHestonAverageStrike {
        observed_count: 2,
        observed_log_sum: 89_f64.ln() + 103_f64.ln(),
        ..base(&times, &carries)
    };
    for (model, expected) in [
        (p(), 9.441061830503319),
        (
            HestonParams {
                kappa: 0.7,
                theta: 0.035,
                sigma_v: 0.89,
                rho: 0.65,
                ..p()
            },
            7.433759795688255,
        ),
        (
            HestonParams {
                kappa: 0.4,
                sigma_v: 0.5,
                rho: 0.8,
                ..p()
            },
            8.476321816884091,
        ),
    ] {
        let c = trade.price(&model, true, cfg).unwrap();
        let put = trade.price(&model, false, cfg).unwrap();
        let f = trade.spot * trade.terminal_log_carry.exp();
        close(c.price, expected, 8e-9);
        close(
            c.price - put.price,
            trade.discount_payment * (f - c.mean_average),
            4e-11,
        );
        assert!(
            c.price <= trade.discount_payment * f
                && put.price <= trade.discount_payment * c.mean_average
        );
        assert!(
            c.evaluations > 0
                && c.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * c.price
        );
    }
}

#[test]
fn deterministic_volatility_matches_cpp_and_independent_exchange_covariance() {
    let cfg = ForwardStartIntegration::default();
    let t = [0., 43. / 365., 142. / 365., 291. / 365.];
    let l = [
        0.,
        (0.987_f64 / 0.992).ln(),
        (0.986_f64 / 0.997).ln(),
        (0.991_f64 / 0.981).ln(),
    ];
    let s = base(&t, &l);
    let model = HestonParams {
        v0: 0.04,
        theta: 0.04,
        sigma_v: 0.,
        ..p()
    };
    close(
        s.price(&model, true, cfg).unwrap().price,
        7.7521307124934795,
        1e-12,
    );
    close(
        s.price(&model, false, cfg).unwrap().price,
        3.744706343859638,
        1e-12,
    );
    // Nonconstant CIR variance: the variance of log(S_T/G) includes
    // both marginal variances and twice the terminal/average covariance.
    let model = HestonParams {
        v0: 0.085,
        theta: 0.023,
        ..model
    };
    let s = GeometricHestonAverageStrike {
        multiplier: 1.03,
        observed_count: 2,
        observed_log_sum: 89_f64.ln() + 103_f64.ln(),
        ..s
    };
    let iv = |x: f64| {
        model.theta * x + (model.v0 - model.theta) * (-(-model.kappa * x).exp_m1()) / model.kappa
    };
    let n = 6.;
    let vg = t
        .iter()
        .map(|&i| t.iter().map(|&j| iv(i.min(j))).sum::<f64>())
        .sum::<f64>()
        / (n * n);
    let cov = t.iter().map(|&i| iv(i)).sum::<f64>() / n;
    let m = (s.observed_log_sum
        + t.iter()
            .zip(l)
            .map(|(&i, c)| s.spot.ln() + c - 0.5 * iv(i))
            .sum::<f64>())
        / n;
    let eg = (m + 0.5 * vg).exp();
    let ft = s.spot * s.terminal_log_carry.exp();
    let sd = (iv(s.expiry_time) + vg - 2. * cov).sqrt();
    let want =
        ql_vol::black76_undiscounted(ft, s.multiplier * eg, sd, 1., true) * s.discount_payment;
    let out = s.price(&model, true, cfg).unwrap();
    close(out.mean_average, eg, 2e-13);
    close(out.price, want, 2e-13);
    assert_eq!(out.evaluations, 0);
}

#[test]
fn one_earlier_fixing_is_a_cash_forward_start_and_a_known_average_is_a_vanilla() {
    let cfg = ForwardStartIntegration::default();
    let t = [43. / 365.];
    let l = [(0.987_f64 / 0.992).ln()];
    let trade = GeometricHestonAverageStrike {
        multiplier: 1.12,
        ..base(&t, &l)
    };
    let model = HestonParams {
        kappa: 0.4,
        theta: 0.051,
        sigma_v: 0.5,
        rho: 0.8,
        ..p()
    };
    for call in [true, false] {
        let forward = HestonForwardStart {
            spot: 99.,
            moneyness: 1.12,
            reset_time: t[0],
            expiry_time: 370. / 365.,
            discount_reset: 0.992,
            discount_expiry: 0.956,
            dividend_discount_reset: 0.987,
            dividend_discount_expiry: 0.992,
        };
        let want = forward
            .price(&model, ForwardStartUnits::Currency, call, cfg)
            .unwrap()
            .price
            * 0.953
            / 0.956;
        close(trade.price(&model, call, cfg).unwrap().price, want, 5e-8);
        let known = GeometricHestonAverageStrike {
            fixing_times: &[],
            fixing_log_carries: &[],
            observed_count: 2,
            observed_log_sum: 89_f64.ln() + 103_f64.ln(),
            ..trade
        };
        let eg = (89.0_f64 * 103.).sqrt();
        let vanilla = HestonForwardStart {
            reset_time: 0.,
            discount_reset: 1.,
            dividend_discount_reset: 1.,
            ..forward
        };
        let want = vanilla
            .price_with_reset(&model, ForwardStartUnits::Currency, call, Some(eg), cfg)
            .unwrap()
            .price
            * 0.953
            / 0.956;
        close(known.price(&model, call, cfg).unwrap().price, want, 5e-8);
    }
}

#[test]
fn coincident_terminal_cash_and_sub_ulp_carry_gap_are_not_phantom_volatility() {
    let cfg = ForwardStartIntegration::default();
    let model = p();
    let last = 370. / 365.;
    let c = (0.992_f64 / 0.956).ln();
    let times = [last; 3];
    let carries = [c; 3];
    let trade = base(&times, &carries);
    let v = trade.price(&model, true, cfg).unwrap();
    assert_eq!((v.price, v.evaluations), (0., 0));
    let k = 1.0_f64.next_up();
    let out = GeometricHestonAverageStrike {
        multiplier: k,
        ..trade
    }
    .price(&model, false, cfg)
    .unwrap();
    close(
        out.price / (k - 1.),
        trade.spot * c.exp() * trade.discount_payment,
        2e-13,
    );
    let h = 2.0_f64.powi(-60);
    let t = [0.6];
    let l = [h];
    let small = GeometricHestonAverageStrike {
        spot: 100.,
        terminal_log_carry: 0.,
        ..base(&t, &l)
    };
    let absorbed = HestonParams {
        v0: 0.,
        theta: 0.,
        ..p()
    };
    close(
        small.price(&absorbed, false, cfg).unwrap().price / h,
        95.3,
        1e-12,
    );
    let bad = GeometricHestonAverageStrike {
        terminal_log_carry: 0.,
        ..trade
    };
    assert_eq!(
        bad.price(&model, true, cfg),
        Err(ForwardStartError::InvalidInput)
    );
    let no_budget = ForwardStartIntegration {
        max_evaluations: 5,
        ..cfg
    };
    assert_eq!(
        small.price(&model, true, no_budget),
        Err(ForwardStartError::NoConvergence)
    );
}

#[test]
fn diffusion_only_mean_adjustment_retains_what_a_rounded_price_level_cannot() {
    let a = 1.0;
    let b = a + 1e-14;
    let times = [a, b];
    let carries = [0.; 2];
    let trade = GeometricHestonAverageStrike {
        spot: 100.,
        expiry_time: b,
        payment_time: b,
        discount_expiry: 1.,
        discount_payment: 1.,
        terminal_log_carry: 0.,
        ..base(&times, &carries)
    };
    let model = HestonParams {
        v0: 0.04,
        theta: 0.04,
        sigma_v: 0.,
        ..p()
    };
    let lm = trade.log_mean_adjustment(&model).unwrap();
    close(lm / (-0.04 * (b - a) / 8.), 1., 3e-15);
    assert_eq!(
        trade
            .price(&model, true, ForwardStartIntegration::default())
            .unwrap()
            .mean_average,
        100.0
    );
    // Compare a nondegenerate moment directly with E[G] / geometric(fixing forwards).
    let t = [0.1, 0.3, 0.8];
    let c = [0.024, -0.01, 0.04];
    let s = GeometricHestonAverageStrike {
        observed_count: 1,
        observed_log_sum: 96_f64.ln(),
        ..base(&t, &c)
    };
    let log_levels = (s.observed_log_sum + c.iter().map(|&x| s.spot.ln() + x).sum::<f64>()) / 4.;
    let out = s
        .price(&p(), false, ForwardStartIntegration::default())
        .unwrap();
    close(
        s.log_mean_adjustment(&p()).unwrap(),
        out.mean_average.ln() - log_levels,
        3e-14,
    );
}

#[test]
fn today_fixing_retains_small_and_large_mean_reversion_limits() {
    let contract = GeometricHestonAverageStrike {
        spot: 100.,
        terminal_log_carry: 0.,
        expiry_time: 1.,
        payment_time: 1.,
        discount_payment: 1.,
        discount_expiry: 1.,
        ..base(&[0.], &[0.])
    };
    // A single fixing today is a vanilla call. Integrated variance is
    // 2(1 + expm1(-kappa) / kappa), including the fast reversion limit.
    for (kappa, expected) in [(1e-4, 0.39893396930408326), (1e308, 52.04998778130465)] {
        let h = HestonParams {
            v0: 0.,
            kappa,
            theta: 2.,
            sigma_v: 0.,
            rho: 0.,
        };
        let r = contract
            .price(&h, true, ForwardStartIntegration::default())
            .unwrap();
        close(r.price, expected, 3e-14);
    }
}
