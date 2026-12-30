use ql_ad::Dual2;
use ql_models::{
    ForwardStartError, ForwardStartIntegration, GeometricHestonAsian, HestonParams,
    price_heston_discrete_geom_asian,
};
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
    assert!((x - y).abs() <= t, "{x:.16e} != {y:.16e}; tol {t:.2e}");
}
fn trade<'a>(times: &'a [f64], carries: &'a [f64]) -> GeometricHestonAsian<'a> {
    GeometricHestonAsian {
        spot: 99.,
        strike: 100.,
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

#[test]
fn irregular_seasoned_full_joint_transform_matches_independent_payoffs() {
    let t = [0., 43. / 365., 142. / 365., 291. / 365.];
    let l = [
        0.,
        (0.987_f64 / 0.992).ln(),
        (0.986_f64 / 0.997).ln(),
        (0.991_f64 / 0.981).ln(),
    ];
    let cfg = ForwardStartIntegration::default();
    for (count, log, mean, call) in [
        (0, 0., 98.4272212085107, 2.617080706693476),
        (
            2,
            89.0_f64.ln() + 103.0_f64.ln(),
            97.42698244969897,
            1.1006981896603711,
        ),
    ] {
        let s = GeometricHestonAsian {
            observed_count: count,
            observed_log_sum: log,
            ..trade(&t, &l)
        };
        let c = s.price(&p(), true, cfg).unwrap();
        let put = s.price(&p(), false, cfg).unwrap();
        close(c.mean_average, mean, 3e-12);
        close(c.price, call, 2e-8);
        close(c.price - put.price, 0.953 * (mean - 100.), 2e-11);
        assert!(
            c.evaluations > 0
                && c.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * c.price
        );
        assert_eq!(
            s.price(
                &p(),
                true,
                ForwardStartIntegration {
                    max_evaluations: 5,
                    ..cfg
                }
            ),
            Err(ForwardStartError::NoConvergence)
        );
    }
}

#[test]
fn observed_levels_do_not_overflow_products_and_today_is_not_one() {
    let cfg = ForwardStartIntegration::default();
    let mut s = trade(&[0.], &[0.]);
    s.spot = 100.;
    s.strike = 90.;
    let fixed = s.price(&p(), true, cfg).unwrap();
    close(fixed.price, 0.953 * 10., 3e-14);
    assert_eq!(fixed.mean_average, 100.);
    assert_eq!(fixed.evaluations, 0);
    let known = GeometricHestonAsian {
        spot: f64::NAN,
        observed_count: 1024,
        observed_log_sum: 1024. * 100_f64.ln(),
        fixing_times: &[],
        fixing_log_carries: &[],
        ..s
    };
    close(known.price(&p(), true, cfg).unwrap().price, 9.53, 7e-14);
    close(
        price_heston_discrete_geom_asian(&p(), 100., 90., 0., &[0.], 0, 1.0, 0., 0., true),
        10.,
        2e-14,
    );
    assert!(matches!(
        GeometricHestonAsian {
            fixing_times: &[0., 2.],
            fixing_log_carries: &[0., 0.],
            ..s
        }
        .price(&p(), true, cfg),
        Err(ForwardStartError::InvalidInput)
    ));
    assert!(matches!(
        GeometricHestonAsian {
            fixing_times: &[0.5, 0.5],
            fixing_log_carries: &[0.1, 0.2],
            ..s
        }
        .price(&p(), true, cfg),
        Err(ForwardStartError::InvalidInput)
    ));
}

#[test]
fn tiny_volatility_and_observation_before_exercise_reduce_to_exact_vanilla() {
    let d = HestonParams {
        v0: 1e-8,
        theta: 1e-8,
        sigma_v: 0.,
        ..p()
    };
    let cfg = ForwardStartIntegration::default();
    for (t, want) in [(1.0, 0.003989422802352067), (0.25, 0.0019947114017993812)] {
        let times = [t];
        let s = GeometricHestonAsian {
            spot: 100.,
            strike: 100.,
            expiry_time: 1.,
            payment_time: 1.2,
            discount_expiry: 1.,
            discount_payment: 0.97,
            observed_count: 0,
            observed_log_sum: 0.,
            fixing_times: &times,
            fixing_log_carries: &[0.],
        };
        close(s.price(&d, true, cfg).unwrap().price, want * 0.97, 2e-14);
        close(
            price_heston_discrete_geom_asian(&d, 100., 100., 1., &times, 0, 1.0, 0., 0., true),
            want,
            2e-14,
        );
    }
}

#[test]
fn active_zero_vol_of_vol_jets_match_signed_parameter_continuation() {
    type J = Dual2<2>;
    let ts = [0.21, 0.55, 0.80, 1.];
    let l = ts.map(|t| t * 0.02);
    let sig_step: f64 = 0.0004;
    let spot_step = 0.001;
    let ps = HestonParams {
        v0: 0.058,
        theta: 0.047,
        kappa: 1.6,
        sigma_v: 0.,
        rho: -0.67,
    };
    let d = HestonParams {
        v0: J::from_value(ps.v0),
        theta: J::from_value(ps.theta),
        kappa: J::from_value(ps.kappa),
        rho: J::from_value(ps.rho),
        sigma_v: J::variable(0., 0),
    };
    let v = price_heston_discrete_geom_asian(
        &d,
        J::variable(100., 1),
        J::from_value(100.),
        1.,
        &ts,
        0,
        J::from_value(1.),
        J::from_value(0.03),
        J::from_value(0.01),
        true,
    );
    let val = |eta: f64, s: f64| {
        let trade = GeometricHestonAsian {
            spot: s,
            strike: 100.,
            expiry_time: 1.,
            payment_time: 1.,
            discount_expiry: (-0.03_f64).exp(),
            discount_payment: (-0.03_f64).exp(),
            observed_count: 0,
            observed_log_sum: 0.,
            fixing_times: &ts,
            fixing_log_carries: &l,
        };
        let m = HestonParams {
            sigma_v: eta.abs(),
            rho: if eta < 0. { -ps.rho } else { ps.rho },
            ..ps
        };
        trade
            .price(
                &m,
                true,
                ForwardStartIntegration {
                    abs_tolerance: 1e-12,
                    rel_tolerance: 1e-12,
                    max_evaluations: 32768,
                },
            )
            .unwrap()
            .price
    };
    close(v.val, val(0., 100.), 1e-12);
    let dv = |spot| (val(sig_step, spot) - val(-sig_step, spot)) / (2. * sig_step);
    close(v.d1[0], dv(100.), 5e-6);
    close(
        v.d2[0][0],
        (val(sig_step, 100.) - 2. * val(0., 100.) + val(-sig_step, 100.)) / sig_step.powi(2),
        5e-4,
    );
    close(
        v.d2[0][1],
        (dv(100. + spot_step) - dv(100. - spot_step)) / (2. * spot_step),
        4e-6,
    );
}

#[test]
fn deterministic_joint_law_uses_the_covariance_of_each_observation_pair() {
    let ts = [0.1_f64, 0.27, 0.84, 0.9];
    let carries = [0.014, -0.009, 0.006, 0.02];
    let input = GeometricHestonAsian {
        observed_count: 2,
        observed_log_sum: 88_f64.ln() + 112_f64.ln(),
        ..trade(&ts, &carries)
    };
    let model = HestonParams {
        v0: 0.08,
        theta: 0.025,
        kappa: 1.6,
        sigma_v: 0.,
        rho: -0.8,
    };
    let int = |t: f64| {
        model.theta * t + (model.v0 - model.theta) * (-(-model.kappa * t).exp_m1()) / model.kappa
    };
    let variance = ts
        .iter()
        .map(|&a| ts.iter().map(|&b| int(a.min(b))).sum::<f64>())
        .sum::<f64>()
        / 36.;
    let mu = (input.observed_log_sum
        + ts.iter()
            .zip(carries)
            .map(|(&t, c)| input.spot.ln() + c - 0.5 * int(t))
            .sum::<f64>())
        / 6.;
    let mean = (mu + 0.5 * variance).exp();
    let sd = variance.sqrt();
    let d2 = (mu - input.strike.ln()) / sd;
    let cdf = |x: f64| 0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2);
    let expected = input.discount_payment * (mean * cdf(d2 + sd) - input.strike * cdf(d2));
    let out = input
        .price(&model, true, ForwardStartIntegration::default())
        .unwrap();
    close(out.mean_average, mean, 2e-13);
    close(out.price, expected, 8e-14);
}

#[test]
fn vanishing_post_reset_vol_of_vol_does_not_restore_the_fixed_cutoff_error() {
    let p = HestonParams {
        v0: 1e-8,
        theta: 1e-8,
        kappa: 1.75,
        sigma_v: 1e-8,
        rho: -0.72,
    };
    let v = price_heston_discrete_geom_asian(&p, 100., 100., 1., &[1.], 0, 1.0, 0., 0., true);
    close(v, 0.003989422802352067, 5e-11);
}

#[test]
fn two_fixing_forward_of_average_survives_zero_share_reversion() {
    // sqrt(S_t S_T) = S_t sqrt(S_T/S_t). Independent stopped-share CIR
    // transform for the square-root moment, with κ−ρσ exactly zero.
    let p = HestonParams {
        v0: 0.065,
        theta: 0.09,
        kappa: 0.4,
        sigma_v: 0.5,
        rho: 0.8,
    };
    let s = GeometricHestonAsian {
        spot: 100.,
        strike: 0.,
        expiry_time: 4.7,
        payment_time: 5.,
        discount_expiry: 1.,
        discount_payment: 0.97,
        observed_count: 0,
        observed_log_sum: 0.,
        fixing_times: &[2.2, 4.7],
        fixing_log_carries: &[0., 0.],
    };
    let r = s
        .price(&p, true, ForwardStartIntegration::default())
        .unwrap();
    close(r.mean_average, 95.61351904507416, 2e-13);
    close(r.price, 95.61351904507416 * 0.97, 2e-13);
    assert_eq!(r.evaluations, 0);
}

#[test]
fn deep_otm_negative_skew_geometric_asian_clamps_sub_tolerance_overshoot() {
    let skew = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.65,
        rho: -0.88,
    };
    let ts = [0.25, 0.5, 0.75, 1.0];
    let carries = [0.0; 4];
    let cfg = ForwardStartIntegration::default();
    for strike in [250.0, 400.0, 600.0] {
        let s = GeometricHestonAsian {
            spot: 100.0,
            strike,
            expiry_time: 1.0,
            payment_time: 1.0,
            discount_expiry: 0.97,
            discount_payment: 0.97,
            observed_count: 0,
            observed_log_sum: 0.0,
            fixing_times: &ts,
            fixing_log_carries: &carries,
        };
        let c = s.price(&skew, true, cfg).unwrap();
        assert!(c.price >= 0.0);
        assert!(c.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * c.price);
    }
}

#[test]
fn deterministic_fixing_carries_preserve_small_residuals() {
    let h = HestonParams {
        v0: 0.,
        theta: 0.,
        kappa: 0.,
        ..p()
    };
    for carries in [[0.3, 3e-18, -0.3], [0.3, -0.3, 3e-18]] {
        let a = GeometricHestonAsian {
            spot: 100.,
            ..trade(&[0.1, 0.2, 0.3], &carries)
        };
        let call = a
            .price(&h, true, ForwardStartIntegration::default())
            .unwrap();
        close(call.price, 0.953e-16, 1e-31);
    }
}

#[test]
fn deterministic_average_and_random_strike_keep_a_representable_width() {
    let model = HestonParams {
        v0: 1e-200,
        kappa: 0.,
        theta: 0.,
        sigma_v: 0.,
        rho: 0.,
    };
    let cfg = ForwardStartIntegration::default();
    let t = 1e-200;
    let average = GeometricHestonAsian {
        spot: 1.,
        strike: 1.,
        expiry_time: t,
        payment_time: t,
        discount_expiry: 1.,
        discount_payment: 1.,
        observed_count: 0,
        observed_log_sum: 0.,
        fixing_times: &[0., t],
        fixing_log_carries: &[0., 0.],
    };
    let floating = ql_models::GeometricHestonAverageStrike {
        spot: 1.,
        multiplier: 1.,
        terminal_log_carry: 0.,
        expiry_time: t,
        payment_time: t,
        discount_expiry: 1.,
        discount_payment: 1.,
        observed_count: 0,
        observed_log_sum: 0.,
        fixing_times: &[0., t],
        fixing_log_carries: &[0., 0.],
    };
    // Both log exposures have magnitude 1/2 over the entire interval.
    let expected = 0.5e-200 / std::f64::consts::TAU.sqrt();
    for call in [true, false] {
        let a = average.price(&model, call, cfg).unwrap();
        let k = floating.price(&model, call, cfg).unwrap();
        assert!((a.price / expected - 1.).abs() < 1e-14);
        assert!((k.price / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn fixing_log_carries_are_netted_before_averaging_or_centering_on_expiry() {
    use ql_models::GeometricHestonAverageStrike;
    let model = HestonParams {
        v0: 0.,
        theta: 0.,
        ..p()
    };
    let cfg = ForwardStartIntegration::default();
    let t = [0.1, 0.2, 0.3];
    let h = 2_f64.powi(-40);
    for (a, total) in [
        ([600., -600. + h, -h], 0.),
        ([1e16, 1., -1e16 + 2.], 3.),
        ([1e16, -1e16 + 4., -4.], 0.),
        ([600., 1e-15, -600.], 1e-15),
    ] {
        let terms = GeometricHestonAsian {
            spot: 1.,
            strike: 1.,
            discount_payment: 1.,
            ..trade(&t, &a)
        };
        let base = terms.price(&model, true, cfg).unwrap();
        let log_mean: f64 = total / 3.;
        close(base.price, log_mean.exp_m1(), base.price * 2e-15);
        for c in [0., 0.01, 1., 600.] {
            let option = GeometricHestonAverageStrike {
                spot: 1.,
                multiplier: 1.,
                terminal_log_carry: c,
                expiry_time: 1.,
                payment_time: 1.,
                discount_expiry: 1.,
                discount_payment: 1.,
                observed_count: 0,
                observed_log_sum: 0.,
                fixing_times: &t,
                fixing_log_carries: &a,
            };
            for call in [true, false] {
                let v = option.price(&model, call, cfg).unwrap();
                close(v.mean_average, base.mean_average, 2e-15 * base.mean_average);
                let gap = c.exp() * (log_mean - c).exp_m1();
                let expected = (if call { -gap } else { gap }).max(0.);
                close(v.price, expected, expected * 2e-14);
            }
        }
    }
}
