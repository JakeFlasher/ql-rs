use ql_models::{
    ForwardStartError, ForwardStartIntegration,
    ForwardStartUnits::{Currency, Ratio},
    HestonForwardStart, HestonParams,
};

fn trade(k: f64, t: f64, expiry: f64) -> HestonForwardStart {
    HestonForwardStart {
        spot: 93.4,
        moneyness: k,
        reset_time: t,
        expiry_time: expiry,
        discount_reset: (-0.034 * t).exp(),
        discount_expiry: (-0.034 * expiry).exp(),
        dividend_discount_reset: (-0.013 * t).exp(),
        dividend_discount_expiry: (-0.013 * expiry).exp(),
    }
}
fn params() -> HestonParams<f64> {
    HestonParams {
        v0: 0.065,
        kappa: 2.1,
        theta: 0.045,
        sigma_v: 0.39,
        rho: -0.75,
    }
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.15e} vs {y:.15e} tol {tol:.2e}");
}

#[test]
fn reset_variance_distribution_depends_on_payoff_units_and_leverage() {
    // Independent affine-transform inversion, cross-checked against actual
    // Heston QE paths for both payoffs (the same state paths, no measure fit).
    let s = trade(1., 0.6, 1.6);
    let cfg = ForwardStartIntegration::default();
    for (rho, cash, ratio) in [
        (-0.75, 8.231759604866767, 0.08870838230471344),
        (0., 8.460026229055446, 0.08944431096118692),
        (0.7, 8.588126192127918, 0.088_907_657_551_596_4),
    ] {
        let p = HestonParams { rho, ..params() };
        let v = s.price(&p, Currency, true, cfg).unwrap();
        let r = s.price(&p, Ratio, true, cfg).unwrap();
        close(v.price, cash, 3e-8);
        close(r.price, ratio, 5e-10);
        assert!(v.evaluations > 0 && v.evaluations <= cfg.max_evaluations);
        assert!(v.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * v.price);
        if rho == 0. {
            close(
                v.price,
                r.price * s.spot * (0.021 * s.reset_time).exp(),
                3e-8,
            );
        }
        let other = HestonForwardStart {
            spot: s.spot * 2.,
            ..s
        };
        close(
            other.price(&p, Currency, true, cfg).unwrap().price,
            2. * cash,
            6e-8,
        );
        close(
            other.price(&p, Ratio, true, cfg).unwrap().price,
            ratio,
            5e-10,
        );
    }
}

#[test]
fn feller_violation_zero_tilt_speed_and_today_reset_are_admissible() {
    let cfg = ForwardStartIntegration::default();
    let cases = [
        // QL's experimental density quadrature gives a negative put here;
        // transform and path controls agree that this is a positive claim.
        (
            trade(0.87, 0.6, 1.6),
            HestonParams {
                kappa: 0.7,
                theta: 0.04,
                sigma_v: 0.9,
                rho: -0.7,
                ..params()
            },
            false,
            1.874168857769439,
        ),
        (
            trade(1., 0.6, 1.6),
            HestonParams {
                kappa: 0.4,
                theta: 0.09,
                sigma_v: 0.5,
                rho: 0.8,
                ..params()
            },
            true,
            9.717987311594538,
        ),
        (trade(1., 0., 1.6), params(), true, 11.3535000777814),
    ];
    for (s, p, call, want) in cases {
        close(s.price(&p, Currency, call, cfg).unwrap().price, want, 5e-8);
        for unit in [Currency, Ratio] {
            let c = s.price(&p, unit, true, cfg).unwrap().price;
            let v = s.price(&p, unit, false, cfg).unwrap().price;
            let f = (s.dividend_discount_expiry / s.dividend_discount_reset)
                / (s.discount_expiry / s.discount_reset);
            let scale = if unit == Currency {
                s.spot * s.dividend_discount_reset / s.discount_reset
            } else {
                1.
            };
            close(c - v, scale * s.discount_expiry * (f - s.moneyness), 3e-10);
            assert!(c >= 0. && v >= 0.);
        }
    }
}

#[test]
fn deterministic_cir_variance_uses_only_the_post_reset_integral() {
    let cfg = ForwardStartIntegration::default();
    let s = trade(1., 0.6, 1.6);
    let p = HestonParams {
        sigma_v: 0.,
        ..params()
    };
    let c = s.price(&p, Currency, true, cfg).unwrap();
    close(c.price, 8.831707236489468, 1e-11);
    assert_eq!(c.evaluations, 0);
    close(
        s.price(&p, Ratio, true, cfg).unwrap().price,
        0.093_373_938_447_815_6,
        2e-13,
    );
    let at = trade(1., 0.6, 0.6);
    assert_eq!(at.price(&p, Currency, true, cfg).unwrap().price, 0.);
    let at = trade(1.2, 0.6, 0.6);
    close(
        at.price(&p, Ratio, false, cfg).unwrap().price,
        0.2 * at.discount_reset,
        1e-15,
    );
    let absorbed = HestonParams {
        v0: 0.,
        theta: 0.,
        ..params()
    };
    let s = trade(1.2, 0.6, 1.6);
    assert_eq!(s.price(&absorbed, Ratio, true, cfg).unwrap().price, 0.);
}

#[test]
fn bad_markets_and_exhausted_integration_are_distinct_errors() {
    let cfg = ForwardStartIntegration::default();
    let p = params();
    let s = trade(1., 0.6, 1.6);
    for bad in [
        HestonForwardStart {
            reset_time: -0.5,
            ..s
        },
        HestonForwardStart {
            discount_expiry: f64::NAN,
            ..s
        },
        HestonForwardStart {
            reset_time: 0.,
            ..s
        },
        HestonForwardStart {
            expiry_time: s.reset_time,
            ..s
        },
    ] {
        assert_eq!(
            bad.price(&p, Ratio, true, cfg),
            Err(ForwardStartError::InvalidInput)
        );
    }
    assert_eq!(
        s.price(&HestonParams { rho: 1.01, ..p }, Currency, true, cfg),
        Err(ForwardStartError::InvalidInput)
    );
    let budget = ForwardStartIntegration {
        max_evaluations: 30,
        ..cfg
    };
    assert_eq!(
        s.price(&p, Ratio, true, budget),
        Err(ForwardStartError::NoConvergence)
    );
}

#[test]
fn short_tenor_atm_limit_is_the_reset_sqrt_variance_moment() {
    // Independent noncentral chi-square square-root moments under the two reset laws.
    let mut s = trade(1.0, 0.6, 0.6 + 1e-8);
    s.spot = 1.;
    s.discount_reset = 1.;
    s.discount_expiry = 1.;
    s.dividend_discount_reset = 1.;
    s.dividend_discount_expiry = 1.;
    let cfg = ForwardStartIntegration {
        abs_tolerance: 1e-13,
        rel_tolerance: 1e-11,
        max_evaluations: 32768,
    };
    for (unit, m) in [(Ratio, 0.20595877319135), (Currency, 0.19504543025771)] {
        let v = s.price(&params(), unit, true, cfg).unwrap().price;
        close(
            v * (std::f64::consts::TAU / (s.expiry_time - s.reset_time)).sqrt(),
            m,
            1e-8,
        );
    }
}

#[test]
fn absorbed_reset_atom_is_not_repeat_priced_as_continuous_time_value() {
    let c = HestonForwardStart {
        spot: 1.,
        moneyness: 0.87,
        reset_time: 0.6,
        expiry_time: 1.6,
        discount_reset: 1.,
        discount_expiry: 1.,
        dividend_discount_reset: 1.,
        dividend_discount_expiry: 1.,
    };
    let p = HestonParams {
        kappa: 0.,
        sigma_v: 0.65,
        rho: -0.7,
        ..params()
    };
    // Independent CIR characteristic inversion after separating the point
    // masses 0.59880426 (ratio) and 0.64018277 (currency).
    for (unit, want) in [(Ratio, 0.1604141139668983), (Currency, 0.15420179616233348)] {
        close(
            c.price(&p, unit, true, ForwardStartIntegration::default())
                .unwrap()
                .price,
            want,
            7e-10,
        );
    }
}

#[test]
fn recorded_reset_keeps_compensated_cash_and_sub_ulp_return_bounds() {
    let spot = 100.0_f64.next_up();
    let fix = 100.;
    let k = 1.0_f64.next_up();
    let mut s = HestonForwardStart {
        spot,
        moneyness: k,
        reset_time: 0.,
        expiry_time: 1.,
        discount_reset: 1.,
        discount_expiry: 1.,
        dividend_discount_reset: 1.,
        dividend_discount_expiry: 1.,
    };
    let p = HestonParams {
        v0: 0.,
        theta: 0.,
        ..params()
    };
    let cfg = ForwardStartIntegration::default();
    for units in [Currency, Ratio] {
        let v = s
            .price_with_reset(&p, units, false, Some(fix), cfg)
            .unwrap();
        let delta = k.mul_add(fix, -spot);
        assert_eq!(
            v.price,
            if units == Currency {
                delta
            } else {
                delta / fix
            }
        );
        let hi = 2.0_f64.powi(-54);
        let lo = 0.5 * hi;
        s.spot = 105.;
        s.moneyness = 1.;
        let clip = s
            .price_clipped_return(&p, units, true, Some(fix), (lo, hi), cfg)
            .unwrap();
        assert_eq!(clip.price, if units == Currency { fix * hi } else { hi });
        assert_eq!(clip.evaluations, 0);
        s.spot = spot;
        s.moneyness = k;
    }
}

#[test]
fn interval_log_carry_reconciles_rounded_discounts_and_reset_residuals() {
    let s = HestonForwardStart {
        spot: 100.0_f64.next_up(),
        moneyness: 1.0_f64.next_up(),
        reset_time: 0.,
        expiry_time: 1.,
        discount_reset: 1.,
        discount_expiry: 1.,
        dividend_discount_reset: 1.,
        dividend_discount_expiry: 1.,
    };
    let p = HestonParams {
        v0: 0.,
        theta: 0.,
        ..params()
    };
    let cfg = ForwardStartIntegration::default();
    let price =
        |growth| s.price_with_reset_and_log_carry(&p, Currency, false, Some(100.), growth, cfg);
    assert_eq!(
        price(None),
        s.price_with_reset(&p, Currency, false, Some(100.), cfg)
    );
    let growth = 1e-18;
    let expected = s.moneyness.mul_add(100., -s.spot) - growth * s.spot;
    close(price(Some(growth)).unwrap().price, expected, 1e-30);
    for bad in [f64::NAN, 0.1] {
        assert_eq!(price(Some(bad)), Err(ForwardStartError::InvalidInput));
        let coupon = HestonForwardStart { moneyness: 1., ..s };
        assert_eq!(
            coupon.price_clipped_return_with_log_carry(
                &p,
                Ratio,
                true,
                None,
                (0., 0.1),
                Some(bad),
                cfg,
            ),
            Err(ForwardStartError::InvalidInput),
        );
    }
}

#[test]
fn stochastic_tight_coupon_prices_its_digital_not_two_coincident_strikes() {
    let s = HestonForwardStart {
        spot: 100.,
        moneyness: 1.,
        reset_time: 0.6,
        expiry_time: 1.6,
        discount_reset: 1.,
        discount_expiry: 1.,
        dividend_discount_reset: 1.,
        dividend_discount_expiry: 1.,
    };
    let h = 2.0_f64.powi(-55);
    let cfg = ForwardStartIntegration {
        abs_tolerance: 1e-28,
        rel_tolerance: 1e-11,
        max_evaluations: 32768,
    };
    // Independent Gil–Pelaez inversion at real frequencies for the ATM digital.
    for (unit, anchor, digital) in [
        (Ratio, 1., 0.5328596180211002),
        (Currency, 100., 0.5344798698792546),
    ] {
        for call in [true, false] {
            let v = s
                .price_clipped_return(&params(), unit, call, None, (h, 2. * h), cfg)
                .unwrap();
            let implied_probability = (v.price / anchor - h) / h;
            close(
                implied_probability,
                if call { digital } else { 1. - digital },
                1e-10,
            );
            assert!(v.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * v.price);
        }
    }
}

#[test]
fn ordinary_band_replicates_broad_call_and_put_spreads_even_when_seasoned() {
    for h in [None, Some(91.0)] {
        for unit in [Currency, Ratio] {
            for call in [true, false] {
                let s = trade(1., if h.is_some() { 0. } else { 0.6 }, 1.6);
                let sign = if call { 1.0 } else { -1.0 };
                let (lo, hi) = (-0.035, 0.115);
                let cfg = ForwardStartIntegration::default();
                let p = params();
                let struck = |b| {
                    HestonForwardStart {
                        moneyness: 1. + sign * b,
                        ..s
                    }
                    .price_with_reset(&p, unit, call, h, cfg)
                    .unwrap()
                    .price
                };
                let anchor = s.discount_expiry
                    * if unit == Ratio {
                        1.
                    } else {
                        h.unwrap_or(s.spot * s.dividend_discount_reset / s.discount_reset)
                    };
                let expected = lo * anchor + struck(lo) - struck(hi);
                let obtained = s
                    .price_clipped_return(&p, unit, call, h, (lo, hi), cfg)
                    .unwrap();
                close(obtained.price, expected, 8e-9);
            }
        }
    }
}

#[test]
fn deep_otm_negative_skew_forward_starts_clamp_sub_tolerance_overshoot() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.65,
        rho: -0.88,
    };
    let cfg = ForwardStartIntegration::default();
    for k in [3.0, 4.5, 6.5] {
        let s = trade(k, 0.5, 1.0);
        for unit in [Currency, Ratio] {
            let call = s.price(&p, unit, true, cfg).unwrap();
            assert!(call.price >= 0.0);
            assert!(call.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * call.price);
        }
    }
    let band = trade(1.0, 0.5, 1.0);
    for unit in [Currency, Ratio] {
        let v = band
            .price_clipped_return(&p, unit, true, None, (3.5, 5.0), cfg)
            .unwrap();
        let anchor = band.discount_expiry
            * if unit == Ratio {
                1.0
            } else {
                band.spot * band.dividend_discount_reset / band.discount_reset
            };
        assert!(v.price >= 3.5 * anchor && v.price <= 5.0 * anchor);
        assert!(v.estimated_error <= cfg.abs_tolerance + cfg.rel_tolerance * v.price.abs());
    }
}

#[test]
fn forward_deterministic_width_does_not_require_a_representable_variance_or_kappa_theta() {
    let cfg = ForwardStartIntegration::default();
    for (t, dt, v, k, expected) in [
        (
            0.,
            1e-200,
            1e-200,
            0.,
            1e-200 / std::f64::consts::TAU.sqrt(),
        ),
        (0., 1e-200, 1e200, 1e200, 0.382_924_922_548_026_24),
        (1., 1., 2., 1e308, 0.520_499_877_813_046_5),
    ] {
        let model = HestonParams {
            v0: v,
            theta: v,
            kappa: k,
            sigma_v: 0.,
            rho: 0.,
        };
        let swap = HestonForwardStart {
            spot: 1.,
            moneyness: 1.,
            reset_time: t,
            expiry_time: t + dt,
            discount_reset: 1.,
            discount_expiry: 1.,
            dividend_discount_reset: 1.,
            dividend_discount_expiry: 1.,
        };
        for units in [Currency, Ratio] {
            for call in [false, true] {
                let v = swap.price(&model, units, call, cfg).unwrap();
                assert!((v.price / expected - 1.).abs() < 1e-14);
                assert_eq!(v.evaluations, 0);
            }
            if v < 1. {
                let clip = swap
                    .price_clipped_return(&model, units, true, None, (0., 0.1), cfg)
                    .unwrap();
                assert!((clip.price / expected - 1.).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn reset_legs_keep_moneyness_and_discount_residuals_at_extreme_scales() {
    let cfg = ForwardStartIntegration::default();
    let p = HestonParams {
        v0: 0.,
        theta: 0.,
        ..params()
    };
    let k = 1_f64.next_up();
    for d in [1., 1e-200, 1e200, f64::MIN_POSITIVE] {
        let same = HestonForwardStart {
            spot: 1.,
            moneyness: k,
            reset_time: 1.,
            expiry_time: 1.,
            discount_reset: d,
            discount_expiry: d,
            dividend_discount_reset: d,
            dividend_discount_expiry: d,
        };
        let shifted = HestonForwardStart {
            spot: 1. / d,
            moneyness: 1.,
            expiry_time: 2.,
            dividend_discount_expiry: d.next_up(),
            ..same
        };
        for units in [Currency, Ratio] {
            let put = same.price(&p, units, false, cfg).unwrap();
            assert_eq!(put.price, d * (k - 1.));
            let call = shifted.price(&p, units, true, cfg).unwrap();
            let expected = (d.next_up() - d) * if units == Currency { 1. / d } else { 1. };
            assert_eq!(call.price, expected);
        }
    }
}

#[test]
fn forward_start_stock_tilt_absorption_survives_explosive_pre_reset_mean() {
    let p = HestonParams {
        v0: 0.04,
        theta: 0.,
        kappa: 0.,
        sigma_v: 1.,
        rho: 1.,
    };
    for t in [50., 500., 1000., 2000.] {
        let trade = HestonForwardStart {
            spot: 1.,
            moneyness: 1.,
            reset_time: t,
            expiry_time: t + 1.,
            discount_reset: 1.,
            discount_expiry: 1.,
            dividend_discount_reset: 1.,
            dividend_discount_expiry: 1.,
        };
        // In the share measure V_t either hits zero or escapes to infinity.
        // The surviving mass tends to 1−exp(−2v0/ξ).
        for call in [true, false] {
            let q = trade
                .price(&p, Currency, call, ForwardStartIntegration::default())
                .unwrap();
            close(q.price, -(-0.08_f64).exp_m1(), 5e-11);
        }
    }
}

#[test]
fn forward_start_perfect_correlation_resolves_the_oscillatory_tail() {
    // Independent cosine and sine quadratures on [0,∞) under the two
    // reset measures. The cash-unit law grows at ξ−κ for ρ=1.
    for (rho, t, cash, ratio) in [
        (1., 0., 0.047044803767484, 0.047044803767484),
        (1., 1., 0.048146230646259, 0.029533423017693),
        (1., 50., 0.548153892163608, 0.024703799430215),
        (1., 500., 0.999470942600601, 0.024703799430180),
        (1., 1000., 0.999999707386622, 0.024703799430180),
        (-1., 500., 0.012502293280348, 0.020398924593291),
    ] {
        let trade = HestonForwardStart {
            spot: 1.,
            moneyness: 1.,
            reset_time: t,
            expiry_time: t + 1.,
            discount_reset: 1.,
            discount_expiry: 1.,
            dividend_discount_reset: 1.,
            dividend_discount_expiry: 1.,
        };
        let p = HestonParams {
            v0: 0.04,
            theta: 0.04,
            kappa: 0.25,
            sigma_v: 1.,
            rho,
        };
        let cfg = ForwardStartIntegration::default();
        for (u, r) in [(Currency, cash), (Ratio, ratio)] {
            let quote = trade.price(&p, u, true, cfg).unwrap();
            close(quote.price, r, cfg.abs_tolerance + cfg.rel_tolerance * r);
            assert!(quote.evaluations <= cfg.max_evaluations);
        }
    }
}
