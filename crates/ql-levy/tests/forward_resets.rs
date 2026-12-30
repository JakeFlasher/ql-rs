use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_instruments::OptionType;
use ql_levy::{
    BlackScholesLevy, CirClockParams, ForwardStartCliquetKind as Kind,
    ForwardStartCliquetSpec as Spec, SatoProcess, TimeChangedLevy, TimeChangedSatoError,
    price_sato_forward_start_cliquet, price_tclp_forward_start_cliquet,
};
use ql_vol::black_scholes_price;

fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.17e} vs {y:.17e} exceeds {tol:e}");
}

fn forward<T: Real>(share: bool) -> Spec<T> {
    let c = T::from_f64;
    Spec {
        spot: c(100.),
        rate: c(0.02),
        div_yield: c(0.01),
        expiry: c(1.),
        kind: Kind::ForwardStart {
            t_start: c(0.5),
            relative_strike: c(1.05),
            option_type: OptionType::Call,
            spot_proportional: share,
        },
        grid_power: 9,
    }
}

fn cliquet<T: Real>(resets: usize, bounded: bool) -> Spec<T> {
    let c = T::from_f64;
    Spec {
        kind: Kind::Cliquet {
            reset_dates: resets,
            local_floor: c(-0.06),
            local_cap: c(0.1),
            global_floor: if bounded { c(0.) } else { c(-1.) },
            global_cap: bounded.then(|| c(0.25)),
            notional: c(100.),
        },
        ..forward(false)
    }
}

#[test]
fn forward_start_uses_the_clock_between_fixing_and_expiry() {
    // At zero vol-of-vol the integral on [1/2,1] follows a deterministic OU path.
    let v = 0.01 * 0.5 + (0.49 - 0.01) * ((-1_f64).exp() - (-2_f64).exp()) / 2.;
    let model = TimeChangedLevy::heston(0.49, 2., 0.01, 0., -0.7);
    for share in [true, false] {
        let factor = if share {
            (-0.005_f64).exp()
        } else {
            (-0.01_f64).exp()
        };
        let expected =
            black_scholes_price(100., 105., (2. * v).sqrt(), 0.5, 0.02, 0.01, true) * factor;
        for n in [5, 17] {
            let quote = price_tclp_forward_start_cliquet(&model, &forward(share), n).unwrap();
            close(quote.price, expected, 2e-12);
            assert!(quote.prob_mass_error < 1e-13);
        }
    }
}

#[test]
fn clipped_one_and_multiple_resets_reduce_to_local_call_spreads() {
    for sigma in [1e-6, 0.2, 3., 5.] {
        let base = BlackScholesLevy { sigma };
        let sato = SatoProcess::new(base, 0.5);
        let tclp = TimeChangedLevy::unleveraged(base, CirClockParams::new(1., 1., 1., 0.));
        for n in [1, 4] {
            let s = Spec {
                rate: 0.,
                div_yield: 0.,
                kind: Kind::Cliquet {
                    reset_dates: n,
                    local_floor: 0.,
                    local_cap: 0.1,
                    global_floor: 0.,
                    global_cap: None,
                    notional: 100.,
                },
                ..forward(false)
            };
            let call =
                |strike| black_scholes_price(100., strike, sigma, 1. / n as f64, 0., 0., true);
            let expected = n as f64 * (call(100.) - call(110.));
            for quote in [
                price_sato_forward_start_cliquet(&sato, &s),
                price_tclp_forward_start_cliquet(&tclp, &s, 5),
            ] {
                close(quote.unwrap().price, expected, 1e-12);
            }
        }
    }
}

#[test]
fn a_single_reset_combines_global_and_local_bounds_before_pricing() {
    let base = BlackScholesLevy { sigma: 0.2 };
    let sato = SatoProcess::new(base, 0.8);
    let s = Spec {
        kind: Kind::Cliquet {
            reset_dates: 1,
            local_floor: -0.06,
            local_cap: 0.1,
            global_floor: 0.01,
            global_cap: Some(0.05),
            notional: 100.,
        },
        ..forward(false)
    };
    let call = |strike| black_scholes_price(100., strike, 0.2, 1., 0.02, 0.01, true);
    let expected = (-0.02_f64).exp() + call(101.) - call(105.);
    close(
        price_sato_forward_start_cliquet(&sato, &s).unwrap().price,
        expected,
        2e-12,
    );
}

#[test]
fn cir_marginals_keep_leverage_and_mixed_risk_at_zero_noise() {
    // Independent DOP853 integration of the affine transform, then Fourier inversion
    // on the half moment. Solve under the stopped share measure up to the fixing
    // only for the proportional case. Columns are price, ξ, κ, ξξ, ξκ and κκ.
    for (spec, rho, xi, expected) in [
        (
            forward(true),
            -0.7,
            0.,
            [
                7.872263928170884,
                -2.477464397941406,
                -3.1643010373022245,
                -5.444291412076178,
                0.65719218244857,
                1.3193184716235884,
            ],
        ),
        (
            forward(false),
            -0.7,
            0.,
            [
                7.833000848028436,
                -0.8552192230553959,
                -3.1485190200380635,
                -5.672941210851271,
                0.0439099827855514,
                1.312738343294889,
            ],
        ),
        (
            forward(true),
            0.,
            0.,
            [
                7.872263928170884,
                0.,
                -3.1643010373022245,
                -5.721625228636044,
                0.,
                1.3193184716235884,
            ],
        ),
        (
            forward(true),
            -0.7,
            0.2,
            [
                7.262611399691038,
                -3.658222812010969,
                -3.028989618619287,
                -6.646709719548368,
                0.6918248888546105,
                1.267148503690163,
            ],
        ),
        (
            cliquet(1, true),
            -0.7,
            0.,
            [
                3.68924926775942,
                0.9919486648480329,
                0.0924685022050663,
                0.0914670021127141,
                -0.0535864505461076,
                -0.0506629967048895,
            ],
        ),
        (
            cliquet(4, false),
            -0.7,
            0.,
            [
                3.220757078925866,
                4.3228104284102855,
                0.1058331917874106,
                -1.073170602973879,
                0.6263952271001868,
                -0.2536371286398564,
            ],
        ),
    ] {
        let c = Dual2::<2>::from_value;
        let model = TimeChangedLevy::heston(
            c(0.49),
            Dual2::variable(2., 1),
            c(0.01),
            Dual2::variable(xi, 0),
            c(rho),
        );
        let p = price_tclp_forward_start_cliquet(&model, &spec, 5)
            .unwrap()
            .price;
        for (x, y) in [p.val, p.d1[0], p.d1[1], p.d2[0][0], p.d2[0][1], p.d2[1][1]]
            .into_iter()
            .zip(expected)
        {
            close(x, y, 5e-5);
        }
    }
}

#[test]
fn binding_global_caps_use_each_intervals_business_time() {
    // Integrate over the first clipped lognormal return, including both atoms.
    // The remaining payment is a conditional call spread.
    let spec = Spec {
        kind: Kind::Cliquet {
            reset_dates: 2,
            local_floor: -0.06,
            local_cap: 0.1,
            global_floor: 0.01,
            global_cap: Some(0.11),
            notional: 100.,
        },
        grid_power: 9,
        ..forward(false)
    };
    for xi in [0., 1e-9] {
        let model = TimeChangedLevy::heston(0.49, 2., 0.01, xi, -0.7);
        let p = price_tclp_forward_start_cliquet(&model, &spec, 5).unwrap();
        close(p.price, 4.155796325252568, 5e-4);
    }
}

#[test]
fn narrow_caps_and_broad_returns_price_even_when_call_premiums_coincide() {
    // Direct integration of P(S_1 > 1+x) over x in [0, cap].
    for (sigma, cap, expected) in [
        (0.2, 1e-18, 4.60172162722971e-17),
        (20., 0.1, 7.43654466635016e-23),
        (32., 0.1, 6.235965010741326e-57),
    ] {
        let model = SatoProcess::new(BlackScholesLevy { sigma }, 0.5);
        let s = Spec {
            rate: 0.,
            div_yield: 0.,
            kind: Kind::Cliquet {
                reset_dates: 1,
                local_floor: 0.,
                local_cap: cap,
                global_floor: 0.,
                global_cap: None,
                notional: 100.,
            },
            ..forward(false)
        };
        let p = price_sato_forward_start_cliquet(&model, &s).unwrap();
        close(p.price / expected, 1., 2e-13);
    }
}

#[test]
fn a_narrow_global_payoff_uses_the_resolved_return_range() {
    let model = SatoProcess::new(BlackScholesLevy { sigma: 1e-6 }, 0.5);
    for (rate, floor, cap, expected) in [(0.2, 0.01, 0.03, 0.03), (-0.2, -0.01, 0.01, -0.01)] {
        let s = Spec {
            rate,
            div_yield: 0.,
            kind: Kind::Cliquet {
                reset_dates: 4,
                local_floor: -0.01,
                local_cap: 0.01,
                global_floor: floor,
                global_cap: Some(cap),
                notional: 100.,
            },
            ..forward(false)
        };
        let p = price_sato_forward_start_cliquet(&model, &s).unwrap();
        close(p.price, 100. * expected * (-rate).exp(), 2e-13);
    }
}

#[test]
fn calendar_carry_and_notional_do_not_reset_the_stochastic_clock() {
    let v0 = 0.49;
    let theta = 0.01;
    let clock = CirClockParams::new(v0, 2., theta, 0.);
    let bs = BlackScholesLevy { sigma: 1. };
    let model = TimeChangedLevy::unleveraged(bs, clock);
    for (a, b) in [(0_f64, 0.08_f64), (0.08, 0.81), (0.81, 1.)] {
        let rate = 0.02;
        let q = -0.035;
        let variance = (v0 - theta) * ((-2. * a).exp() - (-2. * b).exp()) * 0.5 + theta * (b - a);
        let sigma = (variance / (b - a)).sqrt();
        let base = black_scholes_price(1., 1.05, sigma, b - a, rate, q, false);
        for spot in [1e-120, 1., 1e150] {
            let s = Spec {
                spot,
                rate,
                div_yield: q,
                expiry: b,
                kind: Kind::ForwardStart {
                    t_start: a,
                    relative_strike: 1.05,
                    option_type: OptionType::Put,
                    spot_proportional: true,
                },
                grid_power: 6,
            };
            let p = price_tclp_forward_start_cliquet(&model, &s, 6).unwrap();
            close(p.price / spot, base * (-q * a).exp(), 5e-14);
        }
    }
}

#[test]
fn reverse_clock_risk_matches_forward_and_a_failed_projection_rewinds() {
    let c = Dual2::<2>::from_value;
    let clock = TimeChangedLevy::heston(
        c(0.49),
        Dual2::variable(2., 1),
        c(0.01),
        Dual2::variable(0., 0),
        c(-0.7),
    );
    let expected = price_tclp_forward_start_cliquet(
        &clock,
        &Spec {
            grid_power: 7,
            ..forward(true)
        },
        5,
    )
    .unwrap()
    .price;

    let guard = TapeScope::guard_with_hessian();
    let [xi, kappa] = TapeScope::with_active(|g| [g.input(0.), g.input(2.)]);
    let c = TapeVar::from_f64;
    let clock = TimeChangedLevy::heston(c(0.49), kappa, c(0.01), xi, c(-0.7));
    let before = TapeScope::with_active(|g| g.len());
    let invalid = Spec {
        rate: c(1e25),
        grid_power: 6,
        ..cliquet(1, false)
    };
    assert!(matches!(
        price_tclp_forward_start_cliquet(&clock, &invalid, 5),
        Err(TimeChangedSatoError::NumericalFailure(_))
    ));
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
    let got = price_tclp_forward_start_cliquet(
        &clock,
        &Spec {
            grid_power: 7,
            ..forward(true)
        },
        5,
    )
    .unwrap()
    .price;
    let tape = guard.stop().unwrap();
    let (price, grad, hess) = tape.value_grad_and_hessian(&got, &[xi, kappa]);
    close(price, expected.val, 2e-11);
    for i in 0..2 {
        close(grad[i], expected.d1[i], 2e-10);
        close(hess[i][1 - i], expected.d2[i][1 - i], 2e-9);
    }
}

#[test]
fn the_forward_can_equal_a_local_strike_without_a_spurious_rate_kink() {
    type J = Dual2<2>;
    let c = J::from_value;
    let s = Spec {
        rate: c(0.),
        div_yield: J::variable(0., 0),
        kind: Kind::Cliquet {
            reset_dates: 1,
            local_floor: J::variable(0., 1),
            local_cap: c(0.1),
            global_floor: c(-0.2),
            global_cap: None,
            notional: c(1.),
        },
        ..forward(false)
    };
    let model = SatoProcess::new(BlackScholesLevy { sigma: c(0.2) }, c(0.5));
    let p = price_sato_forward_start_cliquet(&model, &s).unwrap().price;
    let d1 = 0.1_f64;
    let upper = d1 - (0.1_f64).ln_1p() / 0.2;
    close(p.d1[0], upper.norm_cdf() - d1.norm_cdf(), 1e-14);
    close(p.d1[1], d1.norm_cdf(), 1e-14);
    close(p.d2[0][1], d1.norm_pdf() / 0.2, 1e-13);
}
