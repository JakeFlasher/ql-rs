use ql_pde::{
    DatedEquityMarket, DatedEquityOption, EquityDiscountCurve,
    EquityDividendModel::{Escrowed, SpotLiquidator},
    EquityExercise::{American, Bermudan, European},
    EquitySpotSide::{Cum, Ex},
    EquityVarianceCurve, HhwFdConfig, price_dated_equity,
};
use ql_time::{Date, DayCounter as Dc};
fn d(day: i32) -> Date {
    Date::from_ymd(2024, 3, 15).unwrap().add_days(day)
}
fn grid(nx: usize, nt: usize) -> HhwFdConfig {
    HhwFdConfig {
        nx,
        nv: 1,
        nr: 1,
        nt,
        damping_steps: 2,
    }
}
fn flat(vol: f64) -> DatedEquityMarket {
    DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(
            d(0),
            Dc::Act365Fixed,
            vec![(d(365), (-0.045_f64).exp())],
        )
        .unwrap(),
        carry: EquityDiscountCurve::new(d(0), Dc::Act360, vec![(d(365), 1.)]).unwrap(),
        variance: EquityVarianceCurve::new(d(0), Dc::Act365Fixed, vec![(d(365), vol * vol)])
            .unwrap(),
    }
}
fn opt(dividends: &[(Date, f64)]) -> DatedEquityOption<'_> {
    DatedEquityOption {
        valuation: d(0),
        maturity: d(365),
        spot: 100.,
        strike: 98.,
        is_call: true,
        dividends,
        exercise: European,
        model: SpotLiquidator,
        today: Cum,
        maturity_cash: Ex,
    }
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} vs {y}");
}

#[test]
fn exact_cash_date_orders_both_models_and_greeks_reprice() {
    let m = flat(0.28);
    let ds = [(d(163), 6.)];
    let o = opt(&ds);
    let fine = grid(801, 360);
    for (model, eu, am) in [
        (SpotLiquidator, 10.96937816684052, 11.41078284499968),
        (Escrowed, 10.67243239594567, 11.078412288293048),
    ] {
        let price = |exercise, spot| {
            price_dated_equity(
                &m,
                &DatedEquityOption {
                    model,
                    exercise,
                    spot,
                    ..o
                },
                &fine,
            )
            .unwrap()
        };
        let ex = [d(163)];
        let after = [d(164)];
        near(price(European, 100.).price, eu, 0.0002);
        near(price(Bermudan(&after), 100.).price, eu, 0.0002);
        let value = price(Bermudan(&ex), 100.);
        near(value.price, am, 0.0002);
        near(
            price(American { from: d(0) }, 100.).price,
            value.price,
            2e-5,
        );
        near(price(American { from: d(164) }, 100.).price, eu, 0.0002);
        let h = 0.5;
        let up = price(Bermudan(&ex), 100. + h).price;
        let dn = price(Bermudan(&ex), 100. - h).price;
        near(value.delta, (up - dn) / (2. * h), 8e-4);
        near(value.gamma, (up + dn - 2. * value.price) / (h * h), 1.5e-3);
        if model == SpotLiquidator {
            // Independent conditional normal integral with immediate exercise.
            near(value.delta, 0.597382460994389, 3e-5);
            near(value.gamma, 0.016232346035218, 2e-5);
            let coarse = price_dated_equity(
                &m,
                &DatedEquityOption {
                    exercise: Bermudan(&ex),
                    ..o
                },
                &grid(121, 40),
            )
            .unwrap();
            assert!((coarse.price - am).abs() > (value.price - am).abs());
        }
    }
    let severe = [(d(300), 60.)];
    let put = DatedEquityOption {
        is_call: false,
        ..opt(&severe)
    };
    // Absorbing zero at liquidation. Guaranteed full-cash parity would give 59.01106823.
    near(
        price_dated_equity(&flat(0.55), &put, &fine).unwrap().price,
        56.45474665983579,
        0.001,
    );
}

#[test]
fn date_specific_discount_and_total_variance_reproduce_physical_integral() {
    let days = [85, 230, 365, 400];
    let disc = |ref_day, dc, data: [f64; 4]| {
        EquityDiscountCurve::new(
            d(ref_day),
            dc,
            days.into_iter().zip(data).map(|(i, x)| (d(i), x)).collect(),
        )
        .unwrap()
    };
    let v = [0.21_f64, 0.30, 0.27, 0.28];
    let m = DatedEquityMarket {
        risk_free: disc(0, Dc::Act365Fixed, [0.995, 0.981, 0.953, 0.947]),
        carry: disc(0, Dc::Act360, [0.996, 0.990, 0.985, 0.983]),
        variance: EquityVarianceCurve::new(
            d(0),
            Dc::Act360,
            days.into_iter()
                .zip(v)
                .map(|(i, s)| (d(i), s * s * i as f64 / 360.))
                .collect(),
        )
        .unwrap(),
    };
    let ds = [(d(292), 3.), (d(73), 2.), (d(163), 2.), (d(163), 4.)];
    let o = opt(&ds);
    let cfg = grid(801, 360);
    assert_eq!(
        o.active_cash().unwrap(),
        [(d(73), 2.), (d(163), 6.), (d(292), 3.)]
    );
    near(
        price_dated_equity(&m, &o, &cfg).unwrap().price,
        7.8368310459155,
        2e-4,
    );
    near(
        price_dated_equity(
            &m,
            &DatedEquityOption {
                is_call: false,
                ..o
            },
            &cfg,
        )
        .unwrap()
        .price,
        13.473620272814,
        2e-4,
    );
    // A stale reference is rebased at the snapshot, not silently reapplied as extra carry or variance.
    let rebased = DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(
            d(-16),
            Dc::Act365Fixed,
            [(d(0), 0.97)]
                .into_iter()
                .chain(
                    days.into_iter()
                        .zip([0.995, 0.981, 0.953, 0.947])
                        .map(|(i, x)| (d(i), 0.97 * x)),
                )
                .collect(),
        )
        .unwrap(),
        variance: EquityVarianceCurve::new(
            d(-6),
            Dc::Act360,
            [(d(0), 0.004)]
                .into_iter()
                .chain(
                    days.into_iter()
                        .zip(v)
                        .map(|(i, s)| (d(i), 0.004 + s * s * i as f64 / 360.)),
                )
                .collect(),
        )
        .unwrap(),
        ..m.clone()
    };
    near(
        price_dated_equity(&rebased, &o, &cfg).unwrap().price,
        price_dated_equity(&m, &o, &cfg).unwrap().price,
        1e-9,
    );
    assert!(
        price_dated_equity(
            &m,
            &DatedEquityOption {
                valuation: d(-1),
                ..o
            },
            &cfg
        )
        .is_err()
    );
}

#[test]
fn initial_and_terminal_side_and_zero_variance_intervals() {
    let cfg = grid(481, 240);
    let m = flat(0.28);
    let initial = [(d(0), 6.)];
    let o = opt(&initial);
    for (model, expected) in [
        (SpotLiquidator, 10.60543442475846),
        (Escrowed, 10.60543442475846),
    ] {
        for (today, want) in [(Cum, expected), (Ex, 14.22773684933258)] {
            near(
                price_dated_equity(&m, &DatedEquityOption { model, today, ..o }, &cfg)
                    .unwrap()
                    .price,
                want,
                0.001,
            );
        }
    }
    let terminal = [(d(365), 6.)];
    let ot = opt(&terminal);
    for (model, side, want) in [
        (SpotLiquidator, Cum, 14.22773684933258),
        (SpotLiquidator, Ex, 11.39240073564518),
        (Escrowed, Ex, 10.75389950791514),
    ] {
        near(
            price_dated_equity(
                &m,
                &DatedEquityOption {
                    model,
                    maturity_cash: side,
                    ..ot
                },
                &cfg,
            )
            .unwrap()
            .price,
            want,
            0.001,
        );
    }
    let cum = price_dated_equity(
        &m,
        &DatedEquityOption {
            model: Escrowed,
            maturity_cash: Cum,
            ..ot
        },
        &cfg,
    )
    .unwrap()
    .price;
    near(
        cum,
        price_dated_equity(
            &m,
            &DatedEquityOption {
                model: Escrowed,
                exercise: Bermudan(&[d(365)]),
                ..ot
            },
            &cfg,
        )
        .unwrap()
        .price,
        0.001,
    );
    let plateau = DatedEquityMarket {
        variance: EquityVarianceCurve::new(
            d(0),
            Dc::Act360,
            vec![(d(130), 0.), (d(230), 0.28 * 0.28), (d(365), 0.28 * 0.28)],
        )
        .unwrap(),
        ..m.clone()
    };
    let plain = opt(&[]);
    near(
        price_dated_equity(&plateau, &plain, &cfg).unwrap().price,
        14.22773684933258,
        0.003,
    );
    for model in [SpotLiquidator, Escrowed] {
        let ds = [(d(100), 8.)];
        let right = [d(100)];
        let o = DatedEquityOption {
            model,
            strike: 95.,
            exercise: Bermudan(&right),
            ..opt(&ds)
        };
        let known = price_dated_equity(&flat(0.), &o, &cfg).unwrap();
        near(
            known.price,
            100. - 95. * (-0.045_f64 * 100. / 365.).exp(),
            1e-12,
        );
    }
    // With no diffusion and positive interest a deep-ITM American put waits
    // for the cash jump then exercises on the ex stock without a grid-step delay.
    for model in [SpotLiquidator, Escrowed] {
        let ds = [(d(100), 8.)];
        let p = DatedEquityOption {
            model,
            spot: 80.,
            strike: 100.,
            is_call: false,
            exercise: American { from: d(0) },
            ..opt(&ds)
        };
        near(
            price_dated_equity(&flat(0.), &p, &cfg).unwrap().price,
            108. * (-0.045_f64 * 100. / 365.).exp() - 80.,
            2e-12,
        );
    }
    assert!(
        EquityVarianceCurve::new(d(0), Dc::Act360, vec![(d(100), 0.1), (d(365), 0.09)]).is_err()
    );
    let huge = [(d(60), 200.)];
    assert!(
        price_dated_equity(
            &m,
            &DatedEquityOption {
                model: Escrowed,
                ..opt(&huge)
            },
            &cfg
        )
        .is_err()
    );
}

#[test]
fn a_bermudan_cum_right_expires_with_todays_dividend() {
    let cfg = grid(301, 120);
    let m = flat(0.);
    let discount = |day: f64| (-0.045 * day / 365.).exp();
    let dates = [d(0)];
    let cash = [(d(0), 2.)];
    let at = DatedEquityOption {
        spot: 70.,
        strike: 100.,
        is_call: false,
        today: Ex,
        exercise: Bermudan(&dates),
        ..opt(&cash)
    };
    for model in [SpotLiquidator, Escrowed] {
        let right = DatedEquityOption { model, ..at };
        let price = |o: &DatedEquityOption<'_>| price_dated_equity(&m, o, &cfg).unwrap().price;
        near(price(&right), 100. * discount(365.) - 70., 1e-12);
        let cum = DatedEquityOption {
            today: Cum,
            spot: 72.,
            ..right
        };
        near(price(&cum), 28., 1e-12);
        for o in [right, cum] {
            near(
                price(&DatedEquityOption {
                    exercise: American { from: d(0) },
                    ..o
                }),
                30.,
                1e-12,
            );
        }
        // A later opportunity survives, and a zero or adjacent-date flow
        // cannot expire the right on the valuation date.
        near(
            price(&DatedEquityOption {
                exercise: Bermudan(&[d(0), d(100)]),
                ..right
            }),
            100. * discount(100.) - 70.,
            1e-12,
        );
        for flow in [(d(-1), 2.), (d(0), 0.), (d(1), 2.)] {
            near(
                price(&DatedEquityOption {
                    dividends: &[flow],
                    ..right
                }),
                30.,
                1e-12,
            );
        }
        let terminal = DatedEquityOption {
            is_call: true,
            spot: 100.,
            strike: 98.,
            exercise: Bermudan(&[d(365)]),
            dividends: &[(d(365), 2.)],
            ..right
        };
        near(price(&terminal), 100. - 98. * discount(365.), 1e-12);
        near(
            price(&DatedEquityOption {
                exercise: European,
                ..terminal
            }),
            100. - 100. * discount(365.),
            1e-12,
        );
        // At nonzero variance, remaining exercise rights still agree with
        // the same contract written after the ex-dividend snapshot.
        let stochastic = flat(0.2);
        let value = |o: &DatedEquityOption<'_>| price_dated_equity(&stochastic, o, &cfg).unwrap();
        let european = value(&DatedEquityOption {
            exercise: European,
            ..right
        });
        let after = value(&right);
        near(after.price, european.price, 1e-11);
        near(after.delta, european.delta, 1e-11);
        near(after.gamma, european.gamma, 1e-11);
    }
}

#[test]
fn dated_fd_uses_interval_variance_even_when_the_rounded_totals_match() {
    use ql_pde::{ShoutState, price_dated_equity_shout};
    let cfg = grid(601, 240);
    let start = d(0);
    let end = d(1);
    let curve = EquityDiscountCurve::new(start, Dc::Act365Fixed, vec![(end, 1.)]).unwrap();
    let m = DatedEquityMarket {
        risk_free: curve.clone(),
        carry: curve,
        variance: EquityVarianceCurve::new(
            d(-1),
            Dc::Act365Fixed,
            vec![(start, 1e16), (d(100), 1e16 + 2.)],
        )
        .unwrap(),
    };
    assert_eq!(
        m.variance.total_variance(end),
        m.variance.total_variance(start)
    );
    near(
        m.variance.variance_increment(start, end).unwrap(),
        0.02,
        1e-15,
    );
    let base = DatedEquityMarket {
        variance: EquityVarianceCurve::new(start, Dc::Act365Fixed, vec![(end, 0.02)]).unwrap(),
        ..m.clone()
    };
    let o = DatedEquityOption {
        maturity: end,
        strike: 100.,
        model: Escrowed,
        ..opt(&[])
    };
    let exact = price_dated_equity_shout(&m, &o, ShoutState::Available, Cum, &cfg).unwrap();
    // Black ATM with 0.02 forward variance, zero rates and zero cash.
    near(exact.price, 5.6371977797016655, 2e-14);
    for model in [Escrowed, SpotLiquidator] {
        let o = DatedEquityOption { model, ..o };
        let value = price_dated_equity(&m, &o, &cfg).unwrap();
        let rebased = price_dated_equity(&base, &o, &cfg).unwrap();
        near(value.price, rebased.price, 1e-10);
        near(value.price, exact.price, 2e-4);
        near(value.delta, exact.delta, 1e-5);
        near(value.gamma, exact.gamma, 1e-5);
        let put = price_dated_equity(
            &m,
            &DatedEquityOption {
                is_call: false,
                ..o
            },
            &cfg,
        )
        .unwrap();
        near(value.price, put.price, 1e-9);
        near(value.delta - put.delta, 1., 1e-8);
    }
}

#[test]
fn a_flat_variance_day_is_valid_but_a_reversing_clock_is_not() {
    let cfg = grid(601, 240);
    let start = Date::from_ymd(2024, 2, 28).unwrap();
    let earlier = start.add_days(-3);
    let leap = start.add_days(1);
    let end = start.add_days(2);
    let curve = EquityDiscountCurve::new(earlier, Dc::Act365Fixed, vec![(d(0), 1.)]).unwrap();
    let mut m = DatedEquityMarket {
        risk_free: curve.clone(),
        carry: curve,
        variance: EquityVarianceCurve::new(start, Dc::Act365NoLeap, vec![(end, 0.02)]).unwrap(),
    };
    let o = DatedEquityOption {
        valuation: start,
        maturity: end,
        strike: 100.,
        ..opt(&[])
    };
    let price = |market: &_, maturity| {
        price_dated_equity(market, &DatedEquityOption { maturity, ..o }, &cfg)
    };
    assert_eq!(price(&m, leap).unwrap().price, 0.);
    near(price(&m, end).unwrap().price, 5.6371977797016655, 2e-4);
    // ACT/365L applied from a remote reference can run backwards on leap day,
    // even when the variance increment over the whole option is positive.
    let origin = Date::from_ymd(2021, 1, 1).unwrap();
    m.variance = EquityVarianceCurve::new(origin, Dc::Act365Leap, vec![(d(0), 0.04)]).unwrap();
    assert!(m.variance.variance_increment(start, d(0)).unwrap() > 0.);
    assert!(matches!(
        price(&m, d(0)),
        Err(ql_pde::PdeError::InvalidParameters(_))
    ));
    // A small but genuine clock reversal must also fail the 1D process.
    m.variance = EquityVarianceCurve::new(origin, Dc::Act365Leap, vec![(d(0), 1e-16)]).unwrap();
    assert!(m.variance.variance_increment(earlier, d(0)).unwrap() > 0.);
    assert!(matches!(
        ql_pde::FdBsProcessSpec::from_dated_market(&m, earlier, d(0)),
        Err(ql_pde::PdeError::InvalidParameters(_))
    ));
    // Even a same-day contract must have a covered valuation date.
    m.variance = EquityVarianceCurve::new(leap, Dc::Act365Fixed, vec![(end, 0.04)]).unwrap();
    assert!(matches!(
        price(&m, start),
        Err(ql_pde::PdeError::InvalidParameters(_))
    ));
}

#[test]
fn escrowed_cum_settlement_rolls_the_residual_strike() {
    // When the only payment is at expiry and carry equals funding, both
    // initial spot and terminal strike lose exactly the same cash amount.
    let mut m = flat(0.20);
    m.risk_free = m.carry.clone();
    let cfg = grid(301, 120);
    for cash in [60., 99.999, 99.999999, 100., 120.] {
        let residual = if cash < 100. { 100. - cash } else { 1. };
        let ds = [(d(365), cash)];
        for is_call in [true, false] {
            let o = DatedEquityOption {
                spot: cash + residual,
                strike: 100.,
                is_call,
                model: Escrowed,
                maturity_cash: Cum,
                ..opt(&ds)
            };
            let v = price_dated_equity(&m, &o, &cfg).unwrap();
            let sign = if is_call { 1. } else { -1. };
            if cash < 100. {
                // In residual stock units the Black value is 2 Phi(0.1) - 1.
                near(v.price / residual, 0.07965567455405798, 5e-6);
                near(v.delta, 0.039827837277029 + 0.5 * sign, 5e-6);
                near(v.gamma * residual, 1.984762737385059, 5e-5);
                let right = [o.maturity];
                let berm = price_dated_equity(
                    &m,
                    &DatedEquityOption {
                        exercise: Bermudan(&right),
                        maturity_cash: if is_call { Ex } else { Cum },
                        ..o
                    },
                    &cfg,
                )
                .unwrap();
                near(berm.price, v.price, 1e-10 * residual);
            } else {
                // A zero or negative effective strike gives a linear call.
                near(v.price, if is_call { o.spot - o.strike } else { 0. }, 1e-6);
                near(v.delta, if is_call { 1. } else { 0. }, 1e-6);
                near(v.gamma, 0., 1e-6);
            }
        }
    }
}

#[test]
fn proportional_day_counts_share_one_physical_grid() {
    // All four carry curves have the same endpoints and physical-day interpolation.
    let m = flat(0.20);
    let cfg = grid(121, 40);
    let cash = [(d(90), 5.)];
    let o = DatedEquityOption {
        exercise: American { from: d(21) },
        ..opt(&cash)
    };
    let expected = price_dated_equity(&m, &o, &cfg).unwrap();
    for clock in [Dc::Act364, Dc::Act36525, Dc::Act366] {
        let shifted = DatedEquityMarket {
            carry: EquityDiscountCurve::new(d(0), clock, vec![(d(365), 1.)]).unwrap(),
            ..m.clone()
        };
        assert_eq!(price_dated_equity(&shifted, &o, &cfg).unwrap(), expected);
    }
}

#[test]
fn explicit_expiry_call_uses_the_same_escrow_cash_as_cum_settlement() {
    // Rediscounting the terminal cash would introduce a rounding error
    // large enough to move the residual strike in this example.
    let m = flat(0.2);
    let cfg = grid(301, 120);
    let cash = [(d(365), 99.99999999999)];
    let o = DatedEquityOption {
        spot: 100. * (-0.045_f64).exp(),
        strike: 100.,
        model: Escrowed,
        maturity_cash: Cum,
        ..opt(&cash)
    };
    let v = price_dated_equity(&m, &o, &cfg).unwrap();
    let b = price_dated_equity(
        &m,
        &DatedEquityOption {
            exercise: Bermudan(&[o.maturity]),
            maturity_cash: Ex,
            ..o
        },
        &cfg,
    )
    .unwrap();
    assert!(v.price > 0.);
    near(b.price, v.price, v.price * 1e-10);
    near(b.delta, v.delta, 1e-10);
}

#[test]
fn dated_carry_and_discount_clocks_cannot_reverse_between_two_valid_endpoints() {
    let a = Date::from_ymd(2024, 2, 25).unwrap();
    let end = d(0);
    let valid = EquityDiscountCurve::new(a, Dc::Act365Fixed, vec![(end, 1.01)]).unwrap();
    let reversed = EquityDiscountCurve::new(
        Date::from_ymd(2021, 1, 1).unwrap(),
        Dc::Act365Leap,
        vec![(end, 0.84)],
    )
    .unwrap();
    assert!(reversed.relative_discount(a, end).is_ok());
    assert!(
        reversed
            .log_discount_change(a.add_days(3), a.add_days(4))
            .is_err()
    );
    let o = DatedEquityOption {
        valuation: a,
        maturity: end,
        exercise: American { from: a },
        model: Escrowed,
        ..opt(&[])
    };
    let market = DatedEquityMarket {
        risk_free: valid.clone(),
        carry: valid,
        variance: EquityVarianceCurve::new(a, Dc::Act365Fixed, vec![(end, 0.01)]).unwrap(),
    };
    let cfg = grid(121, 60);
    assert!(price_dated_equity(&market, &o, &cfg).is_ok()); // Negative rates are admissible.
    for m in [
        DatedEquityMarket {
            risk_free: reversed.clone(),
            ..market.clone()
        },
        DatedEquityMarket {
            carry: reversed,
            ..market
        },
    ] {
        assert!(matches!(
            price_dated_equity(&m, &o, &cfg),
            Err(ql_pde::PdeError::InvalidParameters(_))
        ));
        assert!(matches!(
            ql_pde::FdBsProcessSpec::from_dated_market(&m, a, end),
            Err(ql_pde::PdeError::InvalidParameters(_))
        ));
    }
}
