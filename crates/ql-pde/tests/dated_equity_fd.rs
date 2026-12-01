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
