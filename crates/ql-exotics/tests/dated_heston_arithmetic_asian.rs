use ql_exotics::{
    ArithmeticAsianMonteCarlo, DatedArithmeticHestonAsian, DatedForwardStartError,
    HestonEquityMarket,
};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, OptionType};
use ql_models::{ForwardStartIntegration, HestonParams};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn d(h: i32) -> Date {
    Date::from_ymd(2026, 1, 9).unwrap().add_days(h)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("X", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn fix(x: &[(i32, f64)]) -> EquityFixings {
    EquityFixings::try_new(&index(), x.iter().map(|(h, s)| (d(*h), *s)).collect()).unwrap()
}
fn trade(days: &[i32], k: f64, n: f64, ty: OptionType) -> DatedArithmeticHestonAsian {
    DatedArithmeticHestonAsian::new(
        index(),
        days.iter().copied().map(d).collect(),
        d(370),
        d(383),
        k,
        n,
        ty,
    )
    .unwrap()
}
fn curve(ds: [f64; 5]) -> EquityDiscountCurve {
    EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        [43, 142, 291, 370, 383]
            .into_iter()
            .zip(ds)
            .map(|(h, x)| (d(h), x))
            .collect(),
    )
    .unwrap()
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
fn no_paths() -> ArithmeticAsianMonteCarlo {
    ArithmeticAsianMonteCarlo {
        steps_per_interval: 0,
        pairs: 0,
        seed: 0,
        use_geometric_control: false,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.16e} != {y:.16e} tol {t:.2e}");
}

#[test]
fn heston_asian_settlement_uses_the_funding_clock_after_exercise() {
    use ql_exotics::DatedGeometricHestonAsian;
    use ql_time::Thirty360Convention;

    let exercise = d(21); // Jan 30
    let pay = d(22); // Jan 31 has the same 30E/360 time.
    let funding = EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        vec![(exercise, 0.997), (pay, 0.9969)],
    )
    .unwrap();
    let m = HestonEquityMarket {
        spot: 100.,
        params: p(),
        model_clock: &DayCounter::Thirty360(Thirty360Convention::European),
        funding: &funding,
        dividends: &funding,
    };
    let sim = ArithmeticAsianMonteCarlo {
        steps_per_interval: 4,
        pairs: 128,
        seed: 56,
        use_geometric_control: true,
    };
    let past = fix(&[(-2, 96.)]);
    for dates in [vec![d(9)], vec![d(-2), d(9), d(16), exercise]] {
        for floating in [false, true] {
            let arithmetic = if floating {
                DatedArithmeticHestonAsian::new_average_strike
            } else {
                DatedArithmeticHestonAsian::new
            };
            let geometric = if floating {
                DatedGeometricHestonAsian::new_average_strike
            } else {
                DatedGeometricHestonAsian::new
            };
            let k = if floating { 1. } else { 100. };
            let at = |payment| {
                let a = arithmetic(
                    index(),
                    dates.clone(),
                    exercise,
                    payment,
                    k,
                    2.,
                    OptionType::Call,
                )
                .unwrap()
                .price(d(0), &m, &past, true, sim, Default::default())
                .unwrap();
                let g = geometric(
                    index(),
                    dates.clone(),
                    exercise,
                    payment,
                    k,
                    2.,
                    OptionType::Call,
                )
                .unwrap()
                .price(d(0), &m, &past, true, Default::default())
                .unwrap();
                (a, g)
            };
            let (a, g) = at(exercise);
            let (b, h) = at(pay);
            let df = 0.9969 / 0.997;
            close(b.price, a.price * df, 2e-11);
            close(h.price, g.price * df, 2e-11);
            close(b.standard_error, a.standard_error * df, 1e-13);
            assert!(a.price > 0. && g.price > 0.);
            assert_eq!(h.expected_average, g.expected_average);
        }
    }
}

#[test]
fn seasoned_matched_adjusted_control_and_pair_standard_errors() {
    let df = curve([0.992, 0.997, 0.981, 0.956, 0.953]);
    let dq = curve([0.987, 0.986, 0.991, 0.992, 0.991]);
    let m = HestonEquityMarket {
        spot: 99.,
        params: p(),
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
    };
    let past = fix(&[(-60, 89.), (-30, 103.)]);
    for (side, raw, se0, cv, se) in [
        (
            OptionType::Call,
            1.261776723139,
            0.009912417071,
            1.264951647753,
            0.000574292337,
        ),
        (
            OptionType::Put,
            3.246688985537,
            0.016434299454,
            3.264283604309,
            0.001557858258,
        ),
    ] {
        let opt = trade(&[-60, -30, 0, 43, 142, 291], 100., 1., side);
        for (use_cv, want, stderr) in [(false, raw, se0), (true, cv, se)] {
            let sim = ArithmeticAsianMonteCarlo {
                steps_per_interval: 32,
                pairs: 16384,
                seed: 733,
                use_geometric_control: use_cv,
            };
            let v = opt
                .price(
                    d(0),
                    &m,
                    &past,
                    true,
                    sim,
                    ForwardStartIntegration::default(),
                )
                .unwrap();
            close(v.price, want, 1e-10);
            close(v.standard_error, stderr, 1e-11);
            assert_eq!(v.pairs, 16384);
            assert_eq!(v.evaluations > 0, use_cv);
        }
    }
}

#[test]
fn one_remaining_date_uses_vanilla_even_if_repeated_or_past_products_differ() {
    let df = curve([0.992, 0.997, 0.981, 0.956, 0.953]);
    let dq = curve([0.987, 0.986, 0.991, 0.992, 0.991]);
    let m = HestonEquityMarket {
        spot: 99.,
        params: p(),
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
    };
    for (side, correct) in [
        (OptionType::Call, 0.42650241868718686),
        (OptionType::Put, 3.632482358506644),
    ] {
        for past in [
            fix(&[(-60, 89.), (-30, 103.)]),
            fix(&[(-60, 95.), (-30, 97.)]),
        ] {
            // The one remaining observation gives one-third of a K=108 vanilla.
            // Repeating every contractual weight leaves this trade unchanged.
            for days in [&[-60, -30, 142][..], &[-60, -60, -30, -30, 142, 142][..]] {
                let v = trade(days, 100., 1., side)
                    .price(
                        d(0),
                        &m,
                        &past,
                        true,
                        no_paths(),
                        ForwardStartIntegration::default(),
                    )
                    .unwrap();
                close(v.price, correct, 3e-9);
                assert_eq!(v.pairs, 0);
                assert_eq!(v.standard_error, 0.);
            }
        }
    }
}

#[test]
fn multiplicities_and_known_cash_do_not_require_a_simulation() {
    let df = curve([0.992, 0.997, 0.981, 0.956, 0.953]);
    let dq = curve([0.83, 1.08, 1.03, 1., 1.]);
    let p = HestonParams {
        v0: 0.,
        theta: 0.,
        ..p()
    };
    let m = HestonEquityMarket {
        spot: 99.,
        params: p,
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
    };
    let h = fix(&[]);
    let sim = no_paths();
    let cfg = ForwardStartIntegration::default();
    let schedule = [43, 43, 43, 43, 142, 291];
    let call = trade(&schedule, 1., 1., OptionType::Call)
        .price(d(0), &m, &h, true, sim, cfg)
        .unwrap();
    close(call.price, 85.21683503589837, 2e-13);
    assert_eq!(call.pairs, 0);
    // Known 550 already exceeds six times K=80. No live market or path needed for the put.
    let opt = trade(&[-60, -30, 43, 142, 230, 291], 80., 1., OptionType::Put);
    let known = fix(&[(-60, 300.), (-30, 250.)]);
    let no_market = HestonEquityMarket {
        spot: f64::NAN,
        ..m
    };
    let v = opt.price(d(0), &no_market, &known, true, sim, cfg).unwrap();
    assert_eq!(
        (v.price, v.standard_error, v.evaluations, v.pairs),
        (0., 0., 0, 0)
    );
    assert!(matches!(
        opt.price(d(0), &no_market, &h, true, sim, cfg),
        Err(ql_exotics::ArithmeticAsianError::Trade(
            DatedForwardStartError::MissingFixing(_)
        ))
    ));
    assert_eq!(
        opt.price(d(383), &no_market, &h, false, sim, cfg)
            .unwrap()
            .price,
        0.
    );
}

#[test]
fn current_print_and_centered_arithmetic_surplus_survive_a_round_to_strike() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: 100.,
        params: HestonParams {
            v0: 0.,
            theta: 0.,
            ..p()
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &flat,
        dividends: &flat,
    };
    let high = 100_f64.next_up();
    let h = fix(&[(0, high)]);
    let t = trade(&[0, 43], 100., 1e16, OptionType::Call);
    let want = 0.5 * (high - 100.) * 1e16;
    let v = t
        .price(
            d(0),
            &m,
            &h,
            true,
            no_paths(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    assert_eq!(v.price, want);
    let paid = fix(&[(0, high), (43, 100.)]);
    assert_eq!(
        t.price(
            d(383),
            &m,
            &paid,
            true,
            no_paths(),
            ForwardStartIntegration::default()
        )
        .unwrap()
        .price,
        want
    );
    assert_eq!(
        t.price(
            d(0),
            &m,
            &fix(&[]),
            true,
            no_paths(),
            ForwardStartIntegration::default()
        )
        .unwrap()
        .price,
        0.
    );
}

#[test]
fn log_carry_below_a_discount_ulp_survives_fixed_and_floating_strikes() {
    use ql_exotics::DatedGeometricHestonAsian;
    let flat = curve([1.; 5]);
    let empty = fix(&[]);
    let cfg = ForwardStartIntegration::default();
    let n = 1e18;
    for (r, side) in [(1e-20, OptionType::Call), (-1e-16, OptionType::Put)] {
        let df = EquityDiscountCurve::from_log_discounts(
            d(0),
            DayCounter::Act365Fixed,
            vec![(d(365), -r), (d(383), -r)],
        )
        .unwrap();
        let m = HestonEquityMarket {
            spot: 100.,
            params: HestonParams {
                v0: 0.,
                theta: 0.,
                ..p()
            },
            model_clock: &DayCounter::Act365Fixed,
            funding: &df,
            dividends: &flat,
        };
        let fixed = trade(&[365], m.spot, n, side);
        let geometric =
            DatedGeometricHestonAsian::new(index(), vec![d(365)], d(370), d(383), m.spot, n, side)
                .unwrap();
        let arithmetic = |x: &DatedArithmeticHestonAsian| {
            x.price(d(0), &m, &empty, true, no_paths(), cfg)
                .unwrap()
                .price
        };
        let geom =
            |x: &DatedGeometricHestonAsian| x.price(d(0), &m, &empty, true, cfg).unwrap().price;
        let want = |fraction: f64| m.spot * n * (-r * fraction).exp_m1().abs();
        for price in [arithmetic(&fixed), geom(&geometric)] {
            close(price / want(1.), 1., 1e-14);
        }
        for day in [0, 73] {
            let a = DatedArithmeticHestonAsian::new_average_strike(
                index(),
                vec![d(day)],
                d(370),
                d(383),
                1.,
                n,
                side,
            )
            .unwrap();
            let g = DatedGeometricHestonAsian::new_average_strike(
                index(),
                vec![d(day)],
                d(370),
                d(383),
                1.,
                n,
                side,
            )
            .unwrap();
            for price in [arithmetic(&a), geom(&g)] {
                close(price / want(1. - day as f64 / 365.), 1., 1e-14);
            }
        }
    }
}

#[test]
fn deterministic_forward_at_strike_does_not_accrue_a_log_roundtrip_gain() {
    // At the single fixing, P=1/2, Q=1 and S0=100: the forward is exactly
    // K=200, regardless of the lag to the cash payment.
    let df = curve([0.5; 5]);
    let dq = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: 100.,
        params: HestonParams {
            v0: 0.,
            theta: 0.,
            ..p()
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
    };
    for side in [OptionType::Call, OptionType::Put] {
        let opt = trade(&[43], 200., 1e16, side);
        assert_eq!(
            opt.price(
                d(0),
                &m,
                &fix(&[]),
                false,
                no_paths(),
                ForwardStartIntegration::default()
            )
            .unwrap()
            .price,
            0.
        );
    }
    let tiny = HestonEquityMarket {
        params: HestonParams {
            v0: 1e-32,
            theta: 1e-32,
            sigma_v: 0.,
            ..p()
        },
        ..m
    };
    let atm = trade(&[43], 200., 1e16, OptionType::Call)
        .price(
            d(0),
            &tiny,
            &fix(&[]),
            false,
            no_paths(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    let expected =
        (100.0 * 1e16) * (1e-16 * (43. / 365.0_f64).sqrt() / std::f64::consts::TAU.sqrt());
    close(atm.price, expected, 3e-13);
}

#[test]
fn raw_pair_error_scales_with_notional_even_when_its_square_is_unrepresentable() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: 100.,
        params: p(),
        model_clock: &DayCounter::Act365Fixed,
        funding: &flat,
        dividends: &flat,
    };
    let hist = fix(&[]);
    let sim = ArithmeticAsianMonteCarlo {
        steps_per_interval: 4,
        pairs: 256,
        seed: 87,
        use_geometric_control: false,
    };
    let quote = |n| {
        trade(&[43, 142, 291], 100., n, OptionType::Call).price(
            d(0),
            &m,
            &hist,
            true,
            sim,
            ForwardStartIntegration::default(),
        )
    };
    let base = quote(1.).unwrap();
    assert!(base.standard_error > 0.);
    for n in [1e-200, 1e200] {
        let v = quote(n).unwrap();
        close(v.price / n, base.price, 1e-13);
        close(v.standard_error / n, base.standard_error, 1e-14);
    }
}

#[test]
fn scrambled_nets_match_direct_factor_paths_and_between_scramble_uncertainty() {
    use ql_exotics::ArithmeticAsianRqmc;
    use ql_mc::{
        BridgeOrdering, BridgeUnits, BrownianSequence, QuantLibBurleySobol, SobolBrownianGenerator,
        SobolFamily,
    };
    let df = curve([0.992, 0.997, 0.981, 0.956, 0.953]);
    let dq = curve([0.987, 0.986, 0.991, 0.992, 0.991]);
    let vol = 0.24_f64;
    let m = HestonEquityMarket {
        spot: 99.,
        params: HestonParams {
            v0: vol * vol,
            theta: vol * vol,
            sigma_v: 0.,
            ..p()
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
    };
    let h = fix(&[(-60, 96.2)]);
    let t = [43. / 365., 142. / 365., 291. / 365.];
    let forward: [f64; 3] = [
        99. * 0.987 / 0.992,
        99. * 0.986 / 0.997,
        99. * 0.991 / 0.981,
    ];
    let times = [t[0], t[0], t[1], t[2]];
    let k_eff = (5. * 100. - 96.2) / 4.;
    let mu = (0..4)
        .map(|i| forward[[0, 0, 1, 2][i]].ln() - 0.5 * vol * vol * times[i])
        .sum::<f64>()
        / 4.;
    let var = vol
        * vol
        * times
            .iter()
            .map(|&x| times.iter().map(|&y| x.min(y)).sum::<f64>())
            .sum::<f64>()
        / 16.;
    let mean = (mu + 0.5 * var).exp();
    let geo = ql_vol::black76_undiscounted(mean, k_eff, var.sqrt(), 1., true) * 0.953 * 4. / 5.;
    let opt = trade(&[-60, 43, 43, 142, 291], 100., 1., OptionType::Call);
    let ends = [
        0.5 * t[0],
        t[0],
        0.5 * (t[0] + t[1]),
        t[1],
        0.5 * (t[1] + t[2]),
        t[2],
    ];
    let family = SobolFamily::JoeKuoD6;
    for bridge in [
        None,
        Some(BridgeOrdering::Factors),
        Some(BridgeOrdering::Steps),
        Some(BridgeOrdering::Diagonal),
    ] {
        let simulation = ArithmeticAsianRqmc {
            steps_per_interval: 2,
            points_per_scramble: 16,
            scrambles: 5,
            scramble_seed: 717,
            direction_seed: 0,
            family,
            bridge,
            use_geometric_control: true,
        };
        let val = opt
            .price_rqmc(
                d(0),
                &m,
                &h,
                true,
                simulation,
                ForwardStartIntegration::default(),
            )
            .unwrap();
        let same = opt
            .price_rqmc(
                d(0),
                &m,
                &h,
                true,
                simulation,
                ForwardStartIntegration::default(),
            )
            .unwrap();
        assert_eq!(val, same);
        assert_eq!((val.scrambles, val.points_per_scramble), (5, 16));
        let mut group_means = Vec::new();
        for seed in 717..722 {
            let mut plain = QuantLibBurleySobol::try_with_family(12, family, 0, seed).unwrap();
            let mut bridged = bridge.map(|o| {
                SobolBrownianGenerator::try_new(
                    2,
                    ends.to_vec(),
                    o,
                    BridgeUnits::Normalized,
                    BrownianSequence::Burley {
                        family,
                        direction_seed: 0,
                        scramble_seed: seed,
                    },
                )
                .unwrap()
            });
            let mut z = [0.; 12];
            let mut sum = 0.;
            for _ in 0..16 {
                let normals = if let Some(b) = &mut bridged {
                    b.next_path().unwrap()
                } else {
                    plain.next_normal_point(&mut z).unwrap();
                    &z
                };
                let (mut brown, mut before) = (0., 0.);
                let mut levels = [0.; 3];
                for (j, time) in ends.into_iter().enumerate() {
                    brown += (time - before).sqrt() * normals[2 * j];
                    before = time;
                    if j % 2 == 1 {
                        levels[j / 2] =
                            forward[j / 2] * (vol * brown - 0.5 * vol * vol * time).exp();
                    }
                }
                let a = (96.2 + 2. * levels[0] + levels[1] + levels[2]) / 5.;
                let g = ((2. * levels[0].ln() + levels[1].ln() + levels[2].ln()) / 4.).exp();
                sum += 0.953 * ((a - 100.).max(0.) - 0.8 * (g - k_eff).max(0.));
            }
            group_means.push(geo + sum / 16.);
        }
        let avg = group_means.iter().sum::<f64>() / 5.;
        let se = (group_means.iter().map(|x| (x - avg).powi(2)).sum::<f64>() / (5. * 4.)).sqrt();
        close(val.price, avg, 3e-13);
        close(val.standard_error, se, 3e-13);
    }
}

#[test]
fn randomized_asian_budgets_are_validated_only_for_live_sampling() {
    use ql_exotics::ArithmeticAsianRqmc;
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: 99.,
        params: p(),
        model_clock: &DayCounter::Act365Fixed,
        funding: &flat,
        dividends: &flat,
    };
    let base = ArithmeticAsianRqmc {
        steps_per_interval: 2,
        points_per_scramble: 16,
        scrambles: 2,
        scramble_seed: 17,
        direction_seed: 0,
        family: ql_mc::SobolFamily::JoeKuoD6,
        bridge: None,
        use_geometric_control: false,
    };
    let book = fix(&[]);
    let opt = trade(&[43, 142], 100., 1., OptionType::Call);
    for invalid in [
        ArithmeticAsianRqmc {
            points_per_scramble: 3,
            ..base
        },
        ArithmeticAsianRqmc {
            scrambles: 1,
            ..base
        },
        ArithmeticAsianRqmc {
            scramble_seed: 0,
            ..base
        },
        ArithmeticAsianRqmc {
            scramble_seed: u32::MAX,
            ..base
        },
        ArithmeticAsianRqmc {
            steps_per_interval: 10_000,
            ..base
        },
    ] {
        assert!(
            opt.price_rqmc(
                d(0),
                &m,
                &book,
                false,
                invalid,
                ForwardStartIntegration::default()
            )
            .is_err()
        );
        let expired = opt
            .price_rqmc(
                d(383),
                &m,
                &book,
                false,
                invalid,
                ForwardStartIntegration::default(),
            )
            .unwrap();
        assert_eq!(
            (
                expired.price,
                expired.standard_error,
                expired.scrambles,
                expired.points_per_scramble
            ),
            (0., 0., 0, 0)
        );
    }
}

#[test]
fn observed_arithmetic_fixings_net_against_the_total_strike() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: f64::NAN,
        params: p(),
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let history = fix(&[(-1, 2.), (0, 1e-20)]);
    let deal = trade(&[-1, 0], 1., 1., OptionType::Call);
    let price = deal
        .price(
            d(0),
            &m,
            &history,
            true,
            no_paths(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    assert_eq!(price.price, 5e-21);
    assert_eq!(price.pairs, 0);
}

#[test]
fn large_arithmetic_contract_scales_after_the_control_and_pair_moments() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: 100.,
        params: HestonParams {
            sigma_v: 0.,
            v0: 0.01,
            theta: 0.01,
            ..p()
        },
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let history = fix(&[]);
    for control in [true, false] {
        let sim = ArithmeticAsianMonteCarlo {
            steps_per_interval: 2,
            pairs: 11,
            seed: 3,
            use_geometric_control: control,
        };
        let price = |n| {
            trade(&[43, 142], 100., n, OptionType::Call)
                .price(
                    d(0),
                    &m,
                    &history,
                    true,
                    sim,
                    ForwardStartIntegration::default(),
                )
                .unwrap()
        };
        let reference = price(1.);
        let big = price(1e307);
        close(big.price / 1e307, reference.price, 1e-12);
        close(big.standard_error / 1e307, reference.standard_error, 1e-12);
        assert!(big.standard_error > 0.);
    }
}
