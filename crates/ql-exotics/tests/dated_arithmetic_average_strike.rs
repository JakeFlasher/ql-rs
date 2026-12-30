use ql_exotics::{
    ArithmeticAsianError, ArithmeticAsianMonteCarlo, ArithmeticAsianRqmc,
    DatedArithmeticHestonAsian, DatedForwardStartError, HestonEquityMarket,
};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, OptionType};
use ql_mc::{HestonQeStep, MonteCarloMoments, PhiloxRng, QuantLibBurleySobol, SobolFamily};
use ql_models::{ForwardStartIntegration, GeometricHestonAverageStrike, HestonParams};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn d(h: i32) -> Date {
    Date::from_ymd(2026, 1, 9).unwrap().add_days(h)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("A", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn fix(x: &[(i32, f64)]) -> EquityFixings {
    EquityFixings::try_new(&index(), x.iter().map(|(h, s)| (d(*h), *s)).collect()).unwrap()
}
fn curve(x: [f64; 4]) -> EquityDiscountCurve {
    EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        [40, 125, 210, 223]
            .into_iter()
            .zip(x)
            .map(|(h, p)| (d(h), p))
            .collect(),
    )
    .unwrap()
}
fn trade(days: &[i32], k: f64, n: f64, side: OptionType) -> DatedArithmeticHestonAsian {
    DatedArithmeticHestonAsian::new_average_strike(
        index(),
        days.iter().copied().map(d).collect(),
        d(210),
        d(223),
        k,
        n,
        side,
    )
    .unwrap()
}
fn heston() -> HestonParams<f64> {
    HestonParams {
        v0: 0.057,
        kappa: 1.75,
        theta: 0.051,
        sigma_v: 0.53,
        rho: -0.72,
    }
}
fn skip() -> ArithmeticAsianMonteCarlo {
    ArithmeticAsianMonteCarlo {
        steps_per_interval: 0,
        pairs: 0,
        seed: 0,
        use_geometric_control: false,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.17e} vs {y:.17e}, tol {t:e}");
}

#[test]
fn observed_terminal_is_not_last_fixing_and_payment_is_not_terminal() {
    let df = curve([0.993, 0.983, 0.97, 0.958]);
    let dq = curve([1.; 4]);
    let m = HestonEquityMarket {
        spot: 911.,
        params: heston(),
        funding: &df,
        dividends: &dq,
        model_clock: &DayCounter::Act365Fixed,
    };
    let o = trade(&[40, 125, 125], 1.2, 2., OptionType::Call);
    let known = fix(&[(40, 70.), (125, 100.)]);
    assert!(
        matches!(o.price(d(215),&m,&known,true,skip(),ForwardStartIntegration::default()),
        Err(ArithmeticAsianError::Trade(DatedForwardStartError::MissingFixing(x))) if x==d(210))
    );
    let fixed = fix(&[(40, 70.), (125, 100.), (210, 119.)]);
    let value = o
        .price(
            d(215),
            &m,
            &fixed,
            true,
            skip(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    close(
        value.price,
        2. * df.relative_discount(d(215), d(223)).unwrap() * (119. - 1.2 * 90.),
        5e-14,
    );
    assert_eq!(value.pairs, 0);
    assert_eq!(
        o.price(
            d(223),
            &m,
            &known,
            false,
            skip(),
            ForwardStartIntegration::default()
        )
        .unwrap()
        .price,
        0.
    );
}

#[test]
fn affine_supports_keep_sub_ulp_coefficient_and_known_residual_without_sampling() {
    let df = curve([1.; 4]);
    let flat = HestonEquityMarket {
        spot: 100.,
        params: HestonParams {
            v0: 0.,
            theta: 0.,
            ..heston()
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &df,
    };
    let k = 4. / 3.;
    let cash = |days: &[i32], k: f64, past: &[(i32, f64)], side| {
        trade(days, k, 1e16, side)
            .price(
                d(0),
                &flat,
                &fix(past),
                true,
                skip(),
                ForwardStartIntegration::default(),
            )
            .unwrap()
    };
    let value = cash(&[-3, 210, 210, 210], k, &[(-3, 1e-16)], OptionType::Call);
    let want = ((-k).mul_add(3., 4.) * 100. - k * 1e-16) * 0.25 * 1e16;
    close(value.price, want, 2e-14);
    assert!(value.price > 50.);
    assert_eq!(value.pairs, 0);
    let high = 100_f64.next_up();
    assert_eq!(
        cash(&[-3, 210], 1., &[(-3, high)], OptionType::Put).price,
        0.5 * (high - 100.) * 1e16
    );
    let live = HestonEquityMarket {
        spot: 100.,
        params: heston(),
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &df,
    };
    // For one future pre-expiry and one at expiration, k=2, put is exactly S_early.
    let p = trade(&[40, 210], 2., 3., OptionType::Put)
        .price(
            d(0),
            &live,
            &fix(&[]),
            false,
            skip(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    close(p.price, 300., 1e-12);
    assert_eq!(p.pairs, 0);
    assert_eq!(p.evaluations, 0);
    let c = trade(&[-3, 210], 2., 1., OptionType::Call)
        .price(
            d(0),
            &live,
            &fix(&[]),
            false,
            skip(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    assert_eq!(c.price, 0.);
    // The known amount needs no live stock or variance when a=0.
    let unused = HestonEquityMarket {
        spot: f64::NAN,
        ..live
    };
    let fixed = trade(&[-3, 210], 2., 2., OptionType::Put)
        .price(
            d(0),
            &unused,
            &fix(&[(-3, 83.)]),
            false,
            skip(),
            ForwardStartIntegration::default(),
        )
        .unwrap();
    assert_eq!(fixed.price, 166.);
}

#[test]
fn known_arithmetic_average_and_single_future_date_are_vanilla_or_exchange() {
    let p = curve([0.994, 0.987, 0.974, 0.97]);
    let q = curve([1.001, 0.995, 0.99, 0.98]);
    let market = HestonEquityMarket {
        spot: 100.,
        params: HestonParams {
            sigma_v: 0.,
            theta: 0.04,
            v0: 0.04,
            ..heston()
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &p,
        dividends: &q,
    };
    let ft = 100. * 0.99 / 0.974;
    let k = 1.03_f64;
    for side in [OptionType::Call, OptionType::Put] {
        for (dates, history, coef, strike, dt) in [
            (
                vec![-10, -2],
                vec![(-10, 80.), (-2, 120.)],
                1.,
                k * 100.,
                210. / 365.,
            ),
            (
                vec![-10, 210, 210],
                vec![(-10, 80.)],
                (-k).mul_add(2., 3.) / 3.,
                k * 80. / 3.,
                210. / 365.,
            ),
            (
                vec![40, 40],
                vec![],
                1.,
                k * 100. * 1.001 / 0.994,
                170. / 365.,
            ),
        ] {
            let got = trade(&dates, k, 2.7, side)
                .price(
                    d(0),
                    &market,
                    &fix(&history),
                    true,
                    skip(),
                    ForwardStartIntegration::default(),
                )
                .unwrap();
            let want =
                2.7 * ql_vol::black76_price(coef * ft, strike, 0.2, dt, 0.97, side.is_call());
            close(got.price, want, 1e-10);
            assert_eq!(got.pairs, 0);
        }
    }
}

#[test]
fn matched_seasoned_joint_paths_from_terminal_absent_schedule() {
    let df = [0.99, 0.983, 0.976, 0.964];
    let dq = [1.007, 0.984, 0.998, 0.997];
    let (p, q) = (curve(df), curve(dq));
    let m = HestonEquityMarket {
        spot: 97.,
        params: heston(),
        model_clock: &DayCounter::Act365Fixed,
        funding: &p,
        dividends: &q,
    };
    let total = 5.;
    let k = 1.02_f64;
    let notional = 1.7;
    let history = fix(&[(-44, 65.), (-17, 139.)]);
    let dates = [-44, -17, 40, 40, 125];
    let times = [40. / 365., 125. / 365., 210. / 365.];
    let mut carry = [0.0_f64; 3];
    for i in 0..3 {
        carry[i] = (dq[i] / df[i]).ln();
    }
    let steps = 8;
    let mut before = 0.;
    let qe = times.map(|end| {
        let a = HestonQeStep::new(&m.params, (end - before) / steps as f64, 0.).unwrap();
        before = end;
        a
    });
    let direct = |side: OptionType, z: &[[f64; 2]], sign: f64| {
        let (mut v, mut log) = (m.params.v0, 97_f64.ln());
        let mut spot = [0.; 3];
        let mut off = 0;
        for i in 0..3 {
            for _ in 0..steps {
                let (inc, next) = qe[i]
                    .advance(v, sign * z[off][0], sign * z[off][1])
                    .unwrap();
                v = next;
                log += inc;
                off += 1;
            }
            spot[i] = (log + carry[i]).exp();
        }
        let a = (65. + 139. + 2. * spot[0] + spot[1]) / total;
        let g = ((65_f64.ln() + 139_f64.ln() + 2. * spot[0].ln() + spot[1].ln()) / total).exp();
        let sg = if side.is_call() { 1. } else { -1. };
        (
            notional * df[3] * (sg * (-k).mul_add(a, spot[2])).max(0.),
            notional * df[3] * (sg * (-k).mul_add(g, spot[2])).max(0.),
        )
    };
    let (mut parity, mut parity_se) = (0., 0.);
    let integration = ForwardStartIntegration::default();
    for side in [OptionType::Call, OptionType::Put] {
        let opt = trade(&dates, k, notional, side);
        let analytic = notional
            * GeometricHestonAverageStrike {
                spot: 97.,
                multiplier: k,
                terminal_log_carry: carry[2],
                expiry_time: times[2],
                payment_time: 223. / 365.,
                discount_expiry: df[2],
                discount_payment: df[3],
                observed_count: 2,
                observed_log_sum: 65f64.ln() + 139f64.ln(),
                fixing_times: &[times[0], times[0], times[1]],
                fixing_log_carries: &[carry[0], carry[0], carry[1]],
            }
            .price(&m.params, side.is_call(), integration)
            .unwrap()
            .price;
        let mut stats = [MonteCarloMoments::default(); 2];
        let mut z = vec![[0.; 2]; 3 * steps];
        let rng = PhiloxRng::new(73);
        for j in 0..1024 {
            for (h, a) in z.iter_mut().enumerate() {
                let v = rng.normal4(j, h as u32);
                *a = [v[0], v[1]];
            }
            let (p, q) = direct(side, &z, 1.);
            let (u, v) = direct(side, &z, -1.);
            stats[0].push(0.5 * (p + u)).unwrap();
            stats[1].push(0.5 * ((p - q) + (u - v))).unwrap();
        }
        let family = SobolFamily::JoeKuoD7;
        let groups = 4u32;
        let count = 128u32;
        let mut nets = [MonteCarloMoments::default(); 2];
        for g in 0..groups {
            let mut genr =
                QuantLibBurleySobol::try_with_family(2 * z.len(), family, 17, 993 + g).unwrap();
            let mut flat = vec![0.; 2 * z.len()];
            let mut accum = [0.; 2];
            for _ in 0..count {
                genr.next_normal_point(&mut flat).unwrap();
                for (a, pair) in z.iter_mut().zip(flat.as_chunks::<2>().0) {
                    *a = *pair;
                }
                let (p, q) = direct(side, &z, 1.);
                accum[0] += p;
                accum[1] += p - q;
            }
            for j in 0..2 {
                nets[j].push(accum[j] / count as f64).unwrap();
            }
        }
        for cv in [false, true] {
            let got = opt
                .price(
                    d(0),
                    &m,
                    &history,
                    true,
                    ArithmeticAsianMonteCarlo {
                        steps_per_interval: steps,
                        pairs: 1024,
                        seed: 73,
                        use_geometric_control: cv,
                    },
                    integration,
                )
                .unwrap();
            let (v, se) = stats[usize::from(cv)].estimate().unwrap();
            let center = if cv { analytic } else { 0. };
            if !cv {
                parity += if side.is_call() {
                    got.price
                } else {
                    -got.price
                };
                parity_se += got.standard_error;
            }
            close(got.price, center + v, 3e-8);
            close(got.standard_error, se, 3e-13);
            assert_eq!(got.pairs, 1024);
            let got = opt
                .price_rqmc(
                    d(0),
                    &m,
                    &history,
                    true,
                    ArithmeticAsianRqmc {
                        steps_per_interval: steps,
                        points_per_scramble: count,
                        scrambles: groups,
                        scramble_seed: 993,
                        direction_seed: 17,
                        family,
                        bridge: None,
                        use_geometric_control: cv,
                    },
                    integration,
                )
                .unwrap();
            let (v, se) = nets[usize::from(cv)].estimate().unwrap();
            close(got.price, center + v, 3e-8);
            close(got.standard_error, se, 1e-12);
            assert_eq!(got.scrambles, groups);
        }
    }
    let avg = (65. + 139. + 2. * m.spot * carry[0].exp() + m.spot * carry[1].exp()) / total;
    let forward_payoff = df[3] * notional * (m.spot * carry[2].exp() - k * avg);
    close(parity, forward_payoff, 5. * parity_se);
}

#[test]
fn nearly_atm_arithmetic_cash_is_not_obtained_by_subtracting_two_huge_geometric_premiums() {
    let flat = curve([1.; 4]);
    let v0 = 1e-32;
    let m = HestonEquityMarket {
        spot: 1.,
        params: HestonParams {
            v0,
            kappa: 0.,
            theta: 0.,
            sigma_v: 0.,
            rho: 0.,
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &flat,
        dividends: &flat,
    };
    let k = 0.04_f64;
    let n = 1e17;
    let opt = trade(&[-3, 40, 125, 210], k, n, OptionType::Call);
    let times = [40. / 365., 125. / 365., 210. / 365.];
    let mut prev = 0.;
    let mut lm = 0.;
    let mut w = 0.75;
    let qe = times.map(|t| {
        let dt = t - prev;
        lm -= 0.5 * v0 * w * (1. - w) * dt;
        w -= 0.25;
        prev = t;
        HestonQeStep::new(&m.params, dt, 0.).unwrap()
    });
    // 1−k E[A] at zero noise is itself sub-ulp because .04 is a binary input.
    let origin = (-k).mul_add(25., 1.);
    let kg_mean = k * (97_f64.ln() / 4. + lm).exp();
    let mut stats = [MonteCarloMoments::default(); 2];
    let rng = PhiloxRng::new(58);
    for id in 0..128 {
        let mut pair = [0.; 2];
        for sign in [1., -1.] {
            let (mut v, mut log, mut total, mut logsum) = (v0, 0., 0., 0.);
            for (h, step) in qe.iter().enumerate() {
                let z = rng.normal4(id, h as u32);
                let (u, next) = step.advance(v, sign * z[0], sign * z[1]).unwrap();
                v = next;
                log += u;
                total += log.exp_m1();
                logsum += log;
            }
            let ar = (origin + log.exp_m1() - 0.25 * k * total).max(0.);
            pair[0] += 0.5 * n * ar;
            // P_put of the companion geometric exchange underflows to zero.
            pair[1] += 0.5 * n * (ar - log.exp_m1() + kg_mean * (logsum / 4. - lm).exp_m1());
        }
        for j in 0..2 {
            stats[j].push(pair[j]).unwrap();
        }
    }
    for cv in [false, true] {
        let got = opt
            .price(
                d(0),
                &m,
                &fix(&[(-3, 97.)]),
                true,
                ArithmeticAsianMonteCarlo {
                    steps_per_interval: 1,
                    pairs: 128,
                    seed: 58,
                    use_geometric_control: cv,
                },
                ForwardStartIntegration::default(),
            )
            .unwrap();
        let (w, se) = stats[usize::from(cv)].estimate().unwrap();
        close(got.price, w, 2e-13);
        close(got.standard_error, se, 2e-14);
    }
}

#[test]
fn single_future_observation_prices_the_heston_currency_forward_start() {
    use ql_exotics::DatedHestonForwardStart;
    use ql_models::ForwardStartUnits;
    let df = curve([0.985, 0.997, 0.966, 0.954]);
    let dq = curve([1.003, 0.986, 1.01, 0.998]);
    let m = HestonEquityMarket {
        spot: 99.,
        params: heston(),
        funding: &df,
        dividends: &dq,
        model_clock: &DayCounter::Act365Fixed,
    };
    for side in [OptionType::Call, OptionType::Put] {
        let opt = trade(&[40, 40, 40], 1.09, 2.1, side);
        let direct = DatedHestonForwardStart::new(
            index(),
            (d(40), d(210), d(223)),
            1.09,
            2.1,
            side,
            ForwardStartUnits::Currency,
        )
        .unwrap();
        let a = opt
            .price(
                d(0),
                &m,
                &fix(&[]),
                false,
                skip(),
                ForwardStartIntegration::default(),
            )
            .unwrap();
        let b = direct
            .price(
                d(0),
                &m,
                &fix(&[]),
                false,
                ForwardStartIntegration::default(),
            )
            .unwrap();
        close(a.price, b.price, 3e-8);
        assert_eq!(a.pairs, 0);
    }
}

#[test]
fn matches_compiled_cpp_terminal_qe_and_brownian_bridge_scrambled_means() {
    use ql_mc::BridgeOrdering;
    let term = |v: [f64; 5]| {
        EquityDiscountCurve::new(
            d(0),
            DayCounter::Act365Fixed,
            [43, 142, 291, 370, 383]
                .into_iter()
                .zip(v)
                .map(|(h, x)| (d(h), x))
                .collect(),
        )
        .unwrap()
    };
    let df = term([0.992, 0.997, 0.981, 0.956, 0.953]);
    let dq = term([0.987, 0.986, 0.991, 0.992, 0.991]);
    let m = HestonEquityMarket {
        spot: 99.,
        params: heston(),
        funding: &df,
        dividends: &dq,
        model_clock: &DayCounter::Act365Fixed,
    };
    // Direct C++ QuantLib (b6efb790) Burley2020SobolRsg/BrownianBridge/
    // HestonProcess::evolve. No average fixing on the terminal spot date.
    for (bridge, side, mean, se) in [
        (
            None,
            OptionType::Call,
            3.10758203923064,
            0.06968724909372566,
        ),
        (
            Some(BridgeOrdering::Factors),
            OptionType::Call,
            3.066750897537648,
            0.053086650824484896,
        ),
        (
            Some(BridgeOrdering::Steps),
            OptionType::Put,
            9.696649429986497,
            0.05737504382083486,
        ),
    ] {
        let o = DatedArithmeticHestonAsian::new_average_strike(
            index(),
            [-60, -30, 43, 43, 142, 291].into_iter().map(d).collect(),
            d(370),
            d(383),
            1.12,
            1.,
            side,
        )
        .unwrap();
        let got = o
            .price_rqmc(
                d(0),
                &m,
                &fix(&[(-60, 89.), (-30, 103.)]),
                true,
                ArithmeticAsianRqmc {
                    steps_per_interval: 4,
                    points_per_scramble: 256,
                    scrambles: 8,
                    scramble_seed: 813,
                    direction_seed: 31,
                    family: SobolFamily::JoeKuoD6,
                    bridge,
                    use_geometric_control: false,
                },
                ForwardStartIntegration::default(),
            )
            .unwrap();
        close(got.price, mean, 2e-8);
        close(got.standard_error, se, 2e-9);
    }
}

#[test]
fn zero_multiplier_put_never_needs_a_terminal_level() {
    let curve = curve([1.; 4]);
    let m = HestonEquityMarket {
        spot: f64::NAN,
        params: heston(),
        funding: &curve,
        dividends: &curve,
        model_clock: &DayCounter::Act365Fixed,
    };
    let history = fix(&[]);
    let p = trade(&[-40, 125], 0., 1., OptionType::Put);
    for asof in [0, 210, 215, 223] {
        let v = p
            .price(
                d(asof),
                &m,
                &history,
                true,
                skip(),
                ForwardStartIntegration::default(),
            )
            .unwrap();
        assert_eq!((v.price, v.pairs, v.evaluations), (0., 0, 0));
    }
}
