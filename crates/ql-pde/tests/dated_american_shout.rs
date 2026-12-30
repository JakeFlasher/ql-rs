use ql_pde::{
    DatedEquityMarket, DatedEquityOption, EquityDiscountCurve, EquityDividendModel, EquityExercise,
    EquitySpotSide::{self, Cum, Ex},
    EquityVarianceCurve, HhwFdConfig,
    ShoutState::{Available, Locked},
    ShoutWindow, price_dated_equity_shout, price_windowed_equity_shout as price,
};
use ql_time::{Date, DayCounter::Act360};
fn d(n: i32) -> Date {
    Date(0).add_days(n)
}
fn discount(data: &[(i32, f64)]) -> EquityDiscountCurve {
    EquityDiscountCurve::from_log_discounts(
        d(0),
        Act360,
        data.iter().map(|&(i, x)| (d(i), x)).collect(),
    )
    .unwrap()
}
fn market(r: &[(i32, f64)], q: &[(i32, f64)], v: &[(i32, f64)]) -> DatedEquityMarket {
    DatedEquityMarket {
        risk_free: discount(r),
        carry: discount(q),
        variance: EquityVarianceCurve::new(
            d(0),
            Act360,
            v.iter().map(|&(i, x)| (d(i), x)).collect(),
        )
        .unwrap(),
    }
}
fn opt<'a>(from: i32, k: f64, call: bool, cash: &'a [(Date, f64)]) -> DatedEquityOption<'a> {
    DatedEquityOption {
        valuation: d(0),
        maturity: d(360),
        spot: 100.,
        strike: k,
        is_call: call,
        dividends: cash,
        exercise: EquityExercise::American { from: d(from) },
        model: EquityDividendModel::Escrowed,
        today: Cum,
        maturity_cash: Ex,
    }
}
fn window(end: i32, start: EquitySpotSide, close: EquitySpotSide) -> ShoutWindow {
    ShoutWindow {
        through: d(end),
        opening_side: start,
        closing_side: close,
    }
}
fn cfg(nx: usize, nt: usize) -> HhwFdConfig {
    HhwFdConfig {
        nx,
        nt,
        damping_steps: 2,
        ..Default::default()
    }
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:e} != {b:e} (tol {e:e})");
}
#[test]
fn no_variance_window_maximizes_at_an_interior_carry_extremum() {
    // S/spot peaks at exp(.032) at day 144. Both endpoints are out of
    // the money; the floor is paid on day 360, not at the shout date.
    let f = [(360, -0.08)];
    let q = [(144, 0.), (360, -0.08)];
    for (post, want) in [(0., 1.1555113763136246), (0.04, 7.22245697378371)] {
        let m = market(&f, &q, &[(288, 0.), (360, post)]);
        let o = opt(72, 102., true, &[]);
        let a = price(&m, &o, Available, window(288, Cum, Ex), &cfg(11, 1)).unwrap();
        close(a.price, want, 4e-14);
        assert_eq!((a.grid_nodes, a.time_steps), (0, 0));
    }
    // A prior stochastic interval does not make the deterministic window
    // time itself stochastic: conditional on the opening state, the same
    // extremum dominates. The second post-window variance remains optional.
    let m = market(&f, &q, &[(72, 0.03), (288, 0.03), (360, 0.091)]);
    let o = opt(72, 102., true, &[]);
    let a = price(&m, &o, Available, window(288, Cum, Ex), &cfg(81, 80)).unwrap();
    let ds = [d(144)];
    let ref_o = DatedEquityOption {
        exercise: EquityExercise::Bermudan(&ds),
        ..o
    };
    let b = price_dated_equity_shout(&m, &ref_o, Available, Ex, &cfg(81, 80)).unwrap();
    close(a.price, b.price, 3e-13);
    close(a.delta, b.delta, 3e-14);
    close(a.gamma, b.gamma, 3e-15);
}
#[test]
fn one_sided_windows_unused_history_and_recorded_floor() {
    let flat = [(360, 0.)];
    let m = market(&flat, &flat, &[(270, 0.), (360, 0.09)]);
    let cs = [(d(180), 25.)];
    // Before the positive cash ex-date S=100, after S=75. Variance starts
    // after the window, so the alternative locked cash/strike are explicit.
    let c = opt(180, 90., true, &cs);
    let g = cfg(81, 70);
    close(
        price(&m, &c, Available, window(270, Cum, Ex), &g)
            .unwrap()
            .price,
        12.322808897580865,
        1e-13,
    );
    close(
        price(&m, &c, Available, window(270, Ex, Ex), &g)
            .unwrap()
            .price,
        4.08042260086073,
        1e-13,
    );
    let p = opt(90, 90., false, &cs);
    close(
        price(&m, &p, Available, window(180, Cum, Cum), &g)
            .unwrap()
            .price,
        19.08042260086073,
        1e-13,
    );
    close(
        price(&m, &p, Available, window(180, Cum, Ex), &g)
            .unwrap()
            .price,
        23.94265385553638,
        1e-13,
    );
    let spent = DatedEquityOption {
        valuation: d(180),
        spot: 75.,
        today: Ex,
        ..c
    };
    close(
        price(&m, &spent, Available, window(180, Cum, Cum), &g)
            .unwrap()
            .price,
        4.08042260086073,
        1e-13,
    );
    let l = price(&m, &spent, Locked(0.), window(270, Cum, Ex), &g).unwrap();
    assert_eq!(
        l,
        price_dated_equity_shout(&m, &spent, Locked(0.), Ex, &g).unwrap()
    );
    assert!(price(&m, &c, Available, window(180, Ex, Cum), &g).is_err());
    assert!(price(&m, &c, Available, window(179, Cum, Cum), &g).is_err());
}
#[test]
fn stochastic_window_and_cash_match_a_separate_lcp_and_dated_lattice() {
    let m = market(
        &[(90, -0.010), (180, -0.0025), (270, -0.0225), (360, -0.025)],
        &[
            (90, -0.00375),
            (180, -0.015),
            (270, -0.00875),
            (360, -0.0175),
        ],
        &[(90, 0.0225), (180, 0.0325), (270, 0.0725), (360, 0.09)],
    );
    let cs = [(d(180), 27.)];
    let g = cfg(401, 360);
    // Calendar-time, uniform log-grid policy iteration and a separate 13,824-
    // step variance lattice. A full fixed-27 source residual-ATM call is 18.52.
    for (from, through, side, close_side, call, want) in [
        (0, 360, Cum, Cum, true, 12.56461),
        (180, 270, Cum, Ex, true, 11.21325),
        (180, 270, Ex, Ex, true, 4.38971),
        (90, 180, Cum, Cum, false, 35.52460),
        (90, 180, Cum, Ex, false, 41.44604),
    ] {
        let a = price(
            &m,
            &opt(from, if call { 90. } else { 108. }, call, &cs),
            Available,
            window(through, side, close_side),
            &g,
        )
        .unwrap();
        close(a.price, want, 0.004);
        assert!(a.grid_nodes > 0 && a.time_steps >= g.nt && a.gamma.is_finite());
    }
}
#[test]
fn true_continuous_brownian_limit_survives_sub_ulp_stock_moves() {
    let std = 1e-20;
    let flat = [(360, 0.)];
    let m = market(&flat, &flat, &[(360, std * std)]);
    let g = cfg(321, 260);
    let c = opt(0, 100., true, &[]);
    let win = window(360, Ex, Ex);
    // Continuous stopping; boundary b=0.72860010848 in the Brownian limit.
    // F(0), F'(0), F''(0) from its early-exercise-premium integral equation.
    let p = price(&m, &c, Available, win, &g).unwrap();
    close(p.price / (100. * std), 0.5202168817026515, 2e-4);
    close(p.delta, 0.6519951723081183, 2e-4);
    close(p.gamma * 100. * std, 0.5202168817026515, 4e-4);
    let std = 1e-4;
    let m = market(&flat, &flat, &[(360, std * std)]);
    let read = |z: f64| {
        let s = 100. * (z * std).exp();
        let v = price(&m, &DatedEquityOption { spot: s, ..c }, Available, win, &g).unwrap();
        let lock = s - 100. + s * ql_math::erf(std * 0.5 * std::f64::consts::FRAC_1_SQRT_2);
        (v.price - lock) / (100. * std)
    };
    assert!(read(0.65) > 0.001);
    close(read(0.80), 0., 3e-10);
}
#[test]
fn remote_exercise_preserves_two_realizable_opportunities() {
    let s = 1e32;
    let flat = [(360, 0.)];
    let m = market(&flat, &flat, &[(90, 0.06), (270, 0.16), (360, 0.160001)]);
    let cs = [
        (d(90), 1.9400000000000758e30),
        (d(300), 9.795999999999993e31),
    ];
    let o = DatedEquityOption {
        spot: s,
        ..opt(0, 1.0068000000000004e32, true, &cs)
    };
    let win = window(270, Cum, Cum);
    // Through the close, the lock-only martingale payoff is optimally stopped
    // just before a cash drop or at the close (conditional Jensen). True
    // terminal-floor PV adds at most the terminal vanilla, here <3e−38.
    let p = price(&m, &o, Available, win, &cfg(481, 440)).unwrap();
    close(p.price / 1.9824307811955625e12, 1., 0.004);
    assert!(p.price > 1.10 * 1.784121513209359e12);
}

#[test]
fn large_common_intrinsic_does_not_manufacture_delta_or_gamma() {
    let flat = [(360, 0.)];
    let g = cfg(241, 220);
    let win = window(270, Ex, Ex);
    for sd in [1e-10, 1e-20] {
        let m = market(&flat, &flat, &[(360, sd * sd)]);
        for (s, k, call) in [(1e16, 5e15, true), (5e15, 1e16, false)] {
            for opening in [0, 90] {
                let o = DatedEquityOption {
                    spot: s,
                    ..opt(opening, k, call, &[])
                };
                let v = price(&m, &o, Available, win, &g).unwrap();
                // Signed lock plus proportional ATM option. At a known deep
                // ITM state the strict variance-decay test proves exercise;
                // when opening is still random the omitted opposite tail
                // and its tilted spot-score bounds are below one subnormal.
                let extra = ql_math::erf(
                    sd * (1. - opening as f64 / 360.).sqrt()
                        * 0.5
                        * std::f64::consts::FRAC_1_SQRT_2,
                );
                close(v.price, (s - k).abs() + s * extra, 1.);
                close(v.delta, (if call { 1. } else { -1. }) + extra, 2.3e-16);
                assert_eq!(v.gamma, 0.);
            }
        }
    }
}

#[test]
fn rare_put_does_not_lose_small_negative_delta_after_positive_carry() {
    let v = [(270, 0.16), (360, 0.160001)];
    let m = market(&[(270, 0.), (360, 0.01_f64.ln())], &[(360, 0.)], &v);
    let o = DatedEquityOption {
        spot: 1e32,
        ..opt(0, 1e32 / 8., false, &[])
    };
    let p = price(&m, &o, Available, window(270, Cum, Ex), &cfg(321, 260)).unwrap();
    // Constant carry through the close, then 100x growth before the payoff.
    // The true price is between the at-close Black lock and that plus 4.5e−34.
    close(p.price / 2.5110706035272233e21, 1., 0.005);
    close(p.delta / (-3.3580743167206525e-10), 1., 0.005);
    close(p.gamma / 4.678_539_845_104_475e-41, 1., 0.005);
}

#[test]
fn zero_strike_put_and_ultra_deep_otm_certified_zero_vs_representable_unresolved_scale() {
    let m = market(
        &[(90, -0.011), (270, -0.037), (360, -0.053)],
        &[(90, -0.004), (270, -0.013), (360, -0.019)],
        &[(90, 0.01), (270, 0.03), (360, 0.04)],
    );
    let g = cfg(81, 60);
    let win = window(360, Cum, Ex);

    // 1. Nonpositive-strike put with nontrivial piecewise carry has zero value without 1-ulp drift.
    let zero_put = opt(0, 0., false, &[]);
    let zp = price(&m, &zero_put, Available, win, &g).unwrap();
    assert_eq!((zp.price, zp.delta, zp.gamma), (0., 0., 0.));
    assert_eq!((zp.theta, zp.grid_nodes, zp.time_steps), (None, 0, 0));

    // Cum-settled dividend >= strike with p(t) >= 1 (r <= q) also yields a worthless put everywhere.
    let m_neg_carry = market(
        &[(90, -0.004), (270, -0.013), (360, -0.019)],
        &[(90, -0.011), (270, -0.037), (360, -0.053)],
        &[(90, 0.01), (270, 0.03), (360, 0.04)],
    );
    let divs = [(d(360), 20.)];
    let cum_put = DatedEquityOption {
        maturity_cash: Cum,
        ..opt(0, 20., false, &divs)
    };
    let cp = price(&m_neg_carry, &cum_put, Available, window(360, Cum, Cum), &g).unwrap();
    assert_eq!((cp.price, cp.delta, cp.gamma), (0., 0., 0.));

    // 2. Ultra-deep-OTM (< 1e-350) call and put provably round price, delta, and gamma to 0.0.
    let deep_call = opt(0, 100. * 9.0_f64.exp(), true, &[]);
    let dc = price(&m, &deep_call, Available, win, &g).unwrap();
    assert_eq!((dc.price, dc.delta, dc.gamma), (0., 0., 0.));
    assert_eq!((dc.theta, dc.grid_nodes, dc.time_steps), (None, 0, 0));

    let deep_put = opt(0, 100. * (-9.0_f64).exp(), false, &[]);
    let dp = price(&m, &deep_put, Available, win, &g).unwrap();
    assert_eq!((dp.price, dp.delta, dp.gamma), (0., 0., 0.));
    assert_eq!((dp.theta, dp.grid_nodes, dp.time_steps), (None, 0, 0));

    // 3. A book whose upper bound is representably nonzero (>= 0.5 * f64::from_bits(1))
    //    while `lower` underflows binary64 still rejects with unresolved scale.
    let flat = [(360, 0.)];
    let m_flat = market(&flat, &flat, &[(360, 0.04)]);
    let unresolved = DatedEquityOption {
        spot: 1e25,
        ..opt(0, 1e25 * 8.0_f64.exp(), true, &[])
    };
    assert!(matches!(
        price(&m_flat, &unresolved, Available, win, &g),
        Err(ql_pde::PdeError::SolverFailed(msg)) if msg == "unresolved American shout scale"
    ));
}

#[test]
fn terminal_cum_dividend_can_leave_an_affine_american_lock() {
    // The 80 common cash survives at expiry. With no intervening
    // carry, any lock pays 70 plus max(X_lock, X_T). The ATM time
    // value is greatest at opening, and X is a martingale.
    let flat = [(360, 0.)];
    let cash = [(d(360), 80.)];
    let dates = [d(90), d(180)];
    for variance in [0.04_f64, 500.] {
        let market = market(&flat, &flat, &[(360, variance)]);
        let option = DatedEquityOption {
            maturity_cash: Cum,
            ..opt(90, 10., true, &cash)
        };
        let slope = 2. * ql_math::norm_cdf((0.75 * variance).sqrt() * 0.5);
        let g = cfg(201, 180);
        for v in [
            price(&market, &option, Available, window(180, Cum, Cum), &g),
            price_dated_equity_shout(
                &market,
                &DatedEquityOption {
                    exercise: EquityExercise::Bermudan(&dates),
                    ..option
                },
                Available,
                Cum,
                &g,
            ),
        ] {
            let v = v.unwrap();
            close(v.price, 70. + 20. * slope, 1e-10);
            close(v.delta, slope, 1e-11);
            close(v.gamma, 0., 1e-10);
        }
    }
}

#[test]
fn wide_american_call_stays_between_bermudan_and_optional_sampling_bound() {
    let flat = [(360, 0.)];
    let market = market(&flat, &flat, &[(360, 50.)]);
    let option = opt(90, 100., true, &[]);
    let v = price(
        &market,
        &option,
        Available,
        window(180, Cum, Cum),
        &cfg(401, 360),
    )
    .unwrap();
    // The endpoint-only Bermudan is attainable. The stock at the stop
    // and at maturity each has expectation 100.
    assert!(v.price >= 198.15964057 && v.price <= 200.);
    assert!((0. ..=2.).contains(&v.delta) && v.gamma >= 0.);
}

#[test]
fn a_strictly_itm_opening_keeps_its_affine_spot_risk() {
    // The correction to the opening signed claim is bounded by the
    // opposite intrinsic at the close, over 16 standard deviations away.
    let flat = [(360, 0.)];
    let market = market(&flat, &flat, &[(360, 0.04)]);
    let extra = ql_math::erf((0.03_f64 / 8.).sqrt());
    for (strike, is_call, sign) in [(0.1, true, 1.), (10., false, -1.)] {
        let option = DatedEquityOption {
            spot: 1.,
            ..opt(90, strike, is_call, &[])
        };
        let v = price(
            &market,
            &option,
            Available,
            window(180, Ex, Ex),
            &cfg(201, 180),
        )
        .unwrap();
        close(v.price, (1. - strike).abs() + extra, 1e-12);
        close(v.delta, sign + extra, 1e-11);
        close(v.gamma, 0., 1e-10);
    }
}
