use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_exotics::{
    DiscreteDividend, FiniteCapTimerOptionSpec, PassportOptionSpec, TimerOptionSpec,
    price_capped_timer_option_quadrature, price_european_discrete_dividends_bv,
    price_passport_option, price_timer_option_heston_mc_ad, try_price_timer_option_analytic,
};
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

fn close(x: f64, expected: f64, tol: f64) {
    assert!(
        (x - expected).abs() <= tol * expected.abs(),
        "{x:e} vs {expected:e}"
    );
}

fn heston<T: Real>(sigma_v: T) -> HestonParams<T> {
    HestonParams {
        v0: T::from_f64(0.04),
        theta: T::from_f64(0.04),
        kappa: T::from_f64(1.5),
        sigma_v,
        rho: T::zero(),
    }
}

fn capped<T: Real>(t_max: T) -> FiniteCapTimerOptionSpec<T> {
    FiniteCapTimerOptionSpec {
        spot: T::from_f64(100.),
        strike: T::from_f64(100.),
        rate: T::from_f64(0.03),
        div_yield: T::from_f64(0.01),
        variance_budget: T::from_f64(0.04),
        t_max,
        is_call: true,
    }
}

fn timer<T: Real>(variance_budget: T) -> TimerOptionSpec<T> {
    let c = capped(T::one());
    TimerOptionSpec {
        spot: c.spot,
        strike: c.strike,
        rate: c.rate,
        div_yield: c.div_yield,
        variance_budget,
        is_call: true,
    }
}

#[test]
fn timer_observes_the_requested_clock_in_both_value_and_risk() {
    // At constant variance the exact hitting time is B/v. Li and Mercurio (18).
    for (b, rate, v) in [
        (1e-14, 1e12, 0.04),
        (1e-20, 0.03, 0.04),
        (1e-200, 0.03, 0.04),
        (1e-20, 0.03, 1e-20),
    ] {
        let s = TimerOptionSpec { rate, ..timer(b) };
        let h = HestonParams {
            v0: v,
            theta: v,
            ..heston(0.)
        };
        let r = try_price_timer_option_analytic(&s, &h).unwrap();
        assert_eq!(r.variance_budget, b);
        close(r.effective_expiry, b / v, 1e-14);
        close(
            r.npv,
            black_scholes_price(100., 100., v.sqrt(), b / v, rate, 0.01, true),
            1e-13,
        );
    }
    let h = HestonParams {
        theta: 1e18,
        kappa: 1e-20,
        ..heston(0.)
    };
    let t = try_price_timer_option_analytic(&timer(0.04), &h)
        .unwrap()
        .effective_expiry;
    // At this scale the deterministic clock is .04 t + .005 t².
    close(t, 24f64.sqrt() - 4., 1e-14);
    let b = Dual2::<1>::variable(1e-20, 0);
    let v = try_price_timer_option_analytic(&timer(b), &heston(Dual2::zero())).unwrap();
    close(v.effective_expiry.d1[0], 25., 1e-14);
    assert_eq!(v.effective_expiry.d2[0][0], 0.);
}

#[test]
fn deterministic_capped_timer_uses_the_integrated_variance_at_the_earlier_date() {
    // Li and Mercurio (59) with nonzero carry, payment at the stopping time.
    for (v0, theta) in [(0.04, 0.04), (0.01, 0.09)] {
        let h = HestonParams {
            v0,
            theta,
            ..heston(0.)
        };
        let hit = try_price_timer_option_analytic(&timer(0.04), &h)
            .unwrap()
            .effective_expiry;
        for cap in [1e-14, 0.1, 0.9, 1., 2., 100.] {
            let time = hit.min(cap);
            let budget = theta * time - (v0 - theta) * (-1.5 * time).exp_m1() / 1.5;
            for is_call in [true, false] {
                let s = FiniteCapTimerOptionSpec {
                    is_call,
                    ..capped(cap)
                };
                let v = price_capped_timer_option_quadrature(&s, &h);
                close(v.effective_expiry, time, 2e-14);
                close(v.variance_budget, budget, 2e-14);
                let black = black_scholes_price(
                    100.,
                    100.,
                    (budget / time).sqrt(),
                    time,
                    0.03,
                    0.01,
                    is_call,
                );
                close(v.npv, black, 1e-13);
            }
        }
    }
}

#[test]
fn inverse_gaussian_clock_matches_direct_time_integration_and_survival() {
    // Independent 44-digit quadrature over years, with the remaining mass
    // paid at the cap. d E[min(tau,C)] / dC = P(tau>C).
    for (sigma, cap, hit, t, pv) in [
        (
            0.25,
            0.9,
            0.5943811534082036,
            0.6700189970857794,
            8.37797414490596,
        ),
        (
            0.25,
            2.,
            0.8991004374807757,
            0.9065547784055988,
            8.751233843454655,
        ),
        (
            1.,
            1.,
            0.8283405944606784,
            0.3433188110786432,
            8.259428075615371,
        ),
        (
            1.,
            100.,
            0.999974921165813,
            0.999554964762416,
            8.852730990216661,
        ),
        (
            0.01,
            1.,
            0.5066471925886843,
            0.9867056148226314,
            8.815603985238972,
        ),
    ] {
        let h = heston(Dual::<1>::from_f64(sigma));
        let v = price_capped_timer_option_quadrature(&capped(Dual::new(cap, 0)), &h);
        close(v.effective_expiry.val, t, 1e-12);
        assert!((v.effective_expiry.d[0] - (1. - hit)).abs() < 3e-13);
        close(v.npv.val, pv, 2e-10);
    }
    let h = heston(0.25);
    let mut previous = 0.;
    for cap in [0.1, 0.9, 1., 1.1, 2., 5., 10., 100., 1e6] {
        let t = price_capped_timer_option_quadrature(&capped(cap), &h).effective_expiry;
        assert!(t >= previous && t <= cap.min(1.));
        previous = t;
    }
}

#[test]
fn timer_mc_uses_the_last_fractional_step_and_actual_payoff() {
    let h = heston(0.);
    let rng = ql_math::PhiloxRng::new(42);
    for b in [0.04, 1e-14, 1e-20] {
        let s = TimerOptionSpec {
            rate: 0.,
            div_yield: 0.,
            ..timer(b)
        };
        let result = price_timer_option_heston_mc_ad(&s, &h, 16, 5, 42);
        // The simulation horizon is 2.5 * B / v, so exercise falls
        // 40 percent through the seventh interval. Correlation is zero.
        let step_var = b * (2.5 / 16.);
        let expected = (0..5)
            .map(|p| {
                let z = |k| rng.normal4(p / 2, k)[1] * if p % 2 == 0 { 1. } else { -1. };
                let shock = (0..6).map(z).sum::<f64>() + 0.4f64.sqrt() * z(6);
                100. * (step_var.sqrt() * shock - 0.5 * b).exp_m1().max(0.)
            })
            .sum::<f64>()
            / 5.;
        close(result.effective_expiry, b / 0.04, 2e-14);
        close(result.npv, expected, 2e-13);
    }
}

#[test]
fn affine_events_reinvest_earlier_cash_until_expiry_and_keep_tie_order() {
    let cash = DiscreteDividend {
        time: 0.25,
        cash: 10.,
        proportional: 0.,
    };
    let prop = DiscreteDividend {
        time: 0.75,
        cash: 0.,
        proportional: 0.2,
    };
    let parity = |ds: &[_]| {
        let price =
            |call| price_european_discrete_dividends_bv(100., 85., 0.2, 0.03, 0.05, 1., ds, call);
        price(true) - price(false)
    };
    // X_ex = (1-p) X_cum - D. The 10-unit payment precedes the 20% event.
    let stock = 100. * (-0.05f64).exp();
    let deduction = 10. * (-0.03f64 * 0.25 - 0.05 * 0.75).exp();
    let strike = 85. * (-0.03f64).exp();
    for events in [
        [cash, prop],
        [prop, cash],
        [cash, DiscreteDividend { time: 0.25, ..prop }],
    ] {
        close(parity(&events), (stock - deduction) * 0.8 - strike, 2e-14);
    }
    close(
        parity(&[DiscreteDividend {
            proportional: 0.2,
            ..cash
        }]),
        stock * 0.8 - deduction - strike,
        2e-14,
    );
    let d = DiscreteDividend {
        time: 1e-20,
        ..cash
    };
    assert_eq!(
        price_european_discrete_dividends_bv(100., 89., 0., 0., 0., d.time, &[d], true),
        1.
    );
}

fn passport<T: Real>(account: T, vol: T) -> PassportOptionSpec<T> {
    PassportOptionSpec {
        spot: T::one(),
        initial_account: account,
        vol,
        expiry: T::one(),
        n_steps: 64,
        rate: T::zero(),
        div_yield: T::zero(),
        account_rate: T::zero(),
        cost_of_carry_rate: T::zero(),
    }
}

#[test]
fn passport_one_share_limits_and_nonzero_initial_cash() {
    // Nagayama §5, positions in [-1,1], zero financing and zero carry.
    // Independent quadrature of the reflected Brownian maximum law.
    for (vol, account, expected) in [
        (0.2, 0., 0.08492137039750045),
        (0.2, 0.1, 0.1453220995602328),
        (0.7, -1.25, 0.07222122324396162),
        (2., 0., 1.4246602166562292),
        (10., 0., 25.499999980656705),
        (1e-20, 0., 1e-20 / std::f64::consts::TAU.sqrt()),
    ] {
        let mut s = passport(account, vol);
        let price = price_passport_option(&s);
        close(price, expected, 5e-14);
        if account == 0. {
            assert!(price >= black_scholes_price(1., 1., vol, 1., 0., 0., true));
        }
        // Under the stock numeraire the account/stock ratio remains
        // driftless for a=r-q and carry=q. The prepaid stock is e^(-qT).
        s.rate = 0.05;
        s.div_yield = 0.02;
        s.account_rate = s.rate - s.div_yield;
        s.cost_of_carry_rate = s.div_yield;
        close(
            price_passport_option(&s),
            (-0.02f64).exp() * expected,
            5e-14,
        );
    }
    let _guard = TapeScope::guard();
    let a = TapeScope::with_active(|tx| tx.input(0.));
    let out = price_passport_option(&passport(a, ql_ad::TapeVar::from_f64(0.2)));
    close(TapeScope::gradient_from(out).gradient(a), 0.5, 1e-13);
}

#[test]
fn deterministic_passport_funds_the_account_and_takes_the_better_position() {
    for carry in [0.03, -0.01] {
        let s = PassportOptionSpec {
            spot: 100.,
            rate: 0.03,
            div_yield: 0.01,
            account_rate: 0.04,
            cost_of_carry_rate: carry,
            ..passport(-0.5, 0.)
        };
        // +/- one share earns |carry-q| S_t and cash compounds at 4%.
        let expected = 0.01f64.exp() * (-0.5 + 2. * (-(-0.02f64).exp_m1() / 0.02));
        close(price_passport_option(&s), expected, 2e-14);
        for n_steps in [8, 16, 32, 64] {
            let almost = PassportOptionSpec {
                n_steps,
                vol: 1e-10,
                ..s
            };
            close(price_passport_option(&almost), expected, 5e-14);
        }
    }
}

#[test]
fn broad_clock_resolves_both_short_and_long_times() {
    // At mean one and cap one the truncated mean tends to
    // 4 φ(0) / c, where c is the relative standard deviation.
    let very_broad = price_capped_timer_option_quadrature(&capped(1.), &heston(1e20));
    close(
        very_broad.effective_expiry,
        4. * 0.3e-20 / std::f64::consts::TAU.sqrt(),
        1e-13,
    );
    // Direct quadrature in log years using the uncapped density.
    let v = price_capped_timer_option_quadrature(&capped(100.), &heston(100.));
    close(v.npv, 7.988749941027667, 2e-10);
}

#[test]
fn inverse_gaussian_cap_risk_agrees_with_reverse_and_difference_quotients() {
    let v = Dual2::<2>::variable;
    let y = price_capped_timer_option_quadrature(&capped(v(0.9, 1)), &heston(v(0.25, 0))).npv;
    let guard = TapeScope::guard_with_hessian();
    let [sig, t] = TapeScope::with_active(|tx| [tx.input(0.25), tx.input(0.9)]);
    let out = price_capped_timer_option_quadrature(&capped(t), &heston(sig)).npv;
    let mut tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&out, &[sig, t]);
    let f = |x, t| price_capped_timer_option_quadrature(&capped(t), &heston(x)).npv;
    let dx = 1e-4;
    for (i, (a, b)) in [(dx, 0.), (0., dx)].into_iter().enumerate() {
        let d = |scale| f(0.25 + scale * a, 0.9 + scale * b);
        let first = (d(-2.) - 8. * d(-1.) + 8. * d(1.) - d(2.)) / (12. * dx);
        let second = (d(1.) - 2. * d(0.) + d(-1.)) / (dx * dx);
        close(g[i], y.d1[i], 2e-12);
        close(h[i][i], y.d2[i][i], 2e-12);
        close(g[i], first, 1e-8);
        close(h[i][i], second, 5e-6);
    }
    close(h[0][1], y.d2[1][0], 1e-12);
    tape.clear();
}

#[test]
fn variance_clock_adjustment_is_fixed_budget_time_curvature() {
    use ql_exotics::{
        BouzoubaaTimerOptionVarianceClockSpec, evaluate_bouzoubaa_timer_option_variance_clock,
    };
    let mut spec = BouzoubaaTimerOptionVarianceClockSpec {
        spot_price: 100.,
        strike_price: 100.,
        risk_free_rate: 0.,
        target_budget_vol: 1e-10,
        nominal_horizon_years: 1.,
        market_implied_vol: 1e-10,
        expected_realized_vol: 1e-10,
        vol_of_vol_xi: 0.,
    };
    let v = evaluate_bouzoubaa_timer_option_variance_clock(&spec);
    close(v.variance_budget_bv, 1e-20, 1e-14);
    close(v.expected_stopping_time_years, 1., 1e-14);
    close(
        v.zero_rate_dds_timer_call,
        1e-8 / std::f64::consts::TAU.sqrt(),
        1e-14,
    );
    close(
        v.vanilla_market_implied_call,
        v.zero_rate_dds_timer_call,
        1e-14,
    );
    spec.target_budget_vol = 0.16;
    spec.expected_realized_vol = 0.2;
    spec.market_implied_vol = 0.22;
    spec.risk_free_rate = 0.02;
    spec.vol_of_vol_xi = 0.003;
    for k in [100., 50.] {
        spec.strike_price = k;
        let v = evaluate_bouzoubaa_timer_option_variance_clock(&spec);
        let price = |t: f64| black_scholes_price(100., k, 0.16 / t.sqrt(), t, 0.02, 0., true);
        let t = v.expected_stopping_time_years;
        let h = 2e-2;
        let d2 = (-price(t + 2. * h) + 16. * price(t + h) - 30. * price(t) + 16. * price(t - h)
            - price(t - 2. * h))
            / (12. * h * h);
        close(
            v.stopping_time_rate_convexity_adj,
            0.5 * d2 * v.stopping_time_variance,
            5e-8,
        );
        assert_eq!(
            v.stopping_time_rate_convexity_adj.is_sign_negative(),
            k == 50.
        );
        close(
            v.timer_call_fair_value,
            price(t) + v.stopping_time_rate_convexity_adj,
            1e-14,
        );
    }
}

#[test]
fn timer_step_clock_tracks_the_integral_even_with_fast_mean_reversion() {
    // At zero vol-of-vol, CIR accumulates θt+(v0−θ)(1−exp(−κt))/κ.
    for (initial, target, speed) in [
        (0.01, 0.08, 4.),
        (0.2, 0.01, 8.),
        (0.2, 0.01, 80.),
        (0., 0.04, 1.5),
    ] {
        let h = HestonParams {
            v0: initial,
            theta: target,
            kappa: speed,
            ..heston(0.)
        };
        let mut last = 0.;
        for budget in [0.001, 0.04, 0.2] {
            for steps in [8, 16, 128] {
                let p = price_timer_option_heston_mc_ad(&timer(budget), &h, steps, 5, 45);
                let t = p.effective_expiry;
                assert!(t >= last - 1e-12 && t.is_finite());
                close(
                    target * t - (initial - target) * (-speed * t).exp_m1() / speed,
                    budget,
                    1e-12,
                );
                last = t;
            }
        }
    }
}

#[test]
fn zero_budget_and_an_unreachable_clock_have_distinct_settlements() {
    use ql_exotics::price_timer_option_analytic;
    let h = HestonParams {
        v0: 0.04,
        theta: 0.,
        kappa: 2.,
        ..heston(0.)
    };
    let now = TimerOptionSpec {
        spot: 110.,
        ..timer(0.)
    };
    // No stochastic variance, and the total possible integral is .02.
    for value in [
        price_timer_option_analytic(&now, &h),
        price_timer_option_heston_mc_ad(&now, &h, 8, 2, 1),
    ] {
        assert_eq!(value.effective_expiry, 0.);
        assert_eq!(value.npv, 10.);
    }
    assert!(try_price_timer_option_analytic(&now, &h).is_err());
    for budget in [0.02, 0.04] {
        let s = TimerOptionSpec {
            variance_budget: budget,
            ..now
        };
        for value in [
            price_timer_option_analytic(&s, &h),
            price_timer_option_heston_mc_ad(&s, &h, 8, 2, 1),
        ] {
            assert_eq!(value.effective_expiry, f64::INFINITY);
            assert_eq!(value.npv, 0.);
        }
        let cap = FiniteCapTimerOptionSpec {
            spot: 110.,
            variance_budget: budget,
            ..capped(1.)
        };
        let cut = price_capped_timer_option_quadrature(&cap, &h);
        assert_eq!(cut.effective_expiry, 1.);
        close(cut.variance_budget, -0.02 * (-2_f64).exp_m1(), 1e-14);
        assert!(cut.npv > 10.);
    }
    let reachable = TimerOptionSpec {
        variance_budget: 0.01,
        ..now
    };
    let value = price_timer_option_analytic(&reachable, &h);
    close(value.effective_expiry, 0.5 * 2_f64.ln(), 1e-14);
}

#[test]
fn timer_paths_differentiate_the_conditional_clock_on_smooth_branches() {
    fn value<T: Real>(sigma: T) -> (T, T) {
        let h = HestonParams {
            v0: T::from_f64(0.2),
            theta: T::from_f64(0.01),
            kappa: T::from_f64(8.),
            ..heston(sigma)
        };
        let p = price_timer_option_heston_mc_ad(&timer(T::from_f64(0.04)), &h, 16, 5, 21);
        (p.npv, p.effective_expiry)
    }
    for sigma in [0., 0.015] {
        let (p, t) = value(Dual::<1>::new(sigma, 0));
        let h = 1e-7;
        let (u, v) = value(sigma + h);
        let (a, b) = value(sigma);
        let (l, r) = value(sigma - h);
        close(p.val, a, 1e-13);
        close(t.val, b, 1e-13);
        assert!((p.d[0] - (u - l) / (2. * h)).abs() < 1e-5);
        assert!((t.d[0] - (v - r) / (2. * h)).abs() < 1e-6);
    }
}

#[test]
fn stochastic_clock_matches_independent_scalar_steps_and_odd_path_order() {
    // Scalar reference with direct exponential means, bisection and
    // one path at a time. Include a high vol-of-vol case with open paths.
    let rng = ql_math::PhiloxRng::new(72);
    for sigma in [0.2, 0.9] {
        let h = HestonParams {
            rho: -0.6,
            ..heston(sigma)
        };
        let s = timer(0.04);
        let actual = price_timer_option_heston_mc_ad(&s, &h, 16, 11, 72);
        let dt = 2.5 / 16.;
        let mut price = 0.;
        let mut time = 0.;
        let mut unhit = 0;
        for path in 0..11 {
            let sign = if path % 2 == 0 { 1. } else { -1. };
            let (mut spot, mut v, mut iv, mut tau) = (100_f64, 0.04_f64, 0., 0.);
            let mut closed = false;
            for step in 0..16 {
                let z = rng.normal4(path / 2, step);
                let integral = |t: f64| 0.04 * t + (v - 0.04) * (1. - (-1.5 * t).exp()) / 1.5;
                let hit = iv + integral(dt) >= 0.04;
                let mut upper = dt;
                if hit {
                    let mut lower = 0.;
                    for _ in 0..64 {
                        let mid = (upper + lower) * 0.5;
                        if iv + integral(mid) < 0.04 {
                            lower = mid;
                        } else {
                            upper = mid;
                        }
                    }
                }
                let a = integral(upper);
                spot *=
                    (0.02 * upper - 0.5 * a + a.sqrt() * sign * (-0.6 * z[0] + 0.8 * z[1])).exp();
                tau += upper;
                if hit {
                    closed = true;
                    break;
                }
                iv += a;
                let d = (-1.5 * dt).exp();
                let var = (1. - d) / 1.5 * (v * d + 0.02 * (1. - d));
                v = (0.04 + (v - 0.04) * d + sigma * var.sqrt() * sign * z[0]).max(0.);
            }
            if !closed {
                unhit += 1;
            }
            time += tau;
            price += (spot - 100.).max(0.) * (-0.03 * tau).exp();
        }
        close(actual.npv, price / 11., 2e-13);
        close(actual.effective_expiry, time / 11., 2e-13);
        if sigma > 0.5 {
            assert!(unhit > 0);
        }
    }
}

#[test]
fn reverse_timer_clock_agrees_with_forward_lanes_after_pairing() {
    let value = |k: Dual<1>| {
        let h = HestonParams {
            kappa: k,
            ..heston(Dual::from_value(0.22))
        };
        let p = price_timer_option_heston_mc_ad(&timer(Dual::from_value(0.04)), &h, 24, 7, 17);
        p.npv + p.effective_expiry
    };
    let expected = value(Dual::new(1.5, 0));
    let guard = TapeScope::guard();
    let k = TapeScope::with_active(|t| t.input(1.5));
    let h = HestonParams {
        kappa: k,
        ..heston(ql_ad::TapeVar::from_f64(0.22))
    };
    let p = price_timer_option_heston_mc_ad(&timer(ql_ad::TapeVar::from_f64(0.04)), &h, 24, 7, 17);
    let out = p.npv + p.effective_expiry;
    close(out.val(), expected.val, 1e-13);
    close(
        guard.stop().unwrap().gradient_from(out).gradient(k),
        expected.d[0],
        1e-11,
    );
}
