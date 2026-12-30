use ql_ad::{Dual2, Real};
use ql_instruments::{BaroneAdesiWhaleyEngine as Baw, JuQuadraticEngine as Ju};
use ql_vol::black_scholes_price;

#[test]
fn zero_volatility_considers_both_endpoints_and_the_stationary_exercise_time() {
    use ql_instruments::{
        BjerksundStensland1993Engine as Bs93, BjerksundStensland2002Engine as Bs02,
    };
    type D = Dual2<2>;
    let c = D::from_value;
    for engine in [Baw::price::<D>, Ju::price, Bs93::price, Bs02::price] {
        let price = |s, k, r, q, t, call| {
            engine(
                D::variable(s, 0),
                D::variable(k, 1),
                c(r),
                c(q),
                c(0.),
                c(t),
                call,
            )
        };
        // At the optimum exp(-q t) = 3/4 and exp(-r t) = 9/16.
        let x = price(150., 100., 0.1, 0.05, 15., true);
        assert!((x.val - 56.25).abs() < 5e-14, "{x:?}");
        assert!((x.d1[0] - 0.75).abs() < 1e-14);
        assert!((x.d1[1] + 0.5625).abs() < 1e-14);
        assert!((x.d2[0][0] - 0.005).abs() < 1e-15);
        assert!((x.d2[0][1] + 0.0075).abs() < 1e-15);
        let dual = price(100., 150., 0.05, 0.1, 15., false);
        assert!((dual.val - x.val).abs() < 5e-14);
        assert!((dual.d1[0] - x.d1[1]).abs() < 1e-14);

        assert!((price(250., 100., -0.1, -0.05, 10., true).val - 156.25).abs() < 1e-13);
        assert_eq!(price(50., 100., 0.05, 0., 1., false).val, 50.);
        assert_eq!(price(50., 100., -0.01, -0.02, 0., false).val, 50.);
        assert!(
            (price(100., 100., 0.05, 0., 1., true).val + 100. * (-0.05f64).exp_m1()).abs() < 1e-14
        );
        assert_eq!(price(1e18, 1e18, 1e-18, 0., 1., true).val, 1.);
    }
}

#[test]
fn low_dividend_call_has_one_spot_independent_exercise_boundary() {
    let (strike, rate, vol, t) = (100_f64, 0.05_f64, 0.2_f64, 1_f64);
    for div in [0.001, 1e-14] {
        let star = Baw::critical_spot(100., strike, rate, div, vol, t, true);
        assert_eq!(
            star,
            Ju::critical_spot(300., strike, rate, div, vol, t, true)
        );
        // Here d1 and d2 exceed 20. The Gaussian tails in BAW Eq. (19)
        // are negligible, leaving a linear boundary equation.
        let n = 2. * (rate - div) / (vol * vol);
        let h = -(-rate * t).exp_m1();
        let q2 = (1. - n + ((n - 1.).powi(2) + 8. * rate / (vol * vol * h)).sqrt()) / 2.;
        let expected = strike * h / (-(-div * t).exp_m1() * (1. - 1. / q2));
        assert!((star / expected - 1.).abs() < 1e-12);
        if div == 0.001 {
            let euro = black_scholes_price(star, strike, vol, t, rate, div, true);
            let residual = star - strike - euro - star / q2 * (1. - (-div * t).exp());
            assert!(residual.abs() < 1e-10);
            assert_eq!(
                Baw::price(star, strike, rate, div, vol, t, true),
                star - strike
            );
        }
    }
}

fn price<T: Real>(spot: T, vol: T, call: bool, ju: bool) -> T {
    let engine = if ju { Ju::price::<T> } else { Baw::price::<T> };
    engine(
        spot,
        T::from_f64(100.),
        T::from_f64(0.05),
        T::from_f64(0.02),
        vol,
        T::one(),
        call,
    )
}

#[test]
fn nested_american_volatility_risk_matches_repriced_volga() {
    type J = ql_ad::Jet1<Dual2<1>>;
    for (call, ju) in [(true, false), (false, false), (true, true), (false, true)] {
        let sigma = 0.25;
        let value = price(
            J::from_f64(100.),
            J::variable(Dual2::variable(sigma, 0)),
            call,
            ju,
        );
        let volga = |v| {
            price(
                Dual2::<1>::from_value(100.),
                Dual2::variable(v, 0),
                call,
                ju,
            )
            .d2[0][0]
        };
        for h in [2e-5, 1e-5] {
            let fd = (volga(sigma + h) - volga(sigma - h)) / (2. * h);
            assert!(
                (value.dv.d2[0][0] - fd).abs() < 1e-6,
                "call={call} ju={ju} {value:?} vs {fd}"
            );
        }
    }
}

#[test]
fn american_gamma_and_volga_match_repriced_differences() {
    type D = Dual2<2>;
    for ju in [false, true] {
        for call in [false, true] {
            let p = |s, v| price(s, v, call, ju);
            let jet = price(D::variable(100., 0), D::variable(0.2, 1), call, ju);
            let base = p(100., 0.2);
            assert!((jet.val - base).abs() < 1e-10);
            if !ju {
                let reference = if call {
                    9.2275558025738
                } else {
                    6.672215293355792
                };
                assert!((base - reference).abs() < 1e-10);
            }
            for (i, h) in [(0, 0.05), (1, 0.001)] {
                let f = |z: f64| {
                    if i == 0 {
                        p(100. + z, 0.2)
                    } else {
                        p(100., 0.2 + z)
                    }
                };
                let fd = (-f(2. * h) + 16. * f(h) - 30. * base + 16. * f(-h) - f(-2. * h))
                    / (12. * h * h);
                assert!((jet.d2[i][i] - fd).abs() < 1e-6, "{jet:?} vs {fd}");
            }
        }
    }
}

#[test]
fn bjs2002_psi_uses_i1_barrier_for_call_and_put() {
    use ql_instruments::BjerksundStensland2002Engine as Bs02;
    let call = Bs02::price(110.0, 100.0, 0.10, 0.10, 0.35, 1.0, true);
    assert!((call - 18.75834).abs() < 1e-4, "call={call}");
    let put = Bs02::price(90.0, 100.0, 0.08, 0.04, 0.30, 0.5, false);
    assert!((put - 12.78717).abs() < 1e-4, "put={put}");
}

#[test]
fn negative_rate_american_engines_respect_no_arbitrage_duality_and_ad() {
    use ql_ad::Dual;
    use ql_instruments::{
        BjerksundStensland1993Engine as Bs93, BjerksundStensland2002Engine as Bs02,
    };

    // 1. European-only negative-rate puts (r <= 0 && r <= q): no NaN, no blow-up, S* == 0.
    for (r, q, expected_eu) in [(-0.02, 0.01, 9.60357), (-0.03, -0.01, 9.18757)] {
        let eu = black_scholes_price(100.0, 100.0, 0.20, 1.0, r, q, false);
        assert!((eu - expected_eu).abs() < 1e-4);
        assert_eq!(
            Baw::critical_spot(100.0, 100.0, r, q, 0.20, 1.0, false),
            0.0
        );
        for val in [
            Baw::price(100.0, 100.0, r, q, 0.20, 1.0, false),
            Ju::price(100.0, 100.0, r, q, 0.20, 1.0, false),
            Bs93::price(100.0, 100.0, r, q, 0.20, 1.0, false),
            Bs02::price(100.0, 100.0, r, q, 0.20, 1.0, false),
        ] {
            assert!((val - eu).abs() < 1e-12, "r={r}, q={q}: {val} != {eu}");
        }
        let d_baw = Baw::price(
            Dual::<1>::variable(100.0, 0),
            Dual::from_value(100.0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::from_value(0.20),
            Dual::from_value(1.0),
            false,
        );
        assert!(d_baw.all_lanes_finite());
    }

    // 2. Double-negative active early exercise (call r < q <= 0 & dual put q < r <= 0):
    // no sub-intrinsic arbitrage, close to 4000-step CRR, exact McDonald-Schroeder symmetry.
    let c_prices = [
        Baw::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
        Ju::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
        Bs93::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
        Bs02::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
    ];
    let c_dual_puts = [
        Baw::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
        Ju::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs93::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs02::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
    ];
    for (c, p) in c_prices.into_iter().zip(c_dual_puts) {
        assert!(c >= 40.0 && (c - 40.01630).abs() < 2e-3, "call={c}");
        assert_eq!(c.to_bits(), p.to_bits());
    }

    for p in [
        Baw::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
        Ju::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs93::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs02::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
    ] {
        assert!(p >= 40.0 && (p - 40.0).abs() < 1e-4, "put={p}");
    }
    let put_dual = Baw::price(
        Dual::<1>::variable(60.0, 0),
        Dual::from_value(100.0),
        Dual::from_value(-0.005),
        Dual::from_value(-0.02),
        Dual::from_value(0.20),
        Dual::from_value(1.0),
        false,
    );
    assert!(put_dual.all_lanes_finite() && (-1.0..=0.0).contains(&put_dual.d[0]));

    // 3. Negative-rate call with positive dividend (r < 0 < q) & boundary monotonicity.
    for val in [
        Baw::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
        Ju::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
        Bs93::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
        Bs02::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
    ] {
        let eu = black_scholes_price(100.0, 100.0, 0.20, 1.0, -0.02, 0.03, true);
        assert!(val.is_finite() && val >= eu);
    }
    let s_q_hi = Baw::critical_spot(100.0, 100.0, -0.02, 0.05, 0.20, 1.0, true);
    let s_q_lo = Baw::critical_spot(100.0, 100.0, -0.02, 0.01, 0.20, 1.0, true);
    let s_q_neg = Baw::critical_spot(100.0, 100.0, -0.02, -0.005, 0.20, 1.0, true);
    assert!(s_q_hi.is_finite() && s_q_lo.is_finite() && s_q_neg.is_finite());
    assert!(100.0 <= s_q_hi && s_q_hi <= s_q_lo && s_q_lo <= s_q_neg);
    let p_star = Baw::critical_spot(100.0, 100.0, -0.005, -0.02, 0.20, 1.0, false);
    assert!(p_star.is_finite() && p_star > 0.0 && p_star <= 100.0);
    assert!((p_star * s_q_neg - 10_000.0).abs() < 1e-8);
}

#[test]
fn american_implied_vol_rolls_back_tape_on_error() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_instruments::{american_implied_vol, american_implied_vol_typed};

    let guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(100.0));
    let target = TapeScope::with_active(|t| t.input(0.5)); // below intrinsic for ITM put K=120
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        american_implied_vol(
            target,
            spot,
            TapeVar::from_f64(120.0),
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(1.0),
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        american_implied_vol_typed(
            target,
            spot,
            TapeVar::from_f64(120.0),
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(1.0),
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn checked_baw_report_keeps_the_small_dividend_exercise_boundary() {
    use ql_instruments::{
        BaroneAdesiWhaleyAmericanOptionSpec as Spec,
        evaluate_barone_adesi_whaley_american_option as evaluate,
    };
    let spec = Spec {
        spot: 100.,
        strike: 100.,
        maturity_years: 1.,
        risk_free_rate: 0.05,
        dividend_yield: 0.02,
        volatility: 0.2,
        is_call: true,
    };
    for dividend_yield in [1e-6, 1e-14] {
        let r = evaluate(&Spec {
            dividend_yield,
            ..spec
        })
        .unwrap();
        let boundary = Baw::critical_spot(100., 100., 0.05, dividend_yield, 0.2, 1., true);
        assert!(r.quadratic_exponent_q > 1.);
        assert_eq!(r.critical_spot_boundary_s_star, boundary);
        assert!(!r.is_immediate_exercise_optimal);
        let now = evaluate(&Spec {
            spot: boundary * 1.1,
            dividend_yield,
            ..spec
        })
        .unwrap();
        assert!(now.is_immediate_exercise_optimal);
        assert_eq!(now.american_option_price, now.intrinsic_value);
    }
}

#[test]
fn checked_bjerksund_stensland_matches_live_triggers_under_negative_carry_and_put_duality() {
    use ql_instruments::{
        BjerksundStensland1993Engine as Bs, BjerksundStenslandAmericanOptionSpec as Spec,
        evaluate_bjerksund_stensland_closed_form_american_option as evaluate,
    };
    for (is_call, q, vol, t) in [
        (true, 0.2, 0.03, 5.),
        (true, 0.25, 0.02, 1.),
        (false, 0., 0.2, 1.),
    ] {
        let spec = Spec {
            spot_price: 100.,
            strike_price: 100.,
            expiry_years: t,
            risk_free_rate: 0.05,
            dividend_yield: q,
            volatility: vol,
            is_call,
        };
        let r = evaluate(&spec).unwrap();
        assert!(r.closed_form_trigger_boundary_i > 0.);
        assert!(!r.is_immediate_exercise_optimal);
        let reference = Bs::price(100., 100., 0.05, q, vol, t, is_call);
        assert!(
            (r.bjerksund_stensland_american_price - reference).abs() < 2e-13,
            "{r:?} vs {reference}"
        );
        let other = evaluate(&Spec {
            spot_price: 135.,
            ..spec
        })
        .unwrap();
        assert!(
            (other.closed_form_trigger_boundary_i - r.closed_form_trigger_boundary_i).abs() < 1e-12
        );
    }
}

#[test]
fn american_boundaries_and_continuation_values_are_independent_of_cash_units() {
    use ql_instruments::{
        BjerksundStensland1993Engine as Bs93, BjerksundStensland2002Engine as Bs02,
    };
    let (r, q, v, t) = (0.05, 0.02, 0.2, 1.);
    for call in [true, false] {
        let root = Baw::critical_spot(100., 100., r, q, v, t, call);
        for scale in [1e-200, 1e-25, 1e200] {
            let x = 100. * scale;
            let boundary = Baw::critical_spot(x, x, r, q, v, t, call);
            assert!(
                (boundary / scale - root).abs() < 1e-10,
                "{boundary:e} vs {root:e} at {scale:e}"
            );
            for price in [Baw::price::<f64>, Ju::price, Bs93::price, Bs02::price] {
                let base = price(100., 100., r, q, v, t, call);
                let actual = price(x, x, r, q, v, t, call) / scale;
                assert!(
                    (actual - base).abs() < 1e-10,
                    "{actual} vs {base} at {scale:e}"
                );
            }
        }
    }
}

#[test]
fn baw_call_boundary_is_representable_when_twice_the_strike_is_not() {
    let price = |x| Baw::price(x, x, 0.03, 0.04, 0.2, 1., true);
    let star = |x| Baw::critical_spot(x, x, 0.03, 0.04, 0.2, 1., true);
    assert!((star(1e308) / 1e306 - star(100.)).abs() < 2e-12);
    assert!((price(1e308) / 1e306 - price(100.)).abs() < 2e-12);
}

#[test]
fn fd_coarse_drift_and_narrow_diffusion_recover_european_and_barrier_values() {
    use ql_instruments::{
        AmericanOption, BarrierType::*, Fd1dBlackScholesEngine as Engine, OptionType::*,
    };
    let e = Engine::new(200, 200);
    let call = black_scholes_price(116., 100., 0.01, 1., -0.2, 0., true);
    assert!((e.price(116., 100., 1., 0.01, -0.2, 0., Call) / call - 1.).abs() < 1e-12);
    for (level, ki, ko) in [
        (95., DownAndIn, DownAndOut),
        (105., DownAndIn, DownAndOut),
        (125., UpAndIn, UpAndOut),
    ] {
        let at = |kind| e.price_barrier(116., 100., level, 1., 0.01, -0.2, Call, kind);
        assert!((0.0..=call).contains(&at(ko)));
        assert!(((at(ki) + at(ko)) / call - 1.).abs() < 1e-12);
    }
    let narrow = e.price(100., 100., 1., 1e-20, 0., 0., Call);
    assert!((narrow / 3.989422804014327e-19 - 1.).abs() < 1e-14);
    for (rate, kind) in [(0.05, Call), (-0.05, Put)] {
        let a = AmericanOption::new(100., 100., 1., 1e-10, rate, kind);
        let reference = black_scholes_price(100., 100., 1e-10, 1., rate, 0., kind.is_call());
        assert!((e.price_american::<f64>(&a) - reference).abs() < 1e-12);
    }
    for (n, m) in [(usize::MAX, 2), (40, usize::MAX)] {
        assert!(
            Engine::new(n, m)
                .price(100., 100., 1., 0.2, 0., 0., Call)
                .is_nan()
        );
    }
}

#[test]
fn fd_transition_is_smooth_in_volatility_and_the_resolved_grid_converges() {
    use ql_instruments::{
        BarrierType::DownAndOut, Fd1dBlackScholesEngine as Engine, OptionType::Call,
    };
    let e = Engine::new(200, 200);
    let dx = 400_f64.ln() / 200.;
    let c = Dual2::<1>::from_value;
    for cells in [1., 2.] {
        for (rate, edge) in [
            (0., cells * dx),
            (-0.2, (0.2 * cells * dx / (1. - 0.5 * cells * dx)).sqrt()),
        ] {
            let value = |sigma| {
                e.price_barrier(
                    c(100.),
                    c(100.),
                    c(85.),
                    c(1.),
                    Dual2::variable(sigma, 0),
                    c(rate),
                    Call,
                    DownAndOut,
                )
            };
            let at = value(edge);
            for h in [-1e-8, 1e-8] {
                let moved = value(edge + h);
                assert!((moved.val - at.val - at.d1[0] * h).abs() < 1e-11);
                assert!((moved.d1[0] - at.d1[0] - at.d2[0][0] * h).abs() < 1e-9);
                assert!((moved.d2[0][0] - at.d2[0][0]).abs() < 1e-3);
            }
        }
    }
    // Zero-rate reflection identity for a down-and-out call at H<K.
    let call = |s| black_scholes_price(s, 100., 0.2, 1., 0., 0., true);
    let exact = call(100.) - 100. / 85. * call(85. * 0.85);
    let error = |n| {
        (Engine::new(n, n / 2).price_barrier(100., 100., 85., 1., 0.2, 0., Call, DownAndOut)
            - exact)
            .abs()
    };
    let fine = error(800);
    assert!(fine < 0.001 && fine < 0.1 * error(100));
}

#[test]
fn fd_deterministic_exercise_uses_continuous_or_contractual_dates() {
    use ql_instruments::{
        AmericanOption, BermudanOption, Fd1dBlackScholesEngine as Engine, OptionType,
    };
    let american = AmericanOption::new(150., 100., 15., 0., 0.1, OptionType::Call);
    let at = |t: f64| 150. * (-0.05 * t).exp() - 100. * (-0.1 * t).exp();
    let bermudan = |dates: &[f64]| {
        BermudanOption::new(150., 100., 15., 0., 0.1, 0.05, dates, OptionType::Call)
    };
    for engine in [Engine::new(40, 2), Engine::new(120, 50)] {
        let x = engine.price_american_with_dividend(&american, 0.05);
        assert!((x - 56.25f64).abs() < 2e-13, "{x}");
        let y = engine.price_bermudan::<f64>(&bermudan(&[1., 4.75, 15.]));
        assert!((y - at(4.75)).abs() < 2e-13, "{y}");
        let z = engine.price_bermudan::<f64>(&bermudan(&[]));
        assert!((z - at(15.)).abs() < 2e-13, "{z}");
        for invalid in [f64::NAN, f64::INFINITY, -1., 16.] {
            assert!(engine.price_bermudan::<f64>(&bermudan(&[invalid])).is_nan());
        }
    }
}

#[test]
fn fd_deterministic_barriers_distinguish_hit_rebate_and_expiry_rebate() {
    use ql_instruments::{BarrierOption, BarrierType::*, OptionType};
    let o = BarrierOption {
        underlying: 100.,
        strike: 90.,
        expiry: 2.,
        volatility: 0.,
        rate: 0.1,
        option_type: OptionType::Call,
        barrier: 110.,
        barrier_type: UpAndOut,
        rebate: 3.,
    };
    let price = |barrier, barrier_type| {
        BarrierOption {
            barrier,
            barrier_type,
            ..o
        }
        .price::<f64>()
    };
    // A hit occurs when the deterministic stock reaches 110.
    let vanilla = 100. - 90. * (-0.2f64).exp();
    assert!((price(110., UpAndOut) - 3. * 100. / 110.).abs() < 1e-13);
    assert!((price(110., UpAndIn) - vanilla).abs() < 1e-13);
    assert!((price(90., DownAndOut) - vanilla).abs() < 1e-13);
    assert!((price(90., DownAndIn) - 3. * (-0.2f64).exp()).abs() < 1e-13);
    assert_eq!(price(100., UpAndOut), 3.);
}

#[test]
fn low_rate_put_has_a_positive_exercise_boundary() {
    // At this low carry the Gaussian tails round to zero. The BAW
    // equation is linear, with a nonzero root below 1e-14 strikes.
    let (r, q, v) = (1e-18_f64, 0.05_f64, 0.2_f64);
    let n = 2. * (r - q) / (v * v);
    let h = -(-r).exp_m1();
    let q1 = (1. - n - ((n - 1.).powi(2) + 8. * r / (v * v * h)).sqrt()) / 2.;
    let expected = 100. * h / (-(-q).exp_m1() * (1. - 1. / q1));
    let star = Baw::critical_spot(100., 100., r, q, v, 1., false);
    assert!(
        (star / expected - 1.).abs() < 2e-14,
        "{star:e} vs {expected:e}"
    );
}

#[test]
fn american_implied_vol_derivatives_are_invariant_to_cash_units() {
    use ql_instruments::american_implied_vol_typed;
    type D = Dual2<1>;
    let c = D::from_value;
    for call in [true, false] {
        let p = Ju::price(
            c(100.),
            c(95.),
            c(0.03),
            c(0.01),
            D::variable(0.24, 0),
            c(1.5),
            call,
        );
        let slope = p.d1[0].recip();
        let curvature = -p.d2[0][0] * slope.powi(3);
        for unit in [1., 1e-200, 1e200] {
            let v = american_implied_vol_typed(
                D::variable(p.val, 0) * unit,
                c(100. * unit),
                c(95. * unit),
                c(0.03),
                c(0.01),
                c(1.5),
                call,
            )
            .unwrap();
            assert!((v.val - 0.24).abs() < 1e-12);
            assert!((v.d1[0] - slope).abs() < 1e-13);
            assert!((v.d2[0][0] - curvature).abs() < 1e-14, "{v:?}");
        }
    }
}

#[test]
fn fd_immediate_exercise_bound_holds_between_grid_nodes() {
    use ql_instruments::{BermudanOption, Fd1dBlackScholesEngine as Engine, OptionType::Put};
    let engine = Engine::new(80, 80);
    type D = Dual2<1>;
    let c = D::from_value;
    let am = engine.price_american_ad(D::variable(60., 0), c(100.), c(1.), c(0.2), c(0.05), Put);
    assert_eq!(am.val, 40.);
    assert_eq!(am.d1[0], -1.);
    assert_eq!(am.d2[0][0], 0.);
    let bermudan = |dates: &[f64]| {
        engine.price_bermudan::<f64>(&BermudanOption::new(
            60., 100., 1., 0.2, 0.05, 0., dates, Put,
        ))
    };
    assert_eq!(bermudan(&[0., 1.]), 40.);
    assert!(bermudan(&[1.]) < 40.);
}

#[test]
fn fd_knockout_rebate_reproduces_zero_rate_first_passage_probability() {
    use ql_instruments::{
        BarrierOption, BarrierType::*, Fd1dBlackScholesEngine as Engine, OptionType::Call,
    };
    // At zero interest the difference between otherwise identical
    // knockouts is rebate times the continuous GBM hit probability.
    for (barrier, barrier_type, expected) in [
        (85., DownAndOut, 0.450_669_353_857_248_4),
        (99.99, DownAndOut, 0.999_649_029_588_295_3),
        (120., UpAndOut, 0.329_619_779_385_206_8),
    ] {
        let engine = Engine::new(400, 400);
        let value = |rebate| {
            engine.price_barrier_option::<f64>(&BarrierOption {
                underlying: 100.,
                strike: 100.,
                expiry: 1.,
                volatility: 0.2,
                rate: 0.,
                option_type: Call,
                barrier,
                barrier_type,
                rebate,
            })
        };
        let hit = (value(3.) - value(0.)) / 3.;
        assert!((hit - expected).abs() < 1e-4, "{barrier_type:?} {hit}");
        if barrier == 99.99 {
            assert!((value(0.) - 0.009_996_490_296_060_312).abs() < 1e-5);
        }
    }
}

#[test]
fn low_volatility_ju_uses_the_nonzero_exponent_on_each_side() {
    // At these boundaries the relevant Gaussian probabilities round to
    // zero or one. The references use that linear boundary and 100-digit
    // arithmetic for the Ju correction.
    let vol = 1e-12;
    for (s, r, q, call, expected) in [
        (90., 0.07, 0.01, true, 1.694_986_352_829_317_7e-19),
        (110., 0.01, 0.07, false, 8.079_158_705_082_14e-20),
    ] {
        let price = Ju::price(s, 100., r, q, vol, 1., call);
        assert!((price / expected - 1.).abs() < 1e-11, "{price:e}");
    }
    for price in [Baw::price::<f64>, Ju::price] {
        assert_eq!(price(110., 100., 0., 0.05, vol, 1., true), 10.);
        // The exercise boundary rounds to the strike. A deep OTM
        // continuation must still have a finite (underflowed) premium.
        assert_eq!(price(90., 100., 0., 0.05, vol, 1., true), 0.);
        assert_eq!(price(110., 100., 0.05, 0., vol, 1., false), 0.);
    }
}

#[test]
fn baw_unrounded_boundary_preserves_continuation_at_the_strike() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (r, q, call) in [(0.032, 0.055, true), (0.055, 0.032, false)] {
        let sign = if call { 1. } else { -1. };
        let v = 1e-16;
        // The Gaussian tail in BAW (19) is negligible. The solution is
        // S*/K=q/(q-1), with |S*/K-1| about 2.17e-31 here.
        let root = Baw::critical_spot(1., 1., r, q, v, 1., call);
        assert_eq!(
            root,
            if call {
                1_f64.next_up()
            } else {
                1_f64.next_down()
            }
        );
        let p = Baw::price(D::variable(1., 0), c(1.), c(r), c(q), c(v), c(1.), call);
        let expected = 7.997_379_155_900_92e-32;
        assert!((p.val / expected - 1.).abs() < 1e-13, "{p:?}");
        assert!((p.d1[0] - sign / std::f64::consts::E).abs() < 2e-14);
        assert!((p.d2[0][0] / 1.692_245_429_388_634_8e30 - 1.).abs() < 1e-13);
        assert!((Ju::price(1., 1., r, q, v, 1., call) / expected - 1.).abs() < 1e-13);
        assert_eq!(Baw::price(root, 1., r, q, v, 1., call), sign * (root - 1.));
    }
}

#[test]
fn baw_exercise_trigger_respects_the_currency_range() {
    // At either end of binary64 no positive finite exercise spot remains.
    for (strike, call, expected) in [
        (f64::MAX, true, f64::INFINITY),
        (f64::from_bits(1), false, 0.),
    ] {
        let (r, q) = if call { (0.032, 0.055) } else { (0.055, 0.032) };
        let star = Baw::critical_spot(strike, strike, r, q, 1e-16, 1., call);
        assert_eq!(star, expected);
    }
}

#[test]
fn quadratic_atm_small_width_matches_a_high_precision_boundary_solve() {
    type D = Dual2<1>;
    let c = D::from_value;
    // At equal rates both tail probabilities remain material. References
    // use 95-digit bisection in log(S*/K) and the original premium formulas.
    for call in [true, false] {
        let p = Baw::price(
            D::variable(1., 0),
            c(1.),
            c(0.055),
            c(0.055),
            c(1e-16),
            c(1.),
            call,
        );
        assert!(
            (p.val / 3.840_502_010_831_295e-17 - 1.).abs() < 1e-13,
            "{p:?}"
        );
        assert!((p.d1[0].abs() - 0.482_500_363_505_640_8).abs() < 1e-13);
        assert!((p.d2[0][0] / 3_908_658_634_242_108. - 1.).abs() < 1e-13);
        let j = Ju::price(1., 1., 0.055, 0.055, 1e-16, 1., call);
        assert!((j / 3.819_505_430_347_867e-17 - 1.).abs() < 1e-13, "{j}");
    }
}

#[test]
fn quadratic_out_of_the_money_premium_underflows_with_its_risks() {
    type D = Dual2<2>;
    let c = D::from_value;
    for engine in [Baw::price::<D>, Ju::price] {
        for (s, r, q, call) in [(0.85, 0.032, 0.055, true), (1.2, 0.055, 0.032, false)] {
            let p = engine(
                D::variable(s, 0),
                c(1.),
                D::variable(r, 1),
                c(q),
                c(1e-100),
                c(1.),
                call,
            );
            assert_eq!(p.into_parts(), c(0.).into_parts());
        }
    }
}

#[test]
fn ju_keeps_the_holders_exercise_and_hold_to_expiry_rights() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (r, q, call) in [(0., 0.01, true), (0.01, 0., false)] {
        let s = D::variable(1., 0);
        let e = black_scholes_price(s, c(1.), c(0.2), c(1. / 365.), c(r), c(q), call);
        let p = Ju::price(s, c(1.), c(r), c(q), c(0.2), c(1. / 365.), call);
        assert_eq!(p.into_parts(), e.into_parts());
    }
    let s = D::variable(4.24, 0);
    let p = Ju::price(s, c(1.), c(0.03), c(0.01), c(0.2), c(10.), true);
    assert_eq!(p.into_parts(), (s - 1.).into_parts());
}

#[test]
fn quadratic_homogeneity_keeps_gradients_at_extreme_currency_scales() {
    type D = ql_ad::Dual<2>;
    let c = D::from_value;
    for engine in [Ju::price::<D>, Baw::price] {
        let p = |k| {
            engine(
                D::variable(k, 0),
                c(k),
                D::variable(0.055, 1),
                c(0.055),
                c(1e-190),
                c(1.),
                true,
            )
        };
        let base = p(1.);
        for k in [1e-190, 1e190] {
            let value = p(k);
            assert!((value.d[0] - base.d[0]).abs() < 2e-14, "{value:?}");
            assert!(
                (value.d[1] / k - base.d[1]).abs() < 2e-14,
                "{value:?} vs {base:?}"
            );
        }
    }
    let c = Dual2::<1>::from_value;
    let p = Baw::price(
        Dual2::variable(1e190, 0),
        c(1e190),
        c(0.032),
        c(0.055),
        c(1e-190),
        c(1.),
        true,
    );
    assert!(
        (p.val / 7.997_379_155_900_92e-190 - 1.).abs() < 1e-13,
        "{p:?}"
    );
    assert!((p.d1[0] - 1. / std::f64::consts::E).abs() < 2e-14);
    assert!((p.d2[0][0] / 1.692_245_429_388_634_8e188 - 1.).abs() < 1e-13);
}

#[test]
fn baw_premium_and_delta_match_at_the_exercise_trigger() {
    type D = Dual2<2>;
    let c = D::from_value;
    for call in [true, false] {
        let sign = if call { 1. } else { -1. };
        let root = Baw::critical_spot(1., 1., 0.032, 0.055, 0.12, 1., call);
        for x in [1. - 1e-8 * sign, 1., 1. + 1e-8 * sign] {
            let p = Baw::price(
                D::variable(x * root, 0),
                c(1.),
                D::variable(0.032, 1),
                c(0.055),
                c(0.12),
                c(1.),
                call,
            );
            assert!((p.val - (x * root - 1.) * sign).abs() < 2e-15);
            assert!((p.d1[0] - sign).abs() < 1e-7);
            assert!(p.d1[1].abs() < 2e-7);
        }
    }
}

#[test]
fn baw_remote_premium_and_delta_remain_in_cash_units() {
    type D = ql_ad::Dual<1>;
    let c = D::from_value;
    let (s, k) = (1e141, 1e190);
    let p = Baw::price(
        D::variable(s, 0),
        c(k),
        c(0.03),
        c(0.01),
        c(0.2),
        c(1.),
        true,
    );
    let plain = Baw::price(s, k, 0.03, 0.01, 0.2, 1., true);
    assert!(p.val > 0. && (plain / p.val - 1.).abs() < 3e-13);
    // The European tail is zero here, leaving a pure power premium.
    let exponent = Baw::quadratic_exponent(0.03, 0.01, 0.2, 1., true);
    assert!((s * p.d[0] / p.val - exponent).abs() < 1e-12);
}

#[test]
fn baw_trigger_keeps_the_small_rate_difference_at_long_expiry() {
    // At 30Y the positive quadratic exponent is only slightly above
    // one. The references use high precision for both BAW roots.
    let star = Baw::critical_spot(1., 1., 0.50, 1e-16, 0.2, 30., true);
    assert!((star / 1.133_259_007_869_917_7e21 - 1.).abs() < 1e-13);
    for call in [true, false] {
        assert_eq!(Baw::quadratic_exponent(0.01, 0.04, 0., 1., call), 0.);
        assert_eq!(Baw::quadratic_exponent(0.01, 0.04, 0.2, 0., call), 0.);
        let q = Baw::quadratic_exponent(0., 0.04, 0.2, 1., call);
        assert!(if call { q > 1. } else { q < 0. });
        assert!((0.04 * q * q - 0.12 * q - 2.).abs() < 1e-14);
    }
}

#[test]
fn checked_baw_distinguishes_a_rounded_boundary_from_an_unrepresentable_one() {
    use ql_instruments::{
        BaroneAdesiWhaleyAmericanOptionSpec as Spec, InstrumentError,
        evaluate_barone_adesi_whaley_american_option as evaluate,
    };
    let spec = Spec {
        spot: 1.,
        strike: 1.,
        maturity_years: 1.,
        risk_free_rate: 0.032,
        dividend_yield: 0.055,
        volatility: 1e-16,
        is_call: true,
    };
    let p = evaluate(&spec).unwrap();
    assert!(p.american_option_price > 0.);
    assert!(!p.is_immediate_exercise_optimal);
    assert_eq!(p.critical_spot_boundary_s_star, 1_f64.next_up());
    for (strike, is_call) in [(f64::MAX, true), (f64::from_bits(1), false)] {
        let error = evaluate(&Spec {
            spot: strike,
            strike,
            is_call,
            risk_free_rate: if is_call { 0.032 } else { 0.055 },
            dividend_yield: if is_call { 0.055 } else { 0.032 },
            ..spec
        });
        assert!(
            matches!(error, Err(InstrumentError::Valuation(_))),
            "{error:?}"
        );
    }
}
