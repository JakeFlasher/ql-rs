use ql_ad::Dual;
use ql_instruments::{Fd1dBlackScholesEngine, OptionType};
use ql_models::*;
use ql_pde::*;

fn fd2d_reference_model() -> HestonParams<f64> {
    HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
    }
}
fn fd2d_reference_engine() -> Fd2dHestonEngine {
    Fd2dHestonEngine {
        nx: 70,
        nv: 30,
        nt: 50,
        theta: 0.5,
        scheme: AdiScheme::ModifiedCraigSneyd,
    }
}
fn compare_fd2d_european(strike: f64) {
    let p = fd2d_reference_model();
    let cos = CosHestonEngine::default();
    for scheme in [AdiScheme::ModifiedCraigSneyd, AdiScheme::HundsdorferVerwer] {
        let pde = Fd2dHestonEngine {
            nx: 70,
            nv: 35,
            nt: 50,
            theta: 0.5,
            scheme,
        };
        let p_pde = pde.price_european(&p, 100.0, strike, 0.03, 0.0, 0.5, true);
        let p_cos = cos.price(&p, 100.0, strike, 0.03, 0.0, 0.5, true);
        assert!(
            (p_pde - p_cos).abs() < 3.5e-2,
            "scheme={scheme:?} strike={strike}: pde={p_pde} cos={p_cos}"
        );
    }
}
#[test]
fn fd2d_european_itm() {
    compare_fd2d_european(90.0);
}
#[test]
fn fd2d_european_atm() {
    compare_fd2d_european(100.0);
}
#[test]
fn fd2d_european_otm() {
    compare_fd2d_european(110.0);
}

#[test]
fn fd2d_american_exercise_premium() {
    let pde = fd2d_reference_engine();
    let p = fd2d_reference_model();
    let eur_put = pde.price_european(&p, 100.0, 105.0, 0.05, 0.0, 1.0, false);
    let am_put = pde.price_american(&p, 100.0, 105.0, 0.05, 0.0, 1.0, false);
    assert!(am_put > eur_put + 0.1, "am_put={am_put} eur_put={eur_put}");
}

#[test]
fn fd2d_black_scholes_limit() {
    let pde = fd2d_reference_engine();
    let p_bs_limit = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 1e-3,
        rho: 0.0,
    };
    let am_2d = pde.price_american(&p_bs_limit, 100.0, 100.0, 0.05, 0.0, 1.0, false);
    let am_1d = Fd1dBlackScholesEngine::new(200, 200).price_american_ad(
        100.0,
        100.0,
        1.0,
        0.20,
        0.05,
        OptionType::Put,
    );
    assert!(
        (am_2d - am_1d).abs() < 3.5e-2,
        "am_2d={am_2d} am_1d={am_1d}"
    );
}

#[test]
fn fd2d_resolves_short_expiries_and_stiff_deterministic_variance() {
    // At stationarity with zero vol-of-vol, kappa drops out entirely.
    for (t, kappa, tol) in [
        (1. / 525_600., 2., 0.0003),
        (1. / 365., 2., 0.004),
        (10., 15., 0.03),
    ] {
        let p = HestonParams {
            kappa,
            sigma_v: 0.,
            rho: 0.,
            ..fd2d_reference_model()
        };
        let expected = ql_vol::black_scholes_price(100., 100., 0.2, t, 0.03, 0., true);
        for nx in [80, 81] {
            let engine = Fd2dHestonEngine {
                nx,
                ..Default::default()
            };
            let value = engine
                .try_price_european(&p, (100., 100., 0.03, 0., t), true)
                .unwrap();
            assert!(
                (value - expected).abs() < tol,
                "nx={nx} t={t} {value} vs {expected}"
            );
        }
    }
}

#[test]
fn fd2d_carry_does_not_create_diffusion_at_the_forward_or_exercise_boundary() {
    let e = Fd2dHestonEngine::default();
    let lcp = Fd2dAmericanHestonLcpEngine::default();
    let p = HestonParams {
        v0: 0.0001,
        theta: 0.0001,
        sigma_v: 0.,
        ..fd2d_reference_model()
    };
    let hp = HestonPdeParams {
        v0: p.v0,
        theta: p.theta,
        sigma_v: p.sigma_v,
        r: 0.1,
        ..Default::default()
    };
    let k = hp.spot * hp.r.exp();
    let market = (hp.spot, k, hp.r, hp.q, 1.);
    let exact = ql_vol::black_scholes_price(hp.spot, k, 0.01, 1., hp.r, hp.q, true);
    for pv in [
        e.try_price_european(&p, market, true).unwrap(),
        e.try_price_american(&p, market, true).unwrap(),
        lcp.price_call(&hp, k, 1.).unwrap(),
    ] {
        assert!((pv - exact).abs() < 0.002, "{pv} vs {exact}");
    }
    // At spot ATM the put's early exercise layer is only about 5 bp
    // wide. The perpetual put bounds every finite-expiry put from above.
    let a = 2. * hp.r / hp.v0;
    let perpetual = hp.spot / (1. + a) * (a / (1. + a)).powf(a);
    let put = lcp.price_put(&hp, hp.spot, 1.).unwrap();
    // Independent 1600-step Cox–Ross–Rubinstein rollback.
    assert!(
        (put - 0.017_995_50).abs() < 0.001 && put <= perpetual,
        "{put} vs {perpetual}"
    );
}

#[test]
fn fd2d_preserves_high_variance_excursions_and_american_premium() {
    // Independent Lewis inversion for the Europeans. The American puts are
    // cases D and F in Haentjens and in ’t Hout, arXiv:1309.0110, Table 5.
    for (kappa, theta, rho, r, t, euro, american) in [
        (0.5, 0.04, -0.9, 0.05, 10., 4.599_728_23, 8.6273),
        (1., 0.09, -0.3, 0.03, 5., 13.906_522_10, 15.6696),
    ] {
        let p = HestonParams {
            kappa,
            theta,
            rho,
            sigma_v: 1.,
            v0: 0.05,
        };
        let market = (100., 100., r, 0., t);
        let e = Fd2dHestonEngine::default();
        let european = e.try_price_european(&p, market, false).unwrap();
        let projected = e.try_price_american(&p, market, false).unwrap();
        let lcp = Fd2dAmericanHestonLcpEngine::default()
            .price_put(
                &HestonPdeParams {
                    kappa,
                    theta,
                    rho,
                    sigma_v: 1.,
                    v0: 0.05,
                    spot: 100.,
                    r,
                    q: 0.,
                },
                100.,
                t,
            )
            .unwrap();
        assert!((european - euro).abs() < 0.07, "{european} vs {euro}");
        assert!(
            (projected - american).abs() < 0.12,
            "{projected} vs {american}"
        );
        assert!((lcp - american).abs() < 0.04, "{lcp} vs {american}");
    }
}

#[test]
fn fd2d_variance_mesh_is_continuous_and_active() {
    use ql_ad::{Dual2, Real, TapeScope};
    fn price<T: Real>(v0: T) -> T {
        let c = T::from_f64;
        let p = HestonParams {
            v0,
            kappa: c(1.5),
            theta: c(0.04),
            sigma_v: c(0.3),
            rho: c(-0.7),
        };
        let e = Fd2dHestonEngine {
            nx: 26,
            nv: 12,
            nt: 10,
            ..Default::default()
        };
        e.try_price_european(&p, (c(102.), c(100.), c(0.03), c(0.), c(1.)), true)
            .unwrap()
    }
    let v = 0.1_f64;
    assert!((price(v.next_up()) - price(v.next_down())).abs() < 1e-10);
    let result = price(Dual2::<1>::variable(v, 0));
    let h = 2e-5;
    let (a, b) = (price(v - h), price(v + h));
    assert!((result.d1[0] - (b - a) / (2. * h)).abs() < 1e-5);
    assert!((result.d2[0][0] - (b - 2. * price(v) + a) / (h * h)).abs() < 0.002);
    let scope = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| tx.input(v));
    let y = price(x);
    let tape = scope.stop().unwrap();
    let (pv, grad, hess) = tape.value_grad_and_hessian(&y, &[x]);
    assert_eq!(pv, result.val);
    assert!((grad[0] - result.d1[0]).abs() < 1e-10);
    assert!((hess[0][0] - result.d2[0][0]).abs() < 1e-8);
}

#[test]
fn fd2d_spot_tangent() {
    let pde = fd2d_reference_engine();
    let p = fd2d_reference_model();
    let p_dual = HestonParams {
        v0: Dual::<1>::from_value(0.04),
        kappa: Dual::<1>::from_value(1.5),
        theta: Dual::<1>::from_value(0.04),
        sigma_v: Dual::<1>::from_value(0.3),
        rho: Dual::<1>::from_value(-0.7),
    };
    let spot_ad = Dual::<1>::variable(100.0, 0);
    let val_ad = pde.price_european(
        &p_dual,
        spot_ad,
        Dual::from_value(100.0),
        Dual::from_value(0.03),
        Dual::from_value(0.0),
        Dual::from_value(0.5),
        true,
    );
    let h = 1e-4;
    let vp = pde.price_european(&p, 100.0 + h, 100.0, 0.03, 0.0, 0.5, true);
    let vm = pde.price_european(&p, 100.0 - h, 100.0, 0.03, 0.0, 0.5, true);
    let delta_fd = (vp - vm) / (2.0 * h);
    assert!(
        (val_ad.d[0] - delta_fd).abs() < 2e-3,
        "ad={} fd={delta_fd}",
        val_ad.d[0]
    );

    let ko =
        |spot| pde.price_knockout_barrier(&p, spot, 100., Some(85.), None, 0., 0.03, 0., 0.5, true);
    let c = Dual::from_value;
    let ko_ad = pde.price_knockout_barrier(
        &p_dual,
        spot_ad,
        c(100.),
        Some(85.),
        None,
        c(0.),
        c(0.03),
        c(0.),
        c(0.5),
        true,
    );
    let ko_delta = (ko(100. + h) - ko(100. - h)) / (2. * h);
    assert!(
        (ko_ad.d[0] - ko_delta).abs() < 1e-7,
        "ad={ko_ad:?} fd={ko_delta}"
    );
}

#[test]
fn fd2d_absorbing_zero_variance_obeys_deterministic_exercise_and_rebate_times() {
    let e = fd2d_reference_engine();
    let p = HestonParams {
        v0: 0.,
        theta: 0.,
        ..fd2d_reference_model()
    };
    for (s, call, expected) in [(100., true, 0.), (99., false, 1.), (101., true, 1.)] {
        let market = (s, 100., 0., 0., 0.5);
        assert_eq!(e.try_price_european(&p, market, call).unwrap(), expected);
        assert_eq!(e.try_price_american(&p, market, call).unwrap(), expected);
    }
    // At r = 2q, S = K, the maximum discounted call payoff occurs at ln(2)/q.
    let american = e
        .try_price_american(&p, (100., 100., 0.2, 0.1, 10.), true)
        .unwrap();
    assert!((american - 25.).abs() < 1e-12);
    let ko = e.price_knockout_barrier(&p, 100., 100., None, Some(125.), 5., 0.2, 0., 2., true);
    assert!((ko - 4.).abs() < 1e-12);
    let c = Dual::<1>::from_value;
    let ad = HestonParams {
        v0: Dual::variable(0., 0),
        kappa: c(p.kappa),
        theta: c(0.),
        sigma_v: c(p.sigma_v),
        rho: c(p.rho),
    };
    let jet = e
        .try_price_european(&ad, (c(99.), c(100.), c(0.), c(0.), c(0.5)), true)
        .unwrap();
    let pv = |v0| e.price_european(&HestonParams { v0, ..p }, 99., 100., 0., 0., 0.5, true);
    let h = 1e-7;
    let delta = (4. * pv(h) - pv(2. * h)) / (2. * h);
    assert_eq!(jet.val, 0.);
    assert!((jet.d[0] - delta).abs() < 1e-7, "{jet:?} vs {delta}");
}

#[test]
fn fd2d_hundsdorfer_verwer_report_stays_stable_with_convection() {
    let p = HestonParams {
        kappa: 2.,
        sigma_v: 0.,
        rho: 0.,
        ..fd2d_reference_model()
    };
    let report = solve_inthout_foulon_heston_adi_and_early_exercise(&IntHoutFoulonHestonAdiSpec {
        params: p,
        spot: 100.,
        strike: 100.,
        risk_free_rate: 0.03,
        dividend_yield: 0.,
        expiry: 10.,
        nx: 80,
        nv: 40,
        nt: 60,
        is_put: false,
    });
    let exact = ql_vol::black_scholes_price(100., 100., 0.2, 10., 0.03, 0., true);
    assert!(
        (report.hv_european_price - exact).abs() < 1.,
        "{report:?} vs {exact}"
    );
}

#[test]
fn fd2d_mcs_extrapolation_uses_the_second_order_time_ratio() {
    let s = IntHoutFoulonHestonAdiSpec {
        params: HestonParams {
            v0: 0.05,
            kappa: 1.,
            theta: 0.09,
            sigma_v: 1.,
            rho: -0.3,
        },
        spot: 100.,
        strike: 100.,
        risk_free_rate: 0.03,
        dividend_yield: 0.,
        expiry: 5.,
        nx: 46,
        nv: 24,
        nt: 41,
        is_put: true,
    };
    let report = solve_inthout_foulon_heston_adi_and_early_exercise(&s);
    let mcs = |nt| {
        Fd2dHestonEngine {
            nx: s.nx,
            nv: s.nv,
            nt,
            theta: report.optimal_mcs_theta,
            scheme: AdiScheme::ModifiedCraigSneyd,
        }
        .price_european(
            &s.params,
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
            false,
        )
    };
    let rich = report.richardson_extrapolated_european_price;
    let fine = report.mcs_european_price;
    let coarse = mcs(s.nt / 2);
    let expected = (41. * 41. * fine - 20. * 20. * coarse) / (41. * 41. - 20. * 20.);
    assert!((rich - expected).abs() < 1e-12);
    let reference = mcs(200);
    assert!((rich - reference).abs() < 0.3 * (fine - reference).abs());
}

#[test]
fn fd2d_projection_does_not_hide_failed_steps_or_leak_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let e = Fd2dHestonEngine {
        nx: 20,
        nv: 10,
        nt: 8,
        ..Default::default()
    };
    let p = HestonParams {
        sigma_v: 1e200,
        ..fd2d_reference_model()
    };
    let market = (95., 100., 0.03, 0., 1.);
    assert!(matches!(
        e.try_price_american(&p, market, false),
        Err(PdeError::SolverFailed(_))
    ));
    let _guard = TapeScope::guard_with_capacity(4096);
    let strike = TapeScope::with_active(|t| t.input(100.));
    let before = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let ad = HestonParams {
        v0: c(p.v0),
        kappa: c(p.kappa),
        theta: c(p.theta),
        sigma_v: c(p.sigma_v),
        rho: c(p.rho),
    };
    assert!(matches!(
        e.try_price_american(&ad, (c(95.), strike, c(0.03), c(0.), c(1.)), false),
        Err(PdeError::SolverFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn fd2d_expiry_and_remote_strikes_use_the_payoff_and_far_field() {
    let e = fd2d_reference_engine();
    let p = fd2d_reference_model();
    for call in [true, false] {
        assert_eq!(e.price_european(&p, 100., 100., 0., 0., 0., call), 0.);
        assert_eq!(e.price_american(&p, 100., 100., 0., 0., 0., call), 0.);
    }

    let (r, q, t) = (0.03_f64, 0.02_f64, 0.5_f64);
    for (s, k) in [(100., 1.), (1., 100.)] {
        let market = (s, k, r, q, t);
        let c = e.try_price_european(&p, market, true).unwrap();
        let put = e.try_price_european(&p, market, false).unwrap();
        let parity = s * (-q * t).exp() - k * (-r * t).exp();
        assert!((c - put - parity).abs() < 1e-6, "S={s} K={k} C={c} P={put}");
    }
    // At long maturities the strike can be outside the log mesh but still
    // have material optionality. Compare to the constant-variance law.
    let p = HestonParams {
        v0: 0.16,
        theta: 0.16,
        kappa: 1.,
        sigma_v: 0.,
        rho: 0.,
    };
    for (s, k, is_call) in [(100., 2100., true), (2100., 100., false)] {
        let market = (s, k, 0., 0., 30.);
        let expected = ql_vol::black_scholes_price(s, k, 0.4, 30., 0., 0., is_call);
        assert!(expected > 20.);
        for price in [
            e.try_price_european(&p, market, is_call),
            e.try_price_american(&p, market, is_call),
        ] {
            assert!((price.unwrap() - expected).abs() < 1e-10);
        }
    }
    let c = Dual::<1>::from_value;
    let ad = HestonParams {
        v0: c(p.v0),
        theta: c(p.theta),
        kappa: c(p.kappa),
        sigma_v: c(0.),
        rho: c(0.),
    };
    let spot = Dual::variable(100., 0);
    let value = e
        .try_price_american(&ad, (spot, c(2100.), c(0.03), c(0.), c(30.)), true)
        .unwrap();
    let expected =
        ql_vol::black_scholes_price(spot, c(2100.), c(0.4), c(30.), c(0.03), c(0.), true);
    assert!((value.val - expected.val).abs() < 1e-10 && (value.d[0] - expected.d[0]).abs() < 1e-12);
}

#[test]
fn fd2d_long_expiry_price_and_delta_are_continuous_across_mesh_edge() {
    let e = fd2d_reference_engine();
    let c = Dual::<1>::from_value;
    for (sigma_v, rho) in [(0., 0.), (0.3, -0.5)] {
        let p = HestonParams {
            v0: c(0.16),
            theta: c(0.16),
            kappa: c(1.),
            sigma_v: c(sigma_v),
            rho: c(rho),
        };
        let call = |k| {
            e.try_price_european(
                &p,
                (Dual::variable(100., 0), c(k), c(0.), c(0.), c(30.)),
                true,
            )
            .unwrap()
        };
        let at_edge = 100. * 3.0_f64.exp();
        let (left, right) = (call(at_edge - 0.01), call(at_edge + 0.01));
        assert!(
            left.val >= right.val && left.val - right.val < 0.001,
            "{left:?} {right:?}"
        );
        assert!((left.d[0] - right.d[0]).abs() < 1e-4);
        assert!(call(1800.).val > left.val && right.val > call(2100.).val);
    }
    let p = HestonParams {
        kappa: 1.,
        rho: -0.5,
        ..fd2d_reference_model()
    };
    for k in [180., 300., 2000., 3000.] {
        let pv = e
            .try_price_european(&p, (100., k, 0., 0., 0.5), true)
            .unwrap();
        assert!((0. ..=1e-4).contains(&pv), "K={k} call={pv}");
    }
    // At very high total variance both wings reach the center of the mesh.
    let p = HestonParams {
        v0: 0.36,
        theta: 0.36,
        sigma_v: 0.,
        rho: 0.,
        ..p
    };
    let mut previous = f64::INFINITY;
    for k in [80., 100., 160., 165., 200.] {
        let pv = Fd2dHestonEngine::default()
            .try_price_european(&p, (100., k, 0., 0., 30.), true)
            .unwrap();
        let exact = ql_vol::black_scholes_price(100., k, 0.6, 30., 0., 0., true);
        assert!(pv < previous && (pv - exact).abs() < 1e-10);
        previous = pv;
    }
}

#[test]
fn fd2d_continuation_keeps_the_american_exercise_premium_inside_the_grid() {
    let p = HestonParams {
        v0: 0.25,
        theta: 0.25,
        kappa: 1.,
        sigma_v: 0.,
        rho: 0.,
    };
    let american = Fd2dHestonEngine::default()
        .try_price_american(&p, (100., 300., 0.015, 0., 20.), false)
        .unwrap();
    // Independent Cox–Ross–Rubinstein rollback at 2000 and 4000 steps gives 224.29–224.30.
    assert!((american - 224.30).abs() < 1., "{american}");
    // At a lower rate, exercising can remain suboptimal even beyond ±3 log units.
    let remote = Fd2dHestonEngine::default()
        .try_price_american(&p, (100., 2010., 0.001, 0., 20.), false)
        .unwrap();
    assert!((remote - 1923.06).abs() < 1., "{remote}");
}

#[test]
fn fd2d_remote_barrier_does_not_move_payoff_off_grid() {
    let e = fd2d_reference_engine();
    let p = fd2d_reference_model();
    for (lo, hi, call) in [(Some(1.), None, true), (None, Some(10000.), false)] {
        let vanilla = e.price_european(&p, 100., 100., 0.03, 0., 0.5, call);
        let ko = e.price_knockout_barrier(&p, 100., 100., lo, hi, 0., 0.03, 0., 0.5, call);
        assert!(
            (ko - vanilla).abs() < 0.05,
            "knockout={ko} vanilla={vanilla}"
        );
    }
}

#[test]
fn fd2d_upper_and_lower_barriers_match_constant_variance_limits() {
    use ql_instruments::{
        SingleBarrierOptionSpec, evaluate_rubinstein_reiner_barrier_option_and_hitting_probability,
    };
    let e = Fd2dHestonEngine {
        nx: 90,
        nv: 26,
        nt: 50,
        ..Default::default()
    };
    let p = HestonParams {
        sigma_v: 0.,
        rho: 0.,
        ..fd2d_reference_model()
    };
    for (barrier, call) in [
        (5., true),
        (85., false),
        (101., false),
        (115., true),
        (2000., false),
    ] {
        let expected = evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(
            &SingleBarrierOptionSpec {
                spot_price: 100.,
                strike_price: 100.,
                barrier_level: barrier,
                expiry_time_years: 0.5,
                risk_free_rate: 0.03,
                dividend_or_borrow_yield: 0.,
                volatility: 0.2,
                cash_rebate_at_expiry: 0.,
                is_call: call,
            },
        )
        .unwrap()
        .knock_out_option_price;
        let ko = e.price_knockout_barrier(
            &p,
            100.,
            100.,
            (barrier < 100.).then_some(barrier),
            (barrier > 100.).then_some(barrier),
            0.,
            0.03,
            0.,
            0.5,
            call,
        );
        assert!(
            (ko - expected).abs() < 0.03,
            "barrier={barrier} ko={ko} expected={expected}"
        );
    }
}

#[test]
fn fd2d_barrier_strike_gamma_matches_discounted_surviving_density() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let p = HestonParams {
        v0: c(0.04),
        theta: c(0.04),
        kappa: c(1.5),
        sigma_v: c(0.),
        rho: c(0.),
    };
    let e = fd2d_reference_engine();
    for barrier in [85., 95.] {
        let value = e.price_knockout_barrier(
            &p,
            c(100.),
            Dual2::variable(100., 0),
            Some(barrier),
            None,
            c(0.),
            c(0.03),
            c(0.),
            c(0.5),
            true,
        );
        // Reflection formula for the lognormal density killed at the barrier.
        let x = (100. / barrier).ln();
        let std = 0.02_f64.sqrt();
        let density = ql_math::norm_pdf(0.005 / std)
            - (-0.5 * x).exp() * ql_math::norm_pdf((2. * x - 0.005) / std);
        let expected = (-0.015_f64).exp() * density / (100. * std);
        assert!(
            (value.d2[0][0] - expected).abs() < 2e-4,
            "{value:?} vs {expected}"
        );
    }
}

#[test]
fn fd2d_barrier_in_out_parity_survives_cash_rescaling() {
    use ql_instruments::{BarrierOption, BarrierType};
    let e = fd2d_reference_engine();
    let p = fd2d_reference_model();
    let vanilla = e.price_european(&p, 100., 100., 0.03, 0., 0.5, true);
    for unit in [1., 1e-14] {
        let pv = |kind| {
            let o = BarrierOption::new(
                100. * unit,
                100. * unit,
                85. * unit,
                0.5,
                0.2,
                0.03,
                OptionType::Call,
                kind,
            );
            e.price_barrier(&p, &o, o.underlying, 0.03, 0., 0.5) / unit
        };
        let knock_out = pv(BarrierType::DownAndOut);
        assert!(knock_out > 5. && knock_out < vanilla);
        assert!((pv(BarrierType::DownAndIn) + knock_out - vanilla).abs() < 1e-9);
    }
}

#[test]
fn fd2d_coarse_mesh_cannot_price_a_negative_knock_in() {
    use ql_instruments::{BarrierOption, BarrierType};
    let e = Fd2dHestonEngine {
        nx: 36,
        nv: 16,
        nt: 20,
        ..Default::default()
    };
    let p = fd2d_reference_model();
    let vanilla = e.price_european(&p, 100., 100., 0.03, 0., 0.5, true);
    let pv = |kind| {
        let o = BarrierOption::new(100., 100., 50., 0.5, 0.2, 0.03, OptionType::Call, kind);
        e.price_barrier(&p, &o, o.underlying, 0.03, 0., 0.5)
    };
    let (ki, ko) = (pv(BarrierType::DownAndIn), pv(BarrierType::DownAndOut));
    assert!(
        ki >= 0. && ko <= vanilla,
        "in={ki} out={ko} vanilla={vanilla}"
    );
    assert!((ki + ko - vanilla).abs() < 1e-12);
    let c = Dual::<1>::from_value;
    let ad = HestonParams {
        v0: c(p.v0),
        kappa: c(p.kappa),
        theta: c(p.theta),
        sigma_v: c(p.sigma_v),
        rho: c(p.rho),
    };
    let jet = e.price_knockout_barrier(
        &ad,
        c(100.),
        c(100.),
        Some(50.),
        None,
        Dual::variable(0., 0),
        c(0.03),
        c(0.),
        c(0.5),
        true,
    );
    let small =
        e.price_knockout_barrier(&p, 100., 100., Some(50.), None, 1e-5, 0.03, 0., 0.5, true);
    assert!((jet.val - ko).abs() < 1e-12);
    assert!((jet.d[0] - (small - ko) / 1e-5).abs() < 1e-8);
    assert!((0. ..=1.).contains(&jet.d[0]));
}

#[test]
fn fd2d_strike_centered_mesh_preserves_homogeneity_and_gamma() {
    use ql_ad::Dual2;
    let e = Fd2dHestonEngine {
        nx: 32,
        nv: 12,
        nt: 10,
        ..Default::default()
    };
    let p = fd2d_reference_model();
    let c = Dual2::<2>::from_value;
    let ad = HestonParams {
        v0: c(p.v0),
        kappa: c(p.kappa),
        theta: c(p.theta),
        sigma_v: c(p.sigma_v),
        rho: c(p.rho),
    };
    let spot = Dual2::variable(100., 0);
    let strike = Dual2::variable(100., 1);
    let v = e.price_european(&ad, spot, strike, c(0.03), c(0.), c(0.5), true);
    let pv = |k| e.price_european(&p, 100., k, 0.03, 0., 0.5, true);
    let h = 0.01;
    let gamma_k = (pv(100. + h) + pv(100. - h) - 2. * pv(100.)) / (h * h);
    assert!((v.d2[1][1] - gamma_k).abs() < 1e-6, "{v:?} vs {gamma_k}");
    assert!((100. * (v.d1[0] + v.d1[1]) - v.val).abs() < 1e-10);
    assert!((v.d2[0][0] + v.d2[0][1]).abs() < 1e-11);
}

#[test]
fn fd2d_lcp_uses_the_same_stock_and_strike_units() {
    use ql_ad::Dual2;
    let e = Fd2dAmericanHestonLcpEngine::new(28, 12, 8, 1e-5).unwrap();
    let c = Dual2::<2>::from_value;
    let p = HestonPdeParams {
        spot: Dual2::variable(100., 0),
        v0: c(0.04),
        kappa: c(1.5),
        theta: c(0.04),
        sigma_v: c(0.3),
        rho: c(-0.7),
        r: c(0.05),
        q: c(0.),
    };
    let v = e.price_put(&p, Dual2::variable(100., 1), c(0.5)).unwrap();
    assert!((100. * (v.d1[0] + v.d1[1]) - v.val).abs() < 1e-10);
    assert!((v.d2[1][1] - v.d2[0][0]).abs() < 1e-11);

    // Rescaling cash cannot change the multiplier iteration's stopping rule.
    let price = |unit| {
        let p = HestonPdeParams {
            spot: 100. * unit,
            r: 0.05,
            ..Default::default()
        };
        e.price_put(&p, 105. * unit, 0.5).unwrap() / unit
    };
    assert!((price(1.) - price(1e-6)).abs() < 1e-10);
}

#[test]
fn hhw_zero_reversion_complete_second_jet() {
    use ql_ad::{Dual2, Real};
    type D = Dual2<2>;
    let c = D::from_value;
    let kv = D::variable(0.0, 0);
    let kr = D::variable(0.0, 1);
    let s = HaentjensInthoutHhwAdiSpec {
        spot: c(100.0),
        strike: c(100.0),
        expiry: c(1.3),
        initial_rate_r0: c(0.02),
        initial_var_v0: c(0.09),
        long_var_theta_v: c(0.04),
        mean_rev_kappa_v: kv,
        vol_of_vol_sigma_v: c(0.2),
        rate_mean_rev_kappa_r: kr,
        rate_vol_sigma_r: c(0.01),
        corr_spot_vol: c(-0.4),
        corr_spot_rate: c(0.25),
    };
    let large_target = HaentjensInthoutHhwAdiSpec {
        long_var_theta_v: c(1e16),
        ..s
    };
    let average = evaluate_haentjens_inthout_heston_hull_white_adi(&large_target)
        .mean_integrated_variance_vbar;
    assert_eq!(average.val, s.initial_var_v0.val);
    let got = evaluate_haentjens_inthout_heston_hull_white_adi(&s);
    let t = s.expiry;
    let vbar = s.initial_var_v0
        + (s.initial_var_v0 - s.long_var_theta_v) * (-kv * t * 0.5 + kv * kv * t * t / 6.0);
    let vp = s.rate_vol_sigma_r
        * s.rate_vol_sigma_r
        * t
        * t
        * t
        * (c(1.0 / 3.0) - kr * t / 4.0 + kr * kr * t * t * (7.0 / 60.0));
    let cross = s.corr_spot_rate
        * vbar.sqrt()
        * s.rate_vol_sigma_r
        * t
        * t
        * (c(1.0) - kr * t / 3.0 + kr * kr * t * t / 12.0);
    let skew = s.corr_spot_vol
        * s.vol_of_vol_sigma_v
        * vbar
        * t
        * t
        * (c(0.25) - kv * t / 8.0 + kv * kv * t * t / 24.0);
    for (a, b) in [
        (got.mean_integrated_variance_vbar, vbar),
        (got.hull_white_bond_variance_vp, vp),
        (
            got.hybrid_total_forward_variance,
            vbar * t + vp + cross + skew,
        ),
    ] {
        assert!((a.val - b.val).abs() < 2e-15);
        for i in 0..2 {
            assert!((a.d1[i] - b.d1[i]).abs() < 2e-14);
            for j in 0..2 {
                assert!((a.d2[i][j] - b.d2[i][j]).abs() < 2e-14);
            }
        }
    }
}

#[test]
fn checked_adi_rejects_invalid_levels_and_work() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 1.0,
        theta: 0.04,
        sigma_v: 0.2,
        rho: -0.4,
    };
    let engine = Fd2dHestonEngine {
        nx: 9,
        nv: 5,
        nt: 4,
        ..Default::default()
    };
    assert!(
        engine
            .try_price_european(&p, (0.0, 100.0, 0.02, 0.0, 1.0), true)
            .is_err()
    );
    assert!(
        engine
            .try_price_european(&p, (100.0, 100.0, 0.02, 0.0, 1.0), true)
            .unwrap()
            .is_finite()
    );
    let huge = Fd2dHestonEngine {
        nx: usize::MAX,
        ..engine
    };
    assert!(
        huge.try_price_european(&p, (100.0, 100.0, 0.02, 0.0, 1.0), true)
            .is_err()
    );
    for engine in [
        huge,
        Fd2dHestonEngine {
            nv: usize::MAX,
            ..engine
        },
        Fd2dHestonEngine {
            nt: usize::MAX,
            ..engine
        },
    ] {
        assert!(
            engine
                .price_european(&p, 100., 100., 0.02, 0., 1., true)
                .is_nan()
        );
        assert!(
            engine
                .price_american(&p, 100., 100., 0.02, 0., 1., false)
                .is_nan()
        );
    }
}

#[test]
fn hhw_continuation_joins_match_independent_gaussian_quadrature() {
    use ql_ad::{Dual2, Real};
    type D = Dual2<2>;
    let c = D::from_value;
    const Z: [f64; 8] = [
        0.09501250983763744,
        0.2816035507792589,
        0.45801677765722737,
        0.6178762444026438,
        0.755404408355003,
        0.8656312023878318,
        0.9445750230732326,
        0.9894009349916499,
    ];
    const W: [f64; 8] = [
        0.1894506104550685,
        0.18260341504492358,
        0.16915651939500254,
        0.14959598881657674,
        0.12462897125553388,
        0.09515851168249279,
        0.062253523938647894,
        0.027152459411754096,
    ];
    let integral = |f: &dyn Fn(D) -> D, t: D| {
        let mut sum = c(0.0);
        for j in 0..8 {
            for sign in [-1.0, 1.0] {
                sum += f(t * ((1.0 + sign * Z[j]) * 0.5)) * t * (W[j] * 0.5);
            }
        }
        sum
    };
    for x in [-1.0_f64, -0.5, 0.5, 1.0] {
        for dx in [-2e-15, 0.0, 2e-15] {
            let kv = D {
                val: x + dx,
                d1: [0.4, -0.7],
                d2: [[0.1, 0.2], [0.2, -0.1]],
            };
            let kr = D {
                val: x + dx,
                d1: [-0.3, 0.2],
                d2: [[0.0, 0.1], [0.1, 0.2]],
            };
            let s = HaentjensInthoutHhwAdiSpec {
                spot: c(100.0),
                strike: c(100.0),
                expiry: c(1.0),
                initial_rate_r0: c(0.02),
                initial_var_v0: c(0.09),
                long_var_theta_v: c(0.04),
                mean_rev_kappa_v: kv,
                vol_of_vol_sigma_v: c(0.2),
                rate_mean_rev_kappa_r: kr,
                rate_vol_sigma_r: c(0.01),
                corr_spot_vol: c(-0.4),
                corr_spot_rate: c(0.25),
            };
            let b = |k: D, t: D| integral(&|u| (-k * u).exp(), t);
            let vbar = c(0.04) + b(kv, c(1.0)) * 0.05;
            let vp = integral(
                &|u| {
                    let bu = b(kr, u);
                    bu * bu
                },
                c(1.0),
            ) * 0.0001;
            let cross = integral(&|u| b(kr, u), c(1.0)) * vbar.sqrt() * 0.005;
            let expected = vbar + vp + cross - vbar * b(kv, c(1.0)) * 0.02;
            let got =
                evaluate_haentjens_inthout_heston_hull_white_adi(&s).hybrid_total_forward_variance;
            assert!((got.val - expected.val).abs() < 1e-14);
            for i in 0..2 {
                assert!((got.d1[i] - expected.d1[i]).abs() < 1e-14);
                for j in 0..2 {
                    assert!(
                        (got.d2[i][j] - expected.d2[i][j]).abs() < 1e-14,
                        "{x}: {got:?} vs {expected:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn integrated_decay_square_c2_joins_and_accuracy() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    // With expiry=rate_vol=1, the reported bond variance is exactly H(kappa).
    for (center, reference) in [
        (
            -1.0_f64,
            [0.7579643925472347, -0.6785992643708558, 0.7221665994346672],
        ),
        (0.0, [1.0 / 3.0, -0.25, 7.0 / 30.0]),
        (
            1.0,
            [
                0.1680912407245783,
                -0.10469732128000685,
                0.08472479920223053,
            ],
        ),
    ] {
        let mut previous: Option<[f64; 3]> = None;
        for x in [center.next_down(), center, center.next_up()] {
            let s = HaentjensInthoutHhwAdiSpec {
                spot: c(100.0),
                strike: c(100.0),
                expiry: c(1.0),
                initial_var_v0: c(0.04),
                mean_rev_kappa_v: c(0.2),
                long_var_theta_v: c(0.04),
                vol_of_vol_sigma_v: c(0.0),
                initial_rate_r0: c(0.0),
                rate_mean_rev_kappa_r: Dual2::variable(x, 0),
                rate_vol_sigma_r: c(1.0),
                corr_spot_vol: c(0.0),
                corr_spot_rate: c(0.0),
            };
            let h =
                evaluate_haentjens_inthout_heston_hull_white_adi(&s).hull_white_bond_variance_vp;
            let jet = [h.val, h.d1[0], h.d2[0][0]];
            for i in 0..3 {
                assert!((jet[i] - reference[i]).abs() < 1e-14, "x={x}, jet={jet:?}");
                if let Some(other) = previous {
                    assert!((jet[i] - other[i]).abs() < 1e-14, "C2 join at {center}");
                }
            }
            previous = Some(jet);
        }
    }
}

fn hhw_call_input<T: ql_ad::Real>(x: [T; 4]) -> HaentjensInthoutHhwAdiSpec<T> {
    let c = T::from_f64;
    HaentjensInthoutHhwAdiSpec {
        spot: c(100.) + x[0],
        strike: c(100.) + x[1],
        expiry: c(1.),
        initial_var_v0: c(0.04),
        mean_rev_kappa_v: c(1.),
        long_var_theta_v: c(0.04),
        vol_of_vol_sigma_v: c(0.3) + x[2],
        initial_rate_r0: c(0.03),
        rate_mean_rev_kappa_r: c(0.1),
        rate_vol_sigma_r: c(0.01),
        corr_spot_vol: c(0.2),
        corr_spot_rate: c(0.3) + x[3],
    }
}

#[test]
fn hhw_report_respects_independent_rates_and_zero_expiry() {
    let mut s = hhw_call_input([0.; 4]);
    s.corr_spot_vol = -0.7;
    // Independent Little Heston Trap inversion times the Gaussian
    // transform for the integrated rate.
    for (vol, rho, reference) in [(0., 0.3, 9.124442371228014), (0.03, 0., 9.150320996563437)] {
        s.rate_vol_sigma_r = vol;
        s.corr_spot_rate = rho;
        let v = evaluate_haentjens_inthout_heston_hull_white_adi(&s);
        assert_eq!(v.stochastic_rate_corr_uplift, 0.);
        assert!((v.hhw_adi_call_price - reference).abs() < 1e-8);
    }
    s.expiry = 0.;
    let v = evaluate_haentjens_inthout_heston_hull_white_adi(&s);
    assert_eq!(v.hhw_adi_call_price, 0.);
    assert_eq!(v.hybrid_total_forward_variance, 0.);
}

#[test]
fn hhw_report_deterministic_variance_integrates_equity_bond_covariance() {
    let mut s = hhw_call_input([0.; 4]);
    s.vol_of_vol_sigma_v = 0.;
    s.rate_vol_sigma_r = 0.03;
    // Independently integrate v(t) + b(t)^2 + 2 rho b(t) sqrt(v(t)),
    // where b(t) is the absolute bond volatility to expiry.
    for (v0, k, theta, reference) in [
        (0.04, 1., 0.04, 9.606292926620092),
        (0.01, 3., 0.16, 14.81316947566918),
    ] {
        s.initial_var_v0 = v0;
        s.mean_rev_kappa_v = k;
        s.long_var_theta_v = theta;
        let v = evaluate_haentjens_inthout_heston_hull_white_adi(&s);
        assert!((v.hhw_adi_call_price - reference).abs() < 5e-12, "{v:?}");
    }
}

#[test]
fn hhw_report_prices_the_rate_correlation_and_preserves_four_derivatives() {
    let x = [0.002, -0.001, 0.003, -0.002];
    let price =
        |x| evaluate_haentjens_inthout_heston_hull_white_adi(&hhw_call_input(x)).hhw_adi_call_price;
    let v = evaluate_haentjens_inthout_heston_hull_white_adi(&hhw_call_input(std::array::from_fn(
        |i| Dual::<4>::variable(x[i], i),
    )));
    // Fourier transform in log-forward and a one-dimensional implicit
    // variance solve (680 variance nodes, 240 frequencies and 240 steps).
    assert!((v.hhw_adi_call_price.val - 9.109795).abs() < 0.001, "{v:?}");
    assert!((v.stochastic_rate_corr_uplift.val - 0.055636).abs() < 0.001);
    for i in 0..4 {
        let mut up = x;
        let mut dn = x;
        up[i] += 1e-5;
        dn[i] -= 1e-5;
        let fd = (price(up) - price(dn)) / 2e-5;
        let ad = v.hhw_adi_call_price.d[i];
        assert!((fd - ad).abs() < 1e-5, "lane {i} {fd} vs {ad}");
    }
}

#[test]
fn hhw_report_resolves_the_accessible_variance_boundary() {
    // Implicit variance/Fourier control as above. Feller ratios are
    // 0.0625 and 0.16, so the square-root covariance vanishes at the edge.
    for (strike, t, rate, vol, sv, sr, reference) in [
        (100., 0.5, 0.01, 0.8, -0.6, 0.6, 4.86970536),
        (90., 1., -0.01, 0.5, 0.6, -0.6, 10.98724951),
    ] {
        let s = HaentjensInthoutHhwAdiSpec {
            strike,
            expiry: t,
            initial_rate_r0: rate,
            vol_of_vol_sigma_v: vol,
            corr_spot_vol: sv,
            corr_spot_rate: sr,
            rate_mean_rev_kappa_r: 0.2,
            mean_rev_kappa_v: 0.5,
            rate_vol_sigma_r: 0.06,
            ..hhw_call_input([0.; 4])
        };
        let v = evaluate_haentjens_inthout_heston_hull_white_adi(&s);
        assert!((v.hhw_adi_call_price - reference).abs() < 0.004, "{v:?}");
    }
}

#[test]
fn hhw_report_joins_the_deterministic_limit_with_active_vol_of_vol() {
    let v = evaluate_haentjens_inthout_heston_hull_white_adi(&hhw_call_input([
        Dual::<1>::from_value(0.),
        Dual::from_value(0.),
        Dual::variable(-0.3, 0),
        Dual::from_value(0.),
    ]));
    let price = |xi: f64| {
        evaluate_haentjens_inthout_heston_hull_white_adi(&hhw_call_input([0., 0., xi - 0.3, 0.]))
            .hhw_adi_call_price
    };
    let p0 = price(0.);
    let h = 1e-4;
    assert!((v.hhw_adi_call_price.val - p0).abs() < 1e-12);
    let tangent = (4. * (price(h) - p0) - (price(2. * h) - p0)) / (2. * h);
    assert!(
        (v.hhw_adi_call_price.d[0] - tangent).abs() < 1e-5,
        "{v:?} vs {tangent}"
    );
}

fn rannacher_call(spot: f64, strike: f64, vol: f64, t: f64) -> RannacherSinhPdeSpec {
    RannacherSinhPdeSpec {
        spot,
        strike,
        volatility: vol,
        expiry: t,
        risk_free_rate: 0.02,
        dividend_yield: 0.01,
        n_space: 121,
        n_time: 96,
        is_call: true,
        rannacher_steps: 2,
        sinh_concentration: 0.15,
    }
}

#[test]
fn rannacher_sinh_respects_expiry_and_deterministic_carry() {
    for (t, vol) in [(0., 0.2), (1., 0.)] {
        let v = solve_rannacher_crank_nicolson_sinh_pde(&rannacher_call(105., 100., vol, t));
        assert_eq!(v.pde_price, v.analytical_bs_price);
        assert_eq!(v.grid_delta, (-0.01 * t).exp());
        assert_eq!(v.grid_gamma, 0.);
    }
}

#[test]
fn rannacher_sinh_resolves_the_atm_heat_kernel_in_arbitrary_cash_units() {
    for k in [1e-170, 1., 1e170] {
        for vol in [1e-8, 0.2] {
            let s = RannacherSinhPdeSpec {
                risk_free_rate: 0.,
                dividend_yield: 0.,
                ..rannacher_call(k, k, vol, 1.)
            };
            let v = solve_rannacher_crank_nicolson_sinh_pde(&s);
            let d = 0.5 * vol;
            assert!(
                (v.pde_price / v.analytical_bs_price - 1.).abs() < 5e-4,
                "{s:?} {v:?}"
            );
            assert!(
                (v.grid_delta - ql_math::norm_cdf(d)).abs() < 1e-4,
                "{s:?} {v:?}"
            );
            assert!(
                (v.grid_gamma * k * vol - ql_math::norm_pdf(d)).abs() < 5e-4,
                "{s:?} {v:?}"
            );
        }
    }
}

#[test]
fn rannacher_sinh_uses_the_same_rollback_for_calls_and_puts() {
    let s = rannacher_call(97., 100., 0.18, 1.3);
    let c = solve_rannacher_crank_nicolson_sinh_pde(&s);
    let p = solve_rannacher_crank_nicolson_sinh_pde(&RannacherSinhPdeSpec {
        is_call: false,
        ..s
    });
    let dq = (-s.dividend_yield * s.expiry).exp();
    let df = (-s.risk_free_rate * s.expiry).exp();
    assert!((c.pde_price - p.pde_price - s.spot * dq + s.strike * df).abs() < 2e-13);
    assert!((c.grid_delta - p.grid_delta - dq).abs() < 2e-13);
    assert_eq!(c.grid_gamma, p.grid_gamma);
    assert!(c.abs_pricing_error < 0.003);
    assert!(c.abs_pricing_error > 1e-12);
}

#[test]
fn rannacher_high_variance_and_wings_retain_the_heat_kernel() {
    for (x, vol) in [(0., 6.), (0., 2.), (-1.8, 0.2), (1.8, 0.2)] {
        let s = RannacherSinhPdeSpec {
            risk_free_rate: 0.,
            dividend_yield: 0.,
            is_call: x <= 0.,
            ..rannacher_call(f64::exp(x), 1., vol, 1.)
        };
        let v = solve_rannacher_crank_nicolson_sinh_pde(&s);
        let d = x / vol + vol * 0.5;
        let delta = if s.is_call {
            ql_math::norm_cdf(d)
        } else {
            -ql_math::norm_cdf(-d)
        };
        let gamma = ql_math::norm_pdf(d) / vol / s.spot;
        assert!(
            (v.pde_price / v.analytical_bs_price - 1.).abs() < 5e-4,
            "{s:?} {v:?}"
        );
        assert!((v.grid_delta / delta - 1.).abs() < 5e-4, "{s:?} {v:?}");
        assert!((v.grid_gamma / gamma - 1.).abs() < 5e-3, "{s:?} {v:?}");
    }
}

#[test]
fn rannacher_interpolated_greeks_match_the_spot_jet() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    for (log_f, sd) in [
        (0., 0.2),
        (0.012, 0.2),
        (-0.49, 0.2),
        (0.21, 2.4),
        (0., 3.2),
    ] {
        let v = solve_rannacher_crank_nicolson_sinh_pde(&RannacherSinhPdeSpec {
            spot: Dual2::variable(100. * f64::exp(log_f), 0),
            strike: c(100.),
            volatility: c(sd),
            expiry: c(1.),
            risk_free_rate: c(0.),
            dividend_yield: c(0.),
            n_space: 31,
            n_time: 8,
            is_call: true,
            rannacher_steps: 2,
            sinh_concentration: c(0.15),
        });
        assert!(
            (v.grid_delta.val - v.pde_price.d1[0]).abs() < 2e-11,
            "{v:?}"
        );
        assert!(
            (v.grid_gamma.val - v.pde_price.d2[0][0]).abs() < 2e-11,
            "{v:?}"
        );
    }
}

fn lsm_input(scale: f64) -> GlassermanLsmDualUpperBoundSpec {
    GlassermanLsmDualUpperBoundSpec {
        spot_price: 95. * scale,
        strike_price: 100. * scale,
        risk_free_rate: 0.06,
        volatility: 0.22,
        maturity_years: 1.,
        shock_paths_t1: [-1.35, -0.75, -0.25, 0.25, 0.75, 1.35],
        shock_paths_t2: [-0.95, 0.85, -0.45, 0.45, -0.85, 0.95],
    }
}

#[test]
fn glasserman_rogers_uses_a_stopped_european_martingale() {
    // Independent SVD fits of the ITM paths, dropping each path before
    // choosing its exercise date. The exercise gain is in time-zero cash.
    for scale in [1e-170, 1., 1e170] {
        let v = evaluate_glasserman_lsm_and_rogers_dual_bound(&lsm_input(scale));
        for (actual, expected) in [
            (v.european_put_mc_price, 7.2055841297249685),
            (v.european_put_bs_exact, 7.879729800803133),
            (v.lsm_primal_lower_bound, 5.81005932738071),
            (v.lsm_control_variate_price, 8.272327987593117),
            (v.rogers_dual_upper_bound, 8.46044604671813),
            (v.early_exercise_premium, 0.3925981867899839),
            (v.primal_dual_duality_gap, 0.18811805912501356),
        ] {
            assert!(
                (actual / scale - expected).abs() < 2e-11,
                "{scale} {actual} vs {expected}"
            );
        }
        let mut changed = lsm_input(scale);
        changed.shock_paths_t2 = [0.; 6];
        let z = evaluate_glasserman_lsm_and_rogers_dual_bound(&changed);
        assert_eq!(v.rogers_dual_upper_bound, z.rogers_dual_upper_bound);
    }
}

#[test]
fn glasserman_rogers_never_exercises_a_negative_rate_put_prematurely() {
    let v = evaluate_glasserman_lsm_and_rogers_dual_bound(&GlassermanLsmDualUpperBoundSpec {
        risk_free_rate: -0.05,
        ..lsm_input(1.)
    });
    assert_eq!(v.lsm_primal_lower_bound, v.european_put_mc_price);
    assert_eq!(v.lsm_control_variate_price, v.european_put_bs_exact);
    assert_eq!(v.rogers_dual_upper_bound, v.european_put_bs_exact);
    assert_eq!(v.primal_dual_duality_gap, 0.);
}

#[test]
fn glasserman_rogers_allows_immediate_exercise_and_zero_duality_gap() {
    for (maturity, volatility) in [(0., 0.22), (1., 0.), (1., 0.22)] {
        let v = evaluate_glasserman_lsm_and_rogers_dual_bound(&GlassermanLsmDualUpperBoundSpec {
            spot_price: 80.,
            risk_free_rate: 0.05,
            maturity_years: maturity,
            volatility,
            ..lsm_input(1.)
        });
        assert!((v.lsm_primal_lower_bound - 20.).abs() < 1e-13, "{v:?}");
        assert!((v.lsm_control_variate_price - 20.).abs() < 1e-13);
        assert!((v.rogers_dual_upper_bound - 20.).abs() < 1e-13);
        assert_eq!(v.primal_dual_duality_gap, 0.);
    }
}
