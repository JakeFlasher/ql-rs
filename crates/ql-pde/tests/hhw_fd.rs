use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_models::{HestonParams, heston_cos_price};
use ql_pde::{HhwDynamics, HhwFdConfig, PdeError, price_hhw_european};
use ql_time::Date;

fn dynamics() -> HhwDynamics {
    HhwDynamics {
        spot: 100.,
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        vol_of_vol: 0.5,
        rate_reversion: 0.12,
        rate_vol: 0.025,
        rho_sv: -0.65,
        rho_sr: 0.,
        rho_vr: 0.,
    }
}
fn grid(n: usize) -> HhwFdConfig {
    HhwFdConfig {
        nx: 20 * n + 1,
        nv: 6 * n + 1,
        nr: 4 * n + 1,
        nt: 12 * n,
        damping_steps: 2,
    }
}
fn flat(rate: f64) -> FlatForwardCurve {
    FlatForwardCurve::new(Date::EPOCH, rate)
}
fn close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() < tolerance,
        "{value} vs {expected}, tolerance {tolerance}"
    );
}

#[test]
fn stochastic_variance_and_stochastic_rates_refine_to_hhw_references() {
    let (r, q) = (flat(0.02), flat(0.01));
    let solve =
        |m: &HhwDynamics, k, n| price_hhw_european(m, &grid(n), k, 2., true, &r, &q).unwrap();
    // AnalyticHestonHullWhiteEngine at zero equity/rate and variance/rate correlations.
    let oracle = 10.9108925137261;
    let coarse = solve(&dynamics(), 100., 1).price;
    let fine = solve(&dynamics(), 100., 3).price;
    assert!((fine - oracle).abs() < (coarse - oracle).abs() / 3.);
    close(fine, oracle, 0.04);
    // Nonzero equity/rate correlation: QuantLib deb55dc 160x48x28, 80 HV steps
    // with two damping steps, 2-D control variate off. The meshes are not identical.
    for (rho, [pv, delta, gamma]) in [
        (
            -0.4,
            [3.97162370380223, 0.38893887992492, 0.0225931628167606],
        ),
        (
            0.4,
            [5.00184792839552, 0.404588772152812, 0.0191750834116302],
        ),
    ] {
        let v = solve(
            &HhwDynamics {
                rho_sr: rho,
                ..dynamics()
            },
            115.,
            3,
        );
        close(v.price, pv, 0.05);
        close(v.delta, delta, 0.005);
        close(v.gamma, gamma, 0.001);
    }
}

#[test]
fn two_dimensional_limits_match_independent_prices_and_greeks() {
    let (r, q) = (flat(0.02), flat(0.01));
    let m = HhwDynamics {
        rate_vol: 0.,
        ..dynamics()
    };
    let c = grid(4);
    let v = price_hhw_european(&m, &c, 103., 2., true, &r, &q).unwrap();
    let heston = heston_cos_price(
        100.,
        103.,
        2.,
        0.02,
        0.01,
        &HestonParams {
            v0: m.v0,
            theta: m.theta,
            kappa: m.kappa,
            sigma_v: m.vol_of_vol,
            rho: m.rho_sv,
        },
        512,
        16.,
        true,
    );
    close(v.price, heston, 0.03);
    assert_eq!(v.grid_nodes, c.nx * c.nv);

    // Constant variance and zero rate mean reversion, with a nonflat curve
    // initially at negative rates. B(s,T)=T-s gives this exact integrated variance.
    let t = 1.5;
    let r = DiscountCurve::new(
        Date::EPOCH,
        vec![0.413, t],
        vec![(0.03 * 0.413_f64).exp(), (-0.008 * t).exp()],
    );
    let q = flat(-0.005);
    let m = HhwDynamics {
        rate_reversion: 0.,
        rate_vol: 0.06,
        vol_of_vol: 0.,
        rho_sv: 0.,
        rho_sr: 0.5,
        ..dynamics()
    };
    let k = 103.;
    let df = r.discount_factor(t);
    let dq = q.discount_factor(t);
    let sd = (m.v0 * t
        + (m.rate_vol * t).powi(2) * t / 3.
        + m.rho_sr * m.v0.sqrt() * m.rate_vol * t * t)
        .sqrt();
    let d1 = (m.spot * dq / (k * df)).ln() / sd + sd / 2.;
    let d2 = d1 - sd;
    let call = m.spot * dq * ql_math::norm_cdf(d1) - k * df * ql_math::norm_cdf(d2);
    let parity = m.spot * dq - k * df;
    let delta = dq * ql_math::norm_cdf(d1);
    let gamma = dq * ql_math::norm_pdf(d1) / (m.spot * sd);
    let mut prices = [0.; 2];
    for (i, is_call) in [true, false].into_iter().enumerate() {
        let v = price_hhw_european(&m, &c, k, t, is_call, &r, &q).unwrap();
        assert_eq!(v.grid_nodes, c.nx * c.nr);
        close(v.price, if is_call { call } else { call - parity }, 0.02);
        close(v.delta, if is_call { delta } else { delta - dq }, 0.002);
        close(v.gamma, gamma, 0.0003);
        prices[i] = v.price;
    }
    close(prices[0] - prices[1], parity, 0.002);
}

#[test]
fn variance_rate_correlation_matches_conditional_monte_carlo() {
    // Independent conditional Gaussian MC in equity and rates given the variance
    // Brownian driver. 240000 antithetic pairs, 1024 Lamperti-implicit CIR steps.
    // MC SEs 0.00076 and 0.00022; changing from 256 to 1024 steps moves each
    // by <0.0007. Tolerances include finite differences on this coarse mesh.
    let (r, q) = (flat(0.02), flat(0.01));
    let mut prices = [0.; 2];
    for (i, (vr, oracle)) in [(0.65, 3.58753181), (-0.65, 3.18237429)]
        .into_iter()
        .enumerate()
    {
        let m = HhwDynamics {
            v0: 0.09,
            theta: 0.09,
            rate_vol: 0.07,
            vol_of_vol: 0.35,
            rho_sv: -0.3,
            rho_sr: 0.4,
            rho_vr: vr,
            ..dynamics()
        };
        prices[i] = price_hhw_european(&m, &grid(3), 150., 1.5, true, &r, &q)
            .unwrap()
            .price;
        close(prices[i], oracle, 0.04);
    }
    close(prices[0] - prices[1], 0.40515752, 0.012);
}

#[test]
fn terminal_determinism_domain_and_work_guards() {
    let (r, q) = (flat(0.02), flat(0.01));
    let m = dynamics();
    let c = grid(2);
    let v = price_hhw_european(&m, &c, 105., 0., false, &r, &q).unwrap();
    assert_eq!((v.price, v.delta, v.gamma), (5., -1., 0.));
    let v = price_hhw_european(&m, &c, 100., 0., true, &r, &q).unwrap();
    assert!(v.gamma.is_nan());
    let det = HhwDynamics {
        v0: 0.,
        theta: 0.,
        rate_vol: 0.,
        ..m
    };
    for call in [true, false] {
        let v = price_hhw_european(&det, &c, 101., 2., call, &r, &q).unwrap();
        let pv = 100. * q.discount_factor(2.) - 101. * r.discount_factor(2.);
        close(v.price, if call { pv } else { 0. }, 1e-12);
        close(
            v.delta,
            if call { q.discount_factor(2.) } else { 0. },
            1e-14,
        );
        assert_eq!(v.gamma, 0.);
    }
    let bad = HhwDynamics {
        rho_sv: -0.65,
        rho_sr: 0.65,
        rho_vr: 0.8,
        ..m
    };
    assert!(matches!(
        price_hhw_european(&bad, &c, 100., 1., true, &r, &q),
        Err(PdeError::NonPsdCorrelation)
    ));
    assert!(
        price_hhw_european(
            &m,
            &HhwFdConfig {
                nx: usize::MAX,
                ..c
            },
            100.,
            1.,
            true,
            &r,
            &q
        )
        .is_err()
    );
    assert!(
        price_hhw_european(
            &m,
            &c,
            100.,
            1.,
            true,
            &r,
            &FlatForwardCurve::new(Date::from_days(1), 0.01)
        )
        .is_err()
    );
}

#[test]
fn hhw_joint_strip_reproduces_cash_and_stock_across_long_maturities() {
    use ql_pde::{HhwExercise, HhwOption, price_hhw_strike_strip};
    // Briani et al., arXiv:1503.03705, Table 10, semi-closed-form column.
    let m = HhwDynamics {
        kappa: 0.3,
        vol_of_vol: 0.9,
        rate_reversion: 1.,
        rate_vol: 0.2,
        rho_sv: -0.5,
        ..dynamics()
    };
    let strikes = [70., 100., 140.];
    let cfg = HhwFdConfig {
        nx: 41,
        nv: 17,
        nr: 9,
        nt: 30,
        damping_steps: 2,
    };
    let expiry = 25.;
    let [calls, puts] = [true, false].map(|is_call| {
        let o = HhwOption {
            expiry,
            strike: 100.,
            is_call,
            exercise: HhwExercise::European,
            dividends: &[],
        };
        price_hhw_strike_strip(&m, &cfg, &o, &strikes, &flat(0.04), &flat(0.03)).unwrap()
    });
    let dq = (-0.03 * expiry).exp();
    let dr = (-0.04 * expiry).exp();
    for (i, reference) in [28.969593, 24.255944, 19.601699].into_iter().enumerate() {
        close(calls[i].price, reference, 0.09);
        close(
            calls[i].price - puts[i].price,
            m.spot * dq - strikes[i] * dr,
            0.025,
        );
        close(calls[i].delta - puts[i].delta, dq, 0.001);
    }
}

#[test]
fn hhw_forward_atm_resolves_small_variance_under_large_carry() {
    let (r, q) = (flat(0.03), flat(0.));
    let g = HhwFdConfig::default();
    for (v0, theta, kappa, t) in [
        (0.0001, 0.0001, 1.5, 15.),
        (0.04, 0., 40., 15.),
        (0., 0.04, 0.1, 1.),
    ] {
        let m = HhwDynamics {
            v0,
            theta,
            kappa,
            vol_of_vol: 0.,
            rate_vol: 0.,
            ..dynamics()
        };
        let k = m.spot / r.discount_factor(t);
        let b = -(-kappa * t).exp_m1() / kappa;
        let sd = (v0 * b + theta * (t - b)).sqrt();
        let delta = ql_math::norm_cdf(0.5 * sd);
        let value = m.spot * (2. * delta - 1.);
        let call = price_hhw_european(&m, &g, k, t, true, &r, &q).unwrap();
        close(call.price, value, 0.01);
        close(call.delta, delta, 0.001);
    }
}

#[test]
fn vanishing_vol_of_vol_and_its_tangent_share_the_mean_variance_path() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let t = 0.1;
    let k = 100. * (0.03_f64 * t).exp();
    let g = grid(2);
    let common = HhwDynamics {
        v0: 0.,
        theta: 0.04,
        kappa: 1.5,
        vol_of_vol: 0.,
        rate_vol: 0.,
        ..dynamics()
    };
    let m = HhwDynamics {
        spot: c(common.spot),
        v0: c(common.v0),
        theta: c(common.theta),
        kappa: c(common.kappa),
        vol_of_vol: Dual::variable(0., 0),
        rate_vol: c(0.),
        rate_reversion: c(common.rate_reversion),
        rho_sv: c(common.rho_sv),
        rho_sr: c(0.),
        rho_vr: c(0.),
    };
    let risk = FlatForwardCurve::new(Date::EPOCH, c(0.03));
    let carry = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let ad = price_hhw_european(&m, &g, c(k), t, true, &risk, &carry)
        .unwrap()
        .price;
    let price = |vol_of_vol| {
        price_hhw_european(
            &HhwDynamics {
                vol_of_vol,
                ..common
            },
            &g,
            k,
            t,
            true,
            &flat(0.03),
            &flat(0.),
        )
        .unwrap()
        .price
    };
    let h = 1e-6;
    close(ad.val, price(0.), 1e-12);
    close(price(1e-9), ad.val, 1e-9);
    close(
        ad.d[0],
        (4. * price(h) - price(2. * h) - 3. * price(0.)) / (2. * h),
        1e-6,
    );
}

#[test]
fn rising_variance_covariance_has_no_second_initial_variance_derivative() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let g = grid(1);
    let r = FlatForwardCurve::new(Date::EPOCH, c(0.03));
    let q = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let m = HhwDynamics {
        spot: c(100.),
        v0: Dual2::variable(0., 0),
        kappa: c(1.5),
        theta: c(0.04),
        vol_of_vol: c(0.),
        rate_reversion: c(0.1),
        rate_vol: c(0.05),
        rho_sv: c(0.),
        rho_sr: c(0.5),
        rho_vr: c(0.),
    };
    let price = |p| price_hhw_european(&p, &g, c(100.), 1., true, &r, &q);
    // The second v0 derivative of sqrt(v(t)) diverges as t^(-3/2).
    assert!(matches!(price(m), Err(PdeError::InvalidParameters(_))));
    assert!(price(HhwDynamics { rho_sr: c(0.), ..m }).is_ok());
    assert!(
        price(HhwDynamics {
            spot: Dual2::variable(100., 0),
            v0: c(0.),
            ..m
        })
        .is_ok()
    );
}

#[test]
fn narrow_plain_european_prices_and_spot_derivatives_scale_with_diffusion() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let cfg = HhwFdConfig {
        nx: 241,
        nt: 120,
        nv: 1,
        nr: 1,
        damping_steps: 2,
    };
    for vol in [1e-6_f64, 1e-10, 1e-14] {
        let m = HhwDynamics {
            spot: Dual2::variable(100., 0),
            v0: c(vol * vol),
            theta: c(vol * vol),
            kappa: c(0.),
            vol_of_vol: c(0.),
            rate_reversion: c(0.),
            rate_vol: c(0.),
            rho_sv: c(0.),
            rho_sr: c(0.),
            rho_vr: c(0.),
        };
        for call in [true, false] {
            let v = price_hhw_european(&m, &cfg, c(100.), 1., call, &curve, &curve).unwrap();
            // The Black ATM small-width limits are phi(0), signed 1/2, phi(0).
            let width = 100. * vol;
            close(v.price.val / width, ql_math::norm_pdf(0.), 5e-5);
            close(v.delta.val, if call { 0.5 } else { -0.5 }, 1e-6);
            close(v.gamma.val * width, ql_math::norm_pdf(0.), 5e-5);
            close(v.price.d1[0], v.delta.val, 1e-10);
            close(v.price.d2[0][0] * width, v.gamma.val * width, 1e-10);
        }
    }
}

#[test]
fn damped_one_dimensional_strips_keep_the_center_and_distant_wings() {
    use ql_pde::{HhwExercise, HhwOption, price_hhw_strike_strip};
    let cfg = HhwFdConfig {
        nx: 241,
        nt: 80,
        nv: 1,
        nr: 1,
        damping_steps: 2,
    };
    let curve = flat(0.);
    let strikes = [60., 80., 95., 100., 105., 120., 140.];
    for vol in [1e-2_f64, 1e-4, 1e-8] {
        let m = HhwDynamics {
            v0: vol * vol,
            theta: vol * vol,
            vol_of_vol: 0.,
            rate_vol: 0.,
            ..dynamics()
        };
        for is_call in [true, false] {
            let o = HhwOption {
                strike: 100.,
                expiry: 1.,
                is_call,
                exercise: HhwExercise::European,
                dividends: &[],
            };
            let values = price_hhw_strike_strip(&m, &cfg, &o, &strikes, &curve, &curve).unwrap();
            let width = vol * m.spot;
            for (v, k) in values.iter().zip(strikes) {
                let target = ql_vol::black_scholes_price(m.spot, k, vol, 1., 0., 0., is_call);
                assert!(v.price >= 0.);
                close(v.price, target, width * 0.002 + 5e-12);
                assert_eq!(v.grid_nodes, cfg.nx);
            }
            close(values[3].gamma * width, ql_math::norm_pdf(0.5 * vol), 0.002);
        }
    }
}

#[test]
fn narrow_forward_grid_covers_the_fixed_spot_theta_observation() {
    let vol = 1e-10;
    let m = HhwDynamics {
        v0: vol * vol,
        theta: vol * vol,
        vol_of_vol: 0.,
        rate_vol: 0.,
        ..dynamics()
    };
    let cfg = HhwFdConfig {
        nx: 301,
        nt: 120,
        nv: 1,
        nr: 1,
        damping_steps: 2,
    };
    let h = 0.99 / 365.;
    for r in [-0.05_f64, 0.05] {
        let k = m.spot * r.exp();
        for call in [true, false] {
            let v = price_hhw_european(&m, &cfg, k, 1., call, &flat(r), &flat(0.)).unwrap();
            let price = |t| ql_vol::black_scholes_price(m.spot, k, vol, t, r, 0., call);
            close(v.price, price(1.), 2e-12);
            close(v.theta.unwrap(), (price(1. - h) - price(1.)) / h, 2e-9);
        }
    }
}
