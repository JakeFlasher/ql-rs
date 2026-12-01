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
