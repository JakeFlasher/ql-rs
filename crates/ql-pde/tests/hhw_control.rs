use ql_curves::{DiscountCurve, FlatForwardCurve};
use ql_pde::*;
use ql_time::Date;

fn market(rate_vol: f64) -> HhwDynamics {
    HhwDynamics {
        spot: 100.,
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        vol_of_vol: 0.5,
        rate_reversion: 0.12,
        rate_vol,
        rho_sv: -0.65,
        rho_sr: 0.2,
        rho_vr: 0.,
    }
}
fn cfg() -> HhwFdConfig {
    HhwFdConfig {
        nx: 61,
        nv: 19,
        nr: 11,
        nt: 32,
        damping_steps: 2,
    }
}
fn option() -> HhwOption<'static> {
    HhwOption {
        strike: 95.,
        expiry: 1.,
        is_call: false,
        exercise: HhwExercise::European,
        dividends: &[],
    }
}
fn flat(x: f64) -> FlatForwardCurve {
    FlatForwardCurve::new(Date::EPOCH, x)
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} != {y}, tolerance {tol}");
}

#[test]
fn european_without_stochastic_rates_recovers_heston_reference() {
    let (r, q) = (flat(0.05), flat(0.));
    let ks = [95., 85., 115., 95.];
    // AnalyticHestonEngine (164-point integral), QuantLib deb55dc. At zero
    // kappa the separate reference is a Lewis integral of the one-factor CF.
    for (kappa, expected) in [
        (
            1.5,
            [3.781186950231893, 1.938872868080387, 12.29933982108403],
        ),
        (
            0.,
            [3.492423865654146, 2.063261532903395, 11.31729734290725],
        ),
    ] {
        let m = HhwDynamics {
            kappa,
            ..market(0.)
        };
        let c = price_hhw_controlled_strip(&m, &cfg(), &option(), &ks, &r, &q).unwrap();
        let raw = price_hhw_strike_strip(&m, &cfg(), &option(), &ks, &r, &q).unwrap();
        for ((v, u), p) in c.iter().zip(raw).zip(expected.into_iter().cycle()) {
            assert_eq!(v.raw, u);
            close(v.price, p, 5e-8);
            close(v.raw.price + v.correction, v.price, 2e-14);
        }
        assert_eq!(c[0], c[3]);
    }
}

#[test]
fn deterministic_variance_control_integrates_reversion_and_nonflat_carry() {
    let t = 1.75;
    let r = DiscountCurve::new(Date::EPOCH, vec![0.5, t], vec![1.01, 0.98]);
    let q = DiscountCurve::new(Date::EPOCH, vec![0.3, t], vec![0.999, 0.99]);
    let m = HhwDynamics {
        rate_vol: 0.,
        vol_of_vol: 0.,
        v0: 0.07,
        theta: 0.03,
        kappa: 1.2,
        ..market(0.)
    };
    let o = HhwOption {
        expiry: t,
        is_call: true,
        ..option()
    };
    let b = -(-m.kappa * t).exp_m1() / m.kappa;
    let sd = (m.theta * t + (m.v0 - m.theta) * b).sqrt();
    let (a, k) = (m.spot * 0.99, o.strike * 0.98);
    let d = (a / k).ln() / sd - sd / 2.;
    let expected = a * ql_math::norm_cdf(d + sd) - k * ql_math::norm_cdf(d);
    let v = price_hhw_controlled_option(&m, &cfg(), &o, &r, &q).unwrap();
    close(v.price, expected, 1e-12);
    let maturity =
        price_hhw_controlled_option(&m, &cfg(), &HhwOption { expiry: 0., ..o }, &r, &q).unwrap();
    assert_eq!(maturity.correction, 0.);
    assert_eq!(maturity.raw.price, maturity.price);
}

#[test]
fn cash_and_american_target_use_european_no_cash_control() {
    let (r, q) = (flat(0.05), flat(0.));
    let m = market(0.025);
    let g = cfg();
    let cash = [HhwCashDividend {
        time: 179. / 365.,
        amount: 12.,
    }];
    let o = HhwOption {
        exercise: HhwExercise::American { from: 0. },
        dividends: &cash,
        ..option()
    };
    let result = price_hhw_controlled_option(&m, &g, &o, &r, &q).unwrap();
    let fd = price_hhw_european(&market(0.), &g, 95., 1., false, &r, &q).unwrap();
    close(result.correction, 3.781186950231893 - fd.price, 5e-8);
    assert_eq!(result.raw, price_hhw_option(&m, &g, &o, &r, &q).unwrap());
    assert!(price_hhw_controlled_strip(&m, &g, &o, &[95., 85.], &r, &q).is_err());
    // Compiled current C++ FD engine + Heston CV, no discrete cash.
    let b = HhwOption {
        exercise: HhwExercise::Bermudan(&[179. / 365.]),
        ..option()
    };
    let strip = price_hhw_controlled_strip(&m, &g, &b, &[95., 85., 115.], &r, &q).unwrap();
    for (v, p) in strip
        .iter()
        .zip([3.979204688138867, 2.008226037291932, 13.69421920763705])
    {
        close(v.price, p, 0.035);
    }
}
