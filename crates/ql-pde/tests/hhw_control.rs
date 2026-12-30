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

#[test]
fn controlled_prices_and_greeks_respect_immediate_exercise() {
    let (r, q) = (flat(0.10), flat(0.));
    let m = HhwDynamics {
        v0: 0.01,
        theta: 0.01,
        vol_of_vol: 0.,
        rho_sv: 0.,
        rho_sr: 0.,
        ..market(0.)
    };
    let g = HhwFdConfig {
        nx: 31,
        nv: 9,
        nr: 7,
        nt: 12,
        damping_steps: 2,
    };
    let o = HhwOption {
        strike: 170.,
        expiry: 3.,
        exercise: HhwExercise::American { from: 0. },
        ..option()
    };
    let put = price_hhw_controlled_option(&m, &g, &o, &r, &q).unwrap();
    let bermudan = HhwOption {
        exercise: HhwExercise::Bermudan(&[0.]),
        ..o
    };
    let strip = price_hhw_controlled_strip(&m, &g, &bermudan, &[170., 170.], &r, &q).unwrap();
    // The control corrects continuation. The exercise payoff remains K - S.
    for v in [put, strip[0], strip[1]] {
        close(v.price, 70., 1e-12);
        close(v.price, v.raw.price + v.correction, 1e-12);
        let g = v.greeks;
        assert_eq!((g.delta, g.gamma, g.dv0, g.vega), (-1., 0., 0., 0.));
        close(g.delta, v.raw.delta + g.delta_correction, 1e-12);
        close(g.gamma, v.raw.gamma + g.gamma_correction, 1e-12);
        close(g.dv0, g.raw_dv0 + g.dv0_correction, 1e-12);
    }
    let later = HhwOption {
        exercise: HhwExercise::Bermudan(&[1.]),
        ..o
    };
    assert!(
        price_hhw_controlled_option(&m, &g, &later, &r, &q)
            .unwrap()
            .price
            < 70.
    );
}

#[test]
fn controlled_greeks_recover_heston_reference_and_improve_hhw_greeks() {
    use ql_models::{CosHestonEngine, HestonParams};

    let (r, q) = (flat(0.05), flat(0.01));
    let ks = [85., 95., 100., 115.];
    let coarse = HhwFdConfig {
        nx: 41,
        nv: 15,
        nr: 9,
        nt: 24,
        damping_steps: 2,
    };
    // Independent kappa=0 put prices from the Lewis half-moment integral.
    // Trapezoidal integration on [0, 600] agrees at steps 0.05 and 0.025.
    let zero_kappa_puts = [
        2.1398041842661115,
        3.632084507113433,
        4.727831644134639,
        12.062873717792257,
    ];
    let hs = 1e-4;
    let hv = 1e-6;
    for (kappa, is_call) in [(1.5, false), (1.5, true), (0., false)] {
        // The characteristic function decays more slowly without mean reversion.
        let cos = CosHestonEngine {
            n_terms: if kappa == 0. { 4096 } else { 1024 },
            l_trunc: 24.,
        };
        let m = HhwDynamics {
            kappa,
            ..market(0.)
        };
        let opt = HhwOption {
            is_call,
            ..option()
        };
        let strip = price_hhw_controlled_strip(&m, &coarse, &opt, &ks, &r, &q).unwrap();
        let hp = |v0| HestonParams {
            v0,
            kappa: m.kappa,
            theta: m.theta,
            sigma_v: m.vol_of_vol,
            rho: m.rho_sv,
        };
        let p0 = cos.price_strikes(&hp(m.v0), m.spot, 0.05, 0.01, 1., &ks, is_call);
        let p_sp = cos.price_strikes(&hp(m.v0), m.spot + hs, 0.05, 0.01, 1., &ks, is_call);
        let p_sm = cos.price_strikes(&hp(m.v0), m.spot - hs, 0.05, 0.01, 1., &ks, is_call);
        let p_vp = cos.price_strikes(&hp(m.v0 + hv), m.spot, 0.05, 0.01, 1., &ks, is_call);
        let p_vm = cos.price_strikes(&hp(m.v0 - hv), m.spot, 0.05, 0.01, 1., &ks, is_call);
        for (i, v) in strip.iter().enumerate() {
            let g = v.controlled_greeks();
            assert_eq!(g, v.greeks);
            let ref_delta = (p_sp[i] - p_sm[i]) / (2. * hs);
            let ref_gamma = (p_sp[i] - 2. * p0[i] + p_sm[i]) / (hs * hs);
            let ref_dv0 = (p_vp[i] - p_vm[i]) / (2. * hv);
            let ref_vega = 2. * m.v0.sqrt() * ref_dv0;
            if kappa == 0. && !is_call {
                close(p0[i], zero_kappa_puts[i], 1e-10);
            }
            close(v.price, p0[i], 1e-8);
            close(g.delta, ref_delta, 1e-6);
            close(g.gamma, ref_gamma, 1e-5);
            close(g.dv0, ref_dv0, 1e-5);
            close(g.vega, ref_vega, 1e-5);
            close(v.raw.delta + g.delta_correction, g.delta, 1e-13);
            close(v.raw.gamma + g.gamma_correction, g.gamma, 1e-13);
            close(g.raw_dv0 + g.dv0_correction, g.dv0, 1e-13);
        }
    }

    // Stochastic-rate HHW: compare coarse controlled Greeks vs fine-grid bump-and-reprice.
    let m = HhwDynamics {
        rho_vr: -0.2,
        ..market(0.025)
    };
    let opt = HhwOption {
        strike: 100.,
        is_call: true,
        ..option()
    };
    let fine = HhwFdConfig {
        nx: 91,
        nv: 31,
        nr: 17,
        nt: 48,
        damping_steps: 2,
    };
    let cv_coarse = price_hhw_controlled_option(&m, &coarse, &opt, &r, &q).unwrap();
    let cv_fine = price_hhw_controlled_option(&m, &fine, &opt, &r, &q).unwrap();
    let dv = 2e-4;
    let pv_hi =
        price_hhw_controlled_option(&HhwDynamics { v0: m.v0 + dv, ..m }, &fine, &opt, &r, &q)
            .unwrap()
            .price;
    let pv_lo =
        price_hhw_controlled_option(&HhwDynamics { v0: m.v0 - dv, ..m }, &fine, &opt, &r, &q)
            .unwrap()
            .price;
    let bump_dv0 = (pv_hi - pv_lo) / (2. * dv);
    let ds = 0.05;
    let ps_hi = price_hhw_controlled_option(
        &HhwDynamics {
            spot: m.spot + ds,
            ..m
        },
        &fine,
        &opt,
        &r,
        &q,
    )
    .unwrap()
    .price;
    let ps_lo = price_hhw_controlled_option(
        &HhwDynamics {
            spot: m.spot - ds,
            ..m
        },
        &fine,
        &opt,
        &r,
        &q,
    )
    .unwrap()
    .price;
    let bump_delta = (ps_hi - ps_lo) / (2. * ds);
    let bump_gamma = (ps_hi - 2. * cv_fine.price + ps_lo) / (ds * ds);
    close(cv_coarse.greeks.delta, bump_delta, 1.5e-3);
    close(cv_coarse.greeks.gamma, bump_gamma, 1e-3);
    close(cv_coarse.greeks.dv0, bump_dv0, 0.5);
    assert!(
        (cv_coarse.greeks.delta - bump_delta).abs() < (cv_coarse.raw.delta - bump_delta).abs(),
        "delta CV {} should beat raw {} vs {}",
        cv_coarse.greeks.delta,
        cv_coarse.raw.delta,
        bump_delta
    );
    assert!(
        (cv_coarse.greeks.dv0 - bump_dv0).abs() < (cv_coarse.greeks.raw_dv0 - bump_dv0).abs(),
        "dv0 CV {} should beat raw {} vs {}",
        cv_coarse.greeks.dv0,
        cv_coarse.greeks.raw_dv0,
        bump_dv0
    );
}

#[test]
fn controlled_greeks_handle_zero_expiry_and_degenerate_vol_of_vol() {
    let (r, q) = (flat(0.04), flat(0.01));
    let g = cfg();

    // 1. Zero expiry (ITM, OTM, and ATM kink).
    for (strike, is_call, exp_delta, expect_nan_gamma) in [
        (95., true, 1., false),
        (105., true, 0., false),
        (100., true, 0.5, true),
        (105., false, -1., false),
    ] {
        let o = HhwOption {
            strike,
            expiry: 0.,
            is_call,
            ..option()
        };
        let v = price_hhw_controlled_option(&market(0.025), &g, &o, &r, &q).unwrap();
        assert_eq!(v.correction, 0.);
        assert_eq!(v.greeks.delta_correction, 0.);
        assert_eq!(v.greeks.gamma_correction, 0.);
        assert_eq!(v.greeks.dv0_correction, 0.);
        assert_eq!(v.greeks.delta, exp_delta);
        assert_eq!(v.greeks.dv0, 0.);
        assert_eq!(v.greeks.vega, 0.);
        if expect_nan_gamma {
            assert!(v.greeks.gamma.is_nan());
        } else {
            assert_eq!(v.greeks.gamma, 0.);
        }
    }

    // 2. Deterministic variance, both constant and mean-reverting.
    let t = 1.5_f64;
    let dr = (-0.04 * t).exp();
    let dq = (-0.01 * t).exp();
    for (v0, theta, kappa) in [
        (0.04, 0.04, 1.5),
        (0.04, 0.04, 0.),
        (0.07, 0.03, 1.2),
        (0., 0.04, 1.2),
    ] {
        let m = HhwDynamics {
            v0,
            theta,
            kappa,
            vol_of_vol: 0.,
            rate_vol: 0.,
            ..market(0.)
        };
        let o = HhwOption {
            strike: 98.,
            expiry: t,
            is_call: true,
            ..option()
        };
        let v = price_hhw_controlled_option(&m, &g, &o, &r, &q).unwrap();
        let b = if kappa == 0. {
            t
        } else {
            -(-kappa * t).exp_m1() / kappa
        };
        let sd = (v0 * b + theta * (t - b)).sqrt();
        let s = m.spot * dq;
        let k = o.strike * dr;
        let d1 = (s / k).ln() / sd + 0.5 * sd;
        let pdf = ql_math::norm_pdf(d1);
        close(v.greeks.delta, dq * ql_math::norm_cdf(d1), 1e-12);
        close(v.greeks.gamma, dq * pdf / (m.spot * sd), 1e-12);
        close(v.greeks.dv0, s * pdf * b / (2. * sd), 1e-12);
        close(
            v.greeks.vega,
            2. * v0.sqrt() * s * pdf * b / (2. * sd),
            1e-12,
        );
    }

    // 3. Degenerate vol_of_vol == 0 with stochastic correlated rates (exact Gaussian HHW).
    let m_gauss = HhwDynamics {
        v0: 0.04,
        theta: 0.04,
        kappa: 0.,
        vol_of_vol: 0.,
        rate_reversion: 0.,
        rate_vol: 0.05,
        rho_sv: 0.,
        rho_sr: 0.5,
        rho_vr: 0.,
        ..market(0.05)
    };
    let o_gauss = HhwOption {
        strike: 103.,
        expiry: t,
        is_call: true,
        ..option()
    };
    let v_gauss = price_hhw_controlled_option(&m_gauss, &g, &o_gauss, &r, &q).unwrap();
    let var_g = m_gauss.v0 * t
        + (m_gauss.rate_vol * t).powi(2) * t / 3.
        + m_gauss.rho_sr * m_gauss.v0.sqrt() * m_gauss.rate_vol * t * t;
    let sd_g = var_g.sqrt();
    let d1_g = ((m_gauss.spot * dq) / (o_gauss.strike * dr)).ln() / sd_g + 0.5 * sd_g;
    let pdf_g = ql_math::norm_pdf(d1_g);
    let exact_dv0_g = m_gauss.spot * dq * pdf_g / (2. * sd_g)
        * (t + m_gauss.rho_sr * m_gauss.rate_vol * t * t / (2. * m_gauss.v0.sqrt()));
    close(v_gauss.greeks.delta, dq * ql_math::norm_cdf(d1_g), 1e-3);
    close(
        v_gauss.greeks.gamma,
        dq * pdf_g / (m_gauss.spot * sd_g),
        2e-4,
    );
    close(v_gauss.greeks.dv0, exact_dv0_g, 0.5);
    assert!(v_gauss.greeks.vega.is_finite());

    // 4. Completely zero variance (v0 == 0, theta == 0, vol_of_vol == 0) with and without rate_vol.
    for rate_vol in [0., 0.025] {
        let m0 = HhwDynamics {
            v0: 0.,
            theta: 0.,
            vol_of_vol: 0.,
            rho_sv: 0.,
            rho_sr: 0.,
            rho_vr: 0.,
            ..market(rate_vol)
        };
        let o0 = HhwOption {
            strike: 95.,
            expiry: 1.,
            is_call: true,
            ..option()
        };
        let v0 = price_hhw_controlled_option(&m0, &g, &o0, &r, &q).unwrap();
        assert!(v0.price.is_finite() && v0.price >= 0.);
        assert!(v0.greeks.delta.is_finite());
        assert!(v0.greeks.gamma.is_finite());
        assert!(v0.greeks.dv0.is_finite());
        assert_eq!(v0.greeks.vega, 0.);
    }

    // 5. v0 == 0 with vol_of_vol > 0 and theta == 0: transverse dv0|_{0^+} is
    //    unresolved on the collapsed deterministic slice (honest NaN, never fabricated 0).
    let m_transverse = HhwDynamics {
        v0: 0.,
        theta: 0.,
        kappa: 1.5,
        vol_of_vol: 0.4,
        rate_vol: 0.,
        rho_sv: -0.5,
        rho_sr: 0.,
        rho_vr: 0.,
        ..market(0.)
    };
    let o_tr = HhwOption {
        strike: 95.,
        expiry: 1.,
        is_call: true,
        ..option()
    };
    let v_tr = price_hhw_controlled_option(&m_transverse, &g, &o_tr, &r, &q).unwrap();
    assert!(v_tr.price.is_finite() && v_tr.greeks.delta.is_finite());
    assert!(v_tr.greeks.dv0.is_nan());
    assert_eq!(v_tr.greeks.vega, 0.);

    // 6. v0 == 0 with correlated Gaussian rates (rate_vol > 0, rho_sr != 0, vol_of_vol == 0):
    //    dv0|_{0^+} is singular (NaN), while vega = dV/d(sqrt(v0))|_{0^+} is finite and matches
    //    the exact Gaussian HHW derivative.
    let m_corr0 = HhwDynamics {
        v0: 0.,
        theta: 0.,
        kappa: 0.,
        vol_of_vol: 0.,
        rate_reversion: 0.,
        rate_vol: 0.05,
        rho_sv: 0.,
        rho_sr: 0.5,
        rho_vr: 0.,
        ..market(0.05)
    };
    let o_corr0 = HhwOption {
        strike: 103.,
        expiry: t,
        is_call: true,
        ..option()
    };
    let g_fine = HhwFdConfig {
        nx: 81,
        nv: 5,
        nr: 25,
        nt: 40,
        ..g
    };
    let v_corr0 = price_hhw_controlled_option(&m_corr0, &g_fine, &o_corr0, &r, &q).unwrap();
    let sd0 = ((m_corr0.rate_vol * t).powi(2) * t / 3.).sqrt();
    let d1_0 = ((m_corr0.spot * dq) / (o_corr0.strike * dr)).ln() / sd0 + 0.5 * sd0;
    let exact_vega0 = m_corr0.spot * dq * ql_math::norm_pdf(d1_0) / (2. * sd0)
        * (m_corr0.rho_sr * m_corr0.rate_vol * t * t);
    assert!(v_corr0.greeks.dv0.is_nan());
    assert!(v_corr0.greeks.vega.is_finite());
    close(v_corr0.greeks.vega, exact_vega0, 0.25);
}
