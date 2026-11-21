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
}

#[test]
fn w16_hhw_zero_reversion_complete_second_jet() {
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
fn w16_checked_adi_rejects_invalid_levels_and_work() {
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
}

#[test]
fn w16_hhw_continuation_joins_match_independent_gaussian_quadrature() {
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
fn w16_integrated_decay_square_c2_joins_and_accuracy() {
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
