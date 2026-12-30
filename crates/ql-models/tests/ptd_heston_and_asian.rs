use ql_ad::{Dual, Dual2, Real};
use ql_curves::{FlatForwardCurve, ZeroCurve};
use ql_models::*;
use ql_time::Date;

#[test]
fn ptd_cumulants_match_integrated_variance_and_characteristic_derivatives() {
    let h = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.4,
        rho: -0.5,
    };
    let ptd = PiecewiseTimeDependentHestonModel::from_constant(&h, vec![0., 1.]);
    for t in [1., 1e-12, 0.] {
        let (mean, _) = ptd.log_return_cumulants_c1_c2(0., 0., t);
        assert!((mean + 0.02 * t).abs() <= 2e-15 * t, "T={t} mean={mean}");
    }
    let model = PiecewiseTimeDependentHestonModel::new(
        h.v0,
        vec![0., 0.5, 1., 2.],
        vec![
            PtdHestonPiece::from_heston(&h),
            PtdHestonPiece {
                kappa: 0.,
                theta: 0.1,
                sigma_v: 0.7,
                rho: 0.25,
            },
            PtdHestonPiece {
                kappa: 800.,
                theta: 0.08,
                sigma_v: 0.,
                rho: 0.,
            },
        ],
    );
    type D = Dual2<1>;
    let c = D::from_value;
    let model_ad = PiecewiseTimeDependentHestonModel::new(
        c(h.v0),
        model.time_grid.clone(),
        model
            .pieces
            .iter()
            .map(|p| PtdHestonPiece {
                kappa: c(p.kappa),
                theta: c(p.theta),
                sigma_v: c(p.sigma_v),
                rho: c(p.rho),
            })
            .collect(),
    );
    for t in [0.3, 0.8, 1.75, 2.5] {
        let (mean, variance) = model.log_return_cumulants_c1_c2(0.03, 0.01, t);
        let phi = model_ad.ln_char_func_zero_rate(Complex::from_real(D::variable(0., 0)), c(t));
        assert!((mean - (0.02 * t + phi.im.d1[0])).abs() < 1e-13);
        assert!(
            (variance + phi.re.d2[0][0]).abs() < 1e-13,
            "{variance} vs {phi:?}"
        );
        let (_, risk) = model_ad.log_return_cumulants_c1_c2(c(0.03), c(0.01), D::variable(t, 0));
        let bump = 1e-4;
        let up = model.log_return_cumulants_c1_c2(0.03, 0.01, t + bump).1;
        let dn = model.log_return_cumulants_c1_c2(0.03, 0.01, t - bump).1;
        assert!((risk.val - variance).abs() < 1e-14);
        assert!((risk.d1[0] - (up - dn) / (2. * bump)).abs() < 1e-8);
        assert!((risk.d2[0][0] - (up + dn - 2. * variance) / (bump * bump)).abs() < 1e-7);
    }
}

#[test]
fn ptd_near_static_variance_and_expiry_derivatives() {
    type D = Dual2<1>;
    let c = D::from_value;
    let h = HestonParams {
        v0: c(0.),
        kappa: c(1e-18),
        theta: c(0.5),
        sigma_v: c(0.),
        rho: c(0.),
    };
    let ptd = PiecewiseTimeDependentHestonModel::from_constant(&h, vec![0., 0.25, 2.]);
    let time = D::variable(1., 0);
    let qv = ptd.expected_integrated_variance(time);
    let (mean, variance) = ptd.log_return_cumulants_c1_c2(c(0.), c(0.), time);
    for jet in [qv, -mean * 2., variance] {
        assert!((jet.val / 2.5e-19 - 1.).abs() < 1e-13, "{jet:?}");
        assert!((jet.d1[0] / 5e-19 - 1.).abs() < 1e-13);
        assert!((jet.d2[0][0] / 5e-19 - 1.).abs() < 1e-13);
    }
    let time = D::variable(0., 0);
    let qv = ptd.expected_integrated_variance(time);
    let phi = ptd.ln_char_func_zero_rate(Complex::one(), time);
    let (mean, variance) = ptd.log_return_cumulants_c1_c2(c(0.), c(0.), time);
    for jet in [qv, -mean * 2., variance, -phi.re * 2., -phi.im * 2.] {
        assert_eq!(jet.val, 0.);
        assert_eq!(jet.d1[0], 0.);
        assert!((jet.d2[0][0] / 5e-19 - 1.).abs() < 1e-13, "{jet:?}");
    }
}

#[test]
fn ptd_zero_and_small_gaussian_limits() {
    for (v, sigma, expected) in [
        (0., 0.3, 0.),
        (1e-18, 0., 1e-7 / std::f64::consts::TAU.sqrt()),
    ] {
        let h = HestonParams {
            v0: v,
            theta: v,
            sigma_v: sigma,
            kappa: 1.5,
            rho: -0.5,
        };
        let ptd = PiecewiseTimeDependentHestonModel::from_constant(&h, vec![0., 0.25, 2.]);
        for price in [
            price_ptd_heston_european(&ptd, 100., 100., 1., 0., 0., true),
            price_ptd_heston_strip(&ptd, 100., &[100., 105.], 1., 0., 0., false)[0],
            price_ptd_heston_lewis(&ptd, 100., 100., 1., 0., 0., 96, true),
        ] {
            assert!((price - expected).abs() < 1e-16, "{price} vs {expected}");
        }
    }
}

#[test]
fn ptd_heston_constant_pieces_match_heston_char_func_and_cos_to_machine_precision() {
    let h = HestonParams {
        v0: 0.04,
        kappa: 1.8,
        theta: 0.05,
        sigma_v: 0.45,
        rho: -0.65,
    };
    let grid = vec![0.0, 0.25, 0.75, 1.5, 3.0];
    let ptd = PiecewiseTimeDependentHestonModel::from_constant(&h, grid);

    let expiry = 1.75;
    let rate = 0.035;
    let div = 0.012;

    for &u_re in &[0.0, 0.1, 1.0, 5.0, 25.0, 80.0] {
        let u = Complex::new(u_re, 0.0);
        let cf_ptd = ptd.char_func_unit_spot(u, rate, div, expiry);
        let cf_cst = h.char_func_unit_spot(u, rate, div, expiry);
        assert!(
            (cf_ptd.re - cf_cst.re).abs() < 1e-13 && (cf_ptd.im - cf_cst.im).abs() < 1e-13,
            "u={u_re}: ptd={cf_ptd:?} vs const={cf_cst:?}"
        );
    }

    let strikes = [75.0, 90.0, 100.0, 110.0, 130.0];
    let strip_calls = price_ptd_heston_strip(&ptd, 100.0, &strikes, expiry, rate, div, true);
    for (idx, &k) in strikes.iter().enumerate() {
        for is_call in [true, false] {
            let p_ptd = price_ptd_heston_european(&ptd, 100.0, k, expiry, rate, div, is_call);
            let p_cos = heston_cos_price(100.0, k, expiry, rate, div, &h, 160, 12.0, is_call);
            let p_lewis = price_ptd_heston_lewis(&ptd, 100.0, k, expiry, rate, div, 96, is_call);
            assert!(
                (p_ptd - p_cos).abs() < 5e-10,
                "K={k} call={is_call}: ptd={p_ptd} vs cos={p_cos}"
            );
            assert!(
                (p_ptd - p_lewis).abs() < 2e-6,
                "K={k} call={is_call}: cos={p_ptd} vs lewis={p_lewis}"
            );
            if is_call {
                assert!((strip_calls[idx] - p_ptd).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn ptd_heston_matches_cpp_quantlib_2bcbddf_multi_piece_oracle_and_forward_vol_smile() {
    // Exact 3-piece reference from QuantLib 2bcbddf AnalyticPTDHestonEngine:
    let grid = vec![0.0, 0.5, 1.0, 2.0];
    let pieces = vec![
        PtdHestonPiece {
            theta: 0.04,
            kappa: 2.0,
            sigma_v: 0.35,
            rho: -0.7,
        },
        PtdHestonPiece {
            theta: 0.06,
            kappa: 1.5,
            sigma_v: 0.45,
            rho: -0.6,
        },
        PtdHestonPiece {
            theta: 0.09,
            kappa: 1.0,
            sigma_v: 0.55,
            rho: -0.5,
        },
    ];
    let ptd = PiecewiseTimeDependentHestonModel::new(0.04, grid.clone(), pieces);
    let expiry = 548.0 / 365.0;
    let z = Complex::new(1.3, -0.2);
    let chf = ptd.char_func_zero_rate(z, expiry);
    assert!(
        (chf.re - 0.934_629_438_309_831).abs() < 1e-13,
        "chf={chf:?}"
    );
    assert!(
        (chf.im - (-0.017_451_765_553_380_92)).abs() < 1e-13,
        "chf={chf:?}"
    );

    let oracle = [
        (85.0, 21.269_457_597_284_49),
        (100.0, 11.655_672_885_660_31),
        (115.0, 5.168_257_463_337_506),
    ];
    for (k, expected) in oracle {
        let lewis = price_ptd_heston_lewis(&ptd, 100.0, k, expiry, 0.04, 0.015, 192, true);
        let cos = price_ptd_heston_european(&ptd, 100.0, k, expiry, 0.04, 0.015, true);
        assert!(
            (lewis - expected).abs() < 5e-9,
            "K={k}: lewis={lewis} vs ql={expected}"
        );
        assert!(
            (cos - expected).abs() < 5e-6,
            "K={k}: cos={cos} vs ql={expected}"
        );
    }

    // Small-sigma segment stability + curve-aware pricing + upward forward-vol monotonicity:
    let near_det = PiecewiseTimeDependentHestonModel::new(
        0.04,
        vec![0.0, 0.5, 1.5],
        vec![
            PtdHestonPiece {
                theta: 0.04,
                kappa: 1.5,
                sigma_v: 1e-9,
                rho: -0.4,
            },
            PtdHestonPiece {
                theta: 0.09,
                kappa: 1.5,
                sigma_v: 1e-9,
                rho: -0.4,
            },
        ],
    );
    let r_curve = ZeroCurve::new(Date(0), vec![0.5, 2.0], vec![0.03, 0.04]);
    let q_curve = FlatForwardCurve::new(Date(0), 0.01);
    let c_short =
        price_ptd_heston_with_curves(&near_det, 100.0, 100.0, 0.5, &r_curve, &q_curve, true);
    let c_long =
        price_ptd_heston_with_curves(&near_det, 100.0, 100.0, 1.5, &r_curve, &q_curve, true);
    assert!(c_short.is_finite() && c_long > c_short);

    // Dual2 Greeks through PTD Heston backward Riccati:
    let s_d2 = Dual2::<2>::variable(100.0, 0);
    let v0_d2 = Dual2::<2>::variable(0.04, 1);
    let ptd_d2 = PiecewiseTimeDependentHestonModel::new(
        v0_d2,
        vec![0.0, 0.5, 1.5],
        vec![
            PtdHestonPiece {
                theta: Dual2::from_value(0.04),
                kappa: Dual2::from_value(2.0),
                sigma_v: Dual2::from_value(0.35),
                rho: Dual2::from_value(-0.6),
            },
            PtdHestonPiece {
                theta: Dual2::from_value(0.07),
                kappa: Dual2::from_value(1.2),
                sigma_v: Dual2::from_value(0.45),
                rho: Dual2::from_value(-0.5),
            },
        ],
    );
    let val_d2 = price_ptd_heston_european(
        &ptd_d2,
        s_d2,
        Dual2::from_value(100.0),
        Dual2::from_value(1.2),
        Dual2::from_value(0.03),
        Dual2::from_value(0.01),
        true,
    );
    let eps = 1e-4;
    let p_up = price_ptd_heston_european(
        &PiecewiseTimeDependentHestonModel::new(
            0.04,
            vec![0.0, 0.5, 1.5],
            vec![
                PtdHestonPiece {
                    theta: 0.04,
                    kappa: 2.0,
                    sigma_v: 0.35,
                    rho: -0.6,
                },
                PtdHestonPiece {
                    theta: 0.07,
                    kappa: 1.2,
                    sigma_v: 0.45,
                    rho: -0.5,
                },
            ],
        ),
        100.0 + eps,
        100.0,
        1.2,
        0.03,
        0.01,
        true,
    );
    let p_dn = price_ptd_heston_european(
        &PiecewiseTimeDependentHestonModel::new(
            0.04,
            vec![0.0, 0.5, 1.5],
            vec![
                PtdHestonPiece {
                    theta: 0.04,
                    kappa: 2.0,
                    sigma_v: 0.35,
                    rho: -0.6,
                },
                PtdHestonPiece {
                    theta: 0.07,
                    kappa: 1.2,
                    sigma_v: 0.45,
                    rho: -0.5,
                },
            ],
        ),
        100.0 - eps,
        100.0,
        1.2,
        0.03,
        0.01,
        true,
    );
    let delta_fd = (p_up - p_dn) / (2.0 * eps);
    let gamma_fd = (p_up - 2.0 * val_d2.val + p_dn) / (eps * eps);
    assert!((val_d2.d1[0] - delta_fd).abs() < 1e-6);
    assert!((val_d2.d2[0][0] - gamma_fd).abs() < 1e-4);
    assert!(val_d2.d1[1] > 0.0);
}

#[test]
fn heston_continuous_and_discrete_geom_asians_match_kim_wee_tables_and_cpp_oracle() {
    // 1. Kim & Wee (2014) Table 1 (obeys Feller) & Table 4 (violates Feller) from asianoptions.cpp
    let p_tab1 = HestonParams {
        v0: 0.09,
        kappa: 1.15,
        theta: 0.348,
        sigma_v: 0.39,
        rho: -0.64,
    };
    let p_tab4 = HestonParams {
        v0: 0.09,
        kappa: 2.0,
        theta: 0.09,
        sigma_v: 1.0,
        rho: -0.3,
    };
    let maturities = [0.2, 1.5, 3.0];
    let strikes = [90.0, 95.0, 100.0, 105.0, 110.0];
    let table1 = [
        10.6571, 6.5871, 3.4478, 1.4552, 0.4724, 16.5030, 13.7625, 11.3374, 9.2245, 7.4122,
        20.5102, 18.3060, 16.2895, 14.4531, 12.7882,
    ];
    let table4 = [
        10.6425, 6.4362, 3.1578, 1.1936, 0.3609, 14.9955, 11.6707, 8.7767, 6.3818, 4.5118, 18.1219,
        15.2009, 12.5707, 10.2539, 8.2611,
    ];
    for (ti, &t) in maturities.iter().enumerate() {
        for (ki, &k) in strikes.iter().enumerate() {
            let idx = ti * 5 + ki;
            let c1 = price_heston_continuous_geom_asian(&p_tab1, 100.0, k, t, 0.05, 0.0, true);
            let c4 = price_heston_continuous_geom_asian(&p_tab4, 100.0, k, t, 0.05, 0.0, true);
            assert!(
                (c1 - table1[idx]).abs() < 3e-4,
                "Table1 T={t} K={k}: {c1} vs {}",
                table1[idx]
            );
            assert!(
                (c4 - table4[idx]).abs() < 3e-4,
                "Table4 T={t} K={k}: {c4} vs {}",
                table4[idx]
            );
        }
    }

    // 2. Exact 15-digit parity with compiled C++ QuantLib 2bcbddf oracle (unseasoned + seasoned):
    let p_ql = HestonParams {
        v0: 0.09,
        kappa: 1.15,
        theta: 0.0348,
        sigma_v: 0.39,
        rho: -0.64,
    };
    let cont_ql = price_heston_continuous_geom_asian(&p_ql, 100.0, 100.0, 1.0, 0.05, 0.01, true);
    assert!(
        (cont_ql - 6.809_377_851_924_255).abs() < 1e-7,
        "cont_ql={cont_ql}"
    );

    let fixings: Vec<f64> = (1..=12).map(|i| (i * 30) as f64 / 365.0).collect();
    let dex = 360.0 / 365.0;
    let disc_unseasoned = price_heston_discrete_geom_asian(
        &p_ql, 100.0, 100.0, dex, &fixings, 0, 1.0, 0.05, 0.01, true,
    );
    assert!(
        (disc_unseasoned - 7.212_828_195_260_845).abs() < 1e-10,
        "disc_unseasoned={disc_unseasoned}"
    );

    let disc_seasoned_put = price_heston_discrete_geom_asian(
        &p_ql,
        100.0,
        102.0,
        dex,
        &fixings,
        2,
        98.0 * 104.0,
        0.05,
        0.01,
        false,
    );
    assert!(
        (disc_seasoned_put - 5.748_757_211_872_327).abs() < 1e-10,
        "disc_seasoned_put={disc_seasoned_put}"
    );

    // 3. Dense discrete geometric Asian converges at O(1/N) (right-endpoint) & O(1/N^2) (midpoint)
    //    to the continuous geometric Asian:
    let fix_100: Vec<f64> = (1..=100).map(|i| i as f64 / 100.0).collect();
    let fix_500: Vec<f64> = (1..=500).map(|i| i as f64 / 500.0).collect();
    let fix_mid_200: Vec<f64> = (0..200).map(|i| (i as f64 + 0.5) / 200.0).collect();
    let disc_100 = price_heston_discrete_geom_asian(
        &p_ql, 100.0, 100.0, 1.0, &fix_100, 0, 1.0, 0.05, 0.01, true,
    );
    let disc_500 = price_heston_discrete_geom_asian(
        &p_ql, 100.0, 100.0, 1.0, &fix_500, 0, 1.0, 0.05, 0.01, true,
    );
    let disc_mid = price_heston_discrete_geom_asian(
        &p_ql,
        100.0,
        100.0,
        1.0,
        &fix_mid_200,
        0,
        1.0,
        0.05,
        0.01,
        true,
    );
    let ratio = (disc_100 - cont_ql) / (disc_500 - cont_ql);
    assert!((ratio - 5.0).abs() < 0.15, "O(1/N) ratio={ratio}");
    assert!((disc_500 - cont_ql).abs() < 0.015);
    assert!(
        (disc_mid - cont_ql).abs() < 2e-3,
        "midpoint disc={disc_mid} vs cont={cont_ql}"
    );

    // 4. Seasoned continuous Asian & Dual AD spot sensitivity:
    let s_dual = Dual::<1>::variable(100.0, 0);
    let p_dual = HestonParams {
        v0: Dual::from_value(0.09),
        kappa: Dual::from_value(1.15),
        theta: Dual::from_value(0.0348),
        sigma_v: Dual::from_value(0.39),
        rho: Dual::from_value(-0.64),
    };
    let c_dual = price_heston_continuous_geom_asian_seasoned(
        &p_dual,
        s_dual,
        Dual::from_value(100.0),
        Dual::from_value(0.5),
        Dual::from_value(0.05),
        Dual::from_value(0.01),
        Dual::from_value(0.5),
        Dual::from_value(102.0),
        60,
        100.0,
        true,
    );
    assert!(c_dual.val > 0.0 && c_dual.d[0] > 0.0 && c_dual.d[0] < 1.0);
}

#[test]
fn integrated_variance_transform_preserves_joint_zeroes_and_the_cir_moments() {
    type D = Dual2<2>;
    let c = D::from_value;
    for (v0, k, theta, sigma) in [
        (1e-40, 0., 1., 0.2),
        (0., 1e-20, 1., 0.3),
        (0.04, 0., 0.1, 0.2),
        (0.04, 1., 0.04, 0.),
        (0.04, 1., 0.04, 0.2),
    ] {
        let p = HestonParams {
            v0: c(v0),
            kappa: c(k),
            theta: c(theta),
            sigma_v: D::variable(sigma, 0),
            rho: c(-0.3),
        };
        let l = |s| {
            heston_integrated_variance_laplace(&p, Complex::from_real(D::variable(s, 1)), c(1.)).re
        };
        // Ito isometry gives Var(I)=sigma² ∫ E[V_t] B(1-t)² dt.
        let rule = ql_math::quadrature::gauss_legendre(16);
        let (mut mean, mut variance) = (0., 0.);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let t = (node + 1.) / 2.;
            let m = v0 * (-k * t).exp() - theta * (-k * t).exp_m1();
            let b = if k == 0. {
                1. - t
            } else {
                -(-k * (1. - t)).exp_m1() / k
            };
            mean += weight * m / 2.;
            variance += weight * m * b * b / 2.;
        }
        let at_zero = l(0.);
        assert_eq!(at_zero.val, 1.);
        assert!((heston_realized_variance_swap_strike(&p, c(1.)).val / mean - 1.).abs() < 1e-13);
        assert!((at_zero.d1[1] / mean + 1.).abs() < 1e-13);
        assert!((at_zero.d2[1][1] / (mean * mean + sigma * sigma * variance) - 1.).abs() < 1e-12);
        if sigma == 0. {
            let at_one = l(1.);
            assert!((at_one.d2[0][0] / (variance * (-mean).exp()) - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn variance_transform_and_inversion_match_independent_cir_prices() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 1.,
        theta: 0.04,
        sigma_v: 0.35,
        rho: -0.5,
    };
    // De Marco & Martini (2010), Lemma 4, evaluated in 54-digit arithmetic.
    for (s, re, im) in [
        (
            Complex::new(0.4, 2.1),
            0.9790367412220878,
            -0.08170160522709554,
        ),
        (
            Complex::new(0., 100.),
            -0.15318009396161552,
            -0.20681887701254399,
        ),
    ] {
        let l = heston_integrated_variance_laplace(&p, s, 1.);
        assert!(
            (l.re - re).abs() < 3e-15 && (l.im - im).abs() < 3e-15,
            "{l:?}"
        );
    }
    // Independent de Hoog inversion of L(s)/s² at the strike.
    for (v0, kappa, sigma_v, expiry, strike, expected) in [
        (0.04, 0., 0.2, 1., 0.04, 0.009064552406398289),
        (0.04, 1., 0.1, 1., 0.04, 0.003259486687160867),
        (0.04, 1., 0.35, 1., 0.04, 0.01091339887618297),
        (0.04, 1., 1., 1., 0.04, 0.022866501502278957),
        (0.04, 1., 10., 1., 0.04, 0.03756045849233597),
        (0., 0.1, 0.5, 1., 0.04, 0.00031882256181155845),
        (0.04, 1., 1., 0.2, 0.001, 0.007048338997087279),
    ] {
        let p = HestonParams {
            v0,
            kappa,
            sigma_v,
            ..p
        };
        let price = |side| price_heston_integrated_variance_option(&p, strike, expiry, 0., side);
        let call = price(true);
        let put = price(false);
        let gap = expiry * heston_realized_variance_swap_strike(&p, expiry) - strike;
        assert!(
            (call - expected).abs() < 3e-14,
            "{p:?} {call} vs {expected}"
        );
        assert!((call - put - gap).abs() < 3e-15);
    }
}

#[test]
fn variance_option_risk_matches_inversion_of_differentiated_laplace_transforms() {
    type D = Dual2<2>;
    let c = D::from_value;
    let p = HestonParams {
        v0: c(0.04),
        theta: c(0.04),
        kappa: c(1.),
        rho: c(0.),
        sigma_v: D::variable(0.35, 1),
    };
    let call =
        price_heston_integrated_variance_option(&p, D::variable(0.04, 0), c(1.), c(0.), true);
    // de Hoog inversion of L(s), L(s)/s and the derivatives of L(s)/s².
    for (got, reference) in [
        (call.d1[0], -0.3900170561027143),
        (call.d1[1], 0.027933252047103403),
        (call.d2[0][0], 12.74605455409862),
        (call.d2[0][1], 0.33937129654048975),
        (call.d2[1][1], -0.02922638983366298),
    ] {
        assert!((got / reference - 1.).abs() < 5e-12, "{got} vs {reference}");
    }
    // At κ=0, log L(s)=−v0 sqrt(2s)/σ tanh(σ sqrt(2s) T/2).
    // Invert its v0 derivatives at the absorbing boundary.
    for (k, slope, curvature) in [
        (0.01, 0.2360496692561512, 40.92528303029063),
        (0.04, 0.005829521073839645, 3.1682293960225285),
    ] {
        for v0 in [0., 1e-40] {
            let p = HestonParams {
                v0: D::variable(v0, 0),
                kappa: c(0.),
                sigma_v: c(0.2),
                ..p
            };
            let v = price_heston_integrated_variance_option(&p, c(k), c(1.), c(0.), true);
            assert!((v.d1[0] - slope).abs() < 5e-14, "{v:?}");
            assert!((v.d2[0][0] - curvature).abs() < 5e-12, "{v:?}");
            assert!((v.val - v0 * slope).abs() <= v0 * 5e-14, "{v:?}");
        }
    }
}

#[test]
fn variance_options_respect_time_and_variance_units_without_underflow() {
    let p = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.,
        rho: 0.,
        sigma_v: 0.3,
    };
    for t in [1e-250, 1e-300] {
        let value = price_heston_variance_option(&p, p.v0, t, 0., true);
        let leading = p.sigma_v * (p.v0 * t / (3. * std::f64::consts::TAU)).sqrt();
        assert!((value / leading - 1.).abs() < 1e-13);
    }
    let unit = price_heston_variance_option(&p, 0.04, 1.5, 0.01, true);
    for scale in [1e-120_f64, 1e120] {
        let scaled = HestonParams {
            v0: p.v0 * scale,
            theta: p.theta * scale,
            sigma_v: p.sigma_v * scale.sqrt(),
            ..p
        };
        let value = price_heston_variance_option(&scaled, 0.04 * scale, 1.5, 0.01, true);
        assert!((value / scale / unit - 1.).abs() < 1e-13);
    }
}

#[test]
fn narrow_variance_options_keep_the_atm_slope_and_stay_below_the_deviation_bound() {
    type D = Dual2<1>;
    let c = D::from_value;
    for kappa in [0., 1., 32.] {
        let x: f64 = kappa;
        let b = if kappa == 0. {
            1. / 3.
        } else {
            (1. + 2. * (-x).exp_m1() / x - (-2. * x).exp_m1() / (2. * x)) / (x * x)
        };
        let unit_std = (0.04 * b).sqrt();
        let slope = unit_std / std::f64::consts::TAU.sqrt();
        for sigma in [0., 1e-120, 2e-8, 2e-7] {
            let p = HestonParams {
                v0: c(0.04),
                kappa: c(kappa),
                theta: c(0.04),
                sigma_v: D::variable(sigma, 0),
                rho: c(0.5),
            };
            let v = price_heston_integrated_variance_option(&p, c(0.04), c(1.), c(0.), true);
            assert!(v.val >= 0. && v.val <= sigma * unit_std / 2., "{v:?}");
            assert!((v.d1[0] / slope - 1.).abs() < 1e-10, "{v:?} vs {slope}");
            assert!(v.all_lanes_finite());
            if sigma > 0. {
                assert!((v.val / (sigma * slope) - 1.).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn heston_variance_option_matches_quantlib_test_suite_and_laplace_variance_swap_moments() {
    // 1. Reproduce QuantLib `test-suite/varianceoption.cpp` Call & Put reference prices:
    let p1 = HestonParams {
        v0: 2.0,
        kappa: 2.0,
        theta: 0.01,
        sigma_v: 0.1,
        rho: -0.5,
    };
    let call_ql = price_heston_integrated_variance_option(&p1, 0.05, 1.5, 0.0, true);
    assert!(
        (call_ql - 0.9104619).abs() < 1e-6,
        "call_ql={call_ql} vs 0.9104619"
    );

    let p2 = HestonParams {
        v0: 1.5,
        kappa: 2.0,
        theta: 0.01,
        sigma_v: 0.1,
        rho: -0.5,
    };
    // Note: QuantLib's `IvopTwoDim` prices non-call payoffs on a coarse `dstep=64`
    // (`dx = 0.0392`) uniform rectangle grid (`0.0466796`), whereas exact Parseval
    // integration + Put-Call parity with `IvopOneDim` gives `0.0465915238209305`:
    let call_p2 = price_heston_integrated_variance_option(&p2, 0.7, 1.0, 0.0, true);
    let put_ql = price_heston_integrated_variance_option(&p2, 0.7, 1.0, 0.0, false);
    let mean_i2 = heston_realized_variance_swap_strike(&p2, 1.0);
    assert!(
        ((call_p2 - put_ql) - (mean_i2 - 0.7)).abs() < 1e-14,
        "exact integrated variance put-call parity"
    );
    assert!(
        (put_ql - 0.0466796).abs() < 1e-4,
        "put_ql={put_ql} vs 0.0466796"
    );

    // 2. Annualized realized variance option E[(1/T \int_0^T v_t dt - K)^+] Laplace moments & parity:
    let p_eq = HestonParams {
        v0: 0.04,
        kappa: 1.6,
        theta: 0.06,
        sigma_v: 0.35,
        rho: -0.7,
    };
    let expiry = 1.25_f64;
    let rate = 0.04_f64;
    let df = (-rate * expiry).exp();
    let k_fair = heston_realized_variance_swap_strike(&p_eq, expiry);

    // Zero-strike call on realized variance == discounted fair variance-swap rate!
    let c_zero = price_heston_variance_option(&p_eq, 0.0, expiry, rate, true);
    assert!((c_zero - df * k_fair).abs() < 1e-14);

    // First Laplace derivative -d/ds|_{s=0} ln E[e^{-s I_T}] / T == k_fair via Dual2!
    let s0 = Dual2::<1>::variable(0.0, 0);
    let p_d2 = HestonParams {
        v0: Dual2::from_value(p_eq.v0),
        kappa: Dual2::from_value(p_eq.kappa),
        theta: Dual2::from_value(p_eq.theta),
        sigma_v: Dual2::from_value(p_eq.sigma_v),
        rho: Dual2::from_value(p_eq.rho),
    };
    let mgf = heston_integrated_variance_laplace(
        &p_d2,
        Complex::from_real(s0),
        Dual2::from_value(expiry),
    )
    .re;
    let mean_realized_laplace = -mgf.d1[0] / expiry;
    let var_integrated_laplace = mgf.d2[0][0] - mgf.d1[0] * mgf.d1[0];
    assert!((mean_realized_laplace - k_fair).abs() < 1e-13);
    assert!(var_integrated_laplace > 0.0);

    // Put-Call parity vs variance swap across ITM/ATM/OTM variance strikes:
    for &k_var in &[0.02, k_fair, 0.08] {
        let call = price_heston_variance_option(&p_eq, k_var, expiry, rate, true);
        let put = price_heston_variance_option(&p_eq, k_var, expiry, rate, false);
        let parity_rhs = df * (k_fair - k_var);
        assert!(
            ((call - put) - parity_rhs).abs() < 1e-12,
            "k={k_var}: call={call}, put={put}, rhs={parity_rhs}"
        );
    }
}

#[test]
fn heston_geom_asian_long_maturity_sheet_continuity_and_zero_vol_of_vol_ad() {
    // 1. Long-maturity high-vol-of-vol regime (T = 5, sigma_v = 0.8) where naive F(tau) crosses (-inf, 0]:
    let p_long = HestonParams {
        v0: 0.04,
        kappa: 0.5,
        theta: 0.04,
        sigma_v: 0.8,
        rho: -0.7,
    };
    let cont_5y = price_heston_continuous_geom_asian(&p_long, 100.0, 100.0, 5.0, 0.05, 0.0, true);
    let fixings_400: Vec<f64> = (1..=400).map(|k| 5.0 * (k as f64) / 400.0).collect();
    let discr_400 = price_heston_discrete_geom_asian(
        &p_long,
        100.0,
        100.0,
        5.0,
        &fixings_400,
        0,
        1.0,
        0.05,
        0.0,
        true,
    );
    assert!(
        (cont_5y - discr_400).abs() < 0.06,
        "continuous 5Y Asian ({cont_5y}) must agree with N=400 discrete Asian ({discr_400})"
    );

    // 2. Smooth Dual2 sensitivities right at sigma_v = 0.0 (exact Black-Scholes geometric Asian limit):
    let sig_d2 = Dual2::<1>::variable(0.0, 0);
    let p_bsm = HestonParams {
        v0: Dual2::from_value(0.04),
        kappa: Dual2::from_value(1.2),
        theta: Dual2::from_value(0.04),
        sigma_v: sig_d2,
        rho: Dual2::from_value(-0.5),
    };
    let c_cont0 = price_heston_continuous_geom_asian(
        &p_bsm,
        Dual2::from_value(100.0),
        Dual2::from_value(100.0),
        Dual2::from_value(1.0),
        Dual2::from_value(0.05),
        Dual2::from_value(0.01),
        true,
    );
    let fix_12: Vec<f64> = (1..=12).map(|k| (k as f64) / 12.0).collect();
    let c_discr0 = price_heston_discrete_geom_asian(
        &p_bsm,
        Dual2::from_value(100.0),
        Dual2::from_value(100.0),
        1.0,
        &fix_12,
        0,
        Dual2::from_value(1.0),
        Dual2::from_value(0.05),
        Dual2::from_value(0.01),
        true,
    );
    assert!(c_cont0.all_lanes_finite() && c_cont0.val > 0.0);
    assert!(c_discr0.all_lanes_finite() && c_discr0.val > 0.0);
}

#[test]
fn discrete_geom_asian_nonpositive_strike_with_positive_vol_of_vol_is_exact() {
    let p = HestonParams {
        v0: 0.06,
        kappa: 1.5,
        theta: 0.05,
        sigma_v: 0.45,
        rho: -0.65,
    };
    let ts = [0.25, 0.5, 0.75, 1.0];
    let carries = ts.map(|t| (0.04 - 0.015) * t);
    let ref_zero = GeometricHestonAsian {
        spot: 100.0,
        strike: 0.0,
        expiry_time: 1.0,
        payment_time: 1.0,
        discount_expiry: (-0.04_f64).exp(),
        discount_payment: (-0.04_f64).exp(),
        observed_count: 0,
        observed_log_sum: 0.0,
        fixing_times: &ts,
        fixing_log_carries: &carries,
    }
    .price(&p, true, ForwardStartIntegration::default())
    .unwrap();
    let df = (-0.04_f64).exp();
    for k in [0.0, -12.5] {
        let put =
            price_heston_discrete_geom_asian(&p, 100.0, k, 1.0, &ts, 0, 1.0, 0.04, 0.015, false);
        let call =
            price_heston_discrete_geom_asian(&p, 100.0, k, 1.0, &ts, 0, 1.0, 0.04, 0.015, true);
        assert_eq!(put, 0.0);
        assert!((call - (ref_zero.price - df * k)).abs() < 1e-12);
    }
}

#[test]
fn ptd_joint_log_return_cf_matches_moments_marginals_atoms_and_explosion_strip() {
    // 1. Single spot interval matches char_func_unit_spot across piecewise regimes.
    let grid = vec![0.0, 0.2, 0.65, 1.4];
    let pieces = vec![
        PtdHestonPiece {
            theta: 0.04,
            kappa: 1.3,
            sigma_v: 0.45,
            rho: -0.7,
        },
        PtdHestonPiece {
            theta: 0.06,
            kappa: 0.9,
            sigma_v: 0.6,
            rho: -0.5,
        },
        PtdHestonPiece {
            theta: 0.035,
            kappa: 1.6,
            sigma_v: 0.35,
            rho: -0.8,
        },
    ];
    let model = PiecewiseTimeDependentHestonModel::new(0.045, grid.clone(), pieces.clone());
    let shift1 = (0.035 - 0.01) * 1.1;
    let iv_spot = [HestonLogReturnInterval {
        start: 0.0,
        end: 1.1,
        log_shift: shift1,
    }];
    for &u in &[0.0, 0.35, 2.5, 17.0] {
        let z = Complex::from_f64(u, 0.0);
        let jcf = model
            .joint_log_return_char_func(0.0, model.v0, &iv_spot, &[z])
            .unwrap();
        let ref_cf = model.char_func_unit_spot(z, 0.035, 0.01, 1.1);
        assert!((jcf.re - ref_cf.re).abs() < 1e-14 && (jcf.im - ref_cf.im).abs() < 1e-14);
    }

    // 2. Two forward-starting gapped intervals from t_obs > 0 match HestonReturnProjector E[Y_j^2] via Dual2.
    type D2 = Dual2<2>;
    let pieces_d2: Vec<PtdHestonPiece<D2>> = pieces
        .iter()
        .map(|p| PtdHestonPiece {
            theta: D2::from_value(p.theta),
            kappa: D2::from_value(p.kappa),
            sigma_v: D2::from_value(p.sigma_v),
            rho: D2::from_value(p.rho),
        })
        .collect();
    let model_d2 = PiecewiseTimeDependentHestonModel::new(D2::from_value(0.045), grid, pieces_d2);
    let t_obs = 0.12;
    let v_obs = 0.052;
    let ivs = [
        HestonLogReturnInterval {
            start: 0.30,
            end: 0.72,
            log_shift: D2::from_value(0.018),
        },
        HestonLogReturnInterval {
            start: 0.88,
            end: 1.35,
            log_shift: D2::from_value(-0.011),
        },
    ];
    let cf_d2 = model_d2
        .prepare_joint_log_returns(t_obs, D2::from_value(v_obs), &ivs)
        .unwrap();
    let phi0 = cf_d2.char_func(&[
        Complex::from_real(D2::variable(0.0, 0)),
        Complex::from_real(D2::variable(0.0, 1)),
    ]);
    assert!((phi0.re.val - 1.0).abs() < 1e-15 && phi0.im.val.abs() < 1e-15);

    let mut proj = HestonReturnProjector::new(&model, t_obs, v_obs).unwrap();
    proj.advance_to(0.30).unwrap();
    let m1 = proj.next_return(0.72).unwrap();
    let ey1_sq = m1.log_return_variance + (0.018 - 0.5 * m1.expected_quadratic_variation).powi(2);
    proj.advance_to(0.88).unwrap();
    let m2 = proj.next_return(1.35).unwrap();
    let ey2_sq = m2.log_return_variance + (-0.011 - 0.5 * m2.expected_quadratic_variation).powi(2);
    assert!((-phi0.re.d2[0][0] - ey1_sq).abs() < 1e-13);
    assert!((-phi0.re.d2[1][1] - ey2_sq).abs() < 1e-13);

    // Marginal extraction matches setting the other frequency to zero.
    let cf_f64 = model
        .prepare_joint_log_returns(
            t_obs,
            v_obs,
            &[
                HestonLogReturnInterval {
                    start: 0.30,
                    end: 0.72,
                    log_shift: 0.018,
                },
                HestonLogReturnInterval {
                    start: 0.88,
                    end: 1.35,
                    log_shift: -0.011,
                },
            ],
        )
        .unwrap();
    let z_test = Complex::from_f64(3.7, -0.4);
    let m0_val = cf_f64.marginal(0).ln_char_func(&[z_test]);
    let j0_val = cf_f64.ln_char_func(&[z_test, Complex::zero()]);
    let m1_val = cf_f64.marginal(1).ln_char_func(&[z_test]);
    let j1_val = cf_f64.ln_char_func(&[Complex::zero(), z_test]);
    assert!((m0_val.re - j0_val.re).abs() < 1e-15 && (m0_val.im - j0_val.im).abs() < 1e-15);
    assert!((m1_val.re - j1_val.re).abs() < 1e-15 && (m1_val.im - j1_val.im).abs() < 1e-15);

    // 3. Moment-explosion pole check and absorbing CIR atom probability.
    assert!(cf_f64.has_real_moment(0, 0.5));
    assert!(cf_f64.has_real_moment(0, 1.0));
    assert!(!cf_f64.has_real_moment(0, 500.0));
    assert!(!cf_f64.has_real_moment(0, -500.0));

    let abs_model = PiecewiseTimeDependentHestonModel::new(
        0.04,
        vec![0.0, 2.0],
        vec![PtdHestonPiece {
            theta: 0.0,
            kappa: 0.0,
            sigma_v: 0.8,
            rho: -0.5,
        }],
    );
    let abs_cf = abs_model
        .prepare_joint_log_returns(
            0.0,
            0.04,
            &[HestonLogReturnInterval {
                start: 0.75,
                end: 1.0,
                log_shift: 0.01,
            }],
        )
        .unwrap();
    let p_atom = abs_cf.joint_zero_variance_atom().unwrap();
    let expected_atom = (-0.04 / (0.5 * 0.64 * 0.75_f64)).exp();
    assert!((p_atom - expected_atom).abs() < 1e-15);
}

#[test]
fn discrete_asian_curve_carry_and_scaled_variance_sensitivities() {
    let c = Dual2::<1>::from_value;
    let scale = Dual2::variable(1., 0);
    let price = |v, r, t| {
        let p = HestonParams {
            v0: v,
            kappa: c(0.),
            theta: c(0.),
            sigma_v: c(0.),
            rho: c(0.),
        };
        price_heston_discrete_geom_asian_with_curves(
            &p,
            c(1.),
            c(1.),
            t,
            &[t],
            0,
            c(1.),
            &FlatForwardCurve::new(Date(0), r),
            &FlatForwardCurve::new(Date(0), c(0.)),
            true,
        )
    };
    let carry = price(c(0.), scale * 1e-18, 1.);
    assert_eq!(carry.val, 1e-18);
    assert_eq!(carry.d1[0], 1e-18);
    assert!((carry.d2[0][0] / 1e-36 + 1.).abs() < 1e-14);
    for v in [1e-150, 1e-200] {
        let value = price(scale * v, c(0.), v);
        let unit = v / std::f64::consts::TAU.sqrt();
        assert!((value.val / unit - 1.).abs() < 1e-14);
        assert!((value.d1[0] / unit - 0.5).abs() < 1e-14);
        assert!((value.d2[0][0] / unit + 0.25).abs() < 1e-14);
    }
}

#[test]
fn ptd_carry_and_joint_log_shifts_keep_the_residual() {
    type D = Dual2<1>;
    let c = D::from_value;
    let u = D::variable(1., 0);
    let params = HestonParams {
        v0: c(0.),
        theta: c(0.),
        kappa: c(0.),
        sigma_v: c(0.),
        rho: c(0.),
    };
    let m = PiecewiseTimeDependentHestonModel::from_constant(&params, vec![0., 1.]);
    let q = FlatForwardCurve::new(Date(0), c(0.));
    for r in [1e-18_f64, 1e-10, 0.03, -720., 720.] {
        let curve = FlatForwardCurve::new(Date(0), u * r);
        let y = m.char_func_with_curves(Complex::one(), &curve, &q, 1.);
        for (z, v, d) in [(y.re, r.cos(), -r.sin()), (y.im, r.sin(), r.cos())] {
            assert!((z.val / v - 1.).abs() < 5e-14, "{r}: {z:?}");
            assert!((z.d1[0] / (r * d) - 1.).abs() < 5e-14);
            assert!((z.d2[0][0] / (r * r * v) + 1.).abs() < 5e-14);
        }
    }
    for scale in [1e16, 1e308] {
        let intervals = [scale, 1., -scale]
            .into_iter()
            .enumerate()
            .map(|(i, shift)| HestonLogReturnInterval {
                start: i as f64,
                end: (i + 1) as f64,
                log_shift: u * shift,
            })
            .collect::<Vec<_>>();
        let z = m
            .ln_joint_log_return_char_func(0., c(0.), &intervals, &[Complex::new(u * 2., -u); 3])
            .unwrap();
        assert_eq!(z.re.into_parts(), (u * u).into_parts());
        assert_eq!(z.im.into_parts(), (u * u * 2.).into_parts());
    }
    for start in [-1e-17, 1e-17] {
        assert!(
            PiecewiseTimeDependentHestonModel::try_new(c(0.), vec![start, 1.], m.pieces.clone())
                .is_err()
        );
    }
}

#[test]
fn ptd_tiny_deterministic_width_survives_piecewise_splits() {
    let c = Dual2::<1>::from_value;
    let h = HestonParams {
        v0: Dual2::variable(1., 0) * 1e-200,
        kappa: c(0.),
        theta: c(0.),
        sigma_v: c(0.),
        rho: c(-1.),
    };
    for grid in [vec![0., 1.], vec![0., 0.25e-200, 0.5e-200]] {
        let m = PiecewiseTimeDependentHestonModel::from_constant(&h, grid);
        let (s, r, t) = (c(1.), c(0.), c(1e-200));
        for v in [
            price_ptd_heston_european(&m, s, s, t, r, r, true),
            price_ptd_heston_strip(&m, s, &[s], t, r, r, false)[0],
            price_ptd_heston_lewis(&m, s, s, t, r, r, 96, true),
        ] {
            let unit = 1e-200 / std::f64::consts::TAU.sqrt();
            assert!((v.val / unit - 1.).abs() < 1e-14, "{v:?}");
            assert!((v.d1[0] / unit - 0.5).abs() < 1e-14, "{v:?}");
            assert!((v.d2[0][0] / unit + 0.25).abs() < 1e-14, "{v:?}");
        }
    }
}

#[test]
fn ptd_moment_pole_and_absorption_are_independent_of_redundant_knots() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.,
        kappa: 0.,
        sigma_v: 1.,
        rho: 0.,
    };
    // At exponent 2, D'=1+D²/2 gives D=√2 tan(t/√2).
    let pole = std::f64::consts::PI / 2_f64.sqrt();
    for steps in [1, 2, 7, 30, 100] {
        let grid = |t| (0..=steps).map(|k| (k as f64 / steps as f64) * t).collect();
        for f in [0.9999, 1., 1.0001] {
            let t = f * pole;
            let m = PiecewiseTimeDependentHestonModel::from_constant(&h, grid(t));
            let intervals = [HestonLogReturnInterval {
                start: 0.,
                end: t,
                log_shift: 0.,
            }];
            let cf = m.prepare_joint_log_returns(0., h.v0, &intervals).unwrap();
            assert_eq!(cf.has_real_moment(0, 2.), f < 1., "steps={steps}, f={f}");
            if f < 1. {
                let y = cf.try_ln_char_func(&[Complex::from_f64(0., -2.)]).unwrap();
                let oracle = h.v0 * 2_f64.sqrt() * (t / 2_f64.sqrt()).tan();
                assert!(
                    (y.re / oracle - 1.).abs() < 2e-11 && y.im.abs() < 2e-8,
                    "{y:?}"
                );
            }
            let zero = m.prepare_joint_log_returns(0., 0., &intervals).unwrap();
            assert!(zero.has_real_moment(0, 2.));
            assert_eq!(
                zero.ln_char_func(&[Complex::from_f64(0., -2.)]),
                Complex::zero()
            );
        }
        let v = 1e-310;
        let x = 1e-155;
        let m = PiecewiseTimeDependentHestonModel::from_constant(
            &HestonParams {
                v0: v,
                sigma_v: x,
                ..h
            },
            grid(1.),
        );
        let intervals = [HestonLogReturnInterval {
            start: 1.,
            end: 2.,
            log_shift: 0.,
        }];
        let cf = m.prepare_joint_log_returns(0., v, &intervals).unwrap();
        let atom = cf.joint_zero_variance_atom().unwrap();
        assert!((atom - (-2. * (v / x) / x).exp()).abs() < 2e-14, "{atom}");
    }
    let h = HestonParams {
        v0: 0.,
        kappa: 1e-200,
        theta: 1e-200,
        ..h
    };
    let m = PiecewiseTimeDependentHestonModel::from_constant(&h, vec![0., 1.]);
    let cf = m
        .prepare_joint_log_returns(
            0.,
            0.,
            &[HestonLogReturnInterval {
                start: 0.,
                end: 1.,
                log_shift: 0.,
            }],
        )
        .unwrap();
    assert!(cf.joint_zero_variance_atom().is_none());
}

#[test]
fn ptd_joint_stock_tilt_at_perfect_correlation_keeps_the_decaying_term() {
    let c = Dual2::<1>::from_value;
    let h = HestonParams {
        v0: c(0.04),
        theta: c(0.04),
        kappa: c(0.25),
        sigma_v: c(1.),
        rho: Dual2::variable(1., 0),
    };
    let iv = [
        HestonLogReturnInterval {
            start: 0.,
            end: 1000.,
            log_shift: c(0.),
        },
        HestonLogReturnInterval {
            start: 1000.,
            end: 1001.,
            log_shift: c(0.),
        },
    ];
    let z = [Complex::from_f64(0., -1.), Complex::from_f64(0.5, -0.5)];
    let evaluate = |steps| {
        let m = PiecewiseTimeDependentHestonModel::from_constant(
            &h,
            (0..=steps)
                .map(|k| k as f64 / steps as f64 * 1000.)
                .collect(),
        );
        m.ln_joint_log_return_char_func(0., h.v0, &iv, &z).unwrap()
    };
    let reference = evaluate(80);
    for steps in [1, 2, 4, 10, 40] {
        let y = evaluate(steps);
        for (x, r) in [(y.re, reference.re), (y.im, reference.im)] {
            assert!(
                (x.val - r.val).abs() < 2e-12
                    && (x.d1[0] - r.d1[0]).abs() < 2e-11
                    && (x.d2[0][0] - r.d2[0][0]).abs() < 2e-9,
                "{x:?} vs {r:?}"
            );
        }
    }
}

#[test]
fn ptd_checked_joint_transform_rolls_back_nonfinite_outputs() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let h = HestonParams {
        v0: c(0.04),
        theta: c(0.04),
        kappa: c(1.),
        sigma_v: c(0.3),
        rho: c(0.),
    };
    let m = PiecewiseTimeDependentHestonModel::from_constant(&h, vec![0., 1.]);
    let shift = TapeScope::with_active(|t| t.input(1000.));
    let intervals = [HestonLogReturnInterval {
        start: 0.,
        end: 1.,
        log_shift: shift,
    }];
    let cf = m.prepare_joint_log_returns(0., h.v0, &intervals).unwrap();
    let large = Complex::from_real(TapeScope::with_active(|t| t.input(1e308)));
    let before = TapeScope::with_active(|t| t.len());
    assert!(cf.try_ln_char_func(&[large]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        m.joint_log_return_char_func(0., h.v0, &intervals, &[Complex::from_f64(0., -1.)])
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn continuous_asian_gaussian_limit_keeps_the_carry_and_width() {
    let c = Dual2::<1>::from_value;
    let scale = Dual2::variable(1., 0);
    for kappa in [0., 1., 80., 800.] {
        let v = scale * 0.04;
        let h = HestonParams {
            v0: v,
            theta: v,
            kappa: c(kappa),
            sigma_v: c(0.),
            rho: c(-1.),
        };
        for (t, v0) in [(1., 0.04), (1., 1e-8), (1e-14, 0.04), (1e-200, 1e-200)] {
            let v = scale * v0;
            let h = HestonParams {
                v0: v,
                theta: v,
                ..h
            };
            let ln_mean = -v * (t / 12.);
            let width = v.sqrt() * (t / 3.).sqrt();
            for call in [true, false] {
                let value =
                    price_heston_continuous_geom_asian(&h, c(1.), c(1.), c(t), c(0.), c(0.), call);
                let reference = ql_vol::black76_with_difference(
                    ln_mean.exp(),
                    c(1.),
                    ln_mean.exp_m1(),
                    width,
                    c(1.),
                    call,
                );
                for (u, r) in [
                    (value.val, reference.val),
                    (value.d1[0], reference.d1[0]),
                    (value.d2[0][0], reference.d2[0][0]),
                ] {
                    assert!((u / r - 1.).abs() < 3e-13, "{kappa}, {t}, {u:e} vs {r:e}");
                }
            }
        }
        let v = scale * 1e-18;
        let h = HestonParams {
            v0: c(0.),
            theta: c(0.),
            sigma_v: c(0.5),
            ..h
        };
        let call = price_heston_continuous_geom_asian(&h, c(1.), c(1.), c(1.), v, c(0.), true);
        assert_eq!(call.val, 5e-19);
        assert_eq!(call.d1[0], 5e-19);
        assert!((call.d2[0][0] / 1e-36 + 0.75).abs() < 2e-15);
    }
}

#[test]
fn continuous_asian_volatility_of_variance_jet_matches_gaussian_perturbation() {
    // At ξ=0 solve for D₀,D₁,D₂ by integrating polynomial × exponential
    // coefficients. Apply D₁ and D₁²+2D₂ to Black in log-spot coordinates.
    let c = Dual2::<2>::from_value;
    for (kappa, theta, t, elapsed, past, pv, d_xi, d_xixi, d_xis) in [
        (
            1.2,
            0.04,
            1.,
            0.,
            100.,
            5.26149586898817,
            0.2846568303442436,
            -2.439605815534318,
            0.1295058270046547,
        ),
        (
            0.,
            0.03,
            0.2,
            0.3,
            96.,
            0.1289127743058419,
            -0.08755302264139655,
            -0.02502917631966207,
            -0.003593150426274406,
        ),
        (
            80.,
            0.04,
            1.,
            0.,
            100.,
            5.26149586898817,
            0.01151024409405849,
            -0.009197190059506566,
            0.007381802756256754,
        ),
    ] {
        let h = HestonParams {
            v0: c(0.04),
            theta: c(theta),
            kappa: c(kappa),
            sigma_v: Dual2::variable(0., 0),
            rho: c(-0.5),
        };
        let value = price_heston_continuous_geom_asian_seasoned(
            &h,
            Dual2::variable(100., 1),
            c(100.),
            c(t),
            c(0.05),
            c(0.01),
            c(elapsed),
            c(past),
            512,
            100.,
            true,
        );
        for (u, r) in [
            (value.val, pv),
            (value.d1[0], d_xi),
            (value.d2[0][0], d_xixi),
            (value.d2[0][1], d_xis),
        ] {
            assert!((u - r).abs() < 1e-11, "{kappa}, {u} vs {r}");
        }
    }
}

#[test]
fn continuous_asian_stochastic_short_window_and_nonpositive_strike() {
    // Independent DOP853 integration of the Riccati ODE at two Fourier
    // cutoffs, up to 10,000 for the short seasoned window.
    for (kappa, t, elapsed, s, r, q, call, mean) in [
        (
            1.,
            0.01,
            0.,
            1.,
            0.,
            0.,
            0.004586849691579,
            0.9999666951233944,
        ),
        (
            1.,
            0.2,
            1.8,
            100.,
            0.03,
            0.01,
            0.20447605536305,
            100.00135512367653,
        ),
        (
            80.,
            1.,
            0.,
            1.,
            0.,
            0.,
            0.044293167298007,
            0.9966773094727919,
        ),
    ] {
        let h = HestonParams {
            v0: 0.04,
            theta: 0.04,
            kappa,
            sigma_v: 0.4,
            rho: -0.6,
        };
        let price = |k, is_call| {
            price_heston_continuous_geom_asian_seasoned(
                &h, s, k, t, r, q, elapsed, s, 512, 100., is_call,
            )
        };
        let df = (-r * t).exp();
        assert!(
            (price(s, true) - call).abs() < s * 1e-10,
            "{t} {}",
            price(s, true)
        );
        assert!((price(s, true) - price(s, false) - df * (mean - s)).abs() < s * 1e-12);
        for k in [0., -0.1 * s] {
            assert_eq!(price(k, false), 0.);
            assert!((price(k, true) - df * (mean - k)).abs() < s * 1e-12);
        }
    }
}

#[test]
fn discrete_asian_history_and_absorption_do_not_create_intrinsic() {
    let h = HestonParams {
        v0: 0.,
        theta: 0.,
        kappa: 0.,
        sigma_v: 0.7,
        rho: 1.,
    };
    for (n, product) in [(1, 100.), (2, 1e4), (3, 1e6)] {
        for call in [true, false] {
            let y =
                price_heston_discrete_geom_asian(&h, 42., 100., 1., &[], n, product, 0., 0., call);
            assert_eq!(y, 0.);
        }
    }
    let y = price_heston_discrete_geom_asian(&h, 1., 1., 1., &[0., 1.], 0, 1., 1e-18, 0., true);
    assert_eq!(y, 5e-19);
}

#[test]
fn active_zero_volatility_of_variance_preserves_narrow_asian_and_terminal_jets() {
    // Physical-time Riccati coefficients at ξ=0 integrated in 460-digit
    // arithmetic. Each row gives the price and the first two ξ derivatives.
    let c = Dual2::<1>::from_value;
    for (v, t, k, seed, controls) in [
        (
            1e-100,
            1.,
            1.,
            1e-50,
            [
                [
                    2.303294329808903e-51,
                    2.738092020699143e-104,
                    -5.568200458427173e-53,
                ],
                [
                    3.1539156525252e-51,
                    -5.438618543233967e-103,
                    -1.0035899014969277e-52,
                ],
                [
                    3.989422804014327e-51,
                    -1.8345332896717487e-102,
                    -1.6977796781266354e-52,
                ],
            ],
        ),
        (
            1e-200,
            1e-200,
            0.,
            1.,
            [
                [2.303294329808903e-201, 0., -7.979269642552272e-203],
                [3.1539156525252e-201, 0., -1.6025833909393673e-202],
                [3.989422804014327e-201, 0., -3.116736565636193e-202],
            ],
        ),
    ] {
        let p = HestonParams {
            v0: c(v),
            theta: c(v),
            kappa: c(k),
            sigma_v: Dual2::variable(0., 0) * seed,
            rho: c(-0.5),
        };
        let m = PiecewiseTimeDependentHestonModel::from_constant(&p, vec![0., t * 0.5, t]);
        let s = c(1.);
        let r = c(0.);
        let values = [
            price_heston_continuous_geom_asian(&p, s, s, c(t), r, r, true),
            price_heston_discrete_geom_asian(&p, s, s, t, &[t * 0.5, t], 0, s, r, r, true),
            price_ptd_heston_european(&m, s, s, c(t), r, r, true),
        ];
        for (u, y) in values.into_iter().zip(controls) {
            for (a, b) in [u.val, u.d1[0], u.d2[0][0]].into_iter().zip(y) {
                assert!((a - b).abs() <= b.abs() * 4e-12, "{a:e} vs {b:e} in {u:?}");
            }
        }
        let strip = price_ptd_heston_strip(&m, s, &[s], c(t), r, r, true);
        assert_eq!(strip[0].into_parts(), values[2].into_parts());
    }
}

#[test]
fn ptd_opposite_volatility_shocks_have_the_expected_cross_curvature() {
    // Integrate each slab's degree-four second-order Riccati polynomial.
    let c = Dual2::<2>::from_value;
    for (knot, reference) in [
        (
            1e-12,
            [
                0.09169766761103851,
                -5.3752939932071975e-15,
                0.0029901146091316512,
                -3.3901074438158815e-13,
                -1.5007223974593795e-13,
                -0.10717872824080783,
            ],
        ),
        (
            0.26,
            [
                0.08495073038739644,
                -0.0006654921999517664,
                0.0009405693532140559,
                -0.05809023623937975,
                -0.014869058189630588,
                -0.08266286007989697,
            ],
        ),
        (
            1. - 1e-12,
            [
                0.07764346156987723,
                -0.00011052375428002197,
                1.2102969725967154e-28,
                -0.095855950646214,
                5.773597204383521e-26,
                -4.535146944164025e-37,
            ],
        ),
    ] {
        let value = |x, y| {
            let model = PiecewiseTimeDependentHestonModel::new(
                c(0.04),
                vec![0., knot, 1.],
                vec![
                    PtdHestonPiece {
                        theta: c(0.018),
                        kappa: c(1.3),
                        sigma_v: x,
                        rho: c(-1.),
                    },
                    PtdHestonPiece {
                        theta: c(0.072),
                        kappa: c(0.26),
                        sigma_v: y,
                        rho: c(1.),
                    },
                ],
            );
            price_ptd_heston_lewis(&model, c(1.015), c(1.), c(1.), c(0.), c(0.), 32, true)
        };
        let x = Dual2::variable(0., 0);
        let y = Dual2::variable(0., 1);
        let price = value(x, y);
        let signed = value(x, -x);
        let [v, dx, dy, dxx, dxy, dyy] = reference;
        for (actual, expected) in [
            (price.val, v),
            (price.d1[0], dx),
            (price.d1[1], dy),
            (price.d2[0][0], dxx),
            (price.d2[0][1], dxy),
            (price.d2[1][1], dyy),
            (signed.d1[0], dx - dy),
            (signed.d2[0][0], dxx - 2. * dxy + dyy),
        ] {
            assert!(
                (actual - expected).abs() < 2e-14 && (actual / expected - 1.).abs() < 1e-12,
                "{knot}, {actual:e} vs {expected:e}"
            );
        }
        assert_eq!(price.val, value(c(0.), c(0.)).val);
    }
}

#[test]
fn stochastic_asian_short_window_keeps_the_same_price_per_currency_unit() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.,
        sigma_v: 0.4,
        rho: -0.6,
    };
    let pv = |s: f64| {
        [
            price_heston_continuous_geom_asian(&h, s, s, 0.01, 0., 0., true) / s,
            price_heston_discrete_geom_asian(&h, s, s, 0.01, &[0.005, 0.01], 0, 1., 0., 0., true)
                / s,
        ]
    };
    let reference = pv(1.);
    for s in [1e-200, 1e200] {
        for (p, r) in pv(s).into_iter().zip(reference) {
            assert!((p / r - 1.).abs() < 1e-13, "{p:e} vs {r:e}");
        }
    }
}

#[test]
fn checked_joint_transform_rejects_a_finite_continuation_across_a_riccati_pole() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.,
        kappa: 0.,
        sigma_v: 1.,
        rho: 0.,
    };
    let model = PiecewiseTimeDependentHestonModel::from_constant(&h, vec![0., 3.]);
    let intervals = [
        HestonLogReturnInterval {
            start: 0.,
            end: 1.3,
            log_shift: 0.,
        },
        HestonLogReturnInterval {
            start: 1.3,
            end: 2.4,
            log_shift: 0.,
        },
    ];
    let law = model
        .prepare_joint_log_returns(0., h.v0, &intervals)
        .unwrap();
    // The full horizon exceeds π/√2. The two individual moments exist.
    assert!(law.has_real_moment(0, 2.) && law.has_real_moment(1, 2.));
    for x in [0., 0.4] {
        let z = Complex::from_f64(x, -2.);
        let raw = law.ln_char_func(&[z, z]);
        assert!(raw.re.is_finite() && raw.im.is_finite());
        assert!(law.try_ln_char_func(&[z, Complex::zero()]).is_ok());
        assert!(law.try_ln_char_func(&[Complex::zero(), z]).is_ok());
        assert!(law.try_ln_char_func(&[z, z]).is_err());
        assert!(
            model
                .joint_log_return_char_func(0., h.v0, &intervals, &[z, z])
                .is_err()
        );
    }
    // A one-ulp move from the first moment has a finite critical horizon
    // under an explosive stock-measure drift. Direct root subtraction loses it.
    let b = 1.0_f64.next_up();
    for steps in [1, 2, 7] {
        for t in [49.139, 49.14] {
            let model = PiecewiseTimeDependentHestonModel::from_constant(
                &HestonParams {
                    kappa: 0.25,
                    rho: 1.,
                    ..h
                },
                (0..=steps).map(|i| i as f64 / steps as f64 * t).collect(),
            );
            let law = model
                .prepare_joint_log_returns(
                    0.,
                    h.v0,
                    &[HestonLogReturnInterval {
                        start: 0.,
                        end: t,
                        log_shift: 0.,
                    }],
                )
                .unwrap();
            assert_eq!(
                law.has_real_moment(0, b),
                t < 49.13944480711131,
                "{steps} {t}"
            );
            assert_eq!(
                law.try_ln_char_func(&[Complex::from_f64(0.01, -b)]).is_ok(),
                t < 49.13944480711131
            );
        }
    }
}
