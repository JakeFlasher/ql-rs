use ql_ad::{Dual, Dual2, Real};
use ql_curves::{FlatForwardCurve, ZeroCurve};
use ql_models::*;
use ql_time::Date;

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
