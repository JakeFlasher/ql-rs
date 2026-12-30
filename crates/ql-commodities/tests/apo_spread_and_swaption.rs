#![allow(clippy::excessive_precision)]

use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_commodities::{
    CommodityApoBarrier, CommodityApoFixing, CommodityApoMcConfig, CommodityApoModel,
    CommodityApoPayoff, CommodityOptionError, CommoditySpreadCorrelation, CommoditySpreadLeg,
    CommoditySwaptionPeriod, DatedCommodityApo, DatedCommoditySpreadOption, DatedCommoditySwaption,
    Schwartz1FParams, margrabe_exchange_option,
};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_instruments::{BarrierType, OptionType, SwapType};
use ql_math::gauss_jacobi;
use ql_time::{Date, DayCounter};
use ql_vol::{black76_price, black76_undiscounted};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: got {actual:.15e}, want {expected:.15e}, diff {diff:.3e} > tol {tol:.3e}"
    );
}

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

fn flat_curve<T: Real>(as_of: Date, rate: T, dc: &DayCounter) -> FlatForwardCurve<T> {
    FlatForwardCurve::with_day_counter(as_of, rate, dc.clone())
}

// ============================================================================
// 1. DatedCommodityApo Tests
// ============================================================================

#[test]
fn apo_single_fixing_matches_exact_black76() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.045, &dc);
    let fix_dt = d(2025, 7, 2);
    let mat_dt = d(2025, 10, 2);
    let pay_dt = d(2025, 10, 10);
    let (fwd, vol, g, s, strike, qty) = (82.5, 0.34, 1.25, -3.5, 95.0, 1_000.0);
    let t_fix = dc.year_fraction(as_of, fix_dt, None, None);
    let t_mat = dc.year_fraction(as_of, mat_dt, None, None);
    let df = disc.discount_factor(dc.year_fraction(as_of, pay_dt, None, None));
    let k_eff = (strike - s) / g;

    let term_model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: 0.4,
    };
    let s1f = Schwartz1FParams::new(0.85, 0.42).unwrap();
    let s1f_model = CommodityApoModel::Schwartz1F(s1f);
    let s1f_sd = s1f
        .log_futures_covariance(t_fix, t_mat, t_fix, t_mat)
        .unwrap()
        .sqrt();

    for opt in [OptionType::Call, OptionType::Put] {
        let apo = DatedCommodityApo::new(
            vec![CommodityApoFixing::future(
                fix_dt,
                mat_dt,
                1.0,
                fwd,
                Some(vol),
            )],
            g,
            s,
            strike,
            qty,
            opt,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();

        let v_term = apo
            .price_turnbull_wakeman(as_of, &dc, &disc, &term_model)
            .unwrap();
        let ref_term = qty * g * black76_price(fwd, k_eff, vol, t_fix, df, opt.is_call());
        assert_close(v_term.npv, ref_term, 1e-11, "single-fixing term Black76");
        assert_close(v_term.effective_strike, k_eff, 1e-14, "effective strike");
        assert_close(v_term.effective_vol, vol, 1e-14, "effective vol");

        let v_s1f = apo
            .price_turnbull_wakeman(as_of, &dc, &disc, &s1f_model)
            .unwrap();
        let ref_s1f = qty * g * black76_price(fwd, k_eff, s1f_sd, 1.0, df, opt.is_call());
        assert_close(
            v_s1f.npv,
            ref_s1f,
            1e-11,
            "single-fixing Schwartz1F Black76",
        );
    }
}

#[test]
fn apo_digital_one_ulp_from_the_strike_has_smooth_risk_at_positive_vol() {
    let today = d(2025, 1, 2);
    let expiry = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let c = Dual2::<1>::from_value;
    let df = flat_curve(today, c(0.), &dc);
    let model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: c(0.),
    };
    let s = f64::EPSILON;
    let forward = Dual2 {
        val: 1. + s,
        d1: [s],
        d2: [[0.]],
    };
    for side in [OptionType::Call, OptionType::Put] {
        let value = DatedCommodityApo::new(
            vec![CommodityApoFixing::spot(expiry, 1., forward, Some(c(s)))],
            c(1.),
            c(0.),
            c(1.),
            c(1.),
            side,
            expiry,
            CommodityApoPayoff::CashOrNothing { cash_payout: c(1.) },
            None,
        )
        .unwrap()
        .price_turnbull_wakeman(today, &dc, &df, &model)
        .unwrap()
        .npv;
        // log(1+s)/s − s/2 tends to one, with slope 1 in the seeded units.
        let sign = if side.is_call() { 1.0_f64 } else { -1. };
        assert_close(value.val, sign.norm_cdf(), 2e-15, "cash digital");
        assert_close(value.d1[0], sign * sign.norm_pdf(), 2e-15, "delta");
        assert_close(value.d2[0][0], -sign * sign.norm_pdf(), 2e-15, "gamma");
    }
}

#[test]
fn apo_turnbull_wakeman_vs_monte_carlo_all_models() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.04, &dc);
    let pay_dt = d(2026, 2, 10);

    let dates = [
        (d(2025, 3, 15), d(2025, 4, 15), 1.0, 74.0, 0.30),
        (d(2025, 5, 15), d(2025, 6, 15), 2.0, 75.5, 0.28),
        (d(2025, 7, 15), d(2025, 8, 15), 2.0, 77.0, 0.27),
        (d(2025, 9, 15), d(2025, 10, 15), 3.0, 78.2, 0.26),
        (d(2025, 11, 15), d(2025, 12, 15), 1.0, 79.0, 0.25),
        (d(2026, 1, 15), d(2026, 2, 1), 1.0, 79.8, 0.24),
    ];
    let mut fixings: Vec<_> = dates
        .iter()
        .map(|&(fd, md, w, fwd, vol)| CommodityApoFixing::future(fd, md, w, fwd, Some(vol)))
        .collect();
    CommodityApoFixing::normalize_weights(&mut fixings).unwrap();

    let beta = 0.45_f64;
    let n = fixings.len();
    let mut corr_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        let ti = dc.year_fraction(as_of, fixings[i].maturity_date, None, None);
        for j in 0..n {
            let tj = dc.year_fraction(as_of, fixings[j].maturity_date, None, None);
            corr_mat[i * n + j] = (-beta * (ti - tj).abs()).exp();
        }
    }

    let term_model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: beta,
    };
    let mat_model = CommodityApoModel::TermFuturesVolMatrix {
        correlations: corr_mat,
    };
    let s1f_model = CommodityApoModel::Schwartz1F(Schwartz1FParams::new(0.85, 0.36).unwrap());
    let mc_cfg = CommodityApoMcConfig {
        paths: 65_536,
        seed: 2025,
        antithetic: true,
    };

    for opt in [OptionType::Call, OptionType::Put] {
        let apo = DatedCommodityApo::new(
            fixings.clone(),
            1.3,
            -2.5,
            96.0,
            500.0,
            opt,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();

        let tw_term = apo
            .price_turnbull_wakeman(as_of, &dc, &disc, &term_model)
            .unwrap();
        let tw_mat = apo
            .price_turnbull_wakeman(as_of, &dc, &disc, &mat_model)
            .unwrap();
        assert_close(tw_term.npv, tw_mat.npv, 1e-11, "TermFuturesVol == Matrix");

        let mc_term = apo
            .price_monte_carlo(as_of, &dc, &disc, &term_model, mc_cfg)
            .unwrap();
        let mc_mat = apo
            .price_monte_carlo(as_of, &dc, &disc, &mat_model, mc_cfg)
            .unwrap();
        assert_close(mc_term.npv, mc_mat.npv, 1e-11, "MC Term == Matrix CRN");
        // TW is a 2-moment lognormal approximation to an arithmetic sum: agrees tightly (~0.3% rel)
        let tol_term = (4.0 * mc_term.std_error).max(0.005 * tw_term.npv.abs().max(1.0));
        assert_close(
            tw_term.npv,
            mc_term.npv,
            tol_term,
            "TW vs MC TermFuturesVol",
        );

        let tw_s1f = apo
            .price_turnbull_wakeman(as_of, &dc, &disc, &s1f_model)
            .unwrap();
        let mc_s1f = apo
            .price_monte_carlo(as_of, &dc, &disc, &s1f_model, mc_cfg)
            .unwrap();
        let tol_s1f = (4.0 * mc_s1f.std_error).max(0.005 * tw_s1f.npv.abs().max(1.0));
        assert_close(tw_s1f.npv, mc_s1f.npv, tol_s1f, "TW vs MC Schwartz1F");
    }
}

#[test]
fn apo_correlation_matrix_checks_the_column_below_a_zero_pivot() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.04, &dc);
    let apo3 = DatedCommodityApo::new(
        vec![
            CommodityApoFixing::spot(d(2025, 4, 1), 1.0 / 3.0, 70.0, Some(0.25)),
            CommodityApoFixing::spot(d(2025, 5, 1), 1.0 / 3.0, 71.0, Some(0.25)),
            CommodityApoFixing::spot(d(2025, 6, 1), 1.0 / 3.0, 72.0, Some(0.25)),
        ],
        1.0,
        0.0,
        71.0,
        1.0,
        OptionType::Call,
        d(2025, 7, 1),
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();
    let price = |xy, xz, yz| {
        let model = CommodityApoModel::TermFuturesVolMatrix {
            correlations: vec![1.0, xy, xz, xy, 1.0, yz, xz, yz, 1.0],
        };
        apo3.price_turnbull_wakeman(as_of, &dc, &disc, &model)
    };
    for (xy, xz, yz) in [(0.9, 0.9, -0.9), (1.0, 0.0, 0.5)] {
        assert!(matches!(
            price(xy, xz, yz),
            Err(CommodityOptionError::InvalidMarket(_))
        ));
    }
    assert!(price(-0.5, -0.5, -0.5).is_ok());
    assert!(matches!(
        price(-0.5, -0.5, -0.5 - 1e-12),
        Err(CommodityOptionError::InvalidMarket(_))
    ));
    assert!(price(1.0, 0.5, 0.5).is_ok());
    for sign in [-1., 1.] {
        assert!(price(0.5, sign * 0.5, sign).is_ok());
        for pair in [sign, sign * 1.0_f64.next_up()] {
            assert!(matches!(
                price(0.5, sign * 0.500_000_001, pair),
                Err(CommodityOptionError::InvalidMarket(_))
            ));
        }
    }
    // A small positive pivot can still have a material residual column.
    assert!(price(1.0 - 1e-15, 0.0, 1e-8).is_ok());
    assert!(price(1.0_f64.next_down(), 0.032, 0.03200001489352984).is_ok());
}

#[test]
fn apo_mc_keeps_small_covariances_and_their_vega() {
    type D = Dual<1>;
    let as_of = Date::EPOCH;
    let expiry = as_of.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, D::zero(), &dc);
    let vol = D::variable(1e-8, 0);
    let f = D::from_value(100.0);
    let apo = DatedCommodityApo::new(
        vec![CommodityApoFixing::spot(expiry, 1.0, f, Some(vol))],
        D::one(),
        D::zero(),
        f,
        D::one(),
        OptionType::Call,
        expiry,
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();
    let model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: D::zero(),
    };
    let mc = apo
        .price_monte_carlo(
            as_of,
            &dc,
            &disc,
            &model,
            CommodityApoMcConfig {
                paths: 4096,
                seed: 7,
                antithetic: true,
            },
        )
        .unwrap();
    let exact = black76_price(f, f, vol, D::one(), D::one(), true);
    assert!(mc.std_error > 0.0);
    assert_close(
        mc.npv.val,
        exact.val,
        5.0 * mc.std_error,
        "small-volatility call",
    );
    assert_close(
        mc.npv.d[0],
        exact.d[0],
        5.0 * mc.std_error / vol.val,
        "small-volatility vega",
    );

    // Keep the historical pairwise reduction, with a final positive draw for odd counts.
    let rng = ql_math::PhiloxRng::new(7);
    let payoff = |z: f64| (f * (-(vol * vol) * 0.5 + vol * z).exp() - f).max_val(D::zero());
    for paths in [2, 4, 3, 5, 17] {
        let mc = apo
            .price_monte_carlo(
                as_of,
                &dc,
                &disc,
                &model,
                CommodityApoMcConfig {
                    paths,
                    seed: 7,
                    antithetic: true,
                },
            )
            .unwrap();
        let mut expected = D::zero();
        for draw in 0..paths / 2 {
            let z = rng.normal4(draw as u64, 0)[0];
            expected += (payoff(z) + payoff(-z)) * 0.5;
        }
        if paths % 2 == 1 {
            expected += payoff(rng.normal4((paths / 2) as u64, 0)[0]) * 0.5;
        }
        expected /= D::from_value(paths as f64 * 0.5);
        assert_eq!(mc.paths_evaluated, paths);
        assert_eq!(mc.npv.val, expected.val);
        assert_eq!(mc.npv.d, expected.d);
        assert_eq!(mc.std_error > 0.0, paths > 2);
    }
}

#[test]
fn apo_schwartz1f_kappa_zero_limit_and_dual2_derivatives() {
    // Each decayed loading is small despite the large spot volatility.
    let p = Schwartz1FParams::new(400., 1e160).unwrap();
    let unit = 1e160 * (-400.0_f64).exp();
    let cov = p.log_futures_covariance(1., 2., 1., 2.).unwrap();
    assert_close(cov / (unit * unit / 800.), 1., 1e-14, "decayed covariance");
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc_f = flat_curve(as_of, 0.03, &dc);
    let pay_dt = d(2025, 10, 15);
    let sigma = 0.32;

    let build_apo = |vol: Option<f64>| {
        DatedCommodityApo::new(
            vec![
                CommodityApoFixing::future(d(2025, 4, 1), d(2025, 6, 1), 0.3, 80.0, vol),
                CommodityApoFixing::future(d(2025, 7, 1), d(2025, 9, 1), 0.7, 83.0, vol),
            ],
            1.0,
            0.0,
            81.0,
            100.0,
            OptionType::Call,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap()
    };

    let ref_term = build_apo(Some(sigma))
        .price_turnbull_wakeman(
            as_of,
            &dc,
            &disc_f,
            &CommodityApoModel::TermFuturesVol {
                decorrelation_beta: 0.0,
            },
        )
        .unwrap()
        .npv;
    let s1f_0 = build_apo(None)
        .price_turnbull_wakeman(
            as_of,
            &dc,
            &disc_f,
            &CommodityApoModel::Schwartz1F(Schwartz1FParams::new(0.0, sigma).unwrap()),
        )
        .unwrap()
        .npv;
    let s1f_tiny = build_apo(None)
        .price_turnbull_wakeman(
            as_of,
            &dc,
            &disc_f,
            &CommodityApoModel::Schwartz1F(Schwartz1FParams::new(1e-8, sigma).unwrap()),
        )
        .unwrap()
        .npv;
    assert_close(
        s1f_0,
        ref_term,
        1e-12,
        "Schwartz1F kappa=0 == TermVol beta=0",
    );

    // Verify exact Dual2 1st and 2nd derivatives wrt kappa AT kappa = 0.0.
    let eval_k = |k: Dual2<1>| -> Dual2<1> {
        let disc = flat_curve(as_of, Dual2::from_f64(0.03), &dc);
        let apo = DatedCommodityApo::new(
            vec![
                CommodityApoFixing::future(
                    d(2025, 4, 1),
                    d(2025, 6, 1),
                    0.3,
                    Dual2::from_f64(80.0),
                    None,
                ),
                CommodityApoFixing::future(
                    d(2025, 7, 1),
                    d(2025, 9, 1),
                    0.7,
                    Dual2::from_f64(83.0),
                    None,
                ),
            ],
            Dual2::from_f64(1.0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(81.0),
            Dual2::from_f64(100.0),
            OptionType::Call,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();
        let model = CommodityApoModel::Schwartz1F(
            Schwartz1FParams::new(k, Dual2::from_f64(sigma)).unwrap(),
        );
        apo.price_turnbull_wakeman(as_of, &dc, &disc, &model)
            .unwrap()
            .npv
    };

    let at0 = eval_k(Dual2::<1>::variable(0.0, 0));
    assert_close(
        s1f_tiny,
        s1f_0 + at0.d1[0] * 1e-8,
        1e-10,
        "Schwartz1F Taylor smooth near kappa=0",
    );
    let h = 1e-4;
    let f0 = at0.val;
    let f1 = eval_k(Dual2::from_f64(h)).val;
    let f2 = eval_k(Dual2::from_f64(2.0 * h)).val;
    let f3 = eval_k(Dual2::from_f64(3.0 * h)).val;
    // O(h^2) one-sided forward differences at boundary kappa = 0
    let d1_fd = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h);
    let d2_fd = (2.0 * f0 - 5.0 * f1 + 4.0 * f2 - f3) / (h * h);
    assert_close(
        at0.d1[0],
        d1_fd,
        1e-6 * d1_fd.abs().max(1.0),
        "dNPV/dkappa at kappa=0",
    );
    assert_close(
        at0.d2[0][0],
        d2_fd,
        1e-4 * d2_fd.abs().max(1.0),
        "d2NPV/dkappa2 at kappa=0",
    );
}

#[test]
fn apo_seasoned_fixing_split_negative_zero_positive_keff_and_put_call_parity() {
    let as_of = d(2025, 6, 15);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.05, &dc);
    let pay_dt = d(2025, 10, 15);
    let model = CommodityApoModel::Schwartz1F(Schwartz1FParams::new(0.7, 0.35).unwrap());
    let (g, s, qty) = (1.2, 4.0, 250.0);

    // 2 realized (weights 0.3 + 0.3 = 0.6, accrued = 0.3*90 + 0.3*95 = 55.5), 2 future (weights 0.4)
    let fixings = vec![
        CommodityApoFixing::spot(d(2025, 5, 1), 0.3, 88.0, None).with_realized(90.0),
        CommodityApoFixing::spot(d(2025, 6, 15), 0.3, 92.0, None).with_realized(95.0),
        CommodityApoFixing::future(d(2025, 8, 1), d(2025, 9, 1), 0.2, 91.0, None),
        CommodityApoFixing::future(d(2025, 9, 15), d(2025, 10, 1), 0.2, 93.0, None),
    ];
    let accrued = 0.3 * 90.0 + 0.3 * 95.0; // 55.5
    let m1_exp = 0.2 * 91.0 + 0.2 * 93.0; // 36.8

    // Test negative K_eff (-5.5), exact zero K_eff (0.0), and positive K_eff (+35.0)
    for k_eff_target in [-5.5, 0.0, 35.0] {
        let strike = g * (accrued + k_eff_target) + s;
        let call = DatedCommodityApo::new(
            fixings.clone(),
            g,
            s,
            strike,
            qty,
            OptionType::Call,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap()
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
        let put = DatedCommodityApo::new(
            fixings.clone(),
            g,
            s,
            strike,
            qty,
            OptionType::Put,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap()
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();

        assert_eq!(call.realized_count, 2);
        assert_eq!(call.future_count, 2);
        assert_close(call.accrued_average, accrued, 1e-13, "accrued");
        assert_close(call.future_first_moment, m1_exp, 1e-13, "m1");
        assert_close(call.effective_strike, k_eff_target, 1e-12, "k_eff");
        let parity = qty * call.discount_factor * (g * (accrued + m1_exp) + s - strike);
        assert_close(
            call.npv - put.npv,
            parity,
            1e-11,
            "seasoned put-call parity",
        );

        if k_eff_target <= 0.0 {
            assert_close(put.npv, 0.0, 1e-14, "put == 0 when k_eff <= 0");
            assert_close(call.npv, parity, 1e-11, "call == parity when k_eff <= 0");
        }
    }

    // All-realized intrinsic and expired valuation
    let all_done = vec![
        CommodityApoFixing::spot(d(2025, 5, 1), 0.4, 80.0, None).with_realized(85.0),
        CommodityApoFixing::spot(d(2025, 6, 1), 0.6, 82.0, None).with_realized(95.0),
    ];
    let avg_done = 0.4 * 85.0 + 0.6 * 95.0; // 91.0
    let done_apo = DatedCommodityApo::new(
        all_done,
        g,
        s,
        105.0,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();
    let v_done = done_apo
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let df = disc.discount_factor(dc.year_fraction(as_of, pay_dt, None, None));
    assert_close(
        v_done.npv,
        qty * df * (g * avg_done + s - 105.0).max(0.0),
        1e-11,
        "all-realized intrinsic",
    );
    assert_eq!(v_done.future_count, 0);

    // Expired payment_date < as_of -> zero NPV
    let v_exp = done_apo
        .price_turnbull_wakeman(d(2025, 11, 1), &dc, &disc, &model)
        .unwrap();
    assert_close(v_exp.npv, 0.0, 1e-15, "expired APO == 0");

    // Smooth AD derivatives (Dual, Dual2, TapeVar) across negative K_eff
    fn eval_seasoned_neg<T: Real>(
        as_of: Date,
        dc: &DayCounter,
        pay_dt: Date,
        opt: OptionType,
        x: [T; 4], // [realized_0, future_fwd, strike, gearing]
    ) -> T {
        let disc = flat_curve(as_of, T::from_f64(0.05), dc);
        let fixings = vec![
            CommodityApoFixing::spot(d(2025, 5, 1), 0.3, T::from_f64(88.0), None)
                .with_realized(x[0]),
            CommodityApoFixing::spot(d(2025, 6, 15), 0.3, T::from_f64(92.0), None)
                .with_realized(T::from_f64(95.0)),
            CommodityApoFixing::future(d(2025, 8, 1), d(2025, 9, 1), 0.2, x[1], None),
            CommodityApoFixing::future(
                d(2025, 9, 15),
                d(2025, 10, 1),
                0.2,
                T::from_f64(93.0),
                None,
            ),
        ];
        let apo = DatedCommodityApo::new(
            fixings,
            x[3],
            T::from_f64(4.0),
            x[2],
            T::from_f64(250.0),
            opt,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();
        let m = CommodityApoModel::Schwartz1F(
            Schwartz1FParams::new(T::from_f64(0.7), T::from_f64(0.35)).unwrap(),
        );
        apo.price_turnbull_wakeman(as_of, dc, &disc, &m)
            .unwrap()
            .npv
    }

    let neg_base = [90.0, 91.0, 1.2 * (accrued - 5.5) + 4.0, 1.2];
    for opt in [OptionType::Call, OptionType::Put] {
        let d2 = eval_seasoned_neg(
            as_of,
            &dc,
            pay_dt,
            opt,
            std::array::from_fn(|i| Dual2::<4>::variable(neg_base[i], i)),
        );
        let guard = TapeScope::guard_with_capacity(2048);
        let tv: [TapeVar<f64>; 4] =
            std::array::from_fn(|i| TapeScope::with_active(|t| t.input(neg_base[i])));
        let out_tv = eval_seasoned_neg(as_of, &dc, pay_dt, opt, tv);
        let adj = TapeScope::gradient_from(out_tv);
        let g_tv: [f64; 4] = std::array::from_fn(|i| adj.gradient(tv[i]));
        let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
        stopped.clear();
        drop(stopped);

        let h = 1e-3;
        for i in 0..4 {
            let (mut up, mut dn) = (neg_base, neg_base);
            up[i] += h;
            dn[i] -= h;
            let fu = eval_seasoned_neg(as_of, &dc, pay_dt, opt, up);
            let fd = eval_seasoned_neg(as_of, &dc, pay_dt, opt, dn);
            let g_fd = (fu - fd) / (2.0 * h);
            let h_fd = (fu - 2.0 * d2.val + fd) / (h * h);
            assert_close(d2.d1[i], g_fd, 1e-7 * g_fd.abs().max(1.0), "neg K_eff d1");
            assert_close(
                g_tv[i],
                g_fd,
                1e-7 * g_fd.abs().max(1.0),
                "neg K_eff TapeVar",
            );
            assert_close(
                d2.d2[i][i],
                h_fd,
                1e-4 * h_fd.abs().max(1.0),
                "neg K_eff d2",
            );
        }
    }
}

#[test]
fn apo_cap_floor_digital_and_knockout_barrier() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.04, &dc);
    let pay_dt = d(2025, 9, 10);
    let model = CommodityApoModel::Schwartz1F(Schwartz1FParams::new(0.6, 0.34).unwrap());
    let mc_cfg = CommodityApoMcConfig {
        paths: 40_000,
        seed: 77,
        antithetic: true,
    };

    let fixings = vec![
        CommodityApoFixing::future(d(2025, 4, 1), d(2025, 5, 1), 0.25, 80.0, None),
        CommodityApoFixing::future(d(2025, 6, 1), d(2025, 7, 1), 0.25, 81.0, None),
        CommodityApoFixing::future(d(2025, 8, 1), d(2025, 9, 1), 0.50, 82.0, None),
    ];

    // 1. Cap/floor collar decomposition + TW vs MC
    let (g, s, k, qty) = (1.1, -1.0, 84.0, 100.0);
    let vanilla = DatedCommodityApo::new(
        fixings.clone(),
        g,
        s,
        k,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();
    let collared = DatedCommodityApo::new(
        fixings.clone(),
        g,
        s,
        k,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::Vanilla {
            floor: Some(2.0),
            cap: Some(14.0),
        },
        None,
    )
    .unwrap();
    let capped_only = DatedCommodityApo::new(
        fixings.clone(),
        g,
        s,
        k,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::Vanilla {
            floor: None,
            cap: Some(14.0),
        },
        None,
    )
    .unwrap();
    let shifted = DatedCommodityApo::new(
        fixings.clone(),
        g,
        s,
        k + 14.0,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();

    let tw_van = vanilla
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let tw_cap = capped_only
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let tw_shift = shifted
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    assert_close(
        tw_cap.npv,
        tw_van.npv - tw_shift.npv,
        1e-11,
        "capped call == call spread",
    );
    let tw_col = collared
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let mc_col = collared
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    assert_close(
        tw_col.npv,
        mc_col.npv,
        (4.0 * mc_col.std_error).max(0.01 * tw_col.npv),
        "collared call TW vs MC",
    );
    assert!(tw_cap.npv <= tw_van.npv && tw_cap.npv <= tw_col.npv);

    // 2. Cash-or-nothing digital: Call + Put == Q * df * B and TW vs MC
    let cash = 10.0;
    let dig_call = DatedCommodityApo::new(
        fixings.clone(),
        g,
        s,
        k,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::CashOrNothing { cash_payout: cash },
        None,
    )
    .unwrap();
    let dig_put = DatedCommodityApo::new(
        fixings.clone(),
        g,
        s,
        k,
        qty,
        OptionType::Put,
        pay_dt,
        CommodityApoPayoff::CashOrNothing { cash_payout: cash },
        None,
    )
    .unwrap();
    let tw_dc = dig_call
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let tw_dp = dig_put
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let mc_dc = dig_call
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    let mc_dp = dig_put
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    assert_close(
        tw_dc.npv + tw_dp.npv,
        qty * tw_dc.discount_factor * cash,
        1e-11,
        "TW digital call+put parity",
    );
    assert_close(
        mc_dc.npv + mc_dp.npv,
        qty * mc_dc.discount_factor * cash,
        1e-10,
        "MC digital call+put parity",
    );
    assert_close(
        tw_dc.npv,
        mc_dc.npv,
        (4.0 * mc_dc.std_error).max(0.015 * qty * cash),
        "digital call TW vs MC",
    );

    // Only the unpaired draw pays. Scaling keeps the NPV finite but overflows its error.
    let mut odd = dig_call;
    odd.strike = 100.0;
    let three = CommodityApoMcConfig {
        paths: 3,
        seed: 5,
        ..mc_cfg
    };
    let mc = |apo: &DatedCommodityApo| apo.price_monte_carlo(as_of, &dc, &disc, &model, three);
    let base = mc(&odd).unwrap();
    odd.quantity = 4e307;
    let ratio = odd.quantity / qty;
    assert!((base.npv * ratio).is_finite() && (base.std_error * ratio).is_infinite());
    assert!(matches!(
        mc(&odd),
        Err(CommodityOptionError::NumericalFailure(_))
    ));

    // A worthless digital still reports its effective strike.
    odd.gearing = 1e-307;
    assert!(
        odd.price_turnbull_wakeman(as_of, &dc, &disc, &model)
            .is_err()
    );
    assert!(mc(&odd).is_err());

    // 3. Discrete knock-out barrier: TW rejects live barrier, MC monotonicity & CRN extreme limit
    let make_bar = |ty: BarrierType, lvl: f64, rebate: f64| {
        let mut b = if matches!(ty, BarrierType::UpAndOut) {
            CommodityApoBarrier::up_and_out(lvl)
        } else {
            CommodityApoBarrier::down_and_out(lvl)
        };
        b.rebate = rebate;
        DatedCommodityApo::new(
            fixings.clone(),
            g,
            s,
            k,
            qty,
            OptionType::Call,
            pay_dt,
            CommodityApoPayoff::default(),
            Some(b),
        )
        .unwrap()
    };
    let uo_mid = make_bar(BarrierType::UpAndOut, 95.0, 0.0);
    let uo_hi = make_bar(BarrierType::UpAndOut, 115.0, 0.0);
    let uo_inf = make_bar(BarrierType::UpAndOut, 1e9, 0.0);
    assert!(matches!(
        uo_mid.price_turnbull_wakeman(as_of, &dc, &disc, &model),
        Err(CommodityOptionError::InvalidTerms(_))
    ));
    let mc_van = vanilla
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    let mc_mid = uo_mid
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    let mc_hi = uo_hi
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    let mc_inf = uo_inf
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    assert!(mc_mid.npv < mc_hi.npv && mc_hi.npv < mc_van.npv);
    assert!(
        mc_mid.knock_out_probability > mc_hi.knock_out_probability
            && mc_hi.knock_out_probability > 0.0
    );
    assert_close(
        mc_inf.npv,
        mc_van.npv,
        1e-12,
        "extreme UO barrier == vanilla CRN",
    );

    // Historical barrier breach returns exact discounted rebate in BOTH TW and MC
    let hist_fixings = vec![
        CommodityApoFixing::spot(d(2025, 1, 1), 0.5, 80.0, None).with_realized(102.0),
        CommodityApoFixing::spot(d(2025, 6, 1), 0.5, 82.0, None),
    ];
    let mut b_ko = CommodityApoBarrier::up_and_out(100.0);
    b_ko.rebate = 3.5;
    let hist_apo = DatedCommodityApo::new(
        hist_fixings,
        1.0,
        0.0,
        80.0,
        qty,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::default(),
        Some(b_ko),
    )
    .unwrap();
    let tw_ko = hist_apo
        .price_turnbull_wakeman(as_of, &dc, &disc, &model)
        .unwrap();
    let mc_ko = hist_apo
        .price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
        .unwrap();
    let exp_rebate = qty * tw_ko.discount_factor * 3.5;
    assert!(tw_ko.knocked_out_historically);
    assert_close(tw_ko.npv, exp_rebate, 1e-12, "TW historical KO rebate");
    assert_close(mc_ko.npv, exp_rebate, 1e-12, "MC historical KO rebate");
    assert_close(
        mc_ko.knock_out_probability,
        1.0,
        1e-15,
        "MC historical KO prob",
    );
}

#[test]
fn apo_ad_dual_dual2_tape_mc_and_rollback() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let pay_dt = d(2025, 11, 15);
    // Inputs: [F1, F2, strike, kappa, sigma]
    let base = [78.0, 82.5, 81.0, 0.85, 0.34];

    fn eval_apo<T: Real>(as_of: Date, dc: &DayCounter, pay_dt: Date, x: [T; 5]) -> T {
        let disc = flat_curve(as_of, T::from_f64(0.04), dc);
        let apo = DatedCommodityApo::new(
            vec![
                CommodityApoFixing::future(d(2025, 4, 1), d(2025, 5, 15), 0.4, x[0], None),
                CommodityApoFixing::future(d(2025, 8, 1), d(2025, 10, 15), 0.6, x[1], None),
            ],
            T::from_f64(1.15),
            T::from_f64(-2.0),
            x[2],
            T::from_f64(100.0),
            OptionType::Call,
            pay_dt,
            CommodityApoPayoff::Vanilla {
                floor: Some(T::from_f64(1.0)),
                cap: Some(T::from_f64(18.0)),
            },
            None,
        )
        .unwrap();
        let model = CommodityApoModel::Schwartz1F(Schwartz1FParams::new(x[3], x[4]).unwrap());
        apo.price_turnbull_wakeman(as_of, dc, &disc, &model)
            .unwrap()
            .npv
    }

    let d1 = eval_apo(
        as_of,
        &dc,
        pay_dt,
        std::array::from_fn(|i| Dual::<5>::variable(base[i], i)),
    );
    let d2 = eval_apo(
        as_of,
        &dc,
        pay_dt,
        std::array::from_fn(|i| Dual2::<5>::variable(base[i], i)),
    );

    let guard = TapeScope::guard_with_capacity(4096);
    let tv: [TapeVar<f64>; 5] =
        std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
    let out_tv = eval_apo(as_of, &dc, pay_dt, tv);
    let adj = TapeScope::gradient_from(out_tv);
    let grad_tv: [f64; 5] = std::array::from_fn(|i| adj.gradient(tv[i]));
    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);

    assert_close(d1.val(), d2.val, 1e-12, "APO Dual vs Dual2 primal");
    assert_close(out_tv.val(), d2.val, 1e-12, "APO TapeVar vs Dual2 primal");
    let h = 1e-4;
    for i in 0..5 {
        let (mut up, mut dn) = (base, base);
        up[i] += h;
        dn[i] -= h;
        let f_up = eval_apo(as_of, &dc, pay_dt, up);
        let f_dn = eval_apo(as_of, &dc, pay_dt, dn);
        let g_fd = (f_up - f_dn) / (2.0 * h);
        let h_fd = (f_up - 2.0 * d2.val + f_dn) / (h * h);
        assert_close(d1.d[i], g_fd, 1e-5 * g_fd.abs().max(1.0), "APO Dual vs FD");
        assert_close(
            d2.d1[i],
            d1.d[i],
            1e-10 * g_fd.abs().max(1.0),
            "APO Dual2 d1",
        );
        assert_close(
            grad_tv[i],
            d1.d[i],
            1e-10 * g_fd.abs().max(1.0),
            "APO TapeVar",
        );
        assert_close(
            d2.d2[i][i],
            h_fd,
            2e-3 * h_fd.abs().max(1.0),
            "APO Dual2 d2",
        );
    }

    // Pathwise MC AD including rho = 0.0 in TermFuturesVolMatrix!
    let mc_cfg = CommodityApoMcConfig {
        paths: 4_096,
        seed: 123,
        antithetic: true,
    };
    let eval_mc = |f1: Dual<2>, rho: Dual<2>| -> Dual<2> {
        let disc = flat_curve(as_of, Dual::from_f64(0.03), &dc);
        let apo = DatedCommodityApo::new(
            vec![
                CommodityApoFixing::spot(d(2025, 5, 1), 0.5, f1, Some(Dual::from_f64(0.30))),
                CommodityApoFixing::spot(
                    d(2025, 8, 1),
                    0.5,
                    Dual::from_f64(82.0),
                    Some(Dual::from_f64(0.28)),
                ),
            ],
            Dual::from_f64(1.0),
            Dual::from_f64(0.0),
            Dual::from_f64(80.0),
            Dual::from_f64(10.0),
            OptionType::Call,
            pay_dt,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();
        let one = Dual::from_f64(1.0);
        let model = CommodityApoModel::TermFuturesVolMatrix {
            correlations: vec![one, rho, rho, one],
        };
        apo.price_monte_carlo(as_of, &dc, &disc, &model, mc_cfg)
            .unwrap()
            .npv
    };
    let mc_ad = eval_mc(Dual::<2>::variable(80.0, 0), Dual::<2>::variable(0.0, 1));
    let hm = 1e-5;
    let df_fd = (eval_mc(Dual::from_f64(80.0 + hm), Dual::from_f64(0.0)).val()
        - eval_mc(Dual::from_f64(80.0 - hm), Dual::from_f64(0.0)).val())
        / (2.0 * hm);
    let drho_fd = (eval_mc(Dual::from_f64(80.0), Dual::from_f64(hm)).val()
        - eval_mc(Dual::from_f64(80.0), Dual::from_f64(-hm)).val())
        / (2.0 * hm);
    assert_close(
        mc_ad.d[0],
        df_fd,
        1e-5 * df_fd.abs().max(1.0),
        "MC pathwise delta",
    );
    assert_close(
        mc_ad.d[1],
        drho_fd,
        1e-5 * drho_fd.abs().max(1.0),
        "MC pathwise drho at rho=0",
    );

    // TapeScope::rollback_on_err invariance on invalid APO calls
    let guard = TapeScope::guard_with_capacity(256);
    let x = TapeScope::with_active(|t| t.input(80.0));
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let disc_tv = flat_curve(as_of, TapeVar::from_f64(0.04), &dc);
    let bad_apo = DatedCommodityApo::new(
        vec![CommodityApoFixing::spot(
            d(2025, 6, 1),
            1.0,
            x,
            Some(TapeVar::from_f64(0.3)),
        )],
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.0),
        x,
        TapeVar::from_f64(1.0),
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::default(),
        Some(CommodityApoBarrier::up_and_out(TapeVar::from_f64(120.0))),
    )
    .unwrap();
    assert!(
        bad_apo
            .price_turnbull_wakeman(
                as_of,
                &dc,
                &disc_tv,
                &CommodityApoModel::TermFuturesVol {
                    decorrelation_beta: TapeVar::from_f64(0.1),
                },
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}

// ============================================================================
// 2. DatedCommoditySpreadOption Tests
// ============================================================================

#[test]
fn spread_quadrature_keeps_forward_mass_when_the_exercise_boundary_is_far_away() {
    let as_of = d(2025, 1, 2);
    let end = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0., &dc);
    let leg = |forward, vol| CommoditySpreadLeg::SingleFuture {
        fixing_date: end,
        maturity_date: end,
        forward,
        vol: Some(vol),
        realized: None,
        fx_forward: None,
    };
    // Independent integration conditioning on the first future, with the
    // second future valued as a put struck at (first future - strike).
    for (f2, v1, v2, k, rho, reference) in [
        (80., 0.2, 0.2, 0., 0.9, 20.016278734604683),
        (80., 0.1, 0.0999, 2., 0.999999, 18.),
        (98., 0.2, 0.2, 2., 0.9999, 0.19464112432303265),
        (100., 0.2, 0.2, 1., 0.95, 2.0554390058155136),
    ] {
        let mut option = DatedCommoditySpreadOption::new(
            leg(100., v1),
            leg(f2, v2),
            1.,
            1.,
            k,
            1.,
            OptionType::Call,
            end,
            CommoditySpreadCorrelation::Constant(rho),
        )
        .unwrap();
        for order in [8, 64] {
            let price = |opt: &DatedCommoditySpreadOption| {
                opt.price_with_quadrature_order(as_of, &dc, &disc, order)
                    .unwrap()
                    .npv
            };
            option.option_type = OptionType::Call;
            let call = price(&option);
            option.option_type = OptionType::Put;
            let put = price(&option);
            assert_close(call - put, 100. - f2 - k, 2e-12, "forward parity");
            assert_close(call, reference, 2e-10, "conditional integration");
        }
    }
}

#[test]
fn spread_keeps_the_quoted_payoff_under_reciprocal_quantity_and_fx() {
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, 0., &dc);
    for unit in [1., 1e308] {
        let leg = |fx| CommoditySpreadLeg::SingleFuture {
            fixing_date: expiry,
            maturity_date: expiry,
            forward: unit / fx,
            vol: Some(2.),
            realized: None,
            fx_forward: Some(fx),
        };
        for side in [OptionType::Call, OptionType::Put] {
            let trade = DatedCommoditySpreadOption::new(
                leg(2.),
                leg(1.),
                1.,
                1.,
                unit,
                1. / unit,
                side,
                expiry,
                CommoditySpreadCorrelation::Constant(0.),
            )
            .unwrap();
            let p = trade.price(today, &dc, &disc).unwrap();
            let intrinsic = if side.is_call() { 0. } else { 1. };
            // Integrate a put on the second future conditional on the first.
            assert_close(
                p.npv,
                0.622_538_175_476_662 + intrinsic,
                1e-11,
                "cash premium",
            );
            let kirk = black76_undiscounted(1., 2., 5_f64.sqrt(), 1., side.is_call());
            assert_close(p.kirk_npv, kirk, 1e-13, "Kirk premium");
        }
    }
}

#[test]
fn spread_saturated_average_correlation_is_locally_constant() {
    type D = Dual2<1>;
    let today = d(2025, 1, 1);
    let expiry = d(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let c = D::from_f64;
    let price = |rho| {
        // The three input correlations form a positive definite matrix.
        // Moment matching the two futures into one lognormal leg
        // produces a log correlation above one near rho = 0.99.
        let avg = CommoditySpreadLeg::AsianAverage {
            fixings: vec![
                CommodityApoFixing::spot(expiry, 0.5, c(100.), Some(c(0.1))),
                CommodityApoFixing::future(expiry, Date(expiry.0 + 30), 0.5, c(100.), Some(c(0.4))),
            ],
            intra_leg_model: CommodityApoModel::TermFuturesVolMatrix {
                correlations: vec![c(1.), c(0.995), c(0.995), c(1.)],
            },
            fx_forward: None,
        };
        let single = CommoditySpreadLeg::SingleFuture {
            fixing_date: expiry,
            maturity_date: expiry,
            forward: c(100.),
            vol: Some(c(1.)),
            realized: None,
            fx_forward: None,
        };
        DatedCommoditySpreadOption::new(
            avg,
            single,
            c(1.),
            c(1.),
            c(1.),
            c(1.),
            OptionType::Call,
            expiry,
            CommoditySpreadCorrelation::Constant(rho),
        )
        .unwrap()
        .price(today, &dc, &flat_curve(today, c(0.), &dc))
        .unwrap()
    };
    let v = price(D::variable(0.99, 0));
    assert_eq!(v.effective_correlation.val(), 1.);
    assert_eq!(price(c(0.99001)).npv.val(), price(c(0.98999)).npv.val());
    for field in [v.effective_correlation, v.npv, v.kirk_npv] {
        assert_eq!(field.d1[0], 0.);
        assert_eq!(field.d2[0][0], 0.);
    }
    assert!(price(D::variable(0.97, 0)).npv.d1[0] < -1.);
}

#[test]
fn spread_near_tangency_preserves_price_and_strike_greeks_as_crossings_merge() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = d(2025, 1, 2);
    let end = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    let leg = |f, vol| CommoditySpreadLeg::SingleFuture {
        fixing_date: end,
        maturity_date: end,
        forward: c(f),
        vol: Some(c(vol)),
        realized: None,
        fx_forward: None,
    };
    // Independent adaptive integration on the first future. The conditional
    // put, exercise probability and density give value, -delta and gamma.
    let cases = [
        (
            0.999999,
            46.155908631058736,
            0.000708943092266096,
            -0.038908050155731184,
            1.557497109437278,
        ),
        (
            0.999999,
            46.15591063105873,
            0.0007088652792810122,
            -0.0389049352184003,
            1.5574402287540423,
        ),
        (
            1_f64.next_down(),
            46.15590593863411,
            2.4291531459061313e-11,
            -0.00012661538452008334,
            481.42802906261,
        ),
    ];
    for (rho, strike, pv, delta, gamma) in cases {
        let spread = DatedCommoditySpreadOption::new(
            leg(94.17654376791246, 0.2),
            leg(50., 0.4),
            c(1.),
            c(1.),
            D::variable(strike, 0),
            c(1.),
            OptionType::Call,
            end,
            CommoditySpreadCorrelation::Constant(c(rho)),
        )
        .unwrap();
        for order in [8, 64] {
            let price = spread
                .price_with_quadrature_order(today, &dc, &disc, order)
                .unwrap()
                .npv;
            assert_close(
                price.val,
                pv,
                1e-11_f64.min(1e-7 * pv),
                "price at a tangency",
            );
            assert_close(price.d1[0], delta, 1e-9, "strike delta");
            assert_close(
                price.d2[0][0],
                gamma,
                (1e-7 * gamma).max(2e-7),
                "strike gamma",
            );
        }
    }
}

#[test]
fn quoted_single_fixings_keep_their_deviation_and_correlation() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = d(2025, 1, 2);
    let end = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    for (f, sigma, rho) in [
        (100., 0.2, 1_f64.next_down()),
        (100., 1e-201, 0.5),
        (1e200, 0.2, 0.5),
        (1e-200, 0.2, 0.5),
    ] {
        let leg = CommoditySpreadLeg::SingleFuture {
            fixing_date: end,
            maturity_date: end,
            forward: c(f),
            vol: Some(c(sigma)),
            realized: None,
            fx_forward: None,
        };
        let r = D::variable(rho, 0);
        let price = DatedCommoditySpreadOption::new(
            leg.clone(),
            leg,
            c(1.),
            c(1.),
            c(0.),
            c(1.),
            OptionType::Call,
            end,
            CommoditySpreadCorrelation::Constant(r),
        )
        .unwrap()
        .price(today, &dc, &disc)
        .unwrap();
        assert_eq!(price.effective_correlation.into_parts(), r.into_parts());
        assert_eq!(price.leg1_std_dev.into_parts(), c(sigma).into_parts());
        // The equal-forward exchange is an ATM call with this total deviation.
        let sd = (c(2.) - r * 2.).sqrt() * sigma;
        let expected = black76_undiscounted(c(f), c(f), sd, c(1.), true);
        for (x, y) in [
            (price.npv.val, expected.val),
            (price.npv.d1[0], expected.d1[0]),
            (price.npv.d2[0][0], expected.d2[0][0]),
        ] {
            assert_close(x / y, 1., 1e-13, "exchange risk");
        }
    }
}

#[test]
fn average_weights_normalize_in_extreme_units_or_leave_the_input_unchanged() {
    let pair = |a, b| {
        [
            CommodityApoFixing::spot(d(2025, 1, 2), a, 80., Some(0.25)),
            CommodityApoFixing::spot(d(2025, 2, 2), b, 90., Some(0.3)),
        ]
    };
    let mut fixings = pair(f64::MAX, f64::MAX / 2.);
    CommodityApoFixing::normalize_weights(&mut fixings).unwrap();
    assert_eq!(fixings, pair(2. / 3., 1. / 3.));
    let original = pair(f64::MIN_POSITIVE, f64::MAX);
    let mut invalid = original;
    assert!(CommodityApoFixing::normalize_weights(&mut invalid).is_err());
    assert_eq!(invalid, original);
}

#[test]
fn mutated_commodity_options_validate_at_the_pricing_boundary() {
    let today = d(2025, 1, 2);
    let end = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, 0., &dc);
    let model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: 0.,
    };
    let mut apo = DatedCommodityApo::new(
        vec![CommodityApoFixing::spot(end, 1., 100., Some(0.2))],
        1.,
        0.,
        100.,
        1.,
        OptionType::Call,
        end,
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();
    apo.quantity = -1.;
    assert!(matches!(
        apo.price_turnbull_wakeman(today, &dc, &disc, &model),
        Err(CommodityOptionError::InvalidTerms(_))
    ));
    apo.quantity = 1.;
    apo.payment_date = today;
    assert!(matches!(
        apo.price_monte_carlo(
            today,
            &dc,
            &disc,
            &model,
            CommodityApoMcConfig {
                paths: 2,
                ..Default::default()
            }
        ),
        Err(CommodityOptionError::InvalidTerms(_))
    ));

    let leg = CommoditySpreadLeg::AsianAverage {
        fixings: apo.fixings().to_vec(),
        intra_leg_model: model,
        fx_forward: None,
    };
    let mut spread = DatedCommoditySpreadOption::new(
        leg.clone(),
        leg,
        1.,
        1.,
        0.,
        1.,
        OptionType::Call,
        end,
        CommoditySpreadCorrelation::Constant(0.5),
    )
    .unwrap();
    spread.correlation = CommoditySpreadCorrelation::Constant(1.5);
    assert!(matches!(
        spread.price(today, &dc, &disc),
        Err(CommodityOptionError::InvalidMarket(_))
    ));

    let mut swaption =
        DatedCommoditySwaption::new(today, SwapType::Payer, sample_swaption_periods(0.)).unwrap();
    swaption.expiry_date = end;
    let ou = Schwartz1FParams::new(0.5, 0.3).unwrap();
    // Both pricing methods should reject an invalid schedule even after expiry.
    for date in [today, end.add_days(1)] {
        assert!(matches!(
            swaption.price_jamshidian(date, &dc, &disc, &ou),
            Err(CommodityOptionError::InvalidTerms(_))
        ));
        assert!(matches!(
            swaption.price_gauss_hermite(date, &dc, &disc, &ou, 32),
            Err(CommodityOptionError::InvalidTerms(_))
        ));
    }
}

#[test]
fn spread_exact_margrabe_parity_all_correlations() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rate = 0.045;
    let disc = flat_curve(as_of, rate, &dc);
    let fix_dt = d(2026, 1, 2);
    let t = dc.year_fraction(as_of, fix_dt, None, None);

    let cases = [
        (85.0, 79.0, 0.32, 0.28, 1.0, 1.0),
        (110.0, 38.0, 0.48, 0.14, 1.0, 2.5),
        (55.0, 62.0, 0.12, 0.58, 1.2, 1.0),
        (72.0, 72.0, 0.30, 0.30, 1.0, 1.0),
    ];
    let rhos = [-1.0, -0.999, -0.95, -0.5, 0.0, 0.5, 0.95, 0.999, 1.0];

    for &(f1, f2, v1, v2, w1, w2) in &cases {
        for &rho in &rhos {
            let ref_call = margrabe_exchange_option(f1, f2, v1, v2, rho, rate, t, w1, w2);
            let ref_put = margrabe_exchange_option(f2, f1, v2, v1, rho, rate, t, w2, w1);

            for (opt, expected) in [(OptionType::Call, ref_call), (OptionType::Put, ref_put)] {
                let opt_inst = DatedCommoditySpreadOption::new(
                    CommoditySpreadLeg::SingleFuture {
                        fixing_date: fix_dt,
                        maturity_date: fix_dt,
                        forward: f1,
                        vol: Some(v1),
                        realized: None,
                        fx_forward: None,
                    },
                    CommoditySpreadLeg::SingleFuture {
                        fixing_date: fix_dt,
                        maturity_date: fix_dt,
                        forward: f2,
                        vol: Some(v2),
                        realized: None,
                        fx_forward: None,
                    },
                    w1,
                    w2,
                    0.0,
                    1.0,
                    opt,
                    fix_dt,
                    CommoditySpreadCorrelation::Constant(rho),
                )
                .unwrap();

                let res = opt_inst.price(as_of, &dc, &disc).unwrap();
                assert_close(
                    res.npv,
                    expected,
                    1e-11 * expected.abs().max(1.0),
                    &format!("Margrabe K=0 rho={rho} v=({v1},{v2}) {opt:?}"),
                );
                assert_close(
                    res.kirk_npv,
                    expected,
                    1e-12 * expected.abs().max(1.0),
                    &format!("Kirk K=0 exact Margrabe rho={rho}"),
                );
            }
        }
    }
}

#[test]
fn zero_strike_exchange_has_the_same_price_when_the_strike_is_active() {
    let today = Date::EPOCH;
    let end = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let c = Dual2::<2>::from_value;
    let disc = flat_curve(today, c(0.), &dc);
    let leg = |f, vol| CommoditySpreadLeg::SingleFuture {
        fixing_date: end,
        maturity_date: end,
        forward: f,
        vol: Some(c(vol)),
        realized: None,
        fx_forward: None,
    };
    // Margrabe deltas and vanillas, plus the strike density obtained by
    // conditioning log X on log(X/Y)=0 in 100-digit arithmetic.
    for (f, u, v, r, value, probability, density, cross) in [
        (
            100.,
            5.,
            0.3,
            0.9,
            98.20138745945408,
            0.004241861823038398,
            1.3825729516726024e-5,
            -2.6387523297888827e-5,
        ),
        (
            91.,
            1e-10,
            0.6,
            1_f64.next_down(),
            18.290244843816634,
            0.5567820658511446,
            0.0072324997606110315,
            -0.007232499760714323,
        ),
        (
            100.,
            0.4,
            0.05,
            0.9,
            14.114680635316864,
            0.41238500222094404,
            0.010856805585166008,
            -0.010945089853113684,
        ),
    ] {
        for side in [OptionType::Call, OptionType::Put] {
            let opt = DatedCommoditySpreadOption::new(
                leg(Dual2::variable(f, 1), u),
                leg(c(100.), v),
                c(1.),
                c(1.),
                Dual2::variable(0., 0),
                c(1.),
                side,
                end,
                CommoditySpreadCorrelation::Constant(c(r)),
            )
            .unwrap();
            let put = f64::from(side == OptionType::Put);
            for n in [8, 64] {
                let p = opt
                    .price_with_quadrature_order(today, &dc, &disc, n)
                    .unwrap()
                    .npv;
                assert_close(p.val, value + put * (100. - f), 2e-12, "exchange");
                assert_close(p.d1[0], put - probability, 2e-14, "strike slope");
                assert_close(p.d2[0][0], density, 2e-14, "strike density");
                assert_close(p.d2[0][1], cross, 2e-14, "mixed strike/forward");
            }
        }
    }
}

#[test]
fn spread_nonzero_strike_parity_symmetry_and_2d_gh_reference() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.035, &dc);
    let fix_dt = d(2025, 10, 2);
    let pay_dt = d(2025, 10, 15);
    let t = dc.year_fraction(as_of, fix_dt, None, None);
    let df = disc.discount_factor(dc.year_fraction(as_of, pay_dt, None, None));

    // Independent high-precision composite Gauss-Legendre reference on z in [-12, 12]
    // (60 panels x 16-pt GL = 960 nodes, exact to ~1e-13 across all rho in [-1, 1] and K in R)
    let gl_ref = |m1: f64, m2: f64, k: f64, s1: f64, s2: f64, rho: f64, opt: OptionType| -> f64 {
        let gl = gauss_jacobi(16, 0.0, 0.0).unwrap();
        let inv_s2pi = 1.0 / std::f64::consts::TAU.sqrt();
        let (a_m1, a_m2, a_k, a_s1, a_s2, is_call) = if k < 0.0 {
            (m2, m1, -k, s2, s1, !opt.is_call())
        } else {
            (m1, m2, k, s1, s2, opt.is_call())
        };
        let omr2 = (1.0 - rho * rho).max(0.0);
        let s_cond = a_s1 * omr2.sqrt();
        let rv1 = rho * a_s1;
        let (h1, h2) = (-0.5 * rv1 * rv1, -0.5 * a_s2 * a_s2);
        let n_panels = 60;
        let (lo_all, hi_all) = (-12.0, 12.0);
        let step = (hi_all - lo_all) / n_panels as f64;
        let mut acc = 0.0;
        for p in 0..n_panels {
            let a = lo_all + p as f64 * step;
            let mid = a + 0.5 * step;
            let half = 0.5 * step;
            for (&u, &w) in gl.nodes().iter().zip(gl.weights()) {
                let z = mid + half * u;
                let mu_cond = a_m1 * (rv1 * z + h1).exp();
                let k_cond = a_m2 * (a_s2 * z + h2).exp() + a_k;
                let v = if s_cond <= 1e-14 {
                    let sgn = if is_call { 1.0 } else { -1.0 };
                    (sgn * (mu_cond - k_cond)).max(0.0)
                } else {
                    black76_undiscounted(mu_cond, k_cond, s_cond, 1.0, is_call)
                };
                acc += half * w * (-0.5 * z * z).exp() * inv_s2pi * v;
            }
        }
        acc
    };

    let (f1, f2, v1, v2, w1, w2, qty) = (92.0, 41.0, 0.36, 0.28, 1.0, 2.0, 50.0);
    for &k in &[-14.0, 6.5, 18.0] {
        for &rho in &[-1.0, -0.95, -0.35, 0.0, 0.6, 0.92, 1.0] {
            let build = |l1_f, l1_v, l2_f, l2_v, ww1, ww2, kk, opt| {
                DatedCommoditySpreadOption::new(
                    CommoditySpreadLeg::SingleFuture {
                        fixing_date: fix_dt,
                        maturity_date: fix_dt,
                        forward: l1_f,
                        vol: Some(l1_v),
                        realized: None,
                        fx_forward: None,
                    },
                    CommoditySpreadLeg::SingleFuture {
                        fixing_date: fix_dt,
                        maturity_date: fix_dt,
                        forward: l2_f,
                        vol: Some(l2_v),
                        realized: None,
                        fx_forward: None,
                    },
                    ww1,
                    ww2,
                    kk,
                    qty,
                    opt,
                    pay_dt,
                    CommoditySpreadCorrelation::Constant(rho),
                )
                .unwrap()
                .price(as_of, &dc, &disc)
                .unwrap()
            };

            let vc = build(f1, v1, f2, v2, w1, w2, k, OptionType::Call);
            let vp = build(f1, v1, f2, v2, w1, w2, k, OptionType::Put);
            let v_swap = build(f2, v2, f1, v1, w2, w1, -k, OptionType::Put);

            let parity = qty * df * (w1 * f1 - w2 * f2 - k);
            assert_close(
                vc.npv - vp.npv,
                parity,
                1e-10,
                &format!("spread parity k={k} rho={rho}"),
            );
            assert_close(
                vc.npv,
                v_swap.npv,
                1e-10,
                &format!("spread swap symmetry k={k} rho={rho}"),
            );
            assert_close(
                vc.kirk_difference,
                vc.npv - vc.kirk_npv,
                1e-13,
                "kirk_difference",
            );

            if rho.abs() < 1.0 {
                let ref_gl = qty
                    * df
                    * gl_ref(
                        w1 * f1,
                        w2 * f2,
                        k,
                        v1 * t.sqrt(),
                        v2 * t.sqrt(),
                        rho,
                        OptionType::Call,
                    );
                assert_close(
                    vc.npv,
                    ref_gl,
                    1e-10 * vc.npv.abs().max(1.0),
                    &format!("1D cond GH vs composite GL ref k={k} rho={rho}"),
                );
            } else {
                // At |rho|=1, verify analytical closed-form vs 960-pt composite GL of kinked 1D payoff
                let ref_gl = qty
                    * df
                    * gl_ref(
                        w1 * f1,
                        w2 * f2,
                        k,
                        v1 * t.sqrt(),
                        v2 * t.sqrt(),
                        rho,
                        OptionType::Call,
                    );
                assert_close(
                    vc.npv,
                    ref_gl,
                    1e-3 * vc.npv.abs().max(1.0),
                    &format!("|rho|=1 analytical vs composite GL k={k} rho={rho}"),
                );
            }
            // Kirk should be close near ATM for moderate positive rho, while exact GH stays exact everywhere
            if (0.5..=0.95).contains(&rho) && k > 0.0 && k < 10.0 {
                assert!(vc.kirk_difference.abs() < 0.03 * vc.npv.max(1.0));
            }
        }
    }
}

#[test]
fn spread_calendar_crack_fx_and_asian_seasoned_legs() {
    let as_of = d(2025, 4, 1);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.04, &dc);
    let pay_dt = d(2025, 10, 15);

    // 1. Calendar spread under Schwartz1F with simultaneous fixing -> exact rho = 1.0
    let s1f = Schwartz1FParams::new(1.1, 0.40).unwrap();
    let cal_same = DatedCommoditySpreadOption::new(
        CommoditySpreadLeg::SingleFuture {
            fixing_date: d(2025, 8, 1),
            maturity_date: d(2025, 9, 1),
            forward: 78.0,
            vol: None,
            realized: None,
            fx_forward: None,
        },
        CommoditySpreadLeg::SingleFuture {
            fixing_date: d(2025, 8, 1),
            maturity_date: d(2026, 2, 1),
            forward: 75.0,
            vol: None,
            realized: None,
            fx_forward: None,
        },
        1.0,
        1.0,
        2.0,
        100.0,
        OptionType::Call,
        pay_dt,
        CommoditySpreadCorrelation::Schwartz1F(s1f),
    )
    .unwrap();
    let v_same = cal_same.price(as_of, &dc, &disc).unwrap();
    assert_close(
        v_same.effective_correlation,
        1.0,
        1e-14,
        "Schwartz1F simultaneous rho=1",
    );
    assert!(v_same.npv > 0.0);

    // 2. FX forward conversion equivalence on crack/spark spread
    let fx = 1.15;
    let with_fx = DatedCommoditySpreadOption::new(
        CommoditySpreadLeg::SingleFuture {
            fixing_date: d(2025, 9, 1),
            maturity_date: d(2025, 9, 15),
            forward: 98.0,
            vol: Some(0.32),
            realized: None,
            fx_forward: None,
        },
        CommoditySpreadLeg::SingleFuture {
            fixing_date: d(2025, 9, 1),
            maturity_date: d(2025, 9, 15),
            forward: 72.0,
            vol: Some(0.29),
            realized: None,
            fx_forward: Some(fx),
        },
        1.0,
        1.0,
        8.0,
        200.0,
        OptionType::Call,
        pay_dt,
        CommoditySpreadCorrelation::ExponentialMaturityDecay {
            base_rho: 0.78,
            beta: 0.25,
        },
    )
    .unwrap()
    .price(as_of, &dc, &disc)
    .unwrap();
    let pre_scaled = DatedCommoditySpreadOption::new(
        CommoditySpreadLeg::SingleFuture {
            fixing_date: d(2025, 9, 1),
            maturity_date: d(2025, 9, 15),
            forward: 98.0,
            vol: Some(0.32),
            realized: None,
            fx_forward: None,
        },
        CommoditySpreadLeg::SingleFuture {
            fixing_date: d(2025, 9, 1),
            maturity_date: d(2025, 9, 15),
            forward: 72.0 * fx,
            vol: Some(0.29),
            realized: None,
            fx_forward: None,
        },
        1.0,
        1.0,
        8.0,
        200.0,
        OptionType::Call,
        pay_dt,
        CommoditySpreadCorrelation::ExponentialMaturityDecay {
            base_rho: 0.78,
            beta: 0.25,
        },
    )
    .unwrap()
    .price(as_of, &dc, &disc)
    .unwrap();
    assert_close(with_fx.npv, pre_scaled.npv, 1e-12, "FX forward conversion");

    // 3. Asian APO spread legs: 1 fully seasoned leg reduces to exact 1D Black-76
    let leg1_asian = CommoditySpreadLeg::AsianAverage {
        fixings: vec![
            CommodityApoFixing::spot(d(2025, 3, 15), 0.5, 90.0, Some(0.30)).with_realized(92.0),
            CommodityApoFixing::spot(d(2025, 7, 15), 0.5, 94.0, Some(0.30)),
        ],
        intra_leg_model: CommodityApoModel::TermFuturesVol {
            decorrelation_beta: 0.2,
        },
        fx_forward: None,
    };
    let leg2_done = CommoditySpreadLeg::AsianAverage {
        fixings: vec![
            CommodityApoFixing::spot(d(2025, 2, 15), 0.5, 40.0, Some(0.25)).with_realized(41.0),
            CommodityApoFixing::spot(d(2025, 3, 15), 0.5, 42.0, Some(0.25)).with_realized(43.0),
        ],
        intra_leg_model: CommodityApoModel::TermFuturesVol {
            decorrelation_beta: 0.2,
        },
        fx_forward: None,
    };
    let sp_asian = DatedCommoditySpreadOption::new(
        leg1_asian,
        leg2_done,
        1.0,
        2.0,
        5.0,
        10.0,
        OptionType::Call,
        pay_dt,
        CommoditySpreadCorrelation::Constant(0.6),
    )
    .unwrap();
    let v_asian = sp_asian.price(as_of, &dc, &disc).unwrap();
    // Leg 1 has accrued = 46, live future = 0.5 * 94 = 47, sd = 0.30 * sqrt(t_fix)
    // Leg 2 fully realized = 2 * 42 = 84 -> k_eff = 5 - 46 + 84 = 43
    let t_live = dc.year_fraction(as_of, d(2025, 7, 15), None, None);
    let df = disc.discount_factor(dc.year_fraction(as_of, pay_dt, None, None));
    let ref_1d = 10.0 * black76_price(47.0, 43.0, 0.30, t_live, df, true);
    assert_close(
        v_asian.effective_strike,
        43.0,
        1e-13,
        "seasoned Asian spread k_eff",
    );
    assert_close(
        v_asian.npv,
        ref_1d,
        1e-11,
        "1-seasoned Asian spread == Black76",
    );
    assert_close(
        v_asian.kirk_npv,
        ref_1d,
        1e-11,
        "1-seasoned Kirk == Black76",
    );

    // Expired spread option == 0
    let v_exp = sp_asian.price(d(2025, 11, 1), &dc, &disc).unwrap();
    assert_close(v_exp.npv, 0.0, 1e-15, "expired spread == 0");

    // Both legs are fully realized. An overflowing accrual can hide behind a zero call.
    let mut oversized = sp_asian;
    oversized.leg1 = oversized.leg2.clone();
    oversized.weight2 = f64::MAX;
    assert!(matches!(
        oversized.price(as_of, &dc, &disc),
        Err(CommodityOptionError::NumericalFailure(_))
    ));
}

#[test]
fn spread_ad_dual_dual2_tape_perfect_corr_and_rollback() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let fix_dt = d(2025, 10, 2);
    let pay_dt = d(2025, 10, 10);

    fn eval_sp<T: Real>(as_of: Date, dc: &DayCounter, fix_dt: Date, pay_dt: Date, x: [T; 6]) -> T {
        let disc = flat_curve(as_of, T::from_f64(0.04), dc);
        let inst = DatedCommoditySpreadOption::new(
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: x[0],
                vol: Some(x[3]),
                realized: None,
                fx_forward: None,
            },
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: x[1],
                vol: Some(x[4]),
                realized: None,
                fx_forward: None,
            },
            T::from_f64(1.0),
            T::from_f64(1.0),
            x[2],
            T::from_f64(25.0),
            OptionType::Call,
            pay_dt,
            CommoditySpreadCorrelation::Constant(x[5]),
        )
        .unwrap();
        inst.price(as_of, dc, &disc).unwrap().npv
    }

    // Test smooth rho=0.65, steep split-normal rho=-0.95, zero strike K=0, and negative strike K=-12
    for &(label, base) in &[
        ("smooth", [95.0, 78.0, 8.0, 0.34, 0.29, 0.65]),
        ("steep_neg_rho", [95.0, 78.0, 8.0, 0.34, 0.29, -0.95]),
        ("zero_strike", [95.0, 82.0, 0.0, 0.34, 0.29, 0.55]),
        ("neg_strike", [76.0, 92.0, -12.0, 0.32, 0.30, 0.72]),
    ] {
        let d1 = eval_sp(
            as_of,
            &dc,
            fix_dt,
            pay_dt,
            std::array::from_fn(|i| Dual::<6>::variable(base[i], i)),
        );
        let d2 = eval_sp(
            as_of,
            &dc,
            fix_dt,
            pay_dt,
            std::array::from_fn(|i| Dual2::<6>::variable(base[i], i)),
        );

        let guard = TapeScope::guard_with_capacity(8192);
        let tv: [TapeVar<f64>; 6] =
            std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
        let out_tv = eval_sp(as_of, &dc, fix_dt, pay_dt, tv);
        let adj = TapeScope::gradient_from(out_tv);
        let grad_tv: [f64; 6] = std::array::from_fn(|i| adj.gradient(tv[i]));
        let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
        stopped.clear();
        drop(stopped);

        assert_close(d1.val(), d2.val, 1e-11, label);
        assert_close(out_tv.val(), d2.val, 1e-11, label);
        let h = 1e-4;
        for i in 0..6 {
            let (mut up, mut dn) = (base, base);
            up[i] += h;
            dn[i] -= h;
            let f_up = eval_sp(as_of, &dc, fix_dt, pay_dt, up);
            let f_dn = eval_sp(as_of, &dc, fix_dt, pay_dt, dn);
            let g_fd = (f_up - f_dn) / (2.0 * h);
            let h_fd = (f_up - 2.0 * d2.val + f_dn) / (h * h);
            assert_close(
                d1.d[i],
                g_fd,
                1e-5 * g_fd.abs().max(1.0),
                &format!("{label} d1[{i}]"),
            );
            assert_close(
                d2.d1[i],
                d1.d[i],
                1e-9 * g_fd.abs().max(1.0),
                &format!("{label} d2.d1[{i}]"),
            );
            assert_close(
                grad_tv[i],
                d1.d[i],
                1e-9 * g_fd.abs().max(1.0),
                &format!("{label} tape[{i}]"),
            );
            assert_close(
                d2.d2[i][i],
                h_fd,
                2e-3 * h_fd.abs().max(1.0),
                &format!("{label} d2[{i}]"),
            );
        }
    }

    fn eval_p1<T: Real>(as_of: Date, dc: &DayCounter, fix_dt: Date, pay_dt: Date, x: [T; 5]) -> T {
        let disc = flat_curve(as_of, T::from_f64(0.03), dc);
        let inst = DatedCommoditySpreadOption::new(
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: x[0],
                vol: Some(x[3]),
                realized: None,
                fx_forward: None,
            },
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: x[1],
                vol: Some(x[4]),
                realized: None,
                fx_forward: None,
            },
            T::from_f64(1.0),
            T::from_f64(1.0),
            x[2],
            T::from_f64(10.0),
            OptionType::Call,
            pay_dt,
            CommoditySpreadCorrelation::Constant(T::from_f64(1.0)),
        )
        .unwrap();
        inst.price(as_of, dc, &disc).unwrap().npv
    }

    // Perfect correlation rho = +1.0 (2 crossing roots when 0 < s1 < s2 AND 1 root when s1 > s2)
    // Verifies IFT root lift through Dual and Dual2!
    for &(label, base) in &[
        ("rho1_two_roots", [92.0, 80.0, 5.0, 0.20, 0.45]),
        ("rho1_one_root", [92.0, 80.0, 5.0, 0.45, 0.20]),
    ] {
        let d2 = eval_p1(
            as_of,
            &dc,
            fix_dt,
            pay_dt,
            std::array::from_fn(|i| Dual2::<5>::variable(base[i], i)),
        );
        let h = 1e-4;
        for i in 0..5 {
            let (mut up, mut dn) = (base, base);
            up[i] += h;
            dn[i] -= h;
            let (fu, fd) = (
                eval_p1(as_of, &dc, fix_dt, pay_dt, up),
                eval_p1(as_of, &dc, fix_dt, pay_dt, dn),
            );
            let g_fd = (fu - fd) / (2.0 * h);
            let h_fd = (fu - 2.0 * d2.val + fd) / (h * h);
            assert_close(
                d2.d1[i],
                g_fd,
                1e-5 * g_fd.abs().max(1.0),
                &format!("{label} d1[{i}]"),
            );
            assert_close(
                d2.d2[i][i],
                h_fd,
                2e-3 * h_fd.abs().max(1.0),
                &format!("{label} d2[{i}]"),
            );
        }
    }

    // TapeScope::rollback_on_err on invalid spread correlation
    let guard = TapeScope::guard_with_capacity(256);
    let x = TapeScope::with_active(|t| t.input(90.0));
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let bad = DatedCommoditySpreadOption::new(
        CommoditySpreadLeg::SingleFuture {
            fixing_date: fix_dt,
            maturity_date: fix_dt,
            forward: x,
            vol: Some(TapeVar::from_f64(0.3)),
            realized: None,
            fx_forward: None,
        },
        CommoditySpreadLeg::SingleFuture {
            fixing_date: fix_dt,
            maturity_date: fix_dt,
            forward: TapeVar::from_f64(80.0),
            vol: Some(TapeVar::from_f64(0.25)),
            realized: None,
            fx_forward: None,
        },
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(5.0),
        TapeVar::from_f64(1.0),
        OptionType::Call,
        pay_dt,
        CommoditySpreadCorrelation::Constant(TapeVar::from_f64(1.25)),
    );
    assert!(matches!(bad, Err(CommodityOptionError::InvalidMarket(_))));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}

// ============================================================================
// 3. DatedCommoditySwaption Tests (Schwartz-1F Jamshidian + 1D GH)
// ============================================================================

fn sample_swaption_periods<T: Real>(shift_k: T) -> Vec<CommoditySwaptionPeriod<T>> {
    let raw = [
        (100.0, d(2025, 10, 15), d(2025, 10, 25), 76.0, 75.5),
        (150.0, d(2025, 12, 15), d(2025, 12, 24), 78.5, 77.0),
        (120.0, d(2026, 2, 15), d(2026, 2, 25), 80.0, 79.0),
        (180.0, d(2026, 4, 15), d(2026, 4, 24), 79.2, 80.5),
        (130.0, d(2026, 6, 15), d(2026, 6, 25), 77.8, 78.5),
        (110.0, d(2026, 8, 15), d(2026, 8, 25), 76.5, 77.0),
    ];
    raw.iter()
        .map(|&(n, mat, pay, fwd, fix)| CommoditySwaptionPeriod {
            notional: T::from_f64(n),
            futures_maturity: mat,
            payment_date: pay,
            forward_price: T::from_f64(fwd),
            fixed_price: T::from_f64(fix) + shift_k,
        })
        .collect()
}

#[test]
fn swaption_critical_strikes_fund_the_fixed_leg_through_fourth_order() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let x = Jet1::variable(Jet1::variable(Dual2::variable(0., 0)));
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    for vol in [0.02, 0.2] {
        let model = Schwartz1FParams::new(c(0.7), c(vol)).unwrap();
        let period = |n| {
            let date = expiry.add_days(n * 365);
            CommoditySwaptionPeriod {
                notional: c(1.),
                futures_maturity: date,
                payment_date: date,
                forward_price: c(100.),
                fixed_price: x * (100. * vol) + 100.,
            }
        };
        for n in [1, 3] {
            let swap =
                DatedCommoditySwaption::new(expiry, SwapType::Payer, (0..n).map(period).collect())
                    .unwrap();
            let r = swap.price_jamshidian(today, &dc, &disc, &model).unwrap();
            let residual = r.components.iter().fold(-r.fixed_leg_pv, |sum, leg| {
                sum + leg.weight * leg.critical_strike
            });
            assert!(residual.dv.v.d2[0][0].abs() < 1e-12, "{residual:?}");
            assert!(residual.dv.dv.d2[0][0].abs() < 1e-12, "{residual:?}");
            if n == 1 {
                // At expiry the loading is one. The state is ln(K/F) plus half the variance.
                let state = r.critical_state_x.unwrap();
                assert!((state.dv.v.d2[0][0] - 2. * vol.powi(3)).abs() < 1e-13);
                assert!((state.dv.dv.d2[0][0] + 6. * vol.powi(4)).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn swaption_jamshidian_vs_gauss_hermite_under_1e11_grid() {
    let as_of = d(2025, 1, 2);
    let expiry = d(2025, 9, 15);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.045, &dc);

    for &kappa in &[0.0, 1e-6, 0.45, 1.35, 2.8] {
        for &sigma in &[0.15, 0.38, 0.65] {
            let model = Schwartz1FParams::new(kappa, sigma).unwrap();
            for &shift in &[-22.0, 0.0, 25.0] {
                let periods = sample_swaption_periods(shift);
                let payer =
                    DatedCommoditySwaption::new(expiry, SwapType::Payer, periods.clone()).unwrap();
                let receiver =
                    DatedCommoditySwaption::new(expiry, SwapType::Receiver, periods).unwrap();

                let jp = payer.price_jamshidian(as_of, &dc, &disc, &model).unwrap();
                let jr = receiver
                    .price_jamshidian(as_of, &dc, &disc, &model)
                    .unwrap();
                let ghp = payer
                    .price_gauss_hermite(as_of, &dc, &disc, &model, 64)
                    .unwrap();
                let ghr = receiver
                    .price_gauss_hermite(as_of, &dc, &disc, &model, 64)
                    .unwrap();

                let scale = jp.fixed_leg_pv.abs().max(1.0);
                assert_close(
                    jp.npv,
                    ghp,
                    1e-11 * scale,
                    &format!("Payer Jamshidian vs GH k={kappa} s={sigma} shift={shift}"),
                );
                assert_close(
                    jr.npv,
                    ghr,
                    1e-11 * scale,
                    &format!("Receiver Jamshidian vs GH k={kappa} s={sigma} shift={shift}"),
                );

                // Payer - Receiver == swap_pv
                assert_close(
                    jp.npv - jr.npv,
                    jp.swap_pv,
                    1e-10 * scale,
                    "swaption parity",
                );
                assert_close(ghp - ghr, jp.swap_pv, 1e-10 * scale, "GH swaption parity");

                // Critical strike identity: sum(weight_m * K*_m) == fixed_leg_pv
                let crit_sum: f64 = jp
                    .components
                    .iter()
                    .map(|c| c.weight * c.critical_strike)
                    .sum();
                assert_close(
                    crit_sum,
                    jp.fixed_leg_pv,
                    1e-10 * scale,
                    "sum c_m K*_m == C_fix",
                );

                // Component PV sum == swaption NPV
                let comp_sum: f64 = jp.components.iter().map(|c| c.option_pv).sum();
                assert_close(comp_sum, jp.npv, 1e-11 * scale, "sum comp_pv == npv");
            }
        }
    }
}

#[test]
fn swaption_single_period_matches_black76_and_edge_cases() {
    let as_of = d(2025, 1, 2);
    let expiry = d(2025, 7, 2);
    let mat = d(2025, 11, 2);
    let pay = d(2025, 11, 10);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0.04, &dc);
    let model = Schwartz1FParams::new(0.9, 0.42).unwrap();

    let t_e = dc.year_fraction(as_of, expiry, None, None);
    let t_m = dc.year_fraction(as_of, mat, None, None);
    let df_pay = disc.discount_factor(dc.year_fraction(as_of, pay, None, None));
    let nu = model
        .log_futures_covariance(t_e, t_m, t_e, t_m)
        .unwrap()
        .sqrt();
    let (notional, fwd, fix) = (250.0, 84.0, 81.5);

    for swap_ty in [SwapType::Payer, SwapType::Receiver] {
        let sw = DatedCommoditySwaption::new(
            expiry,
            swap_ty,
            vec![CommoditySwaptionPeriod {
                notional,
                futures_maturity: mat,
                payment_date: pay,
                forward_price: fwd,
                fixed_price: fix,
            }],
        )
        .unwrap();
        let vj = sw.price_jamshidian(as_of, &dc, &disc, &model).unwrap();
        let vgh = sw
            .price_gauss_hermite(as_of, &dc, &disc, &model, 64)
            .unwrap();
        let ref_b76 = notional
            * black76_price(
                fwd,
                fix,
                nu,
                1.0,
                df_pay,
                matches!(swap_ty, SwapType::Payer),
            );
        let scale = ref_b76.abs().max(1.0);
        assert_close(
            vj.npv,
            ref_b76,
            1e-12 * scale,
            "1-period swaption == Black76",
        );
        assert_close(vgh, ref_b76, 1e-12 * scale, "1-period GH == Black76");
        assert_close(
            vj.components[0].critical_strike,
            fix,
            1e-12,
            "1-period K* == K",
        );
    }

    // Edge cases: negative fixed leg PV, zero vol, expiry == as_of, expired
    let neg_fix =
        DatedCommoditySwaption::new(expiry, SwapType::Payer, sample_swaption_periods(-100.0))
            .unwrap();
    let v_neg_p = neg_fix.price_jamshidian(as_of, &dc, &disc, &model).unwrap();
    assert_close(
        v_neg_p.npv,
        v_neg_p.swap_pv,
        1e-11,
        "payer C_fix<=0 == swap_pv",
    );
    assert_close(
        neg_fix
            .price_gauss_hermite(as_of, &dc, &disc, &model, 64)
            .unwrap(),
        v_neg_p.swap_pv,
        1e-11,
        "GH payer C_fix<=0 == swap_pv",
    );

    let zero_vol = Schwartz1FParams::new(0.9, 0.0).unwrap();
    let sw_atm =
        DatedCommoditySwaption::new(expiry, SwapType::Payer, sample_swaption_periods(0.0)).unwrap();
    let v_zv = sw_atm
        .price_jamshidian(as_of, &dc, &disc, &zero_vol)
        .unwrap();
    assert_close(v_zv.npv, v_zv.swap_pv.max(0.0), 1e-12, "zero-vol intrinsic");

    let v_exp = sw_atm
        .price_jamshidian(d(2025, 10, 1), &dc, &disc, &model)
        .unwrap();
    assert_close(v_exp.npv, 0.0, 1e-15, "expired swaption == 0");
    assert_close(
        sw_atm
            .price_gauss_hermite(d(2025, 10, 1), &dc, &disc, &model, 64)
            .unwrap(),
        0.0,
        1e-15,
        "expired GH swaption == 0",
    );

    // Extreme deep OTM (|z*| > 38) remains finite and zero without overflow
    let deep_otm =
        DatedCommoditySwaption::new(expiry, SwapType::Payer, sample_swaption_periods(1.0e9))
            .unwrap();
    let v_otm = deep_otm
        .price_jamshidian(as_of, &dc, &disc, &model)
        .unwrap();
    assert_close(v_otm.npv, 0.0, 1e-14, "extreme deep OTM swaption == 0");
    assert!(v_otm.critical_state_z.unwrap() > 38.0);

    // The trivial payoff still reports every component's volatility and sensitivities.
    let d = Dual::<1>::from_value;
    let legs = sample_swaption_periods(d(-100.0));
    let swaption = DatedCommoditySwaption::new(as_of.add_days(60), SwapType::Payer, legs).unwrap();
    let model = Schwartz1FParams::new(Dual::variable(0.0, 0) * 1e308, d(4.0)).unwrap();
    let disc = flat_curve(as_of, d(0.0), &dc);
    assert!(matches!(
        swaption.price_jamshidian(as_of, &dc, &disc, &model),
        Err(CommodityOptionError::NumericalFailure(_))
    ));
}

#[test]
fn swaption_zero_loadings_and_separated_gaussian_tails() {
    let as_of = Date::EPOCH;
    let expiry = as_of.add_days(365);
    let later = expiry.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, 0., &dc);
    let leg = |maturity| CommoditySwaptionPeriod {
        notional: 1.,
        futures_maturity: maturity,
        payment_date: maturity,
        forward_price: 110.,
        fixed_price: 100.,
    };
    for (periods, kappa, sigma, strike, sd) in [
        (vec![leg(later)], 0., 80., 100., 80.),
        (vec![leg(later)], 0., 1e9, 100., 1e9),
        (vec![leg(later)], 1000., 0.25, 100., 0.),
        (
            vec![
                leg(expiry),
                CommoditySwaptionPeriod {
                    notional: 1e18,
                    fixed_price: 110.,
                    ..leg(later)
                },
            ],
            1000.,
            0.25 * 2000_f64.sqrt(),
            100.,
            0.25,
        ),
        // The second future is deterministic and offsets ten of the first leg's strike.
        (
            vec![leg(expiry), leg(later)],
            1000.,
            0.25 * 2000_f64.sqrt(),
            90.,
            0.25,
        ),
    ] {
        let model = Schwartz1FParams::new(kappa, sigma).unwrap();
        let mut parity = 0.;
        for side in [SwapType::Payer, SwapType::Receiver] {
            let swap = DatedCommoditySwaption::new(expiry, side, periods.clone()).unwrap();
            let call = side == SwapType::Payer;
            let expected = black76_undiscounted(110., strike, sd, 1., call);
            let exact = swap.price_jamshidian(as_of, &dc, &disc, &model).unwrap();
            let gh = swap
                .price_gauss_hermite(as_of, &dc, &disc, &model, 64)
                .unwrap();
            assert_close(exact.npv, expected, 1e-10, "Jamshidian");
            assert_close(exact.swap_pv, 110. - strike, 1e-12, "net swap");
            assert_close(gh, expected, 1e-10, "quadrature");
            assert_eq!(exact.critical_state_x.is_none(), sd == 0.);
            if exact.critical_state_x.is_some() {
                let cost = exact
                    .components
                    .iter()
                    .map(|l| l.weight * l.critical_strike)
                    .sum();
                assert_close(cost, exact.fixed_leg_pv, 1e-12, "exercise cost");
            }
            parity += if call { exact.npv } else { -exact.npv };
        }
        assert_close(parity, 110. - strike, 1e-10, "payer minus receiver");
    }

    let atm = CommoditySwaptionPeriod {
        forward_price: 100.,
        ..leg(expiry)
    };
    let swap = DatedCommoditySwaption::new(expiry, SwapType::Payer, vec![atm]).unwrap();
    let tiny = Schwartz1FParams::new(0., 1e-8).unwrap();
    let gh = swap
        .price_gauss_hermite(as_of, &dc, &disc, &tiny, 16)
        .unwrap();
    assert_close(
        gh,
        1e-6 / std::f64::consts::TAU.sqrt(),
        1e-10,
        "near-zero volatility",
    );

    // A nonzero subnormal loading can put the critical state beyond binary64.
    let model = Schwartz1FParams::new(744., 40.).unwrap();
    let swap = DatedCommoditySwaption::new(expiry, SwapType::Payer, vec![leg(later)]).unwrap();
    assert!(matches!(
        swap.price_jamshidian(as_of, &dc, &disc, &model),
        Err(CommodityOptionError::NumericalFailure(_))
    ));
}

#[test]
fn swaption_ad_dual_dual2_tape_ift_and_rollback() {
    let as_of = d(2025, 1, 2);
    let expiry = d(2025, 9, 15);
    let dc = DayCounter::Act365Fixed;
    // Inputs: [F0, F_last, K_mid, kappa, sigma]
    let base = [76.0, 76.5, 79.0, 1.10, 0.38];

    fn eval_sw<T: Real>(as_of: Date, expiry: Date, dc: &DayCounter, x: [T; 5]) -> (T, T, T, T) {
        let disc = flat_curve(as_of, T::from_f64(0.045), dc);
        let mut periods = sample_swaption_periods(T::zero());
        periods[0].forward_price = x[0];
        periods[5].forward_price = x[1];
        periods[2].fixed_price = x[2];
        let sw = DatedCommoditySwaption::new(expiry, SwapType::Payer, periods).unwrap();
        let model = Schwartz1FParams::new(x[3], x[4]).unwrap();
        let vj = sw.price_jamshidian(as_of, dc, &disc, &model).unwrap();
        let vgh = sw
            .price_gauss_hermite(as_of, dc, &disc, &model, 64)
            .unwrap();
        (
            vj.npv,
            vgh,
            vj.critical_state_x.unwrap(),
            vj.components[2].critical_strike,
        )
    }

    let d1 = eval_sw(
        as_of,
        expiry,
        &dc,
        std::array::from_fn(|i| Dual::<5>::variable(base[i], i)),
    );
    let d2 = eval_sw(
        as_of,
        expiry,
        &dc,
        std::array::from_fn(|i| Dual2::<5>::variable(base[i], i)),
    );

    let guard = TapeScope::guard_with_capacity(8192);
    let tv: [TapeVar<f64>; 5] =
        std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
    let (npv_j_tv, npv_gh_tv, x_tv, k2_tv) = eval_sw(as_of, expiry, &dc, tv);
    let adj_j = TapeScope::gradient_from(npv_j_tv);
    let adj_gh = TapeScope::gradient_from(npv_gh_tv);
    let adj_x = TapeScope::gradient_from(x_tv);
    let grad_j_tv: [f64; 5] = std::array::from_fn(|i| adj_j.gradient(tv[i]));
    let grad_gh_tv: [f64; 5] = std::array::from_fn(|i| adj_gh.gradient(tv[i]));
    let grad_x_tv: [f64; 5] = std::array::from_fn(|i| adj_x.gradient(tv[i]));
    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);

    let sw_scale = d2.0.val.abs().max(1.0);
    assert_close(
        d1.0.val(),
        d2.0.val,
        1e-12 * sw_scale,
        "swaption Jamshidian Dual vs Dual2",
    );
    assert_close(
        d1.0.val(),
        d1.1.val(),
        1e-12 * sw_scale,
        "swaption Jamshidian vs GH primal",
    );
    assert_close(
        npv_j_tv.val(),
        d2.0.val,
        1e-12 * sw_scale,
        "swaption TapeVar vs Dual2",
    );
    assert_close(
        k2_tv.val(),
        d2.3.val,
        1e-12 * d2.3.val.abs().max(1.0),
        "swaption K*_2 TapeVar vs Dual2",
    );

    let h = 1e-4;
    for i in 0..5 {
        let h2 = 2e-3 * base[i].abs().max(1.0);
        let (mut up, mut dn, mut up2, mut dn2) = (base, base, base, base);
        up[i] += h;
        dn[i] -= h;
        up2[i] += h2;
        dn2[i] -= h2;
        let u = eval_sw(as_of, expiry, &dc, up);
        let l = eval_sw(as_of, expiry, &dc, dn);
        let u2 = eval_sw(as_of, expiry, &dc, up2);
        let l2 = eval_sw(as_of, expiry, &dc, dn2);
        // Check Jamshidian NPV, GH NPV, IFT critical_state_x, AND component critical_strike!
        for (name, ad1, ad2_d1, ad2_d2, v_u, v_0, v_l, v_u2, v_l2) in [
            (
                "jamshidian_npv",
                d1.0.d[i],
                d2.0.d1[i],
                d2.0.d2[i][i],
                u.0,
                d2.0.val,
                l.0,
                u2.0,
                l2.0,
            ),
            (
                "gh_npv",
                d1.1.d[i],
                d2.1.d1[i],
                d2.1.d2[i][i],
                u.1,
                d2.1.val,
                l.1,
                u2.1,
                l2.1,
            ),
            (
                "ift_x_star",
                d1.2.d[i],
                d2.2.d1[i],
                d2.2.d2[i][i],
                u.2,
                d2.2.val,
                l.2,
                u2.2,
                l2.2,
            ),
            (
                "crit_strike_2",
                d1.3.d[i],
                d2.3.d1[i],
                d2.3.d2[i][i],
                u.3,
                d2.3.val,
                l.3,
                u2.3,
                l2.3,
            ),
        ] {
            let g_fd = (v_u - v_l) / (2.0 * h);
            let h_fd = (v_u2 - 2.0 * v_0 + v_l2) / (h2 * h2);
            assert_close(
                ad1,
                g_fd,
                1e-5 * g_fd.abs().max(1.0),
                &format!("{name} Dual[{i}]"),
            );
            assert_close(
                ad2_d1,
                ad1,
                1e-9 * g_fd.abs().max(1.0),
                &format!("{name} Dual2.d1[{i}]"),
            );
            assert_close(
                ad2_d2,
                h_fd,
                1e-4 * h_fd.abs().max(1.0),
                &format!("{name} Dual2.d2[{i}]"),
            );
        }
        assert_close(
            d2.0.d2[i][i],
            d2.1.d2[i][i],
            1e-9 * d2.0.d2[i][i].abs().max(1.0),
            &format!("Jamshidian vs GH Dual2.d2[{i}]"),
        );
        assert_close(
            grad_j_tv[i],
            d1.0.d[i],
            1e-9 * d1.0.d[i].abs().max(1.0),
            "TapeVar Jamshidian",
        );
        assert_close(
            grad_gh_tv[i],
            d1.1.d[i],
            1e-9 * d1.1.d[i].abs().max(1.0),
            "TapeVar GH",
        );
        assert_close(
            grad_x_tv[i],
            d1.2.d[i],
            1e-9 * d1.2.d[i].abs().max(1.0),
            "TapeVar IFT x*",
        );
    }

    // Verify off-diagonal Dual2 cross-Hessians d2NPV/(dF0 dsigma) and d2x*/(dK2 dkappa)
    for &(i, j) in &[(0, 4), (2, 3)] {
        let mut pp = base;
        let mut pm = base;
        let mut mp = base;
        let mut mm = base;
        pp[i] += h;
        pp[j] += h;
        pm[i] += h;
        pm[j] -= h;
        mp[i] -= h;
        mp[j] += h;
        mm[i] -= h;
        mm[j] -= h;
        let (fpp, fpm, fmp, fmm) = (
            eval_sw(as_of, expiry, &dc, pp),
            eval_sw(as_of, expiry, &dc, pm),
            eval_sw(as_of, expiry, &dc, mp),
            eval_sw(as_of, expiry, &dc, mm),
        );
        let h_npv = (fpp.0 - fpm.0 - fmp.0 + fmm.0) / (4.0 * h * h);
        let h_x = (fpp.2 - fpm.2 - fmp.2 + fmm.2) / (4.0 * h * h);
        assert_close(
            d2.0.d2[i][j],
            h_npv,
            2e-3 * h_npv.abs().max(1.0),
            &format!("swaption cross-Hessian npv[{i},{j}]"),
        );
        assert_close(
            d2.2.d2[i][j],
            h_x,
            2e-3 * h_x.abs().max(1.0),
            &format!("swaption cross-Hessian x*[{i},{j}]"),
        );
    }

    // Also verify smooth Dual2 derivative wrt kappa AT kappa = 0.0 for swaption Jamshidian & GH
    let base_k0 = [76.0, 76.5, 79.0, 0.0, 0.38];
    let d2_k0 = eval_sw(
        as_of,
        expiry,
        &dc,
        std::array::from_fn(|i| Dual2::<5>::variable(base_k0[i], i)),
    );
    let f0 = eval_sw(as_of, expiry, &dc, base_k0);
    let mut k1 = base_k0;
    let mut k2 = base_k0;
    k1[3] = h;
    k2[3] = 2.0 * h;
    let (f1, f2) = (
        eval_sw(as_of, expiry, &dc, k1),
        eval_sw(as_of, expiry, &dc, k2),
    );
    let dk_j_fd = (-3.0 * f0.0 + 4.0 * f1.0 - f2.0) / (2.0 * h);
    let dk_gh_fd = (-3.0 * f0.1 + 4.0 * f1.1 - f2.1) / (2.0 * h);
    assert_close(
        d2_k0.0.d1[3],
        dk_j_fd,
        1e-5 * dk_j_fd.abs().max(1.0),
        "swaption Jamshidian d/dkappa at kappa=0",
    );
    assert_close(
        d2_k0.1.d1[3],
        dk_gh_fd,
        1e-5 * dk_gh_fd.abs().max(1.0),
        "swaption GH d/dkappa at kappa=0",
    );

    // TapeScope::rollback_on_err on invalid gh_order / negative sigma
    let guard = TapeScope::guard_with_capacity(256);
    let x = TapeScope::with_active(|t| t.input(78.0));
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let disc_tv = flat_curve(as_of, TapeVar::from_f64(0.04), &dc);
    let sw = DatedCommoditySwaption::new(
        expiry,
        SwapType::Payer,
        vec![CommoditySwaptionPeriod {
            notional: TapeVar::from_f64(100.0),
            futures_maturity: d(2025, 11, 1),
            payment_date: d(2025, 11, 10),
            forward_price: x,
            fixed_price: TapeVar::from_f64(77.0),
        }],
    )
    .unwrap();
    let ok_m = Schwartz1FParams::new(TapeVar::from_f64(0.8), TapeVar::from_f64(0.3)).unwrap();
    assert!(matches!(
        sw.price_gauss_hermite(as_of, &dc, &disc_tv, &ok_m, 2),
        Err(CommodityOptionError::InvalidTerms(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);

    // Perfect correlation |rho| = 1 spread d/drho matches exact Margrabe Price's theorem sensitivity.
    let fix_dt = d(2026, 1, 2);
    let disc_d = flat_curve(as_of, Dual::<1>::from_f64(0.03), &dc);
    let sp_rho1 = DatedCommoditySpreadOption::new(
        CommoditySpreadLeg::SingleFuture {
            fixing_date: fix_dt,
            maturity_date: fix_dt,
            forward: Dual::<1>::from_f64(100.0),
            vol: Some(Dual::<1>::from_f64(0.35)),
            realized: None,
            fx_forward: None,
        },
        CommoditySpreadLeg::SingleFuture {
            fixing_date: fix_dt,
            maturity_date: fix_dt,
            forward: Dual::<1>::from_f64(100.0),
            vol: Some(Dual::<1>::from_f64(0.20)),
            realized: None,
            fx_forward: None,
        },
        Dual::<1>::one(),
        Dual::<1>::one(),
        Dual::<1>::zero(),
        Dual::<1>::one(),
        ql_instruments::OptionType::Call,
        fix_dt,
        CommoditySpreadCorrelation::Constant(Dual::<1>::variable(1.0, 0)),
    )
    .unwrap();
    let val_rho1 = sp_rho1.price(as_of, &dc, &disc_d).unwrap();
    assert!(val_rho1.npv.d[0] < 0.0);
    assert_close(
        val_rho1.npv.d[0],
        val_rho1.kirk_npv.d[0],
        1e-11,
        "Margrabe rho=+1 exact d/drho",
    );
}

#[test]
fn apo_rejects_active_ad_at_deterministic_digital_kink_and_rank_deficient_cholesky() {
    let as_of = d(2025, 4, 1);
    let dc = DayCounter::Act365Fixed;

    // 1. Deterministic ATM CashOrNothing digital kink: f64 succeeds at 0.5*cash, active AD errors.
    let disc_f64 = flat_curve(as_of, 0.0, &dc);
    let apo_f64 = DatedCommodityApo::new(
        vec![CommodityApoFixing::spot(
            d(2025, 7, 1),
            1.0,
            80.0,
            Some(0.0),
        )],
        1.0,
        0.0,
        80.0,
        1.0,
        ql_instruments::OptionType::Call,
        d(2025, 7, 1),
        CommodityApoPayoff::CashOrNothing { cash_payout: 10.0 },
        None,
    )
    .unwrap();
    let m_f64 = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: 0.0,
    };
    assert_close(
        apo_f64
            .price_turnbull_wakeman(as_of, &dc, &disc_f64, &m_f64)
            .unwrap()
            .npv,
        5.0,
        1e-12,
        "f64 deterministic ATM digital",
    );

    let disc_d1 = flat_curve(as_of, Dual::<1>::from_f64(0.0), &dc);
    let apo_d1 = DatedCommodityApo::new(
        vec![CommodityApoFixing::spot(
            d(2025, 7, 1),
            1.0,
            Dual::<1>::variable(80.0, 0),
            Some(Dual::from_f64(0.0)),
        )],
        Dual::from_f64(1.0),
        Dual::from_f64(0.0),
        Dual::from_f64(80.0),
        Dual::from_f64(1.0),
        ql_instruments::OptionType::Call,
        d(2025, 7, 1),
        CommodityApoPayoff::CashOrNothing {
            cash_payout: Dual::from_f64(10.0),
        },
        None,
    )
    .unwrap();
    let m_d1 = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: Dual::from_f64(0.0),
    };
    assert!(matches!(
        apo_d1.price_turnbull_wakeman(as_of, &dc, &disc_d1, &m_d1),
        Err(CommodityOptionError::NumericalFailure(_))
    ));

    // Seasoned (all realized) ATM digital with active AD on realized average also rejects.
    let apo_seasoned = DatedCommodityApo::new(
        vec![
            CommodityApoFixing::spot(d(2025, 3, 1), 1.0, Dual::<1>::from_f64(80.0), None)
                .with_realized(Dual::<1>::variable(80.0, 0)),
        ],
        Dual::from_f64(1.0),
        Dual::from_f64(0.0),
        Dual::from_f64(80.0),
        Dual::from_f64(1.0),
        ql_instruments::OptionType::Call,
        d(2025, 7, 1),
        CommodityApoPayoff::CashOrNothing {
            cash_payout: Dual::from_f64(10.0),
        },
        None,
    )
    .unwrap();
    assert!(matches!(
        apo_seasoned.price_turnbull_wakeman(as_of, &dc, &disc_d1, &m_d1),
        Err(CommodityOptionError::NumericalFailure(_))
    ));

    // 2. Rank-deficient Cholesky pivot (same fixing date, corr = 1.0 with active AD tangent) must return Err, not drop d/drho.
    let apo_mc_d1 = DatedCommodityApo::new(
        vec![
            CommodityApoFixing::spot(
                d(2025, 6, 1),
                0.5,
                Dual::<1>::from_f64(80.0),
                Some(Dual::from_f64(0.30)),
            ),
            CommodityApoFixing::spot(
                d(2025, 6, 1),
                0.5,
                Dual::<1>::from_f64(82.0),
                Some(Dual::from_f64(0.28)),
            ),
        ],
        Dual::from_f64(1.0),
        Dual::from_f64(0.0),
        Dual::from_f64(80.0),
        Dual::from_f64(10.0),
        ql_instruments::OptionType::Call,
        d(2025, 6, 5),
        CommodityApoPayoff::Vanilla {
            floor: None,
            cap: None,
        },
        None,
    )
    .unwrap();
    let one = Dual::<1>::from_f64(1.0);
    let rho1 = Dual::<1>::variable(1.0, 0);
    let rank_def_model = CommodityApoModel::TermFuturesVolMatrix {
        correlations: vec![one, rho1, rho1, one],
    };
    let mc_cfg = CommodityApoMcConfig {
        paths: 128,
        seed: 7,
        antithetic: true,
    };
    assert!(matches!(
        apo_mc_d1.price_monte_carlo(as_of, &dc, &disc_d1, &rank_def_model, mc_cfg),
        Err(CommodityOptionError::NumericalFailure(_))
    ));
}

#[test]
fn spread_perfect_corr_preserves_rho_ad_lanes_at_boundary() {
    let as_of = d(2025, 1, 2);
    let fix_dt = d(2026, 1, 2); // exact 1.0Y on Act365Fixed
    let pay_dt = fix_dt;
    let dc = DayCounter::Act365Fixed;

    let price_at = |rho: f64| -> f64 {
        let disc = flat_curve(as_of, 0.0, &dc);
        let inst = DatedCommoditySpreadOption::new(
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: 100.0,
                vol: Some(0.30),
                realized: None,
                fx_forward: None,
            },
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: 90.0,
                vol: Some(0.25),
                realized: None,
                fx_forward: None,
            },
            1.0,
            1.0,
            5.0,
            1.0,
            OptionType::Call,
            pay_dt,
            CommoditySpreadCorrelation::Constant(rho),
        )
        .unwrap();
        inst.price(as_of, &dc, &disc).unwrap().npv
    };

    for &(rho0, step) in &[(1.0_f64, -1e-4_f64), (-1.0_f64, 1e-4_f64)] {
        let disc_d1 = flat_curve(as_of, Dual::<1>::from_f64(0.0), &dc);
        let inst_d1 = DatedCommoditySpreadOption::new(
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: Dual::from_f64(100.0),
                vol: Some(Dual::from_f64(0.30)),
                realized: None,
                fx_forward: None,
            },
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: Dual::from_f64(90.0),
                vol: Some(Dual::from_f64(0.25)),
                realized: None,
                fx_forward: None,
            },
            Dual::from_f64(1.0),
            Dual::from_f64(1.0),
            Dual::from_f64(5.0),
            Dual::from_f64(1.0),
            OptionType::Call,
            pay_dt,
            CommoditySpreadCorrelation::Constant(Dual::variable(rho0, 0)),
        )
        .unwrap();
        let val_d1 = inst_d1.price(as_of, &dc, &disc_d1).unwrap();
        // Richardson one-sided FD into the interior (-1, 1).
        let f0 = price_at(rho0);
        let f1 = price_at(rho0 + step);
        let f2 = price_at(rho0 + 2.0 * step);
        let fd = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * step);

        assert!(
            val_d1.npv.d[0] < -1.0,
            "rho={rho0} expected strongly negative d(npv)/drho, got {}",
            val_d1.npv.d[0]
        );
        assert_close(
            val_d1.npv.d[0],
            fd,
            5e-3 * fd.abs().max(1.0),
            &format!("rho={rho0} Dual d(npv)/drho vs one-sided FD"),
        );

        // Verify TapeVar reverse-mode adjoint matches Dual<1> tangent at |rho| = 1.
        let guard = TapeScope::guard_with_capacity(4096);
        let rho_tv = TapeScope::with_active(|t| t.input(rho0));
        let disc_tv = flat_curve(as_of, TapeVar::from_f64(0.0), &dc);
        let inst_tv = DatedCommoditySpreadOption::new(
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: TapeVar::from_f64(100.0),
                vol: Some(TapeVar::from_f64(0.30)),
                realized: None,
                fx_forward: None,
            },
            CommoditySpreadLeg::SingleFuture {
                fixing_date: fix_dt,
                maturity_date: fix_dt,
                forward: TapeVar::from_f64(90.0),
                vol: Some(TapeVar::from_f64(0.25)),
                realized: None,
                fx_forward: None,
            },
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(5.0),
            TapeVar::from_f64(1.0),
            OptionType::Call,
            pay_dt,
            CommoditySpreadCorrelation::Constant(rho_tv),
        )
        .unwrap();
        let out_tv = inst_tv.price(as_of, &dc, &disc_tv).unwrap();
        let adj = TapeScope::gradient_from(out_tv.npv);
        let grad_rho = adj.gradient(rho_tv);
        let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
        stopped.clear();
        drop(stopped);
        assert_close(
            grad_rho,
            val_d1.npv.d[0],
            1e-10 * val_d1.npv.d[0].abs().max(1.0),
            &format!("rho={rho0} TapeVar vs Dual"),
        );
    }
}

#[test]
fn duplicated_fixings_keep_small_black_prices_and_second_order_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    for sigma in [1e-6, 1e-20, 1e-200] {
        let v = D::variable(sigma, 0);
        let fix = CommodityApoFixing::spot(expiry, 0.5, c(100.), Some(v));
        let model = CommodityApoModel::TermFuturesVol {
            decorrelation_beta: c(0.),
        };
        let apo = DatedCommodityApo::new(
            vec![fix; 2],
            c(1.),
            c(0.),
            c(100.),
            c(1.),
            OptionType::Call,
            expiry,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();
        let tw = apo
            .price_turnbull_wakeman(today, &dc, &disc, &model)
            .unwrap();
        let exact = black76_undiscounted(c(100.), c(100.), v, c(1.), true);
        let check = |p: D| {
            assert_close(p.val / exact.val, 1., 2e-13, "ATM price");
            assert_close(p.d1[0] / exact.d1[0], 1., 2e-13, "vega");
            assert_close(p.d2[0][0] / exact.d2[0][0], 1., 2e-11, "volga");
        };
        check(tw.npv);
        let p = Schwartz1FParams::new(c(0.), v).unwrap();
        check(
            apo.price_turnbull_wakeman(today, &dc, &disc, &CommodityApoModel::Schwartz1F(p))
                .unwrap()
                .npv,
        );
        let period = CommoditySwaptionPeriod {
            notional: c(0.5),
            futures_maturity: expiry,
            payment_date: expiry,
            forward_price: c(100.),
            fixed_price: c(100.),
        };
        for side in [SwapType::Payer, SwapType::Receiver] {
            let swap = DatedCommoditySwaption::new(expiry, side, vec![period; 2]).unwrap();
            let price = swap.price_jamshidian(today, &dc, &disc, &p).unwrap();
            check(price.npv);
            check(swap.price_gauss_hermite(today, &dc, &disc, &p, 64).unwrap());
            let z = price.critical_state_z.unwrap();
            assert_close(z.val / sigma, 0.5, 2e-14, "ATM exercise boundary");
            assert_close(z.d1[0], 0.5, 2e-14, "boundary sensitivity");
        }
        let leg = CommoditySpreadLeg::AsianAverage {
            fixings: vec![fix; 2],
            intra_leg_model: model,
            fx_forward: None,
        };
        let spread = DatedCommoditySpreadOption::new(
            leg.clone(),
            leg,
            c(1.),
            c(1.),
            c(0.),
            c(1.),
            OptionType::Call,
            expiry,
            CommoditySpreadCorrelation::Constant(c(0.5)),
        )
        .unwrap()
        .price(today, &dc, &disc)
        .unwrap();
        // Equal forwards and correlation one half give an exchange
        // option with the same deviation as one fixing.
        assert_close(spread.effective_correlation.val, 0.5, 2e-14, "cross moment");
        assert_close(spread.npv.val / exact.val, 1., 2e-13, "exchange price");
    }
}

#[test]
fn cash_caps_digitals_and_barriers_keep_units_at_rounding_boundaries() {
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, 0., &dc);
    let model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: 0.,
    };
    let option = |side, f, k, v, spread, qty, payoff, barrier| {
        DatedCommodityApo::new(
            vec![CommodityApoFixing::spot(expiry, 1., f, Some(v))],
            2.,
            spread,
            k,
            qty,
            side,
            expiry,
            payoff,
            barrier,
        )
        .unwrap()
    };
    let tw = |a: &DatedCommodityApo| {
        a.price_turnbull_wakeman(today, &dc, &disc, &model)
            .unwrap()
            .npv
    };
    let vanilla = |floor, cap| CommodityApoPayoff::Vanilla {
        floor,
        cap: Some(cap),
    };
    for side in [OptionType::Call, OptionType::Put] {
        let a = option(
            side,
            100.,
            200.,
            0.2,
            0.,
            3.,
            vanilla(Some(1e-16), 3e-16),
            None,
        );
        // Integrate the strike digital from floor to cap. Over this
        // width its change is below one binary64 ulp.
        let prob = if side.is_call() {
            (-0.1_f64).norm_cdf()
        } else {
            0.1_f64.norm_cdf()
        };
        assert_close(tw(&a) / 3e-16, 1. + 2. * prob, 1e-14, "collar in cash");
    }
    let deep = option(
        OptionType::Call,
        1e20,
        0.,
        0.2,
        0.,
        3.,
        vanilla(None, 1.),
        None,
    );
    assert_eq!(tw(&deep), 3.);
    let cash = |cash_payout| CommodityApoPayoff::CashOrNothing { cash_payout };
    for (spread, expect) in [(-1e-16, 0.), (0., 6.), (1e-16, 12.)] {
        let a = option(OptionType::Call, 100., 200., 0., spread, 3., cash(4.), None);
        assert_eq!(tw(&a), expect);
        let mc = a
            .price_monte_carlo(
                today,
                &dc,
                &disc,
                &model,
                CommodityApoMcConfig {
                    paths: 3,
                    seed: 42,
                    antithetic: true,
                },
            )
            .unwrap();
        assert_eq!(mc.npv, expect);
    }
    let large = option(OptionType::Call, 100., 0., 0.2, 0., 1., cash(1e308), None);
    for antithetic in [true, false] {
        for paths in [2, 3, 8] {
            let mc = large
                .price_monte_carlo(
                    today,
                    &dc,
                    &disc,
                    &model,
                    CommodityApoMcConfig {
                        paths,
                        seed: 42,
                        antithetic,
                    },
                )
                .unwrap();
            assert_eq!(mc.npv, 1e308);
            assert_eq!(mc.std_error, 0.);
        }
    }
    let barrier = CommodityApoBarrier::up_and_out(100.);
    let a = option(
        OptionType::Put,
        100.,
        200.,
        1e-200,
        0.,
        1.,
        cash(1.),
        Some(barrier),
    );
    let mc = a
        .price_monte_carlo(
            today,
            &dc,
            &disc,
            &model,
            CommodityApoMcConfig {
                paths: 8,
                seed: 42,
                antithetic: true,
            },
        )
        .unwrap();
    assert_eq!(mc.knock_out_probability, 0.5);
    assert_eq!(mc.npv, 0.5);
}

#[test]
fn quoted_zero_volatility_keeps_covariance_with_the_live_future() {
    let c = Dual2::<1>::from_value;
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    let leg = |days, forward, vol| CommoditySpreadLeg::SingleFuture {
        fixing_date: today.add_days(days),
        maturity_date: expiry,
        forward: c(forward),
        vol: Some(vol),
        realized: None,
        fx_forward: None,
    };
    for (first, fixed, live, strike) in [(true, 100_f64, 90_f64, 95_f64), (false, 90., 100., 95.)] {
        let price = |vol| {
            let (a, b) = if first {
                (leg(73, 100., vol), leg(365, 90., c(0.25)))
            } else {
                (leg(365, 100., c(0.25)), leg(73, 90., vol))
            };
            DatedCommoditySpreadOption::new(
                a,
                b,
                c(1.),
                c(1.),
                c(5.),
                c(1.),
                OptionType::Call,
                expiry,
                CommoditySpreadCorrelation::Constant(c(0.35)),
            )
            .unwrap()
            .price(today, &dc, &disc)
            .unwrap()
        };
        let passive = price(c(0.));
        let active = price(Dual2::variable(0., 0));
        assert_eq!(active.npv.val, passive.npv.val);
        assert_eq!(
            active.effective_correlation.val,
            passive.effective_correlation.val
        );
        let d2 = (live / strike).ln() / 0.25 - 0.125;
        // The zero loading is active for only one fifth of the common clock.
        let vega = -fixed * 0.35 * 0.2 * d2.norm_pdf();
        assert_close(active.npv.d1[0], vega, 1e-12, "one-sided vega");
    }
}

#[test]
fn perfect_correlation_spread_keeps_the_one_sided_higher_derivatives() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    let future = |f, vol| CommoditySpreadLeg::SingleFuture {
        fixing_date: expiry,
        maturity_date: expiry,
        forward: c(f),
        vol: Some(c(vol)),
        realized: None,
        fx_forward: None,
    };
    // Independent one-sided extrapolation of conditional exercise intervals
    // with ten residual Hermite nodes and 112 decimal digits.
    for (r, third, fourth) in [
        (-1., -0.93042530461420345, -1.1300391602851718),
        (1., 16663.871838350387, 2644099.5927137202),
    ] {
        let rho = Jet1::variable(Jet1::variable(Dual2::variable(r, 0)));
        let option = DatedCommoditySpreadOption::new(
            future(100., 0.3),
            future(90., 0.25),
            c(1.),
            c(1.),
            c(5.),
            c(1.),
            OptionType::Call,
            expiry,
            CommoditySpreadCorrelation::Constant(rho),
        )
        .unwrap();
        let value = option.price(today, &dc, &disc).unwrap().npv;
        assert!((value.dv.v.d2[0][0] / third - 1.).abs() < 1e-10);
        assert!((value.dv.dv.d2[0][0] / fourth - 1.).abs() < 1e-10);
    }
}

#[test]
fn perfect_correlation_spread_curvature_and_small_loadings() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &dc);
    let price = |f2, s1, s2, k, rho: D| {
        let leg = |f, s| CommoditySpreadLeg::SingleFuture {
            fixing_date: expiry,
            maturity_date: expiry,
            forward: c(f),
            vol: Some(c(s)),
            realized: None,
            fx_forward: None,
        };
        DatedCommoditySpreadOption::new(
            leg(100., s1),
            leg(f2, s2),
            c(1.),
            c(1.),
            c(k),
            c(1.),
            OptionType::Call,
            expiry,
            CommoditySpreadCorrelation::Constant(rho),
        )
        .unwrap()
        .price(today, &dc, &disc)
        .unwrap()
        .npv
    };
    // 55-digit conditional Black integration, one-sided five-point
    // differences on the interior with spacings 1e-6 and 1e-8.
    for (rho, pv, d1, d2) in [
        (
            1.,
            5.756566478403487,
            -29.72463288234059,
            -65.72062239521062,
        ),
        (
            -1.,
            23.21959271614138,
            -4.934369297931813,
            -1.298018706785246,
        ),
    ] {
        let v = price(90., 0.3, 0.25, 5., D::variable(rho, 0));
        assert_close(v.val, pv, 1e-12, "boundary price");
        assert_close(v.d1[0], d1, 1e-11, "boundary slope");
        assert_close(v.d2[0][0], d2, 1e-9, "boundary curvature");
    }
    for rho in [1., 0.5, -1.] {
        let (s1, s2) = (1.5e-20, 1e-20);
        let sd = 100. * ql_math::correlated_difference_std_dev(s1, s2, rho);
        let reference = ql_vol::bachelier_price(0., 1e-19, sd, 1., 1., true);
        let v = price(100., s1, s2, 1e-19, c(rho));
        assert_close(v.val / reference, 1., 1e-13, "small-loading Gaussian limit");
    }
    // Opposite log shocks cancel the linear exposure, leaving
    // Var(A)/E[A]² = cosh(σ²)−1 = σ⁴/2 + O(σ⁸).
    let model = CommodityApoModel::TermFuturesVolMatrix {
        correlations: vec![c(1.), c(-1.), c(-1.), c(1.)],
    };
    for v in [1e-6, 1e-9, 1e-100] {
        let fix = CommodityApoFixing::spot(expiry, 0.5, c(100.), Some(c(v)));
        let apo = DatedCommodityApo::new(
            vec![fix; 2],
            c(1.),
            c(0.),
            c(100.),
            c(1.),
            OptionType::Call,
            expiry,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();
        let tw = apo
            .price_turnbull_wakeman(today, &dc, &disc, &model)
            .unwrap();
        assert_close(
            tw.matched_std_dev.val / v / v,
            0.5_f64.sqrt(),
            1e-14,
            "residual volatility",
        );
    }
}

#[test]
fn zero_clock_forecast_shifts_apo_and_asian_spread_without_becoming_a_publication() {
    for (today, early, last, dc) in [
        (
            d(2025, 1, 30),
            d(2025, 1, 31),
            d(2026, 1, 30),
            DayCounter::Thirty360Euro,
        ),
        (
            d(2024, 2, 28),
            d(2024, 2, 29),
            d(2025, 2, 28),
            DayCounter::Act365NoLeap,
        ),
    ] {
        let c = Dual::<1>::from_value;
        let x = Dual::variable(100., 0);
        let df = flat_curve(today, c(0.), &dc);
        let model = CommodityApoModel::TermFuturesVolMatrix {
            correlations: vec![c(1.), c(0.), c(0.), c(1.)],
        };
        let p = black76_undiscounted(c(50.), c(100.) - x * 0.5, c(0.8), c(1.), true);
        let fixes = vec![
            CommodityApoFixing::spot(early, 0.5, x, Some(c(0.8))),
            CommodityApoFixing::spot(last, 0.5, c(100.), Some(c(0.8))),
        ];
        let make = |fixings| {
            DatedCommodityApo::new(
                fixings,
                c(1.),
                c(0.),
                c(100.),
                c(1.),
                OptionType::Call,
                last,
                CommodityApoPayoff::default(),
                None,
            )
            .unwrap()
        };
        let apo = make(fixes.clone());
        let v = apo.price_turnbull_wakeman(today, &dc, &df, &model).unwrap();
        assert_eq!((v.realized_count, v.future_count), (0, 2));
        assert_eq!(v.future_first_moment.val, 100.);
        assert_close(
            v.future_second_moment.val,
            10000. + 2500. * 0.64_f64.exp_m1(),
            1e-11,
            "full projected moment",
        );
        assert_close(v.npv.val, p.val, 1e-13, "seasoned APO");
        assert_close(v.npv.d[0], p.d[0], 1e-14, "forecast delta");
        assert_close(v.matched_std_dev.val, 0.8, 1e-15, "remaining deviation");
        assert_eq!(v.effective_strike.val, 100.);
        let spread = DatedCommoditySpreadOption {
            leg1: CommoditySpreadLeg::AsianAverage {
                fixings: fixes.clone(),
                intra_leg_model: model.clone(),
                fx_forward: None,
            },
            leg2: CommoditySpreadLeg::SingleFuture {
                fixing_date: today,
                maturity_date: today,
                forward: c(1.),
                vol: None,
                realized: Some(c(100.)),
                fx_forward: None,
            },
            weight1: c(1.),
            weight2: c(1.),
            strike: c(0.),
            quantity: c(1.),
            option_type: OptionType::Call,
            payment_date: last,
            correlation: CommoditySpreadCorrelation::Constant(c(0.3)),
        }
        .price(today, &dc, &df)
        .unwrap();
        assert_eq!(spread.leg1_accrued.val, 0.);
        assert_eq!(spread.leg1_future_forward.val, 100.);
        assert_eq!(spread.effective_strike.val, 100.);
        for pv in [spread.npv, spread.kirk_npv] {
            assert_close(pv.val, p.val, 1e-13, "seasoned spread");
            assert_close(pv.d[0], p.d[0], 1e-14, "forecast delta");
        }
        let cfg = CommodityApoMcConfig {
            paths: 9,
            seed: 42,
            antithetic: true,
        };
        let mc = apo.price_monte_carlo(today, &dc, &df, &model, cfg).unwrap();
        let mut no_quote = fixes;
        no_quote[0].vol = None;
        let origin = make(no_quote);
        let unquoted = origin
            .price_turnbull_wakeman(today, &dc, &df, &model)
            .unwrap();
        assert_eq!(unquoted, v);
        let [a, b] = [unquoted, v].map(|r| {
            [
                r.npv,
                r.discount_factor,
                r.accrued_average,
                r.future_first_moment,
                r.future_second_moment,
                r.expected_average,
                r.effective_strike,
                r.matched_std_dev,
                r.effective_vol,
            ]
            .map(|x| x.into_parts())
        });
        assert_eq!(a, b);
        let sampled = origin
            .price_monte_carlo(today, &dc, &df, &model, cfg)
            .unwrap();
        assert_eq!(sampled, mc);
        let [a, b] = [sampled, mc].map(|r| {
            [
                r.npv,
                r.discount_factor,
                r.accrued_average,
                r.expected_average,
                r.effective_strike,
            ]
            .map(|x| x.into_parts())
        });
        assert_eq!(a, b);
        // Once the fixing date arrives its publication is compulsory.
        assert!(matches!(
            origin.price_turnbull_wakeman(early, &dc, &df, &model),
            Err(CommodityOptionError::InvalidMarket(_))
        ));
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn apo_rejects_inexact_path_counts_before_simulation_and_restores_the_tape() {
    let today = d(2025, 1, 30);
    let last = d(2026, 1, 30);
    let c = TapeVar::from_f64;
    let dc = DayCounter::Act365Fixed;
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(100.));
    let df = flat_curve(today, c(0.02), &dc);
    let model = CommodityApoModel::TermFuturesVol {
        decorrelation_beta: c(0.),
    };
    let make = |fixing| {
        DatedCommodityApo::new(
            vec![fixing],
            c(1.),
            c(0.),
            c(100.),
            c(1.),
            OptionType::Call,
            last,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap()
    };
    let apo = make(CommodityApoFixing::spot(last, 1., x, Some(c(0.2))));
    let fixed = make(CommodityApoFixing::spot(today, 1., x, None).with_realized(x));
    for paths in [(1usize << 53) + 1, usize::MAX] {
        let cfg = CommodityApoMcConfig {
            paths,
            ..Default::default()
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            apo.price_monte_carlo(today, &dc, &df, &model, cfg),
            Err(CommodityOptionError::InvalidTerms(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert_eq!(
            fixed
                .price_monte_carlo(today, &dc, &df, &model, cfg)
                .unwrap()
                .paths_evaluated,
            0
        );
    }
    drop(guard.stop());
}

#[test]
fn large_log_variance_preserves_a_representable_second_moment_and_its_risk() {
    type D = Dual2<1>;
    let as_of = d(2025, 1, 1);
    let expiry = d(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let disc = flat_curve(as_of, D::zero(), &dc);
    let f = D::from_f64(1e-200);
    let vol = D::variable(30., 0);
    // F^2 exp(900) is finite even though neither factor is representable.
    let m = (f.val * 450_f64.exp()).powi(2);
    for n in [1, 2] {
        let apo = DatedCommodityApo::new(
            vec![CommodityApoFixing::spot(expiry, 1. / n as f64, f, Some(vol)); n],
            D::one(),
            D::zero(),
            f,
            D::one(),
            OptionType::Call,
            expiry,
            CommodityApoPayoff::default(),
            None,
        )
        .unwrap();
        let model = CommodityApoModel::TermFuturesVol {
            decorrelation_beta: D::zero(),
        };
        let result = apo
            .price_turnbull_wakeman(as_of, &dc, &disc, &model)
            .unwrap();
        let second = result.future_second_moment;
        assert_close(second.val / m, 1., 2e-13, "second moment");
        assert_close(second.d1[0] / m, 60., 2e-11, "second moment vega");
        assert_close(second.d2[0][0] / m, 3602., 2e-9, "second moment curvature");
        assert_close(result.effective_vol.val, 30., 1e-13, "annualized vol");
        assert_close(result.npv.val / f.val, 1., 1e-14, "saturated call");
    }
}

#[test]
fn spread_checks_the_log_moment_domain_before_sizing_the_quadrature() {
    let today = d(2025, 1, 1);
    let expiry = today.add_days(365);
    let clock = DayCounter::Act365Fixed;
    let _guard = TapeScope::guard();
    let live = TapeScope::with_active(|g| g.input(100.));
    let c = TapeVar::from_f64;
    let disc = flat_curve(today, c(0.), &clock);
    let leg = |vol| CommoditySpreadLeg::SingleFuture {
        fixing_date: expiry,
        maturity_date: expiry,
        forward: live,
        vol: Some(c(vol)),
        realized: None,
        fx_forward: None,
    };
    for sigma in [27., 1e100] {
        let trade = DatedCommoditySpreadOption::new(
            leg(0.2),
            leg(sigma),
            c(1.),
            c(1.),
            c(1.),
            c(1.),
            OptionType::Call,
            expiry,
            CommoditySpreadCorrelation::Constant(c(0.5)),
        )
        .unwrap();
        let before = TapeScope::with_active(|g| g.len());
        let result = trade.price_with_quadrature_order(today, &clock, &disc, 8);
        assert!(matches!(
            result,
            Err(CommodityOptionError::NumericalFailure(_))
        ));
        assert_eq!(TapeScope::with_active(|g| g.len()), before);
    }
}

#[test]
fn spread_removes_both_accruals_before_rounding_the_strike() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = d(2025, 1, 1);
    let clock = DayCounter::Act365Fixed;
    let disc = flat_curve(today, c(0.), &clock);
    let leg = CommoditySpreadLeg::SingleFuture {
        fixing_date: today,
        maturity_date: today,
        forward: c(1e20),
        vol: None,
        realized: Some(c(1e20)),
        fx_forward: None,
    };
    let k = D::variable(1., 0);
    let trade = DatedCommoditySpreadOption::new(
        leg.clone(),
        leg,
        c(1.),
        c(1.),
        k,
        c(1.),
        OptionType::Put,
        today.add_days(1),
        CommoditySpreadCorrelation::Constant(c(0.)),
    )
    .unwrap();
    let r = trade
        .price_with_quadrature_order(today, &clock, &disc, 8)
        .unwrap();
    assert_eq!(r.effective_strike.into_parts(), k.into_parts());
    assert_eq!(r.npv.into_parts(), k.into_parts());
    assert_eq!(r.kirk_npv.into_parts(), k.into_parts());

    // The small realized leg also survives when the other fixing is live.
    let expiry = today.add_days(365);
    let fixed = CommoditySpreadLeg::SingleFuture {
        fixing_date: today,
        maturity_date: today,
        forward: c(1.),
        vol: None,
        realized: Some(k),
        fx_forward: None,
    };
    let live = CommoditySpreadLeg::SingleFuture {
        fixing_date: expiry,
        maturity_date: expiry,
        forward: c(1e20),
        vol: Some(c(1e-20)),
        realized: None,
        fx_forward: None,
    };
    for (a, b, strike, side) in [
        (live.clone(), fixed.clone(), 1e20, OptionType::Put),
        (fixed, live, -1e20, OptionType::Call),
    ] {
        let trade = DatedCommoditySpreadOption::new(
            a,
            b,
            c(1.),
            c(1.),
            c(strike),
            c(1.),
            side,
            expiry,
            CommoditySpreadCorrelation::Constant(c(0.)),
        )
        .unwrap();
        let r = trade.price(today, &clock, &disc).unwrap();
        for p in [r.npv, r.kirk_npv] {
            assert_close(
                p.val,
                1_f64.norm_cdf() + 1_f64.norm_pdf(),
                1e-13,
                "seasoned spread",
            );
            assert_close(p.d1[0], 1_f64.norm_cdf(), 1e-13, "accrual delta");
            assert_close(p.d2[0][0], 1_f64.norm_pdf(), 1e-13, "accrual gamma");
        }
    }
}
