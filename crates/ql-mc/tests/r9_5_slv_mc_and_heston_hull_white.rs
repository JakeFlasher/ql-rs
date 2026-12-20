use ql_mc::*;
use ql_models::ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_models::{
    AnalyticBsmHullWhiteEngine, AndreasenHugeCalibration, AndreasenHugeConfig, AndreasenHugeQuote,
    ConstantLocalVolSurface, DatedAnalyticHestonHullWhite, HestonParams, HullWhiteShortRateVol,
};
use ql_time::{Date, DayCounter};
use std::cell::RefCell;
use std::sync::Arc;

#[test]
fn heston_slv_mc_stationary_and_stochastic_calibration_match_cpp_quantlib_156c70ecb() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2016, 1, 5).unwrap();
    let end_date = Date::from_ymd(2017, 1, 4).unwrap(); // 365 days
    let r_curve = Arc::new(FlatForwardCurve::with_day_counter(today, 0.05, dc.clone()));
    let q_curve = Arc::new(FlatForwardCurve::with_day_counter(today, 0.02, dc.clone()));

    // 1. Near-deterministic stationary variance + time-dependent FixedLocalVolGrid + mandatory date
    //    (exact mirror of QuantLib test-suite/hestonslvmodel.cpp lines 2035-2073)
    let lv_grid = FixedLocalVolGrid::try_from_uniform_strikes(
        vec![0.0, 0.5, 1.0],
        vec![50.0, 150.0],
        vec![vec![0.20, 0.20], vec![0.30, 0.30], vec![0.40, 0.40]],
    )
    .unwrap();
    let heston_near_det = HestonParams {
        v0: 0.04,
        kappa: 1.0,
        theta: 0.04,
        sigma_v: 1e-6,
        rho: 0.0,
    };
    let mandatory = today.add_days(73);
    let cfg_det = HestonSlvMcConfig {
        calibration_steps: 4,
        n_bins: 16,
        n_particles: 2048,
        mixing_factor: 1.0,
        mandatory_dates: vec![mandatory],
        mandatory_times: Vec::new(),
        generator: SlvMcGenerator::Philox { seed: 1234 },
    };
    let slv_det = HestonSlvMcModel::calibrate_dated(
        &lv_grid,
        heston_near_det,
        100.0,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        end_date,
        cfg_det,
    )
    .unwrap();

    // The odd path set is the exact prefix of the next even run.
    let paths = |n| {
        let draws = RefCell::new(Vec::new());
        let price = slv_det
            .price_path_dependent(&[1.0], n, 42, |path| {
                let pay = (path[0] - 100.0).max(0.0);
                draws.borrow_mut().push(pay);
                pay
            })
            .unwrap();
        (price, draws.into_inner())
    };
    let (_, reference) = paths(6);
    for n in [3, 5] {
        let (price, draws) = paths(n);
        assert_eq!(draws, reference[..n]);
        let expected = draws.iter().sum::<f64>() * r_curve.discount_factor(1.0) / n as f64;
        assert!((price.0 - expected).abs() < 1e-12);
        assert_eq!(
            price,
            slv_det.price_european(100., 1., true, n, 42).unwrap()
        );
        let barrier = SlvMcBarrierSpec {
            barrier_type: SlvBarrierType::DownAndOut,
            barrier: 1e-10,
            rebate: 0.,
            strike: 100.,
            is_call: true,
            continuous_bridge: false,
        };
        let double = SlvMcDoubleBarrierSpec {
            lower_barrier: barrier.barrier,
            upper_barrier: 1e10,
            rebate: 0.,
            strike: 100.,
            is_call: true,
            is_knock_out: true,
        };
        for result in [
            slv_det.price_barrier(&barrier, 1., n, 42),
            slv_det.price_double_barrier(&double, 1., n, 42),
        ] {
            let (pv, se) = result.unwrap();
            assert!((pv - expected).abs() < 1e-12 && (se - price.1).abs() < 1e-12);
        }
    }

    for &t in &[0.0, 0.2, 0.5, 1.0] {
        let expected = (0.20 + 0.20 * t) / 0.20;
        for &k in &[80.0, 100.0, 120.0] {
            let calc = slv_det.leverage(t, k);
            assert!(
                (calc - expected).abs() < 1e-4,
                "t={t}, K={k}: calc={calc} vs expected={expected}"
            );
        }
    }

    // 2. Full stochastic-vol Heston calibrated to 30% flat local vol via Sobol JoeKuoD7 Diagonal
    //    Cross-checked against C++ QuantLib 156c70ecb HestonSLVMCModel leverage profile & BS prices
    let const_lv = ConstantLocalVolSurface::new(0.30);
    let heston_sv = HestonParams {
        v0: 0.09,
        kappa: 1.0,
        theta: 0.06,
        sigma_v: 0.4,
        rho: -0.75,
    };
    let cfg_sobol = HestonSlvMcConfig {
        calibration_steps: 91,
        n_bins: 201,
        n_particles: 16_384,
        mixing_factor: 1.0,
        mandatory_dates: Vec::new(),
        mandatory_times: Vec::new(),
        generator: SlvMcGenerator::SobolDiagonal {
            family: SobolFamily::JoeKuoD7,
            direction_seed: 1234,
        },
    };
    let slv_sv = HestonSlvMcModel::calibrate_dated(
        &const_lv,
        heston_sv,
        100.0,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        end_date,
        cfg_sobol,
    )
    .unwrap();

    // C++ QuantLib 156c70ecb HestonSLVMCModel holdout leverage values:
    // t=0.5: S=80 -> 0.8397, S=100 -> 1.2110, S=120 -> 1.6699
    // t=1.0: S=80 -> 0.9330, S=100 -> 1.3562, S=120 -> 1.8434
    assert!((slv_sv.leverage(0.0, 100.0) - 1.0).abs() < 1e-12);
    assert!((slv_sv.leverage(0.5, 80.0) - 0.839_746).abs() < 0.04);
    assert!((slv_sv.leverage(0.5, 100.0) - 1.211_034).abs() < 0.04);
    assert!((slv_sv.leverage(0.5, 120.0) - 1.669_894).abs() < 0.06);
    let lev_1_100 = slv_sv.leverage(1.0, 100.0);
    assert!(
        (lev_1_100 - 1.356_219).abs() < 0.05,
        "lev_1_100={lev_1_100}, lev_05_100={}",
        slv_sv.leverage(0.5, 100.0)
    );

    // Repricing target 30% Black-Scholes European options across strikes
    for &(strike, is_call) in &[(80.0, false), (100.0, true), (120.0, true)] {
        let (mc_px, mc_se) = slv_sv
            .price_european(strike, 1.0, is_call, 24_000, 2026)
            .unwrap();
        let target_bs = ql_vol::black_scholes_price(100.0, strike, 0.30, 1.0, 0.05, 0.02, is_call);
        assert!(
            (mc_px - target_bs).abs() < (3.5 * mc_se).max(0.15),
            "K={strike}: slv_mc={mc_px} (se={mc_se}) vs target_bs={target_bs}"
        );
    }
}

#[test]
fn heston_slv_mc_on_andreasen_huge_surface_and_barrier_in_out_parity() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2020, 3, 2).unwrap();
    let r_curve = FlatForwardCurve::with_day_counter(today, 0.03, dc.clone());
    let q_curve = FlatForwardCurve::with_day_counter(today, 0.01, dc.clone());
    let spot = 100.0;

    let mut quotes = Vec::new();
    for &days in &[91_i32, 182, 365] {
        let d = today.add_days(days);
        for &(k, v) in &[
            (80.0, 0.27),
            (90.0, 0.24),
            (100.0, 0.22),
            (110.0, 0.21),
            (125.0, 0.205),
        ] {
            quotes.push(AndreasenHugeQuote::from_dated_vol(d, k, v));
        }
    }
    let (ah_iv, ah_lv) = AndreasenHugeCalibration::calibrate_with_curves(
        &quotes,
        spot,
        &r_curve,
        &q_curve,
        dc.clone(),
        AndreasenHugeConfig::default(),
    )
    .unwrap()
    .into_surfaces();

    let heston = HestonParams {
        v0: 0.0484,
        kappa: 1.5,
        theta: 0.0484,
        sigma_v: 0.35,
        rho: -0.65,
    };
    let slv = HestonSlvMcModel::calibrate_with_curves(
        &ah_lv,
        heston,
        spot,
        &r_curve,
        &q_curve,
        dc,
        1.0,
        HestonSlvMcConfig {
            calibration_steps: 60,
            n_bins: 101,
            n_particles: 8192,
            mixing_factor: 0.85,
            mandatory_dates: Vec::new(),
            mandatory_times: vec![0.5],
            generator: SlvMcGenerator::SobolDiagonal {
                family: SobolFamily::JoeKuoD7,
                direction_seed: 77,
            },
        },
    )
    .unwrap();

    // Target Dupire vanilla price from Andreasen-Huge matches SLV MC
    let target_call = ah_iv.option_price(1.0, 100.0, true).unwrap();
    let (van_call, van_se) = slv.price_european(100.0, 1.0, true, 16_000, 99).unwrap();
    assert!(
        (van_call - target_call).abs() < (3.5 * van_se).max(0.18),
        "slv={van_call} (se={van_se}) vs ah={target_call}"
    );

    // Exact pathwise barrier in-out parity (same seed & paths -> machine-precision identity!)
    let (dao, _) = slv
        .price_barrier(
            &SlvMcBarrierSpec {
                barrier_type: SlvBarrierType::DownAndOut,
                barrier: 82.0,
                rebate: 0.0,
                strike: 100.0,
                is_call: true,
                continuous_bridge: true,
            },
            1.0,
            8_000,
            99,
        )
        .unwrap();
    let (dai, _) = slv
        .price_barrier(
            &SlvMcBarrierSpec {
                barrier_type: SlvBarrierType::DownAndIn,
                barrier: 82.0,
                rebate: 0.0,
                strike: 100.0,
                is_call: true,
                continuous_bridge: true,
            },
            1.0,
            8_000,
            99,
        )
        .unwrap();
    let (van_8k, _) = slv.price_european(100.0, 1.0, true, 8_000, 99).unwrap();
    assert!((dao + dai - van_8k).abs() < 1e-11);
    assert!(dao > 0.0 && dai > 0.0 && dao < van_8k);

    // Double-barrier in-out parity + path-dependent arithmetic Asian call
    let (dko, _) = slv
        .price_double_barrier(
            &SlvMcDoubleBarrierSpec {
                lower_barrier: 75.0,
                upper_barrier: 135.0,
                rebate: 0.0,
                strike: 100.0,
                is_call: true,
                is_knock_out: true,
            },
            1.0,
            8_000,
            99,
        )
        .unwrap();
    let (dki, _) = slv
        .price_double_barrier(
            &SlvMcDoubleBarrierSpec {
                lower_barrier: 75.0,
                upper_barrier: 135.0,
                rebate: 0.0,
                strike: 100.0,
                is_call: true,
                is_knock_out: false,
            },
            1.0,
            8_000,
            99,
        )
        .unwrap();
    assert!((dko + dki - van_8k).abs() < 1e-11);

    let (asian_call, asian_se) = slv
        .price_path_dependent(&[0.25, 0.5, 0.75, 1.0], 8_000, 99, |path| {
            let avg = path.iter().sum::<f64>() / path.len() as f64;
            (avg - 100.0).max(0.0)
        })
        .unwrap();
    assert!(asian_call > 0.0 && asian_call < van_8k && asian_se < 0.15);
}

#[test]
fn mc_heston_hull_white_uses_the_integrated_variance_for_both_stock_shocks() {
    let today = Date::from_ymd(2026, 1, 1).unwrap();
    let flat = FlatForwardCurve::new(today, 0.);
    let maturity = today.add_days(365);
    let mut mc = McHestonHullWhiteEngine::new(
        today,
        DayCounter::Act365Fixed,
        HestonParams {
            v0: 0.36,
            theta: 0.01,
            kappa: 4.,
            sigma_v: 0.,
            rho: -0.5,
        },
        0.3,
        HullWhiteShortRateVol::constant(0.),
        HestonHullWhiteCorrelations::with_zero_vr(-0.5, 0.),
        1,
        5,
        42,
    )
    .with_control_variate(false);
    let rng = PhiloxRng::new(mc.seed);
    let integrated = 0.01 + 0.35 * (1. - (-4.0_f64).exp()) / 4.;
    for sigma_v in [0., 1e-13, 1e-12, 1e-10] {
        mc.heston.sigma_v = sigma_v;
        let draws = RefCell::new(Vec::new());
        let estimate = mc
            .price_path_dependent_dated(100., &[maturity], &flat, &flat, |obs| {
                draws.borrow_mut().push(obs[0].1);
                (obs[0].1 - 100.).max(0.)
            })
            .unwrap();
        for (p, spot) in draws.into_inner().into_iter().enumerate() {
            let id = (p / 2) as u64;
            let sign = if p % 2 == 0 { 1. } else { -1. };
            let z = -0.5 * rng.normal4(id, 0)[0] + 0.75_f64.sqrt() * rng.normal4(id, 1)[0];
            let expected = 100. * (sign * z * integrated.sqrt() - 0.5 * integrated).exp();
            assert!(
                (spot - expected).abs() < 1e-7,
                "{sigma_v} {spot} {expected}"
            );
        }
        let plain = mc
            .price_european_dated(100., 100., maturity, &flat, &flat, true)
            .unwrap();
        assert_eq!(estimate, (plain.price, plain.standard_error));
    }

    mc.heston = HestonParams {
        v0: 0.01,
        kappa: 1.,
        theta: 0.5,
        sigma_v: 1.,
        rho: 0.99,
    };
    mc.correlations = HestonHullWhiteCorrelations::with_zero_vr(0.99, 0.);
    let expiry = today.add_days(3650);
    for rho in [0.99, f64::NAN] {
        mc.heston.rho = rho;
        let vanilla = mc.price_european_dated(100., 100., expiry, &flat, &flat, true);
        let path = mc.price_path_dependent_dated(100., &[expiry], &flat, &flat, |_| {
            panic!("invalid states must not reach the payoff")
        });
        for err in [vanilla.unwrap_err(), path.unwrap_err()] {
            if rho.is_nan() {
                assert!(matches!(err, McHestonHullWhiteError::InvalidInput(_)));
            } else {
                assert!(matches!(err, McHestonHullWhiteError::Numerical(_)));
            }
        }
    }
}

#[test]
fn mc_heston_hull_white_dated_curves_3x3_corr_and_control_variate() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2012, 7, 15).unwrap();

    // 1. Exact 1-step BSM-Hull-White discretization test over T = 10y (matching QuantLib testDiscretizationError)
    let mat_10y = today.add_days(3650);
    let r_flat = FlatForwardCurve::with_day_counter(today, 0.04, dc.clone());
    let q_flat = FlatForwardCurve::with_day_counter(today, 0.04, dc.clone());
    let heston_bsm = HestonParams {
        v0: 0.0625,
        kappa: 1.0,
        theta: 0.0625,
        sigma_v: 1e-13,
        rho: -0.4,
    };
    for &rho_sr in &[-0.85, 0.50] {
        let mc_1step = McHestonHullWhiteEngine::new(
            today,
            dc.clone(),
            heston_bsm,
            0.01,
            HullWhiteShortRateVol::constant(0.01),
            HestonHullWhiteCorrelations::with_zero_vr(-0.4, rho_sr),
            1, // SINGLE 10-YEAR STEP!
            24_000,
            42,
        );
        let rep = mc_1step
            .price_european_dated(100.0, 100.0, mat_10y, &r_flat, &q_flat, false)
            .unwrap();
        let exact_bsm_hw = AnalyticBsmHullWhiteEngine::price(
            100.0, 100.0, 0.04, 0.04, 0.25, 0.01, 0.01, rho_sr, 10.0, false,
        );
        assert!(
            (rep.price - exact_bsm_hw).abs() < (3.0 * rep.standard_error).max(0.08),
            "rho_sr={rho_sr}: mc={:.6} (se={:.6}) vs exact={:.6}",
            rep.price,
            rep.standard_error,
            exact_bsm_hw
        );
    }

    // 2. Dated non-flat DiscountCurve cross-check against DatedAnalyticHestonHullWhite
    //    (both rho_sr = 0 exact CV and correlated H1-HW rho_sr = 0.45)
    let mat_5y = Date::from_ymd(2017, 7, 15).unwrap();
    let r_dates = [
        Date::from_ymd(2013, 7, 15).unwrap(),
        Date::from_ymd(2015, 7, 15).unwrap(),
        mat_5y,
        Date::from_ymd(2022, 7, 15).unwrap(),
    ];
    let r_times: Vec<f64> = r_dates
        .iter()
        .map(|&d| dc.year_fraction(today, d, None, None))
        .collect();
    let r_disc = DiscountCurve::new(today, r_times, vec![0.985, 0.942, 0.891, 0.765]);

    let q_dates = [
        Date::from_ymd(2014, 7, 15).unwrap(),
        mat_5y,
        Date::from_ymd(2022, 7, 15).unwrap(),
    ];
    let q_times: Vec<f64> = q_dates
        .iter()
        .map(|&d| dc.year_fraction(today, d, None, None))
        .collect();
    let q_disc = DiscountCurve::new(today, q_times, vec![0.975, 0.935, 0.865]);

    let hp = HestonParams {
        v0: 0.06,
        kappa: 1.4,
        theta: 0.05,
        sigma_v: 0.35,
        rho: -0.65,
    };

    // Uncorrelated (rho_sr = 0): CV collapses standard error!
    let mc_unc = McHestonHullWhiteEngine::new(
        today,
        dc.clone(),
        hp,
        0.03,
        HullWhiteShortRateVol::constant(0.008),
        HestonHullWhiteCorrelations::new(-0.65, 0.0, 0.0),
        25,
        8_000,
        101,
    );
    let rep_unc = mc_unc
        .price_european_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true)
        .unwrap();
    // Exact C++ AnalyticHestonHullWhiteEngine = 19.77808948872664
    assert!((rep_unc.price - 19.778_089_488_726_64).abs() < 1e-6);
    assert!(rep_unc.standard_error < 1e-6);

    // Correlated (rho_sr = 0.45) with piecewise-constant Hull-White vol & CV vs AnalyticH1HWEngine
    let pw_vol =
        HullWhiteShortRateVol::try_piecewise(vec![2.0, 4.0], vec![0.008, 0.008, 0.008]).unwrap();
    let mc_corr = McHestonHullWhiteEngine::new(
        today,
        dc.clone(),
        hp,
        0.03,
        pw_vol.clone(),
        HestonHullWhiteCorrelations::new(-0.65, 0.45, 0.0),
        30,
        24_000,
        202,
    );
    let rep_corr = mc_corr
        .price_european_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true)
        .unwrap();
    // The singleton carries one raw path's weight and does not refit the control.
    let terminal = |mc: &McHestonHullWhiteEngine, n| {
        let mut engine = mc.clone();
        engine.n_paths = n;
        let draws = RefCell::new(Vec::new());
        let result = engine
            .price_path_dependent_dated(100., &[mat_5y], &r_disc, &q_disc, |obs| {
                let payoff = (obs[0].1 - 100.).max(0.) * obs[0].3;
                draws.borrow_mut().push(payoff);
                payoff
            })
            .unwrap();
        assert_eq!(draws.borrow().len(), n);
        (result, draws.into_inner())
    };
    let european = |n, control| {
        let mut engine = mc_corr.clone().with_control_variate(control);
        engine.n_paths = n;
        engine.price_european_dated(100., 100., mat_5y, &r_disc, &q_disc, true)
    };
    let mut uncorrelated = mc_corr.clone();
    uncorrelated.correlations = mc_unc.correlations;
    let (_, ys) = terminal(&uncorrelated, 8);
    let (_, xs) = terminal(&mc_corr, 8);
    for n in [3, 5, 7] {
        let (path, draws) = terminal(&mc_corr, n);
        assert_eq!(draws, xs[..n]);
        let plain = european(n, false).unwrap();
        assert_eq!(path, (plain.price, plain.standard_error));
        let fitted = european(n, true).unwrap();
        let beta = european(n - 1, true).unwrap().control_variate_beta;
        assert_eq!(fitted.control_variate_beta, beta);
        let target = fitted.control_variate_analytic.unwrap();
        let mut residuals = sample_moments::AntitheticStats::new(true);
        for i in 0..n {
            residuals.push(xs[i] - beta * (ys[i] - target)).unwrap();
        }
        let (mean, se) = residuals.finish().unwrap();
        assert!((fitted.price - mean.max(0.)).abs() < 1e-12);
        assert!((fitted.standard_error - se).abs() < 1e-12);
    }
    for control in [true, false] {
        assert!(matches!(
            european(usize::MAX, control),
            Err(McHestonHullWhiteError::InvalidInput(_))
        ));
    }
    let mut oversized = mc_corr.clone();
    oversized.n_steps = usize::MAX;
    assert!(matches!(
        oversized.price_european_dated(100., 100., mat_5y, &r_disc, &q_disc, true),
        Err(McHestonHullWhiteError::InvalidInput(_))
    ));

    let an_h1hw =
        DatedAnalyticHestonHullWhite::with_hw_vol(today, dc.clone(), hp, 0.03, pw_vol, 0.45)
            .price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true);
    assert!(
        (rep_corr.price - an_h1hw).abs() < (3.5 * rep_corr.standard_error).max(0.08),
        "mc_corr={} (se={}) vs h1hw={}",
        rep_corr.price,
        rep_corr.standard_error,
        an_h1hw
    );

    // 3. Full 3x3 correlation matrix with nonzero rho_vr and PSD validation + ZCB martingale check
    let bad_corr = HestonHullWhiteCorrelations::new(-0.8, 0.8, 0.8);
    assert!(bad_corr.validate().is_err());

    let full_3x3 = HestonHullWhiteCorrelations::new(-0.5, 0.4, -0.35);
    assert!(full_3x3.determinant() > 0.1);
    let hp_3x3 = HestonParams {
        v0: 0.05,
        kappa: 1.2,
        theta: 0.05,
        sigma_v: 0.4,
        rho: -0.5,
    };
    let mc_3x3 = McHestonHullWhiteEngine::new(
        today,
        dc,
        hp_3x3,
        0.03,
        HullWhiteShortRateVol::constant(0.012),
        full_3x3,
        25,
        16_000,
        303,
    );
    let rep_3x3 = mc_3x3
        .price_european_dated(100.0, 105.0, mat_5y, &r_disc, &q_disc, true)
        .unwrap();
    assert!(
        rep_3x3.price > 0.0 && rep_3x3.standard_error < 0.12,
        "rep_3x3={rep_3x3:?}"
    );

    // Verify exact ZCB pricing E[exp(-int_0^T r_u du)] == r_disc.discount_factor(T)
    let (zcb_mc, zcb_se) = mc_3x3
        .price_path_dependent_dated(100.0, &[mat_5y], &r_disc, &q_disc, |obs| obs[0].3)
        .unwrap();
    let zcb_exact = r_disc.discount_factor(r_disc.times[2]);
    assert!(
        (zcb_mc - zcb_exact).abs() < (3.0 * zcb_se).max(5e-4),
        "zcb_mc={zcb_mc} (se={zcb_se}) vs exact={zcb_exact}"
    );
}
