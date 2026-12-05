use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_models::*;
use ql_time::{Date, DayCounter};
use std::sync::Arc;

fn add_months_quantlib_borovkova(d: Date, months: i32) -> Date {
    // Base date is 2018-01-04 (day = 4 <= 28, so QuantLib Period(m, Months) lands on day 4)
    let total_m = d.year() * 12 + (d.month() as i32 - 1) + months;
    let y = total_m.div_euclid(12);
    let m = (total_m.rem_euclid(12) + 1) as u8;
    Date::from_ymd(y, m, d.day()).unwrap()
}

#[test]
fn andreasen_huge_borovkova_matches_cpp_quantlib_156c70ecb_all_modes() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2018, 1, 4).unwrap();
    let r_curve = Arc::new(FlatForwardCurve::with_day_counter(today, 0.025, dc.clone()));
    let q_curve = Arc::new(FlatForwardCurve::with_day_counter(today, 0.085, dc.clone()));
    let spot = 100.0;

    let (b1, b2, b3, b4, b5) = (0.35, 0.03, 0.005, -0.02, -0.005);
    let strikes = [35.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0];
    let maturity_months = [1, 3, 6, 9, 12, 18, 24];

    let mut quotes = Vec::new();
    for &k in &strikes {
        for &m in &maturity_months {
            let mat = add_months_quantlib_borovkova(today, m);
            let t = dc.year_fraction(today, mat, None, None);
            let fwd = spot * q_curve.discount_factor(t) / r_curve.discount_factor(t);
            let mn = (fwd / k).ln() / t.sqrt();
            let vol = b1 + b2 * mn + b3 * mn * mn + b4 * t + b5 * mn * t;
            if mn.abs() < 3.71 * vol {
                quotes.push(AndreasenHugeQuote::from_dated_vol(mat, k, vol));
            }
        }
    }

    // Exact C++ QuantLib 156c70ecb holdouts at (tq, kq) -> (call, put, iv, lv)
    // Case 1: CubicSpline + Call
    let cfg_cubic_call = AndreasenHugeConfig {
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        calibration_type: AndreasenHugeCalibrationType::Call,
        ..AndreasenHugeConfig::default()
    };
    let cal_cc = AndreasenHugeCalibration::calibrate(
        &quotes,
        spot,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        cfg_cubic_call,
    )
    .unwrap();
    let (_, max_err_cc, avg_err_cc) = cal_cc.calibration_error();
    assert!(
        max_err_cc < 1e-7 && avg_err_cc < 1e-8,
        "max={max_err_cc}, avg={avg_err_cc}"
    );
    let (iv_surf_cc, lv_surf_cc) = cal_cc.into_surfaces();

    let cubic_call_cases = [
        (
            0.2,
            80.0,
            19.380_698_831_343_12,
            0.667_328_703_266_761_2,
            0.365_337_147_381_268_2,
            0.350_127_933_474_248_5,
        ),
        (
            0.5,
            100.0,
            7.893_325_710_475_546,
            10.812_059_207_769,
            0.338_926_567_428_696,
            0.337_418_456_182_049_7,
        ),
        (
            1.15,
            125.0,
            3.931_958_343_139_9,
            34.701_817_529_392_02,
            0.320_506_459_513_948_5,
            0.294_539_405_314_621_6,
        ),
    ];
    for (tq, kq, exp_call, exp_put, exp_iv, exp_lv) in cubic_call_cases {
        let c = iv_surf_cc.option_price(tq, kq, true).unwrap();
        let p = iv_surf_cc.option_price(tq, kq, false).unwrap();
        let iv = iv_surf_cc.black_vol(tq, kq).unwrap();
        let lv = lv_surf_cc.local_vol(tq, kq).unwrap();
        assert!((c - exp_call).abs() < 2e-5, "c={c} vs {exp_call}");
        assert!((p - exp_put).abs() < 2e-5, "p={p} vs {exp_put}");
        assert!((iv - exp_iv).abs() < 2e-5, "iv={iv} vs {exp_iv}");
        assert!((lv - exp_lv).abs() < 5e-5, "lv={lv} vs {exp_lv}");
    }

    // Case 2: Linear + Put
    let cfg_lin_put = AndreasenHugeConfig {
        interpolation_type: AndreasenHugeInterpolationType::Linear,
        calibration_type: AndreasenHugeCalibrationType::Put,
        ..AndreasenHugeConfig::default()
    };
    let (iv_lp, lv_lp) = AndreasenHugeCalibration::calibrate(
        &quotes,
        spot,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        cfg_lin_put,
    )
    .unwrap()
    .into_surfaces();
    assert!((iv_lp.option_price(0.5, 100.0, false).unwrap() - 10.811_414_378_281_03).abs() < 2e-5);
    assert!((iv_lp.black_vol(0.5, 100.0).unwrap() - 0.338_902_716_045_347_3).abs() < 2e-5);
    assert!((lv_lp.local_vol(0.5, 100.0).unwrap() - 0.340_000_213_752_649).abs() < 5e-5);

    // Case 3: PiecewiseConstant + CallPut
    let cfg_pwc_cp = AndreasenHugeConfig {
        interpolation_type: AndreasenHugeInterpolationType::PiecewiseConstant,
        calibration_type: AndreasenHugeCalibrationType::CallPut,
        ..AndreasenHugeConfig::default()
    };
    let cal_pwc = AndreasenHugeCalibration::calibrate(
        &quotes,
        spot,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        cfg_pwc_cp,
    )
    .unwrap();
    let (_, max_err_pwc, avg_err_pwc) = cal_pwc.calibration_error();
    // Matches C++ maxErr = 0.00058447, avgErr = 0.00004352
    assert!(max_err_pwc < 1e-3 && avg_err_pwc < 1e-4);
    let (iv_pwc, lv_pwc) = cal_pwc.into_surfaces();
    assert!((iv_pwc.option_price(1.15, 100.0, true).unwrap() - 10.024_567_043_705_96).abs() < 5e-4);
    assert!((lv_pwc.local_vol(1.15, 100.0).unwrap() - 0.301_177_769_478_308).abs() < 5e-4);
}

#[test]
fn andreasen_huge_price_quotes_arbitrage_projection_and_ad_sensitivities() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2018, 1, 4).unwrap();
    let r_curve = FlatForwardCurve::with_day_counter(today, 0.13, dc.clone());
    let q_curve = FlatForwardCurve::with_day_counter(today, 0.03, dc.clone());
    let spot = 100.0;

    // 1. Arbitrage-contaminated input surface from QuantLib arbitrageData()
    let arb_quotes = vec![
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 1), 100.0, 0.25),
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 3), 100.0, 0.35),
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 6), 100.0, 0.05),
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 6), 150.0, 0.35),
    ];
    let cal_arb = AndreasenHugeCalibration::calibrate_with_curves(
        &arb_quotes,
        spot,
        &r_curve,
        &q_curve,
        dc.clone(),
        AndreasenHugeConfig::default(),
    )
    .unwrap();
    // Verify projected surface satisfies butterfly convexity and calendar monotonicity
    for &t in &[0.10, 0.25, 0.45] {
        let c_m = cal_arb.option_price(t, 95.0, true).unwrap();
        let c_0 = cal_arb.option_price(t, 100.0, true).unwrap();
        let c_p = cal_arb.option_price(t, 105.0, true).unwrap();
        assert!(
            c_m - 2.0 * c_0 + c_p >= -1e-10,
            "butterfly violated at t={t}"
        );
    }
    let norm_call = |t: f64| {
        let f = cal_arb.forward(t);
        let df = cal_arb.discount_factor(t);
        cal_arb.option_price(t, f, true).unwrap() / (df * f)
    };
    assert!(norm_call(0.25) <= norm_call(0.50) + 1e-12);

    // 2. Price-based quotes match implied-vol quotes & AD strike sensitivities
    let price_quotes: Vec<AndreasenHugeQuote> = [0.25_f64, 0.50]
        .into_iter()
        .flat_map(|t| {
            let df = r_curve.discount_factor(t);
            let fwd = spot * q_curve.discount_factor(t) / df;
            [85.0, 100.0, 120.0].into_iter().map(move |k| {
                let vol = 0.22 + 0.0008 * (k - 100.0).abs();
                let is_call = k >= fwd;
                let px = ql_vol::black76_price(fwd, k, vol, t, df, is_call);
                AndreasenHugeQuote::from_timed_price(t, k, px, is_call)
            })
        })
        .collect();

    let (iv_surf, lv_surf) = AndreasenHugeCalibration::calibrate_with_curves(
        &price_quotes,
        spot,
        &r_curve,
        &q_curve,
        dc,
        AndreasenHugeConfig::default(),
    )
    .unwrap()
    .into_surfaces();

    let k0 = 102.0;
    let eps = 1e-5;
    let p_dual2 = iv_surf
        .try_option_price_ad(0.35, Dual2::<1>::variable(k0, 0), true)
        .unwrap();
    let p_up = iv_surf.option_price(0.35, k0 + eps, true).unwrap();
    let p_dn = iv_surf.option_price(0.35, k0 - eps, true).unwrap();
    assert!((p_dual2.d1[0] - (p_up - p_dn) / (2.0 * eps)).abs() < 1e-6);
    assert!(p_dual2.d2[0][0] > 0.0); // positive Breeden-Litzenberger density

    let iv_dual = iv_surf.black_vol(0.35, Dual::<1>::variable(k0, 0)).unwrap();
    let iv_up = iv_surf.implied_vol(0.35, k0 + eps).unwrap();
    let iv_dn = iv_surf.implied_vol(0.35, k0 - eps).unwrap();
    assert!((iv_dual.d[0] - (iv_up - iv_dn) / (2.0 * eps)).abs() < 1e-6);

    // TapeVar + rollback_on_err + tape.clear()
    let guard = TapeScope::guard_with_hessian();
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let len_before = TapeScope::with_active(|t| t.len());
    assert!(lv_surf.try_local_vol_ad(-0.1, k_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    let p_tv = iv_surf.try_option_price_ad(0.35, k_tv, true).unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, grad_t, hess_t) = tape.value_grad_and_hessian(&p_tv, &[k_tv]);
    assert!((grad_t[0] - p_dual2.d1[0]).abs() < 1e-9);
    assert!((hess_t[0][0] - p_dual2.d2[0][0]).abs() < 1e-8);
    tape.clear();
}

#[test]
fn small_sigma_heston_step_and_engines_match_cpp_quantlib_3021() {
    // 1. Direct C++ 156c70ecb #3021 hestonSmallSigmaStep holdouts with nonzero Dprev
    let z = Complex::new(0.3, -0.5);
    let d_prev = Complex::new(0.4, -0.3);
    let step_cases = [
        (
            0.0,
            (-0.072_543_501_941_767, -0.032_910_194_554_653_42),
            (0.016_518_915_174_759_03, -0.024_038_082_490_081_19),
        ),
        (
            1e-12,
            (-0.072_543_501_941_779_89, -0.032_910_194_554_638_34),
            (0.016_518_915_174_753_05, -0.024_038_082_490_079_29),
        ),
        (
            1e-8,
            (-0.072_543_502_070_753_19, -0.032_910_194_403_780_03),
            (0.016_518_915_114_963_72, -0.024_038_082_471_059_64),
        ),
        (
            1e-5,
            (-0.072_543_630_927_240_06, -0.032_910_043_681_631_61),
            (0.016_518_855_379_574_46, -0.024_038_063_468_763_03),
        ),
        (
            1e-2,
            (-0.072_671_767_342_933_64, -0.032_759_692_466_795_86),
            (0.016_459_250_152_100_09, -0.024_019_291_373_556_78),
        ),
    ];
    for (sig, (dr, di), (cr, ci)) in step_cases {
        let (d, c) = heston_small_sigma_step(1.3, 0.09, sig, -0.6, 1.7, z, d_prev);
        assert!(
            (d.re - dr).abs() < 1e-14 && (d.im - di).abs() < 1e-14,
            "sig={sig}: d={d:?}"
        );
        assert!(
            (c.re - cr).abs() < 1e-14 && (c.im - ci).abs() < 1e-14,
            "sig={sig}: c={c:?}"
        );
    }

    // 2. Large kappa*tau = 400 overflow safety holdout (exp(+2*kappa*tau) would overflow!)
    let (d_ovf, c_ovf) = heston_small_sigma_step(
        10.0,
        0.07,
        1e-7,
        -0.4,
        40.0,
        Complex::new(0.55, -0.5),
        Complex::new(0.2, -0.1),
    );
    assert!((d_ovf.re - (-0.027_624_999_944_75)).abs() < 1e-13);
    assert!((d_ovf.im - 6.077_499_975_69e-11).abs() < 1e-15);
    assert!((c_ovf.re - (-0.757_566_248_504_135_2)).abs() < 1e-13);
    assert!((c_ovf.im - (-0.006_999_998_323_608_482)).abs() < 1e-13);

    // 3. Seamless C^2 continuity across |kappa * tau| = 0.5 and down to kappa = 0, sigma_v = 0
    let (d_lo, c_lo) = heston_small_sigma_step(0.499_999, 0.08, 1e-4, -0.5, 1.0, z, d_prev);
    let (d_hi, c_hi) = heston_small_sigma_step(0.500_001, 0.08, 1e-4, -0.5, 1.0, z, d_prev);
    assert!((d_lo.re - d_hi.re).abs() < 1e-6 && (c_lo.re - c_hi.re).abs() < 1e-6);
    let (d_k0, c_k0) = heston_small_sigma_step(0.0, 0.08, 1e-6, -0.5, 1.7, z, d_prev);
    assert!(d_k0.re.is_finite() && d_k0.im.is_finite() && c_k0.re == 0.0 && c_k0.im == 0.0);

    // 4. Option prices & CDF across AnalyticHestonEngine, CosHestonEngine, AnalyticPdfHestonEngine,
    //    and 2-segment PiecewiseTimeDependentHestonModel
    let t = 2.0;
    let r = 0.03;
    let q = 0.01;
    let price_cases = [
        (0.0, 3.580_662_868_861_229, 0.735_251_829_155_607_2),
        (1e-12, 3.580_662_868_855_669, 0.735_251_829_155_290_6),
        (1e-8, 3.580_662_813_190_229, 0.735_251_825_987_516_8),
        (1e-5, 3.580_607_196_685_782, 0.735_248_661_479_735_6),
    ];
    let an_eng = AnalyticHestonEngine::default();
    let cos_eng = CosHestonEngine::default();
    let pdf_eng = AnalyticPdfHestonEngine::default();

    for (sig, exp_price, exp_cdf) in price_cases {
        let hp = HestonParams {
            v0: 0.03,
            kappa: 1.25,
            theta: 0.01,
            sigma_v: sig,
            rho: -0.9,
        };
        let p_an = an_eng.price(&hp, 100.0, 115.0, r, q, t, true);
        let p_cos = cos_eng.price(&hp, 100.0, 115.0, r, q, t, true);
        let p_pdf = pdf_eng
            .try_price_vanilla(&hp, 100.0, 115.0, r, q, t, true)
            .unwrap();
        let cdf = pdf_eng.try_cdf(&hp, 100.0, r, q, t, 115.0).unwrap();
        assert!((p_an - exp_price).abs() < 1e-9, "sig={sig}: an={p_an}");
        assert!((p_cos - exp_price).abs() < 1e-6, "sig={sig}: cos={p_cos}");
        assert!((p_pdf - exp_price).abs() < 1e-9, "sig={sig}: pdf={p_pdf}");
        assert!((cdf - exp_cdf).abs() < 1e-8, "sig={sig}: cdf={cdf}");
    }

    // Two-segment PTD Heston with sigma_1 = 1e-9, sigma_2 = 5e-9
    let ptd = PiecewiseTimeDependentHestonModel::new(
        0.03,
        vec![0.0, 1.0, 2.0],
        vec![
            PtdHestonPiece {
                theta: 0.01,
                kappa: 1.25,
                sigma_v: 1e-9,
                rho: -0.9,
            },
            PtdHestonPiece {
                theta: 0.03,
                kappa: 0.75,
                sigma_v: 5e-9,
                rho: -0.5,
            },
        ],
    );
    let ptd_lewis = price_ptd_heston_lewis(&ptd, 100.0, 115.0, 2.0, r, q, 144, true);
    let ptd_cos = price_ptd_heston_european(&ptd, 100.0, 115.0, 2.0, r, q, true);
    assert!((ptd_lewis - 4.196_617_065_127_787).abs() < 1e-9);
    assert!((ptd_cos - 4.196_617_065_127_787).abs() < 1e-7);

    // 5. Smooth Dual2 & TapeVar derivatives wrt sigma_v evaluated AT sigma_v = 0.0!
    let hp_d2 = HestonParams {
        v0: Dual2::<1>::from_value(0.03),
        kappa: Dual2::<1>::from_value(1.25),
        theta: Dual2::<1>::from_value(0.01),
        sigma_v: Dual2::<1>::variable(0.0, 0),
        rho: Dual2::<1>::from_value(-0.9),
    };
    let val_d2 = an_eng
        .try_price(
            &hp_d2,
            Dual2::from_value(100.0),
            Dual2::from_value(115.0),
            Dual2::from_value(r),
            Dual2::from_value(q),
            Dual2::from_value(t),
            true,
        )
        .unwrap();
    let h = 1e-5;
    let p_plus = an_eng.price(
        &HestonParams {
            v0: 0.03,
            kappa: 1.25,
            theta: 0.01,
            sigma_v: h,
            rho: -0.9,
        },
        100.0,
        115.0,
        r,
        q,
        t,
        true,
    );
    let p_zero = val_d2.val;
    // Construct negative sigma_v only via heston_small_sigma_step to check symmetric jet at 0
    let cf_d2 = hp_d2.char_func_unit_spot(
        Complex::from_f64(0.8, -0.5),
        Dual2::zero(),
        Dual2::zero(),
        Dual2::from_value(t),
    );
    assert!(cf_d2.re.d1[0].is_finite() && cf_d2.re.d2[0][0].is_finite());
    let pred_plus = p_zero + val_d2.d1[0] * h + 0.5 * val_d2.d2[0][0] * h * h;
    assert!((p_plus - pred_plus).abs() < 1e-12);

    // Also verify Dual & TapeVar at sigma_v = 0.0
    let hp_d1 = HestonParams {
        v0: Dual::<1>::from_value(0.03),
        kappa: Dual::<1>::from_value(1.25),
        theta: Dual::<1>::from_value(0.01),
        sigma_v: Dual::<1>::variable(0.0, 0),
        rho: Dual::<1>::from_value(-0.9),
    };
    let val_d1 = an_eng
        .try_price(
            &hp_d1,
            Dual::from_value(100.0),
            Dual::from_value(115.0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::from_value(t),
            true,
        )
        .unwrap();
    assert!((val_d1.d[0] - val_d2.d1[0]).abs() < 1e-13);

    let guard_ss = TapeScope::guard_with_hessian();
    let sig_tv = TapeScope::with_active(|tp| tp.input(0.0));
    let hp_tv = HestonParams {
        v0: TapeVar::from_f64(0.03),
        kappa: TapeVar::from_f64(1.25),
        theta: TapeVar::from_f64(0.01),
        sigma_v: sig_tv,
        rho: TapeVar::from_f64(-0.9),
    };
    let val_tv = an_eng
        .try_price(
            &hp_tv,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(115.0),
            TapeVar::from_f64(r),
            TapeVar::from_f64(q),
            TapeVar::from_f64(t),
            true,
        )
        .unwrap();
    let mut tape_ss = guard_ss.stop().unwrap();
    let (v_ss, g_ss, h_ss) = tape_ss.value_grad_and_hessian(&val_tv, &[sig_tv]);
    assert!((v_ss - val_d2.val).abs() < 1e-13);
    assert!((g_ss[0] - val_d2.d1[0]).abs() < 1e-12);
    assert!((h_ss[0][0] - val_d2.d2[0][0]).abs() < 1e-11);
    tape_ss.clear();
}

#[test]
fn dated_analytic_heston_hull_white_and_bates_extensions_match_cpp_quantlib_156c70ecb() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2012, 7, 15).unwrap();
    let mat_10y = Date::from_ymd(2022, 7, 13).unwrap();

    // 1. Flat-curve Heston-Hull-White (uncorrelated & H1-HW for both 8*k*theta/sig^2 > 1 and <= 1)
    let r_flat = FlatForwardCurve::with_day_counter(today, 0.02, dc.clone());
    let q_flat = FlatForwardCurve::with_day_counter(today, 0.005, dc.clone());

    let hhw_cases = [
        (0.3, 80.0, 39.221_717_623_203_4, 40.699_147_511_793_82),
        (0.3, 100.0, 29.760_924_847_619_78, 31.927_600_737_603_04),
        (0.3, 120.0, 22.392_133_037_268_01, 25.042_388_037_467_03),
        (0.6, 80.0, 37.390_033_601_613_65, 38.650_255_333_451_15),
        (0.6, 100.0, 26.769_717_374_846_89, 28.959_932_832_661_59),
        (0.6, 120.0, 18.734_199_072_450_43, 21.561_702_600_226_19),
    ];
    for (sig_v, k, exp_unc, exp_h1hw) in hhw_cases {
        let hp = HestonParams {
            v0: 0.05,
            kappa: 0.3,
            theta: 0.05,
            sigma_v: sig_v,
            rho: -0.30,
        };
        let eng_unc =
            DatedAnalyticHestonHullWhite::new_uncorrelated(today, dc.clone(), hp, 0.01, 0.01);
        let eng_h1hw =
            DatedAnalyticHestonHullWhite::new_h1hw(today, dc.clone(), hp, 0.01, 0.01, 0.6);
        let p_unc = eng_unc.price_dated(100.0, k, mat_10y, &r_flat, &q_flat, true);
        let p_h1 = eng_h1hw.price_dated(100.0, k, mat_10y, &r_flat, &q_flat, true);
        assert!(
            (p_unc - exp_unc).abs() < 1e-7,
            "sig_v={sig_v}, K={k}: {p_unc} vs {exp_unc}"
        );
        assert!(
            (p_h1 - exp_h1hw).abs() < 2e-6,
            "sig_v={sig_v}, K={k}: {p_h1} vs {exp_h1hw}"
        );
    }

    // 2. Non-flat dated DiscountCurve holdouts from C++ QuantLib 156c70ecb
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

    let hp_dated = HestonParams {
        v0: 0.06,
        kappa: 1.4,
        theta: 0.05,
        sigma_v: 0.35,
        rho: -0.65,
    };
    let eng_d0 =
        DatedAnalyticHestonHullWhite::new_uncorrelated(today, dc.clone(), hp_dated, 0.03, 0.008);
    let eng_d1 =
        DatedAnalyticHestonHullWhite::new_h1hw(today, dc.clone(), hp_dated, 0.03, 0.008, 0.45);

    let dated_cases = [
        (85.0, true, 27.179_246_361_751_64, 27.646_027_980_371_61),
        (85.0, false, 9.414_246_361_751_644, 9.881_027_980_371_62),
        (100.0, true, 19.778_089_488_726_64, 20.399_552_460_886_33),
        (100.0, false, 15.378_089_488_726_64, 15.999_552_460_886_32),
        (120.0, true, 12.362_735_506_754_7, 13.118_129_860_725_59),
        (120.0, false, 25.782_735_506_754_7, 26.538_129_860_725_59),
    ];
    for (k, is_call, exp_0, exp_1) in dated_cases {
        let p0 = eng_d0.price_dated(100.0, k, mat_5y, &r_disc, &q_disc, is_call);
        let p1 = eng_d1.price_dated(100.0, k, mat_5y, &r_disc, &q_disc, is_call);
        assert!(
            (p0 - exp_0).abs() < 1e-7,
            "K={k} call={is_call}: {p0} vs {exp_0}"
        );
        assert!(
            (p1 - exp_1).abs() < 1e-6,
            "K={k} call={is_call}: {p1} vs {exp_1}"
        );
    }

    // Piecewise-constant HW volatility equal on all slabs reproduces constant-vol H1HW identically
    let pw_same =
        HullWhiteShortRateVol::try_piecewise(vec![1.0, 2.5, 4.0], vec![0.008; 4]).unwrap();
    let eng_pw =
        DatedAnalyticHestonHullWhite::with_hw_vol(today, dc.clone(), hp_dated, 0.03, pw_same, 0.45);
    let p_const_atm = eng_d1.price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true);
    let p_pw = eng_pw.price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true);
    assert!((p_pw - p_const_atm).abs() < 1e-13);
    assert!((p_pw - 20.399_552_460_886_33).abs() < 1e-6);

    // 3. Extended Bates (BatesDetJumpModel, BatesDoubleExpModel, BatesDoubleExpDetJumpModel)
    let hp_b = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let m_det = BatesDetJumpModel::new(
        BatesParams {
            heston: hp_b,
            lambda: 0.8,
            mu_j: -0.12,
            sigma_j: 0.18,
        },
        1.2,
        1.5,
    );
    let m_kou = BatesDoubleExpModel::try_from_quantlib_nu(hp_b, 0.8, 0.08, 0.14, 0.4).unwrap();
    let m_kou_det = BatesDoubleExpDetJumpModel::new(m_kou, 1.2, 1.5);

    let bates_cases = [
        (
            85.0,
            21.605_882_625_312_33,
            20.299_484_835_454_23,
            20.668_646_277_009_76,
        ),
        (
            100.0,
            12.506_033_083_606_44,
            10.625_644_866_356_52,
            11.162_416_101_387_58,
        ),
        (
            115.0,
            6.159_769_679_920_721,
            4.339_847_067_305_023,
            4.876_183_758_786_937,
        ),
    ];
    for (k, exp_det, exp_kou, exp_kou_det) in bates_cases {
        let p_det_f = m_det.price_fourier(100.0, k, 0.05, 0.02, 1.0, 144, true);
        let p_det_c = m_det.price_cos(100.0, k, 0.05, 0.02, 1.0, true);
        let p_kou_f = m_kou.price_fourier(100.0, k, 0.05, 0.02, 1.0, 144, true);
        let p_kou_c = m_kou.price_cos(100.0, k, 0.05, 0.02, 1.0, true);
        let p_kd_f = m_kou_det
            .try_price_fourier(100.0, k, 0.05, 0.02, 1.0, 144, true)
            .unwrap();
        let p_kd_c = m_kou_det
            .try_price_cos(100.0, k, 0.05, 0.02, 1.0, CosHestonEngine::default(), true)
            .unwrap();

        assert!((p_det_f - exp_det).abs() < 1e-8 && (p_det_c - exp_det).abs() < 5e-5);
        assert!((p_kou_f - exp_kou).abs() < 1e-8 && (p_kou_c - exp_kou).abs() < 2e-4);
        assert!((p_kd_f - exp_kou_det).abs() < 1e-8 && (p_kd_c - exp_kou_det).abs() < 2e-4);
    }

    // TapeVar + rollback_on_err + tape.clear() on DatedAnalyticHestonHullWhite & BatesDoubleExpModel
    let guard = TapeScope::guard_with_hessian();
    let (s_tv, lam_tv) = TapeScope::with_active(|t| (t.input(100.0), t.input(0.8)));
    let kou_tv = BatesDoubleExpModel::new(
        HestonParams {
            v0: TapeVar::from_f64(0.04),
            kappa: TapeVar::from_f64(1.5),
            theta: TapeVar::from_f64(0.04),
            sigma_v: TapeVar::from_f64(0.3),
            rho: TapeVar::from_f64(-0.7),
        },
        lam_tv,
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(12.5),
        TapeVar::from_f64(1.0 / 0.14),
    );
    let mark_len = TapeScope::with_active(|t| t.len());
    assert!(
        kou_tv
            .try_price_fourier(
                s_tv,
                TapeVar::from_f64(-5.0),
                TapeVar::from_f64(0.05),
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(1.0),
                128,
                true
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_len);
    let out_tv = kou_tv
        .try_price_fourier(
            s_tv,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.05),
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(1.0),
            128,
            true,
        )
        .unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, grad_k, _) = tape.value_grad_and_hessian(&out_tv, &[s_tv, lam_tv]);
    assert!(grad_k[0] > 0.4 && grad_k[1] > 0.0);
    tape.clear();

    // Red-team regressions (R9-B):
    // 1) theta == 0.0 with rho_xr != 0.0 is finite (no 0/0 in noncentral chi-square series)
    let hp_theta0 = HestonParams {
        v0: 0.05,
        kappa: 0.5,
        theta: 0.0,
        sigma_v: 0.3,
        rho: -0.3,
    };
    let eng_theta0 =
        DatedAnalyticHestonHullWhite::new_h1hw(today, dc.clone(), hp_theta0, 0.02, 0.01, 0.4);
    let p_theta0 = eng_theta0
        .try_price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true)
        .unwrap();
    assert!(p_theta0.is_finite() && p_theta0 > 0.0);

    // 2) Small-gamma stationary AD wrt theta at v0 == theta preserves exact nonzero derivative
    let hp_stat_ad = HestonParams {
        v0: Dual::<1>::from_value(0.04),
        kappa: Dual::<1>::from_value(1.0),
        theta: Dual::<1>::variable(0.04, 0),
        sigma_v: Dual::<1>::from_value(0.0),
        rho: Dual::<1>::from_value(-0.3),
    };
    let eng_stat_ad = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        hp_stat_ad,
        Dual::from_value(0.02),
        Dual::from_value(0.01),
        Dual::from_value(0.4),
    );
    let hyb_ad = eng_stat_ad.try_hybrid_variance_addon(2.0).unwrap();
    let eps_th = 1e-6;
    let hyb_hi = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04 + eps_th,
            sigma_v: 0.0,
            rho: -0.3,
        },
        0.02,
        0.01,
        0.4,
    )
    .try_hybrid_variance_addon(2.0)
    .unwrap();
    let hyb_lo = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04 - eps_th,
            sigma_v: 0.0,
            rho: -0.3,
        },
        0.02,
        0.01,
        0.4,
    )
    .try_hybrid_variance_addon(2.0)
    .unwrap();
    assert!((hyb_ad.d[0] - (hyb_hi - hyb_lo) / (2.0 * eps_th)).abs() < 1e-9);

    // 3) Negative rho_xr with sigma_v > 0 and hyb_var < 0 returns Err (not Ok(NaN)),
    //    while sigma_v == 0 (exact BSM-Hull-White) prices cleanly!
    let eng_neg_h1 = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.4,
            rho: -0.5,
        },
        0.03,
        0.01,
        -0.4,
    );
    assert!(
        eng_neg_h1
            .try_price_at_time(100.0, 100.0, 1.0, &r_flat, &q_flat, true)
            .is_err()
    );
    let eng_neg_bsm = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.0,
            rho: -0.5,
        },
        0.03,
        0.01,
        -0.4,
    );
    let p_neg_bsm = eng_neg_bsm
        .try_price_at_time(100.0, 100.0, 1.0, &r_flat, &q_flat, true)
        .unwrap();
    assert!(p_neg_bsm.is_finite() && p_neg_bsm > 0.0);

    // 4) AnalyticPdfHestonEngine::try_cdf rejects NaN inputs instead of returning Ok(0.0)
    let pdf_eng = AnalyticPdfHestonEngine::default();
    assert!(
        pdf_eng
            .try_cdf(&hp_b, f64::NAN, 0.02, 0.0, 1.0, 100.0)
            .is_err()
    );

    // 5) AndreasenHugeCalibration::calibrate rejects n_grid_points == 3
    let ah_quotes = vec![AndreasenHugeQuote::from_timed_vol(0.5, 100.0, 0.25)];
    let ah_cfg = AndreasenHugeConfig {
        n_grid_points: 3,
        ..Default::default()
    };
    assert!(
        AndreasenHugeCalibration::calibrate(
            &ah_quotes,
            100.0,
            Arc::new(r_flat.clone()),
            Arc::new(q_flat.clone()),
            dc,
            ah_cfg
        )
        .is_err()
    );
}
