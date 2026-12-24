use ql_ad::{Dual, Dual2};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure, ZeroCurve};
use ql_models::*;
use ql_time::Date;

#[test]
fn cir_and_extended_cir_match_quantlib_short_expiry_oracle_curve_fit_and_jamshidian() {
    // 1. Reproduce QuantLib `testCoxIngersollRossShortExpiryBondOptions` 15-digit reference values!
    let cir = CirShortRateParams::new(0.03, 0.3, 0.04, 0.1);
    let short_cases = [
        (1.0 / 52.0, 0.90, 0.069_685_434_299_196_5, 0.0),
        (
            1.0 / 365.0,
            0.97,
            6.190_910_042_290_57e-5,
            8.163_198_490_460_85e-4,
        ),
    ];
    for (expiry, strike, exp_call, exp_put) in short_cases {
        let call = cir.zcb_call_put(expiry, 1.0, strike, true);
        let put = cir.zcb_call_put(expiry, 1.0, strike, false);
        assert!(
            (call - exp_call).abs() < 1e-12,
            "expiry={expiry}: call={call} vs {exp_call}"
        );
        assert!(
            (put - exp_put).abs() < 1e-12,
            "expiry={expiry}: put={put} vs {exp_put}"
        );
    }

    // 2. Live C++ QuantLib 2bcbddf oracle for CIR & ExtendedCIR ZCB options
    // (C++ NonCentralCumulativeChiSquareDistribution uses errmax = 1e-12):
    let cir_call = cir.zcb_call_put(1.0, 3.0, 0.88, true);
    let cir_put = cir.zcb_call_put(1.0, 3.0, 0.88, false);
    assert!(
        (cir_call - 0.052_649_781_275_357_35).abs() < 1e-12,
        "cir_call={cir_call}"
    );
    assert!(
        (cir_put - 0.000_182_043_647_041_996_2).abs() < 1e-12,
        "cir_put={cir_put}"
    );

    let z_times = vec![180.0 / 365.0, 1.0, 2.0, 5.0];
    let z_rates = vec![0.032, 0.035, 0.038, 0.042];
    // Note: QuantLib ZeroCurve with today=0.03, 180d=0.032 linearly interpolates from t=0:
    let dts_curve = DiscountCurve::new(
        Date(0),
        vec![1e-6, 180.0 / 365.0, 1.0, 2.0, 5.0],
        vec![
            (-0.03 * 1e-6_f64).exp(),
            (-0.032 * 180.0 / 365.0_f64).exp(),
            (-0.035_f64).exp(),
            (-0.038 * 2.0_f64).exp(),
            (-0.042 * 5.0_f64).exp(),
        ],
    );
    let z_curve = ZeroCurve::new(Date(0), z_times, z_rates);
    let ecir = ExtendedCirModel::new(0.03, 0.3, 0.04, 0.1);

    // Verify exact initial term-structure reproduction P^{ECIR}(0, T) == P^{mkt}(0, T) for all T:
    for &t in &[0.1, 0.5, 1.0, 1.75, 3.0, 4.5] {
        let p_mkt = z_curve.discount_factor(t);
        let p_mod = ecir.discount_factor(&z_curve, t);
        assert!(
            (p_mkt - p_mod).abs() < 1e-15,
            "T={t}: mkt={p_mkt} vs ecir={p_mod}"
        );
        let p_mkt2 = dts_curve.discount_factor(t);
        let p_mod2 = ecir.discount_factor(&dts_curve, t);
        assert!((p_mkt2 - p_mod2).abs() < 1e-15);
    }

    // Verify C++ QuantLib 2bcbddf ExtendedCoxIngersollRoss ZCB option oracle:
    let ql_zero = ZeroCurve::new(
        Date(0),
        vec![1e-8, 180.0 / 365.0, 1.0, 2.0, 5.0],
        vec![0.03, 0.032, 0.035, 0.038, 0.042],
    );
    let ecir_call = ecir.zcb_call_put(&ql_zero, 1.0, 3.0, 0.88, true);
    let ecir_put = ecir.zcb_call_put(&ql_zero, 1.0, 3.0, 0.88, false);
    assert!(
        (ecir_call - 0.039_488_343_540_943_77).abs() < 1e-12,
        "ecir_call={ecir_call}"
    );
    assert!(
        (ecir_put - 0.000_525_057_232_984_904_6).abs() < 1e-12,
        "ecir_put={ecir_put}"
    );

    // Verify QuantLib `testExtendedCoxIngersollRossDiscountFactor` (near-zero sigma = 1e-4):
    let flat_10 = FlatForwardCurve::new(Date(0), 0.10);
    let ecir_low_vol = ExtendedCirModel::new(0.10, 1.0, 0.10, 1e-4);
    let p_fwd = ecir_low_vol.zcb_price(&flat_10, 1.5, 2.5, 0.10);
    let expected_fwd = flat_10.discount_factor(2.5) / flat_10.discount_factor(1.5);
    assert!((p_fwd - expected_fwd).abs() < 1e-8);

    // 3. Jamshidian coupon-bond option identities (1-cashflow == ZCB option, multi-flow parity, Dual2):
    let single_cf = price_cir_bond_option(&cir, 1.0, &[3.0], &[1.05], 0.92, true).unwrap();
    let ref_zcb = 1.05 * cir.zcb_call_put(1.0, 3.0, 0.92 / 1.05, true);
    assert!((single_cf - ref_zcb).abs() < 1e-13);

    let cf_times = [2.0, 3.0, 4.0, 5.0];
    let cf_amts = [0.04, 0.04, 0.04, 1.04];
    let strike_cb = 0.98;
    let cb_call = price_cir_bond_option(&cir, 1.0, &cf_times, &cf_amts, strike_cb, true).unwrap();
    let cb_put = price_cir_bond_option(&cir, 1.0, &cf_times, &cf_amts, strike_cb, false).unwrap();
    let pv_coupons: f64 = cf_times
        .iter()
        .zip(cf_amts.iter())
        .map(|(&t, &c)| c * cir.discount_factor(t))
        .sum();
    let cb_parity = pv_coupons - strike_cb * cir.discount_factor(1.0);
    assert!(((cb_call - cb_put) - cb_parity).abs() < 1e-13);

    // ExtendedCIR Jamshidian coupon-bond option parity on non-flat curve:
    let ecb_call = ecir
        .coupon_bond_option(&z_curve, 1.0, &cf_times, &cf_amts, strike_cb, true)
        .unwrap();
    let ecb_put = ecir
        .coupon_bond_option(&z_curve, 1.0, &cf_times, &cf_amts, strike_cb, false)
        .unwrap();
    let pv_mkt: f64 = cf_times
        .iter()
        .zip(cf_amts.iter())
        .map(|(&t, &c)| c * z_curve.discount_factor(t))
        .sum();
    let ecb_parity = pv_mkt - strike_cb * z_curve.discount_factor(1.0);
    assert!(((ecb_call - ecb_put) - ecb_parity).abs() < 1e-13);

    // Dual2 Hessian through Jamshidian CIR bond option:
    let r0_d2 = Dual2::<2>::variable(0.03, 0);
    let sig_d2 = Dual2::<2>::variable(0.10, 1);
    let cir_d2 = CirShortRateParams::new(
        r0_d2,
        Dual2::from_value(0.3),
        Dual2::from_value(0.04),
        sig_d2,
    );
    let amts_d2: Vec<Dual2<2>> = cf_amts.iter().map(|&c| Dual2::from_value(c)).collect();
    let opt_d2 = price_cir_bond_option(
        &cir_d2,
        1.0,
        &cf_times,
        &amts_d2,
        Dual2::from_value(strike_cb),
        true,
    )
    .unwrap();
    let h = 1e-5;
    let up = price_cir_bond_option(
        &CirShortRateParams::new(0.03 + h, 0.3, 0.04, 0.10),
        1.0,
        &cf_times,
        &cf_amts,
        strike_cb,
        true,
    )
    .unwrap();
    let dn = price_cir_bond_option(
        &CirShortRateParams::new(0.03 - h, 0.3, 0.04, 0.10),
        1.0,
        &cf_times,
        &cf_amts,
        strike_cb,
        true,
    )
    .unwrap();
    assert!((opt_d2.d1[0] - (up - dn) / (2.0 * h)).abs() < 1e-6);
    assert!((opt_d2.d2[0][0] - (up - 2.0 * opt_d2.val + dn) / (h * h)).abs() < 1e-4);
    assert!(opt_d2.d1[1] > 0.0);
}

#[test]
fn generalized_hull_white_reproduces_discounts_for_hw_and_black_karasinski_and_matches_oracle() {
    let ql_zero = ZeroCurve::new(
        Date(0),
        vec![1e-8, 180.0 / 365.0, 1.0, 2.0, 5.0],
        vec![0.03, 0.032, 0.035, 0.038, 0.042],
    );
    let sp_times = vec![0.0, 1.0, 3.0];
    let sp_vals = vec![0.05, 0.08, 0.10];
    let vol_vals = vec![0.01, 0.012, 0.015];

    // 1. Live C++ QuantLib 2bcbddf oracle check for GeneralizedHullWhite::discountBondOption:
    let ghw_hw = GeneralizedHullWhite::hull_white(
        sp_times.clone(),
        sp_vals.clone(),
        sp_times.clone(),
        vol_vals.clone(),
    );
    let ana_call = ghw_hw.analytic_hw_zcb_option(&ql_zero, 1.0, 3.0, 0.90, true);
    assert!(
        (ana_call - 0.020_736_301_193_796_66).abs() < 1e-6,
        "ana_call={ana_call}"
    );

    // Constant-parameter GeneralizedHullWhite matches HullWhite1F identically:
    let hw1f = HullWhite1F {
        a: 0.07,
        sigma: 0.013,
    };
    let ghw_const = GeneralizedHullWhite::constant_hull_white(0.07, 0.013);
    assert!(
        (ghw_const.analytic_hw_zcb_option(&ql_zero, 1.0, 4.0, 0.89, true)
            - hw1f.zcb_call_put(&ql_zero, 1.0, 4.0, 0.89, true))
        .abs()
            < 1e-14
    );

    // 2. Both Arithmetic (Hull-White) and LogRate (Black-Karasinski) trinomial trees reproduce
    //    initial discount factors to machine precision across EVERY step!
    let ghw_bk = GeneralizedHullWhite::black_karasinski(
        sp_times,
        vec![0.10, 0.15, 0.20],
        vec![0.0, 1.0, 3.0],
        vec![0.18, 0.22, 0.25],
    );

    let n_steps = 120;
    let horizon = 3.0;
    let tree_hw = ghw_hw
        .build_uniform_tree(&ql_zero, horizon, n_steps)
        .unwrap();
    let tree_bk = ghw_bk
        .build_uniform_tree(&ql_zero, horizon, n_steps)
        .unwrap();

    for step in 1..=n_steps {
        let t = tree_hw.time_grid[step];
        let target_df = ql_zero.discount_factor(t);

        let sp_hw = tree_hw.state_price_discount(step);
        let sp_bk = tree_bk.state_price_discount(step);
        assert!(
            (sp_hw - target_df).abs() < 1e-13,
            "HW state-price DF mismatch at step {step} (t={t}): {sp_hw} vs {target_df}"
        );
        assert!(
            (sp_bk - target_df).abs() < 1e-13,
            "BK state-price DF mismatch at step {step} (t={t}): {sp_bk} vs {target_df}"
        );

        if step % 20 == 0 {
            let rb_hw = tree_hw.discount_bond(step);
            let rb_bk = tree_bk.discount_bond(step);
            assert!((rb_hw - target_df).abs() < 1e-13);
            assert!((rb_bk - target_df).abs() < 1e-13);
        }
    }

    // Verify Black-Karasinski short rates are strictly positive at EVERY node in the tree:
    for step in 0..n_steps {
        for idx in 0..tree_bk.level_size(step) {
            assert!(tree_bk.short_rate(step, idx) > 0.0);
        }
    }

    // 3. Tree ZCB option under Arithmetic GHW converges to analytical Gurrieri-Nakabayashi-Wong price:
    let expiry_step = 40; // t = 1.0
    let maturity_step = 120; // T = 3.0
    let tree_call = tree_hw.zcb_option(expiry_step, maturity_step, 0.90, true);
    let tree_put = tree_hw.zcb_option(expiry_step, maturity_step, 0.90, false);
    assert!(
        (tree_call - ana_call).abs() < 2e-4,
        "tree_call={tree_call} vs ana_call={ana_call}"
    );
    // Exact tree put-call parity at machine precision:
    let tree_parity = ql_zero.discount_factor(3.0) - 0.90 * ql_zero.discount_factor(1.0);
    assert!(((tree_call - tree_put) - tree_parity).abs() < 1e-13);

    // Black-Karasinski coupon-bond option put-call parity on the tree:
    let bk_cfs = [(80usize, 0.035), (120usize, 1.035)];
    let bk_cb_call = tree_bk.coupon_bond_option(40, &bk_cfs, 0.99, true);
    let bk_cb_put = tree_bk.coupon_bond_option(40, &bk_cfs, 0.99, false);
    let bk_pv = 0.035 * ql_zero.discount_factor(2.0) + 1.035 * ql_zero.discount_factor(3.0);
    assert!(
        ((bk_cb_call - bk_cb_put) - (bk_pv - 0.99 * ql_zero.discount_factor(1.0))).abs() < 1e-13
    );

    // 4. Dual AD rate sensitivity through Black-Karasinski tree calibration & option rollback:
    let r_dual = Dual::<1>::variable(0.035, 0);
    let flat_d = FlatForwardCurve::new(Date(0), r_dual);
    let ghw_bk_d = GeneralizedHullWhite::constant_black_karasinski(
        Dual::from_value(0.15),
        Dual::from_value(0.20),
    );
    let tree_d = ghw_bk_d.build_uniform_tree(&flat_d, 2.0, 24).unwrap();
    let opt_d = tree_d.zcb_option(12, 24, Dual::from_value(0.96), true);
    assert!(opt_d.val > 0.0 && opt_d.d[0] < 0.0);
}

#[test]
fn cir_and_extended_cir_bond_option_validation_and_tape_rollback() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let cir = CirShortRateParams::new(0.03, 0.3, 0.04, 0.1);
    let ecir = ExtendedCirModel::new(0.03, 0.3, 0.04, 0.1);
    let curve = FlatForwardCurve::new(Date(0), 0.035);

    // Mismatched cashflow lengths return Err instead of panicking.
    assert!(price_cir_bond_option(&cir, 1.0, &[2.0, 3.0], &[1.04], 0.98, true).is_err());
    assert!(
        ecir.coupon_bond_option(&curve, 1.0, &[2.0, 3.0], &[1.04], 0.98, true)
            .is_err()
    );

    // Non-positive strikes and negative expiry return Err instead of panicking.
    for bad_strike in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        assert!(
            price_cir_bond_option(&cir, 1.0, &[2.0, 3.0], &[0.04, 1.04], bad_strike, true).is_err()
        );
        assert!(
            ecir.coupon_bond_option(&curve, 1.0, &[2.0, 3.0], &[0.04, 1.04], bad_strike, true)
                .is_err()
        );
    }
    assert!(price_cir_bond_option(&cir, -0.1, &[2.0], &[1.04], 0.98, true).is_err());
    assert!(
        ecir.coupon_bond_option(&curve, -0.1, &[2.0], &[1.04], 0.98, true)
            .is_err()
    );

    // Non-finite Dual tangent lane on cashflows / strikes / model parameters returns Err.
    let mut bad_amt = Dual::<1>::variable(1.04, 0);
    bad_amt.d[0] = f64::NAN;
    let cir_d = CirShortRateParams::new(
        Dual::<1>::from_value(0.03),
        Dual::from_value(0.3),
        Dual::from_value(0.04),
        Dual::from_value(0.1),
    );
    let ecir_d = ExtendedCirModel::from_cir(cir_d);
    let curve_d = FlatForwardCurve::new(Date(0), Dual::<1>::from_value(0.035));
    assert!(
        price_cir_bond_option(
            &cir_d,
            1.0,
            &[2.0],
            &[bad_amt],
            Dual::from_value(0.95),
            true
        )
        .is_err()
    );
    assert!(
        ecir_d
            .coupon_bond_option(
                &curve_d,
                1.0,
                &[2.0],
                &[bad_amt],
                Dual::from_value(0.95),
                true,
            )
            .is_err()
    );

    // Failed Jamshidian bracket on TapeVar must roll back ALL ArenaTape nodes cleanly.
    // Very tiny strike (1e-300) requires r* > 1e6 where bracket fails after recording ops.
    let guard = TapeScope::guard_with_capacity(4096);
    let r0_tv = TapeScope::with_active(|t| t.input(0.03));
    let sig_tv = TapeScope::with_active(|t| t.input(0.10));
    let strike_tv = TapeScope::with_active(|t| t.input(1e-300));
    let cir_tv = CirShortRateParams::new(
        r0_tv,
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(0.04),
        sig_tv,
    );
    let ecir_tv = ExtendedCirModel::from_cir(cir_tv);
    let curve_tv = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.035));
    let cf_tv = [TapeVar::from_f64(0.04), TapeVar::from_f64(1.04)];
    let before = TapeScope::with_active(|t| t.len());
    assert!(price_cir_bond_option(&cir_tv, 1.0, &[2.0, 3.0], &cf_tv, strike_tv, true).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        ecir_tv
            .coupon_bond_option(&curve_tv, 1.0, &[2.0, 3.0], &cf_tv, strike_tv, true)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    // Valid TapeVar call still works cleanly on the same tape.
    let ok = price_cir_bond_option(
        &cir_tv,
        1.0,
        &[2.0, 3.0],
        &cf_tv,
        TapeVar::from_f64(0.95),
        true,
    )
    .unwrap();
    assert!(ok.all_lanes_finite() && ok.val() > 0.0);
    drop(guard.stop());
}
