use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_credit::{
    CboCollateralBond, CboMcConfig, CboTrancheSpec, ClsCashflow, ClsLeg, ClsLegType,
    CreditLinkedSwap, DatedCboSpec, DatedCds, DatedCdsPricingSpec, MidPointCdsEngine,
    ProtectionPaymentTime, ProtectionSide, RiskParticipationAgreement, RpaEngineConfig,
    RpaEuropeanExercise, RpaFeeCoupon, RpaModel, RpaOptionExpiryPosition, RpaUnderlyingCashflow,
    RpaUnderlyingLeg, StructuredCreditError, SurvivalProbabilityCurve, TreasuryLockRpa,
    try_price_cbo_waterfall_mc, try_price_credit_linked_swap, try_price_rpa,
    try_price_rpa_single_curve, try_price_treasury_lock_rpa,
};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_math::PhiloxRng;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};

fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("valid date")
}

fn step_dates(start: Date, step_days: i32, n_periods: usize) -> Vec<Date> {
    (0..=n_periods)
        .map(|k| Date::from_days(start.days() + k as i32 * step_days))
        .collect()
}

fn flat_credit<T: Real>(ref_date: Date, hazard: T) -> SurvivalProbabilityCurve<T> {
    SurvivalProbabilityCurve::try_new(ref_date, vec![1.0, 5.0, 10.0], vec![hazard, hazard, hazard])
        .expect("valid survival curve")
}

// ============================================================================
// 1. Risk Participation Agreement (Swap & Treasury Lock) Tests
// ============================================================================

#[test]
fn rpa_zero_vol_zero_reversion_zero_hazard_limits_and_fair_fee_rate() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 5);
    let float_dates = step_dates(as_of, 180, 10);
    let fee_dates = step_dates(as_of, 90, 20);
    let mat = *fixed_dates.last().unwrap();

    let disc = FlatForwardCurve::new(as_of, 0.04);
    let credit = flat_credit(as_of, 0.025);
    let cfg = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Mid,
        day_counter: dc.clone(),
    };

    // ITM receiver swap (fixed 5.5% vs 4% curve) -> strictly positive deterministic exposure.
    let rpa = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.055,
        0.0,
        false, // receive fixed, pay floating
        0.0010,
        true,
        0.75,
        0.40,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();

    let hw0 = try_price_rpa_single_curve(
        &rpa,
        &disc,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.0,
        },
        &cfg,
    )
    .unwrap();
    let bach0 = try_price_rpa_single_curve(
        &rpa,
        &disc,
        &credit,
        &RpaModel::BachelierNormal { normal_vol: 0.0 },
        &cfg,
    )
    .unwrap();

    assert!((hw0.protection_leg_npv - bach0.protection_leg_npv).abs() < 1e-11);
    assert!((hw0.npv - bach0.npv).abs() < 1e-11);
    assert!(hw0.protection_leg_npv > 0.0);

    // Direct independent deterministic formula check at sigma == 0.
    let mut manual_prot = 0.0;
    for (idx, w) in hw0.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        let mut fwd_swap = 0.0;
        for fw in fixed_dates.windows(2) {
            let tp = dc.year_fraction(as_of, fw[1], None, None);
            if tp > t_mid + 1e-12 {
                let alpha = dc.year_fraction(fw[0], fw[1], None, None);
                fwd_swap += 1_000_000.0 * 0.055 * alpha * disc.discount_factor(tp);
            }
        }
        for flw in float_dates.windows(2) {
            let ts = dc.year_fraction(as_of, flw[0], None, None);
            let te = dc.year_fraction(as_of, flw[1], None, None);
            if te > t_mid + 1e-12 {
                let ratio = disc.discount_factor(ts) / disc.discount_factor(te);
                fwd_swap -= 1_000_000.0 * (ratio - 1.0) * disc.discount_factor(te);
            }
        }
        assert!(
            (hw0.option_pvs[idx] - fwd_swap.max(0.0)).abs() < 1e-9,
            "zero-vol option pv mismatch at idx={idx}"
        );
        let dp = credit.survival_probability(w[0]) - credit.survival_probability(w[1]);
        manual_prot += 0.75 * (1.0 - 0.40) * dp * fwd_swap.max(0.0);
    }
    assert!((hw0.protection_leg_npv - manual_prot).abs() < 1e-9);

    // Verify fair_fee_rate zeroes NPV (and seller negates buyer NPV).
    let fair_rate = hw0.fair_fee_rate.expect("fair fee rate");
    let mut rpa_par = rpa.clone();
    for c in &mut rpa_par.protection_fee_coupons {
        c.fee_rate = fair_rate;
    }
    let val_par = try_price_rpa_single_curve(
        &rpa_par,
        &disc,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.0,
        },
        &cfg,
    )
    .unwrap();
    assert!(val_par.npv.abs() < 1e-9, "par NPV = {}", val_par.npv);

    let mut rpa_seller = rpa.clone();
    rpa_seller.protection_fee_payer = false;
    let val_seller = try_price_rpa_single_curve(
        &rpa_seller,
        &disc,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.0,
        },
        &cfg,
    )
    .unwrap();
    assert!((val_seller.npv + hw0.npv).abs() < 1e-11);

    // AD preservation at sigma == 0, mean_reversion == 0, and hazard == 0!
    // (a) Zero-vol Dual<3>: [r, hazard, sigma=0]
    let r_d = Dual::<3>::variable(0.04, 0);
    let h_d = Dual::<3>::variable(0.025, 1);
    let sig_d = Dual::<3>::variable(0.0, 2);
    let rpa_d = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        Dual::from_value(1_000_000.0),
        Dual::from_value(0.055),
        Dual::zero(),
        false,
        Dual::from_value(0.0010),
        true,
        Dual::from_value(0.75),
        Dual::from_value(0.40),
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    let res_sig0 = try_price_rpa_single_curve(
        &rpa_d,
        &FlatForwardCurve::new(as_of, r_d),
        &flat_credit(as_of, h_d),
        &RpaModel::HullWhite1F {
            mean_reversion: Dual::from_value(0.03),
            volatility: sig_d,
        },
        &cfg,
    )
    .unwrap();
    assert!(res_sig0.npv.all_lanes_finite());
    assert!(res_sig0.protection_leg_npv.all_lanes_finite());

    // (b) Zero mean-reversion a == 0.0 with positive sigma = 0.012: check d/da against FD.
    let a_d = Dual::<2>::variable(0.0, 0);
    let sig_pos = Dual::<2>::variable(0.012, 1);
    let rpa_d2 = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        Dual::from_value(1_000_000.0),
        Dual::from_value(0.04),
        Dual::zero(),
        true,
        Dual::from_value(0.0010),
        true,
        Dual::from_value(0.8),
        Dual::from_value(0.4),
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    let res_a0 = try_price_rpa_single_curve(
        &rpa_d2,
        &FlatForwardCurve::new(as_of, Dual::from_value(0.04)),
        &flat_credit(as_of, Dual::from_value(0.02)),
        &RpaModel::HullWhite1F {
            mean_reversion: a_d,
            volatility: sig_pos,
        },
        &cfg,
    )
    .unwrap();
    assert!(res_a0.protection_leg_npv.all_lanes_finite());
    let eps = 1e-6;
    let rpa_f = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.04,
        0.0,
        true,
        0.0010,
        true,
        0.8,
        0.4,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    let p_plus = try_price_rpa_single_curve(
        &rpa_f,
        &FlatForwardCurve::new(as_of, 0.04),
        &flat_credit(as_of, 0.02),
        &RpaModel::HullWhite1F {
            mean_reversion: eps,
            volatility: 0.012,
        },
        &cfg,
    )
    .unwrap()
    .protection_leg_npv;
    let p_minus = try_price_rpa_single_curve(
        &rpa_f,
        &FlatForwardCurve::new(as_of, 0.04),
        &flat_credit(as_of, 0.02),
        &RpaModel::HullWhite1F {
            mean_reversion: -eps,
            volatility: 0.012,
        },
        &cfg,
    )
    .unwrap()
    .protection_leg_npv;
    let fd_da = (p_plus - p_minus) / (2.0 * eps);
    assert!(
        (res_a0.protection_leg_npv.d[0] - fd_da).abs() < 1e-5 * fd_da.abs().max(1.0),
        "a==0 AD d/da={} vs FD={}",
        res_a0.protection_leg_npv.d[0],
        fd_da
    );

    // (c) Zero hazard h == 0.0: protection_leg == 0, d(protection)/dh == omega*(1-R)*sum(dt_m * V_opt).
    let h0_d = Dual::<1>::variable(0.0, 0);
    let rpa_h0 = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        Dual::from_value(1_000_000.0),
        Dual::from_value(0.04),
        Dual::zero(),
        true,
        Dual::from_value(0.0010),
        true,
        Dual::from_value(0.8),
        Dual::from_value(0.4),
        as_of,
        mat,
        true,
        dc,
    )
    .unwrap();
    let res_h0 = try_price_rpa_single_curve(
        &rpa_h0,
        &FlatForwardCurve::new(as_of, Dual::from_value(0.04)),
        &flat_credit(as_of, h0_d),
        &RpaModel::HullWhite1F {
            mean_reversion: Dual::from_value(0.03),
            volatility: Dual::from_value(0.012),
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(res_h0.protection_leg_npv.val(), 0.0);
    let analytic_dh: f64 = res_h0
        .monitoring_grid_times
        .windows(2)
        .zip(&res_h0.option_pvs)
        .map(|(w, v)| 0.8 * 0.6 * (w[1] - w[0]) * v.val())
        .sum();
    assert!(
        (res_h0.protection_leg_npv.d[0] - analytic_dh).abs() < 1e-10,
        "h==0 d/dh={} vs analytic={}",
        res_h0.protection_leg_npv.d[0],
        analytic_dh
    );
}

#[test]
fn rpa_hull_white_jamshidian_matches_mc_and_put_call_parity() {
    let as_of = date(2025, 6, 2);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 5);
    let float_dates = step_dates(as_of, 180, 10);
    let fee_dates = step_dates(as_of, 180, 10);
    let mat = *fixed_dates.last().unwrap();

    // Dual-curve setup (discount 3%, projection 3.6%).
    let disc = FlatForwardCurve::new(as_of, 0.03);
    let fwd = FlatForwardCurve::new(as_of, 0.036);
    let credit = flat_credit(as_of, 0.02);
    let a = 0.04;
    let sigma = 0.014;
    let model = RpaModel::HullWhite1F {
        mean_reversion: a,
        volatility: sigma,
    };
    let cfg = RpaEngineConfig::default();

    let payer_rpa = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.038,
        0.0,
        true,
        0.001,
        true,
        0.80,
        0.40,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    let recv_rpa = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.038,
        0.0,
        false,
        0.001,
        true,
        0.80,
        0.40,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();

    let v_pay = try_price_rpa(&payer_rpa, &disc, &fwd, &credit, &model, &cfg).unwrap();
    let v_rec = try_price_rpa(&recv_rpa, &disc, &fwd, &credit, &model, &cfg).unwrap();

    // 1. Exact put-call parity on every monitoring midpoint: E[V+] - E[(-V)+] == E[V].
    for (idx, w) in v_pay.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        let mut fwd_payer = 0.0;
        for fw in fixed_dates.windows(2) {
            let tp = dc.year_fraction(as_of, fw[1], None, None);
            if tp > t_mid + 1e-12 {
                let alpha = dc.year_fraction(fw[0], fw[1], None, None);
                fwd_payer -= 1_000_000.0 * 0.038 * alpha * disc.discount_factor(tp);
            }
        }
        for flw in float_dates.windows(2) {
            let ts = dc.year_fraction(as_of, flw[0], None, None);
            let te = dc.year_fraction(as_of, flw[1], None, None);
            if te > t_mid + 1e-12 {
                let ratio = fwd.discount_factor(ts) / fwd.discount_factor(te);
                fwd_payer += 1_000_000.0 * (ratio - 1.0) * disc.discount_factor(te);
            }
        }
        assert!(
            ((v_pay.option_pvs[idx] - v_rec.option_pvs[idx]) - fwd_payer).abs() < 1e-8,
            "put-call parity mismatch at idx={idx}"
        );
    }

    // 2. Independent Hull-White 1F Monte Carlo cross-check (120,000 antithetic draws).
    let rng = PhiloxRng::new(0x5250_414D_4300_0001);
    let n_pairs = 60_000usize;
    let hw_b_f = |dt: f64| (1.0 - (-a * dt).exp()) / a;
    let mut mc_pay_prot = 0.0;
    let mut mc_rec_prot = 0.0;

    for (idx, w) in v_pay.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        let sig_x = sigma * ((1.0 - (-2.0 * a * t_mid).exp()) / (2.0 * a)).sqrt();
        let mut terms: Vec<(f64, f64, f64)> = Vec::new();
        for fw in fixed_dates.windows(2) {
            let tp = dc.year_fraction(as_of, fw[1], None, None);
            if tp > t_mid + 1e-12 {
                let alpha = dc.year_fraction(fw[0], fw[1], None, None);
                let c = -1_000_000.0 * 0.038 * alpha * disc.discount_factor(tp);
                terms.push((tp, c, hw_b_f(tp - t_mid) * sig_x));
            }
        }
        for flw in float_dates.windows(2) {
            let ts = dc.year_fraction(as_of, flw[0], None, None);
            let te = dc.year_fraction(as_of, flw[1], None, None);
            if te > t_mid + 1e-12 {
                let ratio = fwd.discount_factor(ts) / fwd.discount_factor(te);
                let df_e = disc.discount_factor(te);
                let ts_eff = ts.max(t_mid);
                terms.push((
                    ts_eff,
                    1_000_000.0 * ratio * df_e,
                    hw_b_f(ts_eff - t_mid) * sig_x,
                ));
                terms.push((te, -1_000_000.0 * df_e, hw_b_f(te - t_mid) * sig_x));
            }
        }
        let (mut sum_p, mut sum_r) = (0.0, 0.0);
        for k in 0..n_pairs {
            let z = rng.normal4(k as u64, idx as u32)[0];
            for sgn in [1.0, -1.0] {
                let zs = sgn * z;
                let v: f64 = terms
                    .iter()
                    .map(|&(_, c, s)| c * (-s * zs - 0.5 * s * s).exp())
                    .sum();
                sum_p += v.max(0.0);
                sum_r += (-v).max(0.0);
            }
        }
        let n_tot = (2 * n_pairs) as f64;
        let dp = credit.default_probability(w[0], w[1]);
        mc_pay_prot += 0.80 * 0.60 * dp * (sum_p / n_tot);
        mc_rec_prot += 0.80 * 0.60 * dp * (sum_r / n_tot);
    }

    assert!(
        (v_pay.protection_leg_npv - mc_pay_prot).abs() / v_pay.protection_leg_npv < 5e-3,
        "payer RPA Jamshidian={} vs MC={}",
        v_pay.protection_leg_npv,
        mc_pay_prot
    );
    assert!(
        (v_rec.protection_leg_npv - mc_rec_prot).abs() / v_rec.protection_leg_npv < 5e-3,
        "receiver RPA Jamshidian={} vs MC={}",
        v_rec.protection_leg_npv,
        mc_rec_prot
    );

    // 3. Accreting swap (multi-root non-monotone path) matches MC too!
    let mut acc_fixed = Vec::new();
    let mut acc_float = Vec::new();
    for (k, fw) in fixed_dates.windows(2).enumerate() {
        let n = 500_000.0 + 300_000.0 * k as f64;
        acc_fixed.push(RpaUnderlyingCashflow::FixedCoupon {
            accrual_start: fw[0],
            accrual_end: fw[1],
            payment_date: fw[1],
            notional: n,
            rate: 0.037,
            accrual_fraction: dc.year_fraction(fw[0], fw[1], None, None),
        });
    }
    for (k, flw) in float_dates.windows(2).enumerate() {
        let n = 500_000.0 + 300_000.0 * (k / 2) as f64;
        acc_float.push(RpaUnderlyingCashflow::FloatingCoupon {
            accrual_start: flw[0],
            accrual_end: flw[1],
            payment_date: flw[1],
            notional: n,
            gearing: 1.0,
            spread: 0.0,
            accrual_fraction: dc.year_fraction(flw[0], flw[1], None, None),
            known_fixing: None,
        });
    }
    let acc_rpa = RiskParticipationAgreement {
        underlying_legs: vec![
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: acc_fixed,
            },
            RpaUnderlyingLeg {
                is_payer: false,
                cashflows: acc_float,
            },
        ],
        protection_fee_coupons: payer_rpa.protection_fee_coupons.clone(),
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: 0.80,
        recovery_rate: 0.40,
        protection_start: as_of,
        protection_end: mat,
        settles_accrual: true,
        exercise: None,
        naked_option: false,
    };
    let v_acc = try_price_rpa(&acc_rpa, &disc, &fwd, &credit, &model, &cfg).unwrap();
    assert!(v_acc.protection_leg_npv > 0.0 && v_acc.npv.is_finite());
}

#[test]
fn rpa_dual_and_reverse_tape_ir_credit_greeks() {
    let as_of = date(2025, 3, 1);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 4);
    let float_dates = step_dates(as_of, 180, 8);
    let fee_dates = step_dates(as_of, 90, 16);
    let mat = *fixed_dates.last().unwrap();
    let cfg = RpaEngineConfig::default();

    let (r0, h0, sig0, rec0) = (0.035, 0.022, 0.011, 0.40);

    let price_generic = |r: Dual<4>, h: Dual<4>, sig: Dual<4>, rec: Dual<4>| {
        let rpa = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            Dual::from_value(1_000_000.0),
            Dual::from_value(0.037),
            Dual::zero(),
            true,
            Dual::from_value(0.0015),
            true,
            Dual::from_value(0.85),
            rec,
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        try_price_rpa_single_curve(
            &rpa,
            &FlatForwardCurve::new(as_of, r),
            &flat_credit(as_of, h),
            &RpaModel::HullWhite1F {
                mean_reversion: Dual::from_value(0.03),
                volatility: sig,
            },
            &cfg,
        )
        .unwrap()
    };

    let d_res = price_generic(
        Dual::variable(r0, 0),
        Dual::variable(h0, 1),
        Dual::variable(sig0, 2),
        Dual::variable(rec0, 3),
    );

    // Reverse-mode TapeVar<f64> gradient check.
    let guard = TapeScope::guard_with_capacity(65_536);
    let r_tv = TapeScope::with_active(|t| t.input(r0));
    let h_tv = TapeScope::with_active(|t| t.input(h0));
    let sig_tv = TapeScope::with_active(|t| t.input(sig0));
    let rec_tv = TapeScope::with_active(|t| t.input(rec0));
    let rpa_tv = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        TapeVar::from_f64(1_000_000.0),
        TapeVar::from_f64(0.037),
        TapeVar::zero(),
        true,
        TapeVar::from_f64(0.0015),
        true,
        TapeVar::from_f64(0.85),
        rec_tv,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    let tv_res = try_price_rpa_single_curve(
        &rpa_tv,
        &FlatForwardCurve::new(as_of, r_tv),
        &flat_credit(as_of, h_tv),
        &RpaModel::HullWhite1F {
            mean_reversion: TapeVar::from_f64(0.03),
            volatility: sig_tv,
        },
        &cfg,
    )
    .unwrap();
    let grad = TapeScope::gradient_from(tv_res.npv);
    let rev_g = [
        grad.gradient(r_tv),
        grad.gradient(h_tv),
        grad.gradient(sig_tv),
        grad.gradient(rec_tv),
    ];
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // Finite-difference cross-check.
    let price_f64 = |r: f64, h: f64, sig: f64, rec: f64| {
        let rpa = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            1_000_000.0,
            0.037,
            0.0,
            true,
            0.0015,
            true,
            0.85,
            rec,
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        try_price_rpa_single_curve(
            &rpa,
            &FlatForwardCurve::new(as_of, r),
            &flat_credit(as_of, h),
            &RpaModel::HullWhite1F {
                mean_reversion: 0.03,
                volatility: sig,
            },
            &cfg,
        )
        .unwrap()
        .npv
    };
    let eps = 1e-6;
    let fd_g = [
        (price_f64(r0 + eps, h0, sig0, rec0) - price_f64(r0 - eps, h0, sig0, rec0)) / (2.0 * eps),
        (price_f64(r0, h0 + eps, sig0, rec0) - price_f64(r0, h0 - eps, sig0, rec0)) / (2.0 * eps),
        (price_f64(r0, h0, sig0 + eps, rec0) - price_f64(r0, h0, sig0 - eps, rec0)) / (2.0 * eps),
        (price_f64(r0, h0, sig0, rec0 + eps) - price_f64(r0, h0, sig0, rec0 - eps)) / (2.0 * eps),
    ];

    for i in 0..4 {
        assert!(
            (d_res.npv.d[i] - rev_g[i]).abs() < 1e-8 * d_res.npv.d[i].abs().max(1.0),
            "lane {i}: Dual={} vs TapeVar={}",
            d_res.npv.d[i],
            rev_g[i]
        );
        assert!(
            (d_res.npv.d[i] - fd_g[i]).abs() < 1e-5 * fd_g[i].abs().max(1.0),
            "lane {i}: Dual={} vs FD={}",
            d_res.npv.d[i],
            fd_g[i]
        );
    }
}

#[test]
fn rpa_ore_naked_option_and_callable_swap_semantics() {
    let as_of = date(2025, 1, 10);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 5);
    let float_dates = step_dates(as_of, 180, 10);
    let fee_dates = step_dates(as_of, 180, 10);
    let mat = *fixed_dates.last().unwrap();
    let ex_date = fixed_dates[2]; // 2Y European exercise into 3Y tail swap

    let disc = FlatForwardCurve::new(as_of, 0.035);
    let credit = flat_credit(as_of, 0.025);
    let model = RpaModel::HullWhite1F {
        mean_reversion: 0.03,
        volatility: 0.012,
    };
    let cfg = RpaEngineConfig::default();

    let base_rpa = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.035,
        0.0,
        true,
        0.001,
        true,
        0.75,
        0.40,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();

    // 1. Long naked swaption (`naked_option == true`, `is_long == true`):
    //    - Exposure before T_ex is constant = V_swpt(0), zero after T_ex;
    //    - Protection leg STILL weights by omega * (1 - R) * (1 - S(T_ex))!
    let mut long_naked = base_rpa.clone();
    long_naked.naked_option = true;
    long_naked.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: true,
        rebate: 0.0,
    });
    let v_long = try_price_rpa_single_curve(&long_naked, &disc, &credit, &model, &cfg).unwrap();
    let t_ex = dc.year_fraction(as_of, ex_date, None, None);
    let v_swpt_0 = v_long.option_pvs[0];
    assert!(v_swpt_0 > 0.0);
    for (idx, w) in v_long.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        if t_mid < t_ex {
            assert!((v_long.option_pvs[idx] - v_swpt_0).abs() < 1e-10);
        } else {
            assert_eq!(v_long.option_pvs[idx], 0.0);
        }
    }
    let expected_prot = 0.75 * (1.0 - 0.40) * (1.0 - credit.survival_probability(t_ex)) * v_swpt_0;
    assert!((v_long.protection_leg_npv - expected_prot).abs() < 1e-8);

    // 2. Short naked swaption -> zero positive exposure.
    let mut short_naked = long_naked.clone();
    short_naked.exercise.as_mut().unwrap().is_long = false;
    let v_short = try_price_rpa_single_curve(&short_naked, &disc, &credit, &model, &cfg).unwrap();
    assert_eq!(v_short.protection_leg_npv, 0.0);

    // 3. naked_option == true with no exercise -> zero protection leg (ORE lines 813-820).
    let mut empty_naked = base_rpa.clone();
    empty_naked.naked_option = true;
    empty_naked.exercise = None;
    let v_empty = try_price_rpa_single_curve(&empty_naked, &disc, &credit, &model, &cfg).unwrap();
    assert_eq!(v_empty.protection_leg_npv, 0.0);

    // 4. Callable swap (`naked_option == false`): long option to cancel increases protection vs short.
    let mut long_call = base_rpa.clone();
    long_call.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: true,
        rebate: 0.0,
    });
    let mut short_call = base_rpa;
    short_call.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: false,
        rebate: 0.0,
    });
    let v_lc = try_price_rpa_single_curve(&long_call, &disc, &credit, &model, &cfg).unwrap();
    let v_sc = try_price_rpa_single_curve(&short_call, &disc, &credit, &model, &cfg).unwrap();
    assert!(v_lc.protection_leg_npv > v_sc.protection_leg_npv);
}

#[test]
fn treasury_lock_rpa_zero_vol_mc_and_ad_greeks() {
    let as_of = date(2025, 2, 1);
    let term_date = date(2026, 2, 1);
    let pay_date = date(2026, 2, 3);
    let fee_dates = step_dates(as_of, 90, 4);
    let dc = DayCounter::Act365Fixed;

    let disc = FlatForwardCurve::new(as_of, 0.04);
    let tsy = FlatForwardCurve::new(as_of, 0.042);
    let credit = flat_credit(as_of, 0.02);

    // Receiver T-Lock (payer = false): receives (reference_rate - bond_yield) * DV01 * notional.
    // With reference_rate 0.050 > ~0.0425 forward yield, it is ITM.
    let tlock = TreasuryLockRpa::from_semiannual_treasury(
        1_000_000.0,
        0.045,
        10,
        false,
        0.050,
        term_date,
        pay_date,
        &fee_dates,
        0.0010,
        true,
        0.80,
        0.40,
        as_of,
        pay_date,
        true,
        dc.clone(),
    )
    .unwrap();

    // 1. Zero-vol parity between Hull-White 1F and Bachelier Normal.
    let hw0 = try_price_treasury_lock_rpa(
        &tlock,
        &disc,
        &tsy,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.0,
        },
        4,
        dc.clone(),
    )
    .unwrap();
    let bach0 = try_price_treasury_lock_rpa(
        &tlock,
        &disc,
        &tsy,
        &credit,
        &RpaModel::BachelierNormal { normal_vol: 0.0 },
        4,
        dc.clone(),
    )
    .unwrap();
    assert!((hw0.protection_leg_npv - bach0.protection_leg_npv).abs() < 1e-9);
    assert!(hw0.protection_leg_npv > 0.0);

    // Fair fee rate zeroes NPV.
    let mut tlock_par = tlock.clone();
    let fair = hw0.fair_fee_rate.expect("fair fee rate");
    for c in &mut tlock_par.protection_fee_coupons {
        c.fee_rate = fair;
    }
    let val_par = try_price_treasury_lock_rpa(
        &tlock_par,
        &disc,
        &tsy,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.0,
        },
        4,
        dc.clone(),
    )
    .unwrap();
    assert!(val_par.npv.abs() < 1e-8);

    // 2. Hull-White 1F positive volatility + Dual Greeks (including zero mean-reversion a == 0).
    let (r0, h0, a0, sig0) = (0.04, 0.02, 0.0, 0.010);
    let eval_tlock_dual = |r: Dual<4>, h: Dual<4>, a: Dual<4>, sig: Dual<4>| {
        let tl = TreasuryLockRpa::from_semiannual_treasury(
            Dual::from_value(1_000_000.0),
            Dual::from_value(0.045),
            10,
            true, // payer T-Lock near ATM
            Dual::from_value(0.0425),
            term_date,
            pay_date,
            &fee_dates,
            Dual::from_value(0.0010),
            true,
            Dual::from_value(0.80),
            Dual::from_value(0.40),
            as_of,
            pay_date,
            true,
            dc.clone(),
        )
        .unwrap();
        try_price_treasury_lock_rpa(
            &tl,
            &FlatForwardCurve::new(as_of, r),
            &FlatForwardCurve::new(as_of, r + Dual::from_value(0.002)),
            &flat_credit(as_of, h),
            &RpaModel::HullWhite1F {
                mean_reversion: a,
                volatility: sig,
            },
            4,
            dc.clone(),
        )
        .unwrap()
    };
    let d_tl = eval_tlock_dual(
        Dual::variable(r0, 0),
        Dual::variable(h0, 1),
        Dual::variable(a0, 2),
        Dual::variable(sig0, 3),
    );
    assert!(d_tl.npv.all_lanes_finite());
    assert!(d_tl.protection_leg_npv.val() > 0.0);

    let eval_tlock_f64 = |r: f64, h: f64, a: f64, sig: f64| {
        let tl = TreasuryLockRpa::from_semiannual_treasury(
            1_000_000.0,
            0.045,
            10,
            true,
            0.0425,
            term_date,
            pay_date,
            &fee_dates,
            0.0010,
            true,
            0.80,
            0.40,
            as_of,
            pay_date,
            true,
            dc.clone(),
        )
        .unwrap();
        try_price_treasury_lock_rpa(
            &tl,
            &FlatForwardCurve::new(as_of, r),
            &FlatForwardCurve::new(as_of, r + 0.002),
            &flat_credit(as_of, h),
            &RpaModel::HullWhite1F {
                mean_reversion: a,
                volatility: sig,
            },
            4,
            dc.clone(),
        )
        .unwrap()
        .npv
    };
    let eps = 1e-6;
    let fds = [
        (eval_tlock_f64(r0 + eps, h0, a0, sig0) - eval_tlock_f64(r0 - eps, h0, a0, sig0))
            / (2.0 * eps),
        (eval_tlock_f64(r0, h0 + eps, a0, sig0) - eval_tlock_f64(r0, h0 - eps, a0, sig0))
            / (2.0 * eps),
        (eval_tlock_f64(r0, h0, a0 + eps, sig0) - eval_tlock_f64(r0, h0, a0 - eps, sig0))
            / (2.0 * eps),
        (eval_tlock_f64(r0, h0, a0, sig0 + eps) - eval_tlock_f64(r0, h0, a0, sig0 - eps))
            / (2.0 * eps),
    ];
    for i in 0..4 {
        assert!(
            (d_tl.npv.d[i] - fds[i]).abs() < 1e-4 * fds[i].abs().max(1.0),
            "T-Lock lane {i}: Dual={} vs FD={}",
            d_tl.npv.d[i],
            fds[i]
        );
    }
}

// ============================================================================
// 2. CreditLinkedSwap Tests (Exact Vanilla CDS Parity & Multi-Leg Features)
// ============================================================================

#[test]
fn cls_exact_parity_against_vanilla_cds_midpoint_and_greeks() {
    let as_of = date(2025, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let coupon_dc = DayCounter::Act360;
    let cal = BitsetCalendar::null_calendar();

    // Even-day (90-day) quarterly schedule so integer midpoint == continuous midpoint to 0 ULP.
    let sched_dates = step_dates(as_of, 90, 20);
    let schedule = ScheduleBuilder::new(
        as_of,
        *sched_dates.last().unwrap(),
        Period::Days(90),
        std::sync::Arc::new(cal.clone()),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    assert_eq!(schedule.dates(), sched_dates.as_slice());

    let dated_cds = DatedCds::try_new_with_day_count(
        &schedule,
        &cal,
        BusinessDayConvention::Unadjusted,
        as_of,
        as_of,
        as_of,
        false, // includes_last_day = false
        false, // rebates_accrual = false
        coupon_dc.clone(),
    )
    .expect("valid dated CDS");

    // Non-flat discount curve + piecewise hazard curve with Dual<2> IR & Credit sensitivities.
    let r_d = Dual::<2>::variable(0.037, 0);
    let h_d = Dual::<2>::variable(0.018, 1);
    let disc = DiscountCurve::new(
        as_of,
        vec![1.0, 3.0, 6.0],
        vec![(-r_d * 1.0).exp(), (-r_d * 3.05).exp(), (-r_d * 6.2).exp()],
    );
    let credit = SurvivalProbabilityCurve::try_new(
        as_of,
        vec![1.0, 3.0, 6.0],
        vec![h_d, h_d * 1.25, h_d * 1.5],
    )
    .unwrap();

    let notional = 5_000_000.0;
    let spread = Dual::from_value(0.0125);
    let recovery = Dual::from_value(0.40);
    let engine = MidPointCdsEngine::new();

    for (side, buyer, settles_accrual, pays_at_default, pay_time, steps) in [
        (
            ProtectionSide::Buyer,
            true,
            true,
            true,
            ProtectionPaymentTime::AtDefault,
            0usize,
        ),
        (
            ProtectionSide::Seller,
            false,
            false,
            true,
            ProtectionPaymentTime::AtDefault,
            0usize,
        ),
        (
            ProtectionSide::Buyer,
            true,
            false,
            false,
            ProtectionPaymentTime::AtPeriodEnd,
            24usize,
        ),
    ] {
        let cds_spec = DatedCdsPricingSpec::standard(as_of, side, notional, spread, recovery)
            .with_accrual_settlement(settles_accrual)
            .with_payment_timing(pays_at_default);
        let cds_res = engine
            .price(&dated_cds, &cds_spec, &disc, &dc, &credit, &dc)
            .expect("CDS price");

        let cls = CreditLinkedSwap::from_vanilla_cds_schedule(
            &sched_dates,
            Dual::from_value(notional),
            spread,
            recovery,
            buyer,
            settles_accrual,
            pay_time,
            coupon_dc.clone(),
        )
        .unwrap();
        let cls_res =
            try_price_credit_linked_swap(&cls, &disc, &credit, recovery, steps, dc.clone())
                .unwrap();

        let _ = buyer;
        let tol = 1e-12 * notional;
        assert!(
            (cls_res.npv.val() - cds_res.npv.val()).abs() < tol,
            "CLS vs CDS NPV mismatch: {} vs {}",
            cls_res.npv.val(),
            cds_res.npv.val()
        );
        assert!(
            ((cls_res.npv.val() - cds_res.npv.val()) / notional).abs() < 1e-12,
            "per-unit CLS vs CDS NPV mismatch: {}",
            (cls_res.npv.val() - cds_res.npv.val()).abs() / notional
        );
        assert!((cls_res.npv_default_payments.val() - cds_res.default_leg_npv.val()).abs() < tol);
        assert!((cls_res.npv_contingent.val() - cds_res.scheduled_premium_npv.val()).abs() < tol);
        assert!(
            (cls_res.npv_contingent_accruals.val() - cds_res.accrual_on_default_npv.val()).abs()
                < tol
        );
        // Exact AD sensitivity parity for BOTH IR rate and hazard rate!
        for lane in 0..2 {
            assert!(
                (cls_res.npv.d[lane] - cds_res.npv.d[lane]).abs()
                    < 1e-12 * cds_res.npv.d[lane].abs().max(1.0),
                "AD lane {lane} mismatch: CLS={} vs CDS={}",
                cls_res.npv.d[lane],
                cds_res.npv.d[lane]
            );
        }
    }
}

#[test]
fn cls_all_four_leg_types_payment_timings_and_zero_hazard() {
    let as_of = date(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let dates = step_dates(as_of, 180, 6);

    let r_d = Dual::<3>::variable(0.05, 0);
    let h_d = Dual::<3>::variable(0.03, 1);
    let rec_d = Dual::<3>::variable(0.35, 2);
    let disc = FlatForwardCurve::new(as_of, r_d);
    let credit = flat_credit(as_of, h_d);

    let make_cfs = |amt: Dual<3>| -> Vec<ClsCashflow<Dual<3>>> {
        dates
            .windows(2)
            .map(|w| ClsCashflow {
                payment_date: w[1],
                amount: amt,
                accrual_period: Some((w[0], w[1], dc.clone())),
            })
            .collect()
    };

    // 1. Independent leg has zero hazard sensitivity and zero recovery sensitivity.
    let ind_cls = CreditLinkedSwap {
        legs: vec![ClsLeg {
            leg_type: ClsLegType::IndependentPayments,
            is_payer: false,
            cashflows: make_cfs(Dual::from_value(10_000.0)),
        }],
        settles_accrual: false,
        fixed_recovery_rate: Some(rec_d),
        default_payment_time: ProtectionPaymentTime::AtDefault,
    };
    let ind_val =
        try_price_credit_linked_swap(&ind_cls, &disc, &credit, rec_d, 12, dc.clone()).unwrap();
    assert_eq!(ind_val.npv.d[1], 0.0);
    assert_eq!(ind_val.npv.d[2], 0.0);
    assert!((ind_val.npv.val() - ind_val.npv_independent.val()).abs() < 1e-14);

    // 2. DefaultPayments(N) + RecoveryPayments(N) = digital default leg independent of R!
    let dig_cls = CreditLinkedSwap {
        legs: vec![
            ClsLeg {
                leg_type: ClsLegType::DefaultPayments,
                is_payer: false,
                cashflows: make_cfs(Dual::from_value(1_000_000.0)),
            },
            ClsLeg {
                leg_type: ClsLegType::RecoveryPayments,
                is_payer: false,
                cashflows: make_cfs(Dual::from_value(1_000_000.0)),
            },
        ],
        settles_accrual: false,
        fixed_recovery_rate: Some(rec_d),
        default_payment_time: ProtectionPaymentTime::AtDefault,
    };
    let v_at_def =
        try_price_credit_linked_swap(&dig_cls, &disc, &credit, rec_d, 24, dc.clone()).unwrap();
    assert!(
        v_at_def.npv.d[2].abs() < 1e-10,
        "digital default leg should have zero d/dR, got {}",
        v_at_def.npv.d[2]
    );

    // 3. Payment timing ordering under positive rates: AtDefault > AtPeriodEnd > AtMaturity.
    let mut pe_cls = dig_cls.clone();
    pe_cls.default_payment_time = ProtectionPaymentTime::AtPeriodEnd;
    let mut mat_cls = dig_cls;
    mat_cls.default_payment_time = ProtectionPaymentTime::AtMaturity;
    let v_pe =
        try_price_credit_linked_swap(&pe_cls, &disc, &credit, rec_d, 24, dc.clone()).unwrap();
    let v_mat =
        try_price_credit_linked_swap(&mat_cls, &disc, &credit, rec_d, 24, dc.clone()).unwrap();
    assert!(v_at_def.npv.val() > v_pe.npv.val());
    assert!(v_pe.npv.val() > v_mat.npv.val());

    // 4. Zero hazard limit preserves finite AD lanes.
    let h0 = Dual::<1>::variable(0.0, 0);
    let cls_h0 = CreditLinkedSwap::from_vanilla_cds_schedule(
        &dates,
        Dual::from_value(1_000_000.0),
        Dual::from_value(0.01),
        Dual::from_value(0.4),
        true,
        true,
        ProtectionPaymentTime::AtDefault,
        dc.clone(),
    )
    .unwrap();
    let val_h0 = try_price_credit_linked_swap(
        &cls_h0,
        &FlatForwardCurve::new(as_of, Dual::from_value(0.04)),
        &flat_credit(as_of, h0),
        Dual::from_value(0.4),
        12,
        dc,
    )
    .unwrap();
    assert_eq!(val_h0.npv_default_payments.val(), 0.0);
    assert!(val_h0.npv.all_lanes_finite());
    assert!(val_h0.npv_default_payments.d[0] > 0.0);
}

// ============================================================================
// 3. Collateralized Bond Obligation (`DatedCboSpec`) Waterfall MC Tests
// ============================================================================

fn build_test_cbo<T: Real>(
    as_of: Date,
    senior_oc: Option<T>,
    senior_ic: Option<T>,
    hazard_scale: T,
    recovery: T,
    senior_fee: T,
) -> DatedCboSpec<T> {
    let dc = DayCounter::Act365Fixed;
    let pay_dates = step_dates(as_of, 180, 10)[1..].to_vec(); // 10 semiannual dates (~5Y)
    let mut bonds = Vec::with_capacity(20);
    for i in 0..20 {
        let h_mult = 0.015 + 0.002 * (i as f64);
        let rec_adj = (recovery + T::from_f64(((i % 3) as f64 - 1.0) * 0.05))
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let beta = 0.35 + 0.01 * (i % 5) as f64;
        let cpn = 0.075 + 0.002 * (i % 4) as f64;
        bonds.push(
            CboCollateralBond::from_schedule(
                T::from_f64(5.0), // 20 * 5 = 100 total collateral face
                T::from_f64(cpn),
                hazard_scale * h_mult,
                rec_adj,
                T::from_f64(beta),
                as_of,
                pay_dates.clone(),
                dc.clone(),
            )
            .unwrap(),
        );
    }
    DatedCboSpec {
        as_of,
        payment_dates: pay_dates,
        day_counter: dc,
        collateral_bonds: bonds,
        tranches: vec![
            CboTrancheSpec {
                name: "Senior".into(),
                face_amount: T::from_f64(70.0),
                coupon_rate: T::from_f64(0.042),
                oc_ratio: senior_oc,
                ic_ratio: senior_ic,
            },
            CboTrancheSpec {
                name: "Mezzanine".into(),
                face_amount: T::from_f64(20.0),
                coupon_rate: T::from_f64(0.070),
                oc_ratio: None,
                ic_ratio: None,
            },
            CboTrancheSpec {
                name: "Equity".into(),
                face_amount: T::from_f64(10.0),
                coupon_rate: T::zero(),
                oc_ratio: None,
                ic_ratio: None,
            },
        ],
        senior_fee_rate: senior_fee,
        subordinated_fee_rate: T::from_f64(0.0020),
        equity_kicker: T::from_f64(0.10),
    }
}

#[test]
fn cbo_waterfall_exact_conservation_zero_hazard_par_and_reproducibility() {
    let as_of = date(2025, 1, 15);
    let disc = FlatForwardCurve::new(as_of, 0.035);
    let cfg = CboMcConfig {
        num_paths: 2_048,
        seed: 0xC80_0000_0042,
        antithetic: true,
    };

    let spec = build_test_cbo(as_of, Some(1.30), Some(1.40), 1.0, 0.40, 0.0035);
    let r1 = try_price_cbo_waterfall_mc(&spec, &disc, &cfg).unwrap();
    let r2 = try_price_cbo_waterfall_mc(&spec, &disc, &cfg).unwrap();

    // 1. Deterministic Philox reproducibility.
    assert_eq!(r1.collateral_pool_pv, r2.collateral_pool_pv);
    assert_eq!(r1.tranches[0].pv, r2.tranches[0].pv);

    // 2. Exact total-cashflow conservation: sum(TranchePVs) + FeePV == CollateralPoolPV (< 1e-10).
    let tr_sum: f64 = r1.tranches.iter().map(|t| t.pv).sum();
    assert!(
        r1.conservation_error < 1e-10,
        "conservation error = {}",
        r1.conservation_error
    );
    assert!((tr_sum + r1.total_fee_pv - r1.collateral_pool_pv).abs() < 1e-10);
    assert!(r1.expected_pool_loss > 0.0);

    // 3. Seniority monotonicity: Senior expected loss rate < Mezzanine expected loss rate
    //    and Senior fair spread < Mezzanine fair spread.
    assert!(r1.tranches[0].expected_loss_rate < r1.tranches[1].expected_loss_rate);
    assert!(
        r1.tranches[0].fair_spread.unwrap() < r1.tranches[1].fair_spread.unwrap(),
        "Senior fair spread {:?} vs Mezz {:?}",
        r1.tranches[0].fair_spread,
        r1.tranches[1].fair_spread
    );

    // 4. Zero-hazard limit: zero pool/tranche loss, zero fair spread for debt tranches, exact conservation.
    let spec_rf = build_test_cbo(as_of, Some(1.25), None, 0.0, 0.40, 0.0);
    let r_rf = try_price_cbo_waterfall_mc(&spec_rf, &disc, &cfg).unwrap();
    assert_eq!(r_rf.expected_pool_loss, 0.0);
    assert_eq!(r_rf.tranches[0].expected_principal_loss, 0.0);
    assert_eq!(r_rf.tranches[1].expected_principal_loss, 0.0);
    assert!(r_rf.tranches[0].fair_spread.unwrap().abs() < 1e-12);
    assert!(r_rf.tranches[1].fair_spread.unwrap().abs() < 1e-12);
    assert!(
        r_rf.conservation_error < 1e-10,
        "zero-hazard conservation_error = {}",
        r_rf.conservation_error
    );
}

#[test]
fn cbo_oc_ic_diversion_monotonicity_and_crn_ad() {
    let as_of = date(2025, 1, 15);
    let disc = FlatForwardCurve::new(as_of, 0.04);
    let cfg = CboMcConfig {
        num_paths: 2_048,
        seed: 0xC80_0000_0099,
        antithetic: true,
    };

    // High-stress pool (hazard_scale = 3.0) so OC diversion materially protects Senior principal.
    let spec_none = build_test_cbo(as_of, None, None, 3.0, 0.35, 0.0025);
    let spec_mid = build_test_cbo(as_of, Some(1.25), None, 3.0, 0.35, 0.0025);
    let spec_tight = build_test_cbo(as_of, Some(1.42), None, 3.0, 0.35, 0.0025);

    let r_none = try_price_cbo_waterfall_mc(&spec_none, &disc, &cfg).unwrap();
    let r_mid = try_price_cbo_waterfall_mc(&spec_mid, &disc, &cfg).unwrap();
    let r_tight = try_price_cbo_waterfall_mc(&spec_tight, &disc, &cfg).unwrap();

    // Collateral pool PV is invariant to liability waterfall OC triggers (exact CRN).
    assert!((r_none.collateral_pool_pv - r_mid.collateral_pool_pv).abs() < 1e-12);
    assert!((r_none.collateral_pool_pv - r_tight.collateral_pool_pv).abs() < 1e-12);

    // Tightening Senior OC strictly increases breach frequency & diverted PV,
    // strictly reduces Senior expected principal loss, increases Senior PV, and reduces Equity PV.
    assert!(r_none.oc_breach_frequency == 0.0);
    assert!(r_mid.oc_breach_frequency > 0.0);
    assert!(r_tight.oc_breach_frequency > r_mid.oc_breach_frequency);

    assert!(r_mid.tranches[0].oc_ic_diversion_received_pv > 0.0);
    assert!(
        r_tight.tranches[0].oc_ic_diversion_received_pv
            > r_mid.tranches[0].oc_ic_diversion_received_pv
    );
    assert!(
        r_tight.tranches[0].expected_principal_loss < r_mid.tranches[0].expected_principal_loss
    );
    assert!(r_mid.tranches[0].expected_principal_loss < r_none.tranches[0].expected_principal_loss);
    assert!(r_tight.tranches[0].pv > r_mid.tranches[0].pv);
    assert!(r_mid.tranches[0].pv > r_none.tranches[0].pv);
    assert!(r_tight.tranches[2].pv < r_mid.tranches[2].pv);
    assert!(r_mid.tranches[2].pv < r_none.tranches[2].pv);
    assert!(r_none.conservation_error < 1e-10);
    assert!(r_mid.conservation_error < 1e-10);
    assert!(r_tight.conservation_error < 1e-10);

    // IC trigger test (`oc_ratio = None`, `ic_ratio = Some(2.2)`): redirects excess interest to Senior.
    let spec_ic = build_test_cbo(as_of, None, Some(2.20), 3.0, 0.35, 0.0025);
    let r_ic = try_price_cbo_waterfall_mc(&spec_ic, &disc, &cfg).unwrap();
    assert!(r_ic.ic_breach_frequency > 0.0);
    assert!(r_ic.tranches[0].oc_ic_diversion_received_pv > 0.0);
    assert!(r_ic.tranches[0].expected_principal_loss < r_none.tranches[0].expected_principal_loss);
    assert!(r_ic.conservation_error < 1e-10);

    // CRN AD sensitivities (`Dual<3>`: [ir_rate, recovery, senior_fee]) match CRN central FD!
    let cfg_ad = CboMcConfig {
        num_paths: 512,
        seed: 0xC80_AD00_0001,
        antithetic: true,
    };
    let (r0, rec0, fee0) = (0.04, 0.35, 0.003);
    let spec_d = build_test_cbo(
        as_of,
        Some(Dual::<3>::from_value(1.30)),
        None,
        Dual::<3>::from_value(2.0),
        Dual::<3>::variable(rec0, 1),
        Dual::<3>::variable(fee0, 2),
    );
    let disc_d = FlatForwardCurve::new(as_of, Dual::<3>::variable(r0, 0));
    let res_d = try_price_cbo_waterfall_mc(&spec_d, &disc_d, &cfg_ad).unwrap();
    assert!(res_d.collateral_pool_pv.all_lanes_finite());
    assert!(res_d.tranches[0].pv.all_lanes_finite());

    let run_f = |r: f64, rec: f64, fee: f64| {
        let s = build_test_cbo(as_of, Some(1.30), None, 2.0, rec, fee);
        try_price_cbo_waterfall_mc(&s, &FlatForwardCurve::new(as_of, r), &cfg_ad).unwrap()
    };
    let eps = 1e-6;
    let fd_pool_r = (run_f(r0 + eps, rec0, fee0).collateral_pool_pv
        - run_f(r0 - eps, rec0, fee0).collateral_pool_pv)
        / (2.0 * eps);
    let fd_pool_rec = (run_f(r0, rec0 + eps, fee0).collateral_pool_pv
        - run_f(r0, rec0 - eps, fee0).collateral_pool_pv)
        / (2.0 * eps);
    let fd_sr_fee = (run_f(r0, rec0, fee0 + eps).senior_fee_pv
        - run_f(r0, rec0, fee0 - eps).senior_fee_pv)
        / (2.0 * eps);

    assert!(
        (res_d.collateral_pool_pv.d[0] - fd_pool_r).abs() < 1e-5 * fd_pool_r.abs().max(1.0),
        "CBO dPool/dr Dual={} vs FD={}",
        res_d.collateral_pool_pv.d[0],
        fd_pool_r
    );
    assert!(
        (res_d.collateral_pool_pv.d[1] - fd_pool_rec).abs() < 1e-5 * fd_pool_rec.abs().max(1.0),
        "CBO dPool/dRec Dual={} vs FD={}",
        res_d.collateral_pool_pv.d[1],
        fd_pool_rec
    );
    assert!(
        (res_d.senior_fee_pv.d[2] - fd_sr_fee).abs() < 1e-5 * fd_sr_fee.abs().max(1.0),
        "CBO dSrFee/dfee Dual={} vs FD={}",
        res_d.senior_fee_pv.d[2],
        fd_sr_fee
    );
    // Conservation also holds across all derivative lanes!
    assert!(res_d.conservation_error.val() < 1e-10);
}

// ============================================================================
// 4. ArenaTape Rollback-on-Error Safety Across All Structured Credit Engines
// ============================================================================

#[test]
fn arena_tape_rollback_on_error_all_structured_credit_engines() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let dates = step_dates(as_of, 180, 4);
    let mat = *dates.last().unwrap();

    let guard = TapeScope::guard_with_capacity(16_384);
    let r_tv = TapeScope::with_active(|t| t.input(0.04));
    let h_tv = TapeScope::with_active(|t| t.input(0.02));
    let sentinel = r_tv * r_tv + h_tv;
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    assert!(ops_before > 0);

    let disc = FlatForwardCurve::new(as_of, r_tv);
    let credit = flat_credit(as_of, h_tv);

    // 1. try_price_rpa mid-execution failure: first fee coupon records AD ops, second coupon is NaN!
    let mut bad_rpa = RiskParticipationAgreement::vanilla_swap(
        &dates,
        &dates,
        &dates,
        TapeVar::from_f64(1_000_000.0),
        TapeVar::from_f64(0.04),
        TapeVar::zero(),
        true,
        TapeVar::from_f64(0.001),
        true,
        TapeVar::from_f64(0.8),
        TapeVar::from_f64(0.4),
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    bad_rpa.protection_fee_coupons.push(RpaFeeCoupon {
        accrual_start: dates[1],
        accrual_end: dates[2],
        payment_date: dates[2],
        notional: TapeVar::from_f64(f64::NAN),
        fee_rate: TapeVar::from_f64(0.001),
        day_counter: dc.clone(),
    });
    let err_rpa = try_price_rpa_single_curve(
        &bad_rpa,
        &disc,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: TapeVar::from_f64(0.03),
            volatility: TapeVar::from_f64(0.01),
        },
        &RpaEngineConfig::default(),
    );
    assert!(matches!(
        err_rpa,
        Err(StructuredCreditError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 2. try_price_treasury_lock_rpa mid-execution failure: invalid 2nd fee coupon after 1st records ops.
    let mut bad_tlock = TreasuryLockRpa::from_semiannual_treasury(
        TapeVar::from_f64(1_000_000.0),
        TapeVar::from_f64(0.04),
        5,
        true,
        TapeVar::from_f64(0.04),
        dates[2],
        dates[2],
        &dates[..=2],
        TapeVar::from_f64(0.001),
        true,
        TapeVar::from_f64(0.8),
        TapeVar::from_f64(0.4),
        as_of,
        dates[2],
        true,
        dc.clone(),
    )
    .unwrap();
    bad_tlock.protection_fee_coupons[1].fee_rate = TapeVar::from_f64(f64::INFINITY);
    let err_tl = try_price_treasury_lock_rpa(
        &bad_tlock,
        &disc,
        &disc,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: TapeVar::from_f64(0.03),
            volatility: TapeVar::from_f64(0.01),
        },
        4,
        dc.clone(),
    );
    assert!(matches!(
        err_tl,
        Err(StructuredCreditError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 3. try_price_credit_linked_swap mid-execution failure: Leg 0 records AD ops, Leg 1 has NaN amount!
    let bad_cls = CreditLinkedSwap {
        legs: vec![
            ClsLeg {
                leg_type: ClsLegType::ContingentPayments,
                is_payer: true,
                cashflows: vec![ClsCashflow {
                    payment_date: dates[1],
                    amount: TapeVar::from_f64(5_000.0),
                    accrual_period: Some((dates[0], dates[1], dc.clone())),
                }],
            },
            ClsLeg {
                leg_type: ClsLegType::DefaultPayments,
                is_payer: false,
                cashflows: vec![ClsCashflow {
                    payment_date: dates[2],
                    amount: TapeVar::from_f64(f64::NAN),
                    accrual_period: None,
                }],
            },
        ],
        settles_accrual: true,
        fixed_recovery_rate: Some(TapeVar::from_f64(0.4)),
        default_payment_time: ProtectionPaymentTime::AtDefault,
    };
    let err_cls = try_price_credit_linked_swap(
        &bad_cls,
        &disc,
        &credit,
        TapeVar::from_f64(0.4),
        12,
        dc.clone(),
    );
    assert!(matches!(
        err_cls,
        Err(StructuredCreditError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 4. try_price_cbo_waterfall_mc mid-execution failure: custom curve records valid AD ops
    //    at early dates (t < 3.0) and returns a negative discount factor at t >= 3.0.
    struct FailLateCurve<T: Real> {
        ref_date: Date,
        rate: T,
    }
    impl<T: Real> YieldTermStructure<T> for FailLateCurve<T> {
        fn reference_date(&self) -> Date {
            self.ref_date
        }
        fn discount_factor(&self, t: f64) -> T {
            if t >= 3.0 {
                T::from_f64(-0.1)
            } else {
                (-self.rate * t).exp()
            }
        }
        fn zero_rate(&self, _t: f64) -> T {
            self.rate
        }
        fn instantaneous_forward(&self, _t: f64) -> T {
            self.rate
        }
    }
    let mut bad_cbo = build_test_cbo(
        as_of,
        Some(TapeVar::from_f64(1.25)),
        None,
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(0.002),
    );
    bad_cbo.collateral_bonds.truncate(2);
    let bad_disc = FailLateCurve {
        ref_date: as_of,
        rate: r_tv,
    };
    let err_cbo = try_price_cbo_waterfall_mc(
        &bad_cbo,
        &bad_disc,
        &CboMcConfig {
            num_paths: 16,
            seed: 1,
            antithetic: false,
        },
    );
    assert!(matches!(
        err_cbo,
        Err(StructuredCreditError::NonFiniteValuation(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // Verify sentinel gradient on the active tape is completely uncorrupted after all rollbacks!
    let grad = TapeScope::gradient_from(sentinel);
    assert!((grad.gradient(r_tv) - 2.0 * 0.04).abs() < 1e-14);
    assert!((grad.gradient(h_tv) - 1.0).abs() < 1e-14);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn treasury_lock_dual2_gamma_and_bachelier_rebate_callable_guards() {
    let as_of = date(2025, 2, 1);
    let term_date = date(2026, 2, 1);
    let pay_date = date(2026, 2, 3);
    let fee_dates = step_dates(as_of, 90, 4);
    let dc = DayCounter::Act365Fixed;

    let price_tlock = |r_ref: f64| -> f64 {
        let disc = FlatForwardCurve::new(as_of, 0.04);
        let tsy = FlatForwardCurve::new(as_of, 0.042);
        let credit = flat_credit(as_of, 0.02);
        let tl = TreasuryLockRpa::from_semiannual_treasury(
            1_000_000.0,
            0.045,
            10,
            false,
            r_ref,
            term_date,
            pay_date,
            &fee_dates,
            0.0010,
            true,
            0.80,
            0.40,
            as_of,
            pay_date,
            true,
            dc.clone(),
        )
        .unwrap();
        try_price_treasury_lock_rpa(
            &tl,
            &disc,
            &tsy,
            &credit,
            &RpaModel::HullWhite1F {
                mean_reversion: 0.03,
                volatility: 0.01,
            },
            4,
            dc.clone(),
        )
        .unwrap()
        .protection_leg_npv
    };

    let r0 = 0.0425;
    let disc_d2 = FlatForwardCurve::new(as_of, Dual2::<1>::from_f64(0.04));
    let tsy_d2 = FlatForwardCurve::new(as_of, Dual2::<1>::from_f64(0.042));
    let credit_d2 = flat_credit(as_of, Dual2::<1>::from_f64(0.02));
    let tl_d2 = TreasuryLockRpa::from_semiannual_treasury(
        Dual2::<1>::from_f64(1_000_000.0),
        Dual2::<1>::from_f64(0.045),
        10,
        false,
        Dual2::<1>::variable(r0, 0),
        term_date,
        pay_date,
        &fee_dates,
        Dual2::<1>::from_f64(0.0010),
        true,
        Dual2::<1>::from_f64(0.80),
        Dual2::<1>::from_f64(0.40),
        as_of,
        pay_date,
        true,
        dc.clone(),
    )
    .unwrap();
    let res_d2 = try_price_treasury_lock_rpa(
        &tl_d2,
        &disc_d2,
        &tsy_d2,
        &credit_d2,
        &RpaModel::HullWhite1F {
            mean_reversion: Dual2::<1>::from_f64(0.03),
            volatility: Dual2::<1>::from_f64(0.01),
        },
        4,
        dc.clone(),
    )
    .unwrap();
    let h = 1e-4;
    let fd_gamma = (price_tlock(r0 + h) - 2.0 * price_tlock(r0) + price_tlock(r0 - h)) / (h * h);
    assert!(
        res_d2.protection_leg_npv.d2[0][0] > 0.0,
        "ATM T-Lock RPA Dual2 Gamma must be strictly positive"
    );
    assert!(
        (res_d2.protection_leg_npv.d2[0][0] - fd_gamma).abs() <= 1e-3 * fd_gamma.abs(),
        "Dual2 Gamma {} vs FD {}",
        res_d2.protection_leg_npv.d2[0][0],
        fd_gamma
    );

    // BachelierNormal discounts naked-option rebate by P(0, t_ex) and rejects callable (!naked_option).
    let fixed_dates = step_dates(as_of, 365, 5);
    let float_dates = step_dates(as_of, 182, 10);
    let disc = FlatForwardCurve::new(as_of, 0.05);
    let credit = flat_credit(as_of, 0.02);
    let mut rpa_naked = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.05,
        0.0,
        true,
        0.001,
        true,
        1.0,
        0.4,
        as_of,
        fixed_dates[4],
        true,
        dc.clone(),
    )
    .unwrap();
    rpa_naked.naked_option = true;
    rpa_naked.exercise = Some(RpaEuropeanExercise {
        exercise_date: fixed_dates[2],
        is_long: true,
        rebate: 25_000.0,
    });
    let cfg = RpaEngineConfig::default();
    let v_bach0 = try_price_rpa_single_curve(
        &rpa_naked,
        &disc,
        &credit,
        &RpaModel::BachelierNormal { normal_vol: 0.0 },
        &cfg,
    )
    .unwrap();
    let v_hw0 = try_price_rpa_single_curve(
        &rpa_naked,
        &disc,
        &credit,
        &RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.0,
        },
        &cfg,
    )
    .unwrap();
    assert!(
        (v_bach0.protection_leg_npv - v_hw0.protection_leg_npv).abs() < 1e-10,
        "zero-vol Bachelier vs HW naked rebate parity: {} vs {}",
        v_bach0.protection_leg_npv,
        v_hw0.protection_leg_npv
    );

    rpa_naked.naked_option = false;
    assert!(
        try_price_rpa_single_curve(
            &rpa_naked,
            &disc,
            &credit,
            &RpaModel::BachelierNormal { normal_vol: 0.005 },
            &cfg,
        )
        .is_err()
    );
}
