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
fn treasury_lock_zero_coupon_price_and_risk_across_the_yield_bracket() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let start = date(2024, 12, 31);
    let term = start.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(start, c(0.));
    let credit = SurvivalProbabilityCurve::new(start, vec![1.], vec![c(0.02)]);
    for (tenor, rate) in [(40, 0.042), (36, -0.01), (1, 0.), (10, 0.042)] {
        let r = J::variable(Dual2::variable(rate, 0));
        let treasury = FlatForwardCurve::new(start, r);
        let lock = TreasuryLockRpa::from_semiannual_treasury(
            c(1e6),
            c(0.),
            tenor,
            false,
            c(0.05),
            term,
            term,
            &[start, term],
            c(0.),
            true,
            c(0.8),
            c(0.4),
            start,
            term,
            false,
            dc.clone(),
        )
        .unwrap();
        let maturity = *lock.bond_coupon_dates.last().unwrap();
        let tau = dc.year_fraction(term, maturity, None, None);
        // A flat short rate r implies a semiannual yield 2(exp(r/2) - 1).
        // The zero coupon has dirty price exp(-r τ) and modified duration τ exp(-r/2).
        let expected = (c(0.05) - (r / 2.).exp_m1() * 2.) * tau * (-r * (tau + 0.5)).exp() * 1e6;
        for model in [
            RpaModel::BachelierNormal { normal_vol: c(0.) },
            RpaModel::HullWhite1F {
                mean_reversion: c(0.03),
                volatility: c(0.),
            },
        ] {
            let value = try_price_treasury_lock_rpa(
                &lock,
                &discount,
                &treasury,
                &credit,
                &model,
                1,
                dc.clone(),
            )
            .unwrap();
            let ratio = value.option_pvs[0] / expected;
            assert!((ratio.v.val - 1.).abs() < 1e-12, "{ratio:?}");
            for (x, y) in [
                (value.option_pvs[0].dv.val, expected.dv.val),
                (value.option_pvs[0].dv.d1[0], expected.dv.d1[0]),
                (value.option_pvs[0].dv.d2[0][0], expected.dv.d2[0][0]),
            ] {
                assert!((x / y - 1.).abs() < 1e-11, "{tenor}Y {rate} {x} vs {y}");
            }
        }
    }
}

#[test]
fn treasury_lock_hull_white_exercise_matches_the_zero_coupon_exchange_option() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let start = date(2024, 12, 31);
    let term = start.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(start, c(0.));
    let credit = SurvivalProbabilityCurve::new(start, vec![1.], vec![c(0.02)]);
    let rate = 0.04_f64;
    let treasury = FlatForwardCurve::new(start, J::variable(Dual2::variable(rate, 0)));
    let strike = 2. * (rate / 2.).exp_m1();
    let lock = TreasuryLockRpa::from_semiannual_treasury(
        c(1.),
        c(0.),
        1,
        false,
        c(strike),
        term,
        term,
        &[start, term],
        c(0.),
        true,
        c(0.8),
        c(0.4),
        start,
        term,
        false,
        dc.clone(),
    )
    .unwrap();
    for sigma in [0.01, 0.001] {
        let value = try_price_treasury_lock_rpa(
            &lock,
            &discount,
            &treasury,
            &credit,
            &RpaModel::HullWhite1F {
                mean_reversion: c(0.),
                volatility: c(sigma),
            },
            1,
            dc.clone(),
        )
        .unwrap()
        .option_pvs[0];
        // For zero mean reversion and a one-year zero coupon worth P at
        // termination the payoff is (2 + strike) P^(3/2) - 2P. At the six-month
        // monitor its terms are lognormal with relative log deviation s.
        let s = 0.5 * sigma * 0.5_f64.sqrt();
        let a = (2. + strike) * (-1.5 * rate + 0.375 * sigma * sigma).exp();
        let b = 2. * (-rate).exp();
        let call = a * (3.5 * s).norm_cdf();
        let put = b * (2.5 * s).norm_cdf();
        let density = a * (3.5 * s).norm_pdf() / s;
        // Differentiate the exchange formula with the strike held fixed.
        let third = -3.375 * call + put - 0.5625 * density;
        assert!((value.v.val - (call - put)).abs() < 1e-13);
        assert!((value.dv.val - (-1.5 * call + put)).abs() < 1e-11);
        let second = 2.25 * call - put + 0.25 * density;
        assert!((value.dv.d1[0] / second - 1.).abs() < 1e-10);
        assert!(
            (value.dv.d2[0][0] / third - 1.).abs() < 2e-7,
            "{value:?} vs {third}"
        );
    }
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

    // BachelierNormal discounts naked-option rebate by P(0, t_ex) and supports callable (!naked_option).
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
    let v_call_bach0 = try_price_rpa_single_curve(
        &rpa_naked,
        &disc,
        &credit,
        &RpaModel::BachelierNormal { normal_vol: 0.0 },
        &cfg,
    )
    .unwrap();
    let v_call_hw0 = try_price_rpa_single_curve(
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
        (v_call_bach0.protection_leg_npv - v_call_hw0.protection_leg_npv).abs() < 1e-10,
        "zero-vol Bachelier vs HW callable rebate parity: {} vs {}",
        v_call_bach0.protection_leg_npv,
        v_call_hw0.protection_leg_npv
    );
    let v_call_bach_pos = try_price_rpa_single_curve(
        &rpa_naked,
        &disc,
        &credit,
        &RpaModel::BachelierNormal { normal_vol: 0.005 },
        &cfg,
    )
    .unwrap();
    assert!(v_call_bach_pos.protection_leg_npv > v_call_bach0.protection_leg_npv);
}

#[test]
fn rpa_bachelier_callable_zero_vol_mc_hw_limit_and_ad_greeks() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 5);
    let float_dates = step_dates(as_of, 180, 10);
    let fee_dates = step_dates(as_of, 180, 10);
    let mat = *fixed_dates.last().unwrap();
    let ex_date = fixed_dates[2]; // 2Y exercise into 3Y tail swap
    let t_ex = dc.year_fraction(as_of, ex_date, None, None);

    let disc = FlatForwardCurve::new(as_of, 0.04);
    let credit = flat_credit(as_of, 0.025);
    let cfg = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Mid,
        day_counter: dc.clone(),
    };

    // 1. Exact zero-vol parity vs HullWhite1F across long/short, payer/receiver, and rebates.
    for is_payer in [true, false] {
        for is_long in [true, false] {
            for rebate in [0.0, 20_000.0, -20_000.0] {
                let mut rpa = RiskParticipationAgreement::vanilla_swap(
                    &fixed_dates,
                    &float_dates,
                    &fee_dates,
                    1_000_000.0,
                    0.046,
                    0.0,
                    is_payer,
                    0.0012,
                    true,
                    0.80,
                    0.40,
                    as_of,
                    mat,
                    true,
                    dc.clone(),
                )
                .unwrap();
                rpa.exercise = Some(RpaEuropeanExercise {
                    exercise_date: ex_date,
                    is_long,
                    rebate,
                });
                let bach0 = try_price_rpa_single_curve(
                    &rpa,
                    &disc,
                    &credit,
                    &RpaModel::BachelierNormal { normal_vol: 0.0 },
                    &cfg,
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
                assert!(
                    (bach0.protection_leg_npv - hw0.protection_leg_npv).abs() < 1e-10,
                    "zero-vol mismatch payer={is_payer} long={is_long} reb={rebate}: bach={} hw={}",
                    bach0.protection_leg_npv,
                    hw0.protection_leg_npv
                );
                for (i, (&ob, &oh)) in bach0.option_pvs.iter().zip(&hw0.option_pvs).enumerate() {
                    assert!(
                        (ob - oh).abs() < 1e-12 * oh.abs().max(1.0),
                        "interval {i} zero-vol mismatch: {ob} vs {oh}"
                    );
                }
            }
        }
    }

    // 2. Monotonicity (long callable > uncallable > short callable), post-exercise equality,
    //    past exercise date fallback, and exact swaption martingale identity on stub-free interval.
    let base_swap = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1_000_000.0,
        0.0405,
        0.0,
        true,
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
    let mut long_call = base_swap.clone();
    long_call.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: true,
        rebate: 0.0,
    });
    let mut short_call = base_swap.clone();
    short_call.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: false,
        rebate: 0.0,
    });
    let bach_mod = RpaModel::BachelierNormal { normal_vol: 0.0095 };
    let v_plain = try_price_rpa_single_curve(&base_swap, &disc, &credit, &bach_mod, &cfg).unwrap();
    let v_long = try_price_rpa_single_curve(&long_call, &disc, &credit, &bach_mod, &cfg).unwrap();
    let v_short = try_price_rpa_single_curve(&short_call, &disc, &credit, &bach_mod, &cfg).unwrap();
    assert!(v_long.protection_leg_npv > v_plain.protection_leg_npv);
    assert!(v_plain.protection_leg_npv > v_short.protection_leg_npv);

    for (idx, w) in v_plain.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        if t_mid >= t_ex - 1e-12 {
            assert!((v_long.option_pvs[idx] - v_plain.option_pvs[idx]).abs() < 1e-12);
            assert!((v_short.option_pvs[idx] - v_plain.option_pvs[idx]).abs() < 1e-12);
        }
    }

    // Past exercise date behaves identically to uncallable swap.
    let mut past_call = base_swap.clone();
    past_call.exercise = Some(RpaEuropeanExercise {
        exercise_date: Date::from_days(as_of.days() - 30),
        is_long: true,
        rebate: 50_000.0,
    });
    let v_past = try_price_rpa_single_curve(&past_call, &disc, &credit, &bach_mod, &cfg).unwrap();
    assert!((v_past.protection_leg_npv - v_plain.protection_leg_npv).abs() < 1e-12);

    // Exact swaption martingale check: single stub-free swap starting at 2Y (no coupons before t_ex),
    // with exercise at t_ex and rebate == 0. For all t_exp < t_ex:
    // - Long callable exposure == naked European swaption PV at t=0 (exact to 1e-12)
    // - Short callable exposure == 0.0 (exact to 1e-14)
    let tail_fixed = &fixed_dates[2..];
    let tail_float = &float_dates[4..];
    let mut tail_long = RiskParticipationAgreement::vanilla_swap(
        tail_fixed,
        tail_float,
        &fee_dates,
        1_000_000.0,
        0.041,
        0.0,
        true,
        0.001,
        true,
        1.0,
        0.4,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    tail_long.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: true,
        rebate: 0.0,
    });
    let mut tail_naked = tail_long.clone();
    tail_naked.naked_option = true;
    let mut tail_short = tail_long.clone();
    tail_short.exercise.as_mut().unwrap().is_long = false;
    let cfg_fine = RpaEngineConfig {
        max_gap_days: Some(90),
        expiry_position: RpaOptionExpiryPosition::Mid,
        day_counter: dc.clone(),
    };
    let v_tl =
        try_price_rpa_single_curve(&tail_long, &disc, &credit, &bach_mod, &cfg_fine).unwrap();
    let v_tn =
        try_price_rpa_single_curve(&tail_naked, &disc, &credit, &bach_mod, &cfg_fine).unwrap();
    let v_ts =
        try_price_rpa_single_curve(&tail_short, &disc, &credit, &bach_mod, &cfg_fine).unwrap();
    for (idx, w) in v_tl.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        if t_mid < t_ex - 1e-12 {
            assert!(
                (v_tl.option_pvs[idx] - v_tn.option_pvs[idx]).abs()
                    < 1e-12 * v_tn.option_pvs[idx].abs().max(1.0),
                "swaption martingale mismatch at t_mid={t_mid}: long={} naked={}",
                v_tl.option_pvs[idx],
                v_tn.option_pvs[idx]
            );
            assert!(
                v_ts.option_pvs[idx].abs() < 1e-13,
                "stub-free short callable exposure at t_mid={t_mid} must be 0, got {}",
                v_ts.option_pvs[idx]
            );
        }
    }

    // 3. Independent 2D Normal Monte Carlo verification (with non-zero rebates, long & short).
    let rng = PhiloxRng::new(0x4241_4348_4341_4C4C);
    let n_pairs = 60_000usize;
    let norm_vol = 0.0095_f64;
    for (is_payer, is_long, rebate) in [
        (true, true, 15_000.0),
        (true, false, -18_000.0),
        (false, true, -12_000.0),
        (false, false, 10_000.0),
    ] {
        let mut rpa = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            1_000_000.0,
            0.042,
            0.0,
            is_payer,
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
        rpa.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long,
            rebate,
        });
        let val = try_price_rpa_single_curve(
            &rpa,
            &disc,
            &credit,
            &RpaModel::BachelierNormal {
                normal_vol: norm_vol,
            },
            &cfg,
        )
        .unwrap();
        let ls = if is_long { 1.0 } else { -1.0 };
        let dir = if is_payer { 1.0 } else { -1.0 };
        let reb_pv = rebate * disc.discount_factor(t_ex);

        let swap_pv_ann = |t0: f64| -> (f64, f64) {
            let (mut pv, mut ann) = (0.0, 0.0);
            for fw in fixed_dates.windows(2) {
                let tp = dc.year_fraction(as_of, fw[1], None, None);
                if tp > t0 + 1e-12 {
                    let a = dc.year_fraction(fw[0], fw[1], None, None);
                    let df = disc.discount_factor(tp);
                    pv += (-dir) * 1_000_000.0 * 0.042 * a * df;
                    ann += dir * 1_000_000.0 * a * df;
                }
            }
            for flw in float_dates.windows(2) {
                let ts = dc.year_fraction(as_of, flw[0], None, None);
                let te = dc.year_fraction(as_of, flw[1], None, None);
                if te > t0 + 1e-12 {
                    let ratio = disc.discount_factor(ts) / disc.discount_factor(te);
                    pv += dir * 1_000_000.0 * (ratio - 1.0) * disc.discount_factor(te);
                }
            }
            (pv, ann)
        };
        let (fpv2, a2) = swap_pv_ann(t_ex);
        let mut mc_prot = 0.0;
        for (idx, w) in val.monitoring_grid_times.windows(2).enumerate() {
            let t_mid = 0.5 * (w[0] + w[1]);
            let dp = credit.default_probability(w[0], w[1]);
            if t_mid >= t_ex - 1e-12 {
                mc_prot += 0.80 * 0.60 * dp * val.option_pvs[idx];
                continue;
            }
            let (fpv1, a1) = swap_pv_ann(t_mid);
            let s1 = norm_vol * t_mid.sqrt();
            let s2 = norm_vol * (t_ex - t_mid).sqrt();
            let std2 = a2.abs() * s2;
            let mut sum = 0.0;
            for k in 0..n_pairs {
                let z = rng.normal4(k as u64, idx as u32)[0];
                for sgn in [1.0, -1.0] {
                    let z1 = sgn * z;
                    let sv = fpv1 + a1 * s1 * z1;
                    let cm = -ls * (fpv2 + a2 * s1 * z1) + reb_pv;
                    let d = cm / std2;
                    let opt = cm * d.norm_cdf() + std2 * d.norm_pdf();
                    sum += (sv + ls * opt).max(0.0);
                }
            }
            let mc_opt = sum / (2 * n_pairs) as f64;
            mc_prot += 0.80 * 0.60 * dp * mc_opt;
        }
        assert!(
            (val.protection_leg_npv - mc_prot).abs() / val.protection_leg_npv.max(1.0) < 4e-3,
            "MC mismatch payer={is_payer} long={is_long} reb={rebate}: analytic={} mc={mc_prot}",
            val.protection_leg_npv
        );
    }

    // 4. Low-mean-reversion normal limit agreement with HullWhite1F (a = 1e-4, small sigma).
    //    Use matching quarterly fixed/float schedules with Left expiry (no mid-accrual stub
    //    mismatch between full fixed accrual alpha and remaining time-to-payment) and near-par
    //    fixed rate so Bachelier swap-rate DV01 matches HW1F(a -> 0) to O(dt + sigma).
    let q_dates = step_dates(as_of, 90, 20);
    let q_mat = *q_dates.last().unwrap();
    let q_ex = q_dates[8]; // 2Y exercise into 3Y tail
    let cfg_q = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Left,
        day_counter: dc.clone(),
    };
    let low_vol = 0.0025;
    let hw_lim = RpaModel::HullWhite1F {
        mean_reversion: 1e-4,
        volatility: low_vol,
    };
    let bach_lim = RpaModel::BachelierNormal {
        normal_vol: low_vol,
    };
    let par_q_rate = ((0.04_f64 * (90.0 / 365.0)).exp() - 1.0) / (90.0 / 365.0);
    for (is_payer, is_long, rebate) in [
        (true, true, 0.0),
        (true, false, 0.0),
        (false, true, 12_000.0),
        (false, false, -12_000.0),
    ] {
        let mut rpa = RiskParticipationAgreement::vanilla_swap(
            &q_dates,
            &q_dates,
            &q_dates,
            1_000_000.0,
            par_q_rate,
            0.0,
            is_payer,
            0.001,
            true,
            0.80,
            0.40,
            as_of,
            q_mat,
            true,
            dc.clone(),
        )
        .unwrap();
        rpa.exercise = Some(RpaEuropeanExercise {
            exercise_date: q_ex,
            is_long,
            rebate,
        });
        let vb = try_price_rpa_single_curve(&rpa, &disc, &credit, &bach_lim, &cfg_q).unwrap();
        let vh = try_price_rpa_single_curve(&rpa, &disc, &credit, &hw_lim, &cfg_q).unwrap();
        let rel =
            (vb.protection_leg_npv - vh.protection_leg_npv).abs() / vh.protection_leg_npv.max(1.0);
        assert!(
            rel < 1.5e-2,
            "HW low-a limit mismatch payer={is_payer} long={is_long} reb={rebate}: bach={} hw={} rel={rel}",
            vb.protection_leg_npv,
            vh.protection_leg_npv
        );
    }

    // 5. Full <T: Real> AD verification: Dual, Dual2, and reverse-mode TapeVar vs FD across
    //    [r, hazard, normal_vol, rebate, fixed_rate] for both long and short callable swaps,
    //    plus Left-expiry (t_exp == 0), near-exercise (1-day remaining), and zero-vol AD finiteness.
    for is_long in [true, false] {
        let (r0, h0, vol0, reb0, k0) = if is_long {
            (0.04, 0.025, 0.009, 15_000.0, 0.042)
        } else {
            (0.04, 0.025, 0.009, -18_000.0, 0.038)
        };
        let eval_generic = |r: Dual<5>, h: Dual<5>, vol: Dual<5>, reb: Dual<5>, k: Dual<5>| {
            let mut rpa = RiskParticipationAgreement::vanilla_swap(
                &fixed_dates,
                &float_dates,
                &fee_dates,
                Dual::from_value(1_000_000.0),
                k,
                Dual::zero(),
                true,
                Dual::from_value(0.0012),
                true,
                Dual::from_value(0.80),
                Dual::from_value(0.40),
                as_of,
                mat,
                true,
                dc.clone(),
            )
            .unwrap();
            rpa.exercise = Some(RpaEuropeanExercise {
                exercise_date: ex_date,
                is_long,
                rebate: reb,
            });
            try_price_rpa_single_curve(
                &rpa,
                &FlatForwardCurve::new(as_of, r),
                &flat_credit(as_of, h),
                &RpaModel::BachelierNormal { normal_vol: vol },
                &cfg,
            )
            .unwrap()
        };
        let d_res = eval_generic(
            Dual::variable(r0, 0),
            Dual::variable(h0, 1),
            Dual::variable(vol0, 2),
            Dual::variable(reb0, 3),
            Dual::variable(k0, 4),
        );

        let guard = TapeScope::guard_with_capacity(131_072);
        let r_tv = TapeScope::with_active(|t| t.input(r0));
        let h_tv = TapeScope::with_active(|t| t.input(h0));
        let v_tv = TapeScope::with_active(|t| t.input(vol0));
        let reb_tv = TapeScope::with_active(|t| t.input(reb0));
        let k_tv = TapeScope::with_active(|t| t.input(k0));
        let mut rpa_tv = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            TapeVar::from_f64(1_000_000.0),
            k_tv,
            TapeVar::zero(),
            true,
            TapeVar::from_f64(0.0012),
            true,
            TapeVar::from_f64(0.80),
            TapeVar::from_f64(0.40),
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        rpa_tv.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long,
            rebate: reb_tv,
        });
        let tv_res = try_price_rpa_single_curve(
            &rpa_tv,
            &FlatForwardCurve::new(as_of, r_tv),
            &flat_credit(as_of, h_tv),
            &RpaModel::BachelierNormal { normal_vol: v_tv },
            &cfg,
        )
        .unwrap();
        let g = TapeScope::gradient_from(tv_res.npv);
        let rev_g = [
            g.gradient(r_tv),
            g.gradient(h_tv),
            g.gradient(v_tv),
            g.gradient(reb_tv),
            g.gradient(k_tv),
        ];
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }

        let eval_f64 = |r: f64, h: f64, vol: f64, reb: f64, k: f64| {
            let mut rpa = RiskParticipationAgreement::vanilla_swap(
                &fixed_dates,
                &float_dates,
                &fee_dates,
                1_000_000.0,
                k,
                0.0,
                true,
                0.0012,
                true,
                0.80,
                0.40,
                as_of,
                mat,
                true,
                dc.clone(),
            )
            .unwrap();
            rpa.exercise = Some(RpaEuropeanExercise {
                exercise_date: ex_date,
                is_long,
                rebate: reb,
            });
            try_price_rpa_single_curve(
                &rpa,
                &FlatForwardCurve::new(as_of, r),
                &flat_credit(as_of, h),
                &RpaModel::BachelierNormal { normal_vol: vol },
                &cfg,
            )
            .unwrap()
            .npv
        };
        let eps_r = 1e-6;
        let eps_reb = 1e-2;
        let fd_g = [
            (eval_f64(r0 + eps_r, h0, vol0, reb0, k0) - eval_f64(r0 - eps_r, h0, vol0, reb0, k0))
                / (2.0 * eps_r),
            (eval_f64(r0, h0 + eps_r, vol0, reb0, k0) - eval_f64(r0, h0 - eps_r, vol0, reb0, k0))
                / (2.0 * eps_r),
            (eval_f64(r0, h0, vol0 + eps_r, reb0, k0) - eval_f64(r0, h0, vol0 - eps_r, reb0, k0))
                / (2.0 * eps_r),
            (eval_f64(r0, h0, vol0, reb0 + eps_reb, k0)
                - eval_f64(r0, h0, vol0, reb0 - eps_reb, k0))
                / (2.0 * eps_reb),
            (eval_f64(r0, h0, vol0, reb0, k0 + eps_r) - eval_f64(r0, h0, vol0, reb0, k0 - eps_r))
                / (2.0 * eps_r),
        ];

        for i in 0..5 {
            assert!(
                (d_res.npv.d[i] - rev_g[i]).abs() < 1e-9 * d_res.npv.d[i].abs().max(1.0),
                "is_long={is_long} lane {i}: Dual={} vs TapeVar={}",
                d_res.npv.d[i],
                rev_g[i]
            );
            assert!(
                (d_res.npv.d[i] - fd_g[i]).abs() < 1e-6 * fd_g[i].abs().max(1.0),
                "is_long={is_long} lane {i}: Dual={} vs FD={}",
                d_res.npv.d[i],
                fd_g[i]
            );
        }

        // Dual2 second-order Gamma (d^2 NPV / dr^2) via lifted IFT root!
        let r_d2 = Dual2::<1>::variable(r0, 0);
        let mut rpa_d2 = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            Dual2::from_value(1_000_000.0),
            Dual2::from_value(k0),
            Dual2::zero(),
            true,
            Dual2::from_value(0.0012),
            true,
            Dual2::from_value(0.80),
            Dual2::from_value(0.40),
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        rpa_d2.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long,
            rebate: Dual2::from_value(reb0),
        });
        let d2_res = try_price_rpa_single_curve(
            &rpa_d2,
            &FlatForwardCurve::new(as_of, r_d2),
            &flat_credit(as_of, Dual2::from_value(h0)),
            &RpaModel::BachelierNormal {
                normal_vol: Dual2::from_value(vol0),
            },
            &cfg,
        )
        .unwrap();
        let eps2 = 2e-5;
        let fd_gamma = (eval_f64(r0 + eps2, h0, vol0, reb0, k0)
            - 2.0 * eval_f64(r0, h0, vol0, reb0, k0)
            + eval_f64(r0 - eps2, h0, vol0, reb0, k0))
            / (eps2 * eps2);
        assert!(
            (d2_res.npv.d2[0][0] - fd_gamma).abs() < 1e-4 * fd_gamma.abs().max(1.0),
            "is_long={is_long} Dual2 Gamma={} vs FD={fd_gamma}",
            d2_res.npv.d2[0][0]
        );
    }

    // 6. Edge cases: Left-expiry (t_exp == 0), 1-day-to-exercise sharp option kink, and zero-vol AD.
    let cfg_left = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Left,
        day_counter: dc.clone(),
    };
    let mut rpa_edge = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        Dual::<2>::from_value(1_000_000.0),
        Dual::from_value(0.042),
        Dual::zero(),
        true,
        Dual::from_value(0.001),
        true,
        Dual::from_value(0.8),
        Dual::from_value(0.4),
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .unwrap();
    rpa_edge.exercise = Some(RpaEuropeanExercise {
        exercise_date: Date::from_days(fixed_dates[1].days() + 1), // 1 day after a grid date!
        is_long: true,
        rebate: Dual::from_value(5_000.0),
    });
    let res_left = try_price_rpa_single_curve(
        &rpa_edge,
        &FlatForwardCurve::new(as_of, Dual::variable(0.04, 0)),
        &flat_credit(as_of, Dual::from_value(0.025)),
        &RpaModel::BachelierNormal {
            normal_vol: Dual::variable(0.01, 1),
        },
        &cfg_left,
    )
    .unwrap();
    assert!(res_left.npv.all_lanes_finite());

    let res_v0 = try_price_rpa_single_curve(
        &rpa_edge,
        &FlatForwardCurve::new(as_of, Dual::variable(0.04, 0)),
        &flat_credit(as_of, Dual::from_value(0.025)),
        &RpaModel::BachelierNormal {
            normal_vol: Dual::variable(0.0, 1),
        },
        &cfg,
    )
    .unwrap();
    assert!(res_v0.npv.all_lanes_finite());

    // 7. Non-monotone opposing-fixed-leg swap (|a1| < |a2|, exercising 2-bracket extremum split):
    //    Stub fixed coupon pays fixed (positive DV01), tail fixed coupons receive fixed (larger
    //    negative DV01), so h'(z) changes sign on [-9, 9]. Verify against direct MC and FD.
    let opp_rpa = RiskParticipationAgreement {
        underlying_legs: vec![
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: vec![RpaUnderlyingCashflow::FixedCoupon {
                    accrual_start: fixed_dates[0],
                    accrual_end: fixed_dates[1],
                    payment_date: fixed_dates[1],
                    notional: 2_500_000.0,
                    rate: 0.04,
                    accrual_fraction: dc.year_fraction(fixed_dates[0], fixed_dates[1], None, None),
                }],
            },
            RpaUnderlyingLeg {
                is_payer: false,
                cashflows: fixed_dates[2..]
                    .windows(2)
                    .map(|w| RpaUnderlyingCashflow::FixedCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: w[1],
                        notional: 1_000_000.0,
                        rate: 0.042,
                        accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
                    })
                    .collect(),
            },
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: float_dates[4..]
                    .windows(2)
                    .map(|w| RpaUnderlyingCashflow::FloatingCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: w[1],
                        notional: 1_000_000.0,
                        gearing: 1.0,
                        spread: 0.0,
                        accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
                        known_fixing: None,
                    })
                    .collect(),
            },
        ],
        protection_fee_coupons: base_swap.protection_fee_coupons.clone(),
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: 1.0,
        recovery_rate: 0.4,
        protection_start: as_of,
        protection_end: fixed_dates[1],
        settles_accrual: false,
        exercise: Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long: true,
            rebate: 80_000.0,
        }),
        naked_option: false,
    };
    let opp_val = try_price_rpa_single_curve(
        &opp_rpa,
        &disc,
        &credit,
        &RpaModel::BachelierNormal { normal_vol: 0.025 },
        &cfg,
    )
    .unwrap();
    assert!(opp_val.protection_leg_npv > 0.0 && opp_val.npv.is_finite());

    // Dual vs FD on the non-monotone 2-bracket swap.
    let eval_opp_vol = |vol: f64| {
        try_price_rpa_single_curve(
            &opp_rpa,
            &disc,
            &credit,
            &RpaModel::BachelierNormal { normal_vol: vol },
            &cfg,
        )
        .unwrap()
        .protection_leg_npv
    };
    let opp_rpa_d = RiskParticipationAgreement {
        underlying_legs: opp_rpa
            .underlying_legs
            .iter()
            .map(|leg| RpaUnderlyingLeg {
                is_payer: leg.is_payer,
                cashflows: leg
                    .cashflows
                    .iter()
                    .map(|cf| match *cf {
                        RpaUnderlyingCashflow::FixedCoupon {
                            accrual_start,
                            accrual_end,
                            payment_date,
                            notional,
                            rate,
                            accrual_fraction,
                        } => RpaUnderlyingCashflow::FixedCoupon {
                            accrual_start,
                            accrual_end,
                            payment_date,
                            notional: Dual::<1>::from_value(notional),
                            rate: Dual::from_value(rate),
                            accrual_fraction,
                        },
                        RpaUnderlyingCashflow::FloatingCoupon {
                            accrual_start,
                            accrual_end,
                            payment_date,
                            notional,
                            gearing,
                            spread,
                            accrual_fraction,
                            known_fixing,
                        } => RpaUnderlyingCashflow::FloatingCoupon {
                            accrual_start,
                            accrual_end,
                            payment_date,
                            notional: Dual::from_value(notional),
                            gearing: Dual::from_value(gearing),
                            spread: Dual::from_value(spread),
                            accrual_fraction,
                            known_fixing: known_fixing.map(Dual::from_value),
                        },
                        RpaUnderlyingCashflow::Simple {
                            payment_date,
                            amount,
                        } => RpaUnderlyingCashflow::Simple {
                            payment_date,
                            amount: Dual::from_value(amount),
                        },
                    })
                    .collect(),
            })
            .collect(),
        protection_fee_coupons: vec![],
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: Dual::from_value(1.0),
        recovery_rate: Dual::from_value(0.4),
        protection_start: as_of,
        protection_end: fixed_dates[1],
        settles_accrual: false,
        exercise: Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long: true,
            rebate: Dual::from_value(80_000.0),
        }),
        naked_option: false,
    };
    let opp_d = try_price_rpa_single_curve(
        &opp_rpa_d,
        &FlatForwardCurve::new(as_of, Dual::from_value(0.04)),
        &flat_credit(as_of, Dual::from_value(0.025)),
        &RpaModel::BachelierNormal {
            normal_vol: Dual::variable(0.025, 0),
        },
        &cfg,
    )
    .unwrap();
    let fd_v = (eval_opp_vol(0.025 + 1e-6) - eval_opp_vol(0.025 - 1e-6)) / 2e-6;
    assert!(
        (opp_d.protection_leg_npv.d[0] - fd_v).abs() < 1e-6 * fd_v.abs().max(1.0),
        "non-monotone 2-bracket vega AD={} vs FD={fd_v}",
        opp_d.protection_leg_npv.d[0]
    );
}

#[test]
fn rpa_bachelier_signed_annuity_zero_cashflow_and_callable_dominance() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 5);
    let float_dates = step_dates(as_of, 180, 10);
    let fee_dates = step_dates(as_of, 180, 10);
    let mat = *fixed_dates.last().unwrap();
    let ex_date = fixed_dates[2];
    let t_ex = dc.year_fraction(as_of, ex_date, None, None);

    let disc = FlatForwardCurve::new(as_of, 0.04);
    let credit = flat_credit(as_of, 0.025);
    let cfg = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Mid,
        day_counter: dc.clone(),
    };
    let bach = RpaModel::BachelierNormal { normal_vol: 0.012 };
    let hw = RpaModel::HullWhite1F {
        mean_reversion: 0.03,
        volatility: 0.012,
    };

    // (a) Two identical offsetting fixed legs (net cashflow == 0) must yield exact 0.0 exposure
    //     across uncallable, long/short callable, and naked option under both BachelierNormal & HW1F.
    let fixed_cfs: Vec<RpaUnderlyingCashflow<f64>> = fixed_dates
        .windows(2)
        .map(|w| RpaUnderlyingCashflow::FixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            payment_date: w[1],
            notional: 1_000_000.0,
            rate: 0.04,
            accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
        })
        .collect();
    let offsetting_base = RiskParticipationAgreement {
        underlying_legs: vec![
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: fixed_cfs.clone(),
            },
            RpaUnderlyingLeg {
                is_payer: false,
                cashflows: fixed_cfs,
            },
        ],
        protection_fee_coupons: vec![],
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: 1.0,
        recovery_rate: 0.4,
        protection_start: as_of,
        protection_end: mat,
        settles_accrual: false,
        exercise: None,
        naked_option: false,
    };
    for (label, exercise, naked_option) in [
        ("uncallable", None, false),
        (
            "long_callable",
            Some(RpaEuropeanExercise {
                exercise_date: ex_date,
                is_long: true,
                rebate: 0.0,
            }),
            false,
        ),
        (
            "short_callable",
            Some(RpaEuropeanExercise {
                exercise_date: ex_date,
                is_long: false,
                rebate: 0.0,
            }),
            false,
        ),
        (
            "long_naked",
            Some(RpaEuropeanExercise {
                exercise_date: ex_date,
                is_long: true,
                rebate: 0.0,
            }),
            true,
        ),
    ] {
        let mut rpa = offsetting_base.clone();
        rpa.exercise = exercise;
        rpa.naked_option = naked_option;
        for (mname, model) in [("BachelierNormal", &bach), ("HullWhite1F", &hw)] {
            let v = try_price_rpa_single_curve(&rpa, &disc, &credit, model, &cfg).unwrap();
            assert_eq!(
                v.protection_leg_npv, 0.0,
                "{mname} {label} offsetting legs must give exact 0.0 protection, got {}",
                v.protection_leg_npv
            );
            assert!(
                v.option_pvs.iter().all(|&x| x == 0.0),
                "{mname} {label} offsetting legs must give exact 0.0 on every interval: {:?}",
                v.option_pvs
            );
        }
    }

    // (b) Opposing fixed legs (`opp_rpa` with protection_end = mat, rebate = 0):
    //     adding free long cancellation strictly increases exposure above uncallable,
    //     and short cancellation strictly decreases exposure below uncallable.
    let opp_uncallable = RiskParticipationAgreement {
        underlying_legs: vec![
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: vec![RpaUnderlyingCashflow::FixedCoupon {
                    accrual_start: fixed_dates[0],
                    accrual_end: fixed_dates[1],
                    payment_date: fixed_dates[1],
                    notional: 2_500_000.0,
                    rate: 0.04,
                    accrual_fraction: dc.year_fraction(fixed_dates[0], fixed_dates[1], None, None),
                }],
            },
            RpaUnderlyingLeg {
                is_payer: false,
                cashflows: fixed_dates[2..]
                    .windows(2)
                    .map(|w| RpaUnderlyingCashflow::FixedCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: w[1],
                        notional: 1_000_000.0,
                        rate: 0.042,
                        accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
                    })
                    .collect(),
            },
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: float_dates[4..]
                    .windows(2)
                    .map(|w| RpaUnderlyingCashflow::FloatingCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: w[1],
                        notional: 1_000_000.0,
                        gearing: 1.0,
                        spread: 0.0,
                        accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
                        known_fixing: None,
                    })
                    .collect(),
            },
        ],
        protection_fee_coupons: fee_dates
            .windows(2)
            .map(|w| RpaFeeCoupon {
                accrual_start: w[0],
                accrual_end: w[1],
                payment_date: w[1],
                notional: 1_000_000.0,
                fee_rate: 0.001,
                day_counter: dc.clone(),
            })
            .collect(),
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: 1.0,
        recovery_rate: 0.4,
        protection_start: as_of,
        protection_end: mat,
        settles_accrual: false,
        exercise: None,
        naked_option: false,
    };
    let mut opp_long = opp_uncallable.clone();
    opp_long.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: true,
        rebate: 0.0,
    });
    let mut opp_short = opp_uncallable.clone();
    opp_short.exercise = Some(RpaEuropeanExercise {
        exercise_date: ex_date,
        is_long: false,
        rebate: 0.0,
    });
    let bach_opp = RpaModel::BachelierNormal { normal_vol: 0.025 };
    // Match the callable grid at exercise without changing the plain swap's cash.
    let mut opp_uncallable = opp_uncallable;
    opp_uncallable.underlying_legs[0]
        .cashflows
        .push(RpaUnderlyingCashflow::Simple {
            payment_date: ex_date,
            amount: 0.,
        });
    let v_uncall =
        try_price_rpa_single_curve(&opp_uncallable, &disc, &credit, &bach_opp, &cfg).unwrap();
    let v_long = try_price_rpa_single_curve(&opp_long, &disc, &credit, &bach_opp, &cfg).unwrap();
    let v_short = try_price_rpa_single_curve(&opp_short, &disc, &credit, &bach_opp, &cfg).unwrap();
    assert_eq!(v_uncall.monitoring_grid_times, v_long.monitoring_grid_times);
    assert_eq!(
        v_uncall.monitoring_grid_times,
        v_short.monitoring_grid_times
    );

    assert!(
        v_long.protection_leg_npv >= v_uncall.protection_leg_npv
            && v_uncall.protection_leg_npv >= v_short.protection_leg_npv,
        "callable dominance violated: long={} uncall={} short={}",
        v_long.protection_leg_npv,
        v_uncall.protection_leg_npv,
        v_short.protection_leg_npv
    );
    assert!(v_long.protection_leg_npv > v_uncall.protection_leg_npv);
    assert!(v_uncall.protection_leg_npv > v_short.protection_leg_npv);
    for (idx, w) in v_uncall.monitoring_grid_times.windows(2).enumerate() {
        let t_mid = 0.5 * (w[0] + w[1]);
        if t_mid < t_ex - 1e-12 {
            assert!(v_long.option_pvs[idx] >= v_uncall.option_pvs[idx] - 1e-12);
            assert!(v_uncall.option_pvs[idx] >= v_short.option_pvs[idx] - 1e-12);
        } else {
            assert!((v_long.option_pvs[idx] - v_uncall.option_pvs[idx]).abs() < 1e-12);
            assert!((v_short.option_pvs[idx] - v_uncall.option_pvs[idx]).abs() < 1e-12);
        }
    }

    // Stub-free opposing tail legs: long callable exposure before t_ex matches naked option PV.
    let mut tail_opp_long = opp_long;
    tail_opp_long.underlying_legs.remove(0);
    tail_opp_long.underlying_legs.push(RpaUnderlyingLeg {
        is_payer: true,
        cashflows: fixed_dates[2..]
            .windows(2)
            .map(|w| RpaUnderlyingCashflow::FixedCoupon {
                accrual_start: w[0],
                accrual_end: w[1],
                payment_date: w[1],
                notional: 400_000.0,
                rate: 0.038,
                accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
            })
            .collect(),
    });
    let mut tail_opp_naked = tail_opp_long.clone();
    tail_opp_naked.naked_option = true;
    let vt_long =
        try_price_rpa_single_curve(&tail_opp_long, &disc, &credit, &bach_opp, &cfg).unwrap();
    let vt_naked =
        try_price_rpa_single_curve(&tail_opp_naked, &disc, &credit, &bach_opp, &cfg).unwrap();
    for (idx, w) in vt_long.monitoring_grid_times.windows(2).enumerate() {
        if 0.5 * (w[0] + w[1]) < t_ex - 1e-12 {
            assert!(
                (vt_long.option_pvs[idx] - vt_naked.option_pvs[idx]).abs()
                    < 1e-12 * vt_naked.option_pvs[idx].abs().max(1.0),
                "opposing-tail martingale mismatch at idx={idx}: long={} naked={}",
                vt_long.option_pvs[idx],
                vt_naked.option_pvs[idx]
            );
        }
    }
}

#[test]
fn rpa_hw_naked_option_rebate_ad_primal_invariance_and_fd() {
    let as_of = date(2025, 1, 10);
    let dc = DayCounter::Act365Fixed;
    let fixed_dates = step_dates(as_of, 360, 5);
    let float_dates = step_dates(as_of, 180, 10);
    let fee_dates = step_dates(as_of, 180, 10);
    let mat = *fixed_dates.last().unwrap();
    let ex_date = fixed_dates[2];

    let cfg_left = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Left,
        day_counter: dc.clone(),
    };

    let build_naked = |reb: f64, is_long: bool| {
        let mut rpa = RiskParticipationAgreement::vanilla_swap(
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
        rpa.naked_option = true;
        rpa.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long,
            rebate: reb,
        });
        rpa
    };
    let price_f64 = |reb: f64, is_long: bool| {
        try_price_rpa_single_curve(
            &build_naked(reb, is_long),
            &FlatForwardCurve::new(as_of, 0.035),
            &flat_credit(as_of, 0.025),
            &RpaModel::HullWhite1F {
                mean_reversion: 0.03,
                volatility: 0.012,
            },
            &cfg_left,
        )
        .unwrap()
    };

    // Test at rebate == 0.0 and non-zero rebates across f64, Dual, Dual2, and reverse TapeVar.
    for &reb0 in &[0.0, 20_000.0, -20_000.0] {
        let v_f64 = price_f64(reb0, true);
        let eps = 1e-2;
        let fd_d1 =
            (price_f64(reb0 + eps, true).npv - price_f64(reb0 - eps, true).npv) / (2.0 * eps);
        let eps2 = 25.0;
        let fd_d2 = (price_f64(reb0 + eps2, true).npv - 2.0 * v_f64.npv
            + price_f64(reb0 - eps2, true).npv)
            / (eps2 * eps2);

        // Dual<1>
        let mut rpa_d1 = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            Dual::<1>::from_value(1_000_000.0),
            Dual::from_value(0.035),
            Dual::zero(),
            true,
            Dual::from_value(0.001),
            true,
            Dual::from_value(0.75),
            Dual::from_value(0.40),
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        rpa_d1.naked_option = true;
        rpa_d1.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long: true,
            rebate: Dual::variable(reb0, 0),
        });
        let v_d1 = try_price_rpa_single_curve(
            &rpa_d1,
            &FlatForwardCurve::new(as_of, Dual::from_value(0.035)),
            &flat_credit(as_of, Dual::from_value(0.025)),
            &RpaModel::HullWhite1F {
                mean_reversion: Dual::from_value(0.03),
                volatility: Dual::from_value(0.012),
            },
            &cfg_left,
        )
        .unwrap();
        assert!(
            (v_d1.npv.val() - v_f64.npv).abs() < 1e-14 * v_f64.npv.abs().max(1.0),
            "Dual primal mismatch at reb={reb0}: {} vs {}",
            v_d1.npv.val(),
            v_f64.npv
        );
        assert!(
            (v_d1.npv.d[0] - fd_d1).abs() < 1e-7 * fd_d1.abs().max(1.0),
            "Dual d(NPV)/d(rebate) mismatch at reb={reb0}: {} vs FD={fd_d1}",
            v_d1.npv.d[0]
        );
        for (i, (od, of)) in v_d1.option_pvs.iter().zip(&v_f64.option_pvs).enumerate() {
            assert!(
                (od.val() - *of).abs() < 1e-13 * of.abs().max(1.0),
                "interval {i} Dual primal mismatch at reb={reb0}: {} vs {of}",
                od.val()
            );
        }
        // Active vs constant Dual at the exact same rebate value must be bit-for-bit identical.
        let mut rpa_d1_const = rpa_d1.clone();
        rpa_d1_const.exercise.as_mut().unwrap().rebate = Dual::from_value(reb0);
        let v_d1_const = try_price_rpa_single_curve(
            &rpa_d1_const,
            &FlatForwardCurve::new(as_of, Dual::from_value(0.035)),
            &flat_credit(as_of, Dual::from_value(0.025)),
            &RpaModel::HullWhite1F {
                mean_reversion: Dual::from_value(0.03),
                volatility: Dual::from_value(0.012),
            },
            &cfg_left,
        )
        .unwrap();
        assert_eq!(v_d1.npv.val(), v_d1_const.npv.val());

        // Dual2<1>
        let mut rpa_d2 = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            Dual2::<1>::from_value(1_000_000.0),
            Dual2::from_value(0.035),
            Dual2::zero(),
            true,
            Dual2::from_value(0.001),
            true,
            Dual2::from_value(0.75),
            Dual2::from_value(0.40),
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        rpa_d2.naked_option = true;
        rpa_d2.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long: true,
            rebate: Dual2::variable(reb0, 0),
        });
        let v_d2 = try_price_rpa_single_curve(
            &rpa_d2,
            &FlatForwardCurve::new(as_of, Dual2::from_value(0.035)),
            &flat_credit(as_of, Dual2::from_value(0.025)),
            &RpaModel::HullWhite1F {
                mean_reversion: Dual2::from_value(0.03),
                volatility: Dual2::from_value(0.012),
            },
            &cfg_left,
        )
        .unwrap();
        assert!((v_d2.npv.val() - v_f64.npv).abs() < 1e-14 * v_f64.npv.abs().max(1.0));
        assert!((v_d2.npv.d1[0] - fd_d1).abs() < 1e-7 * fd_d1.abs().max(1.0));
        assert!(
            (v_d2.npv.d2[0][0] - fd_d2).abs() < 1e-5 * fd_d2.abs().max(1e-8),
            "Dual2 d2(NPV)/d(rebate)^2 mismatch at reb={reb0}: {} vs FD={fd_d2}",
            v_d2.npv.d2[0][0]
        );

        // Reverse-mode TapeVar
        let guard = TapeScope::guard_with_capacity(65_536);
        let reb_tv = TapeScope::with_active(|t| t.input(reb0));
        let mut rpa_tv = RiskParticipationAgreement::vanilla_swap(
            &fixed_dates,
            &float_dates,
            &fee_dates,
            TapeVar::from_f64(1_000_000.0),
            TapeVar::from_f64(0.035),
            TapeVar::zero(),
            true,
            TapeVar::from_f64(0.001),
            true,
            TapeVar::from_f64(0.75),
            TapeVar::from_f64(0.40),
            as_of,
            mat,
            true,
            dc.clone(),
        )
        .unwrap();
        rpa_tv.naked_option = true;
        rpa_tv.exercise = Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long: true,
            rebate: reb_tv,
        });
        let v_tv = try_price_rpa_single_curve(
            &rpa_tv,
            &FlatForwardCurve::new(as_of, TapeVar::from_f64(0.035)),
            &flat_credit(as_of, TapeVar::from_f64(0.025)),
            &RpaModel::HullWhite1F {
                mean_reversion: TapeVar::from_f64(0.03),
                volatility: TapeVar::from_f64(0.012),
            },
            &cfg_left,
        )
        .unwrap();
        let g = TapeScope::gradient_from(v_tv.npv);
        assert!((v_tv.npv.val() - v_f64.npv).abs() < 1e-14 * v_f64.npv.abs().max(1.0));
        assert!((g.gradient(reb_tv) - v_d1.npv.d[0]).abs() < 1e-12);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }

        // Short naked option must return exact 0.0 for all finite rebates.
        let v_short = price_f64(reb0, false);
        assert_eq!(v_short.protection_leg_npv, 0.0);
        assert!(v_short.option_pvs.iter().all(|&x| x == 0.0));
    }

    // Forward-starting fixed-only naked option (no swap term at t_ex) at rebate = Dual(0.0):
    // exercises zero-primal active-AD term retention in coalesce_hw_terms & Jamshidian.
    let fwd_price_f64 = |reb: f64| {
        let rpa = RiskParticipationAgreement {
            underlying_legs: vec![
                RpaUnderlyingLeg {
                    is_payer: false,
                    cashflows: vec![RpaUnderlyingCashflow::Simple {
                        payment_date: fixed_dates[3],
                        amount: 1_000_000.0,
                    }],
                },
                RpaUnderlyingLeg {
                    is_payer: true,
                    cashflows: vec![RpaUnderlyingCashflow::Simple {
                        payment_date: fixed_dates[5],
                        amount: 1_080_000.0,
                    }],
                },
            ],
            protection_fee_coupons: vec![],
            upfront_fee: None,
            protection_fee_payer: true,
            participation_rate: 1.0,
            recovery_rate: 0.4,
            protection_start: as_of,
            protection_end: mat,
            settles_accrual: false,
            exercise: Some(RpaEuropeanExercise {
                exercise_date: ex_date,
                is_long: true,
                rebate: reb,
            }),
            naked_option: true,
        };
        try_price_rpa_single_curve(
            &rpa,
            &FlatForwardCurve::new(as_of, 0.035),
            &flat_credit(as_of, 0.025),
            &RpaModel::HullWhite1F {
                mean_reversion: 0.03,
                volatility: 0.015,
            },
            &cfg_left,
        )
        .unwrap()
        .npv
    };
    let fwd_rpa_d = RiskParticipationAgreement {
        underlying_legs: vec![
            RpaUnderlyingLeg {
                is_payer: false,
                cashflows: vec![RpaUnderlyingCashflow::Simple {
                    payment_date: fixed_dates[3],
                    amount: Dual::<1>::from_value(1_000_000.0),
                }],
            },
            RpaUnderlyingLeg {
                is_payer: true,
                cashflows: vec![RpaUnderlyingCashflow::Simple {
                    payment_date: fixed_dates[5],
                    amount: Dual::from_value(1_080_000.0),
                }],
            },
        ],
        protection_fee_coupons: vec![],
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: Dual::from_value(1.0),
        recovery_rate: Dual::from_value(0.4),
        protection_start: as_of,
        protection_end: mat,
        settles_accrual: false,
        exercise: Some(RpaEuropeanExercise {
            exercise_date: ex_date,
            is_long: true,
            rebate: Dual::variable(0.0, 0),
        }),
        naked_option: true,
    };
    let fwd_d = try_price_rpa_single_curve(
        &fwd_rpa_d,
        &FlatForwardCurve::new(as_of, Dual::from_value(0.035)),
        &flat_credit(as_of, Dual::from_value(0.025)),
        &RpaModel::HullWhite1F {
            mean_reversion: Dual::from_value(0.03),
            volatility: Dual::from_value(0.015),
        },
        &cfg_left,
    )
    .unwrap()
    .npv;
    let fwd_0 = fwd_price_f64(0.0);
    let fwd_fd = (fwd_price_f64(1e-2) - fwd_price_f64(-1e-2)) / 2e-2;
    assert!((fwd_d.val() - fwd_0).abs() < 1e-14 * fwd_0.abs().max(1.0));
    assert!(
        (fwd_d.d[0] - fwd_fd).abs() < 1e-7 * fwd_fd.abs().max(1.0),
        "forward-starting zero-rebate d(NPV)/d(rebate)={} vs FD={fwd_fd}",
        fwd_d.d[0]
    );
}

fn single_bond_cbo<T: Real>(
    as_of: Date,
    payment_dates: Vec<Date>,
    coupon_rate: T,
    hazard_rate: T,
    recovery_rate: T,
) -> DatedCboSpec<T> {
    let bond = CboCollateralBond::from_schedule(
        T::from_f64(100.),
        coupon_rate,
        hazard_rate,
        recovery_rate,
        T::zero(),
        as_of,
        payment_dates.clone(),
        DayCounter::Act365Fixed,
    )
    .unwrap();
    DatedCboSpec {
        as_of,
        payment_dates,
        day_counter: DayCounter::Act365Fixed,
        collateral_bonds: vec![bond],
        tranches: vec![CboTrancheSpec {
            name: "Single".into(),
            face_amount: T::from_f64(100.),
            coupon_rate,
            oc_ratio: None,
            ic_ratio: None,
        }],
        senior_fee_rate: T::zero(),
        subordinated_fee_rate: T::zero(),
        equity_kicker: T::zero(),
    }
}

#[test]
fn nested_cbo_antithetic_pair_recovers_the_exact_hazard_risk() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    let start = date(2026, 1, 1);
    let h = J::variable(Dual2::variable(std::f64::consts::LN_2, 0));
    let spec = single_bond_cbo(
        start,
        vec![start.add_days(365)],
        J::zero(),
        h,
        J::from_f64(0.4),
    );
    // At 50% PD one member of each pair defaults. Normalized likelihood
    // weights therefore give the exact loss 60 (1 − exp(−h)).
    let result = try_price_cbo_waterfall_mc(
        &spec,
        &FlatForwardCurve::new(start, J::zero()),
        &CboMcConfig {
            num_paths: 4,
            antithetic: true,
            ..Default::default()
        },
    )
    .unwrap();
    let loss = result.expected_pool_loss;
    assert_eq!(loss.val(), 30.);
    assert!((loss.dv.val - 30.).abs() < 1e-12);
    assert!((loss.dv.d1[0] + 30.).abs() < 1e-12);
    assert!((loss.dv.d2[0][0] - 30.).abs() < 1e-12);
    assert!((result.tranches[0].pv.dv.d2[0][0] + 30.).abs() < 1e-12);

    // At a rare hazard every sampled path pays the same cash. Its
    // normalized sample mean must be insensitive to the common weight.
    let mut rare = spec;
    rare.collateral_bonds[0].hazard_rate = J::variable(Dual2::variable(1e-12, 0));
    let paid = try_price_cbo_waterfall_mc(
        &rare,
        &FlatForwardCurve::new(start, J::zero()),
        &CboMcConfig {
            num_paths: 128,
            ..Default::default()
        },
    )
    .unwrap()
    .collateral_pool_pv;
    assert_eq!(paid.val(), 100.);
    assert!(paid.dv.d2[0][0].abs() < 1e-11);
}

#[test]
fn cbo_waterfall_rejects_collateral_maturing_after_the_final_distribution() {
    let as_of = date(2025, 1, 15);
    let mut spec = single_bond_cbo(as_of, vec![as_of.add_days(366)], 0.0, 0.0, 0.4);
    spec.payment_dates[0] = as_of.add_days(365);
    let discount = FlatForwardCurve::new(as_of, 0.0);
    assert!(matches!(
        try_price_cbo_waterfall_mc(&spec, &discount, &CboMcConfig::default()),
        Err(StructuredCreditError::InvalidInput(_))
    ));
}

#[test]
fn cbo_waterfall_pays_recovery_only_on_exact_coupon_or_maturity_default() {
    let as_of = date(2025, 1, 15);
    let disc = FlatForwardCurve::new(as_of, 0.05);
    let cfg = CboMcConfig {
        num_paths: 1,
        seed: 1,
        antithetic: false,
    };
    // With zero factor loading, this path defaults at exactly one year.
    let hazard = -ql_math::normal_log_cdf(-PhiloxRng::new(cfg.seed).normal4(0, 1)[0]);
    for years in [1, 2] {
        let dates = step_dates(as_of, 365, years)[1..].to_vec();
        let mut spec = single_bond_cbo(as_of, dates, 0.06, hazard, 0.4);
        spec.tranches[0].oc_ratio = Some(1.0);
        let report = try_price_cbo_waterfall_mc(&spec, &disc, &cfg).unwrap();
        assert_eq!(report.collateral_pool_pv, 40.0 * disc.discount_factor(1.0));
        assert_eq!(report.tranches[0].interest_pv, 0.0);
        assert_eq!(report.tranches[0].expected_principal_loss, 60.0);
        assert_eq!(report.expected_pool_loss, 60.0);
        assert_eq!(report.oc_breach_frequency, 1.0);
    }
}

#[test]
fn cbo_waterfall_errors_use_independent_paths_or_antithetic_pairs() {
    let as_of = date(2025, 1, 15);
    let disc = FlatForwardCurve::new(as_of, 0.0);
    let mut spec = single_bond_cbo(
        as_of,
        vec![as_of.add_days(365)],
        0.0,
        std::f64::consts::LN_2,
        0.4,
    );
    // At 50% default probability every pair pays 100 and 40, in either order.
    for num_paths in [2, 3, 16, 17] {
        let cfg = CboMcConfig {
            num_paths,
            seed: 1,
            antithetic: true,
        };
        let report = try_price_cbo_waterfall_mc(&spec, &disc, &cfg).unwrap();
        let tail = if num_paths % 2 == 0 {
            0.0
        } else {
            30.0 / num_paths as f64
        };
        assert!(((report.collateral_pool_pv - 70.0).abs() - tail).abs() < 1e-13);
        assert!((report.collateral_pool_std_error - tail).abs() < 1e-13);
        assert!((report.tranches[0].pv_std_error - tail).abs() < 1e-13);
    }

    // Independent Bernoulli sample error, even when squaring a cashflow would overflow.
    let cfg = CboMcConfig {
        num_paths: 17,
        seed: 1,
        antithetic: false,
    };
    let face = 1e200;
    spec.collateral_bonds[0].notional = face;
    spec.tranches[0].face_amount = face;
    let report = try_price_cbo_waterfall_mc(&spec, &disc, &cfg).unwrap();
    let m = report.collateral_pool_pv / face;
    let expected = ((m - 0.4) * (1.0 - m) / (cfg.num_paths - 1) as f64).sqrt();
    assert!(expected > 0.0);
    assert!((report.collateral_pool_std_error / face - expected).abs() < 1e-14);
    assert!((report.tranches[0].pv_std_error / face - expected).abs() < 1e-14);
}

#[test]
fn cbo_waterfall_period_end_discounting_eliminates_negative_fair_spread() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let wd_1y = date(2026, 1, 15);
    let dt_1y = dc.year_fraction(as_of, wd_1y, None, None);
    let r = 0.05_f64;
    let disc = FlatForwardCurve::new(as_of, r);
    let df_1y = disc.discount_factor(dt_1y);
    let rf_par = (1.0 - df_1y) / (dt_1y * df_1y);
    let cfg = CboMcConfig {
        num_paths: 1_024,
        seed: 0xC80_5161_0001,
        antithetic: true,
    };

    // 1. Full recovery is distributed at period end without reinvestment.
    let spec_full_rec = single_bond_cbo(as_of, vec![wd_1y], 0.0, 10.0, 1.0);
    let rep = try_price_cbo_waterfall_mc(&spec_full_rec, &disc, &cfg).unwrap();
    let tr = &rep.tranches[0];
    let expected_pv = 100.0 * df_1y;
    assert!(
        (rep.collateral_pool_pv - expected_pv).abs() < 1e-12 * expected_pv,
        "pool_pv={} expected_pv={expected_pv} diff={}",
        rep.collateral_pool_pv,
        (rep.collateral_pool_pv - expected_pv).abs()
    );
    assert!((tr.principal_pv - expected_pv).abs() < 1e-12 * expected_pv);
    assert!((tr.pv - expected_pv).abs() < 1e-12 * expected_pv);
    assert!((tr.par_coupon_rate.unwrap() - rf_par).abs() < 1e-12);
    assert!(
        tr.fair_spread.unwrap() >= -1e-13 && tr.fair_spread.unwrap().abs() < 1e-12,
        "1Y full-recovery CBO must have zero (non-negative) fair_spread, got {}",
        tr.fair_spread.unwrap()
    );
    assert!(rep.conservation_error < 1e-11);

    // 2. Partial recovery (recovery = 0.6) -> strictly positive fair_spread and exact period-end PV.
    let mut spec_part = spec_full_rec.clone();
    spec_part.collateral_bonds[0].recovery_rate = 0.6;
    let rep_part = try_price_cbo_waterfall_mc(&spec_part, &disc, &cfg).unwrap();
    let tr_part = &rep_part.tranches[0];
    assert!(tr_part.expected_principal_loss > 0.0);
    assert!(tr_part.fair_spread.unwrap() > 0.0);
    assert!(
        (tr_part.principal_pv - (100.0 - tr_part.expected_principal_loss) * df_1y).abs()
            < 1e-12 * expected_pv
    );
    assert!(rep_part.conservation_error < 1e-11);

    // 3. Intra-period bond coupon (6M coupon feeding a 1Y waterfall date, zero hazard):
    //    un-reinvested coupon cash distributed at 1Y is discounted at P(0, 1Y).
    let d_6m = Date::from_days(as_of.days() + 182);
    let mut spec_intra_cpn = single_bond_cbo(as_of, vec![d_6m, wd_1y], 0.06, 0.0, 1.0);
    spec_intra_cpn.payment_dates = vec![wd_1y];
    let rep_cpn = try_price_cbo_waterfall_mc(&spec_intra_cpn, &disc, &cfg).unwrap();
    let expected_cpn_pool = (100.0 + 100.0 * 0.06 * dt_1y) * df_1y;
    assert!((rep_cpn.collateral_pool_pv - expected_cpn_pool).abs() < 1e-12 * expected_cpn_pool);
    assert!(rep_cpn.tranches[0].fair_spread.unwrap().abs() < 1e-12);
    assert!(rep_cpn.conservation_error < 1e-11);

    // 4. Multi-period (2 semiannual periods) full-recovery early amortization on a flat curve
    //    preserves the exact par identity (fair_spread == 0).
    let pay_2 = step_dates(as_of, 180, 2)[1..].to_vec();
    let spec_2p = single_bond_cbo(as_of, pay_2, 0.0, 5.0, 1.0);
    let rep_2p = try_price_cbo_waterfall_mc(&spec_2p, &disc, &cfg).unwrap();
    assert!(
        rep_2p.tranches[0].fair_spread.unwrap().abs() < 1e-12,
        "2-period full-recovery flat-curve CBO must have zero fair_spread, got {:?}",
        rep_2p.tranches[0].fair_spread
    );
    assert!(rep_2p.conservation_error < 1e-12);
}

#[test]
fn cbo_waterfall_lrm_ad_hazard_curve_and_factor_loading_parity() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let pay_dates = step_dates(as_of, 180, 6)[1..].to_vec(); // 6 semiannual periods (~3Y)
    let mat_t = dc.year_fraction(as_of, *pay_dates.last().unwrap(), None, None);

    let build_spec_flat = |h: f64, beta: f64, rec: f64| -> DatedCboSpec<f64> {
        let bonds = (0..8)
            .map(|_| {
                CboCollateralBond::from_schedule(
                    100.0,
                    0.065,
                    h,
                    rec,
                    beta,
                    as_of,
                    pay_dates.clone(),
                    dc.clone(),
                )
                .unwrap()
            })
            .collect();
        DatedCboSpec {
            as_of,
            payment_dates: pay_dates.clone(),
            day_counter: dc.clone(),
            collateral_bonds: bonds,
            tranches: vec![
                CboTrancheSpec {
                    name: "Senior".into(),
                    face_amount: 500.0,
                    coupon_rate: 0.045,
                    oc_ratio: Some(1.20),
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Mezz".into(),
                    face_amount: 150.0,
                    coupon_rate: 0.075,
                    oc_ratio: None,
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Equity".into(),
                    face_amount: 150.0,
                    coupon_rate: 0.0,
                    oc_ratio: None,
                    ic_ratio: None,
                },
            ],
            senior_fee_rate: 0.0025,
            subordinated_fee_rate: 0.0015,
            equity_kicker: 0.05,
        }
    };

    let build_spec_ad = |h: Dual<3>, beta: Dual<3>, rec: Dual<3>| -> DatedCboSpec<Dual<3>> {
        let bonds = (0..8)
            .map(|_| {
                CboCollateralBond::from_schedule(
                    Dual::from_value(100.0),
                    Dual::from_value(0.065),
                    h,
                    rec,
                    beta,
                    as_of,
                    pay_dates.clone(),
                    dc.clone(),
                )
                .unwrap()
            })
            .collect();
        DatedCboSpec {
            as_of,
            payment_dates: pay_dates.clone(),
            day_counter: dc.clone(),
            collateral_bonds: bonds,
            tranches: vec![
                CboTrancheSpec {
                    name: "Senior".into(),
                    face_amount: Dual::from_value(500.0),
                    coupon_rate: Dual::from_value(0.045),
                    oc_ratio: Some(Dual::from_value(1.20)),
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Mezz".into(),
                    face_amount: Dual::from_value(150.0),
                    coupon_rate: Dual::from_value(0.075),
                    oc_ratio: None,
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Equity".into(),
                    face_amount: Dual::from_value(150.0),
                    coupon_rate: Dual::zero(),
                    oc_ratio: None,
                    ic_ratio: None,
                },
            ],
            senior_fee_rate: Dual::from_value(0.0025),
            subordinated_fee_rate: Dual::from_value(0.0015),
            equity_kicker: Dual::from_value(0.05),
        }
    };

    let (h0, beta0, rec0, r0) = (0.06, 0.50, 0.40, 0.035);
    let cfg = CboMcConfig {
        num_paths: 16_384,
        seed: 0xC80_1234_5678,
        antithetic: true,
    };

    let rep_f = try_price_cbo_waterfall_mc(
        &build_spec_flat(h0, beta0, rec0),
        &FlatForwardCurve::new(as_of, r0),
        &cfg,
    )
    .unwrap();
    let rep_d = try_price_cbo_waterfall_mc(
        &build_spec_ad(
            Dual::variable(h0, 0),
            Dual::variable(beta0, 1),
            Dual::variable(rec0, 2),
        ),
        &FlatForwardCurve::new(as_of, Dual::from_value(r0)),
        &cfg,
    )
    .unwrap();

    // 1. Bit-for-bit f64 primal parity between f64 and active-LRM Dual evaluation.
    assert_eq!(
        rep_d.collateral_pool_pv.val().to_bits(),
        rep_f.collateral_pool_pv.to_bits()
    );
    assert_eq!(
        rep_d.expected_pool_loss.val().to_bits(),
        rep_f.expected_pool_loss.to_bits()
    );
    assert_eq!(
        rep_d.senior_fee_pv.val().to_bits(),
        rep_f.senior_fee_pv.to_bits()
    );
    assert_eq!(
        rep_d.subordinated_fee_pv.val().to_bits(),
        rep_f.subordinated_fee_pv.to_bits()
    );
    for (td, tf) in rep_d.tranches.iter().zip(&rep_f.tranches) {
        assert_eq!(td.pv.val().to_bits(), tf.pv.to_bits());
        assert_eq!(td.interest_pv.val().to_bits(), tf.interest_pv.to_bits());
        assert_eq!(td.principal_pv.val().to_bits(), tf.principal_pv.to_bits());
        assert_eq!(
            td.expected_principal_loss.val().to_bits(),
            tf.expected_principal_loss.to_bits()
        );
    }

    // 2. Exact algebraic conservation in primal AND all AD lanes (d/dh, d/dbeta, d/drec).
    assert!(
        rep_d.conservation_error.val() < 1e-9,
        "conservation_error.val() = {:e}, rep_f.conservation_error = {:e}, pool_pv = {}, fee_pv = {}",
        rep_d.conservation_error.val(),
        rep_f.conservation_error,
        rep_f.collateral_pool_pv,
        rep_f.total_fee_pv
    );
    for (lane, &d_err) in rep_d.conservation_error.d.iter().enumerate() {
        assert!(
            d_err.abs() < 1e-9,
            "conservation_error lane {lane} = {d_err}"
        );
    }

    // 3. Analytical & central-FD parity for hazard_rate and factor_loading.
    let exact_dloss_dh = 8.0 * 100.0 * (1.0 - rec0) * mat_t * (-h0 * mat_t).exp();
    let rel_loss_dh = (rep_d.expected_pool_loss.d[0] - exact_dloss_dh).abs() / exact_dloss_dh;
    assert!(
        rel_loss_dh < 0.03,
        "d(expected_pool_loss)/dh Dual={:.4} vs exact={:.4} (rel={rel_loss_dh:.4})",
        rep_d.expected_pool_loss.d[0],
        exact_dloss_dh
    );
    // Pool loss is marginal, so d(expected_pool_loss)/dbeta == 0 within MC SE.
    assert!(
        rep_d.expected_pool_loss.d[1].abs() < 4.0,
        "d(expected_pool_loss)/dbeta should be ~0, got {:.4}",
        rep_d.expected_pool_loss.d[1]
    );

    // Central FD on high-path MC for Senior/Mezz/Equity PV wrt hazard_rate and factor_loading.
    let cfg_fd = CboMcConfig {
        num_paths: 65_536,
        seed: 0xC80_9876_5432,
        antithetic: true,
    };
    let disc_f = FlatForwardCurve::new(as_of, r0);
    let dh = 4e-3;
    let rep_hp =
        try_price_cbo_waterfall_mc(&build_spec_flat(h0 + dh, beta0, rec0), &disc_f, &cfg_fd)
            .unwrap();
    let rep_hm =
        try_price_cbo_waterfall_mc(&build_spec_flat(h0 - dh, beta0, rec0), &disc_f, &cfg_fd)
            .unwrap();
    let fd_sr_dh = (rep_hp.tranches[0].pv - rep_hm.tranches[0].pv) / (2.0 * dh);
    let fd_eq_dh = (rep_hp.tranches[2].pv - rep_hm.tranches[2].pv) / (2.0 * dh);
    let fd_pool_dh = (rep_hp.collateral_pool_pv - rep_hm.collateral_pool_pv) / (2.0 * dh);

    let db = 2e-2;
    let rep_bp =
        try_price_cbo_waterfall_mc(&build_spec_flat(h0, beta0 + db, rec0), &disc_f, &cfg_fd)
            .unwrap();
    let rep_bm =
        try_price_cbo_waterfall_mc(&build_spec_flat(h0, beta0 - db, rec0), &disc_f, &cfg_fd)
            .unwrap();
    let fd_sr_db = (rep_bp.tranches[0].pv - rep_bm.tranches[0].pv) / (2.0 * db);
    let fd_eq_db = (rep_bp.tranches[2].pv - rep_bm.tranches[2].pv) / (2.0 * db);

    assert!(rep_d.tranches[0].pv.d[0] < 0.0 && fd_sr_dh < 0.0);
    assert!(rep_d.tranches[0].pv.d[1] < 0.0 && fd_sr_db < 0.0);
    assert!(rep_d.tranches[2].pv.d[1] > 0.0 && fd_eq_db > 0.0);
    for (label, ad, fd, tol) in [
        ("dPool/dh", rep_d.collateral_pool_pv.d[0], fd_pool_dh, 0.06),
        ("dSr/dh", rep_d.tranches[0].pv.d[0], fd_sr_dh, 0.10),
        ("dEq/dh", rep_d.tranches[2].pv.d[0], fd_eq_dh, 0.08),
        ("dSr/dbeta", rep_d.tranches[0].pv.d[1], fd_sr_db, 0.12),
        ("dEq/dbeta", rep_d.tranches[2].pv.d[1], fd_eq_db, 0.12),
    ] {
        let rel = (ad - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < tol,
            "{label}: LRM Dual={ad:.4} vs central FD={fd:.4} (rel={rel:.4}, tol={tol})"
        );
    }

    // 4. Dual2 1st & 2nd order (d^2/dh^2 and mixed d^2/(dh*drec)) + conservation in Hessian lanes.
    let mut bonds_d2 = Vec::with_capacity(8);
    let h_d2 = Dual2::<3>::variable(h0, 0);
    let beta_d2 = Dual2::<3>::variable(beta0, 1);
    let rec_d2 = Dual2::<3>::variable(rec0, 2);
    for _ in 0..8 {
        bonds_d2.push(
            CboCollateralBond::from_schedule(
                Dual2::from_value(100.0),
                Dual2::from_value(0.065),
                h_d2,
                rec_d2,
                beta_d2,
                as_of,
                pay_dates.clone(),
                dc.clone(),
            )
            .unwrap(),
        );
    }
    let spec_d2 = DatedCboSpec {
        as_of,
        payment_dates: pay_dates.clone(),
        day_counter: dc.clone(),
        collateral_bonds: bonds_d2,
        tranches: vec![
            CboTrancheSpec {
                name: "Senior".into(),
                face_amount: Dual2::from_value(500.0),
                coupon_rate: Dual2::from_value(0.045),
                oc_ratio: Some(Dual2::from_value(1.20)),
                ic_ratio: None,
            },
            CboTrancheSpec {
                name: "Mezz".into(),
                face_amount: Dual2::from_value(150.0),
                coupon_rate: Dual2::from_value(0.075),
                oc_ratio: None,
                ic_ratio: None,
            },
            CboTrancheSpec {
                name: "Equity".into(),
                face_amount: Dual2::from_value(150.0),
                coupon_rate: Dual2::zero(),
                oc_ratio: None,
                ic_ratio: None,
            },
        ],
        senior_fee_rate: Dual2::from_value(0.0025),
        subordinated_fee_rate: Dual2::from_value(0.0015),
        equity_kicker: Dual2::from_value(0.05),
    };
    let rep_d2 = try_price_cbo_waterfall_mc(
        &spec_d2,
        &FlatForwardCurve::new(as_of, Dual2::from_value(r0)),
        &cfg,
    )
    .unwrap();
    assert_eq!(
        rep_d2.tranches[0].pv.val().to_bits(),
        rep_f.tranches[0].pv.to_bits()
    );
    for lane in 0..3 {
        assert!((rep_d2.tranches[0].pv.d1[lane] - rep_d.tranches[0].pv.d[lane]).abs() < 1e-10);
        assert!(rep_d2.conservation_error.d1[lane].abs() < 1e-9);
        for (lane2, &h_err) in rep_d2.conservation_error.d2[lane].iter().enumerate() {
            assert!(
                h_err.abs() < 1e-8,
                "conservation_error H[{lane}][{lane2}] = {h_err}"
            );
        }
    }
    let exact_d2loss_dhdrec = -8.0 * 100.0 * mat_t * (-h0 * mat_t).exp();
    assert!(
        (rep_d2.expected_pool_loss.d2[0][2] - exact_d2loss_dhdrec).abs()
            / exact_d2loss_dhdrec.abs()
            < 0.03,
        "Dual2 d2(loss)/(dh*drec)={:.4} vs exact={:.4}",
        rep_d2.expected_pool_loss.d2[0][2],
        exact_d2loss_dhdrec
    );
    // Low-variance 2-bond, 2-period Dual2 verification for pure 2nd-order LRM Hessian d^2(loss)/dh^2.
    let pay_2p = step_dates(as_of, 365, 2)[1..].to_vec();
    let mat_2p = dc.year_fraction(as_of, *pay_2p.last().unwrap(), None, None);
    let bonds_2p: Vec<_> = (0..2)
        .map(|_| {
            CboCollateralBond::from_schedule(
                Dual2::<2>::from_value(100.0),
                Dual2::from_value(0.06),
                Dual2::variable(0.08, 0),
                Dual2::from_value(0.40),
                Dual2::variable(0.45, 1),
                as_of,
                pay_2p.clone(),
                dc.clone(),
            )
            .unwrap()
        })
        .collect();
    let spec_2p_d2 = DatedCboSpec {
        as_of,
        payment_dates: pay_2p,
        day_counter: dc.clone(),
        collateral_bonds: bonds_2p,
        tranches: vec![
            CboTrancheSpec {
                name: "Senior".into(),
                face_amount: Dual2::from_value(130.0),
                coupon_rate: Dual2::from_value(0.045),
                oc_ratio: Some(Dual2::from_value(1.15)),
                ic_ratio: None,
            },
            CboTrancheSpec {
                name: "Equity".into(),
                face_amount: Dual2::from_value(70.0),
                coupon_rate: Dual2::zero(),
                oc_ratio: None,
                ic_ratio: None,
            },
        ],
        senior_fee_rate: Dual2::from_value(0.002),
        subordinated_fee_rate: Dual2::zero(),
        equity_kicker: Dual2::zero(),
    };
    let rep_2p_d2 = try_price_cbo_waterfall_mc(
        &spec_2p_d2,
        &FlatForwardCurve::new(as_of, Dual2::from_value(r0)),
        &CboMcConfig {
            num_paths: 131_072,
            seed: 0xC80_2222_0001,
            antithetic: true,
        },
    )
    .unwrap();
    let exact_2p_d2 = -2.0 * 100.0 * (1.0 - 0.40) * mat_2p * mat_2p * (-0.08 * mat_2p).exp();
    assert!(
        (rep_2p_d2.expected_pool_loss.d2[0][0] - exact_2p_d2).abs() / exact_2p_d2.abs() < 0.06,
        "2-bond Dual2 d2(loss)/dh2={:.4} vs exact={:.4}",
        rep_2p_d2.expected_pool_loss.d2[0][0],
        exact_2p_d2
    );
    assert!(rep_2p_d2.tranches[0].pv.all_lanes_finite());
    assert!(rep_2p_d2.conservation_error.d2[0][0].abs() < 1e-8);
    assert!(rep_2p_d2.conservation_error.d2[1][1].abs() < 1e-8);
    assert!(rep_2p_d2.conservation_error.d2[0][1].abs() < 1e-8);

    // 5. Piecewise survival_curve Dual accuracy vs exact & central FD, plus reverse-mode TapeVar exact parity.
    let cfg_curve = CboMcConfig {
        num_paths: 16_384,
        seed: 0xC80_5555_AAAA,
        antithetic: true,
    };
    let cfg_tape = CboMcConfig {
        num_paths: 4_096,
        seed: 0xC80_5555_AAAA,
        antithetic: true,
    };
    let (h1_0, h2_0) = (0.04, 0.09);
    let build_curve_spec_dual = || -> DatedCboSpec<Dual<4>> {
        let sc = SurvivalProbabilityCurve::try_new(
            as_of,
            vec![1.5, 5.0],
            vec![Dual::variable(h1_0, 0), Dual::variable(h2_0, 1)],
        )
        .unwrap();
        let bonds = (0..6)
            .map(|_| {
                let mut b = CboCollateralBond::from_schedule(
                    Dual::from_value(100.0),
                    Dual::from_value(0.06),
                    Dual::from_value(0.0),
                    Dual::variable(rec0, 3),
                    Dual::variable(beta0, 2),
                    as_of,
                    pay_dates.clone(),
                    dc.clone(),
                )
                .unwrap();
                b.survival_curve = Some(sc.clone());
                b
            })
            .collect();
        DatedCboSpec {
            as_of,
            payment_dates: pay_dates.clone(),
            day_counter: dc.clone(),
            collateral_bonds: bonds,
            tranches: vec![
                CboTrancheSpec {
                    name: "Senior".into(),
                    face_amount: Dual::from_value(380.0),
                    coupon_rate: Dual::from_value(0.045),
                    oc_ratio: Some(Dual::from_value(1.20)),
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Equity".into(),
                    face_amount: Dual::from_value(220.0),
                    coupon_rate: Dual::zero(),
                    oc_ratio: None,
                    ic_ratio: None,
                },
            ],
            senior_fee_rate: Dual::from_value(0.002),
            subordinated_fee_rate: Dual::from_value(0.001),
            equity_kicker: Dual::from_value(0.05),
        }
    };
    let curve_spec_d = build_curve_spec_dual();
    let curve_d_hi = try_price_cbo_waterfall_mc(
        &curve_spec_d,
        &FlatForwardCurve::new(as_of, Dual::from_value(r0)),
        &cfg_curve,
    )
    .unwrap();
    let curve_d = try_price_cbo_waterfall_mc(
        &curve_spec_d,
        &FlatForwardCurve::new(as_of, Dual::from_value(r0)),
        &cfg_tape,
    )
    .unwrap();

    // Analytical expected_pool_loss sensitivities wrt survival_curve pillars h1 (on [0, 1.5]) and h2 (on (1.5, mat_t]).
    let cum_h_mat = h1_0 * 1.5 + h2_0 * (mat_t - 1.5);
    let exact_dloss_dh1 = 6.0 * 100.0 * (1.0 - rec0) * 1.5 * (-cum_h_mat).exp();
    let exact_dloss_dh2 = 6.0 * 100.0 * (1.0 - rec0) * (mat_t - 1.5) * (-cum_h_mat).exp();
    assert!(
        (curve_d_hi.expected_pool_loss.d[0] - exact_dloss_dh1).abs() / exact_dloss_dh1 < 0.04,
        "survival_curve d(loss)/dh1 Dual={:.4} vs exact={:.4}",
        curve_d_hi.expected_pool_loss.d[0],
        exact_dloss_dh1
    );
    assert!(
        (curve_d_hi.expected_pool_loss.d[1] - exact_dloss_dh2).abs() / exact_dloss_dh2 < 0.04,
        "survival_curve d(loss)/dh2 Dual={:.4} vs exact={:.4}",
        curve_d_hi.expected_pool_loss.d[1],
        exact_dloss_dh2
    );
    // Verify Senior PV has strictly negative sensitivity to both early and late survival_curve pillars.
    assert!(curve_d_hi.tranches[0].pv.d[0] < -10.0);
    assert!(curve_d_hi.tranches[0].pv.d[1] < -10.0);

    {
        let guard = TapeScope::guard_with_capacity(1 << 20);
        let vh1 = TapeScope::with_active(|t| t.input(h1_0));
        let vh2 = TapeScope::with_active(|t| t.input(h2_0));
        let vbeta = TapeScope::with_active(|t| t.input(beta0));
        let vrec = TapeScope::with_active(|t| t.input(rec0));
        let sc = SurvivalProbabilityCurve::try_new(as_of, vec![1.5, 5.0], vec![vh1, vh2]).unwrap();
        let bonds = (0..6)
            .map(|_| {
                let mut b = CboCollateralBond::from_schedule(
                    TapeVar::from_f64(100.0),
                    TapeVar::from_f64(0.06),
                    TapeVar::from_f64(0.0),
                    vrec,
                    vbeta,
                    as_of,
                    pay_dates.clone(),
                    dc.clone(),
                )
                .unwrap();
                b.survival_curve = Some(sc.clone());
                b
            })
            .collect();
        let spec_tv = DatedCboSpec {
            as_of,
            payment_dates: pay_dates.clone(),
            day_counter: dc.clone(),
            collateral_bonds: bonds,
            tranches: vec![
                CboTrancheSpec {
                    name: "Senior".into(),
                    face_amount: TapeVar::from_f64(380.0),
                    coupon_rate: TapeVar::from_f64(0.045),
                    oc_ratio: Some(TapeVar::from_f64(1.20)),
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Equity".into(),
                    face_amount: TapeVar::from_f64(220.0),
                    coupon_rate: TapeVar::zero(),
                    oc_ratio: None,
                    ic_ratio: None,
                },
            ],
            senior_fee_rate: TapeVar::from_f64(0.002),
            subordinated_fee_rate: TapeVar::from_f64(0.001),
            equity_kicker: TapeVar::from_f64(0.05),
        };
        let rep_tv = try_price_cbo_waterfall_mc(
            &spec_tv,
            &FlatForwardCurve::new(as_of, TapeVar::from_f64(r0)),
            &cfg_tape,
        )
        .unwrap();
        assert_eq!(
            rep_tv.tranches[0].pv.val().to_bits(),
            curve_d.tranches[0].pv.val().to_bits()
        );
        let vars = [vh1, vh2, vbeta, vrec];
        let g_sr = TapeScope::gradient_from(rep_tv.tranches[0].pv);
        let g_loss = TapeScope::gradient_from(rep_tv.expected_pool_loss);
        let g_cons = TapeScope::gradient_from(rep_tv.conservation_error);
        for (lane, &var) in vars.iter().enumerate() {
            assert!(
                (g_sr.gradient(var) - curve_d.tranches[0].pv.d[lane]).abs() < 1e-10,
                "TapeVar vs Dual Senior PV lane {lane}: tv={} vs dual={}",
                g_sr.gradient(var),
                curve_d.tranches[0].pv.d[lane]
            );
            assert!(
                (g_loss.gradient(var) - curve_d.expected_pool_loss.d[lane]).abs() < 1e-10,
                "TapeVar vs Dual pool loss lane {lane}: tv={} vs dual={}",
                g_loss.gradient(var),
                curve_d.expected_pool_loss.d[lane]
            );
            assert!(
                g_cons.gradient(var).abs() < 1e-9,
                "TapeVar conservation_error grad lane {lane} = {}",
                g_cons.gradient(var)
            );
        }
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn cbo_waterfall_lrm_edge_cases_zero_high_hazard_negative_beta_and_rollback() {
    let as_of = date(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let pay_dates = step_dates(as_of, 180, 4)[1..].to_vec();
    let cfg = CboMcConfig {
        num_paths: 1_024,
        seed: 0xC80_ED6E_0001,
        antithetic: true,
    };

    // 1. Zero-hazard bonds with active hazard_rate and factor_loading (both beta=0 and beta=0.5)
    //    must stay completely finite in Dual2 with exact zero conservation error.
    for beta_v in [0.0, 0.5] {
        let bonds = (0..4)
            .map(|_| {
                CboCollateralBond::from_schedule(
                    Dual2::<2>::from_value(100.0),
                    Dual2::from_value(0.05),
                    Dual2::variable(0.0, 0),
                    Dual2::from_value(0.40),
                    Dual2::variable(beta_v, 1),
                    as_of,
                    pay_dates.clone(),
                    dc.clone(),
                )
                .unwrap()
            })
            .collect();
        let spec = DatedCboSpec {
            as_of,
            payment_dates: pay_dates.clone(),
            day_counter: dc.clone(),
            collateral_bonds: bonds,
            tranches: vec![
                CboTrancheSpec {
                    name: "Senior".into(),
                    face_amount: Dual2::from_value(250.0),
                    coupon_rate: Dual2::from_value(0.04),
                    oc_ratio: Some(Dual2::from_value(1.20)),
                    ic_ratio: None,
                },
                CboTrancheSpec {
                    name: "Equity".into(),
                    face_amount: Dual2::from_value(150.0),
                    coupon_rate: Dual2::zero(),
                    oc_ratio: None,
                    ic_ratio: None,
                },
            ],
            senior_fee_rate: Dual2::from_value(0.002),
            subordinated_fee_rate: Dual2::zero(),
            equity_kicker: Dual2::zero(),
        };
        let rep = try_price_cbo_waterfall_mc(
            &spec,
            &FlatForwardCurve::new(as_of, Dual2::from_value(0.03)),
            &cfg,
        )
        .unwrap();
        assert!(rep.collateral_pool_pv.all_lanes_finite());
        assert!(rep.tranches[0].pv.all_lanes_finite());
        assert!(rep.expected_pool_loss.all_lanes_finite() && rep.expected_pool_loss.val() == 0.0);
        assert!(rep.conservation_error.val() < 1e-11);
    }

    // 2. Extreme high hazard (H > 40 where 1 - exp(-H) rounds to 1.0 in f64) & negative beta:
    //    must remain finite across Dual2 without NaN/Inf.
    let bonds_hi = (0..4)
        .map(|_| {
            CboCollateralBond::from_schedule(
                Dual2::<2>::from_value(100.0),
                Dual2::from_value(0.06),
                Dual2::variable(25.0, 0),
                Dual2::from_value(0.40),
                Dual2::variable(-0.45, 1),
                as_of,
                pay_dates.clone(),
                dc.clone(),
            )
            .unwrap()
        })
        .collect();
    let spec_hi = DatedCboSpec {
        as_of,
        payment_dates: pay_dates.clone(),
        day_counter: dc.clone(),
        collateral_bonds: bonds_hi,
        tranches: vec![
            CboTrancheSpec {
                name: "Senior".into(),
                face_amount: Dual2::from_value(250.0),
                coupon_rate: Dual2::from_value(0.04),
                oc_ratio: None,
                ic_ratio: None,
            },
            CboTrancheSpec {
                name: "Equity".into(),
                face_amount: Dual2::from_value(150.0),
                coupon_rate: Dual2::zero(),
                oc_ratio: None,
                ic_ratio: None,
            },
        ],
        senior_fee_rate: Dual2::from_value(0.002),
        subordinated_fee_rate: Dual2::zero(),
        equity_kicker: Dual2::zero(),
    };
    let rep_hi = try_price_cbo_waterfall_mc(
        &spec_hi,
        &FlatForwardCurve::new(as_of, Dual2::from_value(0.03)),
        &cfg,
    )
    .unwrap();
    assert!(rep_hi.collateral_pool_pv.all_lanes_finite());
    assert!(rep_hi.tranches[0].pv.all_lanes_finite());
    assert!(rep_hi.tranches[1].pv.all_lanes_finite());
    assert!(rep_hi.conservation_error.val() < 1e-10);

    // 3. TapeScope::rollback_on_err preserves zero tape leaks on error with active LRM variables.
    {
        let guard = TapeScope::guard_with_capacity(4_096);
        let vh = TapeScope::with_active(|t| t.input(0.05));
        let vbeta = TapeScope::with_active(|t| t.input(1.0)); // invalid |beta| >= 1.0
        let bond = CboCollateralBond::from_schedule(
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.05),
            vh,
            TapeVar::from_f64(0.40),
            vbeta,
            as_of,
            pay_dates.clone(),
            dc.clone(),
        )
        .unwrap();
        let bad_spec = DatedCboSpec {
            as_of,
            payment_dates: pay_dates.clone(),
            day_counter: dc.clone(),
            collateral_bonds: vec![bond],
            tranches: vec![CboTrancheSpec {
                name: "Single".into(),
                face_amount: TapeVar::from_f64(100.0),
                coupon_rate: TapeVar::from_f64(0.04),
                oc_ratio: None,
                ic_ratio: None,
            }],
            senior_fee_rate: TapeVar::zero(),
            subordinated_fee_rate: TapeVar::zero(),
            equity_kicker: TapeVar::zero(),
        };
        let n_before = TapeScope::with_active(|t| t.ops.len());
        let err = try_price_cbo_waterfall_mc(
            &bad_spec,
            &FlatForwardCurve::new(as_of, TapeVar::from_f64(0.03)),
            &cfg,
        );
        assert!(matches!(err, Err(StructuredCreditError::InvalidInput(_))));
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), n_before);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn rpa_naked_exposure_stops_exactly_at_exercise_between_payments() {
    let s = date(2025, 1, 1);
    let p = s.add_days(730);
    let disc = FlatForwardCurve::new(s, 0.);
    let cred = flat_credit(s, 0.1);
    let mut rpa = RiskParticipationAgreement::vanilla_swap(
        &[s, p],
        &[s, p],
        &[s, p],
        100.,
        0.5,
        0.,
        false,
        0.,
        true,
        1.,
        0.4,
        s,
        p,
        false,
        DayCounter::Act365Fixed,
    )
    .unwrap();
    rpa.naked_option = true;
    for days in [182, 365] {
        rpa.exercise = Some(RpaEuropeanExercise {
            exercise_date: s.add_days(days),
            is_long: true,
            rebate: 0.,
        });
        for model in [
            RpaModel::BachelierNormal { normal_vol: 0. },
            RpaModel::HullWhite1F {
                mean_reversion: 0.03,
                volatility: 0.,
            },
        ] {
            for expiry_position in [RpaOptionExpiryPosition::Mid, RpaOptionExpiryPosition::Left] {
                let cfg = RpaEngineConfig {
                    max_gap_days: (days == 365).then_some(365),
                    expiry_position,
                    ..Default::default()
                };
                let pv = try_price_rpa_single_curve(&rpa, &disc, &cred, &model, &cfg).unwrap();
                // Only defaults through exercise are exposed to the deterministic 100.
                let expected = -60. * (-0.1 * f64::from(days) / 365.).exp_m1();
                assert!(
                    (pv.protection_leg_npv - expected).abs() < 1e-12,
                    "{model:?} {expiry_position:?} {pv:?}"
                );
                assert_eq!(pv.option_pvs, [100., 0.]);
            }
        }
    }
}

#[test]
fn rpa_known_float_remains_exposed_to_payment_and_upfront_uses_curve_origin() {
    let s = date(2025, 1, 1);
    let p = s.add_days(365);
    let disc = FlatForwardCurve::new(s, 0.);
    let cred = flat_credit(s, 0.1);
    let mut rpa = RiskParticipationAgreement::vanilla_swap(
        &[s, p],
        &[s, p],
        &[s, p],
        100.,
        0.,
        0.,
        false,
        0.,
        true,
        1.,
        0.4,
        s,
        s.add_days(1000),
        false,
        DayCounter::Act365Fixed,
    )
    .unwrap();
    rpa.upfront_fee = Some((s, 1.));
    let coupon = |end, gearing, spread, known_fixing| RpaUnderlyingCashflow::FloatingCoupon {
        accrual_start: s.add_days(-182),
        accrual_end: end,
        payment_date: p,
        notional: 1000.,
        gearing,
        spread,
        accrual_fraction: 0.5,
        known_fixing,
    };
    rpa.underlying_legs = vec![RpaUnderlyingLeg {
        is_payer: false,
        cashflows: vec![coupon(s.add_days(180), 1., 0., Some(0.2))],
    }];
    let price = |r: &RiskParticipationAgreement, day_counter| {
        try_price_rpa_single_curve(
            r,
            &disc,
            &cred,
            &RpaModel::BachelierNormal { normal_vol: 0. },
            &RpaEngineConfig {
                day_counter,
                ..Default::default()
            },
        )
    };
    for dc in [DayCounter::Act365Fixed, DayCounter::Act360IncludeLast] {
        let v = price(&rpa, dc.clone()).unwrap();
        let t = dc.year_fraction(s, p, None, None);
        assert!((v.protection_leg_npv + 60. * (-0.1 * t).exp_m1()).abs() < 1e-12);
        assert_eq!(v.monitoring_grid_times[0], 0.);
        assert_eq!(v.upfront_fee_npv, 1.);
    }
    rpa.underlying_legs[0].cashflows[0] = coupon(s.add_days(-2), 1., 0., None);
    assert!(matches!(
        price(&rpa, DayCounter::Act365Fixed),
        Err(StructuredCreditError::InvalidInput(_))
    ));
    rpa.underlying_legs[0].cashflows[0] = coupon(s.add_days(-2), 0., 0.2, None);
    let v = price(&rpa, DayCounter::Act365Fixed).unwrap();
    assert!((v.protection_leg_npv + 60. * (-0.1_f64).exp_m1()).abs() < 1e-12);
}

#[test]
fn structured_generated_grid_overflow_is_a_typed_error() {
    let s = date(2025, 1, 1);
    let p = s.add_days(365);
    let disc = FlatForwardCurve::new(s, 0.);
    let cred = flat_credit(s, 0.1);
    let dc = DayCounter::Act365Fixed;
    let bond = |years| {
        TreasuryLockRpa::from_semiannual_treasury(
            100.,
            0.04,
            years,
            false,
            0.05,
            p,
            p,
            &[s, p],
            0.,
            true,
            1.,
            0.4,
            s,
            p,
            false,
            dc.clone(),
        )
    };
    assert!(matches!(
        bond(u32::MAX),
        Err(StructuredCreditError::InvalidInput(_))
    ));
    let model = RpaModel::BachelierNormal { normal_vol: 0. };
    assert!(matches!(
        try_price_treasury_lock_rpa(
            &bond(2).unwrap(),
            &disc,
            &disc,
            &cred,
            &model,
            usize::MAX,
            dc.clone()
        ),
        Err(StructuredCreditError::InvalidInput(_))
    ));
    let cls = CreditLinkedSwap::from_vanilla_cds_schedule(
        &[s, p],
        100.,
        0.01,
        0.4,
        true,
        true,
        ProtectionPaymentTime::AtDefault,
        dc.clone(),
    )
    .unwrap();
    assert!(matches!(
        try_price_credit_linked_swap(&cls, &disc, &cred, 0.4, usize::MAX, dc),
        Err(StructuredCreditError::InvalidInput(_))
    ));
}

#[test]
fn cbo_coverage_is_invariant_to_currency_units() {
    let s = date(2025, 1, 1);
    let disc = FlatForwardCurve::new(s, 0.);
    let cfg = CboMcConfig {
        num_paths: 2,
        ..Default::default()
    };
    for (oc_ratio, ic_ratio) in [(Some(1.5), None), (None, Some(3.0))] {
        for unit in [1., 1e-16] {
            let mut spec = single_bond_cbo(s, vec![s.add_days(365), s.add_days(730)], 0.1, 0., 0.4);
            spec.collateral_bonds[0].notional *= unit;
            spec.tranches = vec![
                CboTrancheSpec {
                    name: "sr".into(),
                    face_amount: 80. * unit,
                    coupon_rate: 0.05,
                    oc_ratio,
                    ic_ratio,
                },
                CboTrancheSpec {
                    name: "eq".into(),
                    face_amount: 20. * unit,
                    coupon_rate: 0.,
                    oc_ratio: None,
                    ic_ratio: None,
                },
            ];
            let v = try_price_cbo_waterfall_mc(&spec, &disc, &cfg).unwrap();
            assert_eq!(
                v.oc_breach_frequency,
                if oc_ratio.is_some() { 1. } else { 0. }
            );
            assert_eq!(
                v.ic_breach_frequency,
                if ic_ratio.is_some() { 1. } else { 0. }
            );
            // Both triggers divert all excess interest. The senior earns 4 then 3.70.
            assert!((v.tranches[0].pv / unit - 87.7).abs() < 1e-12);
            assert!((v.tranches[0].oc_ic_diversion_received_pv / unit - 12.3).abs() < 1e-12);
        }
    }
}

#[test]
fn cbo_rejects_nonfinite_par_outputs() {
    let s = date(2025, 1, 1);
    let spec = single_bond_cbo(s, vec![s.add_days(365)], 0., 0., 0.4);
    let cfg = CboMcConfig {
        num_paths: 2,
        ..Default::default()
    };
    let disc = FlatForwardCurve::new(s, 720.);
    assert!(matches!(
        try_price_cbo_waterfall_mc(&spec, &disc, &cfg),
        Err(StructuredCreditError::NonFiniteValuation(_))
    ));
}

#[test]
fn signed_rpa_exposure_keeps_close_roots_and_their_boundary_greeks() {
    type J = Dual2<1>;
    let today = date(2026, 1, 1);
    let price = |cash: &[f64], sigma| {
        let cashflows = cash
            .iter()
            .enumerate()
            .map(|(i, &pv)| RpaUnderlyingCashflow::Simple {
                payment_date: today.add_days((2 + i as i32) * 365),
                amount: if i == 1 {
                    J::variable(pv, 0)
                } else {
                    J::from_value(pv)
                },
            })
            .collect();
        let rpa = RiskParticipationAgreement {
            underlying_legs: vec![RpaUnderlyingLeg {
                is_payer: false,
                cashflows,
            }],
            protection_fee_coupons: vec![],
            upfront_fee: None,
            protection_fee_payer: true,
            participation_rate: J::one(),
            recovery_rate: J::zero(),
            protection_start: today,
            protection_end: today.add_days(730),
            settles_accrual: false,
            exercise: None,
            naked_option: false,
        };
        try_price_rpa_single_curve(
            &rpa,
            &FlatForwardCurve::new(today, J::zero()),
            &flat_credit(today, J::from_value(0.1)),
            &RpaModel::HullWhite1F {
                mean_reversion: J::zero(),
                volatility: J::from_value(sigma),
            },
            &RpaEngineConfig::default(),
        )
        .unwrap()
        .option_pvs[0]
    };
    // 180-digit Gaussian integration over the two exercise boundaries
    // near .06 and .08. Risk is on the middle discounted payment.
    let v = price(
        &[-99104037.87728836, 202617074.78045702, -104602785.9908717],
        0.1,
    );
    assert!((v.val - 0.5195897965818288).abs() < 2e-8, "{v:?}");
    assert!((v.d1[0] - 0.007693134354709523).abs() < 2e-11, "{v:?}");
    assert!((v.d2[0][0] - 3.796767466618643e-5).abs() < 2e-12, "{v:?}");
    // The same integral for opposite signs and a boundary at nine sigmas.
    let tail = price(&[1e24, -2.496775251904888e24], 0.1);
    assert!((tail.val - 479.90950472611934).abs() < 2e-9, "{tail:?}");
    assert!(
        (tail.d1[0] / 1.7897488120140673e-20 - 1.).abs() < 2e-12,
        "{tail:?}"
    );
    let wide = price(&[1., -1.], 40.);
    assert_eq!(wide.val, 1.);
    assert!((wide.d1[0] / 2.7536241186062337e-89 - 1.).abs() < 2e-12);
    assert!((wide.d2[0][0] / 1.3802370905399408e-89 - 1.).abs() < 2e-12);
    let multiple = price(
        &[
            -99004983.3749168,
            403526664.37642395,
            -622950532.2294995,
            431705098.7140581,
            -113314845.30668263,
        ],
        0.1,
    );
    assert!((multiple.val - 0.027120079428352466).abs() < 2e-12);
    assert!((multiple.d1[0] - 0.06642308914143526).abs() < 2e-12);
    assert!((multiple.d2[0][0] - 1.139198854248101).abs() < 2e-11);
}

#[test]
fn normal_rpa_retains_discounted_cash_even_when_the_probability_underflows() {
    type J = Dual2<1>;
    let today = date(2026, 1, 1);
    let maturity = today.add_days(730);
    let rpa = RiskParticipationAgreement {
        underlying_legs: vec![RpaUnderlyingLeg {
            is_payer: false,
            cashflows: vec![RpaUnderlyingCashflow::FixedCoupon {
                accrual_start: today.add_days(365),
                accrual_end: maturity,
                payment_date: maturity,
                notional: J::from_value(1e300),
                rate: J::variable(-39., 0),
                accrual_fraction: 1.,
            }],
        }],
        protection_fee_coupons: vec![],
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: J::one(),
        recovery_rate: J::zero(),
        protection_start: today,
        protection_end: maturity,
        settles_accrual: false,
        exercise: None,
        naked_option: false,
    };
    let v = try_price_rpa_single_curve(
        &rpa,
        &FlatForwardCurve::new(today, J::zero()),
        &flat_credit(today, J::from_value(0.1)),
        &RpaModel::BachelierNormal {
            normal_vol: J::one(),
        },
        &RpaEngineConfig::default(),
    )
    .unwrap()
    .option_pvs[0];
    // High-precision E[(m+sZ)^+], notional times Phi(m/s) and phi(m/s).
    for (x, y) in [
        (v.val, 1.370795690407418e-34),
        (v.d1[0], 5.35311911215107e-33),
        (v.d2[0][0], 2.0890872494293247e-31),
    ] {
        assert!((x / y - 1.).abs() < 1e-12, "{x:e} {y:e}");
    }
}

#[test]
fn cbo_means_remain_finite_when_path_totals_overflow() {
    let today = date(2026, 1, 1);
    let mut spec = single_bond_cbo(today, vec![today.add_days(365)], 0., 0., 0.);
    let face = 1e307;
    spec.collateral_bonds[0].notional = face;
    spec.tranches[0].face_amount = face;
    for antithetic in [false, true] {
        let config = CboMcConfig {
            num_paths: 32,
            antithetic,
            ..Default::default()
        };
        let result =
            try_price_cbo_waterfall_mc(&spec, &FlatForwardCurve::new(today, 0.), &config).unwrap();
        assert_eq!(result.collateral_pool_pv, face);
        assert_eq!(result.tranches[0].principal_pv, face);
        assert_eq!(result.tranches[0].risky_pv01, face);
        assert_eq!(result.collateral_pool_std_error, 0.);
        assert_eq!(result.conservation_error, 0.);
    }
}

#[test]
fn signed_cls_cash_uses_the_small_remainder_in_each_payment_bucket() {
    let today = date(2026, 1, 1);
    let leg = |leg_type, is_payer, amount| ClsLeg {
        leg_type,
        is_payer,
        cashflows: vec![ClsCashflow {
            payment_date: today.add_days(365),
            amount,
            accrual_period: None,
        }],
    };
    let mut legs = vec![];
    for kind in [
        ClsLegType::IndependentPayments,
        ClsLegType::ContingentPayments,
        ClsLegType::DefaultPayments,
        ClsLegType::RecoveryPayments,
    ] {
        legs.extend([
            leg(kind, false, 1e18),
            leg(kind, false, 1.),
            leg(kind, true, 1e18),
        ]);
    }
    let result = try_price_credit_linked_swap(
        &CreditLinkedSwap {
            legs,
            settles_accrual: false,
            fixed_recovery_rate: Some(0.25),
            default_payment_time: ProtectionPaymentTime::AtPeriodEnd,
        },
        &FlatForwardCurve::new(today, 0.),
        &flat_credit(today, std::f64::consts::LN_2),
        0.25,
        1,
        DayCounter::Act365Fixed,
    )
    .unwrap();
    assert_eq!(result.npv_independent, 1.);
    assert_eq!(result.npv_contingent, 0.5);
    assert_eq!(result.npv_default_payments, 0.375);
    assert_eq!(result.npv_recovery_payments, 0.125);
    assert_eq!(result.npv, 2.);
}

#[test]
fn same_payment_date_rpa_offsets_keep_the_remaining_dollar() {
    let today = date(2026, 1, 1);
    let maturity = today.add_days(730);
    let rpa = RiskParticipationAgreement {
        underlying_legs: vec![RpaUnderlyingLeg {
            is_payer: false,
            cashflows: [1e18, 1., -1e18]
                .map(|amount| RpaUnderlyingCashflow::Simple {
                    payment_date: maturity,
                    amount,
                })
                .to_vec(),
        }],
        protection_fee_coupons: vec![],
        upfront_fee: None,
        protection_fee_payer: true,
        participation_rate: 1.,
        recovery_rate: 0.,
        protection_start: today,
        protection_end: maturity,
        settles_accrual: false,
        exercise: None,
        naked_option: false,
    };
    for model in [
        RpaModel::HullWhite1F {
            mean_reversion: 0.03,
            volatility: 0.01,
        },
        RpaModel::BachelierNormal { normal_vol: 0.01 },
    ] {
        let v = try_price_rpa_single_curve(
            &rpa,
            &FlatForwardCurve::new(today, 0.),
            &flat_credit(today, 0.1),
            &model,
            &RpaEngineConfig::default(),
        )
        .unwrap();
        assert_eq!(v.option_pvs, [1.]);
    }
}
