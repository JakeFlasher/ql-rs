mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual2, Real, TapeScope};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, SwapValuationDates,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCoupon, IborCouponConvention, IndexMarket, SwapType,
};
use ql_rates::{
    DatedCapFloor, DatedCapFloorStrike, DatedCapFloorlet, DatedGsrModel, Gaussian1dCapFloorEngine,
    Gaussian1dCapFloorError, Gaussian1dJamshidianSwaptionEngine, GsrSwaptionHelper, OptionletModel,
    bracket_r_star,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn clean_ibor_6m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    )
}

fn build_leg_capfloor<T: Real>(
    start: Date,
    end: Date,
    ibor: Arc<RateIndex>,
    notional: f64,
    gearing: T,
    spread: T,
    strikes: DatedCapFloorStrike<T>,
) -> DatedCapFloor<T> {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let sched = ScheduleBuilder::new(start, end, Period::Months(6), cal)
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let coupons = sched
        .dates()
        .windows(2)
        .map(|w| DatedCapFloorlet {
            coupon: IborCoupon::resolve(
                ibor.clone(),
                w[0],
                w[1],
                w[1],
                DayCounter::Act365Fixed,
                None,
                Default::default(),
            )
            .unwrap(),
            notional,
            gearing,
            spread,
            strikes,
            timing: None,
        })
        .collect();
    DatedCapFloor::new(coupons).unwrap()
}

#[test]
fn gaussian1d_capfloor_multi_curve_neg_gearing_and_seasoned_match_cpp_156c70ecb() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let disc_curve = FlatForwardCurve::new(ref_date, 0.025_f64);
    let fwd_curve = FlatForwardCurve::new(ref_date, 0.032_f64);
    let ibor = clean_ibor_6m();

    let step_dates = vec![ymd(2025, 6, 14), ymd(2026, 6, 14)];
    let gsr = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        step_dates,
        vec![0.009, 0.012, 0.014],
        vec![0.02, 0.04, 0.06],
        20.0,
    )
    .unwrap();
    let engine = Gaussian1dCapFloorEngine::default();
    let dates = SwapValuationDates::at(ref_date);

    let empty_fix = IndexFixings::empty(&ibor);
    let market = IndexMarket {
        as_of: ref_date,
        history: &empty_fix,
        policy: FixingPolicy::default(),
        forward: &fwd_curve,
        curve_clock: &dc,
    };

    // Standard multi-curve cap, floor, collar against C++ QuantLib 156c70ecb
    let cap = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        1.0,
        0.0,
        DatedCapFloorStrike::Cap(0.032),
    );
    let flr = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        1.0,
        0.0,
        DatedCapFloorStrike::Floor(0.028),
    );
    let col = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        1.0,
        0.0,
        DatedCapFloorStrike::Collar {
            cap: 0.038,
            floor: 0.024,
        },
    );
    near(
        engine
            .price(&cap, &gsr, &market, &disc_curve, &dc, dates)
            .unwrap()
            .npv,
        15.09681046312268,
        1e-9,
    );
    near(
        engine
            .price(&flr, &gsr, &market, &disc_curve, &dc, dates)
            .unwrap()
            .npv,
        9.569067096333303,
        1e-9,
    );
    near(
        engine
            .price(&col, &gsr, &market, &disc_curve, &dc, dates)
            .unwrap()
            .npv,
        2.005411865659422,
        1e-9,
    );

    // Positive gearing + spread
    let cap_pos = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        1.5,
        0.002,
        DatedCapFloorStrike::Cap(0.052),
    );
    near(
        engine
            .price(&cap_pos, &gsr, &market, &disc_curve, &dc, dates)
            .unwrap()
            .npv,
        19.89062939974878,
        1e-9,
    );

    // #3055 (`e4d96a775`) negatively-geared cap, floor, and collar
    let cap_neg = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        -1.25,
        0.06,
        DatedCapFloorStrike::Cap(0.030),
    );
    let flr_neg = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        -1.25,
        0.06,
        DatedCapFloorStrike::Floor(0.015),
    );
    let col_neg = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2027, 12, 14),
        ibor.clone(),
        1000.0,
        -1.25,
        0.06,
        DatedCapFloorStrike::Collar {
            cap: 0.030,
            floor: 0.015,
        },
    );
    let v_cap_neg = engine
        .price(&cap_neg, &gsr, &market, &disc_curve, &dc, dates)
        .unwrap()
        .npv;
    let v_flr_neg = engine
        .price(&flr_neg, &gsr, &market, &disc_curve, &dc, dates)
        .unwrap()
        .npv;
    let v_col_neg = engine
        .price(&col_neg, &gsr, &market, &disc_curve, &dc, dates)
        .unwrap()
        .npv;
    near(v_cap_neg, 7.750501791502519, 1e-9);
    near(v_flr_neg, 12.65759262072616, 1e-9);
    near(v_col_neg, -4.907090829223646, 1e-9);
    near(v_col_neg, v_cap_neg - v_flr_neg, 1e-12);

    // `1da5678af` discounted already-fixed seasoned caplet on reference date (0.042 > 0.030)
    let hist = IndexFixings::try_new(&ibor, vec![(ref_date, 0.042)]).unwrap();
    let seasoned_market = IndexMarket {
        as_of: ref_date,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &fwd_curve,
        curve_clock: &dc,
    };
    let seasoned_cap = build_leg_capfloor(
        ref_date,
        ymd(2026, 6, 14),
        ibor,
        1000.0,
        1.0,
        0.0,
        DatedCapFloorStrike::Cap(0.030),
    );
    near(
        engine
            .price(
                &seasoned_cap,
                &gsr,
                &seasoned_market,
                &disc_curve,
                &dc,
                dates,
            )
            .unwrap()
            .npv,
        13.01951869816381,
        1e-9,
    );
}

#[test]
fn jamshidian_deep_wing_bracketing_3072_and_ad_hessians() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let ibor = clean_ibor_6m();
    let cal = Arc::new(BitsetCalendar::null_calendar());

    // Direct test of `bracket_r_star` outside `[-8, 8]` (#3072 `e8e23873d`)
    let (lo, hi) = bracket_r_star(|z| 25.5 - 0.5 * z, -8.0, 8.0).unwrap();
    assert!(lo <= 51.0 && 51.0 <= hi);

    let gsr_low = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![0.0015, 0.0015],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();
    let jam = Gaussian1dJamshidianSwaptionEngine::default();

    let fixed_sched = ScheduleBuilder::new(
        ymd(2026, 6, 14),
        ymd(2029, 6, 14),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let float_sched = ScheduleBuilder::new(
        ymd(2026, 6, 14),
        ymd(2029, 6, 14),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let swap = DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1000.0,
            index: ibor.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    // Exact analytical Jamshidian values from C++ QuantLib 156c70ecb
    // (`Gaussian1dJamshidianSwaptionEngine` #3072 on deep wings; `JamshidianSwaptionEngine` exact analytical ZCB option at 0.03 = 2.817232600592957)
    for (deep_k, cpp_npv) in [
        (-0.12, 400.7887793369595),
        (0.03, 2.817232600592957),
        (0.25, 0.0),
    ] {
        let v_jam = jam
            .price(&swap, ymd(2026, 6, 14), deep_k, &gsr_low, &curve, &dc)
            .unwrap();
        near(v_jam, cpp_npv, 5e-8);

        // Also check GsrSwaptionHelper (#3072 upgraded `model_value_general`) agrees identically!
        let helper = GsrSwaptionHelper::from_swap(
            &swap,
            ymd(2026, 6, 14),
            Some(deep_k),
            1000.0,
            Some(SwapType::Payer),
            OptionletModel::Normal,
            0.25,
            &curve,
            &dc,
            &curve,
            &dc,
            &dc,
            &dc,
        )
        .unwrap();
        near(helper.model_value(&gsr_low).unwrap(), cpp_npv, 5e-8);
    }

    // Dual2 Hessian check on Gaussian1dCapFloorEngine
    let eval_d2 = |[r, sig]: [Dual2<2>; 2]| {
        let c = FlatForwardCurve::new(ref_date, r);
        let m = DatedGsrModel::new(
            ref_date,
            dc.clone(),
            vec![ymd(2025, 6, 14)],
            vec![sig, sig],
            vec![Dual2::from_value(0.03), Dual2::from_value(0.03)],
            20.0,
        )
        .unwrap();
        let fix = IndexFixings::empty(&ibor);
        let mkt = IndexMarket {
            as_of: ref_date,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &c,
            curve_clock: &dc,
        };
        let cf = build_leg_capfloor(
            ymd(2024, 12, 14),
            ymd(2026, 12, 14),
            ibor.clone(),
            1000.0,
            Dual2::from_value(1.0),
            Dual2::from_value(0.0),
            DatedCapFloorStrike::Cap(Dual2::from_value(0.031)),
        );
        Gaussian1dCapFloorEngine::default()
            .price(&cf, &m, &mkt, &c, &dc, SwapValuationDates::at(ref_date))
            .unwrap()
            .npv
    };
    let jet = eval_d2([Dual2::variable(0.03, 0), Dual2::variable(0.011, 1)]);
    let h = 1e-5;
    let vp = eval_d2([Dual2::from_value(0.03 + h), Dual2::from_value(0.011)]).val;
    let vm = eval_d2([Dual2::from_value(0.03 - h), Dual2::from_value(0.011)]).val;
    near(jet.d1[0], (vp - vm) / (2.0 * h), 1e-5);
    near(jet.d2[0][0], (vp - 2.0 * jet.val + vm) / (h * h), 1e-2);

    // ArenaTape rollback_on_err check
    let guard = TapeScope::guard();
    let tv = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());
    let c_tv = FlatForwardCurve::new(ref_date, tv);
    let m_tv = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.01),
        ],
        vec![
            ql_ad::TapeVar::from_f64(0.03),
            ql_ad::TapeVar::from_f64(0.03),
        ],
        20.0,
    )
    .unwrap();
    let fix = IndexFixings::empty(&ibor);
    let mkt_tv = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &c_tv,
        curve_clock: &dc,
    };
    let cf_tv = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2025, 12, 14),
        ibor,
        1000.0,
        ql_ad::TapeVar::from_f64(1.0),
        ql_ad::TapeVar::from_f64(0.0),
        DatedCapFloorStrike::Cap(ql_ad::TapeVar::from_f64(0.03)),
    );
    let bad_eng = Gaussian1dCapFloorEngine::new(1, 7.0, ql_rates::MfPayoffExtrapolation::Cubic);
    assert!(matches!(
        bad_eng.price(
            &cf_tv,
            &m_tv,
            &mkt_tv,
            &c_tv,
            &dc,
            SwapValuationDates::at(ref_date)
        ),
        Err(Gaussian1dCapFloorError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn gsr_helper_zero_knot_root_extreme_ift_bracket_bisection_and_jamshidian_mf() {
    use ql_ad::Dual;
    use ql_curves::YieldTermStructure;
    use ql_instruments::IborCouponForecast;
    use ql_rates::{
        DatedMarkovFunctional, DatedSwapIndex, DatedSwapIndexTerms, DatedSwaptionSettlement,
        Gaussian1dRateModel, HwFitObjective, MfModelSettings, MfSmileSource,
    };

    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let cal = Arc::new(BitsetCalendar::null_calendar());

    // 1. `bracket_r_star`: bisects 16 steps into an overflow boundary & preserves `min < max` on same-sign bounds
    let (lo_ovf, hi_ovf) = bracket_r_star(
        |z| {
            if z < -50.0 { f64::INFINITY } else { z + 42.0 }
        },
        -8.0,
        8.0,
    )
    .unwrap();
    assert!(lo_ovf <= -42.0 && -42.0 <= hi_ovf && lo_ovf > -50.0);

    let (lo_pos, hi_pos) = bracket_r_star(
        |z| {
            if z > 8.0 { f64::INFINITY } else { z - 4.5 }
        },
        2.0,
        20.0,
    )
    .unwrap();
    assert!(lo_pos < hi_pos && lo_pos <= 4.5 && 4.5 <= hi_pos);

    // 2. Multi-curve single-period swap with exact root on interior scan knot `z = 0.0`,
    // plus extreme deep-OTM/ITM strikes with `|root| > 38.0` under `Dual` AD.
    let fixed_1p = ScheduleBuilder::new(
        ymd(2025, 6, 14),
        ymd(2025, 12, 14),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let swap_1p = DatedIborSwap::from_schedules(
        &fixed_1p,
        &fixed_1p,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1000.0,
            index: ibor.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(6),
            fixed_clock: dc.clone(),
            float_clock: dc.clone(),
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    // At z = 0 under expiry-forward measure, P_f(t_e, t_s)/P_f(t_e, t_p) = (df_f(s)/df_f(p)) * exp(-0.5 * (g_p^2 - g_s^2) * y_e).
    // With `t_s == t_e` (`g_s == 0`), `U(0) == 0` iff `strike == (df_f(s)/df_f(p) * exp(-0.5 * g_p^2 * y_e) - 1) / tau`.
    let gsr_mc0 =
        DatedGsrModel::new(ref_date, dc.clone(), vec![], vec![0.012], vec![0.03], 20.0).unwrap();
    let te = gsr_mc0.time_from_reference(ymd(2025, 6, 14)).unwrap();
    let tp = gsr_mc0.time_from_reference(ymd(2025, 12, 14)).unwrap();
    let ye = gsr_mc0.state_variance(te);
    let gp = gsr_mc0.g_factor(te, tp);
    let tau = dc.year_fraction(ymd(2025, 6, 14), ymd(2025, 12, 14), None, None);
    let fwd_c0 = FlatForwardCurve::new(ref_date, 0.035_f64);
    let k_knot0 = ((fwd_c0.discount_factor(te) / fwd_c0.discount_factor(tp))
        * (-0.5 * gp * gp * ye).exp()
        - 1.0)
        / tau;

    let eval_mc_helper = |rf: Dual<2>, sig: Dual<2>, strike: f64| {
        let fc = FlatForwardCurve::new(ref_date, rf);
        let dc_curve = FlatForwardCurve::new(ref_date, Dual::from_value(0.02));
        let m = DatedGsrModel::new(
            ref_date,
            dc.clone(),
            vec![],
            vec![sig],
            vec![Dual::from_value(0.03)],
            20.0,
        )
        .unwrap();
        let h = GsrSwaptionHelper::from_swap(
            &swap_1p,
            ymd(2025, 6, 14),
            Some(Dual::from_value(strike)),
            Dual::from_value(1000.0),
            Some(SwapType::Payer),
            OptionletModel::Normal,
            Dual::from_value(0.01),
            &dc_curve,
            &dc,
            &fc,
            &dc,
            &dc,
            &dc,
        )
        .unwrap();
        h.model_value(&m).unwrap()
    };

    let v_knot = eval_mc_helper(Dual::variable(0.035, 0), Dual::variable(0.012, 1), k_knot0);
    let eps = 1e-6;
    let v_fp = eval_mc_helper(
        Dual::from_value(0.035 + eps),
        Dual::from_value(0.012),
        k_knot0,
    )
    .val;
    let v_fm = eval_mc_helper(
        Dual::from_value(0.035 - eps),
        Dual::from_value(0.012),
        k_knot0,
    )
    .val;
    near(v_knot.d[0], (v_fp - v_fm) / (2.0 * eps), 1e-5);

    // Extreme `|root| > 38` strike on multi-curve helper succeeds cleanly under `Dual`
    let v_extreme_otm = eval_mc_helper(Dual::variable(0.035, 0), Dual::from_value(0.0005), 0.20);
    near(v_extreme_otm.val, 0.0, 1e-14);
    near(v_extreme_otm.d[0], 0.0, 1e-14);
    let v_extreme_itm = eval_mc_helper(Dual::variable(0.035, 0), Dual::from_value(0.0005), -0.10);
    let itm_p = eval_mc_helper(
        Dual::from_value(0.035 + eps),
        Dual::from_value(0.0005),
        -0.10,
    )
    .val;
    let itm_m = eval_mc_helper(
        Dual::from_value(0.035 - eps),
        Dual::from_value(0.0005),
        -0.10,
    )
    .val;
    assert!(v_extreme_itm.val > 50.0, "got {v_extreme_itm:?}");
    near(v_extreme_itm.d[0], (itm_p - itm_m) / (2.0 * eps), 1e-4);

    // 3. `Gaussian1dJamshidianSwaptionEngine` validates `(integration_points, std_devs)` and honors
    // them on `DatedMarkovFunctional`
    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "CleanSwap1Y".into(),
            tenor: Period::Years(2),
            fixing_days: 0,
            fixing_calendar: cal.clone(),
            fixed_leg_tenor: Period::Months(6),
            fixed_leg_convention: BusinessDayConvention::Unadjusted,
            fixed_leg_clock: dc.clone(),
            ibor_index: ibor.clone(),
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .unwrap();
    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &fwd_c0,
        dc.clone(),
        0.02,
        vec![],
        vec![0.011],
        &[(
            ymd(2025, 6, 14),
            Period::Months(6),
            MfSmileSource::flat_black(0.20),
        )],
        &swap_idx,
        MfModelSettings::default()
            .with_y_grid_points(32)
            .with_y_std_devs(7.0),
    )
    .unwrap();
    assert!(matches!(
        Gaussian1dJamshidianSwaptionEngine::new(1, 7.0).price(
            &swap_1p,
            ymd(2025, 6, 14),
            0.035,
            &mf,
            &fwd_c0,
            &dc
        ),
        Err(Gaussian1dCapFloorError::InvalidTerms)
    ));
    let jam_coarse = Gaussian1dJamshidianSwaptionEngine::new(3, 3.0)
        .price(&swap_1p, ymd(2025, 6, 14), 0.035, &mf, &fwd_c0, &dc)
        .unwrap();
    let jam_fine = Gaussian1dJamshidianSwaptionEngine::new(64, 7.0)
        .price(&swap_1p, ymd(2025, 6, 14), 0.035, &mf, &fwd_c0, &dc)
        .unwrap();
    assert!((jam_coarse - jam_fine).abs() > 1e-6);
    let fix = IndexFixings::empty(&ibor);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd_c0,
        curve_clock: &dc,
    };
    let eu_mf = mf
        .price_european_swaption(
            &swap_1p,
            ymd(2025, 6, 14),
            0.035,
            0.0,
            DatedSwaptionSettlement::Physical,
            &mkt,
            &fwd_c0,
            &dc,
            64,
            7.0,
        )
        .unwrap();
    near(jam_fine, eu_mf, 1e-5);

    // 4. `ArenaTape` `rollback_on_err` on `GsrSwaptionHelper` & `Gaussian1dRateModel` on `DatedGsrModel`
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let c_tv = FlatForwardCurve::new(ref_date, r_tv);
    let m_tv = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![],
        vec![ql_ad::TapeVar::from_f64(0.0001)],
        vec![ql_ad::TapeVar::from_f64(0.03)],
        20.0,
    )
    .unwrap();
    let helper_tv = GsrSwaptionHelper::from_swap(
        &swap_1p,
        ymd(2025, 6, 14),
        Some(ql_ad::TapeVar::from_f64(0.03)),
        ql_ad::TapeVar::from_f64(1000.0),
        Some(SwapType::Payer),
        OptionletModel::Normal,
        ql_ad::TapeVar::from_f64(0.01),
        &c_tv,
        &dc,
        &c_tv,
        &dc,
        &dc,
        &dc,
    )
    .unwrap();
    let neg_npv = r_tv * ql_ad::TapeVar::from_f64(-1.0);
    let before = TapeScope::with_active(|t| t.len());
    assert!(helper_tv.implied_volatility(neg_npv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let deep_otm_tv = GsrSwaptionHelper::from_swap(
        &swap_1p,
        ymd(2025, 6, 14),
        Some(ql_ad::TapeVar::from_f64(0.10)),
        ql_ad::TapeVar::from_f64(1000.0),
        Some(SwapType::Payer),
        OptionletModel::Normal,
        ql_ad::TapeVar::from_f64(0.01),
        &c_tv,
        &dc,
        &c_tv,
        &dc,
        &dc,
        &dc,
    )
    .unwrap();
    let before2 = TapeScope::with_active(|t| t.len());
    assert!(
        deep_otm_tv
            .residual(&m_tv, HwFitObjective::ImpliedVolatility)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);
    assert!(
        Gaussian1dRateModel::zerobond_model(&m_tv, ymd(2025, 12, 14), ymd(2025, 6, 14), r_tv)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn jamshidian_swaption_handles_floating_stub_before_fixed_start_and_exact_dual2_hessian() {
    use ql_curves::YieldTermStructure;
    use ql_rates::Gaussian1dRateModel;
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let ibor = clean_ibor_6m();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };

    // Floating starts at 2025-06-14 (exercise), while fixed starts at 2026-06-14 (mismatched front stub).
    let exercise = ymd(2025, 6, 14);
    let fixed_sched = ScheduleBuilder::new(
        ymd(2026, 6, 14),
        ymd(2028, 6, 14),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let float_sched =
        ScheduleBuilder::new(exercise, ymd(2028, 6, 14), Period::Months(6), cal.clone())
            .convention(BusinessDayConvention::Unadjusted)
            .termination_convention(BusinessDayConvention::Unadjusted)
            .rule(DateGenerationRule::Forward)
            .build();
    let stub_swap = DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1000.0,
            index: ibor.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: dc.clone(),
            float_clock: dc.clone(),
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    let curve = FlatForwardCurve::new(ref_date, 0.035);
    let gsr =
        DatedGsrModel::new(ref_date, dc.clone(), vec![], vec![0.012], vec![0.03], 10.0).unwrap();
    let jam = Gaussian1dJamshidianSwaptionEngine::default();
    let k_fix = 0.045;
    let v_jam = jam
        .price(&stub_swap, exercise, k_fix, &gsr, &curve, &dc)
        .unwrap();

    // Direct single-curve expectation E^{T*}[max(V_float(T_e, y) - V_fixed(T_e, y), 0) / N(T_e, y)] * P(0, T*)
    // via dense midpoint quadrature on [-8, 8] so the payoff kink is resolved to < 1e-6.
    let p0_t_star = curve.discount_factor(gsr.forward_measure_time());
    let n_quad = 4000usize;
    let y_lo = -8.0_f64;
    let y_hi = 8.0_f64;
    let dy = (y_hi - y_lo) / n_quad as f64;
    let mut v_ref = 0.0;
    for k in 0..n_quad {
        let y = y_lo + (k as f64 + 0.5) * dy;
        let phi = (-0.5 * y * y).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let p_start = gsr
            .zerobond_at_dates(&curve, &dc, exercise, exercise, y)
            .unwrap();
        let p_end = gsr
            .zerobond_at_dates(&curve, &dc, exercise, ymd(2028, 6, 14), y)
            .unwrap();
        let float_val = 1000.0 * (p_start - p_end);
        let fixed_val: f64 = stub_swap
            .fixed_leg()
            .iter()
            .map(|f| {
                let p = gsr
                    .zerobond_at_dates(&curve, &dc, exercise, f.payment_date, y)
                    .unwrap();
                k_fix * 1000.0 * f.fraction * p
            })
            .sum();
        let num = Gaussian1dRateModel::numeraire_on_curve(&gsr, &curve, &dc, exercise, y).unwrap();
        v_ref += phi * dy * (float_val - fixed_val).max(0.0) / num;
    }
    v_ref *= p0_t_star;
    near(v_jam, v_ref, 1e-5);

    // Exact 2nd-order IFT Dual2 Hessian on DatedGsrModel wrt (fixed_rate, flat_rate).
    let aligned_fixed =
        ScheduleBuilder::new(exercise, ymd(2028, 6, 14), Period::Years(1), cal.clone())
            .convention(BusinessDayConvention::Unadjusted)
            .termination_convention(BusinessDayConvention::Unadjusted)
            .rule(DateGenerationRule::Forward)
            .build();
    let aligned_swap = DatedIborSwap::from_schedules(
        &aligned_fixed,
        &float_sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1000.0,
            index: ibor,
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: dc.clone(),
            float_clock: dc.clone(),
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    let eval_d2 = |[k, r]: [Dual2<2>; 2]| {
        let c = FlatForwardCurve::new(ref_date, r);
        let m = DatedGsrModel::new(
            ref_date,
            dc.clone(),
            vec![],
            vec![Dual2::from_value(0.012)],
            vec![Dual2::from_value(0.03)],
            10.0,
        )
        .unwrap();
        jam.price(&aligned_swap, exercise, k, &m, &c, &dc).unwrap()
    };
    let jet = eval_d2([Dual2::variable(0.035, 0), Dual2::variable(0.035, 1)]);
    let h = 1e-4;
    for idx in 0..2 {
        let bump = |z: f64| {
            if idx == 0 {
                eval_d2([Dual2::from_value(0.035 + z), Dual2::from_value(0.035)]).val
            } else {
                eval_d2([Dual2::from_value(0.035), Dual2::from_value(0.035 + z)]).val
            }
        };
        let fp1 = bump(h);
        let fm1 = bump(-h);
        let fp2 = bump(2.0 * h);
        let fm2 = bump(-2.0 * h);
        let fd1 = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
        let fd2 = (-fp2 + 16.0 * fp1 - 30.0 * jet.val + 16.0 * fm1 - fm2) / (12.0 * h * h);
        near(jet.d1[idx], fd1, 1e-5);
        near(jet.d2[idx][idx], fd2, 1e-6 * fd2.abs().max(1.0));
    }
}
