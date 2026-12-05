#![allow(clippy::excessive_precision)]

use ql_ad::{ArenaTape, Dual2, Real, TapeScope, TapeVar};
use ql_credit::{DefaultCurveTarget, PiecewiseDefaultCurve, SurvivalProbabilityCurve};
use ql_curves::{
    DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment,
    SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    BuiltOisSwap, DatedIborSwap, DatedIborSwapTerms, DatedOisTerms, IborCouponConvention,
    IndexMarket, OisMaturity, OisSwapBuilder, OvernightConvention, OvernightMarket, SwapType,
};
use ql_portfolio::{
    CounterpartyAdjSwapEngine, CvaCreditLeg, CvaSwapEngineError, CvaSwapletConvention,
    CvaSwaptionletModel,
};
use ql_rates::DatedGsrModel;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: got {actual:.16e}, want {expected:.16e}, diff {diff:.3e} > tol {tol:.3e}"
    );
}

fn euribor_3m(cal: &Arc<BitsetCalendar>) -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "Euribor3M",
            Period::Months(3),
            cal.clone(),
            2,
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    )
}

fn estr_index() -> Arc<RateIndex> {
    Arc::new(RateIndex::estr())
}

#[test]
fn counterparty_adj_swap_engine_matches_quantlib_156c70ecb_cvairs_oracle() {
    let cal = Arc::new(BitsetCalendar::target());
    let today = Date::from_ymd(2004, 3, 10).unwrap();
    let spot = Date::from_ymd(2004, 3, 12).unwrap(); // QuantLib serial 38058
    let yts_dc = DayCounter::ActActIsda;

    // Exact pillar serials and discount factors from C++ QuantLib 156c70ecb PiecewiseYieldCurve<Discount, LogLinear>:
    let pillars: &[(i32, f64)] = &[
        (39884, 0.85067721723079714),
        (41710, 0.6606164503425882),
        (43536, 0.50039025897897849),
        (45363, 0.37564945944753197),
        (47189, 0.28456130938338792),
        (49016, 0.21926906385226438),
    ];
    let mut times = Vec::with_capacity(pillars.len());
    let mut dfs = Vec::with_capacity(pillars.len());
    for &(serial, df) in pillars {
        let d = Date::from_days(spot.days() + (serial - 38058));
        times.push(yts_dc.year_fraction(spot, d, None, None));
        dfs.push(df);
    }
    let swap_ts = DiscountCurve::try_new(spot, times, dfs).unwrap();

    // Credit curves (`InterpolatedHazardRateCurve<BackwardFlat>` on Act/360 from today):
    let default_tenors_m = [12, 36, 60, 84, 120, 180, 240, 300, 360];
    let med_h = [
        0.0202, 0.0231, 0.0266, 0.0278, 0.0349, 0.0349, 0.0349, 0.0349, 0.0349,
    ];
    let low_h = [
        0.0036, 0.0065, 0.0099, 0.0111, 0.0177, 0.0177, 0.0177, 0.0177, 0.0177,
    ];
    let def_dates: Vec<Date> = default_tenors_m
        .iter()
        .map(|&m| {
            cal.try_advance(
                today,
                Period::Months(m),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
        })
        .collect();
    let cred_dc = DayCounter::Act360;
    let dts_med = PiecewiseDefaultCurve::try_new(
        today,
        cred_dc.clone(),
        DefaultCurveTarget::BackwardFlatHazard,
        def_dates.clone(),
        med_h.to_vec(),
    )
    .unwrap();
    let dts_low = PiecewiseDefaultCurve::try_new(
        today,
        cred_dc.clone(),
        DefaultCurveTarget::BackwardFlatHazard,
        def_dates,
        low_h.to_vec(),
    )
    .unwrap();

    // 10Y EUR Payer Swap (`CVAIRS.cpp` / `oracle_ref.cpp`):
    let index = euribor_3m(&cal);
    let end = Date::from_ymd(2014, 3, 12).unwrap();
    let sched = ScheduleBuilder::new(spot, end, Period::Months(3), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let swap10 = DatedIborSwap::from_schedules(
        &sched,
        &sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 100.0,
            index: index.clone(),
            fixed_tenor: Period::Months(3),
            float_tenor: Period::Months(3),
            fixed_clock: yts_dc.clone(),
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    let fixings = IndexFixings::empty(&index);
    let mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &swap_ts,
        curve_clock: &yts_dc,
    };
    let val_dates = SwapValuationDates {
        settlement: spot,
        npv_date: spot,
        include_settlement_payments: false,
    };
    let ql_conv = CvaSwapletConvention::quantlib_for_currency(index.clone(), *b"EUR", 10).unwrap();

    let ctpty_leg = CvaCreditLeg::independent(&dts_med, &cred_dc, 0.35);
    let inv_leg = CvaCreditLeg::independent(&dts_low, &cred_dc, 0.40);

    // 1. Unilateral Black (`vol = 0.15`):
    let uni_black = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::black(0.15))
        .with_convention(ql_conv.clone())
        .price_ibor_swap_unilateral(
            &swap10, &mkt, &swap_ts, &yts_dc, val_dates, 0.04074, 1.0, 0.0, &ctpty_leg,
        )
        .unwrap();
    assert_close(
        uni_black.base_swap_npv,
        -2.6567192890070146e-11,
        1e-12,
        "RF NPV",
    );
    assert_close(
        uni_black.base_fair_rate,
        0.040739999999968107,
        1e-13,
        "RF fair",
    );
    assert_eq!(uni_black.dva, 0.0);
    assert_close(
        uni_black.npv,
        -0.46811202031583315,
        1e-12,
        "SWAP10_CVA_UNI_BLACK npv",
    );
    assert_close(
        uni_black.fair_rate,
        0.040178072831552877,
        1e-13,
        "SWAP10_CVA_UNI_BLACK fair",
    );

    // 2. Bilateral Black (`vol = 0.15`):
    let bi_black = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::black(0.15))
        .with_convention(ql_conv.clone())
        .price_ibor_swap(
            &swap10,
            &mkt,
            &swap_ts,
            &yts_dc,
            val_dates,
            0.04074,
            1.0,
            0.0,
            &ctpty_leg,
            Some(&inv_leg),
        )
        .unwrap();
    assert_close(
        bi_black.npv,
        -0.42229428228121019,
        1e-12,
        "SWAP10_CVA_BI_BLACK npv",
    );
    assert_close(
        bi_black.fair_rate,
        0.040233072982544679,
        1e-13,
        "SWAP10_CVA_BI_BLACK fair",
    );
    assert!(bi_black.cva > 0.0 && bi_black.dva > 0.0);
    assert_close(bi_black.cva, uni_black.cva, 1e-14, "CVA unchanged by DVA");

    // 3. Bilateral Bachelier (`vol = 0.0060`):
    let bi_bach = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::bachelier(0.0060))
        .with_convention(ql_conv.clone())
        .price_ibor_swap(
            &swap10,
            &mkt,
            &swap_ts,
            &yts_dc,
            val_dates,
            0.04074,
            1.0,
            0.0,
            &ctpty_leg,
            Some(&inv_leg),
        )
        .unwrap();
    assert_close(
        bi_bach.npv,
        -0.41016328827308435,
        1e-12,
        "SWAP10_CVA_BI_BACH npv",
    );
    assert_close(
        bi_bach.fair_rate,
        0.040247635170263842,
        1e-13,
        "SWAP10_CVA_BI_BACH fair",
    );

    // 4. Bilateral Hull–White 1F (`a = 0.03, sigma = 0.0075` Jamshidian):
    let bi_hw = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::hull_white(0.03, 0.0075))
        .with_convention(ql_conv)
        .price_ibor_swap(
            &swap10,
            &mkt,
            &swap_ts,
            &yts_dc,
            val_dates,
            0.04074,
            1.0,
            0.0,
            &ctpty_leg,
            Some(&inv_leg),
        )
        .unwrap();
    assert_close(
        bi_hw.npv,
        -0.42506103605513024,
        1e-9,
        "SWAP10_CVA_BI_HW npv",
    );
    assert_close(
        bi_hw.fair_rate,
        0.04022975173881136,
        2e-12,
        "SWAP10_CVA_BI_HW fair",
    );
}

#[test]
fn bilateral_symmetry_wwr_scaling_multicurve_ibor_and_ois_cva_invariants() {
    let cal = Arc::new(BitsetCalendar::target());
    let today = Date::from_ymd(2025, 4, 15).unwrap();
    let spot = Date::from_ymd(2025, 4, 17).unwrap();
    let dc = DayCounter::Act365Fixed;

    // Multi-curve setup: OIS discounting at 2.8% + Euribor3M forwarding at 3.4%!
    let ois_disc = FlatForwardCurve::new(spot, 0.028);
    let ibor_fwd = FlatForwardCurve::new(spot, 0.034);
    let c_a = SurvivalProbabilityCurve::new(today, vec![2.0, 5.0, 10.0], vec![0.015, 0.020, 0.025]);
    let c_b = SurvivalProbabilityCurve::new(today, vec![2.0, 5.0, 10.0], vec![0.006, 0.009, 0.012]);

    let index = euribor_3m(&cal);
    let end = Date::from_ymd(2030, 4, 17).unwrap();
    let fix_sched = ScheduleBuilder::new(spot, end, Period::Years(1), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    let flt_sched = ScheduleBuilder::new(spot, end, Period::Months(3), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };

    let build_swap = |side: SwapType| {
        DatedIborSwap::from_schedules(
            &fix_sched,
            &flt_sched,
            DatedIborSwapTerms {
                side,
                notional: 1_000_000.0,
                index: index.clone(),
                fixed_tenor: Period::Years(1),
                float_tenor: Period::Months(3),
                fixed_clock: DayCounter::Thirty360(ql_time::Thirty360Convention::BondBasis),
                float_clock: DayCounter::Act360,
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap()
    };

    let payer = build_swap(SwapType::Payer);
    let receiver = build_swap(SwapType::Receiver);
    let fixings = IndexFixings::empty(&index);
    let mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &ibor_fwd,
        curve_clock: &dc,
    };
    let val_dates = SwapValuationDates {
        settlement: spot,
        npv_date: spot,
        include_settlement_payments: false,
    };

    let leg_a = CvaCreditLeg::independent(&c_a, &dc, 0.40);
    let leg_b = CvaCreditLeg::independent(&c_b, &dc, 0.35);

    // Check exact bilateral anti-symmetry across ShiftedBlack, Bachelier, and multi-curve Gsr1F!
    let gsr = DatedGsrModel::new(
        spot,
        dc.clone(),
        vec![Date::from_ymd(2027, 4, 17).unwrap()],
        vec![0.0070, 0.0085],
        vec![0.03],
        8.0,
    )
    .unwrap();
    for model in [
        CvaSwaptionletModel::shifted_black(0.18, 0.02),
        CvaSwaptionletModel::bachelier(0.0065),
        CvaSwaptionletModel::Gsr1F(gsr),
    ] {
        let eng = CounterpartyAdjSwapEngine::new(model);
        let res_p = eng
            .price_ibor_swap(
                &payer,
                &mkt,
                &ois_disc,
                &dc,
                val_dates,
                0.036,
                1.0,
                0.001,
                &leg_a,
                Some(&leg_b),
            )
            .unwrap();
        let res_r = eng
            .price_ibor_swap(
                &receiver,
                &mkt,
                &ois_disc,
                &dc,
                val_dates,
                0.036,
                1.0,
                0.001,
                &leg_b,
                Some(&leg_a),
            )
            .unwrap();
        assert_close(
            res_p.cva,
            res_r.dva,
            1e-9,
            "Bilateral symmetry CVA_P == DVA_R",
        );
        assert_close(
            res_p.dva,
            res_r.cva,
            1e-9,
            "Bilateral symmetry DVA_P == CVA_R",
        );
        assert_close(
            res_p.npv,
            -res_r.npv,
            1e-9,
            "Bilateral zero-sum NPV_P == -NPV_R",
        );
    }

    // Wrong-way risk scaling linearity:
    let leg_a_wwr = CvaCreditLeg::independent(&c_a, &dc, 0.40).with_wwr_scale(1.4);
    let eng_blk = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::black(0.20));
    let base_u = eng_blk
        .price_ibor_swap_unilateral(
            &payer, &mkt, &ois_disc, &dc, val_dates, 0.035, 1.0, 0.0, &leg_a,
        )
        .unwrap();
    let wwr_u = eng_blk
        .price_ibor_swap_unilateral(
            &payer, &mkt, &ois_disc, &dc, val_dates, 0.035, 1.0, 0.0, &leg_a_wwr,
        )
        .unwrap();
    assert_close(
        wwr_u.cva,
        1.4 * base_u.cva,
        1e-11,
        "WWR scalar scales CVA linearly",
    );

    // Dated 5Y ESTR OIS Swap with 2-business-day payment lag!
    let estr = estr_index();
    let mut builder = OisSwapBuilder::new(
        today,
        *b"EUR",
        OisMaturity::Tenor(Period::Years(5)),
        cal.clone(),
    );
    builder.settlement_days = Some(2);
    let pay_lag2 = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 2,
    };
    let built_ois: BuiltOisSwap = builder
        .build(DatedOisTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: estr.clone(),
            fixed_tenor: Period::Years(1),
            overnight_tenor: Period::Years(1),
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay_lag2,
            overnight_payment: pay_lag2,
            overnight_convention: OvernightConvention::default(),
        })
        .unwrap();
    let estr_fix = IndexFixings::empty(&estr);
    let on_mkt = OvernightMarket {
        as_of: today,
        history: &estr_fix,
        policy: FixingPolicy::default(),
        forward: &ois_disc,
        curve_clock: &dc,
    };

    let explicit_fixed = pay_lag2
        .fixed_accruals(
            &built_ois.fixed_schedule,
            Period::Years(1),
            &DayCounter::Act360,
        )
        .unwrap();

    for ois_model in [
        CvaSwaptionletModel::black(0.22),
        CvaSwaptionletModel::bachelier(0.0060),
        CvaSwaptionletModel::hull_white(0.03, 0.0075),
    ] {
        let eng = CounterpartyAdjSwapEngine::new(ois_model);
        let res_auto = eng
            .price_built_ois_swap(
                &built_ois,
                &on_mkt,
                &ois_disc,
                &dc,
                val_dates,
                0.0285,
                1.0,
                0.0,
                &leg_a,
                Some(&leg_b),
            )
            .unwrap();
        let res_exp = eng
            .price_ois_swap(
                &built_ois.swap,
                Some(&explicit_fixed),
                &on_mkt,
                &ois_disc,
                &dc,
                val_dates,
                0.0285,
                1.0,
                0.0,
                &leg_a,
                Some(&leg_b),
            )
            .unwrap();
        assert!(res_auto.cva > 0.0 && res_auto.dva > 0.0);
        assert_close(
            res_auto.cva,
            res_exp.cva,
            1e-10,
            "OIS auto vs explicit fixed CVA",
        );
        assert_close(
            res_auto.dva,
            res_exp.dva,
            1e-10,
            "OIS auto vs explicit fixed DVA",
        );
        assert_close(
            res_auto.npv,
            res_exp.npv,
            1e-10,
            "OIS auto vs explicit fixed NPV",
        );
    }
}

#[test]
fn cva_swap_engine_dual2_and_tapevar_sensitivities_and_rollback() {
    let cal = Arc::new(BitsetCalendar::target());
    let today = Date::from_ymd(2025, 6, 10).unwrap();
    let spot = Date::from_ymd(2025, 6, 12).unwrap();
    let end = Date::from_ymd(2029, 6, 12).unwrap();
    let dc = DayCounter::Act365Fixed;
    let index = euribor_3m(&cal);

    let sched = ScheduleBuilder::new(spot, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let swap = DatedIborSwap::from_schedules(
        &sched,
        &sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: index.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let fixings = IndexFixings::empty(&index);
    let val_dates = SwapValuationDates {
        settlement: spot,
        npv_date: spot,
        include_settlement_payments: false,
    };

    // Parameters: [rate = 0.032, hw_sigma = 0.0080, ctpty_hazard = 0.020, ctpty_rec = 0.40]
    let base_p = [0.032, 0.0080, 0.020, 0.40];

    let eval_f64 = |p: [f64; 4]| -> f64 {
        let crv = FlatForwardCurve::new(spot, p[0]);
        let cred = SurvivalProbabilityCurve::new(today, vec![10.0], vec![p[2]]);
        let mkt = IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &crv,
            curve_clock: &dc,
        };
        let leg = CvaCreditLeg::independent(&cred, &dc, p[3]);
        CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::hull_white(0.03, p[1]))
            .price_ibor_swap_unilateral(&swap, &mkt, &crv, &dc, val_dates, 0.031, 1.0, 0.0, &leg)
            .unwrap()
            .npv
    };

    // Dual2<4> evaluation:
    let p_d2: [Dual2<4>; 4] = std::array::from_fn(|i| Dual2::variable(base_p[i], i));
    let crv_d2 = FlatForwardCurve::new(spot, p_d2[0]);
    let cred_d2 = SurvivalProbabilityCurve::new(today, vec![10.0], vec![p_d2[2]]);
    let mkt_d2 = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &crv_d2,
        curve_clock: &dc,
    };
    let leg_d2 = CvaCreditLeg::independent(&cred_d2, &dc, p_d2[3]);
    let res_d2 = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::hull_white(
        Dual2::from_f64(0.03),
        p_d2[1],
    ))
    .price_ibor_swap_unilateral(
        &swap,
        &mkt_d2,
        &crv_d2,
        &dc,
        val_dates,
        Dual2::from_f64(0.031),
        Dual2::one(),
        Dual2::zero(),
        &leg_d2,
    )
    .unwrap();

    // TapeVar evaluation:
    let guard = TapeScope::guard_with_capacity(8192);
    let p_tv: [TapeVar; 4] =
        std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base_p[i])));
    let crv_tv = FlatForwardCurve::new(spot, p_tv[0]);
    let cred_tv = SurvivalProbabilityCurve::new(today, vec![10.0], vec![p_tv[2]]);
    let mkt_tv = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &crv_tv,
        curve_clock: &dc,
    };
    let leg_tv = CvaCreditLeg::independent(&cred_tv, &dc, p_tv[3]);
    let res_tv = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::hull_white(
        TapeVar::from_f64(0.03),
        p_tv[1],
    ))
    .price_ibor_swap_unilateral(
        &swap,
        &mkt_tv,
        &crv_tv,
        &dc,
        val_dates,
        TapeVar::from_f64(0.031),
        TapeVar::one(),
        TapeVar::zero(),
        &leg_tv,
    )
    .unwrap();
    let adj = TapeScope::gradient_from(res_tv.npv);
    let tv_grad: [f64; 4] = std::array::from_fn(|i| adj.gradient(p_tv[i]));
    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);

    let f0 = eval_f64(base_p);
    assert_close(res_d2.npv.val, f0, 1e-11, "Primal Dual2 vs f64");
    assert_close(res_tv.npv.val(), f0, 1e-11, "Primal TapeVar vs f64");

    let h = 5e-5;
    for i in 0..4 {
        let mut up = base_p;
        let mut dn = base_p;
        up[i] += h;
        dn[i] -= h;
        let f_up = eval_f64(up);
        let f_dn = eval_f64(dn);
        let g_fd = (f_up - f_dn) / (2.0 * h);
        let h_fd = (f_up - 2.0 * f0 + f_dn) / (h * h);
        assert_close(
            res_d2.npv.d1[i],
            g_fd,
            1e-4 * g_fd.abs().max(1.0),
            "CVA HW1F gradient Dual2 vs FD",
        );
        assert_close(
            tv_grad[i],
            res_d2.npv.d1[i],
            1e-9 * g_fd.abs().max(1.0),
            "CVA HW1F gradient TapeVar vs Dual2",
        );
        assert_close(
            res_d2.npv.d2[i][i],
            h_fd,
            1e-3 * h_fd.abs().max(1.0),
            "CVA HW1F Hessian diagonal Dual2 vs FD",
        );
    }

    // Verify TapeScope::rollback_on_err leaves tape clean on invalid recovery rate!
    let guard = TapeScope::guard_with_capacity(256);
    let x = TapeScope::with_active(|t| t.input(0.032));
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let crv_bad = FlatForwardCurve::new(spot, x);
    let cred_bad = SurvivalProbabilityCurve::new(today, vec![10.0], vec![TapeVar::from_f64(0.02)]);
    let mkt_bad = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &crv_bad,
        curve_clock: &dc,
    };
    let bad_leg = CvaCreditLeg::independent(&cred_bad, &dc, TapeVar::from_f64(1.2));
    let err = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::black(TapeVar::from_f64(0.2)))
        .price_ibor_swap_unilateral(
            &swap,
            &mkt_bad,
            &crv_bad,
            &dc,
            val_dates,
            TapeVar::from_f64(0.03),
            TapeVar::one(),
            TapeVar::zero(),
            &bad_leg,
        );
    assert!(matches!(err, Err(CvaSwapEngineError::InvalidInput)));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}

#[test]
fn red_team_cva_npv_date_scaling_seasoned_ois_notional_and_gsr_ref_date() {
    let cal = Arc::new(BitsetCalendar::target());
    let today = Date::from_ymd(2025, 6, 10).unwrap();
    let spot = Date::from_ymd(2025, 6, 12).unwrap();
    let npv_later = Date::from_ymd(2025, 12, 10).unwrap();
    let end = Date::from_ymd(2030, 6, 12).unwrap();
    let dc = DayCounter::Act365Fixed;
    let index = euribor_3m(&cal);

    let sched = ScheduleBuilder::new(spot, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let ibor_swap = DatedIborSwap::from_schedules(
        &sched,
        &sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: index.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    let disc = FlatForwardCurve::new(today, 0.04);
    let fwd = FlatForwardCurve::new(today, 0.042);
    let fixings = IndexFixings::empty(&index);
    let mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };
    let c_a = SurvivalProbabilityCurve::new(today, vec![10.0], vec![0.022]);
    let c_b = SurvivalProbabilityCurve::new(today, vec![10.0], vec![0.015]);
    let leg_a = CvaCreditLeg::independent(&c_a, &dc, 0.40);
    let leg_b = CvaCreditLeg::independent(&c_b, &dc, 0.40);

    let dates_ref = SwapValuationDates {
        settlement: spot,
        npv_date: today,
        include_settlement_payments: false,
    };
    let dates_npv = SwapValuationDates {
        settlement: spot,
        npv_date: npv_later,
        include_settlement_payments: false,
    };
    let df_npv = disc.discount_factor(dc.year_fraction(today, npv_later, None, None));

    // 1. Exact 1/P(ref, npv_date) scaling and fair_rate invariance across IBOR & OIS models!
    let gsr_ok = DatedGsrModel::constant(today, dc.clone(), 0.03, 0.0075, 10.0).unwrap();
    for conv in [
        CvaSwapletConvention::ContractualTail,
        CvaSwapletConvention::quantlib_for_currency(index.clone(), *b"EUR", 5).unwrap(),
    ] {
        for mdl in [
            CvaSwaptionletModel::black(0.20),
            CvaSwaptionletModel::bachelier(0.0065),
            CvaSwaptionletModel::hull_white(0.03, 0.0075),
            CvaSwaptionletModel::Gsr1F(gsr_ok.clone()),
        ] {
            let eng = CounterpartyAdjSwapEngine::new(mdl).with_convention(conv.clone());
            let r0 = eng
                .price_ibor_swap(
                    &ibor_swap,
                    &mkt,
                    &disc,
                    &dc,
                    dates_ref,
                    0.041,
                    1.0,
                    0.0,
                    &leg_a,
                    Some(&leg_b),
                )
                .unwrap();
            let r1 = eng
                .price_ibor_swap(
                    &ibor_swap,
                    &mkt,
                    &disc,
                    &dc,
                    dates_npv,
                    0.041,
                    1.0,
                    0.0,
                    &leg_a,
                    Some(&leg_b),
                )
                .unwrap();
            assert_close(r1.cva, r0.cva / df_npv, 1e-10, "IBOR CVA npv_date scale");
            assert_close(r1.dva, r0.dva / df_npv, 1e-10, "IBOR DVA npv_date scale");
            assert_close(r1.npv, r0.npv / df_npv, 1e-10, "IBOR NPV npv_date scale");
            assert_close(
                r1.fair_rate,
                r0.fair_rate,
                1e-14,
                "IBOR fair_rate invariant to npv_date",
            );
        }
    }

    // Also verify single-curve Jamshidian Dual2 with npv_date != discount.reference_date()!
    let r_d2 = Dual2::<1>::variable(0.04, 0);
    let disc_d2 = FlatForwardCurve::new(today, r_d2);
    let cred_d2 = SurvivalProbabilityCurve::new(today, vec![10.0], vec![Dual2::from_f64(0.022)]);
    let mkt_d2 = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &disc_d2,
        curve_clock: &dc,
    };
    let leg_d2 = CvaCreditLeg::independent(&cred_d2, &dc, Dual2::from_f64(0.40));
    let hw_d2 = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::hull_white(
        Dual2::from_f64(0.03),
        Dual2::from_f64(0.0075),
    ))
    .price_ibor_swap_unilateral(
        &ibor_swap,
        &mkt_d2,
        &disc_d2,
        &dc,
        dates_npv,
        Dual2::from_f64(0.041),
        Dual2::one(),
        Dual2::zero(),
        &leg_d2,
    )
    .unwrap();
    assert!(hw_d2.npv.d1[0].is_finite() && hw_d2.npv.d2[0][0].is_finite());

    // 2. Seasoned OIS swap (`fixed_periods[0].payment_date < market.as_of`) + OIS npv_date scaling!
    let estr = estr_index();
    let issue_past = Date::from_ymd(2023, 6, 12).unwrap();
    let mut ois_builder = OisSwapBuilder::new(
        issue_past,
        *b"EUR",
        OisMaturity::Tenor(Period::Years(5)),
        cal.clone(),
    );
    ois_builder.settlement_days = Some(0);
    let pay_lag2 = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 2,
    };
    let seasoned_ois: BuiltOisSwap = ois_builder
        .build(DatedOisTerms {
            side: SwapType::Payer,
            notional: 2_500_000.0,
            index: estr.clone(),
            fixed_tenor: Period::Years(1),
            overnight_tenor: Period::Years(1),
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay_lag2,
            overnight_payment: pay_lag2,
            overnight_convention: OvernightConvention::default(),
        })
        .unwrap();
    let explicit_fixed = pay_lag2
        .fixed_accruals(
            &seasoned_ois.fixed_schedule,
            Period::Years(1),
            &DayCounter::Act360,
        )
        .unwrap();
    assert!(explicit_fixed[0].payment_date < today);

    let mut hist_pairs = Vec::new();
    let mut cur = issue_past;
    while cur <= today {
        if cal.is_business_day(cur) {
            hist_pairs.push((cur, 0.036));
        }
        cur = Date::from_days(cur.days() + 1);
    }
    let estr_fix = IndexFixings::try_new(&estr, hist_pairs).unwrap();
    let on_mkt = OvernightMarket {
        as_of: today,
        history: &estr_fix,
        policy: FixingPolicy::default(),
        forward: &disc,
        curve_clock: &dc,
    };
    for ois_mdl in [
        CvaSwaptionletModel::black(0.22),
        CvaSwaptionletModel::hull_white(0.03, 0.0075),
    ] {
        let eng = CounterpartyAdjSwapEngine::new(ois_mdl);
        let auto_r0 = eng
            .price_built_ois_swap(
                &seasoned_ois,
                &on_mkt,
                &disc,
                &dc,
                dates_ref,
                0.038,
                1.0,
                0.0,
                &leg_a,
                Some(&leg_b),
            )
            .unwrap();
        let exp_r0 = eng
            .price_ois_swap(
                &seasoned_ois.swap,
                Some(&explicit_fixed),
                &on_mkt,
                &disc,
                &dc,
                dates_ref,
                0.038,
                1.0,
                0.0,
                &leg_a,
                Some(&leg_b),
            )
            .unwrap();
        let exp_r1 = eng
            .price_ois_swap(
                &seasoned_ois.swap,
                Some(&explicit_fixed),
                &on_mkt,
                &disc,
                &dc,
                dates_npv,
                0.038,
                1.0,
                0.0,
                &leg_a,
                Some(&leg_b),
            )
            .unwrap();
        assert_close(
            exp_r0.cva,
            auto_r0.cva,
            1e-10,
            "Seasoned OIS explicit vs auto CVA",
        );
        assert_close(
            exp_r0.dva,
            auto_r0.dva,
            1e-10,
            "Seasoned OIS explicit vs auto DVA",
        );
        assert_close(
            exp_r1.cva,
            exp_r0.cva / df_npv,
            1e-9,
            "OIS CVA npv_date scale",
        );
        assert_close(
            exp_r1.npv,
            exp_r0.npv / df_npv,
            1e-9,
            "OIS NPV npv_date scale",
        );
        assert_close(
            exp_r1.fair_rate,
            exp_r0.fair_rate,
            1e-14,
            "OIS fair_rate invariant to npv_date",
        );
    }

    // 3. Gsr1F with mismatched reference_date != discount.reference_date() rejected + clean tape rollback!
    let guard = TapeScope::guard_with_capacity(512);
    let r_tv = TapeScope::with_active(|t| t.input(0.04));
    let disc_tv = FlatForwardCurve::new(today, r_tv);
    let cred_tv = SurvivalProbabilityCurve::new(today, vec![10.0], vec![TapeVar::from_f64(0.02)]);
    let mkt_tv = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &disc_tv,
        curve_clock: &dc,
    };
    let leg_tv = CvaCreditLeg::independent(&cred_tv, &dc, TapeVar::from_f64(0.40));
    let gsr_bad = DatedGsrModel::constant(
        spot, // mismatch: spot != today == disc_tv.reference_date()
        dc.clone(),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.0075),
        10.0,
    )
    .unwrap();
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let bad_gsr_res = CounterpartyAdjSwapEngine::new(CvaSwaptionletModel::Gsr1F(gsr_bad))
        .price_ibor_swap_unilateral(
            &ibor_swap,
            &mkt_tv,
            &disc_tv,
            &dc,
            dates_ref,
            TapeVar::from_f64(0.04),
            TapeVar::one(),
            TapeVar::zero(),
            &leg_tv,
        );
    assert!(matches!(bad_gsr_res, Err(CvaSwapEngineError::InvalidInput)));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}
