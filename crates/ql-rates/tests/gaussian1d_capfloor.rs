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
fn gaussian1d_rejects_unrepresentable_state_grids_before_allocation() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03);
    let ibor = clean_ibor_6m();
    let history = IndexFixings::empty(&ibor);
    let market = IndexMarket {
        as_of: ref_date,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let model =
        DatedGsrModel::new(ref_date, dc.clone(), vec![], vec![0.01], vec![0.02], 20.).unwrap();
    let cap = build_leg_capfloor(
        ymd(2024, 12, 14),
        ymd(2025, 6, 14),
        ibor,
        1.,
        1.,
        0.,
        DatedCapFloorStrike::Cap(0.03),
    );
    for (n, width) in [(usize::MAX, 7.), (2, f64::from_bits(1))] {
        let engine =
            Gaussian1dCapFloorEngine::new(n, width, ql_rates::MfPayoffExtrapolation::Cubic);
        assert!(matches!(
            engine.price(
                &cap,
                &model,
                &market,
                &curve,
                &dc,
                SwapValuationDates::at(ref_date)
            ),
            Err(Gaussian1dCapFloorError::InvalidTerms)
        ));
        let settings = ql_rates::MfModelSettings {
            y_grid_points: n,
            y_std_devs: width,
            ..Default::default()
        };
        assert!(settings.validate().is_err());
    }
}

#[test]
fn standalone_markov_grids_are_empty_for_unrepresentable_lengths() {
    let state = ql_rates::MfStateProcess::new(0.03, vec![], vec![0.01]).unwrap();
    for n in [usize::MAX, usize::MAX / 4] {
        assert!(ql_rates::MfStateProcess::<f64>::standard_y_grid(7., n).is_empty());
        assert!(state.y_grid(7., n, 2., 0.2, 0.).is_empty());
    }
    assert_eq!(
        ql_rates::MfStateProcess::<f64>::standard_y_grid(2., 1),
        [-2., 0., 2.]
    );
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

fn coupon_model<T: Real>(
    curve: &FlatForwardCurve<T>,
    tenor: Period,
    vol: f64,
    monotonic_spline: bool,
) -> (ql_rates::DatedSwapIndex, ql_rates::DatedMarkovFunctional<T>) {
    use ql_instruments::IborCouponForecast;
    use ql_rates::{
        DatedMarkovFunctional, DatedSwapIndex, DatedSwapIndexTerms, MfModelSettings, MfSmileSource,
    };
    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "CleanSwap1Y".into(),
            tenor: Period::Years(2),
            fixing_days: 0,
            fixing_calendar: Arc::new(BitsetCalendar::null_calendar()),
            fixed_leg_tenor: Period::Months(6),
            fixed_leg_convention: BusinessDayConvention::Unadjusted,
            fixed_leg_clock: DayCounter::Act365Fixed,
            ibor_index: clean_ibor_6m(),
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .unwrap();
    let mf = DatedMarkovFunctional::from_swaption_smiles(
        curve,
        DayCounter::Act365Fixed,
        T::from_f64(0.02),
        vec![],
        vec![T::from_f64(0.011)],
        &[(
            ymd(2025, 6, 14),
            tenor,
            MfSmileSource::flat_black(T::from_f64(vol)),
        )],
        &swap_idx,
        MfModelSettings {
            monotonic_spline,
            ..MfModelSettings::default()
        }
        .with_y_grid_points(32)
        .with_y_std_devs(7.0),
    )
    .unwrap();
    (swap_idx, mf)
}

#[test]
fn jamshidian_nested_strike_risk_matches_direct_swap_payoff_on_the_same_grid() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let curve = FlatForwardCurve::new(ymd(2024, 6, 14), J::from_f64(0.03));
    let dc = DayCounter::Act365Fixed;
    let start = ymd(2025, 6, 14);
    // Unfiltered splines integrate a sum of bond payoffs linearly.
    // The last one-date strike lies outside the model's state support.
    for (months, vol, k) in [(12, 0.08, 0.0175), (6, 0.20, 0.035), (6, 0.08, 0.01)] {
        let tenor = Period::Months(months);
        let (index, mf) = coupon_model(&curve, tenor, vol, false);
        let swap = index.underlying_swap(start, tenor).unwrap();
        let strike = J::variable(Jet1::variable(Dual2::variable(k, 0)));
        let price = Gaussian1dJamshidianSwaptionEngine::new(32, 7.)
            .price(&swap, start, strike, &mf, &curve, &dc)
            .unwrap();
        let expected = mf
            .model_swaption_price_internal(
                start,
                tenor,
                strike,
                swap.side() == SwapType::Payer,
                true,
            )
            .unwrap();
        near(price.val(), expected.val(), 1e-14);
        near(price.dv.val(), expected.dv.val(), 1e-13);
        near(price.dv.dv.val, expected.dv.dv.val, 1e-12);
        near(price.dv.dv.d1[0], expected.dv.dv.d1[0], 1e-10);
        near(price.dv.dv.d2[0][0], expected.dv.dv.d2[0][0], 5e-10);
    }
}

#[test]
fn jamshidian_distinguishes_a_missing_boundary_from_a_failed_discount_callback() {
    use ql_ad::TapeVar;
    use ql_rates::MarkovFunctionalError;
    let guard = TapeScope::guard();
    let origin = ymd(2024, 6, 14);
    let start = ymd(2025, 6, 14);
    let tenor = Period::Months(12);
    let curve = FlatForwardCurve::new(origin, TapeVar::from_f64(0.03));
    let (index, mf) = coupon_model(&curve, tenor, 0.08, false);
    let swap = index.underlying_swap(start, tenor).unwrap();
    let engine = Gaussian1dJamshidianSwaptionEngine::new(32, 7.);
    let strike = TapeScope::with_active(|t| t.input(0.01));
    // The value-date discount is finite but the first payment discount underflows.
    let bad = FlatForwardCurve::new(origin, TapeScope::with_active(|t| t.input(600.)));
    let before = TapeScope::with_active(|t| t.len());
    let price = |discount| {
        engine.price(
            &swap,
            start,
            strike,
            &mf,
            discount,
            &DayCounter::Act365Fixed,
        )
    };
    assert!(matches!(
        price(&curve),
        Err(Gaussian1dCapFloorError::NoCriticalState { .. })
    ));
    assert!(matches!(
        price(&bad),
        Err(Gaussian1dCapFloorError::Markov(
            MarkovFunctionalError::Discount(_)
        ))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let y = strike * strike;
    assert_eq!(
        guard.stop().unwrap().gradient_from(y).gradient(strike),
        0.02
    );
}

#[test]
fn gsr_helper_zero_knot_root_extreme_ift_bracket_bisection_and_jamshidian_mf() {
    use ql_ad::Dual;
    use ql_curves::YieldTermStructure;
    use ql_rates::{DatedSwaptionSettlement, Gaussian1dRateModel, HwFitObjective};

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
    let (_, mf) = coupon_model(&fwd_c0, Period::Months(6), 0.20, true);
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

#[test]
fn jamshidian_brackets_small_residuals_and_discards_tape_trials() {
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(42.));
    let before = TapeScope::with_active(|t| t.len());
    let (a, b) = bracket_r_star(|z| ((x - z) * 1e-250).val, -8., 8.).unwrap();
    assert!(a <= 42. && b >= 42., "[{a},{b}]");
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    assert!(bracket_r_star(|z| ((x + z * z) * 1e-250).val, -8., 8.).is_err());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    drop(guard.stop());
}

#[test]
fn gaussian_coupon_grid_distinguishes_at_par_and_indexed_stubs() {
    use ql_instruments::IborCouponForecast;
    let (origin, start, pay) = (ymd(2024, 6, 14), ymd(2025, 6, 14), ymd(2025, 7, 14));
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(origin, 0.12_f64);
    let model = DatedGsrModel::new(origin, dc.clone(), vec![], vec![0.], vec![0.02], 20.).unwrap();
    let index = clean_ibor_6m();
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: origin,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let accrual = (pay - start) as f64 / 365.;
    let df = (-0.12 * ((pay - origin) as f64 / 365.)).exp();
    for forecast in [IborCouponForecast::AtPar, IborCouponForecast::Indexed] {
        let c = IborCoupon::resolve(
            index.clone(),
            start,
            pay,
            pay,
            dc.clone(),
            None,
            IborCouponConvention {
                forecast,
                ..Default::default()
            },
        )
        .unwrap();
        let tau = (c.fixing_end_date() - c.fixing_value_date()) as f64 / 365.;
        let expected = (0.12 * tau).exp_m1() / tau;
        for engine in [
            Gaussian1dCapFloorEngine::default(),
            Gaussian1dCapFloorEngine::gauss_hermite(16),
        ] {
            let value = |strikes| {
                let cf = DatedCapFloor::new(vec![DatedCapFloorlet {
                    coupon: c.clone(),
                    notional: 1.,
                    gearing: -1.5,
                    spread: 0.21,
                    strikes,
                    timing: None,
                }])
                .unwrap();
                let result = engine
                    .price(
                        &cf,
                        &model,
                        &market,
                        &curve,
                        &dc,
                        SwapValuationDates::at(origin),
                    )
                    .unwrap();
                near(result.optionlets[0].forward.unwrap(), expected, 1e-13);
                result.npv
            };
            let cap = value(DatedCapFloorStrike::Cap(0.027));
            let floor = value(DatedCapFloorStrike::Floor(0.027));
            near(
                cap - floor,
                df * accrual * (0.21 - 1.5 * expected - 0.027),
                1e-13,
            );
        }
    }
}

#[test]
fn jamshidian_gsr_preserves_deterministic_signed_and_scaled_cashflows() {
    use ql_curves::YieldTermStructure;
    let origin = ymd(2024, 6, 14);
    let start = ymd(2025, 6, 14);
    let end = ymd(2026, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let index = clean_ibor_6m();
    let price = |n: f64, side, k: f64, vol: f64| {
        let swap = DatedIborSwap::from_schedules(
            &sched,
            &sched,
            DatedIborSwapTerms {
                side,
                notional: n,
                index: index.clone(),
                fixed_tenor: Period::Months(6),
                float_tenor: Period::Months(6),
                fixed_clock: dc.clone(),
                float_clock: dc.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: Default::default(),
            },
        )
        .unwrap();
        let curve = FlatForwardCurve::new(origin, Dual2::<1>::from_value(-0.02));
        let model = DatedGsrModel::new(
            origin,
            dc.clone(),
            vec![],
            vec![Dual2::from_value(vol)],
            vec![Dual2::from_value(0.02)],
            20.,
        )
        .unwrap();
        Gaussian1dJamshidianSwaptionEngine::default()
            .price(&swap, start, Dual2::variable(k, 0), &model, &curve, &dc)
            .unwrap()
            / n
    };
    let curve = FlatForwardCurve::new(origin, -0.02_f64);
    let annuity = sched
        .dates()
        .windows(2)
        .map(|w| {
            curve.discount_factor((w[1] - origin) as f64 / 365.) * ((w[1] - w[0]) as f64 / 365.)
        })
        .sum::<f64>();
    for (k, vol) in [(-0.1, 0.), (-0.02, 0.01), (0.01, 0.02)] {
        let gap = curve.discount_factor(1.) - curve.discount_factor(2.) - k * annuity;
        let p = price(1., SwapType::Payer, k, vol);
        let q = price(1., SwapType::Receiver, k, vol);
        near(p.val - q.val, gap, 1e-14);
        near(p.d1[0] - q.d1[0], -annuity, 1e-13);
        if vol == 0. {
            near(p.val, gap.max(0.), 1e-14);
            continue;
        }
        let tiny = price(1e-200, SwapType::Payer, k, vol);
        near(tiny.val, p.val, 1e-14);
        near(tiny.d1[0], p.d1[0], 1e-13);
        near(tiny.d2[0][0], p.d2[0][0], 1e-10);
        assert!(p.d2[0][0] > 0.);
    }
}

#[test]
fn gaussian_coupon_tiny_gearing_retains_known_and_projected_cash() {
    let origin = ymd(2025, 1, 6);
    let clock = DayCounter::Act365Fixed;
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(origin, c(0.));
    let idx = clean_ibor_6m();
    let history = IndexFixings::try_new(&idx, vec![(origin, 0.02)]).unwrap();
    let market = IndexMarket {
        as_of: origin,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let model = DatedGsrModel::new(
        origin,
        clock.clone(),
        vec![],
        vec![c(0.)],
        vec![c(0.03)],
        15.,
    )
    .unwrap();
    for start in [origin, origin.add_days(7)] {
        let pay = start.add_period(Period::Months(6), false);
        for g in [-1e-310, 1e-310] {
            let item = DatedCapFloorlet {
                coupon: IborCoupon::resolve(
                    idx.clone(),
                    start,
                    pay,
                    pay,
                    clock.clone(),
                    None,
                    Default::default(),
                )
                .unwrap(),
                gearing: Dual2::variable(g, 0),
                notional: 1.,
                spread: c(0.12),
                strikes: DatedCapFloorStrike::Cap(c(0.02)),
                timing: None,
            };
            let tau = item.coupon.accrual_fraction();
            let leg = DatedCapFloor::new(vec![item]).unwrap();
            let q = Gaussian1dCapFloorEngine::gauss_hermite(16)
                .price(
                    &leg,
                    &model,
                    &market,
                    &curve,
                    &clock,
                    SwapValuationDates::at(origin),
                )
                .unwrap();
            near(q.npv.val, 0.10 * tau, 1e-14);
            near(
                q.npv.d1[0],
                if start == origin { 0.02 * tau } else { 0. },
                1e-14,
            );
        }
    }
}

#[test]
fn gaussian_coincident_strikes_net_the_stub_in_its_actual_payment_measure() {
    use ql_rates::{StrippedCappedFlooredCouponLeg, StrippedOptionSign};
    type J = Dual2<1>;
    let c = J::from_value;
    let at = ymd(2025, 1, 1);
    let dates = SwapValuationDates::at(at);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, c(0.2));
    let disc = FlatForwardCurve::new(at, c(0.));
    let idx = clean_ibor_6m();
    let h = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: at,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let start = at.add_days(33);
    let end = at.add_days(63);
    for pay in [48, 63, 365] {
        let coupon = IborCoupon::resolve(
            idx.clone(),
            start,
            end,
            at.add_days(pay),
            dc.clone(),
            None,
            Default::default(),
        )
        .unwrap();
        let fwd = coupon.value(&m, 1., c(1.), c(0.)).unwrap().fixing;
        let tau = coupon.accrual_fraction();
        let delay = f64::from(pay - 63) / 365.;
        let t = 33. / 365.;
        for g in [-1., 1.] {
            let k = fwd * g;
            let row = DatedCapFloorlet {
                coupon: coupon.clone(),
                gearing: c(g),
                notional: 1e16,
                spread: c(1e-18),
                strikes: DatedCapFloorStrike::Collar { cap: k, floor: k },
                timing: None,
            };
            let leg = DatedCapFloor::new(vec![row]).unwrap();
            let stripped = StrippedCappedFlooredCouponLeg::from_cap_floor(
                &leg,
                StrippedOptionSign::NakedMinusCappedFloored,
            )
            .unwrap();
            for sigma in [c(0.), J::new(0., 0), J::new(1e-8, 0), J::new(0.01, 0)] {
                let model = DatedGsrModel::constant(at, dc.clone(), c(0.), sigma, 1.).unwrap();
                // Under P(pay), deposit growth has mean
                // (1 + tau F) exp(-sigma² t tau (pay - end)).
                let growth = (sigma * sigma * (-t * tau * delay)).exp_m1();
                let expected = (growth * ((1. + tau * fwd.val) * g) + tau * 1e-18) * 1e16;
                for engine in [
                    Gaussian1dCapFloorEngine::gauss_hermite(16),
                    Gaussian1dCapFloorEngine::default(),
                ] {
                    let direct = engine.price(&leg, &model, &m, &disc, &dc, dates).unwrap();
                    let embedded = stripped
                        .price_ibor_gaussian1d(&engine, &model, &m, &disc, &dc, dates)
                        .unwrap();
                    for v in [direct.npv, embedded.stripped_npv] {
                        for (a, b) in [
                            (v.val, expected.val),
                            (v.d1[0], expected.d1[0]),
                            (v.d2[0][0], expected.d2[0][0]),
                        ] {
                            near(a, b, 1e-14 * b.abs().max(1e-4));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn offsetting_gaussian_coupons_leave_the_middle_payoff() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::new(at, 0.);
    let idx = clean_ibor_6m();
    let h = IndexFixings::try_new(&idx, vec![(at, 0.1)]).unwrap();
    let m = IndexMarket {
        as_of: at,
        history: &h,
        policy: Default::default(),
        forward: &disc,
        curve_clock: &dc,
    };
    let end = at.add_days(365);
    let coupon =
        IborCoupon::resolve(idx, at, end, end, dc.clone(), None, Default::default()).unwrap();
    let rows = [1e30, 1e-18, -1e30].map(|s| DatedCapFloorlet {
        coupon: coupon.clone(),
        gearing: 1.,
        notional: 1e16,
        spread: s,
        strikes: DatedCapFloorStrike::Collar {
            cap: 0.1,
            floor: 0.1,
        },
        timing: None,
    });
    let leg = DatedCapFloor::new(rows.into()).unwrap();
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0.01, 3.).unwrap();
    let v = Gaussian1dCapFloorEngine::default()
        .price(&leg, &gsr, &m, &disc, &dc, SwapValuationDates::at(at))
        .unwrap();
    near(v.optionlets[1].npv, 0.01, 2e-18);
    near(v.npv, 0.01, 2e-18);
}

#[test]
fn shared_collar_strikes_use_the_signed_coupon_at_zero_variance() {
    type J = Dual2<1>;
    let c = J::from_value;
    let x = J::variable(0., 0);
    let date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let flat = FlatForwardCurve::new(date, c(0.));
    let index = clean_ibor_6m();
    let market = IndexMarket {
        as_of: date,
        policy: Default::default(),
        forward: &flat,
        curve_clock: &dc,
        history: &IndexFixings::empty(&index),
    };
    for start in [date, date.add_days(365)] {
        let trade = build_leg_capfloor(
            start,
            start.add_days(31),
            index.clone(),
            365.,
            c(-1.),
            x + x * x,
            DatedCapFloorStrike::Collar {
                cap: c(0.),
                floor: c(0.),
            },
        );
        for sigma in [0., 0.01] {
            let model =
                DatedGsrModel::new(date, dc.clone(), vec![], vec![c(sigma)], vec![c(0.02)], 20.)
                    .unwrap();
            let v = Gaussian1dCapFloorEngine::default()
                .price(
                    &trade,
                    &model,
                    &market,
                    &flat,
                    &dc,
                    SwapValuationDates::at(date),
                )
                .unwrap();
            assert_eq!(v.npv.into_parts(), (0., [31.], [[62.]]));
        }
    }
}

#[test]
fn underflowed_geared_rate_retains_representable_coupon_cash() {
    let date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let flat = FlatForwardCurve::new(date, 0.);
    let index = clean_ibor_6m();
    let market = IndexMarket {
        as_of: date,
        policy: Default::default(),
        forward: &FlatForwardCurve::new(date, 1e-200),
        curve_clock: &dc,
        history: &IndexFixings::empty(&index),
    };
    for start in [date, date.add_days(365)] {
        let trade = build_leg_capfloor(
            start,
            start.add_days(31),
            index.clone(),
            1e200,
            -1e-200,
            0.,
            DatedCapFloorStrike::Collar { cap: 0., floor: 0. },
        );
        let dates = SwapValuationDates::at(date);
        let check = |pv: f64| near(pv / 1e-200, -31. / 365., 1e-15);
        check(
            trade
                .price(
                    &market,
                    &flat,
                    &dc,
                    dates,
                    ql_rates::OptionletModel::Normal,
                    start,
                    &dc,
                    |_, _| panic!("expired quote"),
                )
                .unwrap()
                .npv,
        );
        for sigma in [0., 0.01] {
            let model =
                DatedGsrModel::new(date, dc.clone(), vec![], vec![sigma], vec![0.02], 20.).unwrap();
            check(
                Gaussian1dCapFloorEngine::default()
                    .price(&trade, &model, &market, &flat, &dc, dates)
                    .unwrap()
                    .npv,
            );
        }
    }
}
