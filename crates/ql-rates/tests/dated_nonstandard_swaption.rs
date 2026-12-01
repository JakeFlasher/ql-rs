use ql_ad::{Dual, Dual2};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates, TodayFixing,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponForecast, IndexMarket, SwapPayment, SwapType,
};
use ql_models::HullWhite1F;
use ql_rates::{
    CalibrationBasketType, DatedBermudanSwaption, DatedEuropeanSwaption, DatedFloatFloatSwap,
    DatedFloatFloatSwaption, DatedGsrModel, DatedNonstandardSwap, DatedNonstandardSwaption,
    DatedSwapIndex, DatedSwapIndexTerms, DatedSwaptionSettlement, ExerciseRebate, FloatFloatIndex,
    FloatFloatLegTerms, FloatFloatMarket, GsrGridIntegration, GsrProbabilityMode, GsrSwaptionGrid,
    HaganStandardSwapConvention, HwExerciseRight, HwFitObjective, HwSwaptionGrid,
    NonstandardSwapScheduleTerms, OptionletModel, SwaptionVolQuote,
    calibrate_dated_gsr_volatilities, generate_calibrating_swaption_basket,
    price_hagan_irregular_swaption,
};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
    Thirty360Convention,
};
use std::sync::Arc;

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual} != expected {expected} (diff {}, tol {tol})",
        (actual - expected).abs()
    );
}

#[test]
fn nonstandard_swaption_reduces_identically_to_dated_bermudan_swaption_on_level_swaps() {
    let as_of = ymd(2024, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let start = ymd(2025, 1, 17);
    let end = ymd(2030, 1, 17);
    let fxd_sched = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let flt_sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: bdc,
        lag_business_days: 2,
    };

    let yts_fwd = FlatForwardCurve::new(as_of, 0.032_f64);
    let yts_ois = FlatForwardCurve::new(as_of, 0.026_f64);
    let fixings = IndexFixings::empty(&euribor6m);
    let mkt = IndexMarket {
        as_of,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &yts_fwd,
        curve_clock: &dc,
    };
    let hw = HullWhite1F {
        a: 0.03,
        sigma: 0.0085,
    };
    let gsr = DatedGsrModel::from_hull_white(as_of, dc.clone(), &hw, 30.0).unwrap();

    let rights: Vec<HwExerciseRight> = (0..5)
        .map(|i| {
            let eff = fxd_sched.dates()[i];
            let notice = cal
                .try_advance(
                    eff,
                    Period::Days(-2),
                    BusinessDayConvention::Preceding,
                    false,
                )
                .unwrap();
            HwExerciseRight {
                notice,
                effective: eff,
            }
        })
        .collect();

    for side in [SwapType::Payer, SwapType::Receiver] {
        let vanilla = DatedIborSwap::from_schedules(
            &fxd_sched,
            &flt_sched,
            DatedIborSwapTerms {
                side,
                notional: 1_000_000.0,
                index: euribor6m.clone(),
                fixed_tenor: Period::Years(1),
                float_tenor: Period::Months(6),
                fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
                float_clock: DayCounter::Act360,
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: Default::default(),
            },
        )
        .unwrap();

        let berm = DatedBermudanSwaption::new(vanilla.clone(), rights.clone(), 0.033, 1.1, 0.0015)
            .unwrap();
        let hw_grid = HwSwaptionGrid {
            points: 257,
            std_devs: 8.0,
        };
        let expected = berm.price(&hw, &mkt, &yts_ois, &dc, &dc, hw_grid).unwrap();

        let nonstd_swap = DatedNonstandardSwap::from_vanilla(&vanilla, 0.033, 1.1, 0.0015).unwrap();
        let nonstd = DatedNonstandardSwaption::new(nonstd_swap, rights.clone())
            .unwrap()
            .with_include_todays_exercise(true)
            .with_payment_delay_convexity(true);

        // Exact node-for-node match on PiecewiseLinear grid under identical terminal forward numeraire:
        let terminal_date = vanilla
            .fixed_leg()
            .last()
            .unwrap()
            .payment_date
            .max(vanilla.floating_leg().last().unwrap().payment_date())
            .max(vanilla.floating_leg().last().unwrap().fixing_end_date());
        let t_terminal = dc.year_fraction(as_of, terminal_date, None, None);
        let gsr_term = DatedGsrModel::from_hull_white(as_of, dc.clone(), &hw, t_terminal).unwrap();
        let exact_pwl = nonstd
            .price(
                &gsr_term,
                &mkt,
                &yts_ois,
                &dc,
                GsrSwaptionGrid::from_hw_grid(hw_grid),
            )
            .unwrap();
        near(exact_pwl, expected, 1e-8);

        // CubicSpline and GaussHermite grids under T* = 30Y converge to the same numeraire-invariant
        // continuous value (matching high-resolution 2501-node DatedBermudanSwaption):
        let fine_expected = berm
            .price(
                &hw,
                &mkt,
                &yts_ois,
                &dc,
                &dc,
                HwSwaptionGrid {
                    points: 2501,
                    std_devs: 10.0,
                },
            )
            .unwrap();
        let cubic_val = nonstd
            .price(&gsr, &mkt, &yts_ois, &dc, GsrSwaptionGrid::new(256, 10.0))
            .unwrap();
        let gh_val = nonstd
            .price(
                &gsr,
                &mkt,
                &yts_ois,
                &dc,
                GsrSwaptionGrid::new(256, 10.0)
                    .with_integration(GsrGridIntegration::GaussHermite { order: 128 }),
            )
            .unwrap();
        near(cubic_val, fine_expected, 1.0); // < 0.01 bps on 1,000,000 notional across T* = 6Y vs 30Y!
        near(gh_val, cubic_val, 20.0); // O(1/n) GH kink quadrature (< 0.2 bps on 1,000,000 notional)
    }
}

#[test]
fn nonstandard_bermudan_and_delta_gamma_baskets_match_cpp_quantlib_2bcbddf() {
    // Exact setup from QuantLib Gaussian1dModels.cpp verified against compiled 2bcbddf oracle.
    let ref_date = ymd(2014, 4, 30);
    let dc = DayCounter::Act365Fixed;
    let yts_6m = FlatForwardCurve::new(ref_date, 0.025_f64);
    let yts_ois = FlatForwardCurve::new(ref_date, 0.02_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let effective = cal
        .try_advance(
            ref_date,
            Period::Days(2),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let maturity = cal
        .try_advance(effective, Period::Years(10), bdc, false)
        .unwrap();
    let fixed_sched = ScheduleBuilder::new(effective, maturity, Period::Years(1), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let float_sched = ScheduleBuilder::new(effective, maturity, Period::Months(6), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();

    let pay = SwapPayment {
        calendar: &cal,
        convention: bdc,
        lag_business_days: 0,
    };
    let strike = 0.04;
    let level_swap = DatedNonstandardSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        euribor6m.clone(),
        NonstandardSwapScheduleTerms {
            side: SwapType::Payer,
            fixed_notionals: &[1.0; 10],
            fixed_rates: &[strike; 10],
            fixed_clock: &DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixed_payment: pay,
            floating_notionals: &[1.0; 20],
            gearings: &[1.0],
            spreads: &[0.0],
            float_clock: &DayCounter::Act360,
            float_payment: pay,
            coupon_convention: Default::default(),
            intermediate_capital_exchange: false,
            final_capital_exchange: false,
        },
    )
    .unwrap();

    let ex_dates: Vec<Date> = (1..10)
        .map(|i| {
            cal.try_advance(
                fixed_sched.dates()[i],
                Period::Days(-2),
                BusinessDayConvention::Preceding,
                false,
            )
            .unwrap()
        })
        .collect();
    let level_swaption =
        DatedNonstandardSwaption::from_exercise_dates(level_swap, ex_dates.clone()).unwrap();

    let step_dates = ex_dates[..8].to_vec();
    let init_gsr = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        step_dates.clone(),
        vec![0.01; 9],
        vec![0.01],
        60.0,
    )
    .unwrap();

    let swap_base = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "EuriborSwapIsdaFixA".to_string(),
            tenor: Period::Years(10),
            fixing_days: 2,
            fixing_calendar: cal.clone(),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: bdc,
            fixed_leg_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ibor_index: euribor6m.clone(),
            forecast: IborCouponForecast::AtPar,
        },
        Vec::new(),
    )
    .unwrap();

    let flat_vol = |_| {
        Ok(SwaptionVolQuote {
            model: OptionletModel::ShiftedLognormal { shift: 0.0 },
            volatility: 0.20,
        })
    };

    // 1. Naive basket + iterative calibration + Bermudan price vs C++ QuantLib 2bcbddf
    let naive_basket = generate_calibrating_swaption_basket(
        &level_swaption,
        &init_gsr,
        &swap_base,
        CalibrationBasketType::Naive,
        &yts_6m,
        &dc,
        &yts_ois,
        &dc,
        &dc,
        flat_vol,
    )
    .unwrap();
    assert_eq!(naive_basket.len(), 9);

    let naive_fit = calibrate_dated_gsr_volatilities(
        ref_date,
        dc.clone(),
        &naive_basket,
        Some(&step_dates),
        &[0.01],
        Some(60.0),
        HwFitObjective::RelativePrice,
    )
    .unwrap();

    let fixings = IndexFixings::empty(&euribor6m);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &yts_6m,
        curve_clock: &dc,
    };
    let berm_naive = level_swaption
        .price(
            &naive_fit.model,
            &mkt,
            &yts_ois,
            &dc,
            GsrSwaptionGrid::new(64, 7.0),
        )
        .unwrap();
    near(berm_naive, 0.003808059986122699, 2e-6);

    // 2. MaturityStrikeByDeltaGamma on level swap recovers nominal ~ 1.0 and deal strike 0.04!
    let dg_level = generate_calibrating_swaption_basket(
        &level_swaption,
        &naive_fit.model,
        &swap_base,
        CalibrationBasketType::MaturityStrikeByDeltaGamma,
        &yts_6m,
        &dc,
        &yts_ois,
        &dc,
        &dc,
        flat_vol,
    )
    .unwrap();
    for h in &dg_level {
        near(h.notional(), 1.0, 2e-4);
        near(h.strike(), 0.04, 1e-5);
        assert!(h.is_payer());
    }
    let dg_fit = calibrate_dated_gsr_volatilities(
        ref_date,
        dc.clone(),
        &dg_level,
        Some(&step_dates),
        &[0.01],
        Some(60.0),
        HwFitObjective::RelativePrice,
    )
    .unwrap();
    let berm_dg = level_swaption
        .price(
            &dg_fit.model,
            &mkt,
            &yts_ois,
            &dc,
            GsrSwaptionGrid::new(64, 7.0),
        )
        .unwrap();
    near(berm_dg, 0.007627285320453435, 2e-6);

    // 3. Linear amortizing swap + MaturityStrikeByDeltaGamma basket matching C++ QuantLib 2bcbddf
    let mut nom_fix = Vec::with_capacity(10);
    let mut nom_flt = Vec::with_capacity(20);
    for i in 0..10 {
        let w = 1.0 - (i as f64) / 10.0;
        nom_fix.push(w);
        nom_flt.push(w);
        nom_flt.push(w);
    }
    let amort_swap = DatedNonstandardSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        euribor6m.clone(),
        NonstandardSwapScheduleTerms {
            side: SwapType::Payer,
            fixed_notionals: &nom_fix,
            fixed_rates: &[strike; 10],
            fixed_clock: &DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixed_payment: pay,
            floating_notionals: &nom_flt,
            gearings: &[1.0],
            spreads: &[0.0],
            float_clock: &DayCounter::Act360,
            float_payment: pay,
            coupon_convention: Default::default(),
            intermediate_capital_exchange: false,
            final_capital_exchange: false,
        },
    )
    .unwrap();
    let amort_swaption =
        DatedNonstandardSwaption::from_exercise_dates(amort_swap, ex_dates).unwrap();
    let amort_npv = amort_swaption
        .price(
            &dg_fit.model,
            &mkt,
            &yts_ois,
            &dc,
            GsrSwaptionGrid::new(64, 7.0),
        )
        .unwrap();
    near(amort_npv, 0.002525082038649171, 2e-6);

    let dg_amort = generate_calibrating_swaption_basket(
        &amort_swaption,
        &dg_fit.model,
        &swap_base,
        CalibrationBasketType::MaturityStrikeByDeltaGamma,
        &yts_6m,
        &dc,
        &yts_ois,
        &dc,
        &dc,
        flat_vol,
    )
    .unwrap();
    // Compare solved equivalent notionals, deal strikes, and shortened maturities against C++ oracle:
    near(dg_amort[0].notional(), 0.719201950555563, 2e-3);
    near(dg_amort[1].notional(), 0.6419681272119769, 2e-3);
    near(dg_amort[2].notional(), 0.5643908601906779, 2e-3);
    for b in &dg_amort[..3] {
        near(b.strike(), 0.04, 1e-4);
        assert!(b.end() < maturity);
    }

    // 4. CMS 10Y vs Euribor 6M FloatFloatSwaption matching C++ QuantLib 2bcbddf (`Gaussian1dModels.cpp`)
    let ff_swap = DatedFloatFloatSwap::from_schedules(
        SwapType::Payer,
        FloatFloatIndex::Cms(swap_base),
        FloatFloatLegTerms {
            schedule: &fixed_sched,
            day_counter: &DayCounter::Thirty360(Thirty360Convention::BondBasis),
            payment: pay,
            notionals: &[1.0],
            gearings: &[1.0],
            spreads: &[0.0],
            caps: &[],
            floors: &[],
        },
        FloatFloatIndex::Ibor(euribor6m),
        FloatFloatLegTerms {
            schedule: &float_sched,
            day_counter: &DayCounter::Act360,
            payment: pay,
            notionals: &[1.0],
            gearings: &[1.0],
            spreads: &[0.0010],
            caps: &[],
            floors: &[],
        },
        false,
        false,
    )
    .unwrap();
    let ff_exercises: Vec<Date> = naive_basket.iter().map(|h| h.expiry()).collect();
    let ff_swaption = DatedFloatFloatSwaption::new(ff_swap, ff_exercises)
        .unwrap()
        .with_include_todays_exercise(true);
    let ff_mkt = FloatFloatMarket {
        as_of: ref_date,
        history1: &fixings,
        history2: &fixings,
        policy: FixingPolicy::default(),
        forward1: &yts_6m,
        forward1_clock: &dc,
        cms_discount1: Some((&yts_ois, &dc)),
        forward2: &yts_6m,
        forward2_clock: &dc,
        cms_discount2: None,
        discount: &yts_ois,
        discount_clock: &dc,
        today_cms: TodayFixing::UseIfKnown,
    };
    let ff_val = ff_swaption
        .price(&naive_fit.model, &ff_mkt, GsrSwaptionGrid::new(64, 7.0))
        .unwrap();
    near(ff_val.npv, 0.00429118149212663, 2e-6);
    near(ff_val.underlying_npv, 0.00525035057217229, 2e-6);
}

#[test]
fn float_float_swaption_matches_quantlib_test_suite_benchmarks_and_ad_sensitivities() {
    // Reproduces QuantLib test-suite/floatfloatswap.cpp `testGaussian1dFloatFloatSwaptionCoverage`.
    // QuantLib TopLevelFixture default evaluationDate in test-suite is 15-Sep-2015 (adjusted on TARGET).
    // Note: in CommonVars, curve is flat 5% Act365Fixed on settlement = today + 2bd, while Gsr uses
    // that curve (referenceDate = settlement)!
    let today = ymd(2015, 9, 15);
    let euribor3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor3m.fixing_calendar().clone());
    let settlement = cal
        .try_advance(
            today,
            Period::Days(2),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(settlement, 0.05_f64);
    let model = DatedGsrModel::constant(settlement, dc.clone(), 0.03, 0.01, 60.0).unwrap();

    let maturity = cal
        .try_advance(
            settlement,
            Period::Years(5),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )
        .unwrap();
    let bdc = BusinessDayConvention::ModifiedFollowing;
    let sched1 = ScheduleBuilder::new(settlement, maturity, Period::Months(3), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let sched2 = ScheduleBuilder::new(settlement, maturity, Period::Months(6), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: bdc,
        lag_business_days: 0,
    };

    let swap = DatedFloatFloatSwap::from_schedules(
        SwapType::Payer,
        FloatFloatIndex::Ibor(euribor3m.clone()),
        FloatFloatLegTerms {
            schedule: &sched1,
            day_counter: euribor3m.day_counter(),
            payment: pay,
            notionals: &[100.0],
            gearings: &[1.0],
            spreads: &[0.001],
            caps: &[],
            floors: &[],
        },
        FloatFloatIndex::Ibor(euribor6m.clone()),
        FloatFloatLegTerms {
            schedule: &sched2,
            day_counter: euribor6m.day_counter(),
            payment: pay,
            notionals: &[100.0],
            gearings: &[1.0],
            spreads: &[-0.001],
            caps: &[],
            floors: &[],
        },
        false,
        false,
    )
    .unwrap();

    // Fair spread & payer/receiver symmetry check on deterministic plain pricing (at `today`, before spot fixing):
    let curve_today = FlatForwardCurve::new(today, 0.05_f64);
    let fix1 = IndexFixings::empty(&euribor3m);
    let fix2 = IndexFixings::empty(&euribor6m);
    let m1 = IndexMarket {
        as_of: today,
        history: &fix1,
        policy: FixingPolicy::default(),
        forward: &curve_today,
        curve_clock: &dc,
    };
    let m2 = IndexMarket {
        as_of: today,
        history: &fix2,
        policy: FixingPolicy::default(),
        forward: &curve_today,
        curve_clock: &dc,
    };
    let (_, _, _, fair1, fair2) = swap
        .price_plain(&m1, &m2, &curve_today, &dc, SwapValuationDates::at(today))
        .unwrap();
    let swap_at_fair1 = DatedFloatFloatSwap::from_schedules(
        SwapType::Payer,
        FloatFloatIndex::Ibor(euribor3m.clone()),
        FloatFloatLegTerms {
            schedule: &sched1,
            day_counter: euribor3m.day_counter(),
            payment: pay,
            notionals: &[100.0],
            gearings: &[1.0],
            spreads: &[fair1.unwrap()],
            caps: &[],
            floors: &[],
        },
        FloatFloatIndex::Ibor(euribor6m.clone()),
        FloatFloatLegTerms {
            schedule: &sched2,
            day_counter: euribor6m.day_counter(),
            payment: pay,
            notionals: &[100.0],
            gearings: &[1.0],
            spreads: &[-0.001],
            caps: &[],
            floors: &[],
        },
        false,
        false,
    )
    .unwrap();
    let (npv_zero, _, _, _, _) = swap_at_fair1
        .price_plain(&m1, &m2, &curve_today, &dc, SwapValuationDates::at(today))
        .unwrap();
    near(npv_zero, 0.0, 1e-11);
    assert!(fair2.unwrap().is_finite());

    // Bermudan exercise dates & exact QuantLib floatfloatswap.cpp numbers!
    let ex1 = cal
        .try_advance(
            today,
            Period::Years(2),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let ex2 = cal
        .try_advance(
            today,
            Period::Years(3),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let ff_mkt = FloatFloatMarket {
        as_of: settlement,
        history1: &fix1,
        history2: &fix2,
        policy: FixingPolicy::default(),
        forward1: &curve,
        forward1_clock: &dc,
        cms_discount1: None,
        forward2: &curve,
        forward2_clock: &dc,
        cms_discount2: None,
        discount: &curve,
        discount_clock: &dc,
        today_cms: TodayFixing::UseIfKnown,
    };

    let grid_non_flat =
        GsrSwaptionGrid::new(12, 5.0).with_integration(GsrGridIntegration::CubicSpline {
            extrapolate_payoff: true,
            flat_extrapolation: false,
        });
    let grid_flat =
        GsrSwaptionGrid::new(12, 5.0).with_integration(GsrGridIntegration::CubicSpline {
            extrapolate_payoff: true,
            flat_extrapolation: true,
        });

    let swpt_base = DatedFloatFloatSwaption::new(swap.clone(), vec![ex1, ex2]).unwrap();
    let non_flat_call = swpt_base.price(&model, &ff_mkt, grid_non_flat).unwrap();
    near(non_flat_call.npv, 4.337_753_284_211_103e-6, 1e-13);
    near(non_flat_call.underlying_npv, -2.0382601863022205, 1e-12);

    let swpt_flat_no_oas = DatedFloatFloatSwaption::new(swap.clone(), vec![ex1, ex2])
        .unwrap()
        .with_probabilities(GsrProbabilityMode::Naive);
    let flat_no_oas = swpt_flat_no_oas.price(&model, &ff_mkt, grid_flat).unwrap();
    near(flat_no_oas.npv, 4.338_965_667_892_816e-6, 1e-13);
    near(flat_no_oas.underlying_npv, -2.038_261_406_267_515, 1e-12);

    let swpt_flat_oas = DatedFloatFloatSwaption::new(swap, vec![ex1, ex2])
        .unwrap()
        .with_oas(0.002)
        .unwrap()
        .with_probabilities(GsrProbabilityMode::Naive);
    let flat_oas = swpt_flat_oas.price(&model, &ff_mkt, grid_flat).unwrap();
    near(flat_oas.npv, 4.344_188_168_585_053e-6, 1e-13);
    near(flat_oas.underlying_npv, -2.0374506538029644, 1e-12);
    let probs = flat_oas.probabilities.unwrap();
    near(probs[0], 0.0, 1e-14);
    near(probs[1], 0.00021216088140772944, 1e-13);
    near(probs[2], 0.9938003565136738, 1e-13);

    // Capped/floored float-float swaption Dual AD vega & rate sensitivity check:
    let price_dual = |[r, sig]: [Dual<2>; 2]| {
        let c_d = FlatForwardCurve::new(settlement, r);
        let m_d =
            DatedGsrModel::constant(settlement, dc.clone(), Dual::from_value(0.03), sig, 60.0)
                .unwrap();
        let cap_swap = DatedFloatFloatSwap::from_schedules(
            SwapType::Payer,
            FloatFloatIndex::Ibor(euribor3m.clone()),
            FloatFloatLegTerms {
                schedule: &sched1,
                day_counter: euribor3m.day_counter(),
                payment: pay,
                notionals: &[100.0],
                gearings: &[Dual::from_value(1.0)],
                spreads: &[Dual::from_value(0.002)],
                caps: &[Some(Dual::from_value(0.06))],
                floors: &[Some(Dual::from_value(0.03))],
            },
            FloatFloatIndex::Ibor(euribor6m.clone()),
            FloatFloatLegTerms {
                schedule: &sched2,
                day_counter: euribor6m.day_counter(),
                payment: pay,
                notionals: &[100.0],
                gearings: &[Dual::from_value(1.0)],
                spreads: &[Dual::from_value(0.0)],
                caps: &[],
                floors: &[],
            },
            true,
            true,
        )
        .unwrap();
        let reb = vec![
            ExerciseRebate {
                amount: Dual::from_value(0.25),
                payment_date: ex1,
            },
            ExerciseRebate {
                amount: Dual::from_value(0.10),
                payment_date: ex2,
            },
        ];
        let swpt = DatedFloatFloatSwaption::new(cap_swap, vec![ex1, ex2])
            .unwrap()
            .with_rebates(reb)
            .unwrap();
        let mkt_d = FloatFloatMarket {
            as_of: settlement,
            history1: &fix1,
            history2: &fix2,
            policy: FixingPolicy::default(),
            forward1: &c_d,
            forward1_clock: &dc,
            cms_discount1: None,
            forward2: &c_d,
            forward2_clock: &dc,
            cms_discount2: None,
            discount: &c_d,
            discount_clock: &dc,
            today_cms: TodayFixing::UseIfKnown,
        };
        swpt.price(&m_d, &mkt_d, grid_non_flat).unwrap().npv
    };

    let base_ad = price_dual([Dual::variable(0.05, 0), Dual::variable(0.01, 1)]);
    let eps = 1e-6;
    let r_up = price_dual([Dual::from_value(0.05 + eps), Dual::from_value(0.01)]).val;
    let r_dn = price_dual([Dual::from_value(0.05 - eps), Dual::from_value(0.01)]).val;
    let s_up = price_dual([Dual::from_value(0.05), Dual::from_value(0.01 + eps)]).val;
    let s_dn = price_dual([Dual::from_value(0.05), Dual::from_value(0.01 - eps)]).val;
    near(base_ad.d[0], (r_up - r_dn) / (2.0 * eps), 1e-4);
    near(base_ad.d[1], (s_up - s_dn) / (2.0 * eps), 1e-4);
}

#[test]
fn hagan_irregular_swaption_matches_cpp_quantlib_oracle_level_vanilla_and_dual2_ad() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let exercise = cal
        .try_advance(today, Period::Years(1), bdc, false)
        .unwrap();
    let start = euribor6m.value_date(exercise).unwrap();
    let end = cal
        .try_advance(start, Period::Years(4), bdc, false)
        .unwrap();

    let fxd_sched = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .rule(DateGenerationRule::Backward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let flt_sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .rule(DateGenerationRule::Backward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: bdc,
        lag_business_days: 0,
    };
    let conv = HaganStandardSwapConvention {
        fixed_tenor: Period::Years(1),
        fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
        fixed_convention: bdc,
        fixed_calendar: cal.clone(),
        settlement: DatedSwaptionSettlement::Physical,
    };

    // 1. Exact C++ QuantLib 2bcbddf HaganIrregularSwaptionEngine benchmark:
    let yts = FlatForwardCurve::new(today, 0.03_f64);
    let fixings = IndexFixings::empty(&euribor6m);
    let mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &yts,
        curve_clock: &dc,
    };
    // Note: start = 2026-01-19 (Mon), end = 2030-01-21 (Mon); Backward schedule has a 2-day front stub
    // (5 fixed periods, 9 float periods), where C++ FixedRateLeg/IborLeg pad the trailing notional/rate!
    let irreg_swap = DatedNonstandardSwap::from_schedules(
        &fxd_sched,
        &flt_sched,
        euribor6m.clone(),
        NonstandardSwapScheduleTerms {
            side: SwapType::Payer,
            fixed_notionals: &[100.0, 80.0, 60.0, 40.0, 40.0],
            fixed_rates: &[0.025, 0.030, 0.035, 0.040, 0.040],
            fixed_clock: &DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixed_payment: pay,
            floating_notionals: &[100.0, 100.0, 80.0, 80.0, 60.0, 60.0, 40.0, 40.0, 40.0],
            gearings: &[1.0],
            spreads: &[0.0020],
            float_clock: &DayCounter::Act360,
            float_payment: pay,
            coupon_convention: Default::default(),
            intermediate_capital_exchange: false,
            final_capital_exchange: false,
        },
    )
    .unwrap();

    let hagan = price_hagan_irregular_swaption(
        &irreg_swap,
        exercise,
        &conv,
        &mkt,
        &yts,
        &dc,
        today,
        &dc,
        |_| {
            Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: 0.0080,
            })
        },
    )
    .unwrap();
    // Matches C++ HaganIrregularSwaptionEngine (which solves lambda* with Brent accuracy 1e-8 vs 1e-13 here):
    near(hagan.npv, 0.8830701726558301, 1e-6);

    // 2. Exact reduction to DatedEuropeanSwaption on a level swap (weights = [0, ..., 0, N]):
    let vanilla = DatedIborSwap::from_schedules(
        &fxd_sched,
        &flt_sched,
        DatedIborSwapTerms {
            side: SwapType::Receiver,
            notional: 50.0,
            index: euribor6m.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let euro = DatedEuropeanSwaption::new(
        vanilla.clone(),
        exercise,
        0.032,
        0.0015,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let euro_val = euro
        .price(&mkt, &yts, &dc, today, &dc, false, |_| {
            Ok(SwaptionVolQuote {
                model: OptionletModel::ShiftedLognormal { shift: 0.02 },
                volatility: 0.18,
            })
        })
        .unwrap();

    let level_nonstd = DatedNonstandardSwap::from_vanilla(&vanilla, 0.032, 1.0, 0.0015).unwrap();
    let hagan_level = price_hagan_irregular_swaption(
        &level_nonstd,
        exercise,
        &conv,
        &mkt,
        &yts,
        &dc,
        today,
        &dc,
        |_| {
            Ok(SwaptionVolQuote {
                model: OptionletModel::ShiftedLognormal { shift: 0.02 },
                volatility: 0.18,
            })
        },
    )
    .unwrap();
    near(hagan_level.npv, euro_val.npv, 1e-12);
    let n_comp = hagan_level.components.len();
    for c in &hagan_level.components[..n_comp - 1] {
        near(c.weight, 0.0, 1e-12);
    }
    near(hagan_level.components[n_comp - 1].weight, 50.0, 1e-11);

    // 3. Dual2 AD first and second derivatives wrt curve rate and normal vol:
    let eval_d2 = |[r, vol]: [Dual2<2>; 2]| {
        let yts_d = FlatForwardCurve::new(today, r);
        let mkt_d = IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &yts_d,
            curve_clock: &dc,
        };
        let sw_d = DatedNonstandardSwap::from_schedules(
            &fxd_sched,
            &flt_sched,
            euribor6m.clone(),
            NonstandardSwapScheduleTerms {
                side: SwapType::Payer,
                fixed_notionals: &[100.0, 80.0, 60.0, 40.0, 40.0],
                fixed_rates: [0.025, 0.030, 0.035, 0.040, 0.040]
                    .map(Dual2::from_value)
                    .as_slice(),
                fixed_clock: &DayCounter::Thirty360(Thirty360Convention::BondBasis),
                fixed_payment: pay,
                floating_notionals: &[100.0, 100.0, 80.0, 80.0, 60.0, 60.0, 40.0, 40.0, 40.0],
                gearings: &[Dual2::from_value(1.0)],
                spreads: &[Dual2::from_value(0.0020)],
                float_clock: &DayCounter::Act360,
                float_payment: pay,
                coupon_convention: Default::default(),
                intermediate_capital_exchange: false,
                final_capital_exchange: false,
            },
        )
        .unwrap();
        price_hagan_irregular_swaption(
            &sw_d,
            exercise,
            &conv,
            &mkt_d,
            &yts_d,
            &dc,
            today,
            &dc,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: vol,
                })
            },
        )
        .unwrap()
        .npv
    };

    let d2_res = eval_d2([Dual2::variable(0.03, 0), Dual2::variable(0.0080, 1)]);
    let h = 1e-5;
    let p_rp = eval_d2([Dual2::from_value(0.03 + h), Dual2::from_value(0.0080)]).val;
    let p_rm = eval_d2([Dual2::from_value(0.03 - h), Dual2::from_value(0.0080)]).val;
    let p_vp = eval_d2([Dual2::from_value(0.03), Dual2::from_value(0.0080 + h)]).val;
    let p_vm = eval_d2([Dual2::from_value(0.03), Dual2::from_value(0.0080 - h)]).val;
    near(d2_res.d1[0], (p_rp - p_rm) / (2.0 * h), 1e-5);
    near(d2_res.d1[1], (p_vp - p_vm) / (2.0 * h), 1e-5);
    near(
        d2_res.d2[0][0],
        (p_rp - 2.0 * d2_res.val + p_rm) / (h * h),
        1e-2,
    );
    near(
        d2_res.d2[1][1],
        (p_vp - 2.0 * d2_res.val + p_vm) / (h * h),
        1e-2,
    );
}
