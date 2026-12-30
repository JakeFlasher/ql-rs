mod common;

use common::{near, ymd};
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

fn rebate_claim<T: ql_ad::Real>(
    model: &DatedGsrModel<T>,
    rate: T,
    oas: T,
    rebates: &[(Date, T)],
    probabilities: GsrProbabilityMode,
) -> Result<ql_rates::DatedNonstandardSwaptionValue<T>, ql_rates::DatedNonstandardSwaptionError> {
    use ql_rates::{NonstandardFixedFlow, NonstandardFloatingFlow};
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let start = ymd(2026, 3, 2);
    let end = ymd(2026, 9, 2);
    let dc = DayCounter::Act365Fixed;
    let coupon = ql_instruments::IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        dc.clone(),
        Some((start, end)),
        Default::default(),
    )
    .unwrap();
    let swap = DatedNonstandardSwap::new(
        SwapType::Payer,
        index.clone(),
        vec![NonstandardFixedFlow {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 0.5,
            notional: 100.,
            fixed_rate: T::zero(),
            redemption: None,
        }],
        vec![NonstandardFloatingFlow {
            coupon,
            notional: 100.,
            gearing: T::zero(),
            spread: T::zero(),
            redemption: None,
        }],
    )?;
    let as_of = model.reference_date();
    let curve = FlatForwardCurve::new(as_of, rate);
    let fixings = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let option =
        DatedNonstandardSwaption::from_exercise_dates(swap, rebates.iter().map(|r| r.0).collect())?
            .with_rebates(
                rebates
                    .iter()
                    .map(|&(payment_date, amount)| ExerciseRebate {
                        payment_date,
                        amount,
                    })
                    .collect(),
            )?
            .with_oas(oas)?
            .with_probabilities(probabilities);
    option.price_with_details(model, &market, &curve, &dc, GsrSwaptionGrid::new(16, 8.))
}

#[test]
fn deterministic_exercise_discounts_spread_through_notice_and_returns_indicators() {
    let c = Dual2::<1>::from_value;
    let model = DatedGsrModel::constant(
        ymd(2025, 1, 1),
        DayCounter::Act365Fixed,
        c(0.03),
        c(0.),
        30.,
    )
    .unwrap();
    let notice = ymd(2026, 1, 1);
    let oas = Dual2::variable(0.03, 0);
    for mode in [GsrProbabilityMode::Naive, GsrProbabilityMode::Digital] {
        let v = rebate_claim(&model, c(0.02), oas, &[(notice, c(100.))], mode).unwrap();
        let pv = 100. * (-0.05_f64).exp();
        near(v.npv.val, pv, 1e-12);
        near(v.npv.d1[0], -pv, 1e-12);
        near(v.npv.d2[0][0], pv, 1e-12);
        let indicators = v.probabilities.unwrap();
        near(indicators[0].val, (-0.03_f64).exp(), 1e-13);
        assert_eq!(indicators[1].into_parts(), c(0.).into_parts());
        let out = rebate_claim(&model, c(0.02), oas, &[(notice, c(-10.))], mode).unwrap();
        assert_eq!(out.npv.into_parts(), c(0.).into_parts());
        near(out.probabilities.unwrap()[1].val, (-0.03_f64).exp(), 1e-13);
    }
}

#[test]
fn coincident_model_times_keep_the_later_exercise_and_its_cash_date() {
    let model = DatedGsrModel::constant(
        ymd(2025, 1, 1),
        DayCounter::Thirty360(Thirty360Convention::European),
        0.03,
        0.001,
        2.,
    )
    .unwrap();
    let (a, b) = (ymd(2026, 1, 30), ymd(2026, 1, 31));
    assert_eq!(
        model.time_from_reference(a).unwrap(),
        model.time_from_reference(b).unwrap()
    );
    let v = rebate_claim(
        &model,
        0.02,
        0.,
        &[(a, 30.), (b, 100.)],
        GsrProbabilityMode::Naive,
    )
    .unwrap();
    let t = DayCounter::Act365Fixed.year_fraction(model.reference_date(), b, None, None);
    near(v.npv, 100. * (-0.02 * t).exp(), 1e-10);
    near(v.probabilities.unwrap()[1], 1., 1e-12);
}

#[test]
fn bond_numeraire_units_cancel_even_when_their_discount_is_subnormal() {
    for horizon in [1., 30., 36_000.] {
        let model = DatedGsrModel::constant(
            ymd(2025, 1, 1),
            DayCounter::Act365Fixed,
            0.03,
            1e-9,
            horizon,
        )
        .unwrap();
        let v = rebate_claim(
            &model,
            0.02,
            0.,
            &[(ymd(2026, 1, 1), 100.)],
            GsrProbabilityMode::Digital,
        )
        .unwrap();
        near(v.npv, 100. * (-0.02_f64).exp(), 1e-11);
        near(v.probabilities.unwrap()[0], 1., 1e-12);
    }
}

#[test]
fn reject_unrepresentable_gaussian_state_and_balance_grids() {
    assert!(!GsrSwaptionGrid::new(usize::MAX, 7.).valid());
    for grid in [
        GsrSwaptionGrid::with_total_points(usize::MAX, 7., GsrGridIntegration::PiecewiseLinear),
        GsrSwaptionGrid::new(16, f64::MAX),
        GsrSwaptionGrid::new(16, f64::from_bits(1)),
    ] {
        assert!(!grid.valid());
    }
    let bgs = ql_rates::LgmBgsEngine::default();
    assert!(
        !ql_rates::LgmBgsEngine {
            balance_points: usize::MAX,
            ..bgs
        }
        .valid()
    );
    assert!(
        !ql_rates::LgmBgsEngine {
            state_points: usize::MAX,
            ..bgs
        }
        .valid()
    );
}

#[test]
fn oas_accrues_to_the_cash_date_once_with_inclusive_model_clock() {
    let at = ymd(2025, 1, 1);
    let notice = at.add_days(359);
    let c = Dual::<1>::from_value;
    let spread = Dual::variable(0.03, 0);
    for sigma in [0., 1e-9] {
        let m = DatedGsrModel::constant(at, DayCounter::Act360IncludeLast, c(0.03), c(sigma), 2.)
            .unwrap();
        let v = rebate_claim(
            &m,
            c(0.),
            spread,
            &[(notice, c(100.))],
            GsrProbabilityMode::Naive,
        )
        .unwrap();
        let expected = 100. * (-0.03_f64).exp();
        near(v.npv.val, expected, 1e-11);
        near(v.npv.d[0], -expected, 1e-11);
    }
}

fn single_nonstandard_flow<T: ql_ad::Real>(
    index: Arc<RateIndex>,
    nominal: f64,
    gearing: T,
    spread: T,
    redemption: Option<f64>,
    ex: bool,
) -> DatedNonstandardSwap<T> {
    use ql_rates::{NonstandardFixedFlow, NonstandardFloatingFlow};
    let start = ymd(2026, 3, 2);
    let end = ymd(2026, 9, 2);
    let coupon = ql_instruments::IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        DayCounter::Act365Fixed,
        None,
        Default::default(),
    )
    .unwrap();
    let coupon = if ex {
        coupon.with_ex_coupon_date(start).unwrap()
    } else {
        coupon
    };
    DatedNonstandardSwap::new(
        SwapType::Payer,
        index,
        vec![NonstandardFixedFlow {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: coupon.accrual_fraction(),
            notional: nominal,
            fixed_rate: T::from_f64(0.02),
            redemption: None,
        }],
        vec![NonstandardFloatingFlow {
            coupon,
            notional: nominal,
            gearing,
            spread,
            redemption,
        }],
    )
    .unwrap()
}

#[test]
fn an_ex_coupon_date_does_not_detach_redemption_principal() {
    let at = ymd(2026, 3, 2);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.);
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let model = DatedGsrModel::constant(at, dc.clone(), 0.03, 0., 2.).unwrap();
    for redemption in [None, Some(100.)] {
        let s = single_nonstandard_flow(index.clone(), 100., 1., 0., redemption, true);
        let cash = redemption.unwrap_or(0.);
        let expected = cash - 2. * s.fixed_leg()[0].accrual_fraction;
        let (pv, _, float) = s
            .price(&market, &f, &dc, SwapValuationDates::at(at))
            .unwrap();
        near(float, cash, 1e-14);
        near(pv, expected, 1e-14);
        let right = HwExerciseRight {
            notice: at,
            effective: at,
        };
        let opt = DatedNonstandardSwaption::new(s, vec![right]).unwrap();
        near(
            opt.underlying_npv_at(right, 0., &model, &market, &f, &dc)
                .unwrap(),
            expected,
            1e-14,
        );
    }
}

#[test]
fn zero_gearing_skips_only_inactive_fixings_and_preserves_signed_cash() {
    type J = Dual<1>;
    let c = J::from_value;
    let at = ymd(2026, 3, 2);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(at, c(0.));
    let missing = IndexFixings::empty(&index);
    let price = |g, history| {
        let market = IndexMarket {
            as_of: at,
            history,
            forward: &curve,
            policy: Default::default(),
            curve_clock: &dc,
        };
        let s = single_nonstandard_flow(index.clone(), -100., g, c(0.03), None, false);
        s.price(&market, &curve, &dc, SwapValuationDates::at(at))
            .map(|(_, _, f)| f / s.fixed_leg()[0].accrual_fraction)
    };
    near(price(c(0.), &missing).unwrap().val, -3., 1e-14);
    let g = J::variable(0., 0);
    assert!(price(g, &missing).is_err());
    let known =
        IndexFixings::try_new(&index, vec![(index.fixing_date(at).unwrap(), 0.04)]).unwrap();
    let v = price(g, &known).unwrap();
    near(v.val, -3., 1e-14);
    near(v.d[0], -4., 1e-14);
}

#[test]
fn checked_nonstandard_valuations_reject_nonfinite_cash() {
    let at = ymd(2026, 3, 2);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, -0.05);
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let s = single_nonstandard_flow(index.clone(), 100., 1., 0., Some(f64::MAX), false);
    assert!(matches!(
        s.price(&market, &f, &dc, SwapValuationDates::at(at)),
        Err(ql_rates::DatedNonstandardSwaptionError::InvalidValue)
    ));
    let m = DatedGsrModel::constant(at, dc.clone(), 0.03, 0., 2.).unwrap();
    let right = HwExerciseRight {
        notice: at,
        effective: at,
    };
    let opt = DatedNonstandardSwaption::new(s, vec![right]).unwrap();
    assert!(matches!(
        opt.underlying_npv_at(right, 0., &m, &market, &f, &dc),
        Err(ql_rates::DatedNonstandardSwaptionError::InvalidValue)
    ));
}

#[test]
fn plain_float_float_skips_inactive_indices_and_rejects_crossed_bounds() {
    let at = ymd(2026, 3, 2);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.);
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let idx = FloatFloatIndex::Ibor(index.clone());
    let flow = ql_rates::FloatFloatFlow {
        reset_date: at,
        accrual_end: at.add_days(180),
        fixing_date: index.fixing_date(at).unwrap(),
        payment_date: at.add_days(180),
        accrual_fraction: 0.5,
        notional: 100.,
        gearing: 0.,
        spread: 0.02,
        cap: None,
        floor: None,
        redemption: None,
    };
    let make = |second| {
        DatedFloatFloatSwap::new(
            SwapType::Payer,
            idx.clone(),
            vec![flow],
            idx.clone(),
            vec![second],
        )
    };
    let swap = make(ql_rates::FloatFloatFlow {
        spread: 0.05,
        ..flow
    })
    .unwrap();
    let v = swap
        .price_plain(&market, &market, &f, &dc, SwapValuationDates::at(at))
        .unwrap();
    near(v.0, 1.5, 1e-14);
    near(v.3.unwrap(), 0.05, 1e-14);
    assert!(
        make(ql_rates::FloatFloatFlow {
            cap: Some(0.02),
            floor: Some(0.03),
            ..flow
        })
        .is_err()
    );
}

fn price_hagan_coupon<T: ql_ad::Real>(
    swap: &DatedNonstandardSwap<T>,
    exercise: Date,
    mut quote: impl FnMut() -> Result<T, ql_rates::DatedNonstandardSwaptionError>,
) -> Result<ql_rates::HaganIrregularSwaptionValue<T>, ql_rates::DatedNonstandardSwaptionError> {
    let at = ymd(2025, 3, 3);
    let index = swap.index();
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, T::from_f64(0.03));
    let history = IndexFixings::empty(index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let conv = HaganStandardSwapConvention {
        fixed_tenor: Period::Months(6),
        fixed_clock: dc.clone(),
        fixed_convention: BusinessDayConvention::Unadjusted,
        fixed_calendar: Arc::new(index.fixing_calendar().clone()),
        settlement: DatedSwaptionSettlement::Physical,
    };
    price_hagan_irregular_swaption(swap, exercise, &conv, &market, &f, &dc, at, &dc, |_| {
        Ok(SwaptionVolQuote {
            model: OptionletModel::Normal,
            volatility: quote()?,
        })
    })
}

#[test]
fn hagan_replication_preserves_cash_units_and_lookup_errors() {
    use ql_ad::TapeScope;
    use ql_rates::DatedNonstandardSwaptionError as Error;
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let value = |n, fail| {
        let s = single_nonstandard_flow(index.clone(), n, 1., 0.001, None, false);
        let exercise = s.floating_leg()[0].coupon.fixing_date();
        price_hagan_coupon(&s, exercise, || {
            if fail {
                TapeScope::with_active(|t| t.input(1.));
                Err(Error::InvalidClock)
            } else {
                Ok(0.01)
            }
        })
    };
    let unit = value(1., false).unwrap();
    for n in [1e-318, 1e-120, 1e120, 1e308] {
        let scaled = value(n, false).unwrap();
        near(scaled.npv, unit.npv * n, 1e-14 * n);
        near(scaled.lambda, unit.lambda, 1e-14);
    }
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(2.));
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(value(1., true), Err(Error::InvalidClock)));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let y = x * x;
    assert_eq!(guard.stop().unwrap().gradient_from(y).gradient(x), 4.);
}

#[test]
fn hagan_gearing_shift_matches_a_single_coupon_replication_through_fourth_order() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let g = J::variable(Jet1::variable(Dual2::variable(0.9, 0)));
    let s = single_nonstandard_flow(index, 100., g, c(0.001), None, false);
    let reset = s.floating_leg()[0].coupon.fixing_date();
    let v = price_hagan_coupon(&s, reset, || Ok(c(0.01))).unwrap();
    // Mar 2 to Sep 2. With one accrual the two replication equations
    // reduce to w (1 + Fτ) = N (1 + gFτ) and λw = N (K − gF).
    let tau = 184. / 365.;
    let f = (0.03_f64 * tau).exp_m1() / (184. / 360.);
    let weight = (c(1.) + g * f * tau) * (100. / (1. + f * tau));
    let lambda = (c(0.019) - g * f) * 100. / weight;
    for (got, want) in [(v.lambda, lambda), (v.components[0].weight, weight)] {
        near(got.val(), want.val(), 1e-12);
        near(got.dv.val(), want.dv.val(), 1e-12);
        near(got.dv.dv.val, want.dv.dv.val, 1e-12);
        near(got.dv.dv.d1[0], want.dv.dv.d1[0], 1e-14);
        near(got.dv.dv.d2[0][0], want.dv.dv.d2[0][0], 1e-14);
    }
}

#[test]
fn hagan_basket_keeps_the_positive_branch_for_a_long_fixed_accrual() {
    let at = ymd(2024, 1, 1);
    let start = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(ql_time::BitsetCalendar::null_calendar());
    let bdc = BusinessDayConvention::Unadjusted;
    let idx = Arc::new(
        RateIndex::ibor(
            "CleanIbor6m",
            Period::Months(6),
            cal.clone(),
            0,
            bdc,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let conv = HaganStandardSwapConvention {
        fixed_tenor: Period::Years(3),
        fixed_clock: dc.clone(),
        fixed_convention: bdc,
        fixed_calendar: cal.clone(),
        settlement: DatedSwaptionSettlement::Physical,
    };
    let quote = SwaptionVolQuote {
        model: OptionletModel::Normal,
        volatility: 0.01,
    };
    for (years, rate) in [(3, 0.03), (90, 0.)] {
        let curve = FlatForwardCurve::new(at, rate);
        let market = IndexMarket {
            as_of: at,
            history: &IndexFixings::empty(&idx),
            forward: &curve,
            policy: Default::default(),
            curve_clock: &dc,
        };
        let end = ymd(2025 + years, 1, 1);
        let schedule = |tenor| {
            ScheduleBuilder::new(start, end, tenor, cal.clone())
                .rule(DateGenerationRule::Backward)
                .convention(conv.fixed_convention)
                .termination_convention(conv.fixed_convention)
                .build()
        };
        let pay = SwapPayment {
            calendar: &cal,
            convention: conv.fixed_convention,
            lag_business_days: 0,
        };
        let fixed = schedule(conv.fixed_tenor);
        let floating = schedule(idx.tenor());
        for side in [SwapType::Payer, SwapType::Receiver] {
            let swap = DatedIborSwap::from_schedules(
                &fixed,
                &floating,
                DatedIborSwapTerms {
                    side,
                    notional: 100.,
                    index: idx.clone(),
                    fixed_tenor: conv.fixed_tenor,
                    float_tenor: idx.tenor(),
                    fixed_clock: dc.clone(),
                    float_clock: idx.day_counter().clone(),
                    fixed_payment: pay,
                    float_payment: pay,
                    coupon_convention: Default::default(),
                },
            )
            .unwrap();
            let ex = swap.floating_leg()[0].fixing_date();
            let s = DatedNonstandardSwap::from_vanilla(&swap, 0.02, 1., 0.).unwrap();
            let v = price_hagan_irregular_swaption(
                &s,
                ex,
                &conv,
                &market,
                &curve,
                &dc,
                at,
                &dc,
                |_| Ok(quote),
            )
            .unwrap();
            let plain = DatedEuropeanSwaption::new(swap, ex, 0.02, 0., conv.settlement)
                .unwrap()
                .price(&market, &curve, &dc, at, &dc, false, |_| Ok(quote))
                .unwrap();
            let (last, earlier) = v.components.split_last().unwrap();
            assert_eq!(v.components.len(), years as usize / 3);
            near(v.npv, plain.npv, 1e-12);
            near(last.weight, 100., 1e-12);
            near(last.strike, 0.02, 1e-14);
            for c in earlier {
                near(c.weight, 0., 1e-12);
            }
        }
    }
}

#[test]
fn hagan_checks_coupon_entitlement_and_nets_only_same_date_principal() {
    use ql_instruments::{IborCoupon, IborCouponError};
    use ql_rates::DatedNonstandardSwaptionError as Error;
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let s = single_nonstandard_flow(index.clone(), 100., 1., 0., None, false);
    let a = s.fixed_leg()[0];
    let b = &s.floating_leg()[0];
    let ex = b.coupon.fixing_date();
    let price = |fixed, floating| {
        let swap = DatedNonstandardSwap::new(s.side(), index.clone(), fixed, floating)?;
        price_hagan_coupon(&swap, ex, || Ok(0.01)).map(|v| v.npv)
    };
    let reference = price(vec![a], vec![b.clone()]).unwrap();
    let mut red = a;
    red.notional = 300.;
    red.redemption = Some(10.);
    let mut back = b.clone();
    back.redemption = Some(10.);
    assert!(matches!(
        price(vec![a, red], vec![b.clone()]),
        Err(Error::InvalidTerms)
    ));
    assert_eq!(
        price(vec![a, red], vec![b.clone(), back.clone()]).unwrap(),
        reference
    );
    red.payment_date = red.payment_date.add_days(1);
    assert!(matches!(
        price(vec![a, red], vec![b.clone(), back.clone()]),
        Err(Error::InvalidTerms)
    ));
    red.payment_date = a.payment_date;
    red.redemption = Some(-10.);
    assert!(matches!(
        price(vec![a, red], vec![b.clone(), back]),
        Err(Error::InvalidTerms)
    ));

    // A one-unit residual between two large exchanges cannot round away.
    let principal = |amount| ql_rates::NonstandardFixedFlow {
        redemption: Some(amount),
        ..a
    };
    let split = vec![a, principal(1e16), principal(1.), principal(-1e16)];
    assert!(matches!(
        price(split.clone(), vec![b.clone()]),
        Err(Error::InvalidTerms)
    ));
    let mut one = b.clone();
    one.redemption = Some(1.);
    assert_eq!(price(split, vec![b.clone(), one]).unwrap(), reference);

    let mut detached = b.clone();
    detached.coupon = b.coupon.clone().with_ex_coupon_date(ex).unwrap();
    assert!(matches!(
        price(vec![a], vec![detached]),
        Err(Error::InvalidTerms)
    ));
    let mut arrears = b.clone();
    arrears.coupon = IborCoupon::resolve(
        index.clone(),
        a.accrual_start,
        a.accrual_end,
        a.payment_date,
        DayCounter::Act365Fixed,
        None,
        ql_instruments::IborCouponConvention {
            in_arrears: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        price(vec![a], vec![arrears]),
        Err(Error::Coupon(IborCouponError::MissingTimingModel))
    ));
}
