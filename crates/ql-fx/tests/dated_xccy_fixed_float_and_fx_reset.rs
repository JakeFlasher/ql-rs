use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{
    CalibratedCurveSystem, Compounding, DiscountCurve, FixingPolicy, FlatForwardCurve,
    IndexFixings, RateIndex, SingleCurveHelper, SwapPayment, SwapValuationDates, TodayFixing,
    YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_fx::{
    DatedFixedVsFloatXccyMarket, DatedFixedVsFloatXccyRateHelper, DatedFixedVsFloatXccySwap,
    DatedFixedVsFloatXccyTerms, DatedFixedXccyLegTerms, DatedFloatXccyLegTerms, DatedFxResetLeg,
    DatedXccyError, DatedXccyLegTerms, DatedXccyMarket, DatedXccySwap, DatedXccyTerms,
    DiscountingFxResetMarket, FxFixings, FxLinkedCashFlow, FxPair, FxPrincipalExchangeMode,
    FxResetConvention, FxResetObservation, XccyFixedVsFloatMarket, XccyLeg, XccyNotionals,
    XccyProjection, XccyQuoteSchedule,
};
use ql_instruments::{
    IborCouponConvention, IborCouponForecast, IndexMarket, OvernightConvention, SwapType,
};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, ModifiedFollowing},
    Date,
    DateGenerationRule::Backward,
    DayCounter, Frequency, Period, ScheduleBuilder, Thirty360Convention,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "got {actual:.16}, expected {expected:.16} (diff {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

#[test]
fn dated_fixed_vs_float_xccy_swap_matches_quantlib_156c70e_ibor_and_daily_spread_overnight() {
    let today = d(2026, 1, 15);
    let cal = Arc::new(BitsetCalendar::target());
    let spot_date = cal
        .try_advance(today, Period::Days(2), Following, false)
        .unwrap();
    let usd_collat = FlatForwardCurve::new(today, 0.042);
    let eur_collat = FlatForwardCurve::new(today, 0.024);
    let eur_fwd = FlatForwardCurve::new(today, 0.027);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let eur_hist = IndexFixings::empty(&euribor6m);

    let end_5y = cal
        .try_advance(
            spot_date,
            Period::Years(5),
            ql_time::BusinessDayConvention::Unadjusted,
            false,
        )
        .unwrap();
    let fix_sch = ScheduleBuilder::new(spot_date, end_5y, Period::Years(1), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let flt_sch = ScheduleBuilder::new(spot_date, end_5y, Period::Months(6), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let cpn_pay = SwapPayment {
        calendar: &cal,
        convention: ModifiedFollowing,
        lag_business_days: 2,
    };
    let prin_pay = SwapPayment {
        calendar: &cal,
        convention: ModifiedFollowing,
        lag_business_days: 0,
    };
    let pair = FxPair::new("EUR", "USD").unwrap();

    // 6A: USD fixed (Quote) vs EUR 6M Euribor (Base), both AtPar and Indexed vs QuantLib 156c70ecb
    for (indexed, exp_npv_usd, exp_fix_usd, exp_flt_eur, exp_fair_rate, exp_fair_sp) in [
        (
            false,
            280_221.143_126_193_5,
            64_114.919_274_126_7,
            199_215.536_617_316_8,
            0.046_767_247_316_289_32,
            -0.004_236_823_754_620_51,
        ),
        (
            true,
            280_240.918_921_122_4,
            64_114.919_274_126_7,
            199_233.766_752_148_5,
            0.046_767_654_323_051_76,
            -0.004_237_207_442_697_85,
        ),
    ] {
        let swap = DatedFixedVsFloatXccySwap::from_schedules(
            &fix_sch,
            &flt_sch,
            DatedFixedVsFloatXccyTerms {
                pair: pair.clone(),
                side: SwapType::Payer,
                fixed_leg: XccyLeg::Quote,
                fixed: DatedFixedXccyLegTerms {
                    notional: 10_850_000.0,
                    tenor: Period::Years(1),
                    accrual_clock: DayCounter::Act360,
                    coupon_payment: cpn_pay,
                    principal_payment: prin_pay,
                },
                floating: DatedFloatXccyLegTerms {
                    notional: 10_000_000.0,
                    index: euribor6m.clone(),
                    tenor: Period::Months(6),
                    accrual_clock: DayCounter::Act360,
                    coupon_convention: IborCouponConvention {
                        forecast: if indexed {
                            IborCouponForecast::Indexed
                        } else {
                            IborCouponForecast::AtPar
                        },
                        ..Default::default()
                    },
                    coupon_payment: cpn_pay,
                    principal_payment: prin_pay,
                    gearing: 1.0,
                },
            },
        )
        .unwrap();
        let mkt = DatedFixedVsFloatXccyMarket {
            float_rates: IndexMarket {
                as_of: today,
                history: &eur_hist,
                policy: FixingPolicy::default(),
                forward: &eur_fwd as &dyn YieldTermStructure<f64>,
                curve_clock: &DayCounter::Act365Fixed,
            },
            base_discount: &eur_collat,
            base_discount_clock: &DayCounter::Act365Fixed,
            quote_discount: &usd_collat,
            quote_discount_clock: &DayCounter::Act365Fixed,
            spot: 1.085,
            spot_date,
        };
        let dates = SwapValuationDates::at(today);
        let val = swap.price(&mkt, dates, 0.041, 0.0012).unwrap();
        close(val.npv, exp_npv_usd, 1e-6);
        close(val.npv_in(XccyLeg::Quote), exp_npv_usd, 1e-6);
        close(val.fixed_leg_native, exp_fix_usd, 1e-6);
        close(val.floating_leg_native, exp_flt_eur, 1e-6);
        close(val.fair_fixed_rate.unwrap(), exp_fair_rate, 1e-13);
        close(val.fair_floating_spread.unwrap(), exp_fair_sp, 1e-13);

        // Repricing at fair_fixed_rate and at fair_floating_spread gives exact zero NPV
        close(
            swap.npv(&mkt, dates, val.fair_fixed_rate.unwrap(), 0.0012)
                .unwrap(),
            0.0,
            1e-7,
        );
        close(
            swap.npv(&mkt, dates, 0.041, val.fair_floating_spread.unwrap())
                .unwrap(),
            0.0,
            1e-7,
        );
    }

    // 6A-ON: EUR fixed (Base) vs USD SOFR (Quote) with daily-compounded spread vs QuantLib 156c70ecb
    let sofr = Arc::new(RateIndex::sofr());
    let sofr_hist = IndexFixings::empty(&sofr);
    let sofr_fwd = FlatForwardCurve::new(today, 0.045);
    let end_2y = cal
        .try_advance(
            spot_date,
            Period::Years(2),
            ql_time::BusinessDayConvention::Unadjusted,
            false,
        )
        .unwrap();
    let eur_fix_2y = ScheduleBuilder::new(spot_date, end_2y, Period::Years(1), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let on_sch_2y = ScheduleBuilder::new(spot_date, end_2y, Period::Months(3), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let on_swap = DatedFixedVsFloatXccySwap::from_mixed_schedules(
        &eur_fix_2y,
        &on_sch_2y,
        DatedFixedVsFloatXccyTerms {
            pair: pair.clone(),
            side: SwapType::Payer,
            fixed_leg: XccyLeg::Base,
            fixed: DatedFixedXccyLegTerms {
                notional: 10_000_000.0,
                tenor: Period::Years(1),
                accrual_clock: DayCounter::Act360,
                coupon_payment: cpn_pay,
                principal_payment: prin_pay,
            },
            floating: DatedFloatXccyLegTerms {
                notional: 10_850_000.0,
                index: sofr.clone(),
                tenor: Period::Months(3),
                accrual_clock: DayCounter::Act360,
                coupon_convention: OvernightConvention {
                    daily_spread: true,
                    ..Default::default()
                },
                coupon_payment: cpn_pay,
                principal_payment: prin_pay,
                gearing: 1.0,
            },
        },
    )
    .unwrap();
    let on_mkt = DatedFixedVsFloatXccyMarket {
        float_rates: IndexMarket {
            as_of: today,
            history: &sofr_hist,
            policy: FixingPolicy::default(),
            forward: &sofr_fwd as &dyn YieldTermStructure<f64>,
            curve_clock: &DayCounter::Act365Fixed,
        },
        base_discount: &eur_collat,
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &usd_collat,
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: 1.085,
        spot_date,
    };
    let on_val = on_swap
        .price(&on_mkt, SwapValuationDates::at(today), 0.025, 0.0020)
        .unwrap();
    close(on_val.npv, 82_932.791_761_071_45, 1e-6);
    close(on_val.fixed_leg_native, -20_322.462_693_196_63, 1e-6);
    close(on_val.floating_leg_native, 104_978.314_648_363_5, 1e-6);
    close(
        on_val.fair_fixed_rate.unwrap(),
        0.028_909_637_825_018_47,
        1e-13,
    );

    // Nonlinear daily-compounded fair_floating_spread reprices the cross-currency swap to 0!
    let fair_daily_sp = on_val.fair_floating_spread.unwrap();
    close(
        on_swap
            .npv(&on_mkt, SwapValuationDates::at(today), 0.025, fair_daily_sp)
            .unwrap(),
        0.0,
        1e-7,
    );

    // Reverse-mode ArenaTape check on DatedFixedVsFloatXccySwap::price (clearing stopped tape!)
    let guard = TapeScope::guard();
    let (spot_var, r_sofr, r_eur, r_usd) = TapeScope::with_active(|t| {
        (
            t.variable(1.085),
            t.variable(0.045),
            t.variable(0.024),
            t.variable(0.042),
        )
    });
    let sofr_fwd_ad = FlatForwardCurve::new(today, r_sofr);
    let eur_disc_ad = FlatForwardCurve::new(today, r_eur);
    let usd_disc_ad = FlatForwardCurve::new(today, r_usd);
    let on_mkt_ad = DatedFixedVsFloatXccyMarket {
        float_rates: IndexMarket {
            as_of: today,
            history: &sofr_hist,
            policy: FixingPolicy::default(),
            forward: &sofr_fwd_ad as &dyn YieldTermStructure<ql_ad::TapeVar<f64>>,
            curve_clock: &DayCounter::Act365Fixed,
        },
        base_discount: &eur_disc_ad,
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &usd_disc_ad,
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: spot_var,
        spot_date,
    };
    let on_ad = on_swap
        .price(
            &on_mkt_ad,
            SwapValuationDates::at(today),
            ql_ad::TapeVar::from_f64(0.025),
            ql_ad::TapeVar::from_f64(0.0020),
        )
        .unwrap();
    let mut tape = guard.stop().unwrap();
    let grads = tape.gradient_from(on_ad.npv);
    let eps = 1e-6;
    let bumped = |ds: f64| {
        let m = DatedFixedVsFloatXccyMarket {
            float_rates: IndexMarket {
                as_of: today,
                history: &sofr_hist,
                policy: FixingPolicy::default(),
                forward: &sofr_fwd as &dyn YieldTermStructure<f64>,
                curve_clock: &DayCounter::Act365Fixed,
            },
            base_discount: &eur_collat,
            base_discount_clock: &DayCounter::Act365Fixed,
            quote_discount: &usd_collat,
            quote_discount_clock: &DayCounter::Act365Fixed,
            spot: 1.085 + ds,
            spot_date,
        };
        on_swap
            .npv(&m, SwapValuationDates::at(today), 0.025, 0.0020)
            .unwrap()
    };
    close(
        grads.gradient(spot_var),
        (bumped(eps) - bumped(-eps)) / (2.0 * eps),
        1e-4,
    );
    tape.clear();
}

#[test]
fn spot_starting_fixed_float_helper_balances_both_notionals_at_spot() {
    let today = d(2024, 5, 15);
    let schedule = XccyQuoteSchedule {
        settlement_days: 2,
        calendar: Arc::new(BitsetCalendar::target()),
        convention: ModifiedFollowing,
        end_of_month: false,
    };
    let spot_date = schedule.effective_date(today).unwrap();
    let clock = DayCounter::Act365Fixed;
    for fixed_leg in [XccyLeg::Base, XccyLeg::Quote] {
        let index = Arc::new(
            match fixed_leg {
                XccyLeg::Quote => RateIndex::euribor(Period::Months(6)),
                XccyLeg::Base => RateIndex::usd_libor(Period::Months(6)),
            }
            .unwrap(),
        );
        let make = |spot| {
            let market = XccyFixedVsFloatMarket {
                as_of: today,
                spot,
                spot_date,
                float_projection: XccyProjection {
                    forward: Arc::new(FlatForwardCurve::new(today, 0.03)),
                    clock: clock.clone(),
                    history: IndexFixings::empty(&index),
                    policy: FixingPolicy::default(),
                },
                collateral_leg: XccyLeg::Base,
                collateral_curve: Arc::new(FlatForwardCurve::new(today, 0.01)),
                collateral_clock: clock.clone(),
                trial_clock: clock.clone(),
            };
            DatedFixedVsFloatXccyRateHelper::from_tenor(
                FxPair::new("EUR", "USD").unwrap(),
                fixed_leg,
                Period::Years(2),
                &schedule,
                Frequency::Annual,
                DayCounter::Thirty360Euro,
                index.clone(),
                None,
                IborCouponConvention::default(),
                0,
                Arc::new(market),
                0.047,
            )
            .unwrap()
        };
        let trial = FlatForwardCurve::new(today, Dual2::<1>::variable(0.05, 0));
        let reference = make(1.).implied_quote(&trial).unwrap();
        for spot in [0.7, 1.15, 150.] {
            let helper = make(spot);
            let result = helper.implied_quote(&trial).unwrap();
            close(result.val, reference.val, 1e-14);
            close(result.d1[0], reference.d1[0], 1e-13);
            close(result.d2[0][0], reference.d2[0][0], 1e-12);
            let swap = helper.swap();
            let pair = (swap.fixed_notional(), swap.floating_notional());
            assert_eq!(
                pair,
                if fixed_leg == XccyLeg::Base {
                    (1., spot)
                } else {
                    (spot, 1.)
                }
            );
        }
    }
}

#[test]
fn dated_fixed_vs_float_xccy_rate_helper_matches_quantlib_156c70e_and_provides_exact_jet2_hessian()
{
    let today = d(2026, 1, 15);
    let cal = Arc::new(BitsetCalendar::target());
    let usd_collat: Arc<dyn YieldTermStructure<f64>> =
        Arc::new(FlatForwardCurve::new(today, 0.042));
    let eur_collat: Arc<dyn YieldTermStructure<f64>> =
        Arc::new(FlatForwardCurve::new(today, 0.024));
    let eur_fwd: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.027));
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());

    let pair = FxPair::new("EUR", "USD").unwrap();
    let sched = XccyQuoteSchedule {
        settlement_days: 2,
        calendar: cal.clone(),
        convention: ModifiedFollowing,
        end_of_month: false,
    };
    let tenors = [
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(5),
    ];
    let quotes = [0.0235, 0.0245, 0.0255, 0.0270];
    let exp_pillars = [
        d(2027, 1, 21),
        d(2028, 1, 21),
        d(2029, 1, 23),
        d(2031, 1, 22),
    ];

    // 6B: Both collateral_on_fixed_leg = false (fixed leg USD Quote calibrated, EUR Base collateral)
    // and collateral_on_fixed_leg = true (EUR Base fixed collateral, USD Quote floating calibrated)
    // Note in C++ ref.cpp: floatIndex is Euribor6M (EUR = Base), fixed leg is USD (Quote):
    // - collOnFixed = false => collateral is usdCollat on float leg? Wait: in C++,
    //   `collateralOnFixedLeg = false` puts `collateralHandle` on `floatingLegDiscountHandle` (EUR)
    //   and bootstraps `fixedLegDiscountHandle` (USD); in ref.cpp `coll = collOnFixed ? eurCollat : usdCollat`!
    for (coll_on_fixed, coll_curve, exp_dfs) in [
        (
            false,
            usd_collat.clone(),
            [
                0.961_987_174_485_936_1,
                0.924_200_677_649_873_8,
                0.885_883_653_140_778_8,
                0.811_497_080_303_421_8,
            ],
        ),
        (
            true,
            eur_collat.clone(),
            [
                0.972_161_660_609_641_4,
                0.947_427_473_147_828_8,
                0.924_939_577_236_062_2,
                0.885_229_239_979_18,
            ],
        ),
    ] {
        // Fixed leg is Quote (USD), floating leg is Base (EUR):
        // when coll_on_fixed == true, collateral_leg = Quote; when false, collateral_leg = Base.
        let collateral_leg = if coll_on_fixed {
            XccyLeg::Quote
        } else {
            XccyLeg::Base
        };
        let build = |qs: &[f64]| -> Vec<DatedFixedVsFloatXccyRateHelper> {
            let mkt = Arc::new(XccyFixedVsFloatMarket::par(
                today,
                XccyProjection {
                    forward: eur_fwd.clone(),
                    clock: DayCounter::Act365Fixed,
                    history: IndexFixings::empty(&euribor6m),
                    policy: FixingPolicy::default(),
                },
                collateral_leg,
                coll_curve.clone(),
                DayCounter::Act365Fixed,
                DayCounter::Act365Fixed,
            ));
            tenors
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    DatedFixedVsFloatXccyRateHelper::from_tenor(
                        pair.clone(),
                        XccyLeg::Quote,
                        tenor,
                        &sched,
                        Frequency::Annual,
                        DayCounter::Thirty360(Thirty360Convention::BondBasis),
                        euribor6m.clone(),
                        None,
                        IborCouponConvention {
                            forecast: IborCouponForecast::Indexed,
                            ..Default::default()
                        },
                        2,
                        mkt.clone(),
                        q,
                    )
                    .unwrap()
                })
                .collect()
        };
        let hs = build(&quotes);
        let refs = hs
            .iter()
            .map(|h| h as &dyn SingleCurveHelper)
            .collect::<Vec<_>>();
        let curve = bootstrap_piecewise_curve_helpers(today, &refs).unwrap();
        for i in 0..4 {
            assert_eq!(hs[i].latest_relevant_date(), exp_pillars[i]);
            close(curve.discounts[i], exp_dfs[i], 2e-11);
            close(hs[i].implied_quote(&curve).unwrap(), quotes[i], 1e-12);
        }

        if !coll_on_fixed {
            let sys = CalibratedCurveSystem::from_single_curve_helpers(today, &refs).unwrap();
            let times = sys.curves[0].times.clone();
            let pricer = |nodes: &[ql_ad::TapeVar<f64>]| {
                let c = DiscountCurve::new(today, times.clone(), nodes.to_vec());
                c.discount_factor(2.6) * 1_000_000.0
            };
            let (v0, dv01, gamma) = sys.try_value_par_dv01_and_gamma(pricer).unwrap();
            let eval = |qs: &[f64]| {
                let h = build(qs);
                let r = h
                    .iter()
                    .map(|x| x as &dyn SingleCurveHelper)
                    .collect::<Vec<_>>();
                bootstrap_piecewise_curve_helpers(today, &r)
                    .unwrap()
                    .discount_factor(2.6)
                    * 1_000_000.0
            };
            let h = 1e-4;
            for i in 0..4 {
                let mut qp = quotes.to_vec();
                let mut qm = quotes.to_vec();
                qp[i] += h;
                qm[i] -= h;
                close(dv01[i], (eval(&qp) - eval(&qm)) / (2.0 * h), 5e-2);
                let fd_ii = (eval(&qp) + eval(&qm) - 2.0 * v0) / (h * h);
                assert!(
                    (gamma[(i, i)] - fd_ii).abs() < 2.0,
                    "gamma[({i},{i})]: {} vs {fd_ii}",
                    gamma[(i, i)]
                );
            }
        }
    }
}

#[test]
fn fx_reset_accrual_uses_signed_coupon_dates_and_only_required_fixings() {
    use ql_curves::FixedCouponPeriod;
    use ql_fx::{FxResetFixedCoupon, FxResetFloatingCoupon, FxResetUnderlyingCoupon};
    use ql_instruments::IborCoupon;

    let start = d(2025, 7, 17);
    let end = d(2025, 10, 17);
    let ex = end.add_days(-2);
    let pay = end.add_days(3);
    let pair = FxPair::new("EUR", "USD").unwrap();
    let reset = FxResetObservation::try_new(start, start).unwrap();
    let curve = FlatForwardCurve::new(ex, 0.03);
    let fx = DiscountingFxResetMarket {
        as_of: ex,
        base_discount: &curve,
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &curve,
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: 1.2,
        spot_date: ex,
        fx_history: &FxFixings::new(pair.clone(), vec![(start, 1.1)]).unwrap(),
        fx_today: TodayFixing::Forecast,
    };
    let index = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let rates = IndexMarket {
        as_of: ex,
        history: &IndexFixings::empty(&index),
        policy: FixingPolicy::default(),
        forward: &curve as &dyn YieldTermStructure<f64>,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let ibor = IborCoupon::resolve(
        index,
        start,
        end,
        pay,
        DayCounter::Act360,
        None,
        IborCouponConvention::default(),
    )
    .unwrap()
    .with_ex_coupon_date(ex)
    .unwrap();
    let fixing = ibor.fixing_date();
    let mut floating = FxResetFloatingCoupon::try_new(
        FxResetUnderlyingCoupon::Ibor(ibor),
        1000.,
        0.,
        0.015,
        reset,
    )
    .unwrap();
    let fixed = FxResetFixedCoupon::try_new(
        FixedCouponPeriod {
            accrual_start: start,
            accrual_end: end,
            reference_start: start,
            reference_end: end,
            payment_date: pay,
            fraction: floating.accrual_fraction(),
        },
        1000.,
        0.04,
        DayCounter::Act360,
        Compounding::Compounded(Frequency::Semiannual),
        Some(ex),
        reset,
    )
    .unwrap();
    for (date, days) in [
        (start, 0),
        (ex.add_days(-1), 89),
        (ex, -2),
        (end, 0),
        (pay, 0),
    ] {
        let fraction = f64::from(days) / 360.;
        let growth = 1.02_f64.powf(2. * fraction.abs()) - 1.;
        close(
            fixed
                .accrued_amount(date, &pair, XccyLeg::Quote, &fx, None)
                .unwrap(),
            1100. * growth * fraction.signum(),
            1e-12,
        );
        close(
            floating
                .accrued_amount(date, &pair, XccyLeg::Quote, &fx, &rates, None)
                .unwrap(),
            1100. * 0.015 * fraction,
            1e-12,
        );
    }
    floating.gearing = 1.;
    assert!(matches!(
        floating.accrued_amount(ex, &pair, XccyLeg::Quote, &fx, &rates, None),
        Err(DatedXccyError::Coupon(_))
    ));
    // A snapshot from before the rate fixing cannot use its later publication.
    let before = fixing.add_days(-1);
    let zero_curve = FlatForwardCurve::new(before, 0.);
    let early_fx = DiscountingFxResetMarket {
        as_of: before,
        spot_date: before,
        base_discount: &zero_curve,
        quote_discount: &zero_curve,
        ..fx
    };
    let early_rates = IndexMarket {
        as_of: before,
        history: &IndexFixings::try_new(rates.history.index(), vec![(fixing, 0.12)]).unwrap(),
        forward: &zero_curve as &dyn YieldTermStructure<f64>,
        ..rates
    };
    let published = IndexMarket {
        as_of: ex,
        ..early_rates
    };
    floating.spread = 0.;
    let cash = |market, rates| floating.amount(&pair, XccyLeg::Quote, market, rates);
    assert_eq!(cash(&early_fx, &early_rates), Ok(0.));
    close(
        cash(&fx, &published).unwrap(),
        1_100. * 0.12 * 92. / 360.,
        1e-12,
    );
    assert_eq!(
        cash(&early_fx, &published),
        Err(DatedXccyError::InvalidMarket)
    );
    assert_eq!(
        floating.accrued_amount(
            start.add_days(1),
            &pair,
            XccyLeg::Quote,
            &early_fx,
            &published,
            None
        ),
        Err(DatedXccyError::InvalidMarket)
    );

    let expired = DiscountingFxResetMarket {
        fx_history: &FxFixings::new(pair.clone(), vec![]).unwrap(),
        ..fx
    };
    for date in [end, pay, pay.add_days(1)] {
        assert_eq!(
            floating.accrued_amount(date, &pair, XccyLeg::Quote, &expired, &rates, None),
            Ok(0.)
        );
    }

    // Raw public fields must satisfy the constructor's contract even when
    // valuation could otherwise skip a malformed flow.
    let bad_reset = FxResetObservation {
        fixing_date: pay,
        value_date: end,
    };
    let mut bad_float = floating.clone();
    bad_float.reset = bad_reset;
    let mut bad_fixed = fixed.clone();
    bad_fixed.period.reference_start = end;
    for bad in [
        FxLinkedCashFlow::FloatingCoupon(bad_float),
        FxLinkedCashFlow::FixedCoupon(bad_fixed),
        FxLinkedCashFlow::Simple {
            payment_date: pay,
            foreign_amount: f64::NAN,
            reset,
        },
        FxLinkedCashFlow::NotionalExchange(ql_fx::FxResetNotionalExchange {
            payment_date: pay,
            foreign_notional: 100.,
            previous_reset: Some(bad_reset),
            current_reset: None,
        }),
    ] {
        assert!(matches!(
            DatedFxResetLeg::from_cashflows(pair.clone(), XccyLeg::Quote, vec![bad]),
            Err(DatedXccyError::InvalidTerms)
        ));
    }

    // Both coupons are ex. Even a curve with no usable discount beyond
    // settlement and a missing reset history must give an empty valuation.
    let cutoff = FlatForwardCurve::new(ex, 100_000.);
    let market = DiscountingFxResetMarket {
        quote_discount: &cutoff,
        ..expired
    };
    let leg = DatedFxResetLeg::from_cashflows(
        pair,
        XccyLeg::Quote,
        vec![
            FxLinkedCashFlow::FixedCoupon(fixed),
            FxLinkedCashFlow::FloatingCoupon(floating),
        ],
    )
    .unwrap();
    let v = leg
        .price(&market, None, SwapValuationDates::at(ex), None)
        .unwrap();
    assert!(v.cashflows.is_empty() && v.resets.is_empty());
    assert_eq!(v.npv, 0.);
}

#[test]
fn fx_linked_cashflows_and_dated_fx_reset_leg_match_quantlib_156c70e_and_all_exchange_modes() {
    let today = d(2025, 10, 15);
    let cal = Arc::new(BitsetCalendar::target());
    let spot_settle = cal
        .try_advance(today, Period::Days(2), Following, false)
        .unwrap();
    let eur_disc = FlatForwardCurve::new(today, 0.023);
    let usd_disc = FlatForwardCurve::new(today, 0.044);
    let usd_fwd = FlatForwardCurve::new(today, 0.046);
    let usd_libor3m = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());

    let start = d(2025, 7, 17);
    let end = cal
        .try_advance(
            start,
            Period::Years(1),
            ql_time::BusinessDayConvention::Unadjusted,
            false,
        )
        .unwrap();
    let sch = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let fx_conv = FxResetConvention::new(2, Some(cal.clone())).unwrap();
    let r0 = fx_conv.reset(sch.dates()[0]).unwrap();
    let r1 = fx_conv.reset(sch.dates()[1]).unwrap();
    assert_eq!(r1.fixing_date, today);

    let pair = FxPair::new("EUR", "USD").unwrap();
    let fx_hist = FxFixings::new(
        pair.clone(),
        vec![(r0.fixing_date, 1.0720), (r1.fixing_date, 1.0890)],
    )
    .unwrap();
    let rate_hist = IndexFixings::try_new(
        &usd_libor3m,
        vec![
            (usd_libor3m.fixing_date(sch.dates()[0]).unwrap(), 0.0435),
            (usd_libor3m.fixing_date(sch.dates()[1]).unwrap(), 0.0448),
        ],
    )
    .unwrap();

    let pay_foll = SwapPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 0,
    };
    let prin_modf = SwapPayment {
        calendar: &cal,
        convention: ModifiedFollowing,
        lag_business_days: 0,
    };
    let leg = DatedFxResetLeg::from_floating_schedule(
        pair.clone(),
        XccyLeg::Quote,
        &sch,
        10_000_000.0,
        usd_libor3m.clone(),
        Period::Months(3),
        DayCounter::Act360,
        IborCouponConvention {
            forecast: IborCouponForecast::Indexed,
            ..Default::default()
        },
        1.0,
        0.0015,
        pay_foll,
        prin_modf,
        &fx_conv,
        FxPrincipalExchangeMode::Netted,
    )
    .unwrap();

    let fx_mkt = DiscountingFxResetMarket {
        as_of: today,
        base_discount: &eur_disc,
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &usd_disc,
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: 1.0950,
        spot_date: spot_settle,
        fx_history: &fx_hist,
        fx_today: TodayFixing::default(),
    };
    let rate_mkt = IndexMarket {
        as_of: today,
        history: &rate_hist,
        policy: FixingPolicy::default(),
        forward: &usd_fwd as &dyn YieldTermStructure<f64>,
        curve_clock: &DayCounter::Act365Fixed,
    };

    // 7A: Check every individual flow amount (including already-settled initial exchange) vs C++ 156c70ecb
    let exp_all_flows = [
        (d(2025, 7, 17), -10_720_000.0),
        (d(2025, 10, 17), 123_280.0),
        (d(2025, 10, 17), -170_000.0),
        (d(2026, 1, 19), 131_654.05),
        (d(2026, 1, 19), -119_380.426_446_607_3),
        (d(2026, 4, 17), 126_838.153_587_321_5),
        (d(2026, 4, 17), -55_881.990_179_726_85),
        (d(2026, 7, 17), 131_827.941_425_963_4),
        (d(2026, 7, 17), 11_065_262.416_626_33),
    ];
    assert_eq!(leg.flows().len(), exp_all_flows.len());
    for (flow, &(exp_date, exp_amt)) in leg.flows().iter().zip(&exp_all_flows) {
        assert_eq!(flow.payment_date(), exp_date);
        let amt = flow
            .amount(&pair, XccyLeg::Quote, &fx_mkt, Some(&rate_mkt))
            .unwrap();
        close(amt, exp_amt, 1e-7);
    }

    // Check accrued_amount on the second coupon at 2025-11-20 vs QuantLib 156c70ecb (47_619.55)
    let FxLinkedCashFlow::FloatingCoupon(second_cpn) = &leg.flows()[3] else {
        panic!("expected second coupon at sorted index 3");
    };
    let acc = second_cpn
        .accrued_amount(
            d(2025, 11, 20),
            &pair,
            XccyLeg::Quote,
            &fx_mkt,
            &rate_mkt,
            None,
        )
        .unwrap();
    close(acc, 47_619.55, 1e-9);

    // Check entitled leg NPV at `today` vs QuantLib 156c70ecb (10_866_807.6278195 USD)
    let val = leg
        .price(
            &fx_mkt,
            Some(&rate_mkt),
            SwapValuationDates::at(today),
            None,
        )
        .unwrap();
    close(val.npv, 10_866_807.627_819_5, 1e-6);

    // GrossMtmRoll mode produces identical PV to Netted when boundary value dates coincide!
    let gross_leg = DatedFxResetLeg::from_floating_schedule(
        pair.clone(),
        XccyLeg::Quote,
        &sch,
        10_000_000.0,
        usd_libor3m.clone(),
        Period::Months(3),
        DayCounter::Act360,
        IborCouponConvention {
            forecast: IborCouponForecast::Indexed,
            ..Default::default()
        },
        1.0,
        0.0015,
        pay_foll,
        prin_modf,
        &fx_conv,
        FxPrincipalExchangeMode::GrossMtmRoll,
    )
    .unwrap();
    let gross_val = gross_leg
        .price(
            &fx_mkt,
            Some(&rate_mkt),
            SwapValuationDates::at(today),
            None,
        )
        .unwrap();
    close(gross_val.npv, val.npv, 1e-8);

    // Exact agreement with DatedXccySwap (XccyNotionals::Reset) on the resettable Quote leg!
    let eur3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let eur_hist = IndexFixings::try_new(
        &eur3m,
        vec![
            (eur3m.fixing_date(sch.dates()[0]).unwrap(), 0.021),
            (eur3m.fixing_date(sch.dates()[1]).unwrap(), 0.022),
        ],
    )
    .unwrap();
    let xccy_swap = DatedXccySwap::from_schedules(
        &sch,
        &sch,
        DatedXccyTerms {
            pair: pair.clone(),
            receive: XccyLeg::Quote,
            notionals: XccyNotionals::Reset {
                leg: XccyLeg::Quote,
                constant_notional: 10_000_000.0,
                fixing_days: 2,
                fixing_calendar: &cal,
            },
            base: DatedXccyLegTerms {
                index: eur3m.clone(),
                tenor: Period::Months(3),
                accrual_clock: DayCounter::Act360,
                coupon_convention: IborCouponConvention::default(),
                coupon_payment: pay_foll,
                principal_payment: prin_modf,
                gearing: 1.0,
            },
            quote: DatedXccyLegTerms {
                index: usd_libor3m.clone(),
                tenor: Period::Months(3),
                accrual_clock: DayCounter::Act360,
                coupon_convention: IborCouponConvention {
                    forecast: IborCouponForecast::Indexed,
                    ..Default::default()
                },
                coupon_payment: pay_foll,
                principal_payment: prin_modf,
                gearing: 1.0,
            },
        },
    )
    .unwrap();
    let xccy_mkt = DatedXccyMarket {
        base_rates: IndexMarket {
            as_of: today,
            history: &eur_hist,
            policy: FixingPolicy::default(),
            forward: &eur_disc as &dyn YieldTermStructure<f64>,
            curve_clock: &DayCounter::Act365Fixed,
        },
        quote_rates: rate_mkt,
        base_discount: &eur_disc,
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &usd_disc,
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: 1.0950,
        spot_date: spot_settle,
        fx_history: &fx_hist,
        fx_today: TodayFixing::default(),
    };
    let xccy_val = xccy_swap
        .price(&xccy_mkt, SwapValuationDates::at(today), 0.0, 0.0015)
        .unwrap();
    close(val.npv, xccy_val.quote_leg_native, 1e-8);

    // StartAndEndReset + FixedCoupon (Compounded) + Base resettable orientation + Dual2 AD check
    let fwd_start = spot_settle;
    let fwd_end = cal
        .try_advance(
            fwd_start,
            Period::Years(1),
            ql_time::BusinessDayConvention::Unadjusted,
            false,
        )
        .unwrap();
    let fwd_sch = ScheduleBuilder::new(fwd_start, fwd_end, Period::Months(6), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let fixed_reset_leg = DatedFxResetLeg::from_fixed_schedule(
        pair.clone(),
        XccyLeg::Base,
        &fwd_sch,
        10_000_000.0,
        0.028,
        Period::Months(6),
        DayCounter::Act360,
        Compounding::Compounded(Frequency::Semiannual),
        pay_foll,
        prin_modf,
        &fx_conv,
        FxPrincipalExchangeMode::StartAndEndReset,
    )
    .unwrap();

    let empty_fx = FxFixings::new(pair.clone(), vec![]).unwrap();
    let s0 = 1.0950;
    let eur_d2 = FlatForwardCurve::new(today, Dual2::<1>::from_f64(0.023));
    let usd_d2 = FlatForwardCurve::new(today, Dual2::<1>::from_f64(0.044));
    let fx_mkt_d2 = DiscountingFxResetMarket {
        as_of: today,
        base_discount: &eur_d2,
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &usd_d2,
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: Dual2::<1>::variable(s0, 0),
        spot_date: spot_settle,
        fx_history: &empty_fx,
        fx_today: TodayFixing::default(),
    };
    let v_d2 = fixed_reset_leg
        .price_fixed(&fx_mkt_d2, SwapValuationDates::at(today), None)
        .unwrap();
    let eval_s = |ds: f64| {
        let m = DiscountingFxResetMarket {
            as_of: today,
            base_discount: &eur_disc,
            base_discount_clock: &DayCounter::Act365Fixed,
            quote_discount: &usd_disc,
            quote_discount_clock: &DayCounter::Act365Fixed,
            spot: s0 + ds,
            spot_date: spot_settle,
            fx_history: &empty_fx,
            fx_today: TodayFixing::default(),
        };
        fixed_reset_leg
            .price_fixed(&m, SwapValuationDates::at(today), None)
            .unwrap()
            .npv
    };
    // With all resets projected off spot `s` in `Base` resettable orientation, `npv(s) = K / s`,
    // so `d(npv)/ds = -npv / s0` and `d^2(npv)/ds^2 = 2 * npv / s0^2` identically!
    close(v_d2.npv.d1[0], -v_d2.npv.val / s0, 1e-8);
    close(v_d2.npv.d2[0][0], 2.0 * v_d2.npv.val / (s0 * s0), 5e-8);
    let h = 1e-4;
    close(v_d2.npv.d1[0], (eval_s(h) - eval_s(-h)) / (2.0 * h), 5e-3);
    let h2 = 3e-4;
    close(
        v_d2.npv.d2[0][0],
        (eval_s(h2) + eval_s(-h2) - 2.0 * v_d2.npv.val) / (h2 * h2),
        1e-1,
    );

    // Validation: fixing_date > value_date and TodayFixing::Require with missing today FX
    for fixing_date in [r0.fixing_date, d(2025, 10, 20)] {
        let invalid = FxResetObservation {
            fixing_date,
            value_date: fixing_date.add_days(-1),
        };
        assert_eq!(
            FxResetObservation::try_new(fixing_date, invalid.value_date),
            Err(DatedXccyError::InvalidTerms)
        );
        assert_eq!(
            fx_mkt.fx_rate(&pair, XccyLeg::Quote, invalid),
            Err(DatedXccyError::InvalidTerms)
        );
    }
    let only_past_fx = FxFixings::new(pair.clone(), vec![(r0.fixing_date, 1.0720)]).unwrap();
    let req_mkt = DiscountingFxResetMarket {
        fx_history: &only_past_fx,
        fx_today: TodayFixing::Require,
        ..fx_mkt
    };
    assert_eq!(
        req_mkt.fx_rate(&pair, XccyLeg::Quote, r1),
        Err(DatedXccyError::MissingFx(today))
    );
    let dual_mkt = DiscountingFxResetMarket {
        as_of: today,
        base_discount: &FlatForwardCurve::new(today, Dual::from_value(0.023)),
        base_discount_clock: &DayCounter::Act365Fixed,
        quote_discount: &FlatForwardCurve::new(
            today,
            Dual {
                val: 0.044,
                d: [1.0],
            },
        ),
        quote_discount_clock: &DayCounter::Act365Fixed,
        spot: Dual::from_value(1.0950),
        spot_date: spot_settle,
        fx_history: &fx_hist,
        fx_today: TodayFixing::Forecast,
    };
    // Under TodayFixing::Forecast, r1 (fixing_date == today) forecasts off the discount curves!
    let r1_forecast = dual_mkt.fx_rate(&pair, XccyLeg::Quote, r1).unwrap();
    assert!((r1_forecast.val - 1.0890).abs() > 1e-3);
}

#[test]
fn usd_try_5y_fixed_vs_floating_swap_matches_quantlib_test_suite_benchmark() {
    // Direct port of `test-suite/constnotionalcrosscurrencyfixedvsfloatingswap.cpp`
    let eval_date = d(2018, 9, 11);
    let dc = DayCounter::Act365Fixed;
    let make_curve = |pts: &[(Date, f64)]| -> DiscountCurve<f64> {
        let filtered: Vec<(f64, f64)> = pts
            .iter()
            .filter(|&&(dt, _)| dt > eval_date)
            .map(|&(dt, df)| (dc.year_fraction(eval_date, dt, None, None), df))
            .collect();
        DiscountCurve::new(
            eval_date,
            filtered.iter().map(|&(t, _)| t).collect(),
            filtered.iter().map(|&(_, df)| df).collect(),
        )
    };
    let usd_disc = make_curve(&[
        (d(2018, 9, 11), 1.0),
        (d(2018, 9, 14), 0.999_946_669_510_96),
        (d(2018, 9, 20), 0.999_627_719_221_066),
        (d(2018, 9, 27), 0.999_254_084_816_959),
        (d(2018, 10, 4), 0.998_837_020_905_631),
        (d(2018, 10, 15), 0.998_176_132_423_265),
        (d(2018, 11, 13), 0.996_445_872_100_48),
        (d(2018, 12, 13), 0.994_644_668_243_218),
        (d(2019, 1, 14), 0.992_596_634_984_033),
        (d(2019, 2, 13), 0.990_636_503_861_861),
        (d(2019, 3, 13), 0.988_809_127_958_345),
        (d(2019, 6, 13), 0.982_417_991_680_868),
        (d(2019, 9, 13), 0.975_723_193_871_552),
        (d(2020, 3, 13), 0.962_192_139_561_04),
        (d(2020, 9, 14), 0.948_588_232_418_325),
        (d(2021, 9, 13), 0.922_796_367_734_64),
        (d(2022, 9, 13), 0.898_345_201_557_914),
        (d(2023, 9, 13), 0.874_715_322_269_088),
        (d(2025, 9, 15), 0.828_658_611_114_833),
        (d(2028, 9, 13), 0.763_030_152_740_947),
        (d(2030, 9, 13), 0.722_238_847_877_756),
        (d(2033, 9, 13), 0.664_460_629_674_362),
        (d(2038, 9, 13), 0.580_288_693_473_926),
        (d(2043, 9, 14), 0.510_857_007_600_479),
        (d(2048, 9, 14), 0.449_415_256_494_36),
        (d(2058, 9, 13), 0.352_389_176_933_952),
        (d(2068, 9, 13), 0.281_833_006_533_29),
    ]);
    let usd_proj = make_curve(&[
        (d(2018, 9, 11), 1.0),
        (d(2018, 12, 13), 0.994_134_145_990_132),
        (d(2018, 12, 19), 0.993_695_776_146_116),
        (d(2019, 3, 20), 0.987_047_992_958_673),
        (d(2019, 6, 19), 0.980_016_364_694_049),
        (d(2019, 9, 18), 0.972_708_376_777_628),
        (d(2019, 12, 18), 0.965_277_162_951_128),
        (d(2020, 3, 18), 0.957_799_302_363_697),
        (d(2020, 9, 14), 0.943_264_331_984_248),
        (d(2021, 9, 13), 0.914_816_470_778_467),
        (d(2022, 9, 13), 0.887_647_146_416_23),
        (d(2023, 9, 13), 0.861_475_671_008_934),
        (d(2024, 9, 13), 0.835_944_798_717_806),
        (d(2025, 9, 15), 0.810_833_947_617_338),
        (d(2026, 9, 14), 0.786_318_492_672_76),
        (d(2027, 9, 13), 0.762_267_648_509_673),
        (d(2028, 9, 13), 0.738_613_627_359_076),
        (d(2029, 9, 13), 0.715_502_378_943_932),
        (d(2030, 9, 13), 0.693_380_472_578_176),
        (d(2033, 9, 13), 0.631_097_994_110_912),
        (d(2038, 9, 13), 0.540_797_634_630_251),
        (d(2043, 9, 14), 0.465_599_237_331_079),
        (d(2048, 9, 14), 0.402_119_473_746_341),
        (d(2058, 9, 13), 0.303_129_773_289_934),
        (d(2068, 9, 13), 0.232_100_702_225_69),
    ]);
    let try_disc = make_curve(&[
        (d(2018, 9, 11), 1.0),
        (d(2018, 10, 15), 0.979_316_826_759_248),
        (d(2018, 11, 13), 0.959_997_676_372_812),
        (d(2018, 12, 13), 0.939_987_819_768_341),
        (d(2019, 1, 14), 0.917_879_348_095_857),
        (d(2019, 2, 13), 0.897_309_447_005_875),
        (d(2019, 3, 13), 0.878_377_243_062_539),
        (d(2019, 9, 13), 0.763_745_028_010_31),
        (d(2020, 9, 14), 0.595_566_112_318_217),
        (d(2021, 9, 13), 0.483_132_147_134_316),
        (d(2022, 9, 13), 0.402_466_076_327_945),
        (d(2023, 9, 13), 0.345_531_820_837_392),
        (d(2024, 9, 13), 0.298_070_398_810_781),
        (d(2025, 9, 13), 0.264_039_803_303_106),
        (d(2026, 9, 13), 0.237_813_130_821_584),
        (d(2027, 9, 13), 0.216_456_097_559_999),
        (d(2028, 9, 13), 0.200_289_181_912_326),
        (d(2033, 9, 13), 0.122_659_501_286_113),
    ]);

    let joint = Arc::new(
        BitsetCalendar::us_settlement()
            .join_holidays(&BitsetCalendar::uk_settlement(), "US-UK")
            .join_holidays(&BitsetCalendar::turkey(), "US-UK-TRY"),
    );
    let ref_adj = joint.try_adjust(eval_date, Following).unwrap();
    let start = joint
        .try_advance(ref_adj, Period::Days(2), Following, false)
        .unwrap();
    let end = joint
        .try_advance(
            start,
            Period::Years(5),
            ql_time::BusinessDayConvention::Unadjusted,
            false,
        )
        .unwrap();
    let fix_sch = ScheduleBuilder::new(start, end, Period::Years(1), joint.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let flt_sch = ScheduleBuilder::new(start, end, Period::Months(3), joint.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &joint,
        convention: Following,
        lag_business_days: 0,
    };
    let usd_libor3m = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let hist = IndexFixings::empty(&usd_libor3m);
    let spot_fx = 6.4304;
    let usd_nominal = 10_000_000.0;
    let pair = FxPair::new("USD", "TRY").unwrap();

    for (at_par, exp_npv_usd, exp_rec_usd, exp_fair_rate, exp_fair_sp) in [
        (
            true,
            129_777.91,
            142_064.36,
            0.253_937_551_076,
            -0.002_740_802_104,
        ),
        (
            false,
            129_767.99,
            142_054.44,
            0.253_937_173_908,
            -0.002_740_592_739,
        ),
    ] {
        let swap = DatedFixedVsFloatXccySwap::from_schedules(
            &fix_sch,
            &flt_sch,
            DatedFixedVsFloatXccyTerms {
                pair: pair.clone(),
                side: SwapType::Payer,
                fixed_leg: XccyLeg::Quote,
                fixed: DatedFixedXccyLegTerms {
                    notional: usd_nominal * spot_fx,
                    tenor: Period::Years(1),
                    accrual_clock: DayCounter::Act360,
                    coupon_payment: pay,
                    principal_payment: pay,
                },
                floating: DatedFloatXccyLegTerms {
                    notional: usd_nominal,
                    index: usd_libor3m.clone(),
                    tenor: Period::Months(3),
                    accrual_clock: DayCounter::Act360,
                    coupon_convention: IborCouponConvention {
                        forecast: if at_par {
                            IborCouponForecast::AtPar
                        } else {
                            IborCouponForecast::Indexed
                        },
                        ..Default::default()
                    },
                    coupon_payment: pay,
                    principal_payment: pay,
                    gearing: 1.0,
                },
            },
        )
        .unwrap();
        let mkt = DatedFixedVsFloatXccyMarket {
            float_rates: IndexMarket {
                as_of: eval_date,
                history: &hist,
                policy: FixingPolicy::default(),
                forward: &usd_proj as &dyn YieldTermStructure<f64>,
                curve_clock: &dc,
            },
            base_discount: &usd_disc,
            base_discount_clock: &dc,
            quote_discount: &try_disc,
            quote_discount_clock: &dc,
            spot: spot_fx,
            spot_date: eval_date,
        };
        let v = swap
            .price(&mkt, SwapValuationDates::at(eval_date), 0.249, 0.0)
            .unwrap();
        close(v.npv_in(XccyLeg::Base), exp_npv_usd, 1e-2);
        close(v.fixed_leg_pv_base, -12_286.45, 1e-2);
        close(v.floating_leg_pv_base, exp_rec_usd, 1e-2);
        close(v.fair_fixed_rate.unwrap(), exp_fair_rate, 1e-10);
        close(v.fair_floating_spread.unwrap(), exp_fair_sp, 1e-10);
    }
}

#[test]
fn simultaneous_four_curve_ois_basis_and_xccy_global_bootstrap_and_quote_hessian() {
    use ql_curves::{
        FnMultiCurveHelper, GenericMultiCurveResidual, MultiCurveHelper, MultiCurveSystem,
        SingleCurveMultiAdapter,
    };
    use ql_instruments::{
        DatedOisRateHelper, DatedOisTerms, DatedOvernightIborBasisSwap,
        DatedOvernightIborBasisSwapTerms, OisMaturity, OisPayment, OisSwapBuilder,
    };

    let today = d(2026, 1, 15);
    let cal = Arc::new(BitsetCalendar::target());
    let spot_date = cal
        .try_advance(today, Period::Days(2), Following, false)
        .unwrap();
    let dc = DayCounter::Act365Fixed;
    let sofr = Arc::new(RateIndex::sofr());
    let estr = Arc::new(RateIndex::estr());
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let sofr_hist = Arc::new(IndexFixings::empty(&sofr));
    let estr_hist = Arc::new(IndexFixings::empty(&estr));
    let eur_hist = Arc::new(IndexFixings::empty(&euribor6m));
    let pair = FxPair::new("EUR", "USD").unwrap();
    let spot_fx = 1.085;

    let tenors = [Period::Years(1), Period::Years(2)];
    let base_quotes = [
        0.0430, 0.0445, // Curve 0: USD SOFR OIS (1Y, 2Y)
        0.0235, 0.0250, // Curve 1: EUR ESTR OIS (1Y, 2Y)
        0.0018, 0.0022, // Curve 2: EURIBOR6M vs ESTR basis (1Y, 2Y)
        0.0455, 0.0470, // Curve 3: EUR-CSA-USD via USD Fixed vs EURIBOR6M XCCY (1Y, 2Y)
    ];

    let build_ois_helper =
        |idx: Arc<RateIndex>, hist: &IndexFixings, ccy: [u8; 3], tenor: Period, quote: f64| {
            let mut b = OisSwapBuilder::new(today, ccy, OisMaturity::Tenor(tenor), cal.clone());
            b.settlement_days = Some(2);
            let pay = OisPayment {
                calendar: &cal,
                convention: ModifiedFollowing,
                lag_business_days: 0,
            };
            let built = b
                .build(DatedOisTerms {
                    side: SwapType::Payer,
                    notional: 1_000_000.0,
                    index: idx,
                    fixed_tenor: Period::Years(1),
                    overnight_tenor: Period::Years(1),
                    fixed_clock: DayCounter::Act360,
                    overnight_clock: DayCounter::Act360,
                    fixed_payment: pay,
                    overnight_payment: pay,
                    overnight_convention: OvernightConvention::default(),
                })
                .unwrap();
            DatedOisRateHelper::try_new(
                built.swap,
                today,
                hist.clone(),
                FixingPolicy::default(),
                dc.clone(),
                0.0,
                quote,
            )
            .unwrap()
        };

    let build_basis_swap = |tenor: Period| {
        let end = cal
            .try_advance(
                spot_date,
                tenor,
                ql_time::BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        let on_sch = ScheduleBuilder::new(spot_date, end, Period::Months(6), cal.clone())
            .convention(ModifiedFollowing)
            .termination_convention(ModifiedFollowing)
            .rule(Backward)
            .try_build()
            .unwrap();
        let ibor_sch = on_sch.clone();
        let pay = SwapPayment {
            calendar: &cal,
            convention: ModifiedFollowing,
            lag_business_days: 0,
        };
        DatedOvernightIborBasisSwap::from_schedules(
            &on_sch,
            &ibor_sch,
            DatedOvernightIborBasisSwapTerms {
                side: SwapType::Payer,
                notional: 1_000_000.0,
                overnight_index: estr.clone(),
                ibor_index: euribor6m.clone(),
                overnight_tenor: Period::Months(6),
                ibor_tenor: Period::Months(6),
                overnight_clock: DayCounter::Act360,
                ibor_clock: DayCounter::Act360,
                overnight_payment: pay,
                ibor_payment: pay,
                overnight_convention: OvernightConvention::default(),
                ibor_convention: IborCouponConvention::default(),
            },
        )
        .unwrap()
    };

    let build_xccy_swap = |tenor: Period| {
        let end = cal
            .try_advance(
                spot_date,
                tenor,
                ql_time::BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        let fix_sch = ScheduleBuilder::new(spot_date, end, Period::Years(1), cal.clone())
            .convention(ModifiedFollowing)
            .termination_convention(ModifiedFollowing)
            .rule(Backward)
            .try_build()
            .unwrap();
        let flt_sch = ScheduleBuilder::new(spot_date, end, Period::Months(6), cal.clone())
            .convention(ModifiedFollowing)
            .termination_convention(ModifiedFollowing)
            .rule(Backward)
            .try_build()
            .unwrap();
        let pay = SwapPayment {
            calendar: &cal,
            convention: ModifiedFollowing,
            lag_business_days: 0,
        };
        DatedFixedVsFloatXccySwap::from_schedules(
            &fix_sch,
            &flt_sch,
            DatedFixedVsFloatXccyTerms {
                pair: pair.clone(),
                side: SwapType::Payer,
                fixed_leg: XccyLeg::Quote,
                fixed: DatedFixedXccyLegTerms {
                    notional: 1_085_000.0,
                    tenor: Period::Years(1),
                    accrual_clock: DayCounter::Act360,
                    coupon_payment: pay,
                    principal_payment: pay,
                },
                floating: DatedFloatXccyLegTerms {
                    notional: 1_000_000.0,
                    index: euribor6m.clone(),
                    tenor: Period::Months(6),
                    accrual_clock: DayCounter::Act360,
                    coupon_convention: IborCouponConvention::default(),
                    coupon_payment: pay,
                    principal_payment: pay,
                    gearing: 1.0,
                },
            },
        )
        .unwrap()
    };

    let basis_swaps: Vec<_> = tenors
        .iter()
        .map(|&t| Arc::new(build_basis_swap(t)))
        .collect();
    let xccy_swaps: Vec<_> = tenors
        .iter()
        .map(|&t| Arc::new(build_xccy_swap(t)))
        .collect();

    let calibrate = |q: &[f64]| -> MultiCurveSystem {
        let mut helpers: Vec<Box<dyn MultiCurveHelper>> = Vec::with_capacity(8);
        for (k, &tenor) in tenors.iter().enumerate() {
            let h_sofr = build_ois_helper(sofr.clone(), &sofr_hist, *b"USD", tenor, q[k]);
            helpers.push(Box::new(SingleCurveMultiAdapter::from_owned(0, h_sofr)));
        }
        for (k, &tenor) in tenors.iter().enumerate() {
            let h_estr = build_ois_helper(estr.clone(), &estr_hist, *b"EUR", tenor, q[2 + k]);
            helpers.push(Box::new(SingleCurveMultiAdapter::from_owned(1, h_estr)));
        }
        struct BasisRes {
            today: Date,
            bs: Arc<DatedOvernightIborBasisSwap>,
            estr_h: Arc<IndexFixings>,
            eur_h: Arc<IndexFixings>,
            dc: DayCounter,
        }
        impl GenericMultiCurveResidual for BasisRes {
            fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
                let on_mkt = IndexMarket {
                    as_of: self.today,
                    history: &self.estr_h,
                    policy: FixingPolicy::default(),
                    forward: &curves[1],
                    curve_clock: &self.dc,
                };
                let ib_mkt = IndexMarket {
                    as_of: self.today,
                    history: &self.eur_h,
                    policy: FixingPolicy::default(),
                    forward: &curves[2],
                    curve_clock: &self.dc,
                };
                self.bs
                    .price(
                        &on_mkt,
                        &ib_mkt,
                        &curves[1],
                        &self.dc,
                        SwapValuationDates::at(self.today),
                        T::zero(),
                        T::zero(),
                    )
                    .unwrap()
                    .fair_overnight_spread
                    .unwrap()
                    - quote
            }
        }
        struct XccyRes {
            today: Date,
            spot_date: Date,
            spot_fx: f64,
            xs: Arc<DatedFixedVsFloatXccySwap>,
            eur_h: Arc<IndexFixings>,
            dc: DayCounter,
        }
        impl GenericMultiCurveResidual for XccyRes {
            fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
                let mkt = DatedFixedVsFloatXccyMarket {
                    float_rates: IndexMarket {
                        as_of: self.today,
                        history: &self.eur_h,
                        policy: FixingPolicy::default(),
                        forward: &curves[2] as &dyn YieldTermStructure<T>,
                        curve_clock: &self.dc,
                    },
                    base_discount: &curves[3],
                    base_discount_clock: &self.dc,
                    quote_discount: &curves[0],
                    quote_discount_clock: &self.dc,
                    spot: T::from_f64(self.spot_fx),
                    spot_date: self.spot_date,
                };
                self.xs
                    .price(
                        &mkt,
                        SwapValuationDates {
                            settlement: self.today,
                            npv_date: self.spot_date,
                            include_settlement_payments: true,
                        },
                        T::zero(),
                        T::zero(),
                    )
                    .unwrap()
                    .fair_fixed_rate
                    .unwrap()
                    - quote
            }
        }
        for (k, bs) in basis_swaps.iter().enumerate() {
            let p_time = dc.year_fraction(today, bs.latest_relevant_date(), None, None);
            let h = FnMultiCurveHelper::from_generic(
                2,
                p_time,
                q[4 + k],
                BasisRes {
                    today,
                    bs: bs.clone(),
                    estr_h: estr_hist.clone(),
                    eur_h: eur_hist.clone(),
                    dc: dc.clone(),
                },
            );
            helpers.push(Box::new(h));
        }
        for (k, xs) in xccy_swaps.iter().enumerate() {
            let p_time = dc.year_fraction(today, xs.last_payment_date(), None, None);
            let h = FnMultiCurveHelper::from_generic(
                3,
                p_time,
                q[6 + k],
                XccyRes {
                    today,
                    spot_date,
                    spot_fx,
                    xs: xs.clone(),
                    eur_h: eur_hist.clone(),
                    dc: dc.clone(),
                },
            );
            helpers.push(Box::new(h));
        }
        MultiCurveSystem::from_helpers(today, 4, &helpers).unwrap()
    };

    let sys = calibrate(&base_quotes);
    assert!(
        sys.max_abs_residual < 1e-13,
        "residual {}",
        sys.max_abs_residual
    );
    assert!(sys.iterations <= 15);
    sys.verify_well_conditioned().unwrap();

    // Off-market 18M USD-fixed vs EURIBOR6M XCCY swap sensitive to all 4 calibrated curves
    let trade = build_xccy_swap(Period::Months(18));
    let pricer_generic = |sys_ref: &MultiCurveSystem, nodes: &[ql_ad::TapeVar<f64>]| {
        let cs = sys_ref.to_ad_curves(nodes);
        let mkt = DatedFixedVsFloatXccyMarket {
            float_rates: IndexMarket {
                as_of: today,
                history: &eur_hist,
                policy: FixingPolicy::default(),
                forward: &cs[2] as &dyn YieldTermStructure<ql_ad::TapeVar<f64>>,
                curve_clock: &dc,
            },
            base_discount: &cs[3],
            base_discount_clock: &dc,
            quote_discount: &cs[0],
            quote_discount_clock: &dc,
            spot: ql_ad::TapeVar::from_f64(spot_fx),
            spot_date,
        };
        trade
            .npv(
                &mkt,
                SwapValuationDates::at(today),
                ql_ad::TapeVar::from_f64(0.041),
                ql_ad::TapeVar::from_f64(0.0010),
            )
            .unwrap()
    };

    let (v0, dv01, gamma) = sys
        .try_value_par_dv01_and_gamma(|nodes| pricer_generic(&sys, nodes))
        .unwrap();

    let eval_f64 = |q: &[f64]| -> f64 {
        let s = calibrate(q);
        let mkt = DatedFixedVsFloatXccyMarket {
            float_rates: IndexMarket {
                as_of: today,
                history: &eur_hist,
                policy: FixingPolicy::default(),
                forward: &s.curves[2] as &dyn YieldTermStructure<f64>,
                curve_clock: &dc,
            },
            base_discount: &s.curves[3],
            base_discount_clock: &dc,
            quote_discount: &s.curves[0],
            quote_discount_clock: &dc,
            spot: spot_fx,
            spot_date,
        };
        trade
            .npv(&mkt, SwapValuationDates::at(today), 0.041, 0.0010)
            .unwrap()
    };

    close(v0, eval_f64(&base_quotes), 1e-9);
    // Nonzero cross-curve sensitivities across USD SOFR, EUR ESTR, EURIBOR6M basis, and XCCY quotes
    assert!(
        dv01[0].abs() > 1.0 && dv01[2].abs() > 1.0 && dv01[4].abs() > 1.0 && dv01[6].abs() > 1.0
    );

    let h = 1e-4;
    for i in 0..8 {
        let mut qp = base_quotes.to_vec();
        let mut qm = base_quotes.to_vec();
        qp[i] += h;
        qm[i] -= h;
        close(dv01[i], (eval_f64(&qp) - eval_f64(&qm)) / (2.0 * h), 0.15);
        for j in i..8 {
            let fd = if i == j {
                (eval_f64(&qp) + eval_f64(&qm) - 2.0 * v0) / (h * h)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                );
                pp[i] += h;
                pp[j] += h;
                pm[i] += h;
                pm[j] -= h;
                mp[i] -= h;
                mp[j] += h;
                mm[i] -= h;
                mm[j] -= h;
                (eval_f64(&pp) - eval_f64(&pm) - eval_f64(&mp) + eval_f64(&mm)) / (4.0 * h * h)
            };
            assert!(
                (gamma[(i, j)] - fd).abs() < 6.0,
                "gamma[({i},{j})]: analytic {} vs fd {fd}",
                gamma[(i, j)]
            );
        }
    }
}

#[test]
fn spread_curve_dated_helper_exactness_and_fx_reset_zero_gearing_and_hybrid_compounding() {
    use ql_curves::{ZeroCurve, bootstrap_piecewise_spread_curve};
    use ql_instruments::{
        DatedOisRateHelper, DatedOisTerms, OisMaturity, OisPayment, OisSwapBuilder,
    };

    // YA-1: DatedOisRateHelper bootstrapped via PiecewiseSpreadYieldCurve over a non-flat ZeroCurve
    // evaluates on the true PiecewiseSpreadYieldCurve (zero residual + exact Dual2 quote Hessian).
    let today = d(2026, 1, 15);
    let cal = Arc::new(BitsetCalendar::target());
    let dc = DayCounter::Act365Fixed;
    let sofr = Arc::new(RateIndex::sofr());
    let hist = IndexFixings::empty(&sofr);
    let base = ZeroCurve::new(today, vec![1.0, 2.0, 3.0], vec![0.050, 0.030, 0.035]);

    let make_ois_helper = |tenor: Period, quote: f64| {
        let mut b = OisSwapBuilder::new(today, *b"USD", OisMaturity::Tenor(tenor), cal.clone());
        b.settlement_days = Some(2);
        let pay = OisPayment {
            calendar: &cal,
            convention: ModifiedFollowing,
            lag_business_days: 0,
        };
        let built = b
            .build(DatedOisTerms {
                side: SwapType::Payer,
                notional: 1_000_000.0,
                index: sofr.clone(),
                fixed_tenor: Period::Years(1),
                overnight_tenor: Period::Years(1),
                fixed_clock: DayCounter::Act360,
                overnight_clock: DayCounter::Act360,
                fixed_payment: pay,
                overnight_payment: pay,
                overnight_convention: OvernightConvention::default(),
            })
            .unwrap();
        DatedOisRateHelper::try_new(
            built.swap,
            today,
            hist.clone(),
            FixingPolicy::default(),
            dc.clone(),
            0.0,
            quote,
        )
        .unwrap()
    };

    let q_init = [0.058, 0.044];
    let h1 = make_ois_helper(Period::Years(2), q_init[0]);
    let h2 = make_ois_helper(Period::Years(3), q_init[1]);
    let refs: [&dyn SingleCurveHelper; 2] = [&h1, &h2];
    let sys = bootstrap_piecewise_spread_curve(&base, &refs).unwrap();
    assert!(h1.residual(&sys.curve).unwrap().abs() < 1e-13);
    assert!(h2.residual(&sys.curve).unwrap().abs() < 1e-13);

    let (v0, dv01, gamma) = sys
        .try_value_par_dv01_and_gamma(|sp| {
            sys.to_ad_spread_curve(sp).discount_factor(2.5) * 1_000_000.0
        })
        .unwrap();
    let eval_f64 = |qs: [f64; 2]| {
        let a = make_ois_helper(Period::Years(2), qs[0]);
        let b = make_ois_helper(Period::Years(3), qs[1]);
        let rs: [&dyn SingleCurveHelper; 2] = [&a, &b];
        bootstrap_piecewise_spread_curve(&base, &rs)
            .unwrap()
            .curve
            .discount_factor(2.5)
            * 1_000_000.0
    };
    let eps = 1e-4;
    for i in 0..2 {
        let mut qp = q_init;
        let mut qm = q_init;
        qp[i] += eps;
        qm[i] -= eps;
        close(dv01[i], (eval_f64(qp) - eval_f64(qm)) / (2.0 * eps), 0.1);
        let fd_ii = (eval_f64(qp) + eval_f64(qm) - 2.0 * v0) / (eps * eps);
        assert!((gamma[(i, i)] - fd_ii).abs() < 2.0);
    }

    // FX-1 & FX-2: FxReset leg with SimpleThenCompounded fixed schedule + zero-gearing floating AD
    let pair = FxPair::new("EUR", "USD").unwrap();
    let spot_date = cal
        .try_advance(today, Period::Days(2), Following, false)
        .unwrap();
    let end = cal
        .try_advance(
            spot_date,
            Period::Years(1),
            ql_time::BusinessDayConvention::Unadjusted,
            false,
        )
        .unwrap();
    let sch = ScheduleBuilder::new(spot_date, end, Period::Months(6), cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: ModifiedFollowing,
        lag_business_days: 0,
    };
    let fx_conv = FxResetConvention::new(2, Some(cal.clone())).unwrap();
    let hybrid_leg = DatedFxResetLeg::from_fixed_schedule(
        pair.clone(),
        XccyLeg::Quote,
        &sch,
        1_000_000.0,
        0.04,
        Period::Months(6),
        DayCounter::Act360,
        Compounding::SimpleThenCompounded(Frequency::Semiannual),
        pay,
        pay,
        &fx_conv,
        FxPrincipalExchangeMode::Netted,
    )
    .unwrap();
    let usd_disc = FlatForwardCurve::new(today, 0.042);
    let eur_disc = FlatForwardCurve::new(today, 0.024);
    let fx_hist = FxFixings::new(pair.clone(), vec![]).unwrap();
    let fx_mkt = DiscountingFxResetMarket {
        as_of: today,
        base_discount: &eur_disc,
        base_discount_clock: &dc,
        quote_discount: &usd_disc,
        quote_discount_clock: &dc,
        spot: 1.085,
        spot_date,
        fx_history: &fx_hist,
        fx_today: TodayFixing::Forecast,
    };
    let pv_hyb = hybrid_leg
        .price_fixed(&fx_mkt, SwapValuationDates::at(today), None)
        .unwrap();
    assert!(pv_hyb.npv.is_finite());

    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let eur_hist = IndexFixings::empty(&euribor6m);
    let flt_leg = DatedFxResetLeg::from_floating_schedule(
        pair.clone(),
        XccyLeg::Quote,
        &sch,
        1_000_000.0,
        euribor6m,
        Period::Months(6),
        DayCounter::Act360,
        IborCouponConvention::default(),
        0.0,
        0.015,
        pay,
        pay,
        &fx_conv,
        FxPrincipalExchangeMode::None,
    )
    .unwrap();
    if let FxLinkedCashFlow::FloatingCoupon(fc) = &flt_leg.flows()[0] {
        let eur_fwd = FlatForwardCurve::new(today, 0.027);
        let rate_mkt = IndexMarket {
            as_of: today,
            history: &eur_hist,
            policy: FixingPolicy::default(),
            forward: &eur_fwd as &dyn YieldTermStructure<f64>,
            curve_clock: &dc,
        };
        let acc = fc
            .accrued_amount(
                d(2026, 4, 15),
                &pair,
                XccyLeg::Quote,
                &fx_mkt,
                &rate_mkt,
                None,
            )
            .unwrap();
        assert!(acc.is_finite() && acc > 0.0);

        let eur_fwd_d = FlatForwardCurve::new(today, Dual::<1>::from_value(0.027));
        let usd_disc_d = FlatForwardCurve::new(today, Dual::<1>::from_value(0.042));
        let eur_disc_d = FlatForwardCurve::new(today, Dual::<1>::from_value(0.024));
        let fx_mkt_d = DiscountingFxResetMarket {
            as_of: today,
            base_discount: &eur_disc_d,
            base_discount_clock: &dc,
            quote_discount: &usd_disc_d,
            quote_discount_clock: &dc,
            spot: Dual::from_value(1.085),
            spot_date,
            fx_history: &fx_hist,
            fx_today: TodayFixing::Forecast,
        };
        let rate_mkt_d = IndexMarket {
            as_of: today,
            history: &eur_hist,
            policy: FixingPolicy::default(),
            forward: &eur_fwd_d as &dyn YieldTermStructure<Dual<1>>,
            curve_clock: &dc,
        };
        let amt_d = fc
            .amount_with_spread(
                &pair,
                XccyLeg::Quote,
                &fx_mkt_d,
                &rate_mkt_d,
                Dual::variable(0.0, 0),
                Dual::from_value(0.015),
            )
            .unwrap();
        assert!(amt_d.val.is_finite() && amt_d.d[0] > 0.0);
        let accrued = fc
            .accrued_amount(
                fc.accrual_start().add_days(1),
                &pair,
                XccyLeg::Quote,
                &fx_mkt_d,
                &rate_mkt_d,
                Some(Dual::variable(0., 0)),
            )
            .unwrap();
        assert_eq!(accrued.val, 0.);
        close(accrued.d[0], 1_085_000. / 360., 1e-9);
    } else {
        panic!("expected a floating coupon");
    }
}

#[test]
fn reset_accrual_distinguishes_empty_clock_from_active_zero_spread() {
    use ql_ad::TapeVar;
    use ql_fx::{FxResetFloatingCoupon, FxResetUnderlyingCoupon};
    use ql_instruments::{IborCoupon, OvernightCoupon};

    let start = d(2025, 1, 30);
    let today = d(2025, 1, 31);
    let end = d(2025, 4, 30);
    let dc = DayCounter::Thirty360Euro;
    let pair = FxPair::new("EUR", "USD").unwrap();
    let _guard = TapeScope::guard();
    let spread = TapeScope::with_active(|t| t.variable(0.));
    let curve = FlatForwardCurve::new(today, TapeVar::from_f64(0.));
    let history = FxFixings::new(pair.clone(), vec![(start, 1.2)]).unwrap();
    let missing = DiscountingFxResetMarket {
        as_of: today,
        base_discount: &curve,
        quote_discount: &curve,
        base_discount_clock: &dc,
        quote_discount_clock: &dc,
        spot: TapeVar::from_f64(1.2),
        spot_date: today,
        fx_history: &FxFixings::new(pair.clone(), vec![]).unwrap(),
        fx_today: TodayFixing::Require,
    };
    let known = DiscountingFxResetMarket {
        fx_history: &history,
        ..missing
    };
    let ibor = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let sofr = Arc::new(RateIndex::sofr());
    let term = IborCoupon::resolve(
        ibor.clone(),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let overnight = OvernightCoupon::resolve(
        sofr.clone(),
        start,
        end,
        end,
        dc.clone(),
        Default::default(),
    )
    .unwrap();
    for (index, coupon) in [
        (ibor, FxResetUnderlyingCoupon::Ibor(term)),
        (sofr, FxResetUnderlyingCoupon::Overnight(overnight)),
    ] {
        let c = FxResetFloatingCoupon::try_new(
            coupon,
            1_000.,
            0.,
            0.,
            FxResetObservation::try_new(start, start).unwrap(),
        )
        .unwrap();
        let rates = IndexMarket {
            as_of: today,
            history: &IndexFixings::empty(&index),
            policy: FixingPolicy::default(),
            forward: &curve as &dyn YieldTermStructure<TapeVar>,
            curve_clock: &dc,
        };
        let accrued = |date, market| {
            c.accrued_amount(date, &pair, XccyLeg::Quote, market, &rates, Some(spread))
        };
        // Jan 30 and 31 coincide on 30E/360, Feb 1 has one day of spread risk.
        assert_eq!(accrued(today, &missing).unwrap().val(), 0.);
        let next = today.add_days(1);
        assert!(matches!(accrued(next,&missing), Err(DatedXccyError::MissingFx(d)) if d == start));
        let v = accrued(next, &known).unwrap();
        let grad = TapeScope::with_active(|t| t.gradient_from(v).gradient(spread));
        close(grad, 1_200. / 360., 1e-14);
    }
}

#[test]
fn failed_reset_notionals_restore_the_callers_tape() {
    use ql_ad::TapeVar;
    use ql_curves::FixedCouponPeriod;
    use ql_fx::{FxResetFixedCoupon, FxResetFloatingCoupon, FxResetUnderlyingCoupon};
    use ql_instruments::IborCoupon;

    let today = d(2025, 1, 1);
    let start = d(2025, 1, 30);
    let end = d(2025, 4, 30);
    let dc = DayCounter::Act360;
    let pair = FxPair::new("EUR", "USD").unwrap();
    let reset = FxResetObservation::try_new(start, start).unwrap();
    let ibor = IborCoupon::resolve(
        Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap()),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let fixed = FxResetFixedCoupon::try_new(
        FixedCouponPeriod {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            reference_start: start,
            reference_end: end,
            fraction: ibor.accrual_fraction(),
        },
        f64::MAX,
        0.03,
        dc.clone(),
        Compounding::Simple,
        None,
        reset,
    )
    .unwrap();
    let floating = FxResetFloatingCoupon::try_new(
        FxResetUnderlyingCoupon::Ibor(ibor),
        f64::MAX,
        1.,
        0.,
        reset,
    )
    .unwrap();
    let _guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.variable(1.12));
    let curve = FlatForwardCurve::new(today, TapeVar::from_f64(0.));
    let market = DiscountingFxResetMarket {
        as_of: today,
        base_discount: &curve,
        quote_discount: &curve,
        base_discount_clock: &dc,
        quote_discount_clock: &dc,
        spot,
        spot_date: today,
        fx_history: &FxFixings::new(pair.clone(), vec![]).unwrap(),
        fx_today: TodayFixing::Require,
    };
    let len = || TapeScope::with_active(|t| t.len());
    let before = len();
    assert!(matches!(
        fixed.notional(&pair, XccyLeg::Quote, &market),
        Err(DatedXccyError::InvalidValue)
    ));
    assert_eq!(len(), before);
    assert!(matches!(
        floating.notional(&pair, XccyLeg::Quote, &market),
        Err(DatedXccyError::InvalidValue)
    ));
    assert_eq!(len(), before);
}

#[test]
fn reset_rolls_keep_the_discounted_principal_difference() {
    let t = d(2024, 5, 15);
    let z = FlatForwardCurve::new(t, 0.);
    let small = FlatForwardCurve::new(t, 1e-20);
    let dates = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(t)
    };
    let pair = FxPair::new("EUR", "USD").unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let pay = SwapPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 0,
    };
    let sched = ScheduleBuilder::new(t, t.add_days(365), Period::Months(3), cal.clone())
        .convention(Following)
        .rule(Backward)
        .try_build()
        .unwrap();
    let dc = DayCounter::Act365Fixed;
    let history = FxFixings::new(pair.clone(), vec![]).unwrap();
    let market = DiscountingFxResetMarket {
        as_of: t,
        base_discount: &z,
        quote_discount: &small,
        base_discount_clock: &dc,
        quote_discount_clock: &dc,
        spot: 1.25,
        spot_date: t,
        fx_history: &history,
        fx_today: TodayFixing::Forecast,
    };
    for mode in [
        FxPrincipalExchangeMode::Netted,
        FxPrincipalExchangeMode::GrossMtmRoll,
        FxPrincipalExchangeMode::StartAndEndReset,
    ] {
        let trade = DatedFxResetLeg::from_fixed_schedule(
            pair.clone(),
            XccyLeg::Quote,
            &sched,
            1e6,
            0.,
            Period::Months(3),
            dc.clone(),
            Compounding::Simple,
            pay,
            pay,
            &FxResetConvention::zero_lag(),
            mode,
        )
        .unwrap();
        let value = trade.price_fixed(&market, dates, None).unwrap();
        let expected = if mode == FxPrincipalExchangeMode::StartAndEndReset {
            0.
        } else {
            -1e-14
        };
        close(value.principal_npv, 1.25 * expected, 1e-28);
        close(value.npv_constant_ccy, expected, 1e-28);
        let reverse = DiscountingFxResetMarket {
            base_discount: &small,
            quote_discount: &z,
            ..market
        };
        let value = trade.price_fixed(&reverse, dates, None).unwrap();
        close(value.principal_npv, 1.25 * (-1e-14 - expected), 1e-28);
    }
}
#[test]
fn net_fx_exchange_takes_the_rate_difference_before_applying_the_face() {
    let t = d(2024, 5, 15);
    let pair = FxPair::new("EUR", "USD").unwrap();
    let z = FlatForwardCurve::new(t, 0.);
    let dc = DayCounter::Act365Fixed;
    let prev = t.add_days(-2);
    let curr = t.add_days(-1);
    let a = 2_f64.next_up();
    let b = 2.;
    let history = FxFixings::new(pair.clone(), vec![(prev, a), (curr, b)]).unwrap();
    let market = DiscountingFxResetMarket {
        as_of: t,
        base_discount: &z,
        quote_discount: &z,
        base_discount_clock: &dc,
        quote_discount_clock: &dc,
        spot: 1.25,
        spot_date: t,
        fx_history: &history,
        fx_today: TodayFixing::Forecast,
    };
    let reset = |d| Some(FxResetObservation::try_new(d, d).unwrap());
    for face in [1.3, 1e308] {
        let exchange =
            ql_fx::FxResetNotionalExchange::try_new(t, face, reset(prev), reset(curr)).unwrap();
        let expected = face * (a - b);
        close(
            exchange.amount(&pair, XccyLeg::Quote, &market).unwrap() / expected,
            1.,
            1e-15,
        );
        let trade = DatedFxResetLeg::from_cashflows(
            pair.clone(),
            XccyLeg::Quote,
            vec![FxLinkedCashFlow::NotionalExchange(exchange)],
        )
        .unwrap();
        let v = trade
            .price_fixed(
                &market,
                SwapValuationDates {
                    include_settlement_payments: true,
                    ..SwapValuationDates::at(t)
                },
                None,
            )
            .unwrap();
        close(v.principal_npv / expected, 1., 1e-15);
    }

    // The middle gross notional overflows but each contractual exchange
    // pays exactly one face in magnitude.
    let first = prev.add_days(-1);
    let history = FxFixings::new(pair.clone(), vec![(first, 1.), (prev, 2.), (curr, 1.)]).unwrap();
    let exchange = |year, a, b| {
        FxLinkedCashFlow::NotionalExchange(
            ql_fx::FxResetNotionalExchange::try_new(t.add_days(365 * year), 1e308, a, b).unwrap(),
        )
    };
    let trade = DatedFxResetLeg::from_cashflows(
        pair,
        XccyLeg::Quote,
        vec![
            exchange(0, None, reset(first)),
            exchange(1, reset(first), reset(prev)),
            exchange(2, reset(prev), reset(curr)),
            exchange(3, reset(curr), None),
        ],
    )
    .unwrap();
    for r in [0_f64, 0.01] {
        let curve = FlatForwardCurve::new(t, r);
        let m = DiscountingFxResetMarket {
            quote_discount: &curve,
            fx_history: &history,
            ..market
        };
        let dates = SwapValuationDates {
            include_settlement_payments: true,
            ..SwapValuationDates::at(t)
        };
        let v = trade.price_fixed(&m, dates, None).unwrap();
        close(
            v.principal_npv / 1e308,
            (1. + (-r).exp()) * (-2. * r).exp_m1(),
            1e-16,
        );
    }
}

#[test]
fn reset_rolls_keep_the_inverse_fixing_difference_and_original_quote() {
    let t = d(2024, 5, 15);
    let s = t.add_days(2);
    let end = s.add_days(365);
    let prev = t.add_days(-1);
    let pair = FxPair::new("EUR", "USD").unwrap();
    let z = FlatForwardCurve::new(t, 0.);
    let dc = DayCounter::Act365Fixed;
    let known = FxResetObservation::try_new(prev, s).unwrap();
    let next = FxResetObservation::try_new(t, s).unwrap();
    for (a, b, face) in [(1.46, 1.46_f64.next_up(), 1e6), (1e-310, 2e-310, 1e-310)] {
        let history = FxFixings::new(pair.clone(), vec![(prev, a), (t, b)]).unwrap();
        let market = DiscountingFxResetMarket {
            as_of: t,
            base_discount: &z,
            quote_discount: &z,
            base_discount_clock: &dc,
            quote_discount_clock: &dc,
            spot: 1.25,
            spot_date: s,
            fx_history: &history,
            fx_today: TodayFixing::Require,
        };
        let roll =
            ql_fx::FxResetNotionalExchange::try_new(s, face, Some(known), Some(next)).unwrap();
        let expected = (face / a) * ((b - a) / b);
        close(
            roll.amount(&pair, XccyLeg::Base, &market).unwrap() / expected,
            1.,
            1e-15,
        );
        let simple = |reset, foreign_amount| FxLinkedCashFlow::Simple {
            payment_date: s,
            reset,
            foreign_amount,
        };
        for flows in [
            vec![FxLinkedCashFlow::NotionalExchange(roll)],
            vec![simple(known, face), simple(next, -face)],
            vec![simple(next, -face), simple(known, face)],
        ] {
            let leg = DatedFxResetLeg::from_cashflows(pair.clone(), XccyLeg::Base, flows).unwrap();
            let value = leg
                .price_fixed(&market, SwapValuationDates::at(t), None)
                .unwrap();
            close(value.principal_npv / expected, 1., 1e-15);
        }
        let fixed = ql_fx::FxResetFixedCoupon::try_new(
            ql_curves::FixedCouponPeriod {
                accrual_start: s,
                accrual_end: end,
                reference_start: s,
                reference_end: end,
                payment_date: end,
                fraction: 1.,
            },
            face,
            0.04,
            dc.clone(),
            Compounding::Simple,
            None,
            known,
        )
        .unwrap();
        let leg = DatedFxResetLeg::from_cashflows(
            pair.clone(),
            XccyLeg::Base,
            vec![FxLinkedCashFlow::FixedCoupon(fixed)],
        )
        .unwrap();
        let value = leg
            .price_fixed(&market, SwapValuationDates::at(t), None)
            .unwrap();
        assert_eq!(value.resets[0].quote_per_base, a);
        assert_eq!(value.resets[0].notional, face / a);
        assert_eq!(value.npv, (face / a) * 0.04);
        let missing = DiscountingFxResetMarket {
            fx_history: &FxFixings::new(pair.clone(), vec![]).unwrap(),
            ..market
        };
        assert_eq!(
            leg.price_fixed(&missing, SwapValuationDates::at(t), None),
            Err(DatedXccyError::MissingFx(prev))
        );
        assert_eq!(
            leg.price_fixed(&missing, SwapValuationDates::at(end), None)
                .unwrap()
                .npv,
            0.
        );
    }

    // Scale the roll before rounding the forward points. The outright
    // change alone is below the smallest positive f64 here.
    let tiny = 1e-310;
    let quote_curve = FlatForwardCurve::new(t, 1e-20);
    for policy in [TodayFixing::Forecast, TodayFixing::Require] {
        let m = DiscountingFxResetMarket {
            as_of: t,
            base_discount: &z,
            quote_discount: &quote_curve,
            base_discount_clock: &dc,
            quote_discount_clock: &dc,
            spot: tiny,
            spot_date: s,
            fx_history: &FxFixings::new(pair.clone(), vec![(t, tiny)]).unwrap(),
            fx_today: policy,
        };
        for (leg, n, expected) in [
            (XccyLeg::Quote, 1e308, -tiny * 1e308 * 1e-20),
            (XccyLeg::Base, tiny, 1e-20),
        ] {
            let roll = ql_fx::FxResetNotionalExchange::try_new(
                end,
                n,
                Some(next),
                Some(FxResetObservation::try_new(end, end).unwrap()),
            )
            .unwrap();
            close(roll.amount(&pair, leg, &m).unwrap() / expected, 1., 1e-15);
        }
    }
}

#[test]
fn reset_forward_points_and_settlement_carry_retain_their_risk() {
    let t = d(2024, 5, 15);
    let start = t.add_days(2);
    let end = start.add_days(365);
    let pair = FxPair::new("EUR", "USD").unwrap();
    let dc = DayCounter::Act365Fixed;
    let spot = 1.25;
    let face = 1e6;
    let rate = 0.035_f64;
    let quote_rate = rate.next_up();
    let history = FxFixings::new(pair.clone(), vec![(t, spot)]).unwrap();
    let base = FlatForwardCurve::new(t, Dual2::<2>::from_f64(rate));
    let quote = FlatForwardCurve::new(t, Dual2::variable(quote_rate, 0));
    let market = DiscountingFxResetMarket {
        as_of: t,
        base_discount: &base,
        quote_discount: &quote,
        base_discount_clock: &dc,
        quote_discount_clock: &dc,
        spot: Dual2::variable(spot, 1),
        spot_date: start,
        fx_history: &history,
        fx_today: TodayFixing::Forecast,
    };
    let a = FxResetObservation::try_new(t, start).unwrap();
    let b = FxResetObservation::try_new(end.add_days(-2), end).unwrap();
    let roll = ql_fx::FxResetNotionalExchange::try_new(end, face, Some(a), Some(b)).unwrap();

    // Equal linear clocks cancel even with different curve origins. On
    // ACT/360 Incl the extra day already counted at start must cancel too.
    let aged = FlatForwardCurve::new(t.add_days(-30), Dual2::variable(rate, 0));
    let next = start.add_days(1);
    let overnight = ql_fx::FxResetNotionalExchange::try_new(
        next,
        face,
        Some(a),
        Some(FxResetObservation::try_new(next, next).unwrap()),
    )
    .unwrap();
    for (clock, tq) in [
        (&dc, 1. / 365.),
        (&DayCounter::Act360, 1. / 360.),
        (&DayCounter::Act360IncludeLast, 1. / 360.),
    ] {
        let m = DiscountingFxResetMarket {
            quote_discount: &aged,
            quote_discount_clock: clock,
            ..market
        };
        let fwd = ql_fx::DatedFxForwardMarket {
            base_discount: &base,
            quote_discount: &aged,
            base_discount_clock: &dc,
            quote_discount_clock: clock,
            spot_fx: m.spot,
            spot_date: start,
        };
        let points = fwd.forward_points(next).unwrap();
        let cash = overnight.amount(&pair, XccyLeg::Quote, &m).unwrap();
        let carry = rate * (tq - 1. / 365.);
        let tol = if tq == 1. / 365. { 0. } else { 1e-18 };
        close(points.val, spot * carry.exp_m1(), tol);
        close(cash.val / face, -spot * carry.exp_m1(), tol);
        close(points.d1[0], spot * tq * carry.exp(), 1e-17);
        close(cash.d2[0][0] / face, -spot * tq * tq * carry.exp(), 1e-19);
    }

    for (leg, sign, n) in [
        (XccyLeg::Quote, 1., spot * face),
        (XccyLeg::Base, -1., face / spot),
    ] {
        for policy in [TodayFixing::Require, TodayFixing::Forecast] {
            let m = DiscountingFxResetMarket {
                fx_today: policy,
                ..market
            };
            let v = roll.amount(&pair, leg, &m).unwrap();
            let r = sign * (quote_rate - rate);
            close(v.val, -n * r.exp_m1(), 1e-25);
            close(v.d1[0], -n * sign * r.exp(), 5e-10);
            close(v.d2[0][0], -n * r.exp(), 5e-10);
            close(v.d2[0][1], -n * r.exp() / spot, 5e-10);
            if policy == TodayFixing::Require {
                close(v.d1[1], -sign * n * r.exp() / spot, 5e-10);
            } else {
                close(v.d1[1], sign * v.val / spot, 1e-25);
            }
        }
        // Both forecast exchanges settle on their own value dates. In units
        // of start-date FX only the other leg's discount curve remains.
        let simple = |date, reset, foreign_amount| FxLinkedCashFlow::Simple {
            payment_date: date,
            reset,
            foreign_amount,
        };
        let swap = DatedFxResetLeg::from_cashflows(
            pair.clone(),
            leg,
            vec![simple(start, a, -face), simple(end, b, face)],
        )
        .unwrap();
        let domestic = FlatForwardCurve::new(t, Dual2::from_f64(rate));
        let other = FlatForwardCurve::new(t, Dual2::variable(1e-20, 0));
        let (bd, qd, bc, qc) = if leg == XccyLeg::Quote {
            (&other, &domestic, &DayCounter::Act360, &dc)
        } else {
            (&domestic, &other, &dc, &DayCounter::Act360)
        };
        for policy in [TodayFixing::Require, TodayFixing::Forecast] {
            let m = DiscountingFxResetMarket {
                fx_today: policy,
                base_discount: bd,
                quote_discount: qd,
                base_discount_clock: bc,
                quote_discount_clock: qc,
                ..market
            };
            let v = swap
                .price_fixed(
                    &m,
                    SwapValuationDates {
                        npv_date: start,
                        ..SwapValuationDates::at(t)
                    },
                    None,
                )
                .unwrap();
            let tau = 365. / 360.;
            close(v.principal_npv.val, -n * 1e-20 * tau, 1e-28);
            close(v.npv_constant_ccy.val, -face * 1e-20 * tau, 1e-28);
            close(v.npv.d1[0], -n * tau, 1e-9);
            close(v.npv.d2[0][0], n * tau * tau, 1e-9);
            close(v.npv.d2[0][1], -sign * n * tau / spot, 1e-9);
            if policy == TodayFixing::Require {
                close(v.npv.d1[1], sign * n / spot, 1e-9);
            } else {
                close(v.npv.d1[1], sign * v.npv.val / spot, 1e-28);
            }
        }
    }
}

#[test]
fn short_reset_coupons_scale_the_annual_rate_before_rounding_accrual() {
    let start = d(2024, 5, 15);
    let end = start.add_days(1);
    let pair = FxPair::new("EUR", "USD").unwrap();
    let z = FlatForwardCurve::new(end, Dual2::<1>::from_f64(0.));
    let dc = DayCounter::Act365Fixed;
    let known = DiscountingFxResetMarket {
        as_of: end,
        base_discount: &z,
        quote_discount: &z,
        base_discount_clock: &dc,
        quote_discount_clock: &dc,
        spot: Dual2::from_f64(1.1),
        spot_date: end,
        fx_history: &FxFixings::new(pair.clone(), vec![(start, 1.25)]).unwrap(),
        fx_today: TodayFixing::Require,
    };
    let missing = DiscountingFxResetMarket {
        fx_history: &FxFixings::new(pair.clone(), vec![]).unwrap(),
        ..known
    };
    let tau = 1. / 365.;
    let face = 1e300;
    let r = f64::from_bits(1);
    let risk = Dual2::variable(0., 0);
    for (comp, curvature) in [
        (Compounding::Simple, 0.),
        (Compounding::Continuous, tau * tau),
        (
            Compounding::Compounded(Frequency::Semiannual),
            tau * (tau - 0.5),
        ),
    ] {
        let c = ql_fx::FxResetFixedCoupon::try_new(
            ql_curves::FixedCouponPeriod {
                accrual_start: start,
                accrual_end: end,
                reference_start: start,
                reference_end: end,
                payment_date: end,
                fraction: tau,
            },
            face,
            r,
            dc.clone(),
            comp,
            None,
            FxResetObservation::try_new(start, start).unwrap(),
        )
        .unwrap();
        let cash = c.amount(&pair, XccyLeg::Quote, &known).unwrap();
        close(cash.val / (1.25 * face * r * tau), 1., 1e-14);
        let accrued = |m, r| c.accrued_amount(end, &pair, XccyLeg::Quote, m, Some(r));
        assert_eq!(accrued(&missing, Dual2::from_f64(0.)).unwrap().val, 0.);
        assert_eq!(
            accrued(&missing, risk),
            Err(DatedXccyError::MissingFx(start))
        );
        let v = accrued(&known, risk).unwrap();
        close(v.d1[0] / (1.25 * face), tau, 1e-17);
        close(v.d2[0][0] / (1.25 * face), curvature, 1e-17);
    }
}
