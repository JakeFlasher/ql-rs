#![allow(clippy::excessive_precision)]

use ql_ad::{Dual2, Real};
use ql_curves::{BmaIndex, DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    DatedArithmeticAverageOis, DatedArithmeticAverageOisTerms, DatedArithmeticOisRateHelper,
    DatedBmaSwap, DatedBmaSwapTerms, DatedMultipleResetsSwap, DatedMultipleResetsTerms,
    DatedZeroCouponSwap, IborCouponConvention, IndexMarket, KatsumiTakadaConvexity,
    OvernightConvention, SubPeriodMethod, SwapPayment, SwapType, SwapValuationDates,
    ZeroCouponFixedLeg,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} != expected {expected:.16e} (diff {:.3e}, tol {tol:.1e})",
        (actual - expected).abs()
    );
}

#[test]
fn zero_coupon_swap_matches_cpp_quantlib_ibor_and_overnight_plus_ad() {
    // Matches C++ QuantLib 2bcbddf [ZEROCOUPONSWAP] oracle:
    let cal = Arc::new(BitsetCalendar::target());
    let dc = DayCounter::Act365Fixed;
    let today = d(2021, 3, 15);
    let settle = d(2021, 3, 17);
    let fwd = FlatForwardCurve::with_day_counter(settle, 0.007, dc.clone());
    let disc = FlatForwardCurve::with_day_counter(settle, 0.005, dc.clone());
    let eur6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let hist = IndexFixings::try_new(&eur6m, vec![(d(2021, 2, 10), 0.0085)]).unwrap();
    let market = IndexMarket {
        as_of: today,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 1,
    };
    let dates = SwapValuationDates::at(settle);

    // 1. Seasoned ongoing Receiver with FixedPayment(1.8e5)
    let zc_pmt = DatedZeroCouponSwap::from_ibor(
        SwapType::Receiver,
        1.0e6,
        d(2021, 2, 12),
        d(2041, 2, 12),
        Arc::clone(&eur6m),
        pay,
    )
    .unwrap();
    let v_pmt = zc_pmt
        .price(
            &market,
            &disc,
            &dc,
            dates,
            &ZeroCouponFixedLeg::FixedPayment(1.8e5),
            Some(&dc),
        )
        .unwrap();
    close(v_pmt.npv, 25980.50256678462, 1e-8);
    close(v_pmt.fixed_leg_npv, 162930.98624907614, 1e-8);
    close(v_pmt.floating_leg_npv, -136950.48368229152, 1e-8);
    close(v_pmt.fair_fixed_payment.unwrap(), 151297.72200069926, 1e-8);
    close(v_pmt.fair_fixed_rate.unwrap(), 0.0070645030112952423, 1e-14);

    // Par round-trip at fair_fixed_rate:
    let par_check = zc_pmt
        .price(
            &market,
            &disc,
            &dc,
            dates,
            &ZeroCouponFixedLeg::CompoundedRate {
                rate: v_pmt.fair_fixed_rate.unwrap(),
                day_counter: dc.clone(),
            },
            None,
        )
        .unwrap();
    close(par_check.npv, 0.0, 1e-9);

    // 2. Forward-starting Payer with CompoundedRate(0.01)
    let zc_rate = DatedZeroCouponSwap::from_ibor(
        SwapType::Payer,
        1.0e6,
        d(2021, 4, 15),
        d(2041, 2, 12),
        Arc::clone(&eur6m),
        pay,
    )
    .unwrap();
    let v_rate = zc_rate
        .price(
            &market,
            &disc,
            &dc,
            dates,
            &ZeroCouponFixedLeg::CompoundedRate {
                rate: 0.01,
                day_counter: dc.clone(),
            },
            None,
        )
        .unwrap();
    close(v_rate.npv, -62706.810683444841, 1e-8);
    close(v_rate.fixed_payment, 218295.47451270858, 1e-8);
    close(v_rate.fair_fixed_payment.unwrap(), 149019.3583921984, 1e-8);
    let par_rate_check = zc_rate
        .price(
            &market,
            &disc,
            &dc,
            dates,
            &ZeroCouponFixedLeg::CompoundedRate {
                rate: v_rate.fair_fixed_rate.unwrap(),
                day_counter: dc.clone(),
            },
            None,
        )
        .unwrap();
    close(par_rate_check.npv, 0.0, 1e-9);

    // 3. Overnight SOFR zero-coupon swap & Dual2 AD check
    let sofr = Arc::new(RateIndex::sofr());
    let sofr_cal = Arc::new(sofr.fixing_calendar().clone());
    let zc_on = DatedZeroCouponSwap::from_overnight(
        SwapType::Payer,
        1.0e6,
        d(2024, 6, 3),
        d(2026, 6, 3),
        Arc::clone(&sofr),
        OvernightConvention::default(),
        SwapPayment {
            calendar: &sofr_cal,
            convention: Bdc::Following,
            lag_business_days: 2,
        },
    )
    .unwrap();
    let hist_on = IndexFixings::empty(&sofr);
    let rf_jet = Dual2::<2>::variable(0.042, 0);
    let fix_jet = Dual2::<2>::variable(0.040, 1);
    let c_jet = FlatForwardCurve::with_day_counter(d(2024, 6, 3), rf_jet, dc.clone());
    let m_jet = IndexMarket {
        as_of: d(2024, 6, 3),
        history: &hist_on,
        policy: FixingPolicy::default(),
        forward: &c_jet,
        curve_clock: &dc,
    };
    let on_val = zc_on
        .price(
            &m_jet,
            &c_jet,
            &dc,
            SwapValuationDates::at(d(2024, 6, 3)),
            &ZeroCouponFixedLeg::CompoundedRate {
                rate: fix_jet,
                day_counter: dc.clone(),
            },
            None,
        )
        .unwrap();
    let eval_on = |rf: f64, fx: f64| {
        let c = FlatForwardCurve::with_day_counter(d(2024, 6, 3), rf, dc.clone());
        let m = IndexMarket {
            as_of: d(2024, 6, 3),
            history: &hist_on,
            policy: FixingPolicy::default(),
            forward: &c,
            curve_clock: &dc,
        };
        zc_on
            .price(
                &m,
                &c,
                &dc,
                SwapValuationDates::at(d(2024, 6, 3)),
                &ZeroCouponFixedLeg::CompoundedRate {
                    rate: fx,
                    day_counter: dc.clone(),
                },
                None,
            )
            .unwrap()
    };
    let h = 1e-5;
    close(
        on_val.npv.d1[0],
        (eval_on(0.042 + h, 0.040).npv - eval_on(0.042 - h, 0.040).npv) / (2.0 * h),
        1e-3,
    );
    close(
        on_val.fair_fixed_rate.unwrap().d1[0],
        (eval_on(0.042 + h, 0.040).fair_fixed_rate.unwrap()
            - eval_on(0.042 - h, 0.040).fair_fixed_rate.unwrap())
            / (2.0 * h),
        1e-9,
    );
}

#[test]
fn multiple_resets_swap_matches_cpp_quantlib_and_solves_exact_compounded_par_spread() {
    // Matches C++ QuantLib 2bcbddf [MULTIPLERESETSSWAP] oracle:
    let cal = Arc::new(BitsetCalendar::target());
    let today = d(2024, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let fwd = FlatForwardCurve::with_day_counter(today, 0.045, dc.clone());
    let disc = FlatForwardCurve::with_day_counter(today, 0.036, dc.clone());
    let eur3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let hist = IndexFixings::try_new(&eur3m, vec![(d(2024, 1, 11), 0.048)]).unwrap();
    let market = IndexMarket {
        as_of: today,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let fixed_sch =
        ScheduleBuilder::new(today, d(2026, 1, 15), Period::Months(6), Arc::clone(&cal))
            .convention(Bdc::ModifiedFollowing)
            .termination_convention(Bdc::ModifiedFollowing)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap();
    let reset_sch =
        ScheduleBuilder::new(today, d(2026, 1, 15), Period::Months(3), Arc::clone(&cal))
            .convention(Bdc::ModifiedFollowing)
            .termination_convention(Bdc::ModifiedFollowing)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 3,
    };

    let mrs_comp = DatedMultipleResetsSwap::from_schedules(
        &fixed_sch,
        &reset_sch,
        2,
        DatedMultipleResetsTerms {
            side: SwapType::Payer,
            notional: 1.0e6,
            index: Arc::clone(&eur3m),
            fixed_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: None,
            fixed_payment: pay,
            float_payment: pay,
            fixing_days: None,
            method: SubPeriodMethod::Compounding,
        },
    )
    .unwrap();

    let v_comp = mrs_comp
        .price(
            &market,
            &disc,
            &dc,
            SwapValuationDates::at(today),
            0.046,
            0.001,
        )
        .unwrap();
    close(v_comp.npv, 648.83512091323792, 1e-8);
    close(v_comp.fixed_leg_npv, -89272.886004439686, 1e-8);
    close(v_comp.floating_leg_npv, 89921.721125352924, 1e-8);
    close(v_comp.fair_fixed_rate.unwrap(), 0.046334327889439184, 1e-14);
    // Note: in C++ FixedVsFloatingSwap, spread_ - NPV / legBPS when rate_spread = 0.001:
    // fair_coupon_spread at rate_spread = 0.001 adds to 0.001: 0.001 + fair_coupon_spread == C++ fairSpread()!
    close(
        0.001 + v_comp.fair_coupon_spread.unwrap(),
        0.00066567211056081893,
        1e-14,
    );
    // And our exact nonlinear `fair_spread` makes `price(..., 0.046, fair_spread).npv == 0` identically!
    let par_s = v_comp.fair_spread.unwrap();
    close(
        mrs_comp
            .price(
                &market,
                &disc,
                &dc,
                SwapValuationDates::at(today),
                0.046,
                par_s,
            )
            .unwrap()
            .npv,
        0.0,
        1e-9,
    );

    let mrs_avg = DatedMultipleResetsSwap::from_schedules(
        &fixed_sch,
        &reset_sch,
        2,
        DatedMultipleResetsTerms {
            side: SwapType::Receiver,
            notional: 1.0e6,
            index: Arc::clone(&eur3m),
            fixed_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: None,
            fixed_payment: pay,
            float_payment: pay,
            fixing_days: None,
            method: SubPeriodMethod::Averaging,
        },
    )
    .unwrap();
    let v_avg = mrs_avg
        .price(
            &market,
            &disc,
            &dc,
            SwapValuationDates::at(today),
            0.046,
            0.001,
        )
        .unwrap();
    close(v_avg.npv, -126.28102651349036, 1e-8);
    close(v_avg.fair_fixed_rate.unwrap(), 0.046065069333810174, 1e-14);
    close(v_avg.fair_spread.unwrap(), 0.00093493066618982536, 1e-14);

    // Dual2 IFT check on nonlinear compounded `fair_spread` wrt (fwd_rate, fixed_rate):
    let rf_j = Dual2::<2>::variable(0.045, 0);
    let fx_j = Dual2::<2>::variable(0.046, 1);
    let fwd_j = FlatForwardCurve::with_day_counter(today, rf_j, dc.clone());
    let disc_j = FlatForwardCurve::with_day_counter(today, Dual2::from_value(0.036), dc.clone());
    let mkt_j = IndexMarket {
        as_of: today,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &fwd_j,
        curve_clock: &dc,
    };
    let s_jet = mrs_comp
        .price(
            &mkt_j,
            &disc_j,
            &dc,
            SwapValuationDates::at(today),
            fx_j,
            Dual2::zero(),
        )
        .unwrap()
        .fair_spread
        .unwrap();
    let eval_s = |rf: f64, fx: f64| {
        let fc = FlatForwardCurve::with_day_counter(today, rf, dc.clone());
        let m = IndexMarket {
            as_of: today,
            history: &hist,
            policy: FixingPolicy::default(),
            forward: &fc,
            curve_clock: &dc,
        };
        mrs_comp
            .price(&m, &disc, &dc, SwapValuationDates::at(today), fx, 0.0)
            .unwrap()
            .fair_spread
            .unwrap()
    };
    let h = 1e-5;
    close(
        s_jet.d1[0],
        (eval_s(0.045 + h, 0.046) - eval_s(0.045 - h, 0.046)) / (2.0 * h),
        1e-9,
    );
    close(
        s_jet.d1[1],
        (eval_s(0.045, 0.046 + h) - eval_s(0.045, 0.046 - h)) / (2.0 * h),
        1e-9,
    );
    close(
        s_jet.d2[0][0],
        (eval_s(0.045 + h, 0.046) + eval_s(0.045 - h, 0.046) - 2.0 * s_jet.val) / (h * h),
        1e-6,
    );

    // Check latest_relevant_date test from QuantLib test-suite/multipleresetsswap.cpp (6 Jan 2016):
    let d_2016 = d(2016, 1, 6);
    let spot_2016 = d(2016, 1, 8);
    let fs_16 = ScheduleBuilder::new(
        spot_2016,
        d(2017, 1, 8),
        Period::Months(6),
        Arc::clone(&cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let rs_16 = ScheduleBuilder::new(
        spot_2016,
        d(2017, 1, 8),
        Period::Months(3),
        Arc::clone(&cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let mrs_16 = DatedMultipleResetsSwap::from_schedules(
        &fs_16,
        &rs_16,
        2,
        DatedMultipleResetsTerms {
            side: SwapType::Payer,
            notional: 1.0e6,
            index: Arc::clone(&eur3m),
            fixed_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: None,
            fixed_payment: SwapPayment {
                calendar: &cal,
                convention: Bdc::ModifiedFollowing,
                lag_business_days: 0,
            },
            float_payment: SwapPayment {
                calendar: &cal,
                convention: Bdc::ModifiedFollowing,
                lag_business_days: 0,
            },
            fixing_days: None,
            method: SubPeriodMethod::Compounding,
        },
    )
    .unwrap();
    let _ = d_2016;
    assert!(mrs_16.latest_relevant_date() >= d(2017, 1, 10));
}

fn arithmetic_ois_window(start: Date, end: Date, index: RateIndex) -> DatedArithmeticAverageOis {
    let cal = Arc::new(index.fixing_calendar().clone());
    let tenor = Period::Days(end.days() - start.days());
    let sch = ScheduleBuilder::new(start, end, tenor, cal.clone())
        .rule(DateGenerationRule::Zero)
        .convention(Bdc::Unadjusted)
        .termination_convention(Bdc::Unadjusted)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Following,
        lag_business_days: 0,
    };
    DatedArithmeticAverageOis::from_schedules(
        &sch,
        &sch,
        DatedArithmeticAverageOisTerms {
            side: SwapType::Payer,
            notional: 100.,
            index: Arc::new(index),
            fixed_tenor: tenor,
            overnight_tenor: tenor,
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay,
            overnight_payment: pay,
        },
    )
    .unwrap()
}

#[test]
fn arithmetic_ois_cannot_telescope_over_an_unobserved_deposit() {
    let today = d(2025, 8, 1);
    let index = RateIndex::hibor(Period::Days(1)).unwrap();
    let history = IndexFixings::empty(&index);
    let swap = arithmetic_ois_window(d(2025, 8, 4), d(2025, 8, 7), index);
    // Both observed deposits have zero growth. The curve only moves
    // Aug 5–6, when there was no new HIBOR fixing.
    let curve = DiscountCurve::new(
        today,
        vec![3. / 365., 4. / 365., 5. / 365., 6. / 365.],
        vec![1., 1., 0.9997, 0.9997],
    );
    let helper = DatedArithmeticOisRateHelper::try_new(
        swap,
        today,
        history,
        FixingPolicy::default(),
        DayCounter::Act365Fixed,
        0.,
        Some(KatsumiTakadaConvexity {
            mean_reversion: 0.,
            volatility: 0.,
            telescopic_approximation: true,
        }),
        0.,
    )
    .unwrap();
    assert_eq!(helper.implied_quote(&curve).unwrap(), 0.);
}

#[test]
fn arithmetic_ois_weekend_stubs_count_only_the_days_held() {
    let today = d(2025, 1, 2);
    let friday = today.add_days(1);
    let saturday = friday.add_days(1);
    let monday = friday.add_days(3);
    let kt = KatsumiTakadaConvexity {
        mean_reversion: 0.,
        volatility: 0.,
        telescopic_approximation: true,
    };
    for (start, end) in [
        (friday, monday),
        (friday, saturday),
        (saturday, monday),
        (saturday, saturday.add_days(1)),
    ] {
        let swap = arithmetic_ois_window(start, end, RateIndex::estr());
        let helper = DatedArithmeticOisRateHelper::try_new(
            swap,
            today,
            IndexFixings::empty(&RateIndex::estr()),
            FixingPolicy::default(),
            DayCounter::Act360,
            0.,
            Some(kt),
            0.,
        )
        .unwrap();
        for rate in [-0.06, 0.06] {
            let curve = FlatForwardCurve::new(today, Dual2::<1>::variable(rate, 0));
            let quote = helper.implied_quote(&curve).unwrap();
            // Only a complete Friday deposit can use the log-discount approximation.
            let tau = 3. / 360.;
            let (expected, slope) = if (start, end) == (friday, monday) {
                (rate, 1.)
            } else {
                ((rate * tau).exp_m1() / tau, (rate * tau).exp())
            };
            close(quote.val, expected, 3e-14);
            close(quote.d1[0], slope, 1e-14);
        }
    }
}

#[test]
fn arithmetic_ois_partial_first_reset_scales_its_convexity_and_known_interest() {
    let today = d(2025, 1, 2);
    let friday = today.add_days(1);
    let monday = friday.add_days(3);
    let swap = arithmetic_ois_window(friday.add_days(1), monday.add_days(1), RateIndex::estr());
    let index = RateIndex::estr();
    let dc = DayCounter::Act360;
    let price = |as_of, history: &IndexFixings, rate, vol, approx| {
        let curve = FlatForwardCurve::new(as_of, rate);
        let market = IndexMarket {
            as_of,
            history,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let hw = KatsumiTakadaConvexity {
            mean_reversion: 0.,
            volatility: vol,
            telescopic_approximation: approx,
        };
        swap.price(
            &market,
            &curve,
            &dc,
            SwapValuationDates::at(as_of),
            0.,
            1.,
            0.,
            Some(hw),
        )
        .unwrap()
        .fair_fixed_rate
        .unwrap()
    };
    // At zero mean reversion log adjustment = -sigma^2 * t_start * dt * delay.
    // Only two days of the Friday reset accrue. Monday has no delay.
    let vol = 0.12_f64;
    let adj = (-vol.powi(2) * 3. / 360_f64.powi(3)).exp_m1();
    for approx in [false, true] {
        let quote = price(today, &IndexFixings::empty(&index), 0., vol, approx);
        close(quote, adj * (2. / 3.) / (3. / 360.), 1e-18);
    }
    // A clipped historical reset leaves Monday's forecast eligible to telescope.
    let fixed = IndexFixings::try_new(&index, vec![(friday, 0.03)]).unwrap();
    close(price(monday, &fixed, 0.06, 0., true), 0.04, 1e-14);
}

#[test]
fn two_reset_arithmetic_ois_at_curve_origin_has_no_reset_convexity() {
    let a = d(2025, 1, 7);
    let swap = arithmetic_ois_window(a, a.add_days(2), RateIndex::estr());
    let history = IndexFixings::empty(&RateIndex::estr());
    let dc = DayCounter::Act360IncludeLast;
    let curve = FlatForwardCurve::new(a, 0.);
    let market = IndexMarket {
        as_of: a,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    // The first observation starts today. The second matures at payment.
    let hw = KatsumiTakadaConvexity {
        mean_reversion: 0.,
        volatility: 0.1,
        telescopic_approximation: false,
    };
    let pv = swap
        .price(
            &market,
            &curve,
            &dc,
            SwapValuationDates::at(a),
            0.,
            1.,
            0.,
            Some(hw),
        )
        .unwrap();
    assert_eq!(pv.npv, 0.);
}

#[test]
fn arithmetic_average_ois_matches_cpp_quantlib_plain_hw_and_katsumi_takada() {
    // Matches C++ QuantLib 2bcbddf [ARITHMETICOIS] oracle:
    let cal = Arc::new(BitsetCalendar::target());
    let today = d(2024, 3, 15);
    let dc = DayCounter::Act365Fixed;
    let fwd = FlatForwardCurve::with_day_counter(today, 0.036, dc.clone());
    let disc = FlatForwardCurve::with_day_counter(today, 0.034, dc.clone());
    let estr = Arc::new(RateIndex::estr());
    let hist = IndexFixings::try_new(
        &estr,
        vec![
            (d(2024, 3, 11), 0.0390),
            (d(2024, 3, 12), 0.0391),
            (d(2024, 3, 13), 0.0392),
            (d(2024, 3, 14), 0.0393),
        ],
    )
    .unwrap();
    let market = IndexMarket {
        as_of: today,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let sch = ScheduleBuilder::new(
        d(2024, 3, 11),
        d(2026, 3, 11),
        Period::Years(1),
        Arc::clone(&cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .termination_convention(Bdc::ModifiedFollowing)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Following,
        lag_business_days: 2,
    };
    let aaois = DatedArithmeticAverageOis::from_schedules(
        &sch,
        &sch,
        DatedArithmeticAverageOisTerms {
            side: SwapType::Payer,
            notional: 1.0e6,
            index: Arc::clone(&estr),
            fixed_tenor: Period::Years(1),
            overnight_tenor: Period::Years(1),
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay,
            overnight_payment: pay,
        },
    )
    .unwrap();
    let dates = SwapValuationDates::at(today);

    // 1. Unadjusted arithmetic average
    let v_plain = aaois
        .price(&market, &disc, &dc, dates, 0.035, 1.0, 0.0005, None)
        .unwrap();
    close(v_plain.npv, 1986.4281922350638, 1e-8);
    close(
        v_plain.fair_fixed_rate.unwrap(),
        0.036030523422796994,
        1e-14,
    );
    close(
        v_plain.fair_overnight_spread.unwrap(),
        -0.0005305234227969901,
        1e-14,
    );

    // 2. Exact Hull–White per-reset convexity (`byApprox = false`)
    let v_hw = aaois
        .price(
            &market,
            &disc,
            &dc,
            dates,
            0.035,
            1.0,
            0.0005,
            Some(KatsumiTakadaConvexity {
                mean_reversion: 0.03,
                volatility: 0.12,
                telescopic_approximation: false,
            }),
        )
        .unwrap();
    close(v_hw.npv, -8570.0315356549982, 1e-8);
    close(v_hw.fair_fixed_rate.unwrap(), 0.030554020897345258, 1e-14);
    close(
        v_hw.fair_overnight_spread.unwrap(),
        0.0049459791026547437,
        1e-14,
    );

    // 3. Katsumi–Takada telescopic approximation (`byApprox = true`)
    let v_kt = aaois
        .price(
            &market,
            &disc,
            &dc,
            dates,
            0.035,
            1.0,
            0.0005,
            Some(KatsumiTakadaConvexity {
                mean_reversion: 0.03,
                volatility: 0.12,
                telescopic_approximation: true,
            }),
        )
        .unwrap();
    close(v_kt.npv, -8678.5799551668315, 1e-8);
    close(v_kt.fair_fixed_rate.unwrap(), 0.030497707918476048, 1e-14);
    close(
        v_kt.fair_overnight_spread.unwrap(),
        0.0050022920815239562,
        1e-14,
    );

    // 4. Smoothness as mean_reversion -> 0+ AND Dual2 sensitivities wrt (mrs, vol)!
    let v_zero_mrs = aaois
        .price(
            &market,
            &disc,
            &dc,
            dates,
            0.035,
            1.0,
            0.0005,
            Some(KatsumiTakadaConvexity {
                mean_reversion: 0.0,
                volatility: 0.12,
                telescopic_approximation: true,
            }),
        )
        .unwrap();
    let v_tiny_mrs = aaois
        .price(
            &market,
            &disc,
            &dc,
            dates,
            0.035,
            1.0,
            0.0005,
            Some(KatsumiTakadaConvexity {
                mean_reversion: 1e-11,
                volatility: 0.12,
                telescopic_approximation: true,
            }),
        )
        .unwrap();
    close(v_zero_mrs.npv, v_tiny_mrs.npv, 1e-5);

    let a_jet = Dual2::<2>::variable(0.03, 0);
    let s_jet = Dual2::<2>::variable(0.12, 1);
    let fwd_j = FlatForwardCurve::with_day_counter(today, Dual2::from_value(0.036), dc.clone());
    let disc_j = FlatForwardCurve::with_day_counter(today, Dual2::from_value(0.034), dc.clone());
    let mkt_j = IndexMarket {
        as_of: today,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &fwd_j,
        curve_clock: &dc,
    };
    let kt_jet = aaois
        .price(
            &mkt_j,
            &disc_j,
            &dc,
            dates,
            Dual2::from_value(0.035),
            Dual2::one(),
            Dual2::from_value(0.0005),
            Some(KatsumiTakadaConvexity {
                mean_reversion: a_jet,
                volatility: s_jet,
                telescopic_approximation: true,
            }),
        )
        .unwrap();
    let eval_kt = |a: f64, sig: f64| {
        aaois
            .price(
                &market,
                &disc,
                &dc,
                dates,
                0.035,
                1.0,
                0.0005,
                Some(KatsumiTakadaConvexity {
                    mean_reversion: a,
                    volatility: sig,
                    telescopic_approximation: true,
                }),
            )
            .unwrap()
            .npv
    };
    let h = 1e-6;
    close(
        kt_jet.npv.d1[0],
        (eval_kt(0.03 + h, 0.12) - eval_kt(0.03 - h, 0.12)) / (2.0 * h),
        1e-5,
    );
    close(
        kt_jet.npv.d1[1],
        (eval_kt(0.03, 0.12 + h) - eval_kt(0.03, 0.12 - h)) / (2.0 * h),
        1e-5,
    );
}

#[test]
fn bma_holiday_start_uses_the_previous_rate_until_the_new_value_date() {
    let index = BmaIndex::new();
    let thanksgiving = d(2025, 11, 27);
    let friday = d(2025, 11, 28);
    let start = d(2025, 11, 26);
    let end = d(2025, 12, 1);
    assert_eq!(index.value_date(start).unwrap(), friday);
    let history = IndexFixings::try_new(
        index.as_rate_index(),
        vec![(d(2025, 11, 19), 0.02), (start, 0.05)],
    )
    .unwrap();
    let market = IndexMarket {
        as_of: end,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &FlatForwardCurve::new(end, 0.0),
        curve_clock: &DayCounter::Act360,
    };
    let cash = |a, b| {
        ql_instruments::AverageBmaCoupon::resolve(
            index.clone(),
            a,
            b,
            end,
            DayCounter::Act360,
            None,
        )
        .unwrap()
        .value(&market, 360.0, 1.0, 0.0)
        .unwrap()
        .amount
    };
    let whole = cash(start, end);
    close(whole, 2.0 * 0.02 + 3.0 * 0.05, 1e-15);
    close(
        cash(start, thanksgiving) + cash(thanksgiving, end),
        whole,
        1e-15,
    );
    close(cash(thanksgiving, friday), 0.02, 1e-15);
    close(cash(friday, end), 3.0 * 0.05, 1e-15);
}

#[test]
fn bma_swap_matches_cpp_quantlib_and_supports_overnight_funding_and_ad() {
    // Matches C++ QuantLib 2bcbddf [BMASWAP] oracle:
    let muni_cal = Arc::new(BitsetCalendar::us_government_bond());
    let today = d(2024, 3, 15);
    let dc = DayCounter::Act365Fixed;
    let bma_curve = FlatForwardCurve::with_day_counter(today, 0.028, dc.clone());
    let libor_curve = FlatForwardCurve::with_day_counter(today, 0.042, dc.clone());
    let disc_curve = FlatForwardCurve::with_day_counter(today, 0.037, dc.clone());

    let bma_idx = BmaIndex::new();
    let bma_hist = IndexFixings::try_new(
        bma_idx.as_rate_index(),
        vec![
            (d(2024, 2, 28), 0.0275),
            (d(2024, 3, 6), 0.0280),
            (d(2024, 3, 13), 0.0282),
        ],
    )
    .unwrap();
    let bma_mkt = IndexMarket {
        as_of: today,
        history: &bma_hist,
        policy: FixingPolicy::default(),
        forward: &bma_curve,
        curve_clock: &dc,
    };

    let usd_libor = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let libor_hist = IndexFixings::try_new(&usd_libor, vec![(d(2024, 2, 29), 0.0430)]).unwrap();
    let libor_mkt = IndexMarket {
        as_of: today,
        history: &libor_hist,
        policy: FixingPolicy::default(),
        forward: &libor_curve,
        curve_clock: &dc,
    };

    let start = d(2024, 3, 4);
    let end = d(2026, 3, 4);
    let libor_cal = Arc::new(usd_libor.fixing_calendar().clone());
    let libor_sch = ScheduleBuilder::new(start, end, Period::Months(3), Arc::clone(&libor_cal))
        .convention(Bdc::ModifiedFollowing)
        .termination_convention(Bdc::ModifiedFollowing)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let bma_sch = ScheduleBuilder::new(start, end, Period::Months(3), Arc::clone(&muni_cal))
        .convention(Bdc::ModifiedFollowing)
        .termination_convention(Bdc::ModifiedFollowing)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();

    let bma_swap = DatedBmaSwap::from_schedules(
        &bma_sch,
        &libor_sch,
        DatedBmaSwapTerms {
            side: SwapType::Payer,
            notional: 1.0e6,
            bma_index: bma_idx.clone(),
            funding_index: Arc::clone(&usd_libor),
            bma_tenor: Period::Months(3),
            funding_tenor: Period::Months(3),
            bma_clock: DayCounter::ActActIsda,
            funding_clock: DayCounter::Act360,
            bma_payment: SwapPayment {
                calendar: &muni_cal,
                convention: Bdc::ModifiedFollowing,
                lag_business_days: 0,
            },
            funding_payment: SwapPayment {
                calendar: &libor_cal,
                convention: Bdc::ModifiedFollowing,
                lag_business_days: 0,
            },
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();

    let first_cpn = bma_swap.bma_leg()[0]
        .value(&bma_mkt, 1.0e6, 1.0, 0.0)
        .unwrap()
        .amount;
    close(first_cpn, 7055.2429132327316, 1e-9);

    let future = d(2024, 3, 21);
    let later_history = IndexFixings::try_new(
        bma_idx.as_rate_index(),
        vec![
            (d(2024, 2, 28), 0.0275),
            (d(2024, 3, 6), 0.0280),
            (d(2024, 3, 13), 0.0282),
            (d(2024, 3, 20), 0.08),
        ],
    )
    .unwrap();
    let later_bma = IndexMarket {
        as_of: future,
        history: &later_history,
        ..bma_mkt
    };
    assert_eq!(
        bma_swap.price(
            &later_bma,
            &libor_mkt,
            &disc_curve,
            &dc,
            SwapValuationDates {
                settlement: future,
                ..SwapValuationDates::at(today)
            },
            0.70,
            0.0012,
        ),
        Err(ql_instruments::DatedSwapVariantError::InvalidTerms)
    );

    let val = bma_swap
        .price(
            &bma_mkt,
            &libor_mkt,
            &disc_curve,
            &dc,
            SwapValuationDates::at(today),
            0.70,
            0.0012,
        )
        .unwrap();
    close(val.npv, 5554.315687678587, 1e-8);
    close(val.bma_leg_npv, -53799.260775646879, 1e-8);
    close(val.funding_leg_npv, 59353.576463325466, 1e-8);
    close(
        val.fair_funding_fraction.unwrap(),
        0.6318086350589962,
        1e-13,
    );
    close(
        val.fair_funding_spread.unwrap(),
        -0.0016517158198075643,
        1e-14,
    );

    // Verify all 4 par quantities (`fair_bma_fraction`, `fair_bma_spread`, `fair_funding_fraction`,
    // `fair_funding_spread`) price the swap to exactly zero NPV!
    let dates = SwapValuationDates::at(today);
    close(
        bma_swap
            .price_full(
                &bma_mkt,
                &libor_mkt,
                &disc_curve,
                &dc,
                dates,
                val.fair_bma_fraction.unwrap(),
                0.0,
                0.70,
                0.0012,
            )
            .unwrap()
            .npv,
        0.0,
        1e-9,
    );
    close(
        bma_swap
            .price_full(
                &bma_mkt,
                &libor_mkt,
                &disc_curve,
                &dc,
                dates,
                1.0,
                val.fair_bma_spread.unwrap(),
                0.70,
                0.0012,
            )
            .unwrap()
            .npv,
        0.0,
        1e-9,
    );
    close(
        bma_swap
            .price(
                &bma_mkt,
                &libor_mkt,
                &disc_curve,
                &dc,
                dates,
                val.fair_funding_fraction.unwrap(),
                0.0012,
            )
            .unwrap()
            .npv,
        0.0,
        1e-9,
    );
    close(
        bma_swap
            .price(
                &bma_mkt,
                &libor_mkt,
                &disc_curve,
                &dc,
                dates,
                0.70,
                val.fair_funding_spread.unwrap(),
            )
            .unwrap()
            .npv,
        0.0,
        1e-9,
    );

    // Dual2 check on SIFMA / SOFR BMA swap wrt (bma_rate, sofr_rate)!
    let sofr = Arc::new(RateIndex::sofr());
    let sofr_cal = Arc::new(sofr.fixing_calendar().clone());
    let sofr_sch = ScheduleBuilder::new(
        d(2024, 6, 3),
        d(2025, 6, 3),
        Period::Months(3),
        Arc::clone(&sofr_cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .try_build()
    .unwrap();
    let sifma_sch = ScheduleBuilder::new(
        d(2024, 6, 3),
        d(2025, 6, 3),
        Period::Months(3),
        Arc::clone(&muni_cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .try_build()
    .unwrap();
    let sifma_swap = DatedBmaSwap::from_schedules(
        &sifma_sch,
        &sofr_sch,
        DatedBmaSwapTerms {
            side: SwapType::Receiver,
            notional: 1.0e6,
            bma_index: BmaIndex::sifma(),
            funding_index: Arc::clone(&sofr),
            bma_tenor: Period::Months(3),
            funding_tenor: Period::Months(3),
            bma_clock: DayCounter::ActActIsda,
            funding_clock: DayCounter::Act360,
            bma_payment: SwapPayment {
                calendar: &muni_cal,
                convention: Bdc::ModifiedFollowing,
                lag_business_days: 2,
            },
            funding_payment: SwapPayment {
                calendar: &sofr_cal,
                convention: Bdc::ModifiedFollowing,
                lag_business_days: 2,
            },
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let sifma_hist = IndexFixings::try_new(
        BmaIndex::sifma().as_rate_index(),
        vec![(d(2024, 5, 29), 0.031)],
    )
    .unwrap();
    let sofr_hist = IndexFixings::empty(&sofr);
    let as_of = d(2024, 6, 3);
    let rb_j = Dual2::<2>::variable(0.031, 0);
    let rs_j = Dual2::<2>::variable(0.045, 1);
    let cb_j = FlatForwardCurve::with_day_counter(as_of, rb_j, dc.clone());
    let cs_j = FlatForwardCurve::with_day_counter(as_of, rs_j, dc.clone());
    let mb_j = IndexMarket {
        as_of,
        history: &sifma_hist,
        policy: FixingPolicy::default(),
        forward: &cb_j,
        curve_clock: &dc,
    };
    let ms_j = IndexMarket {
        as_of,
        history: &sofr_hist,
        policy: FixingPolicy::default(),
        forward: &cs_j,
        curve_clock: &dc,
    };
    let sv_j = sifma_swap
        .price(
            &mb_j,
            &ms_j,
            &cs_j,
            &dc,
            SwapValuationDates::at(as_of),
            Dual2::from_value(0.68),
            Dual2::zero(),
        )
        .unwrap();
    let eval_sifma = |rb: f64, rs: f64| {
        let cb = FlatForwardCurve::with_day_counter(as_of, rb, dc.clone());
        let cs = FlatForwardCurve::with_day_counter(as_of, rs, dc.clone());
        let mb = IndexMarket {
            as_of,
            history: &sifma_hist,
            policy: FixingPolicy::default(),
            forward: &cb,
            curve_clock: &dc,
        };
        let ms = IndexMarket {
            as_of,
            history: &sofr_hist,
            policy: FixingPolicy::default(),
            forward: &cs,
            curve_clock: &dc,
        };
        sifma_swap
            .price(&mb, &ms, &cs, &dc, SwapValuationDates::at(as_of), 0.68, 0.0)
            .unwrap()
            .fair_bma_fraction
            .unwrap()
    };
    let h = 1e-6;
    close(
        sv_j.fair_bma_fraction.unwrap().d1[0],
        (eval_sifma(0.031 + h, 0.045) - eval_sifma(0.031 - h, 0.045)) / (2.0 * h),
        1e-7,
    );
    close(
        sv_j.fair_bma_fraction.unwrap().d1[1],
        (eval_sifma(0.031, 0.045 + h) - eval_sifma(0.031, 0.045 - h)) / (2.0 * h),
        1e-7,
    );
}

#[test]
fn ibor_funding_stubs_use_the_accrual_schedule_roll_in_every_trade() {
    use ql_instruments::{
        DatedEquityIndex, DatedEquityTotalReturnSwap, DatedEquityTrsTerms, DatedFloatingRateBond,
        FloatingBondPayments, resolve_ibor_leg,
    };
    use ql_time::Frequency;
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let tenor = Period::Months(3);
    let schedule = ScheduleBuilder::new(d(2025, 1, 6), d(2025, 5, 6), tenor, cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(Bdc::Unadjusted)
        .try_build()
        .unwrap();
    // The contractual stub ends on May 6. The reference end is Sunday
    // July 6. Rolling interest payments to Monday must leave it unchanged.
    let clock = DayCounter::ActActIcma {
        frequency: Frequency::Quarterly,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Following,
        lag_business_days: 1,
    };
    let idx = Arc::new(RateIndex::euribor(tenor).unwrap());
    let standard = resolve_ibor_leg(
        &schedule,
        tenor,
        &clock,
        pay,
        idx.clone(),
        Default::default(),
    )
    .unwrap();
    let expected = 30. / (4. * 91.);
    assert_eq!(standard[1].accrual_fraction(), expected);
    let bond = DatedFloatingRateBond::from_ibor_schedule(
        None,
        &schedule,
        tenor,
        idx.clone(),
        clock.clone(),
        &[100.],
        &[],
        &[],
        Default::default(),
        FloatingBondPayments::par(&cal, Bdc::Following),
    )
    .unwrap();
    let bma = DatedBmaSwap::from_schedules(
        &schedule,
        &schedule,
        DatedBmaSwapTerms {
            side: SwapType::Payer,
            notional: 100.,
            bma_index: BmaIndex::new(),
            funding_index: idx.clone(),
            bma_tenor: tenor,
            funding_tenor: tenor,
            bma_clock: DayCounter::Act360,
            funding_clock: clock.clone(),
            bma_payment: pay,
            funding_payment: pay,
            ibor_convention: Default::default(),
            overnight_convention: Default::default(),
        },
    )
    .unwrap();
    let trs = DatedEquityTotalReturnSwap::from_funding_schedule(
        &schedule,
        DatedEquityTrsTerms {
            side: SwapType::Payer,
            notional: 100.,
            equity_index: Arc::new(DatedEquityIndex::price_index("EQ", cal.clone()).unwrap()),
            funding_index: idx,
            funding_tenor: tenor,
            funding_clock: clock,
            payment: pay,
            equity_payment_frequency: Frequency::Once,
            equity_schedule_rule: DateGenerationRule::Forward,
            dividend_pass_through: 1.,
            ibor_convention: Default::default(),
            overnight_convention: Default::default(),
        },
    )
    .unwrap();
    assert_eq!(
        [
            bond.coupons()[1].coupon.accrual_fraction(),
            bma.funding_leg()[1].accrual_fraction(),
            trs.funding_leg()[1].accrual_fraction()
        ],
        [expected; 3]
    );
}

fn reset_fixture() -> (Arc<RateIndex>, Arc<BitsetCalendar>, ql_time::Schedule) {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let tenor = Period::Years(1);
    let index = Arc::new(
        RateIndex::ibor(
            "annual",
            tenor,
            cal.clone(),
            0,
            Bdc::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    );
    let schedule = ScheduleBuilder::new(d(2021, 1, 1), d(2023, 1, 1), tenor, cal.clone())
        .try_build()
        .unwrap();
    (index, cal, schedule)
}

#[test]
fn signed_reset_product_and_spread_inverse_retain_the_quadratic_term() {
    let (index, cal, schedule) = reset_fixture();
    let x = 1e-18;
    let history =
        IndexFixings::try_new(&index, vec![(d(2021, 1, 1), x), (d(2022, 1, 1), -x)]).unwrap();
    let today = d(2022, 6, 1);
    let curve = FlatForwardCurve::new(today, 0.);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Unadjusted,
        lag_business_days: 0,
    };
    let swap = DatedMultipleResetsSwap::from_schedules(
        &schedule,
        &schedule,
        2,
        DatedMultipleResetsTerms {
            side: SwapType::Payer,
            notional: 1e30,
            index,
            fixed_tenor: Period::Years(1),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: None,
            fixed_payment: pay,
            float_payment: pay,
            fixing_days: None,
            method: SubPeriodMethod::Compounding,
        },
    )
    .unwrap();
    for outside in [0., 0.125] {
        let pv = swap
            .price_full(
                &market,
                &curve,
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(today),
                2. * outside,
                1.,
                0.,
                outside,
            )
            .unwrap();
        close(pv.npv / (-x * x * 1e30), 1., 4e-15);
        close(pv.fair_spread.unwrap() / (0.5 * x * x), 1., 4e-15);
    }
}

#[test]
fn rate_spread_can_restore_positive_growth_to_a_known_reset() {
    let (index, cal, schedule) = reset_fixture();
    let history =
        IndexFixings::try_new(&index, vec![(d(2021, 1, 1), -2.), (d(2022, 1, 1), -2.)]).unwrap();
    let today = d(2022, 6, 1);
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(today, c(0.));
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Unadjusted,
        lag_business_days: 0,
    };
    for gearing in [-2., 2.] {
        let swap = DatedMultipleResetsSwap::from_schedules(
            &schedule,
            &schedule,
            2,
            DatedMultipleResetsTerms {
                side: SwapType::Payer,
                notional: 1e-120,
                index: index.clone(),
                fixed_tenor: Period::Years(1),
                fixed_clock: DayCounter::Act365Fixed,
                float_clock: None,
                fixed_payment: pay,
                float_payment: pay,
                fixing_days: None,
                method: SubPeriodMethod::Compounding,
            },
        )
        .unwrap();
        let price = |s| {
            swap.price_full(
                &market,
                &curve,
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(today),
                Dual2::variable(1.25 * gearing, 0),
                c(gearing),
                c(s),
                c(0.),
            )
        };
        assert!(price(1.).is_err());
        let mark = price(2.5).unwrap();
        close(mark.npv.val / 1e-120, 0., 1e-14);
        // K = gearing * ((s - 1)^2 - 1), one annual fixed coupon remains.
        let s = mark.fair_spread.unwrap();
        close(s.val, 2.5, 2e-15);
        close(s.d1[0], 1. / (3. * gearing), 2e-15);
        close(s.d2[0][0], -2. / (27. * gearing * gearing), 2e-15);
    }
}

#[test]
fn zero_coupon_swap_compound_quote_and_inverse_preserve_signed_low_carry() {
    let (index, cal, _) = reset_fixture();
    let start = d(2021, 1, 1);
    let end = d(2023, 1, 1);
    let c = Dual2::<1>::from_value;
    let dc = DayCounter::Act365Fixed;
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Unadjusted,
        lag_business_days: 0,
    };
    let swap =
        DatedZeroCouponSwap::from_ibor(SwapType::Payer, 1e18, start, end, index.clone(), pay)
            .unwrap();
    let today = d(2020, 12, 31);
    let history = IndexFixings::empty(&index);
    for f in [-1e-18_f64, 1e-18] {
        let curve = FlatForwardCurve::new(today, Dual2::variable(f, 0));
        let market = IndexMarket {
            as_of: today,
            history: &history,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let rate = ZeroCouponFixedLeg::CompoundedRate {
            rate: c(f),
            day_counter: dc.clone(),
        };
        let mark = swap
            .price(
                &market,
                &curve,
                &dc,
                SwapValuationDates::at(today),
                &rate,
                None,
            )
            .unwrap();
        close(mark.fixed_payment.val, 2e18 * f, 2e-15);
        let fair = mark.fair_fixed_rate.unwrap();
        close(fair.val / f, 1., 2e-15);
        close(fair.d1[0], 1., 2e-15);
        close(fair.d2[0][0], 1., 4e-15);
    }
}

#[test]
fn arithmetic_overnight_fixed_and_spread_offsets_keep_tiny_index_cash() {
    let a = d(2021, 1, 7);
    let b = d(2021, 1, 8);
    let cal = Arc::new(BitsetCalendar::target());
    let tenor = Period::Days(1);
    let index = Arc::new(RateIndex::estr());
    let sch = ScheduleBuilder::new(a, b, tenor, cal.clone())
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Unadjusted,
        lag_business_days: 0,
    };
    let dc = DayCounter::Act360;
    let history = IndexFixings::empty(&index);
    let swap = DatedArithmeticAverageOis::from_schedules(
        &sch,
        &sch,
        DatedArithmeticAverageOisTerms {
            side: SwapType::Payer,
            notional: 3.6e20,
            index: index.clone(),
            fixed_tenor: tenor,
            overnight_tenor: tenor,
            fixed_clock: dc.clone(),
            overnight_clock: dc.clone(),
            fixed_payment: pay,
            overnight_payment: pay,
        },
    )
    .unwrap();
    let curve = FlatForwardCurve::new(a, 1e-18);
    let market = IndexMarket {
        as_of: a,
        history: &history,
        forward: &curve,
        curve_clock: &dc,
        policy: Default::default(),
    };
    let val = swap
        .price(
            &market,
            &curve,
            &dc,
            SwapValuationDates::at(a),
            0.125,
            1.,
            0.125,
            None,
        )
        .unwrap();
    close(val.npv, 1., 1e-14);
}

#[test]
fn payment_cannot_precede_the_final_term_fixing() {
    use ql_instruments::{DatedSwapVariantError, MultipleResetsCoupon};
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let index = Arc::new(
        RateIndex::ibor(
            "annual",
            Period::Years(1),
            cal,
            0,
            Bdc::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    );
    let dates = [d(2021, 1, 1), d(2022, 1, 1), d(2023, 1, 1)];
    let resolve =
        |p| MultipleResetsCoupon::resolve_from_dates(index.clone(), &dates, p, None, None, None);
    assert!(matches!(
        resolve(d(2021, 12, 31)),
        Err(DatedSwapVariantError::InvalidTerms)
    ));
    assert!(resolve(dates[1]).is_ok());
    assert!(resolve(dates[2]).is_ok());
}

#[test]
fn municipal_and_funding_cash_keep_both_sides_of_a_common_spread() {
    let a = d(2025, 1, 16);
    let b = d(2025, 2, 13);
    let today = d(2025, 1, 2);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let tenor = Period::Weeks(4);
    let dc = DayCounter::Act360;
    let funding = Arc::new(
        RateIndex::ibor(
            "four weeks",
            tenor,
            cal.clone(),
            0,
            Bdc::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let muni = BmaIndex::sifma();
    let schedule = ScheduleBuilder::new(a, b, tenor, cal.clone())
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Unadjusted,
        lag_business_days: 0,
    };
    let swap = DatedBmaSwap::from_schedules(
        &schedule,
        &schedule,
        DatedBmaSwapTerms {
            side: SwapType::Payer,
            notional: 3.6e20,
            bma_index: muni.clone(),
            funding_index: funding.clone(),
            bma_tenor: tenor,
            funding_tenor: tenor,
            bma_clock: dc.clone(),
            funding_clock: dc.clone(),
            bma_payment: pay,
            funding_payment: pay,
            ibor_convention: Default::default(),
            overnight_convention: Default::default(),
        },
    )
    .unwrap();
    let h1 = IndexFixings::empty(muni.as_rate_index());
    let h2 = IndexFixings::empty(&funding);
    let small = FlatForwardCurve::new(today, 1e-18);
    let flat = FlatForwardCurve::new(today, 0.);
    let m1 = IndexMarket {
        as_of: today,
        history: &h1,
        policy: Default::default(),
        forward: &small,
        curve_clock: &dc,
    };
    let m2 = IndexMarket { history: &h2, ..m1 };
    for (g1, g2) in [(1., 2.), (-1., 1.)] {
        let price = |s| {
            swap.price_full(
                &m1,
                &m2,
                &flat,
                &dc,
                SwapValuationDates::at(today),
                g1,
                s,
                g2,
                s,
            )
            .unwrap()
        };
        let base = price(0.);
        let shifted = price(0.125);
        close(shifted.npv, base.npv, 1e-12);
        close(
            shifted.fair_bma_fraction.unwrap(),
            base.fair_bma_fraction.unwrap(),
            1e-14,
        );
        close(
            shifted.fair_funding_fraction.unwrap(),
            base.fair_funding_fraction.unwrap(),
            1e-14,
        );
    }
}

#[test]
fn ungeared_accrual_requires_no_historical_reset_and_keeps_ex_coupon_sign() {
    use ql_instruments::{AverageBmaCoupon, MultipleResetsCoupon};
    let a = d(2025, 1, 16);
    let b = d(2025, 2, 13);
    let ex = b.add_days(-2);
    let dc = DayCounter::Act360;
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(ex, c(0.));
    let index = Arc::new(RateIndex::euribor(Period::Months(1)).unwrap());
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: ex,
        forward: &curve,
        history: &history,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let term =
        MultipleResetsCoupon::resolve_from_dates(index, &[a, b], b, Some(dc.clone()), None, None)
            .unwrap()
            .with_ex_coupon_date(ex)
            .unwrap();
    let muni = BmaIndex::sifma();
    let h = IndexFixings::empty(muni.as_rate_index());
    let other = IndexMarket {
        history: &h,
        ..market
    };
    let avg = AverageBmaCoupon::resolve(muni, a, b, b, dc.clone(), None)
        .unwrap()
        .with_ex_coupon_date(ex)
        .unwrap();
    let spread = Dual2::variable(0.125, 0);
    for (date, dt) in [(ex.add_days(-1), 25.), (ex, -2.)] {
        let v1 = |g| {
            term.accrued_amount(
                date,
                &market,
                SubPeriodMethod::Compounding,
                360.,
                g,
                c(0.01),
                spread,
            )
        };
        let v2 = |g| avg.accrued_amount(date, &other, 360., g, spread);
        for amount in [v1(c(0.)).unwrap(), v2(c(0.)).unwrap()] {
            close(amount.val, 0.125 * dt, 1e-14);
            close(amount.d1[0], dt, 1e-13);
        }
        assert!(v1(Dual2::variable(0., 0)).is_err());
        assert!(v2(Dual2::variable(0., 0)).is_err());
    }
}

#[test]
fn signed_two_reset_strip_matches_a_direct_portfolio_polynomial_and_mixed_risk() {
    type J = Dual2<2>;
    let today = d(2021, 1, 1);
    let maturity = d(2023, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let schedule = |t| {
        ScheduleBuilder::new(today, maturity, Period::Months(t), cal.clone())
            .try_build()
            .unwrap()
    };
    let index = Arc::new(
        RateIndex::ibor(
            "quarter",
            Period::Months(3),
            cal.clone(),
            0,
            Bdc::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let history = IndexFixings::empty(&index);
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Unadjusted,
        lag_business_days: 2,
    };
    let swap = DatedMultipleResetsSwap::from_schedules(
        &schedule(6),
        &schedule(3),
        2,
        DatedMultipleResetsTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index,
            fixed_tenor: Period::Months(6),
            fixed_clock: dc.clone(),
            float_clock: None,
            fixed_payment: pay,
            float_payment: pay,
            fixing_days: None,
            method: SubPeriodMethod::Compounding,
        },
    )
    .unwrap();
    for (f, k) in [(0.035, 0.02), (-0.02, 0.05), (1e-18, -1e-18)] {
        let r = J::variable(f, 0);
        let strike = J::variable(k, 1);
        let fwd = FlatForwardCurve::new(today, r);
        let disc = FlatForwardCurve::new(today, J::from_value(0.03));
        let market = IndexMarket {
            as_of: today,
            history: &history,
            forward: &fwd,
            curve_clock: &dc,
            policy: Default::default(),
        };
        let price = |s| {
            swap.price(
                &market,
                &disc,
                &dc,
                SwapValuationDates::at(today),
                strike,
                s,
            )
            .unwrap()
        };
        let actual = price(J::zero()).fair_spread.unwrap();
        // P(s) = a*s² + b*s + c. A flat forecast makes each pair's
        // gross deposit at s=0 equal to exp(r*(x+y)).
        let (mut a, mut b, mut c) = (0., J::zero(), J::zero());
        for coupon in swap.floating_leg() {
            let time = dc.year_fraction(today, coupon.payment_date(), None, None);
            let weight = (-0.03 * time).exp();
            let x = coupon.resets()[0].dt;
            let y = coupon.resets()[1].dt;
            a += weight * x * y;
            b += ((r * x).exp() * y + (r * y).exp() * x) * weight;
            c += ((r * (x + y)).exp_m1() - strike * coupon.accrual_fraction()) * weight;
        }
        let exact = -c * 2. / (b + (b * b - c * (4. * a)).sqrt());
        close(actual.val / exact.val, 1., 2e-13);
        for i in 0..2 {
            close(actual.d1[i], exact.d1[i], 2e-13);
            for j in 0..2 {
                close(actual.d2[i][j], exact.d2[i][j], 2e-12);
            }
        }
        close(price(actual).npv.val, 0., 1e-9);
    }
}
