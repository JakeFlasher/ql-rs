mod common;

use common::{Curve, near, ymd};
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope};
use ql_curves::{
    CashflowDiscount, FixingPolicy, IndexFixings, RateIndex, SwapPayment, SwapValuationDates,
};
use ql_instruments::{
    IborCoupon, IborCouponConvention, IborCouponForecast, IndexMarket, OvernightAveraging,
    OvernightConvention, SwapType,
};
use ql_rates::{
    BgsPrepaymentModel, DatedBalanceGuaranteedSwap, DatedFlexiSwap, DatedGsrModel,
    DatedNonstandardSwap, DatedSubPeriodsCoupon, DatedSubPeriodsCouponConfig, DatedSubPeriodsSwap,
    DatedSubPeriodsSwapTerms, FlexiOptionPosition, FlexiSwapSwaptionReplicationEngine,
    GsrSwaptionGrid, LgmBgsEngine, LgmFlexiSwapConvolutionEngine, NonstandardSwapScheduleTerms,
    SubPeriodsError, SubPeriodsRateMode, SubPeriodsSpreadMode, SubPeriodsStubRule,
    SubPeriodsTiming,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn null_cal() -> Arc<BitsetCalendar> {
    Arc::new(BitsetCalendar::null_calendar())
}

fn ibor_3m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "CleanIbor3M",
            Period::Months(3),
            null_cal(),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    )
}

fn ibor_6m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            null_cal(),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    )
}

fn overnight_rfr() -> Arc<RateIndex> {
    Arc::new(RateIndex::overnight("CleanSofr", null_cal(), 0, 0, DayCounter::Act365Fixed).unwrap())
}

#[test]
fn sub_periods_single_period_telescoping_stubs_overnight_seasoned_and_convexity() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = Curve::new(as_of, 0.032, 0.004);
    let idx_3m = ibor_3m();
    let idx_6m = ibor_6m();

    let fix_3m = IndexFixings::empty(&idx_3m);
    let mkt_3m = IndexMarket {
        as_of,
        history: &fix_3m,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let fix_6m = IndexFixings::empty(&idx_6m);
    let mkt_6m = IndexMarket {
        as_of,
        history: &fix_6m,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    // 1) m = 1 reduces identically to standard `IborCoupon` across all rate/spread modes.
    let s1 = ymd(2025, 3, 15);
    let e1 = ymd(2025, 9, 15);
    let std_ibor = IborCoupon::resolve(
        Arc::clone(&idx_6m),
        s1,
        e1,
        e1,
        dc.clone(),
        Some((s1, e1)),
        IborCouponConvention::default(),
    )
    .unwrap();
    let std_val = std_ibor.value(&mkt_6m, 1_000_000.0, 1.15, 0.0045).unwrap();

    for rate_mode in [SubPeriodsRateMode::Averaged, SubPeriodsRateMode::Compounded] {
        for spread_mode in [
            SubPeriodsSpreadMode::IncludeSpread,
            SubPeriodsSpreadMode::ExcludeSpread,
        ] {
            let sp1 = DatedSubPeriodsCoupon::resolve(
                Arc::clone(&idx_6m),
                s1,
                e1,
                e1,
                1_000_000.0,
                1.15,
                0.0045,
                rate_mode,
                spread_mode,
                DatedSubPeriodsCouponConfig {
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(sp1.num_sub_periods(), 1);
            let v = sp1.value(&mkt_6m).unwrap();
            near(v.rate, std_val.rate, 1e-14);
            near(v.amount, std_val.amount, 1e-9);
        }
    }

    // 2) `Compounded` + `ExcludeSpread` with `gearing = 1, spread = 0` telescopes on contiguous
    //    regular AND stub sub-periods to exact `(P(t0) / P(tm) - 1) / tau_cpn`.
    let disc = CashflowDiscount::new(&curve, &dc, as_of).unwrap();
    for (start, end, stub_rule, expected_m) in [
        (
            ymd(2025, 3, 15),
            ymd(2026, 3, 15),
            SubPeriodsStubRule::ShortFront,
            4,
        ),
        (
            ymd(2025, 2, 15),
            ymd(2026, 3, 15),
            SubPeriodsStubRule::ShortFront,
            5,
        ),
        (
            ymd(2025, 2, 15),
            ymd(2026, 3, 15),
            SubPeriodsStubRule::LongFront,
            4,
        ),
        (
            ymd(2025, 3, 15),
            ymd(2026, 4, 15),
            SubPeriodsStubRule::ShortBack,
            5,
        ),
        (
            ymd(2025, 3, 15),
            ymd(2026, 4, 15),
            SubPeriodsStubRule::LongBack,
            4,
        ),
    ] {
        let cpn = DatedSubPeriodsCoupon::resolve(
            Arc::clone(&idx_3m),
            start,
            end,
            end,
            1_000_000.0,
            1.0,
            0.0,
            SubPeriodsRateMode::Compounded,
            SubPeriodsSpreadMode::ExcludeSpread,
            DatedSubPeriodsCouponConfig {
                convention: BusinessDayConvention::Unadjusted,
                stub_rule,
                ibor_forecast: IborCouponForecast::AtPar,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cpn.num_sub_periods(), expected_m);
        let tau_cpn = dc.year_fraction(start, end, Some(start), Some(end));
        let exact_fwd = (disc.at(start).unwrap() / disc.at(end).unwrap() - 1.0) / tau_cpn;
        let val = cpn.value(&mkt_3m).unwrap();
        near(val.rate, exact_fwd, 1e-14);
        near(
            val.amount,
            1_000_000.0 * (disc.at(start).unwrap() / disc.at(end).unwrap() - 1.0),
            1e-8,
        );
    }

    // 3) Verify `IncludeSpread` vs `ExcludeSpread` and `Averaged` exact formulas for m = 4.
    let cpn_inc = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&idx_3m),
        ymd(2025, 3, 15),
        ymd(2026, 3, 15),
        ymd(2026, 3, 15),
        1_000.0,
        1.2,
        0.005,
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::IncludeSpread,
        DatedSubPeriodsCouponConfig {
            convention: BusinessDayConvention::Unadjusted,
            ..Default::default()
        },
    )
    .unwrap();
    let cpn_exc = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&idx_3m),
        ymd(2025, 3, 15),
        ymd(2026, 3, 15),
        ymd(2026, 3, 15),
        1_000.0,
        1.2,
        0.005,
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::ExcludeSpread,
        DatedSubPeriodsCouponConfig {
            convention: BusinessDayConvention::Unadjusted,
            ..Default::default()
        },
    )
    .unwrap();
    let cpn_avg = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&idx_3m),
        ymd(2025, 3, 15),
        ymd(2026, 3, 15),
        ymd(2026, 3, 15),
        1_000.0,
        1.2,
        0.005,
        SubPeriodsRateMode::Averaged,
        SubPeriodsSpreadMode::ExcludeSpread,
        DatedSubPeriodsCouponConfig {
            convention: BusinessDayConvention::Unadjusted,
            ..Default::default()
        },
    )
    .unwrap();

    let v_inc = cpn_inc.value(&mkt_3m).unwrap();
    let v_exc = cpn_exc.value(&mkt_3m).unwrap();
    let v_avg = cpn_avg.value(&mkt_3m).unwrap();
    assert!(v_inc.rate > v_exc.rate);
    assert!(v_exc.rate > v_avg.rate);

    let mut manual_inc_prod = 1.0;
    let mut manual_exc_prod = 1.0;
    let mut manual_avg_num = 0.0;
    let mut manual_avg_den = 0.0;
    for (sp, &rj) in cpn_inc.sub_periods().iter().zip(&v_inc.sub_period_rates) {
        manual_inc_prod *= 1.0 + sp.accrual_fraction * (1.2 * rj + 0.005);
        manual_exc_prod *= 1.0 + sp.accrual_fraction * rj;
        manual_avg_num += sp.accrual_fraction * rj;
        manual_avg_den += sp.accrual_fraction;
    }
    near(
        v_inc.rate,
        (manual_inc_prod - 1.0) / cpn_inc.accrual_fraction(),
        1e-14,
    );
    near(
        v_exc.rate,
        1.2 * (manual_exc_prod - 1.0) / cpn_exc.accrual_fraction() + 0.005,
        1e-14,
    );
    near(
        v_avg.rate,
        1.2 * (manual_avg_num / manual_avg_den) + 0.005,
        1e-14,
    );

    // 4) Overnight RFR sub-periods (`Compounded` telescoping + `Averaged` quarterly RFR sub-periods).
    let rfr = overnight_rfr();
    let fix_rfr = IndexFixings::empty(&rfr);
    let mkt_rfr = IndexMarket {
        as_of,
        history: &fix_rfr,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let rfr_comp = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&rfr),
        ymd(2025, 3, 15),
        ymd(2025, 9, 15),
        ymd(2025, 9, 15),
        10_000.0,
        1.0,
        0.0,
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::ExcludeSpread,
        DatedSubPeriodsCouponConfig {
            sub_tenor: Some(Period::Months(3)),
            convention: BusinessDayConvention::Unadjusted,
            overnight_convention: OvernightConvention {
                averaging: OvernightAveraging::Compounded,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rfr_comp.num_sub_periods(), 2);
    let rfr_tau = dc.year_fraction(ymd(2025, 3, 15), ymd(2025, 9, 15), None, None);
    let rfr_exact =
        (disc.at(ymd(2025, 3, 15)).unwrap() / disc.at(ymd(2025, 9, 15)).unwrap() - 1.0) / rfr_tau;
    near(rfr_comp.value(&mkt_rfr).unwrap().rate, rfr_exact, 1e-13);

    // 5) Seasoned historical + live fixings across `as_of`.
    let seasoned_hist = IndexFixings::try_new(
        &idx_3m,
        vec![(ymd(2024, 9, 15), 0.0250), (ymd(2024, 12, 15), 0.0275)],
    )
    .unwrap();
    let mkt_seasoned = IndexMarket {
        as_of,
        history: &seasoned_hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let seasoned_cpn = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&idx_3m),
        ymd(2024, 9, 15),
        ymd(2025, 9, 15),
        ymd(2025, 9, 15),
        100_000.0,
        1.0,
        0.001,
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::ExcludeSpread,
        DatedSubPeriodsCouponConfig {
            convention: BusinessDayConvention::Unadjusted,
            ..Default::default()
        },
    )
    .unwrap();
    let sv = seasoned_cpn.value(&mkt_seasoned).unwrap();
    near(sv.sub_period_rates[0], 0.0250, 1e-15);
    near(sv.sub_period_rates[1], 0.0275, 1e-15);
    assert!(sv.sub_period_rates[2] > 0.032);
    assert!(sv.sub_period_rates[3] > sv.sub_period_rates[2]);

    // 6) Hull-White & GSR payment-delay timing adjustment for early sub-periods paid at coupon end.
    let hw_timing = SubPeriodsTiming::HullWhite {
        reversion: 0.03,
        volatility: 0.012,
        model_clock: dc.clone(),
    };
    let gsr_timing = SubPeriodsTiming::Gsr(
        DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.012, 5.0).unwrap(),
    );
    let v_adj_hw = cpn_avg
        .value_with_timing(&mkt_3m, Some(&hw_timing))
        .unwrap();
    let v_adj_gsr = cpn_avg
        .value_with_timing(&mkt_3m, Some(&gsr_timing))
        .unwrap();
    near(v_adj_hw.rate, v_adj_gsr.rate, 1e-15);
    // First 3 sub-periods have T_pay > t_{j,end} => strictly negative payment-delay convexity!
    for j in 0..3 {
        assert!(v_adj_hw.adjusted_sub_period_rates[j] < v_avg.sub_period_rates[j]);
    }
    // Final sub-period ends right on T_pay => zero payment-delay adjustment!
    near(
        v_adj_hw.adjusted_sub_period_rates[3],
        v_avg.sub_period_rates[3],
        1e-15,
    );
}

#[test]
fn joint_timing_telescopes_across_stubs_and_preserves_marginal_diagnostics() {
    let as_of = ymd(2025, 1, 15);
    let (start, end) = (ymd(2029, 3, 15), ymd(2030, 2, 20));
    let dc = DayCounter::Act365Fixed;
    let c = Dual::<1>::from_value;
    let curve = Curve::flat(as_of, c(0.04));
    let timing = SubPeriodsTiming::HullWhite {
        reversion: c(0.03),
        volatility: Dual::variable(0.02, 0),
        model_clock: dc.clone(),
    };
    for index in [overnight_rfr(), ibor_3m()] {
        let history = IndexFixings::empty(&index);
        let market = IndexMarket {
            as_of,
            history: &history,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let price = |months, payment, mode| {
            let coupon = DatedSubPeriodsCoupon::resolve(
                index.clone(),
                start,
                end,
                payment,
                1.,
                c(1.),
                c(0.),
                SubPeriodsRateMode::Compounded,
                mode,
                DatedSubPeriodsCouponConfig {
                    sub_tenor: Some(Period::Months(months)),
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            )
            .unwrap();
            coupon.value_with_timing(&market, Some(&timing)).unwrap()
        };
        for mode in [
            SubPeriodsSpreadMode::IncludeSpread,
            SubPeriodsSpreadMode::ExcludeSpread,
        ] {
            let split = price(3, end, mode);
            assert!(split.adjusted_sub_period_rates[0].val < split.sub_period_rates[0].val);
            let tau = dc.year_fraction(start, end, None, None);
            near(split.amount.val, (0.04 * tau).exp_m1(), 1e-13);
            near(split.amount.d[0], 0., 1e-12);
            if index.is_overnight() {
                let pay = end.add_days(60);
                let whole = price(12, pay, mode);
                let split = price(3, pay, mode);
                near(split.amount.val, whole.amount.val, 1e-13);
                near(split.amount.d[0], whole.amount.d[0], 1e-12);
            }
        }
    }
}

#[test]
fn joint_timing_two_factor_spread_jets_and_fair_spread_round_trip() {
    let as_of = ymd(2025, 1, 15);
    let (start, end) = (ymd(2029, 3, 15), ymd(2030, 3, 15));
    let index = ibor_6m();
    let history = IndexFixings::empty(&index);
    let dc = DayCounter::Act365Fixed;
    let c = Dual2::<1>::from_value;
    let curve = Curve::flat(as_of, c(0.04));
    let market = IndexMarket {
        as_of,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let timing = SubPeriodsTiming::HullWhite {
        reversion: c(0.03),
        volatility: c(0.02),
        model_clock: dc.clone(),
    };
    let cal = null_cal();
    let schedule = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let swap = |side, fixed_rate, spread| {
        DatedSubPeriodsSwap::from_schedules(
            &schedule,
            &schedule,
            index.clone(),
            DatedSubPeriodsSwapTerms {
                side,
                notional: 1.,
                fixed_rate,
                fixed_tenor: Period::Years(1),
                fixed_clock: dc.clone(),
                fixed_payment: pay,
                gearing: c(1.),
                spread,
                float_payment: pay,
                rate_mode: SubPeriodsRateMode::Compounded,
                spread_mode: SubPeriodsSpreadMode::IncludeSpread,
                coupon_config: DatedSubPeriodsCouponConfig {
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            },
        )
        .unwrap()
    };
    let dates = SwapValuationDates::at(as_of);
    let price = |side, k, s| {
        swap(side, k, s)
            .price(&market, &curve, &dc, dates, Some(&timing))
            .unwrap()
    };
    let trial = swap(SwapType::Payer, c(0.04), Dual2::variable(0., 0));
    let coupon = &trial.floating_leg().coupons()[0];
    let value = coupon.value_with_timing(&market, Some(&timing)).unwrap();
    let [a, b] = coupon.sub_periods() else {
        panic!("expected two resets")
    };
    let (u, v) = (a.accrual_fraction, b.accrual_fraction);
    let rates = &value.adjusted_sub_period_rates;
    // Expand (R1 + u*s)(R2 + v*s). The joint gross term telescopes,
    // while the first spread derivative uses both marginal means.
    let slope = u * (1. + v * rates[1].val) + v * (1. + u * rates[0].val);
    let base = 0.04_f64.exp_m1();
    near(value.amount.val, base, 1e-13);
    near(value.amount.d1[0], slope, 1e-13);
    near(value.amount.d2[0][0], 2. * u * v, 1e-13);
    for side in [SwapType::Payer, SwapType::Receiver] {
        for spread in [-0.003, 0., 0.005] {
            let k = base + spread * (slope + spread * u * v);
            let result = price(side, Dual2::variable(k, 0), c(0.));
            let fair = result.fair_spread.unwrap();
            let derivative = 1. / (slope + 2. * spread * u * v);
            near(fair.val, spread, 1e-12);
            near(fair.d1[0], derivative, 1e-11);
            near(fair.d2[0][0], -2. * u * v * derivative.powi(3), 1e-11);
            let par = price(side, c(k), c(fair.val));
            near(par.npv.val, 0., 1e-12);
            near(par.fair_fixed_rate.unwrap().val, k, 1e-12);
        }
    }
}

#[test]
fn joint_timing_four_shifted_gross_returns_against_exact_enumeration() {
    let today = ymd(2025, 1, 15);
    let start = today.add_days(1460);
    let dates = [0, 90, 180, 270, 360].map(|d| start.add_days(d));
    let index = ibor_3m();
    let history = IndexFixings::empty(&index);
    let dc = DayCounter::Act365Fixed;
    let curve = Curve::flat(today, 0.04);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let (gear, spread) = (1.5, 0.0025);
    let coupon = DatedSubPeriodsCoupon::resolve_from_sub_period_dates(
        index,
        &dates,
        dates[4].add_days(30),
        1.,
        gear,
        spread,
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::IncludeSpread,
        None,
        None,
        None,
        None,
        IborCouponForecast::AtPar,
        OvernightConvention::default(),
    )
    .unwrap();
    let tau = 90. / 365.;
    let k = 0.03;
    let decay = |t: f64| (-k * t).exp();
    let loading = |t| (1. - decay(t)) / k;
    for (volatility, tol_bp) in [(0.02, 1e-6), (0.08, 0.001)] {
        let timing = SubPeriodsTiming::HullWhite {
            reversion: k,
            volatility,
            model_clock: dc.clone(),
        };
        let value = coupon.value_with_timing(&market, Some(&timing)).unwrap();
        // Each of the 16 subsets is a lognormal moment with all cross
        // covariances for included gross returns in the exponent.
        let mut exact = 0.;
        for selected in 0..16 {
            let mut product = 1.;
            for i in 0..4 {
                if selected & (1 << i) == 0 {
                    product *= 1. - gear + spread * tau;
                    continue;
                }
                let t = 4. + i as f64 * tau;
                let variance = volatility.powi(2) * (1. - decay(2. * t)) / (2. * k);
                let mut exponent = 0.04 * tau
                    - variance
                        * loading(tau)
                        * decay(tau)
                        * loading((3 - i) as f64 * tau + 30. / 365.);
                for j in i + 1..4 {
                    if selected & (1 << j) != 0 {
                        exponent += variance * loading(tau).powi(2) * decay((j - i) as f64 * tau);
                    }
                }
                product *= gear * exponent.exp();
            }
            exact += product;
        }
        near(value.rate, (exact - 1.) / (4. * tau), tol_bp / 1e4);
    }
}

#[test]
fn fully_known_overnight_lockout_has_no_timing_risk() {
    let today = ymd(2025, 1, 15);
    let index = overnight_rfr();
    let history = IndexFixings::try_new(&index, vec![(today.add_days(-1), 0.047)]).unwrap();
    let dc = DayCounter::Act365Fixed;
    let curve = Curve::flat(today, 0.04);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let coupon = DatedSubPeriodsCoupon::resolve_from_sub_period_dates(
        index,
        &[today.add_days(-1), today.add_days(2)],
        today.add_days(120),
        1.,
        1.,
        0.,
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::ExcludeSpread,
        None,
        None,
        None,
        None,
        IborCouponForecast::AtPar,
        OvernightConvention {
            lockout_days: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let timing = SubPeriodsTiming::HullWhite {
        reversion: 0.03,
        volatility: 0.02,
        model_clock: dc.clone(),
    };
    assert_eq!(
        coupon.value_with_timing(&market, Some(&timing)).unwrap(),
        coupon.value(&market).unwrap()
    );
}

#[test]
fn sub_periods_zero_gearing_ad_and_swap_par_rates_dual_dual2_tape() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let idx_3m = ibor_3m();
    let cal = null_cal();
    let sched = ScheduleBuilder::new(
        ymd(2025, 1, 15),
        ymd(2027, 1, 15),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let dates = SwapValuationDates::at(as_of);

    // 1) `gearing == 0` AD test on `DatedSubPeriodsCoupon` (`IncludeSpread` and `ExcludeSpread`):
    //    Verify both `d/d(gearing)` and `d/d(spread)` are preserved without dropping tangents!
    for spread_mode in [
        SubPeriodsSpreadMode::ExcludeSpread,
        SubPeriodsSpreadMode::IncludeSpread,
    ] {
        let eval_cpn = |r: Dual2<3>, g: Dual2<3>, s: Dual2<3>| -> Dual2<3> {
            let c = Curve::flat(as_of, r);
            let fix = IndexFixings::empty(&idx_3m);
            let mkt = IndexMarket {
                as_of,
                history: &fix,
                policy: FixingPolicy::default(),
                forward: &c,
                curve_clock: &dc,
            };
            let cpn = DatedSubPeriodsCoupon::resolve(
                Arc::clone(&idx_3m),
                ymd(2025, 1, 15),
                ymd(2026, 1, 15),
                ymd(2026, 1, 15),
                10_000.0,
                g,
                s,
                SubPeriodsRateMode::Compounded,
                spread_mode,
                DatedSubPeriodsCouponConfig {
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            )
            .unwrap();
            cpn.value(&mkt).unwrap().amount
        };

        let r0 = 0.035;
        let g0 = 0.0; // exact zero gearing!
        let s0 = 0.012;
        let jet = eval_cpn(
            Dual2::variable(r0, 0),
            Dual2::variable(g0, 1),
            Dual2::variable(s0, 2),
        );
        let h1 = 1e-6;
        let h2 = 1e-4;
        let f_scalar = |r: f64, g: f64, s: f64| {
            eval_cpn(
                Dual2::from_value(r),
                Dual2::from_value(g),
                Dual2::from_value(s),
            )
            .val
        };
        let fd_dg = (f_scalar(r0, g0 + h1, s0) - f_scalar(r0, g0 - h1, s0)) / (2.0 * h1);
        let fd_ds = (f_scalar(r0, g0, s0 + h1) - f_scalar(r0, g0, s0 - h1)) / (2.0 * h1);
        let fd_dgs = (f_scalar(r0, g0 + h2, s0 + h2)
            - f_scalar(r0, g0 + h2, s0 - h2)
            - f_scalar(r0, g0 - h2, s0 + h2)
            + f_scalar(r0, g0 - h2, s0 - h2))
            / (4.0 * h2 * h2);

        assert!(fd_dg.abs() > 100.0, "dg at g=0 must be non-zero");
        near(jet.d1[1], fd_dg, 1e-7);
        near(jet.d1[2], fd_ds, 1e-7);
        near(jet.d2[1][2], fd_dgs, 1e-6);
    }

    // 2) `DatedSubPeriodsSwap` par `fair_fixed_rate` and `fair_spread` (including nonlinear `IncludeSpread`)
    //    plus `Dual`, `Dual2`, and `TapeVar` sensitivities vs central FD!
    let build_and_price_swap = |r_fwd: f64, r_disc: f64, fixed_k: f64, spread: f64, inc: bool| {
        let cf = Curve::new(as_of, r_fwd, 0.003);
        let cd = Curve::flat(as_of, r_disc);
        let fix = IndexFixings::empty(&idx_3m);
        let mkt = IndexMarket {
            as_of,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &cf,
            curve_clock: &dc,
        };
        let pay = SwapPayment {
            calendar: &cal,
            convention: BusinessDayConvention::Unadjusted,
            lag_business_days: 0,
        };
        let swap = DatedSubPeriodsSwap::from_schedules(
            &sched,
            &sched,
            Arc::clone(&idx_3m),
            DatedSubPeriodsSwapTerms {
                side: SwapType::Payer,
                notional: 1_000_000.0,
                fixed_rate: fixed_k,
                fixed_tenor: Period::Years(1),
                fixed_clock: dc.clone(),
                fixed_payment: pay,
                gearing: 1.1,
                spread,
                float_payment: pay,
                rate_mode: SubPeriodsRateMode::Compounded,
                spread_mode: if inc {
                    SubPeriodsSpreadMode::IncludeSpread
                } else {
                    SubPeriodsSpreadMode::ExcludeSpread
                },
                coupon_config: DatedSubPeriodsCouponConfig {
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            },
        )
        .unwrap();
        swap.price(&mkt, &cd, &dc, dates, None).unwrap()
    };

    for inc in [false, true] {
        let res = build_and_price_swap(0.034, 0.029, 0.040, 0.002, inc);
        let fair_k = res.fair_fixed_rate.unwrap();
        let fair_s = res.fair_spread.unwrap();

        let at_fair_k = build_and_price_swap(0.034, 0.029, fair_k, 0.002, inc);
        let at_fair_s = build_and_price_swap(0.034, 0.029, 0.040, fair_s, inc);
        near(at_fair_k.npv, 0.0, 1e-9);
        near(at_fair_s.npv, 0.0, 1e-9);
    }

    // `Dual2` on nonlinear `IncludeSpread` `fair_spread` (exercising `try_ift_lift_1d` 1st & 2nd order!):
    let eval_fair_spread_generic = |x: [Dual2<3>; 3]| -> Dual2<3> {
        let cf = Curve::new(as_of, x[0], 0.003);
        let cd = Curve::flat(as_of, x[1]);
        let fix = IndexFixings::empty(&idx_3m);
        let mkt = IndexMarket {
            as_of,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &cf,
            curve_clock: &dc,
        };
        let pay = SwapPayment {
            calendar: &cal,
            convention: BusinessDayConvention::Unadjusted,
            lag_business_days: 0,
        };
        let swap = DatedSubPeriodsSwap::from_schedules(
            &sched,
            &sched,
            Arc::clone(&idx_3m),
            DatedSubPeriodsSwapTerms {
                side: SwapType::Payer,
                notional: 100_000.0,
                fixed_rate: x[2],
                fixed_tenor: Period::Years(1),
                fixed_clock: dc.clone(),
                fixed_payment: pay,
                gearing: Dual2::from_value(1.1),
                spread: Dual2::from_value(0.002),
                float_payment: pay,
                rate_mode: SubPeriodsRateMode::Compounded,
                spread_mode: SubPeriodsSpreadMode::IncludeSpread,
                coupon_config: DatedSubPeriodsCouponConfig {
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            },
        )
        .unwrap();
        swap.fair_spread(&mkt, &cd, &dc, dates, None).unwrap()
    };

    let x0 = [0.034, 0.029, 0.041];
    let jet2 = eval_fair_spread_generic([
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
    ]);
    let h = 1e-5;
    for i in 0..3 {
        let mut xp = x0;
        let mut xm = x0;
        xp[i] += h;
        xm[i] -= h;
        let fp = eval_fair_spread_generic(xp.map(Dual2::from_value)).val;
        let fm = eval_fair_spread_generic(xm.map(Dual2::from_value)).val;
        let fd1 = (fp - fm) / (2.0 * h);
        let fd2 = (fp - 2.0 * jet2.val + fm) / (h * h);
        near(jet2.d1[i], fd1, 1e-9);
        near(jet2.d2[i][i], fd2, 1e-5);
    }

    // `TapeVar` reverse-mode gradient + `rollback_on_err` + `tape.clear()` check:
    let guard = TapeScope::guard();
    let rf_tv = TapeScope::with_active(|t| t.variable(x0[0]));
    let rd_tv = TapeScope::with_active(|t| t.variable(x0[1]));
    let fk_tv = TapeScope::with_active(|t| t.variable(x0[2]));

    // Trigger an error and verify `rollback_on_err` leaves tape length clean:
    let bad_notional_check = -fk_tv;
    let before_err_len = TapeScope::with_active(|t| t.len());
    let err_res = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&idx_3m),
        ymd(2025, 1, 15),
        ymd(2026, 1, 15),
        ymd(2026, 1, 15),
        -100.0,
        bad_notional_check,
        Real::zero(),
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::IncludeSpread,
        DatedSubPeriodsCouponConfig::default(),
    );
    assert!(matches!(err_res, Err(SubPeriodsError::InvalidTerms)));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_err_len);

    let cf_tv = Curve::new(as_of, rf_tv, 0.003);
    let cd_tv = Curve::flat(as_of, rd_tv);
    let fix_tv = IndexFixings::empty(&idx_3m);
    let mkt_tv = IndexMarket {
        as_of,
        history: &fix_tv,
        policy: FixingPolicy::default(),
        forward: &cf_tv,
        curve_clock: &dc,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let swap_tv = DatedSubPeriodsSwap::from_schedules(
        &sched,
        &sched,
        Arc::clone(&idx_3m),
        DatedSubPeriodsSwapTerms {
            side: SwapType::Payer,
            notional: 100_000.0,
            fixed_rate: fk_tv,
            fixed_tenor: Period::Years(1),
            fixed_clock: dc.clone(),
            fixed_payment: pay,
            gearing: Real::from_f64(1.1),
            spread: Real::from_f64(0.002),
            float_payment: pay,
            rate_mode: SubPeriodsRateMode::Compounded,
            spread_mode: SubPeriodsSpreadMode::IncludeSpread,
            coupon_config: DatedSubPeriodsCouponConfig {
                convention: BusinessDayConvention::Unadjusted,
                ..Default::default()
            },
        },
    )
    .unwrap();
    let fs_tv = swap_tv
        .fair_spread(&mkt_tv, &cd_tv, &dc, dates, None)
        .unwrap();
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj = tape.gradient_from(fs_tv);
    near(fs_tv.val(), jet2.val, 1e-13);
    near(adj.gradient(rf_tv), jet2.d1[0], 1e-11);
    near(adj.gradient(rd_tv), jet2.d1[1], 1e-11);
    near(adj.gradient(fk_tv), jet2.d1[2], 1e-11);
    tape.clear();
}

#[test]
fn flexi_swap_amortizing_collapse_bounds_and_replication_vs_convolution() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = null_cal();
    let idx_6m = ibor_6m();
    let curve_fwd = Curve::new(as_of, 0.032, 0.002);
    let curve_disc = Curve::flat(as_of, 0.028);
    let fix = IndexFixings::empty(&idx_6m);
    let mkt = IndexMarket {
        as_of,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve_fwd,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates::at(as_of);

    // Forward-starting 4Y swap (8 semi-annual floating vs 4 annual fixed periods)
    let fix_sched = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2029, 7, 15),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let flt_sched = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2029, 7, 15),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();

    let gsr = DatedGsrModel::new(
        as_of,
        dc.clone(),
        vec![ymd(2027, 1, 15)],
        vec![0.010, 0.012],
        vec![0.03, 0.03],
        10.0,
    )
    .unwrap();
    let conv_engine = LgmFlexiSwapConvolutionEngine::new(GsrSwaptionGrid::new(64, 7.0));
    let repl_engine = FlexiSwapSwaptionReplicationEngine::new(GsrSwaptionGrid::new(64, 7.0));

    // 1) When N_i^{min} == N_i^{max}, `DatedFlexiSwap` matches `DatedNonstandardSwap` vanilla amortizing NPV to < 1e-12!
    let amort_n = [1_000.0, 800.0, 550.0, 300.0];
    let flt_amort_n = [1_000.0, 1_000.0, 800.0, 800.0, 550.0, 550.0, 300.0, 300.0];
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let vanilla_amort = DatedNonstandardSwap::from_schedules(
        &fix_sched,
        &flt_sched,
        Arc::clone(&idx_6m),
        NonstandardSwapScheduleTerms {
            side: SwapType::Payer,
            fixed_notionals: &amort_n,
            fixed_rates: &[0.035; 4],
            fixed_clock: &dc,
            fixed_payment: pay,
            floating_notionals: &flt_amort_n,
            gearings: &[1.0],
            spreads: &[0.0],
            float_clock: &dc,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
            intermediate_capital_exchange: false,
            final_capital_exchange: false,
        },
    )
    .unwrap();
    let (vanilla_npv, _, _) = vanilla_amort.price(&mkt, &curve_disc, &dc, dates).unwrap();

    let flexi_locked = DatedFlexiSwap::from_schedules(
        &fix_sched,
        &flt_sched,
        Arc::clone(&idx_6m),
        ql_rates::FlexiSwapScheduleTerms {
            side: SwapType::Payer,
            option_position: FlexiOptionPosition::Long,
            fixed_rates: &[0.035],
            fixed_clock: &dc,
            fixed_payment: pay,
            gearings: &[1.0],
            spreads: &[0.0],
            float_clock: &dc,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
            min_notionals: &amort_n,
            max_notionals: &amort_n,
            can_prepay: None,
        },
    )
    .unwrap();
    let locked_conv = conv_engine
        .price(&flexi_locked, &gsr, &mkt, &curve_disc, &dc, dates)
        .unwrap();
    let locked_repl = repl_engine
        .price(&flexi_locked, &gsr, &mkt, &curve_disc, &dc, dates)
        .unwrap();
    near(locked_conv.npv, vanilla_npv, 1e-12);
    near(locked_repl.npv, vanilla_npv, 1e-12);
    assert!(locked_repl.slices.is_empty());

    // 2) Independent horizontal tranches (`max_n = [1000; 4]`, `min_n = [900, 650, 400, 150]`):
    //    - Decomposes into 3 Bermudan slices + 1 final European vanilla slice!
    //    - Holder (`Long`) value >= max-notional AND min-notional vanilla swaps!
    //    - `FlexiSwapSwaptionReplicationEngine` matches `LgmFlexiSwapConvolutionEngine`!
    let max_n = [1_000.0, 1_000.0, 1_000.0, 1_000.0];
    let min_n = [900.0, 650.0, 400.0, 150.0];
    for side in [SwapType::Payer, SwapType::Receiver] {
        for fixed_k in [0.025, 0.035, 0.045] {
            let flexi = DatedFlexiSwap::from_schedules(
                &fix_sched,
                &flt_sched,
                Arc::clone(&idx_6m),
                ql_rates::FlexiSwapScheduleTerms {
                    side,
                    option_position: FlexiOptionPosition::Long,
                    fixed_rates: std::slice::from_ref(&fixed_k),
                    fixed_clock: &dc,
                    fixed_payment: pay,
                    gearings: &[1.0],
                    spreads: &[0.001],
                    float_clock: &dc,
                    float_payment: pay,
                    coupon_convention: IborCouponConvention::default(),
                    min_notionals: &min_n,
                    max_notionals: &max_n,
                    can_prepay: None,
                },
            )
            .unwrap();

            let v_upper = flexi
                .upper_bound_vanilla_npv(&mkt, &curve_disc, &dc, dates)
                .unwrap();
            let v_lower = flexi
                .lower_bound_vanilla_npv(&mkt, &curve_disc, &dc, dates)
                .unwrap();
            let v_conv = conv_engine
                .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            let v_repl_analytic = repl_engine
                .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            let v_repl_grid = repl_engine
                .with_analytic_european_slices(false)
                .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                .unwrap();

            assert_eq!(v_repl_analytic.slices.len(), 4);
            assert!(!v_repl_analytic.slices[0].is_european_vanilla);
            assert!(v_repl_analytic.slices[3].is_european_vanilla);

            assert!(
                v_conv.npv >= v_upper - 1e-11 && v_conv.npv >= v_lower - 1e-11,
                "Long FlexiSwap NPV ({}) must dominate upper ({}) and lower ({}) vanilla bounds",
                v_conv.npv,
                v_upper,
                v_lower
            );
            // Grid-consistent slice replication matches backward DP convolution to ~1e-5 on 1,000 notional
            // (< 1.5e-8 relative), while analytic Jamshidian European slice + Bermudan slice replication
            // matches to O(h^2) kink quadrature (~1e-4 on 1,000 notional) and tightens 4x on a 2x finer grid:
            near(v_conv.npv, v_repl_grid.npv, 1.2e-4);
            near(v_conv.npv, v_repl_analytic.npv, 1e-3);
            if side == SwapType::Payer && (fixed_k - 0.035).abs() < 1e-12 {
                let fine = GsrSwaptionGrid::new(128, 7.5);
                let vc_fine = LgmFlexiSwapConvolutionEngine::new(fine)
                    .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                    .unwrap()
                    .npv;
                let vr_fine_grid = FlexiSwapSwaptionReplicationEngine::new(fine)
                    .with_analytic_european_slices(false)
                    .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                    .unwrap()
                    .npv;
                let vr_fine_analytic = FlexiSwapSwaptionReplicationEngine::new(fine)
                    .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                    .unwrap()
                    .npv;
                near(vc_fine, vr_fine_grid, 3e-5);
                near(vc_fine, vr_fine_analytic, 6e-4);
                assert!((vc_fine - vr_fine_grid).abs() < (v_conv.npv - v_repl_grid.npv).abs());
            }

            // Counterparty (`Short`) mirror symmetry: `Short(side) == -Long(opposite_side)`
            // and `Short` convolution matches `Short` swaption replication!
            let opp_side = match side {
                SwapType::Payer => SwapType::Receiver,
                SwapType::Receiver => SwapType::Payer,
            };
            let flexi_opp_long = DatedFlexiSwap::from_schedules(
                &fix_sched,
                &flt_sched,
                Arc::clone(&idx_6m),
                ql_rates::FlexiSwapScheduleTerms {
                    side: opp_side,
                    option_position: FlexiOptionPosition::Long,
                    fixed_rates: std::slice::from_ref(&fixed_k),
                    fixed_clock: &dc,
                    fixed_payment: pay,
                    gearings: &[1.0],
                    spreads: &[0.001],
                    float_clock: &dc,
                    float_payment: pay,
                    coupon_convention: IborCouponConvention::default(),
                    min_notionals: &min_n,
                    max_notionals: &max_n,
                    can_prepay: None,
                },
            )
            .unwrap();
            let v_opp_long = conv_engine
                .price(&flexi_opp_long, &gsr, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            let flexi_short = flexi
                .clone()
                .with_option_position(FlexiOptionPosition::Short);
            let v_short = conv_engine
                .price(&flexi_short, &gsr, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            let v_short_repl = repl_engine
                .with_analytic_european_slices(false)
                .price(&flexi_short, &gsr, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            near(v_short.npv + v_opp_long.npv, 0.0, 1e-11);
            near(v_short.npv, v_short_repl.npv, 1.2e-4);
            assert!(v_short.npv <= v_upper + 1e-11 && v_short.npv <= v_lower + 1e-11);
        }
    }
}

#[test]
fn balance_guaranteed_swap_amortizing_collapse_cpr_monotonicity_and_smooth_ad() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = null_cal();
    let idx_6m = ibor_6m();
    let dates = SwapValuationDates::at(as_of);

    let sched = ScheduleBuilder::new(ymd(2025, 7, 15), ymd(2028, 7, 15), Period::Months(6), cal)
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let n_per = sched.dates().len() - 1;
    assert_eq!(n_per, 6);

    let curve = Curve::flat(as_of, 0.030);
    let fix = IndexFixings::empty(&idx_6m);
    let mkt = IndexMarket {
        as_of,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let gsr = DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.011, 10.0).unwrap();
    let engine = LgmBgsEngine::default();

    // 1) When N_i^{min} == N_i^{max}, `DatedBalanceGuaranteedSwap` matches vanilla amortizing swap NPV to < 1e-12!
    let locked_band = [1_000.0, 920.0, 840.0, 760.0, 680.0, 600.0];
    let prepay_base = BgsPrepaymentModel::new(0.045, 0.04, 0.25, 40.0).unwrap();
    let bgs_locked = DatedBalanceGuaranteedSwap::from_schedule(
        &sched,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        0.042,
        &dc,
        1_000.0,
        vec![0.05; n_per],
        &locked_band,
        &locked_band,
        prepayment_clone(prepay_base),
    )
    .unwrap();

    let flexi_ref = DatedFlexiSwap::from_schedule(
        &sched,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        0.042,
        &dc,
        &locked_band,
        &locked_band,
    )
    .unwrap();
    let vanilla_amort_npv = flexi_ref
        .upper_bound_vanilla_npv(&mkt, &curve, &dc, dates)
        .unwrap();
    let bgs_locked_val = bgs_locked
        .price(&engine, &gsr, &mkt, &curve, &dc, dates)
        .unwrap();
    near(bgs_locked_val.npv, vanilla_amort_npv, 1e-12);

    // 2) CPR speed monotonicity on an ITM Receiver BGS (fixed rate 4.5% > 3.0% market rate):
    //    Higher `base_cpr` or `max_cpr` prepays pool faster, monotonically reducing ITM Receiver NPV!
    let min_band = [100.0; 6];
    let max_band = [1_000.0; 6];
    let mut prev_npv = f64::INFINITY;
    for (base_cpr, max_cpr) in [(0.01, 0.08), (0.04, 0.16), (0.08, 0.28), (0.15, 0.45)] {
        let pm = BgsPrepaymentModel::new(0.045, base_cpr, max_cpr, 35.0).unwrap();
        let bgs = DatedBalanceGuaranteedSwap::from_schedule(
            &sched,
            SwapType::Receiver,
            Arc::clone(&idx_6m),
            0.045,
            &dc,
            1_000.0,
            vec![0.03; n_per],
            &min_band,
            &max_band,
            pm,
        )
        .unwrap();
        let val = bgs.price(&engine, &gsr, &mkt, &curve, &dc, dates).unwrap();
        assert!(
            val.npv < prev_npv,
            "ITM Receiver BGS NPV must decrease as CPR speed rises: {} vs {}",
            val.npv,
            prev_npv
        );
        prev_npv = val.npv;
    }

    // 3) Negative convexity wrt volatility when `incentive_slope > 0` on Receiver BGS:
    //    When rates drop, receiver swap is ITM AND prepayments surge (`SMM` increases), eroding value!
    let pm_inc = BgsPrepaymentModel::new(0.035, 0.02, 0.35, 60.0).unwrap();
    let bgs_inc = DatedBalanceGuaranteedSwap::from_schedule(
        &sched,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        0.035,
        &dc,
        1_000.0,
        vec![0.02; n_per],
        &[50.0; 6],
        &[1_000.0; 6],
        pm_inc,
    )
    .unwrap();
    let gsr_low_vol = DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.001, 10.0).unwrap();
    let gsr_high_vol = DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.018, 10.0).unwrap();
    let v_low = bgs_inc
        .price(&engine, &gsr_low_vol, &mkt, &curve, &dc, dates)
        .unwrap()
        .npv;
    let v_high = bgs_inc
        .price(&engine, &gsr_high_vol, &mkt, &curve, &dc, dates)
        .unwrap()
        .npv;
    assert!(
        v_high < v_low,
        "Prepayment incentive creates negative vega/convexity for Receiver BGS: v_high={v_high} vs v_low={v_low}"
    );

    // 4) Exact C^infinity AD (`Dual`, `Dual2`, and `TapeVar` + `tape.clear()`) wrt:
    //    p = [r_curve, gsr_sigma, fixed_rate, base_cpr, max_cpr, incentive_slope] vs central FD!
    let eval_bgs = |p: [Dual2<6>; 6]| -> Dual2<6> {
        let c = Curve::flat(as_of, p[0]);
        let f_empty = IndexFixings::empty(&idx_6m);
        let m = IndexMarket {
            as_of,
            history: &f_empty,
            policy: FixingPolicy::default(),
            forward: &c,
            curve_clock: &dc,
        };
        let g = DatedGsrModel::constant(as_of, dc.clone(), Dual2::from_value(0.03), p[1], 10.0)
            .unwrap();
        let pm = BgsPrepaymentModel::new(Dual2::from_value(0.036), p[3], p[4], p[5]).unwrap();
        let lo: Vec<Dual2<6>> = vec![Dual2::from_value(150.0); n_per];
        let hi: Vec<Dual2<6>> = vec![Dual2::from_value(1_000.0); n_per];
        let bgs = DatedBalanceGuaranteedSwap::from_schedule(
            &sched,
            SwapType::Receiver,
            Arc::clone(&idx_6m),
            p[2],
            &dc,
            Dual2::from_value(950.0),
            vec![Dual2::from_value(0.03); n_per],
            &lo,
            &hi,
            pm,
        )
        .unwrap();
        bgs.price(&engine, &g, &m, &c, &dc, dates).unwrap().npv
    };

    let p0 = [0.031, 0.011, 0.038, 0.03, 0.24, 35.0];
    let steps = [1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-3];
    let d2_out = eval_bgs(core::array::from_fn(|i| Dual2::variable(p0[i], i)));

    // Also check `Dual<6>` matches `Dual2<6>` and central FD:
    let eval_bgs_d1 = |p: [Dual<6>; 6]| -> Dual<6> {
        let c = Curve::flat(as_of, p[0]);
        let f_empty = IndexFixings::empty(&idx_6m);
        let m = IndexMarket {
            as_of,
            history: &f_empty,
            policy: FixingPolicy::default(),
            forward: &c,
            curve_clock: &dc,
        };
        let g =
            DatedGsrModel::constant(as_of, dc.clone(), Dual::from_value(0.03), p[1], 10.0).unwrap();
        let pm = BgsPrepaymentModel::new(Dual::from_value(0.036), p[3], p[4], p[5]).unwrap();
        let lo: Vec<Dual<6>> = vec![Dual::from_value(150.0); n_per];
        let hi: Vec<Dual<6>> = vec![Dual::from_value(1_000.0); n_per];
        let bgs = DatedBalanceGuaranteedSwap::from_schedule(
            &sched,
            SwapType::Receiver,
            Arc::clone(&idx_6m),
            p[2],
            &dc,
            Dual::from_value(950.0),
            vec![Dual::from_value(0.03); n_per],
            &lo,
            &hi,
            pm,
        )
        .unwrap();
        bgs.price(&engine, &g, &m, &c, &dc, dates).unwrap().npv
    };
    let d1_out = eval_bgs_d1(core::array::from_fn(|i| Dual::variable(p0[i], i)));
    near(d1_out.val, d2_out.val, 1e-12);

    for i in 0..6 {
        let h = steps[i];
        let mut xp = p0;
        let mut xm = p0;
        xp[i] += h;
        xm[i] -= h;
        let fp = eval_bgs(xp.map(Dual2::from_value)).val;
        let fm = eval_bgs(xm.map(Dual2::from_value)).val;
        let fd1 = (fp - fm) / (2.0 * h);
        let fd2 = (fp - 2.0 * d2_out.val + fm) / (h * h);
        near(
            d1_out.d[i],
            d2_out.d1[i],
            1e-10 * d1_out.d[i].abs().max(1.0),
        );
        near(d1_out.d[i], fd1, 1e-6 * fd1.abs().max(1.0));
        near(d2_out.d2[i][i], fd2, 2e-4 * fd2.abs().max(1.0));
    }

    // `TapeVar` reverse-mode gradient + `tape.clear()`:
    let guard = TapeScope::guard();
    let tv_p: [ql_ad::TapeVar; 6] =
        core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(p0[i])));
    let c_tv = Curve::flat(as_of, tv_p[0]);
    let f_empty = IndexFixings::empty(&idx_6m);
    let m_tv = IndexMarket {
        as_of,
        history: &f_empty,
        policy: FixingPolicy::default(),
        forward: &c_tv,
        curve_clock: &dc,
    };
    let g_tv =
        DatedGsrModel::constant(as_of, dc.clone(), Real::from_f64(0.03), tv_p[1], 10.0).unwrap();
    let pm_tv = BgsPrepaymentModel::new(Real::from_f64(0.036), tv_p[3], tv_p[4], tv_p[5]).unwrap();
    let lo_tv = vec![Real::from_f64(150.0); n_per];
    let hi_tv = vec![Real::from_f64(1_000.0); n_per];
    let bgs_tv = DatedBalanceGuaranteedSwap::from_schedule(
        &sched,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        tv_p[2],
        &dc,
        Real::from_f64(950.0),
        vec![Real::from_f64(0.03); n_per],
        &lo_tv,
        &hi_tv,
        pm_tv,
    )
    .unwrap();
    let out_tv = bgs_tv
        .price(&engine, &g_tv, &m_tv, &c_tv, &dc, dates)
        .unwrap()
        .npv;
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj = tape.gradient_from(out_tv);
    near(out_tv.val(), d2_out.val, 1e-12);
    for i in 0..6 {
        near(
            adj.gradient(tv_p[i]),
            d1_out.d[i],
            1e-10 * d1_out.d[i].abs().max(1.0),
        );
    }
    tape.clear();
}

fn prepayment_clone<T: Real>(p: BgsPrepaymentModel<T>) -> BgsPrepaymentModel<T> {
    p
}

#[test]
fn overnight_rfr_timing_convexity_compounded_and_arithmetic_vs_exact_gaussian_oracle() {
    use ql_math::probabilist_gauss_hermite;
    use ql_math::quadrature::gauss_legendre;

    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = Curve::new(as_of, 0.032, 0.004);
    let rfr = overnight_rfr();
    let fix_rfr = IndexFixings::empty(&rfr);
    let mkt_rfr = IndexMarket {
        as_of,
        history: &fix_rfr,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    // Sub-period dates with delayed payment: t_s ~ 0.5, t_e ~ 0.75, T_pay ~ 1.25.
    let s = ymd(2025, 7, 17);
    let e = ymd(2025, 10, 16);
    let pay = ymd(2026, 4, 17);
    let t_s = dc.year_fraction(as_of, s, None, None);
    let t_e = dc.year_fraction(as_of, e, None, None);
    let t_pay = dc.year_fraction(as_of, pay, None, None);

    // Test single-piece GSR (k=0.04, sigma=0.012), Ho-Lee (k=0.0), and piecewise GSR stepping inside (t_s, t_e).
    let models = [
        DatedGsrModel::constant(as_of, dc.clone(), 0.04, 0.012, 3.0).unwrap(),
        DatedGsrModel::constant(as_of, dc.clone(), 0.0, 0.012, 3.0).unwrap(),
        DatedGsrModel::new(
            as_of,
            dc.clone(),
            vec![ymd(2025, 9, 1)],
            vec![0.010, 0.015],
            vec![0.03, 0.05],
            3.0,
        )
        .unwrap(),
    ];

    let gh = probabilist_gauss_hermite(24).unwrap();
    let gl = gauss_legendre(32);

    for gsr in &models {
        let timing = SubPeriodsTiming::Gsr(gsr.clone());

        // 1) Compounded RFR sub-period with sub_period_dc (Act360) != index dc (Act365Fixed)
        //    to verify BOTH exact single-counted c_ov AND `coupon.compounding_fraction()`.
        let cpn_comp = DatedSubPeriodsCoupon::resolve(
            Arc::clone(&rfr),
            s,
            e,
            pay,
            100_000.0,
            1.0,
            0.0,
            SubPeriodsRateMode::Compounded,
            SubPeriodsSpreadMode::ExcludeSpread,
            DatedSubPeriodsCouponConfig {
                sub_tenor: Some(Period::Months(3)),
                convention: BusinessDayConvention::Unadjusted,
                sub_period_dc: Some(DayCounter::Act360),
                overnight_convention: OvernightConvention {
                    averaging: OvernightAveraging::Compounded,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let val_comp = cpn_comp.value_with_timing(&mkt_rfr, Some(&timing)).unwrap();
        let r_raw = val_comp.sub_period_rates[0];
        let r_adj = val_comp.adjusted_sub_period_rates[0];

        // Independent 1D Gauss-Hermite verification of
        // E^{Q^{t_s}}[exp(-G(t_e, T_pay) * x_{t_e} - 0.5 * G(t_e, T_pay)^2 * y(t_e))]
        // where under hybrid (Q^{t_s} on [0, t_s], Q on [t_s, t_e]),
        // x_{t_e} ~ N(mu_xe, y(t_e)) with mu_xe = int_{t_s}^{t_e} A(u, t_e) y(u) du.
        let integrate_gl = |a: f64, b: f64, f: &dyn Fn(f64) -> f64| -> f64 {
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let mut sum = 0.0;
            for (&xi, &wi) in gl.nodes().iter().zip(gl.weights()) {
                sum += wi * f(mid + half * xi);
            }
            sum * half
        };
        let mut cuts = vec![t_s];
        for &tau in gsr.step_times() {
            if tau > t_s && tau < t_e {
                cuts.push(tau);
            }
        }
        cuts.push(t_e);
        let mu_xe: f64 = cuts
            .windows(2)
            .map(|w| {
                integrate_gl(w[0], w[1], &|u| {
                    gsr.mean_reversion_decay(u, t_e) * gsr.state_variance(u)
                })
            })
            .sum();
        let y_e = gsr.state_variance(t_e);
        let g_delay = gsr.g_factor(t_e, t_pay);
        let mut gh_factor = 0.0;
        for (&z, &wt) in gh.nodes().iter().zip(gh.weights()) {
            let x_e = mu_xe + y_e.sqrt() * z;
            gh_factor += wt * (-g_delay * x_e - 0.5 * g_delay * g_delay * y_e).exp();
        }
        // Index dc is Act365Fixed so compounding_fraction == dc.year_fraction(s, e) != Act360.
        let tau_comp = dc.year_fraction(s, e, None, None);
        let expected_comp_adj = r_raw + (r_raw + 1.0 / tau_comp) * (gh_factor - 1.0);
        near(r_adj, expected_comp_adj, 1e-13);

        // 2) Arithmetic RFR sub-period: verify BOTH T_pay > t_e AND T_pay == t_e
        //    against independent Gauss-Legendre integration of `gsr_pay.expectation_forward(0, 0, u)`.
        for (pay_d, t_p) in [(pay, t_pay), (e, t_e)] {
            let cpn_arith = DatedSubPeriodsCoupon::resolve(
                Arc::clone(&rfr),
                s,
                e,
                pay_d,
                100_000.0,
                1.0,
                0.0,
                SubPeriodsRateMode::Averaged,
                SubPeriodsSpreadMode::ExcludeSpread,
                DatedSubPeriodsCouponConfig {
                    sub_tenor: Some(Period::Months(3)),
                    convention: BusinessDayConvention::Unadjusted,
                    overnight_convention: OvernightConvention {
                        averaging: OvernightAveraging::Arithmetic,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let val_arith = cpn_arith
                .value_with_timing(&mkt_rfr, Some(&timing))
                .unwrap();
            let shift_got = val_arith.adjusted_sub_period_rates[0] - val_arith.sub_period_rates[0];
            let gsr_pay = if t_p >= gsr.step_times().last().copied().unwrap_or(0.0) {
                Some(gsr.with_forward_measure_time(t_p).unwrap())
            } else {
                None
            };
            let shift_oracle: f64 = cuts
                .windows(2)
                .map(|w| {
                    integrate_gl(w[0], w[1], &|u| match &gsr_pay {
                        Some(gp) => gp.expectation_forward(0.0, 0.0, u),
                        None => -gsr.g_factor(u, t_p) * gsr.state_variance(u),
                    })
                })
                .sum::<f64>()
                / cpn_arith.sub_periods()[0].accrual_fraction;
            assert!(
                shift_got < 0.0,
                "arithmetic RFR convexity must be strictly negative"
            );
            near(shift_got, shift_oracle, 1e-13);
        }
    }

    // 3) Exact closed-form Ho-Lee (k = 0) check for Arithmetic RFR:
    //    -(sigma^2 / delta) * [0.5 * T_pay * (t_e^2 - t_s^2) - (t_e^3 - t_s^3) / 3]
    let sig = 0.012;
    let gsr_hl = SubPeriodsTiming::Gsr(models[1].clone());
    let cpn_hl = DatedSubPeriodsCoupon::resolve(
        Arc::clone(&rfr),
        s,
        e,
        pay,
        100_000.0,
        1.0,
        0.0,
        SubPeriodsRateMode::Averaged,
        SubPeriodsSpreadMode::ExcludeSpread,
        DatedSubPeriodsCouponConfig {
            sub_tenor: Some(Period::Months(3)),
            convention: BusinessDayConvention::Unadjusted,
            overnight_convention: OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let v_hl = cpn_hl.value_with_timing(&mkt_rfr, Some(&gsr_hl)).unwrap();
    let delta = cpn_hl.sub_periods()[0].accrual_fraction;
    let exact_hl_shift = -(sig * sig / delta)
        * (0.5 * t_pay * (t_e * t_e - t_s * t_s) - (t_e.powi(3) - t_s.powi(3)) / 3.0);
    near(
        v_hl.adjusted_sub_period_rates[0] - v_hl.sub_period_rates[0],
        exact_hl_shift,
        1e-15,
    );
}

#[test]
fn sub_periods_swap_fair_rate_and_fair_spread_rollback_on_err() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = null_cal();
    let idx_3m = ibor_3m();
    let sched = ScheduleBuilder::new(as_of, ymd(2026, 1, 15), Period::Years(1), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();

    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.variable(0.032));
    let k_tv = TapeScope::with_active(|t| t.variable(0.035));
    let survivor = r_tv * r_tv + k_tv * 2.0;
    TapeScope::set_mark();

    let cf = Curve::flat(as_of, r_tv);
    let cd = Curve::flat(as_of, r_tv);
    let fix = IndexFixings::empty(&idx_3m);
    let mkt = IndexMarket {
        as_of,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &cf,
        curve_clock: &dc,
    };

    // Case 1: Fixed leg pays on 2026-01-15, floating leg pays 5 days later on 2026-01-20.
    // Settling on 2026-01-16 makes fixed_annuity == 0 (fair_fixed_rate == None) while floating leg
    // is still entitled and records active TapeVar ops inside `price`.
    let swap_no_fixed = DatedSubPeriodsSwap::from_schedules(
        &sched,
        &sched,
        Arc::clone(&idx_3m),
        DatedSubPeriodsSwapTerms {
            side: SwapType::Payer,
            notional: 100_000.0,
            fixed_rate: k_tv,
            fixed_tenor: Period::Years(1),
            fixed_clock: dc.clone(),
            fixed_payment: SwapPayment {
                calendar: &cal,
                convention: BusinessDayConvention::Unadjusted,
                lag_business_days: 0,
            },
            gearing: Real::one(),
            spread: Real::zero(),
            float_payment: SwapPayment {
                calendar: &cal,
                convention: BusinessDayConvention::Unadjusted,
                lag_business_days: 5,
            },
            rate_mode: SubPeriodsRateMode::Compounded,
            spread_mode: SubPeriodsSpreadMode::ExcludeSpread,
            coupon_config: DatedSubPeriodsCouponConfig {
                convention: BusinessDayConvention::Unadjusted,
                ..Default::default()
            },
        },
    )
    .unwrap();
    let dates_after_fix = SwapValuationDates {
        npv_date: as_of,
        settlement: ymd(2026, 1, 16),
        include_settlement_payments: false,
    };
    let snap1 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(
        swap_no_fixed.fair_fixed_rate(&mkt, &cd, &dc, dates_after_fix, None),
        Err(SubPeriodsError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap1);

    // Case 2: Floating leg pays on 2026-01-15, fixed leg pays 5 days later on 2026-01-20.
    // Settling on 2026-01-16 makes floating_annuity == 0 (fair_spread == None) while fixed leg
    // is still entitled and records active TapeVar ops inside `price`.
    let swap_no_float = DatedSubPeriodsSwap::from_schedules(
        &sched,
        &sched,
        Arc::clone(&idx_3m),
        DatedSubPeriodsSwapTerms {
            side: SwapType::Payer,
            notional: 100_000.0,
            fixed_rate: k_tv,
            fixed_tenor: Period::Years(1),
            fixed_clock: dc.clone(),
            fixed_payment: SwapPayment {
                calendar: &cal,
                convention: BusinessDayConvention::Unadjusted,
                lag_business_days: 5,
            },
            gearing: Real::one(),
            spread: Real::zero(),
            float_payment: SwapPayment {
                calendar: &cal,
                convention: BusinessDayConvention::Unadjusted,
                lag_business_days: 0,
            },
            rate_mode: SubPeriodsRateMode::Compounded,
            spread_mode: SubPeriodsSpreadMode::ExcludeSpread,
            coupon_config: DatedSubPeriodsCouponConfig {
                convention: BusinessDayConvention::Unadjusted,
                ..Default::default()
            },
        },
    )
    .unwrap();
    let snap2 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(
        swap_no_float.fair_spread(&mkt, &cd, &dc, dates_after_fix, None),
        Err(SubPeriodsError::NoParSpread)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);

    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj = tape.gradient_from(survivor);
    near(adj.gradient(r_tv), 2.0 * 0.032, 1e-15);
    near(adj.gradient(k_tv), 2.0, 1e-15);
    tape.clear();
}

#[test]
fn flexi_swap_non_separable_can_prepay_replication_and_forward_measure_rebind() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = null_cal();
    let idx_6m = ibor_6m();
    let curve_fwd = Curve::new(as_of, 0.030, 0.008);
    let curve_disc = Curve::flat(as_of, 0.028);
    let fix = IndexFixings::empty(&idx_6m);
    let mkt = IndexMarket {
        as_of,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve_fwd,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates::at(as_of);

    let fix_sched = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2029, 7, 15),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let flt_sched = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2029, 7, 15),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };

    let grid = GsrSwaptionGrid::new(64, 7.0);
    let conv_engine = LgmFlexiSwapConvolutionEngine::new(grid);
    let repl_engine = FlexiSwapSwaptionReplicationEngine::new(grid);
    let gsr = DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.014, 10.0).unwrap();
    let gsr_det = DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.0, 10.0).unwrap();

    // 1) Non-separable schedule where prepayment rights occur mid-schedule:
    //    `max_n = [958.1, 868.1, 772.8, 477.1], min_n = [523.2, 315.6, 69.6, 15.3],
    //     can_prepay = [false, false, true, false]`
    //    plus mixed coupled+separable schedules.
    let schedules = [
        (
            [958.1, 868.1, 772.8, 477.1],
            [523.2, 315.6, 69.6, 15.3],
            [false, false, true, false],
        ),
        (
            [1_000.0, 900.0, 700.0, 400.0],
            [500.0, 300.0, 200.0, 100.0],
            [false, true, false, true],
        ),
        (
            [1_000.0, 900.0, 700.0, 400.0],
            [800.0, 500.0, 200.0, 100.0],
            [true, true, false, false],
        ),
    ];

    for (max_n, min_n, can_prepay) in schedules {
        for side in [SwapType::Payer, SwapType::Receiver] {
            for pos in [FlexiOptionPosition::Long, FlexiOptionPosition::Short] {
                let flexi = DatedFlexiSwap::from_schedules(
                    &fix_sched,
                    &flt_sched,
                    Arc::clone(&idx_6m),
                    ql_rates::FlexiSwapScheduleTerms {
                        side,
                        option_position: pos,
                        fixed_rates: &[0.044],
                        fixed_clock: &dc,
                        fixed_payment: pay,
                        gearings: &[1.0],
                        spreads: &[0.0],
                        float_clock: &dc,
                        float_payment: pay,
                        coupon_convention: IborCouponConvention::default(),
                        min_notionals: &min_n,
                        max_notionals: &max_n,
                        can_prepay: Some(&can_prepay),
                    },
                )
                .unwrap();

                // Deterministic: exact match to < 1e-11
                let vc_det = conv_engine
                    .price(&flexi, &gsr_det, &mkt, &curve_disc, &dc, dates)
                    .unwrap();
                let vr_det = repl_engine
                    .price(&flexi, &gsr_det, &mkt, &curve_disc, &dc, dates)
                    .unwrap();
                near(vr_det.npv, vc_det.npv, 1e-11);

                // Stochastic: grid-consistent replication matches convolution tightly!
                let vc = conv_engine
                    .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                    .unwrap();
                let vr_grid = repl_engine
                    .with_analytic_european_slices(false)
                    .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                    .unwrap();
                let vr_ana = repl_engine
                    .price(&flexi, &gsr, &mkt, &curve_disc, &dc, dates)
                    .unwrap();
                near(vr_grid.npv, vc.npv, 2e-4);
                near(vr_ana.npv, vc.npv, 1e-3);
            }
        }
    }

    // 2) Forward-measure time rebind test: `forward_measure_time = 0.5` on a 5Y FlexiSwap & BGS
    //    must agree with `forward_measure_time = 10.0` across all 3 engines (both stochastic and sigma = 0)!
    let sched_5y = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2030, 7, 15),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let flt_5y = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2030, 7, 15),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();

    let flexi_5y = DatedFlexiSwap::from_schedules(
        &sched_5y,
        &flt_5y,
        Arc::clone(&idx_6m),
        ql_rates::FlexiSwapScheduleTerms {
            side: SwapType::Payer,
            option_position: FlexiOptionPosition::Long,
            fixed_rates: &[0.036],
            fixed_clock: &dc,
            fixed_payment: pay,
            gearings: &[1.0],
            spreads: &[0.0],
            float_clock: &dc,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
            min_notionals: &[800.0, 600.0, 400.0, 200.0, 100.0],
            max_notionals: &[1_000.0; 5],
            can_prepay: None,
        },
    )
    .unwrap();
    let bgs_5y = DatedBalanceGuaranteedSwap::from_schedule(
        &sched_5y,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        0.038,
        &dc,
        1_000.0,
        vec![0.04; 5],
        &[150.0; 5],
        &[1_000.0; 5],
        BgsPrepaymentModel::new(0.040, 0.03, 0.25, 40.0).unwrap(),
    )
    .unwrap();
    let bgs_engine = LgmBgsEngine::default();

    for sigma in [0.012, 0.0] {
        let gsr_short_tstar = DatedGsrModel::constant(as_of, dc.clone(), 0.03, sigma, 0.5).unwrap();
        let gsr_long_tstar = DatedGsrModel::constant(as_of, dc.clone(), 0.03, sigma, 10.0).unwrap();

        let c_short = conv_engine
            .price(&flexi_5y, &gsr_short_tstar, &mkt, &curve_disc, &dc, dates)
            .unwrap();
        let c_long = conv_engine
            .price(&flexi_5y, &gsr_long_tstar, &mkt, &curve_disc, &dc, dates)
            .unwrap();
        let r_short = repl_engine
            .price(&flexi_5y, &gsr_short_tstar, &mkt, &curve_disc, &dc, dates)
            .unwrap();
        let r_long = repl_engine
            .price(&flexi_5y, &gsr_long_tstar, &mkt, &curve_disc, &dc, dates)
            .unwrap();
        let b_short = bgs_5y
            .price(&bgs_engine, &gsr_short_tstar, &mkt, &curve_disc, &dc, dates)
            .unwrap();
        let b_long = bgs_5y
            .price(&bgs_engine, &gsr_long_tstar, &mkt, &curve_disc, &dc, dates)
            .unwrap();

        if sigma == 0.0 {
            near(c_short.npv, c_long.npv, 1e-12);
            near(r_short.npv, r_long.npv, 1e-12);
            near(b_short.npv, b_long.npv, 1e-12);
            // P(0,T*) is subnormal. The contract still has five annual
            // payments and the normalization should cancel before division.
            let far = gsr_long_tstar.with_forward_measure_time(26_000.).unwrap();
            let c_far = conv_engine
                .price(&flexi_5y, &far, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            let r_far = repl_engine
                .price(&flexi_5y, &far, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            near(c_far.npv, c_long.npv, 1e-12);
            near(r_far.npv, r_long.npv, 1e-12);
        } else {
            // Smooth BGS has no exercise kink, matching across forward measures to < 1e-5;
            // FlexiSwap Bermudan kink discretization shrinks O(h^2) (~4x) on a 2x finer grid.
            near(b_short.npv, b_long.npv, 2e-5);
            near(c_short.npv, c_long.npv, 4e-3);
            near(r_short.npv, r_long.npv, 4e-3);
            let conv128 = LgmFlexiSwapConvolutionEngine::new(GsrSwaptionGrid::new(128, 7.5));
            let c_short128 = conv128
                .price(&flexi_5y, &gsr_short_tstar, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            let c_long128 = conv128
                .price(&flexi_5y, &gsr_long_tstar, &mkt, &curve_disc, &dc, dates)
                .unwrap();
            near(c_short128.npv, c_long128.npv, 1e-3);
            assert!(
                (c_short128.npv - c_long128.npv).abs() * 3.0 < (c_short.npv - c_long.npv).abs()
            );
        }
    }
}

#[test]
fn flexi_ad_distinct_notional_knots_and_bgs_seasoned_and_zero_vol_guard() {
    let as_of = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = null_cal();
    let idx_6m = ibor_6m();
    let dates = SwapValuationDates::at(as_of);

    // 1) AD-distinct equal-primal knots: `max_notionals = [Dual::variable(1000.0, 0), Dual::variable(1000.0, 1)]`
    let sched_2p = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2026, 7, 15),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let conv_engine = LgmFlexiSwapConvolutionEngine::new(GsrSwaptionGrid::new(48, 6.5));
    let repl_engine = FlexiSwapSwaptionReplicationEngine::new(GsrSwaptionGrid::new(48, 6.5));

    // Deep OTM Payer Long (fixed_rate = 0.005 << 0.032 forward): option is zero, so
    // `d(opt_val)/d(max_n) == [0, 0]` and `d(npv)/d(max_n[i]) == PV(u_i)`!
    let eval_flexi_max_n = |m0: Dual<2>, m1: Dual<2>, fixed_k: f64, sigma: f64| {
        let cf = Curve::flat(as_of, Dual::from_value(0.032));
        let cd = Curve::flat(as_of, Dual::from_value(0.030));
        let fix = IndexFixings::empty(&idx_6m);
        let mkt = IndexMarket {
            as_of,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &cf,
            curve_clock: &dc,
        };
        let gsr = DatedGsrModel::constant(
            as_of,
            dc.clone(),
            Dual::from_value(0.03),
            Dual::from_value(sigma),
            5.0,
        )
        .unwrap();
        let swap = DatedFlexiSwap::from_schedule(
            &sched_2p,
            SwapType::Payer,
            Arc::clone(&idx_6m),
            Dual::from_value(fixed_k),
            &dc,
            &[Dual::from_value(500.0), Dual::from_value(500.0)],
            &[m0, m1],
        )
        .unwrap();
        (
            conv_engine
                .price(&swap, &gsr, &mkt, &cd, &dc, dates)
                .unwrap(),
            repl_engine
                .with_analytic_european_slices(false)
                .price(&swap, &gsr, &mkt, &cd, &dc, dates)
                .unwrap(),
        )
    };

    for (fixed_k, sigma) in [
        (-0.15, 0.010),
        (0.005, 0.010),
        (0.032, 0.012),
        (0.060, 0.010),
        (0.005, 0.0),
    ] {
        let (vc, vr) = eval_flexi_max_n(
            Dual::variable(1_000.0, 0),
            Dual::variable(1_000.0, 1),
            fixed_k,
            sigma,
        );
        // Feasible one-sided finite differences inside the monotone cone max_n[0] >= max_n[1]:
        let h = 1e-3;
        let (vc_p0, vr_p0) = eval_flexi_max_n(
            Dual::from_value(1_000.0 + h),
            Dual::from_value(1_000.0),
            fixed_k,
            sigma,
        );
        let (vc_m1, vr_m1) = eval_flexi_max_n(
            Dual::from_value(1_000.0),
            Dual::from_value(1_000.0 - h),
            fixed_k,
            sigma,
        );
        let fd_c0 = (vc_p0.npv.val - vc.npv.val) / h;
        let fd_c1 = (vc.npv.val - vc_m1.npv.val) / h;
        let fd_r0 = (vr_p0.npv.val - vr.npv.val) / h;
        let fd_r1 = (vr.npv.val - vr_m1.npv.val) / h;

        near(vc.npv.d[0], fd_c0, 1e-8);
        near(vc.npv.d[1], fd_c1, 1e-8);
        near(vr.npv.d[0], fd_r0, 1e-8);
        near(vr.npv.d[1], fd_r1, 1e-8);
        if fixed_k == -0.15 || sigma == 0.0 {
            near(vc.prepayment_option_value.d[0], 0.0, 1e-12);
            near(vc.prepayment_option_value.d[1], 0.0, 1e-12);
            near(vc.npv.d[0], vc.upper_swap_npv.d[0], 1e-12);
            near(vc.npv.d[1], vc.upper_swap_npv.d[1], 1e-12);
            assert!(
                vc.npv.d[1].abs() > 1e-3,
                "d(npv)/d(max_n[1]) must be nonzero"
            );
        }
    }

    // Also verify `TapeVar` reverse-mode gradient on equal-primal active `max_notionals`
    // matches `Dual<2>` identically!
    {
        let (vc_ref, _) = eval_flexi_max_n(
            Dual::variable(1_000.0, 0),
            Dual::variable(1_000.0, 1),
            0.032,
            0.012,
        );
        let guard = TapeScope::guard();
        let m0_tv = TapeScope::with_active(|t| t.variable(1_000.0));
        let m1_tv = TapeScope::with_active(|t| t.variable(1_000.0));
        let cf_tv = Curve::flat(as_of, Real::from_f64(0.032));
        let cd_tv = Curve::flat(as_of, Real::from_f64(0.030));
        let fix_tv = IndexFixings::empty(&idx_6m);
        let mkt_tv = IndexMarket {
            as_of,
            history: &fix_tv,
            policy: FixingPolicy::default(),
            forward: &cf_tv,
            curve_clock: &dc,
        };
        let gsr_tv = DatedGsrModel::constant(
            as_of,
            dc.clone(),
            Real::from_f64(0.03),
            Real::from_f64(0.012),
            5.0,
        )
        .unwrap();
        let swap_tv = DatedFlexiSwap::from_schedule(
            &sched_2p,
            SwapType::Payer,
            Arc::clone(&idx_6m),
            Real::from_f64(0.032),
            &dc,
            &[Real::from_f64(500.0), Real::from_f64(500.0)],
            &[m0_tv, m1_tv],
        )
        .unwrap();
        let res_tv = conv_engine
            .price(&swap_tv, &gsr_tv, &mkt_tv, &cd_tv, &dc, dates)
            .unwrap();
        let mut tape: ArenaTape = guard.stop().unwrap();
        let adj = tape.gradient_from(res_tv.npv);
        near(res_tv.npv.val(), vc_ref.npv.val, 1e-12);
        near(adj.gradient(m0_tv), vc_ref.npv.d[0], 1e-10);
        near(adj.gradient(m1_tv), vc_ref.npv.d[1], 1e-10);
        tape.clear();
    }

    // 2) Zero-vol AD guard in `DatedBalanceGuaranteedSwap::price` rejects `Dual2::variable(0.0, 0)`.
    let bgs_engine = LgmBgsEngine::default();
    let cf_d2 = Curve::flat(as_of, Dual2::<1>::from_value(0.030));
    let fix_empty = IndexFixings::empty(&idx_6m);
    let mkt_d2 = IndexMarket {
        as_of,
        history: &fix_empty,
        policy: FixingPolicy::default(),
        forward: &cf_d2,
        curve_clock: &dc,
    };
    let gsr_zero_ad = DatedGsrModel::constant(
        as_of,
        dc.clone(),
        Dual2::from_value(0.03),
        Dual2::variable(0.0, 0),
        5.0,
    )
    .unwrap();
    let bgs_d2 = DatedBalanceGuaranteedSwap::from_schedule(
        &sched_2p,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        Dual2::from_value(0.038),
        &dc,
        Dual2::from_value(1_000.0),
        vec![Dual2::from_value(0.03); 2],
        &[Dual2::from_value(100.0); 2],
        &[Dual2::from_value(1_000.0); 2],
        BgsPrepaymentModel::new(
            Dual2::from_value(0.040),
            Dual2::from_value(0.03),
            Dual2::from_value(0.25),
            Dual2::from_value(40.0),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        bgs_d2.price(&bgs_engine, &gsr_zero_ad, &mkt_d2, &cf_d2, &dc, dates),
        Err(ql_rates::FlexiBgsError::InvalidGrid)
    ));

    // 3) Seasoned `DatedBalanceGuaranteedSwap::price`:
    //    6-period semi-annual BGS starting 2025-07-15..2028-07-15 valued at:
    //    (a) exact roll date `as_of = 2026-07-15` (Periods 0, 1 strictly past; Period 2 decision == origin)
    //    (b) mid-period `as_of = 2026-04-15` (Period 0 paid, Period 1 accruing with historical fixing)
    //    (c) final period `as_of = 2028-04-15` (all decision dates < origin, Period 5 accruing)
    let sched_full = ScheduleBuilder::new(
        ymd(2025, 7, 15),
        ymd(2028, 7, 15),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let pm = BgsPrepaymentModel::new(0.042, 0.03, 0.25, 35.0).unwrap();
    let cur_balance = 820.0;
    let bgs_full = DatedBalanceGuaranteedSwap::from_schedule(
        &sched_full,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        0.040,
        &dc,
        cur_balance,
        vec![0.04; 6],
        &[100.0; 6],
        &[1_000.0; 6],
        pm,
    )
    .unwrap();

    // (a) Exact roll date 2026-07-15: must match a fresh 4-period BGS starting 2026-07-15 identically!
    let as_of_roll = ymd(2026, 7, 15);
    let curve_roll = Curve::flat(as_of_roll, 0.031);
    let gsr_roll = DatedGsrModel::constant(as_of_roll, dc.clone(), 0.03, 0.011, 5.0).unwrap();
    let fix_roll = IndexFixings::try_new(
        &idx_6m,
        vec![
            (ymd(2025, 7, 15), 0.029),
            (ymd(2026, 1, 15), 0.030),
            (ymd(2026, 7, 15), 0.031),
        ],
    )
    .unwrap();
    let mkt_roll = IndexMarket {
        as_of: as_of_roll,
        history: &fix_roll,
        policy: FixingPolicy::default(),
        forward: &curve_roll,
        curve_clock: &dc,
    };
    let dates_roll = SwapValuationDates::at(as_of_roll);
    let val_seasoned_roll = bgs_full
        .price(
            &bgs_engine,
            &gsr_roll,
            &mkt_roll,
            &curve_roll,
            &dc,
            dates_roll,
        )
        .unwrap();

    let sched_rem4 = ScheduleBuilder::new(
        ymd(2026, 7, 15),
        ymd(2028, 7, 15),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let bgs_rem4 = DatedBalanceGuaranteedSwap::from_schedule(
        &sched_rem4,
        SwapType::Receiver,
        Arc::clone(&idx_6m),
        0.040,
        &dc,
        cur_balance,
        vec![0.04; 4],
        &[100.0; 4],
        &[1_000.0; 4],
        pm,
    )
    .unwrap();
    let val_fresh_rem4 = bgs_rem4
        .price(
            &bgs_engine,
            &gsr_roll,
            &mkt_roll,
            &curve_roll,
            &dc,
            dates_roll,
        )
        .unwrap();
    near(val_seasoned_roll.npv, val_fresh_rem4.npv, 1e-12);

    // (b) Mid-period 2026-04-15: Period 0 paid, Period 1 accruing at `cur_balance`, Periods 2..6 stochastic.
    let as_of_mid = ymd(2026, 4, 15);
    let curve_mid = Curve::flat(as_of_mid, 0.031);
    let gsr_mid = DatedGsrModel::constant(as_of_mid, dc.clone(), 0.03, 0.011, 5.0).unwrap();
    let fix_mid = IndexFixings::try_new(
        &idx_6m,
        vec![(ymd(2025, 7, 15), 0.029), (ymd(2026, 1, 15), 0.030)],
    )
    .unwrap();
    let mkt_mid = IndexMarket {
        as_of: as_of_mid,
        history: &fix_mid,
        policy: FixingPolicy::default(),
        forward: &curve_mid,
        curve_clock: &dc,
    };
    let dates_mid = SwapValuationDates::at(as_of_mid);
    let bgs_exact_clamp = LgmBgsEngine {
        band_smoothing: 0.0,
        ..LgmBgsEngine::default()
    };
    let val_mid = bgs_full
        .price(
            &bgs_exact_clamp,
            &gsr_mid,
            &mkt_mid,
            &curve_mid,
            &dc,
            dates_mid,
        )
        .unwrap();
    let val_mid_smooth = bgs_full
        .price(&bgs_engine, &gsr_mid, &mkt_mid, &curve_mid, &dc, dates_mid)
        .unwrap();
    // Period 1 deterministic coupon PV + fresh forward-starting 4-period BGS from 2026-07-15:
    let disc_mid = CashflowDiscount::new(&curve_mid, &dc, as_of_mid).unwrap();
    let tau_p1 = dc.year_fraction(ymd(2026, 1, 15), ymd(2026, 7, 15), None, None);
    let p1_pv = cur_balance * (0.040 - 0.030) * tau_p1 * disc_mid.at(ymd(2026, 7, 15)).unwrap();
    let val_rem4_mid = bgs_rem4
        .price(
            &bgs_exact_clamp,
            &gsr_mid,
            &mkt_mid,
            &curve_mid,
            &dc,
            dates_mid,
        )
        .unwrap();
    let val_rem4_mid_smooth = bgs_rem4
        .price(&bgs_engine, &gsr_mid, &mkt_mid, &curve_mid, &dc, dates_mid)
        .unwrap();
    near(val_mid.npv, p1_pv + val_rem4_mid.npv, 1e-12);
    near(val_mid_smooth.npv, p1_pv + val_rem4_mid_smooth.npv, 1e-6);

    // (c) Final period 2028-04-15: `first_stoch == n`, returns pure deterministic final coupon PV.
    let as_of_last = ymd(2028, 4, 15);
    let curve_last = Curve::flat(as_of_last, 0.031);
    let gsr_last = DatedGsrModel::constant(as_of_last, dc.clone(), 0.03, 0.011, 5.0).unwrap();
    let fix_last = IndexFixings::try_new(&idx_6m, vec![(ymd(2028, 1, 15), 0.032)]).unwrap();
    let mkt_last = IndexMarket {
        as_of: as_of_last,
        history: &fix_last,
        policy: FixingPolicy::default(),
        forward: &curve_last,
        curve_clock: &dc,
    };
    let val_last = bgs_full
        .price(
            &bgs_exact_clamp,
            &gsr_last,
            &mkt_last,
            &curve_last,
            &dc,
            SwapValuationDates::at(as_of_last),
        )
        .unwrap();
    let disc_last = CashflowDiscount::new(&curve_last, &dc, as_of_last).unwrap();
    let tau_p5 = dc.year_fraction(ymd(2028, 1, 15), ymd(2028, 7, 15), None, None);
    let expected_last =
        cur_balance * (0.040 - 0.032) * tau_p5 * disc_last.at(ymd(2028, 7, 15)).unwrap();
    near(val_last.npv, expected_last, 1e-12);
}

#[test]
fn opposite_subperiod_rates_retain_their_product_and_curvature() {
    type J = Dual2<1>;
    let start = ymd(2025, 7, 1);
    let mid = ymd(2025, 10, 1);
    let end = ymd(2026, 1, 1);
    let index = ibor_3m();
    let r = 1e-16;
    let history = IndexFixings::try_new(&index, vec![(start, r), (mid, -r)]).unwrap();
    let f = Curve::flat(end, J::zero());
    let m = IndexMarket {
        as_of: end,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &DayCounter::Act365Fixed,
    };
    let coupon = DatedSubPeriodsCoupon::resolve(
        index,
        start,
        end,
        end,
        1e30,
        J::new(1., 0),
        J::zero(),
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::IncludeSpread,
        DatedSubPeriodsCouponConfig {
            convention: BusinessDayConvention::Unadjusted,
            ..Default::default()
        },
    )
    .unwrap();
    let v = coupon.value(&m).unwrap();
    let expected = -(r * 92. / 365.).powi(2) * 1e30;
    near(v.amount.val, expected, 1e-18);
    near(v.amount.d1[0], 2. * expected, 2e-18);
    near(v.amount.d2[0][0], 2. * expected, 2e-18);
}

#[test]
fn passive_zero_gearing_in_valued_legs_does_not_require_an_index_fixing() {
    use ql_rates::{DatedSubPeriodsLeg, FlexiSwapPeriod};
    let start = ymd(2025, 7, 1);
    let end = ymd(2026, 1, 1);
    let as_of = ymd(2025, 12, 1);
    let index = ibor_3m();
    let history = IndexFixings::empty(&index);
    let dc = DayCounter::Act365Fixed;
    let f = Curve::flat(as_of, 0.);
    let m = IndexMarket {
        as_of,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let dates = SwapValuationDates::at(as_of);
    let spread = 0.01;
    let delta = 92. / 365.;
    for mode in [
        SubPeriodsSpreadMode::IncludeSpread,
        SubPeriodsSpreadMode::ExcludeSpread,
    ] {
        let c = DatedSubPeriodsCoupon::resolve(
            index.clone(),
            start,
            end,
            end,
            1e6,
            0.,
            spread,
            SubPeriodsRateMode::Compounded,
            mode,
            DatedSubPeriodsCouponConfig {
                convention: BusinessDayConvention::Unadjusted,
                ..Default::default()
            },
        )
        .unwrap();
        // Diagnostic values still require the historical index observations.
        assert!(matches!(c.value(&m), Err(SubPeriodsError::Index(_))));
        let leg = DatedSubPeriodsLeg::new(vec![c]).unwrap();
        let expected = 2. * spread * delta
            + if mode == SubPeriodsSpreadMode::IncludeSpread {
                (spread * delta).powi(2)
            } else {
                0.
            };
        near(
            leg.npv(&m, &f, &dc, dates, None).unwrap(),
            1e6 * expected,
            1e-10,
        );
    }
    // At active zero gearing the fixing still determines the first derivative.
    let active = DatedSubPeriodsCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        1e6,
        Dual::<1>::variable(0., 0),
        Dual::from_value(spread),
        SubPeriodsRateMode::Compounded,
        SubPeriodsSpreadMode::IncludeSpread,
        DatedSubPeriodsCouponConfig {
            convention: BusinessDayConvention::Unadjusted,
            ..Default::default()
        },
    )
    .unwrap();
    let active_leg = DatedSubPeriodsLeg::new(vec![active]).unwrap();
    let active_forward = Curve::flat(as_of, Dual::<1>::zero());
    let active_market = IndexMarket {
        as_of,
        history: &history,
        forward: &active_forward,
        policy: Default::default(),
        curve_clock: &dc,
    };
    assert!(matches!(
        active_leg.npv(&active_market, &active_forward, &dc, dates, None),
        Err(SubPeriodsError::Index(_))
    ));
    let ibor = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let p = FlexiSwapPeriod {
        accrual_start: start,
        accrual_end: end,
        fixed_payment_date: end,
        fixed_accrual_fraction: 2. * delta,
        fixed_rate: 0.,
        floating_coupons: vec![ibor],
        gearing: 0.,
        spread,
        min_notional: 1e6,
        max_notional: 1e6,
        can_prepay: false,
    };
    let swap =
        DatedFlexiSwap::new(SwapType::Payer, FlexiOptionPosition::Long, index, vec![p]).unwrap();
    near(
        swap.upper_bound_vanilla_npv(&m, &f, &dc, dates).unwrap(),
        1e6 * 2. * spread * delta,
        1e-10,
    );
}

#[test]
fn balance_guaranteed_terms_validate_direct_periods_and_public_prepayment_fields() {
    use ql_rates::{FlexiBgsError, FlexiSwapPeriod};
    let index = ibor_6m();
    let start = ymd(2025, 7, 1);
    let end = ymd(2026, 1, 1);
    let c = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        DayCounter::Act365Fixed,
        None,
        Default::default(),
    )
    .unwrap();
    let p = FlexiSwapPeriod {
        accrual_start: start,
        accrual_end: end,
        fixed_payment_date: end,
        fixed_accrual_fraction: c.accrual_fraction(),
        fixed_rate: 0.03,
        floating_coupons: vec![c],
        gearing: 1.,
        spread: 0.,
        min_notional: 0.,
        max_notional: 1e6,
        can_prepay: true,
    };
    let prep = BgsPrepaymentModel::new(0.03, 0.01, 0.1, 10.).unwrap();
    assert!(BgsPrepaymentModel::new(0.03, 0., -1e-15, 10.).is_err());
    let make = |period, model| {
        DatedBalanceGuaranteedSwap::new(
            SwapType::Payer,
            index.clone(),
            1e6,
            vec![0.],
            model,
            vec![period],
        )
    };
    assert!(make(p.clone(), prep).is_ok());
    for bad in [
        FlexiSwapPeriod {
            fixed_accrual_fraction: f64::NAN,
            ..p.clone()
        },
        FlexiSwapPeriod {
            fixed_accrual_fraction: 0.,
            ..p.clone()
        },
        FlexiSwapPeriod {
            fixed_payment_date: start.add_days(-1),
            ..p.clone()
        },
        FlexiSwapPeriod {
            max_notional: -1e-15,
            ..p.clone()
        },
    ] {
        assert!(matches!(make(bad, prep), Err(FlexiBgsError::InvalidTerms)));
    }
    assert!(matches!(
        make(
            p,
            BgsPrepaymentModel {
                max_cpr: 1.,
                ..prep
            }
        ),
        Err(FlexiBgsError::InvalidTerms)
    ));
}

#[test]
fn small_single_period_mortality_is_measured_directly() {
    type J = Dual2<1>;
    let cpr = J::new(1e-18, 0);
    let model = BgsPrepaymentModel::new(J::zero(), cpr, cpr, J::zero()).unwrap();
    let smm = model.smm(J::zero(), 0.25);
    near(smm.val, 0.25e-18, 1e-34);
    near(smm.d1[0], 0.25, 1e-15);
    near(smm.d2[0][0], 0.1875, 1e-15);
}

#[test]
fn nonlinear_subperiod_spread_bracketing_and_cash_units_do_not_limit_the_quote() {
    let at = ymd(2025, 1, 15);
    let end = ymd(2025, 4, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = null_cal();
    let sched = ScheduleBuilder::new(at, end, Period::Months(3), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let index = ibor_3m();
    let history = IndexFixings::try_new(&index, vec![(at, 0.01)]).unwrap();
    let f = Curve::flat(at, 0.);
    let m = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    for (notional, fixed_rate, gearing, spread) in [
        (1., 1e24, 1., 0.),
        (1e-310, 0.02, 1., 0.),
        (1e280, 0.02, 1., 0.),
        // Zero spread violates the positive gross-return constraint.
        (1., 0.02, -500., 6.),
    ] {
        let swap = DatedSubPeriodsSwap::from_schedules(
            &sched,
            &sched,
            index.clone(),
            DatedSubPeriodsSwapTerms {
                side: SwapType::Payer,
                notional,
                fixed_rate,
                fixed_tenor: Period::Months(3),
                fixed_clock: dc.clone(),
                fixed_payment: pay,
                gearing,
                spread,
                float_payment: pay,
                rate_mode: SubPeriodsRateMode::Compounded,
                spread_mode: SubPeriodsSpreadMode::IncludeSpread,
                coupon_config: DatedSubPeriodsCouponConfig {
                    convention: BusinessDayConvention::Unadjusted,
                    ..Default::default()
                },
            },
        )
        .unwrap();
        let quote = swap
            .fair_spread(&m, &f, &dc, SwapValuationDates::at(at), None)
            .unwrap();
        near(quote, fixed_rate - gearing * 0.01, 2e-10 * fixed_rate.abs());
    }
}

fn one_period_optional_swaps(
    scale: f64,
    gearing: f64,
    sigma: f64,
    settlement: ql_time::Date,
    include: bool,
) -> [f64; 4] {
    use ql_rates::FlexiSwapPeriod;
    let at = ymd(2025, 1, 1);
    let start = ymd(2025, 7, 1);
    let end = ymd(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let forward = Curve::flat(at, 0.02);
    let disc = Curve::flat(at, 0.);
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &forward,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let dates = SwapValuationDates {
        settlement,
        npv_date: at,
        include_settlement_payments: include,
    };
    let model = DatedGsrModel::constant(at, dc.clone(), 0.03, sigma, 5.).unwrap();
    let c = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap()
    .with_ex_coupon_date(end.add_days(-3))
    .unwrap();
    let p = FlexiSwapPeriod {
        accrual_start: start,
        accrual_end: end,
        fixed_payment_date: end,
        fixed_accrual_fraction: c.accrual_fraction(),
        fixed_rate: 0.032 * gearing,
        floating_coupons: vec![c],
        gearing,
        spread: 0.,
        min_notional: scale * 0.25,
        max_notional: scale,
        can_prepay: true,
    };
    let side = if gearing > 0. {
        SwapType::Payer
    } else {
        SwapType::Receiver
    };
    let flexi = DatedFlexiSwap::new(
        side,
        FlexiOptionPosition::Long,
        index.clone(),
        vec![p.clone()],
    )
    .unwrap();
    let grid = GsrSwaptionGrid::new(32, 7.);
    let conv = LgmFlexiSwapConvolutionEngine::new(grid)
        .price(&flexi, &model, &market, &disc, &dc, dates)
        .unwrap();
    let repl = |analytic| {
        FlexiSwapSwaptionReplicationEngine::new(grid)
            .with_analytic_european_slices(analytic)
            .price(&flexi, &model, &market, &disc, &dc, dates)
            .unwrap()
            .npv
    };
    let bgs = DatedBalanceGuaranteedSwap::new(
        side,
        index,
        scale * 0.5,
        vec![0.],
        BgsPrepaymentModel::new(0.03, 0., 0., 0.).unwrap(),
        vec![p],
    )
    .unwrap();
    let engine = LgmBgsEngine {
        band_smoothing: 0.,
        ..Default::default()
    };
    let value = bgs
        .price(&engine, &model, &market, &disc, &dc, dates)
        .unwrap();
    [conv.npv, repl(true), repl(false), value.npv].map(|v| v / scale)
}

#[test]
fn flexi_and_bgs_optional_cash_obeys_settlement_and_ex_dates() {
    let end = ymd(2026, 1, 1);
    let fixed = -0.032 * 184. / 365.;
    for (date, include, net) in [
        (end, false, 0.),
        (end, true, fixed),
        (end.add_days(-3), false, fixed),
    ] {
        for sigma in [0., 0.015] {
            let values = one_period_optional_swaps(1., 1., sigma, date, include);
            for (i, v) in values.into_iter().enumerate() {
                near(v, net * if i == 3 { 0.5 } else { 0.25 }, 1e-11);
            }
        }
    }
}

#[test]
fn optional_notionals_scale_without_collapsing_tiny_bands() {
    let date = ymd(2025, 1, 1);
    let tau = 184_f64 / 365.;
    let net = (0.02 * tau).exp_m1() - 0.032 * tau;
    for scale in [1., 1e-18] {
        let values = one_period_optional_swaps(scale, 1., 0., date, false);
        for (i, v) in values.into_iter().enumerate() {
            near(v, net * if i == 3 { 0.5 } else { 0.25 }, 1e-14);
        }
    }
}

#[test]
fn reversing_both_legs_and_the_swap_side_preserves_european_cancellation() {
    let date = ymd(2025, 1, 1);
    let positive = one_period_optional_swaps(1., 1., 0.02, date, false);
    let negative = one_period_optional_swaps(1., -1., 0.02, date, false);
    for (a, b) in positive.into_iter().zip(negative) {
        near(a, b, 1e-10);
    }
}

#[test]
fn european_exercise_boundary_curvature_is_invariant_to_rate_leg_units() {
    use ql_rates::FlexiSwapPeriod;
    type J = Dual2<1>;
    let at = ymd(2025, 1, 1);
    let start = ymd(2025, 7, 1);
    let end = ymd(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let f = Curve::flat(at, J::from_value(0.02));
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let model =
        DatedGsrModel::constant(at, dc.clone(), J::from_value(0.03), J::from_value(0.02), 5.)
            .unwrap();
    let c = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let price = |scale| {
        let period = FlexiSwapPeriod {
            accrual_start: start,
            accrual_end: end,
            fixed_payment_date: end,
            fixed_accrual_fraction: c.accrual_fraction(),
            fixed_rate: J::new(0.032, 0) * scale,
            floating_coupons: vec![c.clone()],
            gearing: J::from_value(scale),
            spread: J::zero(),
            min_notional: J::from_value(0.25),
            max_notional: J::from_value(1.),
            can_prepay: true,
        };
        let swap = DatedFlexiSwap::new(
            SwapType::Payer,
            FlexiOptionPosition::Long,
            index.clone(),
            vec![period],
        )
        .unwrap();
        FlexiSwapSwaptionReplicationEngine::default()
            .price(&swap, &model, &market, &f, &dc, SwapValuationDates::at(at))
            .unwrap()
            .npv
            / scale
    };
    let x = price(1.);
    let y = price(1e-20);
    assert!(x.d2[0][0] > 0.);
    near(y.val, x.val, 1e-15);
    near(y.d1[0], x.d1[0], 1e-13);
    near(y.d2[0][0], x.d2[0][0], 1e-10);
}

fn cash_period<T: Real>(
    index: &Arc<RateIndex>,
    start: ql_time::Date,
    fixed_rate: T,
    lower: f64,
    upper: f64,
    can_prepay: bool,
) -> ql_rates::FlexiSwapPeriod<T> {
    let end = start.add_days(365);
    let coupon = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        DayCounter::Act365Fixed,
        None,
        Default::default(),
    )
    .unwrap();
    ql_rates::FlexiSwapPeriod {
        accrual_start: start,
        accrual_end: end,
        fixed_payment_date: end,
        fixed_accrual_fraction: 1.,
        fixed_rate,
        floating_coupons: vec![coupon],
        gearing: T::zero(),
        spread: T::zero(),
        min_notional: T::from_f64(lower),
        max_notional: T::from_f64(upper),
        can_prepay,
    }
}

#[test]
fn signed_european_cancellation_prices_both_boundaries_and_their_curvature() {
    type J = Dual2<1>;
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let f = Curve::flat(at, J::zero());
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let model = DatedGsrModel::constant(at, dc.clone(), J::zero(), J::one(), 4.).unwrap();
    // With u=exp(-Z), cancelling receives u(u-a)(b-u), positive only for a<u<b.
    let (a, b) = (0.5_f64, 1.5_f64);
    let cash = [
        -a * b * 0.5_f64.exp(),
        (a + b) * 2_f64.exp(),
        -4.5_f64.exp(),
    ];
    let periods = cash
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let rate = if i == 0 {
                J::new(k, 0)
            } else {
                J::from_value(k)
            };
            cash_period(
                &index,
                at.add_days(365 * (i as i32 + 1)),
                rate,
                0.,
                1.,
                i == 0,
            )
        })
        .collect();
    let sw =
        DatedFlexiSwap::new(SwapType::Payer, FlexiOptionPosition::Long, index, periods).unwrap();
    let v = FlexiSwapSwaptionReplicationEngine::default()
        .price(&sw, &model, &market, &f, &dc, SwapValuationDates::at(at))
        .unwrap()
        .prepayment_option_value;
    let prob = |h| ql_math::norm_cdf(h - a.ln()) - ql_math::norm_cdf(h - b.ln());
    let expected = cash[0] * prob(1.) + cash[1] * prob(2.) + cash[2] * prob(3.);
    let gamma = (ql_math::norm_pdf(a.ln()) + ql_math::norm_pdf(b.ln())) * (-1_f64).exp() / (b - a);
    near(v.val, expected, 1e-13);
    near(v.d1[0], prob(1.), 1e-13);
    near(v.d2[0][0], gamma, 1e-12);
}

#[test]
fn known_balance_uses_the_actual_amortization_across_grid_sizes() {
    type J = Dual2<1>;
    let c = J::from_value;
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let f = Curve::flat(at, J::zero());
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    for (sigma, base, cap, slope) in [
        (0., 0.05, 0.15, 32_f64),
        (0.015, 0., 0., 32.),
        (0.015, 0.05, 0.15, 0.),
    ] {
        let model = DatedGsrModel::constant(at, dc.clone(), J::zero(), c(sigma), 4.).unwrap();
        let prepay = BgsPrepaymentModel::new(c(0.03), c(base), c(cap), c(slope)).unwrap();
        let survival = 1. - base - (cap - base) / (1. + (-0.03 * slope).exp());
        let pool = DatedBalanceGuaranteedSwap::new(
            SwapType::Receiver,
            index.clone(),
            c(100.),
            vec![J::new(1. - 0.697 / survival, 0), J::zero()],
            prepay,
            vec![
                cash_period(&index, at.add_days(365), J::zero(), 0., 100., true),
                cash_period(&index, at.add_days(730), c(0.05), 68.3, 100., true),
            ],
        )
        .unwrap();
        for balance_points in [5, 17, 33] {
            let engine = LgmBgsEngine {
                balance_points,
                band_smoothing: 0.,
                ..Default::default()
            };
            let v = pool
                .price(
                    &engine,
                    &model,
                    &market,
                    &f,
                    &dc,
                    SwapValuationDates::at(at),
                )
                .unwrap();
            near(v.npv.val, 69.7 * 0.05, 1e-14);
            near(v.npv.d1[0], -5. * survival, 1e-13);
            near(v.npv.d2[0][0], 0., 1e-13);
        }
    }
}

#[test]
fn shared_band_and_prepayment_quotes_keep_the_exact_balance_and_its_risk() {
    let guard = TapeScope::guard();
    let [bound, balance, cpr] = TapeScope::with_active(|t| [100., 100., 0.303].map(|x| t.input(x)));
    let c = ql_ad::TapeVar::from_f64;
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let f = Curve::flat(at, c(0.));
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let model = DatedGsrModel::constant(at, dc.clone(), c(0.), c(0.015), 4.).unwrap();
    let engine = LgmBgsEngine {
        balance_points: 5,
        band_smoothing: 0.,
        ..Default::default()
    };
    let price = |periods: Vec<_>| {
        DatedBalanceGuaranteedSwap::new(
            SwapType::Receiver,
            index.clone(),
            balance,
            vec![c(0.); periods.len()],
            BgsPrepaymentModel::new(c(0.03), cpr, cpr, c(32.)).unwrap(),
            periods,
        )
        .unwrap()
        .price(
            &engine,
            &model,
            &market,
            &f,
            &dc,
            SwapValuationDates::at(at),
        )
        .unwrap()
    };
    let mut first = cash_period(&index, at.add_days(365), c(0.05), 100., 100., true);
    first.max_notional = bound;
    let distinct = price(vec![first.clone()]);
    first.min_notional = bound;
    let locked = price(vec![first.clone()]);
    let second = cash_period(&index, at.add_days(730), c(0.05), 68.3, 100., true);
    let mixed = price(vec![first, second]);
    let tape = guard.stop().unwrap();
    assert_eq!(tape.gradient_from(distinct.npv).gradient(balance), 0.05);
    assert_eq!(tape.gradient_from(locked.npv).gradient(bound), 0.05);
    assert_eq!(
        tape.gradient_from(mixed.expected_initial_notional)
            .gradient(bound),
        1.
    );
    // At zero rates the two cash amounts are 5% of the locked 100 and the surviving 69.7.
    near(mixed.npv.val(), 0.05 * (100. + 69.7), 1e-14);
    let grad = tape.gradient_from(mixed.npv);
    near(grad.gradient(bound), 0.05, 1e-14);
    near(grad.gradient(balance), 0.05 * 0.697, 1e-14);
    near(grad.gradient(cpr), -5., 1e-14);
}

#[test]
fn zero_notional_skips_historical_fixings_only_if_it_is_passive() {
    type J = Dual<1>;
    let start = ymd(2025, 1, 1);
    let at = start.add_days(10);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let history = IndexFixings::empty(&index);
    let f = Curve::flat(at, J::zero());
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let mut p = cash_period(&index, start, J::from_value(0.03), 0., 0., true);
    p.gearing = J::one();
    let sw =
        DatedFlexiSwap::new(SwapType::Payer, FlexiOptionPosition::Long, index, vec![p]).unwrap();
    let value = |notional| {
        sw.price_with_deterministic_notionals(
            &[notional],
            &market,
            &f,
            &dc,
            SwapValuationDates::at(at),
        )
    };
    assert_eq!(value(J::zero()).unwrap().val, 0.);
    assert!(matches!(value(J::new(0.,0)),
        Err(ql_rates::FlexiBgsError::Index(ql_curves::RateIndexError::MissingFixing(d))) if d == start
    ));
}

#[test]
fn smoothed_tranche_preserves_a_small_positive_upper_bound() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let history = IndexFixings::empty(&index);
    let f = Curve::flat(at, 0.);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let model = DatedGsrModel::constant(at, dc.clone(), 0., 0., 4.).unwrap();
    for balance in [1e20, 1e308] {
        let pool = DatedBalanceGuaranteedSwap::new(
            SwapType::Receiver,
            index.clone(),
            balance,
            vec![0.],
            BgsPrepaymentModel::new(0.03, 0., 0., 32.).unwrap(),
            vec![cash_period(&index, at.add_days(365), 1., 0.2, 0.25, true)],
        )
        .unwrap();
        let v = pool
            .price(
                &LgmBgsEngine::default(),
                &model,
                &market,
                &f,
                &dc,
                SwapValuationDates::at(at),
            )
            .unwrap();
        assert_eq!((v.expected_initial_notional, v.npv), (0.25, 0.25));
    }
}

#[test]
fn at_the_money_flexi_cancellation_retains_tiny_growth_and_volatility() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = ibor_6m();
    let history = IndexFixings::empty(&index);
    let discount = ql_curves::FlatForwardCurve::new(at, 0.);
    for rate in [1e-12_f64, 1e-16, 1e-20, 1e-180] {
        let forward = ql_curves::FlatForwardCurve::new(at, rate);
        let market = IndexMarket {
            as_of: at,
            history: &history,
            forward: &forward,
            policy: Default::default(),
            curve_clock: &dc,
        };
        let model = DatedGsrModel::constant(at, dc.clone(), 0., rate, 2.).unwrap();
        let mut p = cash_period(&index, at.add_days(365), rate.exp_m1(), 0., 1., true);
        p.gearing = 1.;
        let swap = DatedFlexiSwap::new(
            SwapType::Payer,
            FlexiOptionPosition::Long,
            index.clone(),
            vec![p],
        )
        .unwrap();
        let v = FlexiSwapSwaptionReplicationEngine::default()
            .price(
                &swap,
                &model,
                &market,
                &discount,
                &dc,
                SwapValuationDates::at(at),
            )
            .unwrap();
        // One year both to fixing and from fixing to payment, with zero reversion.
        let expected = rate.exp() * ql_math::erf(rate / 8_f64.sqrt());
        near(v.prepayment_option_value / expected, 1., 1e-13);
    }
}

mod sub_period_cash {
    use super::*;
    use ql_curves::{FixedCouponPeriod, FlatForwardCurve};
    use ql_rates::{DatedSubPeriodsLeg, SubPeriodsFixedCoupon};
    use ql_time::Date;
    fn d(day: i32) -> Date {
        Date::EPOCH.add_days(day)
    }
    const DC: DayCounter = DayCounter::Act365Fixed;
    type J = Dual2<1>;

    fn coupon(
        ix: Arc<RateIndex>,
        n: f64,
        gear: J,
        spread: J,
        mode: SubPeriodsRateMode,
        kind: SubPeriodsSpreadMode,
        pay: Date,
    ) -> DatedSubPeriodsCoupon<J> {
        DatedSubPeriodsCoupon::resolve_from_sub_period_dates(
            ix,
            &[d(365), d(730)],
            pay,
            n,
            gear,
            spread,
            mode,
            kind,
            None,
            None,
            None,
            None,
            IborCouponForecast::AtPar,
            OvernightConvention::default(),
        )
        .unwrap()
    }
    fn fixed<T: Real>(n: f64, r: T) -> SubPeriodsFixedCoupon<T> {
        SubPeriodsFixedCoupon {
            period: FixedCouponPeriod {
                accrual_start: d(365),
                accrual_end: d(730),
                reference_start: d(365),
                reference_end: d(730),
                payment_date: d(730),
                fraction: 1.,
            },
            notional: n,
            fixed_rate: r,
        }
    }
    #[test]
    fn compounded_par_spread_inverts_the_complete_coupon_polynomial() {
        type X = ql_ad::Jet1<Dual2<1>>;
        let ix = ibor_3m();
        let history = IndexFixings::empty(&ix);
        let curve = FlatForwardCurve::new(d(0), X::zero());
        let market = IndexMarket {
            as_of: d(0),
            history: &history,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &DC,
        };
        let dates = [365, 455, 546, 638, 730].map(d);
        let float = DatedSubPeriodsCoupon::resolve_from_sub_period_dates(
            ix,
            &dates,
            d(730),
            1.,
            X::one(),
            X::zero(),
            SubPeriodsRateMode::Compounded,
            SubPeriodsSpreadMode::IncludeSpread,
            None,
            None,
            None,
            None,
            IborCouponForecast::AtPar,
            OvernightConvention::default(),
        )
        .unwrap();
        let k = X::variable(Dual2::variable(0., 0));
        let swap = DatedSubPeriodsSwap::new(
            SwapType::Payer,
            vec![fixed(1., k)],
            DatedSubPeriodsLeg::new(vec![float]).unwrap(),
        )
        .unwrap();
        let s = swap
            .fair_spread(&market, &curve, &DC, SwapValuationDates::at(d(0)), None)
            .unwrap();
        // P(s) = product(1 + days/365 * s) - 1 = k. Invert at zero where P' = 1.
        let mut p = [1_f64, 0., 0., 0.];
        for days in [90., 91., 92., 92.] {
            for j in (1..=3).rev() {
                p[j] += days / 365. * p[j - 1];
            }
        }
        near(s.v.d1[0], 1., 1e-13);
        near(s.v.d2[0][0], -2. * p[2], 1e-13);
        near(s.dv.d2[0][0], 12. * p[2].powi(2) - 6. * p[3], 1e-13);
    }
    #[test]
    fn matching_fixed_and_spread_payments_keep_the_index_amount() {
        let ix = ibor_3m();
        let h = IndexFixings::empty(&ix);
        let z = FlatForwardCurve::new(d(0), J::zero());
        for rate in [-1e-18, 1e-18] {
            let f = FlatForwardCurve::new(d(0), J::variable(rate, 0));
            let m = IndexMarket {
                as_of: d(0),
                history: &h,
                policy: Default::default(),
                forward: &f,
                curve_clock: &DC,
            };
            for mode in [SubPeriodsRateMode::Compounded, SubPeriodsRateMode::Averaged] {
                for kind in [
                    SubPeriodsSpreadMode::IncludeSpread,
                    SubPeriodsSpreadMode::ExcludeSpread,
                ] {
                    let n = 1e18;
                    let c = coupon(ix.clone(), n, J::one(), J::one(), mode, kind, d(730));
                    let s = DatedSubPeriodsSwap::new(
                        SwapType::Payer,
                        vec![fixed(n, J::one())],
                        DatedSubPeriodsLeg::new(vec![c]).unwrap(),
                    )
                    .unwrap();
                    let v = s
                        .price(&m, &z, &DC, SwapValuationDates::at(d(0)), None)
                        .unwrap();
                    near(v.npv.d1[0] / n, 1., 1e-14);
                    near(v.npv.d2[0][0] / n, 1., 1e-14);
                    near(v.npv.val, n * rate, 1e-12);
                }
            }
        }
    }
    #[test]
    fn ibor_payment_timing_retains_late_reversion_and_vega() {
        let ix = ibor_3m();
        let h = IndexFixings::empty(&ix);
        let z = FlatForwardCurve::new(d(0), J::zero());
        let m = IndexMarket {
            as_of: d(0),
            history: &h,
            policy: Default::default(),
            forward: &z,
            curve_clock: &DC,
        };
        let n = 1e32;
        let c = coupon(
            ix,
            n,
            J::one(),
            J::zero(),
            SubPeriodsRateMode::Averaged,
            SubPeriodsSpreadMode::ExcludeSpread,
            d(1095),
        );
        let sig = J::variable(0.1, 0);
        for k in [0.01_f64, 28., 36., 40., 55.] {
            let v = c
                .value_with_timing(
                    &m,
                    Some(&SubPeriodsTiming::HullWhite {
                        reversion: J::from_value(k),
                        volatility: sig,
                        model_clock: DC,
                    }),
                )
                .unwrap();
            // The payment delay is a second year starting one year after fixing.
            let g = -(-k).exp_m1() / k;
            let z = -(-2. * k).exp_m1() / (2. * k);
            let expected = (-sig * sig * g * g * z * (-k).exp()).exp_m1() * n;
            near(v.amount.d1[0] / expected.d1[0], 1., 1e-10);
            near(v.amount.d2[0][0] / expected.d2[0][0], 1., 1e-10);
            near(v.amount.val / expected.val, 1., 1e-10);
        }
    }
    #[test]
    fn leg_nets_opposite_coupons_without_erasing_the_middle_payment() {
        let ix = ibor_3m();
        let h = IndexFixings::empty(&ix);
        let z = FlatForwardCurve::new(d(0), J::zero());
        let m = IndexMarket {
            as_of: d(0),
            history: &h,
            policy: Default::default(),
            forward: &z,
            curve_clock: &DC,
        };
        let f = |spread| {
            coupon(
                ix.clone(),
                1.,
                J::one(),
                spread,
                SubPeriodsRateMode::Averaged,
                SubPeriodsSpreadMode::ExcludeSpread,
                d(730),
            )
        };
        let leg = DatedSubPeriodsLeg::new(vec![
            f(J::from_value(1e30)),
            f(J::variable(1., 0)),
            f(J::from_value(-1e30)),
        ])
        .unwrap();
        let v = leg.npv(&m, &z, &DC, SwapValuationDates::at(d(0)), None);

        assert_eq!(v.unwrap().val, 1.);
    }
    #[test]
    fn amount_reaches_its_cash_units_before_rounding() {
        let ix = ibor_3m();
        let h = IndexFixings::empty(&ix);
        let z = FlatForwardCurve::new(d(0), J::zero());
        let m = IndexMarket {
            as_of: d(0),
            history: &h,
            policy: Default::default(),
            forward: &z,
            curve_clock: &DC,
        };
        let c = DatedSubPeriodsCoupon::resolve_from_sub_period_dates(
            ix,
            &[d(365), d(730), d(1095)],
            d(1095),
            1e308,
            J::one(),
            J::from_value(0.01),
            SubPeriodsRateMode::Averaged,
            SubPeriodsSpreadMode::ExcludeSpread,
            None,
            None,
            None,
            None,
            IborCouponForecast::AtPar,
            OvernightConvention::default(),
        )
        .unwrap();
        let v = c.value(&m);
        assert!((v.unwrap().amount.val / 2e306 - 1.).abs() < 1e-14);
    }
    #[test]
    fn fixed_leg_rejects_reversed_accrual_dates() {
        let mut f = fixed(1., J::one());
        let c = coupon(
            ibor_3m(),
            1.,
            J::one(),
            J::one(),
            SubPeriodsRateMode::Averaged,
            SubPeriodsSpreadMode::ExcludeSpread,
            d(730),
        );
        f.period.accrual_end = d(360);
        let v = DatedSubPeriodsSwap::new(
            SwapType::Payer,
            vec![f],
            DatedSubPeriodsLeg::new(vec![c]).unwrap(),
        );
        assert!(v.is_err());
    }
}
