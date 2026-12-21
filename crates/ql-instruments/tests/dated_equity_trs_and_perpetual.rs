#![allow(clippy::excessive_precision)]

use ql_ad::{Dual2, Real};
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    BondForwardSide, DatedEquityIndex, DatedEquityTotalReturnSwap, DatedEquityTrsError,
    DatedEquityTrsTerms, DatedPerpetualFutures, EquityFixings, EquityIndexMarket, EquityReturnType,
    IborCouponConvention, IndexMarket, OvernightConvention, PerpetualFundingInterpolation,
    PerpetualFundingInterval, PerpetualFundingSchedule, PerpetualFundingType, PerpetualPayoffType,
    SwapPayment, SwapType, SwapValuationDates,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period, ScheduleBuilder,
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
fn equity_index_and_trs_match_cpp_quantlib_pass_through_and_dual2_ad() {
    // Matches C++ QuantLib 2bcbddf [EQUITYTRS] oracle:
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let dc = DayCounter::Act365Fixed;
    let today = d(2023, 1, 27);

    let r_curve = FlatForwardCurve::with_day_counter(today, 0.0375, dc.clone());
    let q_curve = FlatForwardCurve::with_day_counter(today, 0.005, dc.clone());

    let eq_price = Arc::new(DatedEquityIndex::price_index("eqP", Arc::clone(&cal)).unwrap());
    let eq_hist =
        EquityFixings::try_new(&eq_price, vec![(d(2023, 1, 5), 9010.0), (today, 8690.0)]).unwrap();
    let eq_mkt = EquityIndexMarket {
        as_of: today,
        spot: Some(8700.0),
        history: &eq_hist,
        forecast_todays_fixing: false,
        interest: Some((&r_curve, &dc)),
        dividend: Some((&q_curve, &dc)),
        discrete_dividends: &[],
    };

    // 1. EquityIndex fixing & forecast checks vs C++ QuantLib test-suite/equityindex.cpp
    close(eq_price.fixing(today, &eq_mkt).unwrap(), 8690.0, 1e-12);
    let eq_mkt_forecast_today = EquityIndexMarket {
        forecast_todays_fixing: true,
        ..eq_mkt
    };
    close(
        eq_price.fixing(today, &eq_mkt_forecast_today).unwrap(),
        8700.0,
        1e-12,
    );
    close(
        eq_price.fixing(d(2030, 5, 20), &eq_mkt).unwrap(),
        11034.897507166841,
        1e-9,
    );
    assert_eq!(
        eq_price.fixing(d(2023, 1, 1), &eq_mkt),
        Err(DatedEquityTrsError::InvalidFixingDate(d(2023, 1, 1)))
    );
    assert_eq!(
        eq_price.fixing(d(2023, 1, 3), &eq_mkt),
        Err(DatedEquityTrsError::MissingFixing(d(2023, 1, 3)))
    );

    // 2. EquityTotalReturnSwap (IBOR Once & SOFR Semiannual) vs C++ QuantLib oracle
    let sofr = Arc::new(RateIndex::sofr());
    let sofr_hist = IndexFixings::try_new(
        &sofr,
        vec![
            (d(2023, 1, 3), 0.03),
            (d(2023, 1, 4), 0.031),
            (d(2023, 1, 5), 0.031),
            (d(2023, 1, 6), 0.031),
            (d(2023, 1, 9), 0.032),
            (d(2023, 1, 10), 0.033),
            (d(2023, 1, 11), 0.033),
            (d(2023, 1, 12), 0.033),
            (d(2023, 1, 13), 0.033),
            (d(2023, 1, 17), 0.033),
            (d(2023, 1, 18), 0.034),
            (d(2023, 1, 19), 0.034),
            (d(2023, 1, 20), 0.034),
            (d(2023, 1, 23), 0.034),
            (d(2023, 1, 24), 0.034),
            (d(2023, 1, 25), 0.034),
            (d(2023, 1, 26), 0.034),
        ],
    )
    .unwrap();
    let sofr_mkt = IndexMarket {
        as_of: today,
        history: &sofr_hist,
        policy: FixingPolicy::default(),
        forward: &r_curve,
        curve_clock: &dc,
    };

    let usd_libor = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let libor_hist = IndexFixings::try_new(&usd_libor, vec![(d(2023, 1, 3), 0.035)]).unwrap();
    let libor_mkt = IndexMarket {
        as_of: today,
        history: &libor_hist,
        policy: FixingPolicy::default(),
        forward: &r_curve,
        curve_clock: &dc,
    };

    let sch = ScheduleBuilder::new(
        d(2023, 1, 5),
        d(2024, 1, 5),
        Period::Months(3),
        Arc::clone(&cal),
    )
    .convention(Bdc::Following)
    .termination_convention(Bdc::Following)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Bdc::Following,
        lag_business_days: 2,
    };
    let dates = SwapValuationDates::at(today);

    let trs_ibor_once = DatedEquityTotalReturnSwap::from_funding_schedule(
        &sch,
        DatedEquityTrsTerms {
            side: SwapType::Receiver,
            notional: 1.0e7,
            equity_index: Arc::clone(&eq_price),
            funding_index: Arc::clone(&usd_libor),
            funding_tenor: Period::Months(3),
            funding_clock: dc.clone(),
            payment: pay,
            equity_payment_frequency: Frequency::Once,
            equity_schedule_rule: DateGenerationRule::Backward,
            dividend_pass_through: 0.0,
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let v_ibor = trs_ibor_once
        .price(&eq_mkt, &libor_mkt, &r_curve, &dc, dates, 1.0, 0.0025)
        .unwrap();
    close(v_ibor.npv, -425948.06614233472, 1e-7);
    close(v_ibor.equity_leg_npv, -43047.350980544252, 1e-8);
    close(v_ibor.funding_leg_npv, -382900.71516179049, 1e-7);
    close(v_ibor.fair_margin.unwrap(), -0.041018601162902305, 1e-13);

    let trs_sofr_semi = DatedEquityTotalReturnSwap::from_funding_schedule(
        &sch,
        DatedEquityTrsTerms {
            side: SwapType::Payer,
            notional: 1.0e7,
            equity_index: Arc::clone(&eq_price),
            funding_index: Arc::clone(&sofr),
            funding_tenor: Period::Months(3),
            funding_clock: dc.clone(),
            payment: pay,
            equity_payment_frequency: Frequency::Semiannual,
            equity_schedule_rule: DateGenerationRule::Backward,
            dividend_pass_through: 0.0,
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let v_sofr = trs_sofr_semi
        .price(&eq_mkt, &sofr_mkt, &r_curve, &dc, dates, 1.0, 0.0015)
        .unwrap();
    close(v_sofr.npv, 419586.26786283578, 1e-7);
    close(v_sofr.equity_leg_npv, 43599.980514176306, 1e-8);
    close(v_sofr.funding_leg_npv, 375986.28734865948, 1e-7);
    close(v_sofr.fair_margin.unwrap(), -0.041368623890997422, 1e-13);

    // 3. Dividend pass-through 1.0 on Price index == TotalReturn EquityIndex across multi-period TRS!
    let fwd_sch = ScheduleBuilder::new(today, d(2024, 1, 29), Period::Months(3), Arc::clone(&cal))
        .convention(Bdc::Following)
        .termination_convention(Bdc::Following)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    let trs_passthrough_100 = DatedEquityTotalReturnSwap::from_funding_schedule(
        &fwd_sch,
        DatedEquityTrsTerms {
            side: SwapType::Receiver,
            notional: 1.0e6,
            equity_index: Arc::clone(&eq_price),
            funding_index: Arc::clone(&sofr),
            funding_tenor: Period::Months(3),
            funding_clock: dc.clone(),
            payment: SwapPayment {
                calendar: &cal,
                convention: Bdc::Following,
                lag_business_days: 0,
            },
            equity_payment_frequency: Frequency::Semiannual,
            equity_schedule_rule: DateGenerationRule::Backward,
            dividend_pass_through: 1.0,
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let v_pt100 = trs_passthrough_100
        .price(&eq_mkt, &sofr_mkt, &r_curve, &dc, dates, 1.0, 0.0)
        .unwrap();
    close(v_pt100.npv, 1657.644953421579, 1e-8);
    close(v_pt100.fair_margin.unwrap(), 0.0016877013199070915, 1e-13);

    // When `forecast_todays_fixing = true` (so I(T_0) == spot = 8700), funding_clock matches the
    // overnight index clock (`Act/360`), AND discrete dividends are present with 100% pass-through,
    // single-curve par TRS has `npv == 0.0` and `fair_margin == 0.0` identically!
    let trs_par_100 = DatedEquityTotalReturnSwap::from_funding_schedule(
        &fwd_sch,
        DatedEquityTrsTerms {
            side: SwapType::Receiver,
            notional: 1.0e6,
            equity_index: Arc::clone(&eq_price),
            funding_index: Arc::clone(&sofr),
            funding_tenor: Period::Months(3),
            funding_clock: sofr.day_counter().clone(),
            payment: SwapPayment {
                calendar: &cal,
                convention: Bdc::Following,
                lag_business_days: 0,
            },
            equity_payment_frequency: Frequency::Semiannual,
            equity_schedule_rule: DateGenerationRule::Backward,
            dividend_pass_through: 1.0,
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let eq_mkt_div = EquityIndexMarket {
        as_of: today,
        spot: Some(8700.0),
        history: &eq_hist,
        forecast_todays_fixing: true,
        interest: Some((&r_curve, &dc)),
        dividend: Some((&q_curve, &dc)),
        discrete_dividends: &[(d(2023, 5, 15), 50.0), (d(2023, 11, 15), 55.0)],
    };
    let v_par_tr = trs_par_100
        .price(&eq_mkt_div, &sofr_mkt, &r_curve, &dc, dates, 1.0, 0.0)
        .unwrap();
    close(v_par_tr.npv, 0.0, 1e-9);
    close(v_par_tr.fair_margin.unwrap(), 0.0, 1e-14);

    // Partial pass-through 0.85 sits strictly below 1.0 (negative fair margin because the
    // Price+85% leg retains 15% dividend drag relative to full total return)!
    let trs_pt85 = DatedEquityTotalReturnSwap::from_funding_schedule(
        &fwd_sch,
        DatedEquityTrsTerms {
            side: SwapType::Receiver,
            notional: 1.0e6,
            equity_index: Arc::clone(&eq_price),
            funding_index: Arc::clone(&sofr),
            funding_tenor: Period::Months(3),
            funding_clock: sofr.day_counter().clone(),
            payment: SwapPayment {
                calendar: &cal,
                convention: Bdc::Following,
                lag_business_days: 0,
            },
            equity_payment_frequency: Frequency::Semiannual,
            equity_schedule_rule: DateGenerationRule::Backward,
            dividend_pass_through: 0.85,
            ibor_convention: IborCouponConvention::default(),
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let fm_85 = trs_pt85
        .price(&eq_mkt_div, &sofr_mkt, &r_curve, &dc, dates, 1.0, 0.0)
        .unwrap()
        .fair_margin
        .unwrap();
    assert!(fm_85 < 0.0);

    // ExcessReturn equity index check
    let eq_er = DatedEquityIndex::try_new("eqER", Arc::clone(&cal), EquityReturnType::ExcessReturn)
        .unwrap();
    let er_hist = EquityFixings::empty(&eq_er);
    let er_mkt = EquityIndexMarket {
        as_of: today,
        spot: Some(5000.0),
        history: &er_hist,
        forecast_todays_fixing: false,
        interest: None,
        dividend: None,
        discrete_dividends: &[],
    };
    close(
        eq_er.fixing(d(2028, 6, 15), &er_mkt).unwrap(),
        5000.0,
        1e-12,
    );

    // 4. Dual2 AD check on DatedEquityTotalReturnSwap wrt (spot, r_rate) vs central FD!
    let spot_j = Dual2::<2>::variable(8700.0, 0);
    let r_j = Dual2::<2>::variable(0.0375, 1);
    let rc_j = FlatForwardCurve::with_day_counter(today, r_j, dc.clone());
    let qc_j = FlatForwardCurve::with_day_counter(today, Dual2::from_value(0.005), dc.clone());
    let em_j = EquityIndexMarket {
        as_of: today,
        spot: Some(spot_j),
        history: &eq_hist,
        forecast_todays_fixing: false,
        interest: Some((&rc_j, &dc)),
        dividend: Some((&qc_j, &dc)),
        discrete_dividends: &[],
    };
    let lm_j = IndexMarket {
        as_of: today,
        history: &libor_hist,
        policy: FixingPolicy::default(),
        forward: &rc_j,
        curve_clock: &dc,
    };
    let trs_j = trs_ibor_once
        .price(
            &em_j,
            &lm_j,
            &rc_j,
            &dc,
            dates,
            Dual2::one(),
            Dual2::from_value(0.0025),
        )
        .unwrap();

    let eval_trs = |sp: f64, rr: f64| {
        let rc = FlatForwardCurve::with_day_counter(today, rr, dc.clone());
        let em = EquityIndexMarket {
            as_of: today,
            spot: Some(sp),
            history: &eq_hist,
            forecast_todays_fixing: false,
            interest: Some((&rc, &dc)),
            dividend: Some((&q_curve, &dc)),
            discrete_dividends: &[],
        };
        let lm = IndexMarket {
            as_of: today,
            history: &libor_hist,
            policy: FixingPolicy::default(),
            forward: &rc,
            curve_clock: &dc,
        };
        trs_ibor_once
            .price(&em, &lm, &rc, &dc, dates, 1.0, 0.0025)
            .unwrap()
    };
    let hs = 1.0;
    let hr = 1e-5;
    close(
        trs_j.npv.d1[0],
        (eval_trs(8700.0 + hs, 0.0375).npv - eval_trs(8700.0 - hs, 0.0375).npv) / (2.0 * hs),
        1e-5,
    );
    close(
        trs_j.fair_margin.unwrap().d1[1],
        (eval_trs(8700.0, 0.0375 + hr).fair_margin.unwrap()
            - eval_trs(8700.0, 0.0375 - hr).fair_margin.unwrap())
            / (2.0 * hr),
        1e-9,
    );
    let d_sr = (eval_trs(8700.0 + hs, 0.0375 + hr).npv
        - eval_trs(8700.0 + hs, 0.0375 - hr).npv
        - eval_trs(8700.0 - hs, 0.0375 + hr).npv
        + eval_trs(8700.0 - hs, 0.0375 - hr).npv)
        / (4.0 * hs * hr);
    close(trs_j.npv.d2[0][1], d_sr, 1e-3);
}

#[test]
fn perpetual_daily_funding_keeps_the_business_date_across_weekends() {
    let friday = d(2024, 1, 5);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let daily = DatedPerpetualFutures::try_new(
        PerpetualPayoffType::Linear,
        PerpetualFundingType::FundingWithPreviousSpot,
        PerpetualFundingInterval::Period(Period::Days(1)),
        cal.clone(),
        DayCounter::Business252(cal),
    )
    .unwrap();
    let curve = FlatForwardCurve::new(friday, 0.03);
    let mut schedule = PerpetualFundingSchedule::constant(0.01, 0.).unwrap();
    schedule.max_t = 4. / 252.;
    // Saturday, Sunday and Monday have the same business time. The next fixing is Tuesday.
    close(
        daily.fair_price(100., &curve, &curve, &schedule).unwrap(),
        100.,
        1e-12,
    );
}

#[test]
fn perpetual_funding_applies_the_quoted_rate_through_each_inclusive_knot() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    for (interval, knot, count) in [
        (
            PerpetualFundingInterval::Period(Period::Months(1)),
            11. / 12.,
            12,
        ),
        (
            PerpetualFundingInterval::Period(Period::Frequency(1, Frequency::Monthly)),
            2.75,
            34,
        ),
        (PerpetualFundingInterval::YearFraction(0.1), 1.5, 16),
    ] {
        let contract = DatedPerpetualFutures::try_new(
            PerpetualPayoffType::Linear,
            PerpetualFundingType::FundingWithPreviousSpot,
            interval,
            cal.clone(),
            DayCounter::Act365Fixed,
        )
        .unwrap();
        let schedule = PerpetualFundingSchedule::try_new(
            vec![knot, 3.],
            vec![0.1, 0.1],
            vec![0.04, 0.01],
            PerpetualFundingInterpolation::PiecewiseConstant,
            4.,
        )
        .unwrap();
        // The two constant regions have perpetual values 60 and 90.
        close(
            contract
                .fair_price(100., &curve, &curve, &schedule)
                .unwrap(),
            60. + 30. * 1.1_f64.powi(-count),
            1e-12,
        );
    }
}

#[test]
fn matched_curves_cancel_the_funding_tail_even_for_tiny_rates() {
    let curve = FlatForwardCurve::new(Date::EPOCH, Dual2::<1>::from_value(0.035));
    for interval in [
        PerpetualFundingInterval::YearFraction(0.25),
        PerpetualFundingInterval::Continuous,
    ] {
        let contract = DatedPerpetualFutures::try_new(
            PerpetualPayoffType::Linear,
            PerpetualFundingType::FundingWithPreviousSpot,
            interval,
            Arc::new(BitsetCalendar::null_calendar()),
            DayCounter::Act365Fixed,
        )
        .unwrap();
        for rate in [1e-3, 1e-14, 1e-100, 1e-320] {
            let mut schedule =
                PerpetualFundingSchedule::constant(Dual2::variable(rate, 0), Dual2::zero())
                    .unwrap();
            schedule.max_t = 1.;
            let price = contract
                .fair_price(Dual2::from_value(100.), &curve, &curve, &schedule)
                .unwrap();
            close(price.val, 100., 1e-12);
            close(price.d1[0], 0., 1e-12);
            close(price.d2[0][0], 0., 1e-12);
        }
    }
}

#[test]
fn perpetual_revalidates_the_schedule_and_rolls_back_failed_pricing() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.01));
    let curve = FlatForwardCurve::new(Date::EPOCH, TapeVar::from_f64(0.03));
    let contract = DatedPerpetualFutures::try_new(
        PerpetualPayoffType::Linear,
        PerpetualFundingType::FundingWithPreviousSpot,
        PerpetualFundingInterval::YearFraction(0.25),
        Arc::new(BitsetCalendar::null_calendar()),
        DayCounter::Act365Fixed,
    )
    .unwrap();
    let mut schedule = PerpetualFundingSchedule::constant(rate, TapeVar::from_f64(0.02)).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    let price = |s: &PerpetualFundingSchedule<TapeVar>| {
        contract.fair_price(TapeVar::from_f64(100.), &curve, &curve, s)
    };
    schedule.max_t = 1.;
    assert_eq!(price(&schedule), Err(DatedEquityTrsError::InvalidValue));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    schedule.max_t = 0.;
    assert_eq!(price(&schedule), Err(DatedEquityTrsError::InvalidTerms));
    schedule.max_t = 1.;
    schedule.funding_rates.clear();
    assert_eq!(price(&schedule), Err(DatedEquityTrsError::InvalidTerms));

    // Reuse the same active quote at both knots after the failed trials.
    // Equal discount curves give fair = spot * (1 - diff / rate).
    let valid = PerpetualFundingSchedule::try_new(
        vec![0., 1.],
        vec![rate; 2],
        vec![TapeVar::from_f64(0.005); 2],
        PerpetualFundingInterpolation::Linear,
        1.,
    )
    .unwrap();
    let fair = price(&valid).unwrap();
    close(fair.val(), 50., 1e-11);
    close(TapeScope::gradient_from(fair).gradient(rate), 5_000., 1e-9);
}

#[test]
fn perpetual_futures_matches_cpp_quantlib_ahj_closed_form_and_dual2_ad() {
    // Matches C++ QuantLib 2bcbddf [PERPETUALFUTURES] oracle & Ackerer-Hugonnier-Jermann (2024):
    let today = d(2025, 1, 15);
    let dc = DayCounter::ActActIsda;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let dom = FlatForwardCurve::with_day_counter(today, 0.04, dc.clone());
    let fgn = FlatForwardCurve::with_day_counter(today, 0.02, dc.clone());

    let sched_3m = PerpetualFundingSchedule::constant(0.01, 0.005).unwrap();
    let mut early_tail = sched_3m.clone();
    early_tail.max_t = 0.1;
    for (pt, ft, expected_cpp) in [
        (
            PerpetualPayoffType::Linear,
            PerpetualFundingType::FundingWithPreviousSpot,
            10025.104585107936,
        ),
        (
            PerpetualPayoffType::Linear,
            PerpetualFundingType::FundingWithCurrentSpot,
            9975.1037517583845,
        ),
        (
            PerpetualPayoffType::Inverse,
            PerpetualFundingType::FundingWithPreviousSpot,
            29975.041614645372,
        ),
        (
            PerpetualPayoffType::Inverse,
            PerpetualFundingType::FundingWithCurrentSpot,
            30025.041718812423,
        ),
    ] {
        let pf = DatedPerpetualFutures::try_new(
            pt,
            ft,
            PerpetualFundingInterval::Period(Period::Months(3)),
            Arc::clone(&cal),
            dc.clone(),
        )
        .unwrap();
        let fp = pf.fair_price(10_000.0, &dom, &fgn, &sched_3m).unwrap();
        // Matches C++ QuantLib within ~1e-7 (C++ uses dt=1e-4 FD forwardRate in tail, whereas
        // Rust uses exact analytical instantaneous_forward).
        close(fp, expected_cpp, 1e-6);
        // Starting the geometric tail before the first payment keeps the quarterly tenor.
        close(
            pf.fair_price(10_000.0, &dom, &fgn, &early_tail).unwrap(),
            fp,
            1e-8,
        );
        if pt == PerpetualPayoffType::Linear && ft == PerpetualFundingType::FundingWithPreviousSpot
        {
            // Exact infinite geometric series: 10000 * (0.005 / 1.01) / (1 - exp(0.02 * 0.25) / 1.01)
            // Evaluated in 60-digit decimal before rounding the result to f64.
            let exact_geom = 10_025.104_584_997_943;
            close(fp, exact_geom, 1e-10);
        }
    }

    // Sub-daily 8-hour funding interval vs C++ QuantLib oracle:
    let pf_8h = DatedPerpetualFutures::try_new(
        PerpetualPayoffType::Linear,
        PerpetualFundingType::FundingWithCurrentSpot,
        PerpetualFundingInterval::Hours(8),
        Arc::clone(&cal),
        dc.clone(),
    )
    .unwrap();
    let sched_8h = PerpetualFundingSchedule::constant(0.0001, 0.00003).unwrap();
    close(
        pf_8h.fair_price(10_000.0, &dom, &fgn, &sched_8h).unwrap(),
        8563.0841047115191,
        1e-7,
    );

    // Continuous funding: matches exact AHJ Proposition 3 & 4 to 1e-10 AND C++ within trapezoid tol!
    let sched_cont = PerpetualFundingSchedule::constant(0.20, 0.005).unwrap();
    let pf_lin_cont = DatedPerpetualFutures::try_new(
        PerpetualPayoffType::Linear,
        PerpetualFundingType::FundingWithPreviousSpot,
        PerpetualFundingInterval::Continuous,
        Arc::clone(&cal),
        dc.clone(),
    )
    .unwrap();
    let exact_lin_cont = 10_000.0 * (0.20 - 0.005) / (0.02 - 0.04 + 0.20);
    let calc_lin_cont = pf_lin_cont
        .fair_price(10_000.0, &dom, &fgn, &sched_cont)
        .unwrap();
    close(calc_lin_cont, exact_lin_cont, 1e-10);
    close(calc_lin_cont, 10833.334902393559, 2e-3);

    let pf_inv_cont = DatedPerpetualFutures::try_new(
        PerpetualPayoffType::Inverse,
        PerpetualFundingType::FundingWithPreviousSpot,
        PerpetualFundingInterval::Continuous,
        Arc::clone(&cal),
        dc.clone(),
    )
    .unwrap();
    let exact_inv_cont = 10_000.0 * (0.04 - 0.02 + 0.20) / (0.20 - 0.005);
    let calc_inv_cont = pf_inv_cont
        .fair_price(10_000.0, &dom, &fgn, &sched_cont)
        .unwrap();
    close(calc_inv_cont, exact_inv_cont, 1e-10);

    // Multi-knot Linear and CubicSpline schedules vs C++ QuantLib oracle:
    let pf_lin_3m_curr = DatedPerpetualFutures::try_new(
        PerpetualPayoffType::Linear,
        PerpetualFundingType::FundingWithCurrentSpot,
        PerpetualFundingInterval::Period(Period::Months(3)),
        Arc::clone(&cal),
        dc.clone(),
    )
    .unwrap();
    let sched_lin = PerpetualFundingSchedule::try_new(
        vec![0.0, 1.0, 5.0],
        vec![0.008, 0.012, 0.015],
        vec![0.002, 0.003, 0.004],
        PerpetualFundingInterpolation::Linear,
        60.0,
    )
    .unwrap();
    close(
        pf_lin_3m_curr
            .fair_price(10_000.0, &dom, &fgn, &sched_lin)
            .unwrap(),
        11175.573541299838,
        1e-7,
    );

    let sched_cubic = PerpetualFundingSchedule::try_new(
        vec![0.0, 1.0, 3.0, 5.0, 60.0],
        vec![0.10, 0.14, 0.18, 0.20, 0.20],
        vec![0.002, 0.004, 0.005, 0.005, 0.005],
        PerpetualFundingInterpolation::CubicSpline,
        60.0,
    )
    .unwrap();
    close(
        pf_lin_cont
            .fair_price(10_000.0, &dom, &fgn, &sched_cubic)
            .unwrap(),
        10920.507181928509,
        5e-3,
    );

    // Position NPV & Dual2 sensitivities wrt (spot, funding_rate):
    let s_j = Dual2::<2>::variable(10_000.0, 0);
    let k_j = Dual2::<2>::variable(0.20, 1);
    let dom_j = FlatForwardCurve::with_day_counter(today, Dual2::from_value(0.04), dc.clone());
    let fgn_j = FlatForwardCurve::with_day_counter(today, Dual2::from_value(0.02), dc.clone());
    let sch_j = PerpetualFundingSchedule::constant(k_j, Dual2::from_value(0.005)).unwrap();
    let pos = pf_lin_cont
        .price_position(
            BondForwardSide::Long,
            2.5,
            Dual2::from_value(10_500.0),
            s_j,
            &dom_j,
            &fgn_j,
            &sch_j,
        )
        .unwrap();

    close(pos.npv.val, 2.5 * (exact_lin_cont - 10_500.0), 1e-9);
    // Analytic derivatives of F = s * (k - iDiff) / (q - r + k):
    // dF/ds = (k - iDiff) / (q - r + k)
    // dF/dk = s * (q - r + iDiff) / (q - r + k)^2
    let denom = 0.02 - 0.04 + 0.20;
    let df_ds = (0.20 - 0.005) / denom;
    let df_dk = 10_000.0 * (0.02 - 0.04 + 0.005) / (denom * denom);
    let d2f_dk2 = -2.0 * 10_000.0 * (0.02 - 0.04 + 0.005) / (denom * denom * denom);
    let d2f_dsk = (0.02 - 0.04 + 0.005) / (denom * denom);
    close(pos.fair_price.d1[0], df_ds, 1e-11);
    close(pos.fair_price.d1[1], df_dk, 1e-8);
    close(pos.fair_price.d2[1][1], d2f_dk2, 1e-6);
    close(pos.fair_price.d2[0][1], d2f_dsk, 1e-10);
    close(pos.npv.d1[0], 2.5 * df_ds, 1e-10);
}
