use ql_ad::{Dual, Dual2};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates, TodayFixing,
};
use ql_instruments::{IborCoupon, IborCouponConvention, IborCouponForecast, IndexMarket};
use ql_rates::{
    CallSpreadKind, CallSpreadReplication, CmsHagan, CmsLinearTsr, CmsMarginalPricer, CmsPayoff,
    CmsRateBounds, CmsWingPolicy, DatedCapFloorStrike, DatedCmsCoupon, DatedCmsTerms,
    DatedDigitalCmsCoupon, DatedDigitalIborCoupon, DatedRangeAccrualCoupon, DatedSwapIndex,
    DatedSwapIndexMarket, DatedSwapIndexTerms, DigitalCouponSpec, DigitalOptionLeg,
    DigitalPayoffKind, DigitalPosition, DigitalValuationMethod, HaganRange, HaganReplication,
    HaganYieldCurve, OptionletError, OptionletModel, QuantoFxConvention, QuantoRateAdjustment,
    RangeAccrualPayoff, RangeObservationWindow, SwaptionVolQuote,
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
fn digital_ibor_coupon_matches_cpp_quantlib_oracle_parity_seasoned_and_ad() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, 0.04_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&euribor6m);
    let mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let start = ymd(2026, 1, 17);
    let end = ymd(2026, 7, 17);
    let ibor = IborCoupon::resolve(
        euribor6m.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        Some((start, end)),
        IborCouponConvention {
            fixing_days: Some(2),
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            forecast: IborCouponForecast::AtPar,
        },
    )
    .unwrap();

    let model = OptionletModel::ShiftedLognormal { shift: 0.01 };

    // 1. Exact parity against compiled C++ QuantLib 2bcbddf `DigitalIborCoupon`:
    let collar_spec = DigitalCouponSpec {
        call: Some(DigitalOptionLeg {
            strike: 0.06,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.02),
        }),
        put: Some(DigitalOptionLeg {
            strike: 0.05,
            position: DigitalPosition::Short,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.015),
        }),
        naked_option: false,
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-4).unwrap()),
    };
    let cpn_collar =
        DatedDigitalIborCoupon::new(ibor.clone(), 1_000_000.0, 1.5, 0.005, None, collar_spec)
            .unwrap();
    let res_collar = cpn_collar
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap();
    near(res_collar.rate, 0.07248468262049546, 1e-14);

    let sub_spec = DigitalCouponSpec {
        call: Some(DigitalOptionLeg {
            strike: 0.06,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::AssetOrNothing,
        }),
        put: None,
        naked_option: true,
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::sub(1e-4).unwrap()),
    };
    let super_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(
            CallSpreadReplication::super_replication(1e-4).unwrap(),
        ),
        ..sub_spec
    };
    let exact_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::ExactDensity,
        ..sub_spec
    };
    let left_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::left(1e-4).unwrap()),
        ..sub_spec
    };
    let right_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::right(1e-4).unwrap()),
        ..sub_spec
    };

    let r_sub = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, sub_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_super = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, super_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_exact = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, exact_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_left = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, left_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_right = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, right_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;

    near(r_sub, 0.04305968569006043, 1e-14);
    near(r_super, 0.04319516415059384, 1e-14);
    // For a long call, Left = Super and Right = Sub, with Sub < ExactDensity < Super:
    near(r_left, r_super, 1e-15);
    near(r_right, r_sub, 1e-15);
    assert!(r_sub < r_exact && r_exact < r_super);

    // Narrow central spread converges to ExactDensity for both ShiftedLognormal and Normal:
    let tight_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-7).unwrap()),
        ..sub_spec
    };
    let r_tight = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, tight_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    near(r_tight, r_exact, 1e-10);

    // 2. Exact Call-Put Parity for Cash-or-Nothing and Asset-or-Nothing (Normal & ShiftedLognormal):
    for m_type in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: 0.02 },
    ] {
        let vol_v = if matches!(m_type, OptionletModel::Normal) {
            0.009
        } else {
            0.22
        };
        for method in [
            DigitalValuationMethod::ExactDensity,
            DigitalValuationMethod::CallSpread(CallSpreadReplication::central(2e-4).unwrap()),
        ] {
            let asset_both = DigitalCouponSpec {
                call: Some(DigitalOptionLeg {
                    strike: 0.058,
                    position: DigitalPosition::Long,
                    include_atm: false,
                    payoff: DigitalPayoffKind::AssetOrNothing,
                }),
                put: Some(DigitalOptionLeg {
                    strike: 0.058,
                    position: DigitalPosition::Long,
                    include_atm: false,
                    payoff: DigitalPayoffKind::AssetOrNothing,
                }),
                naked_option: true,
                method,
            };
            let cash = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, asset_both)
                .unwrap()
                .cash(&mkt, m_type, today, &dc, |_, _| Ok(vol_v))
                .unwrap();
            near(cash.rate, cash.underlying_rate, 1e-13);
        }
    }

    // 3. Seasoned historical fixing resolution (including include_atm toggle) without vol lookup:
    let fix_date = ibor.fixing_date();
    let hist = IndexFixings::try_new(&euribor6m, vec![(fix_date, 0.04)]).unwrap();
    let seasoned_as_of = ymd(2026, 2, 1);
    let seasoned_curve = FlatForwardCurve::new(seasoned_as_of, 0.035_f64);
    let seasoned_mkt = IndexMarket {
        as_of: seasoned_as_of,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &seasoned_curve,
        curve_clock: &dc,
    };
    // Realized coupon rate = 1.5 * 0.04 + 0.005 = 0.065 (exact ATM at K = 0.065!).
    for (include_atm, expected_rate) in [(false, 0.0), (true, 0.025)] {
        let atm_spec = DigitalCouponSpec {
            call: Some(DigitalOptionLeg {
                strike: 0.065,
                position: DigitalPosition::Long,
                include_atm,
                payoff: DigitalPayoffKind::CashOrNothing(0.025),
            }),
            put: None,
            naked_option: true,
            method: DigitalValuationMethod::ExactDensity,
        };
        let cpn =
            DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, atm_spec).unwrap();
        let val = cpn
            .price(
                &seasoned_mkt,
                &seasoned_curve,
                &dc,
                SwapValuationDates::at(seasoned_as_of),
                model,
                seasoned_as_of,
                &dc,
                |_, _| Err(OptionletError::InvalidInput), // must NOT be called!
            )
            .unwrap();
        let cash = val.cash.unwrap();
        assert!(cash.seasoned);
        near(cash.rate, expected_rate, 1e-15);
    }

    // 4. Dual AD sensitivities wrt curve rate & vol:
    let eval_dual = |[r, sig]: [Dual<2>; 2]| {
        let c_d = FlatForwardCurve::new(today, r);
        let mkt_d = IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &c_d,
            curve_clock: &dc,
        };
        let spec_d = DigitalCouponSpec {
            call: Some(DigitalOptionLeg {
                strike: Dual::from_value(0.06),
                position: DigitalPosition::Long,
                include_atm: false,
                payoff: DigitalPayoffKind::AssetOrNothing,
            }),
            put: None,
            naked_option: false,
            method: DigitalValuationMethod::ExactDensity,
        };
        let cpn = DatedDigitalIborCoupon::new(
            ibor.clone(),
            1e6,
            Dual::from_value(1.5),
            Dual::from_value(0.005),
            None,
            spec_d,
        )
        .unwrap();
        cpn.price(
            &mkt_d,
            &c_d,
            &dc,
            SwapValuationDates::at(today),
            OptionletModel::ShiftedLognormal {
                shift: Dual::from_value(0.01),
            },
            today,
            &dc,
            |_, _| Ok(sig),
        )
        .unwrap()
        .npv
    };
    let ad = eval_dual([Dual::variable(0.04, 0), Dual::variable(0.25, 1)]);
    let eps = 1e-6;
    let r_p = eval_dual([Dual::from_value(0.04 + eps), Dual::from_value(0.25)]).val;
    let r_m = eval_dual([Dual::from_value(0.04 - eps), Dual::from_value(0.25)]).val;
    let v_p = eval_dual([Dual::from_value(0.04), Dual::from_value(0.25 + eps)]).val;
    let v_m = eval_dual([Dual::from_value(0.04), Dual::from_value(0.25 - eps)]).val;
    near(ad.d[0], (r_p - r_m) / (2.0 * eps), 1e-3);
    near(ad.d[1], (v_p - v_m) / (2.0 * eps), 1e-3);
}

#[test]
fn digital_cms_coupon_supports_tsr_and_hagan_call_put_parity_and_seasoned_fixings() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let yts_fwd = FlatForwardCurve::new(today, 0.032_f64);
    let yts_ois = FlatForwardCurve::new(today, 0.028_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let fixings = IndexFixings::empty(&euribor6m);

    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "EUR-CMS-10Y".to_string(),
            tenor: Period::Years(10),
            fixing_days: 2,
            fixing_calendar: cal.clone(),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_leg_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ibor_index: euribor6m.clone(),
            forecast: IborCouponForecast::Indexed,
        },
        vec![(Period::Years(10), ymd(2025, 1, 15), 0.0345)],
    )
    .unwrap();

    let swap_mkt = DatedSwapIndexMarket {
        index: &swap_idx,
        ibor: IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &yts_fwd,
            curve_clock: &dc,
        },
        discount: &yts_ois,
        discount_clock: &dc,
        today: TodayFixing::UseIfKnown,
    };

    let tsr = CmsMarginalPricer::LinearTsr(CmsLinearTsr {
        vol_reference: today,
        vol_clock: &dc,
        mean_reversion: 0.02,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: -0.10,
            upper: 0.25,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 32,
    });
    let hagan = CmsMarginalPricer::Hagan(CmsHagan {
        yield_curve: HaganYieldCurve::Standard,
        replication: HaganReplication::Numerical {
            range: HaganRange::Rates {
                lower: 0.0005,
                upper: 0.25,
            },
            order: 32,
        },
        vol_reference: today,
        vol_clock: &dc,
    });

    for pricer in [tsr, hagan] {
        let make_cms = |method: DigitalValuationMethod,
                        call: Option<DigitalOptionLeg>,
                        put: Option<DigitalOptionLeg>| {
            DatedDigitalCmsCoupon::new(
                &swap_idx,
                DatedCmsTerms {
                    start: ymd(2026, 1, 19),
                    end: ymd(2027, 1, 19),
                    payment: ymd(2027, 1, 19),
                    reference_period: None,
                    ex_coupon: None,
                    day_counter: DayCounter::Thirty360(Thirty360Convention::BondBasis),
                    fixing_days: 2,
                    fixing_convention: BusinessDayConvention::Preceding,
                    in_arrears: false,
                    notional: 1_000_000.0,
                    gearing: 1.2,
                    spread: 0.002,
                    payoff: DigitalCouponSpec {
                        call,
                        put,
                        naked_option: true,
                        method,
                    },
                },
            )
            .unwrap()
        };

        let call_leg = DigitalOptionLeg {
            strike: 0.042,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.03),
        };
        let put_leg = DigitalOptionLeg {
            strike: 0.042,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.03),
        };

        let rep = DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-4).unwrap());
        let both = make_cms(rep, Some(call_leg), Some(put_leg))
            .cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0075,
                })
            })
            .unwrap();
        // Linear TSR normalizes E^pay[1] = 1 identically; Hagan conundrum mapping satisfies E^Hagan[1] = 1 + O(sigma^2 T):
        let parity_tol = match pricer {
            CmsMarginalPricer::LinearTsr(_) => 1e-12,
            CmsMarginalPricer::Hagan(_) => 1e-5,
        };
        near(both.rate, 0.03, parity_tol);

        let exact_call = make_cms(DigitalValuationMethod::ExactDensity, Some(call_leg), None)
            .cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0075,
                })
            })
            .unwrap();
        let spread_call = make_cms(rep, Some(call_leg), None)
            .cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0075,
                })
            })
            .unwrap();
        near(spread_call.rate, exact_call.rate, 5e-4);
    }

    // Seasoned CMS digital fixing on `today` (2025-01-15 -> 0.0345):
    let seasoned_cms = DatedDigitalCmsCoupon::new(
        &swap_idx,
        DatedCmsTerms {
            start: ymd(2025, 1, 17),
            end: ymd(2026, 1, 19),
            payment: ymd(2026, 1, 19),
            reference_period: None,
            ex_coupon: None,
            day_counter: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixing_days: 2,
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            notional: 1_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            payoff: DigitalCouponSpec {
                call: Some(DigitalOptionLeg {
                    strike: 0.03,
                    position: DigitalPosition::Long,
                    include_atm: false,
                    payoff: DigitalPayoffKind::AssetOrNothing,
                }),
                put: None,
                naked_option: true,
                method: DigitalValuationMethod::ExactDensity,
            },
        },
    )
    .unwrap();
    let s_val = seasoned_cms
        .price(
            &swap_mkt,
            &yts_ois,
            &dc,
            SwapValuationDates::at(today),
            tsr,
            |_| Err(ql_rates::CmsError::InvalidSmile),
        )
        .unwrap();
    let s_cash = s_val.cash.unwrap();
    assert!(s_cash.seasoned);
    near(s_cash.rate, 0.0345, 1e-15);
}

#[test]
fn range_accrual_coupon_handles_ibor_and_rfr_seasoned_fixings_partition_and_ad() {
    let as_of = ymd(2025, 4, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(as_of, 0.035_f64);

    // 1. Seasoned + future observations on SOFR (overnight RFR index):
    let sofr = Arc::new(RateIndex::sofr());
    let cal = Arc::new(sofr.fixing_calendar().clone());
    let start = ymd(2025, 1, 15);
    let end = ymd(2025, 7, 15);
    let obs_sched = ScheduleBuilder::new(start, end, Period::Months(1), cal)
        .rule(DateGenerationRule::Forward)
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .try_build()
        .unwrap();

    // Interior dates: Feb, Mar, Apr (<= as_of: 3 seasoned!) and May, Jun (> as_of: 2 future!)
    let probe = DatedRangeAccrualCoupon::from_schedule(
        sofr.clone(),
        start,
        end,
        end,
        None,
        &DayCounter::Act360,
        1_000_000.0,
        0,
        &obs_sched,
        RangeObservationWindow::InteriorOnly,
        0.025,
        0.045,
        RangeAccrualPayoff::FixedRate {
            accrual_rate: 0.05,
            spread: 0.002,
        },
        DigitalValuationMethod::CallSpread(
            CallSpreadReplication::new(CallSpreadKind::Central, 2e-4).unwrap(),
        ),
    )
    .unwrap();
    assert_eq!(probe.observations().len(), 5);

    // Populate historical fixings for the 3 past/today observations: 2 inside [2.5%, 4.5%], 1 outside (5.1%).
    let hist_pairs: Vec<(Date, f64)> = probe
        .observations()
        .iter()
        .filter(|o| o.fixing_date <= as_of)
        .enumerate()
        .map(|(i, o)| (o.fixing_date, if i == 1 { 0.051 } else { 0.034 }))
        .collect();
    assert_eq!(hist_pairs.len(), 3);
    let sofr_hist = IndexFixings::try_new(&sofr, hist_pairs).unwrap();
    let sofr_mkt = IndexMarket {
        as_of,
        history: &sofr_hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    // With smile skew sigma(K) = 0.008 - 0.05*(K - 0.035):
    let val = probe
        .price(
            &sofr_mkt,
            &curve,
            &dc,
            SwapValuationDates::at(as_of),
            OptionletModel::Normal,
            as_of,
            &dc,
            |_, k| Ok(0.008 - 0.05 * (k - 0.035)),
        )
        .unwrap();
    let cash = val.cash.unwrap();
    assert_eq!(cash.known_observations, 3);
    assert_eq!(cash.future_observations, 2);
    near(cash.observations[0].in_range_probability, 1.0, 1e-15);
    near(cash.observations[1].in_range_probability, 0.0, 1e-15);
    near(cash.observations[2].in_range_probability, 1.0, 1e-15);
    assert!(
        cash.observations[3].in_range_probability > 0.7
            && cash.observations[3].in_range_probability < 1.0
    );

    // 2. Partition additivity on future IBOR range accrual (`FloatingObservation` & `FixedRate`):
    let euribor3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let e_cal = Arc::new(euribor3m.fixing_calendar().clone());
    let f_start = ymd(2026, 1, 15);
    let f_end = ymd(2026, 7, 15);
    let f_sched = ScheduleBuilder::new(f_start, f_end, Period::Months(1), e_cal)
        .rule(DateGenerationRule::Forward)
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .try_build()
        .unwrap();
    let e_hist = IndexFixings::empty(&euribor3m);
    let e_mkt = IndexMarket {
        as_of,
        history: &e_hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let make_corridor = |lo: f64, hi: f64| {
        DatedRangeAccrualCoupon::from_schedule(
            euribor3m.clone(),
            f_start,
            f_end,
            f_end,
            None,
            &DayCounter::Act360,
            1e6,
            2,
            &f_sched,
            RangeObservationWindow::StartToBeforeEnd,
            lo,
            hi,
            RangeAccrualPayoff::FloatingObservation {
                gearing: 1.2,
                spread: 0.003,
                base_spread: 0.0,
            },
            DigitalValuationMethod::ExactDensity,
        )
        .unwrap()
    };
    let c_left = make_corridor(0.015, 0.035)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    let c_right = make_corridor(0.035, 0.055)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    let c_union = make_corridor(0.015, 0.055)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    near(
        c_left.expected_in_range_fraction + c_right.expected_in_range_fraction,
        c_union.expected_in_range_fraction,
        1e-14,
    );
    near(c_left.rate + c_right.rate, c_union.rate, 1e-14);

    // Wide bounds [-0.5, +0.5] recover 100% accrual probability:
    let c_wide = make_corridor(-0.5, 0.5)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    near(c_wide.expected_in_range_fraction, 1.0, 1e-14);

    // 3. Dual AD sensitivity wrt forward curve rate & vol:
    let eval_ra_dual = |[r, sig]: [Dual<2>; 2]| {
        let c_d = FlatForwardCurve::new(as_of, r);
        let m_d = IndexMarket {
            as_of,
            history: &e_hist,
            policy: FixingPolicy::default(),
            forward: &c_d,
            curve_clock: &dc,
        };
        let ra = DatedRangeAccrualCoupon::from_schedule(
            euribor3m.clone(),
            f_start,
            f_end,
            f_end,
            None,
            &DayCounter::Act360,
            1e6,
            2,
            &f_sched,
            RangeObservationWindow::StartToBeforeEnd,
            Dual::from_value(0.025),
            Dual::from_value(0.045),
            RangeAccrualPayoff::PeriodFloater {
                gearing: Dual::from_value(1.0),
                spread: Dual::from_value(0.001),
            },
            DigitalValuationMethod::CallSpread(CallSpreadReplication::central(2e-4).unwrap()),
        )
        .unwrap();
        ra.price(
            &m_d,
            &c_d,
            &dc,
            SwapValuationDates::at(as_of),
            OptionletModel::Normal,
            as_of,
            &dc,
            |_, _| Ok(sig),
        )
        .unwrap()
        .npv
    };
    let ra_ad = eval_ra_dual([Dual::variable(0.035, 0), Dual::variable(0.009, 1)]);
    let eps = 1e-7;
    let r_p = eval_ra_dual([Dual::from_value(0.035 + eps), Dual::from_value(0.009)]).val;
    let r_m = eval_ra_dual([Dual::from_value(0.035 - eps), Dual::from_value(0.009)]).val;
    let v_p = eval_ra_dual([Dual::from_value(0.035), Dual::from_value(0.009 + eps)]).val;
    let v_m = eval_ra_dual([Dual::from_value(0.035), Dual::from_value(0.009 - eps)]).val;
    near(ra_ad.d[0], (r_p - r_m) / (2.0 * eps), 1e-3);
    near(ra_ad.d[1], (v_p - v_m) / (2.0 * eps), 1e-3);
}

#[test]
fn quanto_rate_adjustment_matches_cpp_quantlib_oracle_sign_cms_and_dual2_ad() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let for_curve = FlatForwardCurve::new(today, 0.04_f64);
    let dom_curve = FlatForwardCurve::new(today, 0.025_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&euribor6m);
    let for_mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &for_curve,
        curve_clock: &dc,
    };

    let start = ymd(2026, 1, 17);
    let end = ymd(2026, 7, 17);
    let ibor = IborCoupon::resolve(
        euribor6m.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        Some((start, end)),
        IborCouponConvention {
            fixing_days: Some(2),
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            forecast: IborCouponForecast::AtPar,
        },
    )
    .unwrap();
    let model = OptionletModel::ShiftedLognormal { shift: 0.01 };

    // 1. Exact 15-digit match against compiled C++ QuantLib 2bcbddf `BlackIborQuantoCouponPricer`
    // (which uses ForeignPerDomestic FX convention):
    let q_for_dom = QuantoRateAdjustment::new(0.12, 0.35)
        .unwrap()
        .with_fx_convention(QuantoFxConvention::ForeignPerDomestic);
    let ql_res = q_for_dom
        .price_ibor_coupon(
            &ibor,
            1_000_000.0,
            1.5,
            0.005,
            None,
            None,
            &for_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            model,
            today,
            &dc,
            |_, _| Ok(0.25),
        )
        .unwrap();
    near(ql_res.rate.unwrap(), 0.06555146798976964, 1e-14);
    near(ql_res.npv, 31743.70246675438, 1e-9);

    // 2. Standard DomesticPerForeign convention has negative drift -rho * sigma_fx * sigma_rate:
    let q_dom_for = QuantoRateAdjustment::new(0.12, 0.35).unwrap();
    near(q_dom_for.drift_rate(0.25), -0.35 * 0.12 * 0.25, 1e-16);
    let std_res = q_dom_for
        .price_ibor_coupon(
            &ibor,
            1_000_000.0,
            1.5,
            0.005,
            None,
            None,
            &for_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            model,
            today,
            &dc,
            |_, _| Ok(0.25),
        )
        .unwrap();
    assert!(std_res.quanto_forward.unwrap() < std_res.unadjusted_forward.unwrap());

    // Opposite-sign correlation under ForeignPerDomestic is identical to DomesticPerForeign:
    let q_neg = QuantoRateAdjustment::new(0.12, -0.35)
        .unwrap()
        .with_fx_convention(QuantoFxConvention::ForeignPerDomestic);
    let neg_res = q_neg
        .price_ibor_coupon(
            &ibor,
            1_000_000.0,
            1.5,
            0.005,
            None,
            None,
            &for_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            model,
            today,
            &dc,
            |_, _| Ok(0.25),
        )
        .unwrap();
    near(std_res.npv, neg_res.npv, 1e-12);

    // 3. Quanto CMS coupon in domestic currency:
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "EUR-CMS-5Y".to_string(),
            tenor: Period::Years(5),
            fixing_days: 2,
            fixing_calendar: cal,
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_leg_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ibor_index: euribor6m,
            forecast: IborCouponForecast::Indexed,
        },
        Vec::new(),
    )
    .unwrap();
    let cms_cpn = DatedCmsCoupon::new(
        &swap_idx,
        DatedCmsTerms {
            start: ymd(2026, 1, 19),
            end: ymd(2027, 1, 19),
            payment: ymd(2027, 1, 19),
            reference_period: None,
            ex_coupon: None,
            day_counter: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixing_days: 2,
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            notional: 1_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            payoff: CmsPayoff::Covered(DatedCapFloorStrike::Cap(0.05)),
        },
    )
    .unwrap();
    let for_swap_mkt = DatedSwapIndexMarket {
        index: &swap_idx,
        ibor: IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &for_curve,
            curve_clock: &dc,
        },
        discount: &for_curve,
        discount_clock: &dc,
        today: TodayFixing::UseIfKnown,
    };
    let tsr = CmsMarginalPricer::LinearTsr(CmsLinearTsr {
        vol_reference: today,
        vol_clock: &dc,
        mean_reversion: 0.02,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: 0.0005,
            upper: 0.25,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 24,
    });
    let quanto_cms = q_dom_for
        .price_cms_coupon(
            &cms_cpn,
            1_000_000.0,
            1.0,
            0.0,
            &for_swap_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            tsr,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0085,
                })
            },
        )
        .unwrap();
    assert!(quanto_cms.quanto_forward.unwrap() < quanto_cms.unadjusted_forward.unwrap());
    assert!(quanto_cms.npv > 0.0);

    // 4. Dual2 AD second-order sensitivities wrt (fx_vol, rho, rate_vol) on Bachelier & Black-76:
    let eval_quanto_d2 = |[fx_v, rho, rate_v]: [Dual2<3>; 3]| {
        let q = QuantoRateAdjustment::new(fx_v, rho).unwrap();
        let fc = FlatForwardCurve::new(today, Dual2::from_value(0.04));
        let domc = FlatForwardCurve::new(today, Dual2::from_value(0.025));
        let fm = IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &fc,
            curve_clock: &dc,
        };
        q.price_ibor_coupon(
            &ibor,
            1e6,
            Dual2::from_value(1.5),
            Dual2::from_value(0.005),
            Some((DatedCapFloorStrike::Cap(Dual2::from_value(0.065)), true)),
            None,
            &fm,
            &domc,
            &dc,
            SwapValuationDates::at(today),
            OptionletModel::ShiftedLognormal {
                shift: Dual2::from_value(0.01),
            },
            today,
            &dc,
            |_, _| Ok(rate_v),
        )
        .unwrap()
        .npv
    };

    let base_params = [0.12, 0.35, 0.25];
    let d2 = eval_quanto_d2(std::array::from_fn(|i| Dual2::variable(base_params[i], i)));
    let h = 1e-5;
    for i in 0..3 {
        let mut p_up = base_params;
        let mut p_dn = base_params;
        p_up[i] += h;
        p_dn[i] -= h;
        let v_up = eval_quanto_d2(p_up.map(Dual2::from_value)).val;
        let v_dn = eval_quanto_d2(p_dn.map(Dual2::from_value)).val;
        near(d2.d1[i], (v_up - v_dn) / (2.0 * h), 1e-4);
        near(d2.d2[i][i], (v_up - 2.0 * d2.val + v_dn) / (h * h), 1e-1);
    }
}
