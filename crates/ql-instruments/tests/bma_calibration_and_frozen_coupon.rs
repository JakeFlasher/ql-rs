use ql_ad::Real;
use ql_curves::{
    BmaIndex, CalibratedCurveSystem, Compounding, DiscountCurve, FixingPolicy, FlatForwardCurve,
    IndexFixings, InterestRate, RateIndex, SingleCurveHelper, YieldTermStructure,
    bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    BmaPillarConvention, BmaRatioTriggerTerms, BmaTriggerJointState, DatedBmaSwap,
    DatedBmaSwapRateHelper, DatedBmaSwapTerms, DatedBondPrice, DatedFixedBond, DatedFraRateHelper,
    DatedFrozenBmaCoupon, DatedIborSwap, DatedIborSwapRateHelper, DatedIborSwapTerms,
    DatedOisRateHelper, DatedOisSwap, DatedOisTerms, DatedOvernightFuture, DatedSwapVariantError,
    FixedBondCurveHelper, FixedBondPayments, FraForecast, FrozenBmaPayoff, IndexMarket,
    OvernightAveraging, OvernightConvention, OvernightFutureRateHelper, SwapPayment, SwapType,
    SwapValuationDates,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, Thirty360Convention,
};
use std::sync::Arc;

#[test]
fn paired_dated_fra_helpers_and_single_fra_quote_curvature_match_exact_holdout() {
    let t = Date::from_ymd(2025, 1, 3).unwrap();
    let idx = Arc::new(
        RateIndex::ibor(
            "Dated joint 3m",
            Period::Months(3),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            Bdc::Unadjusted,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    );

    // Single 90d FRA control (q = 0.04, N = $1m): P = N/(1 + 0.25 q)
    let h_single = DatedFraRateHelper::dated(
        idx.clone(),
        t,
        t.add_days(90),
        FraForecast::Par,
        DayCounter::Act365Fixed,
        0.04,
    )
    .unwrap();
    let sys_single = CalibratedCurveSystem::from_single_curve_helpers(t, &[&h_single]).unwrap();
    let (p1, dv1, g1) = sys_single
        .try_value_par_dv01_and_gamma(|nodes| nodes[0] * 1_000_000.0)
        .unwrap();
    assert!((p1 - 1_000_000.0 / 1.01).abs() < 1e-9);
    assert!((dv1[0] - (-245_074.012_351_730_23)).abs() < 1e-8);
    assert!((g1[(0, 0)] - 121_323.768_490_955_55).abs() < 1e-8);

    // Paired 90d / 85d FRA holdout: (0.04, 0.07) and (-0.02, 0.03)
    let build = |q: [f64; 2]| {
        let h0 = DatedFraRateHelper::dated(
            idx.clone(),
            t,
            t.add_days(90),
            FraForecast::Par,
            DayCounter::Act365Fixed,
            q[0],
        )
        .unwrap();
        let h1 = DatedFraRateHelper::dated(
            idx.clone(),
            t.add_days(90),
            t.add_days(175),
            FraForecast::Par,
            DayCounter::Act365Fixed,
            q[1],
        )
        .unwrap();
        CalibratedCurveSystem::from_single_curve_helpers(t, &[&h0, &h1]).unwrap()
    };

    let cases = [
        (
            [0.04, 0.07],
            974_000.938_828_68,
            [-241_089.341_294_23, -226_233.310_016_23],
            [
                [119_351.159_056_55, 55_998.344_063_42],
                [55_998.344_063_42, 105_095.402_931_43],
            ],
        ),
        (
            [-0.02, 0.03],
            997_956.268_724_67,
            [-250_742.781_086_60, -233_971.266_974_48],
            [
                [126_001.397_530_96, 58_786.750_496_10],
                [58_786.750_496_10, 109_709.323_915_77],
            ],
        ),
    ];

    for (quotes, exp_price, exp_delta, exp_gamma) in cases {
        let sys = build(quotes);
        let (price, delta, gamma) = sys
            .try_value_par_dv01_and_gamma(|nodes| nodes[1] * 1_000_000.0)
            .unwrap();
        let (price_inf, delta_inf, gamma_inf) =
            sys.value_par_dv01_and_gamma(|nodes| nodes[1] * 1_000_000.0);

        assert!((price - exp_price).abs() < 1e-7);
        assert!((price_inf - price).abs() < 1e-12);
        for i in 0..2 {
            assert!((delta[i] - exp_delta[i]).abs() < 1e-7);
            assert!((delta_inf[i] - delta[i]).abs() < 1e-10);
            for j in 0..2 {
                assert!(
                    (gamma[(i, j)] - exp_gamma[i][j]).abs() < 1e-6,
                    "gamma[({i},{j})]: {} vs {}",
                    gamma[(i, j)],
                    exp_gamma[i][j]
                );
                assert!((gamma_inf[(i, j)] - gamma[(i, j)]).abs() < 1e-10);
            }
        }
        let cross = sys
            .try_directional_quote_hessian(|nodes| nodes[1] * 1_000_000.0, &[1.0, 0.0], &[0.0, 1.0])
            .unwrap();
        assert!((cross - exp_gamma[0][1]).abs() < 1e-8);
    }
}

#[test]
fn four_pillar_dated_bma_swap_rate_helper_reproduces_quantlib_ois_active_pillars_and_zero_swap_hessian()
 {
    let t = Date::from_ymd(2025, 1, 3).unwrap();
    let day = |d: Date| d.days() - t.days();
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let bma_index = BmaIndex::new();
    let funding_index = Arc::new(
        RateIndex::ibor(
            "CONTROL3M",
            Period::Months(3),
            cal.clone(),
            2,
            Bdc::ModifiedFollowing,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let funding_hist = IndexFixings::try_new(&funding_index, vec![(t, 0.052)]).unwrap();
    let bma_hist =
        IndexFixings::try_new(bma_index.as_rate_index(), vec![(t.add_days(-1), 0.081)]).unwrap();

    let curve_days = [90, 270, 540, 1100];
    let make_curve = |dfs: &[f64]| -> Arc<dyn YieldTermStructure<f64>> {
        Arc::new(DiscountCurve::new(
            t,
            curve_days.iter().map(|&x| x as f64 / 365.0).collect(),
            dfs.to_vec(),
        ))
    };
    let funding_curve = make_curve(&[0.987, 0.958, 0.932, 0.86]);
    let collateral_curve = make_curve(&[0.999, 0.994, 0.981, 0.965]);

    let quotes = [0.64, 0.72, 0.69, 0.80];
    let tenors = [3, 6, 12, 24];
    let start = t.add_days(4);

    let mut base_helpers = Vec::new();
    for (&quote, &ten) in quotes.iter().zip(&tenors) {
        let end0 = start.add_period(Period::Months(ten), false);
        let mk_sched = |m| {
            ScheduleBuilder::new(start, end0, Period::Months(m), cal.clone())
                .convention(Bdc::ModifiedFollowing)
                .termination_convention(Bdc::ModifiedFollowing)
                .rule(DateGenerationRule::Backward)
                .try_build()
                .unwrap()
        };
        let pay = SwapPayment {
            calendar: &cal,
            convention: Bdc::ModifiedFollowing,
            lag_business_days: 0,
        };
        let swap = DatedBmaSwap::from_schedules(
            &mk_sched(6),
            &mk_sched(3),
            DatedBmaSwapTerms {
                side: SwapType::Payer,
                notional: 1.0e7,
                bma_index: bma_index.clone(),
                funding_index: funding_index.clone(),
                bma_tenor: Period::Months(6),
                funding_tenor: Period::Months(3),
                bma_clock: DayCounter::ActActIsda,
                funding_clock: DayCounter::Act360,
                bma_payment: pay,
                funding_payment: pay,
                ibor_convention: Default::default(),
                overnight_convention: Default::default(),
            },
        )
        .unwrap();
        let helper = DatedBmaSwapRateHelper::try_new(
            swap,
            t,
            bma_hist.clone(),
            FixingPolicy::default(),
            dc.clone(),
            funding_hist.clone(),
            FixingPolicy::default(),
            funding_curve.clone(),
            dc.clone(),
            BmaPillarConvention::LatestRelevantDate,
            quote,
        )
        .unwrap();
        base_helpers.push(helper);
    }

    // 1. Source-compatible QuantLib convention (funding-as-discount, pillars 97, 188, 377, 741)
    let ql_pillar_days: Vec<i32> = base_helpers.iter().map(|h| day(h.pillar_date())).collect();
    assert_eq!(ql_pillar_days, vec![97, 188, 377, 741]);
    let ql_refs: Vec<&dyn SingleCurveHelper> = base_helpers
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect();
    let ql_curve = bootstrap_piecewise_curve_helpers(t, &ql_refs).unwrap();
    let expected_ql_dfs = [
        0.991_358_590_739_332_7,
        0.979_289_059_156_686_8,
        0.963_465_807_662_181,
        0.923_125_425_587_859_4,
    ];
    for i in 0..4 {
        assert!((ql_curve.discounts[i] - expected_ql_dfs[i]).abs() < 1e-14);
        let v = base_helpers[i]
            .price_swap(&ql_curve, base_helpers[i].quote(), 0.0)
            .unwrap();
        assert!(v.npv.abs() < 1e-9);
        assert!((v.fair_funding_fraction.unwrap() - quotes[i]).abs() < 1e-14);
    }

    // 2. Independent OIS collateral (pillars 97, 188, 377, 741; 2y DF = 0.92354512836630)
    let ois_helpers: Vec<DatedBmaSwapRateHelper> = base_helpers
        .iter()
        .map(|h| {
            h.clone()
                .with_discount_curve(collateral_curve.clone(), dc.clone())
                .unwrap()
        })
        .collect();
    assert_eq!(
        ois_helpers
            .iter()
            .map(|h| day(h.pillar_date()))
            .collect::<Vec<_>>(),
        vec![97, 188, 377, 741]
    );
    // Repricing OIS-discounted swaps on the un-recalibrated funding-discounted BMA curve misprices 2y by -$4,417.20!
    let stale_2y = ois_helpers[3]
        .price_swap(&ql_curve, ois_helpers[3].quote(), 0.0)
        .unwrap();
    assert!((stale_2y.npv - (-4_417.204_688_28)).abs() < 1e-5);

    let ois_refs: Vec<&dyn SingleCurveHelper> = ois_helpers
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect();
    let ois_sys = CalibratedCurveSystem::from_single_curve_helpers(t, &ois_refs).unwrap();
    let ois_curve = &ois_sys.curves[0];
    let expected_ois_dfs = [
        0.991_358_590_739_332_7,
        0.979_408_869_353_252_2,
        0.963_610_781_644_814_3,
        0.923_545_128_366_302_9,
    ];
    for i in 0..4 {
        assert!((ois_curve.discounts[i] - expected_ois_dfs[i]).abs() < 1e-14);
        let v = ois_helpers[i]
            .price_swap(ois_curve, ois_helpers[i].quote(), 0.0)
            .unwrap();
        assert!(v.npv.abs() < 1e-9);
    }

    // 3. LastActiveObservationMaturity pillar convention (97, 188, 370, 734)
    let active_helpers: Vec<DatedBmaSwapRateHelper> = ois_helpers
        .iter()
        .map(|h| {
            h.clone()
                .with_pillar_convention(BmaPillarConvention::LastActiveObservationMaturity)
                .unwrap()
        })
        .collect();
    assert_eq!(
        active_helpers
            .iter()
            .map(|h| day(h.pillar_date()))
            .collect::<Vec<_>>(),
        vec![97, 188, 370, 734]
    );
    let active_refs: Vec<&dyn SingleCurveHelper> = active_helpers
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect();
    let active_curve = bootstrap_piecewise_curve_helpers(t, &active_refs).unwrap();
    let expected_active_dfs = [
        0.991_358_590_739_332_7,
        0.979_408_869_353_252_2,
        0.964_191_326_220_541_9,
        0.924_300_205_631_797_3,
    ];
    for i in 0..4 {
        assert!((active_curve.discounts[i] - expected_active_dfs[i]).abs() < 1e-14);
        let v = active_helpers[i]
            .price_swap(&active_curve, active_helpers[i].quote(), 0.0)
            .unwrap();
        assert!(v.npv.abs() < 1e-9);
    }

    // 4. Held off-market 2y BMA swap (g = 0.77, spread = 0.00125) is strictly affine in municipal quotes:
    //    exact quote Hessian is identically 0.0 (vs legacy -99,585.32).
    let ois_times = ois_curve.times.clone();
    let held_pricer = |vars: &[ql_ad::TapeVar<f64>]| {
        let ad_muni = DiscountCurve::new(t, ois_times.clone(), vars.to_vec());
        ois_helpers[3]
            .price_swap(
                &ad_muni,
                ql_ad::TapeVar::from_f64(0.77),
                ql_ad::TapeVar::from_f64(0.00125),
            )
            .unwrap()
            .npv
    };
    let (held_pv, held_dv01, held_gamma) =
        ois_sys.try_value_par_dv01_and_gamma(held_pricer).unwrap();
    let (_, _, held_gamma_inf) = ois_sys.value_par_dv01_and_gamma(held_pricer);
    assert!((held_pv - (-4_033.922_612_631_111_4)).abs() < 1e-8);
    assert!(held_dv01[0].abs() < 1e-8);
    assert!(held_dv01[1].abs() < 1e-8);
    assert!(held_dv01[2].abs() < 1e-8);
    assert!((held_dv01[3] - (-968_490.187_382_376_5)).abs() < 1e-6);
    for i in 0..4 {
        for j in 0..4 {
            assert!(
                held_gamma[(i, j)].abs() < 1e-8,
                "expected zero swap gamma at ({i},{j}), got {}",
                held_gamma[(i, j)]
            );
            assert!(held_gamma_inf[(i, j)].abs() < 1e-8);
        }
    }

    // 5. Non-zero curvature control on $1m * D_m(741d) (independent.log h=1e-4 shock & Richardson rebuild)
    let (zcb_pv, zcb_dv01, zcb_gamma) = ois_sys
        .try_value_par_dv01_and_gamma(|vars| vars[3] * 1_000_000.0)
        .unwrap();
    let exp_zcb_dv_h1e4 = [
        -821.648_095_076_435_6,
        170.426_696_631_649_9,
        1_563.767_053_077_973_5,
        -93_174.863_714_346_78,
    ];
    let exp_zcb_diag_gamma_h1e4 = [
        28.153_168_392_503_576,
        92.928_530_150_388_64,
        164.128_763_060_452_9,
        9_580.735_758_935_81,
    ];
    let eval_zcb = |qs: [f64; 4]| {
        let bumped: Vec<DatedBmaSwapRateHelper> = ois_helpers
            .iter()
            .zip(qs)
            .map(|(h, q)| h.clone().with_quote(q).unwrap())
            .collect();
        let refs: Vec<&dyn SingleCurveHelper> =
            bumped.iter().map(|h| h as &dyn SingleCurveHelper).collect();
        bootstrap_piecewise_curve_helpers(t, &refs)
            .unwrap()
            .discounts[3]
            * 1_000_000.0
    };
    let step = 2e-3;
    for i in 0..4 {
        assert!((zcb_dv01[i] - exp_zcb_dv_h1e4[i]).abs() < 1e-3);
        assert!((zcb_gamma[(i, i)] - exp_zcb_diag_gamma_h1e4[i]).abs() < 5e-3);
        for j in i..4 {
            let raw = |s: f64| {
                if i == j {
                    let mut qp = quotes;
                    let mut qm = quotes;
                    qp[i] += s;
                    qm[i] -= s;
                    (eval_zcb(qp) + eval_zcb(qm) - 2.0 * zcb_pv) / (s * s)
                } else {
                    let (mut pp, mut pm, mut mp, mut mm) = (quotes, quotes, quotes, quotes);
                    pp[i] += s;
                    pp[j] += s;
                    pm[i] += s;
                    pm[j] -= s;
                    mp[i] -= s;
                    mp[j] += s;
                    mm[i] -= s;
                    mm[j] -= s;
                    (eval_zcb(pp) - eval_zcb(pm) - eval_zcb(mp) + eval_zcb(mm)) / (4.0 * s * s)
                }
            };
            let rich = (4.0 * raw(0.5 * step) - raw(step)) / 3.0;
            assert!(
                (zcb_gamma[(i, j)] - rich).abs() < 5e-2,
                "zcb_gamma[({i},{j})]: exact={} rich={rich}",
                zcb_gamma[(i, j)]
            );
        }
    }
}

#[test]
fn dated_bma_swap_rate_helper_rejects_invalid_quotes_daily_spread_all_fixed_and_zero_funding() {
    let t = Date::from_ymd(2025, 1, 3).unwrap();
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let bma_index = BmaIndex::new();
    let sofr = Arc::new(RateIndex::sofr());
    let sofr_cal = Arc::new(sofr.fixing_calendar().clone());
    let start = t.add_days(4);
    let end = start.add_period(Period::Months(3), false);

    let bma_sch = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .convention(Bdc::ModifiedFollowing)
        .try_build()
        .unwrap();
    let sofr_sch = ScheduleBuilder::new(start, end, Period::Months(3), sofr_cal.clone())
        .convention(Bdc::ModifiedFollowing)
        .try_build()
        .unwrap();
    let pay_bma = SwapPayment {
        calendar: &cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 0,
    };
    let pay_sofr = SwapPayment {
        calendar: &sofr_cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 0,
    };

    // 1. Reject daily_funding_spread == true
    let daily_spread_swap = DatedBmaSwap::from_schedules(
        &bma_sch,
        &sofr_sch,
        DatedBmaSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            bma_index: bma_index.clone(),
            funding_index: sofr.clone(),
            bma_tenor: Period::Months(3),
            funding_tenor: Period::Months(3),
            bma_clock: DayCounter::ActActIsda,
            funding_clock: DayCounter::Act360,
            bma_payment: pay_bma,
            funding_payment: pay_sofr,
            ibor_convention: Default::default(),
            overnight_convention: OvernightConvention {
                averaging: OvernightAveraging::Compounded,
                lookback_days: None,
                lockout_days: 0,
                observation_shift: false,
                daily_spread: true,
            },
        },
    )
    .unwrap();
    let flat_pos: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(t, 0.04));
    assert!(
        DatedBmaSwapRateHelper::try_new(
            daily_spread_swap,
            t,
            IndexFixings::empty(bma_index.as_rate_index()),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            IndexFixings::empty(&sofr),
            FixingPolicy::default(),
            flat_pos.clone(),
            DayCounter::Act365Fixed,
            BmaPillarConvention::LatestRelevantDate,
            0.70,
        )
        .is_err()
    );

    // Build standard valid swap for remaining negative controls
    let valid_swap = DatedBmaSwap::from_schedules(
        &bma_sch,
        &sofr_sch,
        DatedBmaSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            bma_index: bma_index.clone(),
            funding_index: sofr.clone(),
            bma_tenor: Period::Months(3),
            funding_tenor: Period::Months(3),
            bma_clock: DayCounter::ActActIsda,
            funding_clock: DayCounter::Act360,
            bma_payment: pay_bma,
            funding_payment: pay_sofr,
            ibor_convention: Default::default(),
            overnight_convention: Default::default(),
        },
    )
    .unwrap();

    // 2. Reject non-finite quote
    assert!(
        DatedBmaSwapRateHelper::try_new(
            valid_swap.clone(),
            t,
            IndexFixings::empty(bma_index.as_rate_index()),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            IndexFixings::empty(&sofr),
            FixingPolicy::default(),
            flat_pos.clone(),
            DayCounter::Act365Fixed,
            BmaPillarConvention::LatestRelevantDate,
            f64::NAN,
        )
        .is_err()
    );

    // 3. Reject zero funding denominator (zero forward rate + no positive fixings)
    let flat_zero: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(t, 0.0));
    assert!(
        DatedBmaSwapRateHelper::try_new(
            valid_swap.clone(),
            t,
            IndexFixings::empty(bma_index.as_rate_index()),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            IndexFixings::empty(&sofr),
            FixingPolicy::default(),
            flat_zero,
            DayCounter::Act365Fixed,
            BmaPillarConvention::LatestRelevantDate,
            0.70,
        )
        .is_err()
    );

    // 4. Reject all-known historical BMA resets (e.g. payment lagging 5bd after accrual end, valued after last fixing)
    let lagged_pay_bma = SwapPayment {
        calendar: &cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 5,
    };
    let lagged_pay_sofr = SwapPayment {
        calendar: &sofr_cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 5,
    };
    let lagged_swap = DatedBmaSwap::from_schedules(
        &bma_sch,
        &sofr_sch,
        DatedBmaSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            bma_index: bma_index.clone(),
            funding_index: sofr.clone(),
            bma_tenor: Period::Months(3),
            funding_tenor: Period::Months(3),
            bma_clock: DayCounter::ActActIsda,
            funding_clock: DayCounter::Act360,
            bma_payment: lagged_pay_bma,
            funding_payment: lagged_pay_sofr,
            ibor_convention: Default::default(),
            overnight_convention: Default::default(),
        },
    )
    .unwrap();
    let end_actual = lagged_swap.bma_leg()[0].accrual_end();
    let bma_all_known = IndexFixings::try_new(
        bma_index.as_rate_index(),
        lagged_swap.bma_leg()[0]
            .resets()
            .iter()
            .map(|r| (r.fixing_date, 0.03))
            .collect(),
    )
    .unwrap();
    let sofr_all_known = IndexFixings::try_new(
        &sofr,
        (t.days()..=end_actual.days())
            .map(Date::from_days)
            .filter(|&d| sofr.is_valid_fixing_date(d))
            .map(|d| (d, 0.04))
            .collect(),
    )
    .unwrap();
    assert!(
        DatedBmaSwapRateHelper::try_new(
            lagged_swap,
            end_actual,
            bma_all_known,
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            sofr_all_known,
            FixingPolicy::default(),
            Arc::new(FlatForwardCurve::new(end_actual, 0.04)),
            DayCounter::Act365Fixed,
            BmaPillarConvention::LatestRelevantDate,
            0.70,
        )
        .is_err()
    );
}

#[test]
fn frozen_bma_trigger_cannot_be_fixed_after_payment() {
    let start = Date::from_ymd(2025, 1, 2).unwrap();
    let payment = Date::from_ymd(2025, 2, 6).unwrap();
    let resolve = |trigger_fixing_date| {
        DatedFrozenBmaCoupon::resolve(
            BmaIndex::sifma(),
            start,
            payment,
            payment,
            1e6,
            DayCounter::Act360,
            None,
            6,
            FrozenBmaPayoff::RatioTriggered(BmaRatioTriggerTerms {
                trigger_index: Arc::new(RateIndex::sofr()),
                trigger_fixing_date,
                unconditional_trigger_cap: Some(0.0335),
                max_bma_to_trigger_ratio: 0.72,
                coupon_rate: 0.05,
                fallback_rate: 0.0,
            }),
        )
    };
    assert!(resolve(payment).is_ok());
    assert!(matches!(
        resolve(payment.add_days(1)),
        Err(DatedSwapVariantError::InvalidTerms)
    ));
}

#[test]
fn fannie_mae_31398acb6_suspended_bma_coupon_and_joint_law_controls() {
    let bma = BmaIndex::sifma();
    let usd_libor = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let start = Date::from_ymd(2007, 6, 14).unwrap();
    let end = Date::from_ymd(2007, 9, 14).unwrap();
    let libor_fix_date = usd_libor.fixing_date(start).unwrap();
    let notional = 176_000_000.0;
    let dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);

    let trigger_terms = BmaRatioTriggerTerms {
        trigger_index: usd_libor.clone(),
        trigger_fixing_date: libor_fix_date,
        unconditional_trigger_cap: Some(0.0335),
        max_bma_to_trigger_ratio: 0.72,
        coupon_rate: 0.077,
        fallback_rate: 0.0,
    };

    let frozen_coupon = DatedFrozenBmaCoupon::resolve(
        bma.clone(),
        start,
        end,
        end,
        notional,
        dc.clone(),
        None,
        6,
        FrozenBmaPayoff::RatioTriggered(trigger_terms.clone()),
    )
    .unwrap();
    assert_eq!(
        frozen_coupon.suspension_start(),
        Date::from_ymd(2007, 9, 6).unwrap()
    );
    assert_eq!(
        frozen_coupon.last_pre_suspension_fixing_date(),
        Date::from_ymd(2007, 8, 29).unwrap()
    );
    assert!((frozen_coupon.accrual_fraction() - 0.25).abs() < 1e-15);

    // §8(d) rolls Thursday resets independently of Wednesday determinations.
    // July 4 was closed, so July 5 both sets the rate and starts its seven days.
    let july5 = Date::from_ymd(2007, 7, 5).unwrap();
    let reset = frozen_coupon
        .resets()
        .iter()
        .find(|r| r.raw_fixing_date == july5)
        .unwrap();
    assert_eq!((reset.active_start, reset.days), (july5, 7));
    let tie = 0.72 * 0.0375_f64;
    let pay = 3_388_000.;
    for (libor, base, on_july5, expected) in [
        (0.05, 0.0357, 0.04, 0.), // (85 * 0.0357 + 7 * 0.04) / 92 > 0.036
        (0.0375, tie, tie, pay),
        (0.0375, tie, tie.next_down(), pay),
        (0.0375, tie, tie.next_up(), 0.),
        (0.0375, f64::MAX, f64::MAX, 0.),
    ] {
        let th = IndexFixings::try_new(&usd_libor, vec![(libor_fix_date, libor)]).unwrap();
        let history = IndexFixings::try_new(
            bma.as_rate_index(),
            frozen_coupon
                .resets()
                .iter()
                .map(|r| {
                    (
                        r.raw_fixing_date,
                        if r.raw_fixing_date == july5 {
                            on_july5
                        } else {
                            base
                        },
                    )
                })
                .collect(),
        )
        .unwrap();
        let policy = FixingPolicy::default();
        let trigger = Some((&th, policy));
        let realized = frozen_coupon
            .realized_value(end, &history, policy, trigger)
            .unwrap();
        assert_eq!(realized.amount, expected);
        if base == on_july5 {
            let market = IndexMarket {
                as_of: end,
                history: &history,
                forward: &FlatForwardCurve::new(end, 0.),
                policy,
                curve_clock: &DayCounter::Act365Fixed,
            };
            let ordinary = ql_instruments::AverageBmaCoupon::resolve(
                bma.clone(),
                start,
                end,
                end,
                dc.clone(),
                None,
            )
            .unwrap();
            assert_eq!(ordinary.average_rate(&market), Ok(base));
            assert_eq!(frozen_coupon.frozen_average_rate(&market), Ok(base));
        }
        let state = BmaTriggerJointState {
            probability: 1.,
            trigger_rate: libor,
            unfixed_bma_rate: base,
        };
        for date in [july5.add_days(1), end] {
            let v = frozen_coupon
                .expected_value_with_joint_law(date, &history, policy, trigger, &[state])
                .unwrap();
            assert_eq!(v, realized);
        }
    }

    let unfrozen_coupon = DatedFrozenBmaCoupon::resolve(
        bma.clone(),
        start,
        end,
        end,
        notional,
        dc.clone(),
        None,
        0,
        FrozenBmaPayoff::RatioTriggered(trigger_terms),
    )
    .unwrap();

    // Populate synthetic historical fixings: 0.0357 prior to Sep 5 2007, 0.045 in the suspension window.
    let sep5 = Date::from_ymd(2007, 9, 5).unwrap();
    let mut bma_obs: Vec<(Date, f64)> = unfrozen_coupon
        .resets()
        .iter()
        .map(|r| {
            let rate = if r.raw_fixing_date >= sep5 {
                0.045
            } else {
                0.0357
            };
            (r.raw_fixing_date, rate)
        })
        .collect();
    bma_obs.sort_by_key(|&(d, _)| d);
    bma_obs.dedup_by_key(|(d, _)| *d);
    let bma_hist = IndexFixings::try_new(bma.as_rate_index(), bma_obs).unwrap();
    let libor_hist = IndexFixings::try_new(&usd_libor, vec![(libor_fix_date, 0.05)]).unwrap();

    let eval_date = Date::from_ymd(2007, 9, 17).unwrap();
    let res_frozen = frozen_coupon
        .realized_value(
            eval_date,
            &bma_hist,
            FixingPolicy::default(),
            Some((&libor_hist, FixingPolicy::default())),
        )
        .unwrap();
    let res_unfrozen = unfrozen_coupon
        .realized_value(
            eval_date,
            &bma_hist,
            FixingPolicy::default(),
            Some((&libor_hist, FixingPolicy::default())),
        )
        .unwrap();

    assert!((res_frozen.average_bma_rate - 0.0357).abs() < 1e-15);
    assert!((res_frozen.amount - 3_388_000.0).abs() < 1e-9);
    assert!((res_unfrozen.average_bma_rate - 0.036_508_695_652_173_92).abs() < 1e-15);
    assert_eq!(res_unfrozen.amount, 0.0);

    // Mid-suspension valuation on 2007-09-06: Aug 29 fixing is already observed, so the 6bd
    // frozen coupon is deterministically locked at $3,388,000 without needing Sep 5 / Sep 12!
    let mid_susp = Date::from_ymd(2007, 9, 6).unwrap();
    let locked_mid = frozen_coupon
        .realized_value(
            mid_susp,
            &bma_hist,
            FixingPolicy::default(),
            Some((&libor_hist, FixingPolicy::default())),
        )
        .unwrap();
    assert!((locked_mid.amount - 3_388_000.0).abs() < 1e-9);

    // Future valuation on 2007-05-15 (pricing date):
    // 1) Marginal curves alone MUST return MissingJointLaw on the digital triggered coupon.
    let pricing_date = Date::from_ymd(2007, 5, 15).unwrap();
    let empty_bma = IndexFixings::empty(bma.as_rate_index());
    let empty_libor = IndexFixings::empty(&usd_libor);
    let flat_bma = FlatForwardCurve::new(pricing_date, 0.035);
    let flat_libor = FlatForwardCurve::new(pricing_date, 0.05);
    let mkt_bma = IndexMarket {
        as_of: pricing_date,
        history: &empty_bma,
        policy: FixingPolicy::default(),
        forward: &flat_bma,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mkt_libor = IndexMarket {
        as_of: pricing_date,
        history: &empty_libor,
        policy: FixingPolicy::default(),
        forward: &flat_libor,
        curve_clock: &DayCounter::Act365Fixed,
    };
    assert_eq!(
        frozen_coupon.value_from_marginal_markets(&mkt_bma, Some(&mkt_libor)),
        Err(DatedSwapVariantError::MissingJointLaw)
    );

    // 2) Pure linear frozen-average coupon DOES project cleanly from the BMA curve!
    let linear_frozen = DatedFrozenBmaCoupon::resolve(
        bma.clone(),
        start,
        end,
        end,
        notional,
        dc,
        None,
        6,
        FrozenBmaPayoff::Linear {
            gearing: 1.0,
            spread: 0.0,
        },
    )
    .unwrap();
    let lin_val = linear_frozen
        .value_from_marginal_markets::<f64, _, FlatForwardCurve<f64>>(&mkt_bma, None)
        .unwrap();
    assert!(lin_val.amount > 0.0 && lin_val.amount.is_finite());

    // 3) Explicit joint scenario law: identical marginals L ~ Unif{0.04, 0.06} and B ~ Unif{0.02, 0.04}
    //    yield $3,388,000 under concordant coupling vs $1,694,000 under anticoncordant coupling!
    let concordant = [
        BmaTriggerJointState {
            probability: 0.5,
            trigger_rate: 0.04,
            unfixed_bma_rate: 0.02,
        },
        BmaTriggerJointState {
            probability: 0.5,
            trigger_rate: 0.06,
            unfixed_bma_rate: 0.04,
        },
    ];
    let anticoncordant = [
        BmaTriggerJointState {
            probability: 0.5,
            trigger_rate: 0.04,
            unfixed_bma_rate: 0.04,
        },
        BmaTriggerJointState {
            probability: 0.5,
            trigger_rate: 0.06,
            unfixed_bma_rate: 0.02,
        },
    ];

    let exp_together = frozen_coupon
        .expected_value_with_joint_law(
            pricing_date,
            &empty_bma,
            FixingPolicy::default(),
            Some((&empty_libor, FixingPolicy::default())),
            &concordant,
        )
        .unwrap();
    let exp_opposite = frozen_coupon
        .expected_value_with_joint_law(
            pricing_date,
            &empty_bma,
            FixingPolicy::default(),
            Some((&empty_libor, FixingPolicy::default())),
            &anticoncordant,
        )
        .unwrap();
    assert!((exp_together.amount - 3_388_000.0).abs() < 1e-9);
    assert!((exp_opposite.amount - 1_694_000.0).abs() < 1e-9);

    let pv_opposite = frozen_coupon
        .pv_with_joint_law(
            pricing_date,
            &empty_bma,
            FixingPolicy::default(),
            Some((&empty_libor, FixingPolicy::default())),
            &anticoncordant,
            &flat_libor,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(pricing_date),
        )
        .unwrap();
    let expected_df = flat_libor.discount_factor(DayCounter::Act365Fixed.year_fraction(
        pricing_date,
        end,
        None,
        None,
    ));
    assert!((pv_opposite - 1_694_000.0 * expected_df).abs() < 1e-8);
}

#[test]
fn overnight_future_ois_ibor_swap_and_fixed_bond_helpers_deliver_exact_quote_hessians() {
    let as_of = Date::from_ymd(2024, 6, 21).unwrap();
    let sofr = Arc::new(RateIndex::sofr());
    let cal = Arc::new(BitsetCalendar::us_sofr());

    // 1. Mixed price-points OvernightFutureRateHelper + decimal-rate DatedOisRateHelper strip
    let build_sofr = |q: [f64; 2]| {
        let fut = DatedOvernightFuture::try_new(
            sofr.clone(),
            Date::from_ymd(2024, 7, 1).unwrap(),
            Date::from_ymd(2024, 10, 1).unwrap(),
            OvernightAveraging::Compounded,
        )
        .unwrap();
        let h_fut = OvernightFutureRateHelper::try_new(
            fut,
            as_of,
            IndexFixings::empty(&sofr),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            q[0],
            0.0,
        )
        .unwrap();

        let ois_start = Date::from_ymd(2024, 7, 1).unwrap();
        let ois_end = Date::from_ymd(2025, 7, 1).unwrap();
        let ois_sch = ScheduleBuilder::new(ois_start, ois_end, Period::Years(1), cal.clone())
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
        let ois = DatedOisSwap::from_schedules(
            &ois_sch,
            &ois_sch,
            DatedOisTerms {
                side: SwapType::Payer,
                notional: 1.0,
                index: sofr.clone(),
                fixed_tenor: Period::Years(1),
                overnight_tenor: Period::Years(1),
                fixed_clock: DayCounter::Act360,
                overnight_clock: DayCounter::Act360,
                fixed_payment: pay,
                overnight_payment: pay,
                overnight_convention: OvernightConvention::default(),
            },
        )
        .unwrap();
        let h_ois = DatedOisRateHelper::try_new(
            ois,
            as_of,
            IndexFixings::empty(&sofr),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            0.0,
            q[1],
        )
        .unwrap();
        CalibratedCurveSystem::from_single_curve_helpers(as_of, &[&h_fut, &h_ois]).unwrap()
    };

    let q_sofr = [96.25, 0.041];
    let sys_sofr = build_sofr(q_sofr);
    let sofr_times = sys_sofr.curves[0].times.clone();
    let pricer_sofr = |nodes: &[ql_ad::TapeVar<f64>]| {
        let c = DiscountCurve::new(as_of, sofr_times.clone(), nodes.to_vec());
        c.discount_factor(0.65) * 1_000_000.0
    };
    let (v0, _, g_sofr) = sys_sofr.try_value_par_dv01_and_gamma(pricer_sofr).unwrap();
    let eval_sofr = |q: [f64; 2]| build_sofr(q).curves[0].discount_factor(0.65) * 1_000_000.0;
    let (h0, h1) = (0.02, 2e-4);
    let fd00 = (eval_sofr([q_sofr[0] + h0, q_sofr[1]]) + eval_sofr([q_sofr[0] - h0, q_sofr[1]])
        - 2.0 * v0)
        / (h0 * h0);
    let fd01 = (eval_sofr([q_sofr[0] + h0, q_sofr[1] + h1])
        - eval_sofr([q_sofr[0] + h0, q_sofr[1] - h1])
        - eval_sofr([q_sofr[0] - h0, q_sofr[1] + h1])
        + eval_sofr([q_sofr[0] - h0, q_sofr[1] - h1]))
        / (4.0 * h0 * h1);
    let fd11 = (eval_sofr([q_sofr[0], q_sofr[1] + h1]) + eval_sofr([q_sofr[0], q_sofr[1] - h1])
        - 2.0 * v0)
        / (h1 * h1);
    assert!((g_sofr[(0, 0)] - fd00).abs() < 1e-3);
    assert!((g_sofr[(0, 1)] - fd01).abs() < 1e-1);
    assert!((g_sofr[(1, 1)] - fd11).abs() < 5.0);

    // 2. DatedIborSwapRateHelper + FixedBondCurveHelper exact quote Hessians
    let euribor = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let t_cal = Arc::new(BitsetCalendar::target());
    let start_i = Date::from_ymd(2024, 6, 25).unwrap();
    let end_i = Date::from_ymd(2025, 6, 25).unwrap();
    let sch_i = |m| {
        ScheduleBuilder::new(start_i, end_i, Period::Months(m), t_cal.clone())
            .convention(Bdc::ModifiedFollowing)
            .termination_convention(Bdc::ModifiedFollowing)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap()
    };
    let pay_i = SwapPayment {
        calendar: &t_cal,
        convention: Bdc::ModifiedFollowing,
        lag_business_days: 0,
    };
    let ibor_swap = DatedIborSwap::from_schedules(
        &sch_i(12),
        &sch_i(6),
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1.0,
            index: euribor.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay_i,
            float_payment: pay_i,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let bond_sch = ScheduleBuilder::new(
        start_i,
        Date::from_ymd(2026, 6, 25).unwrap(),
        Period::Years(1),
        t_cal.clone(),
    )
    .convention(Bdc::Unadjusted)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let bond = DatedFixedBond::from_schedule(
        &bond_sch,
        Period::Years(1),
        InterestRate::try_new(0.04, DayCounter::Act365Fixed, Compounding::Simple).unwrap(),
        100.0,
        FixedBondPayments {
            calendar: &t_cal,
            convention: Bdc::Following,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemption_per_100: 100.0,
        },
    )
    .unwrap();

    let build_mixed = |q: [f64; 2]| {
        let h_ibor = DatedIborSwapRateHelper::try_new(
            ibor_swap.clone(),
            as_of,
            IndexFixings::empty(&euribor),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            0.0,
            q[0],
        )
        .unwrap();
        let h_bond = FixedBondCurveHelper::try_new(
            &bond,
            start_i,
            DayCounter::Act365Fixed,
            DatedBondPrice::Clean(q[1]),
        )
        .unwrap();
        CalibratedCurveSystem::from_single_curve_helpers(as_of, &[&h_ibor, &h_bond]).unwrap()
    };
    let q_mix = [0.036, 100.4];
    let sys_mix = build_mixed(q_mix);
    let mix_times = sys_mix.curves[0].times.clone();
    let (_, _, g_mix) = sys_mix
        .try_value_par_dv01_and_gamma(|nodes| {
            let c = DiscountCurve::new(as_of, mix_times.clone(), nodes.to_vec());
            c.discount_factor(1.5) * 1_000_000.0
        })
        .unwrap();
    let eval_mix = |q: [f64; 2]| build_mixed(q).curves[0].discount_factor(1.5) * 1_000_000.0;
    let (s0, s1) = (2e-4, 0.05);
    let mix_fd01 = (eval_mix([q_mix[0] + s0, q_mix[1] + s1])
        - eval_mix([q_mix[0] + s0, q_mix[1] - s1])
        - eval_mix([q_mix[0] - s0, q_mix[1] + s1])
        + eval_mix([q_mix[0] - s0, q_mix[1] - s1]))
        / (4.0 * s0 * s1);
    assert!((g_mix[(0, 1)] - mix_fd01).abs() < 5e-2);
}

#[test]
fn direct_ratio_trigger_rejects_nonfinite_terms_and_preserves_inclusive_boundaries() {
    let mut terms = BmaRatioTriggerTerms {
        trigger_index: Arc::new(RateIndex::sofr()),
        trigger_fixing_date: Date::from_ymd(2025, 2, 6).unwrap(),
        unconditional_trigger_cap: Some(0.0335),
        max_bma_to_trigger_ratio: 0.72,
        coupon_rate: 0.077,
        fallback_rate: 0.,
    };
    assert_eq!(terms.evaluate_annual_rate(0.40, 0.0335).unwrap(), 0.077);
    let trigger = 0.05;
    let threshold = terms.max_bma_to_trigger_ratio * trigger;
    assert_eq!(
        terms.evaluate_annual_rate(threshold, trigger).unwrap(),
        0.077
    );
    assert_eq!(
        terms
            .evaluate_annual_rate(threshold.next_up(), trigger)
            .unwrap(),
        0.
    );
    terms.coupon_rate = f64::NAN;
    assert!(terms.evaluate_annual_rate(0., trigger).is_err());
    terms.coupon_rate = 0.077;
    terms.max_bma_to_trigger_ratio = -1.;
    assert!(terms.evaluate_annual_rate(0., trigger).is_err());
}

#[test]
fn averaging_and_suspending_keep_small_spreads_in_currency_units() {
    use ql_instruments::AverageBmaCoupon;
    let a = Date::from_ymd(2025, 1, 16).unwrap();
    let b = Date::from_ymd(2025, 2, 13).unwrap();
    let index = BmaIndex::sifma();
    let dc = DayCounter::Act360;
    let average = AverageBmaCoupon::resolve(index.clone(), a, b, b, dc.clone(), None).unwrap();
    let fixings = IndexFixings::try_new(
        index.as_rate_index(),
        average
            .resets()
            .iter()
            .map(|reset| (reset.fixing_date, 0.))
            .collect(),
    )
    .unwrap();
    let curve = FlatForwardCurve::new(b, 0.);
    let market = IndexMarket {
        as_of: b,
        history: &fixings,
        forward: &curve,
        curve_clock: &dc,
        policy: Default::default(),
    };
    let n = 1e300;
    for s in [f64::from_bits(1), -f64::from_bits(1)] {
        let cash = n * s * 28. / 360.;
        let frozen = DatedFrozenBmaCoupon::resolve(
            index.clone(),
            a,
            b,
            b,
            n,
            dc.clone(),
            None,
            6,
            FrozenBmaPayoff::Linear {
                gearing: 1.,
                spread: s,
            },
        )
        .unwrap();
        let state = BmaTriggerJointState {
            probability: 0.5,
            trigger_rate: 0.,
            unfixed_bma_rate: 0.,
        };
        for amount in [
            average.value(&market, n, 1., s).unwrap().amount,
            frozen
                .realized_value(b, &fixings, Default::default(), None)
                .unwrap()
                .amount,
            frozen
                .value_from_marginal_markets::<f64, _, FlatForwardCurve<f64>>(&market, None)
                .unwrap()
                .amount,
            frozen
                .expected_value_with_joint_law(
                    b,
                    &fixings,
                    Default::default(),
                    None,
                    &[state, state],
                )
                .unwrap()
                .amount,
        ] {
            assert!((amount / cash - 1.).abs() < 3e-15, "{amount} vs {cash}");
        }
    }
}

#[test]
fn municipal_reset_dates_and_index_value_dates_across_holidays() {
    use ql_instruments::AverageBmaCoupon;
    let d = |y, m, day| Date::from_ymd(y, m, day).unwrap();
    let index = BmaIndex::sifma();
    let dc = DayCounter::Act360;
    let notional = 360.;
    // In each case the new fixing's index value date is Friday. Only
    // Thanksgiving postpones the contractual Thursday reset to Friday.
    for (start, end, fix0, fix1, thursday, reset) in [
        (
            d(2024, 6, 13),
            d(2024, 6, 27),
            d(2024, 6, 12),
            d(2024, 6, 20),
            d(2024, 6, 20),
            d(2024, 6, 20),
        ),
        (
            d(2025, 1, 2),
            d(2025, 1, 9),
            d(2024, 12, 26),
            d(2025, 1, 2),
            d(2025, 1, 2),
            d(2025, 1, 2),
        ),
        (
            d(2025, 11, 20),
            d(2025, 12, 4),
            d(2025, 11, 19),
            d(2025, 11, 26),
            d(2025, 11, 27),
            d(2025, 11, 28),
        ),
    ] {
        let friday = thursday.add_days(1);
        let (r0, r1) = (0.030, 0.044);
        let history =
            IndexFixings::try_new(index.as_rate_index(), vec![(fix0, r0), (fix1, r1)]).unwrap();
        let curve = FlatForwardCurve::new(end, 0.);
        let market = IndexMarket {
            as_of: end,
            history: &history,
            forward: &curve,
            curve_clock: &dc,
            policy: FixingPolicy::default(),
        };
        let contract = |from, to, freeze| {
            DatedFrozenBmaCoupon::resolve(
                index.clone(),
                from,
                to,
                to,
                notional,
                dc.clone(),
                None,
                freeze,
                FrozenBmaPayoff::Linear {
                    gearing: 1.,
                    spread: 0.,
                },
            )
            .unwrap()
        };
        for (from, to) in [(start, end), (thursday, friday)] {
            let average =
                AverageBmaCoupon::resolve(index.clone(), from, to, to, dc.clone(), None).unwrap();
            let plain = contract(from, to, 0);
            let expected = |cut: Date| {
                [(fix0, from, cut), (fix1, cut, to)]
                    .into_iter()
                    .filter(|&(_, a, b)| a < b)
                    .map(|(f, a, b)| (f, a, b, b - a))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                average
                    .resets()
                    .iter()
                    .map(|r| (r.fixing_date, r.active_start, r.active_end, r.days))
                    .collect::<Vec<_>>(),
                expected(friday)
            );
            assert_eq!(
                plain
                    .resets()
                    .iter()
                    .map(|r| {
                        assert!(!r.is_suspended);
                        assert_eq!(r.raw_fixing_date, r.effective_fixing_date);
                        (r.raw_fixing_date, r.active_start, r.active_end, r.days)
                    })
                    .collect::<Vec<_>>(),
                expected(reset)
            );
            let amount = |cut: Date| f64::from(cut - from) * r0 + f64::from(to - cut) * r1;
            let value = average.value(&market, notional, 1., 0.).unwrap();
            let realized = plain
                .realized_value(end, &history, market.policy, None)
                .unwrap();
            let projected = plain
                .value_from_marginal_markets::<f64, _, FlatForwardCurve<f64>>(&market, None)
                .unwrap();
            assert!((value.amount - amount(friday)).abs() < 1e-14);
            assert!((value.average_bma_rate - amount(friday) / f64::from(to - from)).abs() < 1e-15);
            assert!((realized.amount - amount(reset)).abs() < 1e-14);
            assert!(
                (realized.average_bma_rate - amount(reset) / f64::from(to - from)).abs() < 1e-15
            );
            assert!((projected.amount - realized.amount).abs() < 1e-14);
        }
        let frozen = contract(start, end, 4);
        let last = if reset == friday { fix0 } else { fix1 };
        assert_eq!(frozen.suspension_start(), friday);
        assert_eq!(frozen.last_pre_suspension_fixing_date(), last);
        let tail = frozen.resets().last().unwrap();
        assert_eq!(tail.is_suspended, reset == friday);
        assert_eq!(tail.raw_fixing_date, fix1);
        assert_eq!(tail.effective_fixing_date, last);
        let realized = frozen
            .realized_value(end, &history, market.policy, None)
            .unwrap();
        let expected = f64::from(reset - start) * r0
            + f64::from(end - reset) * if last == fix0 { r0 } else { r1 };
        assert!((realized.amount - expected).abs() < 1e-14);
        assert!((realized.average_bma_rate - expected / f64::from(end - start)).abs() < 1e-15);
    }
}
