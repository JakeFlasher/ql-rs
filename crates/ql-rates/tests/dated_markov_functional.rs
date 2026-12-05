mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual, Real, TapeScope};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, SwapValuationDates,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IborCouponForecast, IndexMarket,
    SwapType,
};
use ql_rates::{
    DatedBermudanSwaption, DatedCapFloor, DatedCapFloorStrike, DatedCapFloorlet,
    DatedMarkovFunctional, DatedSwapIndex, DatedSwapIndexTerms, DatedSwaptionSettlement,
    Gaussian1dCapFloorEngine, HwExerciseRight, MarkovFunctionalError, MfCalibrationInstrument,
    MfModelSettings, MfPayoffExtrapolation, MfSmilePretreatment, MfSmileSource, MfStateProcess,
    OptionletModel,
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

fn clean_swap_index_1y(ibor: Arc<RateIndex>) -> DatedSwapIndex {
    DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "CleanSwap1Y".into(),
            tenor: Period::Years(5),
            fixing_days: 0,
            fixing_calendar: Arc::new(BitsetCalendar::null_calendar()),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::Unadjusted,
            fixed_leg_clock: DayCounter::Act365Fixed,
            ibor_index: ibor,
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .unwrap()
}

fn build_clean_swap(
    start: Date,
    end: Date,
    notional: f64,
    ibor: Arc<RateIndex>,
    side: SwapType,
) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let fixed_sched = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let float_sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side,
            notional,
            index: ibor,
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}

#[test]
fn mf_state_process_matches_cpp_quantlib_156c70ecb_oracle() {
    let proc = MfStateProcess::new(0.03_f64, vec![1.0, 3.0], vec![0.008, 0.012, 0.015]).unwrap();
    near(proc.expectation(0.5, 0.01, 4.0), 0.01, 1e-16);
    near(proc.std_deviation(0.5, 4.0), 0.02794977075202948, 1e-16);
    near(proc.variance(0.5, 4.0), 0.0007811896850910028, 1e-17);

    let proc0 = MfStateProcess::new(0.0_f64, vec![1.0, 3.0], vec![0.008, 0.012, 0.015]).unwrap();
    near(proc0.std_deviation(0.5, 4.0), 0.02564176280991617, 1e-16);
    near(proc0.variance(0.5, 4.0), 0.0006575000000000001, 1e-17);
}

#[test]
fn markov_functional_swaption_flat_and_sabr_kahale_match_cpp_156c70ecb_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());

    let step_dates = vec![ymd(2025, 6, 14), ymd(2026, 6, 14)];
    let vols = vec![0.010, 0.012, 0.014];
    let expiries = [ymd(2025, 6, 14), ymd(2026, 6, 14), ymd(2027, 6, 14)];
    let tenors = [Period::Years(3), Period::Years(2), Period::Years(1)];

    let settings = MfModelSettings::default()
        .with_y_grid_points(16)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(32)
        .with_smile_pretreatment(MfSmilePretreatment::None)
        .with_payoff_extrapolation(MfPayoffExtrapolation::Cubic);

    let slices: Vec<_> = expiries
        .iter()
        .copied()
        .zip(tenors.iter().copied())
        .map(|(e, ten)| (e, ten, MfSmileSource::flat_black(0.20)))
        .collect();

    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc.clone(),
        0.02,
        step_dates.clone(),
        vols,
        &slices,
        &swap_idx,
        settings,
    )
    .unwrap();

    // Martingale normalization residuals E^{T*}[1/N(t_i, y_{t_i})] - P(0, t_i)/P(0, T*) == 0
    for i in 0..mf.calibration_slices_len() {
        near(mf.martingale_residual(i).unwrap(), 0.0, 1e-13);
    }

    // Exact C++ QuantLib 156c70ecb numeraire & deflated zerobond surface values (marketRateAccuracy = 1e-7)
    near(mf.numeraire(0.0, 0.0), 0.8868475421427249, 1e-13);
    near(mf.numeraire(1.0, -1.0), 0.9300715328339368, 5e-8);
    near(mf.numeraire(1.0, 0.0), 0.9155333240917903, 5e-8);
    near(mf.numeraire(1.0, 1.0), 0.8982232562893643, 5e-8);
    near(
        mf.zerobond(1.0, 3.0, -1.0).unwrap(),
        0.9539363858240458,
        5e-8,
    );
    near(
        mf.zerobond(1.0, 3.0, 0.0).unwrap(),
        0.9431323834091142,
        5e-8,
    );
    near(mf.zerobond(1.0, 3.0, 1.0).unwrap(), 0.93003460831167, 5e-8);
    near(
        mf.zerobond(1.5, 2.5, 0.5).unwrap(),
        0.9676417114115418,
        5e-8,
    );

    let fixings = IndexFixings::empty(&ibor);
    let market = IndexMarket {
        as_of: ref_date,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let swap_2y2y = build_clean_swap(
        ymd(2026, 6, 14),
        ymd(2028, 6, 14),
        1.0,
        ibor.clone(),
        SwapType::Payer,
    );
    for (strike, cpp_npv) in [
        (0.020, 0.01923050951776593),
        (0.030, 0.006547769138675249),
        (0.045, 0.0007158823769760539),
    ] {
        let npv = mf
            .price_european_swaption(
                &swap_2y2y,
                ymd(2026, 6, 14),
                strike,
                0.0,
                DatedSwaptionSettlement::Physical,
                &market,
                &curve,
                &dc,
                64,
                7.0,
            )
            .unwrap();
        near(npv, cpp_npv, 2e-8);
    }

    // Bermudan 3-exercise coterminal swaption against C++ Gaussian1dSwaptionEngine(mf)
    let berm_swap = build_clean_swap(
        ymd(2025, 6, 14),
        ymd(2028, 6, 14),
        100.0,
        ibor.clone(),
        SwapType::Payer,
    );
    let rights: Vec<_> = expiries
        .iter()
        .map(|&d| HwExerciseRight {
            notice: d,
            effective: d,
        })
        .collect();
    let berm = DatedBermudanSwaption::new(berm_swap, rights, 0.0305, 1.0, 0.0).unwrap();
    let berm_npv = mf
        .price_bermudan_swaption(&berm, &market, &curve, &dc, 64, 7.0)
        .unwrap();
    near(berm_npv, 0.8666516950421924, 5e-5);

    // Secondary step-volatility calibration (`FixedFirstVolatility` default fix_mask = None)
    let swap_1y2y = build_clean_swap(
        ymd(2025, 6, 14),
        ymd(2027, 6, 14),
        1.0,
        ibor.clone(),
        SwapType::Payer,
    );
    let swap_2y1y = build_clean_swap(
        ymd(2026, 6, 14),
        ymd(2027, 6, 14),
        1.0,
        ibor.clone(),
        SwapType::Payer,
    );
    let cal_basket = vec![
        MfCalibrationInstrument::Swaption {
            swap: swap_1y2y,
            expiry: ymd(2025, 6, 14),
            strike: None,
            quote_model: OptionletModel::ShiftedLognormal { shift: 0.0 },
            volatility: 0.24,
        },
        MfCalibrationInstrument::Swaption {
            swap: swap_2y1y,
            expiry: ymd(2026, 6, 14),
            strike: None,
            quote_model: OptionletModel::ShiftedLognormal { shift: 0.0 },
            volatility: 0.24,
        },
    ];
    let cal_res = mf
        .calibrate_step_volatilities(
            &cal_basket,
            &market,
            &curve,
            &dc,
            &dc,
            None,
            64,
            7.0,
            200,
            1e-10,
        )
        .unwrap();
    near(cal_res.model.volatilities()[0], 0.010, 1e-15);
    near(cal_res.model.volatilities()[1], 0.01621299507428397, 2e-4);
    near(cal_res.model.volatilities()[2], 0.0216878910430642, 2e-4);
    assert!(cal_res.rmse < 1e-6, "rmse={}", cal_res.rmse);

    // SABR + Kahale smile pretreatment against C++ QuantLib 156c70ecb
    let settings_kahale = MfModelSettings::quantlib_default()
        .with_y_grid_points(16)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(32);
    let sabr_slices: Vec<_> = expiries
        .iter()
        .copied()
        .zip(tenors.iter().copied())
        .map(|(e, ten)| {
            (
                e,
                ten,
                MfSmileSource::sabr_shifted_lognormal(0.045, 0.6, 0.35, -0.25, 0.0),
            )
        })
        .collect();
    let mf_sabr = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc.clone(),
        0.02,
        step_dates,
        vec![0.010, 0.010, 0.010],
        &sabr_slices,
        &swap_idx,
        settings_kahale,
    )
    .unwrap();
    for (strike, cpp_npv) in [
        (0.020, 0.01952768229080965),
        (0.030, 0.006115660114085865),
        (0.045, 0.0003641216700644851),
    ] {
        let npv = mf_sabr
            .price_european_swaption(
                &swap_2y2y,
                ymd(2026, 6, 14),
                strike,
                0.0,
                DatedSwaptionSettlement::Physical,
                &market,
                &curve,
                &dc,
                64,
                7.0,
            )
            .unwrap();
        near(npv, cpp_npv, 2e-5);
    }
}

#[test]
fn markov_functional_caplet_calibration_and_ad_sensitivities_match_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let cap_expiries = [
        ymd(2024, 12, 14),
        ymd(2025, 6, 14),
        ymd(2025, 12, 14),
        ymd(2026, 6, 14),
    ];
    let step_dates = vec![ymd(2024, 12, 14), ymd(2025, 6, 14)];
    let settings = MfModelSettings::default()
        .with_y_grid_points(16)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(32)
        .with_smile_pretreatment(MfSmilePretreatment::None)
        .with_payoff_extrapolation(MfPayoffExtrapolation::Cubic);

    let eval_cap_flr = |r: Dual<2>, vol: Dual<2>| -> (Dual<2>, Dual<2>) {
        let curve = FlatForwardCurve::new(ref_date, r);
        let slices: Vec<_> = cap_expiries
            .iter()
            .map(|&e| (e, MfSmileSource::flat_black(vol)))
            .collect();
        let mf = DatedMarkovFunctional::from_caplet_smiles(
            &curve,
            dc.clone(),
            Dual::from_value(0.025),
            step_dates.clone(),
            vec![
                Dual::from_value(0.011),
                Dual::from_value(0.012),
                Dual::from_value(0.013),
            ],
            &slices,
            &ibor,
            settings.clone(),
        )
        .unwrap();
        let cal = Arc::new(BitsetCalendar::null_calendar());
        let sched =
            ScheduleBuilder::new(ymd(2024, 12, 14), ymd(2026, 12, 14), Period::Months(6), cal)
                .convention(BusinessDayConvention::Unadjusted)
                .termination_convention(BusinessDayConvention::Unadjusted)
                .rule(DateGenerationRule::Forward)
                .build();
        let make_cf = |strike: Dual<2>, is_cap: bool| {
            let coupons: Vec<_> = sched
                .dates()
                .windows(2)
                .map(|w| DatedCapFloorlet {
                    coupon: ql_instruments::IborCoupon::resolve(
                        ibor.clone(),
                        w[0],
                        w[1],
                        w[1],
                        DayCounter::Act365Fixed,
                        None,
                        Default::default(),
                    )
                    .unwrap(),
                    notional: 100.0,
                    gearing: Dual::from_value(1.0),
                    spread: Dual::from_value(0.0),
                    strikes: if is_cap {
                        DatedCapFloorStrike::Cap(strike)
                    } else {
                        DatedCapFloorStrike::Floor(strike)
                    },
                    timing: None,
                })
                .collect();
            DatedCapFloor::new(coupons).unwrap()
        };
        let fixings = IndexFixings::empty(&ibor);
        let market = IndexMarket {
            as_of: ref_date,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let dates = SwapValuationDates::at(ref_date);
        let eng = Gaussian1dCapFloorEngine::default();
        let cap_v = eng
            .price(
                &make_cf(Dual::from_value(0.032), true),
                &mf,
                &market,
                &curve,
                &dc,
                dates,
            )
            .unwrap()
            .npv;
        let flr_v = eng
            .price(
                &make_cf(Dual::from_value(0.028), false),
                &mf,
                &market,
                &curve,
                &dc,
                dates,
            )
            .unwrap()
            .npv;
        (cap_v, flr_v)
    };

    let (cap_ad, flr_ad) = eval_cap_flr(Dual::variable(0.03, 0), Dual::variable(0.22, 1));
    near(cap_ad.val, 0.4082155899060902, 2e-6);
    near(flr_ad.val, 0.3408197206839377, 2e-6);

    // Finite-difference check on curve zero-rate delta & smile Black-vol vega through full MF calibration!
    let eps = 1e-6;
    let (cap_rp, _) = eval_cap_flr(Dual::from_value(0.03 + eps), Dual::from_value(0.22));
    let (cap_rm, _) = eval_cap_flr(Dual::from_value(0.03 - eps), Dual::from_value(0.22));
    near(cap_ad.d[0], (cap_rp.val - cap_rm.val) / (2.0 * eps), 2e-4);

    let (cap_vp, _) = eval_cap_flr(Dual::from_value(0.03), Dual::from_value(0.22 + eps));
    let (cap_vm, _) = eval_cap_flr(Dual::from_value(0.03), Dual::from_value(0.22 - eps));
    near(cap_ad.d[1], (cap_vp.val - cap_vm.val) / (2.0 * eps), 2e-4);

    // ArenaTape rollback_on_err hygiene check
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let len_before = TapeScope::with_active(|t| t.len());
    let curve_tv = FlatForwardCurve::new(ref_date, r_tv);
    let err = DatedMarkovFunctional::from_caplet_smiles(
        &curve_tv,
        dc,
        ql_ad::TapeVar::from_f64(0.025),
        vec![ymd(2025, 6, 14)],
        vec![
            ql_ad::TapeVar::from_f64(-0.01),
            ql_ad::TapeVar::from_f64(0.01),
        ],
        &[(
            ymd(2025, 6, 14),
            MfSmileSource::flat_black(ql_ad::TapeVar::from_f64(0.20)),
        )],
        &ibor,
        settings,
    );
    assert!(matches!(err, Err(MarkovFunctionalError::InvalidParameters)));
    let len_after = TapeScope::with_active(|t| t.len());
    assert_eq!(len_after, len_before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn markov_functional_kahale_ad_multicurve_caplet_validation_and_zcb_parity() {
    use ql_ad::Dual2;
    use ql_curves::YieldTermStructure;

    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());
    let expiries = [ymd(2025, 6, 14), ymd(2026, 6, 14)];
    let tenors = [Period::Years(2), Period::Years(1)];
    let step_dates = vec![ymd(2025, 6, 14)];
    let swap_1y2y = build_clean_swap(
        ymd(2025, 6, 14),
        ymd(2027, 6, 14),
        100.0,
        ibor.clone(),
        SwapType::Payer,
    );

    // 1. Default Kahale (`interpolate_interior = false, exponential_extrapolation = true`) AND
    // interpolated Black-wing Kahale (`interpolate_interior = true, exponential_extrapolation = false`)
    // preserve exact AD sensitivities wrt curve rate & SABR parameters (`Dual`, `Dual2`, `ArenaTape`).
    for (mode_idx, kahale_mode) in [
        MfSmilePretreatment::default(),
        MfSmilePretreatment::Kahale {
            interpolate_interior: false,
            exponential_extrapolation: false,
            delete_arbitrage_points: false,
            moneyness_checkpoints: Vec::new(),
        },
        MfSmilePretreatment::Kahale {
            interpolate_interior: true,
            exponential_extrapolation: true,
            delete_arbitrage_points: false,
            moneyness_checkpoints: vec![0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
        },
    ]
    .into_iter()
    .enumerate()
    {
        let settings_k = MfModelSettings::default()
            .with_y_grid_points(12)
            .with_y_std_devs(6.0)
            .with_gauss_hermite_points(24)
            .with_market_rate_accuracy(1e-12)
            .with_smile_pretreatment(kahale_mode.clone());

        let eval_swpn = |r: Dual<3>, alpha: Dual<3>, nu: Dual<3>| {
            let curve = FlatForwardCurve::new(ref_date, r);
            let slices: Vec<_> = expiries
                .iter()
                .copied()
                .zip(tenors.iter().copied())
                .map(|(e, t)| {
                    (
                        e,
                        t,
                        MfSmileSource::sabr_shifted_lognormal(
                            alpha,
                            0.6,
                            nu,
                            Dual::from_value(-0.2),
                            0.01,
                        ),
                    )
                })
                .collect();
            let mf = DatedMarkovFunctional::from_swaption_smiles(
                &curve,
                dc.clone(),
                Dual::from_value(0.02),
                step_dates.clone(),
                vec![Dual::from_value(0.010), Dual::from_value(0.011)],
                &slices,
                &swap_idx,
                settings_k.clone(),
            )
            .unwrap();
            let fix = IndexFixings::empty(&ibor);
            let mkt = IndexMarket {
                as_of: ref_date,
                history: &fix,
                policy: FixingPolicy::default(),
                forward: &curve,
                curve_clock: &dc,
            };
            mf.price_european_swaption(
                &swap_1y2y,
                ymd(2025, 6, 14),
                Dual::from_value(0.035),
                Dual::from_value(0.0),
                DatedSwaptionSettlement::Physical,
                &mkt,
                &curve,
                &dc,
                32,
                6.0,
            )
            .unwrap()
        };

        let ad = eval_swpn(
            Dual::variable(0.03, 0),
            Dual::variable(0.065, 1),
            Dual::variable(0.25, 2),
        );
        assert!(
            ad.d[0].abs() > 0.1 && ad.d[1].abs() > 0.1 && ad.d[2].abs() > 1e-3,
            "unexpected zero Kahale AD sensitivity: {ad:?}"
        );
        let eps = 1e-6;
        let rp = eval_swpn(
            Dual::from_value(0.03 + eps),
            Dual::from_value(0.065),
            Dual::from_value(0.25),
        )
        .val;
        let rm = eval_swpn(
            Dual::from_value(0.03 - eps),
            Dual::from_value(0.065),
            Dual::from_value(0.25),
        )
        .val;
        let ap = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065 + eps),
            Dual::from_value(0.25),
        )
        .val;
        let am = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065 - eps),
            Dual::from_value(0.25),
        )
        .val;
        let np = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065),
            Dual::from_value(0.25 + eps),
        )
        .val;
        let nm = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065),
            Dual::from_value(0.25 - eps),
        )
        .val;
        let fd0 = (rp - rm) / (2.0 * eps);
        let fd1 = (ap - am) / (2.0 * eps);
        let fd2 = (np - nm) / (2.0 * eps);
        assert!(
            (ad.d[0] - fd0).abs() <= 2e-2
                && (ad.d[1] - fd1).abs() <= 2e-2
                && (ad.d[2] - fd2).abs() <= 2e-2,
            "mode={mode_idx} ad={ad:?} fd=({fd0}, {fd1}, {fd2})"
        );
    }

    // Dual2 Hessian & ArenaTape adjoints under default Kahale + `lo_bound = lower_rate_bound - shift` sensitivity
    let settings_def = MfModelSettings::default()
        .with_y_grid_points(10)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(20)
        .with_market_rate_accuracy(1e-12);
    let eval_d2 = |r: Dual2<2>, shift: Dual2<2>| {
        let curve = FlatForwardCurve::new(ref_date, r);
        let mf = DatedMarkovFunctional::from_caplet_smiles(
            &curve,
            dc.clone(),
            Dual2::from_value(0.02),
            vec![],
            vec![Dual2::from_value(0.012)],
            &[(
                ymd(2025, 6, 14),
                MfSmileSource::flat_shifted_black(Dual2::from_value(0.65), shift),
            )],
            &ibor,
            settings_def.clone(),
        )
        .unwrap();
        let fix = IndexFixings::empty(&ibor);
        let mkt = IndexMarket {
            as_of: ref_date,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        mf.price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            Dual2::from_value(0.03),
            true,
            &mkt,
            &curve,
            &dc,
            32,
            6.5,
        )
        .unwrap()
    };
    let jet = eval_d2(Dual2::variable(0.03, 0), Dual2::variable(0.02, 1));
    let h = 1e-5;
    let sp = eval_d2(Dual2::variable(0.03, 0), Dual2::from_value(0.02 + h));
    let sm = eval_d2(Dual2::variable(0.03, 0), Dual2::from_value(0.02 - h));
    assert!(jet.d1[1].abs() > 1e-3);
    near(jet.d1[1], (sp.val - sm.val) / (2.0 * h), 2e-4);
    near(jet.d2[0][1], (sp.d1[0] - sm.d1[0]) / (2.0 * h), 5e-3);

    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let sh_tv = TapeScope::with_active(|t| t.input(0.02));
    let c_tv = FlatForwardCurve::new(ref_date, r_tv);
    let mf_tv = DatedMarkovFunctional::from_caplet_smiles(
        &c_tv,
        dc.clone(),
        ql_ad::TapeVar::from_f64(0.02),
        vec![],
        vec![ql_ad::TapeVar::from_f64(0.012)],
        &[(
            ymd(2025, 6, 14),
            MfSmileSource::flat_shifted_black(ql_ad::TapeVar::from_f64(0.65), sh_tv),
        )],
        &ibor,
        settings_def.clone(),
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
    let pv_tv = mf_tv
        .price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            ql_ad::TapeVar::from_f64(0.03),
            true,
            &mkt_tv,
            &c_tv,
            &dc,
            32,
            6.5,
        )
        .unwrap();
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adjoints = tape.gradient_from(pv_tv);
    near(adjoints.gradient(r_tv), jet.d1[0], 2e-7);
    near(adjoints.gradient(sh_tv), jet.d1[1], 2e-7);
    tape.clear();

    // 2. Multi-curve `price_caplet` parity, `Gaussian1dCapFloorEngine` match, & secondary caplet calibration
    let fwd_curve = FlatForwardCurve::new(ref_date, 0.042_f64);
    let disc_curve = FlatForwardCurve::new(ref_date, 0.015_f64);
    let cap_exps = [ymd(2025, 6, 14), ymd(2025, 12, 14)];
    let mf_mc = DatedMarkovFunctional::from_caplet_smiles(
        &fwd_curve,
        dc.clone(),
        0.02,
        vec![ymd(2025, 6, 14)],
        vec![0.010, 0.012],
        &cap_exps
            .iter()
            .map(|&d| (d, MfSmileSource::flat_black(0.22)))
            .collect::<Vec<_>>(),
        &ibor,
        MfModelSettings::default()
            .with_y_grid_points(32)
            .with_y_std_devs(7.0),
    )
    .unwrap();
    let mkt_mc = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd_curve,
        curve_clock: &dc,
    };
    let cap_pv = mf_mc
        .price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            0.038,
            true,
            &mkt_mc,
            &disc_curve,
            &dc,
            64,
            7.0,
        )
        .unwrap();
    let flr_pv = mf_mc
        .price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            0.038,
            false,
            &mkt_mc,
            &disc_curve,
            &dc,
            64,
            7.0,
        )
        .unwrap();
    let cf_one = DatedCapFloor::new(vec![DatedCapFloorlet {
        coupon: ql_instruments::IborCoupon::resolve(
            ibor.clone(),
            ymd(2025, 6, 14),
            ymd(2025, 12, 14),
            ymd(2025, 12, 14),
            dc.clone(),
            None,
            Default::default(),
        )
        .unwrap(),
        notional: 1.0,
        gearing: 1.0,
        spread: 0.0,
        strikes: DatedCapFloorStrike::Cap(0.038),
        timing: None,
    }])
    .unwrap();
    let eng_pv = Gaussian1dCapFloorEngine::default()
        .price(
            &cf_one,
            &mf_mc,
            &mkt_mc,
            &disc_curve,
            &dc,
            SwapValuationDates::at(ref_date),
        )
        .unwrap()
        .npv;
    near(cap_pv, eng_pv, 1e-12);
    let fwd0 = mf_mc
        .ibor_forward_rate(&ibor, &mkt_mc, ymd(2025, 6, 14), ref_date, 0.0)
        .unwrap();
    let dcf = dc.year_fraction(ymd(2025, 6, 14), ymd(2025, 12, 14), None, None);
    let df_pay =
        disc_curve.discount_factor(dc.year_fraction(ref_date, ymd(2025, 12, 14), None, None));
    near(cap_pv - flr_pv, (fwd0 - 0.038) * dcf * df_pay, 5e-7);

    let cap_cal = mf_mc
        .calibrate_step_volatilities(
            &[MfCalibrationInstrument::Caplet {
                fixing_date: ymd(2025, 12, 14),
                index: (*ibor).clone(),
                strike: Some(0.040),
                quote_model: OptionletModel::ShiftedLognormal { shift: 0.0 },
                volatility: 0.22,
            }],
            &mkt_mc,
            &disc_curve,
            &dc,
            &dc,
            None,
            64,
            7.0,
            100,
            1e-9,
        )
        .unwrap();
    assert!(cap_cal.rmse < 1e-6, "caplet cal rmse={}", cap_cal.rmse);

    // 3. `zerobond_option` wing orientation (`Some(!is_call)`) put-call parity under Cubic extrapolation
    for k_zcb in [0.94, 0.985, 0.995] {
        let zc = mf_mc
            .zerobond_option(
                ymd(2025, 6, 14),
                ymd(2025, 6, 14),
                ymd(2025, 12, 14),
                k_zcb,
                true,
                Some((&disc_curve, &dc)),
            )
            .unwrap();
        let zp = mf_mc
            .zerobond_option(
                ymd(2025, 6, 14),
                ymd(2025, 6, 14),
                ymd(2025, 12, 14),
                k_zcb,
                false,
                Some((&disc_curve, &dc)),
            )
            .unwrap();
        let p_val =
            disc_curve.discount_factor(dc.year_fraction(ref_date, ymd(2025, 6, 14), None, None));
        near(zc - zp, df_pay - k_zcb * p_val, 2e-6);
    }

    // 4. `MfSmileSource` domain validation
    let bad_sources = [
        MfSmileSource::InterpolatedBlack {
            strikes: vec![],
            black_vols: vec![],
            shift: 0.0,
        },
        MfSmileSource::InterpolatedBlack {
            strikes: vec![0.02, 0.04],
            black_vols: vec![0.20],
            shift: 0.0,
        },
        MfSmileSource::InterpolatedBlack {
            strikes: vec![0.04, 0.02],
            black_vols: vec![0.20, 0.20],
            shift: 0.0,
        },
        MfSmileSource::InterpolatedBlack {
            strikes: vec![0.02, 0.04],
            black_vols: vec![0.0, 0.20],
            shift: 0.0,
        },
        MfSmileSource::flat_black(0.0),
        MfSmileSource::sabr_shifted_lognormal(0.0, 0.5, 0.2, 0.0, 0.0),
        MfSmileSource::sabr_shifted_lognormal(0.03, 1.5, 0.2, 0.0, 0.0),
        MfSmileSource::sabr_shifted_lognormal(0.03, 0.5, -0.1, 0.0, 0.0),
        MfSmileSource::sabr_shifted_lognormal(0.03, 0.5, 0.2, 1.0, 0.0),
    ];
    for bad in bad_sources {
        let res = DatedMarkovFunctional::from_caplet_smiles(
            &fwd_curve,
            dc.clone(),
            0.02,
            vec![],
            vec![0.01],
            &[(ymd(2025, 6, 14), bad)],
            &ibor,
            MfModelSettings::default(),
        );
        assert!(matches!(res, Err(MarkovFunctionalError::InvalidSmile)));
    }
}
