use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates, YieldTermStructure};
use ql_inflation::{
    BachelierCpiCouponPricer, BlackCpiCouponPricer, CappedFlooredCpiCoupon, CpiCouponBase,
    CpiCouponPricer, CpiCouponStrikeMode, CpiExCouponSpec, CpiForwardBase, CpiInterpolation,
    CpiLegRedemption, CpiMonthDeviation, CpiMonthQuote, CpiOptionBase, CpiRatioStrike,
    CpiRatioVolModel, DatedCpiCoupon, DatedCpiCouponError, DatedCpiCouponTerms, DatedCpiLeg,
    DatedCpiLegTerms, DatedCpiOption, DatedCpiOptionTerms, DatedForwardCpiCapFloor,
    DatedForwardCpiCapFloorTerms, DatedZciis, DatedZciisRateHelper, DatedZciisTerms,
    ForwardCpiCapFloorError, ForwardCpiCorrelation, ForwardCpiLifecycleRegime, ForwardCpiVolSource,
    InterpolatingCpiCapFloorEngine, InterpolatingCpiCapFloorPriceBasis,
    InterpolatingCpiCapFloorPriceSurface, MonthlyCpiHistory, MonthlyCpiIndex,
    MonthlyZciisCalibration, MonthlyZciisMarket, MonthlyZeroCurve, MonthlyZeroExtrapolation,
    MonthlyZeroPillar, MonthlyZeroTerms, ZciisSide, cpi_month_offset, cpi_vol_base_date,
};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{ModifiedFollowing, Preceding, Unadjusted},
    Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "got {got:.16e} vs want {want:.16e} (diff {:.3e} > tol {tol:.3e})",
        (got - want).abs()
    );
}

fn uk_rpi_2010_fixture() -> (
    Date,
    Arc<BitsetCalendar>,
    DayCounter,
    MonthlyCpiIndex,
    MonthlyCpiHistory,
    MonthlyZeroCurve<f64>,
    FlatForwardCurve<f64>,
) {
    let cal = Arc::new(BitsetCalendar::uk_settlement());
    let eval = cal.adjust(d(2010, 6, 1), ModifiedFollowing);
    let dc = DayCounter::ActActIsda;
    let idx = MonthlyCpiIndex::uk_rpi();

    let fixes = [
        206.1, 207.3, 208.0, 208.9, 209.7, 210.9, 209.8, 211.4, 212.1, 214.0, 215.1, 216.8, 216.5,
        217.2, 218.4, 217.7, 216.0, 212.9, 210.1, 211.4, 211.3, 211.5, 212.8, 213.4, 213.4, 214.4,
        215.3, 216.0, 216.6, 218.0, 217.9, 219.2, 220.7, 222.8,
    ];
    let mut rows = Vec::with_capacity(fixes.len());
    for (j, &v) in fixes.iter().enumerate() {
        rows.push((cpi_month_offset(d(2007, 7, 1), j as i32).unwrap(), v));
    }
    let history = MonthlyCpiHistory::try_new(&idx, rows).unwrap();
    let nominal = FlatForwardCurve::with_day_counter(eval, 0.035, dc.clone());

    let zciis_quotes = [
        (d(2011, 6, 1), 0.03087),
        (d(2012, 6, 1), 0.0312),
        (d(2013, 6, 1), 0.03059),
        (d(2014, 6, 1), 0.0311),
        (d(2015, 6, 1), 0.0315),
        (d(2017, 6, 1), 0.03253),
        (d(2020, 6, 1), 0.03401),
        (d(2025, 6, 1), 0.0352),
        (d(2030, 6, 1), 0.03655),
        (d(2040, 6, 1), 0.03695),
    ];
    let helpers: Vec<_> = zciis_quotes
        .into_iter()
        .map(|(mat, q)| {
            let pay = cal.adjust(mat, ModifiedFollowing);
            let trade = DatedZciis::resolve(
                idx.clone(),
                DatedZciisTerms {
                    side: ZciisSide::PayFixed,
                    notional: 1.0,
                    start: eval,
                    maturity: mat,
                    fixed_payment: pay,
                    inflation_payment: pay,
                    day_counter: dc.clone(),
                    observation_lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                },
            )
            .unwrap();
            DatedZciisRateHelper::new(trade, q, MonthlyZeroPillar::Dominant).unwrap()
        })
        .collect();
    let market = MonthlyZciisMarket {
        as_of: eval,
        history: &history,
        discount: &nominal,
        discount_clock: &dc,
        dates: SwapValuationDates::at(eval),
    };
    let terms = MonthlyZeroTerms {
        reference_date: eval,
        base_month: d(2010, 4, 1),
        base_cpi: 222.8,
        clock: dc.clone(),
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Linear,
    };
    let cal_zciis = MonthlyZciisCalibration::fit(terms, &market, &helpers).unwrap();
    (eval, cal, dc, idx, history, cal_zciis.curve, nominal)
}

#[test]
fn cpi_price_surface_and_interpolating_engine_match_quantlib_156c70ecb_and_ad() {
    let (eval, cal, dc, idx, history, zero_curve, nominal) = uk_rpi_2010_fixture();

    let cf_mat = [
        Period::Years(3),
        Period::Years(5),
        Period::Years(7),
        Period::Years(10),
        Period::Years(15),
        Period::Years(20),
        Period::Years(30),
    ];
    let c_strikes = [0.03, 0.04, 0.05, 0.06];
    let f_strikes = [-0.01, 0.0, 0.01, 0.02];
    let c_raw: [[f64; 4]; 7] = [
        [227.6, 100.27, 38.8, 14.94],
        [345.32, 127.9, 40.59, 14.11],
        [477.95, 170.19, 50.62, 16.88],
        [757.81, 303.95, 107.62, 43.61],
        [1140.73, 481.89, 168.4, 63.65],
        [1537.6, 607.72, 172.27, 54.87],
        [2211.67, 839.24, 184.75, 45.03],
    ];
    let f_raw: [[f64; 4]; 7] = [
        [15.62, 28.38, 53.61, 104.6],
        [21.45, 36.73, 66.66, 129.6],
        [24.45, 42.08, 77.04, 152.24],
        [39.25, 63.52, 109.2, 203.44],
        [36.82, 63.62, 116.97, 232.73],
        [39.7, 67.47, 121.79, 238.56],
        [41.48, 73.9, 139.75, 286.75],
    ];
    let c_prices: Vec<Vec<f64>> = (0..4)
        .map(|i| (0..7).map(|j| c_raw[j][i] / 10000.0).collect())
        .collect();
    let f_prices: Vec<Vec<f64>> = (0..4)
        .map(|i| (0..7).map(|j| f_raw[j][i] / 10000.0).collect())
        .collect();

    let basis = InterpolatingCpiCapFloorPriceBasis {
        nominal: 1.0,
        observation_lag_months: 2,
        calendar: (*cal).clone(),
        convention: ModifiedFollowing,
        clock: dc.clone(),
        index: idx.clone(),
        interpolation: CpiInterpolation::Flat,
    };
    let surf = InterpolatingCpiCapFloorPriceSurface::from_cap_floor_grids(
        basis.clone(),
        eval,
        0.03087,
        &history,
        &nominal,
        |m| Ok(zero_curve.monthly_level(m)?),
        &c_strikes,
        &f_strikes,
        &cf_mat,
        &c_prices,
        &f_prices,
    )
    .unwrap();

    // Exact grid reproduction on all 28 cap quotes and 28 floor quotes.
    for (i, &k) in f_strikes.iter().enumerate() {
        for (j, &t) in cf_mat.iter().enumerate() {
            near(
                surf.floor_price_for_tenor(t, k).unwrap(),
                f_prices[i][j],
                1e-15,
            );
        }
    }
    for (i, &k) in c_strikes.iter().enumerate() {
        for (j, &t) in cf_mat.iter().enumerate() {
            near(
                surf.cap_price_for_tenor(t, k).unwrap(),
                c_prices[i][j],
                1e-15,
            );
        }
    }
    let d3y = surf.option_date_from_tenor(Period::Years(3)).unwrap();
    assert!(matches!(
        surf.option_date_from_tenor(Period::Years(i32::MAX)),
        Err(ForwardCpiCapFloorError::Calendar(
            ql_time::TimeError::OutOfRange
        ))
    ));
    near(
        surf.otm_price(d3y, 0.01, &history, |m| Ok(zero_curve.monthly_level(m)?))
            .unwrap(),
        0.005361,
        1e-15,
    );

    // Off-grid bilinear + ZCIIS parity extension vs compiled QuantLib 156c70ecb oracle.
    let q_date = d(2016, 6, 15);
    near(
        surf.cap_price(q_date, 0.035).unwrap(),
        0.02820827840407215,
        1e-14,
    );
    near(
        surf.floor_price(q_date, 0.025).unwrap(),
        0.02174191596874612,
        1e-14,
    );
    near(
        surf.cap_price(q_date, 0.015).unwrap(),
        0.1043046767779461,
        1e-12,
    );
    near(
        surf.floor_price(q_date, 0.045).unwrap(),
        0.08641415319233045,
        1e-12,
    );

    // InterpolatingCpiCapFloorEngine vs compiled QuantLib 156c70ecb oracle.
    let engine = InterpolatingCpiCapFloorEngine::new(&surf);
    let pay_2016 = cal.adjust(q_date, ModifiedFollowing);
    let dates = SwapValuationDates::at(eval);

    let cap_flat_3m = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: eval,
            maturity: q_date,
            payment: pay_2016,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ExplicitBase(222.8),
            strike: CpiRatioStrike::AnnualRate(0.035),
            notional: 1.0,
            is_cap: true,
        },
    )
    .unwrap();
    near(
        engine
            .price(&cap_flat_3m, eval, &history, &nominal, &dc, dates)
            .unwrap(),
        0.02767061446964592,
        1e-14,
    );

    let cap_lin_3m = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: eval,
            maturity: q_date,
            payment: pay_2016,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ExplicitBase(222.8),
            strike: CpiRatioStrike::AnnualRate(0.035),
            notional: 1.0,
            is_cap: true,
        },
    )
    .unwrap();
    near(
        engine
            .price(&cap_lin_3m, eval, &history, &nominal, &dc, dates)
            .unwrap(),
        0.02783788769368964,
        1e-14,
    );

    let floor_lin_2m = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: eval,
            maturity: q_date,
            payment: pay_2016,
            accrual_clock: dc.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ExplicitBase(222.8),
            strike: CpiRatioStrike::AnnualRate(0.025),
            notional: 1.0,
            is_cap: false,
        },
    )
    .unwrap();
    near(
        engine
            .price(&floor_lin_2m, eval, &history, &nominal, &dc, dates)
            .unwrap(),
        0.02174191596874612,
        1e-14,
    );

    // Shorter lag than surface must be rejected.
    let bad_lag = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: eval,
            maturity: q_date,
            payment: pay_2016,
            accrual_clock: dc.clone(),
            lag_months: 1,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ExplicitBase(222.8),
            strike: CpiRatioStrike::AnnualRate(0.035),
            notional: 1.0,
            is_cap: true,
        },
    )
    .unwrap();
    assert!(matches!(
        engine.price(&bad_lag, eval, &history, &nominal, &dc, dates),
        Err(ForwardCpiCapFloorError::LagShorterThanSurface)
    ));

    // Dual2<2> sensitivities wrt strike and nominal discount rate on parity-extended cells.
    let eval_jet = |k_val: Dual2<2>, r_nom: Dual2<2>| {
        let nom_ad = FlatForwardCurve::with_day_counter(eval, r_nom, dc.clone());
        let c_ad: Vec<Vec<Dual2<2>>> = c_prices
            .iter()
            .map(|row| row.iter().copied().map(Dual2::from_value).collect())
            .collect();
        let f_ad: Vec<Vec<Dual2<2>>> = f_prices
            .iter()
            .map(|row| row.iter().copied().map(Dual2::from_value).collect())
            .collect();
        let s_ad = InterpolatingCpiCapFloorPriceSurface::from_cap_floor_grids(
            basis.clone(),
            eval,
            Dual2::from_value(0.03087),
            &history,
            &nom_ad,
            |m| Ok(Dual2::from_value(zero_curve.monthly_level(m)?)),
            &c_strikes,
            &f_strikes,
            &cf_mat,
            &c_ad,
            &f_ad,
        )
        .unwrap();
        let eng_ad = InterpolatingCpiCapFloorEngine::new(&s_ad);
        let tr = DatedForwardCpiCapFloor::new(
            idx.clone(),
            DatedForwardCpiCapFloorTerms {
                start: eval,
                maturity: q_date,
                payment: pay_2016,
                accrual_clock: dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                base: CpiForwardBase::ExplicitBase(Dual2::from_value(222.8)),
                strike: CpiRatioStrike::AnnualRate(k_val),
                notional: Dual2::from_value(1_000_000.0),
                is_cap: true,
            },
        )
        .unwrap();
        eng_ad
            .price(&tr, eval, &history, &nom_ad, &dc, dates)
            .unwrap()
    };
    let jet = eval_jet(Dual2::variable(0.015, 0), Dual2::variable(0.035, 1));
    let h = 1e-6;
    let kp = eval_jet(Dual2::from_value(0.015 + h), Dual2::from_value(0.035)).val;
    let km = eval_jet(Dual2::from_value(0.015 - h), Dual2::from_value(0.035)).val;
    let rp = eval_jet(Dual2::from_value(0.015), Dual2::from_value(0.035 + h)).val;
    let rm = eval_jet(Dual2::from_value(0.015), Dual2::from_value(0.035 - h)).val;
    near(jet.d1[0], (kp - km) / (2. * h), 1e-4);
    near(jet.d1[1], (rp - rm) / (2. * h), 1e-4);
}

#[test]
fn flat_same_month_ratio_is_deterministic_and_paid_cash_needs_no_history() {
    let idx = MonthlyCpiIndex::us_cpi();
    let history = MonthlyCpiHistory::empty(&idx);
    let dc = DayCounter::Act365Fixed;
    let start = d(2026, 1, 3);
    let end = d(2026, 1, 31);
    let as_of = d(2025, 6, 1);
    let trade = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start,
            maturity: end,
            payment: end,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::DirectRatio(1.),
            notional: 1_000_000.,
            is_cap: true,
        },
    )
    .unwrap();
    let price = |date, dates| {
        let mut projected = false;
        trade.price(
            date,
            &history,
            dates,
            &FlatForwardCurve::new(date, 0.02),
            &dc,
            CpiRatioVolModel::Black,
            ForwardCpiVolSource::ExplicitTotalVariance(0.04),
            |month| {
                assert_eq!(month, d(2025, 10, 1));
                assert!(!projected, "one fixing determines both CPI levels");
                projected = true;
                Ok(130.)
            },
        )
    };
    let value = price(as_of, SwapValuationDates::at(as_of)).unwrap();
    let p = value.projection.unwrap();
    assert_eq!((p.forward_ratio, p.total_variance, value.npv), (1., 0., 0.));
    let settled = SwapValuationDates::at(end);
    assert!(trade.regime(end, &history).is_err());
    assert!(
        price(
            end,
            SwapValuationDates {
                include_settlement_payments: true,
                ..settled
            }
        )
        .is_err()
    );
    let paid = price(end, settled).unwrap();
    assert_eq!(paid.regime, ForwardCpiLifecycleRegime::Historical);
    assert_eq!((paid.npv, paid.projection), (0., None));
    let spot = trade
        .price_spot_month_quotes(
            &history,
            end,
            settled,
            &FlatForwardCurve::new(end, 0.02),
            &dc,
            0.,
            |_| panic!("no quote for a settled option"),
        )
        .unwrap();
    assert_eq!((spot.npv, spot.projection), (0., None));
}

#[test]
fn detached_and_paid_cpi_coupons_skip_missing_fixings() {
    let idx = MonthlyCpiIndex::us_cpi();
    let history = MonthlyCpiHistory::empty(&idx);
    let dc = DayCounter::Act365Fixed;
    let end = d(2026, 1, 31);
    let ex = end.add_days(-5);
    let coupon = DatedCpiCoupon::new(
        &idx,
        DatedCpiCouponTerms {
            payment_date: end,
            accrual_start: d(2025, 1, 31),
            accrual_end: end,
            reference_start: None,
            reference_end: None,
            ex_coupon_date: Some(ex),
            day_counter: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiCouponBase::PeriodReset,
            notional: 100.,
            real_rate: 0.02,
            gearing: 1.,
            spread: 0.,
        },
    )
    .unwrap();
    let capped = CappedFlooredCpiCoupon::new(
        coupon.clone(),
        Some(1.02),
        None,
        CpiCouponStrikeMode::IndexRatio,
    )
    .unwrap();
    let pricer = BlackCpiCouponPricer::constant(ex, dc.clone(), 0.1);
    let forecast = |_| panic!("no projection of missing historical prints");
    for date in [ex.add_days(-1), ex, end] {
        let curve = FlatForwardCurve::new(date, 0.02);
        let dates = SwapValuationDates::at(date);
        let base = coupon.price(&idx, date, &history, &curve, &dc, dates, forecast);
        let value = capped.price(&idx, date, &history, &curve, &dc, dates, &pricer, forecast);
        if date < ex {
            assert!(matches!(base, Err(DatedCpiCouponError::Cpi(_))));
            assert!(matches!(value, Err(DatedCpiCouponError::Cpi(_))));
        } else {
            assert_eq!(base.unwrap().npv, 0.);
            assert_eq!(value.unwrap().npv, 0.);
        }
    }
}

#[test]
fn known_base_cpi_coupon_zero_gearing_has_the_correct_smooth_slope() {
    type D = Dual<1>;
    let index = MonthlyCpiIndex::us_cpi();
    let history = MonthlyCpiHistory::try_new(&index, vec![(d(2025, 10, 1), 120.)]).unwrap();
    let end = d(2026, 1, 31);
    let dc = DayCounter::Act365Fixed;
    let coupon = DatedCpiCoupon::new(
        &index,
        DatedCpiCouponTerms {
            payment_date: end,
            accrual_start: d(2025, 1, 31),
            accrual_end: end,
            reference_start: None,
            reference_end: None,
            ex_coupon_date: None,
            day_counter: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::FixedBase(D::from_value(100.)),
            notional: D::from_value(100.),
            real_rate: D::from_value(0.10),
            gearing: D::variable(0., 0),
            spread: D::from_value(0.05),
        },
    )
    .unwrap();
    for (today, slope_in_range) in [(d(2026, 1, 15), 12.), (d(2025, 8, 15), 13.)] {
        let curve = FlatForwardCurve::new(today, D::zero());
        let pricer = BlackCpiCouponPricer::constant(today, dc.clone(), D::from_value(0.01));
        for (cap, value, slope) in [(0.06, 5., slope_in_range), (0.04, 4., 0.)] {
            let report = CappedFlooredCpiCoupon::new(
                coupon.clone(),
                Some(D::from_value(cap)),
                None,
                CpiCouponStrikeMode::CouponRate,
            )
            .unwrap()
            .price(
                &index,
                today,
                &history,
                &curve,
                &dc,
                SwapValuationDates::at(today),
                &pricer,
                |_| Ok(D::from_value(130.)),
            )
            .unwrap();
            near(report.npv.val, value, 1e-14);
            near(report.npv.d[0], slope, 1e-14);
        }
    }
}

#[test]
fn cpi_optionlets_have_zero_variance_on_the_volatility_base_date() {
    let today = d(2026, 1, 1);
    let dc = DayCounter::Act360IncludeLast;
    let black = BlackCpiCouponPricer::new(today, dc.clone(), |_, _: f64| {
        panic!("no future volatility")
    });
    let model = ql_inflation::DatedJy3fModel::new(ql_inflation::Jy3fParams::from_constant(
        today,
        dc,
        ql_inflation::JarrowYildirimParams {
            a_nom: 0.02,
            a_real: 0.02,
            sigma_nom: 0.,
            sigma_real: 0.,
            sigma_cpi: 0.1,
            rho_nom_real: 0.,
            rho_nom_cpi: 0.,
            rho_real_cpi: 0.,
        },
    ))
    .unwrap();
    let jy = ql_inflation::JyCpiCouponPricer::new(&model, 0);
    for pricer in [&black as &dyn CpiCouponPricer<f64>, &jy] {
        let v = pricer
            .price_ratio_option(
                ForwardCpiLifecycleRegime::SpotBase,
                1.,
                1.,
                true,
                None,
                today,
            )
            .unwrap();
        assert_eq!(v, (1., 0., 0.));
    }
}

#[test]
fn forward_cpi_capfloor_lifecycle_regimes_parity_variance_and_tape_rollback() {
    let (eval, _cal, dc, idx, _h0, zero_curve, _) = uk_rpi_2010_fixture();
    let start = d(2012, 6, 15);
    let maturity = d(2015, 6, 15);
    let payment = d(2015, 6, 17);
    let strike_ann = 0.032;

    let make_trade = |is_cap: bool, interp: CpiInterpolation| {
        DatedForwardCpiCapFloor::new(
            idx.clone(),
            DatedForwardCpiCapFloorTerms {
                start,
                maturity,
                payment,
                accrual_clock: DayCounter::Act365Fixed,
                lag_months: 3,
                interpolation: interp,
                base: CpiForwardBase::ObservedStart,
                strike: CpiRatioStrike::AnnualRate(strike_ann),
                notional: 1_000_000.0,
                is_cap,
            },
        )
        .unwrap()
    };

    // Build synthetic full history up to a chosen evaluation date.
    let history_at = |as_of: Date| {
        let cutoff = idx.availability_month(as_of).unwrap();
        let mut prints = Vec::new();
        let mut m = d(2010, 1, 1);
        let mut j = 0;
        while m <= cutoff {
            let v = if m <= d(2010, 4, 1) {
                220.0 + f64::from(j)
            } else {
                zero_curve.monthly_level(m).unwrap()
            };
            prints.push((m, v));
            j += 1;
            m = cpi_month_offset(d(2010, 1, 1), j).unwrap();
        }
        MonthlyCpiHistory::try_new(&idx, prints).unwrap()
    };

    // -------------------------------------------------------------------------
    // Regime 3: Forward-starting (as_of = 2010-06-01, both T_start and T_end future)
    // -------------------------------------------------------------------------
    let h_fwd = history_at(eval);
    let disc_fwd = FlatForwardCurve::with_day_counter(eval, 0.035, dc.clone());
    let dates_fwd = SwapValuationDates::at(eval);
    let cap = make_trade(true, CpiInterpolation::Linear);
    let floor = make_trade(false, CpiInterpolation::Linear);
    assert_eq!(
        cap.regime(eval, &h_fwd).unwrap(),
        ForwardCpiLifecycleRegime::ForwardStarting
    );

    let vol_dc = DayCounter::Act365Fixed;
    let vol_base = cpi_vol_base_date(eval, 3, CpiInterpolation::Linear).unwrap();
    let t1 = vol_dc.year_fraction(vol_base, cap.vol_start_date().unwrap(), None, None);
    let t2 = vol_dc.year_fraction(vol_base, cap.vol_end_date(), None, None);
    let sigma = 0.018;

    for model in [
        CpiRatioVolModel::Black,
        CpiRatioVolModel::ShiftedBlack { shift: 0.2 },
        CpiRatioVolModel::Bachelier,
    ] {
        let vc = cap
            .price(
                eval,
                &h_fwd,
                dates_fwd,
                &disc_fwd,
                &dc,
                model,
                ForwardCpiVolSource::TermVol {
                    vol_base_date: vol_base,
                    vol_clock: &vol_dc,
                    correlation: ForwardCpiCorrelation::IndependentIncrements,
                    term_vol: &|_, _| Ok(sigma),
                },
                |m| Ok(zero_curve.monthly_level(m)?),
            )
            .unwrap();
        let vf = floor
            .price(
                eval,
                &h_fwd,
                dates_fwd,
                &disc_fwd,
                &dc,
                model,
                ForwardCpiVolSource::TermVol {
                    vol_base_date: vol_base,
                    vol_clock: &vol_dc,
                    correlation: ForwardCpiCorrelation::IndependentIncrements,
                    term_vol: &|_, _| Ok(sigma),
                },
                |m| Ok(zero_curve.monthly_level(m)?),
            )
            .unwrap();
        let proj = vc.projection.unwrap();
        let df_pay = disc_fwd.discount_factor(dc.year_fraction(eval, payment, None, None));
        let swaplet_pv = 1_000_000.0 * df_pay * (proj.forward_ratio - proj.gross_strike);
        near(vc.npv - vf.npv, swaplet_pv, 1e-8);

        // Independent increments == Correlated { rho = sqrt(T1/T2) } == ExplicitForwardVol(sigma)
        let rho_ind = (t1 / t2).sqrt();
        let vc_corr = cap
            .price(
                eval,
                &h_fwd,
                dates_fwd,
                &disc_fwd,
                &dc,
                model,
                ForwardCpiVolSource::TermVol {
                    vol_base_date: vol_base,
                    vol_clock: &vol_dc,
                    correlation: ForwardCpiCorrelation::Correlated {
                        rho: rho_ind,
                        jensen_convexity: true,
                    },
                    term_vol: &|_, _| Ok(sigma),
                },
                |m| Ok(zero_curve.monthly_level(m)?),
            )
            .unwrap();
        near(vc.npv, vc_corr.npv, 1e-9);

        let vc_exp = cap
            .price(
                eval,
                &h_fwd,
                dates_fwd,
                &disc_fwd,
                &dc,
                model,
                ForwardCpiVolSource::ExplicitForwardVol(sigma),
                |m| Ok(zero_curve.monthly_level(m)?),
            )
            .unwrap();
        near(vc.npv, vc_exp.npv, 1e-9);
    }

    // Calendar arbitrage check: V(T_end) < V(T_start) under IndependentIncrements must fail.
    let res_neg = cap.price(
        eval,
        &h_fwd,
        dates_fwd,
        &disc_fwd,
        &dc,
        CpiRatioVolModel::Black,
        ForwardCpiVolSource::TermVol {
            vol_base_date: vol_base,
            vol_clock: &dc,
            correlation: ForwardCpiCorrelation::IndependentIncrements,
            term_vol: &|obs_d, _| Ok(if obs_d < d(2013, 1, 1) { 0.04 } else { 0.01 }),
        },
        |m| Ok(zero_curve.monthly_level(m)?),
    );
    assert!(matches!(
        res_neg,
        Err(ForwardCpiCapFloorError::NegativeForwardVariance)
    ));

    // Correlated term-variance monotonicity: lower rho -> higher forward ratio variance -> higher option value.
    let v_high_rho = cap
        .price(
            eval,
            &h_fwd,
            dates_fwd,
            &disc_fwd,
            &dc,
            CpiRatioVolModel::Black,
            ForwardCpiVolSource::TermVol {
                vol_base_date: vol_base,
                vol_clock: &dc,
                correlation: ForwardCpiCorrelation::Correlated {
                    rho: 0.85,
                    jensen_convexity: false,
                },
                term_vol: &|_, _| Ok(0.02),
            },
            |m| Ok(zero_curve.monthly_level(m)?),
        )
        .unwrap()
        .npv;
    let v_low_rho = cap
        .price(
            eval,
            &h_fwd,
            dates_fwd,
            &disc_fwd,
            &dc,
            CpiRatioVolModel::Black,
            ForwardCpiVolSource::TermVol {
                vol_base_date: vol_base,
                vol_clock: &dc,
                correlation: ForwardCpiCorrelation::Correlated {
                    rho: 0.25,
                    jensen_convexity: false,
                },
                term_vol: &|_, _| Ok(0.02),
            },
            |m| Ok(zero_curve.monthly_level(m)?),
        )
        .unwrap()
        .npv;
    assert!(v_low_rho > v_high_rho);

    // -------------------------------------------------------------------------
    // Regime 2: Spot-base (as_of = 2013-06-03, start observed historically, end future)
    // -------------------------------------------------------------------------
    let as_of_spot = d(2013, 6, 3);
    let h_spot = history_at(as_of_spot);
    let disc_spot = FlatForwardCurve::with_day_counter(as_of_spot, 0.035, dc.clone());
    let dates_spot = SwapValuationDates::at(as_of_spot);
    assert_eq!(
        cap.regime(as_of_spot, &h_spot).unwrap(),
        ForwardCpiLifecycleRegime::SpotBase
    );

    let quote_fn = |m: Date| {
        Ok(CpiMonthQuote {
            forward: zero_curve.monthly_level(m).unwrap(),
            deviation: CpiMonthDeviation::Black(0.025),
        })
    };
    let via_fwd = cap
        .price_spot_month_quotes(
            &h_spot, as_of_spot, dates_spot, &disc_spot, &dc, 0.92, quote_fn,
        )
        .unwrap();
    let direct_spot = DatedCpiOption::new(
        idx.clone(),
        DatedCpiOptionTerms {
            start,
            maturity,
            payment,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiOptionBase::KnownStart,
            annual_strike: strike_ann,
            notional: 1_000_000.0,
            is_cap: true,
        },
    )
    .unwrap()
    .price(
        &h_spot, as_of_spot, dates_spot, &disc_spot, &dc, 0.92, quote_fn,
    )
    .unwrap();
    near(via_fwd.npv, direct_spot.npv, 1e-12);

    // -------------------------------------------------------------------------
    // Regime 1: Historical (as_of = 2015-06-01, both start and end published)
    // -------------------------------------------------------------------------
    let as_of_hist = d(2015, 6, 1);
    let h_hist = history_at(as_of_hist);
    let disc_hist = FlatForwardCurve::with_day_counter(as_of_hist, 0.035, dc.clone());
    let dates_hist = SwapValuationDates::at(as_of_hist);
    assert_eq!(
        cap.regime(as_of_hist, &h_hist).unwrap(),
        ForwardCpiLifecycleRegime::Historical
    );
    let hist_val = cap
        .price(
            as_of_hist,
            &h_hist,
            dates_hist,
            &disc_hist,
            &dc,
            CpiRatioVolModel::Black,
            ForwardCpiVolSource::ExplicitForwardVol(0.99), // ignored in Historical
            |_| panic!("historical regime must not call forecast_cpi"),
        )
        .unwrap();
    let i_start = cap
        .start_observation()
        .unwrap()
        .level::<f64, ForwardCpiCapFloorError>(&idx, as_of_hist, &h_hist, |_| unreachable!())
        .unwrap();
    let i_end = cap
        .end_observation()
        .level::<f64, ForwardCpiCapFloorError>(&idx, as_of_hist, &h_hist, |_| unreachable!())
        .unwrap();
    let df_rem = disc_hist.discount_factor(dc.year_fraction(as_of_hist, payment, None, None));
    let k_gross = (1.0 + strike_ann).powf(cap.years());
    let expected_hist = 1_000_000.0 * df_rem * (i_end / i_start - k_gross).max(0.0);
    near(hist_val.npv, expected_hist, 1e-9);

    // -------------------------------------------------------------------------
    // Reverse-mode TapeVar Hessian + TapeScope::rollback_on_err check
    // -------------------------------------------------------------------------
    let guard = TapeScope::guard_with_hessian();
    let k_var = TapeScope::with_active(|t| t.input(strike_ann));
    let v_var = TapeScope::with_active(|t| t.input(sigma));
    let n_var = TapeScope::with_active(|t| t.input(1_000_000.0));
    let disc_tv =
        FlatForwardCurve::with_day_counter(eval, ql_ad::TapeVar::from_f64(0.035), dc.clone());

    let bad_strike = k_var - ql_ad::TapeVar::from_f64(10.0);
    let mark_before_err = TapeScope::with_active(|t| t.ops.len());
    let bad_res = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start,
            maturity,
            payment,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::DirectRatio(bad_strike),
            notional: n_var,
            is_cap: true,
        },
    );
    assert!(bad_res.is_err());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), mark_before_err);

    let cap_tv = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start,
            maturity,
            payment,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::AnnualRate(k_var),
            notional: n_var,
            is_cap: true,
        },
    )
    .unwrap();
    let out_tv = cap_tv
        .price(
            eval,
            &h_fwd,
            dates_fwd,
            &disc_tv,
            &dc,
            CpiRatioVolModel::Black,
            ForwardCpiVolSource::ExplicitForwardVol(v_var),
            |m| Ok(ql_ad::TapeVar::from_f64(zero_curve.monthly_level(m)?)),
        )
        .unwrap()
        .npv;
    let mut tape = guard.stop().expect("active tape");
    let (val, grad, hess) = tape.value_grad_and_hessian(&out_tv, &[k_var, v_var, n_var]);
    tape.clear();

    // Compare TapeVar value, gradient, and Hessian against Dual2<3>.
    let cap_d2 = DatedForwardCpiCapFloor::new(
        idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start,
            maturity,
            payment,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::AnnualRate(Dual2::<3>::variable(strike_ann, 0)),
            notional: Dual2::<3>::variable(1_000_000.0, 2),
            is_cap: true,
        },
    )
    .unwrap();
    let disc_d2 =
        FlatForwardCurve::with_day_counter(eval, Dual2::<3>::from_value(0.035), dc.clone());
    let out_d2 = cap_d2
        .price(
            eval,
            &h_fwd,
            dates_fwd,
            &disc_d2,
            &dc,
            CpiRatioVolModel::Black,
            ForwardCpiVolSource::ExplicitForwardVol(Dual2::<3>::variable(sigma, 1)),
            |m| Ok(Dual2::<3>::from_value(zero_curve.monthly_level(m)?)),
        )
        .unwrap()
        .npv;
    near(val, out_d2.val, 1e-10);
    for a in 0..3 {
        near(grad[a], out_d2.d1[a], 1e-12 * (1.0 + out_d2.d1[a].abs()));
        for b in 0..3 {
            near(
                hess[a][b],
                out_d2.d2[a][b],
                1e-11 * (1.0 + out_d2.d2[a][b].abs()),
            );
        }
    }
}

#[test]
fn periodic_cpi_coupons_legs_and_stripped_options_match_quantlib_156c70ecb() {
    let (eval, cal, dc, idx, history, zero_curve, nominal) = uk_rpi_2010_fixture();
    let dates = SwapValuationDates::at(eval);

    // 1. Single CPICoupon + Black/Bachelier CPICouponPricer vs compiled QuantLib 156c70ecb oracle.
    let c_start = d(2014, 6, 15);
    let c_end = d(2015, 6, 15);
    let c_pay = cal.adjust(c_end, ModifiedFollowing);
    let ex_date = cal
        .try_advance(c_pay, Period::Days(-7), Preceding, false)
        .unwrap();
    let cpn = DatedCpiCoupon::new(
        &idx,
        DatedCpiCouponTerms {
            payment_date: c_pay,
            accrual_start: c_start,
            accrual_end: c_end,
            reference_start: Some(c_start),
            reference_end: Some(c_end),
            ex_coupon_date: Some(ex_date),
            day_counter: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::FixedBase(210.0),
            notional: 1_000_000.0,
            real_rate: 0.025,
            gearing: 1.0,
            spread: 0.0,
        },
    )
    .unwrap();

    let van = cpn
        .price(&idx, eval, &history, &nominal, &dc, dates, |m| {
            Ok(zero_curve.monthly_level(m)?)
        })
        .unwrap();
    near(van.rate.unwrap(), 0.03088643585354046, 1e-15);
    near(van.npv, 25893.05154598179, 1e-9);

    let vol_base = cpi_vol_base_date(eval, 3, CpiInterpolation::Flat).unwrap();
    let black_pricer = BlackCpiCouponPricer::constant(vol_base, dc.clone(), 0.015);
    let bach_pricer = BachelierCpiCouponPricer::constant(vol_base, dc.clone(), 0.015);

    let collared_ratio = CappedFlooredCpiCoupon::new(
        cpn.clone(),
        Some(1.15),
        Some(1.10),
        CpiCouponStrikeMode::IndexRatio,
    )
    .unwrap();
    let blk_val = collared_ratio
        .price(
            &idx,
            eval,
            &history,
            &nominal,
            &dc,
            dates,
            &black_pricer,
            |m| Ok(zero_curve.monthly_level(m)?),
        )
        .unwrap();
    near(blk_val.caplet_rate.unwrap(), 0.002142267832200279, 1e-15);
    near(blk_val.floorlet_rate.unwrap(), 6.634885100278163e-8, 1e-15);

    let stripped_blk = collared_ratio
        .stripped()
        .price(
            &idx,
            eval,
            &history,
            &nominal,
            &dc,
            dates,
            &black_pricer,
            |m| Ok(zero_curve.monthly_level(m)?),
        )
        .unwrap();
    near(stripped_blk.caplet_npv, 1795.929179640262, 1e-10);
    near(stripped_blk.floorlet_npv, 0.05562228763390199, 1e-12);
    near(blk_val.vanilla_npv + stripped_blk.npv, blk_val.npv, 1e-10);

    let bach_val = collared_ratio
        .price(
            &idx,
            eval,
            &history,
            &nominal,
            &dc,
            dates,
            &bach_pricer,
            |m| Ok(zero_curve.monthly_level(m)?),
        )
        .unwrap();
    near(bach_val.caplet_rate.unwrap(), 0.002137883399652228, 1e-15);
    near(bach_val.floorlet_rate.unwrap(), 5.046718799113069e-9, 1e-15);

    // 2. Cum-coupon vs ex-coupon accruedAmount vs compiled QuantLib 156c70ecb oracle.
    let p_start = d(2009, 12, 15);
    let p_end = d(2010, 6, 15);
    let p_pay = cal.adjust(p_end, ModifiedFollowing);
    let p_ex = cal
        .try_advance(p_pay, Period::Days(-7), Preceding, false)
        .unwrap();
    assert_eq!(p_ex, d(2010, 6, 4));
    let cur_cpn = DatedCpiCoupon::new(
        &idx,
        DatedCpiCouponTerms {
            payment_date: p_pay,
            accrual_start: p_start,
            accrual_end: p_end,
            reference_start: Some(p_start),
            reference_end: Some(p_end),
            ex_coupon_date: Some(p_ex),
            day_counter: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiCouponBase::FixedBase(210.0),
            notional: 1_000_000.0,
            real_rate: 0.025,
            gearing: 1.0,
            spread: 0.0,
        },
    )
    .unwrap();
    near(
        cur_cpn
            .accrued_amount(d(2010, 6, 3), &idx, eval, &history, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap(),
        12244.87932159165,
        1e-9,
    );
    near(
        cur_cpn
            .accrued_amount(d(2010, 6, 8), &idx, eval, &history, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap(),
        -505.0,
        1e-11,
    );

    // 3. Multi-period DatedCpiLeg with PeriodReset, negative gearing, CouponRate strikes,
    //    StrippedCappedFlooredCpiLeg decomposition, and Dual<2> sensitivities.
    let sch = ScheduleBuilder::new(
        d(2011, 6, 15),
        d(2015, 6, 15),
        Period::Years(1),
        cal.clone(),
    )
    .convention(Unadjusted)
    .termination_convention(Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();

    for (gearing, spread, cap, floor) in [
        (0.8, 0.003, Some(0.032), Some(0.018)),
        (-1.2, 0.065, Some(0.045), Some(0.025)),
    ] {
        let build_leg = |c: Option<f64>, f: Option<f64>| {
            DatedCpiLeg::from_schedule(
                &sch,
                DatedCpiLegTerms {
                    index: idx.clone(),
                    tenor: Period::Years(1),
                    day_counter: DayCounter::Act365Fixed,
                    payment: SwapPayment {
                        calendar: &cal,
                        convention: ModifiedFollowing,
                        lag_business_days: 0,
                    },
                    ex_coupon: Some(CpiExCouponSpec {
                        calendar: &cal,
                        period: Period::Days(5),
                        convention: Preceding,
                        end_of_month: false,
                    }),
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Linear,
                    base: CpiCouponBase::PeriodReset,
                    notionals: vec![1_000_000.0],
                    real_rates: vec![0.025],
                    gearings: vec![gearing],
                    spreads: vec![spread],
                    caps: vec![c],
                    floors: vec![f],
                    strike_mode: CpiCouponStrikeMode::CouponRate,
                    redemption: CpiLegRedemption::None,
                },
            )
            .unwrap()
        };

        let vanilla_leg = build_leg(None, None);
        let capped_leg = build_leg(cap, None);
        let floored_leg = build_leg(None, floor);
        let collared_leg = build_leg(cap, floor);

        let v_base_lin = cpi_vol_base_date(eval, 3, CpiInterpolation::Linear).unwrap();
        let pricer = BlackCpiCouponPricer::constant(v_base_lin, dc.clone(), 0.016)
            .with_shift(0.1)
            .with_correlation(ForwardCpiCorrelation::Correlated {
                rho: 0.7,
                jensen_convexity: false,
            });

        let v_van = vanilla_leg
            .price_vanilla(eval, &history, &nominal, &dc, dates, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();
        let v_cap = capped_leg
            .price(eval, &history, &nominal, &dc, dates, &pricer, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();
        let v_flr = floored_leg
            .price(eval, &history, &nominal, &dc, dates, &pricer, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();
        let v_col = collared_leg
            .price(eval, &history, &nominal, &dc, dates, &pricer, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();

        let s_cap = capped_leg
            .stripped()
            .price(eval, &history, &nominal, &dc, dates, &pricer, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();
        let s_flr = floored_leg
            .stripped()
            .price(eval, &history, &nominal, &dc, dates, &pricer, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();
        let s_col = collared_leg
            .stripped()
            .price(eval, &history, &nominal, &dc, dates, &pricer, |m| {
                Ok(zero_curve.monthly_level(m)?)
            })
            .unwrap();

        assert!(s_cap.npv > 0. && s_flr.npv > 0.);
        near(v_cap.npv, v_van.npv - s_cap.npv, 1e-9);
        near(v_flr.npv, v_van.npv + s_flr.npv, 1e-9);
        near(v_col.npv, v_van.npv + s_col.npv, 1e-9);
        near(s_col.npv, s_flr.npv - s_cap.npv, 1e-9);
    }

    // Dual<2> sensitivity wrt real_rate and Black volatility on a capped CPI leg.
    let eval_dual = |rr: Dual<2>, vol: Dual<2>| {
        let leg = DatedCpiLeg::from_schedule(
            &sch,
            DatedCpiLegTerms {
                index: idx.clone(),
                tenor: Period::Years(1),
                day_counter: DayCounter::Act365Fixed,
                payment: SwapPayment {
                    calendar: &cal,
                    convention: ModifiedFollowing,
                    lag_business_days: 0,
                },
                ex_coupon: None,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiCouponBase::FixingBaseDate(d(2010, 4, 1)),
                notionals: vec![Dual::from_value(1_000_000.0)],
                real_rates: vec![rr],
                gearings: vec![Dual::from_value(1.0)],
                spreads: vec![Dual::from_value(0.0)],
                caps: vec![Some(Dual::from_value(0.032))],
                floors: vec![Some(Dual::from_value(0.024))],
                strike_mode: CpiCouponStrikeMode::CouponRate,
                redemption: CpiLegRedemption::GrowthOnly,
            },
        )
        .unwrap();
        let pricer = BlackCpiCouponPricer::constant(vol_base, dc.clone(), vol);
        let nom_ad =
            FlatForwardCurve::with_day_counter(eval, Dual::<2>::from_value(0.035), dc.clone());
        leg.price(eval, &history, &nom_ad, &dc, dates, &pricer, |m| {
            Ok::<_, DatedCpiCouponError>(Dual::from_value(zero_curve.monthly_level(m)?))
        })
        .unwrap()
        .npv
    };
    let d_res = eval_dual(Dual::variable(0.025, 0), Dual::variable(0.015, 1));
    let eps = 1e-6;
    let rp = eval_dual(Dual::from_value(0.025 + eps), Dual::from_value(0.015)).val;
    let rm = eval_dual(Dual::from_value(0.025 - eps), Dual::from_value(0.015)).val;
    let vp = eval_dual(Dual::from_value(0.025), Dual::from_value(0.015 + eps)).val;
    let vm = eval_dual(Dual::from_value(0.025), Dual::from_value(0.015 - eps)).val;
    near(
        d_res.d[0],
        (rp - rm) / (2. * eps),
        1e-7 * (1.0 + d_res.d[0].abs()),
    );
    near(
        d_res.d[1],
        (vp - vm) / (2. * eps),
        1e-7 * (1.0 + d_res.d[1].abs()),
    );

    // 4. QuantLib test-suite/inflationcpibond.cpp `testCPILegWithoutBaseCPI` oracle (`394.79676680`).
    {
        let eval_2009 = cal.adjust(d(2009, 11, 25), ModifiedFollowing);
        let fixes_2009 = [
            206.1, 207.3, 208.0, 208.9, 209.7, 210.9, 209.8, 211.4, 212.1, 214.0, 215.1, 216.8,
            216.5, 217.2, 218.4, 217.7, 216.0, 212.9, 210.1, 211.4, 211.3, 211.5, 212.8, 213.4,
            213.4, 213.4, 214.4,
        ];
        let mut r2009 = Vec::with_capacity(fixes_2009.len());
        for (j, &v) in fixes_2009.iter().enumerate() {
            r2009.push((cpi_month_offset(d(2007, 7, 1), j as i32).unwrap(), v));
        }
        let h_2009 = MonthlyCpiHistory::try_new(&idx, r2009).unwrap();
        let yts_2009 = FlatForwardCurve::with_day_counter(eval_2009, 0.05, dc.clone());
        let zciis_2009 = [
            (d(2010, 11, 25), 0.030495),
            (d(2011, 11, 25), 0.0293),
            (d(2012, 11, 26), 0.029795),
            (d(2013, 11, 25), 0.03029),
            (d(2014, 11, 25), 0.031425),
            (d(2015, 11, 25), 0.03211),
            (d(2016, 11, 25), 0.032675),
            (d(2017, 11, 25), 0.033625),
            (d(2018, 11, 25), 0.03405),
            (d(2019, 11, 25), 0.0348),
            (d(2021, 11, 25), 0.03576),
            (d(2024, 11, 25), 0.03649),
            (d(2029, 11, 26), 0.03751),
            (d(2034, 11, 27), 0.0377225),
            (d(2039, 11, 25), 0.0377),
            (d(2049, 11, 25), 0.03734),
            (d(2059, 11, 25), 0.03714),
        ];
        let z_helpers: Vec<_> = zciis_2009
            .into_iter()
            .map(|(mat, q)| {
                let pay = cal.adjust(mat, ModifiedFollowing);
                let tr = DatedZciis::resolve(
                    idx.clone(),
                    DatedZciisTerms {
                        side: ZciisSide::PayFixed,
                        notional: 1.0,
                        start: eval_2009,
                        maturity: mat,
                        fixed_payment: pay,
                        inflation_payment: pay,
                        day_counter: dc.clone(),
                        observation_lag_months: 2,
                        interpolation: CpiInterpolation::Flat,
                    },
                )
                .unwrap();
                DatedZciisRateHelper::new(tr, q, MonthlyZeroPillar::Dominant).unwrap()
            })
            .collect();
        let mkt_2009 = MonthlyZciisMarket {
            as_of: eval_2009,
            history: &h_2009,
            discount: &yts_2009,
            discount_clock: &dc,
            dates: SwapValuationDates::at(eval_2009),
        };
        let cpi_2009 = MonthlyZciisCalibration::fit(
            MonthlyZeroTerms {
                reference_date: eval_2009,
                base_month: d(2009, 9, 1),
                base_cpi: 214.4,
                clock: dc.clone(),
                seasonality: None,
                extrapolation: MonthlyZeroExtrapolation::Linear,
            },
            &mkt_2009,
            &z_helpers,
        )
        .unwrap()
        .curve;

        let bond_sch = ScheduleBuilder::new(
            d(2007, 10, 2),
            d(2052, 10, 2),
            Period::Months(6),
            cal.clone(),
        )
        .convention(Unadjusted)
        .termination_convention(Unadjusted)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
        let settle_2009 = cal
            .try_advance(eval_2009, Period::Days(3), ModifiedFollowing, false)
            .unwrap();
        let settle_dates = SwapValuationDates {
            settlement: settle_2009,
            npv_date: settle_2009,
            include_settlement_payments: false,
        };

        for base in [
            CpiCouponBase::FixedBase(206.1),
            CpiCouponBase::FixingBaseDate(d(2007, 7, 1)),
            CpiCouponBase::ContractBaseDate(d(2007, 10, 2)),
        ] {
            let leg = DatedCpiLeg::from_schedule(
                &bond_sch,
                DatedCpiLegTerms {
                    index: idx.clone(),
                    tenor: Period::Months(6),
                    day_counter: DayCounter::Act365Fixed,
                    payment: SwapPayment {
                        calendar: &cal,
                        convention: ModifiedFollowing,
                        lag_business_days: 0,
                    },
                    ex_coupon: None,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    base,
                    notionals: vec![1_000_000.0],
                    real_rates: vec![0.1],
                    gearings: vec![1.0],
                    spreads: vec![0.0],
                    caps: vec![],
                    floors: vec![],
                    strike_mode: CpiCouponStrikeMode::CouponRate,
                    redemption: CpiLegRedemption::Full,
                },
            )
            .unwrap();
            let pv = leg
                .price_vanilla(eval_2009, &h_2009, &yts_2009, &dc, settle_dates, |m| {
                    Ok(cpi_2009.monthly_level(m)?)
                })
                .unwrap()
                .npv;
            let acc = leg
                .accrued_amount(settle_2009, eval_2009, &h_2009, |m| {
                    Ok(cpi_2009.monthly_level(m)?)
                })
                .unwrap();
            near(pv * 100.0 / 1_000_000.0, 396.47045891, 1e-8);
            near((pv - acc) * 100.0 / 1_000_000.0, 394.79676680, 1e-8);
        }
    }
}

#[test]
fn live_forward_cpi_options_preserve_annual_strikes_below_one_ulp_of_gross() {
    type J = Dual2<1>;
    let c = J::from_value;
    let index = MonthlyCpiIndex::us_cpi();
    let history = MonthlyCpiHistory::empty(&index);
    let date = d(2025, 1, 1);
    let start = d(2026, 6, 1);
    let maturity = start.add_days(365);
    let discount = FlatForwardCurve::new(date, c(0.));
    for (model, vol) in [
        (CpiRatioVolModel::Black, 1e-18),
        (CpiRatioVolModel::ShiftedBlack { shift: c(0.25) }, 0.8e-18),
        (CpiRatioVolModel::Bachelier, 1e-18),
    ] {
        let price = |is_cap| {
            DatedForwardCpiCapFloor::new(
                index.clone(),
                DatedForwardCpiCapFloorTerms {
                    start,
                    maturity,
                    payment: maturity,
                    accrual_clock: DayCounter::Act365Fixed,
                    lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    base: CpiForwardBase::ObservedStart,
                    strike: CpiRatioStrike::AnnualRate(J::variable(1., 0) * 1e-18),
                    notional: c(1e18),
                    is_cap,
                },
            )
            .unwrap()
            .price(
                date,
                &history,
                SwapValuationDates::at(date),
                &discount,
                &DayCounter::Act365Fixed,
                model,
                ForwardCpiVolSource::ExplicitForwardVol(c(vol)),
                |_| Ok(c(100.)),
            )
            .unwrap()
            .npv
        };
        let (cap, floor) = (price(true), price(false));
        // In cash units the limit is a normal call with gap −1 and width one.
        near(cap.val, 0.0833154705876863, 2e-15);
        near(cap.d1[0], -0.15865525393145705, 2e-15);
        near(cap.d2[0][0], 0.24197072451914337, 2e-15);
        near((cap - floor).val, -1., 3e-15);
    }
}

#[test]
fn coupon_volatility_limits_preserve_convexity_and_reject_bad_term_marks() {
    let date = d(2025, 1, 1);
    let start = date.add_days(365);
    let end = date.add_days(4 * 365);
    let regime = ForwardCpiLifecycleRegime::ForwardStarting;
    let black = BlackCpiCouponPricer::new(date, DayCounter::Act365Fixed, |t, _| {
        Ok(if t == start { 0.02 } else { 0.01 })
    })
    .with_shift(1e20)
    .with_correlation(ForwardCpiCorrelation::Correlated {
        rho: 1.,
        jensen_convexity: true,
    });
    let (forward, call, var) = black
        .price_ratio_option(regime, 1.125, 1., true, Some(start), end)
        .unwrap();
    // Equal perfectly correlated total shocks cancel, even with a large displacement.
    assert_eq!((forward, call, var), (1.125, 0.125, 0.));

    for correlation in [
        ForwardCpiCorrelation::IndependentIncrements,
        ForwardCpiCorrelation::Correlated {
            rho: 0.5,
            jensen_convexity: false,
        },
    ] {
        let normal = BachelierCpiCouponPricer::constant(date, DayCounter::Act365Fixed, 1e-200)
            .with_correlation(correlation);
        let (_, v, _) = normal
            .price_ratio_option(regime, 1., 1., true, Some(start), end)
            .unwrap();
        near(v / 1e-200, (3. / std::f64::consts::TAU).sqrt(), 3e-15);
    }
    let bad = BachelierCpiCouponPricer::new(date, DayCounter::Act365Fixed, |t, _| {
        Ok(if t == start { 1e-8 } else { 0. })
    });
    assert!(matches!(
        bad.price_ratio_option(regime, 1., 1., true, Some(start), end),
        Err(DatedCpiCouponError::ForwardOption(
            ForwardCpiCapFloorError::NegativeForwardVariance
        ))
    ));
    let bad = BachelierCpiCouponPricer::constant(date, DayCounter::Act365FixedCanadian, 0.02);
    assert!(
        bad.price_ratio_option(regime, 1., 1., true, Some(start), end)
            .is_err()
    );
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.02));
    let bad = BlackCpiCouponPricer::new(date, DayCounter::Act365Fixed, |t, _| {
        Ok(if t == start { x } else { x * 0.1 })
    });
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        bad.price_ratio_option(regime, x, x, true, Some(start), end)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn interpolated_cpi_cash_preserves_accrual_caps_and_indexed_growth() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let today = d(2025, 1, 10);
    let dates = SwapValuationDates::at(today);
    let dc = DayCounter::Act365Fixed;
    let df = FlatForwardCurve::new(today, 0.);
    let start = d(2024, 1, 15);
    let end = d(2025, 1, 15);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let schedule = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .convention(Unadjusted)
        .termination_convention(Unadjusted)
        .try_build()
        .unwrap();
    let n = 1e17;
    let pricer = BlackCpiCouponPricer::constant(today, dc.clone(), 0.2);
    let base = 100_f64;
    let at = |day: u8, second: f64| n * (second - base) / base * (f64::from(day - 1) / 31.);
    for second in [base.next_up(), base.next_down()] {
        let history = MonthlyCpiHistory::try_new(
            &idx,
            vec![(d(2024, 10, 1), base), (d(2024, 11, 1), second)],
        )
        .unwrap();
        let forecast = |_| panic!("observations are historical");
        for (mode, k) in [
            (CpiCouponStrikeMode::CouponRate, 0.),
            (CpiCouponStrikeMode::IndexRatio, 1.),
        ] {
            let leg = DatedCpiLeg::from_schedule(
                &schedule,
                DatedCpiLegTerms {
                    index: idx.clone(),
                    tenor: Period::Years(1),
                    day_counter: dc.clone(),
                    payment: SwapPayment {
                        calendar: &cal,
                        convention: Unadjusted,
                        lag_business_days: 0,
                    },
                    ex_coupon: Some(CpiExCouponSpec {
                        calendar: &cal,
                        period: Period::Days(2),
                        convention: Preceding,
                        end_of_month: false,
                    }),
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Linear,
                    base: CpiCouponBase::FixedBase(base),
                    notionals: vec![n],
                    real_rates: vec![1.],
                    gearings: vec![],
                    spreads: vec![-1.],
                    caps: vec![Some(k)],
                    floors: vec![Some(k)],
                    strike_mode: mode,
                    redemption: CpiLegRedemption::GrowthOnly,
                },
            )
            .unwrap();
            let c = leg.coupons()[0].underlying();
            let vanilla = c
                .price(&idx, today, &history, &df, &dc, dates, forecast)
                .unwrap();
            near(vanilla.npv, at(15, second) * 366. / 365., 1e-13);
            let accrued = c
                .accrued_amount(d(2025, 1, 13), &idx, today, &history, forecast)
                .unwrap();
            near(accrued, -at(13, second) * 2. / 365., 1e-14);
            let v = leg
                .price(today, &history, &df, &dc, dates, &pricer, forecast)
                .unwrap();
            near(v.vanilla_coupon_npv, vanilla.npv, 1e-13);
            near(v.principal_npv, at(15, second), 1e-13);
            near(v.coupon_npv, 0., 1e-13);
            let cap = v.coupons[0].caplet_rate.unwrap() * n;
            let floor = v.coupons[0].floorlet_rate.unwrap() * n;
            near(cap, at(15, second).max(0.), 1e-13);
            near(floor, (-at(15, second)).max(0.), 1e-13);
        }
    }
}
#[test]
fn realized_cpi_clamp_preserves_a_small_active_strike() {
    type D = Dual<1>;
    let today = d(2025, 1, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let dc = DayCounter::Act365Fixed;
    let c = DatedCpiCoupon::new(
        &idx,
        DatedCpiCouponTerms {
            payment_date: d(2025, 1, 2),
            accrual_start: d(2024, 1, 2),
            accrual_end: d(2025, 1, 1),
            reference_start: None,
            reference_end: None,
            ex_coupon_date: None,
            day_counter: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::FixedBase(D::from_value(100.)),
            notional: D::from_value(1e20),
            real_rate: D::one(),
            gearing: D::one(),
            spread: D::zero(),
        },
    )
    .unwrap();
    let h = MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 10, 1), 100.)]).unwrap();
    let df = FlatForwardCurve::new(today, D::zero());
    let k = D::variable(1., 0) * 1e-20;
    for mode in [
        CpiCouponStrikeMode::CouponRate,
        CpiCouponStrikeMode::IndexRatio,
    ] {
        let cap = CappedFlooredCpiCoupon::new(c.clone(), Some(k), None, mode).unwrap();
        let pricer = BlackCpiCouponPricer::constant(today, dc.clone(), D::zero());
        let v = cap
            .price(
                &idx,
                today,
                &h,
                &df,
                &dc,
                SwapValuationDates::at(today),
                &pricer,
                |_| panic!(),
            )
            .unwrap();
        near(v.npv.val, 1., 1e-14);
        near(v.npv.d[0], 1., 1e-14);
    }
}
fn legacy_surface<T: Real>(
    nominal: f64,
    k: f64,
    cap0: T,
    cap1: T,
) -> InterpolatingCpiCapFloorPriceSurface<T> {
    let today = d(2025, 1, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let history = MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 10, 1), 100.)]).unwrap();
    let basis = InterpolatingCpiCapFloorPriceBasis {
        nominal,
        observation_lag_months: 3,
        calendar: BitsetCalendar::weekend_only(),
        convention: Unadjusted,
        clock: DayCounter::Act365Fixed,
        index: idx,
        interpolation: CpiInterpolation::Flat,
    };
    let df = FlatForwardCurve::new(today, T::zero());
    InterpolatingCpiCapFloorPriceSurface::from_cap_floor_grids(
        basis,
        today,
        T::from_f64(0.031),
        &history,
        &df,
        |_| Ok(T::from_f64(100.)),
        &[k, 0.01],
        &[-0.01, -0.005],
        &[Period::Years(1), Period::Years(2)],
        &[vec![cap0, cap0], vec![cap1, cap1]],
        &[vec![cap1, cap1], vec![cap0, cap0]],
    )
    .unwrap()
}
#[test]
fn legacy_cpi_grid_preserves_small_otm_quotes_and_zciis_parity() {
    for k in [0., 1e-20] {
        let s = legacy_surface(1., k, 1e-20, 1e-300);
        let date = d(2026, 1, 1);
        near(
            s.floor_price(date, k).unwrap() / 1e-20,
            1. + k / 1e-20,
            1e-14,
        );
        near(s.cap_price(date, 0.01).unwrap() / 1e-300, 1., 1e-14);
        let history =
            MonthlyCpiHistory::try_new(&s.basis().index, vec![(d(2024, 10, 1), 100.)]).unwrap();
        let delta = 100_f64.next_up() - 100.;
        let atm = s
            .atm_rate(date, &history, |_| Ok(100_f64.next_up()))
            .unwrap();
        near(atm * 100. / delta, 1., 1e-14);
    }
}
#[test]
fn legacy_cpi_transfer_keeps_currency_and_risk_for_a_tiny_surface_face() {
    type D = Dual2<1>;
    let c = D::from_value;
    let s = legacy_surface(1e-250, 0., D::variable(1., 0) * 1e-251, c(1e-252));
    let idx = s.basis().index.clone();
    let today = d(2025, 1, 1);
    let history = MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 10, 1), 100.)]).unwrap();
    let dc = DayCounter::Act365Fixed;
    let df = FlatForwardCurve::new(today, c(0.));
    let maturity = d(2026, 1, 1);
    let trade = DatedForwardCpiCapFloor::new(
        idx,
        DatedForwardCpiCapFloorTerms {
            start: today,
            maturity,
            payment: maturity,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ExplicitBase(c(100.)),
            strike: CpiRatioStrike::AnnualRate(c(0.)),
            notional: c(1e250),
            is_cap: true,
        },
    )
    .unwrap();
    let p = InterpolatingCpiCapFloorEngine::new(&s)
        .price(
            &trade,
            today,
            &history,
            &df,
            &dc,
            SwapValuationDates::at(today),
        )
        .unwrap();
    near(p.val / 1e249, 1., 1e-13);
    near(p.d1[0] / 1e249, 1., 1e-13);
}
#[test]
fn legacy_cpi_engine_distinguishes_adjacent_explicit_bases() {
    let s = legacy_surface(1., 0., 0.1, 0.01);
    let idx = s.basis().index.clone();
    let today = d(2025, 1, 1);
    let history = MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 10, 1), 100.)]).unwrap();
    let dc = DayCounter::Act365Fixed;
    let df = FlatForwardCurve::new(today, 0.);
    let maturity = d(2026, 1, 1);
    let b = 100_f64.next_up();
    let trade = DatedForwardCpiCapFloor::new(
        idx,
        DatedForwardCpiCapFloorTerms {
            start: today,
            maturity,
            payment: maturity,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ExplicitBase(b),
            strike: CpiRatioStrike::AnnualRate(0.),
            notional: 1e15,
            is_cap: true,
        },
    )
    .unwrap();
    let p = InterpolatingCpiCapFloorEngine::new(&s)
        .price(
            &trade,
            today,
            &history,
            &df,
            &dc,
            SwapValuationDates::at(today),
        )
        .unwrap();
    let k = (b - 100.) / 100.;
    near(p, (0.1 - 9. * k) * 1e15 * (100. / b), 0.05);
    assert!(matches!(
        s.cap_price(maturity, -1.),
        Err(ForwardCpiCapFloorError::InvalidTerms)
    ));
}

fn publication_coupon_terms<T: Real>(notional: T) -> DatedCpiCouponTerms<T> {
    DatedCpiCouponTerms {
        payment_date: d(2026, 1, 18),
        accrual_start: d(2025, 1, 15),
        accrual_end: d(2026, 1, 15),
        reference_start: None,
        reference_end: None,
        ex_coupon_date: None,
        day_counter: DayCounter::Thirty360Euro,
        lag_months: 3,
        interpolation: CpiInterpolation::Flat,
        base: CpiCouponBase::FixedBase(T::from_f64(100.)),
        notional,
        real_rate: T::one(),
        gearing: T::one(),
        spread: T::zero(),
    }
}

#[test]
fn coupon_retains_its_index_and_publication_lag() {
    use ql_inflation::DatedCpiError;
    let index = MonthlyCpiIndex::us_cpi();
    let coupon = DatedCpiCoupon::new(&index, publication_coupon_terms(100.)).unwrap();
    let now = d(2025, 1, 1);
    let curve = FlatForwardCurve::new(now, 0.);
    for other in [
        MonthlyCpiIndex::uk_rpi(),
        MonthlyCpiIndex::new(index.name(), 6).unwrap(),
    ] {
        let history = MonthlyCpiHistory::empty(&other);
        let wrong = |result| {
            matches!(
                result,
                Err(DatedCpiCouponError::Cpi(DatedCpiError::WrongHistory))
            )
        };
        assert!(wrong(coupon.price(
            &other,
            now,
            &history,
            &curve,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(now),
            |_| Ok(100.)
        )));
        let capped = CappedFlooredCpiCoupon::vanilla(coupon.clone());
        assert!(matches!(
            DatedCpiLeg::from_coupons(other, vec![capped]),
            Err(DatedCpiCouponError::Cpi(DatedCpiError::WrongHistory))
        ));
    }
}

#[test]
fn same_month_base_cannot_be_later_than_the_payment_observation() {
    let index = MonthlyCpiIndex::us_cpi();
    let make = |base| {
        DatedCpiCoupon::new(
            &index,
            DatedCpiCouponTerms {
                base,
                interpolation: CpiInterpolation::Linear,
                ..publication_coupon_terms(100.)
            },
        )
    };
    for b in [
        CpiCouponBase::ContractBaseDate(d(2026, 1, 16)),
        CpiCouponBase::FixingBaseDate(d(2025, 10, 16)),
    ] {
        assert!(matches!(make(b), Err(DatedCpiCouponError::InvalidTerms)));
    }
    let same = make(CpiCouponBase::ContractBaseDate(d(2026, 1, 15))).unwrap();
    assert_eq!(same.start_observation(), Some(same.end_observation()));
    let base = make(CpiCouponBase::FixingBaseDate(d(2025, 4, 15))).unwrap();
    assert_eq!(
        base.start_observation().unwrap().second_month(),
        Some((d(2025, 5, 1), 14. / 30.))
    );
}

#[test]
fn live_cpi_caps_keep_the_small_strike_and_complementary_premium() {
    type J = Dual2<1>;
    let c = J::from_value;
    let index = MonthlyCpiIndex::us_cpi();
    let history = MonthlyCpiHistory::empty(&index);
    let now = d(2025, 1, 2);
    let curve = FlatForwardCurve::new(now, c(0.));
    let dc = DayCounter::Act365Fixed;
    let k = J::variable(1., 0) * 1e-20;
    for vol in [0_f64, 0.2, 10.] {
        let pricer = BlackCpiCouponPricer::constant(d(2024, 10, 1), dc.clone(), c(vol));
        // E[min(R,K)] = F Phi(-d1) + K Phi(d2). The active seed is
        // a relative strike change. At zero volatility R=F=1.
        let (asset, digital, curvature) = if vol == 0. {
            (0., 1., 0.)
        } else {
            let d1 = -k.val.ln() / vol + vol * 0.5;
            let d2 = d1 - vol;
            (1e20 * (-d1).norm_cdf(), d2.norm_cdf(), -d2.norm_pdf() / vol)
        };
        for mode in [
            CpiCouponStrikeMode::CouponRate,
            CpiCouponStrikeMode::IndexRatio,
        ] {
            for sign in [1., -1.] {
                let plain = DatedCpiCoupon::new(
                    &index,
                    DatedCpiCouponTerms {
                        gearing: c(sign),
                        ..publication_coupon_terms(c(1e20))
                    },
                )
                .unwrap();
                let (cap, floor) = if mode == CpiCouponStrikeMode::CouponRate && sign < 0. {
                    (None, Some(-k))
                } else {
                    (Some(k), None)
                };
                let coupon = CappedFlooredCpiCoupon::new(plain, cap, floor, mode).unwrap();
                let v = coupon
                    .price(
                        &index,
                        now,
                        &history,
                        &curve,
                        &dc,
                        SwapValuationDates::at(now),
                        &pricer,
                        |_| Ok(c(100.)),
                    )
                    .unwrap();
                near(v.npv.val, sign * (asset + digital), 2e-13);
                near(v.npv.d1[0], sign * digital, 2e-13);
                near(v.npv.d2[0][0], sign * curvature, 2e-13);
            }
        }
    }
}

#[test]
fn large_face_cpi_cash_multiplies_discount_accrual_and_rate_together() {
    let idx = MonthlyCpiIndex::us_cpi();
    let now = d(2026, 1, 17);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(now, -2_f64.ln() * 365.);
    let dates = SwapValuationDates::at(now);
    let h = MonthlyCpiHistory::try_new(&idx, vec![(d(2025, 10, 1), 100.)]).unwrap();
    let coupon = DatedCpiCoupon::new(
        &idx,
        DatedCpiCouponTerms {
            real_rate: 0.001,
            ..publication_coupon_terms(1e308)
        },
    )
    .unwrap();
    let vanilla = coupon
        .price(&idx, now, &h, &curve, &dc, dates, |_| unreachable!())
        .unwrap();
    near(vanilla.npv / 2e305, 1., 2e-15);
    let capped =
        CappedFlooredCpiCoupon::new(coupon, Some(0.00025), None, CpiCouponStrikeMode::CouponRate)
            .unwrap();
    let pricer = BlackCpiCouponPricer::constant(now, dc.clone(), 0.);
    let v = capped
        .price(
            &idx,
            now,
            &h,
            &curve,
            &dc,
            dates,
            &pricer,
            |_| unreachable!(),
        )
        .unwrap();
    near(v.npv / 5e304, 1., 2e-15);
    let opt = capped
        .stripped()
        .price(
            &idx,
            now,
            &h,
            &curve,
            &dc,
            dates,
            &pricer,
            |_| unreachable!(),
        )
        .unwrap();
    near(opt.npv / 1.5e305, 1., 2e-15);
}

#[test]
fn exact_day_fraction_does_not_create_spurious_growth_on_a_large_notional() {
    // At January 15 the interpolated level is 100 + 31 * 14/31 = 114.
    // Pricing a net-growth coupon must not capitalize the binary approximation to 14/31.
    let index = MonthlyCpiIndex::us_cpi();
    let now = d(2026, 1, 16);
    let curve = FlatForwardCurve::new(now, 0.);
    let history =
        MonthlyCpiHistory::try_new(&index, vec![(d(2025, 10, 1), 100.), (d(2025, 11, 1), 131.)])
            .unwrap();
    let coupon = DatedCpiCoupon::new(
        &index,
        DatedCpiCouponTerms {
            base: CpiCouponBase::FixedBase(114.),
            interpolation: CpiInterpolation::Linear,
            spread: -1.,
            ..publication_coupon_terms(1e20)
        },
    )
    .unwrap();
    let v = coupon
        .price(
            &index,
            now,
            &history,
            &curve,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(now),
            |_| unreachable!(),
        )
        .unwrap();
    assert_eq!(v.end_cpi, Some(114.));
    assert_eq!(v.npv, 0.);
}
