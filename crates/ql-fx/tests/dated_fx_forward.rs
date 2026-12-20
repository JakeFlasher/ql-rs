use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    DiscountCurve, FlatForwardCurve, SwapValuationDates, YieldTermStructure, ZeroCurve,
};
use ql_fx::*;
use ql_time::{BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter as Dc, Period};
use std::sync::Arc;

#[test]
fn outright_fx_forward_matches_quantlib_discounting_engine_and_invariants() {
    // Verified against compiled C++ QuantLib `2bcbddf` `DiscountingFxForwardEngine`:
    // today = 2024-03-15, TARGET T+2 settlement = 2024-03-19, maturity = 2024-09-15,
    // USD flat 5%, SGD flat 3.5% (Act365Fixed), spot = 1.35 SGD/USD,
    // pay 1,000,000 USD, receive 1,360,000 SGD.
    let today = Date::from_ymd(2024, 3, 15).unwrap();
    let spot_date = Date::from_ymd(2024, 3, 19).unwrap();
    let maturity = Date::from_ymd(2024, 9, 15).unwrap();

    let schedule =
        FxSpotSchedule::new(2, Arc::new(BitsetCalendar::target()), Bdc::Following, false);
    assert_eq!(schedule.spot_date(today).unwrap(), spot_date);

    let usd_curve = FlatForwardCurve::new(today, 0.05);
    let sgd_curve = FlatForwardCurve::new(today, 0.035);
    let market = DatedFxForwardMarket {
        base_discount: &usd_curve,
        base_discount_clock: &Dc::Act365Fixed,
        quote_discount: &sgd_curve,
        quote_discount_clock: &Dc::Act365Fixed,
        spot_fx: 1.35,
        spot_date,
    };

    let fwd = DatedFxForward::new(
        1_000_000.0,
        Currency::USD,
        1_360_000.0,
        Currency::SGD,
        maturity,
        true,
    )
    .unwrap();

    let val_usd = fwd
        .price(&market, SwapValuationDates::at(today), Currency::USD)
        .unwrap();
    let val_sgd = fwd
        .price(&market, SwapValuationDates::at(today), Currency::SGD)
        .unwrap();

    assert!((val_usd.fair_forward_rate - 1.340050543359348).abs() <= 1e-12);
    assert!((val_usd.fair_forward_points - (1.340050543359348 - 1.35)).abs() <= 1e-12);
    assert!((val_usd.npv - 14516.54589791782).abs() <= 1e-9);
    assert!((val_usd.npv_source_currency - 14516.54589791782).abs() <= 1e-9);
    assert!((val_usd.npv_target_currency - 19600.55870703133).abs() <= 1e-8);
    assert!((val_sgd.npv - val_usd.npv_target_currency).abs() <= 1e-12);
    assert!(!val_usd.near_leg_entitled);
    assert!(val_usd.far_leg_entitled);

    let money_sgd = fwd
        .npv_money(&market, SwapValuationDates::at(today), Currency::SGD)
        .unwrap();
    assert_eq!(money_sgd.currency(), Currency::SGD);
    assert!((money_sgd.value() - 19600.55870703133).abs() <= 1e-8);

    // Opposite direction (receive USD, pay SGD) negates NPV identically.
    let fwd_long_usd = DatedFxForward::from_rate(
        1_000_000.0,
        Currency::USD,
        Currency::SGD,
        1.36,
        maturity,
        false,
    )
    .unwrap();
    let val_long = fwd_long_usd
        .price(&market, SwapValuationDates::at(today), Currency::USD)
        .unwrap();
    assert!((val_long.npv + val_usd.npv).abs() <= 1e-10);

    // ATM outright forward has zero NPV on any npv_date (`today` or `spot_date`).
    let atm = DatedFxForward::from_rate(
        1_000_000.0,
        Currency::USD,
        Currency::SGD,
        val_usd.fair_forward_rate,
        maturity,
        true,
    )
    .unwrap();
    for npv_date in [today, spot_date] {
        let dates = SwapValuationDates {
            settlement: today,
            npv_date,
            include_settlement_payments: false,
        };
        let v = atm.price(&market, dates, Currency::USD).unwrap();
        assert!(v.npv.abs() <= 1e-9);
        assert!(v.npv_target_currency.abs() <= 1e-9);
    }

    // Reporting in a third currency is rejected cleanly.
    assert!(matches!(
        fwd.price(&market, SwapValuationDates::at(today), Currency::EUR),
        Err(DatedFxForwardError::InvalidReportingCurrency { .. })
    ));
}

#[test]
fn two_leg_fx_swap_settlement_entitlement_and_seasoned_spot_leg() {
    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let spot_date = Date::from_ymd(2024, 5, 17).unwrap();
    let maturity = Date::from_ymd(2024, 8, 19).unwrap();

    let eur_curve = FlatForwardCurve::new(as_of, 0.036);
    let usd_curve = FlatForwardCurve::new(as_of, 0.053);
    let spot_fx = 1.0850;
    let market = DatedFxForwardMarket {
        base_discount: &eur_curve,
        base_discount_clock: &Dc::Act365Fixed,
        quote_discount: &usd_curve,
        quote_discount_clock: &Dc::Act365Fixed,
        spot_fx,
        spot_date,
    };

    // 1. Par spot-starting FX swap has zero NPV at inception (`as_of < spot_date`).
    let fair_pts = market.forward_points(maturity).unwrap();
    let par_swap = DatedFxForward::fx_swap(
        10_000_000.0,
        Currency::EUR,
        Currency::USD,
        spot_date,
        spot_fx,
        maturity,
        fair_pts,
        true,
    )
    .unwrap();
    let par_val = par_swap
        .price(&market, SwapValuationDates::at(as_of), Currency::USD)
        .unwrap();
    assert!(par_val.near_leg_entitled);
    assert!(par_val.far_leg_entitled);
    assert!(par_val.npv.abs() <= 1e-8);
    assert!((par_val.fair_swap_points - fair_pts).abs() <= 1e-14);

    // 2. Off-market FX swap (`near_rate = 1.0800`, `pts = 0.0040`) on settlement = spot_date:
    //    - `include_settlement_payments = true` retains the unsettled spot exchange (`+10M * (1.0850 - 1.0800) = +50,000 USD` at spot_date),
    //    - `include_settlement_payments = false` drops the settled spot leg and matches the standalone far-leg forward!
    let off_swap = DatedFxForward::fx_swap(
        10_000_000.0,
        Currency::EUR,
        Currency::USD,
        spot_date,
        1.0800,
        maturity,
        0.0040,
        true,
    )
    .unwrap();
    let far_only = DatedFxForward::from_rate(
        10_000_000.0,
        Currency::EUR,
        Currency::USD,
        1.0840,
        maturity,
        true,
    )
    .unwrap();

    let with_spot = off_swap
        .price(
            &market,
            SwapValuationDates {
                settlement: spot_date,
                npv_date: spot_date,
                include_settlement_payments: true,
            },
            Currency::USD,
        )
        .unwrap();
    let ex_spot = off_swap
        .price(
            &market,
            SwapValuationDates {
                settlement: spot_date,
                npv_date: spot_date,
                include_settlement_payments: false,
            },
            Currency::USD,
        )
        .unwrap();
    let far_val = far_only
        .price(
            &market,
            SwapValuationDates {
                settlement: spot_date,
                npv_date: spot_date,
                include_settlement_payments: false,
            },
            Currency::USD,
        )
        .unwrap();

    assert!(with_spot.near_leg_entitled);
    assert!(!ex_spot.near_leg_entitled);
    assert!((ex_spot.npv - far_val.npv).abs() <= 1e-10);
    assert!((with_spot.npv - ex_spot.npv - 50_000.0).abs() <= 1e-9);

    // 3. Seasoned FX swap whose near leg settled strictly before `as_of` (`near_date < reference_date`)!
    let past_near = Date::from_ymd(2024, 5, 8).unwrap();
    let seasoned_swap = DatedFxForward::fx_swap(
        10_000_000.0,
        Currency::EUR,
        Currency::USD,
        past_near,
        1.0760,
        maturity,
        0.0080,
        true,
    )
    .unwrap();
    let seasoned_val = seasoned_swap
        .price(&market, SwapValuationDates::at(as_of), Currency::USD)
        .unwrap();
    let far_at_asof = far_only
        .price(&market, SwapValuationDates::at(as_of), Currency::USD)
        .unwrap();
    assert!(!seasoned_val.near_leg_entitled);
    assert!(seasoned_val.far_leg_entitled);
    assert!((seasoned_val.npv - far_at_asof.npv).abs() <= 1e-10);

    // 4. Fully settled / expired after maturity_date.
    let post_mat = Date::from_ymd(2024, 8, 20).unwrap();
    let expired_val = seasoned_swap
        .price(&market, SwapValuationDates::at(post_mat), Currency::USD)
        .unwrap();
    assert!(!expired_val.near_leg_entitled);
    assert!(!expired_val.far_leg_entitled);
    assert_eq!(expired_val.npv, 0.0);
}

#[test]
fn fx_swap_curve_bootstrap_matches_quantlib_usd_ars_and_eur_usd_oracles() {
    // 1. Exact USD/ARS curve from C++ QuantLib `test-suite/piecewiseyieldcurve.cpp:2094-2203`
    //    (where >100% ARS rates require retries in QuantLib's default IterativeBootstrap).
    let as_of = Date::from_ymd(2019, 9, 25).unwrap();
    let dc = Dc::Act365Fixed;
    let usd_dates_dfs = [
        (Date::from_ymd(2019, 9, 26).unwrap(), 0.999940837),
        (Date::from_ymd(2019, 10, 8).unwrap(), 0.999309357),
        (Date::from_ymd(2019, 10, 16).unwrap(), 0.998894646),
        (Date::from_ymd(2019, 10, 22).unwrap(), 0.998574816),
        (Date::from_ymd(2019, 10, 30).unwrap(), 0.998162528),
        (Date::from_ymd(2019, 12, 2).unwrap(), 0.996552511),
        (Date::from_ymd(2019, 12, 31).unwrap(), 0.995197584),
        (Date::from_ymd(2020, 1, 29).unwrap(), 0.993915264),
        (Date::from_ymd(2020, 3, 2).unwrap(), 0.992530008),
        (Date::from_ymd(2020, 3, 31).unwrap(), 0.991329696),
        (Date::from_ymd(2020, 4, 29).unwrap(), 0.990179606),
        (Date::from_ymd(2020, 5, 29).unwrap(), 0.989005698),
        (Date::from_ymd(2020, 7, 1).unwrap(), 0.987751691),
        (Date::from_ymd(2020, 7, 29).unwrap(), 0.986703371),
        (Date::from_ymd(2020, 8, 31).unwrap(), 0.985495036),
        (Date::from_ymd(2020, 9, 30).unwrap(), 0.984413446),
    ];
    let usd_curve = Arc::new(DiscountCurve::new(
        as_of,
        usd_dates_dfs
            .iter()
            .map(|&(d, _)| dc.year_fraction(as_of, d, None, None))
            .collect(),
        usd_dates_dfs.iter().map(|&(_, df)| df).collect(),
    ));

    let ars_spot = 56.881;
    let us_gov = Arc::new(BitsetCalendar::us_government_bond());
    let ars_sched = FxSpotSchedule::new(2, us_gov, Bdc::Following, false);
    let spot_date = ars_sched.spot_date(as_of).unwrap();
    assert_eq!(spot_date, Date::from_ymd(2019, 9, 27).unwrap());

    let ars_tenors_pts = [
        (Period::Months(1), 8.5157),
        (Period::Months(2), 12.7180),
        (Period::Months(3), 17.8310),
        (Period::Months(6), 30.3680),
        (Period::Months(9), 45.5520),
        (Period::Years(1), 60.7370),
    ];

    let ars_quotes: Vec<DatedFxSwapQuote<f64>> = ars_tenors_pts
        .iter()
        .map(|&(tenor, pts)| ars_sched.spot_quote(as_of, tenor, pts).unwrap())
        .collect();
    let ars_helpers: Vec<DatedFxSwapHelper> = ars_tenors_pts
        .iter()
        .map(|&(tenor, pts)| {
            DatedFxSwapHelper::from_tenor(
                as_of,
                tenor,
                &ars_sched,
                pts,
                ars_spot,
                XccyLeg::Base,
                usd_curve.clone(),
                dc.clone(),
                dc.clone(),
            )
            .unwrap()
        })
        .collect();

    let ars_curve = bootstrap_dated_fx_swap_curve(
        &FxSwapBootstrapSpec {
            reference_date: as_of,
            spot_date,
            spot_fx: ars_spot,
            collateral_leg: XccyLeg::Base,
            collateral_curve: usd_curve.as_ref(),
            collateral_clock: &dc,
            target_clock: &dc,
        },
        &ars_quotes,
    )
    .unwrap();
    let ars_curve_via_helpers = bootstrap_dated_fx_swap_helpers(as_of, &ars_helpers).unwrap();

    // Exact C++ QuantLib `2bcbddf` oracle reference values (QuantLib default IterativeBootstrap accuracy = 1e-12).
    let expected_ars = [
        (Date::from_ymd(2019, 10, 28).unwrap(), 0.8605014305751406),
        (Date::from_ymd(2019, 11, 27).unwrap(), 0.8073553791729002),
        (Date::from_ymd(2019, 12, 27).unwrap(), 0.7510377768492584),
        (Date::from_ymd(2020, 3, 27).unwrap(), 0.6406067000953737),
        (Date::from_ymd(2020, 6, 29).unwrap(), 0.5436289997416359),
        (Date::from_ymd(2020, 9, 28).unwrap(), 0.4718422999277104),
    ];
    let t_spot_ars = dc.year_fraction(as_of, spot_date, None, None);
    assert!((ars_curve.discount_factor(t_spot_ars) - 0.9909358745201424).abs() <= 1e-11);
    for (i, &(d, exp_df)) in expected_ars.iter().enumerate() {
        assert_eq!(ars_helpers[i].maturity_date(), d);
        let t = dc.year_fraction(as_of, d, None, None);
        assert!((ars_curve.discount_factor(t) - exp_df).abs() <= 1e-11);
        assert!(
            (ars_curve_via_helpers.discount_factor(t) - ars_curve.discount_factor(t)).abs()
                <= 1e-14
        );
        assert!(ars_helpers[i].residual(&ars_curve).unwrap().abs() <= 1e-12);
    }

    // Covered interest parity & exact zero-NPV repricing across all 6 quoted tenors.
    let ars_mkt = DatedFxForwardMarket {
        base_discount: usd_curve.as_ref(),
        base_discount_clock: &dc,
        quote_discount: &ars_curve,
        quote_discount_clock: &dc,
        spot_fx: ars_spot,
        spot_date,
    };
    for (q, &(_, pts)) in ars_quotes.iter().zip(&ars_tenors_pts) {
        let calc_fwd = ars_mkt.forward_fx(q.maturity_date).unwrap();
        assert!((calc_fwd - (ars_spot + pts)).abs() <= 1e-11);
        let swap = DatedFxForward::fx_swap(
            1_000_000.0,
            Currency::USD,
            Currency::ARS,
            spot_date,
            ars_spot,
            q.maturity_date,
            pts,
            true,
        )
        .unwrap();
        let pv = swap
            .price(&ars_mkt, SwapValuationDates::at(as_of), Currency::USD)
            .unwrap();
        assert!(pv.npv.abs() <= 1e-8);
    }

    // 2. EUR/USD with O/N + T/N + 1M..1Y EOM where collateral = Quote (USD) -> solving Base (EUR),
    //    verified against C++ QuantLib `2bcbddf` oracle!
    let d2 = Date::from_ymd(2024, 5, 15).unwrap();
    let usd_ois = Arc::new(FlatForwardCurve::new(d2, 0.053));
    let eur_spot = 1.0845;
    let tgt = Arc::new(BitsetCalendar::target());
    let us_fed = Arc::new(BitsetCalendar::us_federal_reserve());
    let short_sched = FxSpotSchedule::new(2, tgt.clone(), Bdc::Following, false)
        .with_trading_calendar(us_fed.clone());
    let eur_sched =
        FxSpotSchedule::new(2, tgt, Bdc::ModifiedFollowing, true).with_trading_calendar(us_fed);
    let eur_spot_date = eur_sched.spot_date(d2).unwrap();
    assert_eq!(eur_spot_date, Date::from_ymd(2024, 5, 17).unwrap());

    let eur_quotes = vec![
        short_sched.overnight_quote(d2, 0.000045).unwrap(),
        short_sched.tom_next_quote(d2, 0.000046).unwrap(),
        eur_sched
            .spot_quote(d2, Period::Months(1), 0.00145)
            .unwrap(),
        eur_sched
            .spot_quote(d2, Period::Months(3), 0.00440)
            .unwrap(),
        eur_sched
            .spot_quote(d2, Period::Months(6), 0.00910)
            .unwrap(),
        eur_sched.spot_quote(d2, Period::Years(1), 0.01890).unwrap(),
    ];
    let eur_curve = bootstrap_dated_fx_swap_curve(
        &FxSwapBootstrapSpec {
            reference_date: d2,
            spot_date: eur_spot_date,
            spot_fx: eur_spot,
            collateral_leg: XccyLeg::Quote,
            collateral_curve: usd_ois.as_ref(),
            collateral_clock: &dc,
            target_clock: &dc,
        },
        &eur_quotes,
    )
    .unwrap();

    let expected_eur = [
        (Date::from_ymd(2024, 5, 16).unwrap(), 0.9998962928136007),
        (Date::from_ymd(2024, 5, 17).unwrap(), 0.9997935182367965),
        (Date::from_ymd(2024, 6, 17).unwrap(), 0.9966339336513649),
        (Date::from_ymd(2024, 8, 19).unwrap(), 0.990241073345663),
        (Date::from_ymd(2024, 11, 18).unwrap(), 0.9814604499060858),
        (Date::from_ymd(2025, 5, 19).unwrap(), 0.9644284398077857),
    ];
    for (q, &(d, exp_df)) in eur_quotes.iter().zip(&expected_eur) {
        assert_eq!(q.maturity_date, d);
        let t = dc.year_fraction(d2, d, None, None);
        assert!((eur_curve.discount_factor(t) - exp_df).abs() <= 1e-14);
    }
}

#[test]
fn spot_lags_t0_t1_t2_and_joint_calendar_holiday_rolls_match_quantlib() {
    let dc = Dc::Act365Fixed;
    let can = Arc::new(BitsetCalendar::canada_settlement());
    let us_fed = Arc::new(BitsetCalendar::us_federal_reserve());

    // On Wed 2024-07-03, Canada is open on Thu 2024-07-04, while US is closed for Independence Day!
    // USD/CAD (T+1) must roll spot_date from 2024-07-04 to Fri 2024-07-05, and 1M from Mon 2024-08-05
    // (Canada Civic Holiday) to Tue 2024-08-06 — matching C++ QuantLib `FxSwapRateHelper`!
    let as_of = Date::from_ymd(2024, 7, 3).unwrap();
    let cad_sched = FxSpotSchedule::new(1, can.clone(), Bdc::ModifiedFollowing, false)
        .with_trading_calendar(us_fed.clone());
    let (cad_spot, cad_1m) = cad_sched.dates_for_tenor(as_of, Period::Months(1)).unwrap();
    assert_eq!(cad_spot, Date::from_ymd(2024, 7, 5).unwrap());
    assert_eq!(cad_1m, Date::from_ymd(2024, 8, 6).unwrap());

    // T+0 same-day spot lag (`spot_date == as_of`, `t_spot == 0`) bootstrap check.
    let t0_sched = FxSpotSchedule::new(0, us_fed, Bdc::ModifiedFollowing, false);
    assert_eq!(t0_sched.spot_date(as_of).unwrap(), as_of);
    let usd = FlatForwardCurve::new(as_of, 0.052);
    let try_quotes = [
        t0_sched.spot_quote(as_of, Period::Months(1), 0.95).unwrap(),
        t0_sched.spot_quote(as_of, Period::Months(3), 2.95).unwrap(),
    ];
    let try_curve = bootstrap_dated_fx_swap_curve(
        &FxSwapBootstrapSpec {
            reference_date: as_of,
            spot_date: as_of,
            spot_fx: 32.50,
            collateral_leg: XccyLeg::Base,
            collateral_curve: &usd,
            collateral_clock: &dc,
            target_clock: &dc,
        },
        &try_quotes,
    )
    .unwrap();
    let mkt = DatedFxForwardMarket {
        base_discount: &usd,
        base_discount_clock: &dc,
        quote_discount: &try_curve,
        quote_discount_clock: &dc,
        spot_fx: 32.50,
        spot_date: as_of,
    };
    assert!((mkt.forward_points(try_quotes[0].maturity_date).unwrap() - 0.95).abs() <= 1e-13);
    assert!((mkt.forward_points(try_quotes[1].maturity_date).unwrap() - 2.95).abs() <= 1e-13);

    // Input validation guards: empty quotes, non-increasing maturities, non-positive outright forward.
    let spec_try = FxSwapBootstrapSpec {
        reference_date: as_of,
        spot_date: as_of,
        spot_fx: 32.50,
        collateral_leg: XccyLeg::Base,
        collateral_curve: &usd,
        collateral_clock: &dc,
        target_clock: &dc,
    };
    assert!(bootstrap_dated_fx_swap_curve(&spec_try, &[]).is_err());
    assert!(bootstrap_dated_fx_swap_curve(&spec_try, &[try_quotes[1], try_quotes[0]]).is_err());
    assert!(
        bootstrap_dated_fx_swap_curve(
            &spec_try,
            &[DatedFxSwapQuote::spot_starting(
                try_quotes[0].maturity_date,
                -32.50
            )],
        )
        .is_err()
    );
}

#[test]
fn dual_and_dual2_ift_sensitivities_match_central_finite_differences() {
    // Joint 6-parameter 2nd-order AD / IFT test with T+2 spot lag (`t_spot > 0`, coupling pillar 0
    // into all subsequent pillars!):
    //   p[0] = spot_fx
    //   p[1] = 1M fwd_points
    //   p[2] = 3M fwd_points
    //   p[3] = 1Y fwd_points
    //   p[4] = base curve 2M zero rate
    //   p[5] = base curve 1Y zero rate
    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let spot_date = Date::from_ymd(2024, 5, 17).unwrap();
    let d_1m = Date::from_ymd(2024, 6, 17).unwrap();
    let d_3m = Date::from_ymd(2024, 8, 19).unwrap();
    let d_1y = Date::from_ymd(2025, 5, 19).unwrap();
    let d_eval = Date::from_ymd(2024, 11, 18).unwrap(); // off-pillar 6M forward date!
    let dc = Dc::Act365Fixed;
    let base_times = vec![60.0 / 365.0, 1.0];

    let p0 = [1.0850_f64, 0.00150, 0.00455, 0.01880, 0.0365, 0.0340];

    for collateral_leg in [XccyLeg::Base, XccyLeg::Quote] {
        // Test scalar output = off-pillar 6M zero rate of bootstrapped curve + off-pillar FX forward NPV!
        let eval_f64 = |p: [f64; 6]| -> (f64, [f64; 3]) {
            let base_curve = ZeroCurve::new(as_of, base_times.clone(), vec![p[4], p[5]]);
            let quotes = [
                DatedFxSwapQuote::spot_starting(d_1m, p[1]),
                DatedFxSwapQuote::spot_starting(d_3m, p[2]),
                DatedFxSwapQuote::spot_starting(d_1y, p[3]),
            ];
            let booted = bootstrap_dated_fx_swap_curve(
                &FxSwapBootstrapSpec {
                    reference_date: as_of,
                    spot_date,
                    spot_fx: p[0],
                    collateral_leg,
                    collateral_curve: &base_curve,
                    collateral_clock: &dc,
                    target_clock: &dc,
                },
                &quotes,
            )
            .unwrap();
            let (bd, qd): (&dyn YieldTermStructure<f64>, &dyn YieldTermStructure<f64>) =
                match collateral_leg {
                    XccyLeg::Base => (&base_curve, &booted),
                    XccyLeg::Quote => (&booted, &base_curve),
                };
            let mkt = DatedFxForwardMarket {
                base_discount: bd,
                base_discount_clock: &dc,
                quote_discount: qd,
                quote_discount_clock: &dc,
                spot_fx: p[0],
                spot_date,
            };
            let fwd = DatedFxForward::from_rate(
                1_000_000.0,
                Currency::EUR,
                Currency::USD,
                1.0920,
                d_eval,
                true,
            )
            .unwrap();
            let npv = fwd
                .price(&mkt, SwapValuationDates::at(as_of), Currency::USD)
                .unwrap()
                .npv;
            (
                npv,
                [
                    booted.discounts[0],
                    booted.discounts[1],
                    booted.discounts[2],
                ],
            )
        };

        // 1st-order `Dual<6>` check
        let vars_d1: [Dual<6>; 6] = core::array::from_fn(|i| {
            let mut d = [0.0; 6];
            d[i] = 1.0;
            Dual { val: p0[i], d }
        });
        let base_d1 = ZeroCurve::new(as_of, base_times.clone(), vec![vars_d1[4], vars_d1[5]]);
        let quotes_d1 = [
            DatedFxSwapQuote::spot_starting(d_1m, vars_d1[1]),
            DatedFxSwapQuote::spot_starting(d_3m, vars_d1[2]),
            DatedFxSwapQuote::spot_starting(d_1y, vars_d1[3]),
        ];
        let booted_d1 = bootstrap_dated_fx_swap_curve(
            &FxSwapBootstrapSpec {
                reference_date: as_of,
                spot_date,
                spot_fx: vars_d1[0],
                collateral_leg,
                collateral_curve: &base_d1,
                collateral_clock: &dc,
                target_clock: &dc,
            },
            &quotes_d1,
        )
        .unwrap();

        // 2nd-order `Dual2<6>` check
        let vars_d2: [Dual2<6>; 6] = core::array::from_fn(|i| Dual2::<6>::variable(p0[i], i));
        let base_d2 = ZeroCurve::new(as_of, base_times.clone(), vec![vars_d2[4], vars_d2[5]]);
        let quotes_d2 = [
            DatedFxSwapQuote::spot_starting(d_1m, vars_d2[1]),
            DatedFxSwapQuote::spot_starting(d_3m, vars_d2[2]),
            DatedFxSwapQuote::spot_starting(d_1y, vars_d2[3]),
        ];
        let booted_d2 = bootstrap_dated_fx_swap_curve(
            &FxSwapBootstrapSpec {
                reference_date: as_of,
                spot_date,
                spot_fx: vars_d2[0],
                collateral_leg,
                collateral_curve: &base_d2,
                collateral_clock: &dc,
                target_clock: &dc,
            },
            &quotes_d2,
        )
        .unwrap();
        let (bd2, qd2): (
            &dyn YieldTermStructure<Dual2<6>>,
            &dyn YieldTermStructure<Dual2<6>>,
        ) = match collateral_leg {
            XccyLeg::Base => (&base_d2, &booted_d2),
            XccyLeg::Quote => (&booted_d2, &base_d2),
        };
        let mkt_d2 = DatedFxForwardMarket {
            base_discount: bd2,
            base_discount_clock: &dc,
            quote_discount: qd2,
            quote_discount_clock: &dc,
            spot_fx: vars_d2[0],
            spot_date,
        };
        let fwd_d2 = DatedFxForward::from_rate(
            Dual2::<6>::from_value(1_000_000.0),
            Currency::EUR,
            Currency::USD,
            Dual2::<6>::from_value(1.0920),
            d_eval,
            true,
        )
        .unwrap();
        let npv_d2 = fwd_d2
            .price(&mkt_d2, SwapValuationDates::at(as_of), Currency::USD)
            .unwrap()
            .npv;

        let (npv_0, dfs_0) = eval_f64(p0);
        assert!((npv_d2.val - npv_0).abs() <= 1e-9);
        for k in 0..3 {
            assert!((booted_d1.discounts[k].val - dfs_0[k]).abs() <= 1e-14);
            assert!((booted_d2.discounts[k].val - dfs_0[k]).abs() <= 1e-14);
            for lane in 0..6 {
                assert!(
                    (booted_d1.discounts[k].d[lane] - booted_d2.discounts[k].d1[lane]).abs()
                        <= 1e-14
                );
            }
        }

        // Helper evaluating exact 1st-order `Dual<6>` gradients at any parameter point `p`
        // so 2nd-order `Dual2<6>` Hessians are cross-checked against BOTH value central FD
        // AND O(h^2) central FD of exact 1st-order `Dual<6>` gradients to ~1e-9!
        let eval_dual1 = |p: [f64; 6]| -> (Dual<6>, [Dual<6>; 3]) {
            let v: [Dual<6>; 6] = core::array::from_fn(|idx| {
                let mut d = [0.0; 6];
                d[idx] = 1.0;
                Dual { val: p[idx], d }
            });
            let bc = ZeroCurve::new(as_of, base_times.clone(), vec![v[4], v[5]]);
            let qs = [
                DatedFxSwapQuote::spot_starting(d_1m, v[1]),
                DatedFxSwapQuote::spot_starting(d_3m, v[2]),
                DatedFxSwapQuote::spot_starting(d_1y, v[3]),
            ];
            let bt = bootstrap_dated_fx_swap_curve(
                &FxSwapBootstrapSpec {
                    reference_date: as_of,
                    spot_date,
                    spot_fx: v[0],
                    collateral_leg,
                    collateral_curve: &bc,
                    collateral_clock: &dc,
                    target_clock: &dc,
                },
                &qs,
            )
            .unwrap();
            let (b_ref, q_ref): (
                &dyn YieldTermStructure<Dual<6>>,
                &dyn YieldTermStructure<Dual<6>>,
            ) = match collateral_leg {
                XccyLeg::Base => (&bc, &bt),
                XccyLeg::Quote => (&bt, &bc),
            };
            let m = DatedFxForwardMarket {
                base_discount: b_ref,
                base_discount_clock: &dc,
                quote_discount: q_ref,
                quote_discount_clock: &dc,
                spot_fx: v[0],
                spot_date,
            };
            let f = DatedFxForward::from_rate(
                Dual::<6>::from_value(1_000_000.0),
                Currency::EUR,
                Currency::USD,
                Dual::<6>::from_value(1.0920),
                d_eval,
                true,
            )
            .unwrap();
            let npv = f
                .price(&m, SwapValuationDates::at(as_of), Currency::USD)
                .unwrap()
                .npv;
            (npv, [bt.discounts[0], bt.discounts[1], bt.discounts[2]])
        };

        let step = 1e-5_f64;
        for j in 0..6 {
            let (mut up, mut dn) = (p0, p0);
            up[j] += step;
            dn[j] -= step;
            let (npv_f_up, dfs_f_up) = eval_f64(up);
            let (npv_f_dn, dfs_f_dn) = eval_f64(dn);
            let (npv_d_up, dfs_d_up) = eval_dual1(up);
            let (npv_d_dn, dfs_d_dn) = eval_dual1(dn);

            let fd_g_npv = (npv_f_up - npv_f_dn) / (2.0 * step);
            assert!(
                (npv_d2.d1[j] - fd_g_npv).abs() <= 5e-6 * fd_g_npv.abs().max(1.0),
                "leg={collateral_leg:?} npv grad[{j}] AD={} vs FD={fd_g_npv}",
                npv_d2.d1[j]
            );
            for k in 0..3 {
                let fd_g_df = (dfs_f_up[k] - dfs_f_dn[k]) / (2.0 * step);
                assert!(
                    (booted_d2.discounts[k].d1[j] - fd_g_df).abs() <= 1e-8,
                    "leg={collateral_leg:?} df[{k}] grad[{j}] AD={} vs FD={fd_g_df}",
                    booted_d2.discounts[k].d1[j]
                );
            }

            for i in 0..6 {
                let fd_hess_npv = (npv_d_up.d[i] - npv_d_dn.d[i]) / (2.0 * step);
                assert!((npv_d2.d2[i][j] - npv_d2.d2[j][i]).abs() <= 1e-9);
                assert!(
                    (npv_d2.d2[i][j] - fd_hess_npv).abs() <= 5e-6 * fd_hess_npv.abs().max(1.0),
                    "leg={collateral_leg:?} npv hess[{i}][{j}] AD={} vs FD={fd_hess_npv}",
                    npv_d2.d2[i][j]
                );

                for k in 0..3 {
                    let fd_hess_df = (dfs_d_up[k].d[i] - dfs_d_dn[k].d[i]) / (2.0 * step);
                    assert!(
                        (booted_d2.discounts[k].d2[i][j] - fd_hess_df).abs()
                            <= 5e-7 * fd_hess_df.abs().max(1.0),
                        "leg={collateral_leg:?} df[{k}] hess[{i}][{j}] AD={} vs FD={fd_hess_df}",
                        booted_d2.discounts[k].d2[i][j]
                    );
                }
            }
        }
    }
}

#[test]
fn dual2_ift_handles_pre_spot_overnight_followed_by_spot_starting_swap() {
    // Exercises the `k >= 1 && times[k - 1] < t_start < times[k]` branch (`O/N` T+0->T+1 followed
    // directly by spot-starting T+2->1M without T/N).
    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let d_on = Date::from_ymd(2024, 5, 16).unwrap();
    let spot_date = Date::from_ymd(2024, 5, 17).unwrap();
    let d_1m = Date::from_ymd(2024, 6, 17).unwrap();
    let dc = Dc::Act365Fixed;

    let p0 = [1.0845_f64, 0.000045, 0.00145, 0.053];
    let eval_dual1 = |p: [f64; 4]| -> [Dual<4>; 2] {
        let v: [Dual<4>; 4] = core::array::from_fn(|i| {
            let mut d = [0.0; 4];
            d[i] = 1.0;
            Dual { val: p[i], d }
        });
        let base = FlatForwardCurve::new(as_of, v[3]);
        let quotes = [
            DatedFxSwapQuote::between(as_of, d_on, v[1]),
            DatedFxSwapQuote::between(spot_date, d_1m, v[2]),
        ];
        let booted = bootstrap_dated_fx_swap_curve(
            &FxSwapBootstrapSpec {
                reference_date: as_of,
                spot_date,
                spot_fx: v[0],
                collateral_leg: XccyLeg::Base,
                collateral_curve: &base,
                collateral_clock: &dc,
                target_clock: &dc,
            },
            &quotes,
        )
        .unwrap();
        [booted.discounts[0], booted.discounts[1]]
    };

    let v2: [Dual2<4>; 4] = core::array::from_fn(|i| Dual2::<4>::variable(p0[i], i));
    let base_2 = FlatForwardCurve::new(as_of, v2[3]);
    let quotes_2 = [
        DatedFxSwapQuote::between(as_of, d_on, v2[1]),
        DatedFxSwapQuote::between(spot_date, d_1m, v2[2]),
    ];
    let booted_2 = bootstrap_dated_fx_swap_curve(
        &FxSwapBootstrapSpec {
            reference_date: as_of,
            spot_date,
            spot_fx: v2[0],
            collateral_leg: XccyLeg::Base,
            collateral_curve: &base_2,
            collateral_clock: &dc,
            target_clock: &dc,
        },
        &quotes_2,
    )
    .unwrap();

    let h = 1e-5;
    for j in 0..4 {
        let (mut up, mut dn) = (p0, p0);
        up[j] += h;
        dn[j] -= h;
        let d_up = eval_dual1(up);
        let d_dn = eval_dual1(dn);
        for i in 0..4 {
            for k in 0..2 {
                let fd_hess = (d_up[k].d[i] - d_dn[k].d[i]) / (2.0 * h);
                assert!(
                    (booted_2.discounts[k].d2[i][j] - fd_hess).abs()
                        <= 5e-7 * fd_hess.abs().max(1.0),
                    "df[{k}] hess[{i}][{j}] AD={} vs FD={fd_hess}",
                    booted_2.discounts[k].d2[i][j]
                );
            }
        }
    }
}

#[test]
fn dated_fx_forward_and_swap_bootstrap_roll_back_tape_on_err() {
    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let spot_date = Date::from_ymd(2024, 5, 17).unwrap();
    let d_1m = Date::from_ymd(2024, 6, 17).unwrap();
    let d_3m = Date::from_ymd(2024, 8, 19).unwrap();
    let d_far = Date::from_ymd(2040, 5, 15).unwrap();
    let dc = Dc::Act365Fixed;

    let guard = TapeScope::guard();
    let spot_tv = TapeScope::with_active(|t| t.input(1.0845));
    let r_base_tv = TapeScope::with_active(|t| t.input(0.04));
    let r_overflow_tv = TapeScope::with_active(|t| t.input(-100.0));
    let pts_1m_tv = TapeScope::with_active(|t| t.input(0.0015));
    let pts_bad_tv = TapeScope::with_active(|t| t.input(-2.0));

    let base_curve = FlatForwardCurve::new(as_of, r_base_tv);
    let overflow_curve = FlatForwardCurve::new(as_of, r_overflow_tv);
    let fwd = DatedFxForward::new(
        TapeVar::from_f64(1_000_000.0),
        Currency::EUR,
        TapeVar::from_f64(1_086_000.0),
        Currency::USD,
        d_far,
        true,
    )
    .unwrap();
    let bad_market = DatedFxForwardMarket {
        base_discount: &base_curve,
        base_discount_clock: &dc,
        quote_discount: &overflow_curve,
        quote_discount_clock: &dc,
        spot_fx: spot_tv,
        spot_date,
    };
    let dates = SwapValuationDates::at(as_of);

    let len_before = TapeScope::with_active(|t| t.len());
    // 1. DatedFxForward::price overflows on far leg after recording earlier discount ops.
    assert!(fwd.price(&bad_market, dates, Currency::USD).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2. DatedFxForward::npv_money rolls back on error.
    assert!(fwd.npv_money(&bad_market, dates, Currency::USD).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 3. bootstrap_dated_fx_swap_curve fails on 2nd quote after recording 1st quote's ops.
    let bad_quotes = [
        DatedFxSwapQuote::spot_starting(d_1m, pts_1m_tv),
        DatedFxSwapQuote::spot_starting(d_3m, pts_bad_tv),
    ];
    let spec = FxSwapBootstrapSpec {
        reference_date: as_of,
        spot_date,
        spot_fx: spot_tv,
        collateral_leg: XccyLeg::Base,
        collateral_curve: &base_curve,
        collateral_clock: &dc,
        target_clock: &dc,
    };
    assert!(bootstrap_dated_fx_swap_curve(&spec, &bad_quotes).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}
