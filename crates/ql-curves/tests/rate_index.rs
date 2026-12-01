use ql_ad::{Dual, Dual2};
use ql_curves::{
    DiscountCurve, FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex,
    RateIndexError as E, TodayFixing, forecast_log_growth,
};
use ql_time::{BitsetCalendar as Cal, Date, DayCounter as Dc, Period};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

#[test]
fn cpp_overnight_deposits_and_modern_publication_lags() {
    let curve = FlatForwardCurve::new(d(2021, 7, 1), 0.037);
    // QuantLib deb55dc for the deposit and forecast; publication offsets per Strata conventions.
    for (idx, fix, pay, pub_day, alpha, want) in [
        (
            RateIndex::sofr(),
            d(2021, 7, 2),
            d(2021, 7, 6),
            d(2021, 7, 6),
            4. / 360.,
            0.03650055029638777,
        ),
        (
            RateIndex::sonia(),
            d(2021, 7, 2),
            d(2021, 7, 5),
            d(2021, 7, 5),
            3. / 365.,
            0.03700562659775698,
        ),
        (
            RateIndex::tona(),
            d(2021, 7, 21),
            d(2021, 7, 26),
            d(2021, 7, 26),
            5. / 365.,
            0.03700937829671513,
        ),
        (
            RateIndex::saron(),
            d(2021, 7, 21),
            d(2021, 7, 22),
            d(2021, 7, 21),
            1. / 360.,
            0.0364950004002651,
        ),
        (
            RateIndex::saron(),
            d(2021, 7, 30),
            d(2021, 8, 2),
            d(2021, 7, 30),
            3. / 360.,
            0.03649870020598023,
        ),
    ] {
        let o = idx.resolve(fix).unwrap();
        assert_eq!(
            (
                o.fixing_date,
                o.value_date,
                o.maturity_date,
                o.publication_date,
                o.year_fraction
            ),
            (fix, fix, pay, pub_day, alpha)
        );
        assert!((idx.forecast_fixing(fix, &curve, &Dc::Act365Fixed).unwrap() - want).abs() < 1e-13);
    }
    assert!(matches!(
        RateIndex::tona().resolve(d(2021, 7, 22)),
        Err(E::InvalidFixingDate(_))
    ));
    assert_eq!(
        RateIndex::estr()
            .resolve(d(2024, 3, 28))
            .unwrap()
            .maturity_date,
        d(2024, 4, 2)
    );
    assert!(RateIndex::fed_funds().resolve(d(2024, 3, 29)).is_ok());
    assert!(RateIndex::sofr().resolve(d(2024, 3, 29)).is_err());
}

#[test]
fn historical_usd_libor_two_london_days_then_joint_roll() {
    let usd = RateIndex::usd_libor(Period::Months(3)).unwrap();
    let v = d(2014, 7, 7);
    for fix in [d(2014, 7, 2), d(2014, 7, 3)] {
        let obs = usd.resolve(fix).unwrap();
        assert_eq!(
            (obs.value_date, obs.maturity_date, obs.year_fraction),
            (v, d(2014, 10, 7), 92. / 360.)
        );
        let forward = FlatForwardCurve::new(d(2014, 7, 1), 0.037);
        assert!(
            (usd.forecast_fixing(fix, &forward, &Dc::Act365Fixed)
                .unwrap()
                - 0.03666384897948089)
                .abs()
                < 2e-15
        );
    }
    assert_eq!(usd.fixing_date(v).unwrap(), d(2014, 7, 3));
    assert_eq!(usd.value_date(d(2014, 7, 4)).unwrap(), d(2014, 7, 8));
    assert!(usd.resolve(d(2014, 8, 25)).is_err());
    let e = RateIndex::euribor(Period::Months(1)).unwrap();
    let o = e.resolve(d(2024, 3, 26)).unwrap();
    assert_eq!(
        (o.value_date, o.maturity_date),
        (d(2024, 3, 28), d(2024, 4, 30))
    );
}

#[test]
fn as_of_selection_never_leaks_future_observations() {
    let sofr = RateIndex::sofr();
    let fix = d(2021, 7, 2);
    let pubday = d(2021, 7, 6);
    let curve = FlatForwardCurve::new(fix, 0.037);
    let stored = IndexFixings::try_new(&sofr, vec![(fix, 0.012345)]).unwrap();
    let empty = IndexFixings::empty(&sofr);
    for (basis, day) in [
        (FixingBasis::FixingDate, fix),
        (FixingBasis::PublicationDate, pubday),
    ] {
        for today in [
            TodayFixing::UseIfKnown,
            TodayFixing::Require,
            TodayFixing::Forecast,
        ] {
            let policy = FixingPolicy { basis, today };
            assert_eq!(
                sofr.historical_fixing(fix, day.add_days(-1), policy, &stored),
                Ok(None)
            );
            assert_eq!(
                sofr.historical_fixing(fix, day.add_days(1), policy, &empty),
                Err(E::MissingFixing(fix))
            );
            assert_eq!(
                sofr.historical_fixing(fix, day.add_days(1), policy, &stored),
                Ok(Some(0.012345))
            );
            for hist in [&stored, &empty] {
                let v = sofr.fixing(fix, day, policy, hist, &curve, &Dc::Act365Fixed);
                if std::ptr::eq(hist, &empty) && today == TodayFixing::Require {
                    assert_eq!(v, Err(E::MissingFixing(fix)));
                } else if std::ptr::eq(hist, &empty) || today == TodayFixing::Forecast {
                    assert!((v.unwrap() - 0.03650055029638777).abs() < 2e-14);
                } else {
                    assert_eq!(v.unwrap(), 0.012345);
                }
            }
        }
    }
    assert!(matches!(
        sofr.fixing(
            fix,
            pubday,
            FixingPolicy {
                basis: FixingBasis::PublicationDate,
                today: TodayFixing::Forecast
            },
            &empty,
            &FlatForwardCurve::new(pubday, 0.037),
            &Dc::Act365Fixed
        ),
        Err(E::InvalidProjection)
    ));
    let e3 = RateIndex::euribor(Period::Months(3)).unwrap();
    let e6 = RateIndex::euribor(Period::Months(6)).unwrap();
    assert_eq!(
        e3.historical_fixing(fix, fix, FixingPolicy::default(), &IndexFixings::empty(&e6)),
        Err(E::WrongHistory)
    );
}

#[test]
fn forecast_and_historical_risk_use_separate_clocks() {
    let idx =
        RateIndex::overnight("lagged", Arc::new(Cal::weekend_only()), 1, 0, Dc::Act360).unwrap();
    let as_of = d(2024, 1, 4);
    let fix = d(2024, 1, 5);
    let o = idx.resolve(fix).unwrap();
    assert_eq!(
        (o.value_date, o.maturity_date),
        (d(2024, 1, 8), d(2024, 1, 9))
    );
    let rate = -0.001;
    let curve = FlatForwardCurve::new(as_of, Dual2::<1>::variable(rate, 0));
    let hist = IndexFixings::try_new(&idx, vec![(fix, -0.004)]).unwrap();
    let projected = idx
        .fixing(
            fix,
            as_of,
            FixingPolicy::default(),
            &hist,
            &curve,
            &Dc::Act365Fixed,
        )
        .unwrap();
    let t = 1. / 365.;
    let alpha = o.year_fraction;
    assert!((projected.val - (rate * t).exp_m1() / alpha).abs() < 8e-14);
    assert!((projected.d1[0] - t * (rate * t).exp() / alpha).abs() < 1e-14);
    assert!((projected.d2[0][0] - t * t * (rate * t).exp() / alpha).abs() < 1e-14);
    let known = idx
        .fixing(
            fix,
            fix,
            FixingPolicy::default(),
            &hist,
            &curve,
            &Dc::Act365Fixed,
        )
        .unwrap();
    assert_eq!((known.val, known.d1, known.d2), (-0.004, [0.], [[0.]]));

    let clock = Dc::Act360;
    let a = clock.year_fraction(as_of, o.value_date, None, None);
    let b = clock.year_fraction(as_of, o.maturity_date, None, None);
    let f = |df| {
        idx.forecast_fixing(
            fix,
            &DiscountCurve::new(as_of, vec![a, b], vec![0.999, df]),
            &clock,
        )
        .unwrap()
    };
    let adj = idx
        .forecast_fixing(
            fix,
            &DiscountCurve::new(
                as_of,
                vec![a, b],
                vec![Dual::<1>::from_value(0.999), Dual::variable(1.001, 0)],
            ),
            &clock,
        )
        .unwrap();
    assert!((adj.d[0] - (f(1.001 + 1e-6) - f(1.001 - 1e-6)) / 2e-6).abs() < 1e-7);
}

#[test]
fn checked_history_and_forecasts_reject_bad_market_inputs() {
    let idx = RateIndex::sofr();
    let fix = d(2024, 7, 3);
    assert_eq!(
        IndexFixings::try_new(&idx, vec![(fix, 0.1), (fix, 0.2)]),
        Err(E::DuplicateFixing(fix))
    );
    assert_eq!(
        IndexFixings::try_new(&idx, vec![(fix, f64::NAN)]),
        Err(E::InvalidFixing)
    );
    assert!(matches!(
        IndexFixings::try_new(&idx, vec![(d(2024, 7, 4), 0.0)]),
        Err(E::InvalidFixingDate(_))
    ));
    assert!(RateIndex::euribor(Period::Days(1)).is_err());
    assert!(RateIndex::usd_libor(Period::Months(-1)).is_err());
    let on =
        RateIndex::overnight("NL", Arc::new(Cal::weekend_only()), 0, 0, Dc::Act365NoLeap).unwrap();
    assert_eq!(on.resolve(d(2024, 2, 28)), Err(E::InvalidAccrual));
    let curve = FlatForwardCurve::new(fix, 1e8);
    assert_eq!(
        idx.forecast_fixing(fix, &curve, &Dc::Act360),
        Err(E::InvalidProjection)
    );
    let tiny = DiscountCurve::new(fix, vec![1.], vec![1e-310_f64]);
    assert!(
        (forecast_log_growth(fix, fix.add_days(365), &tiny, &Dc::Act365Fixed).unwrap()
            + 1e-310_f64.ln())
        .abs()
            < 1e-12
    );
}

#[test]
fn custom_ibor_lag_calendar_and_tenor_identity() {
    use ql_time::BusinessDayConvention::ModifiedFollowing;
    let make = |p| {
        RateIndex::ibor(
            "term",
            p,
            Arc::new(Cal::target()),
            0,
            ModifiedFollowing,
            true,
            Dc::Act365Fixed,
        )
        .unwrap()
    };
    let idx = make(Period::Months(12));
    let same = make(Period::Years(1));
    let fix = d(2024, 2, 29);
    let observation = idx.resolve(fix).unwrap();
    assert_eq!(observation.value_date, fix);
    assert_eq!(observation.maturity_date, d(2025, 2, 28));
    let history = IndexFixings::try_new(&same, vec![(fix, 0.02)]).unwrap();
    assert_eq!(
        idx.historical_fixing(fix, fix, FixingPolicy::default(), &history),
        Ok(Some(0.02))
    );
}
