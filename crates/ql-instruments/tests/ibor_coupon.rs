use ql_ad::Dual;
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, RateIndexError};
use ql_instruments::{
    IborCoupon, IborCouponConvention, IborCouponError,
    IborCouponForecast::{AtPar, Indexed},
    IborTiming, IborVarianceModel, OvernightMarket,
};
use ql_time::{BusinessDayConvention as Bdc, Date, DayCounter as Dc, Period};
use std::sync::Arc;
fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t, "{a} vs {b}");
}

#[test]
fn stubs_forecast_over_the_selected_span_but_share_a_historical_fixing() {
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let (a, b, pay) = (d(2024, 5, 17), d(2024, 7, 2), d(2024, 7, 5));
    for (mode, lag, expected, dep_end, cash) in [
        (AtPar, 2, 0.04649372630420636, b, 7220.421073951209),
        (
            Indexed,
            2,
            0.04663784980022424,
            d(2024, 8, 19),
            7242.2172848557,
        ),
        (
            AtPar,
            0,
            0.04648773404517303,
            d(2024, 7, 4),
            7219.514847379594,
        ),
    ] {
        let c = IborCoupon::resolve(
            index.clone(),
            a,
            b,
            pay,
            Dc::Act365Fixed,
            None,
            IborCouponConvention {
                fixing_days: Some(lag),
                forecast: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let fixing = if lag == 0 { a } else { d(2024, 5, 15) };
        assert_eq!(c.fixing_date(), fixing);
        assert_eq!(c.fixing_end_date(), dep_end);
        let history = IndexFixings::try_new(&index, vec![(fixing, 0.021)]).unwrap();
        for now in [d(2024, 5, 10), d(2024, 6, 10)] {
            let yc = FlatForwardCurve::new(now, Dual::<1>::variable(0.047, 0));
            let m = OvernightMarket {
                as_of: now,
                policy: FixingPolicy::default(),
                history: &history,
                forward: &yc,
                curve_clock: &Dc::Act365Fixed,
            };
            let v = c
                .value(&m, 1e6, Dual::from_value(1.2), Dual::from_value(0.0015))
                .unwrap();
            if now < fixing {
                near(v.fixing.val, expected, 3e-15);
                near(v.amount.val, cash, 1e-7);
                let df_days = f64::from(dep_end - c.fixing_value_date());
                near(
                    v.fixing.d[0],
                    (df_days * 0.047 / 365.).exp() * (360. / 365.),
                    1e-12,
                );
            } else {
                near(v.amount.val, 3364.931506849315, 1e-10);
                assert_eq!(v.fixing.val, 0.021);
                assert_eq!(v.amount.d[0], 0.);
                near(
                    c.accrued_amount(
                        now,
                        &m,
                        1e6,
                        Dual::from_value(1.2),
                        Dual::from_value(0.0015),
                    )
                    .unwrap()
                    .val,
                    1755.616438356164,
                    1e-10,
                );
            }
        }
    }
}

#[test]
fn two_calendar_coupon_value_is_not_the_standalone_index_value() {
    let index = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let a = d(2014, 7, 4);
    let end = d(2014, 9, 4);
    let pay = d(2014, 9, 8);
    let c = IborCoupon::resolve(
        index.clone(),
        a,
        end,
        pay,
        Dc::Act365Fixed,
        None,
        Default::default(),
    )
    .unwrap()
    .with_ex_coupon_date(d(2014, 9, 1))
    .unwrap();
    assert_eq!(c.fixing_date(), d(2014, 7, 2));
    assert_eq!(c.fixing_value_date(), a);
    assert_eq!(index.value_date(c.fixing_date()).unwrap(), d(2014, 7, 7));
    assert_eq!(c.fixing_maturity_date(), d(2014, 10, 6));
    let now = d(2014, 9, 2);
    let h = IndexFixings::try_new(&index, vec![(c.fixing_date(), 0.02)]).unwrap();
    let yc = FlatForwardCurve::new(now, 0.04);
    let m = OvernightMarket {
        as_of: now,
        history: &h,
        policy: FixingPolicy::default(),
        forward: &yc,
        curve_clock: &Dc::Act365Fixed,
    };
    near(
        c.accrued_amount(now, &m, 100., 1., 0.).unwrap(),
        -2. * 0.02 * 100. / 365.,
        1e-14,
    );
    assert_eq!(c.accrued_amount(pay, &m, 100., 1., 0.).unwrap(), 0.);
    let missing = IndexFixings::empty(&index);
    assert!(matches!(
        c.value(
            &OvernightMarket {
                history: &missing,
                ..m
            },
            1.,
            1.,
            0.
        ),
        Err(IborCouponError::Index(RateIndexError::MissingFixing(_)))
    ));
}

#[test]
fn arrears_and_delayed_payment_timing_match_constant_optionlet_oracles() {
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let a = d(2024, 5, 17);
    let end = d(2024, 7, 2);
    let now = d(2024, 5, 10);
    let yc = FlatForwardCurve::new(now, 0.047);
    let h = IndexFixings::empty(&index);
    let m = OvernightMarket {
        as_of: now,
        policy: FixingPolicy::default(),
        history: &h,
        forward: &yc,
        curve_clock: &Dc::Act365Fixed,
    };
    // Compiled QuantLib, shifted Black / absolute normal total variance;
    // the last accrual spans beyond the underlying index maturity.
    for (arr, days, model, corr, vol, expected) in [
        (
            true,
            0,
            IborVarianceModel::ShiftedLognormal { displacement: 0.01 },
            None,
            0.25,
            0.04663862864783024,
        ),
        (
            true,
            5,
            IborVarianceModel::ShiftedLognormal { displacement: 0.01 },
            Some(0.3),
            0.25,
            0.04663851711327753,
        ),
        (
            false,
            5,
            IborVarianceModel::ShiftedLognormal { displacement: 0.01 },
            Some(0.3),
            0.25,
            0.04663844260385742,
        ),
        (
            true,
            150,
            IborVarianceModel::Normal,
            Some(0.3),
            0.012,
            0.04663090537658728,
        ),
    ] {
        let c = IborCoupon::resolve(
            index.clone(),
            a,
            end,
            end.add_days(days),
            Dc::Act365Fixed,
            None,
            IborCouponConvention {
                forecast: Indexed,
                in_arrears: arr,
                ..Default::default()
            },
        )
        .unwrap();
        let var = vol * vol * f64::from(c.fixing_date() - now) / 365.;
        let x = c
            .value_with_timing(
                &m,
                1e6,
                1.2,
                0.0015,
                Some(IborTiming {
                    model,
                    total_variance: var,
                    payment_correlation: corr,
                }),
            )
            .unwrap();
        near(x.adjusted_fixing, expected, 3e-15);
        if arr {
            assert_eq!(
                c.value(&m, 1e6, 1., 0.),
                Err(IborCouponError::MissingTimingModel)
            );
        }
        assert!(
            c.value_with_timing(
                &m,
                1e6,
                1.,
                0.,
                Some(IborTiming {
                    model,
                    total_variance: var,
                    payment_correlation: Some(1.5)
                })
            )
            .is_err()
        );
    }
}
#[test]
fn invalid_resolution_and_nonfinite_inputs_are_rejected() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let a = d(2024, 5, 17);
    let b = d(2024, 7, 2);
    let now = d(2024, 5, 10);
    assert!(
        IborCoupon::resolve(idx.clone(), b, a, b, Dc::Act360, None, Default::default()).is_err()
    );
    let c = IborCoupon::resolve(
        idx.clone(),
        a,
        b,
        b,
        Dc::Act360,
        None,
        IborCouponConvention {
            fixing_convention: Bdc::Following,
            ..Default::default()
        },
    )
    .unwrap();
    let h = IndexFixings::empty(&idx);
    let f = FlatForwardCurve::new(now, 0.03);
    let m = OvernightMarket {
        as_of: now,
        history: &h,
        policy: FixingPolicy::default(),
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    assert!(c.value(&m, 1e6, 0., 0.).is_err());
    assert!(c.accrued_amount(a, &m, 1., 1., f64::NAN).is_err());
}

#[test]
fn zero_day_lag_at_par_telescopes_across_holiday_ends() {
    use ql_curves::YieldTermStructure;
    use ql_time::BitsetCalendar;

    let cal = Arc::new(BitsetCalendar::uk_settlement());
    let gbp_3m = Arc::new(
        RateIndex::ibor(
            "GBP-LIBOR-3M",
            Period::Months(3),
            cal.clone(),
            0,
            Bdc::ModifiedFollowing,
            false,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    // 2024-08-26 is UK Summer Bank Holiday (Monday), 2024-08-24 is Saturday.
    let d0 = d(2024, 5, 24);
    let holiday_end = d(2024, 8, 26);
    assert!(!cal.is_business_day(holiday_end));
    let d2 = d(2024, 11, 26);

    for fixing_convention in [Bdc::Preceding, Bdc::Following] {
        let conv = IborCouponConvention {
            fixing_days: None, // uses index's 0-day lag
            fixing_convention,
            in_arrears: false,
            forecast: AtPar,
        };
        let c1 = IborCoupon::resolve(
            gbp_3m.clone(),
            d0,
            holiday_end,
            holiday_end,
            Dc::Act365Fixed,
            None,
            conv,
        )
        .unwrap();
        let c2 = IborCoupon::resolve(
            gbp_3m.clone(),
            holiday_end,
            d2,
            d2,
            Dc::Act365Fixed,
            None,
            conv,
        )
        .unwrap();
        assert_eq!(
            c1.fixing_end_date(),
            c2.fixing_value_date(),
            "fixing_convention={fixing_convention:?} must telescope across holiday end"
        );
        let expected_mid = if fixing_convention == Bdc::Preceding {
            d(2024, 8, 23)
        } else {
            d(2024, 8, 27)
        };
        assert_eq!(c1.fixing_end_date(), expected_mid);

        // Verify exact par telescoping when accrual matches index deposit span on a flat curve.
        let now = d(2024, 5, 1);
        let yc = FlatForwardCurve::new(now, 0.045);
        let h = IndexFixings::empty(&gbp_3m);
        let m = OvernightMarket {
            as_of: now,
            policy: FixingPolicy::default(),
            history: &h,
            forward: &yc,
            curve_clock: &Dc::Act365Fixed,
        };
        let v1 = c1.value(&m, 1.0, 1.0, 0.0).unwrap();
        let v2 = c2.value(&m, 1.0, 1.0, 0.0).unwrap();
        let df = |dt: Date| yc.discount_factor(Dc::Act365Fixed.year_fraction(now, dt, None, None));
        // Each AtPar deposit fixing equals (DF(v_i) / DF(end_i) - 1) / tau_i.
        let tau1 =
            Dc::Act365Fixed.year_fraction(c1.fixing_value_date(), c1.fixing_end_date(), None, None);
        let tau2 =
            Dc::Act365Fixed.year_fraction(c2.fixing_value_date(), c2.fixing_end_date(), None, None);
        let pv_telescoped = v1.fixing * tau1 * df(c1.fixing_end_date())
            + v2.fixing * tau2 * df(c2.fixing_end_date());
        let expected_pv = df(c1.fixing_value_date()) - df(c2.fixing_end_date());
        near(pv_telescoped, expected_pv, 1e-13);
    }
}
