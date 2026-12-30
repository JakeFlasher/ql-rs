use ql_exotics::{DatedForwardStartError, DatedHestonForwardStart, HestonEquityMarket};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, OptionType};
use ql_models::{ForwardStartIntegration, ForwardStartUnits, HestonParams};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;

fn date(n: i32) -> Date {
    Date::from_ymd(2024, 1, 2).unwrap().add_days(n)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("X", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn curves() -> (EquityDiscountCurve, EquityDiscountCurve) {
    let curve = |v: [f64; 4]| {
        EquityDiscountCurve::new(
            date(0),
            DayCounter::Act365Fixed,
            [60, 100, 150, 163]
                .into_iter()
                .zip(v)
                .map(|(i, f)| (date(i), f))
                .collect(),
        )
        .unwrap()
    };
    (
        curve([0.997, 0.983, 0.971, 0.969]),
        curve([0.995, 0.991, 0.983, 0.97]),
    )
}
fn trade(u: ForwardStartUnits, side: OptionType) -> DatedHestonForwardStart {
    DatedHestonForwardStart::new(index(), (date(60), date(150), date(163)), 1.02, 4., side, u)
        .unwrap()
}
fn params() -> HestonParams<f64> {
    HestonParams {
        v0: 0.065,
        theta: 0.04,
        kappa: 1.75,
        rho: -0.8,
        sigma_v: 0.,
    }
}
#[test]
fn forward_discount_and_stochastic_clock_are_separate_from_delivery() {
    let (fund, div) = curves();
    let m = HestonEquityMarket {
        spot: 101.,
        params: params(),
        funding: &fund,
        dividends: &div,
        model_clock: &DayCounter::Act360,
    };
    let future =
        EquityFixings::try_new(&index(), vec![(date(60), 1.), (date(150), 1000.)]).unwrap();
    let (reset, tau) = (60. / 360., 90. / 360.);
    let w = m.params.theta * tau
        + (m.params.v0 - m.params.theta)
            * (-m.params.kappa * reset).exp()
            * (-(-m.params.kappa * tau).exp_m1())
            / m.params.kappa;
    let f = (0.983 / 0.995) / (0.971 / 0.997);
    for side in [OptionType::Call, OptionType::Put] {
        let unit = ql_vol::black76_price(f, 1.02, w.sqrt(), 1., 4. * 0.969, side.is_call());
        for u in [ForwardStartUnits::Currency, ForwardStartUnits::Ratio] {
            let v = trade(u, side)
                .price(
                    date(0),
                    &m,
                    &future,
                    true,
                    ForwardStartIntegration::default(),
                )
                .unwrap();
            let want = if u == ForwardStartUnits::Currency {
                unit * 101. * 0.995 / 0.997
            } else {
                unit
            };
            assert!((v.price - want).abs() < 2e-12);
            assert_eq!(v.evaluations, 0);
        }
    }
}
#[test]
fn seasoned_strike_uses_observed_reset_not_the_new_spot() {
    let (fund, div) = curves();
    let mut p = params();
    p.sigma_v = 0.37;
    let m = HestonEquityMarket {
        spot: 101.,
        params: p,
        funding: &fund,
        dividends: &div,
        model_clock: &DayCounter::Act365Fixed,
    };
    let h = EquityFixings::try_new(&index(), vec![(date(60), 87.), (date(150), 1.)]).unwrap();
    for day in [60, 100] {
        let v = |side, u| {
            trade(u, side)
                .price(date(day), &m, &h, true, ForwardStartIntegration::default())
                .unwrap()
                .price
        };
        let (c, p) = (
            v(OptionType::Call, ForwardStartUnits::Currency),
            v(OptionType::Put, ForwardStartUnits::Currency),
        );
        let df = fund.relative_discount(date(day), date(150)).unwrap();
        let dq = div.relative_discount(date(day), date(150)).unwrap();
        assert!(
            ((c - p)
                - 4. * fund.relative_discount(date(150), date(163)).unwrap()
                    * (101. * dq - 1.02 * 87. * df))
                .abs()
                < 1e-10
        );
        assert!((v(OptionType::Call, ForwardStartUnits::Ratio) - c / 87.).abs() < 1e-10);
    }
    let missing = EquityFixings::empty(&index());
    assert!(matches!(
        trade(ForwardStartUnits::Currency, OptionType::Put).price(
            date(61),
            &m,
            &missing,
            true,
            ForwardStartIntegration::default()
        ),
        Err(DatedForwardStartError::MissingFixing(_))
    ));
}
#[test]
fn fixed_and_paid_cash_need_no_live_model() {
    let (fund, div) = curves();
    let m = HestonEquityMarket {
        spot: f64::NAN,
        params: HestonParams {
            rho: 2.,
            ..params()
        },
        funding: &fund,
        dividends: &div,
        model_clock: &DayCounter::Act365Fixed,
    };
    let h = EquityFixings::try_new(&index(), vec![(date(60), 87.), (date(150), 110.)]).unwrap();
    let t = trade(ForwardStartUnits::Ratio, OptionType::Call);
    let payout = 4. * (110. / 87. - 1.02);
    for (day, include, want) in [
        (150, true, payout * 0.969 / 0.971),
        (163, true, payout),
        (163, false, 0.),
        (170, true, 0.),
    ] {
        let v = t
            .price(
                date(day),
                &m,
                &h,
                include,
                ForwardStartIntegration::default(),
            )
            .unwrap();
        assert!((v.price - want).abs() < 3e-15);
        assert_eq!(v.evaluations, 0);
    }
    assert!(matches!(
        t.price(
            date(155),
            &m,
            &EquityFixings::empty(&index()),
            true,
            ForwardStartIntegration::default()
        ),
        Err(DatedForwardStartError::MissingFixing(_))
    ));
}

#[test]
fn seasoned_price_does_not_round_a_nonzero_cash_strike_gap_to_zero() {
    let curve =
        EquityDiscountCurve::new(date(0), DayCounter::Act365Fixed, vec![(date(163), 1.)]).unwrap();
    let m = HestonEquityMarket {
        spot: 100.0_f64.next_up(),
        params: HestonParams {
            v0: 0.,
            theta: 0.,
            ..params()
        },
        funding: &curve,
        dividends: &curve,
        model_clock: &DayCounter::Act365Fixed,
    };
    let fix =
        EquityFixings::try_new(&index(), vec![(date(60), 100.), (date(150), m.spot)]).unwrap();
    let k = 1.0_f64.next_up();
    for u in [ForwardStartUnits::Currency, ForwardStartUnits::Ratio] {
        let tr = DatedHestonForwardStart::new(
            index(),
            (date(60), date(150), date(163)),
            k,
            1e16,
            OptionType::Put,
            u,
        )
        .unwrap();
        let wanted = k.mul_add(100., -m.spot) * 1e16
            / if u == ForwardStartUnits::Currency {
                1.
            } else {
                100.
            };
        for asof in [146, 150] {
            let v = tr
                .price(
                    date(asof),
                    &m,
                    &fix,
                    true,
                    ForwardStartIntegration::default(),
                )
                .unwrap();
            assert!((v.price / wanted - 1.).abs() < 5e-15);
        }
    }
}

#[test]
fn observed_forward_start_combines_all_cash_scales_before_rounding() {
    let curve = EquityDiscountCurve::new(
        date(0),
        DayCounter::Act365Fixed,
        vec![(date(150), 1.), (date(163), 1e-100)],
    )
    .unwrap();
    let m = HestonEquityMarket {
        spot: f64::NAN,
        params: params(),
        funding: &curve,
        dividends: &curve,
        model_clock: &DayCounter::Act365Fixed,
    };
    let fix =
        EquityFixings::try_new(&index(), vec![(date(60), 1e-300), (date(150), 2e-300)]).unwrap();
    for (units, expected) in [
        (ForwardStartUnits::Currency, 1e-200),
        (ForwardStartUnits::Ratio, 1e100),
    ] {
        let trade = DatedHestonForwardStart::new(
            index(),
            (date(60), date(150), date(163)),
            1.,
            1e200,
            OptionType::Call,
            units,
        )
        .unwrap();
        let p = trade
            .price(
                date(150),
                &m,
                &fix,
                true,
                ForwardStartIntegration::default(),
            )
            .unwrap();
        assert!((p.price / expected - 1.).abs() < 1e-12, "{p:?}");
        assert_eq!(p.evaluations, 0);
    }
}
