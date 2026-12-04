use ql_exotics::{DatedForwardStartError, DatedGeometricHestonAsian, HestonEquityMarket};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, OptionType};
use ql_models::{ForwardStartIntegration, HestonParams};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn d(i: i32) -> Date {
    Date::from_ymd(2026, 1, 9).unwrap().add_days(i)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("X", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn curve(v: [f64; 4]) -> EquityDiscountCurve {
    EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        [43, 142, 370, 383]
            .into_iter()
            .zip(v)
            .map(|(i, f)| (d(i), f))
            .collect(),
    )
    .unwrap()
}
fn model() -> HestonParams<f64> {
    HestonParams {
        v0: 0.04,
        theta: 0.04,
        rho: -0.8,
        kappa: 1.75,
        sigma_v: 0.,
    }
}
fn trade(dates: &[i32], k: f64, side: OptionType) -> DatedGeometricHestonAsian {
    DatedGeometricHestonAsian::new_average_strike(
        index(),
        dates.iter().copied().map(d).collect(),
        d(370),
        d(383),
        k,
        3.,
        side,
    )
    .unwrap()
}

#[test]
fn averaging_can_finish_before_terminal_observation() {
    let (df, dq) = (
        curve([0.992, 0.997, 0.956, 0.953]),
        curve([0.987, 0.986, 0.992, 0.991]),
    );
    let m = HestonEquityMarket {
        spot: 99.,
        params: model(),
        model_clock: &DayCounter::Act360,
        funding: &df,
        dividends: &dq,
    };
    let hist = EquityFixings::try_new(
        &index(),
        [(-2, 81.), (0, 100.), (370, 420.)]
            .map(|(t, x)| (d(t), x))
            .to_vec(),
    )
    .unwrap();
    let k = 1.13;
    for side in [OptionType::Call, OptionType::Put] {
        let tr = trade(&[-2, 0], k, side);
        let v = tr
            .price(d(0), &m, &hist, true, ForwardStartIntegration::default())
            .unwrap();
        let vanilla = ql_vol::black76_price(
            99. * 0.992 / 0.956,
            90. * k,
            0.2,
            370. / 360.,
            3. * 0.953,
            side.is_call(),
        );
        assert!((v.price - vanilla).abs() < 2e-12);
        assert!((v.expected_average.unwrap() - 90.).abs() < 1e-13);
        let fixed = tr
            .price(d(370), &m, &hist, true, ForwardStartIntegration::default())
            .unwrap();
        let want = (if side.is_call() {
            420. - 90. * k
        } else {
            90. * k - 420.
        })
        .max(0.)
            * 3.
            * 0.953
            / 0.956;
        assert!((fixed.price - want).abs() < 3e-12);
        assert_eq!(fixed.evaluations, 0);
        let missing = EquityFixings::try_new(&index(), vec![(d(-2), 81.), (d(0), 100.)]).unwrap();
        assert!(
            matches!(tr.price(d(371),&m,&missing,true,ForwardStartIntegration::default()),Err(DatedForwardStartError::MissingFixing(x)) if x==d(370))
        );
        assert_eq!(
            tr.price(
                d(383),
                &m,
                &missing,
                false,
                ForwardStartIntegration::default()
            )
            .unwrap()
            .expected_average,
            None
        );
    }
}
#[test]
fn terminal_repetitions_do_not_create_independent_average_volatility() {
    let (df, dq) = (
        curve([0.992, 0.997, 0.956, 0.953]),
        curve([0.987, 0.986, 0.992, 0.991]),
    );
    let m = HestonEquityMarket {
        spot: 99.,
        params: HestonParams {
            sigma_v: 0.75,
            ..model()
        },
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
    };
    let k = 1.0_f64.next_up();
    let tr = trade(&[370, 370, 370], k, OptionType::Put);
    let v = tr
        .price(
            d(0),
            &m,
            &EquityFixings::empty(&index()),
            true,
            ForwardStartIntegration::default(),
        )
        .unwrap();
    let want = 3. * 0.953 * (99. * 0.992 / 0.956) * (k - 1.);
    assert!((v.price / want - 1.).abs() < 2e-14);
    assert_eq!(v.evaluations, 0);
}

#[test]
fn zero_multiplier_does_not_require_irrelevant_past_averaging_prints() {
    let flat = curve([1.; 4]);
    let m = HestonEquityMarket {
        spot: 98.,
        params: model(),
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let fix = EquityFixings::empty(&index());
    for (side, x) in [(OptionType::Call, 294.), (OptionType::Put, 0.)] {
        let v = trade(&[-40, 142], 0., side)
            .price(d(0), &m, &fix, true, ForwardStartIntegration::default())
            .unwrap();
        assert_eq!(v.price, x);
        assert_eq!(v.expected_average, None);
        assert_eq!(v.evaluations, 0);
    }
}
