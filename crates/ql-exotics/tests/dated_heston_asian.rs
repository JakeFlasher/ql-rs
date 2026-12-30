use ql_exotics::{DatedForwardStartError, DatedGeometricHestonAsian, HestonEquityMarket};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, OptionType};
use ql_models::{ForwardStartIntegration, HestonParams};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn d(i: i32) -> Date {
    Date::from_ymd(2024, 1, 2).unwrap().add_days(i)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("X", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn curve(v: [f64; 5]) -> EquityDiscountCurve {
    EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        [30, 60, 90, 120, 125]
            .into_iter()
            .zip(v)
            .map(|(i, f)| (d(i), f))
            .collect(),
    )
    .unwrap()
}
fn params() -> HestonParams<f64> {
    HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 2.,
        sigma_v: 0.,
        rho: -0.8,
    }
}

#[test]
fn seasoned_asian_reprices_joint_lognormal_moments_on_nonflat_curves() {
    let (df, dq) = (
        curve([0.997, 0.999, 0.975, 0.97, 0.96]),
        curve([0.985, 0.983, 0.98, 0.974, 0.97]),
    );
    let m = HestonEquityMarket {
        spot: 100.,
        params: params(),
        funding: &df,
        dividends: &dq,
        model_clock: &DayCounter::Act360,
    };
    let fix =
        EquityFixings::try_new(&index(), vec![(d(-4), 97.), (d(0), 102.), (d(60), 500.)]).unwrap();
    // Five equal weights, two observations already published. A holiday roll
    // gives the two coincident future dates the same Brownian increment.
    let ts: [f64; 3] = [30. / 360., 60. / 360., 60. / 360.];
    let cov: f64 = ts
        .iter()
        .map(|&u| ts.iter().map(|&v| u.min(v)).sum::<f64>())
        .sum::<f64>()
        * 0.04
        / 25.;
    let mu = (97.0_f64.ln()
        + 102.0_f64.ln()
        + ts.iter()
            .zip([30, 60, 60])
            .map(|(&time, i)| {
                (100. * dq.discount_factor(d(i)).unwrap() / df.discount_factor(d(i)).unwrap()).ln()
                    - 0.02 * time
            })
            .sum::<f64>())
        / 5.;
    let avg = (mu + cov / 2.).exp();
    for side in [OptionType::Call, OptionType::Put] {
        let tr = DatedGeometricHestonAsian::new(
            index(),
            [-4, 0, 30, 60, 60].map(d).to_vec(),
            d(120),
            d(125),
            99.8,
            7.,
            side,
        )
        .unwrap();
        let v = tr
            .price(d(0), &m, &fix, true, ForwardStartIntegration::default())
            .unwrap();
        let expected = ql_vol::black76_price(avg, 99.8, cov.sqrt(), 1., 0.96 * 7., side.is_call());
        assert!((v.expected_average.unwrap() - avg).abs() < 2e-13);
        assert!((v.price - expected).abs() < 2e-12);
    }
}
#[test]
fn fully_observed_during_payment_lag_avoids_product_overflow() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: f64::NAN,
        params: params(),
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let dates: Vec<_> = (-200..=0).map(d).collect();
    let x = 100.0_f64.next_up();
    let fix = EquityFixings::try_new(&index(), dates.iter().map(|&d| (d, x)).collect()).unwrap();
    let tr =
        DatedGeometricHestonAsian::new(index(), dates, d(90), d(120), 100., 1e15, OptionType::Call)
            .unwrap();
    let v = tr
        .price(d(30), &m, &fix, true, ForwardStartIntegration::default())
        .unwrap();
    assert_eq!(v.evaluations, 0);
    assert!((v.price - (x - 100.) * 1e15).abs() < 3e-14);
    assert_eq!(v.expected_average, Some(x));
    let empty = EquityFixings::empty(&index());
    assert!(matches!(
        tr.price(d(30), &m, &empty, true, ForwardStartIntegration::default()),
        Err(DatedForwardStartError::MissingFixing(_))
    ));
    assert!(
        tr.price(
            d(120),
            &m,
            &empty,
            false,
            ForwardStartIntegration::default()
        )
        .unwrap()
        .expected_average
        .is_none()
    );
}

#[test]
fn a_live_zero_diffusion_fixing_preserves_the_original_share_difference() {
    let flat = curve([1.; 5]);
    let x = 100.0_f64.next_up();
    let m = HestonEquityMarket {
        spot: x,
        params: HestonParams {
            v0: 0.,
            theta: 0.,
            ..params()
        },
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let fix = EquityFixings::empty(&index());
    let t = DatedGeometricHestonAsian::new(
        index(),
        vec![d(30), d(60)],
        d(90),
        d(120),
        100.,
        1e15,
        OptionType::Call,
    )
    .unwrap();
    let value = t
        .price(d(0), &m, &fix, true, ForwardStartIntegration::default())
        .unwrap();
    assert!(
        (value.price - 1e15 * (x - 100.)).abs() < 3e-14,
        "{}",
        value.price
    );
}

#[test]
fn observed_opposite_geometric_moves_keep_the_second_order_gap() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: f64::NAN,
        params: params(),
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let eps = f64::EPSILON;
    let fix = EquityFixings::try_new(&index(), vec![(d(-1), 1. - eps), (d(0), 1. + eps)]).unwrap();
    let deal = DatedGeometricHestonAsian::new(
        index(),
        vec![d(-1), d(0)],
        d(120),
        d(125),
        1.,
        1.,
        OptionType::Put,
    )
    .unwrap();
    let p = deal
        .price(d(0), &m, &fix, true, ForwardStartIntegration::default())
        .unwrap();
    assert!((p.price / (eps * eps) - 0.5).abs() < 1e-13, "{p:?}");
    assert_eq!(p.expected_average, Some(1.));
}

#[test]
fn large_geometric_contract_needs_only_a_representable_premium() {
    let flat = curve([1.; 5]);
    let m = HestonEquityMarket {
        spot: 100.,
        params: params(),
        funding: &flat,
        dividends: &flat,
        model_clock: &DayCounter::Act365Fixed,
    };
    let history = EquityFixings::empty(&index());
    let deal = DatedGeometricHestonAsian::new(
        index(),
        vec![d(90)],
        d(120),
        d(125),
        100.,
        1e307,
        OptionType::Call,
    )
    .unwrap();
    let p = deal
        .price(d(0), &m, &history, true, ForwardStartIntegration::default())
        .unwrap();
    let expected = ql_vol::black76_undiscounted(100., 100., 0.2, 90. / 365., true);
    assert!((p.price / 1e307 - expected).abs() < 1e-12, "{p:?}");
}
