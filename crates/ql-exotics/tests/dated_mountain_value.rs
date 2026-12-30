use ql_exotics::*;
use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityFixings, EquityVarianceCurve as V,
    SwapValuationDates,
};
use ql_mc::*;
use ql_time::{BitsetCalendar, Date, DayCounter as DC};
use std::sync::Arc;
fn t() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn asset(name: &str) -> MountainAsset {
    MountainAsset {
        index: Index::price_index(name, Arc::new(BitsetCalendar::null_calendar())).unwrap(),
        quote_unit: "USD".into(),
    }
}
fn cfg(n: usize) -> EquityPathSampling {
    EquityPathSampling {
        paths: n,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 17,
        qmc_skip: 0,
    }
}
fn val(as_of: Date) -> MountainValuation<'static> {
    MountainValuation {
        as_of,
        dates: SwapValuationDates::at(as_of),
        paths: None,
        discount: None,
    }
}

#[test]
fn seasoned_and_paid_cash_demand_only_their_own_marks_and_numeraire() {
    let t = t();
    let f = t.add_days(20);
    let pay = f.add_days(10);
    let a = asset("I");
    let book = DatedMountain::new(
        vec![a.clone()],
        t,
        vec![f],
        pay,
        MountainPayoff::Everest {
            notional: 100.,
            guarantee: 0.03,
        },
    )
    .unwrap();
    // Paid by settlement even though the historical anchor is absent.
    let v = MountainValuation {
        dates: SwapValuationDates::at(pay),
        ..val(f)
    };
    let paid = book
        .price(v, MountainToday::Published, &[], cfg(0))
        .unwrap();
    assert_eq!((paid.mean, paid.paths), (0., 0));
    let hist = [EquityFixings::try_new(&a.index, vec![(t, 100.), (f, 80.)]).unwrap()];
    let r = pay.add_days(10);
    let d = D::new(t, DC::Act360, vec![(f, 0.96), (pay, 0.94), (r, 0.93)]).unwrap();
    let dated = |n| MountainValuation {
        as_of: f,
        dates: SwapValuationDates {
            npv_date: n,
            ..SwapValuationDates::at(f)
        },
        discount: Some(&d),
        paths: None,
    };
    for (n, x) in [(t, 83. * 0.94), (pay, 83.), (r, 83. * 0.94 / 0.93)] {
        let v = book
            .price(dated(n), MountainToday::Published, &hist, cfg(0))
            .unwrap();
        assert_eq!(v.standard_error, Some(0.));
        assert_eq!(v.paths, 0);
        assert!((v.mean - x).abs() < 4e-14);
    }
    assert!(matches!(
        book.price(val(f), MountainToday::Published, &hist, cfg(0)),
        Err(MountainPricingError::Discount)
    ));
    assert!(matches!(
        book.price(dated(t), MountainToday::Published, &[], cfg(0)),
        Err(MountainPricingError::Contract(MountainError::History))
    ));
    let v = MountainValuation {
        dates: SwapValuationDates {
            include_settlement_payments: true,
            ..SwapValuationDates::at(pay)
        },
        ..val(pay)
    };
    assert_eq!(
        book.price(v, MountainToday::Published, &hist, cfg(0))
            .unwrap()
            .mean,
        83.
    );
}

#[test]
fn an_extra_market_row_preserves_the_smaller_log_contrast_at_a_lock() {
    let t = t();
    let mid = t.add_days(10);
    let e = t.add_days(20);
    let b = [asset("A"), asset("B")];
    let d = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let vol = V::new(t, DC::Act360, vec![(e, 0.)]).unwrap();
    let assets = [0, 1].map(|i| EquityPathAsset {
        index: &b[i].index,
        quote_unit: "USD",
        spot: [100., 20.][i],
        carry: &d,
        variance: &vol,
    });
    let cov = [(e, vec![vec![1., 0.], vec![0., 1.]])];
    let market = DatedLognormalPath::new(
        t,
        &[mid, e],
        &d,
        &assets,
        EquityCovariance::CommonClock(&cov),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let book = DatedMountain::new(
        b.to_vec(),
        t,
        vec![e],
        e,
        MountainPayoff::HimalayaPrice {
            strike: 0.,
            units: 1.,
        },
    )
    .unwrap();
    let st = book.resolve(t, false, MountainToday::Path, &[]).unwrap();
    let projection = st.projection(&market).unwrap();
    for (extra, level) in [(0., 20.), (1e-20, 100.), (-1e-20, 20.)] {
        let v = projection.cash(&[0.2, 0.2, extra, 0.]).unwrap();
        assert!((v / level - 0.2_f64.exp()).abs() < 1e-14);
    }
}

#[test]
fn seasoned_mark_to_spot_and_surplus_market_rows_do_not_reset_the_contract() {
    let t = t();
    let f = t.add_days(10);
    let v = f.add_days(2);
    let mid = v.add_days(4);
    let e = mid.add_days(10);
    let extra = e.add_days(2);
    let b = [asset("A"), asset("B")];
    let book = DatedMountain::new(
        b.to_vec(),
        t,
        vec![f, e],
        e,
        MountainPayoff::HimalayaPrice {
            strike: 20.,
            units: 1.,
        },
    )
    .unwrap();
    let h = [
        EquityFixings::try_new(&b[0].index, vec![(t, 100.), (f, 90.)]).unwrap(),
        EquityFixings::try_new(&b[1].index, vec![(t, 20.), (f, 24.)]).unwrap(),
    ];
    let st = book.resolve(v, false, MountainToday::Path, &h).unwrap();
    assert_eq!(st.locked_assets(), &[1]);
    let d = D::new(v, DC::Act360, vec![(extra, 1.)]).unwrap();
    let growth = D::from_log_discounts(
        v,
        DC::Act360,
        vec![(mid, 0.2), (e, 1.1_f64.ln()), (extra, 0.)],
    )
    .unwrap();
    let vol = V::new(v, DC::Act360, vec![(extra, 0.)]).unwrap();
    let cov = [(extra, vec![vec![1., 0.], vec![0., 1.]])];
    let mut a = [
        EquityPathAsset {
            index: &b[0].index,
            quote_unit: "USD",
            spot: 95.,
            carry: &growth,
            variance: &vol,
        },
        EquityPathAsset {
            index: &b[1].index,
            quote_unit: "USD",
            spot: 23.,
            carry: &d,
            variance: &vol,
        },
    ];
    let make = |a: &[EquityPathAsset<'_>]| {
        DatedLognormalPath::new(
            v,
            &[mid, e, extra],
            &d,
            a,
            EquityCovariance::CommonClock(&cov),
            CorrelationRootKind::Spectral,
        )
        .unwrap()
    };
    let p = make(&a);
    let priced = st
        .price(
            MountainValuation {
                paths: Some(&p),
                discount: Some(&d),
                ..val(v)
            },
            cfg(0),
        )
        .unwrap();
    assert_eq!(priced.paths, 0);
    assert!((priced.mean - ((24. + 95. * 1.1) / 2. - 20.)).abs() < 2e-14);
    a.swap(0, 1);
    assert!(matches!(
        st.projection(&make(&a)),
        Err(MountainPricingError::Market)
    ));
    a.swap(0, 1);
    a[1].quote_unit = "EUR";
    assert!(matches!(
        st.projection(&make(&a)),
        Err(MountainPricingError::Market)
    ));
}

#[test]
fn funded_worst_of_two_matches_exchange_option_not_horizon_correlation() {
    let t = t();
    let s = t.add_days(90);
    let e = t.add_days(360);
    let b = [asset("A"), asset("B")];
    let d = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let v = V::new(t, DC::Act360, vec![(s, 0.04), (e, 0.04)]).unwrap();
    let w = V::new(t, DC::Act360, vec![(s, 0.), (e, 0.04)]).unwrap();
    let a = [
        EquityPathAsset {
            index: &b[0].index,
            quote_unit: "USD",
            spot: 80.,
            carry: &d,
            variance: &v,
        },
        EquityPathAsset {
            index: &b[1].index,
            quote_unit: "USD",
            spot: 250.,
            carry: &d,
            variance: &w,
        },
    ];
    let c = [(e, vec![vec![1., 0.9], vec![0.9, 1.]])];
    let m = DatedLognormalPath::new(
        t,
        &[e],
        &d,
        &a,
        EquityCovariance::CommonClock(&c),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let book = DatedMountain::new(
        b.to_vec(),
        t,
        vec![e],
        e,
        MountainPayoff::Everest {
            notional: 1.,
            guarantee: 0.04,
        },
    )
    .unwrap();
    let exact = 0.04 + 2. * ql_math::norm_cdf(-0.5 * 0.08_f64.sqrt());
    let per_net = EquityPathSampling {
        driver: MultiAssetPathDriver::BurleyBridge {
            family: SobolFamily::Jaeckel,
            ordering: BridgeOrdering::Diagonal,
            direction_seed: 2,
            scramble_seed: 0,
        },
        ..cfg(1024)
    };
    let x = book
        .price(
            MountainValuation {
                paths: Some(&m),
                discount: Some(&d),
                ..val(t)
            },
            MountainToday::Path,
            &[],
            EquitySamplingPlan::Scrambles {
                per_net,
                seeds: &[2, 17, 51, 149],
            },
        )
        .unwrap();
    assert!((exact - 0.9275370839817152).abs() < 1e-14);
    assert!(
        (x.mean - exact).abs() < 0.0007,
        "{} vs {}, net SE {:?}",
        x.mean,
        exact,
        x.standard_error
    );
    assert_eq!(x.independent_samples, Some(4));
}

#[test]
fn exact_common_shock_is_not_an_exact_tie_in_forward_growth() {
    let t = t();
    let e = t.add_days(360);
    let book_assets = [asset("A"), asset("B")];
    let d = D::from_log_discounts(t, DC::Act360, vec![(e, -0.01)]).unwrap();
    let v = V::new(t, DC::Act360, vec![(e, 0.04)]).unwrap();
    let book = DatedMountain::new(
        book_assets.to_vec(),
        t,
        vec![e],
        e,
        MountainPayoff::HimalayaPrice {
            strike: 0.,
            units: 1.,
        },
    )
    .unwrap();
    let st = book.resolve(t, false, MountainToday::Path, &[]).unwrap();
    let q0 = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    for (gap, winner) in [(0., 25.), (1e-20, 100.), (-1e-20, 25.), (1e-300, 100.)] {
        let q = D::from_log_discounts(t, DC::Act360, vec![(e, gap)]).unwrap();
        let a = [
            EquityPathAsset {
                index: &book_assets[0].index,
                quote_unit: "USD",
                spot: 100.,
                carry: &q,
                variance: &v,
            },
            EquityPathAsset {
                index: &book_assets[1].index,
                quote_unit: "USD",
                spot: 25.,
                carry: &q0,
                variance: &v,
            },
        ];
        let model = DatedLognormalPath::new(
            t,
            &[e],
            &d,
            &a,
            EquityCovariance::CommonClock(&[(e, vec![vec![1.; 2]; 2])]),
            CorrelationRootKind::Spectral,
        )
        .unwrap();
        let p = st.projection(&model).unwrap();
        let mut buf = [0.; 2];
        for z in [[-0.8, 2.1], [0.2, 0.3], [1.3, 1.3]] {
            let s = model.scenario(&z, &mut buf).unwrap();
            assert_eq!(s.log_contrast(0..1, 0, 1).unwrap().to_f64(), gap);
            let cash = p.scenario_cash(s).unwrap();
            assert!((cash - winner * s.increments()[0].exp()).abs() < 5e-14);
        }
    }
}
