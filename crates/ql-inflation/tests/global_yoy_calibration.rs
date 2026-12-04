use ql_ad::{Dual2, Real};
use ql_curves::{CashflowDiscount, FlatForwardCurve, SwapValuationDates};
use ql_inflation::*;
use ql_time::{Date, DayCounter};
fn d(y: i32, m: u8, n: u8) -> Date {
    Date::from_ymd(y, m, n).unwrap()
}
fn asof() -> Date {
    d(2025, 1, 16)
}
const DC: DayCounter = DayCounter::Act365Fixed;
fn ix() -> MonthlyCpiIndex {
    MonthlyCpiIndex::eu_hicp()
}
fn leg<T: Real>(w: &[f64]) -> DatedYoyCapFloor<T> {
    let rows = w
        .iter()
        .enumerate()
        .map(|(i, &weight)| {
            let a = d(2025 + i as i32, 1, 16);
            let b = d(2026 + i as i32, 1, 16);
            let o = YoyObservation::resolve(b, 3, CpiInterpolation::Flat).unwrap();
            DatedYoyOptionlet {
                payment_date: Date(b.days() + 2),
                accrual_start: a,
                accrual_end: b,
                accrual_fraction: 1.,
                observation: o,
                vol_observation_date: o.first_month(),
                notional: weight,
                gearing: T::one(),
                spread: T::zero(),
                strikes: DatedYoyStrike::Cap(T::zero()),
            }
        })
        .collect();
    DatedYoyCapFloor::from_optionlets(YoySwapIndex::Quoted(ix()), CpiInterpolation::Flat, rows)
        .unwrap()
}
fn q<T: Real>(k: f64, c: bool, pv: T) -> DatedYoyPremium<T> {
    DatedYoyPremium {
        strike: k,
        is_cap: c,
        pv,
    }
}
fn v<'a, T: Real>(
    t: &'a DatedYoyCapFloor<T>,
    q: &'a [DatedYoyPremium<T>],
) -> DatedYoyQuoteSlice<'a, T> {
    DatedYoyQuoteSlice {
        trade: t,
        quotes: q,
        selected_forward: None,
    }
}
fn opt(s: YoyRateSupport, budget: usize) -> GlobalYoyOptions {
    GlobalYoyOptions {
        calibration: DatedYoyCalibrationOptions {
            pv_tolerance: 1e-12,
            support: s,
        },
        max_work: budget,
    }
}
fn fit(
    rows: &[DatedYoyQuoteSlice<'_, f64>],
    s: YoyRateSupport,
) -> Result<GlobalDatedYoyFit<f64>, GlobalYoyError> {
    calibrate_global_dated_yoy(
        rows,
        asof(),
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &FlatForwardCurve::new(asof(), 0.),
        &DC,
        SwapValuationDates::at(asof()),
        YoyVolModel::Bachelier,
        asof(),
        &DC,
        opt(s, 2_000_000),
    )
}
fn near(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}, {e:e}");
}
fn is_band(b: GlobalYoyBand, l: f64, u: f64, left: bool, right: bool) {
    if l.is_infinite() {
        assert_eq!(b.lower, l);
    } else {
        near(b.lower, l, 3e-15);
    }
    if u.is_infinite() {
        assert_eq!(b.upper, u);
    } else {
        near(b.upper, u, 3e-15);
    }
    assert_eq!((b.lower_attained, b.upper_attained), (left, right));
}

#[test]
fn later_premiums_identify_earlier_means_or_disprove_the_full_book() {
    let (t1, t2) = (leg(&[1.]), leg(&[1., 1.]));
    let a = [q(0., true, 0.02), q(0.04, true, 0.)];
    let b = [q(0., true, 0.05), q(0., false, 0.), q(0.04, true, 0.)];
    let rows = [v(&t1, &a), v(&t2, &b)];
    let partial = fit(&rows[..1], YoyRateSupport::Unbounded).unwrap();
    is_band(
        partial.forwards[0].band,
        f64::NEG_INFINITY,
        0.02,
        false,
        true,
    );
    let g = fit(&rows, YoyRateSupport::Unbounded).unwrap();
    for (p, f) in g.forwards.iter().zip([0.02, 0.03]) {
        is_band(p.band, f, f, true, true);
        near(p.chosen, f, 2e-17);
    }
    assert_eq!(g.forwards[0].origin, GlobalYoyOrigin::ConstraintBoundary);
    for (r, market) in g.witness.rows.iter().zip(rows) {
        for (p, q) in r.repriced_pvs.iter().zip(market.quotes) {
            near(*p, q.pv, 3e-17);
        }
    }

    // Two individually convex terms; all cumulative calls rise. The last
    // coupon nonetheless has [0.025,0.024,0.020], a negative butterfly.
    let a = [
        q(0., true, 0.030),
        q(0.01, true, 0.024),
        q(0.02, true, 0.021),
    ];
    let b = [
        q(0., true, 0.055),
        q(0., false, 0.015),
        q(0.01, true, 0.048),
        q(0.01, false, 0.028),
        q(0.02, true, 0.041),
        q(0.02, false, 0.041),
    ];
    assert!(matches!(
        fit(&[v(&t1, &a), v(&t2, &b)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Infeasible)
    ));
}

#[test]
fn open_endpoints_propagate_backward_and_a_joint_witness_is_not_a_product_of_bands() {
    let (t1, t2) = (leg(&[1.]), leg(&[1., 1.]));
    let a = [q(0., false, 0.03125), q(0.125, true, 0.0625)];
    let b = [
        q(0., false, 0.03125),
        q(0., true, 0.28125),
        q(0.125, true, 0.0625),
    ];
    let mut rows = [v(&t1, &a), v(&t2, &b)];
    let g = fit(&rows, YoyRateSupport::Unbounded).unwrap();
    is_band(g.forwards[0].band, 0.125, 0.15625, true, false);
    is_band(g.forwards[1].band, 0.09375, 0.125, false, true);
    near(g.forwards.iter().map(|x| x.chosen).sum(), 0.25, 0.);
    // The following two individually interior means do not satisfy the whole-book sum.
    rows[0].selected_forward = Some(0.1328125);
    rows[1].selected_forward = Some(0.109375);
    assert!(matches!(
        fit(&rows, YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Infeasible)
    ));
    rows[1].selected_forward = Some(0.1171875);
    assert!(fit(&rows, YoyRateSupport::Unbounded).is_ok());

    // Independent mass/tail-moment LP with an additional latent knot at 1/16.
    for (j, call, l, u, lc, uc) in [
        (0, true, 0.09375, 0.125, false, false),
        (0, false, 0.03125, 0.046875, false, true),
        (1, true, 0.03125, 0.0625, false, true),
        (1, false, 0., 0.015625, true, false),
    ] {
        let p = g.coupon_price_band(j, 0.0625, call, 2_000_000).unwrap();
        assert_eq!(p.scope, GlobalYoyPriceScope::Global);
        is_band(p.cash, l, u, lc, uc);
    }
    let cash = g.term_price_band(1, 0., true, 2_000_000).unwrap();
    is_band(cash.cash, 0.28125, 0.28125, true, true);
    assert_eq!(cash.scope, GlobalYoyPriceScope::Global);
    let sparse = g.term_price_band(1, 0.0625, true, 2_000_000).unwrap();
    assert_eq!(sparse.scope, GlobalYoyPriceScope::WitnessConditional);
    assert!(sparse.cash.lower >= 0.15625 && sparse.cash.upper <= 0.171875);
}

#[test]
fn sparse_new_strikes_are_bounded_by_original_cash_not_filled_by_vol_interpolation() {
    let t = leg(&[1.]);
    let qs = [q(0., true, 0.03125), q(0., false, 0.), q(0.125, true, 0.)];
    let g = fit(&[v(&t, &qs)], YoyRateSupport::AtLeast(-1.)).unwrap();
    let p = g.term_price_band(0, 0.0625, true, 2_000_000).unwrap();
    // Deterministic return 1/32 vs mass .25 at 1/8 give the same original book.
    assert_eq!(p.scope, GlobalYoyPriceScope::Global);
    is_band(p.cash, 0., 0.015625, true, true);
    let q0 = [q(0., true, 0.03125), q(0.125, true, 0.015625)];
    let hard = fit(&[v(&t, &q0)], YoyRateSupport::AtLeast(-1.)).unwrap();
    let open = fit(&[v(&t, &q0)], YoyRateSupport::Above(-1.)).unwrap();
    is_band(hard.forwards[0].band, -0.84375, 0.03125, true, true);
    is_band(open.forwards[0].band, -0.84375, 0.03125, false, true);
    let impossible = [q(0., true, 1e-30), q(0.125, true, 1e-30)];
    assert!(matches!(
        fit(&[v(&t, &impossible)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Infeasible)
    ));
    assert!(matches!(
        g.coupon_price_band(0, 0.0625, true, 1),
        Err(GlobalYoyError::WorkLimit)
    ));
}

#[test]
fn dated_parity_anchors_carry_forward_discount_and_full_premium_risk() {
    type J = Dual2<3>;
    let at = asof();
    let (t1, t2) = (leg::<J>(&[2500.]), leg::<J>(&[2500., 1250.]));
    let x = J::variable(0., 0);
    let y = J::variable(0., 1);
    let z = J::variable(0., 2);
    let fs = [
        J::from_value(0.021) + x * 0.004,
        J::from_value(0.027) - x * 0.003 + y * 0.002,
    ];
    let vs = [
        J::from_value(0.012) + y * 0.002,
        J::from_value(0.019) + z * 0.003 + x * y * 0.001,
    ];
    let c = FlatForwardCurve::new(at, J::from_value(0.031) + z * 0.01);
    let cc = DayCounter::Act360;
    let ds = SwapValuationDates {
        npv_date: d(2025, 2, 10),
        ..SwapValuationDates::at(at)
    };
    let dc = CashflowDiscount::new(&c, &cc, ds.npv_date).unwrap();
    let m = YoyVolModel::unit_displaced_black();
    let mut quotes = [vec![], vec![]];
    for k in [0.01, 0.023, 0.038] {
        for cap in [false, true] {
            let mut sum = J::zero();
            for (j, r) in t2.optionlets().iter().enumerate() {
                let exp = DC.year_fraction(at, r.vol_observation_date, None, None);
                let unit = m
                    .unit_price(fs[j], J::from_value(k), exp, vs[j], cap)
                    .unwrap();
                sum += dc.at(r.payment_date).unwrap() * r.notional * unit;
                if k == 0.023 || cap == (k > 0.023) {
                    quotes[j].push(q(k, cap, sum));
                }
            }
        }
    }
    let out = calibrate_global_dated_yoy(
        &[v(&t1, &quotes[0]), v(&t2, &quotes[1])],
        at,
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &c,
        &cc,
        ds,
        m,
        at,
        &DC,
        opt(YoyRateSupport::Above(-1.), 2_000_000),
    )
    .unwrap();
    assert!(!out.conditional_witness_risk);
    for (j, f) in out.witness.fixings.iter().enumerate() {
        let mut pairs = vec![(f.forward, fs[j])];
        for node in &f.vols {
            let YoyVolNode::Interior(v) = node else {
                panic!()
            };
            pairs.push((*v, vs[j]));
        }
        pairs.extend(
            out.witness.rows[j]
                .repriced_pvs
                .iter()
                .copied()
                .zip(quotes[j].iter().map(|q| q.pv)),
        );
        for (a, b) in pairs {
            near(a.val, b.val, 1e-12);
            for i in 0..3 {
                near(a.d1[i], b.d1[i], 2e-10);
                for l in 0..3 {
                    near(a.d2[i][l], b.d2[i][l], 1e-9);
                }
            }
        }
    }
}
#[test]
fn dated_known_cash_is_not_a_free_marginal_and_an_unpaid_missing_print_is_not_projected() {
    let at = asof();
    let mut known = leg::<f64>(&[400.]).optionlets()[0];
    known.accrual_start = d(2023, 11, 16);
    known.accrual_end = d(2024, 11, 16);
    known.payment_date = d(2025, 2, 14);
    known.observation =
        YoyObservation::resolve(known.accrual_end, 3, CpiInterpolation::Flat).unwrap();
    known.vol_observation_date = known.observation.first_month();
    let late = leg::<f64>(&[300.]).optionlets()[0];
    let mode = YoySwapIndex::Quoted(ix());
    let t1 = DatedYoyCapFloor::from_optionlets(mode.clone(), CpiInterpolation::Flat, vec![known])
        .unwrap();
    let t2 =
        DatedYoyCapFloor::from_optionlets(mode, CpiInterpolation::Flat, vec![known, late]).unwrap();
    let a = [q(0., false, 4.), q(0., true, 0.)];
    let b = [q(0., false, 5.25), q(0., true, 7.25)];
    let rs = [v(&t1, &a), v(&t2, &b)];
    let c = FlatForwardCurve::new(at, 0.);
    let run = |h| {
        calibrate_global_dated_yoy(
            &rs,
            at,
            YoyHistory::Quoted(h),
            &c,
            &DC,
            SwapValuationDates::at(at),
            YoyVolModel::Bachelier,
            at,
            &DC,
            opt(YoyRateSupport::Unbounded, 100_000),
        )
    };
    let missing = MonthlyYoyHistory::empty(&ix());
    assert!(matches!(
        run(&missing),
        Err(GlobalYoyError::Market(
            DatedYoyCalibrationError::Observation(DatedYoyError::MissingFixing(_))
        ))
    ));
    let h =
        MonthlyYoyHistory::try_new(&ix(), vec![(known.observation.first_month(), -0.01)]).unwrap();
    let out = run(&h).unwrap();
    assert_eq!(out.forwards.len(), 1);
    assert_eq!(out.forwards[0].row, 1);
    is_band(out.forwards[0].band, 0.02, 0.02, true, true);
    assert_eq!(out.witness.rows[0].new_live_annuity, 0.);
    is_band(
        out.term_price_band(0, 0.005, false, 100000).unwrap().cash,
        6.,
        6.,
        true,
        true,
    );
    assert!(matches!(
        out.coupon_price_band(0, 0.005, false, 1000),
        Err(GlobalYoyError::Market(
            DatedYoyCalibrationError::InvalidInput
        ))
    ));
}

#[test]
fn separate_price_bands_are_global_only_for_the_events_the_data_constrain() {
    let (t1, t2) = (leg(&[1.]), leg(&[1., 1.]));
    let a = [q(0., true, 0.0625), q(0., false, 0.), q(0.125, true, 0.)];
    let b = [q(0., true, 0.09375), q(0., false, 0.), q(0.125, true, 0.)];
    let g = fit(&[v(&t1, &a), v(&t2, &b)], YoyRateSupport::AtLeast(-1.)).unwrap();
    // Both means pinned: sum of conditional extra-strike bounds is globally attainable.
    let p = g.term_price_band(1, 0.0625, true, 1_000_000).unwrap();
    assert_eq!(p.scope, GlobalYoyPriceScope::Global);
    is_band(p.cash, 0., 0.046875, true, true);
    // Dollar weights scale both financial bounds, not annualized rates.
    let t = leg(&[5.]);
    let v0 = [q(0., true, 0.15625), q(0., false, 0.), q(0.125, true, 0.)];
    let g = fit(&[v(&t, &v0)], YoyRateSupport::AtLeast(-1.)).unwrap();
    is_band(g.forwards[0].band, 0.03125, 0.03125, true, true);
    is_band(
        g.coupon_price_band(0, 0.0625, true, 50000).unwrap().cash,
        0.,
        0.078125,
        true,
        true,
    );
}

#[test]
fn budget_no_native_forward_and_unsupported_missing_grid_are_honestly_distinguished() {
    let a = leg(&[1.]);
    let b = leg(&[1., 1.]);
    let p = [q(0., true, 0.02), q(0.04, true, 0.)];
    let p2 = [q(0., true, 0.05), q(0., false, 0.), q(0.04, true, 0.)];
    let r = [v(&a, &p), v(&b, &p2)];
    let g = fit(&r, YoyRateSupport::Unbounded).unwrap();
    let market = |budget| {
        calibrate_global_dated_yoy(
            &r,
            asof(),
            YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
            &FlatForwardCurve::new(asof(), 0.),
            &DC,
            SwapValuationDates::at(asof()),
            YoyVolModel::Bachelier,
            asof(),
            &DC,
            opt(YoyRateSupport::Unbounded, budget),
        )
    };
    assert!(matches!(market(g.work - 1), Err(GlobalYoyError::WorkLimit)));
    let missing = [q(0., true, 0.05), q(0., false, 0.)];
    assert!(matches!(
        fit(&[v(&a, &p), v(&b, &missing)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Market(DatedYoyCalibrationError::QuoteGrid))
    ));
    assert!(matches!(
        fit(&[v(&b, &p2)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::UnsupportedStep)
    ));
    let low = [q(0., true, 0.), q(0., false, 2.)];
    assert!(matches!(
        fit(&[v(&a, &low)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::NoDatedWitness)
    ));
    assert!(matches!(
        fit(&[v(&a, &low)], YoyRateSupport::Above(-1.)),
        Err(GlobalYoyError::Infeasible)
    ));
}

#[test]
fn roundoff_is_reported_instead_of_turning_tail_attainability_into_an_epsilon_comparison() {
    let t = leg(&[1.]);
    let k = 0.0625;
    let c = 0.09375f64.next_up();
    let qs = [
        q(0., true, 0.125),
        q(k, true, c),
        q(k, false, c - 0.03125),
        q(0.125, true, 0.0625),
    ];
    let market = [v(&t, &qs)];
    let f = fit(&market, YoyRateSupport::Unbounded).unwrap();
    assert!(f.used_quote_roundoff);
    assert!(f.witness.rows[0].residuals.iter().all(|x| x.abs() < 1e-14));
    let zero = GlobalYoyOptions {
        calibration: DatedYoyCalibrationOptions {
            pv_tolerance: 0.,
            support: YoyRateSupport::Unbounded,
        },
        max_work: 2_000_000,
    };
    let exact = calibrate_global_dated_yoy(
        &market,
        asof(),
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &FlatForwardCurve::new(asof(), 0.),
        &DC,
        SwapValuationDates::at(asof()),
        YoyVolModel::Bachelier,
        asof(),
        &DC,
        zero,
    );
    assert!(matches!(exact, Err(GlobalYoyError::Infeasible)));
}
