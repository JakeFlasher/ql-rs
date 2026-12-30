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
    let multi = fit(&[v(&b, &p2)], YoyRateSupport::Unbounded).unwrap();
    assert_eq!(multi.forwards.len(), 2);
    for f in &multi.forwards {
        assert_eq!(f.row, 0);
        is_band(f.band, 0.025, 0.025, true, true);
        near(f.chosen, 0.025, 2e-17);
        assert_eq!(f.origin, GlobalYoyOrigin::Parity);
    }
    let zero_exp = calibrate_global_dated_yoy(
        &[v(&b, &p2)],
        asof(),
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &FlatForwardCurve::new(asof(), 0.),
        &DC,
        SwapValuationDates::at(asof()),
        YoyVolModel::Bachelier,
        b.optionlets()[0].vol_observation_date,
        &DC,
        opt(YoyRateSupport::Unbounded, 2_000_000),
    );
    assert!(matches!(zero_exp, Err(GlobalYoyError::UnsupportedStep)));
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

#[test]
fn sparse_multi_year_yoy_strip_reprices_satisfies_parity_and_no_arbitrage() {
    let at = asof();
    let weights = [
        1000., 1050., 950., 1100., 900., 1200., 850., 1150., 1000., 1300.,
    ];
    let true_fwds = [
        0.021, 0.024, 0.022, 0.026, 0.029, 0.025, 0.028, 0.031, 0.027, 0.033,
    ];
    let true_vols = [
        0.011, 0.013, 0.015, 0.016, 0.018, 0.017, 0.019, 0.020, 0.021, 0.022,
    ];
    let tenors = [1usize, 2, 5, 10];
    let trades: Vec<_> = tenors.iter().map(|&n| leg::<f64>(&weights[..n])).collect();
    let full = &trades[3];
    let c = FlatForwardCurve::new(at, 0.032);
    let cc = DayCounter::Act360;
    let ds = SwapValuationDates {
        npv_date: d(2025, 1, 20),
        ..SwapValuationDates::at(at)
    };
    let disc = CashflowDiscount::new(&c, &cc, ds.npv_date).unwrap();
    let strikes = [0.005, 0.015, 0.025, 0.035, 0.045];
    let hist = MonthlyYoyHistory::empty(&ix());
    let hv = YoyHistory::Quoted(&hist);

    for (model, support) in [
        (YoyVolModel::Bachelier, YoyRateSupport::Above(-1.)),
        (YoyVolModel::Black, YoyRateSupport::Above(0.)),
        (
            YoyVolModel::unit_displaced_black(),
            YoyRateSupport::Above(-1.),
        ),
    ] {
        // Generate heterogeneous 10Y market quotes at sparse tenors 1Y, 2Y, 5Y, 10Y:
        // paired ATM at 2.5%, OTM floors below 2.5%, OTM caps above 2.5%.
        let mut quotes = vec![vec![]; tenors.len()];
        for (s_idx, &n) in tenors.iter().enumerate() {
            for &k in &strikes {
                for is_cap in [false, true] {
                    if k != 0.025 && is_cap != (k > 0.025) {
                        continue;
                    }
                    let mut pv = 0.;
                    for (j, r) in full.optionlets()[..n].iter().enumerate() {
                        let exp = DC.year_fraction(at, r.vol_observation_date, None, None);
                        let vol = match model {
                            YoyVolModel::Black => true_vols[j] / true_fwds[j],
                            _ => true_vols[j],
                        };
                        let u = model.unit_price(true_fwds[j], k, exp, vol, is_cap).unwrap();
                        pv +=
                            disc.at(r.payment_date).unwrap() * r.notional * r.accrual_fraction * u;
                    }
                    quotes[s_idx].push(q(k, is_cap, pv));
                }
            }
        }
        let slices: Vec<_> = trades.iter().zip(&quotes).map(|(t, qs)| v(t, qs)).collect();
        let out = calibrate_global_dated_yoy(
            &slices,
            at,
            hv,
            &c,
            &cc,
            ds,
            model,
            at,
            &DC,
            opt(support, 2_000_000),
        )
        .unwrap();

        assert!(!out.conditional_witness_risk);
        assert_eq!(out.forwards.len(), 10);
        assert_eq!(out.witness.fixings.len(), 10);

        // Verify expected block rows and annuity-weighted forwards across 1Y, 2Y, 2Y->5Y, 5Y->10Y.
        let mut prev_n = 0;
        for (s_idx, &n) in tenors.iter().enumerate() {
            let mut block_a = 0.;
            let mut block_f = 0.;
            for (j, &true_f) in true_fwds.iter().enumerate().take(n).skip(prev_n) {
                let r = full.optionlets()[j];
                let w = disc.at(r.payment_date).unwrap() * r.notional * r.accrual_fraction;
                block_a += w;
                block_f += w * true_f;
            }
            let expected_bar = block_f / block_a;
            near(out.witness.rows[s_idx].new_live_annuity, block_a, 1e-11);
            for j in prev_n..n {
                assert_eq!(out.forwards[j].row, s_idx);
                assert_eq!(
                    out.forwards[j].month,
                    full.optionlets()[j].observation.first_month()
                );
                assert_eq!(out.forwards[j].origin, GlobalYoyOrigin::Parity);
                is_band(out.forwards[j].band, expected_bar, expected_bar, true, true);
                near(out.forwards[j].chosen, expected_bar, 1e-13);
                near(out.witness.fixings[j].forward, expected_bar, 1e-13);
            }
            // Exact repricing of every quoted cap and floor PV at every tenor.
            for (p, mkt) in out.witness.rows[s_idx]
                .repriced_pvs
                .iter()
                .zip(&quotes[s_idx])
            {
                near(*p, mkt.pv, 1e-12);
            }
            prev_n = n;
        }

        // Check put-call parity, non-negativity, strike monotonicity, butterfly convexity,
        // and maturity monotonicity across ALL 10 maturities (including unquoted 3Y, 4Y, 6Y..9Y).
        let mut prev_caps = vec![0.; strikes.len()];
        let mut prev_floors = vec![0.; strikes.len()];
        for n in 1..=10 {
            let mut caps = Vec::with_capacity(strikes.len());
            let mut floors = Vec::with_capacity(strikes.len());
            let mut ann = 0.;
            for &k in &strikes {
                let price_side = |is_cap: bool| {
                    let strike = if is_cap {
                        DatedYoyStrike::Cap(k)
                    } else {
                        DatedYoyStrike::Floor(k)
                    };
                    DatedYoyCapFloor::from_optionlets(
                        YoySwapIndex::Quoted(ix()),
                        CpiInterpolation::Flat,
                        full.optionlets()[..n]
                            .iter()
                            .map(|r| DatedYoyOptionlet {
                                strikes: strike,
                                ..*r
                            })
                            .collect(),
                    )
                    .unwrap()
                    .price(
                        at,
                        hv,
                        &c,
                        &cc,
                        ds,
                        model,
                        at,
                        &DC,
                        |m| out.witness.forecast(m),
                        None,
                        |obs, strike| match out.witness.vol_node(obs, strike) {
                            Some(YoyVolNode::Interior(v)) => Ok(v),
                            Some(YoyVolNode::ZeroBoundary | YoyVolNode::NotIdentified) => Ok(0.),
                            None => panic!("missing vol node"),
                        },
                    )
                    .unwrap()
                };
                let cap_v = price_side(true);
                let flr_v = price_side(false);
                ann = cap_v.yoy_annuity;
                let par = cap_v.atm_yoy_swap_rate.unwrap();
                assert!(cap_v.npv >= -1e-13 && flr_v.npv >= -1e-13);
                // Put-call-swap parity at every maturity and strike.
                near(cap_v.npv - flr_v.npv, ann * (par - k), 1e-11);
                caps.push(cap_v.npv);
                floors.push(flr_v.npv);
            }
            // Calendar monotonicity across maturities 1Y..=10Y.
            for i in 0..strikes.len() {
                assert!(caps[i] + 1e-12 >= prev_caps[i]);
                assert!(floors[i] + 1e-12 >= prev_floors[i]);
            }
            // Strike vertical spread bounds (-A <= dC/dK <= 0, 0 <= dP/dK <= A) and butterflies >= 0.
            let mut prev_slope = -1. - 1e-12;
            for i in 0..strikes.len() - 1 {
                let dk = strikes[i + 1] - strikes[i];
                let dc = (caps[i + 1] - caps[i]) / (ann * dk);
                let dp = (floors[i + 1] - floors[i]) / (ann * dk);
                assert!((-1. - 1e-11..=1e-11).contains(&dc));
                assert!((-1e-11..=1. + 1e-11).contains(&dp));
                assert!(dc + 1e-11 >= prev_slope);
                prev_slope = dc;
            }
            prev_caps = caps;
            prev_floors = floors;
        }
    }
}

#[test]
fn multi_unfixed_step_preserves_dual2_jets_and_global_off_grid_bands() {
    type J = Dual2<3>;
    let at = asof();
    let (t1, t4) = (leg::<J>(&[1000.]), leg::<J>(&[1000., 800., 900., 700.]));
    let x = J::variable(0., 0);
    let y = J::variable(0., 1);
    let z = J::variable(0., 2);
    let f1 = J::from_value(0.022) + x * 0.003;
    let f_block = J::from_value(0.028) - x * 0.002 + y * 0.004;
    let v1 = J::from_value(0.013) + y * 0.002;
    let v_block = J::from_value(0.017) + z * 0.003 + x * y * 0.001;
    let c = FlatForwardCurve::new(at, J::from_value(0.025) + z * 0.01);
    let cc = DayCounter::Act360;
    let ds = SwapValuationDates::at(at);
    let disc = CashflowDiscount::new(&c, &cc, ds.npv_date).unwrap();
    let m = YoyVolModel::Bachelier;

    // Build quotes where years 2..4 share identical unit distribution (so exact vol recovery holds).
    let mut quotes = [vec![], vec![]];
    let exp_ref = DC.year_fraction(at, t4.optionlets()[1].vol_observation_date, None, None);
    for k in [0.01, 0.025, 0.04] {
        for is_cap in [false, true] {
            if k != 0.025 && is_cap != (k > 0.025) {
                continue;
            }
            let r0 = t4.optionlets()[0];
            let e0 = DC.year_fraction(at, r0.vol_observation_date, None, None);
            let p1 = disc.at(r0.payment_date).unwrap()
                * r0.notional
                * m.unit_price(f1, J::from_value(k), e0, v1, is_cap).unwrap();
            quotes[0].push(q(k, is_cap, p1));

            let mut p4 = p1;
            let u_block = m
                .unit_price(f_block, J::from_value(k), exp_ref, v_block, is_cap)
                .unwrap();
            for r in &t4.optionlets()[1..] {
                p4 += disc.at(r.payment_date).unwrap() * r.notional * u_block;
            }
            quotes[1].push(q(k, is_cap, p4));
        }
    }
    let out = calibrate_global_dated_yoy(
        &[v(&t1, &quotes[0]), v(&t4, &quotes[1])],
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
    assert_eq!(out.witness.fixings.len(), 4);
    for (j, fix) in out.witness.fixings.iter().enumerate() {
        let exp_f = if j == 0 { f1 } else { f_block };
        let exp_t = DC.year_fraction(at, fix.vol_observation, None, None);
        let exp_v = if j == 0 {
            v1
        } else {
            v_block * (exp_ref / exp_t).sqrt()
        };
        for (a, b) in std::iter::once((fix.forward, exp_f)).chain(fix.vols.iter().map(|n| {
            let YoyVolNode::Interior(vv) = n else {
                panic!()
            };
            (*vv, exp_v)
        })) {
            near(a.val, b.val, 1e-12);
            for i in 0..3 {
                near(a.d1[i], b.d1[i], 2e-10);
                for l in 0..3 {
                    near(a.d2[i][l], b.d2[i][l], 1e-9);
                }
            }
        }
    }
    for (row_idx, qs) in quotes.iter().enumerate() {
        for (&rp, mkt) in out.witness.rows[row_idx].repriced_pvs.iter().zip(qs) {
            near(rp.val, mkt.pv.val, 1e-12);
            for i in 0..3 {
                near(rp.d1[i], mkt.pv.d1[i], 2e-10);
                for l in 0..3 {
                    near(rp.d2[i][l], mkt.pv.d2[i][l], 1e-9);
                }
            }
        }
    }

    // Off-grid price band on a single 3-month block with weights [1, 2, 1] (A = 4):
    // C(0) = 0.125, P(0) = 0, C(0.125) = 0 => F_bar = 1/32, off-grid call at 1/16 in [0, 4 * 1/64 = 1/16].
    let t3 = leg(&[1., 2., 1.]);
    let qs = [q(0., true, 0.125), q(0., false, 0.), q(0.125, true, 0.)];
    let g = fit(&[v(&t3, &qs)], YoyRateSupport::AtLeast(-1.)).unwrap();
    assert_eq!(g.forwards.len(), 3);
    for f in &g.forwards {
        is_band(f.band, 0.03125, 0.03125, true, true);
    }
    let cb = g.coupon_price_band(0, 0.0625, true, 500_000).unwrap();
    let tb = g.term_price_band(0, 0.0625, true, 500_000).unwrap();
    assert_eq!(cb.scope, GlobalYoyPriceScope::Global);
    assert_eq!(tb.scope, GlobalYoyPriceScope::Global);
    is_band(cb.cash, 0., 0.0625, true, true);
    is_band(tb.cash, 0., 0.0625, true, true);
}

#[test]
fn mixed_fixed_and_multi_unfixed_steps_subtract_known_cash_and_reprice() {
    let at = asof();
    let make = |start: Date, end: Date, pay: Date, face: f64| {
        let obs = YoyObservation::resolve(end, 3, CpiInterpolation::Flat).unwrap();
        DatedYoyOptionlet {
            payment_date: pay,
            accrual_start: start,
            accrual_end: end,
            accrual_fraction: 1.,
            observation: obs,
            vol_observation_date: obs.first_month(),
            notional: face,
            gearing: 1.,
            spread: 0.,
            strikes: DatedYoyStrike::Cap(0.),
        }
    };
    let rows = [
        // Already paid (unentitled): skipped.
        make(d(2022, 11, 16), d(2023, 11, 16), d(2023, 11, 20), 500.),
        // Fixed (published) but unpaid: known cash.
        make(d(2023, 11, 16), d(2024, 11, 16), d(2025, 2, 14), 400.),
        // Two live optionlets in slice 0.
        make(d(2024, 11, 16), d(2026, 1, 16), d(2026, 1, 20), 300.),
        make(d(2026, 1, 16), d(2027, 1, 16), d(2027, 1, 20), 200.),
        // Three more live optionlets in slice 1.
        make(d(2027, 1, 16), d(2028, 1, 16), d(2028, 1, 20), 250.),
        make(d(2028, 1, 16), d(2029, 1, 16), d(2029, 1, 20), 250.),
        make(d(2029, 1, 16), d(2030, 1, 16), d(2030, 1, 20), 300.),
    ];
    let mode = YoySwapIndex::Quoted(ix());
    let t0 =
        DatedYoyCapFloor::from_optionlets(mode.clone(), CpiInterpolation::Flat, rows[..4].to_vec())
            .unwrap();
    let t1 =
        DatedYoyCapFloor::from_optionlets(mode, CpiInterpolation::Flat, rows.to_vec()).unwrap();
    let h = MonthlyYoyHistory::try_new(&ix(), vec![(rows[1].observation.first_month(), -0.015)])
        .unwrap();
    let hv = YoyHistory::Quoted(&h);
    let c = FlatForwardCurve::new(at, 0.02);
    let ds = SwapValuationDates::at(at);
    let disc = CashflowDiscount::new(&c, &DC, ds.npv_date).unwrap();
    let m = YoyVolModel::Bachelier;

    let price_trade = |trade: &DatedYoyCapFloor<f64>, k: f64, is_cap: bool| {
        let strike = if is_cap {
            DatedYoyStrike::Cap(k)
        } else {
            DatedYoyStrike::Floor(k)
        };
        DatedYoyCapFloor::from_optionlets(
            YoySwapIndex::Quoted(ix()),
            CpiInterpolation::Flat,
            trade
                .optionlets()
                .iter()
                .map(|r| DatedYoyOptionlet {
                    strikes: strike,
                    ..*r
                })
                .collect(),
        )
        .unwrap()
        .price(
            at,
            hv,
            &c,
            &DC,
            ds,
            m,
            at,
            &DC,
            |obs| {
                let idx = rows
                    .iter()
                    .position(|r| r.observation.first_month() == obs)
                    .unwrap();
                Ok([0., 0., 0.021, 0.025, 0.027, 0.029, 0.031][idx])
            },
            None,
            |_, _| Ok(0.015),
        )
        .unwrap()
        .npv
    };
    let strikes = [0., 0.02, 0.04];
    let mut q0 = vec![];
    let mut q1 = vec![];
    for &k in &strikes {
        for is_cap in [false, true] {
            if k != 0.02 && is_cap != (k > 0.02) {
                continue;
            }
            q0.push(q(k, is_cap, price_trade(&t0, k, is_cap)));
            q1.push(q(k, is_cap, price_trade(&t1, k, is_cap)));
        }
    }
    let out = calibrate_global_dated_yoy(
        &[v(&t0, &q0), v(&t1, &q1)],
        at,
        hv,
        &c,
        &DC,
        ds,
        m,
        at,
        &DC,
        opt(YoyRateSupport::Above(-1.), 2_000_000),
    )
    .unwrap();
    assert_eq!(out.forwards.len(), 5);
    assert_eq!(out.witness.fixings.len(), 5);
    let w = |i: usize| disc.at(rows[i].payment_date).unwrap() * rows[i].notional;
    let a0 = w(2) + w(3);
    let a1 = w(4) + w(5) + w(6);
    let f0 = (w(2) * 0.021 + w(3) * 0.025) / a0;
    let f1 = (w(4) * 0.027 + w(5) * 0.029 + w(6) * 0.031) / a1;
    near(out.witness.rows[0].new_live_annuity, a0, 1e-11);
    near(out.witness.rows[1].new_live_annuity, a1, 1e-11);
    let total_a = w(1) + a0 + a1;
    let total_par = (w(1) * (-0.015) + a0 * f0 + a1 * f1) / total_a;
    near(out.witness.rows[1].par_yoy_rate.unwrap(), total_par, 1e-13);
    for (idx, (&exp_row, &exp_f)) in [0, 0, 1, 1, 1]
        .iter()
        .zip(&[f0, f0, f1, f1, f1])
        .enumerate()
    {
        assert_eq!(out.forwards[idx].row, exp_row);
        near(out.forwards[idx].chosen, exp_f, 1e-13);
    }
    for (row_idx, qs) in [&q0, &q1].iter().enumerate() {
        for (&rp, mkt) in out.witness.rows[row_idx].repriced_pvs.iter().zip(*qs) {
            near(rp, mkt.pv, 1e-11);
        }
    }
}

#[test]
fn multi_unfixed_selected_forward_and_invalid_step_rejections() {
    let t1 = leg(&[1.]);
    let t3 = leg(&[1., 1., 1.]);

    // Unpaired 1Y->3Y step (A = 2) with disjoint wings: feasible block forward band is [-0.005, 0.035].
    let q1 = [
        q(-0.02, false, 0.001),
        q(-0.01, false, 0.002),
        q(0.04, true, 0.002),
        q(0.05, true, 0.001),
    ];
    let q3 = [
        q(-0.02, false, 0.001 + 2. * 0.0015),
        q(-0.01, false, 0.002 + 2. * 0.0025),
        q(0.04, true, 0.002 + 2. * 0.0025),
        q(0.05, true, 0.001 + 2. * 0.0015),
    ];
    let base = fit(&[v(&t1, &q1), v(&t3, &q3)], YoyRateSupport::Unbounded).unwrap();
    assert!(base.conditional_witness_risk);
    assert_eq!(base.forwards.len(), 3);
    for f in &base.forwards[1..3] {
        assert_eq!(f.row, 1);
        assert_eq!(f.origin, GlobalYoyOrigin::Representative);
        is_band(f.band, -0.005, 0.035, true, true);
    }

    // Supplying feasible selected_forward on the 2-month block pins both months with origin Selected.
    let mut with_sel = [
        DatedYoyQuoteSlice {
            trade: &t1,
            quotes: &q1,
            selected_forward: Some(0.01),
        },
        DatedYoyQuoteSlice {
            trade: &t3,
            quotes: &q3,
            selected_forward: Some(0.02),
        },
    ];
    let sel_fit = fit(&with_sel, YoyRateSupport::Unbounded).unwrap();
    assert!(!sel_fit.conditional_witness_risk);
    for f in &sel_fit.forwards[1..3] {
        assert_eq!(f.origin, GlobalYoyOrigin::Selected);
        is_band(f.band, 0.02, 0.02, true, true);
        near(f.chosen, 0.02, 1e-15);
    }
    for (&rp, mkt) in sel_fit.witness.rows[1].repriced_pvs.iter().zip(&q3) {
        near(rp, mkt.pv, 1e-12);
    }

    // Backward constraint propagation from a later 2-month block pins an earlier unpaired 1Y mean.
    let c1 = [q(0., true, 0.02), q(0.04, true, 0.)];
    let c3 = [q(0., true, 0.08), q(0., false, 0.), q(0.04, true, 0.)];
    let back_pin = fit(&[v(&t1, &c1), v(&t3, &c3)], YoyRateSupport::Unbounded).unwrap();
    assert!(back_pin.conditional_witness_risk);
    assert_eq!(
        back_pin.forwards[0].origin,
        GlobalYoyOrigin::ConstraintBoundary
    );
    is_band(back_pin.forwards[0].band, 0.02, 0.02, true, true);
    for f in &back_pin.forwards[1..3] {
        assert_eq!(f.origin, GlobalYoyOrigin::Parity);
        is_band(f.band, 0.03, 0.03, true, true);
        near(f.chosen, 0.03, 2e-17);
    }

    // Out-of-band selected_forward on the multi-unfixed step is rejected as Infeasible.
    with_sel[1].selected_forward = Some(0.05);
    assert!(matches!(
        fit(&with_sel, YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Infeasible)
    ));

    // Invalid selected_forward <= -1 on the multi-unfixed step is rejected as InvalidInput.
    with_sel[1].selected_forward = Some(-1.0);
    assert!(matches!(
        fit(&with_sel, YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Market(
            DatedYoyCalibrationError::InvalidInput
        ))
    ));

    // Multi-unfixed block with parity violation across two strikes is rejected as Parity.
    let bad_parity = [
        q(0., true, 0.06),
        q(0., false, 0.01),
        q(0.02, true, 0.04),
        q(0.02, false, 0.035),
    ];
    assert!(matches!(
        fit(&[v(&t3, &bad_parity)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Market(DatedYoyCalibrationError::Parity))
    ));

    // Multi-unfixed block with negative butterfly (static arbitrage) is rejected as Infeasible.
    let bad_bfly = [
        q(0., true, 0.06),
        q(0., false, 0.01),
        q(0.01, true, 0.058),
        q(0.02, true, 0.048),
    ];
    assert!(matches!(
        fit(&[v(&t3, &bad_bfly)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::Infeasible)
    ));

    // Multi-unfixed block whose feasible forwards are all <= -1 fails with NoDatedWitness / Infeasible.
    let low = [q(0., true, 0.), q(0., false, 3.5)];
    assert!(matches!(
        fit(&[v(&t3, &low)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::NoDatedWitness)
    ));
    assert!(matches!(
        fit(&[v(&t3, &low)], YoyRateSupport::Above(-1.)),
        Err(GlobalYoyError::Infeasible)
    ));

    // Duplicate observation month within a multi-unfixed step is rejected as UnsupportedStep.
    let mut dup_rows = leg::<f64>(&[1., 1.]).optionlets().to_vec();
    dup_rows[1].observation = dup_rows[0].observation;
    dup_rows[1].vol_observation_date = dup_rows[0].vol_observation_date;
    let dup_trade = DatedYoyCapFloor::from_optionlets(
        YoySwapIndex::Quoted(ix()),
        CpiInterpolation::Flat,
        dup_rows,
    )
    .unwrap();
    let simple = [q(0., true, 0.05), q(0., false, 0.)];
    assert!(matches!(
        fit(&[v(&dup_trade, &simple)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::UnsupportedStep)
    ));

    // Reversed (decreasing) observation months within a multi-unfixed step -> UnsupportedStep.
    let mut rev_rows = leg::<f64>(&[1., 1.]).optionlets().to_vec();
    let (obs0, obs1) = (rev_rows[0].observation, rev_rows[1].observation);
    // Keep obs1 valid for rev_rows[0].payment_date by shifting payment/accrual dates past obs1.
    rev_rows[0].accrual_start = d(2026, 1, 16);
    rev_rows[0].accrual_end = d(2027, 1, 16);
    rev_rows[0].payment_date = d(2027, 1, 18);
    rev_rows[0].observation = obs1;
    rev_rows[0].vol_observation_date = obs1.first_month();
    rev_rows[1].accrual_start = d(2027, 1, 16);
    rev_rows[1].accrual_end = d(2028, 1, 16);
    rev_rows[1].payment_date = d(2028, 1, 18);
    rev_rows[1].observation = obs0;
    rev_rows[1].vol_observation_date = obs0.first_month();
    let rev_trade = DatedYoyCapFloor::from_optionlets(
        YoySwapIndex::Quoted(ix()),
        CpiInterpolation::Flat,
        rev_rows,
    )
    .unwrap();
    assert!(matches!(
        fit(&[v(&rev_trade, &simple)], YoyRateSupport::Unbounded),
        Err(GlobalYoyError::UnsupportedStep)
    ));

    // Across-step overlapping observation month (step 1 adds same month as step 0) -> UnsupportedStep.
    let t_dup_step0 = DatedYoyCapFloor::from_optionlets(
        YoySwapIndex::Quoted(ix()),
        CpiInterpolation::Flat,
        vec![dup_trade.optionlets()[0]],
    )
    .unwrap();
    assert!(matches!(
        fit(
            &[
                v(&t_dup_step0, &[q(0., true, 0.02), q(0., false, 0.)]),
                v(&dup_trade, &simple),
            ],
            YoyRateSupport::Unbounded
        ),
        Err(GlobalYoyError::UnsupportedStep)
    ));

    // Observation month on or before vol_base_date on a later optionlet -> UnsupportedStep.
    let late_base = calibrate_global_dated_yoy(
        &[v(&t3, &simple)],
        asof(),
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &FlatForwardCurve::new(asof(), 0.),
        &DC,
        SwapValuationDates::at(asof()),
        YoyVolModel::Bachelier,
        t3.optionlets()[1].vol_observation_date,
        &DC,
        opt(YoyRateSupport::Unbounded, 2_000_000),
    );
    assert!(matches!(late_base, Err(GlobalYoyError::UnsupportedStep)));
}

#[test]
fn exact_projection_records_only_the_live_witness() {
    use ql_ad::{TapeScope, TapeVar};
    let operations = |global| {
        let _guard = TapeScope::guard_with_hessian();
        let at = asof();
        let (r, cap) = TapeScope::with_active(|t| (t.input(-0.02), t.input(0.011)));
        let t = leg::<TapeVar>(&[1.]);
        let qs = [q(0.03, true, cap), q(0.03, false, TapeVar::from_f64(0.021))];
        let rows = [v(&t, &qs)];
        let history = MonthlyYoyHistory::empty(&ix());
        let h = YoyHistory::Quoted(&history);
        let c = FlatForwardCurve::new(at, r);
        let ds = SwapValuationDates::at(at);
        let o = opt(YoyRateSupport::Above(-1.), 2_000_000);
        let m = YoyVolModel::Bachelier;
        let before = TapeScope::with_active(|t| t.len());
        let result = if global {
            calibrate_global_dated_yoy(&rows, at, h, &c, &DC, ds, m, at, &DC, o)
                .unwrap()
                .witness
        } else {
            let DatedYoyCalibration::Fitted(result) =
                calibrate_dated_yoy(&rows, at, h, &c, &DC, ds, m, at, &DC, o.calibration).unwrap()
            else {
                panic!()
            };
            result
        };
        let ops = TapeScope::with_active(|t| t.len()) - before;
        let grad = TapeScope::gradient_from(result.fixings[0].forward);
        assert!(grad.gradient(cap) > 0.);
        (ops, grad.gradient(cap), grad.gradient(r))
    };
    assert_eq!(operations(false), operations(true));
}

#[test]
fn dated_par_rates_ignore_cash_units_and_the_reporting_numeraire() {
    type J = Dual2<2>;
    let at = asof();
    let history = MonthlyYoyHistory::empty(&ix());
    let hist = YoyHistory::Quoted(&history);
    let r = J::variable(-0.03, 0);
    let f = J::variable(-0.017, 1);
    let g = J::from_value(0.035);
    let curve = FlatForwardCurve::new(at, r);
    for npv_date in [at, d(2025, 5, 16)] {
        let dates = SwapValuationDates {
            npv_date,
            ..SwapValuationDates::at(at)
        };
        for scale in [1e-322, 1e-200, 1., 1e150] {
            let one = leg::<J>(&[scale]);
            let qs = [q(0.02, true, J::zero())];
            let mut rows = [v(&one, &qs)];
            rows[0].selected_forward = Some(f);
            let report = calibrate_global_dated_yoy(
                &rows,
                at,
                hist,
                &curve,
                &DC,
                dates,
                YoyVolModel::Bachelier,
                at,
                &DC,
                opt(YoyRateSupport::Above(-1.), 2_000_000),
            )
            .unwrap();
            let par = report.witness.rows[0].par_yoy_rate.unwrap();
            assert_eq!((par.val, par.d1, par.d2), (f.val, f.d1, f.d2));

            let price = |leg: &DatedYoyCapFloor<J>| {
                let first = leg.optionlets()[0].observation.first_month();
                leg.price(
                    at,
                    hist,
                    &curve,
                    &DC,
                    dates,
                    YoyVolModel::Bachelier,
                    at,
                    &DC,
                    |m| Ok(if m == first { f } else { g }),
                    None,
                    |_, _| Ok(J::from_value(0.01)),
                )
            };
            let single = price(&one).unwrap().atm_yoy_swap_rate.unwrap();
            assert_eq!((single.val, single.d1, single.d2), (f.val, f.d1, f.d2));
            if scale.is_normal() {
                let pair = leg::<J>(&[scale, 2. * scale]);
                let p = pair.optionlets();
                let dt = DC.year_fraction(p[0].payment_date, p[1].payment_date, None, None);
                let ratio = (-r * dt).exp() * 2.;
                let expected = (f + ratio * g) / (ratio + 1.);
                let actual = price(&pair).unwrap().atm_yoy_swap_rate.unwrap();
                near(actual.val, expected.val, 1e-15);
                for i in 0..2 {
                    near(actual.d1[i], expected.d1[i], 1e-14);
                    for j in 0..2 {
                        near(actual.d2[i][j], expected.d2[i][j], 1e-13);
                    }
                }
            }
        }
        let huge = leg::<J>(&[f64::MAX, f64::MAX]);
        assert!(matches!(
            huge.price(
                at,
                hist,
                &curve,
                &DC,
                dates,
                YoyVolModel::Bachelier,
                at,
                &DC,
                |_| Ok(f),
                None,
                |_, _| Ok(J::zero())
            ),
            Err(DatedYoyCapFloorError::InvalidValue)
        ));
    }
}
