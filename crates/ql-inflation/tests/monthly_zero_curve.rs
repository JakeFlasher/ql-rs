mod common;
use common::d;
use ql_ad::Dual;
use ql_curves::{FlatForwardCurve, SwapValuationDates};
use ql_inflation::{
    CpiInterpolation, DatedZciis, DatedZciisRateHelper, DatedZciisTerms, MonthlyCpiHistory,
    MonthlyCpiIndex, MonthlyZciisCalibration, MonthlyZciisMarket, MonthlyZeroCurve,
    MonthlyZeroError, MonthlyZeroExtrapolation, MonthlyZeroPillar, MonthlyZeroTerms,
    MultiplicativeSeasonality, ZciisSide, cpi_month_offset,
};
use ql_time::{Date, DayCounter};

fn ref_date() -> Date {
    d(2024, 3, 15)
}
fn base_month() -> Date {
    d(2024, 1, 1)
}
fn terms(seasonal: bool) -> MonthlyZeroTerms {
    let mut factors = [1.; 12];
    factors[0] = 1.011;
    factors[1] = 1. / 1.011;
    MonthlyZeroTerms {
        reference_date: ref_date(),
        base_month: base_month(),
        base_cpi: 124.,
        clock: DayCounter::Act365Fixed,
        seasonality: seasonal.then(|| MultiplicativeSeasonality::new(factors).unwrap()),
        extrapolation: MonthlyZeroExtrapolation::Linear,
    }
}
fn close(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() < eps, "{x} vs {y}");
}
fn prints() -> MonthlyCpiHistory {
    let idx = MonthlyCpiIndex::uk_rpi();
    MonthlyCpiHistory::try_new(
        &idx,
        (0..=24)
            .map(|i| {
                (
                    cpi_month_offset(d(2022, 1, 1), i).unwrap(),
                    100. + f64::from(i) + 0.06 * f64::from((i % 4) * (i % 4)),
                )
            })
            .collect(),
    )
    .unwrap()
}
fn trade(
    start: Date,
    end: Date,
    fix_pay: Date,
    infl_pay: Date,
    style: CpiInterpolation,
) -> DatedZciis {
    DatedZciis::resolve(
        MonthlyCpiIndex::uk_rpi(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1e6,
            start,
            maturity: end,
            fixed_payment: fix_pay,
            inflation_payment: infl_pay,
            day_counter: DayCounter::Act365Fixed,
            observation_lag_months: 3,
            interpolation: style,
        },
    )
    .unwrap()
}
fn book(style: CpiInterpolation, quotes: [f64; 3]) -> [DatedZciisRateHelper; 3] {
    let ends = [d(2025, 6, 15), d(2026, 12, 1), d(2028, 9, 27)];
    std::array::from_fn(|i| {
        let pay = if i == 0 { d(2025, 6, 16) } else { ends[i] };
        DatedZciisRateHelper::new(
            trade(ref_date(), ends[i], pay, pay, style),
            quotes[i],
            MonthlyZeroPillar::Dominant,
        )
        .unwrap()
    })
}

#[test]
fn dated_level_seasonality_extrapolation_and_risk_match_the_shaped_curve() {
    // QuantLib deb55dc: same linear raw rate nodes with/without a multiplicative level pattern.
    let dates = vec![base_month(), d(2024, 10, 1), d(2026, 2, 1)];
    let query = [
        base_month(),
        d(2024, 2, 29),
        d(2024, 6, 18),
        d(2025, 1, 19),
        d(2026, 2, 7),
        d(2026, 5, 1),
    ];
    #[rustfmt::skip]
 let cases=[
    ([-0.012, -0.008266423357664233, 0.006306569343065695, 0.018549180327868852, 0.008, 0.005629098360655739], [124.0, 123.91261108982172, 124.32506360043557, 126.30645824718908, 126.07998210303802, 125.63351355288417]),
    ([-0.01200000000000001, -0.23349857574220023, -0.01978513818521621, 0.018549180327868786, -0.0025091970242443473, 0.0009215198309175943], [124.0, 121.23086316573257, 122.97236755730523, 126.30645824718908, 123.35132738984726, 124.26658116012283]),
 ];
    for (s, (zs, cpi)) in cases.into_iter().enumerate() {
        let build = |bump: f64| {
            MonthlyZeroCurve::new(
                terms(s == 1),
                dates.clone(),
                vec![-0.012, 0.021 + bump, 0.008],
            )
            .unwrap()
        };
        let c = build(0.);
        let ad = MonthlyZeroCurve::new(
            terms(s == 1),
            dates.clone(),
            vec![
                Dual::from_value(-0.012),
                Dual {
                    val: 0.021,
                    d: [1.],
                },
                Dual::from_value(0.008),
            ],
        )
        .unwrap();
        for (i, m) in query.into_iter().enumerate() {
            close(c.zero_rate(m).unwrap(), zs[i], 1e-14);
            close(c.monthly_level(m).unwrap(), cpi[i], 2e-12);
            let v = ad.monthly_level(m).unwrap();
            close(
                v.d[0],
                (build(1e-6).monthly_level(m).unwrap() - build(-1e-6).monthly_level(m).unwrap())
                    / 2e-6,
                1e-7,
            );
        }
        assert_eq!(ad.monthly_level(base_month()).unwrap().d, [0.]);
    }
}

// Three native dated ZCIIS market quotes. Node rates and zero rates queried eight
// months before each contractual maturity, from QuantLib deb55dc after the full fit.
#[rustfmt::skip]
const FITS:[[[f64;6];4];2]=[
  [
    [0.016119821423188994, 0.020965298323462573, 0.025855512010632253, 0.016119821423188994, 0.019614919515189608, 0.024692268692244473],
    [0.01622715263216446, 0.020965298323462573, 0.025855512010632253, 0.01622715263216446, 0.01964483149146146, 0.024692268692244473],
    [0.016119821423188994, 0.021066940780231917, 0.025855512010632253, 0.016119821423188994, 0.019688235385646184, 0.024716446553635616],
    [0.016119821423188994, 0.020965298323462573, 0.02595822551669881, 0.016119821423188994, 0.019614919515189608, 0.024770549564630095],
  ],
  [
    [0.01687349185684308, 0.02160833138204474, 0.02565862882171716, 0.01687349185684308, 0.0202887859405951, 0.02469517778755408],
    [0.016980299319667127, 0.02160833138204474, 0.02565862882171716, 0.016980299319667127, 0.02031855195482475, 0.02469517778755408],
    [0.01687063053969672, 0.021710037856131636, 0.025662616007131215, 0.01687063053969672, 0.020361350571223544, 0.02472240962379485],
    [0.01687349185684308, 0.02160833138204474, 0.025755746479978955, 0.01687349185684308, 0.0202887859405951, 0.02476919390582246],
  ],
];
#[test]
fn real_zciis_market_recalibration_replays_bumps_and_nontriangular_rate_risk() {
    let hist = prints();
    let nominal = FlatForwardCurve::new(ref_date(), 0.037);
    let clock = DayCounter::Act365Fixed;
    let market = MonthlyZciisMarket {
        as_of: ref_date(),
        history: &hist,
        discount: &nominal,
        discount_clock: &clock,
        dates: SwapValuationDates::at(ref_date()),
    };
    let pillars = [d(2025, 3, 1), d(2026, 9, 1), d(2028, 6, 1)];
    let off = [d(2024, 10, 15), d(2026, 4, 1), d(2028, 1, 27)];
    for (k, style) in [CpiInterpolation::Flat, CpiInterpolation::Linear]
        .into_iter()
        .enumerate()
    {
        for (bump, expected) in FITS[k].iter().enumerate() {
            let base = [0.018, 0.022, 0.026];
            let q = std::array::from_fn(|j| base[j] + if bump == j + 1 { 1e-4 } else { 0. });
            let h = book(style, q);
            let fit = MonthlyZciisCalibration::fit(terms(false), &market, &h).unwrap();
            if bump == 0 {
                // A curve's interpolation origin can be spot even when fixing
                // publication and the swap valuation are both as of trade date.
                let spot = MonthlyZciisCalibration::fit(
                    MonthlyZeroTerms {
                        reference_date: ref_date().add_days(4),
                        ..terms(false)
                    },
                    &market,
                    &h,
                )
                .unwrap();
                for (a, b) in spot.curve.rates().iter().zip(fit.curve.rates()) {
                    close(*a, *b, 2e-14);
                }
            }

            for j in 0..3 {
                assert_eq!(h[j].earliest_date(), pillars[j]);
                assert_eq!(h[j].pillar_date(), pillars[j]);
                assert_eq!(
                    h[j].latest_relevant_date(),
                    cpi_month_offset(pillars[j], k as i32).unwrap()
                );
                close(
                    h[j].implied_quote(&fit.curve, &market).unwrap(),
                    q[j],
                    6e-14,
                );
                close(fit.curve.zero_rate(pillars[j]).unwrap(), expected[j], 2e-12);
                close(fit.curve.zero_rate(off[j]).unwrap(), expected[3 + j], 2e-12);
            }
            if bump == 0 {
                let eps = 1e-6;
                for col in 0..3 {
                    let refit = |delta: f64| {
                        let mut q = base;
                        q[col] += delta;
                        MonthlyZciisCalibration::fit(terms(false), &market, &book(style, q))
                            .unwrap()
                            .curve
                    };
                    let (lo, hi) = (refit(-eps), refit(eps));
                    for j in 0..3 {
                        close(
                            fit.quote_sensitivity[(j, col)],
                            (hi.rates()[j + 1] - lo.rates()[j + 1]) / (2. * eps),
                            1e-8,
                        );
                    }
                }
                if k == 1 {
                    assert!(fit.quote_sensitivity[(0, 1)] < -0.01);
                } else {
                    assert_eq!(fit.quote_sensitivity[(0, 1)], 0.);
                }
            }
        }
    }
}
#[test]
fn split_payment_helpers_use_the_discounted_trade_not_a_level_only_par_rate() {
    let hist = prints();
    let nominal = FlatForwardCurve::new(ref_date(), 0.067);
    let clock = DayCounter::Act365Fixed;
    let market = MonthlyZciisMarket {
        as_of: ref_date(),
        history: &hist,
        discount: &nominal,
        discount_clock: &clock,
        dates: SwapValuationDates::at(ref_date()),
    };
    let end = d(2025, 6, 15);
    let f = d(2025, 12, 15);
    let trade = trade(ref_date(), end, f, end, CpiInterpolation::Linear);
    let tau = trade.year_fraction();
    let h = DatedZciisRateHelper::new(trade, 0.032, MonthlyZeroPillar::LastUsed).unwrap();
    assert_eq!(h.pillar_date(), d(2025, 4, 1));
    let fit = MonthlyZciisCalibration::fit(terms(true), &market, std::slice::from_ref(&h)).unwrap();
    let c0 = 123.54 + (124. - 123.54) * 14. / 31.; // Dec 2023 print, Jan 2024 print, March 15 observation weight
    let end_cpi = fit.curve.monthly_level(d(2025, 3, 1)).unwrap()
        + (fit.curve.monthly_level(d(2025, 4, 1)).unwrap()
            - fit.curve.monthly_level(d(2025, 3, 1)).unwrap())
            * 14.
            / 30.;
    let df_ratio = (0.067 * clock.year_fraction(end, f, None, None)).exp();
    close(
        (((end_cpi / c0 - 1.) * df_ratio).ln_1p() / tau).exp_m1(),
        h.quote(),
        6e-14,
    );
}

#[test]
fn front_fixing_history_and_extrapolation_policy_are_not_interchangeable() {
    let pillar = d(2025, 1, 1);
    let build = |mode| {
        let mut t = terms(false);
        t.extrapolation = mode;
        MonthlyZeroCurve::new(t, vec![base_month(), pillar], vec![0.04, -0.52]).unwrap()
    };
    for mode in [
        MonthlyZeroExtrapolation::Reject,
        MonthlyZeroExtrapolation::Flat,
        MonthlyZeroExtrapolation::Linear,
    ] {
        assert_eq!(
            build(mode).monthly_level(d(2023, 12, 31)),
            Err(MonthlyZeroError::OutOfRange)
        );
    }
    assert_eq!(
        build(MonthlyZeroExtrapolation::Reject).zero_rate(d(2025, 2, 1)),
        Err(MonthlyZeroError::OutOfRange)
    );
    assert_eq!(
        build(MonthlyZeroExtrapolation::Flat)
            .zero_rate(d(2030, 2, 1))
            .unwrap(),
        -0.52
    );
    assert_eq!(
        build(MonthlyZeroExtrapolation::Linear).monthly_level(d(2030, 2, 1)),
        Err(MonthlyZeroError::InvalidValue)
    );
    let mut broken = terms(false);
    broken.seasonality = Some(MultiplicativeSeasonality {
        factors: [f64::NAN; 12],
    });
    assert!(matches!(
        MonthlyZeroCurve::new(broken, vec![base_month(), pillar], vec![0., 0.1]),
        Err(MonthlyZeroError::InvalidCurve)
    ));
}
#[test]
fn helper_pillars_use_effective_weight_but_fully_historical_quotes_identify_no_curve() {
    let (start, end) = (d(2024, 3, 26), d(2025, 6, 1));
    let tr = trade(start, end, end, end, CpiInterpolation::Linear);
    let a = DatedZciisRateHelper::new(tr.clone(), 0.021, MonthlyZeroPillar::Dominant).unwrap();
    let b = DatedZciisRateHelper::new(tr, 0.021, MonthlyZeroPillar::LastUsed).unwrap();
    assert_eq!(
        (a.pillar_date(), b.pillar_date()),
        (d(2025, 4, 1), d(2025, 3, 1))
    );
    let hist = MonthlyCpiHistory::try_new(
        &MonthlyCpiIndex::uk_rpi(),
        vec![
            (d(2023, 12, 1), 120.),
            (base_month(), 124.),
            (d(2024, 2, 1), 125.),
        ],
    )
    .unwrap();
    let clock = DayCounter::Act365Fixed;
    let nominal = FlatForwardCurve::new(ref_date(), 0.02);
    let market = MonthlyZciisMarket {
        as_of: ref_date(),
        history: &hist,
        discount: &nominal,
        discount_clock: &clock,
        dates: SwapValuationDates::at(ref_date()),
    };
    // Different pillar rules can assign two distinct dates to an identical cashflow equation.
    let one = trade(
        ref_date(),
        d(2026, 8, 20),
        d(2026, 8, 20),
        d(2026, 8, 20),
        CpiInterpolation::Linear,
    );
    let duplicates = [MonthlyZeroPillar::Dominant, MonthlyZeroPillar::LastUsed]
        .map(|mode| DatedZciisRateHelper::new(one.clone(), 0.022, mode).unwrap());
    assert!(duplicates[0].pillar_date() < duplicates[1].pillar_date());
    assert!(matches!(
        MonthlyZciisCalibration::fit(terms(false), &market, &duplicates),
        Err(MonthlyZeroError::InvalidLadder)
    ));
    let end = d(2024, 5, 15);
    let trade = trade(ref_date(), end, end, end, CpiInterpolation::Flat);
    let h = |q| DatedZciisRateHelper::new(trade.clone(), q, MonthlyZeroPillar::Dominant).unwrap();
    let c = MonthlyZeroCurve::new(
        terms(false),
        vec![base_month(), d(2024, 2, 1)],
        vec![0.01, 0.03],
    )
    .unwrap();
    let fair = h(0.).implied_quote(&c, &market).unwrap();
    for q in [fair.next_down(), fair, fair.next_up()] {
        assert!(matches!(
            MonthlyZciisCalibration::fit(terms(false), &market, &[h(q)]),
            Err(MonthlyZeroError::InvalidLadder)
        ));
    }
    let mut wrong = terms(false);
    wrong.base_cpi += 1.;
    assert!(matches!(
        MonthlyZciisCalibration::fit(wrong, &market, &[b]),
        Err(MonthlyZeroError::InvalidLadder)
    ));
}

#[test]
fn two_legs_exposed_to_the_same_cpi_ratio_cannot_determine_two_nodes() {
    let index = MonthlyCpiIndex::uk_rpi();
    let hist =
        MonthlyCpiHistory::try_new(&index, vec![(d(2023, 12, 1), 100.), (base_month(), 100.)])
            .unwrap();
    let clock = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::new(ref_date(), 0.037);
    let market = MonthlyZciisMarket {
        as_of: ref_date(),
        history: &hist,
        discount: &disc,
        discount_clock: &clock,
        dates: SwapValuationDates::at(ref_date()),
    };
    let end = d(2025, 6, 15);
    let h = |lag, p| {
        DatedZciisRateHelper::new(
            trade(
                ref_date(),
                end,
                end,
                end.add_days(lag),
                CpiInterpolation::Linear,
            ),
            0.,
            p,
        )
        .unwrap()
    };
    assert!(matches!(
        MonthlyZciisCalibration::fit(
            MonthlyZeroTerms {
                base_cpi: 100.,
                ..terms(false)
            },
            &market,
            &[
                h(0, MonthlyZeroPillar::Dominant),
                h(2, MonthlyZeroPillar::LastUsed)
            ]
        ),
        Err(MonthlyZeroError::InvalidLadder)
    ));
}

#[test]
fn shared_calibration_rejects_bad_shapes_and_unrepresentable_sensitivities() {
    use nalgebra::DMatrix;
    use ql_inflation::curve_calibration::{
        lift_multivariate_ift_knots, project_quote_seeds, quote_lu,
    };
    let lift = |sensitivity: &DMatrix<f64>, tol| {
        lift_multivariate_ift_knots(
            &[0.03],
            sensitivity,
            || MonthlyZeroError::InvalidValue,
            |x: &[f64]| Ok(x[0]),
            |x, _| Ok((x - 0.03, tol)),
        )
    };
    for (matrix, tol) in [
        (DMatrix::identity(2, 2), 0.),
        (DMatrix::from_element(1, 1, f64::NAN), 0.),
        (DMatrix::identity(1, 1), f64::NAN),
    ] {
        assert!(matches!(
            lift(&matrix, tol),
            Err(MonthlyZeroError::InvalidValue)
        ));
    }
    let huge = DMatrix::from_element(1, 1, f64::MAX);
    assert!(project_quote_seeds(&[0.03], &huge, &[[2.]]).is_none());
    assert!(quote_lu(DMatrix::identity(1, 2)).is_none());
    assert!(quote_lu(DMatrix::zeros(0, 0)).is_none());
}

#[test]
fn scalar_discount_probes_and_final_ift_checks_preserve_the_tape() {
    use nalgebra::DMatrix;
    use ql_ad::{TapeScope, TapeVar};
    use ql_curves::YieldTermStructure;
    use ql_inflation::curve_calibration::{PrimalYieldCurve, lift_multivariate_ift_knots};
    let _guard = TapeScope::guard();
    let q = TapeScope::with_active(|t| t.input(0.03));
    let curve = FlatForwardCurve::new(ref_date(), q);
    let len = || TapeScope::with_active(|t| t.len());
    let before = len();
    close(
        PrimalYieldCurve::new(&curve).discount_factor(2.),
        (-0.06_f64).exp(),
        1e-14,
    );
    assert_eq!(len(), before);

    let validation_start = std::cell::Cell::new(0);
    let root = lift_multivariate_ift_knots(
        &[0.03],
        &DMatrix::identity(1, 1),
        || MonthlyZeroError::InvalidValue,
        |x: &[TapeVar]| Ok(x[0]),
        |x, _| {
            validation_start.set(len());
            Ok((*x - q, 1e-14))
        },
    )
    .unwrap();
    assert_eq!(len(), validation_start.get());
    assert_eq!(TapeScope::gradient_from(root).gradient(q), 1.);
}

#[test]
fn monthly_zero_curve_and_bootstrap_tape_rollback_on_err_zero_leak() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_inflation::{DatedZciisAdHelper, bootstrap_monthly_zero_curve};

    let guard = TapeScope::guard();
    let index = MonthlyCpiIndex::uk_rpi();
    let hist =
        MonthlyCpiHistory::try_new(&index, vec![(d(2023, 12, 1), 100.), (base_month(), 100.)])
            .unwrap();
    let clock = DayCounter::Act365Fixed;
    let r_tv = TapeScope::with_active(|t| t.input(0.037));
    let disc = FlatForwardCurve::new(ref_date(), r_tv);
    let q0 = TapeScope::with_active(|t| t.input(0.0));
    let q1 = TapeScope::with_active(|t| t.input(0.0));
    let end = d(2025, 6, 15);
    let mk_ad = |lag, q, p| {
        DatedZciisAdHelper::new(
            trade(
                ref_date(),
                end,
                end,
                end.add_days(lag),
                CpiInterpolation::Linear,
            ),
            q,
            p,
        )
        .unwrap()
    };

    // 1. Failing bootstrap_monthly_zero_curve rolls back all PrimalYieldCurve Newton ops.
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        bootstrap_monthly_zero_curve(
            MonthlyZeroTerms {
                base_cpi: 100.,
                ..terms(false)
            },
            ref_date(),
            &hist,
            &disc,
            &clock,
            SwapValuationDates::at(ref_date()),
            &[
                mk_ad(0, q0, MonthlyZeroPillar::Dominant),
                mk_ad(2, q1, MonthlyZeroPillar::LastUsed),
            ],
            None,
        ),
        Err(MonthlyZeroError::InvalidLadder)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. Failing zero_rate & monthly_level (linear extrapolation below -1) roll back interpolator ops.
    let z0 = TapeScope::with_active(|t| t.input(0.02));
    let z1 = TapeScope::with_active(|t| t.input(-0.90));
    let steep = MonthlyZeroCurve::new(
        terms(false),
        vec![base_month(), d(2024, 7, 1)],
        vec![z0, z1],
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        steep.zero_rate(d(2026, 1, 1)),
        Err(MonthlyZeroError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        steep.monthly_level(d(2026, 1, 1)),
        Err(MonthlyZeroError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. Failing DatedZciisAdHelper::implied_quote rolls back all ops.
    let helper = mk_ad(0, TapeVar::from_f64(0.02), MonthlyZeroPillar::Dominant);
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        helper
            .implied_quote(
                &steep,
                ref_date(),
                &hist,
                &disc,
                &clock,
                SwapValuationDates::at(ref_date()),
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn nested_monthly_level_keeps_fourth_order_risk_when_seasonality_offsets_growth() {
    use ql_ad::{Dual2, Jet1};
    type J = Jet1<Jet1<Dual2<1>>>;
    let end = d(2024, 7, 1);
    let mut factors = [1.; 12];
    factors[6] = 1. / 1.02;
    factors[7] = 1.02;
    let terms = MonthlyZeroTerms {
        clock: DayCounter::Thirty360Euro,
        seasonality: Some(MultiplicativeSeasonality::new(factors).unwrap()),
        ..terms(false)
    };
    let rate = J::variable(Jet1::variable(Dual2::variable(0.0404, 0)));
    let curve = MonthlyZeroCurve::new(terms, vec![base_month(), end], vec![rate; 2]).unwrap();
    let level = curve.monthly_level(end).unwrap();
    // 124 sqrt(1 + r) / 1.02 is flat in value at this quote.
    close(level.v.v.val, 124., 1e-12);
    close(
        level.dv.dv.d2[0][0],
        -124. * 15. / 16. / 1.0404_f64.powi(4),
        1e-11,
    );
}

#[test]
fn nested_zero_quote_risk_matches_annual_growth_across_clocks() {
    use ql_ad::{Dual2, Jet1, Real};
    use ql_inflation::{DatedZciisAdHelper, bootstrap_monthly_zero_curve};

    type J = Jet1<Dual2<1>>;
    let start = d(2025, 1, 1);
    let end = d(2026, 1, 1);
    let base = d(2024, 10, 1);
    let history =
        MonthlyCpiHistory::try_new(&MonthlyCpiIndex::uk_rpi(), vec![(base, 124.)]).unwrap();
    let helper = DatedZciisAdHelper::new(
        trade(start, end, end, end, CpiInterpolation::Flat),
        J::variable(Dual2::variable(0.03, 0)),
        MonthlyZeroPillar::LastUsed,
    )
    .unwrap();
    let disc = FlatForwardCurve::new(start, J::zero());
    let dc = DayCounter::Act365Fixed;
    let dates = SwapValuationDates::at(start);
    let curve = bootstrap_monthly_zero_curve(
        MonthlyZeroTerms {
            reference_date: start,
            base_month: base,
            clock: DayCounter::Act360,
            ..terms(false)
        },
        start,
        &history,
        &disc,
        &dc,
        dates,
        std::slice::from_ref(&helper),
        None,
    )
    .unwrap();
    // (1 + z)^(365/360) = 1 + q.
    let a = 360. / 365.;
    let z = curve.rates()[1];
    close(z.val(), 1.03_f64.powf(a) - 1., 1e-13);
    close(
        z.dv.d2[0][0],
        a * (a - 1.) * (a - 2.) * 1.03_f64.powf(a - 3.),
        1e-12,
    );
    let implied = helper
        .implied_quote(&curve, start, &history, &disc, &dc, dates)
        .unwrap();
    close(implied.dv.val, 1., 1e-12);
    close(implied.dv.d1[0], 0., 1e-12);
    close(implied.dv.d2[0][0], 0., 1e-12);
}

#[test]
fn a_one_year_flat_cpi_helper_reprices_tiny_growth_and_its_quote_delta() {
    let as_of = d(2025, 1, 1);
    let last = d(2026, 1, 1);
    let base = d(2024, 10, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let h = MonthlyCpiHistory::try_new(&idx, vec![(base, 100.)]).unwrap();
    let z = DatedZciis::resolve(
        idx,
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1.,
            start: as_of,
            maturity: last,
            fixed_payment: last,
            inflation_payment: last,
            day_counter: DayCounter::Act365Fixed,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    let m = MonthlyZciisMarket {
        as_of,
        history: &h,
        discount: &FlatForwardCurve::new(as_of, 0.),
        discount_clock: &DayCounter::Act365Fixed,
        dates: SwapValuationDates::at(as_of),
    };
    let terms = MonthlyZeroTerms {
        reference_date: as_of,
        base_month: base,
        base_cpi: 100.,
        clock: DayCounter::Act365Fixed,
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Flat,
    };
    for quote in [-1e-20, 1e-20] {
        let helper =
            [DatedZciisRateHelper::new(z.clone(), quote, MonthlyZeroPillar::LastUsed).unwrap()];
        let fit = MonthlyZciisCalibration::fit(terms.clone(), &m, &helper).unwrap();
        close(fit.curve.rates()[1] / quote, 1., 1e-13);
        let c = fit.with_quote_seeds(&[[1.]]).unwrap();
        let implied = helper[0].implied_quote(&c, &m).unwrap();
        close(implied.val / quote, 1., 1e-13);
        close(implied.d[0], 1., 1e-13);
    }
}
