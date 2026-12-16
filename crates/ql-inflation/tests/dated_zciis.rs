mod common;
use common::{d, near};
use ql_ad::{Dual, Real};
use ql_curves::{FlatForwardCurve, SwapValuationDates};
use ql_inflation::{
    CpiInterpolation::{self, Flat, Linear},
    DatedCpiError, DatedZciis, DatedZciisError as E, DatedZciisTerms, DatedZciisValue,
    MonthlyCpiHistory, MonthlyCpiIndex, ZciisSide, cpi_month_offset,
};
use ql_time::DayCounter as Dc;
fn terms(forward: bool, side: ZciisSide, style: CpiInterpolation, early: bool) -> DatedZciisTerms {
    let (start, maturity, fixed_payment, first_pay) = if forward {
        (
            d(2025, 1, 15),
            d(2026, 7, 18),
            d(2026, 7, 20),
            d(2026, 7, 17),
        )
    } else {
        (
            d(2023, 12, 15),
            d(2025, 6, 15),
            d(2025, 6, 16),
            d(2025, 6, 13),
        )
    };
    DatedZciisTerms {
        side,
        notional: 1e6,
        start,
        maturity,
        fixed_payment,
        inflation_payment: if early { first_pay } else { fixed_payment },
        day_counter: Dc::Act365Fixed,
        observation_lag_months: 3,
        interpolation: style,
    }
}
type J = Dual<3>;
fn fixture(
    t: DatedZciisTerms,
    q: [f64; 3],
    season: bool,
    feb: bool,
    dates: SwapValuationDates,
) -> DatedZciisValue<J> {
    let as_of = d(2024, 3, 15);
    let base = d(2024, 1, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let mut levels = (0..=24)
        .map(|i| {
            (
                cpi_month_offset(d(2022, 1, 1), i).unwrap(),
                100. + f64::from(i) + 0.06 * f64::from((i % 4) * (i % 4)),
            )
        })
        .collect::<Vec<_>>();
    if feb {
        levels.push((d(2024, 2, 27), 133.7));
    }
    levels.push((d(2024, 3, 1), 999.));
    let h = MonthlyCpiHistory::try_new(&idx, levels).unwrap();
    let swap = DatedZciis::resolve(idx, t).unwrap();
    let curve = FlatForwardCurve::new(as_of, J::variable(q[1], 1));
    let z = J::variable(q[0], 0);
    swap.price(
        as_of,
        &h,
        &curve,
        &Dc::Act365Fixed,
        dates,
        J::variable(q[2], 2),
        |month| {
            let factor = if season {
                match month.month() {
                    1 => 1.,
                    2 => 1. / (1.01 * 1.01),
                    _ => 1. / 1.01,
                }
            } else {
                1.
            };
            Ok::<_, E>((z.ln_1p() * (f64::from(month - base) / 365.)).exp() * (124. * factor))
        },
    )
    .unwrap()
}
#[test]
fn unequal_cash_dates_reprice_at_discounted_growth_not_nominal_cpi_yield() {
    let now = d(2024, 3, 15);
    let dates = SwapValuationDates::at(now);
    let q = [0.027, 0.037, 0.024];
    let t = terms(false, ZciisSide::PayFixed, Linear, true);
    let v = fixture(t.clone(), q, false, true, dates);
    near(v.start_cpi.unwrap().val, 120.47870967741936, 1e-13);
    assert_eq!(v.start_cpi.unwrap().d, [0.; 3]);
    near(v.npv.val, 25344.181779096616, 1e-8);
    near(v.fixed_leg_bps.val, -145.04382730830778, 1e-9);
    // Independent compiled QuantLib central differences, +/-1bp inflation, nominal and fixed.
    for (x, y) in
        v.npv
            .d
            .into_iter()
            .zip([1189847.9744817086, -31309.01292010094, -1450402.7658437188])
    {
        near(x, y, 0.05);
    }
    let fair = v.fair_fixed_rate.unwrap();
    near(fair.val, 0.04139998196959017, 1e-13);
    near(
        fixture(t.clone(), [q[0], q[1], fair.val], false, true, dates)
            .npv
            .val,
        0.,
        1e-8,
    );
    let quoted_yield = 0.0413875200076863;
    let residual = fixture(t.clone(), [q[0], q[1], quoted_yield], false, true, dates)
        .npv
        .val;
    assert!(residual.abs() > 15.);
    let opposite = fixture(
        DatedZciisTerms {
            side: ZciisSide::PayInflation,
            notional: 2e6,
            ..t
        },
        q,
        false,
        true,
        dates,
    );
    near(opposite.npv.val, -2. * v.npv.val, 1e-10);
    near(opposite.fixed_leg_bps.val, -2. * v.fixed_leg_bps.val, 1e-10);
    assert_eq!(opposite.fair_fixed_rate, Some(fair));
}
#[test]
fn settlement_reports_only_owned_cash_and_does_not_request_expired_cpi() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let h = MonthlyCpiHistory::empty(&idx);
    let t = terms(false, ZciisSide::PayFixed, Flat, true);
    let now = t.inflation_payment;
    let swap = DatedZciis::resolve(idx.clone(), t.clone()).unwrap();
    let disc = FlatForwardCurve::new(now, 0.037);
    let price = |include, settle, report, k| {
        swap.price(
            now,
            &h,
            &disc,
            &Dc::Act365Fixed,
            SwapValuationDates {
                settlement: settle,
                npv_date: report,
                include_settlement_payments: include,
            },
            k,
            |_| -> Result<f64, E> {
                panic!("no CPI forecast for expired/required historical observations")
            },
        )
    };
    let only_fixed = price(false, now, t.fixed_payment, 0.024).unwrap();
    assert!(only_fixed.npv < 0.);
    assert_eq!(only_fixed.start_cpi, None);
    assert_eq!(only_fixed.inflation_leg_npv, 0.);
    assert_eq!(only_fixed.fair_fixed_rate, Some(0.));
    near(
        only_fixed.npv,
        -1e6 * (0.024f64.ln_1p() * swap.year_fraction()).exp_m1(),
        1e-9,
    );
    assert!(matches!(
        price(true, now, now, 0.024),
        Err(E::Cpi(DatedCpiError::MissingFixing(_)))
    ));
    let expired = price(false, t.fixed_payment, now, 0.024).unwrap();
    assert_eq!(expired.npv, 0.);
    assert_eq!(expired.fixed_leg_bps, 0.);
    assert_eq!(expired.fair_fixed_rate, None);
    assert!(matches!(price(false, now, now, -1.), Err(E::InvalidTerms)));
}
#[test]
fn absent_fair_rate_and_zero_growth_do_not_require_fabricated_fixings() {
    let idx = MonthlyCpiIndex::us_cpi();
    let h = MonthlyCpiHistory::empty(&idx);
    let now = d(2024, 3, 15);
    let forward = terms(true, ZciisSide::PayFixed, Flat, true);
    let curve = FlatForwardCurve::new(now, 0.037);
    let infer = |s: &DatedZciis, t, k, last| {
        s.price(now, &h, &curve, &Dc::Act365Fixed, t, k, |m| {
            Ok::<_, E>(if m == s.end_observation().first_month() {
                last
            } else {
                100.
            })
        })
        .unwrap()
    };
    let sw = DatedZciis::resolve(idx.clone(), forward.clone()).unwrap();
    let dates = SwapValuationDates::at(now);
    let zero = infer(&sw, dates, 0., 100.);
    assert_eq!(zero.npv, 0.);
    assert_eq!(zero.fair_fixed_rate, Some(0.));
    assert_eq!(infer(&sw, dates, -0.8, 1e-20).fair_fixed_rate, None); // PV growth < -1 on fixed payment basis
    let later = DatedZciis::resolve(
        idx.clone(),
        DatedZciisTerms {
            inflation_payment: forward.fixed_payment,
            fixed_payment: forward.inflation_payment,
            ..forward.clone()
        },
    )
    .unwrap();
    let infl_only = infer(
        &later,
        SwapValuationDates::at(forward.inflation_payment),
        0.01,
        102.,
    );
    assert!(infl_only.npv > 0.);
    assert_eq!(infl_only.fixed_leg_npv, 0.);
    assert_eq!(infl_only.fair_fixed_rate, None);
    let same = DatedZciis::resolve(
        idx.clone(),
        DatedZciisTerms {
            inflation_payment: forward.fixed_payment,
            ..forward.clone()
        },
    )
    .unwrap();
    let deep = infer(&same, dates, -0.8, 1e-20);
    assert!(
        deep.fair_fixed_rate
            .is_some_and(|k| (-1. ..-0.99).contains(&k))
    );
    assert!(
        DatedZciis::resolve(
            idx,
            DatedZciisTerms {
                observation_lag_months: 1,
                interpolation: Linear,
                ..forward
            }
        )
        .is_err()
    );
}

#[test]
fn dated_zciis_price_err_rolls_back_tape_scope() {
    use ql_ad::{TapeScope, TapeVar};
    let idx = MonthlyCpiIndex::us_cpi();
    let h = MonthlyCpiHistory::empty(&idx);
    let now = d(2024, 3, 15);
    let sw = DatedZciis::resolve(idx, terms(true, ZciisSide::PayFixed, Flat, true)).unwrap();
    let guard = TapeScope::guard();
    let disc = FlatForwardCurve::new(now, TapeScope::with_active(|t| t.input(0.03)));
    let bad_rate = TapeScope::with_active(|t| t.input(1e308));
    let len_before = TapeScope::with_active(|t| t.len());
    let err = sw.price(
        now,
        &h,
        &disc,
        &Dc::Act365Fixed,
        SwapValuationDates::at(now),
        bad_rate,
        |_| Ok::<TapeVar, E>(TapeVar::from_f64(100.0)),
    );
    assert!(err.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}
