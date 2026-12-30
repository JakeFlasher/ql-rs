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
    assert_eq!(
        opposite.fair_fixed_rate.unwrap().into_parts(),
        fair.into_parts()
    );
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

#[test]
fn zciis_growth_retains_an_adjacent_cpi_change_with_a_large_face() {
    let as_of = d(2025, 1, 1);
    let pay = d(2025, 1, 2);
    let idx = MonthlyCpiIndex::uk_rpi();
    for level in [100_f64.next_down(), 100_f64.next_up()] {
        let prints =
            MonthlyCpiHistory::try_new(&idx, vec![(d(2023, 10, 1), 100.), (d(2024, 10, 1), level)])
                .unwrap();
        let z = DatedZciis::resolve(
            idx.clone(),
            DatedZciisTerms {
                side: ZciisSide::PayFixed,
                notional: 1e16,
                start: d(2024, 1, 1),
                maturity: as_of,
                fixed_payment: pay,
                inflation_payment: pay,
                day_counter: Dc::Act365Fixed,
                observation_lag_months: 3,
                interpolation: Flat,
            },
        )
        .unwrap();
        let value = |k| {
            z.price(
                as_of,
                &prints,
                &FlatForwardCurve::new(as_of, 0.),
                &Dc::Act365Fixed,
                SwapValuationDates::at(as_of),
                k,
                |_| Err::<f64, _>(E::InvalidValue),
            )
            .unwrap()
        };
        let v = value(0.);
        near(v.npv, (level - 100.) * 1e14, 1e-14);
        near(value(v.fair_fixed_rate.unwrap()).npv, 0., 1e-14);
    }
}

fn fixed_growth_fixture(
    years: i32,
    face: f64,
    end: f64,
) -> (DatedZciis, MonthlyCpiHistory, ql_time::Date) {
    let idx = MonthlyCpiIndex::us_cpi();
    let now = d(2025, 1, 2);
    let pay = d(2025, 1, 3);
    let h = MonthlyCpiHistory::try_new(
        &idx,
        vec![(d(2024 - years, 10, 1), 1.), (d(2024, 10, 1), end)],
    )
    .unwrap();
    let swap = DatedZciis::resolve(
        idx,
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: face,
            start: d(2025 - years, 1, 1),
            maturity: d(2025, 1, 1),
            fixed_payment: pay,
            inflation_payment: pay,
            day_counter: Dc::Thirty360Euro,
            observation_lag_months: 3,
            interpolation: Flat,
        },
    )
    .unwrap();
    (swap, h, now)
}

#[test]
fn annual_growth_bump_is_linear_in_discount_and_independent_of_coupon() {
    use ql_ad::Dual2;
    let (swap, h, now) = fixed_growth_fixture(1, 1e20, 1e-8);
    let curve = FlatForwardCurve::new(now, Dual2::<2>::variable(0., 1));
    for r in [(-1_f64).next_up(), 0.01, 1e-19] {
        let v = swap
            .price(
                now,
                &h,
                &curve,
                &Dc::Act365Fixed,
                SwapValuationDates::at(now),
                Dual2::variable(r, 0),
                |_| Err::<_, E>(E::InvalidValue),
            )
            .unwrap();
        let bump = -1e16;
        assert_eq!(v.fixed_leg_bps.val, bump);
        assert_eq!(v.fixed_leg_bps.d1[0], 0.);
        assert_eq!(v.fixed_leg_bps.d2[0][0], 0.);
        assert_eq!(v.fixed_leg_bps.d2[0][1], 0.);
        near(v.fixed_leg_bps.d1[1] / bump, -1. / 365., 1e-15);
        assert_eq!(v.fixed_leg_npv.d1[0], -1e20);
        if r < 0. {
            let expected = (1e-8 - (1. + r)) * 1e20;
            near(v.npv.val / expected, 1., 2e-15);
        }
    }
}

#[test]
fn severe_deflation_nets_gross_payments_before_scaling_both_legs() {
    use ql_ad::Dual2;
    for (years, r, gross) in [(3, -0.99999, 1.5e-15), (10, -0.99, 2e-20)] {
        let (swap, h, now) = fixed_growth_fixture(years, 1e20, gross);
        let curve = FlatForwardCurve::new(now, Dual2::<1>::from_value(0.));
        let v = swap
            .price(
                now,
                &h,
                &curve,
                &Dc::Act365Fixed,
                SwapValuationDates::at(now),
                Dual2::variable(r, 0),
                |_| Err::<_, E>(E::InvalidValue),
            )
            .unwrap();
        let g = 1. + r;
        let n = f64::from(years);
        let expected = (gross - g.powi(years)) * 1e20;
        near(v.npv.val / expected, 1., 4e-14);
        near(v.npv.d1[0] / (-n * g.powi(years - 1) * 1e20), 1., 4e-14);
        near(
            v.npv.d2[0][0] / (-n * (n - 1.) * g.powi(years - 2) * 1e20),
            1.,
            4e-14,
        );
        near(
            v.fair_fixed_rate.unwrap().val,
            gross.powf(1. / n) - 1.,
            2e-15,
        );
    }
}

#[test]
fn annual_growth_retains_notional_and_discount_in_a_single_scale() {
    let (swap, h, now) = fixed_growth_fixture(1, 1e308, 1.001);
    let curve = FlatForwardCurve::new(now, -2_f64.ln() * 365.);
    let v = swap
        .price(
            now,
            &h,
            &curve,
            &Dc::Act365Fixed,
            SwapValuationDates::at(now),
            0.002,
            |_| Err::<_, E>(E::InvalidValue),
        )
        .unwrap();
    near(v.fixed_leg_npv / (-4e305), 1., 1e-14);
    near(v.fixed_leg_bps / (-2e304), 1., 1e-14);
    near(v.npv / (2e305 * ((1.001 - 1.) * 1e3 - 2.)), 1., 1e-14);
}

#[test]
fn long_compounding_can_be_finite_in_discounted_cash_even_when_gross_overflows() {
    let (swap, h, now) = fixed_growth_fixture(10, 1e-120, 1.);
    let v = swap
        .price(
            now,
            &h,
            &FlatForwardCurve::new(now, 0.),
            &Dc::Act365Fixed,
            SwapValuationDates::at(now),
            1e40,
            |_| Err::<_, E>(E::InvalidValue),
        )
        .unwrap();
    // g^10 is about 1e400. The exact bump's leading term is 10 h g^9.
    near(v.fixed_leg_npv / (-1e280), 1., 5e-14);
    near(v.fixed_leg_bps / (-1e237), 1., 5e-14);
    near(v.npv / v.fixed_leg_npv, 1., 1e-15);
}

#[test]
fn annualized_fair_rate_is_finite_after_rescaling_unequal_cash_dates() {
    struct Discount;
    impl ql_curves::YieldTermStructure for Discount {
        fn reference_date(&self) -> ql_time::Date {
            d(2025, 1, 2)
        }
        fn discount_factor(&self, t: f64) -> f64 {
            if t == 0. {
                1.
            } else if t < 1.5 / 365. {
                1e-300
            } else {
                1e10
            }
        }
        fn zero_rate(&self, t: f64) -> f64 {
            if t == 0. {
                0.
            } else {
                -self.discount_factor(t).ln() / t
            }
        }
        fn instantaneous_forward(&self, t: f64) -> f64 {
            self.zero_rate(t)
        }
    }
    let (_, h, now) = fixed_growth_fixture(10, 1e-40, 2.);
    let swap = DatedZciis::resolve(
        h.index().clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1e-40,
            start: d(2015, 1, 1),
            maturity: d(2025, 1, 1),
            fixed_payment: d(2025, 1, 3),
            inflation_payment: d(2025, 1, 4),
            day_counter: Dc::Thirty360Euro,
            observation_lag_months: 3,
            interpolation: Flat,
        },
    )
    .unwrap();
    // The total growth relative to fixed payment is 1e310.
    // The annual quote and both leg values are representable.
    let price = |k| {
        swap.price(
            now,
            &h,
            &Discount,
            &Dc::Act365Fixed,
            SwapValuationDates::at(now),
            k,
            |_| Err::<_, E>(E::InvalidValue),
        )
        .unwrap()
    };
    let v = price(0.);
    let fair = v.fair_fixed_rate.unwrap();
    near(fair / 1e31, 1., 2e-14);
    near(v.npv / 1e-30, 1., 1e-14);
    near(price(fair).npv / v.npv, 0., 2e-13);
}

#[test]
fn compounded_cash_keeps_the_annual_rate_curvature_after_scaling() {
    use ql_ad::Dual2;
    for (years, k, face, pv, delta, gamma) in [
        (2, 1e200, 1e-150, -1e250, -2e50, -2e-150),
        (2, 1e308, 1e-310, -1e306, -2e-2, -2e-310),
        (3, 1e170, 1e-250, -1e260, -3e90, -6e-80),
    ] {
        let (swap, h, now) = fixed_growth_fixture(years, face, 1.);
        let curve = FlatForwardCurve::new(now, Dual2::<1>::from_value(0.));
        let v = swap
            .price(
                now,
                &h,
                &curve,
                &Dc::Act365Fixed,
                SwapValuationDates::at(now),
                Dual2::variable(k, 0),
                |_| Err::<_, E>(E::InvalidValue),
            )
            .unwrap();
        near(v.npv.val / pv, 1., 2e-13);
        near(v.npv.d1[0] / delta, 1., 2e-13);
        near(v.npv.d2[0][0] / gamma, 1., 2e-13);
        near(v.fixed_leg_bps.val / (delta * 1e-4), 1., 2e-13);
        if years == 3 {
            near(v.fixed_leg_bps.d1[0] / (-6e-84), 1., 2e-13);
            near(v.fixed_leg_bps.d2[0][0] / (-6e-254), 1., 2e-13);
        }
    }
}

#[test]
fn compounded_cash_keeps_the_cubic_risk_and_exact_bump_of_nested_jets() {
    use ql_ad::{Dual2, Jet1};
    type J = Jet1<Dual2<1>>;
    let (swap, h, now) = fixed_growth_fixture(3, 1e-250, 1.);
    let curve = FlatForwardCurve::new(now, J::constant(Dual2::from_value(0.)));
    let v = swap
        .price(
            now,
            &h,
            &curve,
            &Dc::Act365Fixed,
            SwapValuationDates::at(now),
            J::variable(Dual2::variable(1e150, 0)),
            |_| Err::<_, E>(E::InvalidValue),
        )
        .unwrap();
    // N times the third derivative of (1+k)^3 is 6N.
    near(v.npv.dv.d2[0][0] / (-6e-250), 1., 2e-15);
    near(v.fixed_leg_bps.v.val / (-3e46), 1., 2e-15);
    near(v.fixed_leg_bps.dv.val / (-6e-104), 1., 2e-15);
    near(v.fixed_leg_bps.dv.d1[0] / (-6e-254), 1., 2e-15);
    assert_eq!(v.fixed_leg_bps.dv.d2[0][0], 0.);
}

#[test]
fn nested_annual_cash_and_exact_coupon_bump_retain_fourth_derivatives() {
    use ql_ad::{Dual2, Jet1};
    type J = Jet1<Jet1<Dual2<1>>>;
    // d⁴(1+k)^n = n(n-1)(n-2)(n-3)(1+k)^(n-4). The bump
    // applies the same formula at k+1bp and k, even when gross overflows.
    let c = -20. * 19. * 18. * 17.;
    for (years, face, rate, cash, bps) in [
        (
            20,
            1.,
            0.03,
            c * 1.03_f64.powi(16),
            c * (1.0301_f64.powi(16) - 1.03_f64.powi(16)),
        ),
        (10, 1e-120, 1e40, -5.04e123, -3.024e80),
    ] {
        let (swap, h, now) = fixed_growth_fixture(years, face, 1.);
        let v = swap
            .price(
                now,
                &h,
                &FlatForwardCurve::new(now, J::zero()),
                &Dc::Act365Fixed,
                SwapValuationDates::at(now),
                J::variable(Jet1::variable(Dual2::variable(rate, 0))),
                |_| Err::<_, E>(E::InvalidValue),
            )
            .unwrap();
        near(v.npv.dv.dv.d2[0][0] / cash, 1., 1e-13);
        near(v.fixed_leg_bps.dv.dv.d2[0][0] / bps, 1., 1e-12);
    }
}
