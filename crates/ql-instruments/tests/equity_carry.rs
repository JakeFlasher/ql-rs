use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_instruments::{
    CashOrProportionalDividend as Dividend, DilutiveWarrantSpec, DiscreteCashDividendEvent,
    DividendAdjustedOptionValuationSpec, DividendSchedule, EquityForwardParityQuote, EquitySpec,
    bootstrap_equity_dividend_and_borrow_curve, diluted_black_scholes_warrant_price,
    evaluate_discrete_dividend_escrowed_vs_bos_vandermark_and_early_call_boundary as adjusted,
    post_conversion_equity_spot, price_dilutive_warrant_and_rights_issue, warrant_dilution_factor,
};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-13 * expected.abs(),
        "{value:e} != {expected:e}"
    );
}

fn reference() -> ql_time::Date {
    ql_time::Date::from_ymd(2026, 1, 1).unwrap()
}

fn option(cash: &[(f64, f64)]) -> DividendAdjustedOptionValuationSpec {
    DividendAdjustedOptionValuationSpec {
        spot_price: 100.,
        strike_price: 50.,
        expiry_time_years: 1.,
        risk_free_rate: 0.03,
        borrow_cost_rate: 0.02,
        volatility: 0.05,
        dividends: cash
            .iter()
            .map(|&(t, amount)| DiscreteCashDividendEvent {
                ex_dividend_time_years: t,
                cash_dividend_amount: amount,
            })
            .collect(),
    }
}

#[test]
fn empty_distributions_neither_create_nor_suppress_early_call_dates() {
    for mut events in [vec![], vec![(0.25, 15.)]] {
        let control = adjusted(&option(&events)).unwrap();
        events.push((0.8, 0.));
        assert_eq!(adjusted(&option(&events)).unwrap(), control);
    }

    // A zero cash input still carries its seeded directional sensitivity.
    let v = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(reference(), v(0.03));
    let schedule = DividendSchedule::new(vec![
        Dividend::cash(0.25, Dual::variable(0., 0)),
        Dividend::proportional(0.5, v(0.25)),
    ]);
    let prepaid = schedule.prepaid_forward_spot(v(100.), 0., 1., &curve);
    assert_eq!(prepaid.val, 75.);
    close(prepaid.d[0], -0.75 * (-0.03_f64 * 0.25).exp());
}

#[test]
fn bos_vandermark_recovers_the_discrete_cash_forward_with_borrow() {
    let mut s = option(&[(0.25, 15.), (0.8, 5.)]);
    for q in [-0.03, 0., 0.12] {
        s.borrow_cost_rate = q;
        let v = adjusted(&s).unwrap();
        let r = s.risk_free_rate;
        let future_cash = 15. * ((r - q) * 0.75).exp() + 5. * ((r - q) * 0.2).exp();
        let spread = 100. * (-q).exp() - (50. + future_cash) * (-r).exp();
        close(
            v.bos_vandermark_european_call_price - v.bos_vandermark_european_put_price,
            spread,
        );
        close(
            v.escrowed_european_call_price - v.escrowed_european_put_price,
            (100. - v.total_present_value_of_dividends) * (-q).exp() - 50. * (-r).exp(),
        );
    }
}

#[test]
fn checked_bootstrap_rejects_malformed_distributions_without_recording() {
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(100.));
    let v = TapeVar::from_f64;
    let c = FlatForwardCurve::new(reference(), v(0.));
    let q = [EquityForwardParityQuote {
        expiry: 1.,
        strike: x,
        call_price: v(4.),
        put_price: v(4.),
    }];
    let before = TapeScope::with_active(|t| t.len());
    for ev in [
        vec![Dividend::cash(f64::NAN, v(1.))],
        vec![Dividend::cash(0.5, v(-1.))],
        vec![Dividend::proportional(0.5, v(-0.2))],
        vec![
            Dividend::proportional(0.5, v(1.01)),
            Dividend::proportional(0.75, v(1.01)),
        ],
        vec![
            Dividend::cash(0.75, v(1.)),
            Dividend::proportional(0.5, v(0.25)),
        ],
    ] {
        let result = bootstrap_equity_dividend_and_borrow_curve(
            x,
            v(0.),
            &DividendSchedule { events: ev },
            &c,
            &q,
        );
        assert!(result.is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    guard.stop();
}

#[test]
fn post_conversion_retains_both_sides_of_the_balance_sheet() {
    let p = post_conversion_equity_spot(1e300, 1e-200, 1e200, 1., 1e-107, 1e-111);
    close(p, 1e-100 + 1e-107 + 1e-111);
    assert_eq!(
        post_conversion_equity_spot(1., 1e-320, 1., 1e-320, 1e-320, 0.),
        1.
    );
    let c = Dual2::<1>::from_value;
    let n = Dual2::<1>::variable(1e16, 0);
    let s = post_conversion_equity_spot(c(100.), n, c(1.), c(1.), c(20.), c(60.));
    close(s.d1[0], 2e-31);
    close(s.d2[0][0], -4e-47);
}

fn warrant<T: Real>(spot: f64, old: T, units: T, ratio: T, rights: T) -> DilutiveWarrantSpec<T> {
    DilutiveWarrantSpec {
        spot: T::from_f64(spot),
        strike: T::from_f64(spot / 2.),
        existing_shares: old,
        warrants_issued: units,
        shares_per_warrant: ratio,
        rights_subscription_price: T::from_f64(spot / 2.),
        rights_ratio_per_share: rights,
        risk_free_rate: T::zero(),
        dividend_yield: T::zero(),
        volatility: T::from_f64(0.2),
        expiry: 1.,
    }
}

#[test]
fn a_small_issue_has_a_positive_dilution_cost_even_if_retention_rounds_to_one() {
    let c = Dual2::<1>::from_value;
    for (size, expected) in [(1e16, 1.0_f64.next_down()), (1e18, 1.)] {
        let n = Dual2::<1>::variable(size, 0);
        let factor = warrant_dilution_factor(n, c(1.), c(1.));
        assert_eq!(factor.val, expected);
        assert_eq!(warrant_dilution_factor(size, 1., 1.), expected);
        close(factor.d1[0], 1. / size.powi(2));
        close(factor.d2[0][0], -2. / size.powi(3));
        let v = price_dilutive_warrant_and_rights_issue(&warrant(100., n, c(1.), c(1.), c(0.1)))
            .unwrap();
        assert_eq!(v.share_dilution_factor.into_parts(), factor.into_parts());
        close(
            v.dilution_value_drag_per_warrant.val,
            v.undiluted_warrant_value.val / size,
        );
        close(
            v.diluted_warrant_value.d1[0],
            v.undiluted_warrant_value.val / size.powi(2),
        );
    }
}

#[test]
fn warrant_multiplication_preserves_units_before_the_final_price() {
    let price =
        |n, m, r| diluted_black_scholes_warrant_price(1e300, 1e299, 0.2, 1., 0., 0., n, m, r, true);
    let call = price(1., 0., 1.);
    for (n, m, r) in [(1e-200, 1e200, 1e-200), (1e-300, 1e180, 1e180)] {
        close(price(n, m, r), (call / m) * n);
    }
}

#[test]
fn borrow_uses_cumulative_log_changes_and_returns_the_exact_knot() {
    let curve = FlatForwardCurve::new(reference(), 0.);
    let q = |expiry, strike| EquityForwardParityQuote {
        expiry,
        strike,
        call_price: 0.,
        put_price: 0.,
    };
    let schedule = DividendSchedule::default();
    let bootstrap = |quotes: &[_]| {
        bootstrap_equity_dividend_and_borrow_curve(1., 0., &schedule, &curve, quotes).unwrap()
    };
    let t = 0.07_f64;
    let flat = bootstrap(&[q(t, 0.01), q(t.next_up(), 0.01)]);
    assert_eq!(flat.forward_borrow_rates[1], 0.);
    let steep = bootstrap(&[q(1., 1e-10), q(2., 1.0_f64.next_down()), q(3., 1.)]);
    assert!(steep.zero_borrow_rates[1] > 0.);
    assert_eq!(
        steep.implied_zero_borrow_rate(2.),
        steep.zero_borrow_rates[1]
    );
}

#[test]
fn discounted_distributions_keep_the_relative_curve_clock() {
    let curve = FlatForwardCurve::new(reference(), 1.);
    for t in [699., 750.] {
        let cash = DividendSchedule::new(vec![Dividend::cash(t + 1., 1e-100)]);
        close(
            cash.escrowed_pv(t, t + 2., &curve),
            1e-100 * (-1.0_f64).exp(),
        );
    }
    let stock = EquitySpec::new(1e300, 36., 0.);
    close(
        stock.forward_price(0., 1., &FlatForwardCurve::new(reference(), 36.)),
        1e300,
    );
}

#[test]
fn active_cash_and_debt_use_the_same_post_conversion_share_count() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(1., 0);
    for size in [1., 1e-150, 1e307] {
        let s = post_conversion_equity_spot(c(100.), c(size), c(size), x, c(20.), c(60.));
        close(s.val, 90.);
        close(s.d1[0], -45.);
        close(s.d2[0][0], 45.);
    }
}

#[test]
fn the_issue_total_and_rights_remain_sensitive_when_almost_fully_diluted() {
    let c = Dual2::<1>::from_value;
    for size in [1e16, 1e200] {
        let m = Dual2::<1> {
            val: size,
            d1: [size],
            d2: [[0.]],
        };
        let r =
            price_dilutive_warrant_and_rights_issue(&warrant(100., c(1.), m, c(1.), m)).unwrap();
        let call = r.undiluted_warrant_value.val;
        for (x, k) in [
            (r.total_warrant_issue_value, call),
            (r.theoretical_ex_rights_price, -50.),
            (r.intrinsic_right_value_per_share, 50.),
            (r.option_adjusted_right_value_per_share, call),
        ] {
            close(x.d1[0], k / size);
            close(x.d2[0][0], -2. * k / size);
        }
    }
}

#[test]
fn a_small_percentage_is_charged_before_cash_and_the_zero_floor() {
    let c = Dual::<1>::from_value;
    let spot = Dual::<1>::variable(1e16, 0);
    let curve = FlatForwardCurve::new(reference(), c(0.));
    let event = |cash| {
        DividendSchedule::new(vec![Dividend {
            ex_time: 0.25,
            proportional_yield: c(1e-17),
            cash_amount: c(cash),
        }])
    };
    let liquid = event(1e16 - 2.);
    close(liquid.prepaid_forward_spot(spot, 0., 1., &curve).val, 1.9);
    assert_eq!(
        event(1e16)
            .prepaid_forward_spot(spot, 0., 1., &curve)
            .into_parts(),
        (0., [0.])
    );
    let q = [EquityForwardParityQuote {
        expiry: 1.,
        strike: c(1.9),
        call_price: c(1.),
        put_price: c(1.),
    }];
    let b = bootstrap_equity_dividend_and_borrow_curve(spot, c(0.), &liquid, &curve, &q).unwrap();
    close(b.prepaid_forward_spots[0].val, 1.9);
    assert!(b.zero_borrow_rates[0].val.abs() < 1e-14);
}

#[test]
fn an_extreme_issue_seed_may_still_leave_finite_sensitivities() {
    let c = Dual::<1>::from_value;
    let m = Dual::<1> {
        val: 100.,
        d: [1.6e308],
    };
    let n = c(1000.);
    let g = c(2.);
    let retained = warrant_dilution_factor(n, m, g);
    close(retained.d[0], (-2000. / 1_440_000.) * m.d[0]);
    let stock = post_conversion_equity_spot(c(100.), n, m, g, c(20.), c(60.));
    close(stock.d[0], (-120_000. / 1_440_000.) * m.d[0]);
    let report = price_dilutive_warrant_and_rights_issue(&warrant(0.1, n, m, g, c(0.1))).unwrap();
    close(
        report.total_warrant_issue_value.d[0],
        report.undiluted_warrant_value.val * (5. / 6.) * (5. / 6.) * m.d[0],
    );
}

#[test]
fn conversion_price_adjustments_retain_the_relative_terms() {
    use ql_instruments::{
        DividendAdjustmentPolicy, EquityCorporateAction as Action,
        apply_corporate_action_conversion_price as apply,
    };
    for s in [1., 1e-18] {
        let cash = Action::CashDividend {
            cash_dividend_per_share: s / 8.,
            cum_dividend_spot: Some(s),
            policy: DividendAdjustmentPolicy::ProportionalSpot,
        };
        assert_eq!(apply(100., cash, None), 87.5);
    }
    let issue = Action::NewShareOrRightsIssue {
        issue_ratio: 2.,
        issue_price: 1e308,
    };
    close(apply(1e308, issue, None), 1e308);
    let combined = Action::CombinedDistribution {
        bonus_share_ratio: 1e308,
        transfer_share_ratio: 1e308,
        new_issue_ratio: 1e308,
        new_issue_price: 3.,
        cash_dividend_per_share: 0.,
    };
    close(apply(1., combined, None), 1.);
}
