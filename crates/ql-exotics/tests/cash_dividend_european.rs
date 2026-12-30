use ql_exotics::{CashDividendEuropeanValue, ChoiConfig, price_cash_dividend_european};
use ql_instruments::{
    DatedEquityMarket, DatedEquityOption, EquityDiscountCurve, EquityDividendModel, EquityExercise,
    EquitySpotSide, EquityVarianceCurve,
};
use ql_time::{Date, DayCounter as Dc};
fn d(i: i32) -> Date {
    Date::from_ymd(2024, 3, 15).unwrap().add_days(i)
}
fn flat(vol: f64) -> DatedEquityMarket {
    let y = |df| EquityDiscountCurve::new(d(0), Dc::Act365Fixed, vec![(d(365), df)]).unwrap();
    DatedEquityMarket {
        risk_free: y((-0.045f64).exp()),
        carry: y(1.),
        variance: EquityVarianceCurve::new(d(0), Dc::Act365Fixed, vec![(d(365), vol * vol)])
            .unwrap(),
    }
}
fn at_order(
    lambda: f64,
    m: &DatedEquityMarket,
    events: &[(Date, f64)],
    call: bool,
    policy: EquityDividendModel,
) -> CashDividendEuropeanValue {
    price_cash_dividend_european(
        m,
        &DatedEquityOption {
            valuation: d(0),
            maturity: d(365),
            spot: 100.,
            strike: 98.,
            is_call: call,
            dividends: events,
            exercise: EquityExercise::European,
            model: policy,
            today: EquitySpotSide::Cum,
            maturity_cash: EquitySpotSide::Ex,
        },
        ChoiConfig {
            lambda,
            control_variate: true,
            max_nodes: 2000,
        },
    )
    .unwrap()
}
fn value(
    m: &DatedEquityMarket,
    e: &[(Date, f64)],
    call: bool,
    model: EquityDividendModel,
) -> CashDividendEuropeanValue {
    at_order(10., m, e, call, model)
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() < t, "{x} vs {y}");
}
#[test]
fn liquidator_put_subtracts_terminal_stock_shortfall_not_a_full_guaranteed_dividend() {
    let m = flat(0.55);
    let e = [(d(300), 60.)];
    let call = value(&m, &e, true, EquityDividendModel::SpotLiquidator);
    let put = value(&m, &e, false, EquityDividendModel::SpotLiquidator);
    // Matching QuantLib's default integration budget is distinct from
    // converging to the independently integrated physical stock process.
    close(call.price, 7.501954825680773, 2e-10);
    close(
        at_order(40., &m, &e, true, EquityDividendModel::SpotLiquidator).price,
        7.501932167202069,
        2e-10,
    );
    close(
        at_order(40., &m, &e, false, EquityDividendModel::SpotLiquidator).price,
        56.45474665983579,
        2e-10,
    );
    close(put.guaranteed_cash_price.unwrap(), 59.01106823, 2e-8);
    assert_eq!(call.guaranteed_cash_price, Some(call.price));
}
#[test]
fn mixed_clocks_use_cumulative_date_covariance_and_paid_cash_is_not_lost() {
    let times = [0, 85, 230, 365, 400];
    let rf = [1., 0.995, 0.981, 0.953, 0.947];
    let q = [1., 0.996, 0.99, 0.985, 0.983];
    let v = [0., 0.21, 0.30, 0.27, 0.28];
    let knots = |x: [f64; 5]| (1..5).map(|i| (d(times[i]), x[i])).collect();
    let m = DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(d(0), Dc::Act365Fixed, knots(rf)).unwrap(),
        carry: EquityDiscountCurve::new(d(0), Dc::Act360, knots(q)).unwrap(),
        variance: EquityVarianceCurve::new(
            d(0),
            Dc::Act360,
            knots(std::array::from_fn(|i| {
                v[i] * v[i] * f64::from(times[i]) / 360.
            })),
        )
        .unwrap(),
    };
    let events = [(d(292), 3.), (d(73), 2.), (d(163), 2.), (d(163), 4.)];
    close(
        value(&m, &events, true, EquityDividendModel::SpotLiquidator).price,
        7.836831045916,
        2e-8,
    );
    close(
        value(&m, &events, false, EquityDividendModel::SpotLiquidator).price,
        13.473620272814,
        2e-8,
    );
    let m = flat(0.28);
    close(
        value(&m, &[(d(163), 6.)], true, EquityDividendModel::Escrowed).price,
        10.67243240,
        2e-8,
    );
}
#[test]
fn identical_variance_between_distinct_dates_is_one_risk_factor() {
    let mut m = flat(0.28);
    m.variance = EquityVarianceCurve::new(
        d(0),
        Dc::Act365Fixed,
        vec![(d(120), 0.02), (d(270), 0.02), (d(365), 0.06)],
    )
    .unwrap();
    let a = value(
        &m,
        &[(d(140), 3.), (d(220), 4.)],
        true,
        EquityDividendModel::SpotLiquidator,
    )
    .price;
    let eq = 3. + 4. * m.risk_free.relative_discount(d(140), d(220)).unwrap();
    close(
        a,
        value(
            &m,
            &[(d(140), eq)],
            true,
            EquityDividendModel::SpotLiquidator,
        )
        .price,
        5e-13,
    );
}

#[test]
fn bankrupt_share_put_is_not_a_difference_of_huge_guaranteed_cash_claims() {
    let x = value(
        &flat(0.28),
        &[(d(0), 1e25)],
        false,
        EquityDividendModel::SpotLiquidator,
    );
    close(x.price, 98. * (-0.045f64).exp(), 1e-12);
    assert!(x.guaranteed_cash_price.unwrap() > 1e24);
}

#[test]
fn a_coarse_conditional_integral_cannot_report_a_put_above_its_payoff_bound() {
    let dc = EquityDiscountCurve::new(d(0), Dc::Act365Fixed, vec![(d(365), 1.)]).unwrap();
    let m = DatedEquityMarket {
        risk_free: dc.clone(),
        carry: dc,
        variance: EquityVarianceCurve::new(d(0), Dc::Act365Fixed, vec![(d(365), 0.25)]).unwrap(),
    };
    let o = DatedEquityOption {
        valuation: d(0),
        maturity: d(365),
        spot: 100.,
        strike: 0.0001,
        is_call: false,
        dividends: &[(d(90), 150.), (d(180), 150.), (d(270), 150.)],
        exercise: EquityExercise::European,
        model: EquityDividendModel::SpotLiquidator,
        today: EquitySpotSide::Cum,
        maturity_cash: EquitySpotSide::Ex,
    };
    assert!(
        price_cash_dividend_european(
            &m,
            &o,
            ChoiConfig {
                lambda: 1.,
                max_nodes: 4,
                control_variate: false
            }
        )
        .is_err()
    );
}

#[test]
fn deterministic_equity_exercise_retains_cash_below_one_spot_ulp() {
    let y = EquityDiscountCurve::new(d(0), Dc::Act365Fixed, vec![(d(365), 1.)]).unwrap();
    let m = DatedEquityMarket {
        risk_free: y.clone(),
        carry: y,
        ..flat(0.)
    };
    for policy in [
        EquityDividendModel::Escrowed,
        EquityDividendModel::SpotLiquidator,
    ] {
        for day in [0, 1, 145, 365] {
            let e = [(d(145), 2.), (d(day), 1e-20)];
            let v = value(&m, &e, false, policy);
            assert_eq!(v.price, 1e-20);
            let v = value(&m, &[(d(day), 1e-20)], false, policy);
            assert_eq!(v.price, 0.);
        }
    }
}

#[test]
fn escrowed_cum_settlement_restores_the_final_payment_only_once() {
    let events = [(d(365), 10.)];
    let m = flat(0.);
    for model in [
        EquityDividendModel::Escrowed,
        EquityDividendModel::SpotLiquidator,
    ] {
        let o = DatedEquityOption {
            spot: 100.,
            strike: 98.,
            valuation: d(0),
            maturity: d(365),
            is_call: true,
            dividends: &events,
            exercise: EquityExercise::European,
            model,
            today: EquitySpotSide::Cum,
            maturity_cash: EquitySpotSide::Cum,
        };
        let cum = price_cash_dividend_european(&m, &o, ChoiConfig::default())
            .unwrap()
            .price;
        close(cum, 100. - 98. * (-0.045f64).exp(), 2e-14);
        let ex = DatedEquityOption {
            maturity_cash: EquitySpotSide::Ex,
            ..o
        };
        assert_eq!(
            price_cash_dividend_european(&m, &ex, ChoiConfig::default())
                .unwrap()
                .price,
            0.
        );
    }
}

#[test]
fn tiny_liquidator_strikes_integrate_the_probability_of_an_exhausted_share() {
    let price = |day, amount, vol, strike| {
        let mut m = flat(vol);
        m.risk_free = m.carry.clone();
        let option = DatedEquityOption {
            valuation: d(0),
            maturity: d(365),
            spot: 100.,
            strike,
            is_call: false,
            dividends: &[(d(day), amount)],
            exercise: EquityExercise::European,
            model: EquityDividendModel::SpotLiquidator,
            today: EquitySpotSide::Cum,
            maturity_cash: EquitySpotSide::Ex,
        };
        price_cash_dividend_european(
            &m,
            &option,
            ChoiConfig {
                lambda: 80.,
                ..Default::default()
            },
        )
        .unwrap()
        .price
            / strike
    };
    for day in [90, 180, 365] {
        let sd = 0.2 * (day as f64 / 365.).sqrt();
        for amount in [50., 100., 200.] {
            // As K tends to zero, P(K)/K tends to Pr[S_pre <= D].
            let p = ql_math::norm_cdf((amount / 100f64).ln() / sd + sd * 0.5);
            close(price(day, amount, 0.2, 1e-20) / p, 1., 2e-12);
        }
    }
    // With vanishing volatility the probability still varies across the
    // spread. Integrating Phi from zero to one gives the normalized value.
    let p = ql_math::norm_cdf(1.) + ql_math::norm_pdf(1.) - ql_math::norm_pdf(0.);
    close(price(365, 100., 1e-20, 1e-18), p, 2e-14);
    close(price(365, 200., 1e-20, 2.1e-18), 1., 2e-14);
}
