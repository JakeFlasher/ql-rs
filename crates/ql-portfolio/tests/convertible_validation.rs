use ql_models::HestonParams;
use ql_portfolio::{MarketSnapshot, PortfolioDag, PortfolioError, PortfolioTrade};
use ql_time::Date;

fn market() -> MarketSnapshot {
    MarketSnapshot {
        ref_date: Date::from_ymd(2024, 1, 1).unwrap(),
        ois_quotes: [0.02, 0.021, 0.022],
        fwd_quotes: [0.025, 0.026, 0.027],
        inflation_quotes: vec![],
        heston_params: HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.7,
        },
        eq_spot: 103.0,
        eq_vol: 0.2,
    }
}

fn trade(id: usize) -> PortfolioTrade {
    PortfolioTrade::ConvertibleBond {
        id,
        notional: 5_000_000.0,
        maturity_tenor_idx: 2,
        conversion_ratio: 1.0,
        coupon_rate: 0.02,
        credit_spread: 0.015,
        call_price: Some(130.0),
        put_price: Some(95.0),
        steps: 24,
    }
}

#[test]
fn strict_convertible_api_rejects_bad_terms_without_poisoning_cached_values() {
    let market = market();
    let valid = trade(6);
    let mut dag = PortfolioDag::new();
    let original = dag
        .try_evaluate_portfolio_typed(&[valid.clone()], &market)
        .unwrap();
    let cached = dag.cached_trade_valuation(6).unwrap().clone();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        for field in 0..6 {
            let mut invalid = valid.clone();
            if let PortfolioTrade::ConvertibleBond {
                notional,
                conversion_ratio,
                coupon_rate,
                credit_spread,
                call_price,
                put_price,
                ..
            } = &mut invalid
            {
                match field {
                    0 => *notional = bad,
                    1 => *conversion_ratio = bad,
                    2 => *coupon_rate = bad,
                    3 => *credit_spread = bad,
                    4 => *call_price = Some(bad),
                    _ => *put_price = Some(bad),
                }
            }
            assert!(matches!(
                dag.try_evaluate_portfolio_typed(&[invalid], &market),
                Err(PortfolioError::InvalidConvertibleInput(_))
            ));
            assert_eq!(dag.cached_trade_valuation(6), Some(&cached));
        }
    }
    for steps in [0, usize::MAX] {
        let mut invalid = valid.clone();
        if let PortfolioTrade::ConvertibleBond { steps: n, .. } = &mut invalid {
            *n = steps;
        }
        assert!(
            dag.try_evaluate_portfolio_typed(&[invalid], &market)
                .is_err()
        );
    }
    for (spot, vol) in [
        (0.0, 0.2),
        (-1.0, 0.2),
        (f64::NAN, 0.2),
        (103.0, f64::NAN),
        (103.0, -0.2),
        (103.0, f64::INFINITY),
        (103.0, 1e-9),
    ] {
        let invalid = MarketSnapshot {
            eq_spot: spot,
            eq_vol: vol,
            ..market.clone()
        };
        assert!(
            dag.try_evaluate_portfolio_typed(&[valid.clone()], &invalid)
                .is_err()
        );
    }
    let fresh = dag.try_evaluate_portfolio_typed(&[valid], &market).unwrap();
    assert_eq!(fresh.trade_recomputes, 0);
    assert_eq!(fresh.total_npv, original.total_npv);
    assert_eq!(
        fresh.total_trade_recomputes,
        original.total_trade_recomputes
    );
}

#[test]
fn parallel_errors_are_returned_in_input_order_and_short_positions_scale_all_risk() {
    let market = market();
    let mut invalid = [trade(99), trade(1)];
    for t in &mut invalid {
        if let PortfolioTrade::ConvertibleBond { notional, .. } = t {
            *notional = f64::NAN;
        }
    }
    for _ in 0..16 {
        let error = PortfolioDag::new()
            .try_evaluate_portfolio_typed(&invalid, &market)
            .unwrap_err();
        assert!(error.to_string().contains("trade 99"));
    }
    let long = trade(6);
    let mut short = long.clone();
    if let PortfolioTrade::ConvertibleBond { notional, .. } = &mut short {
        *notional *= -2.0;
    }
    let mut dag = PortfolioDag::new();
    let a = dag.try_evaluate_portfolio_typed(&[long], &market).unwrap();
    let b = dag.try_evaluate_portfolio_typed(&[short], &market).unwrap();
    assert_eq!(b.total_npv, -2.0 * a.total_npv);
    assert_eq!(b.total_eq_delta, -2.0 * a.total_eq_delta);
    for (x, y) in b.total_par_dv01.iter().zip(a.total_par_dv01) {
        assert_eq!(*x, -2.0 * y);
    }
}

#[test]
fn aggregate_overflow_is_typed_and_does_not_replace_valid_cache_entries() {
    let market = market();
    let valid = trade(6);
    let mut dag = PortfolioDag::new();
    dag.try_evaluate_portfolio_typed(std::slice::from_ref(&valid), &market)
        .unwrap();
    let cached = dag.cached_trade_valuation(6).unwrap().clone();
    let mut huge_a = trade(10);
    let mut huge_b = trade(11);
    for huge in [&mut huge_a, &mut huge_b] {
        if let PortfolioTrade::ConvertibleBond {
            notional,
            maturity_tenor_idx,
            coupon_rate,
            credit_spread,
            call_price,
            put_price,
            steps,
            ..
        } = huge
        {
            *notional = 1e308;
            *maturity_tenor_idx = 0;
            *coupon_rate = 0.0;
            *credit_spread = 0.0;
            *call_price = None;
            *put_price = None;
            *steps = 1;
        }
    }
    let error = dag
        .try_evaluate_portfolio_typed(&[huge_a, huge_b], &market)
        .unwrap_err();
    assert!(matches!(error, PortfolioError::Numerical(_)));
    assert_eq!(dag.cached_trade_valuation(6), Some(&cached));
}
