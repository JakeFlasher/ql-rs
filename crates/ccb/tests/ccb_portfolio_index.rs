use ccb::*;
fn quote(i: usize, prev: f64, par: f64, v: f64) -> CbIndexConstituentSpec {
    CbIndexConstituentSpec {
        bond_id: format!("cb-{i}"),
        previous_outstanding_par: prev,
        current_outstanding_par: par,
        previous_clean_price: 100.,
        current_clean_price: v,
        previous_accrued_interest: 0.,
        current_accrued_interest: 0.,
        coupon_paid_per_100: 0.,
        previous_parity: 100.,
        current_parity: 100.,
        previous_bond_floor: 100.,
        current_bond_floor: 100.,
        previous_delta: 0.,
        previous_weight: None,
        redemption_notice_active: false,
    }
}
fn close(x: f64, expected: f64) {
    let accuracy = 2e-14 * expected.abs() + f64::from_bits(1);
    assert!(
        (x - expected).abs() <= accuracy,
        "{x:e} expected {expected:e}"
    );
}
#[test]
fn index_return_uses_opening_holdings_and_turnover_uses_drifted_holdings() {
    let names = [quote(0, 1., 2., 200.), quote(1, 1., 1., 100.)];
    let r = build_and_attribute_cb_index(
        &names,
        CbIndexWeightingScheme::OutstandingMarketValue,
        1.,
        false,
        100.,
    )
    .unwrap();
    // Start with 50 of each bond. The first doubles in price and doubles in par.
    close(r.index_total_return, 0.5);
    close(r.current_index_level, 150.);
    close(r.one_way_turnover, 0.8 - 2. / 3.);
    close(r.constituents[0].capped_weight, 0.8);
    let equal =
        build_and_attribute_cb_index(&names, CbIndexWeightingScheme::EqualWeight, 1., false, 100.)
            .unwrap();
    close(equal.index_total_return, 0.5);
    close(equal.one_way_turnover, 2. / 3. - 0.5);
}

#[test]
fn coupon_and_deleted_name_are_in_the_opening_cash_ledger() {
    let mut inputs = [
        quote(0, 1., 1., 110.),
        quote(1, 1., 1., 90.),
        quote(2, 1., 1., 100.),
    ];
    for (x, w) in inputs.iter_mut().zip([2., 3., 5.]) {
        x.previous_weight = Some(w);
    }
    inputs[1].redemption_notice_active = true;
    inputs[1].coupon_paid_per_100 = 5.;
    inputs[1].previous_accrued_interest = 3.;
    inputs[2].current_accrued_interest = 2.;
    let r = build_and_attribute_cb_index(
        &inputs,
        CbIndexWeightingScheme::EqualWeight,
        0.6,
        true,
        100.,
    )
    .unwrap();
    let ending = [20. * 110. / 100., 30. * 95. / 103., 50. * 102. / 100.];
    let level = ending.iter().sum::<f64>();
    let mut turnover = 0.;
    for ((held, target), x) in ending.into_iter().zip([0.5, 0., 0.5]).zip(&r.constituents) {
        close(x.capped_weight, target);
        turnover += (target - held / level).abs();
    }
    close(r.current_index_level, level);
    close(
        r.index_coupon_and_accrual_return,
        0.3 * 2. / 103. + 0.5 * 2. / 100.,
    );
    close(
        r.index_total_return,
        0.2 * 0.1 - 0.3 * 8. / 103. + 0.5 * 2. / 100.,
    );
    close(r.one_way_turnover, turnover / 2.);
    for x in &mut inputs {
        x.previous_weight = Some(f64::MAX);
    }
    let scaled = build_and_attribute_cb_index(
        &inputs,
        CbIndexWeightingScheme::EqualWeight,
        0.6,
        true,
        100.,
    )
    .unwrap();
    close(
        scaled.current_index_level,
        (110. + 9500. / 103. + 102.) / 3.,
    );
}

#[test]
fn incomplete_and_zero_opening_books_are_ambiguous() {
    let mut inputs = [quote(0, 1., 1., 110.), quote(1, 1., 1., 90.)];
    for previous in [[Some(0.5), None], [Some(0.), Some(0.)]] {
        for (x, w) in inputs.iter_mut().zip(previous) {
            x.previous_weight = w;
        }
        assert!(matches!(
            build_and_attribute_cb_index(
                &inputs,
                CbIndexWeightingScheme::EqualWeight,
                1.,
                false,
                100.
            ),
            Err(ccb::errors::CcbError::InvalidRequest(_))
        ));
    }
}

#[test]
fn capped_redistribution_preserves_ratios_after_the_largest_name_is_removed() {
    for amounts in [
        [1e40, 2., 1.],
        [1e308, 2e-320, 1e-320],
        [1e308, 2e307, 1e307],
    ] {
        let inputs = (0..3)
            .map(|i| quote(i, amounts[i], amounts[i], 100.))
            .collect::<Vec<_>>();
        let x = build_and_attribute_cb_index(
            &inputs,
            CbIndexWeightingScheme::OutstandingMarketValue,
            0.5,
            false,
            100.,
        )
        .unwrap();
        for (row, w) in x.constituents.iter().zip([0.5, 1. / 3., 1. / 6.]) {
            close(row.capped_weight, w);
            assert!(row.capped_weight <= 0.5);
        }
        close(x.one_way_turnover, 0.);
    }
}

#[test]
fn cash_is_preserved_when_dirty_price_rounds_away_the_return() {
    let mut x = quote(0, 1., 1., 100.);
    x.coupon_paid_per_100 = 1e-20;
    let price = |x: CbIndexConstituentSpec| {
        build_and_attribute_cb_index(&[x], CbIndexWeightingScheme::EqualWeight, 1., false, 1e300)
            .unwrap()
    };
    let r = price(x.clone());
    close(r.index_total_return, 1e-22);
    close(r.index_valuation_premium_return, 0.);
    x.previous_clean_price = 1e200;
    x.current_clean_price = 1e-200;
    x.coupon_paid_per_100 = 0.;
    close(price(x).current_index_level, 1e-100);
}

#[test]
fn volatility_harvest_matches_pairwise_relative_variance_at_each_horizon() {
    let mut spec = CbPortfolioRebalanceHarvestSpec {
        constituents: [0.1, 0.3]
            .map(|s| CbPortfolioRebalanceConstituentRow {
                outstanding_par_amount_million_cny: 1.,
                current_weight: 0.5,
                period_return: 0.,
                annualized_volatility: s,
            })
            .to_vec(),
        average_pairwise_correlation: 0.5,
        rebalance_horizon_years: 1.,
        one_way_transaction_cost_bps: 0.,
    };
    for horizon in [0.25, 1., 3.] {
        spec.rebalance_horizon_years = horizon;
        let x = evaluate_cb_equal_vs_cap_weight_rebalance_and_volatility_harvest(&spec).unwrap();
        close(
            x.theoretical_volatility_harvest_bonus,
            0.5 * 0.25 * (0.01 + 0.09 - 0.03) * horizon,
        );
    }
    for x in &mut spec.constituents {
        x.outstanding_par_amount_million_cny = f64::MAX;
    }
    close(
        evaluate_cb_equal_vs_cap_weight_rebalance_and_volatility_harvest(&spec)
            .unwrap()
            .cap_weight_herfindahl_concentration_index,
        0.5,
    );
    spec.constituents = vec![
        CbPortfolioRebalanceConstituentRow {
            outstanding_par_amount_million_cny: 1.,
            current_weight: 0.25,
            period_return: 0.,
            annualized_volatility: 0.2
        };
        4
    ];
    spec.average_pairwise_correlation = -1. / 3.;
    close(
        evaluate_cb_equal_vs_cap_weight_rebalance_and_volatility_harvest(&spec)
            .unwrap()
            .theoretical_volatility_harvest_bonus,
        0.5 * 0.04 * 3.,
    );
    spec.average_pairwise_correlation = -0.4;
    assert!(evaluate_cb_equal_vs_cap_weight_rebalance_and_volatility_harvest(&spec).is_err());
}

#[test]
fn index_flow_ratios_keep_currency_amounts_in_original_units() {
    let mut s = CbIndexConstituentRebalanceFlowSpec {
        is_addition_event: true,
        bond_outstanding_par_million_yuan: 1e308,
        total_index_universe_par_million_yuan: 1.5e308,
        bond_dirty_price_per_100: 100.,
        index_weighted_average_dirty_price_per_100: 100.,
        total_passive_etf_aum_million_yuan: 1.2e308,
        active_benchmark_hugger_aum_million_yuan: 1.2e308,
        rebalance_execution_window_days: 10,
        bond_average_daily_turnover_million_yuan: 1.2e307,
        temporary_impact_bps_per_adv: 25.,
    };
    let v = evaluate_cb_index_constituent_rebalance_flow(&s).unwrap();
    close(v.constituent_market_value_weight, 2. / 3.);
    close(v.total_benchmark_rebalance_flow_million_yuan, 1.2e308);
    close(v.daily_rebalance_adv_multiple, 1.);
    close(v.expected_rebalance_price_pressure_bps, 25.);
    s.bond_outstanding_par_million_yuan = 1e-250;
    s.total_index_universe_par_million_yuan = 1e100;
    s.total_passive_etf_aum_million_yuan = 1e200;
    s.active_benchmark_hugger_aum_million_yuan = 0.;
    s.bond_average_daily_turnover_million_yuan = 1e-151;
    s.is_addition_event = false;
    let v = evaluate_cb_index_constituent_rebalance_flow(&s).unwrap();
    assert_eq!(v.constituent_market_value_weight, 0.);
    close(v.mandatory_passive_flow_million_yuan, -1e-150);
    close(v.daily_rebalance_adv_multiple, 1.);
    close(v.expected_rebalance_price_pressure_bps, -25.);
}

#[test]
fn the_same_security_cannot_avoid_its_cap_by_changing_whitespace() {
    let mut bonds = [quote(0, 1., 1., 100.), quote(1, 1., 1., 100.)];
    bonds[0].bond_id = " CB-1 ".into();
    bonds[1].bond_id = "CB-1".into();
    let value = |b: &[_]| {
        build_and_attribute_cb_index(b, CbIndexWeightingScheme::EqualWeight, 0.5, false, 100.)
    };
    assert!(matches!(
        value(&bonds),
        Err(ccb::errors::CcbError::InvalidRequest(_))
    ));
    bonds[1].bond_id = "CB-2".into();
    assert_eq!(value(&bonds).unwrap().constituents[0].bond_id, " CB-1 ");
}

#[test]
fn opposing_clean_and_accrued_moves_do_not_hide_small_income() {
    let mut x = quote(0, 1., 1., 101.);
    x.previous_accrued_interest = 1.;
    let price = |x: CbIndexConstituentSpec| {
        build_and_attribute_cb_index(&[x], CbIndexWeightingScheme::EqualWeight, 1., false, 100.)
            .unwrap()
    };
    for small in [1e-20, 1e-200] {
        x.current_clean_price = 101.;
        x.current_accrued_interest = 0.;
        x.coupon_paid_per_100 = small;
        close(price(x.clone()).index_total_return, small / 101.);
        x.current_clean_price = 100.;
        x.current_accrued_interest = small;
        x.coupon_paid_per_100 = 1.;
        let r = price(x.clone());
        close(r.index_total_return, small / 101.);
        close(r.index_coupon_and_accrual_return, small / 101.);
    }
}

#[test]
fn cent_priced_accrual_and_clean_quotes_can_offset_exactly() {
    let mut x = quote(0, 1., 1., 100.01);
    x.previous_accrued_interest = 0.01;
    let r =
        build_and_attribute_cb_index(&[x], CbIndexWeightingScheme::EqualWeight, 1., false, 100.)
            .unwrap();
    assert_eq!(r.index_total_return, 0.);
}

#[test]
fn five_percent_share_adjustment_is_inclusive_in_quoted_units() {
    let mut s = CbConversionEquityIndexFreeFloatJumpSpec {
        pre_conversion_total_shares_million: 1001.,
        pre_conversion_free_float_shares_million: 300.,
        converted_cb_par_million_yuan: 1001.,
        conversion_price_yuan: 20.,
        insider_converted_share_fraction: 0.,
        current_stock_price_yuan: 25.,
        tracking_equity_etf_total_aum_million_yuan: 100_000.,
        index_total_free_float_mcap_million_yuan: 1e6,
        stock_average_daily_turnover_million_yuan: 50.,
    };
    for par in [1001., 1_000.999_999, 1_001.000_001] {
        s.converted_cb_par_million_yuan = par;
        let r = evaluate_cb_conversion_equity_index_free_float_jump(&s).unwrap();
        assert_eq!(r.triggers_csi_5pct_adhoc_adjustment, par >= 1001.);
        if par == 1001. {
            assert_eq!(r.total_share_expansion_ratio, 0.05);
        }
    }
}
