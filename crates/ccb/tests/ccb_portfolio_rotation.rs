use ccb::*;

#[test]
fn positive_sector_moves_include_compression_down_to_the_smallest_return() {
    for momentum in [0.2, 1e-6, 1e-200, f64::from_bits(1), 0., -1e-8] {
        let r = evaluate_cb_sector_momentum_rotation_and_pass_through_efficiency(
            &CbSectorMomentumRotationSpec {
                sector_equity_momentum_20d_return: momentum,
                sector_cb_average_price_yuan: 130.,
                sector_cb_average_conversion_premium_rate: 0.1,
                sector_cb_average_effective_delta: 0.6,
                sector_cb_average_bond_floor_yuan: 90.,
                historical_premium_compression_per_ten_pct_stock_gain: 0.02,
                sector_equity_20d_volatility: 0.3,
            },
        )
        .unwrap();
        let pass = if momentum > 0. { 0.4 } else { 0.6 };
        assert!((r.effective_equity_pass_through_efficiency - pass).abs() < 1e-14);
        assert!(
            (r.net_expected_sector_cb_return - momentum * pass).abs()
                <= 1e-14 * momentum.abs() + f64::from_bits(1)
        );
    }
}

#[test]
fn market_regression_scales_dispersion_without_changing_the_signal() {
    // y = 0.25 + 1e-162 * (100 / parity - 1).
    let mut spec = CbMarketValuationBarometerSpec {
        cross_section: [1e-160, 2e-160, 4e-160]
            .into_iter()
            .zip([1.25, 0.75, 0.5])
            .map(|(p, y)| CbCrossSectionParityPremiumPoint {
                parity_100: p,
                clean_price_100: p * (1. + y),
                pure_bond_floor_100: p,
            })
            .collect(),
        historical_par_100_premium_min: 0.,
        historical_par_100_premium_max: 0.5,
        cgb_10y_yield: 0.02,
        median_cb_ytm: 0.04,
    };
    let r = evaluate_cb_market_valuation_thermometer_and_timing(&spec).unwrap();
    assert!((r.par_100_standardized_premium_rate - 0.25).abs() < 1e-14);
    assert!((r.cross_sectional_parity_slope_beta / 1e-162 - 1.).abs() < 1e-14);
    assert!((r.composite_valuation_temperature_score - 27.5).abs() < 1e-12);
    spec.cross_section = vec![spec.cross_section[0]; 7];
    assert!(evaluate_cb_market_valuation_thermometer_and_timing(&spec).is_err());
    spec.cross_section[1].parity_100 = 100.000001;
    for x in &mut spec.cross_section {
        x.parity_100 = x.parity_100.max(100.);
    }
    assert!(evaluate_cb_market_valuation_thermometer_and_timing(&spec).is_err());
}

#[test]
fn lifecycle_score_ranges_can_exceed_binary64_without_losing_ties() {
    let inputs = ["B", "A", "C"]
        .into_iter()
        .map(|name| CbRotationCandidateSpec {
            bond_code: name.into(),
            bond_clean_price: 100.,
            conversion_parity: 100.,
            ytm_annualized: if name == "C" { -0.01 } else { 0.01 },
            equity_delta: 0.4,
            soft_call_accumulated_days: 0,
            remaining_par_cny: 1e6,
            current_portfolio_weight: 0.,
        })
        .collect::<Vec<_>>();
    let cfg = CbDynamicRotationConfig {
        double_low_threshold: 120.,
        double_low_max_price: 110.,
        defensive_ytm_floor: 0.,
        balanced_max_premium_rate: 0.1,
        momentum_min_parity: 120.,
        momentum_max_premium_rate: 0.2,
        call_risk_price_ceiling: 140.,
        max_selected_bonds: 3,
        one_way_transaction_cost_bps: 10.,
        defensive_regime_weight: 1e308,
        double_low_regime_weight: 0.,
        momentum_regime_weight: 0.,
    };
    let r = evaluate_cb_lifecycle_quadrant_rotation(&inputs, &cfg).unwrap();
    assert_eq!(r.allocations[0].bond_code, "A");
    assert_eq!(r.allocations[1].bond_code, "B");
    assert_eq!(r.allocations[0].target_weight, 0.5);
    // Each leader's translated score is 2.5e308 + 1. The laggard gets 1.
    assert!((r.allocations[2].target_weight - 2e-309).abs() <= f64::from_bits(1));
}

#[test]
fn context_proxies_require_live_principal_and_unexpired_terms() {
    let date = Date::from_ymd(2024, 1, 3).unwrap();
    let calendar = ChinaExchangeCalendar::for_horizon(
        Venue::Sse,
        2024,
        2031,
        CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year: 2031 },
    )
    .unwrap();
    let terms = ConvertibleBondSpec::chinese_standard_6y(ChineseStandard6YParams {
        id: "110001".into(),
        venue: Venue::Sse,
        issue_date: Date::from_ymd(2024, 1, 2).unwrap(),
        listing_date: date,
        initial_conversion_price: 10.,
        step_up_rates: [0.01; 6],
        maturity_redemption_pct: 110.,
        final_coupon_included_in_redemption: false,
        soft_call_threshold: 1.3,
        soft_call_notice_days: 15,
        conditional_put_threshold: 0.7,
        conditional_put_price: 103.,
        downward_reset_threshold: 0.85,
        downward_reset_floor: 8.,
    })
    .unwrap();
    let bond = resolve_contract(terms.validate().unwrap(), &calendar, date, None).unwrap();
    let market = ConvertibleMarketSnapshot::try_new(
        date,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: date,
            times: vec![1., 6.],
            discounts: vec![0.98, 0.9],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: date,
            spot: 10.,
            flat_volatility: 0.2,
            min_time: 0.,
            max_time: 8.,
        }),
        10.,
        vec![],
        None,
        None,
    )
    .unwrap();
    let check = |contract: &ResolvedConvertibleBond, live| {
        let ctx = CbAnalyticsContext {
            contract,
            market: &market,
            valuation_report: None,
            market_dirty_price_per_100: Some(110.),
        };
        let capital = CbRegulatoryCapitalAndRarocSpec::try_from_context(
            &ctx, 0.06, 0.02, 0.3, false, 0., 1., 0.12, 0.08,
        );
        let bands = CbThreeLineDuplexPositionMachineSpec::try_from_context(&ctx, 105., 150., 1.2);
        if live {
            assert!((capital.unwrap().allocation_market_value_million_yuan - 110.).abs() < 1e-12);
            assert!(bands.is_ok());
        } else {
            assert!(matches!(
                capital,
                Err(errors::CcbError::InvalidMarketData(_))
            ));
            assert!(matches!(bands, Err(errors::CcbError::InvalidMarketData(_))));
        }
    };
    check(&bond, true);
    for par in [0., -1., f64::INFINITY, f64::NAN] {
        let mut stale = bond.clone();
        stale.state.outstanding_principal = par;
        check(&stale, false);
    }
    let mut expired = bond;
    expired.valuation_date = Date::from_ymd(2030, 1, 3).unwrap();
    check(&expired, false);
}
