mod common;

use common::{default_convertible_market as market, default_convertible_trade as trade};
use ql_portfolio::{MarketSnapshot, PortfolioDag, PortfolioError, PortfolioTrade};

#[test]
fn strict_convertible_api_rejects_bad_terms_without_poisoning_cached_values() {
    let market = market();
    let valid = trade(6);
    let mut dag = PortfolioDag::new();
    let original = dag
        .try_evaluate_portfolio_typed(std::slice::from_ref(&valid), &market)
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
            dag.try_evaluate_portfolio_typed(std::slice::from_ref(&valid), &invalid)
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
fn notice_lattice_checks_stock_before_scaling_by_conversion_ratio() {
    let mut m = market();
    m.eq_spot = 1e308;
    let mut t = trade(6);
    if let PortfolioTrade::ConvertibleBond {
        conversion_ratio, ..
    } = &mut t
    {
        *conversion_ratio = 1e-300;
    }
    assert!(matches!(
        PortfolioDag::new().try_evaluate_portfolio_typed(&[t], &m),
        Err(PortfolioError::InvalidConvertibleInput(_))
    ));
}

#[test]
fn near_deterministic_notice_lattice_uses_the_same_crr_probabilities_as_the_pricer() {
    let mut m = market();
    m.ois_quotes = [0.; 3];
    m.fwd_quotes = [0.; 3];
    m.eq_spot = 50.;
    let price = |m: &MarketSnapshot| {
        PortfolioDag::new()
            .try_evaluate_portfolio_typed(&[trade(6)], m)
            .unwrap()
            .total_npv
    };
    m.eq_vol = 0.;
    let reference = price(&m);
    m.eq_vol = 1e-18;
    assert!((price(&m) - reference).abs() < 1e-8);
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

mod frontier_fixture {
    use ccb::*;
    pub(super) fn d(month: u8, day: u8) -> Date {
        Date::from_ymd(2024, month, day).unwrap()
    }

    pub(super) fn spec(face: f64) -> ConvertibleBondSpec {
        ConvertibleBondSpec {
            schema_version: CbSchemaVersion::default(),
            id: InstrumentId::new(format!("frontier-{face}")).unwrap(),
            venue: Venue::Sse,
            currency: Currency::Cny,
            instrument_class: InstrumentClass::PublicOffering,
            credit_support: CreditSupport::default(),
            transfer_restrictions: Default::default(),
            conversion_settlement: ConversionSettlementTerms::default(),
            face_per_unit: face,
            issue_date: d(1, 2),
            accrual_start_date: None,
            listing_date: d(1, 3),
            maturity_date: d(4, 3),
            coupons: vec![],
            conversion: ConversionTerms {
                exchangeable_dividend_rule: Default::default(),
                window_start: d(1, 3),
                window_end: d(4, 3),
                initial_ratio: face / 10.0,
                initial_price: 10.0,
                minimum_units: 1.0,
                fractional_cash_in_lieu: true,
                settlement_lag_days: 0,
                accrued_interest: false,
                mandatory_conversion_date: None,
                suspension_windows: vec![],
            },
            issuer_calls: vec![],
            holder_puts: vec![],
            resets: vec![],
            make_whole: None,
            corporate_actions: vec![],
            default_terms: DefaultTerms::default(),
            maturity_redemption_pct: 106.0,
            final_coupon_included_in_redemption: false,
        }
    }

    pub(super) fn resolve(s: ConvertibleBondSpec) -> ResolvedConvertibleBond {
        resolve_contract(
            s.validate().unwrap(),
            &ChinaExchangeCalendar::sse_2024().unwrap(),
            d(1, 3),
            None,
        )
        .unwrap()
    }

    pub(super) fn market(
        spot: f64,
        vol: f64,
        r: f64,
        q: f64,
        hazard: f64,
    ) -> ConvertibleMarketSnapshot {
        ConvertibleMarketSnapshot::try_new(
            d(1, 3),
            Venue::Sse,
            Currency::Cny,
            DiscountCurveSnapshot {
                reference_date: d(1, 3),
                times: vec![0.25, 1.0, 2.0],
                discounts: vec![(-r * 0.25).exp(), (-r).exp(), (-2.0 * r).exp()],
                extrapolation: CurveExtrapolation::FlatForward,
            },
            Some(CreditCurveSnapshot {
                reference_date: d(1, 3),
                pillar_times: vec![1.0, 2.0],
                hazard_rates: vec![hazard, hazard],
                recovery_rate: 0.4,
                extrapolation: CurveExtrapolation::FlatForward,
            }),
            Some(EquityVolSnapshot {
                valuation_date: d(1, 3),
                spot,
                flat_volatility: vol,
                min_time: 0.0,
                max_time: 2.0,
            }),
            spot,
            vec![],
            Some(CurveSnapshot {
                times: vec![1.0],
                values: vec![q],
                extrapolation: CurveExtrapolation::FlatForward,
            }),
            None,
        )
        .unwrap()
    }
}

fn cb_request() -> ccb::CbPricingRequest {
    ccb::CbPricingRequest {
        model: ccb::CbModel::TfLattice(ccb::TfLatticeConfig {
            include_convergence: false,
            future_trigger_mode: ccb::FutureTriggerMode::FrozenTriggerStatus,
            steps_per_year: 80,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn zero_net_face_book_retains_cash_pv_and_gross_normalization() {
    use ql_portfolio::{ResolvedConvertiblePosition as P, evaluate_resolved_convertible_book};
    let a = frontier_fixture::resolve(frontier_fixture::spec(100.0));
    let b = frontier_fixture::resolve(frontier_fixture::spec(250.0));
    let ma = frontier_fixture::market(15.0, 0.0, 0.0, 0.0, 0.0);
    let mb = frontier_fixture::market(1.0, 0.0, 0.0, 0.0, 0.0);
    let book = evaluate_resolved_convertible_book(&[
        P::new(&a, &ma, cb_request(), 100.0),
        P::new(&b, &mb, cb_request(), -100.0),
    ])
    .unwrap();
    assert_eq!(book.net_face_notional, 0.0);
    assert_eq!(book.signed_face_notional, book.net_face_notional);
    assert_eq!(book.gross_face_notional, 200.0);
    assert!(book.total_cash_pv > 40.0);
    assert_eq!(book.per_100(book.total_cash_pv), book.total_cash_pv / 2.0);
    assert_eq!(book.cash_pv, book.total_cash_pv);
}

#[test]
fn governance_frontier_prices_live_and_historical_repayments_on_election_principal() {
    use frontier_fixture::{d, market, spec};
    use ql_portfolio::*;
    let m = market(14., 0., 0., 0., 0.);
    let config = ccb::CbGovernanceGameConfig {
        allow_discretionary_reset: false,
        allow_call_waiver: false,
        ..Default::default()
    };
    // At zero carry each day earns 1 on full face. Historical cash has already settled.
    for (repay, exercise, expected) in [(5, 3, 141.), (5, 8, 123.), (2, 8, 73.)] {
        let mut s = spec(100.);
        s.maturity_date = d(1, 10);
        s.conversion.window_start = d(1, exercise);
        s.conversion.window_end = d(1, exercise);
        s.conversion.accrued_interest = true;
        s.coupons.push(ccb::CouponPeriod {
            start_date: s.issue_date,
            end_date: s.maturity_date,
            payment_date: s.maturity_date,
            kind: ccb::CouponKind::Fixed { rate: 3.65 },
            day_count: ccb::DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        });
        s.corporate_actions
            .push(ccb::CorporateAction::PartialRedemption {
                effective_date: d(1, repay),
                fraction: 0.5,
                source_id: "half".into(),
            });
        let history = ccb::CbHistoricalState {
            closes: &[],
            corporate_actions: &s.corporate_actions,
            observed_at: ccb::Timestamp("2024-01-03T15:00:00+08:00".into()),
            missing_observation_policy: ccb::MissingObservationPolicy::Skip,
        };
        let c = ccb::resolve_contract(
            s.clone().validate().unwrap(),
            &ccb::ChinaExchangeCalendar::sse_2024().unwrap(),
            m.valuation_date,
            (repay < 3).then_some(&history),
        )
        .unwrap();
        let result = evaluate_resolved_convertible_book_with_frontier(
            &[ResolvedConvertiblePosition::new(&c, &m, cb_request(), 200.)],
            &[Some(ConvertiblePositionFrontierSpec::GovernanceGame(
                &config,
            ))],
            None,
        )
        .unwrap();
        let frontier = result.frontier[0].as_ref().unwrap();
        let comparison = frontier
            .comparison
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", frontier.report));
        for value in [
            comparison.feature_unit_cash,
            comparison.baseline_unit_cash,
            comparison.canonical_unit_cash,
        ] {
            assert!(
                (value - expected).abs() < 1e-9,
                "{repay}, {exercise}, {value}"
            );
        }
    }
}

#[test]
fn frontier_preserves_typed_matched_baselines_face_scaling_and_signed_basis() {
    use ql_portfolio::*;
    let small = frontier_fixture::resolve(frontier_fixture::spec(100.0));
    let large = frontier_fixture::resolve(frontier_fixture::spec(250.0));
    let market = frontier_fixture::market(12.0, 0.3, 0.02, 0.01, 0.02);
    let dilution = ccb::DilutionSmallBalanceConfig {
        balance_buckets: 3,
        tree_steps: 8,
        small_balance_threshold: 0.0,
        attrition_intensity: 0.0,
        ..Default::default()
    };
    let limits = ccb::PriceLimitCbConfig {
        spot_nodes: 41,
        quadrature_nodes: 7,
        board_limit: ccb::BoardPriceLimit::StarChiNext20Pct,
        ..Default::default()
    };
    let bps = ccb::BpsResetTrapConfig {
        spot_nodes: 41,
        steps_per_year: 20,
        ..Default::default()
    };
    let governance = ccb::CbGovernanceGameConfig {
        allow_discretionary_reset: false,
        allow_call_waiver: false,
        ..Default::default()
    };
    for spec in [
        ConvertiblePositionFrontierSpec::DilutionSmallBalance(&dilution),
        ConvertiblePositionFrontierSpec::DailyPriceLimits(&limits),
        ConvertiblePositionFrontierSpec::BpsResetTrap(&bps),
        ConvertiblePositionFrontierSpec::GovernanceGame(&governance),
    ] {
        let positions = [
            ResolvedConvertiblePosition::new(&small, &market, cb_request(), 200.0),
            ResolvedConvertiblePosition::new(&large, &market, cb_request(), -200.0),
        ];
        let result =
            evaluate_resolved_convertible_book_with_frontier(&positions, &[Some(spec); 2], None)
                .unwrap();
        let a = result.frontier[0].as_ref().unwrap();
        let b = result.frontier[1].as_ref().unwrap();
        assert!(a.report.is_ok(), "{:?}", a.report);
        assert!(b.report.is_ok(), "{:?}", b.report);
        let ca = a.comparison.as_ref().unwrap();
        let cb = b.comparison.as_ref().unwrap();
        assert!((ca.feature_unit_cash / 100.0 - cb.feature_unit_cash / 250.0).abs() < 1e-9);
        assert!((ca.signed_cash_basis + cb.signed_cash_basis).abs() < 1e-8);
        assert_eq!(
            ca.signed_cash_basis,
            2.0 * (ca.feature_unit_cash - ca.baseline_unit_cash)
        );
        assert_eq!(
            ca.canonical_unit_cash,
            result.book.positions[0].report.model_price
        );
        match a.report.as_ref().unwrap() {
            ConvertibleFrontierReport::ExchangeablePledge(_)
            | ConvertibleFrontierReport::RedemptionNoticeWindow(_)
            | ConvertibleFrontierReport::EndogenousBpsReset(_) => unreachable!("tested separately"),
            ConvertibleFrontierReport::DilutionSmallBalance { result, .. } => {
                assert_eq!(ca.feature_unit_cash, result.diluted_cb_price);
                assert_eq!(ca.baseline_unit_cash, result.undiluted_cb_price);
                // No historical dilution, attrition, or small-balance call.
                assert_eq!(result.dilution_haircut, 0.0);
                assert_eq!(result.small_balance_call_haircut, 0.0);
            }
            ConvertibleFrontierReport::DailyPriceLimits { config, result } => {
                assert_eq!(config.board_limit, ccb::BoardPriceLimit::StarChiNext20Pct);
                assert_eq!(ca.signed_cash_basis, 2.0 * result.price_limit_basis);
            }
            ConvertibleFrontierReport::BpsResetTrap { result, .. } => {
                assert_eq!(ca.feature_unit_cash, result.bps_constrained_price);
                assert_eq!(ca.signed_cash_basis, -2.0 * result.reset_trap_value_loss);
                assert_eq!(result.bps_constrained_price, result.no_reset_price);
            }
            ConvertibleFrontierReport::GovernanceGame {
                result, reference, ..
            } => {
                assert_eq!(
                    a.state_mode,
                    ConvertibleFrontierStateMode::ExactGovernanceState
                );
                assert_eq!(
                    result.holder_cb_value,
                    reference.as_ref().unwrap().total_price
                );
            }
        }
    }
}

#[test]
fn frontier_count_closure_and_unsupported_notice_are_not_hidden() {
    use ql_portfolio::*;
    let mut spec = frontier_fixture::spec(100.0);
    spec.issuer_calls.push(ccb::IssuerCallWindow {
        start_date: spec.conversion.window_start,
        end_date: spec.maturity_date,
        price: 100.0,
        notice_days: 0,
        hard_protection_until: None,
        clean_price: true,
        call_waivers: vec![],
        trigger: Some(ccb::TriggerRule {
            threshold: 1.3,
            required_days: 15,
            window_days: 30,
            ..Default::default()
        }),
    });
    let market = frontier_fixture::market(10.0, 0.3, 0.02, 0.0, 0.02);
    let config = ccb::PriceLimitCbConfig {
        spot_nodes: if cfg!(debug_assertions) { 11 } else { 21 },
        quadrature_nodes: if cfg!(debug_assertions) { 3 } else { 5 },
        ..Default::default()
    };
    for notice in [0, 2] {
        spec.issuer_calls[0].notice_days = notice;
        let contract = frontier_fixture::resolve(spec.clone());
        let mut request = cb_request();
        request.model = ccb::CbModel::Lsmc(ccb::LsmcConfig {
            num_paths: if cfg!(debug_assertions) { 32 } else { 128 },
            steps_per_year: if cfg!(debug_assertions) { 20 } else { 80 },
            enable_extended_clauses: true,
            ..Default::default()
        });
        let result = evaluate_resolved_convertible_book_with_frontier(
            &[ResolvedConvertiblePosition::new(
                &contract, &market, request, 100.0,
            )],
            &[Some(ConvertiblePositionFrontierSpec::DailyPriceLimits(
                &config,
            ))],
            None,
        )
        .unwrap();
        let frontier = result.frontier[0].as_ref().unwrap();
        assert_eq!(
            frontier.state_mode,
            ConvertibleFrontierStateMode::ExchangeableCountClosure
        );
        if notice == 0 {
            assert!(frontier.report.is_ok(), "{:?}", frontier.report);
        } else {
            assert!(frontier.report.is_err());
            assert!(frontier.comparison.is_none());
        }
    }
}

fn panel_quote(target: f64, convention: ccb::QuoteConvention) -> ccb::CalibrationQuote {
    ccb::CalibrationQuote {
        target,
        convention,
        bid: None,
        ask: None,
        weight: 1.0,
        stale: false,
        limit_hit: false,
    }
}

#[test]
fn panel_fit_reprices_book_and_native_quote_risk_matches_bump_and_refit() {
    use ql_portfolio::*;
    let a = frontier_fixture::resolve(frontier_fixture::spec(100.0));
    let b = frontier_fixture::resolve(frontier_fixture::spec(250.0));
    let ma = frontier_fixture::market(9.0, 0.3, 0.02, 0.0, 0.03);
    let mb = frontier_fixture::market(10.5, 0.3, 0.02, 0.0, 0.03);
    let positions = [
        ResolvedConvertiblePosition::new(&a, &ma, cb_request(), 200.0),
        ResolvedConvertiblePosition::new(&b, &mb, cb_request(), -100.0),
    ];
    let target_market = ccb::apply_oas_shift(&mb, 0.007, ccb::OasShiftMode::CreditOnly)
        .with_parallel_vol_shift(0.025)
        .unwrap();
    let price = ccb::try_price_cb(&b, &target_market, &cb_request())
        .unwrap()
        .model_price
        / 2.5;
    let rows = [
        ccb::CbPanelObservationRow {
            contract: &a,
            market: &ma,
            quote: panel_quote(0.007, ccb::QuoteConvention::Oas),
            quote_scale: 0.01,
        },
        ccb::CbPanelObservationRow {
            contract: &b,
            market: &mb,
            quote: panel_quote(price, ccb::QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        },
    ];
    let config = ccb::CbPanelCalibrationConfig {
        model: cb_request().model,
        tolerance: 1e-8,
        ..Default::default()
    };
    let evaluate = |rows: &[ccb::CbPanelObservationRow<'_>],
                    config: &ccb::CbPanelCalibrationConfig| {
        evaluate_resolved_convertible_book_with_frontier(
            &positions,
            &[],
            Some(ConvertiblePanelCalibrationSpec { rows, config }),
        )
        .unwrap()
    };
    let result = evaluate(&rows, &config);
    let fit = result.calibration.as_ref().unwrap();
    assert!(fit.report.converged, "{:?}", fit.report);
    assert_eq!(fit.report.data_jacobian_rank, 2);
    assert!((fit.report.oas_shift - 0.007).abs() < 1e-7);
    assert!((fit.report.volatility_shift - 0.025).abs() < 1e-6);
    let shifted: Vec<_> = positions
        .iter()
        .map(|p| {
            ccb::apply_oas_shift(
                p.market,
                fit.report.oas_shift,
                ccb::OasShiftMode::CreditOnly,
            )
            .with_parallel_vol_shift(fit.report.volatility_shift)
            .unwrap()
        })
        .collect();
    let direct = evaluate_resolved_convertible_book(
        &positions
            .iter()
            .zip(&shifted)
            .map(|(p, m)| ResolvedConvertiblePosition { market: m, ..*p })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(result.book, direct);
    let risks = fit.native_quote_cash_sensitivities.as_ref().unwrap();
    for (i, bump) in [1e-5, 1e-3].into_iter().enumerate() {
        let mut up = rows;
        let mut down = rows;
        up[i].quote.target += bump;
        down[i].quote.target -= bump;
        let fd = (evaluate(&up, &config).book.total_cash_pv
            - evaluate(&down, &config).book.total_cash_pv)
            / (2.0 * bump);
        assert!(
            (risks[i] - fd).abs() < 0.03 * fd.abs().max(1.0),
            "{} vs {fd}",
            risks[i]
        );
    }
    let reverse = evaluate(&[rows[1], rows[0]], &config);
    assert_eq!(reverse.book, result.book);
    assert_eq!(
        reverse.calibration.as_ref().unwrap().row_ids,
        [b.spec.spec.id.clone(), a.spec.spec.id.clone()]
    );
    let incomplete = evaluate(
        &rows,
        &ccb::CbPanelCalibrationConfig {
            max_iterations: 1,
            tolerance: 1e-14,
            ..config
        },
    );
    assert!(!incomplete.calibration.as_ref().unwrap().report.converged);
    assert!(
        incomplete
            .calibration
            .as_ref()
            .unwrap()
            .native_quote_cash_sensitivities
            .is_none()
    );
}

#[test]
fn indexed_dag_preserves_first_duplicate_and_caller_order() {
    let mut dag = PortfolioDag::new();
    let error = dag
        .try_evaluate_portfolio_typed(&[trade(9), trade(2), trade(9), trade(2)], &market())
        .unwrap_err();
    assert_eq!(error, PortfolioError::DuplicateTradeId(9));
    let trades = [trade(9), trade(2), trade(7)];
    let result = dag
        .try_evaluate_portfolio_typed(&trades, &market())
        .unwrap();
    let reversed = dag
        .try_evaluate_portfolio_typed(
            &[trades[2].clone(), trades[0].clone(), trades[1].clone()],
            &market(),
        )
        .unwrap();
    assert_eq!(reversed.trade_recomputes, 0);
    assert_eq!(result.total_npv, reversed.total_npv);
}

#[test]
fn frontier_small_balance_threshold_is_strict_and_daily_law_is_explicit() {
    use ql_portfolio::*;
    let mut spec = frontier_fixture::spec(100.0);
    spec.issuer_calls.push(ccb::IssuerCallWindow {
        start_date: frontier_fixture::d(1, 3),
        end_date: frontier_fixture::d(1, 3),
        price: 100.0,
        notice_days: 0,
        hard_protection_until: None,
        clean_price: true,
        call_waivers: vec![],
        trigger: Some(ccb::TriggerRule {
            threshold: 1.3,
            ..Default::default()
        }),
    });
    let contract = frontier_fixture::resolve(spec);
    let market = frontier_fixture::market(12.0, 0.9, 0.02, 0.0, 0.0);
    let positions = [ResolvedConvertiblePosition::new(
        &contract,
        &market,
        cb_request(),
        -200.0,
    )];
    for remaining in [30_000_000.0_f64, 30_000_000.0_f64.next_down()] {
        let cfg = ccb::DilutionSmallBalanceConfig {
            existing_shares: 1e26,
            current_remaining_notional: remaining,
            small_balance_threshold: 30_000_000.0,
            attrition_intensity: 0.0,
            balance_buckets: 3,
            tree_steps: 8,
            ..Default::default()
        };
        let output = evaluate_resolved_convertible_book_with_frontier(
            &positions,
            &[Some(ConvertiblePositionFrontierSpec::DilutionSmallBalance(
                &cfg,
            ))],
            None,
        )
        .unwrap();
        let frontier = output.frontier[0].as_ref().unwrap();
        let ConvertibleFrontierReport::DilutionSmallBalance { result, .. } =
            frontier.report.as_ref().unwrap()
        else {
            unreachable!()
        };
        assert_eq!(
            result.small_balance_already_active,
            remaining < cfg.small_balance_threshold
        );
        assert!(
            (frontier.comparison.as_ref().unwrap().signed_cash_basis
                - 2.0 * (result.dilution_haircut + result.small_balance_call_haircut))
                .abs()
                < 1e-10
        );
    }
    let mut masses = Vec::new();
    for board_limit in [
        ccb::BoardPriceLimit::MainBoard10Pct,
        ccb::BoardPriceLimit::StarChiNext20Pct,
    ] {
        let cfg = ccb::PriceLimitCbConfig {
            board_limit,
            spot_nodes: if cfg!(debug_assertions) { 17 } else { 41 },
            quadrature_nodes: if cfg!(debug_assertions) { 4 } else { 7 },
            ..Default::default()
        };
        let output = evaluate_resolved_convertible_book_with_frontier(
            &positions,
            &[Some(ConvertiblePositionFrontierSpec::DailyPriceLimits(
                &cfg,
            ))],
            None,
        )
        .unwrap();
        let frontier = output.frontier[0].as_ref().unwrap();
        let ConvertibleFrontierReport::DailyPriceLimits { config, result } =
            frontier.report.as_ref().unwrap()
        else {
            unreachable!()
        };
        assert_eq!(config.board_limit, board_limit);
        masses.push(result.daily_limit_up_prob);
    }
    assert!(masses[0] > masses[1]);
}

#[test]
fn panel_rank_bounds_and_nonconvergence_do_not_masquerade_as_usable_quote_risk() {
    use ql_portfolio::*;
    let contract = frontier_fixture::resolve(frontier_fixture::spec(100.0));
    let market = frontier_fixture::market(10.0, 0.3, 0.02, 0.0, 0.02);
    let positions = [ResolvedConvertiblePosition::new(
        &contract,
        &market,
        cb_request(),
        100.0,
    )];
    let mut rows = [ccb::CbPanelObservationRow {
        contract: &contract,
        market: &market,
        quote: panel_quote(0.0, ccb::QuoteConvention::Oas),
        quote_scale: 1.0,
    }; 2];
    let mut config = ccb::CbPanelCalibrationConfig {
        model: cb_request().model,
        ..Default::default()
    };
    assert!(
        evaluate_resolved_convertible_book_with_frontier(
            &positions,
            &[],
            Some(ConvertiblePanelCalibrationSpec {
                rows: &rows,
                config: &config
            })
        )
        .is_err()
    );
    config.prior_weight = 1.0;
    config.huber_delta = Some(1.0);
    let output = evaluate_resolved_convertible_book_with_frontier(
        &positions,
        &[],
        Some(ConvertiblePanelCalibrationSpec {
            rows: &rows,
            config: &config,
        }),
    )
    .unwrap();
    let fit = output.calibration.unwrap();
    assert_eq!(fit.report.data_jacobian_rank, 1);
    assert!(fit.report.converged);
    assert!(fit.native_quote_cash_sensitivities.is_some());
    // Calibration rows remain interior. A different live position can
    // still exhaust the permitted two-sided shift on the repriced book.
    for (vol, hazard) in [(0.3, 0.0), (0.0, 0.02)] {
        let boundary = frontier_fixture::market(10.0, vol, 0.02, 0.0, hazard);
        let held = ResolvedConvertiblePosition::new(&contract, &boundary, cb_request(), 100.0);
        let evaluate = |lots: &[f64]| {
            let mut book = positions.to_vec();
            book.extend(lots.iter().map(|&face| ResolvedConvertiblePosition {
                signed_face_notional: face,
                ..held
            }));
            evaluate_resolved_convertible_book_with_frontier(
                &book,
                &[],
                Some(ConvertiblePanelCalibrationSpec {
                    rows: &rows,
                    config: &config,
                }),
            )
            .unwrap()
        };
        let single = evaluate(&[100.0]);
        for lots in [
            &[100.0][..],
            &[100.0, -99.0],
            &[100., -100.0_f64.next_down()],
            &[1e50, 1., 1e-80, -1e50, -1.],
        ] {
            let constrained = evaluate(lots).calibration.unwrap();
            assert!(constrained.native_quote_cash_sensitivities.is_none());
            assert!(
                constrained
                    .quote_risk_status
                    .starts_with("constrained branch")
            );
        }
        for lots in [
            &[0.0][..],
            &[100.0, -100.0],
            &[50.0, 50.0, -100.0],
            &[37., 63., -100.],
            &[1e50, -1e50],
        ] {
            let neutral = evaluate(lots).calibration.unwrap();
            assert_eq!(neutral.quote_risk_status, fit.quote_risk_status);
            assert_eq!(
                neutral.native_quote_cash_sensitivities,
                fit.native_quote_cash_sensitivities
            );
        }
        let interior = evaluate(&[]).book;
        let hedged = evaluate(&[1e50, -1e50]).book;
        assert_eq!(hedged.total_cash_pv, interior.total_cash_pv);
        assert_eq!(hedged.total_cash_delta, interior.total_cash_delta);
        assert_eq!(
            hedged.total_parallel_hazard_01,
            interior.total_parallel_hazard_01
        );
        assert_eq!(hedged.net_face_notional, interior.net_face_notional);
        assert_eq!(single, evaluate(&[100.0]));
    }
    for row in &mut rows {
        row.quote.target = -0.1;
    }
    let output = evaluate_resolved_convertible_book_with_frontier(
        &positions,
        &[],
        Some(ConvertiblePanelCalibrationSpec {
            rows: &rows,
            config: &config,
        }),
    )
    .unwrap();
    let fit = output.calibration.unwrap();
    assert!(fit.report.converged);
    assert!(fit.quote_risk_status.starts_with("constrained branch"));
    assert!(fit.native_quote_cash_sensitivities.is_none());
}

#[test]
fn wave5_frontiers_keep_matched_baselines_signed_cash_and_unavailable_errors() {
    use ql_portfolio::*;
    let mut terms = frontier_fixture::spec(250.0);
    terms.maturity_date = frontier_fixture::d(1, 10);
    terms.conversion.window_end = terms.maturity_date;
    let cb = frontier_fixture::resolve(terms.clone());
    terms.instrument_class = ccb::InstrumentClass::Exchangeable;
    let eb = frontier_fixture::resolve(terms);
    let market = frontier_fixture::market(8.0, 0.15, 0.02, 0.01, 0.1);
    let pledge = ccb::EbPledgeLockupConfig {
        unrestricted_pledged_shares: 36.0,
        sponsor_free_cash: 25.0,
        lattice_steps: 4,
        ..Default::default()
    };
    let notice = ccb::RedemptionNoticeWindowConfig {
        notice_trade_sessions: 0,
        notice_conversion_sessions: 2,
        payment_settlement_sessions: 1,
        redemption_cash_override: Some(250.0),
        t1_delivery_lag_sessions: 1,
        conversion_supply_impact_bps: 100.0,
        ..Default::default()
    };
    let reset = ccb::EndogenousBpsResetConfig {
        initial_close_history: vec![8.0; 20],
        ..Default::default()
    };
    let mut request = cb_request();
    if let ccb::CbModel::TfLattice(ref mut cfg) = request.model {
        cfg.enable_extended_clauses = true;
    }
    for (contract, spec) in [
        (
            &eb,
            ConvertiblePositionFrontierSpec::ExchangeablePledge(&pledge),
        ),
        (
            &cb,
            ConvertiblePositionFrontierSpec::RedemptionNoticeWindow(&notice),
        ),
        (
            &cb,
            ConvertiblePositionFrontierSpec::EndogenousBpsReset(&reset),
        ),
    ] {
        let positions = [
            ResolvedConvertiblePosition::new(contract, &market, request, 500.0),
            ResolvedConvertiblePosition::new(contract, &market, request, -250.0),
        ];
        let result =
            evaluate_resolved_convertible_book_with_frontier(&positions, &[Some(spec); 2], None)
                .unwrap();
        let frontier = result.frontier[0].as_ref().unwrap();
        let comparison = frontier.comparison.as_ref().unwrap();
        let (feature, baseline) = match frontier.report.as_ref().unwrap() {
            ConvertibleFrontierReport::ExchangeablePledge(r) => {
                assert_eq!(
                    *r,
                    ccb::price_eb_with_pledge_and_lockup(contract, &market, &pledge).unwrap()
                );
                (r.pledge_protected_price, r.unsecured_eb_price)
            }
            ConvertibleFrontierReport::RedemptionNoticeWindow(r) => {
                let immediate = ccb::evaluate_cb_redemption_notice_window(
                    contract,
                    &market,
                    &ccb::RedemptionNoticeWindowConfig {
                        t1_delivery_lag_sessions: 0,
                        conversion_supply_impact_bps: 0.0,
                        ..notice.clone()
                    },
                )
                .unwrap();
                (
                    r.irrevocable_notice_price,
                    immediate.irrevocable_notice_price,
                )
            }
            ConvertibleFrontierReport::EndogenousBpsReset(r) => {
                assert_eq!(
                    *r,
                    ccb::evaluate_endogenous_bps_reset_equilibrium(contract, &market, &reset)
                        .unwrap()
                );
                (r.equilibrium_cb_price, r.no_reset_cb_price)
            }
            _ => panic!("wrong frontier report"),
        };
        assert_eq!(comparison.feature_price(), feature);
        assert!((comparison.matched_baseline_price() - baseline).abs() < 1e-12);
        assert_eq!(
            comparison.signed_cash_basis,
            2.0 * comparison.feature_uplift_per_unit()
        );
        assert_eq!(
            result.frontier[1]
                .as_ref()
                .unwrap()
                .comparison
                .as_ref()
                .unwrap()
                .signed_cash_basis,
            -comparison.feature_uplift_per_unit()
        );
        assert_eq!(
            comparison.canonical_unit_cash,
            result.book.positions[0].report.model_price
        );
    }
    let bad = evaluate_resolved_convertible_book_with_frontier(
        &[ResolvedConvertiblePosition::new(
            &cb, &market, request, 250.0,
        )],
        &[Some(ConvertiblePositionFrontierSpec::ExchangeablePledge(
            &pledge,
        ))],
        None,
    )
    .unwrap();
    assert!(bad.frontier[0].as_ref().unwrap().report.is_err());
    assert!(bad.frontier[0].as_ref().unwrap().comparison.is_none());
}

#[test]
fn netting_book_adapter_preserves_units_and_rejects_mismatched_rows() {
    use ql_portfolio::*;
    let mut spec = frontier_fixture::spec(250.0);
    spec.conversion.window_start = spec.maturity_date;
    let c = frontier_fixture::resolve(spec);
    let market = frontier_fixture::market(8.0, 0.0, 0.02, 0.0, 0.0);
    let cfg = ccb::LsmcConfig {
        num_paths: 256,
        steps_per_year: 12,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(
        &c,
        &market,
        &ccb::HwHazardCbModel {
            rate_volatility: 0.0,
            hazard_log_volatility: 0.0,
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    let times = [0.0, *p.times().last().unwrap()];
    let surface = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config: cfg,
            horizons: times
                .iter()
                .map(|&t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(market.spot.ln(), market.spot.ln()), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                })
                .collect(),
        },
    )
    .unwrap();
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![],
        equity_loadings: [("e".into(), vec![])].into(),
        issuer_loadings: [("i".into(), vec![])].into(),
        counterparty_loadings: vec![],
        counterparty_base_hazard: 0.0,
        counterparty_mean_reversion: 0.0,
        counterparty_log_volatility: 0.0,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.0,
        own_recovery: 0.4,
    };
    let xva = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "book",
            counterparty_id: "cp",
            own_entity_id: "own",
            currency: &ccb::Currency::Cny,
            vm_enabled: false,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 1.0,
            coverage_post: 1.0,
            margin_period_of_risk_steps: 0,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &factors,
        horizon_times: &times,
        exposure_horizon_count: 2,
        training_paths: 32,
        evaluation_paths: 2,
        seed: 1,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: cfg,
        domain_policy: HybridAscotDomainPolicy::Reject,
        funding_borrow_spread: 0.0,
        funding_lend_spread: 0.0,
        im_funding_spread: 0.0,
    };
    let position = ResolvedConvertiblePosition::new(&c, &market, Default::default(), -500.0);
    let trade = ConvertibleNettingSetTradeSpec {
        trade_id: "t",
        issuer_id: "i",
        equity_id: "e",
        signed_face_notional: -500.0,
        prepared: &p,
        surface: &surface,
        payoff: ConvertibleExposurePayoff::CbLinkedClaim,
    };
    let report =
        evaluate_convertible_book_netting_set_xva(&[position], std::slice::from_ref(&trade), &xva)
            .unwrap();
    let risk = NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::CounterpartyBaseHazard,
            NettingXvaRiskFactor::OwnHazardRate,
        ],
        scope: NettingXvaRiskScope::ConditionalUnitClaims,
        include_trade_marginals: true,
        include_removals: true,
    };
    let risk_report = evaluate_convertible_book_netting_set_xva_risk(
        &[position],
        std::slice::from_ref(&trade),
        &xva,
        &risk,
    )
    .unwrap();
    assert_eq!(risk_report.base, report);
    assert_eq!(risk_report.allocations[0].signed_face_notional, -500.0);
    assert!(
        risk_report
            .sensitivities
            .iter()
            .all(|s| s.standard_error.is_none())
    ); // one pair is not a variance sample
    assert!(risk_report.sensitivities[1].derivative.unwrap().dva > 0.0);
    assert!(
        evaluate_convertible_book_netting_set_xva_risk(
            &[],
            std::slice::from_ref(&trade),
            &xva,
            &risk
        )
        .is_err()
    );
    let wrong = ResolvedConvertiblePosition {
        signed_face_notional: 500.0,
        ..position
    };
    assert!(
        evaluate_convertible_book_netting_set_xva_risk(
            &[wrong],
            std::slice::from_ref(&trade),
            &xva,
            &risk
        )
        .is_err()
    );
    assert_eq!(report.net_face_notional, -500.0);
    assert_eq!(report.gross_face_notional, 500.0);
    assert!(report.expected_negative_exposure[0] > 0.0);
    assert!(matches!(
        evaluate_convertible_book_netting_set_xva(&[position], &[], &xva),
        Err(ConvertibleBookError::InvalidPosition { .. })
    ));
    let bad = ResolvedConvertiblePosition {
        signed_face_notional: 500.0,
        ..position
    };
    assert!(matches!(
        evaluate_convertible_book_netting_set_xva(&[bad], &[trade], &xva),
        Err(ConvertibleBookError::InvalidPosition { index: 0, .. })
    ));
}

#[test]
fn portfolio_dag_failed_eval_after_curve_change_is_fully_atomic() {
    let market_a = market();
    let valid_cb = trade(6);
    let mut dag = PortfolioDag::new();
    let base = dag
        .try_evaluate_portfolio_typed(std::slice::from_ref(&valid_cb), &market_a)
        .unwrap();
    assert_eq!(base.total_curve_recomputes, 1);

    let mut dag_before = PortfolioDag::new();
    dag_before
        .try_evaluate_portfolio_typed(std::slice::from_ref(&valid_cb), &market_a)
        .unwrap();
    assert!(dag == dag_before);

    // Shift curve quotes so curve calibration must recompute and succeed before
    // trade pricing fails.
    let mut market_b = market_a.clone();
    market_b.ois_quotes[0] += 0.0025;
    market_b.ois_quotes[1] += 0.0025;
    market_b.ois_quotes[2] += 0.0025;

    // 1. Failed trade valuation after curve recompute leaves PortfolioDag identical.
    let mut invalid_cb = valid_cb.clone();
    if let PortfolioTrade::ConvertibleBond {
        conversion_ratio, ..
    } = &mut invalid_cb
    {
        *conversion_ratio = 0.0;
    }
    assert!(matches!(
        dag.try_evaluate_portfolio_typed(&[invalid_cb], &market_b),
        Err(PortfolioError::InvalidConvertibleInput(_))
    ));
    assert!(dag == dag_before);
    assert_eq!(
        dag.total_curve_recomputes,
        dag_before.total_curve_recomputes
    );

    // 2. Failed aggregation overflow after curve recompute leaves PortfolioDag identical.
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
    assert!(matches!(
        dag.try_evaluate_portfolio_typed(&[huge_a.clone(), huge_b.clone()], &market_b),
        Err(PortfolioError::Numerical(_))
    ));
    assert!(dag == dag_before);

    // 3. Uncached failed evaluation after curve recompute also leaves PortfolioDag identical.
    assert!(matches!(
        dag.try_evaluate_portfolio_uncached_typed(&[huge_a, huge_b], &market_b),
        Err(PortfolioError::Numerical(_))
    ));
    assert!(dag == dag_before);

    // 4. Subsequent valid evaluation on market_b matches uncached valuation and
    // increments total_curve_recomputes by exactly 1.
    let after = dag
        .try_evaluate_portfolio_typed(std::slice::from_ref(&valid_cb), &market_b)
        .unwrap();
    let oracle = PortfolioDag::new()
        .try_evaluate_portfolio_uncached_typed(std::slice::from_ref(&valid_cb), &market_b)
        .unwrap();
    assert_eq!(after.curve_recomputes, 1);
    assert_eq!(
        after.total_curve_recomputes,
        dag_before.total_curve_recomputes + 1
    );
    assert_eq!(after.total_npv, oracle.total_npv);
    assert_eq!(after.total_eq_delta, oracle.total_eq_delta);
    assert_eq!(after.total_par_dv01, oracle.total_par_dv01);
}

#[test]
fn convertible_rejects_out_of_range_maturity_and_nonpositive_conversion_ratio() {
    let m = market();
    let valid = trade(6);
    let mut dag = PortfolioDag::new();
    dag.try_evaluate_portfolio_typed(std::slice::from_ref(&valid), &m)
        .unwrap();
    let mut dag_before = PortfolioDag::new();
    dag_before
        .try_evaluate_portfolio_typed(std::slice::from_ref(&valid), &m)
        .unwrap();

    for bad_idx in [3usize, 4, usize::MAX] {
        let mut invalid = valid.clone();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut invalid
        {
            *maturity_tenor_idx = bad_idx;
        }
        assert!(matches!(
            dag.try_evaluate_portfolio_typed(&[invalid], &m),
            Err(PortfolioError::InvalidConvertibleInput(_))
        ));
        assert!(dag == dag_before);
    }

    for bad_ratio in [
        0.0,
        -0.0,
        -1.0,
        -10.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let mut invalid = valid.clone();
        if let PortfolioTrade::ConvertibleBond {
            conversion_ratio, ..
        } = &mut invalid
        {
            *conversion_ratio = bad_ratio;
        }
        assert!(matches!(
            dag.try_evaluate_portfolio_typed(&[invalid], &m),
            Err(PortfolioError::InvalidConvertibleInput(_))
        ));
        assert!(dag == dag_before);
    }
}

#[test]
fn wide_crr_steps_retain_upside_and_cache_after_failed_revaluation() {
    let t = PortfolioTrade::ConvertibleBond {
        id: 7,
        notional: 100.0,
        maturity_tenor_idx: 0,
        conversion_ratio: 1.0,
        coupon_rate: 0.0,
        credit_spread: 0.0,
        call_price: None,
        put_price: None,
        steps: 1,
    };
    let trades = [t];
    let mut m = MarketSnapshot {
        eq_spot: 100.0,
        ois_quotes: [0.; 3],
        fwd_quotes: [0.; 3],
        ..market()
    };
    let mut dag = PortfolioDag::new();
    for vol in [0.2, 400.0, 355.0, 350.0, 0.2] {
        m.eq_vol = vol;
        let got = dag.try_evaluate_portfolio_typed(&trades, &m).unwrap();
        let fresh = PortfolioDag::new()
            .try_evaluate_portfolio_typed(&trades, &m)
            .unwrap();
        assert_eq!(got.total_npv, fresh.total_npv);
        assert_eq!(got.total_par_dv01, fresh.total_par_dv01);
        // ATM call plus par with p = 1/(1+exp(vol)), even when exp(2 vol) overflows.
        let expected = 100.0 * (1.0 + (vol * 0.5).tanh());
        assert!((got.total_npv - expected).abs() < 2e-12, "{got:?}");
        assert!(
            (got.total_par_dv01[0] + 0.5 * expected).abs() < 2e-11,
            "{got:?}"
        );
        assert!((got.total_eq_delta - 1.0 / (1.0 + (-vol).exp())).abs() < 2e-14);
        let cached = dag.cached_trade_valuation(7).unwrap().clone();
        let invalid = MarketSnapshot {
            eq_vol: 800.0,
            ..m.clone()
        };
        assert!(dag.try_evaluate_portfolio_typed(&trades, &invalid).is_err());
        assert_eq!(dag.cached_trade_valuation(7), Some(&cached));
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&trades, &m)
                .unwrap()
                .trade_recomputes,
            0
        );
    }
}

fn book_risks(b: &ql_portfolio::ResolvedConvertibleBookValuation) -> [f64; 7] {
    [
        b.total_cash_pv,
        b.total_cash_delta,
        b.total_gamma_pnl_1pct,
        b.total_vega_1vol_point,
        b.total_parallel_rate_01,
        b.total_parallel_hazard_01,
        b.net_face_notional,
    ]
}

#[test]
fn opposing_convertible_lots_net_only_matching_terms_before_scaling() {
    use ql_portfolio::{
        ResolvedConvertiblePosition as P, evaluate_resolved_convertible_book as price,
    };
    let c = frontier_fixture::resolve(frontier_fixture::spec(100.));
    let same = c.clone();
    let other = frontier_fixture::market(10., 0.3, 0.02, 0., 0.02);
    let anchor = P::new(&c, &other, cb_request(), 100.);
    let control = price(&[anchor]).unwrap();
    for (spot, vol, hazard) in [
        (10., 0.3, 0.),
        (10., 0., 0.02),
        (8., 0.2, 0.04),
        (14., 0.5, 0.01),
    ] {
        let market = frontier_fixture::market(spot, vol, 0.02, 0., hazard);
        let duplicate = market.clone();
        let held = |face| P::new(&c, &market, cb_request(), face);
        let mut request = cb_request();
        request.risk.include_greeks = !request.risk.include_greeks;
        let short = P::new(&same, &duplicate, request, -100.);
        for rows in [
            [anchor, held(37.), held(63.), short],
            [short, held(37.), anchor, held(63.)],
            [held(63.), anchor, short, held(37.)],
        ] {
            let book = price(&rows).unwrap();
            assert_eq!(book_risks(&book), book_risks(&control));
            assert_eq!(book.gross_face_notional, 300.);
            assert_eq!(book.positions.len(), 4);
            for (p, r) in rows.iter().zip(book.positions) {
                assert_eq!(r, price(&[*p]).unwrap().positions[0]);
            }
        }
        let tick = 100.0_f64.next_up() - 100.;
        let closed = price(&[held(37.), held(63.), held(-100.0_f64.next_up())]).unwrap();
        assert_eq!(
            book_risks(&closed),
            book_risks(&price(&[held(-tick)]).unwrap())
        );
        // Differing market snapshots with a common instrument id stay separate.
        let directions = price(&[anchor, short]).unwrap();
        let standalone = price(&[short]).unwrap();
        assert_eq!(
            directions.total_cash_pv,
            control.total_cash_pv + standalone.total_cash_pv
        );
        assert_ne!(directions.total_cash_pv, 0.);
    }
}

#[test]
fn convertible_fractional_face_preserves_representable_cash() {
    use ql_portfolio::{
        ResolvedConvertiblePosition as P, evaluate_resolved_convertible_book as price,
    };
    let c = frontier_fixture::resolve(frontier_fixture::spec(250.));
    let market = frontier_fixture::market(10., 0.3, 0.02, 0., 0.02);
    let tiny = f64::from_bits(1);
    let b = price(&[P::new(&c, &market, cb_request(), tiny)]).unwrap();
    assert!(b.positions[0].report.model_price > 250.);
    assert_eq!(b.total_cash_pv, tiny);
    let normal = price(&[P::new(&c, &market, cb_request(), 100.)]).unwrap();
    assert_eq!(normal.per_100(tiny), tiny);
}

#[test]
fn calibrated_boundaries_follow_live_net_positions_and_settlement() {
    use frontier_fixture::{d, market, resolve, spec};
    use ql_portfolio::{
        ConvertibleBookError, ConvertiblePanelCalibrationSpec as Panel,
        ResolvedConvertiblePosition as P,
        evaluate_resolved_convertible_book_with_frontier as quote,
    };
    let date = d(1, 5);
    let at_date = |vol, hazard| {
        let mut m = market(10., vol, 0.02, 0., hazard);
        m.valuation_date = date;
        m.discount_curve.reference_date = date;
        m.credit_curve.as_mut().unwrap().reference_date = date;
        m.equity_surface.as_mut().unwrap().valuation_date = date;
        m
    };
    let mut due = spec(100.);
    due.corporate_actions
        .push(ccb::CorporateAction::PartialRedemption {
            effective_date: date,
            fraction: 1.,
            source_id: "final".into(),
        });
    let closed = ccb::try_roll_cb_lifecycle(&resolve(due), 2, Some(10.))
        .unwrap()
        .contract;
    assert!(closed.closed_lifecycle());
    let live = ccb::resolve_contract(
        spec(100.).validate().unwrap(),
        &ccb::ChinaExchangeCalendar::sse_2024().unwrap(),
        date,
        None,
    )
    .unwrap();
    let base = at_date(0.3, 0.02);
    let held = P::new(&live, &base, cb_request(), 100.);
    // The target and prior coincide. Only the book's extra instrument
    // can hit a floor for these shifts.
    for (dh, dv) in [(0., 0.), (-0.01, -0.05)] {
        let rows = [ccb::CbPanelObservationRow {
            contract: &live,
            market: &base,
            quote: panel_quote(dh, ccb::QuoteConvention::Oas),
            quote_scale: 1.,
        }];
        let config = ccb::CbPanelCalibrationConfig {
            model: cb_request().model,
            prior_weight: 1.,
            prior_oas_shift: dh,
            prior_vol_shift: dv,
            ..Default::default()
        };
        let price = |book: &[P<'_>]| {
            quote(
                book,
                &[],
                Some(Panel {
                    rows: &rows,
                    config: &config,
                }),
            )
        };
        let anchor = price(&[held]).unwrap();
        let expected = anchor.calibration.unwrap().native_quote_cash_sensitivities;
        assert!(expected.is_some());
        // Strictly positive shifts remain interior even below 1e-10.
        let small = at_date(1e-12 - dv, 1e-12 - dh);
        let tiny = P::new(&live, &small, cb_request(), 100.);
        assert!(
            price(&[tiny])
                .unwrap()
                .calibration
                .unwrap()
                .native_quote_cash_sensitivities
                .is_some()
        );
        for (vol, hazard) in [(0.3, 0.), (0., 0.02)] {
            let m = at_date(vol, hazard);
            let extra = P::new(&live, &m, cb_request(), 100.);
            if dh == 0. {
                let value = price(&[held, extra]).unwrap();
                assert!(
                    value
                        .calibration
                        .unwrap()
                        .native_quote_cash_sensitivities
                        .is_none()
                );
            } else {
                assert!(matches!(
                    price(&[held, extra]),
                    Err(ConvertibleBookError::InvalidPosition { index: 1, .. })
                ));
            }
            // The closed claim owes no risk, even if a valid bump is too
            // small to move the quote. The model still requires validation.
            let mut settled = P {
                contract: &closed,
                ..extra
            };
            settled.pricing_request.risk.spot_bump = f64::from_bits(1);
            let mut invalid = settled;
            invalid.pricing_request.model = ccb::CbModel::TfLattice(ccb::TfLatticeConfig {
                steps_per_year: 0,
                ..Default::default()
            });
            assert!(matches!(
                price(&[held, invalid]),
                Err(ConvertibleBookError::Pricing { index: 1, .. })
            ));
            for extra in [
                P {
                    signed_face_notional: 0.,
                    ..extra
                },
                settled,
            ] {
                let result = price(&[held, extra]).unwrap();
                assert_eq!(result.book.positions[1].cash_pv, 0.);
                assert_eq!(result.book.total_cash_pv, anchor.book.total_cash_pv);
                assert_eq!(
                    result.calibration.unwrap().native_quote_cash_sensitivities,
                    expected
                );
            }
            let neutral = price(&[
                held,
                extra,
                P {
                    signed_face_notional: -100.,
                    ..extra
                },
            ])
            .unwrap();
            assert_eq!(
                neutral.calibration.unwrap().native_quote_cash_sensitivities,
                expected
            );
        }
        let mut bad = at_date(0.3, 0.02);
        bad.credit_curve.as_mut().unwrap().hazard_rates[0] = f64::NAN;
        let inactive = P::new(&live, &bad, cb_request(), 0.);
        assert!(price(&[held, inactive]).is_err());
    }
}

#[test]
fn quote_derivative_remains_finite_after_native_quote_weight() {
    use ql_portfolio::*;
    let mut terms = frontier_fixture::spec(100.);
    terms.maturity_date = ccb::Date::from_ymd(2026, 11, 3).unwrap();
    terms.conversion.window_end = terms.maturity_date;
    let c = ccb::resolve_contract(
        terms.validate().unwrap(),
        &ccb::ChinaExchangeCalendar::sse_2012_2026().unwrap(),
        frontier_fixture::d(1, 3),
        None,
    )
    .unwrap();
    let mut m = frontier_fixture::market(1., 0.15, 0.02, 0., 0.02);
    m.equity_surface.as_mut().unwrap().max_time = 3.;
    let config = ccb::CbPanelCalibrationConfig {
        model: cb_request().model,
        prior_weight: 3.,
        ..Default::default()
    };
    let rows = [ccb::CbPanelObservationRow {
        market: &m,
        contract: &c,
        quote: panel_quote(0., ccb::QuoteConvention::Oas),
        quote_scale: 1.,
    }];
    let price = |face| {
        evaluate_resolved_convertible_book_with_frontier(
            &[ResolvedConvertiblePosition::new(&c, &m, cb_request(), face)],
            &[],
            Some(ConvertiblePanelCalibrationSpec {
                rows: &rows,
                config: &config,
            }),
        )
        .unwrap()
    };
    let small = price(100.);
    let risk = small.book.positions[0].report.greeks.cs01;
    assert!((risk * 1.5e306).is_infinite());
    // One OAS observation and prior weight three give d shift / d quote = 1/4.
    for sign in [1., -1.] {
        let quote_risk = |face| {
            price(face)
                .calibration
                .unwrap()
                .native_quote_cash_sensitivities
                .unwrap()[0]
        };
        let tiny = f64::from_bits(250) * sign;
        let expected = (0.25 * risk / 100.) * tiny;
        assert_ne!(expected, 0.);
        assert_eq!(quote_risk(tiny), expected);
        let native = quote_risk(sign * 1.5e308);
        assert!((native / (0.25 * risk * 1.5e306 * sign) - 1.).abs() < 1e-12);
    }
}

#[test]
fn frontier_cash_basis_keeps_a_representable_fractional_position() {
    use ql_portfolio::*;
    let c = frontier_fixture::resolve(frontier_fixture::spec(250.));
    let m = frontier_fixture::market(10., 0.15, 0., 0., 0.);
    let notice = ccb::RedemptionNoticeWindowConfig {
        notice_trade_sessions: 0,
        notice_conversion_sessions: 2,
        payment_settlement_sessions: 1,
        redemption_cash_override: Some(1000.),
        ..Default::default()
    };
    let tiny = f64::from_bits(1);
    let price = |face| {
        evaluate_resolved_convertible_book_with_frontier(
            &[ResolvedConvertiblePosition::new(&c, &m, cb_request(), face)],
            &[Some(
                ConvertiblePositionFrontierSpec::RedemptionNoticeWindow(&notice),
            )],
            None,
        )
        .unwrap()
        .frontier[0]
            .as_ref()
            .unwrap()
            .comparison
            .as_ref()
            .unwrap()
            .baseline_vs_canonical_cash_basis
    };
    let expected = (price(250.) / 250.) * tiny;
    assert!(expected > 0.);
    assert_eq!(price(tiny), expected);
    assert_eq!(price(-tiny), -expected);
}

#[test]
fn opposing_face_netting_preserves_caller_overflow_and_gross_bounds() {
    use ql_portfolio::{
        ConvertibleBookError, ResolvedConvertiblePosition as P,
        evaluate_resolved_convertible_book as price,
    };
    let c = frontier_fixture::resolve(frontier_fixture::spec(100.));
    let ma = frontier_fixture::market(30., 0.3, 0.02, 0., 0.02);
    let mb = frontier_fixture::market(29., 0.3, 0.02, 0., 0.02);
    let x = |face| P::new(&c, &ma, cb_request(), face);
    let y = |face| P::new(&c, &mb, cb_request(), face);
    // Consolidating the first market alone exceeds f64::MAX. In caller
    // order the intervening short keeps all original subtotals finite.
    let a = x(5e307);
    let b = y(-5e307);
    let d = x(-2.5e306);
    let book = price(&[a, b, a, d]).unwrap();
    let expected = price(&[x(50.), y(-50.), x(50.), x(-2.5)])
        .unwrap()
        .total_cash_pv;
    assert!((book.total_cash_pv / 1e306 - expected).abs() < 1e-12);
    assert!(matches!(
        price(&[a, a, b, d]),
        Err(ConvertibleBookError::Numerical(
            "aggregate component overflow"
        ))
    ));
    // Both exact sums round to the next tick. An uncorrected gross
    // running sum would be one tick below net face.
    let big = 2.0_f64.powi(60);
    let book = price(&[x(big), x(64.), x(100.), x(-1.)]).unwrap();
    assert_eq!(book.net_face_notional, big.next_up());
    assert_eq!(book.gross_face_notional, big.next_up());
}
