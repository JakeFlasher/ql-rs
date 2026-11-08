mod allocation_suite {
    use ql_portfolio::{
        equal_risk_contribution_weights, euler_risk_contributions, risk_budgeting_weights,
    };

    #[test]
    fn risk_parity_matches_budget_contributions() {
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let w = equal_risk_contribution_weights(&cov);
        let (sigma, rc) = euler_risk_contributions(&cov, &w);
        assert!(sigma > 0.0);
        assert!((rc[0] - rc[1]).abs() < 1e-12);
        let custom = risk_budgeting_weights(&cov, &[0.25, 0.75]);
        let (_, rc2) = euler_risk_contributions(&cov, &custom);
        assert!((rc2[0] / (rc2[0] + rc2[1]) - 0.25).abs() < 1e-10);
    }

    #[test]
    fn box_markowitz_budget_bounds_and_errors() {
        use ql_portfolio::{
            AllocationError, BoxConstrainedMarkowitzSpec, box_constrained_markowitz_weights,
            try_box_constrained_markowitz_weights,
        };
        let spec = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            expected_returns: vec![0.08, 0.04],
            risk_aversion: 3.0,
            lower_bounds: vec![0.1, 0.1],
            upper_bounds: vec![0.8, 0.8],
        };
        let w = box_constrained_markowitz_weights(&spec);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            w.iter()
                .zip(&spec.lower_bounds)
                .all(|(x, l)| *x >= *l - 1e-12)
        );
        assert!(
            w.iter()
                .zip(&spec.upper_bounds)
                .all(|(x, u)| *x <= *u + 1e-12)
        );
        let bad = BoxConstrainedMarkowitzSpec {
            lower_bounds: vec![0.8, 0.8],
            upper_bounds: vec![1.0, 1.0],
            ..spec
        };
        assert_eq!(
            try_box_constrained_markowitz_weights(&bad),
            Err(AllocationError::InfeasibleBounds)
        );
    }

    #[test]
    fn long_only_markowitz_wrapper_is_budgeted() {
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let w = ql_portfolio::long_only_markowitz_weights(&cov, &[0.06, 0.03], 3.0);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(w.iter().all(|x| *x >= -1e-12));
    }

    #[test]
    fn mean_cvar_and_execution_invariants() {
        let cvar_spec = ql_portfolio::MeanCvarSpec {
            scenario_returns: vec![
                vec![-0.08, -0.01],
                vec![-0.06, -0.02],
                vec![0.02, 0.01],
                vec![0.05, 0.02],
                vec![0.06, 0.03],
            ],
            expected_returns: vec![0.07, 0.04],
            risk_aversion: 4.0,
            confidence: 0.6,
            smoothing_eps: 1e-3,
            lower_bounds: vec![0.0, 0.0],
            upper_bounds: vec![1.0, 1.0],
        };
        let res1 = ql_portfolio::mean_cvar_weights(&cvar_spec);
        let mut cvar_spec2 = cvar_spec.clone();
        cvar_spec2.smoothing_eps = 5e-2;
        let res2 = ql_portfolio::mean_cvar_weights(&cvar_spec2);
        assert!((res1.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!((res1.cvar - res2.cvar).abs() > 1e-4);

        let ow = ql_portfolio::obizhaeva_wang_execution(&ql_portfolio::ObizhaevaWangSpec {
            initial_inventory: 100.0,
            trade_times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            volatility: 0.2,
            transient_impact: 0.02,
            resilience_speed: 1.5,
            temporary_impact: 0.001,
            risk_aversion: 0.0,
        });
        assert!((ow.trade_schedule.iter().sum::<f64>() - 100.0).abs() < 1e-10);
        assert!(ow.inventory_schedule.last().unwrap().abs() < 1e-10);
        assert!(ow.trade_schedule[0] > ow.trade_schedule[1]);
        assert!(ow.trade_schedule[3] > ow.trade_schedule[1]);
    }
}

mod portfolio_suite {
    use ql_ad::TapeScope;
    use ql_models::HestonParams;
    use ql_portfolio::{MarketSnapshot, PortfolioDag, PortfolioTrade};
    use ql_scripting::{BytecodeProgram, ScriptedProduct};
    use ql_time::Date;

    fn snapshot() -> MarketSnapshot {
        MarketSnapshot {
            ref_date: Date::from_ymd(2024, 1, 1).unwrap(),
            ois_quotes: [0.02, 0.021, 0.022],
            fwd_quotes: [0.025, 0.026, 0.027],
            inflation_quotes: vec![("CPI".to_string(), 0.023)],
            heston_params: HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 0.3,
                rho: -0.7,
            },
            eq_spot: 100.0,
            eq_vol: 0.2,
        }
    }

    fn trades() -> Vec<PortfolioTrade> {
        let note =
            BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![0.5, 1.0], 100.0, 1.0));
        vec![
            PortfolioTrade::IrsSwap {
                id: 1,
                notional: 1e6,
                fixed_rate: 0.02,
                maturity_years: 5,
            },
            PortfolioTrade::IrsSwap {
                id: 2,
                notional: 2e6,
                fixed_rate: 0.025,
                maturity_years: 2,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: 3,
                strike: 100.0,
                expiry: 1.0,
                is_call: true,
                notional: 1.0,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: 4,
                strike: 110.0,
                expiry: 2.0,
                is_call: false,
                notional: 1.0,
            },
            PortfolioTrade::ScriptedNote {
                id: 5,
                program: note,
                expiry: 1.0,
            },
        ]
    }

    #[test]
    fn incremental_cache_skips_clean_subgraphs_and_aggregates_risk() {
        let mut s = snapshot();
        let ts = trades();
        let mut dag = PortfolioDag::new();

        let first = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(first.curve_recomputes, 1);
        assert_eq!(first.trade_recomputes, 5);
        assert_eq!(first.total_par_dv01.len(), 6);
        assert!(first.total_eq_delta > 0.0);

        let second = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(second.curve_recomputes, 0);
        assert_eq!(second.trade_recomputes, 0);

        s.eq_spot = 102.0;
        let third = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(third.curve_recomputes, 0);
        assert_eq!(third.trade_recomputes, 3);

        s.fwd_quotes[2] += 1e-4;
        let fourth = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(fourth.curve_recomputes, 1);
        assert_eq!(fourth.trade_recomputes, 5);
        let predicted = third.total_par_dv01[5] * 1e-4;
        let observed = fourth.total_npv - third.total_npv;
        assert!((observed - predicted).abs() < 1e-2);
    }

    #[test]
    fn cache_state_transitions_match_uncached_caller_order() {
        let mut market = snapshot();
        let mut ts = trades();
        let mut dag = PortfolioDag::new();
        let mut total_trades = 0;
        let mut total_curves = 0;
        for (case, expected_trades, expected_curves) in [
            (0, 0, 1),
            (1, 5, 0),
            (2, 0, 0),
            (3, 1, 0),
            (4, 0, 0),
            (5, 1, 0),
            (6, 3, 0),
            (7, 5, 1),
            (8, 2, 0),
            (9, 1, 0),
            (10, 0, 0),
        ] {
            match case {
                0 => {}
                1 => {}
                2 => ts.reverse(),
                3 => {
                    if let PortfolioTrade::IrsSwap { notional, .. } = &mut ts[4] {
                        *notional += 1.0;
                    }
                }
                4 => {
                    ts.pop();
                }
                5 => ts.push(trades()[0].clone()),
                6 => market.eq_spot += 1.0,
                7 => market.ois_quotes[0] += 1e-4,
                8 => market.heston_params.v0 += 0.001,
                9 => {
                    if let PortfolioTrade::ScriptedNote { program, .. } = &mut ts[0] {
                        *program = BytecodeProgram::compile(&ScriptedProduct::asian_call(
                            vec![0.5, 1.0],
                            101.0,
                            1.0,
                        ));
                    }
                }
                _ => {}
            }
            let active = if case == 0 { &[][..] } else { &ts[..] };
            let actual = dag.try_evaluate_portfolio_typed(active, &market).unwrap();
            let mut fresh = PortfolioDag::new();
            let oracle = fresh
                .try_evaluate_portfolio_uncached_typed(active, &market)
                .unwrap();
            assert_eq!(actual.total_npv.to_bits(), oracle.total_npv.to_bits());
            assert_eq!(
                actual.total_eq_delta.to_bits(),
                oracle.total_eq_delta.to_bits()
            );
            assert_eq!(actual.total_par_dv01, oracle.total_par_dv01);
            assert_eq!(
                (actual.trade_recomputes, actual.curve_recomputes),
                (expected_trades, expected_curves),
                "case {case}"
            );
            assert_eq!(
                (actual.last_trade_recomputes, actual.last_curve_recomputes),
                (expected_trades, expected_curves)
            );
            total_trades += expected_trades;
            total_curves += expected_curves;
            assert_eq!(
                (actual.total_trade_recomputes, actual.total_curve_recomputes),
                (total_trades, total_curves)
            );
            assert_eq!(dag.cached_trade_count(), active.len());
        }
        let before = (
            dag.total_trade_recomputes,
            dag.total_curve_recomputes,
            dag.cached_trade_count(),
        );
        let duplicate = [ts[0].clone(), ts[1].clone(), ts[1].clone(), ts[0].clone()];
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&duplicate, &market)
                .unwrap_err(),
            ql_portfolio::PortfolioError::DuplicateTradeId(4)
        );
        assert_eq!(
            (
                dag.total_trade_recomputes,
                dag.total_curve_recomputes,
                dag.cached_trade_count()
            ),
            before
        );
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&ts, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        // Unused model inputs do not dirty swaps; canonical values remain stable.
        let swaps = vec![trades()[0].clone()];
        market.eq_vol = -0.0;
        dag.try_evaluate_portfolio_typed(&swaps, &market).unwrap();
        market.eq_vol = 0.0;
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&swaps, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        assert_eq!(
            ql_portfolio::canonical_f64_bits(-0.0),
            ql_portfolio::canonical_f64_bits(0.0)
        );
        assert_eq!(
            ql_portfolio::canonical_f64_bits(f64::NAN),
            ql_portfolio::canonical_f64_bits(f64::from_bits(0x7ff8000000000001))
        );
        market.eq_vol = f64::NAN;
        dag.try_evaluate_portfolio_typed(&swaps, &market).unwrap();
        market.eq_vol = f64::from_bits(0x7ff8000000000001);
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&swaps, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        // Signed zero and NaN payload canonicalization also applies to an active
        // scripted-note volatility dependency, not just unused swap inputs.
        let notes = vec![trades()[4].clone()];
        market.eq_vol = 0.0;
        let first = dag.try_evaluate_portfolio_typed(&notes, &market).unwrap();
        assert_eq!(first.trade_recomputes, 1);
        market.eq_vol = -0.0;
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&notes, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        market.eq_vol = f64::NAN;
        let nan = dag.try_evaluate_portfolio_typed(&notes, &market).unwrap();
        assert_eq!(nan.trade_recomputes, 1);
        market.eq_vol = f64::from_bits(0x7ff8000000000001);
        let cached = dag.try_evaluate_portfolio_typed(&notes, &market).unwrap();
        assert_eq!(cached.trade_recomputes, 0);
        assert_eq!(
            cached.total_trade_recomputes,
            first.total_trade_recomputes + 1
        );
        assert_eq!(cached.total_curve_recomputes, first.total_curve_recomputes);
        assert_eq!(dag.cached_trade_count(), 1);
        let fresh = PortfolioDag::new()
            .try_evaluate_portfolio_uncached_typed(&notes, &market)
            .unwrap();
        for (a, b) in [cached.total_npv, cached.total_eq_delta]
            .into_iter()
            .chain(cached.total_par_dv01)
            .zip(
                [fresh.total_npv, fresh.total_eq_delta]
                    .into_iter()
                    .chain(fresh.total_par_dv01),
            )
        {
            assert!(a == b || (a.is_nan() && b.is_nan()));
        }
    }
    #[test]
    fn market_context_typed_named_and_ad_views_share_curves() {
        let ctx = snapshot().to_market_context();
        let discount = ctx.discount("UsdSofr").expect("discount alias");
        let forward = ctx.forward("UsdSofr").expect("forward alias");
        assert!((discount.discount_factor(1.0) - forward.discount_factor(1.0)).abs() > 1e-8);
        let guard = TapeScope::guard();
        let ad = ctx.to_ad();
        let out = ad.discount("UsdSofr").unwrap().discount_factor(1.0);
        let adj = TapeScope::gradient_from(out);
        assert!(adj.adjoints.iter().any(|x| x.abs() > 0.0));
        let _ = guard.stop();
    }

    #[test]
    fn bermudan_swaption_is_curve_dirty_and_has_par_dv01() {
        let m = snapshot();
        let trade = PortfolioTrade::BermudanSwaption {
            id: 99,
            notional: 1_000_000.0,
            fixed_rate: 0.02,
            exercise_years: vec![1, 2],
            maturity_years: 5,
            is_payer: true,
            hw_a: 0.05,
            hw_sigma: 0.01,
        };
        let mut dag = PortfolioDag::new();
        let first = dag.evaluate_portfolio(&m, std::slice::from_ref(&trade));
        assert!(first.total_par_dv01.iter().any(|x| x.abs() > 0.0));
        let mut eq = m.clone();
        eq.eq_spot += 1.0;
        let second = dag.evaluate_portfolio(&eq, std::slice::from_ref(&trade));
        assert_eq!(second.last_trade_recomputes, 0);
        let mut curve = m;
        curve.ois_quotes[0] += 1e-4;
        let third = dag.evaluate_portfolio(&curve, std::slice::from_ref(&trade));
        assert!(third.last_trade_recomputes > 0);
    }

    #[test]
    fn strict_typed_errors_are_matchable() {
        use ql_portfolio::PortfolioError;

        let duplicate = vec![
            PortfolioTrade::IrsSwap {
                id: 7,
                notional: 1.0,
                fixed_rate: 0.02,
                maturity_years: 1,
            },
            PortfolioTrade::IrsSwap {
                id: 7,
                notional: 2.0,
                fixed_rate: 0.021,
                maturity_years: 2,
            },
        ];
        let mut dag = PortfolioDag::new();
        assert!(matches!(
            dag.try_evaluate_portfolio_typed(&duplicate, &snapshot()),
            Err(PortfolioError::DuplicateTradeId(7))
        ));
        assert!(snapshot().try_to_market_context_typed().is_ok());
    }
}

mod risk_measures_suite {
    use ql_portfolio::*;

    #[test]
    fn acerbi_tasche_properties() {
        let x = vec![-5.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let y = vec![-3.0, -1.0, 0.0, 1.0, 2.0, 4.0];
        let xy: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
        let confidence = 0.75;
        let es_x = empirical_expected_shortfall(&x, confidence);
        let es_y = empirical_expected_shortfall(&y, confidence);
        let es_xy = empirical_expected_shortfall(&xy, confidence);
        assert!(es_xy <= es_x + es_y + 1e-12);
        let scaled: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        assert!((empirical_expected_shortfall(&scaled, confidence) - 2.0 * es_x).abs() < 1e-12);
        let shifted: Vec<f64> = x.iter().map(|v| v + 3.0).collect();
        assert!((empirical_expected_shortfall(&shifted, confidence) - (es_x - 3.0)).abs() < 1e-12);
        assert!(es_x >= empirical_var(&x, confidence));
    }

    #[test]
    fn gaussian_and_euler_allocations_match_fd() {
        let means = vec![0.01, 0.02, -0.005];
        let covariance = vec![
            vec![0.04, 0.01, 0.0],
            vec![0.01, 0.09, 0.005],
            vec![0.0, 0.005, 0.025],
        ];
        let weights = vec![0.4, 0.35, 0.25];
        let report = euler_gaussian_es_allocation_aad(&means, &covariance, &weights, 0.975);
        assert!((report.component_es.iter().sum::<f64>() - report.es).abs() < 1e-12);
        let h = 1e-6;
        for i in 0..weights.len() {
            let mut up = weights.clone();
            let mut down = weights.clone();
            up[i] += h;
            down[i] -= h;
            let fd = euler_gaussian_es_allocation_aad(&means, &covariance, &up, 0.975).es;
            let fm = euler_gaussian_es_allocation_aad(&means, &covariance, &down, 0.975).es;
            assert!((report.marginal_es[i] - (fd - fm) / (2.0 * h)).abs() < 1e-8);
        }
        let scenarios = vec![
            vec![-0.10, -0.05, 0.01],
            vec![-0.04, 0.02, -0.02],
            vec![0.01, -0.03, 0.02],
            vec![0.03, 0.04, -0.01],
            vec![0.06, 0.01, 0.03],
        ];
        let scenario = euler_scenario_es_allocation(&scenarios, &weights, 0.8);
        assert!((scenario.component_es.iter().sum::<f64>() - scenario.es).abs() < 1e-12);
        assert!(gaussian_expected_shortfall(0.0, 1.0, 0.975) > gaussian_var(0.0, 1.0, 0.975));
    }
}
