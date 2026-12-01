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

#[test]
fn w13_quote_ift_block_pairs_units_boundaries_and_order_barrier() {
    use ql_ad::{Dual2, Real};
    use ql_portfolio::*;
    let payments = |n: usize| (1..=n * 4).map(|i| (i as f64 * 0.25, 0.25)).collect();
    let calibration = ConvertibleMarketQuoteCalibration {
        as_of: ql_time::Date::from_ymd(2024, 1, 2).unwrap(),
        currency: ccb::Currency::Cny,
        equity_ids: vec!["e".into()],
        discount_times: vec![1.0, 2.0],
        credit_curves: vec![ConvertibleQuoteCreditCurve {
            issuer_id: "i".into(),
            times: vec![1.0, 2.0],
            recovery: 0.4,
        }],
        quote_ids: ["spot", "deposit", "irs", "cds1", "cds2"]
            .map(String::from)
            .to_vec(),
        instruments: vec![
            ConvertibleMarketQuoteInstrument::EquitySpot { equity: 0 },
            ConvertibleMarketQuoteInstrument::Deposit {
                maturity: 1.0,
                accrual: 1.0,
            },
            ConvertibleMarketQuoteInstrument::ParIrs {
                payments: vec![(1.0, 1.0), (2.0, 1.0)],
            },
            ConvertibleMarketQuoteInstrument::ParCds {
                credit_curve: 0,
                payments: payments(1),
            },
            ConvertibleMarketQuoteInstrument::ParCds {
                credit_curve: 0,
                payments: payments(2),
            },
        ],
    };
    let k = [100.0, (-0.02_f64).exp(), (-0.05_f64).exp(), 0.015, 0.025];
    let q = calibration.quotes(&k).unwrap();
    let block = calibration
        .pullback::<4>(&k, &q, |k, q| {
            Ok(vec![k[0], -k[1].ln(), k[3].ln(), k[4].ln() + q[1] * q[2]])
        })
        .unwrap();
    let full = calibration
        .pullback::<16>(&k, &q, |k, q| {
            Ok(vec![k[0], -k[1].ln(), k[3].ln(), k[4].ln() + q[1] * q[2]])
        })
        .unwrap();
    for (a, b) in block
        .states
        .iter()
        .chain(&block.calibration)
        .zip(full.states.iter().chain(&full.calibration))
    {
        for (a, b) in std::iter::once(&a.value)
            .chain(&a.gradient)
            .chain(a.hessian.iter().flatten())
            .zip(
                std::iter::once(&b.value)
                    .chain(&b.gradient)
                    .chain(b.hessian.iter().flatten()),
            )
        {
            assert!((a - b).abs() < 2e-11, "{a} != {b}");
        }
    }
    assert!(block.calibration[4].hessian[1][4].abs() > 1e-4);
    // Independent rebootstrap ladder, including IR -> CDS mixed curvature.
    let bootstrap = |quotes: &[f64]| {
        let d1 = 1.0 / (1.0 + quotes[1]);
        let d2 = (1.0 - quotes[2] * d1) / (1.0 + quotes[2]);
        let mut x = [quotes[0], d1, d2, 0.015, 0.025];
        for i in [3, 4] {
            x[i] = ql_math::brent_solve(
                |h| {
                    let mut a = x;
                    a[i] = h;
                    calibration.quotes(&a).unwrap()[i] - quotes[i]
                },
                0.0,
                0.3,
                1e-14,
                150,
            )
            .unwrap();
        }
        x
    };
    let exact = block.calibration[4].hessian[1][4];
    let mut errors = Vec::new();
    for h in [0.003, 0.001, 0.0003] {
        let mut sum = 0.0;
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                let mut q = q.clone();
                q[1] += a * h;
                q[4] += b * h;
                sum += a * b * bootstrap(&q)[4];
            }
        }
        errors.push((sum / (4.0 * h * h) - exact).abs());
    }
    assert!(errors[2] < errors[0] && errors[2] < 1e-5, "{errors:?}");
    let p = Dual2::<4> {
        val: 3.0,
        d1: [1.0; 4],
        d2: [[2.0; 4]; 4],
    };
    let risk = block.pullback(p).unwrap();
    let desk = risk.desk_units(&block.quote_units).unwrap();
    assert_eq!(desk.hessian[0][1], risk.hessian[0][1] * 1e-4);
    assert_eq!(desk.hessian[1][2], risk.hessian[1][2] * 1e-8);
    assert_eq!(desk.hessian[0][0], risk.hessian[0][0]);
    for rate in [-0.03_f64, 0.0, 0.03] {
        let x = [100.0, (-rate).exp(), (-2.0 * rate).exp(), 0.0, 0.0];
        let q = calibration.quotes(&x).unwrap();
        assert_eq!((q[3], q[4]), (0.0, 0.0));
        let b = calibration
            .pullback::<2>(&x, &q, |x, _| Ok(x.to_vec()))
            .unwrap();
        assert!(b.calibration[3].hessian[1][3].abs() > 1e-4);
    }
    let ids = vec!["q".into()];
    assert!(
        implicit_convertible_quote_pullback::<2>(
            &[1.0],
            &ids,
            &[1.0],
            &[1.0],
            |_, q| Ok(vec![q[0] - 1.0]),
            |k, _| Ok(k.to_vec())
        )
        .is_err()
    );
    assert!(
        convertible_quote_jets::<2>(&[1.0], |_| Ok(vec![Dual2 {
            val: 1.0,
            d1: [f64::NAN, 0.0],
            d2: [[0.0; 2]; 2]
        }]))
        .is_err()
    );
    // Independent rational oracle exercises R_kq and direct phi(q) across blocks.
    let rational = implicit_convertible_quote_pullback::<2>(
        &[2.0],
        &["a".into(), "b".into()],
        &[2.0, 3.0],
        &[1.0, 1.0],
        |k, q| Ok(vec![k[0] * q[0] - q[1] - 1.0]),
        |k, q| Ok(vec![k[0] + q[0] * q[1]]),
    )
    .unwrap();
    assert_eq!(rational.states[0].gradient, vec![2.0, 2.5]);
    assert_eq!(
        rational.states[0].hessian,
        vec![vec![1.0, 0.75], vec![0.75, 0.0]]
    );
    // Equal theta/T/U cannot determine the quote-delta margin Hessian.
    let q = Dual2::<1>::variable(0.0, 0);
    let a = q;
    let b = q + q * q * q;
    assert_eq!(a, b);
    assert_ne!(
        Dual2::<1>::from_value(1.0).d2[0][0],
        (q * q * 3.0 + 1.0).d2[0][0]
    );
}

#[test]
fn w13_interval_arithmetic_is_outward_and_never_certifies_undefined_nodes() {
    use ql_portfolio::ConvertibleCertifiedInterval as I;
    let xs = [
        -1e308,
        -1.0,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        1.0,
        1e308,
    ];
    for a in xs {
        for b in xs {
            for (interval, v) in [
                (I::point(a).plus(I::point(b)), a + b),
                (I::point(a).minus(I::point(b)), a - b),
                (I::point(a).times(I::point(b)), a * b),
            ] {
                if let I::Enclosure { lower, upper } = interval {
                    assert!(v.is_finite() && lower <= v && v <= upper);
                }
            }
        }
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(I::point(0.0).times(I::point(x)), I::Uncertified);
        assert_eq!(I::point(x).plus(I::point(-x)), I::Uncertified);
    }
    assert_eq!(I::point(1e308).times(I::point(2.0)), I::Uncertified);
    assert_eq!(I::new(2.0, 1.0), I::Uncertified);
}

mod checked_numerical_repairs_v16 {
    use ql_ad::{Dual2, Real};
    use ql_portfolio::*;
    #[test]
    fn dense_solve_preserves_small_scale_and_live_inverse_jet() {
        let a = vec![vec![Dual2::<1>::variable(1e-16, 0)]];
        let x = try_solve_dense_allocation_v16(&a, &[Dual2::from_value(1.0)]).unwrap()[0];
        assert!((x.val / 1e16 - 1.0).abs() < 1e-14);
        assert!((x.d1[0] / -1e32 - 1.0).abs() < 1e-14);
        assert!((x.d2[0][0] / 2e48 - 1.0).abs() < 1e-14);
        assert_eq!(
            try_solve_dense_allocation_v16(&[vec![1.0]], &[1e16]).unwrap(),
            vec![1e16]
        );
        assert!(try_solve_dense_allocation_v16(&[vec![]], &[1.0]).is_err());
        assert!(try_solve_dense_allocation_v16(&[vec![0.0]], &[1.0]).is_err());
    }
    #[test]
    fn es_origin_retains_mean_marginals_and_rejects_indefinite_covariance() {
        let report = try_euler_gaussian_es_allocation_v16(
            &[0.1, -0.2],
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[0.0, 0.0],
            0.975,
        )
        .unwrap();
        assert!(report.non_differentiable);
        assert_eq!(report.allocation.marginal_es, vec![-0.1, 0.2]);
        assert_eq!(report.allocation.component_es, vec![0.0, 0.0]);
        assert!(
            try_euler_gaussian_es_allocation_v16(
                &[0.0, 0.0],
                &[vec![1.0, 2.0], vec![2.0, 1.0]],
                &[1.0, 1.0],
                0.975
            )
            .is_err()
        );
    }
    #[test]
    fn evar_optimizer_curvature_cancels_for_scaled_losses() {
        for scale in [1.0, 1e7] {
            let theta = Dual2::<1>::variable(scale, 0);
            let out =
                try_entropic_value_at_risk_v16(&[theta * 0.0, -theta, -theta * 3.0], 0.6).unwrap();
            assert!(out.all_lanes_finite());
            assert!((out.val / scale - out.d1[0]).abs() < 1e-11);
            assert!(out.d2[0][0].abs() * scale < 1e-10);
        }
        assert_eq!(
            try_entropic_value_at_risk_v16(&[-3.0, -3.0, 0.0], 0.9).unwrap(),
            3.0
        );
    }
    #[test]
    fn checked_acd_gamma_domain_and_live_derivatives() {
        for (shape, gamma) in [
            (1.0, 1.0),
            (2.0, std::f64::consts::PI.sqrt() / 2.0),
            (0.1, 3628800.0),
        ] {
            let s = EngleRussellAcdTradeDurationSpec {
                inter_trade_durations: vec![1.0],
                omega: 1.0,
                alpha: 0.0,
                beta: 0.0,
                weibull_shape_gamma: shape,
                initial_expected_duration: 1.0,
                elapsed_time_since_last_trade: 1.0,
                base_price_impact_bps: 1.0,
                duration_impact_elasticity: 1.0,
            };
            let out = try_evaluate_engle_russell_acd_v16(&s).unwrap();
            let expected = shape * gamma.powf(shape);
            assert!((out.wacd_instantaneous_hazard_rate / expected - 1.0).abs() < 2e-13);
        }
        let s = EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![Dual2::from_value(1.0)],
            omega: Dual2::from_value(1.0),
            alpha: Dual2::from_value(0.0),
            beta: Dual2::from_value(0.0),
            weibull_shape_gamma: Dual2::<1>::variable(1.0, 0),
            initial_expected_duration: Dual2::from_value(1.0),
            elapsed_time_since_last_trade: Dual2::from_value(1.0),
            base_price_impact_bps: Dual2::from_value(1.0),
            duration_impact_elasticity: Dual2::from_value(1.0),
        };
        let out = try_evaluate_engle_russell_acd_v16(&s).unwrap();
        assert!(
            (out.wacd_instantaneous_hazard_rate.d1[0] - std::f64::consts::EULER_GAMMA).abs()
                < 1e-12
        );
    }
    #[test]
    fn transient_impact_checked_domain_includes_hidden_lanes() {
        let mut s = ObizhaevaWangTransientImpactSpec {
            order_size: Dual2::<1>::from_value(-1.0),
            volatility: Dual2::from_value(0.1),
            liquidity: Dual2::from_value(1.0),
            resilience: Dual2::from_value(1.0),
            horizon: Dual2::from_value(1.0),
            permanent_impact: Dual2::from_value(0.1),
        };
        assert!(try_evaluate_obizhaeva_wang_transient_impact_v16(&s).is_ok());
        s.horizon = Dual2::from_value(0.0);
        assert!(s.validate().is_err());
        s.horizon = Dual2::from_value(1.0);
        s.liquidity.d2[0][0] = f64::NAN;
        assert!(s.validate().is_err());
    }
    #[test]
    fn checked_propagator_reconstructs_hessian_cost_and_rejects_singular() {
        let mut s = BouchaudWebsterPropagatorImpactSpec {
            metaorder_size_q: 2.0,
            daily_volume_vd: 100.0,
            daily_volatility_sigma: 0.2,
            y_prefactor: 1.0,
            propagator_exponent_beta: 0.5,
            propagator_scale_g0: 1.0,
            regularization_tau0: 1.0,
            temporary_impact_eta: 0.1,
            risk_aversion_lambda: 0.0,
            horizon: 2.0,
            num_slices: 2,
        };
        let out = try_solve_bouchaud_webster_execution_v16(&s).unwrap();
        let q = &out.optimal_u_shaped_trades;
        assert!(
            (out.optimal_propagator_cost
                - 0.5 * (1.2 * (q[0] * q[0] + q[1] * q[1]) + 2.0 / 2f64.sqrt() * q[0] * q[1]))
                .abs()
                < 1e-13
        );
        s.propagator_scale_g0 = 0.0;
        s.temporary_impact_eta = 0.0;
        assert!(try_solve_bouchaud_webster_execution_v16(&s).is_err());
    }
}

mod dag_convertible_suite {
    use ql_ad::Real;
    use ql_curves::{DiscountCurve, YieldTermStructure};
    use ql_fixed_income::{
        ConvertibleBondSpec, NoticePeriodConvertibleSpec, price_convertible_bond_with_notice,
    };
    use ql_models::HestonParams;
    use ql_portfolio::{MarketSnapshot, PortfolioDag, PortfolioTrade, build_curve_system};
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

    fn convertible() -> PortfolioTrade {
        PortfolioTrade::ConvertibleBond {
            id: 6,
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

    fn notice_spec<T: Real>(spot: T, rate: T) -> NoticePeriodConvertibleSpec<T> {
        NoticePeriodConvertibleSpec {
            bond: ConvertibleBondSpec {
                spot,
                conversion_ratio: T::one(),
                face_value: T::from_f64(100.0),
                coupon_rate: T::from_f64(0.02),
                coupon_times: (1..=5).map(|year| T::from_f64(year as f64)).collect(),
                maturity: T::from_f64(5.0),
                rate,
                div_yield: T::zero(),
                credit_spread: T::from_f64(0.015),
                vol: T::from_f64(0.2),
                call_price: Some(T::from_f64(130.0)),
                put_price: Some(T::from_f64(95.0)),
            },
            notice_period: T::from_f64(30.0 / 365.0),
            soft_call_trigger_spot: T::from_f64(130.0),
            dividend_time: None,
            dividend_amount: T::zero(),
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{actual} != {expected} (relative tolerance {tolerance})"
        );
    }

    #[test]
    fn convertible_value_and_risk_match_full_ad_and_repricing() {
        let market = market();
        let trade = convertible();
        let curves = build_curve_system(&market);
        let mut dag = PortfolioDag::new();
        dag.try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &market)
            .unwrap();
        let value = dag.cached_trade_valuation(6).unwrap().clone();
        assert_eq!(value.id, 6);
        assert!(value.npv > 5_000_000.0);
        assert!(value.eq_delta > 0.0);
        assert_eq!(value.par_dv01.len(), 6);
        assert!(value.par_dv01[..3].iter().any(|x| x.abs() > 1.0));
        assert!(value.par_dv01[3..].iter().all(|x| x.abs() < 1e-8));

        let (pv, risk) = curves.value_and_par_dv01(|params| {
            let ois = DiscountCurve::new(
                market.ref_date,
                curves.curves[0].times.clone(),
                params[..curves.ois_pillars].to_vec(),
            );
            let rate = -ois.discount_factor(5.0).ln() / 5.0;
            price_convertible_bond_with_notice(
                &notice_spec(ql_ad::TapeVar::from_f64(market.eq_spot), rate),
                24,
                24,
            )
            .0 * 50_000.0
        });
        assert_close(value.npv, pv, 1e-12);
        for (actual, expected) in value.par_dv01.iter().zip(risk) {
            assert_close(*actual, expected, 1e-10);
        }

        let rate = -curves.curves[0].discount_factor(5.0).ln() / 5.0;
        let spot_bump = 1e-3;
        let price = |spot| {
            price_convertible_bond_with_notice(&notice_spec(spot, rate), 24, 24).0 * 50_000.0
        };
        assert_close(value.npv, price(market.eq_spot), 1e-12);
        assert_close(
            value.eq_delta,
            (price(market.eq_spot + spot_bump) - price(market.eq_spot - spot_bump))
                / (2.0 * spot_bump),
            1e-7,
        );
        for pillar in 0..6 {
            let mut up = market.clone();
            let mut down = market.clone();
            let bump = 1e-6;
            if pillar < 3 {
                up.ois_quotes[pillar] += bump;
                down.ois_quotes[pillar] -= bump;
            } else {
                up.fwd_quotes[pillar - 3] += bump;
                down.fwd_quotes[pillar - 3] -= bump;
            }
            let up_pv = PortfolioDag::new()
                .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &up)
                .unwrap()
                .total_npv;
            let down_pv = PortfolioDag::new()
                .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &down)
                .unwrap()
                .total_npv;
            assert_close(
                value.par_dv01[pillar],
                (up_pv - down_pv) / (2.0 * bump),
                1e-4,
            );
        }
    }

    #[test]
    fn convertible_cache_tracks_only_live_market_dependencies() {
        let mut market = market();
        let mut trade = convertible();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut trade
        {
            *maturity_tenor_idx = 0;
        }
        let trades = [trade];
        let mut dag = PortfolioDag::new();
        assert!(dag.cached_trade_valuation(6).is_none());
        for (case, dirty, curves) in [
            (0, 1, 1),
            (1, 0, 0),
            (2, 1, 0),
            (3, 1, 0),
            (4, 1, 1),
            (5, 0, 1),
            (6, 0, 1),
            (7, 0, 0),
            (8, 1, 1),
        ] {
            match case {
                2 => market.eq_spot += 1.0,
                3 => market.eq_vol += 0.01,
                4 => market.ois_quotes[0] += 1e-4,
                5 => market.ois_quotes[2] += 1e-4,
                6 => market.fwd_quotes[0] += 1e-4,
                7 => market.heston_params.v0 += 0.01,
                8 => market.ref_date = market.ref_date.add_days(1),
                _ => {}
            }
            let actual = dag.try_evaluate_portfolio_typed(&trades, &market).unwrap();
            assert_eq!(
                (actual.trade_recomputes, actual.curve_recomputes),
                (dirty, curves)
            );
            let expected = PortfolioDag::new().evaluate_portfolio(&market, &trades);
            assert_close(actual.total_npv, expected.total_npv, 1e-12);
            assert_close(actual.total_eq_delta, expected.total_eq_delta, 1e-12);
            for (a, b) in actual.total_par_dv01.iter().zip(expected.total_par_dv01) {
                assert_close(*a, b, 1e-10);
            }
            assert_eq!(dag.cached_trade_valuation(6).unwrap().npv, actual.total_npv);
        }
        dag.evaluate_portfolio(&market, &[]);
        assert!(dag.cached_trade_valuation(6).is_none());
    }

    #[test]
    fn convertible_term_changes_invalidate_cache_and_maturity_clamps() {
        let market = market();
        let original = convertible();
        let mut dag = PortfolioDag::new();
        for field in 0..9 {
            let base = dag.evaluate_portfolio(&market, std::slice::from_ref(&original));
            let mut changed = original.clone();
            if let PortfolioTrade::ConvertibleBond {
                id,
                notional,
                maturity_tenor_idx,
                conversion_ratio,
                coupon_rate,
                credit_spread,
                call_price,
                put_price,
                steps,
            } = &mut changed
            {
                match field {
                    0 => *id += 1,
                    1 => *notional *= -2.0,
                    2 => *maturity_tenor_idx = 1,
                    3 => *conversion_ratio += 0.01,
                    4 => *coupon_rate += 0.001,
                    5 => *credit_spread += 0.001,
                    6 => *call_price = None,
                    7 => *put_price = None,
                    8 => *steps += 1,
                    _ => unreachable!(),
                }
            }
            let trades = [changed];
            let result = dag.evaluate_portfolio(&market, &trades);
            assert_eq!(result.trade_recomputes, 1, "field {field}");
            assert_eq!(result.curve_recomputes, 0);
            if field == 1 {
                assert_eq!(result.total_npv, -2.0 * base.total_npv);
                assert_eq!(result.total_eq_delta, -2.0 * base.total_eq_delta);
                for (a, b) in result.total_par_dv01.iter().zip(base.total_par_dv01) {
                    assert_eq!(*a, -2.0 * b);
                }
            }
            let fresh = PortfolioDag::new().evaluate_portfolio(&market, &trades);
            assert_eq!(result.total_npv, fresh.total_npv);
            assert_eq!(result.total_eq_delta, fresh.total_eq_delta);
            assert_eq!(result.total_par_dv01, fresh.total_par_dv01);
            assert_eq!(dag.evaluate_portfolio(&market, &trades).trade_recomputes, 0);
            assert_eq!(
                dag.evaluate_portfolio(&market, std::slice::from_ref(&original))
                    .trade_recomputes,
                1,
                "reverse invalidation for field {field}"
            );
        }
        let mut clamped = original.clone();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut clamped
        {
            *maturity_tenor_idx = usize::MAX;
        }
        let mut orig_dag = PortfolioDag::new();
        orig_dag
            .try_evaluate_portfolio_typed(&[original], &market)
            .unwrap();
        let mut clamp_dag = PortfolioDag::new();
        clamp_dag
            .try_evaluate_portfolio_typed(&[clamped], &market)
            .unwrap();
        assert_eq!(
            orig_dag.cached_trade_valuation(6),
            clamp_dag.cached_trade_valuation(6)
        );
    }

    #[test]
    fn convertible_rejects_nonpositive_and_nonfinite_market_spots() {
        let mut snapshot = market();
        let trade = convertible();
        for spot in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            snapshot.eq_spot = spot;
            assert!(
                PortfolioDag::new()
                    .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &snapshot)
                    .is_err()
            );
        }
    }
}
