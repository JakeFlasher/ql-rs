use ql_ad::Dual;
use ql_benches::ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads;

#[test]
fn cross_domain_workload_has_live_forward_partials() {
    let x = [
        Dual::<4>::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    let output = ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads(x);
    assert!(output.val.is_finite());
    assert!(output.d.iter().all(|derivative| derivative.is_finite()));
    assert!(output.d.iter().any(|derivative| derivative.abs() > 1e-9));
}

#[test]
fn report_writer_uses_the_supplied_path_and_returns_io_errors() {
    use ql_benches::{
        BenchConfig, format_benchmark_report, run_comparison, write_benchmark_report,
    };
    let mut rows = [run_comparison(
        "example",
        "Equal numerical workloads",
        BenchConfig {
            warmup_iters: 0,
            samples: 1,
            iters_per_sample: 1,
        },
        1e-12,
        || 2.0,
        || 2.0,
    )];
    let directory =
        std::env::temp_dir().join(format!("ql-benchmark-report-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("report.md");
    write_benchmark_report(&path, &rows).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format_benchmark_report(&rows).unwrap()
    );
    assert!(write_benchmark_report(&directory, &rows).is_err());
    rows[0].parity_ok = false;
    assert!(format_benchmark_report(&rows).is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn ascot_bridge_uses_resolved_cashflows_without_unsupported_flattening() {
    let (contract, market) = ql_benches::ccb_afv_benchmark_inputs();
    let spec = &contract.spec.spec;
    assert!(!spec.final_coupon_included_in_redemption);
    assert!(spec.issuer_calls.is_empty() && spec.holder_puts.is_empty());
    assert!(spec.resets.is_empty() && spec.make_whole.is_none());
    assert!(spec.corporate_actions.is_empty());
    assert!(spec.conversion.mandatory_conversion_date.is_none());
    assert!(!spec.transfer_restrictions.restricted);
    assert!(spec.default_terms.default_date.is_none());
    let time = |date: ql_time::Date| f64::from(date - contract.valuation_date) / 365.0;
    let bond = ql_portfolio::ConvertibleAscotXvaSpec {
        face_value: spec.face_per_unit,
        redemption_amount: spec.face_per_unit * spec.maturity_redemption_pct / 100.0,
        conversion_ratio: contract.state.conversion_ratio,
        maturity: time(spec.maturity_date),
        conversion_start: time(spec.conversion.window_start),
        conversion_end: time(spec.conversion.window_end),
        coupon_times: &contract.payment_times,
        coupon_amounts: &contract.coupon_amounts,
        calls: &[],
        puts: &[],
    };
    let credit = market.credit_curve.as_ref().unwrap();
    let view = ql_portfolio::AscotMarketSnapshot {
        spot: market.spot,
        volatility: market.equity_surface.as_ref().unwrap().flat_volatility,
        dividend_yield: 0.0,
        discount_curve: &market.discount_curve,
        issuer_hazard_times: &credit.pillar_times,
        issuer_hazard_rates: &credit.hazard_rates,
        issuer_recovery: market.credit_recovery.unwrap(),
        issuer_wwr_elasticity: 1.0,
    };
    let report = ql_portfolio::evaluate_convertible_ascot_xva(
        &bond,
        &view,
        &ql_portfolio::AscotXvaConfig::default(),
    )
    .unwrap();
    assert!(report.ascot_option_value > 0.0);
    assert!(
        (report.cb_dirty_value - report.asset_swap_floor_value - report.ascot_option_value).abs()
            < 1e-6
    );
}

#[test]
fn resolved_convertible_adapter_preserves_order_and_signed_units() {
    let (contract, market) = ql_benches::ccb_afv_benchmark_inputs();
    let request = ccb::CbPricingRequest {
        risk: ccb::RiskRequest {
            include_greeks: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let positions = [
        ql_portfolio::ResolvedConvertiblePosition::new(&contract, &market, request, 1_000.0),
        ql_portfolio::ResolvedConvertiblePosition::new(&contract, &market, request, -2_000.0),
    ];
    let book = ql_portfolio::evaluate_resolved_convertible_book(&positions).unwrap();
    assert_eq!(book.positions.len(), 2);
    assert_eq!(book.positions[1].cash_pv, -2.0 * book.positions[0].cash_pv);
    assert_eq!(book.cash_pv, -book.positions[0].cash_pv);
    assert_eq!(
        book.parallel_hazard_01,
        book.positions[0].parallel_hazard_01 + book.positions[1].parallel_hazard_01
    );
    let mut mixed = market.clone();
    mixed.currency = ccb::Currency::Usd;
    let mixed_position =
        ql_portfolio::ResolvedConvertiblePosition::new(&contract, &mixed, request, 1_000.0);
    assert!(matches!(
        ql_portfolio::evaluate_resolved_convertible_book(&[mixed_position]),
        Err(ql_portfolio::ConvertibleBookError::MixedCurrencies)
    ));
}

#[test]
fn w12_empty_comparisons_do_not_run_or_claim_parity() {
    use ql_benches::{BenchConfig, run_comparison};
    let called = std::cell::Cell::new(0);
    for (samples, iters_per_sample) in [(0, 1), (1, 0)] {
        let r = run_comparison(
            "empty",
            "empty",
            BenchConfig {
                warmup_iters: 3,
                samples,
                iters_per_sample,
            },
            0.0,
            || {
                called.set(called.get() + 1);
                1.0
            },
            || {
                called.set(called.get() + 1);
                2.0
            },
        );
        assert_eq!(called.get(), 0);
        assert!(!r.parity_ok && r.parity_diff.is_nan());
        assert_eq!(r.speedup, 0.0);
    }
}

#[test]
fn sa_cva_collateral_suite_has_only_the_canonical_id_and_category() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_sa_cva_collateral_bnb_v16(1)
    });
    assert_eq!(row.id, "165_sa_cva_collateral_hedge_bnb_v16");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
}

#[test]
fn qccp_clearing_frtb_suite_has_only_the_canonical_id_and_category() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_qccp_clearing_frtb_bnb_v17(1)
    });
    assert_eq!(row.id, "166_frtb_sbm_qccp_clearing_bnb_v17");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
}

#[test]
fn frtb_drc_clearing_suite_has_only_the_canonical_id_and_category() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_frtb_drc_clearing_bnb(1)
    });
    assert_eq!(row.id, "167_frtb_sa_drc_qccp_clearing_bnb");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
}

#[test]
fn frtb_sec_ctp_ima_dag_bnb_suite_has_only_the_canonical_id_and_category() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_frtb_sec_ctp_ima_dag_bnb(1)
    });
    assert_eq!(row.id, "183_frtb_sec_ctp_ima_dag_bnb");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
}

#[test]
fn comparison_order_and_empty_input_preserve_semantics() {
    use ql_benches::BenchConfig;
    use ql_benches::harness::run_comparison_ordered;

    for reversed in [false, true] {
        for (samples, iters_per_sample) in [(2, 3), (0, 3), (2, 0)] {
            let calls = std::cell::RefCell::new(Vec::new());
            let row = run_comparison_ordered(
                "ordered",
                "ordered",
                BenchConfig {
                    warmup_iters: 1,
                    samples,
                    iters_per_sample,
                },
                0.0,
                reversed,
                || {
                    calls.borrow_mut().push('B');
                    7.0
                },
                || {
                    calls.borrow_mut().push('O');
                    7.0
                },
            );
            if samples == 0 || iters_per_sample == 0 {
                assert!(calls.borrow().is_empty());
                assert!(!row.parity_ok && row.parity_diff.is_nan());
                assert_eq!(row.speedup, 0.0);
            } else {
                let order = if reversed { ['O', 'B'] } else { ['B', 'O'] };
                let expected: Vec<_> = order
                    .into_iter()
                    .flat_map(|side| std::iter::repeat_n(side, 7))
                    .collect();
                assert_eq!(*calls.borrow(), expected);
                assert!(row.parity_ok);
                assert_eq!((row.max_abs_diff, row.parity_diff), (0.0, 0.0));
                assert!(row.baseline_median_ns > 0.0 && row.sota_median_ns > 0.0);
                assert_eq!(row.speedup, row.baseline_median_ns / row.sota_median_ns);
            }
        }
    }
}

#[test]
fn small_joint_fixture_has_real_axes_and_full_financial_parity() {
    let p = ql_portfolio::prepare_sa_cva_collateral_grid_v16(
        &ql_benches::sa_cva_collateral_fixture::<4>(false),
    )
    .unwrap();
    assert_eq!(p.cardinality(), 96);
    let a = ql_portfolio::solve_sa_cva_collateral_exhaustive_v16(&p, p.cardinality()).unwrap();
    let b = ql_portfolio::solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
    let parity = ql_portfolio::compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
}

#[test]
fn stratified_candidates_cover_every_axis_without_duplicates() {
    use ql_xva::sa_ccr_capital_v15::SaCcrOptionKindV15;
    use std::collections::BTreeSet;

    for scale in [1, 5] {
        let (problem, _prepared) = ql_benches::capital_margin_fixture(scale);
        let count = 96 * scale;
        assert_eq!(problem.capital_specs.len(), count);
        let coordinates: Vec<_> = (0..count)
            .map(ql_benches::capital_margin_stratified_coordinates)
            .collect();
        assert_eq!(coordinates.iter().collect::<BTreeSet<_>>().len(), count);
        for (rank, decision) in problem.decisions.iter().enumerate() {
            let (compression, novation, hedges) = coordinates[rank];
            assert_eq!(decision.compression_lots, compression);
            assert_eq!(decision.novation_lots, novation);
            assert_eq!(
                [
                    decision.fx_hedge_index,
                    decision.forward_hedge_index,
                    decision.basis_hedge_index,
                    decision.cds_hedge_index,
                    decision.irs_hedge_index,
                    decision.option_hedge_index,
                ],
                hedges
            );
            assert_eq!(decision.mixed_radix_rank, rank);
            assert_eq!(
                rank,
                16 * (5 * hedges[1] + hedges[5])
                    + compression[0] as usize
                    + 4 * compression[1] as usize
            );
            assert!(!problem.capital_specs[..rank].contains(&problem.capital_specs[rank]));
        }
        for lane in 0..4 {
            assert!(
                coordinates
                    .iter()
                    .map(|c| c.0[lane])
                    .collect::<BTreeSet<_>>()
                    .len()
                    >= 2
            );
            assert!(
                coordinates
                    .iter()
                    .map(|c| c.1[lane])
                    .collect::<BTreeSet<_>>()
                    .len()
                    >= 2
            );
        }
        for lane in 0..6 {
            assert!(
                coordinates
                    .iter()
                    .map(|c| c.2[lane])
                    .collect::<BTreeSet<_>>()
                    .len()
                    >= if lane == 5 { 5 } else { 2 }
            );
        }
        let kinds: BTreeSet<_> = problem
            .capital_specs
            .iter()
            .flat_map(|spec| &spec.netting_sets)
            .flat_map(|set| &set.trades)
            .map(|trade| trade.option_kind as u8)
            .collect();
        assert_eq!(
            kinds,
            [
                SaCcrOptionKindV15::Linear,
                SaCcrOptionKindV15::BoughtCall,
                SaCcrOptionKindV15::BoughtPut,
                SaCcrOptionKindV15::SoldCall,
                SaCcrOptionKindV15::SoldPut,
            ]
            .map(|kind| kind as u8)
            .into_iter()
            .collect()
        );
        for block in problem.capital_specs.as_chunks::<16>().0 {
            let kind = block[0].netting_sets[0].trades[0].option_kind;
            assert!(
                block
                    .iter()
                    .flat_map(|spec| &spec.netting_sets)
                    .flat_map(|set| &set.trades)
                    .all(|trade| trade.option_kind == kind)
            );
        }
        for block in coordinates.as_chunks::<16>().0 {
            assert!(block.iter().all(|c| c.1 == block[0].1 && c.2 == block[0].2));
        }
    }
}

#[test]
fn opposite_exposures_do_not_net_across_csas() {
    use ql_portfolio::{
        CapitalMarginBnbSpecV15, CapitalMarginDecisionV15, prepare_capital_margin_grid_v15,
        solve_capital_margin_bnb_prepared_v15, solve_capital_margin_exhaustive_prepared_v15,
    };
    use ql_xva::sa_ccr_capital_v15::{SaCcrAssetClassV15, try_evaluate_sa_ccr_capital_v15};

    let mut capital = ql_benches::capital_margin_spec_for(0);
    capital.netting_sets.truncate(2);
    capital.frtb_positions.clear();
    for (set, sign) in capital.netting_sets.iter_mut().zip([1.0, -1.0]) {
        set.counterparty_id = "same-counterparty".into();
        set.margin = None;
        let trade = &mut set.trades[0];
        trade.asset_class = SaCcrAssetClassV15::ForeignExchange;
        trade.hedging_set = "CNY/USD".into();
        trade.risk_factor_id = "same-risk-factor".into();
        trade.adjusted_notional_reporting = 1_000_000.0;
        trade.end_years = 1.0;
        trade.supervisory_delta_sign = sign;
        trade.mtm_reporting = sign * 100_000.0;
    }
    let decisions = (0..3)
        .map(|rank| CapitalMarginDecisionV15 {
            mixed_radix_rank: rank,
            ..CapitalMarginDecisionV15::default()
        })
        .collect();
    let problem = CapitalMarginBnbSpecV15::new(vec![capital.clone()], decisions, 3);
    let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
    let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
    let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
    exhaustive.validate_against(&bnb).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
    assert_eq!(bnb.total_rc, 100_000.0);
    assert!(bnb.netting_sets.iter().all(|set| set.pfe > 0.0));

    let mut offsetting = capital.netting_sets.pop().unwrap().trades.remove(0);
    offsetting.netting_set_id = capital.netting_sets[0].netting_set_id.clone();
    capital.netting_sets[0].trades.push(offsetting);
    let incorrectly_netted = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
    assert_eq!(incorrectly_netted.total_ead, 0.0);
    assert!(bnb.total_ead > incorrectly_netted.total_ead);
}

#[test]
fn shared_preparation_matches_checked_capital_and_prunes() {
    use ql_portfolio::{
        solve_capital_margin_bnb_prepared_v15, solve_capital_margin_exhaustive_prepared_v15,
    };
    use ql_xva::sa_ccr_capital_v15::try_evaluate_sa_ccr_capital_v15;

    for scale in [1, 5] {
        let (problem, prepared) = ql_benches::capital_margin_fixture(scale);
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        assert!(exhaustive.financial_bits_equal(&bnb));
        assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
        assert!(bnb.pruned_points > 0);
        assert!(bnb.priced_leaves < exhaustive.priced_leaves);
        let checked =
            try_evaluate_sa_ccr_capital_v15(&problem.capital_specs[bnb.winning_rank.unwrap()])
                .unwrap();
        let actual = [
            bnb.total_rc,
            bnb.total_pfe,
            bnb.total_ead,
            bnb.ccr_rwa,
            bnb.ba_cva_capital,
            bnb.cva_rwa,
            bnb.frtb_drc_capital,
            bnb.frtb_rrao_capital,
            bnb.market_rwa,
            bnb.required_capital,
            bnb.kva_charge,
            bnb.leverage_exposure,
        ];
        let expected = [
            checked.total_rc,
            checked.total_pfe,
            checked.total_ead,
            checked.ccr_rwa,
            checked.ba_cva_capital,
            checked.cva_rwa,
            checked.frtb_drc_capital,
            checked.frtb_rrao_capital,
            checked.market_rwa,
            checked.required_capital,
            checked.kva_charge,
            checked.leverage_exposure,
        ];
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert!(bnb.per_csa_cva_capital.iter().all(|v| *v > 0.0));
        assert!(bnb.per_csa_frtb_capital.iter().all(|v| *v > 0.0));
    }
}

#[test]
fn qccp_compact_and_wide_fixtures_have_expected_cardinalities_and_symmetric_parity() {
    use ql_portfolio::{
        compare_qccp_clearing_frtb_reports_v17, prepare_qccp_clearing_frtb_bnb_v17,
        solve_qccp_clearing_frtb_bnb_v17, solve_qccp_clearing_frtb_exhaustive_v17,
    };

    let small =
        prepare_qccp_clearing_frtb_bnb_v17(&ql_benches::qccp_clearing_frtb_fixture::<4>(false))
            .unwrap();
    assert_eq!(small.cardinality(), 48);
    let a = solve_qccp_clearing_frtb_exhaustive_v17(&small, small.cardinality()).unwrap();
    let b = solve_qccp_clearing_frtb_bnb_v17(&small, small.cardinality()).unwrap();
    for parity in [
        compare_qccp_clearing_frtb_reports_v17(&a, &b).unwrap(),
        compare_qccp_clearing_frtb_reports_v17(&b, &a).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);

    let wide =
        prepare_qccp_clearing_frtb_bnb_v17(&ql_benches::qccp_clearing_frtb_fixture::<24>(true))
            .unwrap();
    assert_eq!(wide.cardinality(), 1_536);
}

#[test]
fn frtb_drc_compact_and_wide_fixtures_have_expected_cardinalities_and_symmetric_parity() {
    use ql_portfolio::{
        compare_frtb_drc_clearing_reports, prepare_frtb_drc_clearing_bnb,
        solve_frtb_drc_clearing_bnb, solve_frtb_drc_clearing_exhaustive,
    };

    let small =
        prepare_frtb_drc_clearing_bnb(&ql_benches::frtb_drc_clearing_fixture::<4>(false)).unwrap();
    assert_eq!(small.cardinality(), 96);
    let a = solve_frtb_drc_clearing_exhaustive(&small, small.cardinality()).unwrap();
    let b = solve_frtb_drc_clearing_bnb(&small, small.cardinality()).unwrap();
    for parity in [
        compare_frtb_drc_clearing_reports(&a, &b).unwrap(),
        compare_frtb_drc_clearing_reports(&b, &a).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);

    let wide =
        prepare_frtb_drc_clearing_bnb(&ql_benches::frtb_drc_clearing_fixture::<24>(true)).unwrap();
    assert_eq!(wide.cardinality(), 1_536);
}

#[test]
fn frtb_ctp_ima_compact_and_wide_fixtures_have_expected_cardinalities_pruning_and_symmetric_parity()
{
    use ql_portfolio::{
        compare_frtb_ctp_ima_reports, prepare_frtb_ctp_ima_bnb, solve_frtb_ctp_ima_bnb,
        solve_frtb_ctp_ima_exhaustive,
    };

    let small =
        prepare_frtb_ctp_ima_bnb(&ql_benches::frtb_sec_ctp_ima_fixture::<4>(false)).unwrap();
    assert_eq!(small.cardinality(), 96);
    let a = Box::new(solve_frtb_ctp_ima_exhaustive(&small).unwrap());
    let b = Box::new(solve_frtb_ctp_ima_bnb(&small).unwrap());
    for parity in [
        compare_frtb_ctp_ima_reports(&a, &b).unwrap(),
        compare_frtb_ctp_ima_reports(&b, &a).unwrap(),
    ] {
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
    }
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
    assert!(b.pruned_by_cap > 0);
    assert!(b.pruned_by_bound > 0);
    let small_winner = b.winner.as_ref().unwrap();
    assert_eq!(small_winner.decision.desk_ima_mask, 0b001);
    assert_eq!(small_winner.decision.nmrf_subscription_mask, 0b11);

    let wide = prepare_frtb_ctp_ima_bnb(&ql_benches::frtb_sec_ctp_ima_fixture::<24>(true)).unwrap();
    assert_eq!(wide.cardinality(), 1_152);
    let wide_bnb = Box::new(solve_frtb_ctp_ima_bnb(&wide).unwrap());
    assert!(wide_bnb.winner.is_some());
    assert!(wide_bnb.pruned_by_cap > 0);
    assert!(wide_bnb.pruned_by_bound > 0);
    assert!(
        wide_bnb.pruned_leaves * 100 > wide.cardinality() * 85,
        "expected > 85% pruning on wide topology, got pruned={} / {}",
        wide_bnb.pruned_leaves,
        wide.cardinality()
    );
    let wide_winner = wide_bnb.winner.as_ref().unwrap();
    assert_eq!(wide_winner.decision.desk_ima_mask, 0b001);
    assert_eq!(wide_winner.decision.nmrf_subscription_mask, 0b11);

    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_frtb_sec_ctp_ima_dag_bnb(1)
    });
    assert_eq!(row.id, "183_frtb_sec_ctp_ima_dag_bnb");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
    assert_eq!(row.max_abs_diff, 0.0);
}

#[test]
fn compact_suites_173_to_177_pass_symmetric_parity() {
    use ql_benches::harness::with_config_override;

    for reversed in [false, true] {
        let r173 = with_config_override(0, 1, || {
            ql_benches::benchmark_ctmc_parisian_schur_ordered(1, reversed)
        });
        assert_eq!(r173.id, "173_ctmc_parisian_schur");
        assert!(r173.parity_ok && r173.parity_diff <= 1.0e-4);

        let r174 = with_config_override(0, 1, || {
            ql_benches::benchmark_levy_bproj_aproj_exotics_ordered(1, reversed)
        });
        assert_eq!(r174.id, "174_levy_bproj_aproj_exotics");
        assert!(r174.parity_ok && r174.parity_diff <= 1.0e-4);

        let r175 = with_config_override(0, 1, || {
            ql_benches::benchmark_bespoke_copula_concave_etl_ordered(1, reversed)
        });
        assert_eq!(r175.id, "175_bespoke_copula_concave_etl");
        assert!(r175.parity_ok && r175.parity_diff <= 5.0e-3);

        let r176 = with_config_override(0, 1, || {
            ql_benches::benchmark_il_cococat_dsr_fft_ordered(1, reversed)
        });
        assert_eq!(r176.id, "176_il_cococat_dsr_fft");
        assert!(r176.parity_ok && r176.parity_diff <= 1.0e-4);

        let r177 = with_config_override(0, 1, || {
            ql_benches::benchmark_ccb_regime_delisting_lending_pide_ordered(1, reversed)
        });
        assert_eq!(r177.id, "177_ccb_regime_delisting_lending_pide");
        assert!(r177.parity_ok && r177.parity_diff <= 5.0e-3);
    }
}
