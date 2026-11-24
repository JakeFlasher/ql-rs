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
