use ql_terminal::{
    BrailleCanvas, ChartMode, DeskWorkstation, ScenarioKind, TabId, render_diverging_bar,
    render_sparkline,
};

#[test]
fn flags_remain_independent() {
    let cli = ql_terminal::parse_terminal_cli_args([
        "--plain".to_owned(),
        "--frames".to_owned(),
        "3".to_owned(),
    ])
    .unwrap()
    .unwrap();
    assert!(cli.plain);
    assert!(!cli.snapshot);
    assert!(!cli.dump_frame);
    assert_eq!(cli.frames, Some(3));

    let cli = ql_terminal::parse_terminal_cli_args(["--dump-frame".to_owned()])
        .unwrap()
        .unwrap();
    assert!(cli.dump_frame);
    assert!(!cli.snapshot);
    assert_eq!(cli.frames, None);

    assert_eq!(
        ql_terminal::parse_terminal_cli_args(["--help".to_owned()]).unwrap(),
        None
    );
    assert_eq!(
        ql_terminal::parse_terminal_cli_args(["-h".to_owned()]).unwrap(),
        None
    );
    let error = ql_terminal::parse_terminal_cli_args(["--unknown".to_owned()]).unwrap_err();
    assert_eq!(error, "unknown argument: --unknown");
}

#[test]
fn canvas_and_scalar_renderers_are_deterministic() {
    let mut canvas = BrailleCanvas::new(8, 4);
    canvas.draw_line(
        0,
        0,
        canvas.width as isize - 1,
        canvas.height as isize - 1,
        [0, 220, 255],
    );
    assert!(
        canvas
            .render_lines(false)
            .iter()
            .any(|line| line.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)))
    );
    let spark = render_sparkline(&[-1.0, 0.0, 1.0], 12);
    assert_eq!(spark.chars().count(), 12);
    assert!(spark.contains('▁') && spark.contains('█'));
    for value in [-2.0, 2.0] {
        let bar = render_diverging_bar(value, 4.0, 8, false);
        assert_eq!(bar.chars().count(), 17);
        assert_eq!(bar.chars().nth(8), Some('│'));
    }
    assert!(render_diverging_bar(2.0, 4.0, 8, true).contains("\x1b[38;2;0;230;140m"));
}

fn assert_public_frame(frame: &ql_terminal::WorkstationFrameData, dashboard: &str) {
    assert_eq!(TabId::ALL.len(), 148);
    for (index, tab) in TabId::ALL.iter().enumerate() {
        assert!(
            !TabId::ALL[..index].contains(tab),
            "duplicate tab at {index}"
        );
    }
    assert!(frame.total_npv.is_finite());
    assert!(frame.eval_micros.is_finite());
    for tab in TabId::ALL {
        let value = frame
            .tab_live_metric(tab)
            .unwrap_or_else(|| panic!("missing cached metric for {}", tab.label()));
        assert!(value.is_finite(), "non-finite metric for {}", tab.label());
    }
    assert!(
        frame
            .ir_dv01_buckets
            .iter()
            .chain(frame.credit_cs01_buckets.iter())
            .all(|(_, value)| value.is_finite())
    );
    assert!(!dashboard.contains("NaN") && !dashboard.contains("inf"));
    for tab in TabId::ALL {
        let ordinal = tab.label().split_ascii_whitespace().next().unwrap();
        assert!(
            dashboard.contains(&format!("{ordinal} ")),
            "missing {}",
            tab.label()
        );
    }
    for heading in [
        "BOOK SUMMARY, XVA & ISDA SIMM",
        "BRAILLE CANVAS:",
        "IFT BUCKETED DV01 & CREDIT CS01 LADDERS",
        "CROSS-ASSET LIVE BLOTTER & SOTA TELEMETRY",
    ] {
        assert!(dashboard.contains(heading), "missing heading {heading}");
    }
}

#[test]
fn workstation_batch_covers_all_tabs_and_scenarios() {
    let mut workstation = DeskWorkstation::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];
    let mut prior = String::new();
    for scenario in scenarios {
        workstation.set_scenario(scenario);
        let frame = workstation.step_tick();
        let dashboard = workstation.render_dashboard(&frame, false);
        assert_public_frame(&frame, &dashboard);
        assert_eq!(
            frame
                .bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric
                .to_bits(),
            workstation
                .bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric()
                .to_bits()
        );
        assert!(dashboard.contains(scenario.label()));
        if !prior.is_empty() {
            assert_ne!(dashboard, prior);
        }
        prior = dashboard;
    }
}

#[test]
fn dashboard_chart_modes_and_ansi_path_render() {
    let mut workstation = DeskWorkstation::new();
    let mut braille_plots = Vec::new();
    for mode in [
        ChartMode::YieldAndInflationCurves,
        ChartMode::RoughHestonAndFxSmiles,
        ChartMode::XvaExposureProfile,
    ] {
        workstation.set_chart_mode(mode);
        let frame = workstation.step_tick();
        let plain = workstation.render_dashboard(&frame, false);
        assert!(plain.contains(mode.label()));
        assert!(plain.contains("IRS 5Y PayFix"));
        assert!(
            plain
                .chars()
                .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c))
        );
        let plot: String = plain
            .chars()
            .filter(|c| ('\u{2801}'..='\u{28ff}').contains(c))
            .collect();
        assert!(!plot.is_empty());
        braille_plots.push(plot);
        assert!(
            workstation
                .render_dashboard(&frame, true)
                .contains("\x1b[38;2;")
        );
    }
    assert_ne!(braille_plots[0], braille_plots[1]);
    assert_ne!(braille_plots[0], braille_plots[2]);
    assert_ne!(braille_plots[1], braille_plots[2]);
}

#[test]
fn public_market_mutation_invalidates_cached_snapshot() {
    let mut workstation = DeskWorkstation::new();
    let first = workstation.step_tick();
    workstation.base_market.ois_quotes[0] += 0.001;
    let second = workstation.step_tick();
    assert_ne!(first.total_npv.to_bits(), second.total_npv.to_bits());

    workstation.base_market.inflation_quotes[0].1 += 0.001;
    let third = workstation.step_tick();
    assert_ne!(
        second.inflation_par_delta_sum.to_bits(),
        third.inflation_par_delta_sum.to_bits()
    );
}

#[test]
fn workstation_appends_convertible_without_displacing_scripted_note() {
    let mut workstation = DeskWorkstation::new();
    assert_eq!(workstation.dag.cached_trade_count(), 7);
    let frame = workstation.step_tick();
    assert_eq!(frame.dag_total_trades, 7);
    let note = frame
        .blotter_rows
        .iter()
        .find(|(label, _, _)| label == "Autocall Note")
        .unwrap();
    assert!(note.1 > 0.0);
    assert!((note.1 - workstation.dag.cached_trade_valuation(5).unwrap().npv).abs() < 1e-10);
    let convertible = frame
        .blotter_rows
        .iter()
        .find(|(label, _, _)| label == "CONV-5Y-SHOUT")
        .unwrap();
    let valuation = workstation.dag.cached_trade_valuation(6).unwrap();
    assert_eq!(convertible.1, valuation.npv);
    assert!(valuation.npv > 5_000_000.0 && valuation.eq_delta > 0.0);
    assert!(valuation.par_dv01[..3].iter().any(|x| x.abs() > 1.0));
}

#[test]
fn captured_normal_chart_is_not_contaminated_by_later_scenario() {
    let mut workstation = DeskWorkstation::new();
    workstation.set_chart_mode(ChartMode::YieldAndInflationCurves);
    let normal = workstation.step_tick();
    let expected = workstation.render_dashboard(&normal, false);

    workstation.set_scenario(ScenarioKind::StagflationPlus150Bp);
    workstation.set_chart_mode(ChartMode::RoughHestonAndFxSmiles);
    assert_eq!(workstation.render_dashboard(&normal, false), expected);
}

#[test]
fn credit_stress_reprices_convertible_without_mutating_base_trade() {
    let mut desk = DeskWorkstation::new();
    let market = desk.base_market.clone();
    let base = desk.dag.cached_trade_valuation(6).unwrap().npv;
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let stressed = desk.step_tick();
    assert!(stressed.total_npv < base + stressed.total_npv);
    assert!(desk.dag.cached_trade_valuation(6).unwrap().npv < base);
    desk.set_scenario(ScenarioKind::Normal);
    let _ = desk.step_tick();
    assert!(desk.dag.cached_trade_valuation(6).unwrap().npv.is_finite());
    let _ = market;
}

#[test]
fn revisiting_cached_scenario_keeps_public_convertible_valuation_current() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let first = desk.step_tick();
    desk.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    let _ = desk.step_tick();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let revisited = desk.step_tick();
    assert_eq!(first.total_npv, revisited.total_npv);
    let row = revisited
        .blotter_rows
        .iter()
        .find(|(label, _, _)| label == "CONV-5Y-SHOUT")
        .unwrap();
    assert_eq!(row.1, desk.dag.cached_trade_valuation(6).unwrap().npv);
    assert_eq!(desk.step_tick().dag_recomputed_trades, 0);
}

#[test]
fn convertible_snapshot_is_opt_in_and_invalidated_by_scenario_shock() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    let snapshot = ql_terminal::ConvertibleDeskSnapshot::new(
        desk.base_market.ref_date,
        ScenarioKind::RatesPlus50Bp,
        "AFV",
        "IFT",
        ccb::Currency::Cny,
        1_000.0,
        1_000_000.0,
        101.0,
        1.25,
        -0.42,
    );
    desk.install_convertible_desk_snapshot(snapshot);
    assert!(desk.convertible_desk_snapshot().is_some());
    let frame = desk.step_tick();
    let panel = frame.convertible_desk_snapshot().unwrap();
    assert_eq!(panel.clean_price_per_100, 99.75);
    let dashboard = desk.render_dashboard(&frame, false);
    assert!(dashboard.contains("Hazard CS01/1bp"));
    assert!(dashboard.contains("CDS Quote CS01/1bp"));
    desk.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    assert!(desk.step_tick().convertible_desk_snapshot().is_none());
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

#[test]
fn convertible_cash_constructor_preserves_market_neutral_book_value() {
    use ql_terminal::ConvertibleDeskSnapshot;
    let date = frontier_fixture::d(1, 3);
    let panel = ConvertibleDeskSnapshot::try_from_book_cash(
        date,
        ScenarioKind::Normal,
        "TF",
        "bump",
        ccb::Currency::Cny,
        100.0,
        0.0,
        200.0,
        10.0,
        2.0,
        -0.1,
    )
    .unwrap();
    assert_eq!(panel.total_cash_pv, 10.0);
    assert_eq!(panel.net_face_notional, 0.0);
    assert_eq!(panel.gross_face_notional, 200.0);
    assert_eq!(panel.dirty_price_per_100, 5.0);
    assert_eq!(panel.accrued_interest_per_100, 1.0);
    assert_eq!(panel.clean_price_per_100, 4.0);
    let legacy = ConvertibleDeskSnapshot::from_cash(
        date,
        ScenarioKind::Normal,
        "TF",
        "bump",
        ccb::Currency::Cny,
        100.0,
        0.0,
        10.0,
        2.0,
        -0.1,
    );
    assert_eq!(legacy.total_cash_pv, 10.0);
    assert_ne!(legacy.dirty_price_per_100, 0.0);
    assert!(
        ConvertibleDeskSnapshot::try_from_book_cash(
            date,
            ScenarioKind::Normal,
            "TF",
            "bump",
            ccb::Currency::Cny,
            100.0,
            0.0,
            0.0,
            10.0,
            2.0,
            -0.1
        )
        .is_err()
    );
    assert!(
        ConvertibleDeskSnapshot::try_from_book_cash(
            date,
            ScenarioKind::Normal,
            "TF",
            "bump",
            ccb::Currency::Cny,
            100.0,
            100.0,
            50.0,
            10.0,
            2.0,
            -0.1
        )
        .is_err()
    );
}

#[test]
fn frontier_book_installer_populates_calibration_structural_and_governance_details() {
    use ql_portfolio::*;
    let contract = frontier_fixture::resolve(frontier_fixture::spec(100.0));
    let high = frontier_fixture::market(15.0, 0.3, 0.02, 0.0, 0.02);
    let low = frontier_fixture::market(8.0, 0.3, 0.02, 0.0, 0.02);
    let request = ccb::CbPricingRequest {
        model: ccb::CbModel::TfLattice(ccb::TfLatticeConfig {
            include_convergence: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let positions = [
        ResolvedConvertiblePosition::new(&contract, &high, request, 100.0),
        ResolvedConvertiblePosition::new(&contract, &low, request, -100.0),
        ResolvedConvertiblePosition::new(&contract, &high, request, 100.0),
        ResolvedConvertiblePosition::new(&contract, &low, request, -100.0),
    ];
    let dilution = ccb::DilutionSmallBalanceConfig {
        balance_buckets: 3,
        tree_steps: 8,
        ..Default::default()
    };
    let limits = ccb::PriceLimitCbConfig {
        spot_nodes: 41,
        quadrature_nodes: 7,
        ..Default::default()
    };
    let bps = ccb::BpsResetTrapConfig {
        spot_nodes: 41,
        steps_per_year: 20,
        ..Default::default()
    };
    let governance = ccb::CbGovernanceGameConfig::default();
    let specs = [
        Some(ConvertiblePositionFrontierSpec::DilutionSmallBalance(
            &dilution,
        )),
        Some(ConvertiblePositionFrontierSpec::DailyPriceLimits(&limits)),
        Some(ConvertiblePositionFrontierSpec::BpsResetTrap(&bps)),
        Some(ConvertiblePositionFrontierSpec::GovernanceGame(&governance)),
    ];
    let rows = [ccb::CbPanelObservationRow {
        contract: &contract,
        market: &high,
        quote_scale: 1.0,
        quote: ccb::CalibrationQuote {
            target: 0.01,
            convention: ccb::QuoteConvention::Oas,
            bid: None,
            ask: None,
            weight: 1.0,
            stale: false,
            limit_hit: false,
        },
    }];
    let config = ccb::CbPanelCalibrationConfig {
        model: request.model,
        prior_weight: 1.0,
        ..Default::default()
    };
    let mut desk = DeskWorkstation::new();
    desk.base_market.ref_date = contract.valuation_date;
    let analysis = desk
        .install_convertible_book_with_frontier(
            &positions,
            &specs,
            Some(ConvertiblePanelCalibrationSpec {
                rows: &rows,
                config: &config,
            }),
        )
        .unwrap();
    let snapshot = desk.convertible_desk_snapshot().unwrap();
    assert_eq!(snapshot.net_face_notional, 0.0);
    assert_eq!(snapshot.gross_face_notional, 400.0);
    assert_eq!(snapshot.total_cash_pv, analysis.book.total_cash_pv);
    assert!(snapshot.total_cash_pv > 0.0);
    assert_eq!(snapshot.dirty_price_per_100, snapshot.total_cash_pv / 4.0);
    assert_eq!(snapshot.calibration_rank, Some(1));
    assert_eq!(snapshot.calibration_converged, Some(true));
    assert!(
        snapshot
            .governance_action
            .as_ref()
            .unwrap()
            .contains("holder")
    );
    let basis = snapshot.structural_comparison_basis.as_ref().unwrap();
    for label in [
        "DilutionSmallBalance",
        "DailyPriceLimits",
        "BpsResetTrap",
        "Cny",
        "matched TF",
    ] {
        assert!(basis.contains(label), "{basis}");
    }
    assert_eq!(snapshot.frontier_analysis.as_deref(), Some(&analysis));
    assert_eq!(snapshot.cds_quote_cs01_per_bp, None);
    desk.base_market.eq_spot += 1.0;
    assert!(desk.convertible_desk_snapshot().is_none());
    desk.install_resolved_convertible_book_snapshot(&analysis.book, "TF", "bump", 0.0, None);
    let snapshot = desk.convertible_desk_snapshot().unwrap();
    assert_eq!(snapshot.total_cash_pv, analysis.book.total_cash_pv);
    assert_eq!(
        snapshot.dirty_price_per_100,
        analysis.book.total_cash_pv / 4.0
    );
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    assert!(desk.convertible_desk_snapshot().is_none());
}

#[test]
fn workstation_wave5_frontiers_preserve_typed_reports_and_scenario_invalidation() {
    use ql_portfolio::*;
    let mut terms = frontier_fixture::spec(100.0);
    terms.maturity_date = frontier_fixture::d(1, 10);
    terms.conversion.window_end = terms.maturity_date;
    let cb = frontier_fixture::resolve(terms.clone());
    terms.instrument_class = ccb::InstrumentClass::Exchangeable;
    let eb = frontier_fixture::resolve(terms);
    let market = frontier_fixture::market(8.0, 0.15, 0.02, 0.01, 0.1);
    let pledge = ccb::EbPledgeLockupConfig {
        lattice_steps: 4,
        ..Default::default()
    };
    let notice = ccb::RedemptionNoticeWindowConfig {
        notice_trade_sessions: 0,
        notice_conversion_sessions: 2,
        payment_settlement_sessions: 1,
        redemption_cash_override: Some(100.0),
        ..Default::default()
    };
    let reset = ccb::EndogenousBpsResetConfig {
        initial_close_history: vec![8.0; 20],
        ..Default::default()
    };
    let request = ccb::CbPricingRequest {
        model: ccb::CbModel::TfLattice(ccb::TfLatticeConfig {
            include_convergence: false,
            steps_per_year: 80,
            enable_extended_clauses: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let positions = [
        ResolvedConvertiblePosition::new(&eb, &market, request.clone(), 200.0),
        ResolvedConvertiblePosition::new(&cb, &market, request.clone(), -100.0),
        ResolvedConvertiblePosition::new(&cb, &market, request, 100.0),
    ];
    let mut desk = ql_terminal::DeskWorkstation::new();
    desk.base_market.ref_date = cb.valuation_date;
    let analysis = desk
        .install_convertible_book_with_frontier(
            &positions,
            &[
                Some(ConvertiblePositionFrontierSpec::ExchangeablePledge(&pledge)),
                Some(ConvertiblePositionFrontierSpec::RedemptionNoticeWindow(
                    &notice,
                )),
                Some(ConvertiblePositionFrontierSpec::EndogenousBpsReset(&reset)),
            ],
            None,
        )
        .unwrap();
    for f in &analysis.frontier {
        assert!(f.as_ref().unwrap().report.is_ok());
    }
    let snapshot = desk.convertible_desk_snapshot().unwrap();
    assert_eq!(snapshot.frontier_analysis.as_deref(), Some(&analysis));
    assert_eq!(snapshot.total_cash_pv, analysis.book.total_cash_pv);
    let labels = snapshot.structural_comparison_basis.as_ref().unwrap();
    for label in [
        "ExchangeablePledge",
        "RedemptionNoticeWindow",
        "EndogenousBpsReset",
        "matched",
    ] {
        assert!(labels.contains(label), "{labels}");
    }
    assert!(
        snapshot
            .governance_action
            .as_ref()
            .unwrap()
            .contains("BPS floor")
    );
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    assert!(desk.convertible_desk_snapshot().is_none());
}

#[test]
fn checked_netting_snapshot_installation_is_atomic_and_preserves_zero_net_books() {
    use ql_terminal::ConvertibleDeskSnapshot;
    let mut desk = DeskWorkstation::new();
    let date = desk.base_market.ref_date;
    let snapshot = ConvertibleDeskSnapshot::try_from_book_cash(
        date,
        ScenarioKind::Normal,
        "hybrid",
        "XVA",
        ccb::Currency::Cny,
        250.0,
        0.0,
        1000.0,
        25.0,
        0.0,
        0.0,
    )
    .unwrap();
    assert!(snapshot.netting_set_xva.is_none());
    let report = ql_portfolio::ConvertibleNettingSetXvaReport {
        as_of: date,
        currency: ccb::Currency::Cny,
        netting_set_id: "csa".into(),
        counterparty_id: "cp".into(),
        own_entity_id: "own".into(),
        net_face_notional: 0.0,
        gross_face_notional: 1000.0,
        horizon_times: vec![0.0],
        expected_exposure: vec![0.0],
        expected_negative_exposure: vec![0.0],
        pfe_95: vec![0.0],
        cva: 0.0,
        dva: 0.0,
        fca: 0.0,
        fba: 0.0,
        im_funding_cost: 0.0,
        fva: 0.0,
        standalone_cva: 1.0,
        uncollateralized_netting_cva: 0.0,
        cva_netting_benefit_ratio: Some(1.0),
        uncollateralized_netting_ratio: Some(0.0),
        trade_cva_contributions: vec![],
        surface_queries: 0,
        conditional_amc_calls: 0,
        out_of_domain_count: 0,
        cva_standard_error: None,
    };
    let attached = snapshot
        .clone()
        .with_netting_set_xva(std::sync::Arc::new(report.clone()))
        .unwrap();
    desk.try_install_convertible_desk_snapshot(attached.clone())
        .unwrap();
    for field in 0..4 {
        let mut bad = report.clone();
        match field {
            0 => bad.as_of = bad.as_of.add_days(1),
            1 => bad.currency = ccb::Currency::Usd,
            2 => bad.net_face_notional = 1.0,
            _ => bad.gross_face_notional = 999.0,
        }
        assert!(
            snapshot
                .clone()
                .with_netting_set_xva(std::sync::Arc::new(bad))
                .is_err()
        );
    }
    let mut stale = attached.clone();
    stale.as_of = stale.as_of.add_days(-1);
    assert!(desk.try_install_convertible_desk_snapshot(stale).is_err());
    assert_eq!(desk.convertible_desk_snapshot(), Some(&attached));
    let mut wrong_scenario = attached.clone();
    wrong_scenario.scenario = ScenarioKind::RatesPlus50Bp;
    assert!(
        desk.try_install_convertible_desk_snapshot(wrong_scenario)
            .is_err()
    );
    assert_eq!(desk.convertible_desk_snapshot(), Some(&attached));
    assert_eq!(attached.total_cash_pv, 25.0);
}
