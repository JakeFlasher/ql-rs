use ccb::*;

#[test]
fn joint_panel_surface_carries_the_three_chart_maps_and_two_parameter_families() {
    let charts = [
        VwapPanelChart::Identity,
        VwapPanelChart::LogAbove { floor: 0.01 },
        VwapPanelChart::LogitBetween {
            lower: 0.0,
            upper: 1.0,
        },
    ];
    assert_eq!(charts.len(), 3);
    assert_eq!(
        VwapPanelParameter::FixedMarginalCommon { pillar: 0 },
        VwapPanelParameter::FixedMarginalCommon { pillar: 0 }
    );
    assert!(matches!(
        VwapPanelRiskMethod::ScaledWeightedPseudoinverse,
        VwapPanelRiskMethod::ScaledWeightedPseudoinverse
    ));
}

#[test]
fn quote_risk_methods_include_exact_overdetermined_and_frozen_ridge_paths() {
    let methods = [
        VwapPanelRiskMethod::ExactSquareIft,
        VwapPanelRiskMethod::ScaledWeightedPseudoinverse,
        VwapPanelRiskMethod::FrozenWeightGaussNewton { ridge: 1.0e-8 },
    ];
    assert!(matches!(methods[0], VwapPanelRiskMethod::ExactSquareIft));
    assert!(matches!(
        methods[1],
        VwapPanelRiskMethod::ScaledWeightedPseudoinverse
    ));
    assert!(matches!(
        methods[2],
        VwapPanelRiskMethod::FrozenWeightGaussNewton { ridge } if ridge > 0.0
    ));
}

#[test]
fn fixed_marginal_common_is_a_named_affine_coordinate() {
    let parameter = VwapPanelParameter::FixedMarginalCommon { pillar: 3 };
    assert_eq!(
        parameter,
        VwapPanelParameter::FixedMarginalCommon { pillar: 3 }
    );
    assert_ne!(
        parameter,
        VwapPanelParameter::FixedMarginalCommon { pillar: 2 }
    );
}

#[test]
fn basis_attribution_exposes_seven_stages_and_six_ordered_wedges() {
    let wedges = [
        VwapPanelBasisWedge::ImmediateExchangeOptionality,
        VwapPanelBasisWedge::VwapResetConvexity,
        VwapPanelBasisWedge::ShareholderApproval,
        VwapPanelBasisWedge::IssuerCallCap,
        VwapPanelBasisWedge::DeliveryLagFrozenSegregation,
        VwapPanelBasisWedge::LiquidityOas,
    ];
    let attribution = VwapPanelBasisAttribution {
        row_index: 0,
        dirty_stage_values: [100.0; 7],
        wedge_names: wedges,
        dirty_wedges: [EbRollingPanelTwofold::default(); 6],
        dirty_excess_over_floor: EbRollingPanelTwofold::default(),
        debt_equivalent_oas: [0.0; 7],
        oas_wedges: [EbRollingPanelTwofold::default(); 6],
        price_identity_residual: 0.0,
        spread_identity_residual: 0.0,
    };
    assert_eq!(attribution.dirty_stage_values.len(), 7);
    assert_eq!(attribution.wedge_names.len(), 6);
    assert_eq!(
        attribution.wedge_names[0],
        VwapPanelBasisWedge::ImmediateExchangeOptionality
    );
    assert_eq!(
        attribution.wedge_names[5],
        VwapPanelBasisWedge::LiquidityOas
    );
}

struct ResetFixture {
    valuation: Date,
    contract: ResolvedConvertibleBond,
    market: ConvertibleMarketSnapshot,
    delivery: ConversionDeliveryPolicy,
    clauses: DeliveryClauseConfig,
    sessions: Vec<CbVwapRollingSession<'static>>,
    numerics: CbVwapRollingResetNumerics,
}

impl ResetFixture {
    fn new() -> Self {
        Self::with_horizon(32)
    }

    fn with_horizon(days: i32) -> Self {
        let valuation = Date::from_ymd(2024, 1, 3).unwrap();
        let maturity = valuation.add_days(days);
        let raw = ConvertibleBondSpec {
            schema_version: CbSchemaVersion::default(),
            id: InstrumentId::new("vwap-panel-integration").unwrap(),
            venue: Venue::Sse,
            currency: Currency::Cny,
            instrument_class: InstrumentClass::PublicOffering,
            credit_support: CreditSupport::default(),
            transfer_restrictions: Default::default(),
            conversion_settlement: ConversionSettlementTerms::default(),
            face_per_unit: 100.0,
            issue_date: valuation.add_days(-365),
            accrual_start_date: None,
            listing_date: valuation,
            maturity_date: maturity,
            coupons: vec![],
            conversion: ConversionTerms {
                exchangeable_dividend_rule: Default::default(),
                window_start: valuation,
                window_end: maturity,
                initial_ratio: 1.0,
                initial_price: 100.0,
                minimum_units: 1.0,
                fractional_cash_in_lieu: true,
                settlement_lag_days: 0,
                accrued_interest: false,
                mandatory_conversion_date: None,
                suspension_windows: vec![],
            },
            issuer_calls: vec![IssuerCallWindow {
                start_date: maturity.add_days(-1),
                end_date: maturity.add_days(-1),
                price: 110.0,
                notice_days: 0,
                hard_protection_until: None,
                trigger: None,
                clean_price: false,
                call_waivers: vec![],
            }],
            holder_puts: vec![HolderPutWindow {
                start_date: maturity.add_days(-1),
                end_date: maturity.add_days(-1),
                price: 95.0,
                notice_days: 0,
                clean_price: false,
                trigger: None,
            }],
            resets: vec![ResetRule {
                effective_date: maturity.add_days(-1),
                lower_bound: 50.0,
                upper_bound: Some(100.0),
                reset_price: 90.0,
                trigger: None,
                floor_ratio: None,
                statutory_floor: None,
                source_id: "integration-reset".into(),
            }],
            make_whole: None,
            corporate_actions: vec![],
            default_terms: DefaultTerms::default(),
            maturity_redemption_pct: 100.0,
            final_coupon_included_in_redemption: false,
        };
        let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
            id: "vwap-panel-integration-calendar".into(),
            venue: Venue::Sse,
            valid_from: valuation.add_days(-730),
            valid_to: valuation.add_days(730),
            release_date: valuation,
            revision: 1,
            source: "test".into(),
        })
        .unwrap();
        let contract =
            resolve_contract(raw.validate().unwrap(), &calendar, valuation, None).unwrap();
        let market = ConvertibleMarketSnapshot::try_new(
            valuation,
            Venue::Sse,
            Currency::Cny,
            DiscountCurveSnapshot {
                reference_date: valuation,
                times: vec![1.0],
                discounts: vec![(-0.02_f64).exp()],
                extrapolation: CurveExtrapolation::FlatForward,
            },
            None,
            Some(EquityVolSnapshot {
                valuation_date: valuation,
                spot: 100.0,
                flat_volatility: 0.2,
                min_time: 0.0,
                max_time: 2.0,
            }),
            100.0,
            vec![],
            Some(CurveSnapshot {
                times: vec![2.0],
                values: vec![0.01],
                extrapolation: CurveExtrapolation::FlatForward,
            }),
            None,
        )
        .unwrap();
        let delivery = ConversionDeliveryPolicy {
            dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
            default_settlement: PendingDefaultSettlement::Zero,
            adjust_elected_shares_for_corporate_actions: true,
        };
        let clauses = DeliveryClauseConfig::default();
        let dates = [
            (2023, 12, 5),
            (2023, 12, 6),
            (2023, 12, 7),
            (2023, 12, 8),
            (2023, 12, 11),
            (2023, 12, 12),
            (2023, 12, 13),
            (2023, 12, 14),
            (2023, 12, 15),
            (2023, 12, 18),
            (2023, 12, 19),
            (2023, 12, 20),
            (2023, 12, 21),
            (2023, 12, 22),
            (2023, 12, 25),
            (2023, 12, 26),
            (2023, 12, 27),
            (2023, 12, 28),
            (2023, 12, 29),
            (2024, 1, 2),
        ];
        let sessions = dates
            .into_iter()
            .map(|(year, month, day)| CbVwapRollingSession {
                date: Date::from_ymd(year, month, day).unwrap(),
                realized: Some(CbVwapRollingRealizedSession {
                    turnover_amount: 100.0,
                    traded_volume: 1.0,
                }),
                future_volume: &[],
            })
            .collect();
        let numerics = CbVwapRollingResetNumerics {
            pide: JumpAfvPideConfig {
                afv: AfvPdeConfig {
                    spot_nodes: 3,
                    time_steps: 1,
                    smoothing_width: 0.0,
                    future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                    max_working_cells: 50_000,
                    ..Default::default()
                },
                max_legal_states: 8,
                max_jump_work: 10_000_000,
                ..Default::default()
            },
            positive_spot_bounds: (40.0, 160.0),
            volatility_cap: 0.6,
            numerator19_nodes: vec![0.0, 1.0],
            numerator1_nodes: vec![0.0, 1.0],
            strike_nodes: vec![1.0, 50.0, 100.0, 160.0],
            frozen_floor_nodes: vec![0.0, 100.0, 200.0],
            projection: CbVwapRollingProjection::LinearInterp,
            poisson_tail_tolerance: 1.0e-8,
            max_uniformization_terms: 16,
            max_tangent_lanes: 16,
        };
        Self {
            valuation,
            contract,
            market,
            delivery,
            clauses,
            sessions,
            numerics,
        }
    }

    fn terminal_reset() -> Self {
        let mut fixture = Self::with_horizon(2);
        let mut spec = fixture.contract.spec.spec.clone();
        spec.issuer_calls.clear();
        spec.holder_puts.clear();
        spec.resets[0].effective_date = spec.maturity_date;
        spec.conversion.window_start = spec.maturity_date;
        spec.conversion.initial_price = 97.0;
        spec.conversion.initial_ratio = 100.0 / 97.0;
        fixture.contract = resolve_contract(
            spec.validate().unwrap(),
            &fixture.contract.calendar,
            fixture.valuation,
            None,
        )
        .unwrap();
        fixture.market.spot = 103.0;
        fixture.market.equity_surface.as_mut().unwrap().spot = 103.0;
        for session in &mut fixture.sessions {
            session.realized.as_mut().unwrap().turnover_amount = 75.0;
        }
        fixture.numerics.strike_nodes = vec![50.0, 160.0];
        fixture
    }

    fn fixings(&self) -> Vec<CbVwapRollingResetFixing<'_>> {
        let effective = self.contract.spec.spec.resets[0].effective_date;
        let anchor = effective.add_days(-1);
        vec![CbVwapRollingResetFixing {
            reset_index: 0,
            board_notice_date: self.valuation.add_days(1).min(anchor.add_days(-1)),
            anchor: CbVwapRollingFixingAnchor::ContractualDate {
                fixing_date: anchor,
            },
            effective_date: effective,
            sessions: &self.sessions,
            rebases: &[],
            audited_bps: 0.0,
            contractual_price_floor: 0.0,
            candidate: CbVwapRollingResetCandidate::AtFloor,
            rounding: CbVwapRollingResetRounding::ContinuousModel,
            approval: CbVwapRollingResetApproval::ExogenousProbability { probability: 0.7 },
        }]
    }

    fn problem<'a>(
        &'a self,
        fixings: &'a [CbVwapRollingResetFixing<'a>],
    ) -> CbVwapRollingResetProblem<'a> {
        CbVwapRollingResetProblem {
            contract: &self.contract,
            market: &self.market,
            jumps: None,
            delivery: &self.delivery,
            clauses: &self.clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings,
        }
    }
}

#[test]
fn vwap_prepared_reuse_checks_data_before_applying_the_frozen_grid() {
    let fixture = ResetFixture::terminal_reset();
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let price = |problem: &CbVwapRollingResetProblem<'_>| {
        price_cb_vwap_rolling_reset_with_tangents(
            problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .map(|report| report.dirty_value)
    };
    let approval_value = |probability| {
        let mut changed = fixings.clone();
        changed[0].approval = CbVwapRollingResetApproval::ExogenousProbability { probability };
        price(&fixture.problem(&changed))
    };
    let rejected = approval_value(0.).unwrap();
    let approved = approval_value(1.).unwrap();
    assert!(approved > rejected);
    assert!((price(&problem).unwrap() - (0.3 * rejected + 0.7 * approved)).abs() < 1e-10);
    for probability in [-1., 2., f64::NAN] {
        assert!(matches!(
            approval_value(probability),
            Err(CcbError::InvalidInput(_))
        ));
    }
    for change in 0..7 {
        let mut changed = fixings.clone();
        let mut sessions = fixture.sessions.clone();
        let mut market = fixture.market.clone();
        match change {
            0 => changed[0].board_notice_date = changed[0].effective_date,
            1 => {
                changed[0].candidate =
                    CbVwapRollingResetCandidate::FractionOfCurrent { fraction: -0.8 }
            }
            2 => sessions[0].realized.as_mut().unwrap().traded_volume = -1.,
            3 => sessions[0].realized.as_mut().unwrap().turnover_amount = -1.,
            4 => {
                sessions[19].realized = Some(CbVwapRollingRealizedSession {
                    turnover_amount: 0.,
                    traded_volume: 0.,
                })
            }
            5 => changed[0].reset_index = usize::MAX,
            _ => {
                market.spot = 190.;
                market.equity_surface.as_mut().unwrap().spot = market.spot;
            }
        }
        changed[0].sessions = &sessions;
        let candidate = CbVwapRollingResetProblem {
            market: &market,
            ..fixture.problem(&changed)
        };
        assert!(prepare_cb_vwap_rolling_reset(&candidate, &fixture.numerics).is_err());
        assert!(
            matches!(price(&candidate), Err(CcbError::InvalidInput(_))),
            "case {change}"
        );
    }
}

#[test]
fn vwap_ceiling_respects_the_exact_decimal_tick_and_its_neighbors() {
    let mut fixture = ResetFixture::terminal_reset();
    fixture.market.spot = 100.;
    fixture.market.discount_curve.discounts.fill(1.);
    fixture.market.borrow_curve = None;
    let surface = fixture.market.equity_surface.as_mut().unwrap();
    surface.spot = 100.;
    surface.flat_volatility = 0.;
    fixture.numerics.strike_nodes = vec![50., 64.04, 64.05, 97., 100.];
    for session in &mut fixture.sessions {
        session.realized.as_mut().unwrap().turnover_amount = 60.;
    }
    let mut fixings = fixture.fixings();
    fixings[0].approval = CbVwapRollingResetApproval::Deterministic { approved: true };
    fixings[0].rounding = CbVwapRollingResetRounding::CeilingTick { tick_size: 0.01 };
    for (floor, strike) in [
        (64.04_f64.next_down(), 64.04),
        (64.04, 64.04),
        (64.04_f64.next_up(), 64.05),
    ] {
        fixings[0].contractual_price_floor = floor;
        let problem = fixture.problem(&fixings);
        let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
        let report = price_cb_vwap_rolling_reset_with_tangents(
            &problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap();
        // One whole share plus the residual face paid in lieu of a fraction.
        assert!(
            (report.dirty_value - (100. + 100. - strike)).abs() < 1e-8,
            "{floor}"
        );
    }
}

#[test]
fn vwap_geometry_is_checked_before_grid_allocation_and_indexing() {
    let fixture = ResetFixture::terminal_reset();
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let mut huge = fixture.numerics.clone();
    huge.pide.afv.spot_nodes = usize::MAX;
    assert!(matches!(
        prepare_cb_vwap_rolling_reset(&problem, &huge),
        Err(CcbError::ResourceLimit(_))
    ));
    let mut empty = fixture.numerics.clone();
    empty.frozen_floor_nodes.clear();
    assert!(matches!(
        prepare_cb_vwap_rolling_reset(&problem, &empty),
        Err(CcbError::InvalidInput(_))
    ));
}

#[test]
fn prepared_reset_binds_fixing_contract_geometry_and_oas_references() {
    let fixture = ResetFixture::with_horizon(2);
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let config = scalar_panel_config();
    let valid_rows = [VwapPanelRow {
        row_id: "valid-reset",
        instrument: VwapPanelInstrument::Reset {
            problem: &problem,
            prepared: &prepared,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 100.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &[],
        oas_reference: None,
    }];
    let fit =
        calibrate_vwap_reset_panel_joint(&prepare_vwap_reset_panel(&valid_rows, &config).unwrap())
            .unwrap();
    let rejected = |candidate: &CbVwapRollingResetProblem<'_>, continuous: bool| {
        if continuous {
            price_cb_vwap_rolling_reset_with_tangents(
                candidate,
                &prepared,
                &CbVwapRollingResetTangentRequest { parameters: &[] },
            )
            .unwrap();
        }
        for reference_only in [false, true] {
            let rows = [VwapPanelRow {
                row_id: "bound-reset",
                instrument: VwapPanelInstrument::Reset {
                    problem: if reference_only { &problem } else { candidate },
                    prepared: &prepared,
                },
                quote: VwapPanelQuote::CashPerPosition {
                    target: 100.0,
                    weight: 1.0,
                    scale: 1.0,
                },
                loadings: &[],
                oas_reference: reference_only.then_some(VwapPanelOasReference {
                    problem: candidate,
                    prepared: &prepared,
                    bracket: (-0.01, 0.01),
                }),
            }];
            assert!(matches!(
                prepare_vwap_reset_panel(&rows, &config),
                Err(CcbError::InvalidInput(message)) if message.contains("reset geometry changed")
            ));
            let raw = PreparedVwapResetPanel {
                rows: &rows,
                config: &config,
            };
            for result in [
                evaluate_vwap_reset_panel(&raw, &[0.0]).map(|_| ()),
                attribute_vwap_reset_panel_basis(&raw, &fit).map(|_| ()),
            ] {
                assert!(matches!(
                    result,
                    Err(CcbError::InvalidInput(message)) if message.contains("reset geometry changed")
                ));
            }
        }
    };
    let rebases = [CbVwapRollingAffineRebase {
        effective_date: fixture.valuation,
        price_multiplier: 0.99,
        price_shift: 0.0,
        volume_multiplier: 1.0,
    }];
    for change in 0..8 {
        let mut changed = fixture.fixings();
        match change {
            0 => {
                changed[0].approval =
                    CbVwapRollingResetApproval::ExogenousProbability { probability: 0.8 }
            }
            1 => changed[0].audited_bps = 1.0,
            2 => changed[0].contractual_price_floor = 1.0,
            3 => {
                changed[0].candidate =
                    CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.9 }
            }
            4 => changed[0].rebases = &rebases,
            5 => changed[0].rounding = CbVwapRollingResetRounding::CeilingTick { tick_size: 0.01 },
            6 => changed[0].board_notice_date = changed[0].board_notice_date.add_days(-1),
            _ => {
                changed[0].anchor = CbVwapRollingFixingAnchor::Article10ShareholdersMeeting {
                    meeting_date: fixture.valuation,
                }
            }
        }
        rejected(&fixture.problem(&changed), change < 6);
    }
    for change in 0..7 {
        let mut contract = fixture.contract.clone();
        match change {
            0 => contract.spec.spec.resets[0].lower_bound = 51.0,
            1 => contract.spec.spec.resets[0].upper_bound = Some(101.0),
            2 => contract.spec.spec.resets[0].floor_ratio = Some(0.5),
            3 => contract.spec.spec.resets[0].effective_date = fixture.valuation.add_days(2),
            4 => {
                contract.spec.spec.resets[0].trigger = Some(TriggerRule {
                    threshold: 0.9,
                    required_days: 1,
                    window_days: 2,
                    missing_policy: MissingObservationPolicy::Skip,
                    direction: TriggerDirection::AtMost,
                })
            }
            5 => contract.spec.spec.resets.clear(),
            _ => contract
                .spec
                .spec
                .corporate_actions
                .push(CorporateAction::BonusOrSplit {
                    effective_date: fixture.valuation.add_days(1),
                    factor: 1.1,
                    source_id: "bound-rebase".into(),
                }),
        }
        rejected(
            &CbVwapRollingResetProblem {
                contract: &contract,
                ..fixture.problem(&fixings)
            },
            change < 3,
        );
    }
    let mut shifted_contract = fixture.contract.clone();
    shifted_contract.spec.spec.conversion.initial_price += 0.2;
    shifted_contract.spec.spec.conversion.initial_ratio = 100.0 / 100.2;
    shifted_contract.state.conversion_price = 100.2;
    shifted_contract.state.conversion_ratio = 100.0 / 100.2;
    price_cb_vwap_rolling_reset_with_tangents(
        &CbVwapRollingResetProblem {
            contract: &shifted_contract,
            ..fixture.problem(&fixings)
        },
        &prepared,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();
}

#[test]
fn bound_reset_allows_panel_initial_price_shifts_and_controlled_basis_vertices() {
    let fixture = ResetFixture::terminal_reset();
    let mut fixings = fixture.fixings();
    fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
        fixing_date: fixings[0].effective_date,
    };
    fixings[0].audited_bps = 85.0;
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let loadings = [
        CbVwapRollingResetRiskParameter::InitialConversionPrice,
        CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: 0 },
        CbVwapRollingResetRiskParameter::AuditedBps { fixing: 0 },
    ]
    .map(|parameter| VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(parameter),
        coefficient: 1.0,
    });
    let mut rows = [VwapPanelRow {
        row_id: "shifted-reset",
        instrument: VwapPanelInstrument::Reset {
            problem: &problem,
            prepared: &prepared,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    let mut config = scalar_panel_config();
    config.solver.max_iterations = 12;
    // Cash-level roundoff times the quote slope sets the attainable gradient.
    config.solver.gradient_tolerance = 1e-10;
    config.solver.step_tolerance = 1e-15;
    config.solver.initial_damping = 1e-6;
    assert_eq!(config.solver.initial_z, [0.0]);
    let planted =
        evaluate_vwap_reset_panel(&prepare_vwap_reset_panel(&rows, &config).unwrap(), &[0.2])
            .unwrap();
    rows[0].quote = VwapPanelQuote::CashPerPosition {
        target: planted.native_quotes[0],
        weight: 1.0,
        scale: 1.0,
    };
    let panel = prepare_vwap_reset_panel(&rows, &config).unwrap();
    let initial = evaluate_vwap_reset_panel(&panel, &[0.0]).unwrap();
    assert!((initial.native_quotes[0] - planted.native_quotes[0]).abs() > 1e-3);
    for z in [0.0, 0.2] {
        let h = 1e-5;
        let center = evaluate_vwap_reset_panel(&panel, &[z]).unwrap();
        let up = evaluate_vwap_reset_panel(&panel, &[z + h]).unwrap();
        let down = evaluate_vwap_reset_panel(&panel, &[z - h]).unwrap();
        let fd = (up.native_quotes[0] - down.native_quotes[0]) / (2.0 * h);
        assert!(
            (center.quote_jacobian[0][0] - fd).abs() < 1e-7,
            "z={z}: AD={}, FD={fd}",
            center.quote_jacobian[0][0]
        );
    }
    let fit = calibrate_vwap_reset_panel_joint(&panel).unwrap();
    assert!(
        fit.converged,
        "x={:?}, residuals={:?}, iterations={}",
        fit.fitted_x, fit.residuals, fit.iterations
    );
    assert!(fit.iterations > 0);
    assert!(fit.primal_rollbacks > initial.work[0]);
    assert!(fit.objective < initial.objective);
    assert!((fit.fitted_x[0] - 0.2).abs() < 1e-10, "{:?}", fit.fitted_x);
    let basis = attribute_vwap_reset_panel_basis_with_stage_numerics(
        &panel,
        &fit,
        (-100.0, 100.0),
        std::slice::from_ref(&fixture.numerics),
        &mut [0, 0],
    )
    .unwrap();
    assert_eq!(basis.rows.len(), 1);
    assert!((basis.rows[0].dirty_stage_values[6] - planted.dirty_cash_values[0]).abs() < 1e-12);
    assert!(basis.rows[0].price_identity_residual.abs() < 1e-13);
    assert!(basis.rows[0].spread_identity_residual.abs() < 1e-13);

    let mut changed = fixture.fixings();
    changed[0].approval = CbVwapRollingResetApproval::Deterministic { approved: false };
    let changed_problem = fixture.problem(&changed);
    rows[0].instrument = VwapPanelInstrument::Reset {
        problem: &changed_problem,
        prepared: &prepared,
    };
    let mismatched = PreparedVwapResetPanel {
        rows: &rows,
        config: &config,
    };
    assert!(matches!(
        attribute_vwap_reset_panel_basis(&mismatched, &fit),
        Err(CcbError::InvalidInput(message)) if message.contains("reset geometry changed")
    ));
}

#[test]
fn frozen_reset_evaluator_and_raw_panels_reject_changed_session_topology() {
    let fixture = ResetFixture::terminal_reset();
    let slices = [CbVwapRollingVolumeSlice {
        start_time: 0.2 / 365.0,
        end_time: 0.7 / 365.0,
        volume_rate: 730.0,
    }];
    let mut sessions = fixture.sessions.clone();
    sessions[19] = CbVwapRollingSession {
        date: fixture.valuation.add_days(1),
        realized: None,
        future_volume: &slices,
    };
    let mut fixings = fixture.fixings();
    fixings[0].sessions = &sessions;
    fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
        fixing_date: fixings[0].effective_date,
    };
    let problem = fixture.problem(&fixings);
    let mut numerics = fixture.numerics.clone();
    numerics.numerator1_nodes = vec![0.0, 4_000.0];
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &numerics).unwrap();
    let config = scalar_panel_config();
    let rows = [VwapPanelRow {
        row_id: "topology",
        instrument: VwapPanelInstrument::Reset {
            problem: &problem,
            prepared: &prepared,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 100.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &[],
        oas_reference: None,
    }];
    let fit = calibrate_vwap_reset_panel_joint(&PreparedVwapResetPanel {
        rows: &rows,
        config: &config,
    })
    .unwrap();
    for change in 0..4 {
        let mut changed_slices = slices.to_vec();
        let mut changed_sessions = sessions.clone();
        match change {
            0 => changed_sessions[0].date = changed_sessions[0].date.add_days(-1),
            1 => changed_slices.push(slices[0]),
            2 => changed_slices[0].end_time += 0.01 / 365.0,
            _ => changed_slices[0].volume_rate *= 100.0,
        }
        changed_sessions[19].future_volume = &changed_slices;
        let changed_fixings = [CbVwapRollingResetFixing {
            sessions: &changed_sessions,
            ..fixings[0]
        }];
        let changed = fixture.problem(&changed_fixings);
        assert!(matches!(
            price_cb_vwap_rolling_reset_with_tangents(
                &changed, &prepared, &CbVwapRollingResetTangentRequest { parameters: &[] },
            ),
            Err(CcbError::InvalidInput(message)) if message.contains(
                if change == 3 { "chart envelope" } else { "session topology" }
            )
        ));
        for reference_only in [false, true] {
            let rows = [VwapPanelRow {
                instrument: VwapPanelInstrument::Reset {
                    problem: if reference_only { &problem } else { &changed },
                    prepared: &prepared,
                },
                oas_reference: reference_only.then_some(VwapPanelOasReference {
                    problem: &changed,
                    prepared: &prepared,
                    bracket: (-0.01, 0.01),
                }),
                ..rows[0]
            }];
            assert!(prepare_vwap_reset_panel(&rows, &config).is_err());
            let raw = PreparedVwapResetPanel {
                rows: &rows,
                config: &config,
            };
            assert!(evaluate_vwap_reset_panel(&raw, &[0.0]).is_err());
            assert!(attribute_vwap_reset_panel_basis(&raw, &fit).is_err());
        }
    }
}

fn assert_reset_panel_fd(
    problem: &CbVwapRollingResetProblem<'_>,
    numerics: &CbVwapRollingResetNumerics,
    parameter: CbVwapRollingResetRiskParameter,
    z: f64,
) {
    let prepared = prepare_cb_vwap_rolling_reset(problem, numerics).unwrap();
    // Two loadings of the same primitive must add before relative-volume scaling.
    let loadings = [0.4, 0.6].map(|coefficient| VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(parameter),
        coefficient,
    });
    let rows = [VwapPanelRow {
        row_id: "reset-fd",
        instrument: VwapPanelInstrument::Reset {
            problem,
            prepared: &prepared,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    let config = scalar_panel_config();
    let panel = prepare_vwap_reset_panel(&rows, &config).unwrap();
    let h = 1e-5;
    let center = evaluate_vwap_reset_panel(&panel, &[z]).unwrap();
    let up = evaluate_vwap_reset_panel(&panel, &[z + h]).unwrap();
    let down = evaluate_vwap_reset_panel(&panel, &[z - h]).unwrap();
    assert!(!center.unavailable_lanes[0][0], "{parameter:?}");
    assert!(
        center.quote_jacobian[0][0].abs() > 1e-8,
        "inactive {parameter:?}"
    );
    for (ad, fd) in [
        (
            center.quote_jacobian[0][0],
            (up.native_quotes[0] - down.native_quotes[0]) / (2.0 * h),
        ),
        (
            center.cash_jacobian[0][0],
            (up.cash_components[0] - down.cash_components[0]) / (2.0 * h),
        ),
    ] {
        assert!(
            (ad - fd).abs() < 2e-6 * (1.0 + fd.abs()),
            "{parameter:?}: AD={ad}, FD={fd}"
        );
    }
}

#[test]
fn reset_fixing_local_primal_shifts_match_nonzero_coordinate_jacobians() {
    use CbVwapRollingResetRiskParameter as P;
    let mut fixture = ResetFixture::terminal_reset();
    fixture.sessions[19]
        .realized
        .as_mut()
        .unwrap()
        .turnover_amount = 70.0;
    for parameter in [
        P::InitialConversionPrice,
        P::AuditedBps { fixing: 0 },
        P::ContractualPriceFloor { fixing: 0 },
        P::CandidateFraction { fixing: 0 },
        P::ApprovalProbability { fixing: 0 },
        P::RealizedTurnover {
            fixing: 0,
            session: 0,
        },
        P::RealizedVolume {
            fixing: 0,
            session: 0,
        },
    ] {
        let mut fixings = fixture.fixings();
        fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: fixings[0].effective_date,
        };
        match parameter {
            P::AuditedBps { .. } => fixings[0].audited_bps = 85.0,
            P::ContractualPriceFloor { .. } => fixings[0].contractual_price_floor = 85.0,
            P::CandidateFraction { .. } => {
                fixings[0].candidate =
                    CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 }
            }
            _ => {}
        }
        assert_reset_panel_fd(
            &fixture.problem(&fixings),
            &fixture.numerics,
            parameter,
            0.02,
        );
    }
}

#[test]
fn reset_non_nominal_initial_ratio_stays_fixed_under_price_coordinates() {
    let mut fixture = ResetFixture::terminal_reset();
    let mut spec = fixture.contract.spec.spec.clone();
    spec.conversion.initial_ratio = 1.2;
    fixture.contract = resolve_contract(
        spec.validate().unwrap(),
        &fixture.contract.calendar,
        fixture.valuation,
        None,
    )
    .unwrap();
    let mut fixings = fixture.fixings();
    fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
        fixing_date: fixings[0].effective_date,
    };
    assert_reset_panel_fd(
        &fixture.problem(&fixings),
        &fixture.numerics,
        CbVwapRollingResetRiskParameter::InitialConversionPrice,
        0.2,
    );
}

#[test]
fn reset_future_volume_scale_uses_original_volume_and_local_tangent_chain() {
    let fixture = ResetFixture::terminal_reset();
    let slices = [CbVwapRollingVolumeSlice {
        start_time: 0.2 / 365.0,
        end_time: 0.7 / 365.0,
        volume_rate: 730.0,
    }];
    let mut sessions = fixture.sessions.clone();
    sessions[19] = CbVwapRollingSession {
        date: fixture.valuation.add_days(1),
        realized: None,
        future_volume: &slices,
    };
    let mut fixings = fixture.fixings();
    fixings[0].sessions = &sessions;
    fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
        fixing_date: fixings[0].effective_date,
    };
    let mut numerics = fixture.numerics.clone();
    numerics.numerator1_nodes = vec![0.0, 4_000.0];
    assert_reset_panel_fd(
        &fixture.problem(&fixings),
        &numerics,
        CbVwapRollingResetRiskParameter::FutureVolumeScale {
            fixing: 0,
            session: 19,
        },
        0.2,
    );
}

#[test]
fn reset_credit_and_pending_recovery_primal_shifts_match_jacobians() {
    use CbRollingDeliveryRiskParameter as R;
    let mut fixture = ResetFixture::terminal_reset();
    fixture.market.credit_curve = Some(
        CreditCurveSnapshot {
            reference_date: fixture.valuation,
            pillar_times: vec![1.0],
            hazard_rates: vec![0.2],
            recovery_rate: 0.4,
            extrapolation: CurveExtrapolation::FlatForward,
        }
        .validate()
        .unwrap(),
    );
    fixture.market.credit_recovery = Some(0.4);
    fixture.delivery.default_settlement =
        PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4);
    let mut spec = fixture.contract.spec.spec.clone();
    spec.conversion.settlement_lag_days = 2;
    spec.conversion_settlement.settlement_lag_days = 2;
    fixture.contract = resolve_contract(
        spec.validate().unwrap(),
        &fixture.contract.calendar,
        fixture.valuation,
        None,
    )
    .unwrap();
    let mut fixings = fixture.fixings();
    fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
        fixing_date: fixings[0].effective_date,
    };
    let problem = fixture.problem(&fixings);
    for parameter in [
        R::Market(JumpRiskParameter::ParallelHazard),
        R::Market(JumpRiskParameter::HazardPillar(0)),
        R::Market(JumpRiskParameter::Recovery),
        R::Market(JumpRiskParameter::DiscountPillar(0)),
        R::PendingRecovery,
    ] {
        assert_reset_panel_fd(
            &problem,
            &fixture.numerics,
            CbVwapRollingResetRiskParameter::Rolling(parameter),
            0.02,
        );
    }
}

#[test]
fn reset_owner_threshold_primal_updates_both_contract_and_resolved_events() {
    for owner in 0..3 {
        let mut fixture = ResetFixture::terminal_reset();
        let mut spec = fixture.contract.spec.spec.clone();
        spec.maturity_date = fixture.valuation.add_days(5);
        spec.conversion.window_start = spec.maturity_date;
        spec.conversion.window_end = spec.maturity_date;
        spec.resets[0].effective_date = spec.maturity_date;
        let trigger = Some(TriggerRule {
            threshold: 1.03,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::Skip,
            direction: TriggerDirection::AtMost,
        });
        match owner {
            0 => spec.issuer_calls.push(IssuerCallWindow {
                start_date: fixture.valuation.add_days(1),
                end_date: spec.maturity_date.add_days(-1),
                price: 100.0,
                notice_days: 0,
                hard_protection_until: None,
                trigger,
                clean_price: false,
                call_waivers: vec![],
            }),
            1 => spec.holder_puts.push(HolderPutWindow {
                start_date: fixture.valuation.add_days(1),
                end_date: spec.maturity_date.add_days(-1),
                price: 250.0,
                notice_days: 0,
                trigger,
                clean_price: false,
            }),
            _ => {
                spec.resets[0].trigger = trigger.map(|rule| TriggerRule {
                    threshold: 0.8,
                    window_days: 2,
                    ..rule
                });
            }
        }
        fixture.contract = resolve_contract(
            spec.validate().unwrap(),
            &fixture.contract.calendar,
            fixture.valuation,
            None,
        )
        .unwrap();
        fixture.numerics.projection = CbVwapRollingProjection::CellAverage;
        let mut fixings = fixture.fixings();
        fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: fixings[0].effective_date,
        };
        assert_reset_panel_fd(
            &fixture.problem(&fixings),
            &fixture.numerics,
            CbVwapRollingResetRiskParameter::Rolling(
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0),
            ),
            0.02,
        );
    }
}

#[test]
fn reset_loadings_reject_bad_indices_variants_and_financial_domains() {
    use CbRollingDeliveryRiskParameter as R;
    use CbVwapRollingResetRiskParameter as P;
    let fixture = ResetFixture::terminal_reset();
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let config = scalar_panel_config();
    for (parameter, z) in [
        (P::AuditedBps { fixing: 1 }, 0.0),
        (P::ContractualPriceFloor { fixing: 1 }, 0.0),
        (P::CandidateFraction { fixing: 0 }, 0.0),
        (P::ApprovalProbability { fixing: 1 }, 0.0),
        (
            P::RealizedTurnover {
                fixing: 0,
                session: 20,
            },
            0.0,
        ),
        (
            P::RealizedVolume {
                fixing: 1,
                session: 0,
            },
            0.0,
        ),
        (
            P::FutureVolumeScale {
                fixing: 0,
                session: 19,
            },
            0.0,
        ),
        (
            P::FutureVolumeScale {
                fixing: 0,
                session: 20,
            },
            0.0,
        ),
        (P::Rolling(R::OwnerThresholdMultiplier(0)), 0.0),
        (P::Rolling(R::PendingRecovery), 0.0),
        (
            P::Rolling(R::Market(JumpRiskParameter::HazardPillar(0))),
            0.0,
        ),
        (
            P::Rolling(R::Market(JumpRiskParameter::DiscountPillar(1))),
            0.0,
        ),
        (P::Rolling(R::Market(JumpRiskParameter::KouUpDecay)), 0.0),
        (P::ApprovalProbability { fixing: 0 }, 0.4),
        (
            P::RealizedVolume {
                fixing: 0,
                session: 0,
            },
            -1.0,
        ),
        (
            P::RealizedTurnover {
                fixing: 0,
                session: 0,
            },
            -100.0,
        ),
        (P::InitialConversionPrice, -100.0),
    ] {
        let loadings = [VwapPanelLoading {
            column: 0,
            parameter: VwapPanelParameter::Vwap(parameter),
            coefficient: 1.0,
        }];
        let rows = [VwapPanelRow {
            row_id: "invalid-reset-loading",
            instrument: VwapPanelInstrument::Reset {
                problem: &problem,
                prepared: &prepared,
            },
            quote: VwapPanelQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let mut config = config.clone();
        config.solver.physical_bounds[0].0 = -200.0;
        assert!(
            matches!(
                evaluate_vwap_reset_panel(
                    &PreparedVwapResetPanel {
                        rows: &rows,
                        config: &config
                    },
                    &[z],
                ),
                Err(CcbError::InvalidInput(_))
            ),
            "{parameter:?}"
        );
    }
}

#[test]
fn vwap_shadow_rollbacks_are_included_in_panel_and_report_work() {
    let fixture = ResetFixture::with_horizon(2);
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let parameter = CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot);
    let primal = price_cb_vwap_rolling_reset_with_tangents(
        &problem,
        &prepared,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();
    let shadow = price_cb_vwap_rolling_reset_with_tangents(
        &problem,
        &prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[parameter],
        },
    )
    .unwrap();
    assert_eq!(primal.dirty_value, shadow.dirty_value);
    assert!(shadow.transport_work > primal.transport_work);
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(parameter),
        coefficient: 1.0,
    }];
    let mut rows = [VwapPanelRow {
        row_id: "shadow-reset",
        instrument: VwapPanelInstrument::Reset {
            problem: &problem,
            prepared: &prepared,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: primal.dirty_value,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &[],
        oas_reference: None,
    }];
    let mut config = scalar_panel_config();
    let primal_work = evaluate_vwap_reset_panel(
        &PreparedVwapResetPanel {
            rows: &rows,
            config: &config,
        },
        &[0.0],
    )
    .unwrap()
    .work;
    rows[0].loadings = &loadings;
    let shadow_work = evaluate_vwap_reset_panel(
        &PreparedVwapResetPanel {
            rows: &rows,
            config: &config,
        },
        &[0.0],
    )
    .unwrap()
    .work;
    assert_eq!(primal_work[0], 1);
    assert_eq!(shadow_work[0], 2);
    assert!(shadow_work[1] > primal_work[1]);
    config.max_total_work = primal_work.iter().sum();
    assert!(matches!(
        evaluate_vwap_reset_panel(&PreparedVwapResetPanel { rows: &rows, config: &config }, &[0.0]),
        Err(CcbError::ResourceLimit(message)) if message == "VWAP panel work budget"
    ));
}

#[test]
fn joint_cross_sectional_calibration_smoke_recovers_a_planted_reset_quote() {
    let fixture = ResetFixture::new();
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared_reset = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility),
        )),
        coefficient: 1.0,
    }];
    let mut rows = vec![VwapPanelRow {
        row_id: "reset",
        instrument: VwapPanelInstrument::Reset {
            problem: &problem,
            prepared: &prepared_reset,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    let config = VwapPanelFitConfig {
        charts: vec![VwapPanelChart::Identity],
        solver: VwapPanelSolverConfig {
            initial_z: vec![0.2],
            physical_bounds: vec![(0.05, 0.6)],
            scales_x: vec![0.2],
            prior_center_x: vec![0.2],
            prior_precision_x: vec![0.0],
            huber_delta: None,
            max_iterations: 2,
            gradient_tolerance: 1.0e-9,
            step_tolerance: 1.0e-9,
            rank_tolerance: 1.0e-10,
            initial_damping: 1.0e-6,
        },
        quote_risk_method: VwapPanelRiskMethod::ExactSquareIft,
        quote_tolerance: 1.0e-7,
        max_condition: 1.0e12,
        inverse_backward_tolerance: 1.0e-7,
        max_rows: 1,
        max_total_work: 10_000_000,
    };
    let target = {
        let prepared = prepare_vwap_reset_panel(&rows, &config).unwrap();
        evaluate_vwap_reset_panel(&prepared, &[0.2])
            .unwrap()
            .native_quotes[0]
    };
    rows[0].quote = VwapPanelQuote::CashPerPosition {
        target,
        weight: 1.0,
        scale: 1.0,
    };
    let prepared = prepare_vwap_reset_panel(&rows, &config).unwrap();
    let fit = calibrate_vwap_reset_panel_joint(&prepared).unwrap();
    assert!(fit.converged);
    assert!((fit.fitted_x[0] - 0.2).abs() < 1.0e-7);
}

#[test]
fn fixed_marginal_common_rejects_infeasible_corners_and_preserves_issuer_survival() {
    let fixture = ResetFixture::new();
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![2.0],
            issuer_only: vec![0.20],
            underlying_only: vec![0.15],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let numerics = EbTwoNamePideConfig {
        spot_nodes: 3,
        log_half_width: 1.0,
        time_steps_per_year: 1,
        jump_nodes: 3,
        jump_tail_tolerance: 1.0e-8,
        poisson_tail_tolerance: 1.0e-6,
        max_uniformization_terms: 8,
        max_legal_states: 8,
        max_working_cells: 50_000,
        max_transport_work: 10_000_000,
        smoothing_width: 0.0,
        validate_refinement: false,
    };
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::FixedMarginalCommon { pillar: 0 },
        coefficient: 1.0,
    }];
    let rows = vec![VwapPanelRow {
        row_id: "issuer-survival",
        instrument: VwapPanelInstrument::Anchor {
            market: &fixture.market,
            model: &model,
            anchor: EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            },
            numerics: &numerics,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    let invalid_config = VwapPanelFitConfig {
        charts: vec![VwapPanelChart::Identity],
        solver: VwapPanelSolverConfig {
            initial_z: vec![0.25],
            physical_bounds: vec![(0.0, 0.25)],
            scales_x: vec![0.1],
            prior_center_x: vec![0.0],
            prior_precision_x: vec![0.0],
            huber_delta: None,
            max_iterations: 1,
            gradient_tolerance: 1.0e-8,
            step_tolerance: 1.0e-8,
            rank_tolerance: 1.0e-8,
            initial_damping: 1.0e-6,
        },
        quote_risk_method: VwapPanelRiskMethod::ExactSquareIft,
        quote_tolerance: 1.0e-7,
        max_condition: 1.0e12,
        inverse_backward_tolerance: 1.0e-7,
        max_rows: 1,
        max_total_work: 10_000_000,
    };
    let error = match prepare_vwap_reset_panel(&rows, &invalid_config) {
        Ok(_) => panic!("infeasible fixed-marginal box accepted"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("fixed-marginal hazard box"));

    let valid_config = VwapPanelFitConfig {
        charts: vec![VwapPanelChart::Identity],
        solver: VwapPanelSolverConfig {
            initial_z: vec![0.0],
            physical_bounds: vec![(0.0, 0.05)],
            scales_x: vec![0.05],
            prior_center_x: vec![0.0],
            prior_precision_x: vec![0.0],
            huber_delta: None,
            max_iterations: 1,
            gradient_tolerance: 1.0e-8,
            step_tolerance: 1.0e-8,
            rank_tolerance: 1.0e-8,
            initial_damping: 1.0e-6,
        },
        quote_risk_method: VwapPanelRiskMethod::ExactSquareIft,
        quote_tolerance: 1.0e-7,
        max_condition: 1.0e12,
        inverse_backward_tolerance: 1.0e-7,
        max_rows: 1,
        max_total_work: 10_000_000,
    };
    let prepared = prepare_vwap_reset_panel(&rows, &valid_config).unwrap();
    let at_zero = evaluate_vwap_reset_panel(&prepared, &[0.0]).unwrap();
    let at_shift = evaluate_vwap_reset_panel(&prepared, &[0.03]).unwrap();
    assert!((at_zero.native_quotes[0] - at_shift.native_quotes[0]).abs() < 1.0e-8);
}

#[test]
fn analytic_quote_and_cash_jacobians_match_fd_and_quote_risk_methods() {
    let fixture = ResetFixture::new();
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared_reset = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility),
        )),
        coefficient: 1.0,
    }];
    let rows = vec![VwapPanelRow {
        row_id: "jacobian-reset",
        instrument: VwapPanelInstrument::Reset {
            problem: &problem,
            prepared: &prepared_reset,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    for chart in [
        VwapPanelChart::Identity,
        VwapPanelChart::LogAbove { floor: 0.05 },
        VwapPanelChart::LogitBetween {
            lower: 0.05,
            upper: 0.6,
        },
    ] {
        let z = match chart {
            VwapPanelChart::Identity => 0.2,
            VwapPanelChart::LogAbove { .. } => (0.2 - 0.05_f64).ln(),
            VwapPanelChart::LogitBetween { .. } => ((0.2 - 0.05) / (0.6 - 0.2_f64)).ln(),
        };
        let config = VwapPanelFitConfig {
            charts: vec![chart],
            solver: VwapPanelSolverConfig {
                initial_z: vec![z],
                physical_bounds: vec![(0.05, 0.6)],
                scales_x: vec![0.2],
                prior_center_x: vec![0.2],
                prior_precision_x: vec![0.0],
                huber_delta: None,
                max_iterations: 1,
                gradient_tolerance: 1.0e-8,
                step_tolerance: 1.0e-8,
                rank_tolerance: 1.0e-8,
                initial_damping: 1.0e-6,
            },
            quote_risk_method: VwapPanelRiskMethod::ExactSquareIft,
            quote_tolerance: 1.0e-7,
            max_condition: 1.0e12,
            inverse_backward_tolerance: 1.0e-6,
            max_rows: 1,
            max_total_work: 10_000_000,
        };
        let prepared = prepare_vwap_reset_panel(&rows, &config).unwrap();
        let evaluation = evaluate_vwap_reset_panel(&prepared, &[z]).unwrap();
        let dx = match chart {
            VwapPanelChart::Identity => 1.0,
            VwapPanelChart::LogAbove { .. } => 0.2 - 0.05_f64,
            VwapPanelChart::LogitBetween { .. } => (0.2 - 0.05) * (0.6 - 0.2_f64) / (0.6 - 0.05),
        };
        let eps = 1.0e-4;
        let up = evaluate_vwap_reset_panel(&prepared, &[z + eps]).unwrap();
        let down = evaluate_vwap_reset_panel(&prepared, &[z - eps]).unwrap();
        let quote_fd = (up.native_quotes[0] - down.native_quotes[0]) / (2.0 * eps * dx);
        let cash_fd = (up.cash_components[0] - down.cash_components[0]) / (2.0 * eps * dx);
        assert!((evaluation.quote_jacobian[0][0] / dx - quote_fd).abs() < 1.0e-3);
        assert!((evaluation.cash_jacobian[0][0] / dx - cash_fd).abs() < 1.0e-3);

        let fit = VwapPanelFitReport {
            fitted_x: vec![0.2],
            model_quotes: vec![0.0],
            residuals: vec![0.0],
            quote_jacobian: vec![vec![evaluation.quote_jacobian[0][0] / dx]],
            cash_jacobian: vec![vec![evaluation.cash_jacobian[0][0] / dx]],
            singular_values: vec![1.0],
            effective_rank: 1,
            condition_number: 1.0,
            active_bounds: vec![false],
            branch_status: vec![DeliveryDerivativeStatus::SmoothBranch],
            unavailable_lanes: vec![vec![false]],
            objective: 0.0,
            converged: true,
            iterations: 0,
            primal_rollbacks: 0,
            transport_steps: 0,
            quote_risk: VwapPanelQuoteRisk {
                method: VwapPanelRiskMethod::ExactSquareIft,
                status: EbRollingPanelRiskStatus::Available,
                by_quote: None,
                singular_values: vec![1.0],
                effective_rank: 1,
                relative_backward_residual: 0.0,
            },
        };
        for method in [
            VwapPanelRiskMethod::ExactSquareIft,
            VwapPanelRiskMethod::ScaledWeightedPseudoinverse,
            VwapPanelRiskMethod::FrozenWeightGaussNewton { ridge: 1.0e-8 },
        ] {
            let method_config = VwapPanelFitConfig {
                charts: config.charts.clone(),
                solver: config.solver.clone(),
                quote_risk_method: method,
                quote_tolerance: config.quote_tolerance,
                max_condition: config.max_condition,
                inverse_backward_tolerance: config.inverse_backward_tolerance,
                max_rows: config.max_rows,
                max_total_work: config.max_total_work,
            };
            let method_prepared = PreparedVwapResetPanel {
                rows: prepared.rows,
                config: &method_config,
            };
            let mut fit = fit.clone();
            fit.quote_risk.method = method;
            let risk = checked_vwap_reset_panel_quote_risk(&method_prepared, &fit).unwrap();
            assert_eq!(risk.status, EbRollingPanelRiskStatus::Available);
            assert!(risk.by_quote.is_some());
            assert!(risk.relative_backward_residual <= config.inverse_backward_tolerance);
        }

        if matches!(chart, VwapPanelChart::Identity) {
            let attribution = attribute_vwap_reset_panel_basis_with_stage_numerics(
                &prepared,
                &fit,
                (-1.0, 1.0),
                std::slice::from_ref(&fixture.numerics),
                &mut [0, 0],
            )
            .unwrap();
            assert_eq!(attribution.rows.len(), 1);
            let row = &attribution.rows[0];
            assert!(row.dirty_stage_values.iter().all(|value| value.is_finite()));
            assert!(
                row.debt_equivalent_oas
                    .iter()
                    .all(|value| value.is_finite())
            );
            assert!(row.price_identity_residual.abs() < 1.0e-13);
            assert!(row.spread_identity_residual.abs() < 1.0e-13);
        }
    }
}

fn scalar_panel_config() -> VwapPanelFitConfig {
    VwapPanelFitConfig {
        charts: vec![VwapPanelChart::Identity],
        solver: VwapPanelSolverConfig {
            initial_z: vec![0.0],
            physical_bounds: vec![(-0.04, 0.4)],
            scales_x: vec![1.0],
            prior_center_x: vec![0.0],
            prior_precision_x: vec![0.0],
            huber_delta: None,
            max_iterations: 1,
            gradient_tolerance: 1.0e-12,
            step_tolerance: 1.0e-12,
            rank_tolerance: 1.0e-12,
            initial_damping: 0.5,
        },
        quote_risk_method: VwapPanelRiskMethod::ExactSquareIft,
        quote_tolerance: 1.0e-9,
        max_condition: 1.0e12,
        inverse_backward_tolerance: 1.0e-9,
        max_rows: 2,
        max_total_work: 10_000_000,
    }
}

#[test]
fn gauss_newton_damping_preserves_positive_subunit_hessian_diagonals() {
    let fixture = ResetFixture::new();
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![2.0],
            issuer_only: vec![0.20],
            underlying_only: vec![0.15],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let numerics = EbTwoNamePideConfig::default();
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::HazardPillar(0)),
        )),
        coefficient: 1.0,
    }];
    let rows = [VwapPanelRow {
        row_id: "subunit-diagonal",
        instrument: VwapPanelInstrument::Anchor {
            market: &fixture.market,
            model: &model,
            anchor: EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            },
            numerics: &numerics,
        },
        quote: VwapPanelQuote::CashPerPosition {
            target: (-0.35_f64).exp(),
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    for precision in [0.0, 0.05] {
        let mut config = scalar_panel_config();
        config.solver.prior_precision_x[0] = precision;
        config.solver.prior_center_x[0] = 0.02;
        let prepared = prepare_vwap_reset_panel(&rows, &config).unwrap();
        let initial = evaluate_vwap_reset_panel(&prepared, &[0.0]).unwrap();
        let jacobian = initial.quote_jacobian[0][0];
        assert!((jacobian + (-0.25_f64).exp()).abs() < 1.0e-14);
        let h0 = jacobian * jacobian + precision;
        assert!(h0 > 0.0 && h0 < 1.0);
        let gradient = jacobian * initial.residuals[0] - precision * 0.02;
        let expected_step = -gradient / (h0 * (1.0 + config.solver.initial_damping));
        let floored_step = -gradient / (h0 + config.solver.initial_damping);
        assert!((expected_step - floored_step).abs() > 1.0e-3);

        let candidate = evaluate_vwap_reset_panel(&prepared, &[expected_step]).unwrap();
        let fit = calibrate_vwap_reset_panel_joint(&prepared).unwrap();
        assert!(fit.objective < initial.objective);
        assert!((fit.fitted_x[0] - expected_step).abs() < 1.0e-12);
        assert_eq!(fit.primal_rollbacks, initial.work[0] + candidate.work[0]);
        assert_eq!(fit.transport_steps, initial.work[1] + candidate.work[1]);
    }
}

#[test]
fn gauss_newton_rejects_overflowed_column_norms_and_damping() {
    let fixture = ResetFixture::new();
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![2.0],
            issuer_only: vec![0.20],
            underlying_only: vec![0.15],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let numerics = EbTwoNamePideConfig::default();
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::HazardPillar(0)),
        )),
        coefficient: 1.0,
    }];
    for (quote_scale, precision, prior_scale, damping) in [
        (1.0e-155, 0.0, 1.0, 0.5),     // Quote column square.
        (1.0, 1.0e308, 0.5, 0.5),      // Prior column square.
        (1.0e-154, 1.6e308, 1.0, 0.5), // Sum of finite squares.
        (1.0, 1.0e308, 1.0, 2.0),      // Damping times finite H0.
    ] {
        let rows = [VwapPanelRow {
            row_id: "overflowed-system",
            instrument: VwapPanelInstrument::Anchor {
                market: &fixture.market,
                model: &model,
                anchor: EbTwoNameAnchor::Survival {
                    name: EbCreditName::Issuer,
                    time: 1.0,
                },
                numerics: &numerics,
            },
            quote: VwapPanelQuote::CashPerPosition {
                target: (-0.35_f64).exp(),
                weight: 1.0,
                scale: quote_scale,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let mut config = scalar_panel_config();
        config.solver.prior_precision_x[0] = precision;
        config.solver.scales_x[0] = prior_scale;
        config.solver.initial_damping = damping;
        let prepared = prepare_vwap_reset_panel(&rows, &config).unwrap();
        let initial = evaluate_vwap_reset_panel(&prepared, &[0.0]).unwrap();
        let column = [
            initial.quote_jacobian[0][0] / quote_scale,
            precision.sqrt() / prior_scale,
        ];
        assert!(column.iter().all(|value| value.is_finite()));
        assert!(initial.residuals[0].is_finite());
        assert!(initial.objective.is_finite());
        let h0 = column.iter().map(|value| value * value).sum::<f64>();
        assert!(h0.is_infinite() || (damping * h0).sqrt().is_infinite());
        assert!(matches!(
            calibrate_vwap_reset_panel_joint(&prepared),
            Err(CcbError::NonFiniteResult)
        ));

        // Reject after the initial evaluation, without spending a trial rollback.
        config.max_total_work = initial.work.iter().sum();
        let prepared = PreparedVwapResetPanel {
            rows: &rows,
            config: &config,
        };
        assert!(matches!(
            calibrate_vwap_reset_panel_joint(&prepared),
            Err(CcbError::NonFiniteResult)
        ));
    }
}

#[test]
fn rejected_oas_trials_retain_partial_row_work_and_enforce_cumulative_budget() {
    let mut fixture = ResetFixture::with_horizon(1);
    fixture.numerics.strike_nodes = vec![50.0, 160.0];
    fixture.numerics.max_tangent_lanes = 1;
    fixture.numerics.poisson_tail_tolerance = 1.0e-6;
    fixture.market.spot = 80.0;
    let surface = fixture.market.equity_surface.as_mut().unwrap();
    surface.spot = 80.0;
    surface.flat_volatility = 0.0;
    fixture.market.discount_curve.discounts.fill(1.0);
    fixture
        .market
        .borrow_curve
        .as_mut()
        .unwrap()
        .values
        .fill(0.0);
    // Keep an active terminal reset and the twenty contractual fixings, but
    // omit unrelated interim exercise dates and continuation strike rollbacks.
    let mut spec = fixture.contract.spec.spec.clone();
    spec.issuer_calls.clear();
    spec.holder_puts.clear();
    spec.resets[0].effective_date = spec.maturity_date;
    spec.conversion.window_start = spec.maturity_date;
    fixture.contract = resolve_contract(
        spec.validate().unwrap(),
        &fixture.contract.calendar,
        fixture.valuation,
        None,
    )
    .unwrap();
    let mut fixings = fixture.fixings();
    fixings[0].anchor = CbVwapRollingFixingAnchor::ContractualDate {
        fixing_date: fixings[0].effective_date,
    };
    let problem = fixture.problem(&fixings);
    let prepared_reset = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::LiquidityOas,
        )),
        coefficient: 1.0,
    }];
    let instrument = VwapPanelInstrument::Reset {
        problem: &problem,
        prepared: &prepared_reset,
    };
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.1],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let anchor_numerics = EbTwoNamePideConfig::default();
    let rows = [
        VwapPanelRow {
            row_id: "priced-prefix",
            instrument: VwapPanelInstrument::Anchor {
                market: &fixture.market,
                model: &model,
                anchor: EbTwoNameAnchor::Survival {
                    name: EbCreditName::Issuer,
                    time: 1.0,
                },
                numerics: &anchor_numerics,
            },
            quote: VwapPanelQuote::CashPerPosition {
                target: 0.0,
                weight: 0.0,
                scale: 1.0,
            },
            loadings: &[],
            oas_reference: None,
        },
        VwapPanelRow {
            row_id: "oas-bracket",
            instrument,
            quote: VwapPanelQuote::Bond {
                quote: CalibrationQuote {
                    target: 1.01,
                    bid: None,
                    ask: None,
                    weight: 1.0,
                    convention: QuoteConvention::Oas,
                    stale: false,
                    limit_hit: false,
                },
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: Some(VwapPanelOasReference {
                problem: &problem,
                prepared: &prepared_reset,
                bracket: (0.0, 0.01),
            }),
        },
    ];
    let mut config = scalar_panel_config();
    // The first step is outside the bracket; tenfold damping lands exactly
    // on its upper endpoint, without redundant scalar-root iterations.
    config.solver.initial_damping = 10.0;
    let initial = {
        let prepared = prepare_vwap_reset_panel(&rows, &config).unwrap();
        evaluate_vwap_reset_panel(&prepared, &[0.0]).unwrap()
    };
    let prepared = PreparedVwapResetPanel {
        rows: &rows,
        config: &config,
    };
    // The inversion reuses Brent's two endpoint probes. Only the converged
    // spread gets a tangent. The prefix and the priced row each cost one.
    let interior = evaluate_vwap_reset_panel(&prepared, &[0.005]).unwrap();
    assert!((interior.native_quotes[1] - 0.005).abs() < 1e-11);
    assert!((interior.quote_jacobian[1][0] - 1.0).abs() < 1e-10);
    let mut probes = 0;
    ql_math::try_brent_solve(
        |z| {
            probes += 1;
            let mut reference = CbVwapRollingResetProblem { ..problem };
            reference.spreads.liquidity_oas += z;
            let value = price_cb_vwap_rolling_reset_with_tangents(
                &reference,
                &prepared_reset,
                &CbVwapRollingResetTangentRequest { parameters: &[] },
            )?;
            Ok(value.dirty_value - interior.dirty_cash_values[1])
        },
        0.0,
        0.01,
        1e-12,
        128,
        |_| CcbError::NonFiniteResult,
    )
    .unwrap();
    assert_eq!(interior.work[0], probes + 3);
    let trial = -initial.residuals[1]
        / (initial.quote_jacobian[1][0] * (1.0 + config.solver.initial_damping));
    assert!(matches!(
        evaluate_vwap_reset_panel(&prepared, &[trial]),
        Err(CcbError::InvalidInput(message)) if message.contains("outside its bracket")
    ));
    let fit = calibrate_vwap_reset_panel_joint(&prepared).unwrap();
    assert!(!fit.converged);
    assert_eq!(fit.fitted_x, [0.0]);
    assert_eq!(fit.objective, initial.objective);
    // The rejected trial prices the prefix, OAS row and both endpoints.
    assert_eq!(fit.primal_rollbacks, initial.work[0] + 4);
    assert!(fit.transport_steps > initial.work[1]);
    let first_trial_work = [fit.primal_rollbacks, fit.transport_steps];

    config.solver.max_iterations = 2;
    let prepared = PreparedVwapResetPanel {
        rows: &rows,
        config: &config,
    };
    let damping = config.solver.initial_damping * 10.0;
    let trial = -initial.residuals[1] / (initial.quote_jacobian[1][0] * (1.0 + damping));
    let accepted = evaluate_vwap_reset_panel(&prepared, &[trial]).unwrap();
    let fit = calibrate_vwap_reset_panel_joint(&prepared).unwrap();
    assert!(fit.objective < initial.objective);
    assert!((fit.fitted_x[0] - trial).abs() < 1.0e-12);
    assert_eq!(fit.primal_rollbacks, first_trial_work[0] + accepted.work[0]);
    assert_eq!(fit.transport_steps, first_trial_work[1] + accepted.work[1]);

    config.solver.max_iterations = 1;
    let first_trial_total = first_trial_work.iter().sum::<usize>();
    for budget in [initial.work.iter().sum(), first_trial_total - 1] {
        config.max_total_work = budget;
        let prepared = PreparedVwapResetPanel {
            rows: &rows,
            config: &config,
        };
        assert!(matches!(
            calibrate_vwap_reset_panel_joint(&prepared),
            Err(CcbError::ResourceLimit(message)) if message == "VWAP panel work budget"
        ));
    }
    config.max_total_work = first_trial_total;
    let prepared = PreparedVwapResetPanel {
        rows: &rows,
        config: &config,
    };
    let fit = calibrate_vwap_reset_panel_joint(&prepared).unwrap();
    assert_eq!(
        [fit.primal_rollbacks, fit.transport_steps],
        first_trial_work
    );
    config.solver.max_iterations = 2;
    let prepared = PreparedVwapResetPanel {
        rows: &rows,
        config: &config,
    };
    assert!(matches!(
        calibrate_vwap_reset_panel_joint(&prepared),
        Err(CcbError::ResourceLimit(message)) if message == "VWAP panel work budget"
    ));
}

#[test]
fn checked_delivery_inverse_accepts_measured_residual_below_the_old_cutoff() {
    let mut fixture = ResetFixture::new();
    fixture.market.spot = 200.0;
    let surface = fixture.market.equity_surface.as_mut().unwrap();
    surface.spot = 200.0;
    surface.flat_volatility = 0.0;
    fixture.market.discount_curve.discounts.fill(1.0);
    fixture
        .market
        .borrow_curve
        .as_mut()
        .unwrap()
        .values
        .fill(0.02);
    let contracts = [2, 7].map(|days| {
        let mut spec = fixture.contract.spec.spec.clone();
        spec.issuer_calls.clear();
        spec.holder_puts.clear();
        spec.resets.clear();
        spec.maturity_date = fixture.valuation.add_days(days);
        spec.conversion.window_start = spec.maturity_date;
        spec.conversion.window_end = spec.maturity_date;
        spec.conversion.mandatory_conversion_date = Some(spec.maturity_date);
        spec.conversion_settlement.settlement_lag_days = 2;
        resolve_contract(
            spec.validate().unwrap(),
            &fixture.contract.calendar,
            fixture.valuation,
            None,
        )
        .unwrap()
    });
    let loadings = [
        DeliveryParameterLoading {
            column: 0,
            parameter: DeliveryFitParameter::LiquidityOas,
            coefficient: 1.0,
        },
        DeliveryParameterLoading {
            column: 1,
            parameter: DeliveryFitParameter::DeliveryBorrow,
            coefficient: 1.0,
        },
    ];
    let planted = [-0.01, 0.07];
    let mut jacobian = Vec::new();
    let rows: Vec<_> = contracts
        .iter()
        .map(|contract| {
            let delivery = resolve_conversion_delivery(
                contract,
                contract.spec.spec.maturity_date,
                1.0,
                200.0,
                &fixture.delivery,
            )
            .unwrap();
            let time = (delivery.settlement_date - fixture.valuation) as f64 / 365.0;
            let lag = (delivery.settlement_date - delivery.election_date) as f64 / 365.0;
            let target = 200.0 * (-(0.02 + planted[0]) * time - planted[1] * lag).exp();
            jacobian.push([-target * time, -target * lag]);
            CbDeliveryPanelRow {
                contract,
                market: &fixture.market,
                jumps: None,
                delivery: &fixture.delivery,
                clauses: &fixture.clauses,
                claim: DeliveryPanelClaim::LiveConvertible,
                quote: DeliveryFitQuote::CashPerPosition {
                    target,
                    weight: 1.0,
                    scale: 1.0,
                },
                spreads: DeliverySpreads {
                    include_pending_share_oas: true,
                    ..Default::default()
                },
                loadings: &loadings,
                oas_reference: None,
            }
        })
        .collect();
    let mut config = CheckedCbDeliveryOasBorrowConfig {
        base: CbDeliveryOasBorrowConfig {
            initial: planted,
            bounds: [(-0.1, 0.2); 2],
            gradient_tolerance: 1.0e-10,
            ..Default::default()
        },
        inverse_backward_tolerance: 1.0e-14,
        ..Default::default()
    };
    config.base.pide.afv.spot_nodes = 15;
    config.base.pide.afv.time_steps = 8;
    config.base.pide.afv.smoothing_width = 0.0;
    config.base.pide.risk.include_greeks = false;
    let fit = checked_solve_cb_delivery_oas_and_implied_borrow(&rows, &config).unwrap();
    assert!(fit.converged && fit.identifiable);
    let inverse = fit.quote_sensitivities.unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let left = (0..2).map(|k| jacobian[i][k] * inverse[j][k]).sum::<f64>();
            let right = (0..2).map(|k| inverse[k][i] * jacobian[k][j]).sum::<f64>();
            assert!((left - f64::from(i == j)).abs() < 1.0e-10);
            assert!((right - f64::from(i == j)).abs() < 1.0e-10);
        }
    }
    for fixed in 0..2 {
        config.base.fixed = [None; 2];
        config.base.fixed[fixed] = Some(planted[fixed]);
        let fit = checked_solve_cb_delivery_oas_and_implied_borrow(&rows[..1], &config).unwrap();
        let inverse = fit.quote_sensitivities.unwrap();
        assert_eq!(inverse[0][fixed], 0.0);
        assert!((jacobian[0][1 - fixed] * inverse[0][1 - fixed] - 1.0).abs() < 1.0e-10);
    }
}

#[test]
fn w16_historically_amortized_spot_and_initial_k_loadings_are_continuous() {
    let mut fixture = ResetFixture::terminal_reset();
    let mut spec = fixture.contract.spec.spec.clone();
    spec.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: fixture.valuation.add_days(-1),
            fraction: 0.5,
            source_id: "historical-amortization".into(),
        });
    let actions = spec.corporate_actions.clone();
    let history = CbHistoricalState {
        closes: &[],
        corporate_actions: &actions,
        observed_at: Timestamp("2024-01-03T16:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    };
    fixture.contract = resolve_contract(
        spec.validate().unwrap(),
        &fixture.contract.calendar,
        fixture.valuation,
        Some(&history),
    )
    .unwrap();
    assert_eq!(fixture.contract.state.outstanding_principal, 50.0);
    assert!((fixture.contract.state.conversion_ratio - 50.0 / 97.0).abs() < 1e-14);
    let mut fixings = fixture.fixings();
    fixings[0].approval = CbVwapRollingResetApproval::Deterministic { approved: false };
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    for parameter in [
        CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot),
        CbVwapRollingResetRiskParameter::InitialConversionPrice,
    ] {
        let loadings = [VwapPanelLoading {
            column: 0,
            parameter: VwapPanelParameter::Vwap(parameter),
            coefficient: 1.0,
        }];
        let rows = [VwapPanelRow {
            row_id: "amortized",
            instrument: VwapPanelInstrument::Reset {
                problem: &problem,
                prepared: &prepared,
            },
            quote: VwapPanelQuote::CashPerPosition {
                target: 0.0,
                scale: 1.0,
                weight: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let config = scalar_panel_config();
        let p = prepare_vwap_reset_panel(&rows, &config).unwrap();
        let zero = evaluate_vwap_reset_panel(&p, &[0.0]).unwrap();
        let nearby = evaluate_vwap_reset_panel(&p, &[1e-9]).unwrap();
        assert!((zero.native_quotes[0] - nearby.native_quotes[0]).abs() < 1e-5);
    }
}

fn with_survival_row(run: impl FnOnce(VwapPanelRow<'_>, VwapPanelFitConfig)) {
    let fixture = ResetFixture::new();
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![2.0],
            issuer_only: vec![0.20],
            underlying_only: vec![0.15],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let numerics = EbTwoNamePideConfig::default();
    let loadings = [VwapPanelLoading {
        column: 0,
        parameter: VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::HazardPillar(0)),
        )),
        coefficient: 1.0,
    }];
    run(
        VwapPanelRow {
            row_id: "survival",
            instrument: VwapPanelInstrument::Anchor {
                market: &fixture.market,
                model: &model,
                anchor: EbTwoNameAnchor::Survival {
                    name: EbCreditName::Issuer,
                    time: 1.0,
                },
                numerics: &numerics,
            },
            quote: VwapPanelQuote::CashPerPosition {
                target: (-0.25_f64).exp(),
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        },
        scalar_panel_config(),
    );
}

#[test]
fn vwap_anchor_admission_charges_the_primal_evaluation() {
    with_survival_row(|row, mut cfg| {
        let rows = [row];
        let mut work = [0, 0];
        let panel = prepare_vwap_reset_panel_with_work(&rows, &cfg, &mut work).unwrap();
        let evaluation = evaluate_vwap_reset_panel(&panel, &[0.0]).unwrap();
        assert_eq!(work, evaluation.work.map(|x| x as u64));
        cfg.max_total_work = 2;
        let mut used = [2, 0];
        assert!(matches!(
            prepare_vwap_reset_panel_with_work(&rows, &cfg, &mut used),
            Err(CcbError::ResourceLimit(_))
        ));
    });
}

#[test]
fn public_vwap_panel_rechecks_solver_and_row_admission_before_pricing() {
    with_survival_row(|row, config| {
        let rows = [row];
        let fit =
            calibrate_vwap_reset_panel_joint(&prepare_vwap_reset_panel(&rows, &config).unwrap())
                .unwrap();
        for change in 0..8 {
            let mut cfg = config.clone();
            match change {
                0 => cfg.solver.physical_bounds.clear(),
                1 => cfg.solver.scales_x.clear(),
                2 => cfg.solver.prior_precision_x.clear(),
                3 => cfg.solver.prior_center_x.clear(),
                4 => cfg.solver.max_iterations = 0,
                5 => cfg.solver.initial_z[0] = 1.0,
                6 => cfg.solver.scales_x[0] = -1.0,
                _ => cfg.max_rows = 0,
            }
            let raw = PreparedVwapResetPanel {
                rows: &rows,
                config: &cfg,
            };
            assert!(prepare_vwap_reset_panel(&rows, &cfg).is_err());
            assert!(evaluate_vwap_reset_panel(&raw, &[0.0]).is_err());
            assert!(calibrate_vwap_reset_panel_joint(&raw).is_err());
            assert!(checked_vwap_reset_panel_quote_risk(&raw, &fit).is_err());
            assert!(attribute_vwap_reset_panel_basis(&raw, &fit).is_err());
        }
        let invalid = [VwapPanelRow {
            row_id: "",
            ..rows[0]
        }];
        let raw = PreparedVwapResetPanel {
            rows: &invalid,
            config: &config,
        };
        assert!(evaluate_vwap_reset_panel(&raw, &[0.0]).is_err());
    });
}

#[test]
fn vwap_quote_risk_rejects_stale_fit_inputs_and_ignores_diagnostic_quotes() {
    with_survival_row(|row, config| {
        let diagnostic = VwapPanelRow {
            row_id: "diagnostic",
            quote: VwapPanelQuote::CashPerPosition {
                target: 0.5,
                weight: 0.0,
                scale: 1.0,
            },
            ..row
        };
        let rows = [diagnostic, row];
        let panel = prepare_vwap_reset_panel(&rows, &config).unwrap();
        let fit = calibrate_vwap_reset_panel_joint(&panel).unwrap();
        let risk = checked_vwap_reset_panel_quote_risk(&panel, &fit).unwrap();
        assert_eq!(risk.status, EbRollingPanelRiskStatus::Available);
        let inverse = risk.by_quote.unwrap();
        assert_eq!(inverse[0], [0.0]);
        assert!((inverse[1][0] + 0.25_f64.exp()).abs() < 1e-13);
        for change in 0..6 {
            let mut bad = fit.clone();
            bad.primal_rollbacks = 0;
            match change {
                0 => bad.residuals[1] = 1.0,
                1 => bad.quote_jacobian[1][0] = 42.0,
                2 => bad.fitted_x[0] = 0.04,
                3 => bad.active_bounds[0] = true,
                4 => {
                    bad.model_quotes[0] = 0.5;
                    bad.residuals[0] = 0.0;
                }
                _ => bad.branch_status[1] = DeliveryDerivativeStatus::InterpolationKnot,
            }
            assert!(checked_vwap_reset_panel_quote_risk(&panel, &bad).is_err());
        }
    });
}

#[test]
fn vwap_quote_risk_preserves_partial_rank_and_pinned_physical_derivatives() {
    with_survival_row(|row, mut cfg| {
        cfg.solver.initial_z.push(0.0);
        cfg.solver.physical_bounds = vec![(-0.02, 0.2); 2];
        cfg.solver.scales_x.push(1.0);
        cfg.solver.prior_center_x.push(0.0);
        cfg.solver.prior_precision_x.push(0.0);
        let loads = [
            row.loadings[0],
            VwapPanelLoading {
                column: 1,
                ..row.loadings[0]
            },
        ];
        let rows = [
            VwapPanelRow {
                loadings: &loads,
                ..row
            },
            VwapPanelRow {
                row_id: "duplicate",
                loadings: &loads,
                ..row
            },
        ];
        let panel = prepare_vwap_reset_panel(&rows, &cfg).unwrap();
        let fit = calibrate_vwap_reset_panel_joint(&panel).unwrap();
        assert_eq!(fit.effective_rank, 1);
        assert_eq!(
            fit.quote_risk.status,
            EbRollingPanelRiskStatus::RankDeficient
        );
        assert_eq!(fit.quote_risk.effective_rank, 1);
        let mut bad = fit;
        bad.primal_rollbacks = 0;
        bad.branch_status[0] = DeliveryDerivativeStatus::InterpolationKnot;
        assert!(checked_vwap_reset_panel_quote_risk(&panel, &bad).is_err());

        cfg.solver.physical_bounds[1] = (0.0, 0.0);
        let panel = prepare_vwap_reset_panel(&rows[..1], &cfg).unwrap();
        let e = evaluate_vwap_reset_panel(&panel, &[0.0, 0.1]).unwrap();
        assert_eq!(e.quote_jacobian[0][1], 0.0);
        assert_eq!(e.cash_jacobian[0][1], 0.0);
        let fit = calibrate_vwap_reset_panel_joint(&panel).unwrap();
        assert!((fit.quote_jacobian[0][1] + (-0.25_f64).exp()).abs() < 1e-14);
        assert_eq!(fit.quote_risk.by_quote.unwrap()[0][1], 0.0);
    });
}

#[test]
fn vwap_reset_combines_affine_shifts_across_columns_before_pricing() {
    let fixture = ResetFixture::terminal_reset();
    let fixings = fixture.fixings();
    let problem = fixture.problem(&fixings);
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &fixture.numerics).unwrap();
    let mut cfg = scalar_panel_config();
    cfg.solver.initial_z = vec![0.0; 3];
    cfg.solver.physical_bounds = vec![(0.0, 1.1); 3];
    cfg.solver.scales_x = vec![1.0; 3];
    cfg.solver.prior_center_x = vec![0.0; 3];
    cfg.solver.prior_precision_x = vec![0.0; 3];
    for parameter in [
        CbVwapRollingResetRiskParameter::InitialConversionPrice,
        CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: 0 },
        CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
            JumpRiskParameter::ParallelRate,
        )),
    ] {
        let eval = |coefficients: [f64; 3]| {
            let loads = [0, 1, 2].map(|column| VwapPanelLoading {
                column,
                parameter: VwapPanelParameter::Vwap(parameter),
                coefficient: coefficients[column],
            });
            let rows = [VwapPanelRow {
                row_id: "reset",
                instrument: VwapPanelInstrument::Reset {
                    problem: &problem,
                    prepared: &prepared,
                },
                quote: VwapPanelQuote::CashPerPosition {
                    target: 0.0,
                    weight: 1.0,
                    scale: 1.0,
                },
                loadings: &loads,
                oas_reference: None,
            }];
            evaluate_vwap_reset_panel(&prepare_vwap_reset_panel(&rows, &cfg).unwrap(), &[1.0; 3])
                .unwrap()
        };
        let expected = eval([0.0, 0.125, 0.0]);
        let actual = eval([1e16, 0.125, -1e16]);
        assert_eq!(
            actual.native_quotes, expected.native_quotes,
            "{parameter:?}"
        );
        assert_eq!(actual.quote_jacobian[0][1], expected.quote_jacobian[0][1]);
    }
}

#[test]
fn vwap_fit_rejects_stale_spectrum_and_embedded_risk_before_basis() {
    with_survival_row(|row, config| {
        let rows = [row];
        let panel = prepare_vwap_reset_panel(&rows, &config).unwrap();
        let fit = calibrate_vwap_reset_panel_joint(&panel).unwrap();
        for change in 0..4 {
            let mut bad = fit.clone();
            match change {
                0 => bad.effective_rank = 0,
                1 => bad.singular_values[0] *= 2.0,
                2 => bad.condition_number = f64::NAN,
                _ => bad.quote_risk.by_quote.as_mut().unwrap()[0][0] = 42.0,
            }
            assert!(
                attribute_vwap_reset_panel_basis(&panel, &bad).is_err(),
                "basis {change}"
            );
            if change < 3 {
                assert!(
                    checked_vwap_reset_panel_quote_risk(&panel, &bad).is_err(),
                    "risk {change}"
                );
            }
        }
        let mut synthetic = fit;
        synthetic.quote_risk.by_quote = None;
        synthetic.primal_rollbacks = 0;
        synthetic.transport_steps = 0;
        synthetic.iterations = 0;
        synthetic.quote_jacobian[0][0] = 5.0;
        assert!(attribute_vwap_reset_panel_basis(&panel, &synthetic).is_err());
    });
}

#[test]
fn vwap_basis_treats_the_opening_coupon_as_immediate_cash() {
    let mut reference: Option<([f64; 7], [f64; 7])> = None;
    for rate in [0.0, 0.01] {
        let mut f = ResetFixture::terminal_reset();
        let today = f.contract.valuation_date;
        let mut s = f.contract.spec.spec.clone();
        let opening = CouponPeriod {
            start_date: s.issue_date,
            end_date: today,
            payment_date: today,
            kind: CouponKind::Fixed { rate },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        };
        let maturity = CouponPeriod {
            start_date: today,
            end_date: s.maturity_date,
            payment_date: s.maturity_date,
            kind: CouponKind::Fixed { rate: 0.0 },
            ..opening.clone()
        };
        s.coupons = vec![opening, maturity];
        f.contract =
            resolve_contract(s.validate().unwrap(), &f.contract.calendar, today, None).unwrap();
        let fixings = f.fixings();
        let p = f.problem(&fixings);
        let prepared = prepare_cb_vwap_rolling_reset(&p, &f.numerics).unwrap();
        let rows = [VwapPanelRow {
            row_id: "coupon",
            instrument: VwapPanelInstrument::Reset {
                problem: &p,
                prepared: &prepared,
            },
            quote: VwapPanelQuote::CashPerPosition {
                target: 0.0,
                scale: 1.0,
                weight: 1.0,
            },
            loadings: &[],
            oas_reference: None,
        }];
        let mut cfg = scalar_panel_config();
        cfg.solver.physical_bounds[0] = (0.0, 0.0);
        let panel = prepare_vwap_reset_panel(&rows, &cfg).unwrap();
        let fit = calibrate_vwap_reset_panel_joint(&panel).unwrap();
        let b = attribute_vwap_reset_panel_basis_with_stage_numerics(
            &panel,
            &fit,
            (-1000.0, 1000.0),
            std::slice::from_ref(&f.numerics),
            &mut [0, 0],
        )
        .unwrap();
        let a = &b.rows[0];
        if let Some((prices, spreads)) = reference {
            for i in 0..7 {
                assert!((a.dirty_stage_values[i] - prices[i] - 1.0).abs() < 1e-10);
                assert!((a.debt_equivalent_oas[i] - spreads[i]).abs() < 1e-10);
            }
        }
        reference = Some((a.dirty_stage_values, a.debt_equivalent_oas));
    }
}
