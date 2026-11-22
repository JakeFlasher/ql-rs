use ccb::*;
use ql_ad::{Dual, Dual2, Real};
use ql_time::Date;
use std::collections::{BTreeMap, BTreeSet};

struct DummyPriceCageLaw;

impl PriceCageMmLaw for DummyPriceCageLaw {
    fn validate(&self, _coordinates: &[PriceCageCoordinate]) -> Result<(), CbPricingError> {
        Ok(())
    }

    fn coefficients<T: Real>(
        &self,
        _state: &PriceCageMmState<T>,
        _x: &[T],
    ) -> Result<PriceCageMmCoefficients<T>, CbPricingError> {
        Ok(PriceCageMmCoefficients {
            stock_drift: T::zero(),
            etf_drift: T::zero(),
            stock_variance: T::from_f64(4.0),
            etf_variance: T::from_f64(4.0),
            stock_etf_covariance: T::from_f64(2.0),
            rate: T::from_f64(0.02),
            liquidity_oas: T::zero(),
            live_hazard: T::zero(),
            creation_intensity: T::zero(),
            redemption_intensity: T::zero(),
            bid_fill_intensity: T::from_f64(1.0),
            ask_fill_intensity: T::from_f64(1.0),
            cancel_intensity: T::from_f64(1.0),
            inventory_penalty: T::zero(),
            recovery: T::from_f64(40.0),
        })
    }

    fn jumps<T: Real>(
        &self,
        _state: &PriceCageMmState<T>,
        _x: &[T],
    ) -> Result<Vec<PriceCageJumpAtom<T>>, CbPricingError> {
        Ok(Vec::new())
    }

    fn queue_atoms<T: Real>(
        &self,
        _state: &PriceCageMmState<T>,
        _x: &[T],
    ) -> Result<Vec<OrderQueueAtom<T>>, CbPricingError> {
        Ok(Vec::new())
    }
}

struct DummyBondHaltLaw;

impl BondHaltQueuePideLaw for DummyBondHaltLaw {
    fn inputs<T: Real>(
        &self,
        _base: &CbVwapRollingResetProblem<'_>,
        _initial: &BondHaltQueuePideState<f64>,
        _x: &[T],
    ) -> Result<
        (
            BondHaltQueuePideState<T>,
            Vec<BondHaltQueuePideFixingInputs<T>>,
        ),
        BondHaltQueuePideError,
    > {
        Err(BondHaltQueuePideError::InvalidInput("stub".into()))
    }

    fn validate(
        &self,
        _domain: &[BondHaltQueuePideCoordinate],
    ) -> Result<(), BondHaltQueuePideError> {
        Ok(())
    }

    fn coefficients<T: Real>(
        &self,
        _state: &BondHaltQueuePideState<T>,
        _x: &[T],
    ) -> Result<BondHaltQueuePideCoefficients<T>, BondHaltQueuePideError> {
        let zero_val = BondHaltQueuePideValue {
            dirty: T::zero(),
            cash: T::zero(),
        };
        Ok(BondHaltQueuePideCoefficients {
            stock_log_drift: T::zero(),
            bond_log_drift: T::zero(),
            stock_volatility: T::from_f64(0.20),
            bond_volatility: T::from_f64(0.10),
            correlation: T::from_f64(0.25),
            jump_intensity: T::zero(),
            rate: T::from_f64(0.02),
            live_hazard: T::zero(),
            pending_hazard: T::zero(),
            delivered_equity_hazard: T::zero(),
            live_recovery: zero_val,
            pending_recovery: zero_val,
            liquidity_spread: T::zero(),
            pending_borrow: T::zero(),
            stock_volume_rate: T::from_f64(1.0),
        })
    }

    fn jumps<T: Real>(
        &self,
        _state: &BondHaltQueuePideState<T>,
        _x: &[T],
    ) -> Result<Vec<BondHaltQueuePideJumpAtom<T>>, BondHaltQueuePideError> {
        Ok(Vec::new())
    }

    fn executions<T: Real>(
        &self,
        _state: &BondHaltQueuePideState<T>,
        _x: &[T],
        _action: BondHaltExecutionAction,
    ) -> Result<Vec<BondHaltExecutionAtom<T>>, BondHaltQueuePideError> {
        Ok(Vec::new())
    }
}

#[test]
fn modularized_analytics_submodules_match_reexports_bit_for_bit() {
    let garch_spec = ccb::analytics::relative_value::Garch11VolForecastSpec {
        omega: 2e-6,
        alpha: 0.08,
        beta: 0.90,
        trading_days_per_year: 252.0,
    };
    let returns = [-0.012, 0.008, 0.015, -0.006, 0.011, -0.004, 0.009, 0.003];
    let garch_sub =
        ccb::analytics::relative_value::forecast_garch11_annualized_vol(&garch_spec, &returns, 10)
            .expect("valid garch");
    let garch_hub = ccb::analytics::forecast_garch11_annualized_vol(&garch_spec, &returns, 10)
        .expect("valid garch");
    let garch_root = forecast_garch11_annualized_vol(&garch_spec, &returns, 10).expect("garch");
    assert_eq!(garch_sub, garch_hub);
    assert_eq!(garch_sub, garch_root);

    let wall_spec = ccb::analytics::clause_redemption_reset::CbMaturityWallSpec {
        remaining_years: 1.25,
        remaining_par_rmb: 500_000_000.0,
        maturity_redemption_price_100: 110.0,
        current_spot_price: 9.2,
        current_conversion_price: 11.5,
        statutory_reset_floor_price: 8.5,
        soft_call_trigger_multiplier: 1.30,
        equity_volatility: 0.32,
        risk_free_rate: 0.02,
        dividend_yield: 0.01,
        issuer_available_liquidity_rmb: 600_000_000.0,
        issuer_refinancing_spread: 0.018,
    };
    let wall_sub = ccb::analytics::clause_redemption_reset::evaluate_cb_maturity_wall_and_conversion_facilitation(&wall_spec)
        .expect("valid maturity wall");
    let wall_root =
        evaluate_cb_maturity_wall_and_conversion_facilitation(&wall_spec).expect("valid wall");
    assert_eq!(wall_sub, wall_root);

    let rot_candidates = [
        ccb::analytics::portfolio_rotation::CbRotationCandidateSpec {
            bond_code: "110001".into(),
            bond_clean_price: 108.0,
            conversion_parity: 96.0,
            ytm_annualized: 0.025,
            equity_delta: 0.42,
            soft_call_accumulated_days: 0,
            remaining_par_cny: 800_000_000.0,
            current_portfolio_weight: 0.50,
        },
        ccb::analytics::portfolio_rotation::CbRotationCandidateSpec {
            bond_code: "123001".into(),
            bond_clean_price: 122.0,
            conversion_parity: 115.0,
            ytm_annualized: 0.005,
            equity_delta: 0.68,
            soft_call_accumulated_days: 3,
            remaining_par_cny: 500_000_000.0,
            current_portfolio_weight: 0.50,
        },
    ];
    let rot_cfg = ccb::analytics::portfolio_rotation::CbDynamicRotationConfig {
        double_low_threshold: 130.0,
        double_low_max_price: 118.0,
        defensive_ytm_floor: 0.02,
        balanced_max_premium_rate: 0.25,
        momentum_min_parity: 110.0,
        momentum_max_premium_rate: 0.15,
        call_risk_price_ceiling: 145.0,
        max_selected_bonds: 2,
        one_way_transaction_cost_bps: 10.0,
        defensive_regime_weight: 0.3,
        double_low_regime_weight: 0.4,
        momentum_regime_weight: 0.3,
    };
    let rot_sub = ccb::analytics::portfolio_rotation::evaluate_cb_lifecycle_quadrant_rotation(
        &rot_candidates,
        &rot_cfg,
    )
    .expect("rotation");
    let rot_root =
        evaluate_cb_lifecycle_quadrant_rotation(&rot_candidates, &rot_cfg).expect("rotation");
    assert_eq!(rot_sub, rot_root);

    let mw_spec = ccb::analytics::corporate_events::CbMakeWholeFundamentalChangeAcquisitionConversionUpliftSpec {
        cb_market_price_100: 116.0,
        pre_announcement_stock_price: 10.0,
        acquisition_offer_stock_price: 13.0,
        base_conversion_price: 10.0,
        remaining_years_to_maturity: 3.5,
        original_maturity_years: 6.0,
        max_make_whole_additional_shares_per_100: 2.0,
        make_whole_cap_stock_price: 16.0,
        fundamental_change_put_price_100: 102.0,
        deal_completion_probability: 0.85,
        standalone_cb_fair_value_100: 108.0,
    };
    let mw_sub = ccb::analytics::corporate_events::evaluate_cb_make_whole_fundamental_change_acquisition_conversion_uplift(&mw_spec)
        .expect("make-whole");
    let mw_root = evaluate_cb_make_whole_fundamental_change_acquisition_conversion_uplift(&mw_spec)
        .expect("make-whole");
    assert_eq!(mw_sub, mw_root);

    let neeq_spec = ccb::analytics::cross_market_listing::CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec {
        last_exchange_cb_dirty_price_per_100: 68.0,
        delisting_to_neeq_transition_calendar_days: 45,
        neeq_weekly_call_auction_sessions: 3,
        holder_on_time_custodial_confirmation_prob: 0.85,
        unconfirmed_account_delay_calendar_days: 20,
        funding_and_opportunity_cost_annual_rate: 0.05,
        base_five_session_neeq_liquidity_haircut: 0.12,
        session_scarcity_haircut_addon_per_missing_day: 0.03,
        estimated_default_claim_recovery_per_100: 35.0,
    };
    let neeq_sub = ccb::analytics::cross_market_listing::evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier(&neeq_spec)
        .expect("neeq");
    let neeq_root =
        evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier(&neeq_spec)
            .expect("neeq");
    assert_eq!(neeq_sub, neeq_root);

    let sfisf_spec =
        ccb::analytics::pledge_credit_structured::CbPbocSfisfSwapAndBuybackRelendingSupportSpec {
            current_cb_dirty_price_per_100: 112.0,
            current_conversion_parity_per_100: 102.0,
            current_cb_bond_floor_per_100: 98.0,
            cb_effective_delta: 0.48,
            sfisf_pledge_haircut_ratio: 0.15,
            pboc_sfisf_swap_fee_rate: 0.0020,
            interbank_cgb_repo_funding_rate: 0.0165,
            baseline_non_sfisf_funding_rate: 0.0245,
            buyback_relending_loan_rate: 0.0175,
            underlying_stock_dividend_yield: 0.032,
            relending_buyback_share_of_free_float: 0.025,
            buyback_price_impact_elasticity: 0.60,
        };
    let sfisf_sub = ccb::analytics::pledge_credit_structured::evaluate_cb_pboc_sfisf_swap_and_buyback_relending_support(&sfisf_spec)
        .expect("sfisf");
    let sfisf_root =
        evaluate_cb_pboc_sfisf_swap_and_buyback_relending_support(&sfisf_spec).expect("sfisf");
    assert_eq!(sfisf_sub, sfisf_root);

    let campisi_spec = ccb::analytics::microstructure_governance::CbHybridCampisiOptionGreeksAndClauseAttributionSpec {
        start_cb_dirty_price_per_100: 115.0,
        end_cb_dirty_price_per_100: 119.4,
        period_coupon_cash_received_per_100: 0.5,
        start_bond_floor_per_100: 99.0,
        bond_floor_pull_to_par_yield_annual: 0.024,
        bond_floor_modified_duration_years: 3.2,
        holding_period_years: 0.25,
        benchmark_treasury_yield_change_bps: -10.0,
        credit_spread_change_bps: -5.0,
        start_conversion_parity_per_100: 104.0,
        underlying_stock_period_return: 0.06,
        option_parity_delta: 0.55,
        option_parity_gamma_per_100: 0.015,
        option_vega_per_vol_point_100: 0.35,
        implied_volatility_change_vol_points: 1.2,
        option_theta_annual_per_100: -2.4,
    };
    let campisi_sub = ccb::analytics::microstructure_governance::evaluate_cb_hybrid_campisi_option_greeks_and_clause_attribution(&campisi_spec)
        .expect("campisi");
    let campisi_root =
        evaluate_cb_hybrid_campisi_option_greeks_and_clause_attribution(&campisi_spec)
            .expect("campisi");
    assert_eq!(campisi_sub, campisi_root);
}

#[test]
#[allow(clippy::type_complexity)]
fn clean_pide_domain_aliases_resolve_and_execute() {
    let rule = PriceCageRule {
        effective_from: Date::from_ymd(2024, 6, 3).expect("valid date"),
        security_class: CageSecurityClass::Cb,
        percent_bps: 200,
        minimum_ticks: 10,
        tick_size: 0.001,
        sse_etf_cage_exempt: true,
    };
    let cage: PriceCageBounds =
        price_cage_bounds(PriceCageVenue::Sse, rule, 100_000).expect("valid cage");
    assert_eq!(cage.lower_ticks, 98_000);
    assert_eq!(cage.upper_ticks, 102_000);

    let side_cage = side_price_cage(
        PriceCageVenue::Szse,
        rule,
        CageOrderSide::Buy,
        BenchmarkQuoteTicks {
            best_bid_ticks: 99_990,
            best_ask_ticks: 100_000,
            last_trade_ticks: 99_995,
        },
    )
    .expect("side cage");
    assert_eq!(side_cage, cage);

    let band: MarketMakerQuoteBand<f64> = market_maker_quote_band(
        PriceCageVenue::Sse,
        rule,
        100_000,
        0.0_f64,
        MarketMakerParams {
            half_spread_ticks: 5.0,
            inventory_skew_ticks: 0.2,
            inventory_min: -50.0,
            inventory_max: 50.0,
            quote_size: 20.0,
            cancel_rate: 1.0,
            fill_rate: 1.0,
            inventory_skew_size: 0.0,
        },
    )
    .expect("quote band");
    assert!(band.bid_ticks < band.ask_ticks);
    assert_eq!(band.tie_reasons, Vec::<PriceCageDerivativeReason>::new());
    let _phase = AuctionPhase::Continuous;
    let _qside = OrderBookQueueSide::Bid;

    let _prep_mm: fn(
        &PriceCageMmProblem<'_, DummyPriceCageLaw>,
    ) -> Result<PreparedPriceCageMmPide, CbPricingError> = prepare_price_cage_mm_pide;
    let _gen_mm: fn(
        &PriceCageMmProblem<'_, DummyPriceCageLaw>,
        &PreparedPriceCageMmPide,
        &[Dual<32>],
        usize,
        &mut PriceCageMmWork,
    ) -> Result<(Vec<usize>, SparseMarkovGenerator<Dual<32>>), CbPricingError> =
        price_cage_mm_generator;
    let _prob_step: fn(
        &SparseMarkovGenerator<f64>,
        &[f64],
        f64,
        f64,
        usize,
    ) -> Result<Vec<f64>, CbPricingError> = price_cage_probability_step;
    let _val_step: fn(
        &SparseMarkovGenerator<f64>,
        &[f64],
        f64,
        f64,
        usize,
    ) -> Result<Vec<f64>, CbPricingError> = price_cage_valuation_step;
    let _price_mm: fn(
        &PriceCageMmProblem<'_, DummyPriceCageLaw>,
        &PreparedPriceCageMmPide,
        &[usize],
        &mut PriceCageMmWork,
    ) -> Result<PriceCageMmReport, CbPricingError> = price_cage_mm_with_tangents;
    let _second_mm: fn(
        &PriceCageMmProblem<'_, DummyPriceCageLaw>,
        &PreparedPriceCageMmPide,
        &[Dual2<2>],
        &mut PriceCageMmWork,
    ) -> Result<Dual2<2>, CbPricingError> = evaluate_price_cage_mm_second_order;
    let _coord = PriceCageCoordinate {
        name: "spot".into(),
        value: 100.0,
        bounds: (80.0, 120.0),
    };
    let _diag_ty: Option<(
        PriceCageMmNumerics,
        PriceCageMmSensitivity,
        PriceCageMmDiagnostics,
    )> = None;

    let _prep_vwap: fn(
        &CbVwapRollingResetProblem<'_>,
        &LimitVwapConfig,
    ) -> Result<PreparedLimitVwapPide, CbPricingError> = prepare_limit_vwap_pide;
    let _price_vwap: fn(
        &CbVwapRollingResetProblem<'_>,
        &PreparedLimitVwapPide,
        &CbVwapRollingResetTangentRequest<'_>,
    ) -> Result<CbVwapRollingResetReport, CbPricingError> = price_limit_vwap_with_tangents;
    let _price_vwap_diag: fn(
        &CbVwapRollingResetProblem<'_>,
        &PreparedLimitVwapPide,
        &CbVwapRollingResetTangentRequest<'_>,
    ) -> Result<
        (CbVwapRollingResetReport, LimitVwapReport),
        CbPricingError,
    > = price_limit_vwap_with_diagnostics;

    let _prep_bhq: fn(
        &BondHaltQueueProblem<'_, DummyBondHaltLaw>,
        &BondHaltQueuePideNumerics,
    ) -> Result<PreparedBondHaltQueuePide, BondHaltQueuePideError> = prepare_bond_halt_queue_pide;
    let _price_bhq: fn(
        &BondHaltQueueProblem<'_, DummyBondHaltLaw>,
        &PreparedBondHaltQueuePide,
        &BondHaltQueuePideTangentRequest<'_>,
        &mut BondHaltQueuePideWork,
    ) -> Result<BondHaltQueuePideReport, BondHaltQueuePideError> =
        price_bond_halt_queue_with_tangents;
    let _fwd_bhq: fn(
        &BondHaltQueueProblem<'_, DummyBondHaltLaw>,
        &PreparedBondHaltQueuePide,
        &[f64],
        &BondHaltQueuePideDistribution<f64>,
        Option<&BondHaltQueuePidePolicy>,
        usize,
        &mut BondHaltQueuePideWork,
    ) -> Result<BondHaltQueuePideDistribution<f64>, BondHaltQueuePideError> =
        forward_bond_halt_queue;
    let _sec_bhq: fn(
        &BondHaltQueueProblem<'_, DummyBondHaltLaw>,
        &PreparedBondHaltQueuePide,
        &[Dual2<2>],
        &mut BondHaltQueuePideWork,
    ) -> Result<BondHaltQueuePideEvaluation<Dual2<2>>, BondHaltQueuePideError> =
        evaluate_bond_halt_queue_second_order;
}

#[test]
fn clean_governance_and_structural_domain_aliases_resolve_and_execute() {
    let at = |y: i32, m: u8, d: u8| InstitutionalInstant {
        date: Date::from_ymd(y, m, d).expect("valid date"),
        phase: 0,
        sequence: 0,
    };

    // 1. Execute bondholder meeting CSRC Art. 180 game through clean version-free aliases.
    let issue = at(2024, 1, 2);
    let meeting_cfg = BondholderMeetingCsrc180Config {
        issuer: ExactActorId("issuer".into()),
        trustee: ExactActorId("trustee".into()),
        guarantors: BTreeSet::new(),
        credit_providers: BTreeSet::new(),
        affiliates: BTreeSet::new(),
        related_parties: BTreeSet::new(),
        debt_successors: BTreeSet::new(),
        venue: Venue::Sse,
        calendar: ChinaExchangeCalendar::sse_2005_2026().expect("sse calendar"),
        terms: vec![BondholderMeetingTerms {
            series_id: BondSeriesId("S1".into()),
            issue_end: issue.clone(),
            principal_per_unit_fen: ExactRatio::integer(100),
            conversion_from: at(2024, 7, 2),
            conversion_through: at(2024, 7, 3),
            maturity_at: at(2024, 7, 4),
            put_from: at(2024, 7, 5),
            put_through: at(2024, 7, 8),
            put_reschedule_floor: at(2024, 7, 9),
            settlement_at: at(2024, 7, 10),
            conversion_price_fen: ExactRatio::integer(25),
            share_par_fen: ExactRatio::integer(100),
        }],
        lots: vec![BondholderMeetingBondLot {
            lot_id: "H1".into(),
            series_id: BondSeriesId("S1".into()),
            holder: ExactActorId("holder".into()),
            units: 2,
            registered_at: issue,
            issuer_or_affiliate: false,
            issuer_treasury: false,
            related_party: false,
            guarantor_or_credit_provider: false,
            debt_successor: false,
            trustee_conflicted: false,
            other_conflict: false,
        }],
        meetings: Vec::new(),
        guarantees: Vec::new(),
        defaults: Vec::new(),
        opening_cash_fen: BTreeMap::from([
            (ExactActorId("issuer".into()), ExactRatio::integer(1_000)),
            (ExactActorId("holder".into()), ExactRatio::integer(0)),
            (ExactActorId("trustee".into()), ExactRatio::integer(0)),
        ]),
        opening_claims: Vec::new(),
        terminal_marks_fen: BTreeMap::from([(BondSeriesId("S1".into()), ExactRatio::integer(100))]),
        limits: ExactVerifyConfig {
            scope: ExactCertificateScope::RootAndEveryFeasibleSubgame,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 64,
            max_action_evaluations: 64,
            max_depth: 4,
        },
        max_actions_per_stage: 4,
        opening_shares: BTreeMap::new(),
        external_enforcement_funding_fen: BTreeMap::new(),
    };
    let meeting_init =
        initialize_bondholder_meeting_csrc180(&meeting_cfg).expect("valid initial state");
    let meeting_node = BondholderMeetingNode {
        index: 0,
        kind: BondholderMeetingNodeKind::Terminal,
        at: at(2024, 1, 10),
        stages: vec![BondholderMeetingStage {
            actor: ExactActorId("holder".into()),
            actions: vec![("wait".into(), BondholderMeetingAction::Wait)],
        }],
        successors: Vec::new(),
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::from([(BondSeriesId("S1".into()), ExactRatio::integer(100))]),
        terminal: true,
    };
    let advanced = advance_bondholder_meeting_csrc180(
        &meeting_cfg,
        &meeting_init,
        &meeting_node,
        &[BondholderMeetingChoice {
            stage: 0,
            action_id: "wait".into(),
        }],
    )
    .expect("valid transition");
    assert_eq!(advanced.state.bond_lots.len(), 1);
    let meeting_solved = solve_bondholder_meeting_csrc180_game(
        &meeting_cfg,
        &meeting_init,
        std::slice::from_ref(&meeting_node),
    )
    .expect("solved csrc180 game");
    let meeting_dev = verify_bondholder_meeting_csrc180_deviation(
        &meeting_cfg,
        &meeting_init,
        std::slice::from_ref(&meeting_node),
        &meeting_solved.policy,
    )
    .expect("verified csrc180 deviation");
    assert_eq!(
        meeting_dev.max_unilateral_deviation_fen,
        Some(ExactRatio::integer(0))
    );

    // 2. Execute SPC 2022 securities misrepresentation benchmark, loss claim, solver & verifier.
    let cal = ChinaExchangeCalendar::released_for_date(
        Venue::Sse,
        Date::from_ymd(2024, 1, 1).expect("valid date"),
    )
    .expect("calendar");
    let first_mkt = Date::from_ymd(2024, 1, 10).expect("valid date");
    let rows: Vec<Spc2022MarketRow> = (0..12)
        .map(|i| Spc2022MarketRow {
            date: cal
                .advance_business_days(first_mkt, i)
                .expect("business day"),
            close_fen: ExactRatio::integer(120),
            traded_volume_units: 20,
            free_float_units: 100,
            expected_benchmark_close_fen: None,
            source: "sse".into(),
        })
        .collect();
    let stmt = Spc2022FalseStatement {
        id: "stmt-1".into(),
        security_or_series: "110099".into(),
        issuer: ExactActorId("issuer".into()),
        kind: Spc2022StatementKind::FalseRecord,
        materiality_evidence: "penalty-decision".into(),
        implementation_at: at(2024, 1, 8),
        disclosure_at: Some(at(2024, 1, 10)),
        correction_at: None,
        source_authority: "csrc".into(),
    };
    let bench = compute_spc2022_benchmark_price(&cal, &stmt, &rows).expect("benchmark");
    assert_eq!(bench, ExactRatio::integer(120));

    let investor = ExactActorId("investor".into());
    let trade = Spc2022Trade {
        id: "tr-1".into(),
        investor: investor.clone(),
        account: ExactActorId("acct".into()),
        security_or_series: "110099".into(),
        side: Spc2022TradeSide::Buy,
        at: at(2024, 1, 9),
        units: 10,
        unit_price_fen: ExactRatio::integer(200),
        commission_fen: ExactRatio::integer(2),
        stamp_tax_fen: ExactRatio::integer(0),
        source: "broker".into(),
    };
    let finding = Spc2022CausationFinding {
        statement_id: "stmt-1".into(),
        investor: investor.clone(),
        economic_exposure_id: "exp-1".into(),
        linked_trade_ids: vec!["tr-1".into()],
        transaction_causation: true,
        loss_causation_evidence: "judicial-finding".into(),
        exclusion_flags: BTreeSet::new(),
    };
    let deductions = Spc2022ProvedDeductions {
        market_deduction_fen: ExactRatio::integer(50),
        index_deduction_fen: ExactRatio::integer(0),
        industry_deduction_fen: ExactRatio::integer(0),
        issuer_event_deduction_fen: ExactRatio::integer(0),
        other_cause_deduction_fen: ExactRatio::integer(0),
        evidence_source: "event-study".into(),
    };
    let claim_loss = assess_investor_misrep_claim(
        &cal,
        &stmt,
        &finding,
        std::slice::from_ref(&trade),
        &rows,
        None,
        &deductions,
    )
    .expect("assessed claim");
    assert_eq!(claim_loss.recoverable_loss_fen, ExactRatio::integer(752));

    let spc_cfg = Spc2022Config {
        issuer: ExactActorId("issuer".into()),
        controller: ExactActorId("controller".into()),
        administrator: ExactActorId("admin".into()),
        court: ExactActorId("court".into()),
        trustee: ExactActorId("trustee".into()),
        investor_protection_institution: ExactActorId("ipi".into()),
        calendar: cal,
        statements: vec![stmt],
        trades: vec![trade],
        market: rows,
        conversions: Vec::new(),
        liability_parties: vec![
            Spc2022LiabilityParty {
                party: ExactActorId("issuer".into()),
                role: Spc2022LiabilityRole::Issuer,
                proportional_fraction: ExactRatio::new(1, 2).expect("ratio"),
                joint_liability_cap_fen: ExactRatio::integer(1_000),
                no_fault_defense_proved: false,
                diligence_evidence: String::new(),
                professional_scope_evidence: String::new(),
                fault_evidence: "strict".into(),
                recourse_paid_fen: ExactRatio::integer(0),
            },
            Spc2022LiabilityParty {
                party: ExactActorId("controller".into()),
                role: Spc2022LiabilityRole::Controller,
                proportional_fraction: ExactRatio::new(1, 2).expect("ratio"),
                joint_liability_cap_fen: ExactRatio::integer(1_000),
                no_fault_defense_proved: false,
                diligence_evidence: String::new(),
                professional_scope_evidence: String::new(),
                fault_evidence: "control".into(),
                recourse_paid_fen: ExactRatio::integer(0),
            },
        ],
        advances: Vec::new(),
        representatives: Vec::new(),
        claims: Vec::new(),
        pools: Vec::new(),
        opening_cash_fen: BTreeMap::new(),
        limits: ExactVerifyConfig {
            scope: ExactCertificateScope::RootAndEveryFeasibleSubgame,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 32,
            max_action_evaluations: 32,
            max_depth: 4,
        },
        max_actions_per_stage: 4,
    };
    let spc_state = initialize_spc2022(&spc_cfg).expect("spc init");
    let spc_nodes = [Spc2022Node {
        index: 0,
        at: at(2024, 2, 1),
        stages: vec![Spc2022Stage {
            actor: investor.clone(),
            actions: vec![("wait".into(), Spc2022Action::Wait)],
        }],
        successors: Vec::new(),
        terminal: true,
        terminal_marks_fen: BTreeMap::from([(investor, ExactRatio::integer(752))]),
    }];
    let spc_solved =
        solve_spc2022_misrep_game(&spc_cfg, &spc_state, &spc_nodes).expect("spc solved");
    let spc_dev =
        verify_spc2022_misrep_deviation(&spc_cfg, &spc_state, &spc_nodes, &spc_solved.policy)
            .expect("spc deviation");
    assert_eq!(
        spc_dev.max_unilateral_deviation_fen,
        Some(ExactRatio::integer(0))
    );

    // 3. Verify all remaining governance & structural clean solver/verifier aliases resolve cleanly.
    let _mna_solve: fn(
        &MnaCbConfig,
        &MnaCbState,
        &[MnaCbNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_mna_cb_compensation_unlocking_game;
    let _ah_solve: fn(
        &AhConnectConfig,
        &AhConnectState,
        &[AhConnectNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_ah_connect_governance_game;
    let _buyback_solve: fn(
        &BuybackCapitalReductionConfig,
        &BuybackCapitalReductionState,
        &[BuybackCapitalReductionNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_buyback_capital_reduction_game;
    let _buyback_verify: fn(
        &BuybackCapitalReductionConfig,
        &BuybackCapitalReductionState,
        &[BuybackCapitalReductionNode],
        &ExactStrategyProfile,
    ) -> Result<BuybackCapitalReductionDeviationReport, CbPricingError> =
        verify_buyback_capital_reduction_deviation;
    let _ss_assess: fn(
        &ShortSwingCsrc219Config,
        &ShortSwingCsrc219State,
    ) -> Result<ShortSwingAssessment, CbPricingError> = assess_short_swing_csrc219;
    let _ss_solve: fn(
        &ShortSwingCsrc219Config,
        &ShortSwingCsrc219State,
        &[ShortSwingNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_short_swing_csrc219_game;
    let _ss_verify: fn(
        &ShortSwingCsrc219Config,
        &ShortSwingCsrc219State,
        &[ShortSwingNode],
        &ExactStrategyProfile,
    ) -> Result<ShortSwingCsrc219DeviationReport, CbPricingError> =
        verify_short_swing_csrc219_deviation;
    let _eb_trust_solve: fn(
        &EbTrustConfig,
        &EbTrustState,
        &[EbTrustNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_eb_trust_margin_judicial_put_game;
    let _eb_handoff_solve: fn(
        &EbReorgHandoffConfig,
        &EbReorgHandoffState,
        &[EbReorgNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_eb_reorg_handoff_game;
    let _sc_solve: fn(&SubstantiveConsolidationConfig) -> Result<ExactGameResult, CbPricingError> =
        solve_substantive_consolidation_game;
    let _sc_verify: fn(
        &SubstantiveConsolidationConfig,
        &ExactStrategyProfile,
    ) -> Result<SubstantiveConsolidationDeviationReport, CbPricingError> =
        verify_substantive_consolidation_deviation;
    let _lp_solve: fn(
        &ListedPrereorgConfig,
        &ListedPrereorgState,
        &[ListedReorgNode],
    ) -> Result<ExactGameResult, CbPricingError> = solve_listed_prereorg_game;
    let _lp_verify: fn(
        &ListedPrereorgConfig,
        &ListedPrereorgState,
        &[ListedReorgNode],
        &ExactStrategyProfile,
    ) -> Result<ListedPrereorgDeviationReport, CbPricingError> = verify_listed_prereorg_deviation;
}
