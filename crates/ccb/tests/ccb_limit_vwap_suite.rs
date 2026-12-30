mod common;

use ccb::pide::*;
use ccb::{
    CalendarVersion, ChinaExchangeCalendar, ConversionSettlementTerms, ConversionTerms,
    ConvertibleBondSpec, CurveExtrapolation, DiscountCurveSnapshot, EquityVolSnapshot, ResetRule,
    ResolvedConvertibleBond,
};
use ccb::{
    CbSchemaVersion, ConvertibleMarketSnapshot, CorporateAction, CreditSupport, Currency, Date,
    DefaultTerms, DeliveryClauseConfig, DeliverySpreads, InstrumentClass, InstrumentId, Venue,
};

fn state(spot: W15JumpJet, close: W15JumpJet) -> W15LimitVwapState {
    W15LimitVwapState {
        spot,
        reference_close: close,
        u20: W15JumpJet::from_value(0.0),
        q20: W15JumpJet::from_value(0.0),
        u1: W15JumpJet::from_value(0.0),
        q1: W15JumpJet::from_value(0.0),
        history: 0,
        regime: W15SessionRegime::Open,
    }
}

fn valuation() -> Date {
    Date::from_ymd(2024, 1, 3).expect("date")
}

fn w15_contract() -> ResolvedConvertibleBond {
    let valuation = valuation();
    let maturity = valuation.add_days(365);
    let spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("w15-test").expect("id"),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation.add_days(-1),
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date: maturity,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: valuation,
            window_end: maturity,
            initial_ratio: 100.0 / 10.37,
            initial_price: 10.37,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![ResetRule {
            effective_date: valuation.add_days(20),
            lower_bound: 8.0,
            upper_bound: Some(12.0),
            reset_price: 12.0,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w15-reset".into(),
        }],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "w15-test-calendar".into(),
        venue: Venue::Sse,
        valid_from: valuation.add_days(-365),
        valid_to: valuation.add_days(365 * 8),
        release_date: valuation,
        revision: 1,
        source: "test".into(),
    })
    .expect("calendar");
    ccb::resolve_contract(spec.validate().expect("spec"), &calendar, valuation, None)
        .expect("resolved contract")
}

fn w15_market(spot: f64, sigma: f64, rate: f64) -> ConvertibleMarketSnapshot {
    ConvertibleMarketSnapshot::try_new(
        valuation(),
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation(),
            times: vec![0.25, 1.0, 2.0],
            discounts: vec![(-rate * 0.25).exp(), (-rate).exp(), (-rate * 2.0).exp()],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: valuation(),
            spot,
            flat_volatility: sigma,
            min_time: 0.0,
            max_time: 8.0,
        }),
        spot,
        vec![],
        None,
        None,
    )
    .expect("market")
}

fn w15_sessions() -> Vec<CbVwapRollingSession<'static>> {
    (0..20)
        .map(|i| {
            let realized = CbVwapRollingRealizedSession {
                turnover_amount: 1_000.0 + i as f64,
                traded_volume: 10.0,
            };
            CbVwapRollingSession {
                date: valuation().add_days(-(20 - i)),
                realized: Some(realized),
                future_volume: &[],
            }
        })
        .collect()
}

struct W15FixtureData {
    contract: ResolvedConvertibleBond,
    market: ConvertibleMarketSnapshot,
    fixing_sessions: Vec<CbVwapRollingSession<'static>>,
    delivery: ConversionDeliveryPolicy,
    clauses: DeliveryClauseConfig,
}

impl W15FixtureData {
    fn new(spot: f64, sigma: f64, rate: f64) -> Self {
        Self {
            contract: w15_contract(),
            market: w15_market(spot, sigma, rate),
            fixing_sessions: w15_sessions(),
            delivery: ConversionDeliveryPolicy {
                dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
                default_settlement: PendingDefaultSettlement::Zero,
                adjust_elected_shares_for_corporate_actions: false,
            },
            clauses: DeliveryClauseConfig::default(),
        }
    }

    fn fixing<'a>(&'a self, approval: f64) -> CbVwapRollingResetFixing<'a> {
        CbVwapRollingResetFixing {
            reset_index: 0,
            board_notice_date: valuation().add_days(1),
            anchor: CbVwapRollingFixingAnchor::ContractualDate {
                fixing_date: valuation().add_days(21),
            },
            effective_date: valuation().add_days(20),
            sessions: &self.fixing_sessions,
            rebases: &[],
            audited_bps: 8.4,
            contractual_price_floor: 8.1,
            candidate: CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.91 },
            rounding: CbVwapRollingResetRounding::ContinuousModel,
            approval: CbVwapRollingResetApproval::ExogenousProbability {
                probability: approval,
            },
        }
    }

    fn problem<'a>(
        &'a self,
        fixing: &'a CbVwapRollingResetFixing<'a>,
    ) -> CbVwapRollingResetProblem<'a> {
        CbVwapRollingResetProblem {
            contract: &self.contract,
            market: &self.market,
            jumps: None,
            delivery: &self.delivery,
            clauses: &self.clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(fixing),
        }
    }
}

#[test]
fn saturated_limit_carries_reference_close_lane_only() {
    let fixture = W15FixtureData::new(100.013, 0.0, 0.0);
    let fixing = fixture.fixing(0.0);
    let mut prepared = w15_limit_vwap_prepare_with_regime_rows(
        &fixture.problem(&fixing),
        &config(),
        &identity_rows(),
    )
    .expect("projection fixture");
    let model = no_default_model();
    let params = regime_params();
    for (rounding, close, expected, derivative, knot) in [
        (
            W15LimitRounding::VenueInnerTick,
            100.013,
            110.01,
            0.0,
            false,
        ),
        (W15LimitRounding::VenueInnerTick, 100.0, 110.0, 0.0, true),
        (W15LimitRounding::Continuous, 100.013, 110.0143, 1.1, false),
    ] {
        let band = W15LimitBand {
            up: 0.10,
            down: 0.10,
            tick_size: 0.01,
            rounding,
        };
        prepared.band = band;
        let reference = W15JumpJet::variable(close, 1);
        let mut initial = state(W15JumpJet::variable(130.0, 0), reference);
        initial.regime = W15SessionRegime::LimitUp;
        let projected =
            w15_apply_limit_projection(band, reference, initial).expect("venue projection");
        let report = w15_limit_vwap_step_report(
            &W15KernelContext {
                market: &fixture.market,
                model: &model,
                prepared: &prepared,
                regime_params: &params,
            },
            &initial,
            1.0 / 365.0,
        )
        .expect("same projection in distributional step");
        for result in [projected.spot, report.state.spot] {
            assert!((result.val - expected).abs() < 1e-10);
            assert_eq!(result.d[0], 0.0);
            assert!((result.d[1] - derivative).abs() < 1e-12);
        }
        assert_eq!(report.discontinuity_lanes[1], knot);
        assert!(!report.discontinuity_lanes[0]);
        let spots = [
            reference,
            W15JumpJet::from_value(110.01),
            W15JumpJet::from_value(130.0),
        ];
        let strikes = [W15JumpJet::from_value(1.0)];
        let rows = limit_up_rows();
        let mut slab = backward_slab(
            W15LimitVwapSlabGrid {
                accumulator_nodes: &[],
                spot_nodes: &spots,
                strike_nodes: &strikes,
                history_states: 1,
            },
            &rows,
            &params,
        );
        slab.band = band;
        let mut values = (0..5)
            .flat_map(|_| {
                spots.iter().map(|s| W15LimitVwapValue {
                    dirty: *s,
                    cash: W15JumpJet::from_value(0.0),
                })
            })
            .collect::<Vec<_>>();
        let mut diagnostics = W15LimitVwapSlabDiagnostics::default();
        w15_limit_vwap_backward_slab(&mut values, &slab, &mut diagnostics)
            .expect("backward projection");
        assert!((values[0].dirty.val - expected).abs() < 1e-10);
        assert!((values[0].dirty.d[1] - derivative).abs() < 1e-12);
        assert_eq!(diagnostics.interpolation_knot[1], knot);
    }
}

#[test]
fn venue_ticks_require_positive_representable_support_and_flag_boundary_lanes() {
    let mut band = W15BoardBand::Main10.limit_band();
    for tick in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        band.tick_size = tick;
        assert!(band.validate().is_err());
    }
    band.tick_size = 0.01;
    let tiny = W15JumpJet::from_value(0.001);
    assert!(w15_apply_limit_projection(band, tiny, state(tiny, tiny)).is_err());
    let reference = W15JumpJet::from_value(100.013);
    let lower = w15_apply_limit_projection(
        band,
        reference,
        state(W15JumpJet::from_value(0.0), reference),
    )
    .expect("lower support")
    .spot;
    let upper = w15_apply_limit_projection(
        band,
        reference,
        state(W15JumpJet::from_value(200.0), reference),
    )
    .expect("upper support")
    .spot;
    assert!(0.0 < lower.val && lower.val <= upper.val);
    assert!((lower.val - 90.02).abs() < 1e-12);
    assert!((upper.val - 110.01).abs() < 1e-12);
    let fixture = short_fixture(100.013);
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let prepared = w15_limit_vwap_prepare_with_regime_rows(
        &fixture.problem(&fixing),
        &config(),
        &identity_rows(),
    )
    .expect("boundary fixture");
    let model = no_default_model();
    let params = regime_params();
    for boundary in [lower, upper] {
        let report = w15_limit_vwap_step_report(
            &W15KernelContext {
                market: &fixture.market,
                model: &model,
                prepared: &prepared,
                regime_params: &params,
            },
            &state(W15JumpJet::variable(boundary.val, 0), reference),
            1.0 / 365.0,
        )
        .expect("boundary projection");
        assert!(report.discontinuity_lanes[0]);
        assert!(report.tie_lanes[0]);
        assert!(!report.discontinuity_lanes[1]);
    }
}

#[test]
fn dividend_updates_both_turnover_axes_without_averaging() {
    let mut s = state(W15JumpJet::from_value(100.0), W15JumpJet::from_value(100.0));
    s.u20 = W15JumpJet::variable(1_000.0, 0);
    s.q20 = W15JumpJet::from_value(10.0);
    let action = CorporateAction::Dividend {
        ex_date: Date::from_days(20_000),
        amount_per_share: 2.0,
        source_id: "test-dividend".into(),
    };
    let out = w15_apply_corporate_action(s, &action).expect("valid dividend");
    assert_eq!(out.spot.val, 98.0);
    assert_eq!(out.u20.val, 980.0);
    assert_eq!(out.q20.val, 10.0);
}

#[test]
fn default_regime_rows_mix_all_five_states() {
    let fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let fixing = fixture.fixing(0.0);
    let prepared =
        w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).expect("default law");
    w15_validate_regime_matrix(&prepared.regime_rows).expect("stochastic default");
    assert!(prepared.regime_rows.iter().flatten().all(|p| *p > 0.0));
}

#[test]
fn smooth_interior_prepare_price_and_forward_tangent_oracle() {
    let mut fixture = short_fixture(100.37);
    fixture.market = w15_market(100.37, 0.22, 0.025);
    let mut fixing = fixture.fixing(0.55);
    fixing.effective_date = valuation().add_days(1);
    let problem = fixture.problem(&fixing);
    let cfg = W15LimitVwapConfig {
        board: W15BoardBand::Main10,
        reset_floor: 0.0,
        audited_bps: 0.0,
        contractual_min: 0.0,
        projection: CbVwapRollingProjection::LinearInterp,
        jump_nodes: 1,
        max_working_cells: 20_000,
    };
    let prepared = w15_limit_vwap_prepare(&problem, &cfg).expect("prepared W15 geometry");
    let request = CbVwapRollingResetTangentRequest {
        parameters: &[
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot),
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::FlatVolatility,
            )),
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::ParallelRate,
            )),
            CbVwapRollingResetRiskParameter::ContractualPriceFloor { fixing: 0 },
            CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: 0 },
        ],
    };
    let report =
        price_w15_limit_vwap_with_tangents(&problem, &prepared, &request).expect("W15 price");
    assert!(report.dirty_value.is_finite());
    assert!((0.0..=report.dirty_value).contains(&report.cash_component));
    assert!(report.max_mass_residual < 1e-12);
    assert!(report.max_accumulator_moment_residual < 1e-11);
    assert!(
        report
            .sensitivities
            .iter()
            .all(|s| s.status == DeliveryDerivativeStatus::SmoothBranch)
    );
    let evaluate = |spot: f64, sigma: f64, rate: f64| {
        let mut fixture = short_fixture(spot);
        fixture.market = w15_market(spot, sigma, rate);
        let mut fixing = fixture.fixing(0.55);
        fixing.effective_date = valuation().add_days(1);
        let p = fixture.problem(&fixing);
        price_w15_limit_vwap_with_tangents(
            &p,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .expect("bumped W15 price")
        .dirty_value
    };
    let h = 1.0e-4;
    let fd_spot =
        (evaluate(100.37 + h, 0.22, 0.025) - evaluate(100.37 - h, 0.22, 0.025)) / (2.0 * h);
    let fd_vol =
        (evaluate(100.37, 0.22 + h, 0.025) - evaluate(100.37, 0.22 - h, 0.025)) / (2.0 * h);
    let fd_rate =
        (evaluate(100.37, 0.22, 0.025 + h) - evaluate(100.37, 0.22, 0.025 - h)) / (2.0 * h);
    assert!((report.sensitivities[0].dirty_value.unwrap() - fd_spot).abs() < 5e-3);
    assert!((report.sensitivities[1].dirty_value.unwrap() - fd_vol).abs() < 5e-3);
    assert!((report.sensitivities[2].dirty_value.unwrap() - fd_rate).abs() < 5e-3);
    assert!(report.sensitivities.iter().any(|s| s.dirty_value.is_some()));
}

#[test]
fn integer_delivery_and_floor_tie_do_not_average_slopes() {
    let mut fixture = short_fixture(100.0);
    fixture.market = w15_market(100.0, 0.2, 0.02);
    fixture.contract.spec.spec.conversion.initial_price = 10.0;
    fixture.contract.spec.spec.conversion.initial_ratio = 10.0;
    fixture.contract.state.conversion_price = 10.0;
    fixture.contract.state.conversion_ratio = 10.0;
    let mut fixing = fixture.fixing(1.0);
    fixing.effective_date = valuation().add_days(1);
    let problem = fixture.problem(&fixing);
    let cfg = W15LimitVwapConfig {
        board: W15BoardBand::Main10,
        reset_floor: 0.0,
        audited_bps: 0.0,
        contractual_min: 0.0,
        projection: CbVwapRollingProjection::LinearInterp,
        jump_nodes: 1,
        max_working_cells: 20_000,
    };
    let prepared = w15_limit_vwap_prepare(&problem, &cfg).expect("prepared W15 geometry");
    let report = price_w15_limit_vwap_with_tangents(
        &problem,
        &prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[
                CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot),
                CbVwapRollingResetRiskParameter::InitialConversionPrice,
                CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                    JumpRiskParameter::FlatVolatility,
                )),
            ],
        },
    )
    .expect("W15 price");
    assert!(report.sensitivities[0].dirty_value.is_some());
    assert!(report.sensitivities[1].dirty_value.is_none());
    assert!(matches!(
        report.sensitivities[1].status,
        DeliveryDerivativeStatus::InterpolationKnot
            | DeliveryDerivativeStatus::ExerciseTie
            | DeliveryDerivativeStatus::NumericalDomainBoundary
    ));
    // This compact chart has an active diffusion-support boundary, independently of the integer K tie.
    assert_eq!(
        report.sensitivities[2].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
}

#[test]
fn session_regimes_and_all_transition_rows_are_stochastic() {
    let params = [W15RegimeParams {
        sigma: 0.2,
        jump_intensity: 0.1,
        volume_rate: 12.0,
        turnover_collapse: 0.3,
        transition_up: 0.1,
        transition_down: 0.2,
    }; 5];
    let rows = w15_regime_transition_rows(&params).expect("regime rows");
    assert!(
        rows.iter()
            .all(|row| (row.iter().sum::<f64>() - 1.0).abs() < 1e-12)
    );
    assert_eq!(rows[1][0], 0.2);
    assert_eq!(rows[2][0], 0.1);
}

#[test]
fn step_report_records_turnover_collapse_and_limit_flux() {
    let fixture = W15FixtureData::new(100.0, 0.2, 0.02);
    let fixing = fixture.fixing(0.5);
    let problem = fixture.problem(&fixing);
    let cfg = W15LimitVwapConfig {
        board: W15BoardBand::Main10,
        reset_floor: 0.0,
        audited_bps: 0.0,
        contractual_min: 0.0,
        projection: CbVwapRollingProjection::LinearInterp,
        jump_nodes: 3,
        max_working_cells: 20_000,
    };
    let prepared = w15_limit_vwap_prepare(&problem, &cfg).expect("prepared W15 geometry");
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.0],
            underlying_only: vec![0.0],
            common: vec![0.0],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let params = [W15RegimeParams {
        sigma: 0.2,
        jump_intensity: 0.0,
        volume_rate: 10.0,
        turnover_collapse: 0.25,
        transition_up: 0.1,
        transition_down: 0.1,
    }; 5];
    let ctx = W15KernelContext {
        market: &fixture.market,
        model: &model,
        prepared: &prepared,
        regime_params: &params,
    };
    let open = w15_limit_vwap_step_report(
        &ctx,
        &state(W15JumpJet::from_value(100.0), W15JumpJet::from_value(100.0)),
        0.1,
    )
    .expect("open step");
    let mut limit_state = state(
        W15JumpJet::variable(130.0, 0),
        W15JumpJet::variable(100.0, 1),
    );
    limit_state.regime = W15SessionRegime::LimitUp;
    let limit = w15_limit_vwap_step_report(&ctx, &limit_state, 0.1).expect("limit step");
    let volume = |row: &[f64]| row[0] * 10.0 + (row[1] + row[2]) * 2.5;
    assert!((open.state.q20.val - 0.05 * (10.0 + volume(&prepared.regime_rows[0]))).abs() < 1e-12);
    assert!((limit.state.q20.val - 0.05 * (2.5 + volume(&prepared.regime_rows[1]))).abs() < 1e-12);
    assert!(!limit.discontinuity_lanes[0]);
    assert!(limit.discontinuity_lanes[1]);
    assert!(limit.boundary_flux_residual.abs() > 0.0);
}

#[test]
fn prepare_rejects_working_cell_budget() {
    let fixture = W15FixtureData::new(100.0, 0.2, 0.02);
    let fixing = fixture.fixing(0.5);
    let problem = fixture.problem(&fixing);
    let cfg = W15LimitVwapConfig {
        board: W15BoardBand::Main10,
        reset_floor: 0.0,
        audited_bps: 0.0,
        contractual_min: 0.0,
        projection: CbVwapRollingProjection::LinearInterp,
        jump_nodes: 1,
        max_working_cells: 10,
    };
    assert!(w15_limit_vwap_prepare(&problem, &cfg).is_err());
}

fn config() -> W15LimitVwapConfig {
    W15LimitVwapConfig {
        board: W15BoardBand::Main10,
        reset_floor: 0.0,
        audited_bps: 0.0,
        contractual_min: 0.0,
        projection: CbVwapRollingProjection::LinearInterp,
        jump_nodes: 3,
        max_working_cells: 100_000,
    }
}

fn identity_rows() -> Vec<Vec<f64>> {
    (0..5)
        .map(|i| (0..5).map(|j| f64::from(i == j)).collect())
        .collect()
}

fn no_default_model() -> EbTwoNameJumpModel {
    EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.0],
            underlying_only: vec![0.0],
            common: vec![0.0],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    }
}

fn regime_params() -> [W15RegimeParams; 5] {
    [W15RegimeParams {
        sigma: 0.0,
        jump_intensity: 0.0,
        volume_rate: 0.0,
        turnover_collapse: 0.25,
        transition_up: 0.0,
        transition_down: 0.0,
    }; 5]
}

fn short_fixture(spot: f64) -> W15FixtureData {
    let mut fixture = W15FixtureData::new(spot, 0.0, 0.0);
    fixture.contract.spec.spec.maturity_date = valuation().add_days(2);
    // Most fixtures test European terminal entitlements, not voluntary early election.
    fixture.contract.spec.spec.conversion.window_start = valuation().add_days(2);
    fixture.contract.spec.spec.resets[0].effective_date = valuation().add_days(1);
    fixture
}

fn compact_price(
    problem: &CbVwapRollingResetProblem<'_>,
    parameters: &[CbVwapRollingResetRiskParameter],
) -> (CbVwapRollingResetReport, W15LimitVwapReport) {
    let mut prepared =
        w15_limit_vwap_prepare_with_regime_rows(problem, &config(), &identity_rows())
            .expect("prepare compact grid");
    prepared.spot_nodes = vec![
        problem.market.spot * 0.9,
        problem.market.spot,
        problem.market.spot * 1.1,
    ];
    price_w15_limit_vwap_with_diagnostics(
        problem,
        &prepared,
        &CbVwapRollingResetTangentRequest { parameters },
    )
    .expect("compact price")
}

fn conversion_payoff(spot: f64, strike: f64) -> (f64, f64) {
    let whole = (100.0 / strike).floor();
    let remainder = 100.0 - whole * strike;
    (whole * spot + remainder, remainder)
}

#[test]
fn configured_regime_rows_route_step_and_validate_every_entry() {
    let fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let fixing = fixture.fixing(0.0);
    let problem = fixture.problem(&fixing);
    let model = no_default_model();
    let mut params = regime_params();
    params[0].volume_rate = 10.0;
    params[1].volume_rate = 10.0;
    for (destination, expected_spot) in [(1, 110.0), (2, 90.0), (3, 100.0), (4, 100.0)] {
        let mut rows = identity_rows();
        rows[0] = vec![0.0; 5];
        rows[0][destination] = 1.0;
        let prepared = w15_limit_vwap_prepare_with_regime_rows(&problem, &config(), &rows)
            .expect("caller rows");
        let ctx = W15KernelContext {
            market: &fixture.market,
            model: &model,
            prepared: &prepared,
            regime_params: &params,
        };
        let report = w15_limit_vwap_step_report(
            &ctx,
            &state(W15JumpJet::from_value(100.0), W15JumpJet::from_value(100.0)),
            0.1,
        )
        .expect("routed step");
        assert_eq!(
            report.state.regime,
            [
                W15SessionRegime::Open,
                W15SessionRegime::LimitUp,
                W15SessionRegime::LimitDown,
                W15SessionRegime::Suspended,
                W15SessionRegime::NoTrade
            ][destination]
        );
        assert!((report.state.spot.val - expected_spot).abs() < 1e-11);
        assert!(report.regime_mass_residual.abs() < 1e-12);
        assert!(report.jump_mass_residual.abs() < 1e-12);
    }
    for bad in [-0.1, f64::NAN, 1.1] {
        let mut rows = identity_rows();
        rows[4][0] = bad;
        assert!(w15_limit_vwap_prepare_with_regime_rows(&problem, &config(), &rows).is_err());
    }
    let mut rows = identity_rows();
    rows[3][3] -= 2e-12;
    assert!(w15_validate_regime_matrix(&rows).is_err());
    rows[3][3] += 1.5e-12;
    assert!(w15_validate_regime_matrix(&rows).is_ok());
    rows[2].pop();
    assert!(w15_validate_regime_matrix(&rows).is_err());
}

#[test]
fn canonical_twenty_session_dfa_counts_and_expires_hits() {
    let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    fixture.contract.spec.spec.resets[0].trigger = Some(ccb::TriggerRule {
        threshold: 15.0,
        required_days: 1,
        window_days: 20,
        missing_policy: ccb::MissingObservationPolicy::CountAsNonQualifying,
        direction: ccb::TriggerDirection::AtLeast,
    });
    let fixing = fixture.fixing(0.0);
    let problem = fixture.problem(&fixing);
    let prepared = w15_limit_vwap_prepare_with_regime_rows(&problem, &config(), &identity_rows())
        .expect("20-session DFA");
    assert_eq!(prepared.history_window, 20);
    assert_eq!(prepared.legal_history_states, 21);
    let hit = prepared.history_transitions[0][1];
    assert_ne!(hit, 0);
    let mut expired = hit;
    for _ in 0..19 {
        expired = prepared.history_transitions[expired][0];
        assert_ne!(expired, 0);
    }
    assert_eq!(prepared.history_transitions[expired][0], 0);
    let model = no_default_model();
    let params = regime_params();
    let ctx = W15KernelContext {
        market: &fixture.market,
        model: &model,
        prepared: &prepared,
        regime_params: &params,
    };
    let high = state(W15JumpJet::from_value(200.0), W15JumpJet::from_value(200.0));
    assert_eq!(
        w15_limit_vwap_step(&ctx, &high, 1.0 / 252.0)
            .expect("qualifying close")
            .history,
        hit
    );
    let mut halted = high;
    halted.regime = W15SessionRegime::Suspended;
    assert_eq!(
        w15_limit_vwap_step(&ctx, &halted, 1.0 / 252.0)
            .expect("halt consumes failure")
            .history,
        0
    );
}

#[test]
fn history_quotient_preserves_ages_and_joint_reachability() {
    let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let rule = ccb::TriggerRule {
        threshold: 15.0,
        required_days: 2,
        window_days: 3,
        missing_policy: ccb::MissingObservationPolicy::CountAsNonQualifying,
        direction: ccb::TriggerDirection::AtLeast,
    };
    fixture.contract.spec.spec.resets[0].trigger = Some(rule);
    let fixing = fixture.fixing(0.0);
    let prepared =
        w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).expect("2-of-3 DFA");
    assert_eq!(prepared.legal_history_states, 6);
    let young = prepared.history_transitions[0][1];
    let older = prepared.history_transitions[young][0];
    assert_ne!(young, older);
    assert_ne!(
        prepared.history_transitions[young][1],
        prepared.history_transitions[older][1]
    );
    fixture.contract.spec.spec.resets[0].trigger = Some(ccb::TriggerRule {
        threshold: 9.0,
        window_days: 1,
        required_days: 1,
        direction: ccb::TriggerDirection::AtMost,
        ..rule
    });
    fixture
        .contract
        .spec
        .spec
        .issuer_calls
        .push(ccb::IssuerCallWindow {
            start_date: valuation().add_days(1),
            end_date: valuation().add_days(20),
            price: 123.0,
            notice_days: 0,
            hard_protection_until: None,
            trigger: Some(ccb::TriggerRule {
                threshold: 11.0,
                required_days: 1,
                window_days: 1,
                ..rule
            }),
            clean_price: false,
            call_waivers: vec![],
        });
    let fixing = fixture.fixing(0.0);
    let prepared = w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).expect("joint DFA");
    assert_eq!(
        prepared.legal_history_states, 3,
        "mutually exclusive high/low hits cannot form a fourth state"
    );
}

#[test]
fn backward_history_gates_soft_call_and_halted_close() {
    let mut fixture = short_fixture(110.0);
    fixture.contract.spec.spec.maturity_date = valuation().add_days(1);
    fixture.contract.spec.spec.maturity_redemption_pct = 200.0;
    fixture.contract.spec.spec.conversion.window_end = valuation();
    fixture
        .contract
        .spec
        .spec
        .issuer_calls
        .push(ccb::IssuerCallWindow {
            start_date: valuation().add_days(1),
            end_date: valuation().add_days(1),
            price: 123.0,
            notice_days: 0,
            hard_protection_until: None,
            trigger: Some(ccb::TriggerRule {
                threshold: 10.4,
                required_days: 1,
                window_days: 20,
                missing_policy: ccb::MissingObservationPolicy::CountAsNonQualifying,
                direction: ccb::TriggerDirection::AtLeast,
            }),
            clean_price: false,
            call_waivers: vec![],
        });
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let mut problem = fixture.problem(&fixing);
    let (called, diagnostics) = compact_price(&problem, &[]);
    assert_eq!(called.history_states, 21);
    assert!(
        (called.dirty_value - 123.0).abs() < 1e-9,
        "{}",
        called.dirty_value
    );
    assert!((called.cash_component - 123.0).abs() < 1e-9);
    assert!(diagnostics.cash_ordering_residual < 1e-12);
    let statuses = [ccb::CbRollingObservationSession {
        date: valuation().add_days(1),
        status: ccb::ObservationStatus::Suspended,
    }];
    problem.future_sessions = &statuses;
    let (halted, _) = compact_price(&problem, &[]);
    assert!((halted.dirty_value - 200.0).abs() < 1e-9);
    assert!(halted.dirty_value > called.dirty_value);
}

#[test]
fn backward_history_gates_downward_reset() {
    let mut fixture = short_fixture(90.0);
    for s in &mut fixture.fixing_sessions {
        s.realized.as_mut().unwrap().turnover_amount = 85.0;
    }
    fixture.contract.spec.spec.resets[0].trigger = Some(ccb::TriggerRule {
        threshold: 9.2,
        required_days: 1,
        window_days: 1,
        missing_policy: ccb::MissingObservationPolicy::CountAsNonQualifying,
        direction: ccb::TriggerDirection::AtMost,
    });
    let mut fixing = fixture.fixing(1.0);
    fixing.effective_date = valuation().add_days(1);
    let mut problem = fixture.problem(&fixing);
    let (reset, _) = compact_price(&problem, &[]);
    let statuses = [ccb::CbRollingObservationSession {
        date: valuation().add_days(1),
        status: ccb::ObservationStatus::Suspended,
    }];
    problem.future_sessions = &statuses;
    let (unchanged, _) = compact_price(&problem, &[]);
    assert!(
        (unchanged.dirty_value - conversion_payoff(90.0, 10.37).0).abs() < 1e-9,
        "{}",
        unchanged.dirty_value
    );
    assert!(reset.dirty_value > unchanged.dirty_value + 50.0);
    assert!((0.0..=reset.dirty_value).contains(&reset.cash_component));
}
#[test]
fn poisson_slab_has_exact_no_jump_mass_above_old_clip() {
    for mean in [2.0_f64, 8.0] {
        let lambda = 365.0;
        let rate = lambda * 0.2;
        let mut fixture = short_fixture(100.0);
        fixture.market = w15_market(100.0, 0.0, rate);
        fixture.contract.spec.spec.maturity_date = valuation().add_days(mean as i32);
        fixture.contract.spec.spec.resets[0].effective_date = valuation().add_days(mean as i32);
        // A single reopening session, even when the elapsed-time Poisson mean is large.
        fixture.contract.future_exchange_dates = vec![valuation().add_days(mean as i32)];
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(mean as i32);
        let mut problem = fixture.problem(&fixing);
        problem.jumps = Some(CcbJumpModel::Merton {
            lambda,
            mu_j: 1.2_f64.ln(),
            sigma_j: 0.0,
        });
        let (report, diagnostics) = compact_price(&problem, &[]);
        let (base, cash) = conversion_payoff(100.0, 10.37);
        let jumped = conversion_payoff(110.0, 10.37).0;
        let p0 = (-mean).exp();
        let expected = (-rate * mean / 365.0).exp() * (p0 * base + (1.0 - p0) * jumped);
        assert!(
            (report.dirty_value - expected).abs() < 2e-8,
            "mean={mean}: {} vs {expected}",
            report.dirty_value
        );
        assert!((report.cash_component - cash * (-rate * mean / 365.0).exp()).abs() < 1e-10);
        assert!(report.max_mass_residual < 1e-12);
        // Outer rows leave this deliberately compact chart; the final scatter reports it.
        assert!(report.max_stock_moment_residual > 0.0);
        assert!(report.poisson_series_error_bound < 1e-12);
        assert!(diagnostics.cash_ordering_residual < 1e-12);
    }
}

#[test]
fn prepared_jump_moments_match_merton_and_kou_compensators() {
    let fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let fixing = fixture.fixing(0.0);
    for (jump, expected) in [
        (
            CcbJumpModel::Merton {
                lambda: 2.0,
                mu_j: -0.12,
                sigma_j: 0.4,
            },
            (-0.12_f64 + 0.5 * 0.4 * 0.4).exp(),
        ),
        (
            CcbJumpModel::Kou {
                lambda: 8.0,
                p_up: 0.3,
                eta_up: 4.0,
                eta_down: 3.0,
            },
            0.3 * 4.0 / 3.0 + 0.7 * 3.0 / 4.0,
        ),
    ] {
        let mut problem = fixture.problem(&fixing);
        problem.jumps = Some(jump);
        let prepared = w15_limit_vwap_prepare(&problem, &config()).expect("model quadrature");
        assert!((prepared.jump_bins.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            (prepared.jump_bins.iter().map(|(x, p)| x * p).sum::<f64>() - expected).abs() < 1e-12
        );
        assert!(
            prepared
                .jump_bins
                .iter()
                .all(|(x, p)| *x > 0.0 && *p >= 0.0)
        );
    }
}

#[test]
fn step_uses_prepared_jump_distribution_not_only_its_mean() {
    let fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let fixing = fixture.fixing(0.0);
    let mut prepared = w15_limit_vwap_prepare_with_regime_rows(
        &fixture.problem(&fixing),
        &config(),
        &identity_rows(),
    )
    .expect("prepare");
    let model = no_default_model();
    let mut params = regime_params();
    params[0].jump_intensity = 20.0;
    let initial = state(W15JumpJet::from_value(100.0), W15JumpJet::from_value(100.0));
    prepared.jump_bins = vec![(1.0, 1.0)];
    let deterministic = w15_limit_vwap_step(
        &W15KernelContext {
            market: &fixture.market,
            model: &model,
            prepared: &prepared,
            regime_params: &params,
        },
        &initial,
        0.1,
    )
    .expect("identity jumps");
    // Unit mean, but asymmetric tail clipping changes the projected moment.
    prepared.jump_bins = vec![(0.95, 0.8), (1.2, 0.2)];
    let distributed = w15_limit_vwap_step_report(
        &W15KernelContext {
            market: &fixture.market,
            model: &model,
            prepared: &prepared,
            regime_params: &params,
        },
        &initial,
        0.1,
    )
    .expect("projected jump law");
    assert!((deterministic.spot.val - 100.0).abs() < 1e-10);
    assert!((distributed.state.spot.val - deterministic.spot.val).abs() > 0.1);
    assert!((90.0..=110.0).contains(&distributed.state.spot.val));
    assert!(distributed.jump_mass_residual < 1e-12);
    assert!(distributed.boundary_flux_residual > 0.0);
}

#[test]
fn partial_redemption_scales_continuation_and_adds_cash_payout() {
    let mut fixture = short_fixture(100.0);
    fixture.contract.spec.spec.corporate_actions = vec![
        CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(1),
            fraction: 0.25,
            source_id: "first".into(),
        },
        CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(2),
            fraction: 0.4,
            source_id: "second".into(),
        },
    ];
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (report, diagnostics) = compact_price(&fixture.problem(&fixing), &[]);
    let (base, cash) = conversion_payoff(100.0, 10.37);
    assert!((report.dirty_value - (0.45 * base + 55.0)).abs() < 1e-9);
    assert!((report.cash_component - (0.45 * cash + 55.0)).abs() < 1e-9);
    assert!(diagnostics.cash_ordering_residual < 1e-12);
}

#[test]
fn downward_reset_applies_floor_cap_and_contract_tick_to_every_layer() {
    for (requested, upper, expected) in [
        (8.41337, 8.41, 8.41),
        (1.0, 12.0, 8.41),
        (20.0, 12.0, 10.37),
    ] {
        let mut fixture = short_fixture(100.0);
        fixture
            .contract
            .spec
            .spec
            .conversion_settlement
            .price_decimals = 2;
        fixture.contract.spec.spec.resets[0].lower_bound = 8.405;
        fixture.contract.spec.spec.resets[0].upper_bound = Some(upper);
        fixture
            .contract
            .spec
            .spec
            .corporate_actions
            .push(CorporateAction::DownwardReset {
                effective_date: valuation().add_days(1),
                new_price: requested,
                source_id: "reset-map".into(),
            });
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(1);
        let (report, _) = compact_price(&fixture.problem(&fixing), &[]);
        let payoff = conversion_payoff(100.0, expected);
        assert!(
            (report.dirty_value - payoff.0).abs() < 1e-8,
            "requested={requested}, got {} expected {}",
            report.dirty_value,
            payoff.0
        );
        assert!((report.cash_component - payoff.1).abs() < 1e-9);
    }
}

#[test]
fn eb_dividend_uses_proportional_exchange_price_and_ccb_uses_additive_price() {
    for (class, expected_strike) in [
        (InstrumentClass::PublicOffering, 8.37),
        (InstrumentClass::Exchangeable, 10.1626),
    ] {
        let mut fixture = short_fixture(100.0);
        fixture.contract.spec.spec.instrument_class = class.clone();
        fixture
            .contract
            .spec
            .spec
            .corporate_actions
            .push(CorporateAction::Dividend {
                ex_date: valuation().add_days(1),
                amount_per_share: 2.0,
                source_id: "dividend-map".into(),
            });
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(1);
        let (report, diagnostics) = compact_price(&fixture.problem(&fixing), &[]);
        let payoff = conversion_payoff(98.0, expected_strike);
        assert!(
            (report.dirty_value - payoff.0).abs() < 1e-7,
            "{class:?}: {} vs {}",
            report.dirty_value,
            payoff.0
        );
        assert!((report.cash_component - payoff.1).abs() < 1e-8);
        assert!(diagnostics.cash_ordering_residual < 1e-12);
    }
}

#[test]
fn split_preserves_turnover_and_invalid_actions_are_rejected() {
    let mut initial = state(W15JumpJet::from_value(100.0), W15JumpJet::from_value(100.0));
    initial.u20 = W15JumpJet::from_value(1_000.0);
    initial.q20 = W15JumpJet::from_value(10.0);
    let split = CorporateAction::BonusOrSplit {
        effective_date: valuation(),
        factor: 2.0,
        source_id: "split".into(),
    };
    let result = w15_apply_corporate_action(initial, &split).expect("split map");
    assert_eq!(result.spot.val, 50.0);
    assert_eq!(result.q20.val, 20.0);
    assert_eq!(result.u20.val, 1_000.0);
    for fraction in [-0.1, 1.1, f64::NAN] {
        let action = CorporateAction::PartialRedemption {
            effective_date: valuation(),
            fraction,
            source_id: "invalid".into(),
        };
        assert!(w15_apply_corporate_action(initial, &action).is_err());
    }
}

#[test]
fn every_fixing_is_priced_and_second_fixing_data_is_validated() {
    let mut fixture = short_fixture(100.0);
    for s in &mut fixture.fixing_sessions {
        s.realized.as_mut().unwrap().turnover_amount = 85.0;
    }
    let mut second_rule = fixture.contract.spec.spec.resets[0].clone();
    second_rule.effective_date = valuation().add_days(2);
    second_rule.source_id = "second-reset".into();
    fixture.contract.spec.spec.resets.push(second_rule);
    let mut second_sessions = w15_sessions();
    for session in &mut second_sessions {
        session.realized.as_mut().unwrap().turnover_amount = 85.0;
        session.date = session.date.add_days(-30);
    }
    let mut first = fixture.fixing(0.0);
    first.effective_date = valuation().add_days(1);
    let mut second = fixture.fixing(1.0);
    second.reset_index = 1;
    second.effective_date = valuation().add_days(2);
    second.sessions = &second_sessions;
    second.candidate = CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 };
    let single = compact_price(&fixture.problem(&first), &[]).0;
    let fixings = [first, second];
    let mut problem = fixture.problem(&fixings[0]);
    problem.fixings = &fixings;
    let multiple = compact_price(&problem, &[]).0;
    assert!(multiple.dirty_value > single.dirty_value + 100.0);
    let duplicate_statuses = [
        ccb::CbRollingObservationSession {
            date: valuation().add_days(1),
            status: ccb::ObservationStatus::Traded,
        },
        ccb::CbRollingObservationSession {
            date: valuation().add_days(1),
            status: ccb::ObservationStatus::Suspended,
        },
    ];
    problem.future_sessions = &duplicate_statuses;
    assert!(w15_limit_vwap_prepare(&problem, &config()).is_err());
    second_sessions[10]
        .realized
        .as_mut()
        .expect("historical")
        .traded_volume = f64::NAN;
    let mut bad_second = fixture.fixing(1.0);
    bad_second.reset_index = 1;
    bad_second.effective_date = valuation().add_days(2);
    bad_second.sessions = &second_sessions;
    let mut first = fixture.fixing(0.0);
    first.effective_date = valuation().add_days(1);
    let bad_fixings = [first, bad_second];
    let mut bad_problem = fixture.problem(&bad_fixings[0]);
    bad_problem.fixings = &bad_fixings;
    assert!(w15_limit_vwap_prepare(&bad_problem, &config()).is_err());
}

#[test]
fn duplicate_fixing_dates_and_historical_band_violations_are_rejected() {
    let fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let mut sessions = w15_sessions();
    sessions[3].date = sessions[2].date;
    let mut fixing = fixture.fixing(0.0);
    fixing.sessions = &sessions;
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_err());
    sessions[3].date = valuation().add_days(-17);
    sessions[15]
        .realized
        .as_mut()
        .expect("realized")
        .turnover_amount = 2_000.0;
    let mut fixing = fixture.fixing(0.0);
    fixing.sessions = &sessions;
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_err());
    let fixings = [fixture.fixing(0.0), fixture.fixing(0.0)];
    let mut problem = fixture.problem(&fixings[0]);
    problem.fixings = &fixings;
    assert!(w15_limit_vwap_prepare(&problem, &config()).is_err());
}

#[test]
fn historical_halt_carries_close_and_never_supplies_turnover() {
    let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    let halt_date = fixture.fixing_sessions[1].date;
    let status = [ccb::CbRollingObservationSession {
        date: halt_date,
        status: ccb::ObservationStatus::Suspended,
    }];
    let fixing = fixture.fixing(0.0);
    let mut problem = fixture.problem(&fixing);
    problem.future_sessions = &status;
    assert!(w15_limit_vwap_prepare(&problem, &config()).is_err());
    fixture.fixing_sessions[1].realized = Some(CbVwapRollingRealizedSession {
        turnover_amount: 0.0,
        traded_volume: 0.0,
    });
    fixture.contract.trigger_audit.push(ccb::TriggerAuditEntry {
        date: halt_date,
        close: Some(102.0),
        conversion_price: 10.37,
        qualifying: false,
        status: ccb::ObservationStatus::Suspended,
        reason: "halt close".into(),
    });
    let fixing = fixture.fixing(0.0);
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_err());
    fixture.contract.trigger_audit[0].close = Some(100.0);
    let fixing = fixture.fixing(0.0);
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_ok());
}

#[test]
fn future_status_overrides_apply_to_all_fixing_sessions() {
    let fixture = short_fixture(100.0);
    let volume = [CbVwapRollingVolumeSlice {
        start_time: 0.0,
        end_time: 1.0 / 252.0,
        volume_rate: 2_520.0,
    }];
    let zero_volume = [CbVwapRollingVolumeSlice {
        volume_rate: 0.0,
        ..volume[0]
    }];
    let underflow_volume = [CbVwapRollingVolumeSlice {
        volume_rate: f64::from_bits(1),
        ..volume[0]
    }];
    let mut sessions = w15_sessions();
    for (i, session) in sessions.iter_mut().enumerate().skip(18) {
        session.date = valuation().add_days((i - 17) as i32);
        session.realized = None;
        session.future_volume = &volume;
    }
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(2);
    fixing.sessions = &sessions;
    let problem = fixture.problem(&fixing);
    let no_override = w15_limit_vwap_prepare(&problem, &config()).expect("all traded");
    assert_eq!(no_override.accumulator_nodes[2].last(), Some(&200.0));
    for status in [
        ccb::ObservationStatus::Suspended,
        ccb::ObservationStatus::NoTrade,
    ] {
        let statuses = [ccb::CbRollingObservationSession {
            date: valuation().add_days(1),
            status,
        }];
        let mut audited_contract = fixture.contract.clone();
        audited_contract.trigger_audit.push(ccb::TriggerAuditEntry {
            date: valuation().add_days(1),
            close: None,
            conversion_price: 10.37,
            qualifying: false,
            status,
            reason: "future halt".into(),
        });
        for future_volume in [
            volume.as_slice(),
            underflow_volume.as_slice(),
            &[],
            zero_volume.as_slice(),
        ] {
            sessions[18].future_volume = future_volume;
            let mut fixing = fixture.fixing(0.0);
            fixing.effective_date = valuation().add_days(2);
            fixing.sessions = &sessions;
            let mut problem = fixture.problem(&fixing);
            problem.future_sessions = &statuses;
            if future_volume.iter().any(|slice| slice.volume_rate != 0.0) {
                for (contract, future_sessions) in [
                    (&fixture.contract, statuses.as_slice()),
                    (&audited_contract, &[]),
                ] {
                    problem.contract = contract;
                    problem.future_sessions = future_sessions;
                    assert!(w15_limit_vwap_prepare(&problem, &config()).is_err());
                    assert!(
                        price_w15_limit_vwap_with_tangents(
                            &problem,
                            &no_override,
                            &CbVwapRollingResetTangentRequest { parameters: &[] },
                        )
                        .is_err()
                    );
                }
            } else {
                let prepared =
                    w15_limit_vwap_prepare(&problem, &config()).expect("zero-volume future halt");
                assert_eq!(prepared.accumulator_nodes[2].last(), Some(&190.0));
                if future_volume.is_empty() {
                    let (report, _) = compact_price(&problem, &[]);
                    assert!((0.0..=report.dirty_value).contains(&report.cash_component));
                }
            }
        }
    }
    let missing = [CbVwapRollingSession {
        date: valuation(),
        realized: None,
        future_volume: &[],
    }];
    let mut invalid_sessions = w15_sessions();
    invalid_sessions[19].date = missing[0].date;
    invalid_sessions[19].realized = None;
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(2);
    fixing.sessions = &invalid_sessions;
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_err());
}
#[test]
fn ordering_diagnostic_measures_raw_negative_cash_before_clamping() {
    let mut fixture = short_fixture(100.0);
    fixture.contract.coupons.push(ccb::ResolvedCoupon {
        accrual_start: valuation(),
        accrual_end: valuation().add_days(1),
        payment_date: valuation().add_days(1),
        accrual_fraction: 1.0 / 365.0,
        rate: Some(-0.1),
        amount: Some(-10.0),
        ex_coupon_date: None,
    });
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let p = fixture.problem(&fixing);
    let prepared =
        w15_limit_vwap_prepare_with_regime_rows(&p, &config(), &identity_rows()).unwrap();
    assert!(
        price_w15_limit_vwap_with_diagnostics(
            &p,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] }
        )
        .is_err()
    );
}

#[test]
fn smooth_zero_claim_keeps_zero_tangents_but_active_cash_boundary_does_not() {
    let mut fixture = short_fixture(100.0);
    fixture.contract.spec.spec.maturity_redemption_pct = 0.0;
    fixture.contract.spec.spec.conversion.window_end = valuation();
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (zero, diagnostics) = compact_price(
        &fixture.problem(&fixing),
        &[CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate),
        )],
    );
    assert_eq!(zero.dirty_value, 0.0);
    assert_eq!(zero.cash_component, 0.0);
    assert_eq!(diagnostics.cash_ordering_residual, 0.0);
    assert_eq!(
        zero.sensitivities[0].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
    assert_eq!(zero.sensitivities[0].dirty_value, Some(0.0));
    assert_eq!(zero.sensitivities[0].cash_component, Some(0.0));
    assert!(!diagnostics.discontinuity_lanes[0]);
    fixture.contract.spec.spec.conversion.window_end = valuation().add_days(2);
    fixture.contract.state.conversion_price = 10.0;
    fixture.contract.state.conversion_ratio = 10.0;
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (cash_boundary, _) = compact_price(
        &fixture.problem(&fixing),
        &[CbVwapRollingResetRiskParameter::InitialConversionPrice],
    );
    assert_eq!(cash_boundary.cash_component, 0.0);
    assert_eq!(
        cash_boundary.sensitivities[0].status,
        DeliveryDerivativeStatus::NumericalDomainBoundary
    );
    assert!(cash_boundary.sensitivities[0].cash_component.is_none());
}

#[test]
fn cash_equals_dirty_with_disagreeing_approval_tangents_is_not_smooth() {
    let mut fixture = short_fixture(9.0);
    for s in &mut fixture.fixing_sessions {
        s.realized.as_mut().unwrap().turnover_amount = 80.0;
    }
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    fixing.candidate = CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.8 };
    let (report, diagnostics) = compact_price(
        &fixture.problem(&fixing),
        &[CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: 0 }],
    );
    assert!((report.dirty_value - 100.0).abs() < 1e-9);
    assert!((report.cash_component - report.dirty_value).abs() < 1e-12);
    assert!(diagnostics.cash_ordering_residual < 1e-12);
    assert_eq!(
        report.sensitivities[0].status,
        DeliveryDerivativeStatus::NumericalDomainBoundary
    );
    assert!(report.sensitivities[0].dirty_value.is_none());
    assert!(report.sensitivities[0].cash_component.is_none());
}
#[test]
fn canonical_twenty_session_counts_are_not_count_only_histories() {
    for (required_days, expected) in [(2, 210), (20, 21)] {
        let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
        fixture.contract.spec.spec.resets[0].trigger = Some(ccb::TriggerRule {
            threshold: 15.0,
            required_days,
            window_days: 20,
            missing_policy: ccb::MissingObservationPolicy::CountAsNonQualifying,
            direction: ccb::TriggerDirection::AtLeast,
        });
        let fixing = fixture.fixing(0.0);
        let prepared = w15_limit_vwap_prepare(&fixture.problem(&fixing), &config())
            .expect("canonical 20-day quotient");
        assert_eq!(prepared.legal_history_states, expected);
        assert!(
            prepared
                .history_transitions
                .iter()
                .flatten()
                .all(|h| *h < expected)
        );
    }
}

#[test]
fn historical_band_tolerance_does_not_hide_a_real_violation() {
    let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
    fixture.fixing_sessions[1]
        .realized
        .as_mut()
        .expect("realized")
        .turnover_amount = 10.0 * (110.0 + 1e-9);
    let fixing = fixture.fixing(0.0);
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_ok());
    fixture.fixing_sessions[1]
        .realized
        .as_mut()
        .expect("realized")
        .turnover_amount = 10.0 * (110.0 + 1e-5);
    let fixing = fixture.fixing(0.0);
    assert!(w15_limit_vwap_prepare(&fixture.problem(&fixing), &config()).is_err());
}

fn backward_slab<'a>(
    grid: W15LimitVwapSlabGrid<'a>,
    rows: &'a [Vec<f64>],
    params: &'a [W15RegimeParams],
) -> W15LimitVwapBackwardSlab<'a> {
    W15LimitVwapBackwardSlab {
        grid,
        date: valuation().add_days(1),
        session_close: true,
        status: None,
        regime_rows: rows,
        regime_params: params,
        contributions: &[],
        jump_bins: &[(1.0, 1.0)],
        band: W15BoardBand::Main10.limit_band(),
        dt: 1.0 / 365.0,
        stock_dt: 1.0 / 365.0,
        sigma: W15JumpJet::from_value(0.0),
        rate: W15JumpJet::from_value(0.0),
        borrow: W15JumpJet::from_value(0.0),
        hazard: W15JumpJet::from_value(0.0),
        oas: W15JumpJet::from_value(0.0),
        jump_intensity: W15JumpJet::from_value(0.0),
        recovery: W15JumpJet::from_value(0.0),
    }
}

fn limit_up_rows() -> Vec<Vec<f64>> {
    vec![vec![0.0, 1.0, 0.0, 0.0, 0.0]; 5]
}

#[test]
fn backward_slab_compounds_daily_reference_close_not_intraday_jumps() {
    let spots = [81.0, 90.0, 100.0, 110.0, 121.0, 133.1].map(W15JumpJet::from_value);
    let strikes = [W15JumpJet::from_value(1.0)];
    let rows = limit_up_rows();
    let params = regime_params();
    let slab = backward_slab(
        W15LimitVwapSlabGrid {
            accumulator_nodes: &[],
            spot_nodes: &spots,
            strike_nodes: &strikes,
            history_states: 1,
        },
        &rows,
        &params,
    );
    let mut values = (0..5)
        .flat_map(|_| {
            spots.iter().map(|s| W15LimitVwapValue {
                dirty: *s,
                cash: W15JumpJet::from_value(0.0),
            })
        })
        .collect::<Vec<_>>();
    let mut diag = W15LimitVwapSlabDiagnostics::default();
    w15_limit_vwap_backward_slab(&mut values, &slab, &mut diag).expect("first session");
    assert!((values[2].dirty.val - 110.0).abs() < 1e-12);
    w15_limit_vwap_backward_slab(&mut values, &slab, &mut diag).expect("second session");
    assert!((values[2].dirty.val - 121.0).abs() < 1e-12);
    assert!(diag.max_mass_residual < 1e-12);

    let rows = identity_rows();
    // Many jumps in ONE session may reach 110, but must not compound its band.
    for mean in [2.0_f64, 8.0] {
        let mut slab = backward_slab(slab.grid, &rows, &params);
        slab.jump_bins = &[(1.2, 1.0)];
        slab.dt = mean / 365.0;
        slab.stock_dt = slab.dt;
        slab.jump_intensity = W15JumpJet::from_value(365.0);
        slab.rate = W15JumpJet::from_value(73.0); // compensated intraday drift is zero
        let mut values = (0..5)
            .flat_map(|_| {
                spots.iter().map(|s| W15LimitVwapValue {
                    dirty: *s,
                    cash: W15JumpJet::from_value(1.0),
                })
            })
            .collect::<Vec<_>>();
        let mut diag = W15LimitVwapSlabDiagnostics::default();
        w15_limit_vwap_backward_slab(&mut values, &slab, &mut diag).expect("uniformized session");
        let discount = (-73.0 * slab.dt).exp();
        let expected = discount * (100.0 * (-mean).exp() + 110.0 * (1.0 - (-mean).exp()));
        assert!((values[2].dirty.val - expected).abs() < 1e-10);
        assert!((values[2].cash.val - discount).abs() < 1e-12);
        assert!(diag.max_mass_residual < 1e-12);
        assert!(diag.poisson_series_error_bound < 1e-12);
    }
}

#[test]
fn pricing_decomposes_exchange_sessions_and_rebases_the_ex_date_reference() {
    for (days, dividend, closing_spot) in [
        (2, 0.0, 121.0),
        (3, 0.0, 121.0),
        (5, 0.0, 133.1),
        (2, 2.0, 118.8),
    ] {
        let mut fixture = short_fixture(100.0);
        fixture.contract.spec.spec.maturity_date = valuation().add_days(days);
        fixture.contract.spec.spec.resets[0].effective_date = valuation().add_days(days);
        if dividend != 0.0 {
            fixture
                .contract
                .spec
                .spec
                .corporate_actions
                .push(CorporateAction::Dividend {
                    ex_date: valuation().add_days(2),
                    amount_per_share: dividend,
                    source_id: "moving-ex-close".into(),
                });
        }
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(days);
        let problem = fixture.problem(&fixing);
        let mut prepared =
            w15_limit_vwap_prepare_with_regime_rows(&problem, &config(), &limit_up_rows())
                .expect("daily-band grid");
        prepared.spot_nodes = vec![80.0, 90.0, 100.0, 108.0, 110.0, 118.8, 121.0, 133.1, 146.41];
        let report = price_w15_limit_vwap_with_tangents(
            &problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .expect("daily-band price");
        let (dirty, cash) = conversion_payoff(closing_spot, 10.37 - dividend);
        assert!(
            (report.dirty_value - dirty).abs() < 1e-8,
            "days={days}, dividend={dividend}: {} vs {dirty}",
            report.dirty_value
        );
        assert!((report.cash_component - cash).abs() < 1e-9);
    }
}

#[test]
fn backward_turnover_and_volume_half_pulls_match_forward_regime_rates() {
    let fixture = short_fixture(100.0);
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let mut prepared = w15_limit_vwap_prepare_with_regime_rows(
        &fixture.problem(&fixing),
        &config(),
        &identity_rows(),
    )
    .expect("volume fixture");
    let model = no_default_model();
    let mut params = regime_params();
    for p in &mut params {
        p.volume_rate = 10.0;
    }
    let spots = [80.0, 90.0, 100.0, 110.0, 121.0].map(W15JumpJet::from_value);
    let strikes = [W15JumpJet::from_value(1.0)];
    let axes = [vec![0.0, 25.0, 100.0, 500.0], vec![0.0, 0.25, 1.0, 10.0]];
    let na = axes[0].len() * axes[1].len();
    let terminal = (0..5 * na * spots.len())
        .map(|index| {
            let a = (index / spots.len()) % na;
            W15LimitVwapValue {
                dirty: W15JumpJet::from_value(1_000.0 + axes[0][a % axes[0].len()]),
                cash: W15JumpJet::from_value(10.0 + axes[1][a / axes[0].len()]),
            }
        })
        .collect::<Vec<_>>();
    let contributions = [
        W15LimitVwapAccumulatorContribution {
            date: valuation().add_days(1),
            axis: 0,
            slope: W15JumpJet::from_value(0.2),
            shift: W15JumpJet::from_value(0.0),
        },
        W15LimitVwapAccumulatorContribution {
            date: valuation().add_days(1),
            axis: 1,
            slope: W15JumpJet::from_value(0.0),
            shift: W15JumpJet::from_value(0.2),
        },
    ];
    let mut rows = identity_rows();
    for route_to_limit in [false, true] {
        if route_to_limit {
            rows[0] = rows[1].clone();
        }
        prepared.regime_rows.clone_from(&rows);
        let mut slab = backward_slab(
            W15LimitVwapSlabGrid {
                accumulator_nodes: &axes,
                spot_nodes: &spots,
                strike_nodes: &strikes,
                history_states: 1,
            },
            &rows,
            &params,
        );
        slab.dt = 0.2;
        slab.stock_dt = slab.dt;
        slab.contributions = &contributions;
        let mut values = terminal.clone();
        w15_limit_vwap_backward_slab(
            &mut values,
            &slab,
            &mut W15LimitVwapSlabDiagnostics::default(),
        )
        .expect("regime-weighted backward pull");
        for (regime, label) in [
            W15SessionRegime::Open,
            W15SessionRegime::LimitUp,
            W15SessionRegime::LimitDown,
            W15SessionRegime::Suspended,
            W15SessionRegime::NoTrade,
        ]
        .into_iter()
        .enumerate()
        {
            let mut initial = state(W15JumpJet::from_value(100.0), W15JumpJet::from_value(100.0));
            initial.regime = label;
            let forward = w15_limit_vwap_step(
                &W15KernelContext {
                    market: &fixture.market,
                    model: &model,
                    prepared: &prepared,
                    regime_params: &params,
                },
                &initial,
                0.2,
            )
            .expect("forward regime law");
            let value = values[regime * na * spots.len() + 2];
            assert!(
                (value.dirty.val - 1_000.0 - forward.u20.val).abs() < 1e-9,
                "{label:?}"
            );
            assert!(
                (value.cash.val - 10.0 - forward.q20.val).abs() < 1e-11,
                "{label:?}"
            );
        }
        for status in [
            ccb::ObservationStatus::Suspended,
            ccb::ObservationStatus::NoTrade,
        ] {
            slab.status = Some(status);
            let mut values = terminal.clone();
            w15_limit_vwap_backward_slab(
                &mut values,
                &slab,
                &mut W15LimitVwapSlabDiagnostics::default(),
            )
            .expect("explicit halt suppresses both half-pulls");
            assert_eq!(values[2].dirty.val, 1_000.0);
            assert_eq!(values[2].cash.val, 10.0);
        }
    }
}

#[test]
fn pricing_accumulates_regime_weighted_q20_and_q1_instead_of_fixed_volume() {
    let volume = [CbVwapRollingVolumeSlice {
        start_time: 0.0,
        end_time: 1.0 / 365.0,
        volume_rate: 3_650.0,
    }];
    for collapse in [0.0, 0.25, 1.0] {
        let mut fixture = short_fixture(8.0);
        fixture.contract.spec.spec.maturity_date = valuation().add_days(5);
        fixture.contract.spec.spec.resets[0].effective_date = valuation().add_days(2);
        fixture.contract.spec.spec.resets[0].upper_bound = Some(9.0);
        fixture.contract.spec.spec.resets[0].lower_bound = 8.4;
        let mut sessions = w15_sessions();
        for (i, s) in sessions.iter_mut().enumerate() {
            if i < 18 {
                s.realized
                    .as_mut()
                    .expect("historical session")
                    .turnover_amount = 90.0;
            } else {
                s.date = valuation().add_days((i - 17) as i32);
                s.realized = None;
                s.future_volume = &volume;
            }
        }
        let mut fixing = fixture.fixing(1.0);
        fixing.effective_date = valuation().add_days(2);
        fixing.sessions = &sessions;
        fixing.candidate = CbVwapRollingResetCandidate::AtFloor;
        fixing.contractual_price_floor = 8.4;
        let problem = fixture.problem(&fixing);
        let mut params = regime_params();
        for p in &mut params {
            p.volume_rate = 1.0;
            p.turnover_collapse = collapse;
        }
        params[0].transition_up = 1.0;
        params[1].transition_down = 1.0;
        let mut prepared = w15_limit_vwap_prepare_with_regime_params(&problem, &config(), &params)
            .expect("regime volumes");
        prepared.spot_nodes = vec![8.0, 8.8, 9.68];
        let first_turnover = 40.0 + 44.0 * collapse;
        let last_turnover = 44.0 * (1.0 + collapse);
        let half_locked_volume = 5.0 * collapse;
        prepared.accumulator_nodes = [
            vec![1_620.0, 1_660.0, 1_620.0 + first_turnover],
            vec![0.0, 44.0 * collapse, last_turnover],
            vec![
                180.0,
                185.0,
                185.0 + half_locked_volume,
                185.0 + 2.0 * half_locked_volume,
                190.0 + 2.0 * half_locked_volume,
            ],
            vec![0.0, half_locked_volume, 5.0 + half_locked_volume],
        ];
        for axis in &mut prepared.accumulator_nodes {
            axis.sort_by(f64::total_cmp);
            axis.dedup();
        }
        let report = price_w15_limit_vwap_with_tangents(
            &problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .expect("path-dependent volume price");
        let reset_price = (1_620.0 + first_turnover + last_turnover) / (190.0 + 10.0 * collapse);
        let (dirty, cash) = conversion_payoff(9.68, reset_price);
        assert!(
            (report.dirty_value - dirty).abs() < 1e-8,
            "collapse={collapse}: {} vs {dirty}",
            report.dirty_value
        );
        assert!((report.cash_component - cash).abs() < 1e-9);
    }
}

#[test]
fn pure_cash_claim_retains_matching_smooth_discount_tangents() {
    let mut fixture = short_fixture(100.0);
    fixture.market = w15_market(100.0, 0.0, 0.02);
    fixture.contract.spec.spec.conversion.window_end = valuation();
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (report, diagnostics) = compact_price(
        &fixture.problem(&fixing),
        &[CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate),
        )],
    );
    let expected = 100.0 * (-0.02_f64 * 2.0 / 365.0).exp();
    assert!((report.dirty_value - expected).abs() < 1e-10);
    assert_eq!(report.dirty_value, report.cash_component);
    let sensitivity = &report.sensitivities[0];
    assert_eq!(sensitivity.status, DeliveryDerivativeStatus::SmoothBranch);
    assert!(
        (sensitivity.dirty_value.expect("cash rate tangent") + expected * 2.0 / 365.0).abs()
            < 1e-10
    );
    assert_eq!(sensitivity.dirty_value, sensitivity.cash_component);
    assert!(!diagnostics.discontinuity_lanes[0]);
}

#[test]
fn backward_clamp_diagnostics_distinguish_smooth_zeros_and_active_lanes() {
    let spots = [W15JumpJet::from_value(100.0)];
    let strikes = [W15JumpJet::from_value(1.0)];
    let rows = identity_rows();
    let params = regime_params();
    let mut slab = backward_slab(
        W15LimitVwapSlabGrid {
            accumulator_nodes: &[],
            spot_nodes: &spots,
            strike_nodes: &strikes,
            history_states: 1,
        },
        &rows,
        &params,
    );
    slab.session_close = false;
    for (pair, expected_lanes) in [
        (W15LimitVwapValue::zero(), [false; 32]),
        (
            W15LimitVwapValue::cash(W15JumpJet::variable(10.0, 2)),
            [false; 32],
        ),
        (
            W15LimitVwapValue {
                dirty: W15JumpJet::variable(0.0, 0),
                cash: W15JumpJet::from_value(0.0),
            },
            std::array::from_fn(|lane| lane == 0),
        ),
        (
            W15LimitVwapValue {
                dirty: W15JumpJet::from_value(10.0),
                cash: W15JumpJet::variable(0.0, 1),
            },
            std::array::from_fn(|lane| lane == 1),
        ),
        (
            W15LimitVwapValue {
                dirty: W15JumpJet::variable(10.0, 3),
                cash: W15JumpJet::from_value(10.0),
            },
            std::array::from_fn(|lane| lane == 3),
        ),
        (
            W15LimitVwapValue {
                dirty: W15JumpJet::from_value(10.0),
                cash: W15JumpJet::from_value(11.0),
            },
            [true; 32],
        ),
        (
            W15LimitVwapValue::cash(W15JumpJet::from_value(-1.0)),
            [true; 32],
        ),
    ] {
        let mut values = vec![pair; 5];
        let mut diagnostics = W15LimitVwapSlabDiagnostics::default();
        let result = w15_limit_vwap_backward_slab(&mut values, &slab, &mut diagnostics);
        if pair.cash.val < 0.0 || pair.cash.val > pair.dirty.val {
            assert!(result.is_err());
            assert!(diagnostics.cash_ordering_residual > 0.0);
            continue;
        }
        result.expect("ordered cash slab");
        assert_eq!(diagnostics.clamp_kinks, expected_lanes);
        assert!(
            values
                .iter()
                .all(|v| 0.0 <= v.cash.val && v.cash.val <= v.dirty.val)
        );
    }
}

#[test]
fn public_backward_slab_rejects_invalid_geometry_and_nonfinite_transport() {
    let spots = [W15JumpJet::from_value(100.0)];
    let strikes = [W15JumpJet::from_value(1.0)];
    let rows = identity_rows();
    let params = regime_params();
    let mut slab = backward_slab(
        W15LimitVwapSlabGrid {
            accumulator_nodes: &[],
            spot_nodes: &spots,
            strike_nodes: &strikes,
            history_states: 1,
        },
        &rows,
        &params,
    );
    let price = |slab: &W15LimitVwapBackwardSlab<'_>, cells| {
        w15_limit_vwap_backward_slab(
            &mut vec![W15LimitVwapValue::cash(W15JumpJet::from_value(1.0)); cells],
            slab,
            &mut W15LimitVwapSlabDiagnostics::default(),
        )
    };
    assert!(price(&slab, 4).is_err());
    slab.grid.history_states = usize::MAX;
    assert!(price(&slab, 5).is_err());
    slab.grid.history_states = 1;
    slab.dt = 0.0;
    assert!(price(&slab, 5).is_err());
    slab.dt = 1.0;
    slab.band.tick_size = f64::NAN;
    assert!(price(&slab, 5).is_err());
    slab.band.tick_size = 0.01;
    slab.rate = W15JumpJet::from_value(f64::MAX);
    assert!(price(&slab, 5).is_err());
}

#[test]
fn non_exchange_cash_event_does_not_shorten_the_next_stock_session() {
    let mut fixture = short_fixture(100.0);
    fixture.contract.spec.spec.maturity_date = valuation().add_days(5);
    fixture.contract.spec.spec.resets[0].effective_date = valuation().add_days(5);
    fixture.market = w15_market(100.0, 0.0, 0.02);
    let price = |fixture: &W15FixtureData| {
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(5);
        compact_price(&fixture.problem(&fixing), &[]).0
    };
    let base = price(&fixture);
    fixture.contract.coupons.push(ccb::ResolvedCoupon {
        accrual_start: valuation(),
        accrual_end: valuation().add_days(3),
        payment_date: valuation().add_days(3),
        accrual_fraction: 3.0 / 365.0,
        rate: Some(0.0),
        amount: Some(0.0),
        ex_coupon_date: None,
    });
    let split = price(&fixture);
    assert!((base.dirty_value - split.dirty_value).abs() < 1e-9);
    assert!((base.cash_component - split.cash_component).abs() < 1e-11);
}

#[test]
fn effective_recovery_rate_unifies_lattice_afv_lsmc_and_limit_vwap() {
    use ccb::{
        AfvPdeConfig, ConversionSuspension, DiagnosticsRequest, LsmcConfig, TfLatticeConfig,
        price_afv_pde, price_lsmc_cb, price_tf_lattice,
    };

    let as_of = valuation();
    let maturity = as_of.add_days(9); // 2024-01-12 (Friday trading day)
    let t = 9.0_f64 / 365.0;
    let hazard = 2.0_f64;

    let build_case =
        |default_recovery: f64, market_recovery: Option<f64>, credit_support: CreditSupport| {
            let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
            let mut spec = fixture.contract.spec.spec.clone();
            spec.maturity_date = maturity;
            spec.conversion.window_end = maturity;
            spec.conversion.suspension_windows = vec![ConversionSuspension {
                start_date: as_of,
                end_date: maturity,
            }];
            spec.resets[0].effective_date = as_of.add_days(5);
            spec.default_terms.recovery_rate = default_recovery;
            spec.credit_support = credit_support;
            let calendar = fixture.contract.calendar.clone();
            fixture.contract =
                ccb::resolve_contract(spec.validate().expect("valid spec"), &calendar, as_of, None)
                    .expect("resolved contract");
            fixture.market = w15_market(100.0, 0.0, 0.0);
            fixture.market.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
                as_of,
                vec![1.0],
                vec![hazard],
            ));
            fixture.market.credit_recovery = market_recovery;
            fixture
        };

    let cases = [
        (
            "unsecured_default_terms_ignoring_zero_support",
            0.35,
            None,
            CreditSupport {
                guarantor: None,
                secured: false,
                recovery_rate: 0.0,
            },
            0.35,
        ),
        (
            "unsecured_market_override_ignoring_high_support",
            0.35,
            Some(0.20),
            CreditSupport {
                guarantor: None,
                secured: false,
                recovery_rate: 0.85,
            },
            0.20,
        ),
        (
            "secured_without_explicit_override_zero_support",
            0.40,
            Some(0.40),
            CreditSupport {
                guarantor: None,
                secured: true,
                recovery_rate: 0.0,
            },
            0.55,
        ),
        (
            "secured_default_support_uses_uplift",
            0.40,
            Some(0.40),
            CreditSupport {
                secured: true,
                ..CreditSupport::default()
            },
            0.55,
        ),
        (
            "guaranteed_without_explicit_override",
            0.40,
            Some(0.40),
            CreditSupport {
                guarantor: Some("GuarantorCo".into()),
                secured: false,
                recovery_rate: 0.0,
            },
            0.55,
        ),
        (
            "secured_with_explicit_collateral_floor",
            0.40,
            Some(0.40),
            CreditSupport {
                guarantor: None,
                secured: true,
                recovery_rate: 0.80,
            },
            0.80,
        ),
    ];

    let diag = DiagnosticsRequest {
        include_convergence: false,
        ..DiagnosticsRequest::default()
    };
    let tf_cfg = TfLatticeConfig {
        steps_per_year: 365,
        max_steps: 200,
        include_convergence: false,
        enable_extended_clauses: true,
        ..TfLatticeConfig::default()
    };
    let afv_cfg = AfvPdeConfig {
        spot_nodes: 21,
        time_steps: 200,
        smoothing_width: 0.0,
        enable_extended_clauses: true,
        ..AfvPdeConfig::default()
    };
    let lsmc_cfg = LsmcConfig {
        num_paths: 2_048,
        steps_per_year: 365,
        enable_extended_clauses: true,
        ..LsmcConfig::default()
    };

    // Baseline zero-recovery LSMC price on the exact same seed & paths so we can
    // verify the exact recovery rate used by LSMC without Monte Carlo sampling noise.
    let zero_fixture = build_case(
        0.0,
        Some(0.0),
        CreditSupport {
            guarantor: None,
            secured: false,
            recovery_rate: 0.0,
        },
    );
    let mut zero_bond_spec = zero_fixture.contract.spec.spec.clone();
    zero_bond_spec.resets.clear();
    let zero_bond_contract = ccb::resolve_contract(
        zero_bond_spec.validate().expect("valid zero bond spec"),
        &zero_fixture.contract.calendar,
        as_of,
        None,
    )
    .expect("resolved zero bond contract");
    let lsmc_zero = price_lsmc_cb(&zero_bond_contract, &zero_fixture.market, &lsmc_cfg)
        .expect("LSMC zero-recovery baseline")
        .total_price;
    assert!(
        lsmc_zero < 99.0,
        "baseline must have positive defaulted paths: lsmc_zero={lsmc_zero}"
    );

    for (label, default_r, market_r, support, expected_r) in cases {
        let fixture = build_case(default_r, market_r, support);
        assert!(
            (fixture.contract.effective_recovery_rate(&fixture.market) - expected_r).abs() < 1e-12,
            "{label}: resolved recovery mismatch"
        );
        let expected_price =
            100.0 * ((-hazard * t).exp() + expected_r * (1.0 - (-hazard * t).exp()));

        // Pure bond without reset for Lattice / AFV / LSMC comparison.
        let mut bond_spec = fixture.contract.spec.spec.clone();
        bond_spec.resets.clear();
        let bond_contract = ccb::resolve_contract(
            bond_spec.validate().expect("valid bond spec"),
            &fixture.contract.calendar,
            as_of,
            None,
        )
        .expect("resolved bond contract");

        let tf_price = price_tf_lattice(&bond_contract, &fixture.market, &tf_cfg, &diag)
            .expect("TF lattice price")
            .total_price;
        let afv_price = price_afv_pde(&bond_contract, &fixture.market, &afv_cfg, &diag)
            .expect("AFV PDE price")
            .total_price;
        let lsmc_res =
            price_lsmc_cb(&bond_contract, &fixture.market, &lsmc_cfg).expect("LSMC price");
        let lsmc_price = lsmc_res.total_price;
        let lsmc_implied_r = (lsmc_price - lsmc_zero) / (100.0 - lsmc_zero);

        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = as_of.add_days(5);
        fixing.approval = CbVwapRollingResetApproval::Deterministic { approved: false };
        let problem = fixture.problem(&fixing);
        let w15_price = compact_price(&problem, &[]).0.dirty_value;

        for (engine, price) in [
            ("tf_lattice", tf_price),
            ("afv_pde", afv_price),
            ("limit_vwap", w15_price),
        ] {
            assert!(
                (price - expected_price).abs() < 1e-3,
                "{label} [{engine}]: got {price}, expected {expected_price}"
            );
        }
        assert!(
            (lsmc_implied_r - expected_r).abs() < 1e-10,
            "{label} [lsmc implied recovery]: got {lsmc_implied_r}, expected {expected_r}"
        );
        let p_def = 1.0 - (-hazard * t).exp();
        let lsmc_se =
            100.0 * (1.0 - expected_r) * (p_def * (1.0 - p_def) / lsmc_cfg.num_paths as f64).sqrt();
        assert!(
            (lsmc_price - expected_price).abs() <= 4.0 * lsmc_se.max(1e-3),
            "{label} [lsmc]: got {lsmc_price}, expected {expected_price}, se={lsmc_se}"
        );
        assert!(
            (tf_price - w15_price).abs() < 1e-6,
            "{label}: tf={tf_price} vs limit_vwap={w15_price}"
        );
    }
}

#[test]
fn limit_vwap_recovery_tangent_matches_central_fd_across_credit_support_modes() {
    use ccb::ConversionSuspension;

    let as_of = valuation();
    let maturity = as_of.add_days(9); // 2024-01-12 (Friday trading day)
    let t = 9.0_f64 / 365.0;
    let hazard = 2.0_f64;
    let base_r = 0.40;
    let h = 1e-4;
    let expected_dv_dr = 100.0 * (1.0 - (-hazard * t).exp());

    for (label, support, expected_slope) in [
        (
            "unsecured",
            CreditSupport {
                guarantor: None,
                secured: false,
                recovery_rate: 0.0,
            },
            1.0,
        ),
        (
            "secured_uplift",
            CreditSupport {
                guarantor: None,
                secured: true,
                recovery_rate: 0.0,
            },
            0.75,
        ),
        (
            "secured_binding_floor",
            CreditSupport {
                guarantor: None,
                secured: true,
                recovery_rate: 0.80,
            },
            0.0,
        ),
    ] {
        let eval = |market_r: f64, params: &[CbVwapRollingResetRiskParameter]| {
            let mut fixture = W15FixtureData::new(100.0, 0.0, 0.0);
            let mut spec = fixture.contract.spec.spec.clone();
            spec.maturity_date = maturity;
            spec.conversion.window_end = maturity;
            spec.conversion.suspension_windows = vec![ConversionSuspension {
                start_date: as_of,
                end_date: maturity,
            }];
            spec.resets[0].effective_date = as_of.add_days(5);
            spec.credit_support = support.clone();
            let calendar = fixture.contract.calendar.clone();
            fixture.contract =
                ccb::resolve_contract(spec.validate().expect("valid spec"), &calendar, as_of, None)
                    .expect("resolved");
            fixture.market = w15_market(100.0, 0.0, 0.0);
            fixture.market.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
                as_of,
                vec![1.0],
                vec![hazard],
            ));
            fixture.market.credit_recovery = Some(market_r);
            let mut fixing = fixture.fixing(0.0);
            fixing.effective_date = as_of.add_days(5);
            fixing.approval = CbVwapRollingResetApproval::Deterministic { approved: false };
            compact_price(&fixture.problem(&fixing), params).0
        };

        let param = CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::Recovery),
        );
        let report = eval(base_r, &[param]);
        let sens = &report.sensitivities[0];
        assert_eq!(
            sens.status,
            DeliveryDerivativeStatus::SmoothBranch,
            "{label}"
        );
        let tangent = sens.dirty_value.expect("smooth recovery tangent");
        let fd =
            (eval(base_r + h, &[]).dirty_value - eval(base_r - h, &[]).dirty_value) / (2.0 * h);
        let analytic = expected_dv_dr * expected_slope;
        assert!(
            (tangent - fd).abs() < 1e-8 && (tangent - analytic).abs() < 1e-8,
            "{label}: tangent={tangent}, fd={fd}, analytic={analytic}"
        );
    }
}

fn w15_resolved_case(spot: f64, change: impl FnOnce(&mut ConvertibleBondSpec)) -> W15FixtureData {
    let mut fixture = short_fixture(spot);
    let mut terms = fixture.contract.spec.spec.clone();
    terms.conversion.window_end = terms.maturity_date;
    change(&mut terms);
    fixture.contract = ccb::resolve_contract(
        terms.validate().unwrap(),
        &fixture.contract.calendar,
        valuation(),
        None,
    )
    .unwrap();
    fixture
}

#[test]
fn w15_scales_election_principal_once_for_cash_and_equity() {
    let pay = valuation().add_days(1);
    for (exercise, fraction, mandatory, expected, cash) in [
        (valuation(), 0.5, false, 141., 1.),
        (pay, 0.5, false, 121., 51.),
        (pay, 0.5, true, 120., 50.),
        // After 25 cash, 75 delivers seven shares, 5 in lieu and 1.5 accrued.
        (pay, 0.25, false, 129.5, 31.5),
    ] {
        let fixture = w15_resolved_case(14., |s| {
            s.conversion.window_start = exercise;
            s.conversion.window_end = exercise;
            s.conversion.mandatory_conversion_date = mandatory.then_some(exercise);
            s.conversion.initial_price = 10.;
            s.conversion.initial_ratio = 10.;
            s.conversion_settlement.accrued_interest_on_conversion = true;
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
                .push(CorporateAction::PartialRedemption {
                    effective_date: pay,
                    fraction,
                    source_id: "amortization".into(),
                });
        });
        let mut fixing = fixture.fixing(0.);
        fixing.effective_date = pay;
        let (price, _) = compact_price(&fixture.problem(&fixing), &[]);
        if !mandatory {
            let delivery = resolve_conversion_delivery(
                &fixture.contract,
                exercise,
                1.,
                14.,
                &fixture.delivery,
            )
            .unwrap();
            let principal_paid = if exercise == pay { 100. * fraction } else { 0. };
            assert!((cash - principal_paid - delivery.fixed_cash).abs() < 1e-10);
            assert!((expected - cash - 14. * delivery.shares).abs() < 1e-10);
        }
        assert!(
            (price.dirty_value - expected).abs() < 1e-10,
            "{}",
            price.dirty_value
        );
        assert!((price.cash_component - cash).abs() < 1e-10);
    }
}

#[test]
fn w15_exercise_quotes_apply_to_election_principal_after_a_historical_repayment() {
    let exercise = valuation().add_days(1);
    for (put, expected) in [(true, 60.), (false, 40.)] {
        let mut fixture = short_fixture(5.);
        let mut s = fixture.contract.spec.spec.clone();
        s.conversion.window_end = s.maturity_date;
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: s.issue_date,
                fraction: 0.5,
                source_id: "settled".into(),
            });
        if put {
            s.holder_puts
                .push(common::holder_put(exercise, exercise, 120., true, None));
        } else {
            s.issuer_calls
                .push(common::issuer_call(exercise, exercise, 80., true, None));
        }
        fixture.contract = ccb::resolve_contract(
            s.clone().validate().unwrap(),
            &fixture.contract.calendar,
            valuation(),
            Some(&ccb::CbHistoricalState {
                closes: &[],
                corporate_actions: &s.corporate_actions,
                observed_at: ccb::Timestamp("2024-01-03T15:00:00+08:00".into()),
                missing_observation_policy: ccb::MissingObservationPolicy::Skip,
            }),
        )
        .unwrap();
        let mut fixing = fixture.fixing(0.);
        fixing.effective_date = exercise;
        let (price, _) = compact_price(&fixture.problem(&fixing), &[]);
        assert!(
            (price.dirty_value - expected).abs() < 1e-10,
            "{}",
            price.dirty_value
        );
        assert!((price.cash_component - expected).abs() < 1e-10);
    }
}

#[test]
fn w15_scheduled_default_overrides_later_obstacles_and_matches_discount_risk() {
    let mut fixture = w15_resolved_case(100.0, |s| {
        s.default_terms.default_date = Some(valuation().add_days(1));
        s.default_terms.recovery_rate = 0.4;
    });
    fixture.market = w15_market(100.0, 0.0, 0.2);
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (price, _) = compact_price(
        &fixture.problem(&fixing),
        &[CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate),
        )],
    );
    let expected = 40.0 * (-0.2_f64 / 365.0).exp();
    assert!(
        (price.dirty_value - expected).abs() < 2e-10,
        "{} vs {expected}",
        price.dirty_value
    );
    assert_eq!(price.dirty_value, price.cash_component);
    assert!((price.sensitivities[0].dirty_value.unwrap() + expected / 365.0).abs() < 1e-10);
}

#[test]
fn w15_mandatory_conversion_replaces_redemption_even_when_below_par() {
    let fixture = w15_resolved_case(5.0, |s| {
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    });
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (price, _) = compact_price(&fixture.problem(&fixing), &[]);
    let (value, cash) = conversion_payoff(5.0, 10.37);
    assert!(
        (price.dirty_value - value).abs() < 2e-10,
        "{} vs {value}",
        price.dirty_value
    );
    assert!((price.cash_component - cash).abs() < 2e-10);
}

#[test]
fn w15_maturity_coupon_remains_due_when_conversion_wins() {
    for included in [false, true] {
        let mut fixture = short_fixture(100.0);
        let maturity = fixture.contract.spec.spec.maturity_date;
        fixture
            .contract
            .spec
            .spec
            .final_coupon_included_in_redemption = included;
        fixture.contract.coupons.push(ccb::ResolvedCoupon {
            accrual_start: valuation(),
            accrual_end: maturity,
            payment_date: maturity,
            accrual_fraction: 2.0 / 365.0,
            rate: Some(0.03),
            amount: Some(3.0),
            ex_coupon_date: None,
        });
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(1);
        let (price, _) = compact_price(&fixture.problem(&fixing), &[]);
        let (value, cash) = conversion_payoff(100.0, 10.37);
        assert!(
            (price.dirty_value - value - 3.0).abs() < 2e-10,
            "{} vs {}",
            price.dirty_value,
            value + 3.0
        );
        assert!((price.cash_component - cash - 3.0).abs() < 2e-10);
    }
}

#[test]
fn w15_rejects_stale_ownership_and_mismatched_fixing_tangents() {
    let mut fixture = short_fixture(100.0);
    fixture
        .contract
        .spec
        .spec
        .issuer_calls
        .push(ccb::IssuerCallWindow {
            start_date: valuation().add_days(1),
            end_date: valuation().add_days(2),
            price: 100.0,
            notice_days: 0,
            hard_protection_until: None,
            trigger: Some(ccb::TriggerRule {
                threshold: 1.0,
                ..Default::default()
            }),
            clean_price: false,
            call_waivers: vec![],
        });
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let p = fixture.problem(&fixing);
    let prepared = w15_limit_vwap_prepare(&p, &config()).unwrap();
    let mut changed = fixture.contract.clone();
    changed.spec.spec.issuer_calls.clear();
    let stale = CbVwapRollingResetProblem {
        contract: &changed,
        ..p
    };
    let request = CbVwapRollingResetTangentRequest { parameters: &[] };
    assert!(price_w15_limit_vwap_with_tangents(&stale, &prepared, &request).is_err());
    let future = CbVwapRollingResetRiskParameter::FutureVolumeScale {
        fixing: 0,
        session: 0,
    };
    assert!(
        price_w15_limit_vwap_with_tangents(
            &p,
            &prepared,
            &CbVwapRollingResetTangentRequest {
                parameters: &[future]
            }
        )
        .is_err()
    );
    let mut changed = fixture.contract.clone();
    changed.spec.spec.issuer_calls[0]
        .trigger
        .as_mut()
        .unwrap()
        .threshold = 2.0;
    let stale = CbVwapRollingResetProblem {
        contract: &changed,
        ..p
    };
    assert!(price_w15_limit_vwap_with_tangents(&stale, &prepared, &request).is_err());
    let mut changed = fixing;
    changed.effective_date = valuation().add_days(2);
    assert!(
        price_w15_limit_vwap_with_tangents(&fixture.problem(&changed), &prepared, &request)
            .is_err()
    );
}

#[test]
fn w15_small_poisson_tail_remains_visible_and_discount_offsets_hazard() {
    let jc = W15JumpJet::from_value;
    let spots = [jc(100.0)];
    let strikes = [jc(10.0)];
    let rows = identity_rows();
    let params = regime_params();
    let mut slab = backward_slab(
        W15LimitVwapSlabGrid {
            accumulator_nodes: &[],
            spot_nodes: &spots,
            strike_nodes: &strikes,
            history_states: 1,
        },
        &rows,
        &params,
    );
    slab.jump_intensity = jc(1e-6 / slab.stock_dt);
    let terminal = W15LimitVwapValue {
        dirty: jc(17.0),
        cash: jc(17.0),
    };
    let mut values = vec![terminal; 5];
    let mut diag = W15LimitVwapSlabDiagnostics::default();
    w15_limit_vwap_backward_slab(&mut values, &slab, &mut diag).unwrap();
    // At mean 10^-6, power two absorbs the strictly positive probability of three or more marks.
    let expected = 1.6666654166671665e-19;
    assert!(
        (diag.poisson_series_error_bound / expected - 1.0).abs() < 2e-14,
        "{diag:?}"
    );
    slab.session_close = false;
    slab.stock_dt = 0.0;
    slab.dt = 1.0;
    slab.rate = W15JumpJet::variable(-1000.0, 0);
    slab.hazard = jc(1000.);
    slab.recovery = jc(0.01);
    let mut values = vec![terminal; 5];
    w15_limit_vwap_backward_slab(
        &mut values,
        &slab,
        &mut W15LimitVwapSlabDiagnostics::default(),
    )
    .unwrap();
    for x in values {
        assert_eq!(x.dirty.into_parts(), x.cash.into_parts());
        assert!((x.dirty.val - 27.0).abs() < 1e-12);
        assert!((x.dirty.d[0] + 22.0).abs() < 1e-12);
    }
}

#[test]
fn w15_nontrading_maturity_uses_the_resolved_cash_payment_date() {
    // Wednesday valuation, Saturday nominal maturity, Monday payment.
    let mut fixture = w15_resolved_case(5.0, |s| {
        s.maturity_date = valuation().add_days(3);
        s.conversion.window_end = s.maturity_date;
    });
    fixture.market = w15_market(5.0, 0.0, 0.2);
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (price, _) = compact_price(&fixture.problem(&fixing), &[]);
    let expected = 100.0 * (-0.2_f64 * 5.0 / 365.0).exp();
    assert!(
        (price.dirty_value - expected).abs() < 2e-10,
        "{} vs {expected}",
        price.dirty_value
    );
    assert_eq!(price.dirty_value, price.cash_component);
}

#[test]
fn w15_same_day_partial_redemption_and_default_reconcile_once() {
    let fixture = w15_resolved_case(100.0, |s| {
        s.default_terms.default_date = Some(valuation().add_days(1));
        s.default_terms.recovery_rate = 0.4;
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: valuation().add_days(1),
                fraction: 0.25,
                source_id: "part".into(),
            });
    });
    let mut fixing = fixture.fixing(0.0);
    fixing.effective_date = valuation().add_days(1);
    let (price, _) = compact_price(&fixture.problem(&fixing), &[]);
    let expected = 25.0 + 0.4 * 75.0;
    assert!(
        (price.dirty_value - expected).abs() < 2e-10,
        "{} vs {expected}",
        price.dirty_value
    );
    assert_eq!(price.dirty_value, price.cash_component);
}

#[test]
fn w15_resolved_coupon_uses_pre_redemption_principal_then_the_remaining_balance() {
    for included in [false, true] {
        let mut fixture = w15_resolved_case(5.0, |s| {
            let first = valuation().add_days(1);
            let coupon = |start_date, end_date| ccb::CouponPeriod {
                start_date,
                end_date,
                payment_date: end_date,
                kind: ccb::CouponKind::Fixed { rate: 0.365 },
                day_count: ccb::DayCountConvention::Act365Fixed,
                ex_coupon_days: 0,
                fixing_date: None,
            };
            s.coupons = vec![coupon(s.issue_date, first), coupon(first, s.maturity_date)];
            s.final_coupon_included_in_redemption = included;
            s.corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date: first,
                    fraction: 0.25,
                    source_id: "amortization".into(),
                });
        });
        fixture.market = w15_market(5.0, 0.0, 0.2);
        let mut fixing = fixture.fixing(0.0);
        fixing.effective_date = valuation().add_days(1);
        let (price, _) = compact_price(
            &fixture.problem(&fixing),
            &[CbVwapRollingResetRiskParameter::Rolling(
                CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate),
            )],
        );
        // Two accrual days on 100 before amortization, then one day on 75.
        let first = (25.0 + 0.2) * (-0.2f64 / 365.0).exp();
        let last = (if included { 75.0 } else { 75.075 }) * (-0.4f64 / 365.0).exp();
        assert!(
            (price.dirty_value - first - last).abs() < 2e-10,
            "{} vs {}",
            price.dirty_value,
            first + last
        );
        assert_eq!(price.dirty_value, price.cash_component);
        assert!(
            (price.sensitivities[0].dirty_value.unwrap() + (first + 2.0 * last) / 365.0).abs()
                < 2e-10
        );
    }
}

fn w15_cash_bond(change: impl FnOnce(&mut ConvertibleBondSpec)) -> W15FixtureData {
    w15_resolved_case(100., |s| {
        s.conversion.window_start = valuation();
        s.conversion.window_end = valuation();
        s.conversion.initial_price = 10.;
        s.conversion.initial_ratio = 10.;
        s.transfer_restrictions.restricted = true;
        s.maturity_date = valuation().add_days(6);
        s.maturity_redemption_pct = 200.;
        change(s);
    })
}

fn w15_soft_rule(required_days: usize) -> ccb::TriggerRule {
    ccb::TriggerRule {
        threshold: 1.,
        required_days,
        window_days: 3,
        missing_policy: ccb::MissingObservationPolicy::CountAsNonQualifying,
        direction: ccb::TriggerDirection::AtLeast,
    }
}

fn assert_w15_cash(fixture: &W15FixtureData, expected: f64) {
    let mut fixing = fixture.fixing(0.);
    fixing.effective_date = valuation().add_days(1);
    let r = compact_price(&fixture.problem(&fixing), &[]).0;
    for cash in [r.dirty_value, r.cash_component] {
        assert!((cash - expected).abs() < 1e-10, "{cash} vs {expected}");
    }
}

#[test]
fn w15_only_counts_eligible_exchange_closes_for_each_right() {
    // Thu, Fri, Sat, Sun, Mon. Every traded close clears the threshold.
    let day = |offset| valuation().add_days(offset);
    for (first, last, protection, waiver, longest_run) in [
        (1, 2, None, None, 2),
        (2, 2, None, None, 1),
        (1, 2, Some(1), None, 1),
        (1, 2, None, Some((1, 1)), 1),
        (1, 5, None, Some((2, 4)), 1),
        (2, 5, None, Some((3, 4)), 1),
    ] {
        for hits in 1..=3 {
            let f = w15_cash_bond(|s| {
                let mut call = common::issuer_call(
                    day(first),
                    day(last),
                    120.,
                    false,
                    Some(w15_soft_rule(hits)),
                );
                call.hard_protection_until = protection.map(day);
                if let Some((start, end)) = waiver {
                    call.call_waivers.push(ccb::CallWaiverWindow {
                        start_date: day(start),
                        end_date: day(end),
                        source_id: "waiver".into(),
                    });
                }
                s.issuer_calls.push(call);
            });
            assert_w15_cash(&f, if hits <= longest_run { 120. } else { 200. });
        }
    }
    for (start, expected) in [(1, 230.), (2, 200.)] {
        let f = w15_cash_bond(|s| {
            s.holder_puts.push(common::holder_put(
                day(start),
                day(2),
                230.,
                false,
                Some(w15_soft_rule(2)),
            ));
        });
        assert_w15_cash(&f, expected);
    }
    for call in [true, false] {
        let f = w15_cash_bond(|s| {
            if call {
                s.issuer_calls
                    .push(common::issuer_call(day(3), day(4), 120., false, None));
            } else {
                s.holder_puts
                    .push(common::holder_put(day(3), day(4), 230., false, None));
            }
        });
        assert!(f.contract.exercise_schedules.is_empty());
        assert_w15_cash(&f, 200.);
    }
}

#[test]
fn w15_seeds_soft_calls_from_historical_closes_only() {
    let yesterday = valuation().add_days(-1);
    let tomorrow = valuation().add_days(1);
    let mut fixture = w15_cash_bond(|s| {
        s.listing_date = yesterday;
        s.issuer_calls.push(common::issuer_call(
            yesterday,
            tomorrow,
            120.,
            false,
            Some(ccb::TriggerRule {
                threshold: 10.,
                ..w15_soft_rule(2)
            }),
        ));
    });
    // Yesterday's VWAP exceeds 100. Only one future close can qualify.
    assert_w15_cash(&fixture, 200.);
    for (close, expected) in [(99., 200.), (102., 120.)] {
        let observed_at = ccb::Timestamp("2024-01-03T15:00:00+08:00".into());
        fixture.contract = ccb::resolve_contract(
            fixture.contract.spec.clone(),
            &fixture.contract.calendar,
            valuation(),
            Some(&ccb::CbHistoricalState {
                closes: &[ccb::DailyClose {
                    date: yesterday,
                    close: Some(close),
                    observed_at: observed_at.clone(),
                    status: ccb::ObservationStatus::Traded,
                    published_at: None,
                    effective_at: None,
                    revision_of: None,
                }],
                corporate_actions: &[],
                observed_at,
                missing_observation_policy: ccb::MissingObservationPolicy::Skip,
            }),
        )
        .unwrap();
        assert_w15_cash(&fixture, expected);
    }
}

#[test]
fn w15_missing_policy_and_threshold_risk_follow_the_current_owner() {
    let d1 = valuation().add_days(1);
    let d2 = valuation().add_days(2);
    let f = w15_cash_bond(|s| {
        let mut rule = w15_soft_rule(1);
        rule.threshold = 10.;
        rule.missing_policy = ccb::MissingObservationPolicy::Fail;
        s.issuer_calls
            .push(common::issuer_call(d2, d2, 120., false, Some(rule)));
        // A missing first day is permitted only for this put.
        let put = ccb::TriggerRule {
            threshold: 20.,
            missing_policy: ccb::MissingObservationPolicy::Skip,
            ..w15_soft_rule(1)
        };
        s.holder_puts
            .push(common::holder_put(d1, d2, 230., false, Some(put)));
    });
    let mut fixing = f.fixing(0.);
    fixing.effective_date = d1;
    let mut p = f.problem(&fixing);
    let sessions = [
        ccb::CbRollingObservationSession {
            date: d1,
            status: ccb::ObservationStatus::Missing,
        },
        ccb::CbRollingObservationSession {
            date: d2,
            status: ccb::ObservationStatus::Traded,
        },
    ];
    p.future_sessions = &sessions;
    let parameters = [0, 1].map(|i| {
        CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(i),
        )
    });
    let r = compact_price(&p, &parameters).0;
    assert!((r.dirty_value - 120.).abs() < 1e-10);
    assert_eq!(
        r.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
    assert_eq!(r.sensitivities[0].dirty_value, None);
    assert_eq!(r.sensitivities[1].dirty_value, Some(0.));
    let prepared = w15_limit_vwap_prepare(&p, &config()).unwrap();
    let mut earlier = f.contract.clone();
    earlier.spec.spec.issuer_calls[0].start_date = d1;
    let p = CbVwapRollingResetProblem {
        contract: &earlier,
        ..p
    };
    let request = CbVwapRollingResetTangentRequest { parameters: &[] };
    assert!(
        matches!(price_w15_limit_vwap_with_tangents(&p,&prepared,&request),Err(ccb::CbPricingError::InvalidInput(message)) if message.contains("prepared trigger history"))
    );
    let prepared = w15_limit_vwap_prepare(&p, &config()).unwrap();
    assert!(
        matches!(price_w15_limit_vwap_with_tangents(&p,&prepared,&request),Err(ccb::CbPricingError::InvalidInput(message)) if message.contains("missing W15 history"))
    );
}

fn w15_opening_price(
    f: &W15FixtureData,
    approval: f64,
    spots: &[f64],
    parameters: &[CbVwapRollingResetRiskParameter],
) -> CbVwapRollingResetReport {
    let mut fixing = f.fixing(approval);
    fixing.effective_date = f.contract.spec.spec.resets[0].effective_date;
    let problem = f.problem(&fixing);
    let mut prepared =
        w15_limit_vwap_prepare_with_regime_rows(&problem, &config(), &identity_rows()).unwrap();
    prepared.spot_nodes = spots.to_vec();
    price_w15_limit_vwap_with_tangents(
        &problem,
        &prepared,
        &CbVwapRollingResetTangentRequest { parameters },
    )
    .unwrap()
}

#[test]
fn w15_current_exercise_compares_at_the_observed_quote() {
    let today = valuation();
    let spot_risk = CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot);
    for cash_call in [false, true] {
        let boundary = if cash_call { 12_f64 } else { 10_f64 };
        for s in [boundary.next_down(), boundary, boundary.next_up(), 14.] {
            let mut f = w15_resolved_case(s, |terms| {
                terms.conversion.window_start = today;
                terms.conversion.window_end = today;
                terms.conversion.initial_price = 10.;
                terms.conversion.initial_ratio = 10.;
                if cash_call {
                    terms
                        .issuer_calls
                        .push(common::issuer_call(today, today, 120., false, None));
                    terms
                        .holder_puts
                        .push(common::holder_put(today, today, 150., false, None));
                }
            });
            for sigma in [0., 0.4] {
                f.market = w15_market(s, sigma, 0.);
                let result = w15_opening_price(&f, 0., &[8., 9.5, 17.], &[spot_risk]);
                let floor = boundary * 10.;
                let parity = s * 10.;
                assert_eq!(result.dirty_value, parity.max(floor));
                assert_eq!(
                    result.cash_component,
                    if parity > floor { 0. } else { floor }
                );
                let slope = (parity != floor).then_some(if parity > floor { 10. } else { 0. });
                assert_eq!(result.sensitivities[0].dirty_value, slope);
                if parity == floor {
                    assert_eq!(
                        result.sensitivities[0].status,
                        DeliveryDerivativeStatus::ExerciseTie
                    );
                }
            }
        }
    }
}

#[test]
fn w15_current_reset_compares_before_weighting_approval_and_preserves_cash_slopes() {
    use CbVwapRollingResetRiskParameter::*;
    let today = valuation();
    let mut f = w15_resolved_case(10.5, |s| {
        s.conversion.window_start = today;
        s.conversion.window_end = today;
        s.resets[0].effective_date = today;
        s.maturity_redemption_pct = 106.;
        s.issuer_calls
            .push(common::issuer_call(today, today, 109., false, None));
        s.holder_puts
            .push(common::holder_put(today, today, 107., false, None));
    });
    for session in &mut f.fixing_sessions {
        session.realized.as_mut().unwrap().turnover_amount = 82.;
    }
    let params = [
        Rolling(CbRollingDeliveryRiskParameter::Spot),
        InitialConversionPrice,
        ApprovalProbability { fixing: 0 },
        CandidateFraction { fixing: 0 },
    ];
    // A rejection pays the put. Approval lowers the strike to 9.4367,
    // delivering ten shares and 5.633 residual cash.
    let p = 0.37;
    for nodes in [&[8., 10., 17.][..], &[8., 10.4, 11., 17.], &[8., 10.5, 17.]] {
        let result = w15_opening_price(&f, p, nodes, &params);
        assert!((result.dirty_value - (107. + p * 3.633)).abs() < 1e-11);
        assert!((result.cash_component - (107. - p * 101.367)).abs() < 1e-11);
        for (risk, (price, cash)) in result.sensitivities.iter().zip([
            (10. * p, 0.),
            (-9.1 * p, -9.1 * p),
            (3.633, -101.367),
            (-103.7 * p, -103.7 * p),
        ]) {
            assert!((risk.dirty_value.unwrap() - price).abs() < 1e-11);
            assert!((risk.cash_component.unwrap() - cash).abs() < 1e-11);
        }
    }
}
