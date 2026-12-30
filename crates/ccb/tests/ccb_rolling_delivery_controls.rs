mod common;

use CbRollingDeliveryRiskParameter as R;
use CbRollingPanelInstrument::{Anchor, Bond};
use CbRollingSubgrid::{CellAverage, HardNodes};
use ccb::*;
use common::{
    dynamics_market as market, dynamics_resolve as resolve, dynamics_spec as spec,
    dynamics_valuation as date, issuer_call,
};

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 2e-10 * b.abs().max(1.0),
        "{a:.17e} vs {b:.17e}"
    );
}

fn config(subgrid: CbRollingSubgrid) -> CbRollingDeliveryPideConfig {
    CbRollingDeliveryPideConfig {
        positive_spot_bounds: (40., 160.),
        volatility_cap: 0.3,
        subgrid,
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 7,
                time_steps: 2,
                smoothing_width: 0.,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            ..Default::default()
        },
    }
}

fn policy() -> ConversionDeliveryPolicy {
    ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4),
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    }
}

fn clauses() -> DeliveryClauseConfig {
    DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    }
}

fn callable(
    threshold: f64,
    direction: TriggerDirection,
    call_price: f64,
) -> ResolvedConvertibleBond {
    let mut s = spec(2);
    let d = date().add_days(1);
    let trigger = TriggerRule {
        threshold,
        direction,
        window_days: 1,
        required_days: 1,
        missing_policy: MissingObservationPolicy::CountAsNonQualifying,
    };
    s.issuer_calls
        .push(issuer_call(d, d, call_price, false, Some(trigger)));
    resolve(s)
}

fn price(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    n: &CbRollingDeliveryPideConfig,
    parameters: &[R],
) -> Result<CbRollingDeliveryPideReport, CbPricingError> {
    price_cb_rolling_window_jump_delivery_with_tangents(
        c,
        m,
        None,
        &policy(),
        &clauses(),
        DeliverySpreads::default(),
        n,
        &CbRollingDeliveryTangentRequest { parameters },
    )
}

#[test]
fn rolling_review_only_reachable_hard_node_ties_lose_the_owner_tangent() {
    use TriggerDirection::*;
    let m = market(100., 0., 0., 0.);
    let n = config(HardNodes);
    let owner = R::OwnerThresholdMultiplier(0);
    for direction in [AtLeast, AtMost, Greater, Less] {
        for alpha in [1_f64.next_down(), 1., 1_f64.next_up(), 1.4] {
            let c = callable(alpha, direction, 90.);
            let hit = c.spec.spec.issuer_calls[0]
                .trigger
                .unwrap()
                .qualifies(100., 100.);
            let p = price(&c, &m, &n, &[R::Spot, owner]).unwrap();
            close(p.valuation.model_price, if hit { 90. } else { 100. });
            let s = &p.sensitivities[1];
            let expected = (alpha != 1.).then_some(0.);
            assert_eq!(s.price, expected, "{direction:?} at {alpha}");
            assert_eq!(s.cash_component, expected);
            assert_eq!(
                s.status,
                if alpha == 1. {
                    DeliveryDerivativeStatus::InterpolationKnot
                } else {
                    DeliveryDerivativeStatus::SmoothBranch
                }
            );
        }
    }
}

#[test]
fn rolling_review_inactive_call_does_not_round_the_conversion_kink() {
    let m = market(100., 0., 0., 0.);
    let n = config(CellAverage);
    let plain = price(&resolve(spec(2)), &m, &n, &[]).unwrap();
    close(plain.valuation.model_price, 100.);
    for alpha in [0.9, 1., 1.03, 1.1] {
        let c = callable(alpha, TriggerDirection::AtLeast, 250.);
        let p = price(&c, &m, &n, &[R::OwnerThresholdMultiplier(0)]).unwrap();
        assert_eq!(p.valuation.model_price, plain.valuation.model_price);
        assert_eq!(p.valuation.bond_floor, plain.valuation.bond_floor);
        assert_eq!(p.sensitivities[0].price, Some(0.));
    }
}

#[test]
fn rolling_review_cell_edges_and_one_ulp_intervals() {
    let m = market(100., 0., 0., 0.);
    let n = config(CellAverage);
    // The control cell is [90,110]. The left trace has value max(S,100)
    // and the right trace pays 90. Its moving boundary has speed 100.
    for (edge, inside, exterior, derivative) in [
        (0.9, 0.9_f64.next_up(), 0.9_f64.next_down(), 50.),
        (1.1, 1.1_f64.next_down(), 1.1_f64.next_up(), 100.),
    ] {
        let tangent = |alpha| {
            let c = callable(alpha, TriggerDirection::AtLeast, 90.);
            price(&c, &m, &n, &[R::OwnerThresholdMultiplier(0)])
                .unwrap()
                .sensitivities[0]
                .price
        };
        assert_eq!(tangent(edge), None);
        close(tangent(inside).unwrap(), derivative);
        assert_eq!(tangent(exterior), Some(0.));
    }
}

#[test]
fn rolling_review_rejects_stale_and_overlong_history() {
    let m = market(80., 0., 0., 0.);
    let n = config(HardNodes);
    let mut c = callable(1., TriggerDirection::AtLeast, 90.);
    let rule = c.spec.spec.issuer_calls[0].trigger.unwrap();
    for (active, hits, bits) in [
        (false, 0, vec![2, 2]),
        (false, 0, vec![3]),
        (true, 1, vec![2]),
        (false, 1, vec![3]),
    ] {
        c.state.trigger_counters = vec![TriggerCounterState {
            rule,
            qualifying_days: hits,
            window_observations: bits.len(),
            active,
            window_qualifying_mask: bits,
            audit: vec![],
        }];
        assert!(matches!(
            price(&c, &m, &n, &[]),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

fn calibration() -> CbRollingPanelCalibrationConfig {
    CbRollingPanelCalibrationConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.],
            bounds: vec![(0., 0.)],
            ..Default::default()
        },
    }
}

fn loading(parameter: R) -> CbRollingPanelLoading {
    CbRollingPanelLoading {
        column: 0,
        parameter,
        coefficient: 1.,
    }
}

fn anchor(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    n: &CbRollingDeliveryPideConfig,
    a: EbTwoNameAnchor,
    p: R,
) -> Result<(f64, f64), CbPricingError> {
    panel_quote(c, m, n, Anchor(a), p)
}

fn panel_quote(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    n: &CbRollingDeliveryPideConfig,
    instrument: CbRollingPanelInstrument,
    p: R,
) -> Result<(f64, f64), CbPricingError> {
    let row = CbRollingDeliveryPanelRow {
        contract: c,
        market: m,
        jumps: None,
        delivery: &policy(),
        clauses: &clauses(),
        spreads: DeliverySpreads::default(),
        numerics: n,
        future_sessions: &[],
        instrument,
        quote: DeliveryFitQuote::CashPerPosition {
            target: 0.,
            weight: 1.,
            scale: m.spot,
        },
        loadings: &[loading(p)],
        oas_reference: None,
    };
    let r = calibrate_cb_rolling_delivery_panel_joint(&[row], &calibration())?;
    Ok((r.model_quotes[0], r.quote_jacobian[0][0]))
}

#[test]
fn rolling_review_expiry_prices_exact_intrinsic_on_even_and_odd_grids() {
    let m = market(100., 0., 0., 0.);
    let c = resolve(spec(365));
    for nodes in [4, 7] {
        let mut n = config(CellAverage);
        n.pide.afv.spot_nodes = nodes;
        for strike in [100_f64.next_down(), 100., 100_f64.next_up()] {
            let a = EbTwoNameAnchor::EquityCall { time: 0., strike };
            let p = anchor(&c, &m, &n, a, R::Spot);
            if strike == 100. {
                assert!(matches!(p, Err(CbPricingError::InvalidInput(_))));
                assert_eq!(
                    anchor(&c, &m, &n, a, R::Market(JumpRiskParameter::ParallelRate)).unwrap(),
                    (0., 0.)
                );
            } else {
                assert_eq!(
                    p.unwrap(),
                    ((100. - strike).max(0.), f64::from(strike < 100.))
                );
            }
        }
    }
}

#[test]
fn rolling_review_paid_template_keeps_its_independent_anchors() {
    let c = resolve(spec(2));
    let paid = try_roll_cb_lifecycle(&c, 3, Some(90.)).unwrap().contract;
    assert!(paid.closed_lifecycle());
    let m = common::flat_market(
        paid.valuation_date,
        vec![0.25, 1., 2.],
        0.,
        Some(0.10),
        100.,
        0.,
        None,
    );
    let n = config(HardNodes);
    let hazard = R::Market(JumpRiskParameter::ParallelHazard);
    let p = price(&paid, &m, &n, &[hazard, R::Spot]).unwrap();
    assert_eq!(p.valuation.model_price, 0.);
    assert_eq!(p.transport_work, 0);
    assert!(p.sensitivities.iter().all(|s| s.price == Some(0.)));
    let survival = EbTwoNameAnchor::Survival {
        name: EbCreditName::Issuer,
        time: 1.,
    };
    let (q, d) = anchor(&paid, &m, &n, survival, hazard).unwrap();
    close(q, (-0.1_f64).exp());
    close(d, -q);
    let option = EbTwoNameAnchor::EquityCall {
        time: 0.,
        strike: 50.,
    };
    assert_eq!(anchor(&paid, &m, &n, option, R::Spot).unwrap(), (50., 1.));
}

#[test]
fn rolling_review_credit_pillar_spikes_and_scaled_recovery_slopes() {
    let c = resolve(spec(365));
    let mut m = market(100., 0., 0., 0.);
    let n = config(CellAverage);
    let end = 0.5_f64.next_up();
    let dt = end - 0.5;
    let a = EbTwoNameAnchor::CreditZeroCoupon {
        name: EbCreditName::Issuer,
        time: 1.,
        recovery: 0.4,
    };
    m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        date(),
        vec![0.5, end, 1.],
        vec![0., 1. / dt, 0.],
    ));
    m.credit_recovery = Some(0.4);
    let (q, d) = anchor(&c, &m, &n, a, R::Market(JumpRiskParameter::HazardPillar(1))).unwrap();
    close(q, 0.4 + 0.6 * (-1_f64).exp());
    close(d / dt, -0.6 * (-1_f64).exp());
    for h in [1e200, 1e307] {
        m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
            date(),
            vec![1.],
            vec![h],
        ));
        for (p, slope) in [
            (JumpRiskParameter::ParallelHazard, 0.),
            (JumpRiskParameter::ParallelRate, -0.4),
        ] {
            let (q, d) = anchor(&c, &m, &n, a, R::Market(p)).unwrap();
            close(q, 0.4);
            close(h * d, slope);
        }
    }
}

#[test]
fn rolling_review_prepaid_forwards_ignore_repeated_discount_levels() {
    let c = resolve(spec(365));
    let a = EbTwoNameAnchor::EquityForward { time: 1. };
    for s in [1e-200, 100., 1e200] {
        let mut m = market(s, 0.2, 0., 0.04);
        m.discount_curve = ql_curves::DiscountCurve::new(
            date(),
            vec![0.5, 0.5_f64.next_up(), 1.],
            vec![0.96, 0.96, 0.93],
        );
        let mut n = config(CellAverage);
        n.positive_spot_bounds = (0.4 * s, 1.6 * s);
        let (q, d) = anchor(&c, &m, &n, a, R::Spot).unwrap();
        close(q / s, (-0.04_f64).exp());
        close(d, (-0.04_f64).exp());
    }
}

#[test]
fn rolling_review_anchor_loading_and_domain_checks() {
    let c = callable(1., TriggerDirection::AtLeast, 90.);
    let m = market(100., 0., 0., 0.);
    let mut n = config(HardNodes);
    let a = EbTwoNameAnchor::Survival {
        name: EbCreditName::Issuer,
        time: 1.,
    };
    for p in [
        R::OwnerThresholdMultiplier(0),
        R::PendingRecovery,
        R::PendingBorrow,
        R::LiquidityOas,
    ] {
        assert!(matches!(
            anchor(&c, &m, &n, a, p),
            Err(CbPricingError::InvalidInput(_))
        ));
    }
    assert_eq!(anchor(&c, &m, &n, a, R::Spot).unwrap(), (1., 0.));
    n.pide.afv.use_volatility_smile = true;
    assert!(matches!(
        anchor(&c, &m, &n, a, R::Spot),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    n.pide.afv.use_volatility_smile = false;
    n.pide.diagnostics.convergence_tolerance = -1.;
    assert!(anchor(&c, &m, &n, a, R::Spot).is_err());
    n.pide.diagnostics.convergence_tolerance = 0.;
    n.pide.afv.time_steps = usize::MAX;
    assert!(matches!(
        anchor(&c, &m, &n, a, R::Spot),
        Err(CbPricingError::ResourceLimit(_))
    ));
    n.pide.afv.time_steps = 2;
    n.positive_spot_bounds = (100., 100_f64.next_up());
    assert!(matches!(
        price(&c, &m, &n, &[]),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn rolling_review_per_100_jacobian_scales_only_the_final_amount() {
    let m = market(125.4, 0., 0., 0.);
    let n = config(HardNodes);
    let mut spec = spec(2);
    spec.face_per_unit = 1.;
    spec.conversion.initial_ratio = 0.01;
    let c = resolve(spec);
    // Cash in lieu makes conversion worth exactly one unit at maturity.
    let scale = 1e307;
    let loadings = [CbRollingPanelLoading {
        coefficient: scale,
        ..loading(R::LiquidityOas)
    }];
    let row = CbRollingDeliveryPanelRow {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &policy(),
        clauses: &clauses(),
        spreads: DeliverySpreads::default(),
        numerics: &n,
        future_sessions: &[],
        instrument: Bond,
        quote: DeliveryFitQuote::Bond {
            quote: CalibrationQuote {
                convention: QuoteConvention::DirtyPrice,
                target: 100.,
                weight: 1.,
                bid: None,
                ask: None,
                stale: false,
                limit_hit: false,
            },
            scale,
        },
        loadings: &loadings,
        oas_reference: None,
    };
    let r = calibrate_cb_rolling_delivery_panel_joint(&[row], &calibration()).unwrap();
    close(r.model_quotes[0], 100.);
    close(r.quote_jacobian[0][0] / scale, -200. / 365.);
    close(r.cash_jacobian[0][0] / scale, -2. / 365.);
}

#[test]
fn rolling_review_coincident_clause_tangents_are_independent() {
    let m = market(100., 0., 0., 0.);
    let n = config(CellAverage);
    let date = date().add_days(1);
    let call = R::OwnerThresholdMultiplier(0);
    let put = R::OwnerThresholdMultiplier(1);
    let mut s = callable(1.03, TriggerDirection::AtLeast, 250.).spec.spec;
    let trigger = s.issuer_calls[0].trigger;
    s.holder_puts
        .push(common::holder_put(date, date, 120., false, trigger));
    let c = resolve(s.clone());
    // At 103 the inactive call makes no difference. On the active
    // put's two sides the continuation traces are 103 and 120.
    for lanes in [&[call, put][..], &[put, call], &[put], &[call]] {
        let p = price(&c, &m, &n, lanes).unwrap();
        close(p.valuation.model_price, 107.225);
        for r in p.sensitivities {
            let expected = if r.parameter == put { -85. } else { 0. };
            close(r.price.unwrap(), expected);
        }
    }
    s.issuer_calls[0].price = 90.;
    s.holder_puts[0].trigger.as_mut().unwrap().direction = TriggerDirection::AtMost;
    let p = price(&resolve(s), &m, &n, &[call, put]).unwrap();
    assert!(p.sensitivities.iter().all(|r| r.price.is_none()));
}

#[test]
fn rolling_review_small_price_jump_and_large_face_kink_remain_visible() {
    let mut n = config(HardNodes);
    let c = callable(1., TriggerDirection::AtLeast, 100. - 1e-9);
    let p = price(
        &c,
        &market(100., 0., 0., 0.),
        &n,
        &[R::OwnerThresholdMultiplier(0)],
    )
    .unwrap();
    assert_eq!(p.sensitivities[0].price, None);
    let mut s = spec(2);
    s.face_per_unit = 1e12;
    s.conversion.initial_price = 1e12;
    n.positive_spot_bounds = (4e11, 1.6e12);
    let p = price(&resolve(s), &market(1e12, 0., 0., 0.), &n, &[R::Spot]).unwrap();
    assert_eq!(p.sensitivities[0].price, None);
}

// A declined fixing leaves the existing call and put histories in force.
fn declined_vwap(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    sessions: &[CbRollingObservationSession],
    projection: CbVwapRollingProjection,
    risk: &[CbVwapRollingResetRiskParameter],
) -> Result<CbVwapRollingResetReport, CbPricingError> {
    vwap(c, m, sessions, projection, risk, None)
}

#[derive(Clone, Copy)]
struct ApprovedVolume {
    units: f64,
    chart_width: f64,
    trial_scale: f64,
    price_shift: f64,
}

fn vwap(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    sessions: &[CbRollingObservationSession],
    projection: CbVwapRollingProjection,
    risk: &[CbVwapRollingResetRiskParameter],
    approved_volume: Option<ApprovedVolume>,
) -> Result<CbVwapRollingResetReport, CbPricingError> {
    let approved = approved_volume.is_some();
    let realized = if let Some(volume) = approved_volume {
        CbVwapRollingRealizedSession {
            turnover_amount: 56. * volume.units,
            traded_volume: volume.units,
        }
    } else {
        CbVwapRollingRealizedSession {
            turnover_amount: 1000.,
            traded_volume: 10.,
        }
    };
    let mut dates: Vec<_> = (0..60)
        .map(|d| date().add_days(-d))
        .filter(|d| c.calendar.is_business_day(*d).unwrap())
        .take(if approved { 19 } else { 20 })
        .map(|date| CbVwapRollingSession {
            date,
            realized: Some(realized),
            future_volume: &[],
        })
        .collect();
    dates.reverse();
    let slice = |units| {
        [CbVwapRollingVolumeSlice {
            start_time: 0.,
            end_time: 1. / 365.,
            volume_rate: 365. * units,
        }]
    };
    let original;
    if let Some(volume) = approved_volume {
        original = slice(volume.units);
        dates.push(CbVwapRollingSession {
            date: date().add_days(1),
            realized: None,
            future_volume: &original,
        });
    }
    let rebase =
        approved_volume
            .filter(|v| v.price_shift != 0.)
            .map(|v| CbVwapRollingAffineRebase {
                effective_date: date().add_days(2),
                price_multiplier: 1.,
                price_shift: v.price_shift,
                volume_multiplier: 1.,
            });
    let fixing = CbVwapRollingResetFixing {
        reset_index: 0,
        board_notice_date: date().add_days(-1),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: date().add_days(if approved { 2 } else { 1 }),
        },
        effective_date: date().add_days(2),
        sessions: &dates,
        rebases: rebase.as_slice(),
        audited_bps: 0.,
        contractual_price_floor: 0.,
        candidate: CbVwapRollingResetCandidate::AtFloor,
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval: CbVwapRollingResetApproval::Deterministic { approved },
    };
    let cfg = config(HardNodes);
    let mut n = CbVwapRollingResetNumerics {
        pide: cfg.pide,
        positive_spot_bounds: cfg.positive_spot_bounds,
        volatility_cap: 0.,
        numerator19_nodes: vec![0., 10.],
        numerator1_nodes: vec![0., 10.],
        strike_nodes: vec![90., 100., 110.],
        frozen_floor_nodes: vec![0., 100., 200.],
        projection,
        poisson_tail_tolerance: 1e-12,
        max_uniformization_terms: 64,
        max_tangent_lanes: 8,
    };
    if let Some(volume) = approved_volume {
        n.volatility_cap = cfg.volatility_cap;
        n.numerator19_nodes = vec![0., 1200. * volume.units];
        n.numerator1_nodes = (0..=4)
            .map(|k| (volume.price_shift + k as f64 * 0.25 * volume.chart_width) * volume.units)
            .collect();
        n.strike_nodes = vec![50., 70., 100.];
    }
    let problem = CbVwapRollingResetProblem {
        contract: c,
        market: m,
        jumps: None,
        delivery: &policy(),
        clauses: &clauses(),
        spreads: DeliverySpreads::default(),
        future_sessions: sessions,
        fixings: &[fixing],
    };
    let prep = prepare_cb_vwap_rolling_reset(&problem, &n)?;
    let trial;
    let mut trial_dates;
    let mut trial_fixing = fixing;
    if let Some(volume) = approved_volume.filter(|v| v.trial_scale != 1.) {
        trial = slice(volume.trial_scale * volume.units);
        trial_dates = dates.clone();
        trial_dates[19].future_volume = &trial;
        trial_fixing.sessions = &trial_dates;
    }
    price_cb_vwap_rolling_reset_with_tangents(
        &CbVwapRollingResetProblem {
            fixings: &[trial_fixing],
            ..problem
        },
        &prep,
        &CbVwapRollingResetTangentRequest { parameters: risk },
    )
}

fn with_reset(mut s: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    s.resets.push(ResetRule {
        effective_date: date().add_days(2),
        lower_bound: 100.,
        upper_bound: Some(100.),
        reset_price: 100.,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "declined".into(),
    });
    resolve(s)
}

#[test]
fn rolling_review_waiver_between_closes_erases_the_friday_hit() {
    // Friday and Tuesday qualify. No new history should cross the weekend waiver.
    let m = market(80., 0., 0., 0.);
    let d = date();
    let trigger = TriggerRule {
        threshold: 1.,
        required_days: 2,
        window_days: 3,
        direction: TriggerDirection::AtMost,
        missing_policy: MissingObservationPolicy::Skip,
    };
    for (waiver, suspended, expected) in
        [(true, true, 100.), (false, true, 90.), (true, false, 90.)]
    {
        let mut s = spec(7);
        let mut call = issuer_call(d.add_days(2), d.add_days(6), 90., false, Some(trigger));
        if waiver {
            call.call_waivers.push(CallWaiverWindow {
                start_date: d.add_days(3),
                end_date: d.add_days(4),
                source_id: "weekend".into(),
            });
        }
        s.issuer_calls.push(call);
        let c = with_reset(s);
        let monday = CbRollingObservationSession {
            date: d.add_days(5),
            status: if suspended {
                ObservationStatus::Suspended
            } else {
                ObservationStatus::Traded
            },
        };
        let direct = price_cb_rolling_window_jump_delivery_with_sessions_and_tangents(
            &c,
            &m,
            None,
            &policy(),
            &clauses(),
            DeliverySpreads::default(),
            &config(HardNodes),
            &[monday],
            &CbRollingDeliveryTangentRequest { parameters: &[] },
        )
        .unwrap();
        let other =
            declined_vwap(&c, &m, &[monday], CbVwapRollingProjection::CellAverage, &[]).unwrap();
        close(direct.valuation.model_price, expected);
        close(other.dirty_value, expected);
    }
}

#[test]
fn rolling_review_declined_vwap_preserves_digital_and_projected_tangents() {
    use CbVwapRollingProjection::{CellAverage as Average, LinearInterp};
    use TriggerDirection::*;
    let m = market(100., 0., 0., 0.);
    let threshold = R::OwnerThresholdMultiplier(0);
    for (method, alpha, direction, amount, expected) in [
        (LinearInterp, 1_f64.next_down(), AtLeast, 90., Some(0.)),
        (LinearInterp, 1., Greater, 90., None),
        (Average, 1.03, AtLeast, 90., Some(65.)),
        (Average, 1.03, AtLeast, 250., Some(0.)),
    ] {
        let mut s = spec(7);
        let d = date().add_days(5);
        let trigger = callable(alpha, direction, amount).spec.spec.issuer_calls[0].trigger;
        s.issuer_calls
            .push(issuer_call(d, d, amount, false, trigger));
        let c = with_reset(s);
        let n = config(if method == Average {
            CellAverage
        } else {
            HardNodes
        });
        let p = price(&c, &m, &n, &[threshold]).unwrap();
        let r = declined_vwap(
            &c,
            &m,
            &[],
            method,
            &[CbVwapRollingResetRiskParameter::Rolling(threshold)],
        )
        .unwrap();
        close(r.dirty_value, p.valuation.model_price);
        close(r.cash_component, p.valuation.bond_floor);
        assert_eq!(r.sensitivities[0].status, p.sensitivities[0].status);
        if let Some(d) = expected {
            close(r.sensitivities[0].dirty_value.unwrap(), d);
            close(
                r.sensitivities[0].cash_component.unwrap(),
                p.sensitivities[0].cash_component.unwrap(),
            );
        } else {
            assert!(r.sensitivities[0].dirty_value.is_none());
        }
    }
}

#[test]
fn rolling_review_trigger_integrals_use_local_price_coordinates() {
    let mut n = config(CellAverage);
    for s in [1e-160, 1e160] {
        let m = market(s, 0., 0., 0.);
        n.positive_spot_bounds = (0.4 * s, 1.6 * s);
        let c = callable(1.03 * s / 100., TriggerDirection::AtLeast, 90.);
        let p = price(&c, &m, &n, &[R::OwnerThresholdMultiplier(0)]).unwrap();
        let slope = p.sensitivities[0].price.unwrap();
        if s < 1. {
            // The left and right branches pay 100 and 90 throughout.
            close(p.valuation.model_price, 96.5);
            close(s * slope, 5000.);
        } else {
            // The left branch converts. Integrate S from 0.9s to 1.03s.
            close(p.valuation.model_price / s, (1.03 * 1.03 - 0.9 * 0.9) / 0.4);
            close(slope, 515.);
        }
    }
}

#[test]
fn rolling_review_vwap_uses_the_resolved_whole_share_on_both_sides() {
    use CbVwapRollingResetRiskParameter::InitialConversionPrice;
    for spot in [80., 100., 120.] {
        let m = market(spot, 0., 0., 0.);
        for strike in [100_f64.next_down(), 100., 100_f64.next_up()] {
            let mut s = spec(7);
            s.conversion.initial_price = strike;
            s.conversion.initial_ratio = 100. / strike;
            let plain = resolve(s.clone());
            let elected =
                resolve_conversion_delivery(&plain, s.maturity_date, 1., spot, &policy()).unwrap();
            let parity = elected.shares * spot + elected.fixed_cash;
            let declined = with_reset(s);
            let value = |risk: &[CbVwapRollingResetRiskParameter]| {
                declined_vwap(
                    &declined,
                    &m,
                    &[],
                    CbVwapRollingProjection::LinearInterp,
                    risk,
                )
                .unwrap()
            };
            let passive = value(&[]);
            let p = value(&[InitialConversionPrice]);
            assert_eq!(p.dirty_value, passive.dirty_value);
            assert_eq!(p.cash_component, passive.cash_component);
            close(p.dirty_value, 100_f64.max(parity));
            if strike == 100. {
                // With a whole share and no lag the ordinary lattice has
                // the same terminal redemption or conversion choice.
                let tree = price_tf_lattice(
                    &plain,
                    &m,
                    &TfLatticeConfig::default(),
                    &DiagnosticsRequest::default(),
                )
                .unwrap();
                close(p.dirty_value, tree.total_price);
            }
            let tangent = &p.sensitivities[0];
            if strike == 100. && spot >= 100. {
                assert!(tangent.dirty_value.is_none());
                assert!(tangent.cash_component.is_none());
            } else {
                let d = if strike < 100. && spot >= 100. {
                    -1.
                } else {
                    0.
                };
                close(tangent.dirty_value.unwrap(), d);
                close(tangent.cash_component.unwrap(), d);
            }
        }
    }
}

#[test]
fn rolling_review_vwap_integer_tie_inside_a_trigger_cell() {
    use CbVwapRollingResetRiskParameter::{InitialConversionPrice, Rolling};
    let m = market(80., 0., 0., 0.);
    let value = |k: f64, risk: &[CbVwapRollingResetRiskParameter]| {
        let mut s = spec(7);
        s.conversion.initial_price = k;
        s.conversion.initial_ratio = 100. / k;
        let d = date().add_days(5);
        let trigger = callable(0.83, TriggerDirection::AtLeast, 90.)
            .spec
            .spec
            .issuer_calls[0]
            .trigger;
        s.issuer_calls.push(issuer_call(d, d, 90., false, trigger));
        declined_vwap(
            &with_reset(s),
            &m,
            &[],
            CbVwapRollingProjection::CellAverage,
            risk,
        )
        .unwrap()
    };
    let p = value(
        100.,
        &[
            InitialConversionPrice,
            Rolling(R::OwnerThresholdMultiplier(0)),
        ],
    );
    let h = 1e-4;
    let left = value(100. - h, &[]);
    let right = value(100. + h, &[]);
    // The lower strike gives one share and h cash at the 100 node.
    // Its linear interpolation weight on [80, 83 - 0.83h] integrates
    // to the following fraction of the full 20-wide cell.
    let fraction = (3.0 - 0.83 * h).powi(2) / 800.0;
    for (got, expected) in [
        (p.dirty_value, 96.5),
        (left.dirty_value, 96.5 - 0.415 * h + h * fraction),
        (
            left.cash_component,
            96.5 - 0.415 * h - (100. - h) * fraction,
        ),
        (right.dirty_value, 96.5 + 0.415 * h),
        (right.cash_component, 96.5 + 0.415 * h),
    ] {
        assert!(
            (got - expected).abs() < 2e-12,
            "{got:.16} vs {expected:.16}"
        );
    }
    assert!(p.sensitivities[0].dirty_value.is_none());
    assert!(p.sensitivities[0].cash_component.is_none());
    close(p.sensitivities[1].dirty_value.unwrap(), 50.);
}

#[test]
fn rolling_review_mixed_rows_validate_bond_and_anchor_separately() {
    let c = callable(1.03, TriggerDirection::AtLeast, 90.);
    let m = market(100., 0., 0., 0.);
    let n = config(CellAverage);
    let bond = CbRollingDeliveryPanelRow {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &policy(),
        clauses: &clauses(),
        spreads: DeliverySpreads::default(),
        numerics: &n,
        future_sessions: &[],
        instrument: Bond,
        quote: DeliveryFitQuote::CashPerPosition {
            target: 96.725,
            weight: 1.,
            scale: 1.,
        },
        loadings: &[loading(R::OwnerThresholdMultiplier(0))],
        oas_reference: None,
    };
    let credit = CbRollingDeliveryPanelRow {
        instrument: Anchor(EbTwoNameAnchor::Survival {
            name: EbCreditName::Issuer,
            time: 1.,
        }),
        quote: DeliveryFitQuote::CashPerPosition {
            target: 1.,
            weight: 1.,
            scale: 1.,
        },
        loadings: &[loading(R::Market(JumpRiskParameter::ParallelHazard))],
        ..bond
    };
    let r = calibrate_cb_rolling_delivery_panel_joint(&[bond, credit], &calibration()).unwrap();
    close(r.quote_jacobian[0][0], 65.);
    close(r.quote_jacobian[1][0], -1.);
    let paid = try_roll_cb_lifecycle(&resolve(spec(2)), 3, Some(90.))
        .unwrap()
        .contract;
    let m = common::flat_market(
        paid.valuation_date,
        vec![0.25, 1.],
        0.,
        None,
        100.,
        0.,
        None,
    );
    let paid_oas = CbRollingDeliveryPanelRow {
        contract: &paid,
        market: &m,
        quote: DeliveryFitQuote::Bond {
            quote: CalibrationQuote {
                target: 0.,
                weight: 1.,
                bid: None,
                ask: None,
                convention: QuoteConvention::Oas,
                stale: false,
                limit_hit: false,
            },
            scale: 1.,
        },
        oas_reference: Some(CbRollingPanelOasReference {
            market: &m,
            jumps: None,
            delivery: bond.delivery,
            clauses: bond.clauses,
            spreads: bond.spreads,
            bracket: (-0.1, 0.1),
        }),
        loadings: &[loading(R::LiquidityOas)],
        ..bond
    };
    let result = calibrate_cb_rolling_delivery_panel_joint(&[paid_oas], &calibration());
    assert!(matches!(result, Err(CbPricingError::InvalidInput(_))));
}

#[test]
fn rolling_review_separately_quoted_whole_shares_remain_fixed() {
    use CbVwapRollingResetRiskParameter::InitialConversionPrice;
    let m = market(80., 0., 0., 0.);
    for (face, ratio) in [(49., 1.), (47., 3.), (25., 7.)] {
        let mut s = spec(7);
        s.face_per_unit = face;
        s.conversion.initial_ratio = ratio;
        for k in [99.99, 100., 100.01] {
            s.conversion.initial_price = k;
            let c = with_reset(s.clone());
            let p = declined_vwap(
                &c,
                &m,
                &[],
                CbVwapRollingProjection::LinearInterp,
                &[InitialConversionPrice],
            )
            .unwrap();
            close(p.dirty_value, 80. * ratio);
            assert_eq!(p.sensitivities[0].dirty_value, Some(0.));
            assert_eq!(p.sensitivities[0].cash_component, Some(0.));
        }
    }
}

fn call_with_put(notice_days: u32, put: f64) -> ConvertibleBondSpec {
    let d = date();
    let mut s = spec(7);
    s.conversion.window_start = d.add_days(notice_days as i32);
    s.conversion.window_end = s.conversion.window_start;
    let mut call = issuer_call(d, d, 103., false, None);
    call.notice_days = notice_days;
    s.issuer_calls.push(call);
    s.holder_puts
        .push(common::holder_put(d, d, put, false, None));
    s
}

#[test]
fn current_call_checks_the_quoted_election_before_choosing_cash_or_shares() {
    // At today's close the senior 103 call caps the 128 put. The quoted
    // stock lies between 100 and 120, on either side of the exercise tie.
    let s = call_with_put(0, 128.);
    let c = resolve(s.clone());
    let vwap = with_reset(s);
    let n = config(CellAverage);
    for spot in [102., 103., 103_f64.next_up(), 104.] {
        let m = market(spot, 0., 0., 0.);
        let price = price(&c, &m, &n, &[R::Spot]).unwrap();
        let reset = declined_vwap(
            &vwap,
            &m,
            &[],
            CbVwapRollingProjection::CellAverage,
            &[CbVwapRollingResetRiskParameter::Rolling(R::Spot)],
        )
        .unwrap();
        let expected = spot.max(103.);
        let cash = if spot > 103. { 0. } else { 103. };
        let delta = (spot != 103.).then_some(f64::from(spot > 103.));
        for (total, floor, slope, status) in [
            (
                price.valuation.model_price,
                price.valuation.bond_floor,
                price.sensitivities[0].price,
                price.sensitivities[0].status,
            ),
            (
                reset.dirty_value,
                reset.cash_component,
                reset.sensitivities[0].dirty_value,
                reset.sensitivities[0].status,
            ),
        ] {
            assert_eq!(total, expected);
            assert_eq!(floor, cash);
            assert_eq!(slope, delta);
            assert_eq!(
                status,
                if delta.is_some() {
                    DeliveryDerivativeStatus::SmoothBranch
                } else {
                    DeliveryDerivativeStatus::ExerciseTie
                }
            );
        }
    }
}

#[test]
fn current_conversion_has_the_same_obstacle_in_the_bond_and_its_frozen_quote_panel() {
    let n = config(HardNodes);
    let mut s = spec(7);
    s.conversion.window_start = date();
    s.conversion.window_end = date();
    s.maturity_redemption_pct = 106.;
    let c = resolve(s);
    for (stock, delta) in [(104., 0.), (108., 1.)] {
        let m = market(stock, 0.2, 0., 0.);
        let value = stock.max(106.);
        let r = price(&c, &m, &n, &[R::Spot]).unwrap();
        close(r.valuation.model_price, value);
        close(r.sensitivities[0].price.unwrap(), delta);
        let (quote, jacobian) = panel_quote(&c, &m, &n, Bond, R::Spot).unwrap();
        close(quote, value);
        close(jacobian, delta);
    }
}

#[test]
fn current_pledged_election_uses_the_initial_share_level_before_the_call() {
    let mut s = call_with_put(0, 128.);
    s.conversion.settlement_lag_days = 1;
    let c = resolve(s);
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1. / 365., 1.],
            issuer_only: vec![365. * std::f64::consts::LN_2, 0.],
            underlying_only: vec![0.; 2],
            common: vec![0.; 2],
        },
        issuer_only_stock_loss: 0.,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let terms = EbRollingCollateralTerms {
        share_levels: &[0.1, 0.6],
        initial_level: 1,
        observation_dates: &[],
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            direction: TriggerDirection::AtMost,
            window_days: 1,
            required_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.,
        liquidation_haircut: 0.,
        pending_segregated_fraction: 0.8,
        pending_unsecured_recovery: 0.,
        pending_fixed_cash_recovery: 0.,
    };
    let n = EbRollingPledgePideConfig {
        rolling: config(HardNodes),
        poisson_tail_tolerance: 1e-12,
        max_uniformization_terms: 128,
        max_collateral_states: 2,
    };
    let delivery = EbTwoNameDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0. },
        adjust_elected_shares_for_corporate_actions: true,
    };
    // A one-day survival probability of 1/2 pays one share on survival
    // and 0.6 segregated shares on issuer default.
    for (stock, delta) in [(126., 0.), (132., 0.8)] {
        let m = market(stock, 0.2, 0., 0.);
        let r = price_eb_rolling_window_pledge_delivery_with_tangents(
            &c,
            &m,
            &model,
            EbRollingPledgeClaim::LiveConvertible,
            &delivery,
            &terms,
            &[],
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbRollingPledgeTangentRequest {
                parameters: &[EbRollingPledgeRiskParameter::Market(
                    EbTwoNameRiskParameter::Spot,
                )],
            },
        )
        .unwrap();
        close(r.dirty_value, (stock * 0.8).max(103.));
        close(r.cash_component, if delta == 0. { 103. } else { 0. });
        close(r.sensitivities[0].price.unwrap(), delta);
    }
}

fn with_live_reset(mut s: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    let d = date().add_days(2);
    s.resets.push(ResetRule {
        effective_date: d,
        lower_bound: 50.,
        upper_bound: Some(100.),
        reset_price: 90.,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "live".into(),
    });
    resolve(s)
}

#[test]
fn current_put_uses_the_opening_balance_when_a_vwap_slice_starts_now() {
    let m = market(106., 0.2, 0., 0.);
    let price = |put: Option<f64>, projection| {
        let mut s = spec(7);
        if let Some(k) = put {
            s.holder_puts
                .push(common::holder_put(date(), date(), k, false, None));
        }
        let c = with_live_reset(s);
        vwap(
            &c,
            &m,
            &[],
            projection,
            &[CbVwapRollingResetRiskParameter::Rolling(R::Spot)],
            Some(ApprovedVolume {
                units: 1.,
                chart_width: 3200.,
                trial_scale: 1.,
                price_shift: 0.,
            }),
        )
        .unwrap()
    };
    for projection in [
        CbVwapRollingProjection::LinearInterp,
        CbVwapRollingProjection::CellAverage,
    ] {
        let continuation = price(None, projection);
        let lower = price(Some(continuation.dirty_value - 0.5), projection);
        close(lower.dirty_value, continuation.dirty_value);
        close(lower.cash_component, continuation.cash_component);
        close(
            lower.sensitivities[0].dirty_value.unwrap(),
            continuation.sensitivities[0].dirty_value.unwrap(),
        );
        let put = continuation.dirty_value + 0.5;
        let upper = price(Some(put), projection);
        close(upper.dirty_value, put);
        close(upper.cash_component, put);
        assert_eq!(upper.sensitivities[0].dirty_value, Some(0.));
    }
}

#[test]
fn current_call_compares_the_rolled_notice_to_the_put_and_continuation() {
    // At tomorrow's conversion the two surrounding stock nodes give
    // continuation (100, 120) and notice (103, 120). Today's holder
    // put is 116. Each incoming claim uses the same fixed grid.
    let s = call_with_put(1, 116.);
    let c = resolve(s.clone());
    let vwap = with_reset(s);
    for (stock, value, cash, delta) in [
        (114., 114.9, 30.9, 0.85),
        (115.5, 116., 116., 0.),
        (117., 117., 15., 1.),
    ] {
        let m = market(stock, 0., 0., 0.);
        let direct = price(&c, &m, &config(HardNodes), &[R::Spot]).unwrap();
        let reset = declined_vwap(
            &vwap,
            &m,
            &[],
            CbVwapRollingProjection::LinearInterp,
            &[CbVwapRollingResetRiskParameter::Rolling(R::Spot)],
        )
        .unwrap();
        close(direct.valuation.model_price, value);
        close(direct.valuation.bond_floor, cash);
        close(direct.sensitivities[0].price.unwrap(), delta);
        close(reset.dirty_value, value);
        close(reset.cash_component, cash);
        close(reset.sensitivities[0].dirty_value.unwrap(), delta);
    }
}

#[test]
fn vwap_translation_respects_the_reachable_envelope_in_any_volume_unit() {
    // At tomorrow's close the put and call bound a pending reset.
    let mut s = spec(7);
    let d = date().add_days(1);
    s.issuer_calls.push(issuer_call(d, d, 117., false, None));
    s.holder_puts
        .push(common::holder_put(d, d, 114., false, None));
    let c = with_live_reset(s);
    let m = market(106., 0.2, 0.03, 0.02);
    for projection in [
        CbVwapRollingProjection::LinearInterp,
        CbVwapRollingProjection::CellAverage,
    ] {
        let price = |units, chart_width, trial_scale, price_shift| {
            vwap(
                &c,
                &m,
                &[],
                projection,
                &[CbVwapRollingResetRiskParameter::Rolling(R::Spot)],
                Some(ApprovedVolume {
                    units,
                    chart_width,
                    trial_scale,
                    price_shift,
                }),
            )
        };
        for (shift, trial) in [(0., 1.), (0., 1.05), (20., 1.), (-20., 1.)] {
            // The same five normalized knots with generous outer padding.
            let expected = price(1., 3200., trial, shift).unwrap();
            let df = (-0.03_f64 / 365.).exp();
            assert!((114. * df..=117. * df).contains(&expected.dirty_value));
            for units in [1. / 1024., 1., 1024.] {
                let tight = price(units, 160., trial, shift).unwrap();
                close(tight.dirty_value, expected.dirty_value);
                close(tight.cash_component, expected.cash_component);
                close(
                    tight.sensitivities[0].dirty_value.unwrap(),
                    expected.sensitivities[0].dirty_value.unwrap(),
                );
                close(
                    tight.sensitivities[0].cash_component.unwrap(),
                    expected.sensitivities[0].cash_component.unwrap(),
                );
                close(tight.max_accumulator_moment_residual, 0.);
            }
        }
        for units in [1. / 1024., 1., 1024.] {
            assert!(matches!(
                price(units, 159., 1., 0.),
                Err(CbPricingError::InvalidInput(reason)) if reason.contains("reachable envelope")
            ));
            assert!(matches!(
                price(units, 160., 1.06, 0.),
                Err(CbPricingError::InvalidInput(reason)) if reason.contains("prepared chart envelope")
            ));
            // The +20 shift makes a 5% volume increase move the reachable
            // maximum by 9, outside the chart's allowance of 8.
            assert!(matches!(
                price(units, 160., 1.05, 20.),
                Err(CbPricingError::InvalidInput(reason)) if reason.contains("prepared chart envelope")
            ));
        }
    }
}
