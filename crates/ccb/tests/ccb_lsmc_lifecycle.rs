use ccb::*;
use ql_models::{CalibratedSlvModel, HestonParams};

fn day(d: u8) -> Date {
    Date::from_ymd(2024, 1, d).unwrap()
}
fn contract(maturity: u8, valuation: u8) -> ResolvedConvertibleBond {
    face_contract(maturity, valuation, 100., 3)
}
fn face_contract(maturity: u8, valuation: u8, face: f64, start: u8) -> ResolvedConvertibleBond {
    let terms = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("110001").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: Default::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: Default::default(),
        face_per_unit: face,
        issue_date: day(2),
        accrual_start_date: None,
        listing_date: day(3),
        maturity_date: day(maturity),
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: day(start),
            window_end: day(maturity),
            initial_ratio: face / 10.,
            initial_price: 10.,
            minimum_units: 1.,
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
        default_terms: Default::default(),
        maturity_redemption_pct: 106.,
        final_coupon_included_in_redemption: false,
    };
    resolve_contract(
        terms.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        day(valuation),
        None,
    )
    .unwrap()
}

fn market(date: Date) -> ConvertibleMarketSnapshot {
    ConvertibleMarketSnapshot::try_new(
        date,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: date,
            times: vec![0.25, 1.],
            discounts: vec![1., 1.],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: date,
            spot: 5.,
            flat_volatility: 0.2,
            min_time: 0.,
            max_time: 1.,
        }),
        5.,
        vec![],
        None,
        None,
    )
    .unwrap()
}
fn config() -> LsmcConfig {
    LsmcConfig {
        num_paths: 16,
        steps_per_year: 12,
        basis_degree: 2,
        ..Default::default()
    }
}
fn slv() -> CalibratedSlvModel<f64> {
    CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            theta: 0.04,
            kappa: 1.,
            sigma_v: 0.,
            rho: 0.,
        },
        mixing_fraction: 1.,
        slices: vec![],
    }
}
fn closed(offset: i32) -> ResolvedConvertibleBond {
    let roll = try_roll_cb_lifecycle(&contract(5, 3), offset, None).unwrap();
    assert_eq!(roll.paid_cash, 106.);
    assert!(roll.contract.closed_lifecycle());
    roll.contract
}

fn assert_settled(report: CbPriceReport, c: &ResolvedConvertibleBond) {
    assert_eq!(
        [
            report.model_price,
            report.total_price,
            report.bond_floor,
            report.equity_value
        ],
        [0.; 4]
    );
    let e = report.exercise_summary;
    assert_eq!(
        [e.prob_conversion, e.prob_put, e.prob_call, e.prob_default],
        [0.; 4]
    );
    assert_eq!(report.monte_carlo_confidence_interval().standard_error, 0.);
    let d = report.diagnostics;
    assert_eq!(d.capability.mode, "settled");
    assert_eq!(d.boundaries.policy, "no remaining claim");
    assert!(d.convergence.time_steps.is_empty());
    assert_eq!(d.action_trace.event_count, c.event_book.events.len());
    assert_eq!(d.action_trace.event_state_version, d.event_state_version);
}

#[test]
fn settled_claims_have_no_paths_or_duality_gap() {
    let cfg = config();
    for offset in [2, 3] {
        let c = closed(offset);
        let m = market(c.valuation_date);
        for sampling_method in [
            LsmcSamplingMethod::PhiloxAntithetic,
            LsmcSamplingMethod::HaltonQmc,
            LsmcSamplingMethod::HaltonBrownianBridge,
        ] {
            let paths = LsmcConfig {
                sampling_method,
                ..cfg
            };
            assert_settled(price_lsmc_cb(&c, &m, &paths).unwrap(), &c);
        }
        let b = evaluate_lsmc_primal_dual_bounds(&c, &m, &cfg).unwrap();
        assert_eq!(
            [
                b.primal_lower_bound,
                b.dual_upper_bound,
                b.primal_standard_error,
                b.dual_standard_error,
                b.duality_gap
            ],
            [0.; 5]
        );
        let g = evaluate_lsmc_backward_reset_game(
            &c,
            &m,
            &LsmcBackwardResetGameConfig {
                base_config: cfg,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(g.expected_reset_count, 0.);
        assert_settled(g.base_report, &c);
    }
}
#[test]
fn settled_risk_is_zero_without_hypothetical_spot_bumps() {
    let c = closed(3);
    let mut m = market(c.valuation_date);
    m.spot = f64::from_bits(1);
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    let r = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &config(), &DiagnosticsRequest::default())
        .unwrap();
    assert!(r.validated_within_tolerance);
    assert_eq!(
        [
            r.base_price,
            r.pathwise_delta,
            r.pathwise_rho,
            r.pathwise_lr_vega,
            r.lr_gamma,
            r.lr_cs01,
            r.pathwise_delta_se,
            r.pathwise_rho_se,
            r.pathwise_lr_vega_se,
            r.lr_gamma_se,
            r.lr_cs01_se,
            r.bump_delta,
            r.bump_gamma,
            r.bump_vega,
            r.bump_rho,
            r.bump_cs01,
            r.max_relative_discrepancy
        ],
        [0.; 17]
    );
}
#[test]
fn closed_hybrid_and_slv_do_not_recalibrate_future_steps() {
    let cfg = config();
    let model = HwHazardCbModel::default();
    for offset in [3, 2] {
        let c = closed(offset);
        let m = market(c.valuation_date);
        let prepared = prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
        assert_eq!(prepared.times(), &[0.]);
        assert!(
            prepared.survival_scales().is_empty() && prepared.calibration_iterations().is_empty()
        );
        assert_settled(price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap(), &c);
        assert_settled(price_lsmc_cb_with_slv(&c, &m, &cfg, &slv()).unwrap(), &c);
    }
}
#[test]
fn closed_contracts_keep_market_model_and_config_checks() {
    let c = closed(2);
    let m = market(c.valuation_date);
    let cfg = config();
    let model = HwHazardCbModel::default();
    assert!(price_lsmc_cb(&c, &market(day(3)), &cfg).is_err());
    let mut zero = m.clone();
    zero.spot = 0.;
    assert!(price_lsmc_cb(&c, &zero, &cfg).is_err());
    for num_paths in [0, usize::MAX] {
        let invalid = LsmcConfig { num_paths, ..cfg };
        assert!(price_lsmc_cb(&c, &m, &invalid).is_err());
    }
    let bad_reset = LsmcConfig {
        downward_reset_probability: f64::NAN,
        ..cfg
    };
    let bad_hw = HwHazardCbModel {
        rate_volatility: f64::NAN,
        ..model
    };
    let bad_slv = CalibratedSlvModel {
        mixing_fraction: -0.1,
        ..slv()
    };
    assert!(prepare_hybrid_cb_model(&c, &m, &model, &bad_reset).is_err());
    assert!(price_hybrid_amc_cb(&c, &m, &bad_hw, None, &cfg).is_err());
    assert!(price_lsmc_cb_with_slv(&c, &m, &cfg, &bad_slv).is_err());
    let diagnostics = DiagnosticsRequest::default();
    let bumped = evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(&c, &m, &cfg, &diagnostics, 0.);
    assert!(bumped.is_err());
}

#[test]
fn todays_payment_and_unpaid_adjusted_maturity_stay_live() {
    let today = contract(5, 5);
    // Saturday's stated maturity moves to Monday. Sunday has one unpaid day.
    let sunday = try_roll_cb_lifecycle(&contract(6, 3), 4, None)
        .unwrap()
        .contract;
    for c in [today, sunday] {
        assert!(!c.closed_lifecycle());
        let mut m = market(c.valuation_date);
        for (t, df) in m
            .discount_curve
            .times
            .iter()
            .zip(&mut m.discount_curve.discounts)
        {
            *df = (-0.07 * t).exp();
        }
        let r = price_lsmc_cb(&c, &m, &config()).unwrap();
        let lag = if c.valuation_date == day(7) { 1. } else { 0. };
        assert!((r.total_price - 106. * (-0.07_f64 * lag / 365.).exp()).abs() < 2e-12);
        assert_ne!(r.diagnostics.capability.mode, "settled");
    }
}

fn delivery_config() -> CbDeliveryAmcConfig {
    CbDeliveryAmcConfig {
        lsmc: config(),
        evaluation_paths: 16,
        pending_estimator: DeliveryPendingEstimator::ConditionalRegression {
            training_paths: 16,
            seed: 42,
            basis_degree: 1,
        },
        ..Default::default()
    }
}

fn delivery(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    claim: DeliveryAmcClaim<'_>,
    cfg: &CbDeliveryAmcConfig,
) -> Result<CbDeliveryAmcReport, CbPricingError> {
    delivery_with_mode(
        c,
        m,
        claim,
        cfg,
        DeliveryAmcDerivativeMode::FrozenPolicyWeak,
    )
}

fn delivery_with_mode(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    claim: DeliveryAmcClaim<'_>,
    cfg: &CbDeliveryAmcConfig,
    mode: DeliveryAmcDerivativeMode,
) -> Result<CbDeliveryAmcReport, CbPricingError> {
    price_cb_delivery_amc_with_tangents(
        c,
        m,
        DeliveryAmcModel::Gbm,
        claim,
        &ConversionDeliveryPolicy {
            dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
            default_settlement: PendingDefaultSettlement::Zero,
            adjust_elected_shares_for_corporate_actions: false,
        },
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        cfg,
        &DeliveryAmcTangentRequest {
            parameters: &[
                DeliveryAmcRiskParameter::Spot,
                DeliveryAmcRiskParameter::ParallelRate,
            ],
            mode,
            validate_with_crn_bumps: true,
        },
    )
}
#[test]
fn live_delivery_stops_after_settlement_but_frozen_cash_remains_due() {
    let c = closed(3);
    let m = market(c.valuation_date);
    let cfg = delivery_config();
    let p = delivery(&c, &m, DeliveryAmcClaim::LiveConvertible, &cfg).unwrap();
    assert_eq!([p.dirty_value, p.cash_component, p.standard_error], [0.; 3]);
    assert_eq!(
        [
            p.training_paths,
            p.evaluation_paths,
            p.validation_rollbacks,
            p.pending_cohorts
        ],
        [0; 4]
    );
    assert_eq!(p.last_delivery_date, m.valuation_date);
    for s in &p.sensitivities {
        assert_eq!(
            [
                s.value,
                s.standard_error,
                s.cash_component_value,
                s.crn_validation_value
            ],
            [Some(0.); 4]
        );
    }
    let pending = ResolvedConversionDelivery {
        election_date: day(5),
        settlement_date: day(8),
        shares: 0.,
        fixed_cash: 42.,
        election_value_for_recovery: 42.,
    };
    let claim = DeliveryAmcClaim::FrozenDelivery(&pending);
    let r = delivery(&c, &m, claim, &cfg).unwrap();
    assert!((r.dirty_value - 42.).abs() < 1e-10);
    assert_eq!(r.last_delivery_date, day(8));
    let rho = r.sensitivities[1].value.unwrap();
    assert!((rho + 42. * 2. / 365.).abs() < 1e-12);
    let paid = delivery(&c, &market(day(8)), claim, &cfg).unwrap();
    assert_eq!([paid.dirty_value, paid.standard_error], [0.; 2]);
    assert_eq!(paid.training_paths, 0);
    let bad = CbDeliveryAmcConfig {
        pending_estimator: DeliveryPendingEstimator::ConditionalRegression {
            training_paths: 0,
            seed: 42,
            basis_degree: 1,
        },
        ..cfg
    };
    assert!(delivery(&c, &m, DeliveryAmcClaim::LiveConvertible, &bad).is_err());
    assert!(delivery(&c, &market(day(8)), claim, &bad).is_err());

    let mut grid = JumpAfvPideConfig::default();
    grid.afv.time_steps = 0;
    let invalid_grid = CbDeliveryAmcConfig {
        pending_estimator: DeliveryPendingEstimator::PideBridge(grid),
        ..cfg
    };
    assert!(delivery(&c, &m, DeliveryAmcClaim::LiveConvertible, &invalid_grid).is_err());
    let mut stale = c;
    stale.payment_times.push(0.);
    assert!(delivery(&stale, &m, DeliveryAmcClaim::LiveConvertible, &cfg).is_err());
}

#[test]
fn post_grid_conditioning_requires_settlement_and_the_matching_date() {
    let c = contract(5, 3);
    let cfg = config();
    let prepared =
        prepare_hybrid_cb_model(&c, &market(day(3)), &HwHazardCbModel::default(), &cfg).unwrap();
    let state = HybridCbConditionalState {
        horizon_time: 3. / 365.,
        log_spot: 5_f64.ln(),
        rate_z: 0.,
        hazard_y: 0.,
    };
    let price = |bond: &ResolvedConvertibleBond| {
        price_hybrid_amc_cb_conditioned(bond, &prepared, state, None, &cfg)
    };
    let settled = closed(3);
    assert_settled(price(&settled).unwrap(), &settled);
    assert!(price(&closed(2)).is_err());
    let mut live = c;
    live.valuation_date = day(6);
    assert!(price(&live).is_err());
    let mut stale = settled;
    stale.event_grid.times.push(0.);
    assert!(price(&stale).is_err());
    assert!(price_lsmc_cb(&stale, &market(day(6)), &cfg).is_err());
}

fn clustered(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let average = xs.iter().sum::<f64>() / n;
    let residuals = xs
        .chunks(2)
        .map(|p| p.iter().map(|x| x - average).sum::<f64>().powi(2));
    let groups = residuals.len() as f64;
    (
        average,
        (residuals.sum::<f64>() * groups / (groups - 1.)).sqrt() / n,
    )
}

#[test]
fn one_session_price_and_risk_have_the_same_units_as_face() {
    let mut m = market(day(3));
    m.spot = 10.6;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    for n in [30, 31] {
        let cfg = LsmcConfig {
            num_paths: n,
            ..config()
        };
        let rng = ql_math::PhiloxRng::new(cfg.seed);
        let dt = 1_f64 / 365.;
        let std = 0.2 * dt.sqrt();
        // Exact terminal cash per unit face and three derivatives of the high branch.
        let draws = (0..n)
            .map(|i| {
                let z = rng.normal4((i / 2) as u64, 1)[0] * if i % 2 == 0 { 1. } else { -1. };
                let j = (std * z - std * std * 0.5).exp();
                if j > 1. {
                    [
                        1.06 * j,
                        0.1 * j,
                        1.06 * j * (z * dt.sqrt() - 0.2 * dt),
                        0.1 * j * (z / std - 1.) / m.spot,
                    ]
                } else {
                    [1.06, 0., 0., 0.]
                }
            })
            .collect::<Vec<_>>();
        let target = (0..4)
            .map(|i| clustered(&draws.iter().map(|x| x[i]).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        for face in [1e-200, 100., 1e200, 1e307] {
            let c = face_contract(4, 3, face, 4);
            let p = price_lsmc_cb(&c, &m, &cfg).unwrap();
            let g = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default())
                .unwrap();
            let pairs = [
                (
                    p.total_price,
                    p.monte_carlo_confidence_interval().standard_error,
                ),
                (g.pathwise_delta, g.pathwise_delta_se),
                (g.pathwise_lr_vega, g.pathwise_lr_vega_se),
                (g.lr_gamma, g.lr_gamma_se),
            ];
            for ((value, se), &(mean, error)) in pairs.into_iter().zip(&target) {
                assert!(
                    (value / face - mean).abs() < 2e-13,
                    "face {face:e} got {value:e}"
                );
                assert!(
                    (se / face - error).abs() < 2e-13,
                    "face {face:e} got {se:e}"
                );
            }
        }
    }
}

#[test]
fn control_variates_retain_the_cash_scale_of_the_paths() {
    let mut m = with_hazard(5.);
    m.spot = 10.6;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    let cfg = LsmcConfig {
        num_paths: 511,
        use_bond_floor_control_variate: true,
        ..config()
    };
    let sample = |face| {
        let c = face_contract(4, 3, face, 4);
        let p = price_lsmc_cb(&c, &m, &cfg).unwrap();
        let rates = HwHazardCbModel {
            rate_volatility: 0.25,
            ..Default::default()
        };
        let h = price_hybrid_amc_cb(
            &c,
            &m,
            &rates,
            None,
            &LsmcConfig {
                antithetic_control_variate: true,
                ..cfg
            },
        )
        .unwrap();
        [p, h].map(|r| {
            [
                r.total_price / face,
                r.bond_floor / face,
                r.monte_carlo_confidence_interval().standard_error / face,
            ]
        })
    };
    let expected = sample(100.);
    // Powers of two alter the cash exponent without rounding the input quotes.
    for exponent in [-700, -40, -30, 690, 1010] {
        let face = 100. * 2_f64.powi(exponent);
        for (x, y) in sample(face)
            .as_flattened()
            .iter()
            .zip(expected.as_flattened())
        {
            assert!((x - y).abs() < 3e-13, "{face:e}: {x:e} {y:e}");
        }
    }
}

#[test]
fn scaled_continuations_preserve_the_exercise_policy_out_of_sample() {
    let mut m = market(day(3));
    m.spot = 10.6;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    let model = HwHazardCbModel::default();
    for out_of_sample_evaluation in [false, true] {
        let cfg = LsmcConfig {
            num_paths: 257,
            out_of_sample_evaluation,
            ..config()
        };
        let marks = |face| {
            let c = face_contract(12, 3, face, 4);
            let gbm = price_lsmc_cb(&c, &m, &cfg).unwrap();
            let hw = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
            [gbm, hw].map(|r| (r.total_price / face, r.exercise_summary))
        };
        let reference = marks(100.);
        for face in [1e-200, 1e307] {
            for ((price, policy), (target, actions)) in marks(face).into_iter().zip(reference) {
                assert_eq!(policy, actions);
                assert!((price - target).abs() < 2e-13);
            }
        }
    }
}

#[test]
fn halton_paths_use_each_prime_once_and_bridge_the_physical_horizon() {
    use ccb::__internal_test_hooks::{lsmc_halton_normal, lsmc_halton_prime};
    let mut m = market(day(3));
    m.spot = 10.6;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    let c = face_contract(4, 3, 100., 4);
    let steps = 37;
    assert_eq!(lsmc_halton_prime(steps), 157);
    let t = 1_f64 / 365.;
    for sampling_method in [
        LsmcSamplingMethod::HaltonQmc,
        LsmcSamplingMethod::HaltonBrownianBridge,
    ] {
        let cfg = LsmcConfig {
            num_paths: 7,
            steps_per_year: 365 * steps - 1,
            seed: u64::MAX,
            out_of_sample_evaluation: true,
            sampling_method,
            ..config()
        };
        let r = price_lsmc_cb(&c, &m, &cfg).unwrap();
        assert_eq!(r.diagnostics.convergence.time_steps, [steps]);
        let rng = ql_math::PhiloxRng::new(cfg.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let paths = (0..cfg.num_paths)
            .map(|i| {
                let z = |k| lsmc_halton_normal((i / 2) as u64, k, &rng);
                let terminal = if sampling_method == LsmcSamplingMethod::HaltonQmc {
                    (1..=steps).map(z).sum::<f64>() / (steps as f64).sqrt()
                } else {
                    z(1)
                };
                let sign = if i % 2 == 0 { 1. } else { -1. };
                106. * (-0.02 * t + 0.2 * t.sqrt() * sign * terminal).exp().max(1.)
            })
            .collect::<Vec<_>>();
        let (price, se) = clustered(&paths);
        assert!((price - r.total_price).abs() < 1e-12);
        assert!((se - r.monte_carlo_confidence_interval().standard_error).abs() < 1e-12);
        assert!(
            r.monte_carlo_confidence_interval()
                .ci_95_half_width
                .is_nan()
        );
    }
}

fn with_hazard(hazard: f64) -> ConvertibleMarketSnapshot {
    let mut m = market(day(3));
    m.credit_curve = Some(
        CreditCurveSnapshot {
            reference_date: day(3),
            pillar_times: vec![0.25, 1.],
            hazard_rates: vec![hazard; 2],
            recovery_rate: 0.4,
            extrapolation: CurveExtrapolation::FlatForward,
        }
        .validate()
        .unwrap(),
    );
    m
}

#[test]
fn a_constant_cash_control_retains_unsampled_default_and_survival_branches() {
    let c = face_contract(4, 3, 100., 4);
    for hazard in [0., 5., 5000.] {
        let mut m = with_hazard(hazard);
        m.spot = 1e-20;
        let surface = m.equity_surface.as_mut().unwrap();
        surface.flat_volatility = 0.;
        surface.spot = m.spot;
        let expected = 40. + 66. * (-hazard / 365.).exp();
        for num_paths in [1, 31] {
            let cfg = LsmcConfig {
                num_paths,
                use_bond_floor_control_variate: true,
                ..config()
            };
            let p = price_lsmc_cb(&c, &m, &cfg).unwrap();
            assert_eq!(
                p.exercise_summary.prob_default,
                if hazard == 5000. { 1. } else { 0. }
            );
            assert!((p.total_price - expected).abs() < 2e-13);
            assert!((p.bond_floor - expected).abs() < 2e-13);
            let se = p.monte_carlo_confidence_interval().standard_error;
            assert_eq!(se, if num_paths == 1 { f64::INFINITY } else { 0. });
            let hw = HwHazardCbModel {
                rate_volatility: 0.,
                hazard_log_volatility: 0.,
                ..Default::default()
            };
            let hybrid = LsmcConfig {
                antithetic_control_variate: true,
                ..cfg
            };
            let h = price_hybrid_amc_cb(&c, &m, &hw, None, &hybrid).unwrap();
            assert!(
                (h.total_price - expected).abs() < 2e-11,
                "{hazard}, {num_paths}, {}",
                h.total_price
            );
            assert!((h.bond_floor - expected).abs() < 2e-11);
            assert_eq!(h.exercise_summary, p.exercise_summary);
            assert_eq!(h.monte_carlo_confidence_interval().standard_error, se);
        }
    }
}

#[test]
fn control_changes_the_price_but_preserves_stopped_cash_and_root_exercise() {
    let c = face_contract(4, 3, 100., 4);
    let mut m = with_hazard(5.);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.;
    let risk = |use_bond_floor_control_variate| {
        let cfg = LsmcConfig {
            num_paths: 31,
            use_bond_floor_control_variate,
            ..config()
        };
        evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default()).unwrap()
    };
    let raw = risk(false);
    let cv = risk(true);
    assert_eq!(raw.base_price, 106.);
    let survival = (-5_f64 / 365.).exp();
    assert!((cv.base_price - 40. - 66. * survival).abs() < 2e-13);
    assert_eq!(cv.lr_cs01, raw.lr_cs01);
    assert_eq!(cv.pathwise_rho, raw.pathwise_rho);
    assert!((cv.bump_cs01 + 66. * survival * 1e-4 / 365.).abs() < 1e-12);
    let immediate = contract(4, 3);
    m.spot = 50.;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![1.],
        values: vec![1.],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let cfg = LsmcConfig {
        num_paths: 31,
        use_bond_floor_control_variate: true,
        ..config()
    };
    let exercise = price_lsmc_cb(&immediate, &m, &cfg).unwrap();
    assert_eq!(exercise.exercise_summary.prob_conversion, 1.);
    assert_eq!(exercise.total_price, 500.);
    assert!(
        exercise
            .diagnostics
            .capability
            .details
            .iter()
            .any(|d| d.contains("bond-floor-disabled"))
    );
}

#[test]
fn deterministic_hybrid_floor_preserves_both_rare_branches() {
    let hw = HwHazardCbModel {
        rate_volatility: 0.,
        hazard_log_volatility: 0.,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        num_paths: 31,
        antithetic_control_variate: true,
        ..config()
    };
    for h in [1e-18, 1e-14, 1e-13, 1e-10, 20., 40.] {
        let mut m = with_hazard(365. * h);
        m.spot = 1e-40;
        let surface = m.equity_surface.as_mut().unwrap();
        surface.spot = m.spot;
        surface.flat_volatility = 0.;
        let mut terms = face_contract(4, 3, 100., 4).spec.spec;
        let redemption = if h < 1. { 1e-16 } else { 1e20 };
        terms.maturity_redemption_pct = redemption;
        let c = resolve_contract(
            terms.validate().unwrap(),
            &ChinaExchangeCalendar::sse_2024().unwrap(),
            day(3),
            None,
        )
        .unwrap();
        let p = prepare_hybrid_cb_model(&c, &m, &hw, &cfg).unwrap();
        let r = price_hybrid_amc_cb(&c, &m, &hw, None, &cfg).unwrap();
        let expected = redemption * (-h).exp() - 40. * (-h).exp_m1();
        assert!(
            (r.total_price / expected - 1.).abs() < 3e-14,
            "{h:e}: {:?} expected {expected:e}",
            r.total_price
        );
        assert!((r.bond_floor / expected - 1.).abs() < 3e-14);
        assert!((p.survival_scales()[0] / (365. * h) - 1.).abs() < 3e-15);
        assert_eq!(p.calibration_iterations(), &[0]);
    }
}

#[test]
fn stochastic_hybrid_fits_conditional_loss_after_a_nontrivial_survival_weight() {
    let c = contract(5, 3);
    let cfg = LsmcConfig {
        num_paths: 257,
        ..config()
    };
    let hw = HwHazardCbModel {
        rate_volatility: 0.,
        hazard_mean_reversion: 0.,
        hazard_log_volatility: 1.,
        ..Default::default()
    };
    // First a tiny conditional probability, then a small unconditional
    // probability due to the already depleted survivor population.
    for (prior, hazard) in [(1., 1e-18), (18., 1e-6)] {
        let mut m = with_hazard(0.);
        let curve = m.credit_curve.as_mut().unwrap();
        let t = 1_f64 / 365.;
        curve.pillar_times = vec![t, 1.];
        curve.hazard_rates = vec![365. * prior, 365. * hazard];
        let p = prepare_hybrid_cb_model(&c, &m, &hw, &cfg).unwrap();
        assert_eq!(p.times(), &[0., t, 2. * t]);
        let rng = ql_math::PhiloxRng::new(cfg.seed ^ 0xA57C_19D3_EB62_804F);
        let mut before = 0.;
        let mut lost = 0.;
        for i in 0..cfg.num_paths {
            let shock = |step| {
                rng.normal4((i / 2) as u64, step)[2] * t.sqrt() * if i % 2 == 0 { 1. } else { -1. }
            };
            let y = shock(0);
            let y1 = y.exp();
            let y2 = (y + shock(1)).exp();
            let w = (-p.survival_scales()[0] * t * 0.5 * (1. + y1)).exp();
            before += w;
            lost -= w * (-p.survival_scales()[1] * t * 0.5 * (y1 + y2)).exp_m1();
        }
        assert!((before / cfg.num_paths as f64 - (-prior).exp()).abs() < 1e-13);
        assert!(
            (lost / before / -(-hazard).exp_m1() - 1.).abs() < 3e-14,
            "{:e}",
            lost / before
        );
    }
}

#[test]
fn joint_counterparty_small_loss_and_parallel_hazard_match() {
    let p = prepare_hybrid_cb_model(
        &contract(4, 3),
        &market(day(3)),
        &HwHazardCbModel::default(),
        &config(),
    )
    .unwrap();
    let hazard = 365e-18;
    let sampler = HybridCbJointSampler::new(
        p.times(),
        &[0.],
        vec![HybridCbJointIssuer {
            prepared: &p,
            loadings: vec![0.],
        }],
        vec![HybridCbJointEquity {
            prepared: &p,
            issuer_index: 0,
            loadings: vec![0.],
        }],
        HybridCbJointCounterparty {
            base_hazard: hazard,
            mean_reversion: 0.,
            log_volatility: 1.,
            loadings: vec![0.],
        },
        17,
    )
    .unwrap();
    let state = sampler
        .sample_path_with_credit_states(123, 1, &[HybridCbRiskDirection::CounterpartyBaseHazard])
        .unwrap();
    let scale = state.credit[0].counterparty_intensities[0];
    let rng = ql_math::PhiloxRng::new(17 ^ 0x4350_4341_4c49_4252);
    // With no mean reversion a pair's average unit hazard mass per year
    // is (1 + cosh(z)) / 2. At 1e-18 first-order loss is exact to f64.
    let mass = (0..1024)
        .map(|p| {
            let z = rng.normal4(p, 0)[0] / 365f64.sqrt();
            (1. + z.cosh()) * 0.5
        })
        .sum::<f64>()
        / 1024.;
    assert!(
        (scale * mass / hazard - 1.).abs() < 3e-14,
        "{scale:e}, {mass}"
    );
    let out = &state.path;
    let tangent = out.tangents[1][0].counterparty_hazard_integral;
    assert!((out.points[1].counterparty_hazard_integral / hazard / tangent - 1.).abs() < 3e-14);
}

#[test]
fn hybrid_delivery_cash_and_parallel_hazard_include_tiny_default_mass() {
    let c = contract(5, 3);
    let h = 1e-18;
    let m = with_hazard(365. * h);
    let pending = ResolvedConversionDelivery {
        election_date: day(3),
        settlement_date: day(4),
        shares: 20.,
        fixed_cash: 0.,
        election_value_for_recovery: 100.,
    };
    let cfg = delivery_config();
    for vol in [0., 1.] {
        let hw = HwHazardCbModel {
            rate_volatility: 0.,
            hazard_mean_reversion: 0.,
            hazard_log_volatility: vol,
            ..Default::default()
        };
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::HullWhiteHazard(&hw),
            DeliveryAmcClaim::FrozenDelivery(&pending),
            &ConversionDeliveryPolicy {
                dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
                default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(
                    0.4,
                ),
                adjust_elected_shares_for_corporate_actions: false,
            },
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &cfg,
            &DeliveryAmcTangentRequest {
                parameters: &[DeliveryAmcRiskParameter::ParallelHazard],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        // The calibration and evaluation roles use independent Philox addresses.
        let avg = |seed, role: u64, n| {
            let rng = ql_math::PhiloxRng::new(seed);
            (0..n)
                .map(|p| {
                    let z = rng.normal4((role << 56) | p, 0)[2] * vol / 365f64.sqrt();
                    (1. + z.cosh()) * 0.5
                })
                .sum::<f64>()
                / n as f64
        };
        let ratio = avg(cfg.evaluation_seed, 4, 8) / avg(cfg.lsmc.seed, 1, 128);
        let expected = 40. * ratio;
        assert!(
            (r.cash_component / h / expected - 1.).abs() < 3e-14,
            "{vol} got {:e} expected {:e}",
            r.cash_component,
            h * expected
        );
        assert!(
            (r.sensitivities[0].cash_component_value.unwrap() * 365. / expected - 1.).abs() < 3e-14
        );
    }
}

#[test]
fn elected_delivery_requires_no_regression_and_live_exercise_still_fits_one() {
    let c = contract(4, 3);
    let mut m = market(day(3));
    let mut cfg = delivery_config();
    let live = delivery(&c, &m, DeliveryAmcClaim::LiveConvertible, &cfg).unwrap();
    assert!(!live.regression_ranks.is_empty());
    assert_eq!(live.training_paths, cfg.lsmc.num_paths);
    cfg.pending_estimator = DeliveryPendingEstimator::ConditionalRegression {
        training_paths: 512,
        seed: 42,
        basis_degree: 3,
    };
    // This large spot overflows an unused SVD projection of the share leg.
    // The election is already fixed in cash and has zero exposure to stock.
    m.spot = 1e307;
    let surface = m.equity_surface.as_mut().unwrap();
    surface.flat_volatility = 0.;
    surface.spot = m.spot;
    let pending = ResolvedConversionDelivery {
        election_date: day(3),
        settlement_date: day(4),
        shares: 0.,
        fixed_cash: 42.,
        election_value_for_recovery: 42.,
    };
    let claim = DeliveryAmcClaim::FrozenDelivery(&pending);
    for mode in [
        DeliveryAmcDerivativeMode::FrozenPolicyWeak,
        DeliveryAmcDerivativeMode::DifferentiatedRegression,
    ] {
        let r = delivery_with_mode(&c, &m, claim, &cfg, mode).unwrap();
        assert_eq!([r.dirty_value, r.cash_component], [42.; 2]);
        assert_eq!(r.training_paths, 0);
        assert!(r.regression_ranks.is_empty());
        assert_eq!(r.sensitivities[0].value, Some(0.));
        assert_eq!(r.sensitivities[0].crn_validation_value, Some(0.));
        let rho = &r.sensitivities[1];
        assert!((rho.value.unwrap() + 42. / 365.).abs() < 1e-13);
        assert!((rho.crn_validation_value.unwrap() + 42. / 365.).abs() < 1e-8);
    }
    cfg.max_working_cells = 1;
    assert!(matches!(
        delivery(&c, &m, claim, &cfg),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn cross_fitted_hybrid_controls_respect_odd_even_and_rare_default_limits() {
    // Maturity-only conversion. With flat deterministic hazard and no rate
    // mean reversion the integrated short rate is a Brownian time integral.
    // Its variance is sigma_r^2 T^3/3 and its covariance with stock Brownian
    // motion is rho sigma_r T^2/2. Discounting under the T-forward law gives
    // the surviving conversion option a strike weighted by survival.
    let hw = HwHazardCbModel {
        rate_mean_reversion: 0.,
        hazard_log_volatility: 0.,
        equity_hazard_correlation: 0.3,
        equity_rate_correlation: 0.15,
        rate_hazard_correlation: 0.2,
        ..Default::default()
    };
    for (days, n, hazard) in [
        (1, 31, 0.035),
        (9, 31, 0.),
        (9, 30, 2.),
        (9, 31, 2.),
        (9, 31, 20.),
    ] {
        let c = face_contract(3 + days, 3, 100., 3 + days);
        let mut m = with_hazard(hazard);
        m.spot = 10.6;
        m.equity_surface.as_mut().unwrap().spot = m.spot;
        let t = days as f64 / 365.;
        let s = (0.2 * 0.2 * t + 0.01 * 0.01 * t * t * t / 3. + 0.15 * 0.2 * 0.01 * t * t).sqrt();
        let d1 = hazard * t / s + s * 0.5;
        let survival = (-hazard * t).exp();
        let expected = 40.
            + 66. * survival
            + 106. * (ql_math::norm_cdf(d1) - survival * ql_math::norm_cdf(d1 - s));
        let state = HybridCbConditionalState {
            horizon_time: 0.,
            log_spot: m.spot.ln(),
            rate_z: 0.,
            hazard_y: 0.,
        };
        let law = prepare_hybrid_cb_model(&c, &m, &hw, &config()).unwrap();
        let mut errors = vec![];
        let mut raw_error = 0.;
        let mut model_variance = 0.;
        for j in 0..64 {
            let price = |antithetic_control_variate| {
                let cfg = LsmcConfig {
                    num_paths: n,
                    seed: config().seed + j,
                    out_of_sample_evaluation: true,
                    antithetic_control_variate,
                    ..config()
                };
                price_hybrid_amc_cb_conditioned(&c, &law, state, None, &cfg).unwrap()
            };
            let raw = price(false);
            let cv = price(true);
            assert_eq!(raw.exercise_summary, cv.exercise_summary);
            raw_error += (raw.total_price - expected).powi(2);
            errors.push(cv.total_price - expected);
            model_variance += cv.monte_carlo_confidence_interval().standard_error.powi(2);
        }
        let count = errors.len() as f64;
        let mean = errors.iter().sum::<f64>() / count;
        let squared = errors.iter().map(|x| x * x).sum::<f64>();
        let se = ((squared - count * mean * mean) / (count * (count - 1.))).sqrt();
        assert!(
            mean.abs() < 5. * se,
            "days={days}, n={n}, hazard={hazard}, mean={mean}, se={se}"
        );
        let limit = if hazard >= 2. { 0.25 } else { 1.25 };
        assert!(
            squared < limit * raw_error,
            "{days}, {n}, {hazard}, {squared}, {raw_error}"
        );
        assert!(model_variance.is_finite() && model_variance < 4. * raw_error);
    }
}
