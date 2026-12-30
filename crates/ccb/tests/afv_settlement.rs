mod common;
use ccb::*;

fn date(day: u8) -> Date {
    Date::from_ymd(2024, 1, day).unwrap()
}

fn spec(maturity: u8) -> ConvertibleBondSpec {
    common::base_cb_spec(
        "afv-settlement",
        date(2),
        date(3),
        date(maturity),
        date(3),
        10.,
        106.,
    )
}

fn roll(s: ConvertibleBondSpec, days: i32) -> ResolvedConvertibleBond {
    let c = common::resolve_sse_2024(s, date(3));
    try_roll_cb_lifecycle(&c, days, Some(5.)).unwrap().contract
}

fn market(c: &ResolvedConvertibleBond) -> ConvertibleMarketSnapshot {
    common::flat_market(
        c.valuation_date,
        vec![0.25, 1.],
        0.02,
        Some(0.),
        5.,
        0.3,
        None,
    )
}

fn settled(c: &ResolvedConvertibleBond, d: &ModelDiagnostics) {
    assert_eq!(d.capability.mode, "settled");
    assert!(d.convergence.grid_sizes.is_empty());
    assert!(d.convergence.time_steps.is_empty());
    assert!(d.convergence.values.is_empty());
    assert_eq!(d.boundaries.lower_value, 0.);
    assert_eq!(d.boundaries.upper_value, 0.);
    assert_eq!(d.action_trace.event_count, c.event_book.events.len());
    assert_eq!(d.action_trace.event_state_version, c.event_book.version);
    assert_eq!(d.event_state_version, c.event_book.version);
}

fn local_variance() -> LocalVarianceGrid {
    LocalVarianceGrid {
        times: vec![0.],
        log_spots: vec![0.],
        variances: vec![0.09],
    }
}

#[test]
fn no_grids_or_sensitivities_after_full_payment() {
    let mut early = spec(12);
    early
        .corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: date(4),
            fraction: 1.,
            source_id: "done".into(),
        });
    for c in [
        roll(early, 1),
        roll(spec(5), 2),
        roll(spec(5), 3),
        roll(spec(6), 5),
    ] {
        assert!(c.closed_lifecycle());
        let m = market(&c);
        let diag = DiagnosticsRequest::default();
        let config = AfvPdeConfig::default();
        let (ift, ties) = price_afv_pde_with_ift_diagnostics(&c, &m, &config, &diag).unwrap();
        let h = price_heston_stochastic_vol_cb(&c, &m, &HestonCbConfig::default()).unwrap();
        assert!(h.variance_grid.is_empty());
        assert_eq!(
            [
                h.baseline_flat_vol_clean_price,
                h.stochastic_vol_adjustment,
                h.vol_of_vol_vega,
                h.spot_vol_correlation_vanna
            ],
            [0.; 4]
        );
        assert_eq!(ties, [false; 5]);
        assert_eq!(
            [
                ift.delta,
                ift.gamma,
                ift.vega,
                ift.vanna,
                ift.rho,
                ift.omicron_credit,
                ift.upsilon_recovery,
                ift.bond_floor_delta,
                ift.bond_floor_rho,
                ift.bond_floor_omicron
            ],
            [0.; 10]
        );
        for r in [
            price_afv_pde(&c, &m, &config, &diag).unwrap(),
            price_afv_pde_with_local_variance(&c, &m, &config, &local_variance(), &diag).unwrap(),
            ift.pde_result,
            h.report,
        ] {
            settled(&c, &r.diagnostics);
            assert_eq!([r.total_price, r.bond_floor, r.equity_value], [0.; 3]);
        }
        let r = price_two_factor_cb(&c, &m, &TwoFactorCbConfig::default()).unwrap();
        settled(&c, &r.report.diagnostics);
        assert_eq!(
            [
                r.report.model_price,
                r.report.total_price,
                r.report.bond_floor,
                r.report.equity_value,
                r.baseline_1d_clean_price,
                r.stochastic_rate_credit_adjustment,
                r.rate_volatility_dv01,
                r.correlation_sensitivity,
                r.rate_grid_min,
                r.rate_grid_max
            ],
            [0.; 10]
        );
        let r = price_ctmc_cb(
            &c,
            &m,
            &CtmcConfig {
                grid_concentration: Some(1.5),
                ..Default::default()
            },
            &diag,
        )
        .unwrap();
        settled(&c, &r.diagnostics);
        assert_eq!(
            [
                r.total_price,
                r.bond_floor,
                r.equity_value,
                r.max_generator_row_sum_error,
                r.min_transition_rate,
                r.truncation_error_estimate
            ],
            [0.; 6]
        );
        let g =
            price_coupled_clause_afv_pde_with_greeks(&c, &m, &CoupledClausePdeConfig::default())
                .unwrap();
        let r = g.pde_result;
        settled(&c, &r.diagnostics);
        assert!(r.strike_grid.is_empty());
        assert_eq!(
            [
                r.total_price,
                r.clean_price,
                r.bond_floor,
                r.equity_option_value,
                r.reset_option_value_uplift,
                r.call_waiver_value_uplift,
                g.delta,
                g.gamma,
                g.bond_floor_delta,
                g.strike_sensitivity_chi,
                g.call_counter_shadow_price,
                g.put_counter_shadow_price
            ],
            [0.; 12]
        );
    }
}

#[test]
fn payment_on_monday_remains_live_over_the_weekend() {
    for day in [6, 7] {
        let c = roll(spec(6), day - 3);
        assert!(!c.closed_lifecycle());
        let m = market(&c);
        let d = DiagnosticsRequest::default();
        let expected = 106. * (-0.02 * f64::from(8 - day) / 365.).exp();
        for v in [
            price_afv_pde(&c, &m, &AfvPdeConfig::default(), &d)
                .unwrap()
                .total_price,
            price_heston_stochastic_vol_cb(&c, &m, &HestonCbConfig::default())
                .unwrap()
                .report
                .total_price,
            price_ctmc_cb(&c, &m, &CtmcConfig::default(), &d)
                .unwrap()
                .total_price,
            price_two_factor_cb(&c, &m, &TwoFactorCbConfig::default())
                .unwrap()
                .report
                .total_price,
            price_coupled_clause_afv_pde(&c, &m, &CoupledClausePdeConfig::default())
                .unwrap()
                .total_price,
        ] {
            assert!((v - expected).abs() < 2e-6, "{v} versus {expected}");
        }
    }
}

#[test]
fn heston_flat_control_preserves_zero_and_tiny_variance() {
    let mut s = spec(12);
    s.maturity_date = Date::from_ymd(2024, 4, 3).unwrap();
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    let c = common::resolve_sse_2024(s, date(3));
    let grid = AfvPdeConfig {
        spot_nodes: 255,
        time_steps: 8,
        scheme: AfvPdeScheme::ImplicitEuler,
        smoothing_width: 0.,
        ..Default::default()
    };
    for sigma in [0., 1e-9, 1e-7, 0.2] {
        let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 10.6, sigma, None);
        let cfg = HestonCbConfig {
            spot_nodes: grid.spot_nodes,
            time_steps: grid.time_steps,
            grid_std_devs: grid.log_half_width,
            variance_states: 3,
            vol_of_vol_xi: 0.,
            long_run_variance_theta: if sigma == 0. { 0.04 } else { sigma * sigma },
            ..Default::default()
        };
        let h = price_heston_stochastic_vol_cb(&c, &m, &cfg).unwrap();
        let a = price_afv_pde(&c, &m, &grid, &DiagnosticsRequest::default()).unwrap();
        assert!((h.baseline_flat_vol_clean_price - a.total_price).abs() < 1e-12);
        if sigma == 0. {
            assert_eq!(h.baseline_flat_vol_clean_price, 106.);
        } else {
            assert!((h.report.total_price - a.total_price).abs() < 1e-12);
            assert!((h.report.bond_floor - a.bond_floor).abs() < 1e-12);
        }
    }
}

#[test]
fn rate_volatility_dv01_reprices_one_basis_point() {
    let mut s = spec(12);
    s.maturity_date = Date::from_ymd(2024, 9, 3).unwrap();
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    let c = common::resolve_sse_2024(s, date(3));
    let m = common::flat_market(date(3), vec![1.], 0.02, Some(0.), 10., 0.3, None);
    let price = |rate_volatility| {
        price_two_factor_cb(
            &c,
            &m,
            &TwoFactorCbConfig {
                rate_volatility,
                spot_nodes: 31,
                time_steps: 16,
                ..Default::default()
            },
        )
        .unwrap()
    };
    for volatility in [0., 0.008] {
        let control = price(volatility);
        let dv01 = price(volatility + 0.0001).report.total_price - control.report.total_price;
        assert!(dv01.abs() > 1e-8);
        assert_eq!(control.rate_volatility_dv01, dv01);
    }
}

#[test]
fn a_default_at_the_valuation_close_still_pays_recovery() {
    let mut s = spec(12);
    s.default_terms.default_date = Some(date(3));
    s.default_terms.recovery_rate = 0.4;
    let c = common::resolve_sse_2024(s, date(3));
    assert!(!c.closed_lifecycle());
    let r = price_coupled_clause_afv_pde_with_greeks(
        &c,
        &market(&c),
        &CoupledClausePdeConfig::default(),
    )
    .unwrap();
    assert_eq!(r.pde_result.total_price, 40.);
    assert_eq!(r.pde_result.bond_floor, 40.);
    assert_eq!(r.delta, 0.);
    assert_eq!(r.gamma, 0.);
}

fn policy() -> ConversionDeliveryPolicy {
    ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.25),
        adjust_elected_shares_for_corporate_actions: false,
    }
}

fn merton() -> CcbJumpModel {
    CcbJumpModel::Merton {
        lambda: 0.1,
        mu_j: -0.1,
        sigma_j: 0.1,
    }
}

#[test]
fn jump_and_delivery_tangents_are_zero_in_request_order_after_settlement() {
    for days in [2, 3] {
        let c = roll(spec(5), days);
        let m = market(&c);
        let config = JumpAfvPideConfig::default();
        let jr = JumpTangentRequest {
            parameters: &[
                JumpRiskParameter::ParallelRate,
                JumpRiskParameter::FlatVolatility,
                JumpRiskParameter::JumpIntensity,
            ],
            include_spatial_greeks: true,
            theta_days: Some(1),
        };
        let t =
            price_jump_diffusion_afv_pide_with_tangents(&c, &m, merton(), &config, &jr).unwrap();
        assert_eq!(t.price_tangents, [0.; 3]);
        assert_eq!(t.cash_component_tangents, [0.; 3]);
        assert_eq!(t.primal_rollbacks, 0);
        assert!(!t.active_set_kink);
        assert_eq!(
            (t.spatial_delta, t.spatial_gamma, t.spatial_vanna),
            (0., 0., Some(0.))
        );
        assert_eq!(t.valuation.jump_convexity_uplift, 0.);
        assert_eq!(t.valuation.clause_attribution.total_model_price, 0.);
        let dr = DeliveryTangentRequest {
            parameters: &[
                DeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility),
                DeliveryRiskParameter::PendingRecovery,
            ],
            include_spatial_greeks: true,
        };
        let dt = price_cb_with_conversion_delivery_policy_and_tangents(
            &c,
            &m,
            Some(merton()),
            &config,
            &policy(),
            &DeliveryClauseConfig::default(),
            &dr,
        )
        .unwrap();
        assert_eq!(dt.price_tangents, [0.; 2]);
        assert_eq!(dt.cash_component_tangents, [0.; 2]);
        assert_eq!(
            (dt.primal_rollbacks, dt.transport_steps, dt.legal_states),
            (0, 0, 0)
        );
        assert_eq!(
            (dt.spatial_delta, dt.spatial_gamma, dt.spatial_vanna),
            (0., 0., Some(0.))
        );
        assert!(!dt.active_set_kink);
        for r in [
            t.valuation.valuation,
            dt.valuation,
            price_jump_diffusion_afv_pide(&c, &m, merton(), &config)
                .unwrap()
                .valuation,
            price_cb_with_conversion_delivery_policy(&c, &m, Some(merton()), &config, &policy())
                .unwrap(),
        ] {
            settled(&c, &r.diagnostics);
            assert_eq!(
                [
                    r.model_price,
                    r.equity_value,
                    r.bond_floor,
                    r.greeks.delta,
                    r.greeks.gamma,
                    r.greeks.theta,
                    r.greeks.vega,
                    r.greeks.cs01,
                    r.greeks.rho
                ],
                [0.; 9]
            );
        }
    }
}

#[test]
fn settlement_preserves_input_and_resource_validation() {
    let c = roll(spec(5), 3);
    let m = market(&c);
    let d = DiagnosticsRequest::default();
    let afv = AfvPdeConfig::default();
    let invalid_config = AfvPdeConfig {
        time_steps: 0,
        ..afv
    };
    assert!(price_afv_pde(&c, &m, &invalid_config, &d).is_err());
    let invalid_request = DiagnosticsRequest {
        convergence_tolerance: f64::NAN,
        ..d
    };
    let ctmc = CtmcConfig {
        state_count: usize::MAX,
        ..Default::default()
    };
    let rates = TwoFactorCbConfig {
        rate_states: 0,
        ..Default::default()
    };
    let heston = HestonCbConfig {
        variance_states: 0,
        ..Default::default()
    };
    let coupled = CoupledClausePdeConfig {
        soft_call_buckets: 0,
        ..Default::default()
    };
    assert!(price_afv_pde_with_ift_greeks(&c, &m, &afv, &invalid_request).is_err());
    assert!(price_ctmc_cb(&c, &m, &ctmc, &d).is_err());
    assert!(price_two_factor_cb(&c, &m, &rates).is_err());
    assert!(price_heston_stochastic_vol_cb(&c, &m, &heston).is_err());
    assert!(price_coupled_clause_afv_pde(&c, &m, &coupled).is_err());
    let mut missing = m.clone();
    missing.equity_surface = None;
    assert!(price_afv_pde(&c, &missing, &afv, &d).is_err());
    assert!(price_ctmc_cb(&c, &missing, &CtmcConfig::default(), &d).is_err());
    assert!(price_two_factor_cb(&c, &missing, &TwoFactorCbConfig::default()).is_err());
    assert!(price_heston_stochastic_vol_cb(&c, &missing, &HestonCbConfig::default()).is_err());
    assert!(price_afv_pde_with_local_variance(&c, &missing, &afv, &local_variance(), &d).is_ok());
    let mut local = local_variance();
    local.variances[0] = f64::NAN;
    assert!(price_afv_pde_with_local_variance(&c, &m, &afv, &local, &d).is_err());
    let mut damaged = c.clone();
    damaged.payment_times.push(1.);
    assert!(price_afv_pde(&damaged, &m, &afv, &d).is_err());
    assert!(
        price_coupled_clause_afv_pde(&damaged, &m, &CoupledClausePdeConfig::default()).is_err()
    );
    let config = JumpAfvPideConfig::default();
    assert!(price_jump_diffusion_afv_pide(&damaged, &m, merton(), &config).is_err());
    let delivery = |afv| {
        let cfg = JumpAfvPideConfig { afv, ..config };
        price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &policy())
    };
    assert!(delivery(invalid_config).is_err());
    for (spot_nodes, time_steps) in [(usize::MAX, 8), (15, usize::MAX)] {
        let grid = AfvPdeConfig {
            spot_nodes,
            time_steps,
            max_working_cells: usize::MAX,
            ..afv
        };
        assert!(matches!(
            delivery(grid),
            Err(CbPricingError::ResourceLimit(_))
        ));
    }
    for log_half_width in [1e-18, 1_000.] {
        let grid = AfvPdeConfig {
            log_half_width,
            ..afv
        };
        let ctmc = CtmcConfig {
            log_half_width,
            ..Default::default()
        };
        assert!(price_afv_pde(&c, &m, &grid, &d).is_err());
        assert!(price_ctmc_cb(&c, &m, &ctmc, &d).is_err());
        assert!(delivery(grid).is_err());
    }
    let jr = JumpTangentRequest {
        parameters: &[JumpRiskParameter::KouUpProbability],
        include_spatial_greeks: false,
        theta_days: None,
    };
    assert!(price_jump_diffusion_afv_pide_with_tangents(&c, &m, merton(), &config, &jr).is_err());
}

#[test]
fn frozen_delivery_retains_its_own_settlement_date_and_validates_paid_claims() {
    let c = roll(spec(5), 2);
    let m = market(&c);
    let mut claim = ResolvedConversionDelivery {
        election_date: date(4),
        settlement_date: date(8),
        shares: 2.,
        fixed_cash: 1.,
        election_value_for_recovery: 11.,
    };
    let cfg = JumpAfvPideConfig::default();
    let value = |claim: &ResolvedConversionDelivery, p: &[JumpRiskParameter]| {
        price_resolved_conversion_delivery(&c, &m, claim, None, &cfg, &policy(), p)
    };
    let (pending, tangents) = value(
        &claim,
        &[
            JumpRiskParameter::ParallelRate,
            JumpRiskParameter::ParallelBorrow,
        ],
    )
    .unwrap();
    let t = 3. / 365.;
    let fixed = (-0.02_f64 * t).exp();
    assert!((pending - (10. + fixed)).abs() < 1e-8, "{pending}");
    assert!((tangents[0] + t * fixed).abs() < 1e-10);
    assert!((tangents[1] + t * 10.).abs() < 1e-10);
    claim.settlement_date = date(5);
    assert_eq!(
        value(&claim, &[JumpRiskParameter::ParallelRate]).unwrap(),
        (0., vec![0.])
    );
    assert!(value(&claim, &[JumpRiskParameter::DiscountPillar(usize::MAX)]).is_err());
    let mut paid_market = m.clone();
    paid_market.equity_surface = None;
    assert_eq!(
        price_resolved_conversion_delivery(&c, &paid_market, &claim, None, &cfg, &policy(), &[])
            .unwrap(),
        (0., vec![])
    );
}

#[test]
fn delivery_results_reject_overflow_on_frozen_shares_and_slice_nodes() {
    let c = common::resolve_sse_2024(spec(12), date(3));
    let mut m = market(&c);
    let cfg = JumpAfvPideConfig::default();
    let claim = ResolvedConversionDelivery {
        election_date: date(3),
        settlement_date: date(8),
        shares: f64::MAX,
        fixed_cash: 1.,
        election_value_for_recovery: 1.,
    };
    assert!(matches!(
        price_resolved_conversion_delivery(&c, &m, &claim, None, &cfg, &policy(), &[]),
        Err(CbPricingError::NonFiniteResult)
    ));
    for spot in [1e306, 1e307] {
        m.spot = spot;
        m.equity_surface.as_mut().unwrap().spot = spot;
        let report =
            price_conversion_delivery_slices(&c, &m, None, &cfg, &policy(), &[date(3)], &[]);
        if spot == 1e306 {
            let result = report.unwrap();
            let last = *result.values[0].last().unwrap();
            assert!((last / spot - 10. * cfg.afv.log_half_width.exp()).abs() < 1e-12);
        } else {
            assert!(matches!(report, Err(CbPricingError::NonFiniteResult)));
        }
    }
}

#[test]
fn exercise_residual_uses_the_same_trigger_mass_as_the_rollback() {
    let decision = date(4);
    let config = AfvPdeConfig {
        spot_nodes: 21,
        time_steps: 12,
        smoothing_width: 0.,
        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
        enable_extended_clauses: true,
        ..Default::default()
    };
    for call in [true, false] {
        for required_days in [1, 2] {
            let mut s = spec(10);
            s.conversion.window_start = date(10);
            let rule = Some(TriggerRule {
                required_days,
                window_days: 3,
                threshold: 0.4,
                direction: TriggerDirection::AtLeast,
                missing_policy: MissingObservationPolicy::Skip,
            });
            if call {
                s.issuer_calls
                    .push(common::issuer_call(decision, decision, 90., false, rule));
            } else {
                s.holder_puts
                    .push(common::holder_put(decision, decision, 150., false, rule));
            }
            let c = common::resolve_sse_2024(s, date(3));
            for sigma in [0., 0.2] {
                let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 5., sigma, None);
                let report =
                    price_afv_pde(&c, &m, &config, &DiagnosticsRequest::default()).unwrap();
                let bound = if call { 90. } else { 150. };
                // There is only one possible observation before the right expires.
                if required_days == 2 {
                    assert!((report.total_price - 106.).abs() < 1e-8);
                } else if sigma == 0. {
                    assert!((report.total_price - bound).abs() < 1e-12);
                } else {
                    assert!((report.total_price - bound) * (106. - report.total_price) > 0.);
                }
                let checks = report.diagnostics.convergence;
                assert!(checks.stable, "{call} {required_days} {sigma} {checks:?}");
                assert_eq!(checks.complementarity_residual, 0.);
            }
        }
    }
}

#[test]
fn delivery_and_lsmc_restart_soft_calls_after_a_waiver_between_closes() {
    // Friday and Monday qualify. Tuesday's dividend takes the stock below
    // the barrier, so only one post-waiver observation qualifies.
    let mut cfg = JumpAfvPideConfig::default();
    cfg.afv.spot_nodes = 41;
    cfg.afv.time_steps = 8;
    cfg.afv.smoothing_width = 0.;
    cfg.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
    cfg.risk.include_greeks = false;
    for (waiver, dividend, expected) in [
        (None, 2., 90.),
        (Some((5, 5)), 2., 106.),
        (Some((6, 7)), 2., 106.),
        (Some((6, 6)), 2., 106.),
        (Some((7, 7)), 2., 106.),
        // Monday and Tuesday both qualify when the dividend is small.
        (Some((6, 7)), 0.5, 90.),
    ] {
        let mut s = spec(10);
        let trigger = TriggerRule {
            threshold: 0.4,
            required_days: 2,
            window_days: 3,
            direction: TriggerDirection::AtLeast,
            missing_policy: MissingObservationPolicy::Skip,
        };
        let mut call = common::issuer_call(date(5), date(9), 90., false, Some(trigger));
        if let Some((start, end)) = waiver {
            call.call_waivers.push(CallWaiverWindow {
                start_date: date(start),
                end_date: date(end),
                source_id: "weekend".into(),
            });
        }
        s.issuer_calls.push(call);
        let c = common::resolve_sse_2024(s, date(3));
        let mut m = common::flat_market(date(3), vec![1.], 0., Some(0.), 5., 0., None);
        m.dividends.push(DiscreteDividend {
            date: date(9),
            amount: dividend,
        });
        let v = price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &policy()).unwrap();
        assert!(
            (v.model_price - expected).abs() < 1e-10,
            "{waiver:?} {}",
            v.model_price
        );
        for steps_per_year in [1, 1500] {
            let lsmc = LsmcConfig {
                num_paths: 32,
                steps_per_year,
                basis_degree: 0,
                enable_extended_clauses: true,
                ..Default::default()
            };
            let b = evaluate_lsmc_primal_dual_bounds(&c, &m, &lsmc).unwrap();
            assert_eq!(
                b.primal_lower_bound, expected,
                "{waiver:?} {steps_per_year}"
            );
            assert_eq!(b.dual_upper_bound, expected, "{waiver:?} {steps_per_year}");
            assert_eq!(b.exercise_summary.prob_call, f64::from(expected == 90.));
        }
    }
}

fn election_contract(election: Date, repayment: Option<(Date, f64)>) -> ConvertibleBondSpec {
    let mut s = spec(10);
    s.conversion.accrued_interest = true;
    s.conversion.window_start = election;
    s.conversion.window_end = election;
    s.coupons.push(CouponPeriod {
        start_date: date(2),
        end_date: date(10),
        payment_date: date(10),
        kind: CouponKind::Fixed { rate: 3.65 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 1,
        fixing_date: None,
    });
    if let Some((effective_date, fraction)) = repayment {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date,
                fraction,
                source_id: "amortization".into(),
            });
    }
    s
}

#[test]
fn conversion_accrues_on_election_principal_even_when_payment_principal_is_zero() {
    // At 365% ACT/365F the full unit earns exactly one cash unit a day.
    for (election, repayment, fraction, shares, interest) in [
        (3, 5, 0.5, 10., 1.),
        (8, 9, 0.5, 10., 6.),
        (8, 9, 1., 10., 6.),
        (8, 8, 0.5, 5., 3.),
        (8, 5, 0.5, 5., 3.),
        (9, 5, 0.5, 5., 0.),
    ] {
        let s = election_contract(date(election), Some((date(repayment), fraction)));
        let c = common::resolve_sse_2024(s, date(3));
        let claim = resolve_conversion_delivery(&c, date(election), 2., 14., &policy()).unwrap();
        assert_eq!(claim.shares, 2. * shares);
        assert!((claim.fixed_cash - 2. * interest).abs() < 1e-12);
        assert!((claim.election_value_for_recovery - 2. * (14. * shares + interest)).abs() < 1e-12);
    }
}

fn monday_make_whole(additional_ratio: f64) -> MakeWholeRule {
    MakeWholeRule {
        effective_date: date(6), // Saturday adjusts to Monday.
        knots: vec![MakeWholeKnot {
            remaining_years: 2. / 365.,
            additional_ratio,
        }],
        interpolation: InterpolationPolicy::Linear,
        extrapolation: ExtrapolationPolicy::Reject,
        ratio_cap: None,
        source_id: "extra".into(),
    }
}

#[test]
fn conversion_adds_all_elected_shares_before_rounding_the_position() {
    let mut s = election_contract(date(8), Some((date(8), 0.5)));
    s.conversion.initial_price = 8.;
    s.conversion.initial_ratio = 12.5;
    // At election the unit has 50 principal, 6.25 ordinary shares and 3 interest.
    for (extra, units, shares, residual) in [
        (0.75, 1., 7., 0.),
        (1.25, 1., 7., 4.),
        (1.25, 2., 15., 0.),
        (0.75_f64.next_down(), 1., 6., 8.),
    ] {
        s.make_whole = Some(monday_make_whole(extra));
        let c = common::resolve_sse_2024(s.clone(), date(3));
        let claim = resolve_conversion_delivery(&c, date(8), units, 14., &policy()).unwrap();
        assert_eq!(claim.shares, shares);
        assert!((claim.fixed_cash - (3. * units + residual)).abs() < 1e-12);
        assert_eq!(
            claim.election_value_for_recovery,
            14. * shares + claim.fixed_cash
        );
    }
}

#[test]
fn smooth_ad_prices_the_eligible_conversion_package_once() {
    let election = date(8);
    for (today, repayment, bonus, due, cash, base) in [
        (8, None, 2., false, 6., 10.),
        (8, None, 0., true, 6., 10.),
        (3, None, 2., false, 6., 10.),
        (3, Some(8), 2., false, 53., 5.),
        (3, Some(9), 0., false, 6., 10.),
    ] {
        let mut s = election_contract(election, repayment.map(|day| (date(day), 0.5)));
        if due {
            s.coupons[0].end_date = election;
            s.coupons[0].payment_date = election;
        }
        if bonus > 0. {
            s.make_whole = Some(monday_make_whole(bonus));
        }
        if today == 8 {
            s.issuer_calls
                .push(common::issuer_call(election, election, 120., false, None));
        }
        let c = common::resolve_sse_2024(s, date(today));
        let m = common::flat_market(date(today), vec![1.], 0., Some(0.), 25., 0., None);
        let g = smooth_ad_cb_greeks(&c, &m, 1e-8).unwrap();
        assert!(
            (g.approx_price - (25. * (base + bonus) + cash)).abs() < 1e-10,
            "{g:?}"
        );
        assert!((g.delta - (base + bonus)).abs() < 1e-10);
        // The extra shares are a fixed award, independent of the strike quote.
        assert!((g.chi_conversion_price + 25. * base / 10.).abs() < 1e-10);
    }
}

#[test]
fn frozen_conversion_handles_the_award_and_default_through_delivery() {
    let p = JumpAfvPideConfig::default();
    let cfg = CbDeliveryAmcConfig {
        lsmc: LsmcConfig {
            num_paths: 16,
            ..Default::default()
        },
        evaluation_paths: 16,
        pending_estimator: DeliveryPendingEstimator::PideBridge(p),
        ..Default::default()
    };
    for (default, expected, delta, recovery) in
        [(None, 186., 12., 0.), (Some(date(10)), 43.5, 0., 174.)]
    {
        let mut s = election_contract(date(8), None);
        s.conversion.settlement_lag_days = 2;
        s.make_whole = Some(monday_make_whole(2.));
        s.default_terms.default_date = default;
        let c = common::resolve_sse_2024(s, date(3));
        let claim = resolve_conversion_delivery(&c, date(8), 1., 14., &policy()).unwrap();
        // Recovery uses the original election spot. Remaining shares use today's spot.
        let m = common::flat_market(date(9), vec![1.], 0., Some(0.), 15., 0., None);
        let (pv, _) =
            price_resolved_conversion_delivery(&c, &m, &claim, None, &p, &policy(), &[]).unwrap();
        let a = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::FrozenDelivery(&claim),
            &policy(),
            &Default::default(),
            Default::default(),
            &cfg,
            &DeliveryAmcTangentRequest {
                parameters: &[
                    DeliveryAmcRiskParameter::Spot,
                    DeliveryAmcRiskParameter::PendingRecovery,
                ],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        assert!((pv - expected).abs() < 1e-10);
        assert!((a.dirty_value - expected).abs() < 1e-10);
        for (s, want) in a.sensitivities.iter().zip([delta, recovery]) {
            assert!((s.value.unwrap() - want).abs() < 1e-10);
        }
    }
}

#[test]
fn delivery_uses_the_adjusted_payment_date_and_stops_after_mandatory_exchange() {
    let mut s = spec(10);
    s.conversion.mandatory_conversion_date = Some(date(6)); // Effective Monday, Jan 8.
    for lag in [0, 1] {
        s.conversion.settlement_lag_days = lag;
        let c = common::resolve_sse_2024(s.clone(), date(3));
        for day in [5, 6, 8] {
            let claim = resolve_conversion_delivery(&c, date(day), 1., 14., &policy()).unwrap();
            assert_eq!(
                claim.settlement_date,
                c.conversion_settlement_date(date(day)).unwrap()
            );
        }
        assert_eq!(
            c.conversion_eligibility(date(9)),
            ConversionEligibility::OutsideWindow
        );
        assert!(c.conversion_settlement_date(date(9)).is_err());
        assert!(matches!(
            resolve_conversion_delivery(&c, date(9), 1., 14., &policy()),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

#[test]
fn grids_keep_conversion_interest_in_cash_and_price_both_rights_in_order() {
    let election = date(8);
    let diagnostics = DiagnosticsRequest::default();
    let afv = AfvPdeConfig {
        spot_nodes: 21,
        time_steps: 12,
        smoothing_width: 0.,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let coupled = CoupledClausePdeConfig {
        spot_nodes: 21,
        time_steps_per_year: 32,
        smoothing_width: 1e-10,
        strike_layers: 1,
        soft_call_buckets: 1,
        put_buckets: 1,
        ..Default::default()
    };
    for (spot, call, put, senior_put, repayment, value, cash) in [
        (5., 120., 150., false, None, 120., 120.),
        (5., 105., 107., true, None, 107., 107.),
        (14., 143., 150., false, None, 146., 6.),
        (14., 143., 150., true, None, 150., 150.),
        (14., 143., 150., false, Some(date(9)), 146., 6.),
        // The 50 amortization pays before exercise. The remaining shares
        // are worth 70 and carry three units of interest.
        (14., 143., 150., false, Some(election), 123., 53.),
    ] {
        let mut s = election_contract(election, repayment.map(|d| (d, 0.5)));
        s.issuer_calls
            .push(common::issuer_call(election, election, call, false, None));
        s.holder_puts
            .push(common::holder_put(election, election, put, false, None));
        let mut c = common::resolve_sse_2024(s, date(3));
        if senior_put {
            let mut policy = c.event_book.conflict_policy.clone();
            policy.priority.swap(1, 2);
            c.event_book = ResolvedEventBook::new(c.event_book.events.clone(), policy).unwrap();
        }
        let m = common::flat_market(date(3), vec![1.], 0., Some(0.), spot, 0., None);
        let (ift, _) = price_afv_pde_with_ift_diagnostics(&c, &m, &afv, &diagnostics).unwrap();
        let ct = price_ctmc_cb(
            &c,
            &m,
            &CtmcConfig {
                enable_extended_clauses: true,
                ..Default::default()
            },
            &diagnostics,
        )
        .unwrap();
        let h = price_heston_stochastic_vol_cb(
            &c,
            &m,
            &HestonCbConfig {
                spot_nodes: 21,
                time_steps: 12,
                vol_of_vol_xi: 0.,
                long_run_variance_theta: 1e-14,
                enable_extended_clauses: true,
                ..Default::default()
            },
        )
        .unwrap();
        let y = price_two_factor_cb(
            &c,
            &m,
            &TwoFactorCbConfig {
                spot_nodes: 21,
                time_steps: 12,
                rate_volatility: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let clause = price_coupled_clause_afv_pde(&c, &m, &coupled).unwrap();
        let lm = price_lsmc_cb(
            &c,
            &m,
            &LsmcConfig {
                num_paths: 16,
                steps_per_year: 1,
                basis_degree: 0,
                enable_extended_clauses: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((lm.total_price - value).abs() < 1e-10);
        let delta = if value == cash {
            0.
        } else {
            (value - cash) / spot
        };
        assert!(
            (ift.delta - delta).abs() < 1e-10,
            "{} vs {delta}",
            ift.delta
        );
        for (engine, dirty, floor, tol) in [
            (
                "IFT",
                ift.pde_result.total_price,
                ift.pde_result.bond_floor,
                1e-10,
            ),
            ("CTMC", ct.total_price, ct.bond_floor, 1e-10),
            ("Heston", h.report.total_price, h.report.bond_floor, 2e-4),
            (
                "two-factor",
                y.report.total_price,
                y.report.bond_floor,
                2e-4,
            ),
            ("coupled", clause.total_price, clause.bond_floor, 1e-8),
        ] {
            assert!((dirty - value).abs() < tol, "{engine} {dirty} vs {value}");
            assert!((floor - cash).abs() < tol, "{engine} {floor} vs {cash}");
        }
    }
}

#[test]
fn dilution_preserves_the_share_unit_and_the_inclusive_step_up_limit() {
    let contract = common::resolve_sse_2024(spec(10), date(3));
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 20., 0.2, None);
    let terms = DilutionTerms {
        existing_shares: 200.,
        total_issue_units: 19.,
        treasury_shares: 0.,
        mode: DilutionMode::BlockDilution,
    };
    let price =
        |terms| price_with_ql_step_up_ad_bridge(&contract, &m, Some(&terms), None, false, 8);
    let lowered = |terms| to_ql_step_up_convertible_spec(&contract, &m, Some(&terms), None, false);
    assert_eq!(lowered(terms).unwrap().dilution_ratio, 0.95);
    assert!((price(terms).unwrap().0.parity - 200. / 1.95).abs() < 1e-12);
    assert!(matches!(
        price(DilutionTerms {
            total_issue_units: 19.001,
            ..terms
        }),
        Err(CbPricingError::InvalidRequest(_))
    ));
    assert_eq!(
        lowered(DilutionTerms {
            existing_shares: 1e20,
            total_issue_units: 1.,
            ..terms
        })
        .unwrap()
        .dilution_ratio,
        1e-19
    );
    assert_eq!(
        lowered(DilutionTerms {
            existing_shares: 1e-308,
            ..terms
        }),
        Err(CbPricingError::NonFiniteResult)
    );

    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 10., 0., None);
    let mut s = spec(10);
    s.conversion.window_start = date(10);
    let c = common::resolve_sse_2024(s, date(3));
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    for (mode, f) in [
        (DilutionMode::BlockDilution, 1.),
        (DilutionMode::CompetitiveStrategic, 0.5),
    ] {
        for unit in [1., 2_f64.powi(1021), f64::from_bits(1)] {
            let dilution = DilutionTerms {
                mode,
                existing_shares: 4. * unit,
                total_issue_units: unit,
                treasury_shares: 2. * unit,
            };
            let terms = MandatoryConversionTerms::Percs { cap_price: 8. };
            let config = AfvPdeConfig {
                mandatory_terms: Some(terms),
                dilution: Some(dilution),
                smoothing_width: 0.,
                spot_nodes: 41,
                time_steps: 16,
                ..Default::default()
            };
            let r = price_afv_pde_with_ift_greeks(&c, &m, &config, &diagnostics).unwrap();
            // The cap delivers 80/S shares. After dilution V = 320/(4 + f(80/S - 2)).
            let total = 4. + f * 6.;
            assert!((dilution.effective_ratio_multiplier(8.) - 4. / total).abs() < 1e-15);
            assert!((r.pde_result.total_price - 320. / total).abs() < 1e-11);
            assert!((r.delta - 256. * f / (total * total)).abs() < 1e-11);
        }
    }
}

fn unsupported_bridge(contract: &ResolvedConvertibleBond, m: &ConvertibleMarketSnapshot) {
    for result in [
        to_ql_step_up_convertible_spec(contract, m, None, None, false).map(|_| ()),
        to_ql_afv_convertible_spec(contract, m, None).map(|_| ()),
        price_with_ql_step_up_ad_bridge(contract, m, None, None, false, 8).map(|_| ()),
    ] {
        assert!(
            matches!(result, Err(CbPricingError::UnsupportedClause(_))),
            "{result:?}"
        );
    }
}

#[test]
fn scalar_bridges_cannot_remove_a_dated_default_or_delivery_lag() {
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 5., 0., None);
    for legacy in [false, true] {
        let mut s = spec(10);
        if legacy {
            s.conversion.settlement_lag_days = 1;
        } else {
            s.conversion_settlement.settlement_lag_days = 1;
        }
        unsupported_bridge(&common::resolve_sse_2024(s, date(3)), &m);
    }
    for (day, expected) in [(3, 40.), (4, 50.)] {
        let mut s = spec(10);
        s.default_terms.default_date = Some(date(day));
        let c = common::resolve_sse_2024(s, date(3));
        // A known opening default pays 40. With one day left the owner
        // can instead take ten shares at today's price of five.
        let tf = TfLatticeConfig {
            enable_extended_clauses: true,
            ..Default::default()
        };
        assert_eq!(
            price_tf_lattice(&c, &m, &tf, &Default::default())
                .unwrap()
                .total_price,
            expected
        );
        unsupported_bridge(&c, &m);
    }
}

#[test]
fn scalar_bridges_distinguish_an_unpaid_opening_coupon_from_a_consumed_close() {
    let m = common::flat_market(date(4), vec![1.], 0., Some(0.), 5., 0., None);
    let mut s = spec(10);
    s.coupons.push(CouponPeriod {
        start_date: date(2),
        end_date: date(4),
        payment_date: date(4),
        kind: CouponKind::Fixed { rate: 3.65 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let unpaid = common::resolve_sse_2024(s.clone(), date(4));
    let tf = TfLatticeConfig {
        enable_extended_clauses: true,
        ..Default::default()
    };
    assert_eq!(
        price_tf_lattice(&unpaid, &m, &tf, &Default::default())
            .unwrap()
            .total_price,
        108.
    );
    unsupported_bridge(&unpaid, &m);
    let paid = try_roll_cb_lifecycle(&common::resolve_sse_2024(s, date(3)), 1, None).unwrap();
    assert_eq!(paid.paid_cash, 2.);
    let (price, _) =
        price_with_ql_step_up_ad_bridge(&paid.contract, &m, None, None, false, 8).unwrap();
    assert_eq!(price.total_price, 106.);
    let lowered = to_ql_afv_convertible_spec(&paid.contract, &m, None).unwrap();
    assert_eq!(lowered.coupon_rate, 0.);
}

#[test]
fn scalar_bridges_do_not_grant_an_exchange_at_an_ineligible_call() {
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 14., 0., None);
    for (day, start, last) in [(3, 4, 10), (4, 5, 10), (9, 3, 8)] {
        let mut s = spec(10);
        s.conversion.window_start = date(start);
        s.conversion.window_end = date(last);
        s.holder_puts
            .push(common::holder_put(date(day), date(day), 150., false, None));
        // A put alone is still representable as an undated floor.
        let floor = common::resolve_sse_2024(s.clone(), date(3));
        assert_eq!(
            to_ql_afv_convertible_spec(&floor, &m, None)
                .unwrap()
                .put_price,
            Some(150.)
        );
        s.issuer_calls
            .push(common::issuer_call(date(day), date(day), 90., false, None));
        unsupported_bridge(&common::resolve_sse_2024(s.clone(), date(3)), &m);
        s.conversion.window_start = date(day);
        s.conversion.window_end = date(day);
        let aligned = common::resolve_sse_2024(s, date(3));
        assert!(price_with_ql_step_up_ad_bridge(&aligned, &m, None, None, false, 8).is_ok());
    }
}

#[test]
fn scalar_bridges_distinguish_live_exchange_payments_from_dormant_terms() {
    let m = common::flat_market(date(8), vec![1.], 0., Some(0.), 14., 0., None);
    let check = |s, supported| {
        let c = common::resolve_sse_2024(s, date(8));
        for result in [
            to_ql_step_up_convertible_spec(&c, &m, None, None, false).map(|p| p.conversion_ratio),
            to_ql_afv_convertible_spec(&c, &m, None).map(|p| p.conversion_ratio),
            price_with_ql_step_up_ad_bridge(&c, &m, None, None, false, 8).map(|p| p.0.parity / 14.),
        ] {
            if supported {
                assert_eq!(result.unwrap(), 10.);
            } else {
                assert!(
                    matches!(result, Err(CbPricingError::UnsupportedClause(_))),
                    "{result:?}"
                );
            }
        }
    };
    check(spec(10), true);
    let mut s = spec(10);
    s.make_whole = Some(monday_make_whole(20.));
    check(s.clone(), false);
    s.conversion.window_start = date(9);
    check(s.clone(), true);
    s.conversion.window_start = date(3);
    s.make_whole = Some(monday_make_whole(0.));
    check(s.clone(), true);
    s.make_whole.as_mut().unwrap().effective_date = date(4);
    check(s, true);

    let mut s = spec(10);
    s.conversion.mandatory_conversion_date = Some(date(9));
    check(s, false);
    let mut s = election_contract(date(8), None);
    check(s.clone(), false);
    s.conversion.accrued_interest = false;
    s.conversion_settlement.accrued_interest_on_conversion = true;
    check(s, false);
    // The coupon detaches on Jan 9, so no additional cash is payable then.
    check(election_contract(date(9), None), true);
}

fn conditional_reset(day: u8) -> ResetRule {
    ResetRule {
        effective_date: date(day),
        lower_bound: 1.,
        upper_bound: None,
        reset_price: 5.,
        trigger: Some(TriggerRule {
            threshold: 3.,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::Skip,
            direction: TriggerDirection::AtMost,
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "conditional-reset".into(),
    }
}

#[test]
fn step_up_bridge_keeps_a_weekend_reset_until_its_adjusted_close() {
    let mut s = spec(10);
    s.maturity_redemption_pct = 90.;
    s.resets.push(conditional_reset(6));
    let friday = common::resolve_sse_2024(s.clone(), date(5));
    for day in 6..=9 {
        let c = if day < 8 {
            try_roll_cb_lifecycle(&friday, i32::from(day - 5), None)
                .unwrap()
                .contract
        } else {
            common::resolve_sse_2024(s.clone(), date(day))
        };
        let m = common::flat_market(date(day), vec![1.], 0., Some(0.), 6., 0., None);
        let (p, _) = price_with_ql_step_up_ad_bridge(&c, &m, None, Some(5.), false, 8).unwrap();
        // A reset to spot grants par. With no remaining reset, the
        // 90 cash redemption beats the 60 ordinary conversion package.
        assert_eq!(p.total_price, if day <= 8 { 100. } else { 90. });
    }
}

#[test]
fn scalar_bridges_expired_conversion_leaves_debt_and_no_reset_or_dilution() {
    let mut s = spec(10);
    s.conversion.window_end = date(4);
    s.resets.push(conditional_reset(9));
    let c = common::resolve_sse_2024(s, date(8));
    let m = common::flat_market(date(8), vec![1.], 0., Some(0.), 14., 0., None);
    let dilution = DilutionTerms {
        existing_shares: 100.,
        total_issue_units: 1.,
        treasury_shares: 0.,
        mode: DilutionMode::BlockDilution,
    };
    let step = to_ql_step_up_convertible_spec(&c, &m, Some(&dilution), None, false).unwrap();
    assert_eq!(
        (
            step.conversion_ratio,
            step.dilution_ratio,
            step.reset_trigger_spot
        ),
        (0., 0., None)
    );
    assert_eq!(
        to_ql_afv_convertible_spec(&c, &m, None)
            .unwrap()
            .conversion_ratio,
        0.
    );
    let price = price_with_ql_step_up_ad_bridge(&c, &m, Some(&dilution), None, false, 8)
        .unwrap()
        .0;
    assert_eq!(price.total_price, 106.);
    assert_eq!(price.conversion_probability, 0.);
}

#[test]
fn scalar_bridges_preserve_redemption_cash_and_pay_earned_coupons_on_conversion() {
    for face in [100., 1e-14] {
        let mut s = spec(10);
        s.face_per_unit = face;
        s.conversion.initial_ratio = face / 10.;
        s.maturity_redemption_pct = 110.;
        s.coupons.push(CouponPeriod {
            start_date: date(2),
            end_date: date(10),
            payment_date: date(10),
            kind: CouponKind::Fixed { rate: 3.65 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        });
        for (included, redemption) in [(true, 1.02), (false, 1.10)] {
            s.final_coupon_included_in_redemption = included;
            let c = common::resolve_sse_2024(s.clone(), date(3));
            for (spot, residual) in [(1., redemption), (20., 2.)] {
                let m = common::flat_market(date(3), vec![1.], 0., Some(0.), spot, 0., None);
                let a = to_ql_afv_convertible_spec(&c, &m, None).unwrap();
                assert!((a.face_value / face - redemption).abs() < 1e-14);
                assert!((a.bond_recovery_rate * redemption - 0.4).abs() < 1e-14);
                let value = ql_fixed_income::price_convertible_bond_afv_pde(&a, 21, 16);
                assert!((value.total_price / face - residual - 0.08).abs() < 1e-8);
                for gs in [true, false] {
                    let (step, risk) =
                        price_with_ql_step_up_ad_bridge(&c, &m, None, None, gs, 8).unwrap();
                    assert!((step.total_price / face - residual - 0.08).abs() < 1e-12);
                    let converted = spot == 20.;
                    let debt = if converted { 0.08 } else { redemption + 0.08 };
                    assert!((step.bond_floor / face - debt).abs() < 1e-12);
                    assert_eq!(step.conversion_probability, f64::from(converted));
                    assert!((risk[0] / face - f64::from(converted) / 10.).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn scalar_bridges_anchor_local_risk_at_spot_and_charge_loss_once() {
    let c = common::resolve_sse_2024(spec(10), date(3));
    let mut m = common::flat_market(date(3), vec![1.], 0., Some(0.02), 10., 0.2, None);
    let j = JdcevParams {
        reference_spot: 20.,
        cev_exponent: -0.5,
        hazard_equity_elasticity: -1.,
        ..Default::default()
    };
    let afv = to_ql_afv_convertible_spec(&c, &m, Some(&j)).unwrap();
    assert_eq!(afv.vol, 0.2 * 2_f64.sqrt());
    for x in [-0.5_f64, 0., 0.5] {
        let h = afv.base_hazard_rate * (-afv.hazard_equity_elasticity * x).exp();
        assert!((h - j.local_hazard(10. * x.exp(), 0.02)).abs() < 1e-15);
    }
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.;
    for recovery in [0., 0.4, 1. - 1e-8, 1.] {
        m.credit_recovery = Some(recovery);
        let (p, _) = price_with_ql_step_up_ad_bridge(&c, &m, None, None, true, 1).unwrap();
        let pv = 106. * (-0.02_f64 * (1. - recovery) * 7. / 365.).exp();
        assert!((p.total_price - pv).abs() < 1e-11);
    }
}

#[test]
fn scalar_exercise_reconciles_both_orders_without_promoting_a_conditional_put() {
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 5., 0., None);
    let mut s = spec(10);
    s.issuer_calls
        .push(common::issuer_call(date(3), date(10), 120., false, None));
    s.holder_puts
        .push(common::holder_put(date(3), date(10), 150., false, None));
    let mut contract = common::resolve_sse_2024(s.clone(), date(3));
    for expected in [120., 150.] {
        let (price, _) =
            price_with_ql_step_up_ad_bridge(&contract, &m, None, None, false, 2).unwrap();
        assert_eq!(price.total_price, expected);
        let terms = to_ql_afv_convertible_spec(&contract, &m, None).unwrap();
        let p = ql_fixed_income::price_convertible_bond_afv_pde(&terms, 21, 16);
        assert!((p.total_price - expected).abs() < 0.001, "{p:?}");
        contract.event_book.conflict_policy.priority.swap(1, 2);
    }
    s.holder_puts[0].trigger = Some(TriggerRule {
        threshold: 0.5,
        direction: TriggerDirection::AtMost,
        ..Default::default()
    });
    s.issuer_calls[0].trigger = Some(TriggerRule {
        threshold: 0.5,
        direction: TriggerDirection::Greater,
        ..Default::default()
    });
    let contract = common::resolve_sse_2024(s, date(3));
    let (price, _) = price_with_ql_step_up_ad_bridge(&contract, &m, None, None, false, 2).unwrap();
    assert_eq!(price.total_price, 150.);
    assert!(matches!(
        to_ql_afv_convertible_spec(&contract, &m, None),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn scalar_exercise_uses_resolved_amounts_and_preserves_input_order() {
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 5., 0., None);
    let mut s = spec(10);
    s.coupons.push(CouponPeriod {
        start_date: date(2),
        end_date: date(10),
        payment_date: date(10),
        kind: CouponKind::Fixed { rate: 3.65 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    for (day, strike) in [(8, 120.), (5, 130.)] {
        s.holder_puts
            .push(common::holder_put(date(day), date(day), strike, true, None));
    }
    let c = common::resolve_sse_2024(s, date(3));
    assert_eq!(
        to_ql_step_up_convertible_spec(&c, &m, None, None, false)
            .unwrap()
            .put_price,
        Some(126.)
    );
    assert_eq!(
        to_ql_afv_convertible_spec(&c, &m, None).unwrap().put_price,
        Some(126.)
    );
}

#[test]
fn conditional_senior_put_requires_explicit_priority_in_step_up_pricing() {
    let mut s = spec(10);
    s.issuer_calls
        .push(common::issuer_call(date(3), date(10), 90., false, None));
    s.holder_puts.push(common::holder_put(
        date(3),
        date(10),
        150.,
        false,
        Some(TriggerRule {
            threshold: 0.6,
            direction: TriggerDirection::Less,
            ..Default::default()
        }),
    ));
    let mut c = common::resolve_sse_2024(s, date(3));
    c.event_book.conflict_policy.priority.swap(1, 2);
    for (spot, price) in [(5., 150.), (6., 90.)] {
        let m = common::flat_market(date(3), vec![1.], 0., Some(0.), spot, 0., None);
        assert!(matches!(
            to_ql_step_up_convertible_spec(&c, &m, None, None, false),
            Err(CbPricingError::UnsupportedClause(_))
        ));
        let (p, _) = price_with_ql_step_up_ad_bridge(&c, &m, None, None, false, 2).unwrap();
        assert_eq!(
            (p.total_price, p.bond_floor, p.conversion_probability),
            (price, price, 0.)
        );
    }
}

#[test]
fn put_notice_belongs_to_the_resolved_event_even_when_windows_overlap() {
    let m = common::flat_market(date(3), vec![1.], 0.08, Some(0.), 5., 0., None);
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let mc = LsmcConfig {
        num_paths: 16,
        steps_per_year: 1,
        basis_degree: 0,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let mut s = spec(12);
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: date(4),
            fraction: 1.,
            source_id: "final".into(),
        });
    // The first window would settle after the entire balance has been paid.
    let mut delayed = common::holder_put(date(3), date(3), 115., false, None);
    delayed.notice_days = 2;
    s.holder_puts = vec![
        delayed,
        common::holder_put(date(3), date(3), 150., false, None),
    ];
    for _ in 0..2 {
        let c = common::resolve_sse_2024(s.clone(), date(3));
        assert_eq!(c.exercise_schedules.len(), 1);
        assert_eq!(c.exercise_schedules[0].notice_days, 0);
        let tf = price_tf_lattice(
            &c,
            &m,
            &TfLatticeConfig {
                enable_extended_clauses: true,
                ..Default::default()
            },
            &diagnostics,
        )
        .unwrap();
        let afv = price_afv_pde_with_ift_greeks(
            &c,
            &m,
            &AfvPdeConfig {
                spot_nodes: 21,
                time_steps: 12,
                smoothing_width: 0.,
                enable_extended_clauses: true,
                ..Default::default()
            },
            &diagnostics,
        )
        .unwrap();
        let coupled = price_coupled_clause_afv_pde(
            &c,
            &m,
            &CoupledClausePdeConfig {
                spot_nodes: 21,
                time_steps_per_year: 32,
                smoothing_width: 1e-10,
                strike_layers: 1,
                soft_call_buckets: 1,
                put_buckets: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let lm = price_lsmc_cb(&c, &m, &mc).unwrap();
        assert_eq!(tf.total_price, 150.);
        assert_eq!(afv.pde_result.total_price, 150.);
        assert_eq!(lm.total_price, 150.);
        assert!((coupled.total_price - 150.).abs() < 1e-9);
        let mut missing = c;
        missing.spec.spec.holder_puts.clear();
        assert!(matches!(
            price_lsmc_cb(&missing, &m, &mc),
            Err(CbPricingError::InvalidRequest(_))
        ));
        s.holder_puts.reverse();
    }
}

#[test]
fn inactive_call_and_put_cannot_borrow_a_trigger_on_live_or_replayed_paths() {
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 5., 0., None);
    let cfg = LsmcConfig {
        num_paths: 16,
        steps_per_year: 1,
        basis_degree: 0,
        enable_extended_clauses: true,
        ..Default::default()
    };
    // At spot 5, only the clause settling after full repayment qualifies.
    let yes = Some(TriggerRule {
        threshold: 1.,
        direction: TriggerDirection::Less,
        ..Default::default()
    });
    let no = Some(TriggerRule {
        threshold: 0.1,
        direction: TriggerDirection::Less,
        ..Default::default()
    });
    let x = date(4);
    for issuer in [true, false] {
        let mut s = spec(12);
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: date(5),
                fraction: 1.,
                source_id: "final".into(),
            });
        if issuer {
            let mut other = common::issuer_call(x, x, 80., false, yes);
            other.notice_days = 2;
            s.issuer_calls = vec![other, common::issuer_call(x, x, 70., false, no)];
        } else {
            let mut other = common::holder_put(x, x, 115., false, yes);
            other.notice_days = 2;
            s.holder_puts = vec![other, common::holder_put(x, x, 150., false, no)];
        }
        for _ in 0..2 {
            let c = common::resolve_sse_2024(s.clone(), date(3));
            assert_eq!(c.exercise_schedules.len(), 1);
            let r = evaluate_lsmc_primal_dual_bounds(&c, &m, &cfg).unwrap();
            assert_eq!((r.primal_lower_bound, r.dual_upper_bound), (100., 100.));
            s.issuer_calls.reverse();
            s.holder_puts.reverse();
        }
    }
}

#[test]
fn mandatory_award_dilutes_todays_election_but_not_a_later_exchange() {
    let diluted = DilutionTerms {
        existing_shares: 5.,
        total_issue_units: 1.,
        treasury_shares: 12.,
        mode: DilutionMode::BlockDilution,
    };
    // At today's exchange the holder must take all 30 shares. Only
    // 18 new shares are issued. At a later exchange the 10 ordinary
    // shares can all come from treasury.
    let now = 30. * 30. * 5. / 23.;
    for (notice, last, expected) in [(0, 3, now), (1, 3, now), (1, 4, 300.)] {
        let mut s = spec(10);
        s.conversion.window_end = date(last);
        let mut award = monday_make_whole(20.);
        award.effective_date = date(3);
        award.knots[0].remaining_years = 7. / 365.;
        s.make_whole = Some(award);
        let mut call = common::issuer_call(date(3), date(3), 120., false, None);
        call.notice_days = notice;
        s.issuer_calls.push(call);
        s.holder_puts
            .push(common::holder_put(date(3), date(3), 500., false, None));
        let c = common::resolve_sse_2024(s.clone(), date(3));
        let claim = resolve_conversion_delivery(&c, date(3), 1., 30., &policy()).unwrap();
        assert_eq!((claim.shares, claim.fixed_cash), (30., 0.));
        let (quotes, risk) = fixed_notice_prices_with_dilution(s, 30., 0., Some(diluted));
        for value in quotes {
            assert!(
                (value - expected).abs() < 1e-8,
                "{notice} {last} {quotes:?}"
            );
        }
        assert!(matches!(risk, Err(CbPricingError::UnsupportedClause(_))));
    }
}

#[test]
fn the_notice_exchange_pays_interest_earned_at_that_close_once() {
    // At the Jan 3 announcement only one unit has accrued. The Jan 8 close
    // earns six on the locked face. A Jan 9 installment cannot reduce it.
    for (days, award, repayment) in [
        (3, 0., None),
        (4, 20., None),
        (4, 20., Some((date(9), 0.5))),
        (4, 0., Some((date(5), 0.5))),
    ] {
        let mut s = election_contract(date(3), repayment);
        s.conversion.window_end = date(8);
        s.conversion.accrued_interest = days == 3 || award > 0.;
        s.conversion_settlement.accrued_interest_on_conversion = days == 4;
        if award > 0. {
            s.make_whole = Some(monday_make_whole(award));
        }
        let shares = 10. + award;
        let rate = 0.07_f64;
        let t = 3. / 252.;
        let pay = f64::from(days) / 252.;
        let df = (-rate * t).exp();
        let k = 120. * (-rate * pay).exp();
        let spot = (k - 6. * df) / shares;
        // The prepaid shares equal the discounted exchange strike.
        let width = 0.25 * t.sqrt();
        let delta = ql_math::norm_cdf(width * 0.5);
        let expected = k + spot * shares * (2. * delta - 1.);
        let (quotes, risk) = opening_notice_prices(s, spot, days, rate);
        for value in quotes {
            assert!(
                (value - expected).abs() < 2e-9,
                "{days} {award} {quotes:?} vs {expected}"
            );
        }
        assert!((risk.pathwise_delta - shares * delta).abs() < 1e-10);
        let rho = -pay * k + (pay * k - t * 6. * df) * (1. - delta);
        assert!((risk.pathwise_rho - rho).abs() < 2e-10, "{risk:?}");
    }
}

#[test]
fn fixed_notice_distinguishes_payment_cash_from_the_optional_equity() {
    let rate = 0.04_f64;
    let hazard = 0.11_f64;
    let disc = |n: f64| (-(rate + hazard) * n / 252.).exp();
    for (last, recovery) in [
        (4, Some(0.)),
        (4, Some(0.01)),
        (4, Some(0.02)),
        (8, None),
        (9, None),
    ] {
        let mut s = election_contract(date(3), None);
        s.conversion.window_end = date(last);
        let mut call = common::issuer_call(date(3), date(3), 120., false, None);
        call.notice_days = 4;
        s.issuer_calls.push(call);
        s.holder_puts
            .push(common::holder_put(date(3), date(3), 210., false, None));
        if let Some(recovery) = recovery {
            s.default_terms.default_date = Some(date(5));
            s.default_terms.recovery_rate = recovery;
            // The Jan 5 recovery straddles the two units of interest
            // earned on voluntary conversion at the Jan 4 deadline.
        }
        let c = common::resolve_sse_2024(s, date(3));
        let m = common::flat_market(date(3), vec![1.], rate, Some(hazard), 4., 0., None);
        let d = DiagnosticsRequest {
            include_convergence: false,
            include_probabilities: true,
            ..Default::default()
        };
        let tf = TfLatticeConfig {
            enable_extended_clauses: true,
            ..Default::default()
        };
        let (value, cash) = if recovery.is_some() {
            (40. + 2. * disc(1.), 2. * disc(1.))
        } else {
            (120. * disc(4.), 120. * disc(4.))
        };
        let report = price_tf_lattice(&c, &m, &tf, &d).unwrap();
        assert!(
            (report.total_price - value).abs() < 1e-10,
            "{last} {recovery:?} {} vs {value}",
            report.total_price
        );
        assert!((report.bond_floor - cash).abs() < 1e-10);
        assert_eq!(report.issuer_call_probability, 1.);
        assert_eq!(report.conversion_probability, 0.);
        let delivery = resolve_conversion_delivery(&c, date(last), 1., 4., &policy()).unwrap();
        let earned = if last == 9 { 0. } else { f64::from(last - 2) };
        assert!((delivery.fixed_cash - earned).abs() < 1e-14);
        let rolled = try_roll_cb_lifecycle(&c, i32::from(last - 3), None)
            .unwrap()
            .contract;
        let replay = resolve_conversion_delivery(&rolled, date(last), 1., 4., &policy()).unwrap();
        assert_eq!(delivery, replay);
    }
}

#[test]
fn notice_stock_and_both_cash_alternatives_use_their_own_discount_factors() {
    let rate = 0.04_f64;
    let hazard = 0.11_f64;
    let borrow = 0.03_f64;
    let t = 3. / 252.;
    let redemption = 120. * (-(rate + hazard) * 4. / 252.).exp();
    let interest = 6. * (-(rate + hazard) * t).exp();
    let strike = redemption - interest;
    let prepaid = (-borrow * t).exp();
    let spot = strike / (10. * prepaid);
    let mut s = election_contract(date(3), None);
    s.conversion.window_end = date(8);
    let mut call = common::issuer_call(date(3), date(3), 120., false, None);
    call.notice_days = 4;
    s.issuer_calls.push(call);
    s.holder_puts
        .push(common::holder_put(date(3), date(3), 210., false, None));
    let c = common::resolve_sse_2024(s, date(3));
    let m = common::flat_market(
        date(3),
        vec![1.],
        rate,
        Some(hazard),
        spot,
        0.25,
        Some((1., borrow)),
    );
    let d = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let tf = TfLatticeConfig {
        enable_extended_clauses: true,
        ..Default::default()
    };
    let report = price_tf_lattice(&c, &m, &tf, &d).unwrap();
    // At the forward strike the put digital is Phi(width/2), and
    // stock conditional on exercising has the same truncated weight.
    let q = ql_math::norm_cdf(0.125 * t.sqrt());
    assert!(
        (report.bond_floor - (interest + strike * q)).abs() < 1e-10,
        "{report:?}"
    );
    assert!((report.equity_value - strike * q).abs() < 1e-10);
    let mc = LsmcConfig {
        enable_extended_clauses: true,
        num_paths: 16,
        basis_degree: 0,
        steps_per_year: 1,
        ..Default::default()
    };
    let risk = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &mc, &d).unwrap();
    assert!((risk.base_price - report.total_price).abs() < 1e-10);
    let duration = t * interest * (1. - q) + 4. / 252. * redemption * q;
    assert!((risk.pathwise_delta - 10. * prepaid * q).abs() < 1e-10);
    assert!((risk.pathwise_rho + duration).abs() < 1e-10);
    assert!((risk.lr_cs01 + 1e-4 * duration).abs() < 1e-13);
}

#[test]
fn notice_uses_the_award_on_the_last_eligible_exchange_close() {
    let cdf = |sessions: f64| ql_math::norm_cdf(0.125 * (sessions / 252.).sqrt());
    // Saturday's award rolls to Monday, the third session after Jan 3.
    // Payment can be Monday or Tuesday. The exchange closes on Monday.
    for days in [3, 4] {
        let mut s = spec(10);
        s.conversion.window_end = date(8);
        s.make_whole = Some(monday_make_whole(20.));
        let (quotes, risk) = opening_notice_prices(s.clone(), 4., days, 0.);
        for value in quotes {
            assert!((value - 240. * cdf(3.)).abs() < 1e-8, "{days} {quotes:?}");
        }
        assert!((risk.pathwise_delta - 30. * cdf(3.)).abs() < 1e-9);

        let mut call = common::issuer_call(date(3), date(3), 120., false, None);
        call.notice_days = days;
        s.issuer_calls.push(call);
        s.holder_puts
            .push(common::holder_put(date(3), date(3), 210., false, None));
        let dilution = DilutionTerms {
            existing_shares: 100.,
            total_issue_units: 1.,
            treasury_shares: 0.,
            mode: DilutionMode::BlockDilution,
        };
        // The entire block of 30 shares is issued at the last election.
        // The diluted amount at S=5.20 equals the same 120 strike.
        let (quotes, _) = fixed_notice_prices_with_dilution(s, 5.2, 0., Some(dilution));
        for value in quotes {
            assert!((value - 240. * cdf(3.)).abs() < 1e-8, "{days} {quotes:?}");
        }
    }

    // Friday default makes Thursday the last election. An award effective
    // on Friday itself cannot be collected.
    for (award, shares) in [(4, 30.), (5, 10.)] {
        let mut s = spec(10);
        s.default_terms.default_date = Some(date(5));
        let mut rule = monday_make_whole(20.);
        rule.effective_date = date(award);
        rule.knots[0].remaining_years = f64::from(10 - award) / 365.;
        s.make_whole = Some(rule);
        let (quotes, _) = opening_notice_prices(s, 40. / shares, 2, 0.);
        for value in quotes {
            assert!((value - 80. * cdf(1.)).abs() < 1e-8, "{award} {quotes:?}");
        }
    }
    // A worthless cash claim still admits Thursday's exchange before default.
    let mut s = spec(10);
    s.default_terms.default_date = Some(date(5));
    s.default_terms.recovery_rate = 0.;
    let mut rule = monday_make_whole(20.);
    rule.effective_date = date(4);
    rule.knots[0].remaining_years = 6. / 365.;
    s.make_whole = Some(rule);
    let (quotes, risk) = opening_notice_prices(s, 4., 2, 0.);
    for value in quotes {
        assert!((value - 120.).abs() < 1e-8, "{quotes:?}");
    }
    assert!((risk.pathwise_delta - 30.).abs() < 1e-9);
}

#[test]
fn notice_rejects_an_extra_live_election_between_announcement_and_deadline() {
    let mut s = spec(10);
    s.make_whole = Some(monday_make_whole(20.));
    let mut call = common::issuer_call(date(3), date(3), 120., false, None);
    call.notice_days = 4;
    s.issuer_calls.push(call);
    let c = common::resolve_sse_2024(s.clone(), date(3));
    let m = common::flat_market(date(3), vec![1.], 0., Some(0.), 4., 0.25, None);
    let d = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let tf = TfLatticeConfig {
        enable_extended_clauses: true,
        ..Default::default()
    };
    let willow = WillowTreeConfig {
        enable_extended_clauses: true,
        ..Default::default()
    };
    let afv = AfvPdeConfig {
        enable_extended_clauses: true,
        spot_nodes: 21,
        time_steps: 12,
        ..Default::default()
    };
    let mc = LsmcConfig {
        enable_extended_clauses: true,
        num_paths: 16,
        basis_degree: 0,
        steps_per_year: 1,
        ..Default::default()
    };
    for result in [
        price_tf_lattice(&c, &m, &tf, &d).map(|p| p.total_price),
        price_willow_tree_cb(&c, &m, &willow, &d).map(|p| p.total_price),
        price_afv_pde(&c, &m, &afv, &d).map(|p| p.total_price),
        price_afv_pde_with_ift_greeks(&c, &m, &afv, &d).map(|p| p.pde_result.total_price),
        price_lsmc_cb(&c, &m, &mc).map(|p| p.total_price),
    ] {
        assert!(
            matches!(result, Err(CbPricingError::UnsupportedClause(_))),
            "{result:?}"
        );
    }
    // The historical call is no longer live after a forward roll. The
    // award itself remains available for an exchange next Monday.
    let rolled = try_roll_cb_lifecycle(&c, 1, None).unwrap().contract;
    let later = common::flat_market(date(4), vec![1.], 0., Some(0.), 4., 0., None);
    for value in [
        price_tf_lattice(&rolled, &later, &tf, &d)
            .unwrap()
            .total_price,
        price_lsmc_cb(&rolled, &later, &mc).unwrap().total_price,
    ] {
        assert!((value - 120.).abs() < 1e-8, "{value}");
    }
    let mut inactive = s.clone();
    inactive.issuer_calls[0].trigger = Some(TriggerRule {
        threshold: 1e6,
        required_days: 1,
        window_days: 1,
        missing_policy: MissingObservationPolicy::Skip,
        direction: TriggerDirection::AtLeast,
    });
    let inactive = common::resolve_sse_2024(inactive, date(3));
    assert!(price_lsmc_cb(&inactive, &m, &mc).is_ok());
    // A one-session future announcement window cannot satisfy a
    // two-close trigger. A single qualifying observation would suffice
    // for the otherwise identical one-close call.
    for required_days in [1, 2] {
        let mut future = s.clone();
        let call = &mut future.issuer_calls[0];
        call.start_date = date(5);
        call.end_date = date(5);
        call.notice_days = 3;
        call.trigger = Some(TriggerRule {
            threshold: 1.,
            required_days,
            window_days: 2,
            missing_policy: MissingObservationPolicy::Skip,
            direction: TriggerDirection::AtLeast,
        });
        let future = common::resolve_sse_2024(future, date(3));
        let market = common::flat_market(date(3), vec![1.], 0., Some(0.), 14., 0., None);
        let result = price_lsmc_cb(&future, &market, &mc);
        if required_days == 1 {
            assert!(matches!(result, Err(CbPricingError::UnsupportedClause(_))));
        } else {
            assert_eq!(result.unwrap().total_price, 420.);
        }
    }
    // A scheduled default preempts a call announced at or after its close.
    for day in [3, 4] {
        let mut preempted = s.clone();
        preempted.default_terms.default_date = Some(date(3));
        preempted.issuer_calls[0].start_date = date(day);
        preempted.issuer_calls[0].end_date = date(day);
        preempted.issuer_calls[0].notice_days = 7 - u32::from(day);
        let closed = common::resolve_sse_2024(preempted, date(3));
        assert_eq!(
            price_tf_lattice(&closed, &m, &tf, &d).unwrap().total_price,
            40.
        );
        assert_eq!(price_lsmc_cb(&closed, &m, &mc).unwrap().total_price, 40.);
    }
    s.conversion.suspension_windows.push(ConversionSuspension {
        start_date: date(8),
        end_date: date(8),
    });
    s.holder_puts
        .push(common::holder_put(date(3), date(3), 210., false, None));
    let (quotes, _) = fixed_notice_prices(s, 12., 0.);
    let expected = 240. * ql_math::norm_cdf(0.125 * (4. / 252_f64).sqrt());
    for value in quotes {
        assert!((value - expected).abs() < 1e-8, "{quotes:?}");
    }
}

#[test]
fn today_only_make_whole_cannot_be_exercised_again_at_the_notice_deadline() {
    // At today's offer the additional two shares have immediate value.
    // Tomorrow the original ten shares are far out of the money.
    let mut s = spec(10);
    s.make_whole = Some(MakeWholeRule {
        effective_date: date(3),
        knots: vec![MakeWholeKnot {
            remaining_years: 7. / 365.,
            additional_ratio: 2.,
        }],
        interpolation: InterpolationPolicy::Linear,
        extrapolation: ExtrapolationPolicy::Reject,
        ratio_cap: None,
        source_id: "one-close".to_owned(),
    });
    let (quotes, _) = opening_notice_prices(s, 10., 1, 0.0);
    for v in quotes {
        assert!((v - 120.).abs() < 1e-10, "{quotes:?}");
    }
}

#[test]
fn notice_stops_at_contractual_default_and_recovers_the_outstanding_claim() {
    // A senior call at 120 caps a put at 210. A default through the final
    // exchange close recovers principal, then the irrevocable cash quote.
    for (last, default, expected, sessions) in [
        (4, 3, 40., 0.),
        (4, 4, 40., 1.),
        (4, 5, 48., 2.),
        (5, 5, 40., 2.),
        (4, 8, 120., 2.),
    ] {
        let mut s = spec(10);
        s.default_terms.default_date = Some(date(default));
        s.conversion.window_end = date(last);
        let (quotes, risk) = opening_notice_prices(s, 1., 2, 0.);
        for value in quotes {
            assert!(
                (value - expected).abs() < 1e-9,
                "{last} {default} {quotes:?}"
            );
        }
        assert!((risk.pathwise_rho + expected * sessions / 252.).abs() < 1e-10);
    }

    // The clean put fixes the full dirty claim (150 + 3) on announcement.
    let mut s = election_contract(date(8), None);
    let mut put = common::holder_put(date(3), date(3), 150., true, None);
    put.notice_days = 2;
    s.holder_puts.push(put);
    s.default_terms.default_date = Some(date(4));
    let (quotes, risk) = fixed_notice_prices(s, 1., 0.);
    for value in quotes {
        assert!((value - 61.2).abs() < 1e-9, "{quotes:?}");
    }
    assert!((risk.pathwise_rho + 61.2 / 252.).abs() < 1e-10);
}

#[test]
fn notice_stops_exchange_strictly_before_default() {
    for suspended in [false, true] {
        let mut s = spec(10);
        s.default_terms.default_date = Some(date(5));
        if suspended {
            s.conversion.suspension_windows.push(ConversionSuspension {
                start_date: date(4),
                end_date: date(4),
            });
        }
        let (quotes, _) = opening_notice_prices(s, 4., 2, 0.);
        // The exchange of ten shares for 40 is at the money. Jan 4 is the
        // only remaining exchange date before the Jan 5 default.
        let t = if suspended { 0. } else { 1. / 252_f64 };
        let expected = 80. * ql_math::norm_cdf(0.25 * t.sqrt() / 2.);
        for value in quotes {
            assert!((value - expected).abs() < 1e-9, "{suspended} {quotes:?}");
        }
    }
}

#[test]
fn call_cash_waits_for_notice_even_if_conversion_expires_first() {
    // End the conversion right at the announcement, one session later,
    // or at cash payment. The offer itself always lasts two sessions.
    let rate = 0.07;
    let vol = 0.25;
    let discount = (-rate * 2.0_f64 / 252.).exp();
    for live in 0..=2 {
        let mut s = spec(10);
        s.conversion.window_end = date(3 + live);
        let spot = 12. * discount;
        let v = vol * (f64::from(live) / 252.).sqrt();
        // Prepaid stock and discounted strike are both 120 times the discount.
        let expected = 120. * discount * 2. * ql_math::norm_cdf(v / 2.);
        let (quotes, risk) = opening_notice_prices(s, spot, 2, rate);
        if live > 0 {
            let time = f64::from(live) / 252.;
            let cash = 120. * discount;
            let density = (-v * v / 8.).exp() / std::f64::consts::TAU.sqrt();
            let exercise = ql_math::norm_cdf(-v / 2.);
            for (got, want) in [
                (risk.pathwise_delta, 10. * (1. - exercise)),
                (risk.lr_gamma, 10. * density / (spot * v)),
                (risk.pathwise_lr_vega, cash * density * time.sqrt()),
                (risk.pathwise_rho, -2. / 252. * cash * (1. - exercise)),
                (
                    risk.lr_cs01,
                    -1e-4 * cash * (2. / 252. - (2. / 252. - time) * exercise),
                ),
            ] {
                assert!((got - want).abs() < 1e-10, "{live} {got} vs {want}");
            }
        }
        for actual in quotes {
            assert!(
                (actual - expected).abs() < 1e-9,
                "{live} {quotes:?} {expected}"
            );
        }
    }
}

fn opening_notice_prices(
    mut s: ConvertibleBondSpec,
    spot: f64,
    days: u32,
    rate: f64,
) -> ([f64; 6], LsmcGreeksReport) {
    let now = date(3);
    let mut call = common::issuer_call(now, now, 120., false, None);
    call.notice_days = days;
    s.issuer_calls.push(call);
    s.holder_puts
        .push(common::holder_put(now, now, 210., false, None));
    fixed_notice_prices(s, spot, rate)
}

fn fixed_notice_prices(
    s: ConvertibleBondSpec,
    spot: f64,
    rate: f64,
) -> ([f64; 6], LsmcGreeksReport) {
    let (prices, risk) = fixed_notice_prices_with_dilution(s, spot, rate, None);
    let risk = risk.unwrap();
    assert!((risk.base_price - prices[5]).abs() < 1e-10);
    (prices, risk)
}

fn fixed_notice_prices_with_dilution(
    s: ConvertibleBondSpec,
    spot: f64,
    rate: f64,
    dilution: Option<DilutionTerms>,
) -> ([f64; 6], Result<LsmcGreeksReport, CbPricingError>) {
    let now = date(3);
    let c = common::resolve_sse_2024(s, now);
    let m = common::flat_market(now, vec![1.], rate, Some(0.), spot, 0.25, None);
    let d = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let pde = AfvPdeConfig {
        dilution,
        spot_nodes: 41,
        time_steps: 20,
        smoothing_width: 0.,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let mc = LsmcConfig {
        dilution,
        num_paths: 16,
        steps_per_year: 1,
        basis_degree: 0,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let tf = TfLatticeConfig {
        dilution,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let willow = WillowTreeConfig {
        dilution,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let ctmc = CtmcConfig {
        dilution,
        state_count: 21,
        time_steps: 12,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let risk = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &mc, &d);
    let quotes = [
        price_tf_lattice(&c, &m, &tf, &d).unwrap().total_price,
        price_willow_tree_cb(&c, &m, &willow, &d)
            .unwrap()
            .total_price,
        price_afv_pde(&c, &m, &pde, &d).unwrap().total_price,
        price_afv_pde_with_ift_greeks(&c, &m, &pde, &d)
            .unwrap()
            .pde_result
            .total_price,
        price_ctmc_cb(&c, &m, &ctmc, &d).unwrap().total_price,
        price_lsmc_cb(&c, &m, &mc).unwrap().total_price,
    ];
    (quotes, risk)
}
