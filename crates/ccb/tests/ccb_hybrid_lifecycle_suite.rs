mod common;
use ccb::*;
use common::{dynamics_resolve as resolve, dynamics_spec as spec, dynamics_valuation as date};
use ql_curves::DiscountCurve;
fn stock(days: i32) -> ResolvedConvertibleBond {
    let mut s = spec(days);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    resolve(s)
}
fn rolled(days: i32, early: bool) -> ResolvedConvertibleBond {
    let mut s = spec(if early { 12 } else { 2 });
    if early {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: date().add_days(1),
                fraction: 1.,
                source_id: "done".into(),
            });
    }
    try_roll_cb_lifecycle(&resolve(s), days, Some(90.))
        .unwrap()
        .contract
}
fn flat(c: &ResolvedConvertibleBond, spot: f64, vol: f64) -> ConvertibleMarketSnapshot {
    common::flat_market(
        c.valuation_date,
        vec![0.25, 1.],
        0.,
        None,
        spot,
        vol,
        Some((1., 0.)),
    )
}
fn curve(c: &ResolvedConvertibleBond) -> DiscountCurve<f64> {
    DiscountCurve::new(c.valuation_date, vec![1.], vec![1.])
}
fn cross(c: &ResolvedConvertibleBond) -> CrossCurrencyCcbConfig {
    CrossCurrencyCcbConfig {
        foreign_discount_curve: curve(c),
        fx_spot_dom_per_for: 1.,
        fx_volatility: 0.,
        equity_fx_correlation: 0.,
        conversion_mode: CrossCurrencyConversionMode::FixedConversionFxPhysicalDelivery {
            conversion_fx: 1.,
        },
        steps_per_year: 12,
        max_steps: 100,
        max_nodes: 100000,
        max_legal_states: 10,
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        diagnostics: DiagnosticsRequest::default(),
    }
}
fn ah(c: &ResolvedConvertibleBond) -> AhDualListedCcbConfig {
    AhDualListedCcbConfig {
        h_spot: 150.,
        h_volatility: 0.,
        h_carry_curve: CurveSnapshot {
            times: vec![0.],
            values: vec![0.],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        hkd_discount_curve: curve(c),
        fx_spot_cny_per_hkd: 1.,
        fx_volatility: 0.,
        correlations: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        h_conversion_ratio_multiplier: 1.,
        rights: AhConversionRights::DualConversionRights,
        steps_per_year: 12,
        max_steps: 100,
        max_nodes: 100000,
        max_legal_states: 10,
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        diagnostics: DiagnosticsRequest::default(),
        a_hedge_shares: 0.,
        a_sellable_shares: 0.,
        a_locked_shares: 5.,
        h_min_shares: -10.,
        h_max_shares: 10.,
        h_locate_capacity_shares: 10.,
    }
}
fn policy() -> ConversionDeliveryPolicy {
    ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::FromElection,
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.35),
        adjust_elected_shares_for_corporate_actions: true,
    }
}
fn schedule(which: Option<Date>) -> ResolvedHybridDeliverySchedule {
    ResolvedHybridDeliverySchedule {
        route: StockConnectRoute::Local,
        dates: which
            .into_iter()
            .map(|t| ResolvedDeliveryDates {
                election_date: t,
                share_delivery_date: t,
                first_sellable_date: t,
                cash_settlement_date: t,
            })
            .collect(),
    }
}
fn with_configs(
    c: &ResolvedConvertibleBond,
    when: Option<Date>,
    run: impl FnOnce(CrossCurrencyDeliveryConfig<'_>, AhDeliveryConfig<'_>, AhRawAfxDeliveryConfig<'_>),
) {
    let a = ah(c);
    let foreign = curve(c);
    let schedule = schedule(when);
    let policy = policy();
    let terms = [ResolvedHConversionTerms {
        effective_date: c.valuation_date,
        shares_per_unit: 1.,
        fixed_domestic_cash_per_unit: 0.,
    }];
    let n2 = HybridDeliveryPideConfig {
        primary_nodes: 5,
        secondary_nodes: 5,
        time_steps: 8,
        ..Default::default()
    };
    let n3 = AhRawAfxNumerics {
        nodes: [3; 3],
        time_steps_per_year: 8,
        ..Default::default()
    };
    let x = CrossCurrencyDeliveryConfig {
        foreign_discount_curve: &foreign,
        fx_spot_dom_per_for: 1.,
        fx_volatility: 0.,
        equity_fx_correlation: 0.,
        conversion_fx_dom_per_for: 1.,
        fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        schedule: &schedule,
        spreads: DeliverySpreads::default(),
        numerics: &n2,
    };
    let h = AhDeliveryConfig {
        h_spot_hkd: a.h_spot,
        h_volatility: 0.,
        h_carry_curve: &a.h_carry_curve,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.,
        fx_volatility: 0.,
        correlations: a.correlations,
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.,
        numerics: &n2,
    };
    let raw = AhRawAfxDeliveryConfig {
        h_spot_hkd: a.h_spot,
        h_volatility: 0.,
        h_carry_curve: &a.h_carry_curve,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.,
        fx_volatility: 0.,
        correlations: a.correlations,
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.,
        numerics: &n3,
    };
    run(x, h, raw)
}
fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 3e-11 * (1. + expected.abs()),
        "{x:?} vs {expected:?}"
    );
}

fn settled(c: &ResolvedConvertibleBond, v: &ConvertibleBondReport) {
    assert_eq!(
        [
            v.model_price,
            v.parity,
            v.premium,
            v.bond_floor,
            v.equity_value
        ],
        [0.; 5]
    );
    let g = &v.greeks;
    assert_eq!([g.delta, g.gamma, g.vega, g.theta, g.rho, g.cs01], [0.; 6]);
    assert!(g.key_rate_dv01.iter().all(|&x| x == 0.));
    assert_eq!(v.diagnostics.capability.mode, "settled");
    assert!(v.diagnostics.convergence.grid_sizes.is_empty());
    assert!(v.diagnostics.convergence.values.is_empty());
    assert_eq!(
        v.diagnostics.action_trace.event_count,
        c.event_book.events.len()
    );
    assert_eq!(v.diagnostics.event_state_version, c.event_book.version);
}

#[test]
fn settled_pairs_have_no_conversion_marks_or_executable_proxy() {
    for c in [rolled(1, true), rolled(2, false), rolled(5, false)] {
        let m = flat(&c, 90., 0.2);
        assert!(c.closed_lifecycle());
        let mut cross = cross(&c);
        let mut ah = ah(&c);
        cross.risk.include_greeks = true;
        ah.risk.include_greeks = true;
        ah.h_volatility = 0.25;
        ah.a_hedge_shares = 1.;
        let x = price_cross_currency_ccb(&c, &m, &cross).unwrap();
        let h = price_ah_dual_listed_cb(&c, &m, &ah).unwrap();
        assert_eq!(x.secondary_equity_delta, None);
        assert_eq!(h.secondary_equity_delta, Some(0.));
        for r in [x, h] {
            settled(&c, &r.valuation);
            assert_eq!(
                r.valuation.greeks.key_rate_dv01.len(),
                m.discount_curve.times.len()
            );
            assert_eq!(r.fx_delta, 0.);
            assert_eq!(r.proxy_hedge, None);
            assert_eq!(r.clause_attribution, CbClauseAttributionReport::default());
        }
        cross.max_nodes = 0;
        assert!(matches!(
            price_cross_currency_ccb(&c, &m, &cross),
            Err(CbPricingError::InvalidRequest(_))
        ));
        let mut stale = c.clone();
        stale.payment_times.push(1.);
        assert!(matches!(
            price_ah_dual_listed_cb(&stale, &m, &ah),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

#[test]
fn settled_hybrid_and_raw_reports_keep_lanes_and_ledger_without_live_exposure() {
    use HybridDeliveryRiskParameter::*;
    let cla = DeliveryClauseConfig::default();
    let pol = policy();
    let r = HybridDeliveryTangentRequest {
        parameters: &[
            PrimarySpot,
            FxSpot,
            PrimaryVolatility,
            FxVolatility,
            ParallelHazard,
        ],
    };
    for c in [rolled(1, true), rolled(2, false), rolled(5, false)] {
        let m = flat(&c, 90., 0.2);
        for when in [None, Some(c.valuation_date), Some(date())] {
            with_configs(&c, when, |x, h, a| {
                let x =
                    price_cross_currency_ccb_with_delivery_and_tangents(&c, &m, &x, &pol, &cla, &r)
                        .unwrap();
                let h = price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &h, &cla, &r)
                    .unwrap();
                for p in [x, h] {
                    settled(&c, &p.valuation);
                    assert_eq!(p.parameters, r.parameters);
                    assert_eq!(p.price_tangents, [0.; 5]);
                    assert_eq!(p.cash_component_tangents, [0.; 5]);
                    assert_eq!(
                        p.derivative_status,
                        [DeliveryDerivativeStatus::SmoothBranch; 5]
                    );
                    assert_eq!(
                        [p.primal_rollbacks, p.transport_steps, p.legal_states],
                        [0; 3]
                    );
                }
                let n = AhRawAfxNumerics {
                    validate_refinement: true,
                    ..a.numerics.clone()
                };
                let a = AhRawAfxDeliveryConfig { numerics: &n, ..a };
                let p = price_ah_raw_afx_delivery_with_tangents(&c, &m, &a, &cla, &r).unwrap();
                settled(&c, &p.valuation);
                assert_eq!(p.refinement_price_change, Some(0.));
                assert_eq!(
                    [p.primal_rollbacks, p.transport_steps, p.legal_states],
                    [0; 3]
                );
                assert_eq!(p.sensitivities.len(), r.parameters.len());
                for (s, &direction) in p.sensitivities.iter().zip(r.parameters) {
                    assert_eq!(s.parameter, direction);
                    assert_eq!((s.price, s.cash_component), (Some(0.), Some(0.)));
                    assert_eq!(s.status, DeliveryDerivativeStatus::SmoothBranch);
                }
            });
        }
    }
}

#[test]
fn weekend_redemption_is_still_discounted_without_an_optional_exchange_election() {
    let mut s = spec(3);
    s.conversion.window_start = date();
    let live = resolve(s);
    let cla = DeliveryClauseConfig::default();
    let r = HybridDeliveryTangentRequest { parameters: &[] };
    for day in [3, 4] {
        let c = try_roll_cb_lifecycle(&live, day, Some(90.))
            .unwrap()
            .contract;
        assert!(!c.closed_lifecycle());
        let m = common::flat_market(
            c.valuation_date,
            vec![0.25, 1.],
            0.02,
            None,
            90.,
            0.,
            Some((1., 0.)),
        );
        let expected = 100. * (-0.02 * f64::from(5 - day) / 365.).exp();
        close(
            price_ah_dual_listed_cb(&c, &m, &ah(&c))
                .unwrap()
                .valuation
                .model_price,
            expected,
        );
        // A supplied settlement row cannot create an optional Saturday or Sunday session.
        for when in [None, Some(c.valuation_date)] {
            with_configs(&c, when, |x, h, a| {
                close(
                    price_cross_currency_ccb_with_delivery_and_tangents(
                        &c,
                        &m,
                        &x,
                        &policy(),
                        &cla,
                        &r,
                    )
                    .unwrap()
                    .valuation
                    .model_price,
                    expected,
                );
                close(
                    price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &h, &cla, &r)
                        .unwrap()
                        .valuation
                        .model_price,
                    expected,
                );
                close(
                    price_ah_raw_afx_delivery_with_tangents(&c, &m, &a, &cla, &r)
                        .unwrap()
                        .valuation
                        .model_price,
                    expected,
                );
            });
        }
    }
}

#[test]
fn cny_per_hkd_legs_require_cny_while_generic_domestic_fx_accepts_usd() {
    let cla = DeliveryClauseConfig::default();
    let r = HybridDeliveryTangentRequest { parameters: &[] };
    for mut c in [stock(2), rolled(2, false)] {
        c.spec.spec.currency = Currency::Usd;
        let mut m = flat(&c, 90., 0.);
        m.currency = Currency::Usd;
        let expected = if c.closed_lifecycle() { 0. } else { 90. };
        close(
            price_cross_currency_ccb(&c, &m, &cross(&c))
                .unwrap()
                .valuation
                .model_price,
            expected,
        );
        assert!(matches!(
            price_ah_dual_listed_cb(&c, &m, &ah(&c)),
            Err(CbPricingError::InvalidRequest(_))
        ));
        with_configs(&c, Some(c.spec.spec.maturity_date), |x, h, a| {
            close(
                price_cross_currency_ccb_with_delivery_and_tangents(
                    &c,
                    &m,
                    &x,
                    &policy(),
                    &cla,
                    &r,
                )
                .unwrap()
                .valuation
                .model_price,
                expected,
            );
            assert!(matches!(
                price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &h, &cla, &r),
                Err(CbPricingError::InvalidRequest(_))
            ));
            assert!(matches!(
                price_ah_raw_afx_delivery_with_tangents(&c, &m, &a, &cla, &r),
                Err(CbPricingError::InvalidRequest(_))
            ));
        });
    }
}

#[test]
fn unrepresentable_spot_bumps_are_typed_errors() {
    let c = stock(2);
    let m = flat(&c, 90., 0.2);
    for tiny in [1e-16, 1e-20] {
        let mut x = cross(&c);
        x.risk.spot_bump = tiny;
        assert!(matches!(
            price_cross_currency_ccb(&c, &m, &x),
            Err(CbPricingError::InvalidRequest(_))
        ));
        let mut a = ah(&c);
        a.risk.spot_bump = tiny;
        assert!(matches!(
            price_ah_dual_listed_cb(&c, &m, &a),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

#[test]
fn physical_fx_conversion_divides_before_the_economic_amount_loses_range() {
    let c = stock(2);
    for level in [1e-200, 1., 1e200] {
        let m = flat(&c, level, 0.);
        let mut x = cross(&c);
        x.fx_spot_dom_per_for = level;
        x.conversion_mode = CrossCurrencyConversionMode::FixedConversionFxPhysicalDelivery {
            conversion_fx: level,
        };
        let p = price_cross_currency_ccb(&c, &m, &x).unwrap();
        close(p.valuation.model_price / level, 1.);
        close(p.valuation.parity / level, 1.);
        close(p.fx_delta, 1.);
    }
}

#[test]
fn hkd_unit_change_leaves_domestic_cash_and_each_leg_exposure_invariant() {
    use HybridDeliveryRiskParameter::*;
    let c = stock(2);
    let m = flat(&c, 90., 0.);
    let cla = DeliveryClauseConfig::default();
    let r = HybridDeliveryTangentRequest {
        parameters: &[HSpot, FxSpot],
    };
    for unit in [1e-304, 1., 1e304] {
        with_configs(&c, Some(c.spec.spec.maturity_date), |_, mut h, mut a| {
            h.h_spot_hkd = 150. * unit;
            h.fx_spot_cny_per_hkd = 1. / unit;
            a.h_spot_hkd = h.h_spot_hkd;
            a.fx_spot_cny_per_hkd = h.fx_spot_cny_per_hkd;
            let h =
                price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &h, &cla, &r).unwrap();
            let a = price_ah_raw_afx_delivery_with_tangents(&c, &m, &a, &cla, &r).unwrap();
            for v in [&h.valuation, &a.valuation] {
                close(v.parity, 150.);
                close(v.model_price, 150.);
            }
            close(h.price_tangents[0] * unit, 1.);
            close(h.price_tangents[1] / unit, 150.);
            close(a.sensitivities[0].price.unwrap() * unit, 1.);
            close(a.sensitivities[1].price.unwrap() / unit, 150.);
        });
    }
}

#[test]
fn nearly_offsetting_h_and_fx_volatilities_leave_a_signed_executable_proxy() {
    let c = stock(2);
    let m = flat(&c, 100., 0.2);
    let mut h = ah(&c);
    h.rights = AhConversionRights::SingleALegWithHProxyHedge;
    h.h_min_shares = -1e18;
    h.h_max_shares = 1e18;
    h.h_locate_capacity_shares = 1e18;
    h.h_volatility = 0.15;
    for rho in [-1., 1.] {
        h.correlations = [[1., 0.5, rho * 0.5], [0.5, 1., rho], [rho * 0.5, rho, 1.]];
        for fx in [
            0.15_f64.next_down(),
            0.15,
            0.15_f64.next_up(),
            0.15 * (1. + 1e-8),
        ] {
            h.fx_volatility = fx;
            let report = price_ah_dual_listed_cb(&c, &m, &h).unwrap();
            let loading = 0.15 + rho * fx;
            if loading == 0. {
                assert_eq!(report.proxy_hedge, None);
            } else {
                // The H risk is a single signed loading on a unit driver
                // correlated 0.5 with A. Projection leaves 20²(1−0.5²).
                let hedge = report.proxy_hedge.unwrap();
                close(hedge.unconstrained_h_shares * loading * h.h_spot, 10.);
                assert_eq!(hedge.constrained_h_shares, hedge.unconstrained_h_shares);
                close(hedge.residual_variance, 300.);
            }
        }
    }
    h.h_volatility = f64::from_bits(1);
    h.fx_volatility = 0.;
    assert!(matches!(
        price_ah_dual_listed_cb(&c, &m, &h),
        Err(CbPricingError::NonFiniteResult)
    ));
}

#[test]
fn perfect_h_fx_correlation_requires_matching_a_loadings_on_every_engine() {
    let c = stock(2);
    let m = flat(&c, 100., 0.2);
    let cla = DeliveryClauseConfig::default();
    let r = HybridDeliveryTangentRequest { parameters: &[] };
    for rho in [-1., 1.] {
        let off = rho * 0.5_f64.next_up();
        let corr = [[1., 0.5, off], [0.5, 1., rho], [off, rho, 1.]];
        let mut h = ah(&c);
        h.correlations = corr;
        assert!(matches!(
            price_ah_dual_listed_cb(&c, &m, &h),
            Err(CbPricingError::InvalidRequest(_))
        ));
        with_configs(&c, Some(c.spec.spec.maturity_date), |_, mut h, mut a| {
            h.correlations = corr;
            a.correlations = corr;
            assert!(matches!(
                price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &h, &cla, &r),
                Err(CbPricingError::InvalidRequest(_))
            ));
            assert!(matches!(
                price_ah_raw_afx_delivery_with_tangents(&c, &m, &a, &cla, &r),
                Err(CbPricingError::InvalidRequest(_))
            ));
        });
    }
}

#[test]
fn h_carry_uses_its_own_knots_and_preserves_checked_failure_types() {
    let c = stock(2);
    let mut m = flat(&c, 90., 0.);
    m.borrow_curve.as_mut().unwrap().values.fill(0.13);
    let clauses = DeliveryClauseConfig::default();
    let risk = HybridDeliveryTangentRequest {
        parameters: &[HybridDeliveryRiskParameter::HCarry],
    };
    let end = 2. / 365.;
    for terminal in [end, end - 2e-12, 1. / 365.] {
        let carry = CurveSnapshot {
            times: vec![0., 1. / 365., terminal],
            values: vec![0.01, 0.03, -0.01],
            extrapolation: CurveExtrapolation::Reject,
        };
        let single = AhDualListedCcbConfig {
            h_carry_curve: carry.clone(),
            ..ah(&c)
        };
        let scalar = price_ah_dual_listed_cb(&c, &m, &single);
        with_configs(&c, Some(c.spec.spec.maturity_date), |_, h, a| {
            let h = AhDeliveryConfig {
                h_carry_curve: &carry,
                ..h
            };
            let a = AhRawAfxDeliveryConfig {
                h_carry_curve: &carry,
                ..a
            };
            let hybrid =
                price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &h, &clauses, &risk);
            let raw = price_ah_raw_afx_delivery_with_tangents(&c, &m, &a, &clauses, &risk);
            if terminal == end {
                // Trapezoidal one-day means are 2% and 1%.
                let expected = 150. * (-0.03_f64 / 365.).exp();
                let hybrid = hybrid.unwrap();
                let raw = raw.unwrap();
                close(scalar.unwrap().valuation.model_price, expected);
                close(hybrid.valuation.model_price, expected);
                close(raw.valuation.model_price, expected);
                close(hybrid.price_tangents[0], -end * expected);
                close(raw.sensitivities[0].price.unwrap(), -end * expected);
            } else {
                assert!(matches!(scalar, Err(CbPricingError::InvalidRequest(_))));
                assert!(matches!(raw, Err(CbPricingError::InvalidRequest(_))));
                if terminal == 1. / 365. {
                    assert!(matches!(
                        hybrid,
                        Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(_)))
                    ));
                } else {
                    assert!(matches!(hybrid, Err(CbPricingError::NonFiniteResult)));
                }
            }
        });
    }
}

#[test]
fn two_qualifying_closes_cannot_straddle_a_weekend_call_waiver() {
    // Wednesday valuation. Friday and Monday close at 80, Tuesday at 78.
    // Tuesday clears the contractual cooldown, with only one qualifying
    // post-waiver close toward the two-of-three trigger.
    for waived in [false, true] {
        let d = date();
        let mut s = spec(7);
        let trigger = TriggerRule {
            threshold: 0.79,
            required_days: 2,
            window_days: 3,
            direction: TriggerDirection::AtLeast,
            missing_policy: MissingObservationPolicy::Skip,
        };
        let mut call = common::issuer_call(d.add_days(2), d.add_days(6), 90., false, Some(trigger));
        if waived {
            call.call_waivers.push(CallWaiverWindow {
                start_date: d.add_days(3),
                end_date: d.add_days(4),
                source_id: "weekend".into(),
            });
        }
        s.issuer_calls.push(call);
        let c = resolve(s);
        let mut m = flat(&c, 80., 0.);
        m.dividends.push(DiscreteDividend {
            date: d.add_days(6),
            amount: 2.,
        });
        let mut h = ah(&c);
        h.h_spot = 80.;
        let expected = if waived { 100. } else { 90. };
        for report in [
            price_cross_currency_ccb(&c, &m, &cross(&c)).unwrap(),
            price_ah_dual_listed_cb(&c, &m, &h).unwrap(),
        ] {
            close(report.valuation.model_price, expected);
        }
    }
}

#[test]
fn immediate_hybrids_keep_domestic_interest_and_due_cash_separate_from_share_value() {
    // At FX 2 both foreign shares and the H alternative are worth 140.
    // The coupon accrues one per day before amortization and goes ex on day six.
    for (days, amortization, call, senior_put, mandatory, dirty, cash) in [
        (5, 6, None, false, false, 146., 6.),
        (5, 6, Some(143.), false, false, 146., 6.),
        (5, 6, Some(146.), false, false, 146., 146.),
        (5, 6, Some(143.), true, false, 150., 150.),
        (5, 5, Some(143.), false, false, 123., 53.),
        (6, 6, None, false, false, 120., 50.),
        (7, 7, None, false, false, 128., 58.),
        (7, 7, None, false, true, 128., 58.),
    ] {
        let mut s = spec(7);
        let election = date().add_days(days);
        s.conversion.window_start = election;
        s.conversion.window_end = election;
        s.conversion.mandatory_conversion_date = mandatory.then_some(election);
        s.conversion.accrued_interest = call.is_some();
        s.conversion_settlement.accrued_interest_on_conversion = call.is_none();
        s.coupons.push(CouponPeriod {
            start_date: s.issue_date,
            end_date: s.maturity_date,
            payment_date: s.maturity_date,
            day_count: DayCountConvention::Act365Fixed,
            kind: CouponKind::Fixed { rate: 3.65 },
            ex_coupon_days: 1,
            fixing_date: None,
        });
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: date().add_days(amortization),
                fraction: 0.5,
                source_id: "half".into(),
            });
        if let Some(price) = call {
            s.issuer_calls
                .push(common::issuer_call(election, election, price, false, None));
            s.holder_puts
                .push(common::holder_put(election, election, 150., false, None));
        }
        let mut c = resolve(s);
        if senior_put {
            let mut policy = c.event_book.conflict_policy.clone();
            policy.priority.swap(1, 2);
            c.event_book = ResolvedEventBook::new(c.event_book.events.clone(), policy).unwrap();
        }
        let m = flat(&c, 70., 0.);
        let mut x = cross(&c);
        x.fx_spot_dom_per_for = 2.;
        let mut h = ah(&c);
        h.h_spot = 70.;
        h.fx_spot_cny_per_hkd = 2.;
        for r in [
            price_cross_currency_ccb(&c, &m, &x).unwrap(),
            price_ah_dual_listed_cb(&c, &m, &h).unwrap(),
        ] {
            close(r.valuation.parity, 140.);
            close(r.valuation.model_price, dirty);
            close(r.valuation.bond_floor, cash);
        }
    }
}

#[test]
fn immediate_conversion_uses_reset_fixing_and_keeps_market_only_dividend_entitlement() {
    let ex = date().add_days(2);
    let mut s = spec(7);
    s.conversion.window_start = ex;
    s.conversion.window_end = ex;
    let c = resolve(s);
    let mut m = flat(&c, 140., 0.);
    let mut x = cross(&c);
    x.conversion_mode = CrossCurrencyConversionMode::FloatingFxResetStrike {
        initial_fx_fixing: 0.5,
        fixing_dates: vec![ex],
    };
    close(
        price_cross_currency_ccb(&c, &m, &x)
            .unwrap()
            .valuation
            .model_price,
        140.,
    );
    m.dividends.push(DiscreteDividend {
        date: ex,
        amount: 20.,
    });
    let mut h = ah(&c);
    h.h_spot = 20.;
    for r in [
        price_cross_currency_ccb(&c, &m, &cross(&c)).unwrap(),
        price_ah_dual_listed_cb(&c, &m, &h).unwrap(),
    ] {
        close(r.valuation.model_price, 140.);
    }
}

#[test]
fn deterministic_share_continuation_deducts_each_dividend_once() {
    let ex = date().add_days(2);
    for (amount, embedded, foreign, dual) in [
        (20., false, 120., 120.),
        (200., false, 0., 20.),
        // A simultaneous split leaves 2.5 shares worth 60 each.
        (20., true, 150., 150.),
    ] {
        let mut s = spec(7);
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        if embedded {
            s.corporate_actions
                .push(CorporateAction::EquityDistribution {
                    ex_date: ex,
                    cash_dividend_per_share: amount,
                    bonus_share_rate: 1.,
                    new_share_rate: 0.,
                    new_share_price: 100.,
                    source_id: "distribution".into(),
                });
        }
        let c = resolve(s);
        let mut h = ah(&c);
        h.h_spot = 20.;
        let mut m = flat(&c, 140., 0.);
        m.dividends.push(DiscreteDividend { date: ex, amount });
        let x = price_cross_currency_ccb(&c, &m, &cross(&c)).unwrap();
        let a = price_ah_dual_listed_cb(&c, &m, &h).unwrap();
        close(x.valuation.model_price, foreign);
        close(a.valuation.model_price, dual);
    }
}
