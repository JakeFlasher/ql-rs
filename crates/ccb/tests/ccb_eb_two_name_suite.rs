mod common;
use EbTwoNameRiskParameter::*;
use ccb::*;
use common::{
    dynamics_market as market, dynamics_resolve as resolve, dynamics_spec as spec,
    dynamics_valuation as date,
};

fn model(i: f64, e: f64, c: f64) -> EbTwoNameJumpModel {
    EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.],
            issuer_only: vec![i],
            underlying_only: vec![e],
            common: vec![c],
        },
        issuer_only_stock_loss: 0.,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    }
}
fn grid() -> EbTwoNamePideConfig {
    EbTwoNamePideConfig {
        spot_nodes: 9,
        time_steps_per_year: 1,
        ..Default::default()
    }
}
fn policy() -> EbTwoNameDeliveryPolicy {
    EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0. },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    }
}
fn close(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps, "{a:e} vs {b:e}");
}

fn anchor(
    m: &ConvertibleMarketSnapshot,
    p: &EbTwoNameJumpModel,
    a: EbTwoNameAnchor,
    n: &EbTwoNamePideConfig,
    risk: &[EbTwoNameRiskParameter],
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    price_eb_two_name_anchor_with_tangents(
        m,
        p,
        a,
        n,
        &EbTwoNameTangentRequest { parameters: risk },
    )
}

#[test]
fn expiry_is_intrinsic_and_only_the_exact_spot_tie_has_no_delta() {
    let spot = 100_f64;
    let m = market(spot, 0., 0., 0.);
    let p = model(0., 0., 0.);
    for nodes in [4, 9] {
        let n = EbTwoNamePideConfig {
            spot_nodes: nodes,
            ..grid()
        };
        for k in [spot.next_down(), spot, spot.next_up()] {
            let r = anchor(
                &m,
                &p,
                EbTwoNameAnchor::EquityCall {
                    time: 0.,
                    strike: k,
                },
                &n,
                &[IssuerIntensityPillar(0), Spot],
            )
            .unwrap();
            assert_eq!(r.dirty_value, (spot - k).max(0.));
            assert_eq!(r.cash_component, 0.);
            assert_eq!(r.transport_steps, 0);
            assert_eq!(r.sensitivities[0].price, Some(0.));
            let delta = &r.sensitivities[1];
            if k == spot {
                assert_eq!(delta.price, None);
                assert_eq!(delta.status, DeliveryDerivativeStatus::InterpolationKnot);
            } else {
                assert_eq!(delta.price, Some(f64::from(spot > k)));
                assert_eq!(delta.status, DeliveryDerivativeStatus::SmoothBranch);
            }
        }
    }
    for k in [
        spot.next_down(),
        spot,
        spot.next_up(),
        spot.next_up().next_up(),
    ] {
        let r = anchor(
            &m,
            &p,
            EbTwoNameAnchor::EquityCall {
                time: 1.,
                strike: k,
            },
            &grid(),
            &[Spot],
        )
        .unwrap();
        close(r.dirty_value, (spot - k).max(0.), 1e-25);
        assert_eq!(
            r.sensitivities[0].price,
            if k > spot.next_up() { Some(0.) } else { None }
        );
    }
}

#[test]
fn adjacent_marked_knot_changes_cash_survival_and_frozen_claim_on_the_right() {
    let m = market(100., 0., 0., 0.);
    let c = resolve(spec(365));
    let end = 0.5_f64.next_up();
    let dt = end - 0.5;
    let mut p = model(0., 0., 0.);
    p.intensities = EbMarkedIntensityCurve {
        end_times: vec![0.5, end, 1.],
        issuer_only: vec![0., 1. / dt, 0.],
        underlying_only: vec![0.; 3],
        common: vec![0.; 3],
    };
    let survival = (-1_f64).exp();
    let n = grid();
    let name = EbCreditName::Issuer;
    let risk = [
        IssuerIntensityPillar(1),
        CommonIntensityPillar(1),
        UnderlyingIntensityPillar(1),
    ];
    for (a, recovery, joint) in [
        (EbTwoNameAnchor::Survival { name, time: 1. }, 0., false),
        (
            EbTwoNameAnchor::CreditZeroCoupon {
                name,
                time: 1.,
                recovery: 0.4,
            },
            0.4,
            false,
        ),
        (EbTwoNameAnchor::JointSurvival { time: 1. }, 0., true),
    ] {
        let report = anchor(&m, &p, a, &n, &risk).unwrap();
        close(
            report.dirty_value,
            recovery + (1. - recovery) * survival,
            5e-15,
        );
        for (i, s) in report.sensitivities.iter().enumerate() {
            close(
                s.price.unwrap() / dt,
                if joint || i < 2 {
                    -(1. - recovery) * survival
                } else {
                    0.
                },
                3e-15,
            );
        }
    }
    let frozen = ResolvedConversionDelivery {
        election_date: date(),
        settlement_date: date().add_days(365),
        shares: 0.,
        fixed_cash: 1.,
        election_value_for_recovery: 1.,
    };
    let pv = price_eb_two_name_jump_delivery_with_tangents(
        &c,
        &m,
        &p,
        EbTwoNameClaim::FrozenDelivery {
            delivery: &frozen,
            state: EbNameState::BothAlive,
        },
        &policy(),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &n,
        &EbTwoNameTangentRequest { parameters: &risk },
    )
    .unwrap();
    close(pv.dirty_value, survival, 1e-11);
    for s in &pv.sensitivities[..2] {
        close(s.price.unwrap() / dt, -survival, 1e-10);
    }
    close(pv.sensitivities[2].price.unwrap() / dt, 0., 1e-10);
    let claim = EbRollingPledgeClaim::FrozenDelivery {
        delivery: &frozen,
        state: EbNameState::BothAlive,
        segregated_shares_at_election: 0.,
    };
    let rolling_risk = [EbRollingPledgeRiskParameter::Market(risk[0])];
    let r = roll(
        &c,
        &m,
        &p,
        claim,
        &terms(),
        &rolling(40., 160.),
        &rolling_risk,
    )
    .unwrap();
    close(r.dirty_value, 0.38 + 0.62 * survival, 1e-11);
    close(
        r.sensitivities[0].price.unwrap() / dt,
        -0.62 * survival,
        1e-10,
    );
}

#[test]
fn issuer_recovery_and_rate_exposure_do_not_require_a_representable_total_hazard() {
    let m = market(100., 0., 0., 0.);
    let name = EbCreditName::Issuer;
    let recovery = 0.4;
    for (h, time) in [(1e200, 1.), (1e308, 1.), (1e308, 1e-308)] {
        let p = model(h, 0., h);
        let r = anchor(
            &m,
            &p,
            EbTwoNameAnchor::CreditZeroCoupon {
                name,
                time,
                recovery,
            },
            &grid(),
            &[IssuerIntensityPillar(0), ParallelRate],
        )
        .unwrap();
        let survival = (-2. * (h * time)).exp();
        close(r.dirty_value, recovery + (1. - recovery) * survival, 1e-14);
        close(
            r.sensitivities[0].price.unwrap() / time,
            -(1. - recovery) * survival,
            1e-14,
        );
        let rate = -(1. - recovery) * survival * (time * h) - recovery * (1. - survival) * 0.5;
        close(r.sensitivities[1].price.unwrap() * h, rate, 1e-14);
    }
    // A very short step can have a finite discount and r much larger than h.
    let time = 7e-306;
    let rate = 700. / time;
    let h = 1e200;
    let mut m = m;
    m.discount_curve.times = vec![time, 1.];
    m.discount_curve.discounts = vec![(-700_f64).exp(); 2];
    let price = anchor(
        &m,
        &model(h, 0., 0.),
        EbTwoNameAnchor::CreditZeroCoupon {
            name,
            time,
            recovery,
        },
        &grid(),
        &[IssuerIntensityPillar(0)],
    )
    .unwrap();
    close(price.dirty_value / (h / rate), recovery, 1e-14);
    close(
        price.sensitivities[0].price.unwrap() * rate,
        recovery,
        1e-14,
    );
}

#[test]
fn scaled_stock_generator_preserves_the_forward_and_carry_slope() {
    let p = EbTwoNameJumpModel {
        issuer_only_stock_loss: 0.3,
        ..model(0.2, 0.35, 0.08)
    };
    for spot in [1., 1e160, 1e200] {
        let m = market(spot, 0.1, 0., 0.);
        let r = anchor(
            &m,
            &p,
            EbTwoNameAnchor::EquityForward { time: 1. },
            &grid(),
            &[Spot, Carry],
        )
        .unwrap();
        close(r.dirty_value / spot, 1., 2e-12);
        close(r.sensitivities[0].price.unwrap(), 1., 2e-12);
        close(r.sensitivities[1].price.unwrap() / spot, -1., 2e-12);
    }
}

#[test]
fn equity_anchor_validates_the_actual_solver_controls() {
    let m = market(100., 0.2, 0., 0.);
    let p = model(0.1, 0., 0.);
    for n in [
        EbTwoNamePideConfig {
            poisson_tail_tolerance: 2.,
            ..grid()
        },
        EbTwoNamePideConfig {
            max_uniformization_terms: 0,
            ..grid()
        },
        EbTwoNamePideConfig {
            max_legal_states: 3,
            ..grid()
        },
    ] {
        assert!(matches!(
            anchor(
                &m,
                &p,
                EbTwoNameAnchor::EquityForward { time: 1. },
                &n,
                &[Spot]
            ),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

fn pledge(live_coverage: f64) -> EbPledgeCloseoutTerms {
    EbPledgeCloseoutTerms {
        live_coverage,
        liquidation_haircut: 0.,
        pending_segregated_fraction: 0.45,
        pending_unsecured_recovery: 0.23,
        pending_fixed_cash_recovery: 0.38,
    }
}

#[test]
fn active_carry_keeps_the_same_upwind_direction_as_the_passive_call() {
    let a = EbTwoNameAnchor::EquityCall {
        time: 1.,
        strike: 105.,
    };
    let p = model(0., 0., 0.);
    for q in [1e-15, 0., -1e-15] {
        let m = market(100., 0., 0., q);
        let active = anchor(&m, &p, a, &grid(), &[Carry]).unwrap();
        let passive = anchor(&m, &p, a, &grid(), &[]).unwrap();
        assert!(active.dirty_value >= 0.);
        close(active.dirty_value, passive.dirty_value, 1e-22);
        let d = active.sensitivities[0].price;
        if q > 0. {
            assert_eq!(d, Some(0.));
        } else if q < 0. {
            close(d.unwrap(), active.dirty_value / q, 1e-11);
        } else {
            assert_eq!(d, None);
        }
    }
}

#[test]
fn collateral_is_capped_only_at_principal_and_retains_its_right_derivative_at_zero() {
    let c = resolve(spec(365));
    let risk = [
        EbPledgeRiskParameter::LiveCoverage,
        EbPledgeRiskParameter::LiquidationHaircut,
    ];
    let price =
        |m: &ConvertibleMarketSnapshot, p: &EbTwoNameJumpModel, terms: &EbPledgeCloseoutTerms| {
            price_eb_two_name_pledged_delivery_with_tangents(
                &c,
                m,
                p,
                EbTwoNameClaim::LiveConvertible,
                &policy(),
                terms,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &grid(),
                &EbTwoNameTangentRequest {
                    parameters: &[Spot],
                },
                &risk,
            )
            .unwrap()
        };
    let p = model(0.2, 0., 0.);
    let marginal = 0.6 * (1. - (-0.2_f64).exp());
    for x in [2_f64.next_down(), 2., 2_f64.next_up()] {
        let v = price(&market(50., 0., 0., 0.), &p, &pledge(x));
        close(
            v.pricing.dirty_value,
            100. - marginal * (100. - 50. * x).max(0.),
            2e-12,
        );
        let sensitivities = [
            v.pricing.sensitivities[0].price,
            v.pledge_sensitivities[0].price,
            v.pledge_sensitivities[1].price,
        ];
        for (d, b) in sensitivities.into_iter().zip([x, 50., -50. * x]) {
            if x == 2. {
                assert_eq!(d, None);
            } else {
                close(d.unwrap(), if x < 2. { marginal * b } else { 0. }, 2e-12);
            }
        }
    }
    // With no stock loss, the compensated nondefault jumps leave E[S_t]=S_0.
    // Even beyond the grid, infinitesimal collateral contributes (1-R)S_t.
    let p = EbTwoNameJumpModel {
        nondefault_jumps: Some(CcbJumpModel::Merton {
            lambda: 1.,
            mu_j: 0.8,
            sigma_j: 0.05,
        }),
        ..p
    };
    let m = market(100., 0.2, 0., 0.);
    let v = price(&m, &p, &pledge(0.));
    close(
        v.pledge_sensitivities[0].price.unwrap(),
        100. * marginal,
        2e-10,
    );
    let mut full_haircut = pledge(1.);
    full_haircut.liquidation_haircut = 1.;
    let v = price(&m, &p, &full_haircut);
    close(
        v.pledge_sensitivities[1].price.unwrap(),
        -100. * marginal,
        2e-10,
    );
}

#[test]
fn frozen_cash_and_shares_distinguish_issuer_underlying_and_common_default() {
    let c = resolve(spec(365));
    let p = EbTwoNameJumpModel {
        issuer_only_stock_loss: 0.3,
        ..model(0.2, 0.35, 0.08)
    };
    let terms = pledge(0.9);
    let d = ResolvedConversionDelivery {
        election_date: date(),
        settlement_date: date().add_days(365),
        shares: 1.75,
        fixed_cash: 8.,
        election_value_for_recovery: 168.,
    };
    let spreads = DeliverySpreads {
        liquidity_oas: 0.02,
        pending_borrow_shift: 0.003,
        include_pending_share_oas: true,
    };
    let rq = [
        Spot,
        IssuerIntensityPillar(0),
        UnderlyingIntensityPillar(0),
        CommonIntensityPillar(0),
        ParallelRate,
        Carry,
        PendingBorrow,
        LiquidityOas,
        IssuerOnlyStockLoss,
    ];
    let pq = [
        EbPledgeRiskParameter::PendingSegregatedFraction,
        EbPledgeRiskParameter::PendingUnsecuredRecovery,
        EbPledgeRiskParameter::PendingFixedCashRecovery,
    ];
    let price = |m: &ConvertibleMarketSnapshot, d: &ResolvedConversionDelivery, state| {
        price_eb_two_name_pledged_delivery_with_tangents(
            &c,
            m,
            &p,
            EbTwoNameClaim::FrozenDelivery { delivery: d, state },
            &policy(),
            &terms,
            &DeliveryClauseConfig::default(),
            spreads,
            &grid(),
            &EbTwoNameTangentRequest { parameters: &rq },
            &pq,
        )
    };
    use EbNameState::*;
    for (state, issuer, equity) in [
        (BothAlive, true, true),
        (IssuerDefaulted, false, true),
        (UnderlyingDefaulted, true, false),
        (BothDefaulted, false, false),
    ] {
        let mut m = market(100., 0.2, 0.04, 0.012);
        if !equity {
            m.spot = 0.;
            m.equity_surface.as_mut().unwrap().spot = 0.;
        }
        let v = price(&m, &d, state).unwrap();
        // Stocks reaching issuer default keep 70% of the pre-default price.
        // Common default wipes the price, making its share loss fully compensated.
        let gamma = terms.pending_segregated_fraction;
        let stock = m.spot * d.shares * (-0.035_f64).exp();
        let unsecured = if issuer {
            stock * (-0.14_f64).exp()
        } else {
            0.
        };
        let share = gamma * stock + (1. - gamma) * unsecured;
        let cash_recovery = 0.38 * 8. + 0.23 * (1. - gamma) * 160.;
        let a = 0.34;
        let z = if issuer { (-0.34_f64).exp() } else { 0. };
        let annuity = (f64::from(issuer) - z) / a;
        let h = 0.28 * annuity;
        let cash = d.fixed_cash * z + h * cash_recovery;
        let dr = -d.fixed_cash * z + 0.28 * cash_recovery * (z - annuity) / a;
        let dh = dr + cash_recovery * annuity;
        close(v.pricing.dirty_value, share + cash, 2e-11);
        close(v.pricing.cash_component, cash, 2e-11);
        let derivatives = [
            (share / 100., 0.),
            (dh - 0.7 * (1. - gamma) * unsecured, dh),
            (0., 0.),
            (dh, dh),
            (dr, dr),
            (-share, 0.),
            (-share, 0.),
            (dr - share, dr),
            (0.2 * (1. - gamma) * unsecured, 0.),
        ];
        for (s, (price, cash)) in v.pricing.sensitivities.iter().zip(derivatives) {
            if s.parameter == Spot && !equity {
                assert_eq!(s.price, None);
                assert_eq!(s.cash_component, None);
            } else {
                close(s.price.unwrap(), price, 2e-11);
                close(s.cash_component.unwrap(), cash, 2e-11);
            }
        }
        for (s, expected) in v.pledge_sensitivities.iter().zip([
            stock - unsecured - 0.23 * 160. * h,
            (1. - gamma) * 160. * h,
            8. * h,
        ]) {
            close(s.price.unwrap(), expected, 2e-11);
        }
    }
    let too_large = ResolvedConversionDelivery { shares: 1e308, ..d };
    assert!(matches!(
        price(&market(100., 0., 0., 0.), &too_large, BothAlive),
        Err(CbPricingError::NonFiniteResult)
    ));
}
fn rolling(lo: f64, hi: f64) -> EbRollingPledgePideConfig {
    EbRollingPledgePideConfig {
        rolling: CbRollingDeliveryPideConfig {
            positive_spot_bounds: (lo, hi),
            volatility_cap: 0.3,
            subgrid: CbRollingSubgrid::HardNodes,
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
        },
        poisson_tail_tolerance: 1e-12,
        max_uniformization_terms: 512,
        max_collateral_states: 8,
    }
}
fn terms() -> EbRollingCollateralTerms<'static> {
    EbRollingCollateralTerms {
        share_levels: &[0.5],
        initial_level: 0,
        observation_dates: &[],
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            window_days: 1,
            required_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtMost,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.,
        liquidation_haircut: 0.,
        pending_segregated_fraction: 0.99,
        pending_unsecured_recovery: 0.23,
        pending_fixed_cash_recovery: 0.38,
    }
}
fn roll(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    p: &EbTwoNameJumpModel,
    claim: EbRollingPledgeClaim<'_>,
    terms: &EbRollingCollateralTerms<'_>,
    cfg: &EbRollingPledgePideConfig,
    risk: &[EbRollingPledgeRiskParameter],
) -> Result<EbRollingPledgeDeliveryReport, CbPricingError> {
    price_eb_rolling_window_pledge_delivery_with_tangents(
        c,
        m,
        p,
        claim,
        &policy(),
        terms,
        &[],
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        cfg,
        &EbRollingPledgeTangentRequest { parameters: risk },
    )
}

#[test]
fn one_step_before_a_split_uses_only_the_pledged_shares_already_available() {
    use EbRollingPledgeRiskParameter::Market;
    let mut raw = spec(2);
    raw.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: date().add_days(1),
        factor: 2.,
        source_id: "split".into(),
    });
    let c = resolve(raw);
    let m = market(50., 0., 0., 0.);
    let split = 1_f64 / 365.;
    // Each marked interval contributes one unit of cumulative issuer hazard.
    // 0.5 pre-split shares at 50 and one post-split share at 25 have equal value.
    for (left, right) in [(split.next_down(), split), (split, split.next_up())] {
        let mut p = model(0., 0., 0.);
        let dt = right - left;
        p.intensities = EbMarkedIntensityCurve {
            end_times: vec![left, right, 1.],
            issuer_only: vec![0., 1. / dt, 0.],
            underlying_only: vec![0.; 3],
            common: vec![0.; 3],
        };
        let r = roll(
            &c,
            &m,
            &p,
            EbRollingPledgeClaim::LiveConvertible,
            &terms(),
            &rolling(25., 175.),
            &[Market(IssuerIntensityPillar(1))],
        )
        .unwrap();
        let contingent = 45. * (-1_f64).exp();
        close(r.dirty_value, 55. + contingent, 2e-11);
        close(r.cash_component, r.dirty_value, 2e-11);
        close(r.sensitivities[0].price.unwrap() / dt, -contingent, 2e-11);
    }
}

#[test]
fn a_closed_bond_keeps_an_elected_delivery_until_its_own_settlement_date() {
    use EbRollingPledgeRiskParameter::Market;
    let c = resolve(spec(1));
    let closed = try_roll_cb_lifecycle(&c, 1, None).unwrap().contract;
    assert!(closed.closed_lifecycle());
    let mut m = market(100., 0., 0., 0.);
    let today = date().add_days(1);
    m.valuation_date = today;
    m.equity_surface.as_mut().unwrap().valuation_date = today;
    let p = model(0.2, 0.35, 0.08);
    let cfg = rolling(40., 160.);
    let terms = EbRollingCollateralTerms {
        share_levels: &[0., 1.],
        initial_level: 1,
        ..terms()
    };
    let live = EbRollingPledgeClaim::LiveConvertible;
    let risk = [Market(Spot), Market(IssuerIntensityPillar(0))];
    assert!(roll(&c, &m, &p, live, &terms, &cfg, &risk).is_err());
    let r = roll(&closed, &m, &p, live, &terms, &cfg, &risk).unwrap();
    assert_eq!((r.dirty_value, r.cash_component), (0., 0.));
    assert_eq!(
        (
            r.transport_work,
            r.pending_cohorts,
            r.reachable_legal_states
        ),
        (0, 0, 0)
    );
    assert!(
        r.sensitivities
            .iter()
            .all(|d| d.price == Some(0.) && d.cash_component == Some(0.))
    );
    let direct = price_eb_two_name_jump_delivery_with_tangents(
        &closed,
        &m,
        &p,
        EbTwoNameClaim::LiveConvertible,
        &policy(),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &grid(),
        &EbTwoNameTangentRequest {
            parameters: &[Spot, IssuerIntensityPillar(0)],
        },
    )
    .unwrap();
    assert_eq!((direct.dirty_value, direct.cash_component), (0., 0.));
    assert_eq!(
        (
            direct.transport_steps,
            direct.pending_cohorts,
            direct.legal_states
        ),
        (0, 0, 0)
    );
    let mut invalid = closed.clone();
    invalid.payment_times.push(1.);
    assert!(roll(&invalid, &m, &p, live, &terms, &cfg, &risk).is_err());
    for days in [0, 1] {
        let d = ResolvedConversionDelivery {
            election_date: date(),
            settlement_date: today.add_days(days),
            shares: 1.,
            fixed_cash: 8.,
            election_value_for_recovery: 108.,
        };
        let claim = EbRollingPledgeClaim::FrozenDelivery {
            delivery: &d,
            state: EbNameState::IssuerDefaulted,
            segregated_shares_at_election: 0.4,
        };
        for contract in [&c, &closed] {
            let r = roll(contract, &m, &p, claim, &terms, &cfg, &risk).unwrap();
            let fraction = if days == 0 { 0. } else { 0.4 };
            close(r.dirty_value, 100. * fraction, 2e-11);
            close(r.cash_component, 0., 2e-11);
            close(r.sensitivities[0].price.unwrap(), fraction, 2e-12);
            close(r.sensitivities[1].price.unwrap(), 0., 2e-12);
        }
    }
}

#[test]
fn excessive_equity_clocks_fail_before_allocation() {
    let n = EbTwoNamePideConfig {
        time_steps_per_year: usize::MAX,
        max_transport_work: usize::MAX,
        ..grid()
    };
    let r = anchor(
        &market(100., 0., 0., 0.),
        &model(0., 0., 0.),
        EbTwoNameAnchor::EquityForward { time: 1. },
        &n,
        &[],
    );
    assert!(matches!(r, Err(CbPricingError::ResourceLimit(_))));
}

#[test]
fn prepared_panel_matches_fresh_mixed_directions_after_repeated_shifts() {
    use EbPledgeRiskParameter::PendingFixedCashRecovery;
    use EbRollingPanelParameter::*;
    use EbRollingPledgeRiskParameter::{Market, Pledge};
    let c = resolve(spec(365));
    let m = market(100., 0.2, 0.04, 0.012);
    let law = |i, e, c, mu_j| EbTwoNameJumpModel {
        nondefault_jumps: Some(CcbJumpModel::Merton {
            lambda: 0.2,
            mu_j,
            sigma_j: 0.15,
        }),
        issuer_only_stock_loss: 0.3,
        ..model(i, e, c)
    };
    let p = law(0.2, 0.35, 0.08, -0.2);
    let d = ResolvedConversionDelivery {
        election_date: date(),
        settlement_date: date().add_days(365),
        shares: 1.,
        fixed_cash: 8.,
        election_value_for_recovery: 108.,
    };
    let claim = EbRollingPledgeClaim::FrozenDelivery {
        delivery: &d,
        state: EbNameState::BothAlive,
        segregated_shares_at_election: 0.4,
    };
    let cfg = rolling(40., 160.);
    let terms = terms();
    let policy = policy();
    let clauses = DeliveryClauseConfig::default();
    let params = [
        Primitive(Market(Spot)),
        Primitive(Market(MertonMean)),
        IssuerMarginalHazardPillar(0),
        CommonHazardAtFixedMarginalsPillar(0),
        Primitive(Pledge(PendingFixedCashRecovery)),
    ];
    let loads: Vec<_> = params
        .into_iter()
        .enumerate()
        .map(|(column, parameter)| EbRollingPanelLoading {
            parameter,
            column,
            coefficient: 1.,
        })
        .collect();
    let row = |row_id, instrument, loadings| EbRollingPanelRow {
        row_id,
        contract: &c,
        market: &m,
        model: &p,
        delivery: &policy,
        collateral: &terms,
        clauses: &clauses,
        future_sessions: &[],
        spreads: DeliverySpreads::default(),
        numerics: &cfg,
        instrument,
        quote: DeliveryFitQuote::CashPerPosition {
            target: 0.,
            weight: 1.,
            scale: 1.,
        },
        loadings,
        oas_reference: None,
    };
    let a = EbTwoNameAnchor::EquityCall {
        time: 1.,
        strike: 107.,
    };
    let rows = [
        row(
            "frozen",
            EbRollingPanelInstrument::Bond(claim),
            loads.as_slice(),
        ),
        row("equity", EbRollingPanelInstrument::Anchor(a), &loads[..4]),
        row(
            "joint",
            EbRollingPanelInstrument::Anchor(EbTwoNameAnchor::JointSurvival { time: 1. }),
            &loads[..4],
        ),
    ];
    let fit = EbRollingPanelFitConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            bounds: vec![
                (-1., 1.),
                (-0.1, 0.1),
                (-0.05, 0.05),
                (-0.05, 0.05),
                (-0.2, 0.2),
            ],
            initial_shifts: vec![0.; 5],
            scales: vec![1.; 5],
            prior_center: vec![0.; 5],
            prior_precision: vec![0.; 5],
            ..Default::default()
        },
        transforms: vec![],
        quote_risk_method: EbRollingPanelRiskMethod::ScaledWeightedPseudoinverse,
        quote_tolerance: 1e-8,
        inverse_backward_tolerance: 1e-10,
        max_rows: 3,
        max_total_work: 10_000_000,
    };
    let prepared = prepare_eb_rolling_panel(&rows, &fit).unwrap();
    let directions = [
        MertonMean,
        UnderlyingIntensityPillar(0),
        IssuerIntensityPillar(0),
        CommonIntensityPillar(0),
        Spot,
    ];
    let mut frozen_risk = vec![Pledge(PendingFixedCashRecovery)];
    frozen_risk.extend(directions.map(Market));
    for shifts in [
        [0.; 5],
        [0.4, 0.02, 0.03, 0.02, -0.04],
        [-0.7, -0.02, -0.01, -0.02, 0.08],
        [0.; 5],
    ] {
        let [ds, dm, di, dc, dr] = shifts;
        let v = evaluate_eb_rolling_panel(&prepared, &shifts).unwrap();
        let m = market(100. + ds, 0.2, 0.04, 0.012);
        let p = law(0.2 + di - dc, 0.35 - dc, 0.08 + dc, -0.2 + dm);
        let terms = EbRollingCollateralTerms {
            pending_fixed_cash_recovery: 0.38 + dr,
            ..terms
        };
        let f = roll(&c, &m, &p, claim, &terms, &cfg, &frozen_risk).unwrap();
        let n = EbTwoNamePideConfig {
            spot_nodes: 7,
            time_steps_per_year: 2,
            ..grid()
        };
        let e = anchor(&m, &p, a, &n, &directions).unwrap();
        let joint = (-0.63 - di + dc).exp();
        for (row, (dirty, cash)) in [
            (f.dirty_value, f.cash_component),
            (e.dirty_value, 0.),
            (joint, joint),
        ]
        .into_iter()
        .enumerate()
        {
            close(v.native_quotes[row], dirty, 2e-10);
            close(v.dirty_cash_values[row], dirty, 2e-10);
            close(v.cash_components[row], cash, 2e-10);
        }
        let combine = |[rec, mean, underlying, issuer, common, spot]: [f64; 6]| {
            [spot, mean, issuer, common - underlying - issuer, rec]
        };
        let f_price = combine(std::array::from_fn(|i| f.sensitivities[i].price.unwrap()));
        let f_cash = combine(std::array::from_fn(|i| {
            f.sensitivities[i].cash_component.unwrap()
        }));
        let e_price = combine(std::array::from_fn(|i| {
            if i == 0 {
                0.
            } else {
                e.sensitivities[i - 1].price.unwrap()
            }
        }));
        let j = [0., 0., -joint, joint, 0.];
        for (row, (price, cash)) in [(f_price, f_cash), (e_price, [0.; 5]), (j, j)]
            .into_iter()
            .enumerate()
        {
            for k in 0..5 {
                close(v.quote_jacobian[row][k], price[k], 2e-10);
                close(v.cash_jacobian[row][k], cash[k], 2e-10);
            }
        }
    }
}

#[test]
fn unchanged_collateral_states_do_not_smooth_a_conversion_kink_or_hide_tangents() {
    use EbRollingPledgeRiskParameter::{MaintenanceThreshold, Pledge};
    let c = resolve(spec(2));
    let m = market(100., 0., 0., 0.);
    let p = model(0., 0., 0.);
    let dates = [date().add_days(1)];
    let risk = [
        MaintenanceThreshold,
        Pledge(EbPledgeRiskParameter::LiquidationHaircut),
    ];
    let mut cfg = rolling(40., 160.);
    let run = |cfg: &EbRollingPledgePideConfig, levels: &[f64]| {
        let terms = EbRollingCollateralTerms {
            observation_dates: &dates,
            share_levels: levels,
            ..terms()
        };
        roll(
            &c,
            &m,
            &p,
            EbRollingPledgeClaim::LiveConvertible,
            &terms,
            cfg,
            &risk,
        )
        .unwrap()
    };
    // A hard threshold at an unreachable node (80) cannot affect the spot at 100.
    // The control cell [90,110] never breaches, even with a cap inside the cell.
    for grid in [CbRollingSubgrid::HardNodes, CbRollingSubgrid::CellAverage] {
        cfg.rolling.subgrid = grid;
        let r = run(&cfg, &[1.]);
        close(r.dirty_value, 100., 2e-11);
        close(r.cash_component, 100., 2e-11);
        for d in r.sensitivities {
            assert_eq!(d.price, Some(0.));
            assert_eq!(d.cash_component, Some(0.));
        }
    }
    cfg.rolling.subgrid = CbRollingSubgrid::HardNodes;
    let tie = run(&cfg, &[0.8]);
    close(tie.dirty_value, 88., 2e-11);
    for d in tie.sensitivities {
        assert_eq!(d.price, None);
        assert_eq!(d.status, DeliveryDerivativeStatus::InterpolationKnot);
    }
}

#[test]
fn restoration_and_maintenance_cuts_one_ulp_apart_keep_their_own_risk() {
    use EbRollingPledgeRiskParameter::{MaintenanceThreshold, RestoreCoverage};
    let c = resolve(spec(2));
    let m = market(100., 0., 0., 0.);
    let p = model(0., 0., 0.);
    let dates = [date().add_days(1)];
    let mut cfg = rolling(40., 160.);
    cfg.rolling.subgrid = CbRollingSubgrid::CellAverage;
    let risk = [MaintenanceThreshold, RestoreCoverage];
    for restore in [0.9_f64.next_down(), 0.9, 0.9_f64.next_up()] {
        let terms = EbRollingCollateralTerms {
            observation_dates: &dates,
            share_levels: &[0.8, 0.9],
            restore_coverage: restore,
            ..terms()
        };
        let r = roll(
            &c,
            &m,
            &p,
            EbRollingPledgeClaim::LiveConvertible,
            &terms,
            &cfg,
            &risk,
        )
        .unwrap();
        // The jump from liquidation at 88 to continuation at 100 has density 1/20.
        // Its boundary is the smaller of 100*threshold/0.8 and 100*restore/0.9.
        close(r.dirty_value, 95.3, 2e-11);
        let d: Vec<_> = r.sensitivities.iter().map(|s| s.price).collect();
        if restore == 0.9 {
            assert_eq!(d, [None, None]);
        } else {
            close(
                d[0].unwrap(),
                if restore > 0.9 { -60. / 0.8 } else { 0. },
                2e-11,
            );
            close(
                d[1].unwrap(),
                if restore < 0.9 { -60. / 0.9 } else { 0. },
                2e-11,
            );
        }
    }
}
#[test]
fn equity_price_and_tangents_are_homogeneous_in_currency_units() {
    let p = model(0., 0., 0.);
    let price = |spot: f64, ratio, sigma| {
        let m = market(spot, sigma, 0., 0.);
        anchor(
            &m,
            &p,
            EbTwoNameAnchor::EquityCall {
                time: 1.,
                strike: ratio * spot,
            },
            &grid(),
            &[Spot, FlatVolatility, Carry],
        )
        .unwrap()
    };
    for ratio in [1., 1.05] {
        let unit = price(1., ratio, 0.2);
        for spot in [1e-200, 1e-10, 1e-4, 1e160, 1e200] {
            let fixed = price(spot, ratio, 0.);
            assert_eq!(fixed.dirty_value, 0.);
            let r = price(spot, ratio, 0.2);
            close(r.dirty_value / spot, unit.dirty_value, 1e-12);
            for (s, u) in r.sensitivities.iter().zip(&unit.sensitivities) {
                assert_eq!(s.status, u.status);
                if let Some(expected) = u.price {
                    let scale = if s.parameter == Spot { 1. } else { spot };
                    close(s.price.unwrap() / scale, expected, 1e-11);
                } else {
                    assert_eq!(s.price, None);
                }
            }
        }
    }
}

#[test]
fn a_concentrated_marked_shock_preserves_the_stock_martingale() {
    let m = market(100., 0.2, 0.04, 0.012);
    let mut p = EbTwoNameJumpModel {
        issuer_only_stock_loss: 0.3,
        ..model(0., 0., 0.)
    };
    let end = 0.5_f64.next_up();
    let dt = end - 0.5;
    let risk = [
        Spot,
        IssuerIntensityPillar(1),
        UnderlyingIntensityPillar(1),
        CommonIntensityPillar(1),
    ];
    for [i, e, c] in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 1.]] {
        p.intensities = EbMarkedIntensityCurve {
            end_times: vec![0.5, end, 1.],
            issuer_only: vec![0., i / dt, 0.],
            underlying_only: vec![0., e / dt, 0.],
            common: vec![0., c / dt, 0.],
        };
        let r = anchor(
            &m,
            &p,
            EbTwoNameAnchor::EquityForward { time: 1. },
            &grid(),
            &risk,
        )
        .unwrap();
        let delta = (-0.012_f64).exp();
        close(r.dirty_value, 100. * delta, 2e-10);
        close(r.sensitivities[0].price.unwrap(), delta, 2e-11);
        for s in &r.sensitivities[1..] {
            close(s.price.unwrap() / dt, 0., 2e-10);
        }
    }
}
#[test]
fn a_relative_equity_anchor_needs_no_synthetic_bond_calendar() {
    let mut m = market(100., 0.2, 0.04, 0.012);
    let p = model(0.2, 0.35, 0.08);
    let a = EbTwoNameAnchor::EquityForward { time: 1. };
    let ordinary = anchor(&m, &p, a, &grid(), &[Spot, Carry]).unwrap();
    // The full observation horizon is in range. Artificial pre-issue
    // and post-maturity dates must not constrain a relative-time payoff.
    for valuation in [
        ql_time::BitsetCalendar::START,
        ql_time::BitsetCalendar::END.add_days(-365),
    ] {
        m.valuation_date = valuation;
        m.discount_curve.reference_date = valuation;
        m.equity_surface.as_mut().unwrap().valuation_date = valuation;
        let v = anchor(&m, &p, a, &grid(), &[Spot, Carry]).unwrap();
        assert_eq!(v.dirty_value, ordinary.dirty_value);
        for (x, y) in v.sensitivities.iter().zip(&ordinary.sensitivities) {
            assert_eq!(x.price, y.price);
        }
    }
}

#[test]
fn the_atm_conversion_tie_is_independent_of_face_currency_units() {
    for amount in [100., 1e12] {
        let mut raw = spec(2);
        raw.face_per_unit = amount;
        raw.conversion.initial_price = amount;
        raw.conversion.initial_ratio = 1.0;
        let c = resolve(raw);
        let m = market(amount, 0., 0., 0.);
        let p = model(0., 0., 0.);
        let direct = price_eb_two_name_jump_delivery_with_tangents(
            &c,
            &m,
            &p,
            EbTwoNameClaim::LiveConvertible,
            &policy(),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &grid(),
            &EbTwoNameTangentRequest {
                parameters: &[Spot],
            },
        )
        .unwrap();
        let rolling = roll(
            &c,
            &m,
            &p,
            EbRollingPledgeClaim::LiveConvertible,
            &terms(),
            &rolling(amount * 0.25, amount * 1.75),
            &[EbRollingPledgeRiskParameter::Market(Spot)],
        )
        .unwrap();
        for (price, cash) in [
            (direct.dirty_value, direct.cash_component),
            (rolling.dirty_value, rolling.cash_component),
        ] {
            close(price / amount, 1., 1e-12);
            close(cash / amount, 1., 1e-12);
        }
        let d = &direct.sensitivities[0];
        let r = &rolling.sensitivities[0];
        assert_eq!(d.status, DeliveryDerivativeStatus::ExerciseTie);
        assert_eq!(r.status, DeliveryDerivativeStatus::InterpolationKnot);
        assert_eq!((d.price, r.price), (None, None));
    }
}

#[test]
fn live_pledge_recovers_share_value_separately_from_cash_in_lieu() {
    // Friday's mandatory election delivers one share plus 40 cash on Monday.
    // The issuer can default only during those three days.
    let mut raw = spec(2);
    raw.conversion.mandatory_conversion_date = Some(raw.maturity_date);
    raw.conversion.initial_price = 60.;
    raw.conversion.initial_ratio = 100. / 60.;
    raw.conversion.settlement_lag_days = 1;
    let c = resolve(raw);
    let mut p = model(0., 0., 0.);
    p.intensities = EbMarkedIntensityCurve {
        end_times: vec![2. / 365., 1.],
        issuer_only: vec![0., 365. / 3.],
        underlying_only: vec![0.; 2],
        common: vec![0.; 2],
    };
    let terms = pledge(0.9);
    let survival = (-1_f64).exp();
    let unsecured_loss = (1. - terms.pending_segregated_fraction) * (1. - survival);
    for spot in [100., 1e-14, 1e-16] {
        let v = price_eb_two_name_pledged_delivery_with_tangents(
            &c,
            &market(spot, 0., 0., 0.),
            &p,
            EbTwoNameClaim::LiveConvertible,
            &policy(),
            &terms,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &grid(),
            &EbTwoNameTangentRequest { parameters: &[] },
            &[EbPledgeRiskParameter::PendingUnsecuredRecovery],
        )
        .unwrap();
        let cash = 40. * (survival + terms.pending_fixed_cash_recovery * (1. - survival))
            + terms.pending_unsecured_recovery * spot * unsecured_loss;
        close(v.pricing.cash_component, cash, 2e-10);
        close(
            v.pricing.dirty_value,
            cash + spot * (1. - unsecured_loss),
            2e-10,
        );
        let sensitivity = &v.pledge_sensitivities[0];
        close(sensitivity.price.unwrap() / spot, unsecured_loss, 2e-11);
        close(
            sensitivity.cash_component.unwrap() / spot,
            unsecured_loss,
            2e-11,
        );
    }
}
