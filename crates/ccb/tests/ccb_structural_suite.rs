mod common;

use ccb::*;
use std::collections::{BTreeMap, BTreeSet};

fn d(month: u8, day: u8) -> Date {
    Date::from_ymd(2024, month, day).unwrap()
}

fn spec() -> ConvertibleBondSpec {
    common::base_cb_spec(
        "structural-cb",
        d(1, 2),
        d(1, 3),
        d(4, 3),
        d(1, 3),
        10.0,
        106.0,
    )
}

fn resolve(s: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    common::resolve_sse_2024(s, d(1, 3))
}

fn market(spot: f64, vol: f64, r: f64, q: f64, hazard: f64) -> ConvertibleMarketSnapshot {
    common::flat_market(
        d(1, 3),
        vec![0.25, 1.0, 2.0],
        r,
        Some(hazard),
        spot,
        vol,
        Some((1.0, q)),
    )
}

fn dilution() -> DilutionSmallBalanceConfig {
    DilutionSmallBalanceConfig {
        existing_shares: 500_000_000.0,
        current_remaining_notional: 500_000_000.0,
        balance_buckets: 9,
        tree_steps: 32,
        small_balance_threshold: 0.0,
        ..Default::default()
    }
}

fn limits() -> PriceLimitCbConfig {
    PriceLimitCbConfig {
        spot_nodes: 121,
        quadrature_nodes: 15,
        ..Default::default()
    }
}

fn bps() -> BpsResetTrapConfig {
    BpsResetTrapConfig {
        audited_bps_per_share: 10.0,
        spot_nodes: 81,
        steps_per_year: 120,
        ..Default::default()
    }
}

fn call(start: Date, end: Date, trigger: Option<TriggerRule>) -> IssuerCallWindow {
    common::issuer_call(start, end, 101.0, true, trigger)
}

fn rule(n: usize, window: usize) -> TriggerRule {
    TriggerRule {
        threshold: 1.3,
        required_days: n,
        window_days: window,
        ..Default::default()
    }
}

fn reset(date: Date) -> ResetRule {
    ResetRule {
        effective_date: date,
        lower_bound: 1.0,
        upper_bound: None,
        reset_price: 1.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "approved-reset".into(),
    }
}

fn history(contract: &mut ResolvedConvertibleBond, rule: TriggerRule, bits: &[u8]) {
    let qualifying_days = bits.iter().filter(|&&b| b == 1).count();
    contract.state.trigger_counters.push(TriggerCounterState {
        rule,
        qualifying_days,
        window_observations: bits.len(),
        active: qualifying_days >= rule.required_days,
        window_qualifying_mask: bits
            .iter()
            .map(|&bit| if bit == 1 { 3 } else { 2 })
            .collect(),
        audit: vec![],
    });
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() < tolerance,
        "{a:.14} != {b:.14}; tolerance {tolerance}"
    );
}

#[test]
fn dilution_vanishes_and_haircuts_reconcile() {
    let c = resolve(spec());
    let m = market(14.0, 0.6, 0.03, 0.01, 0.02);
    let result = price_cb_with_dilution_and_small_balance_call(
        &c,
        &m,
        &DilutionSmallBalanceConfig {
            existing_shares: 1e26,
            ..dilution()
        },
    )
    .unwrap();
    close(result.diluted_cb_price, result.undiluted_cb_price, 1e-8);
    close(
        result.undiluted_cb_price - result.diluted_cb_price,
        result.dilution_haircut + result.small_balance_call_haircut,
        1e-12,
    );
    assert!(!result.small_balance_already_active);
}

#[test]
fn dilution_and_conversion_supply_impact_are_monotone() {
    let c = resolve(spec());
    let m = market(18.0, 0.55, 0.02, 0.0, 0.0);
    let mut previous = f64::INFINITY;
    for shares in [2e9, 5e8, 1e8] {
        let r = price_cb_with_dilution_and_small_balance_call(
            &c,
            &m,
            &DilutionSmallBalanceConfig {
                existing_shares: shares,
                ..dilution()
            },
        )
        .unwrap();
        assert!(r.diluted_cb_price < previous);
        assert!(r.diluted_cb_price < r.undiluted_cb_price);
        close(r.effective_dilution_ratio, 5e8 / 10.0 / shares, 1e-14);
        previous = r.diluted_cb_price;
    }
    let plain = price_cb_with_dilution_and_small_balance_call(&c, &m, &dilution()).unwrap();
    let impact = price_cb_with_dilution_and_small_balance_call(
        &c,
        &m,
        &DilutionSmallBalanceConfig {
            supply_impact_bps_per_pct_float: 50.0,
            ..dilution()
        },
    )
    .unwrap();
    assert!(impact.diluted_cb_price < plain.diluted_cb_price);
}

#[test]
fn small_balance_overrides_soft_trigger_but_not_hard_protection_or_waiver() {
    let mut s = spec();
    s.issuer_calls
        .push(call(d(1, 3), d(1, 3), Some(rule(1, 1))));
    let m = market(12.0, 0.9, 0.02, 0.0, 0.0);
    let cfg = DilutionSmallBalanceConfig {
        existing_shares: 1e26,
        current_remaining_notional: 20e6,
        small_balance_threshold: 30e6,
        ..dilution()
    };
    let r = price_cb_with_dilution_and_small_balance_call(&resolve(s.clone()), &m, &cfg).unwrap();
    assert!(r.small_balance_already_active);
    close(r.diluted_cb_price, 120.0, 1e-9);
    assert!(r.undiluted_cb_price > r.diluted_cb_price + 1.0);
    assert!(r.small_balance_call_haircut > 1.0);
    s.issuer_calls[0].hard_protection_until = Some(d(1, 3));
    let protected =
        price_cb_with_dilution_and_small_balance_call(&resolve(s.clone()), &m, &cfg).unwrap();
    assert!(!protected.small_balance_already_active);
    close(
        protected.diluted_cb_price,
        protected.undiluted_cb_price,
        1e-8,
    );
    s.issuer_calls[0].hard_protection_until = None;
    s.issuer_calls[0].call_waivers.push(CallWaiverWindow {
        start_date: d(1, 3),
        end_date: d(1, 3),
        source_id: "waived".into(),
    });
    let waived = price_cb_with_dilution_and_small_balance_call(&resolve(s), &m, &cfg).unwrap();
    close(waived.small_balance_call_haircut, 0.0, 1e-12);
    let without_call =
        price_cb_with_dilution_and_small_balance_call(&resolve(spec()), &m, &cfg).unwrap();
    assert!(!without_call.small_balance_already_active);
    close(without_call.small_balance_call_haircut, 0.0, 1e-12);
}

#[test]
fn balance_attrition_crosses_the_call_threshold_endogenously() {
    let mut s = spec();
    s.issuer_calls.push(call(
        d(1, 31),
        d(1, 31),
        Some(TriggerRule {
            threshold: 3.0,
            ..rule(1, 1)
        }),
    ));
    let c = resolve(s);
    let m = market(12.0, 0.8, 0.02, 0.0, 0.0);
    let cfg = DilutionSmallBalanceConfig {
        existing_shares: 1e26,
        current_remaining_notional: 40e6,
        small_balance_threshold: 30e6,
        attrition_intensity: 0.0,
        balance_buckets: 17,
        ..dilution()
    };
    let stationary = price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg).unwrap();
    let attrition = price_cb_with_dilution_and_small_balance_call(
        &c,
        &m,
        &DilutionSmallBalanceConfig {
            attrition_intensity: 20.0,
            ..cfg
        },
    )
    .unwrap();
    close(stationary.small_balance_call_haircut, 0.0, 1e-10);
    assert!(attrition.small_balance_call_haircut > 0.1);
    assert!(attrition.diluted_cb_price < stationary.diluted_cb_price);
    assert!(!attrition.small_balance_already_active);
}

#[test]
fn stock_split_preserves_diluted_parity_and_input_contract() {
    let m = market(20.0, 0.0, 0.0, 0.0, 0.0);
    let cfg = DilutionSmallBalanceConfig {
        attrition_intensity: 0.0,
        ..dilution()
    };
    let base = price_cb_with_dilution_and_small_balance_call(&resolve(spec()), &m, &cfg).unwrap();
    let mut s = spec();
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: d(2, 5),
        factor: 2.0,
        source_id: "split".into(),
    });
    let c = resolve(s);
    let before = c.clone();
    let split = price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg).unwrap();
    close(base.diluted_cb_price, split.diluted_cb_price, 1e-9);
    close(split.diluted_cb_price, 200.0 / 1.1, 1e-9);
    assert_eq!(c, before);
}

#[test]
fn wide_price_limits_converge_to_the_matched_unbounded_grid() {
    let c = resolve(spec());
    let r = price_cb_with_daily_price_limits(
        &c,
        &market(11.0, 0.65, 0.03, 0.01, 0.02),
        &PriceLimitCbConfig {
            board_limit: BoardPriceLimit::Custom {
                down_limit: 0.99,
                up_limit: 5.0,
            },
            ..limits()
        },
    )
    .unwrap();
    close(r.clamped_cb_price, r.unbounded_cb_price, 0.25);
    close(
        r.price_limit_basis,
        r.clamped_cb_price - r.unbounded_cb_price,
        1e-12,
    );
    close(r.expected_call_trigger_prob, 0.0, 1e-14);
}

#[test]
fn analytic_and_actual_quadrature_martingales_are_exact_to_machine_precision() {
    let spot = 17.3;
    for (down, up) in [(0.05, 0.05), (0.1, 0.1), (0.2, 0.2), (0.03, 0.2)] {
        let cfg = PriceLimitCbConfig {
            board_limit: BoardPriceLimit::Custom {
                down_limit: down,
                up_limit: up,
            },
            ..limits()
        };
        for vol in [0.0, 0.2, 1.2, 3.0] {
            for dt in [1.0 / 252.0, 3.0 / 365.0] {
                let step = cfg.one_step_transition(0.04, 0.017, vol, dt).unwrap();
                let target = ((0.04_f64 - 0.017) * dt).exp();
                close(step.expected_gross_return() * spot, target * spot, 1e-10);
                close(
                    step.outcomes.iter().map(|x| x.probability).sum(),
                    1.0,
                    1e-14,
                );
                for node in &step.outcomes {
                    assert!(node.probability >= 0.0);
                    assert!(node.gross_return >= 1.0 - down && node.gross_return <= 1.0 + up);
                    if node.limit_locked {
                        assert!(node.gross_return == 1.0 - down || node.gross_return == 1.0 + up);
                    }
                }
                if vol > 0.0 {
                    let v = vol * dt.sqrt();
                    let a = ((1.0 - down).ln() - step.latent_log_shift) / v;
                    let b = ((1.0 + up).ln() - step.latent_log_shift) / v;
                    let analytic = (1.0 - down) * ql_math::norm_cdf(a)
                        + (step.latent_log_shift + 0.5 * v * v).exp()
                            * (ql_math::norm_cdf(b - v) - ql_math::norm_cdf(a - v))
                        + (1.0 + up) * ql_math::norm_cdf(-b);
                    close(analytic * spot, target * spot, 1e-10);
                }
            }
        }
    }
}

#[test]
fn physical_carry_is_not_silently_martingale_adjusted_and_infeasible_drift_is_rejected() {
    let cfg = PriceLimitCbConfig {
        board_limit: BoardPriceLimit::Custom {
            down_limit: 0.02,
            up_limit: 0.2,
        },
        drift_policy: TruncatedDriftPolicy::ClampedPhysicalCarry,
        ..limits()
    };
    let step = cfg
        .one_step_transition(0.03, 0.01, 2.0, 1.0 / 252.0)
        .unwrap();
    close(step.latent_log_shift, (0.02 - 2.0) / 252.0, 1e-14);
    assert!((step.expected_gross_return() - (0.02_f64 / 252.0).exp()).abs() > 0.001);
    assert!(
        limits()
            .one_step_transition(100.0, 0.0, 0.3, 1.0 / 252.0)
            .is_err()
    );
}

#[test]
fn tighter_boards_slow_a_seeded_fifteen_of_thirty_call_trigger() {
    let trigger = rule(15, 30);
    let mut s = spec();
    s.maturity_date = d(1, 5);
    s.conversion.window_end = d(1, 5);
    s.issuer_calls.push(call(d(1, 3), d(1, 5), Some(trigger)));
    let mut c = resolve(s);
    history(&mut c, trigger, &[1; 14]);
    let m = market(11.0, 2.4, 0.02, 0.0, 0.0);
    let mut results = vec![];
    for board in [
        BoardPriceLimit::StBoard5Pct,
        BoardPriceLimit::MainBoard10Pct,
        BoardPriceLimit::StarChiNext20Pct,
    ] {
        results.push(
            price_cb_with_daily_price_limits(
                &c,
                &m,
                &PriceLimitCbConfig {
                    board_limit: board,
                    spot_nodes: 241,
                    quadrature_nodes: 25,
                    ..limits()
                },
            )
            .unwrap(),
        );
    }
    for pair in results.windows(2) {
        assert!(pair[0].daily_limit_up_prob > pair[1].daily_limit_up_prob);
        assert!(pair[0].daily_limit_down_prob > pair[1].daily_limit_down_prob);
        assert!(
            pair[0].expected_call_trigger_prob < pair[1].expected_call_trigger_prob,
            "{results:?}"
        );
    }
    close(results[0].expected_call_trigger_prob, 0.0, 1e-12);
}

#[test]
fn exact_short_window_counter_expires_the_oldest_hit_not_an_arbitrary_hit() {
    let trigger = rule(2, 3);
    let mut s = spec();
    s.maturity_redemption_pct = 130.0;
    let mut protected = call(d(1, 3), d(1, 4), Some(trigger));
    protected.hard_protection_until = Some(d(1, 3));
    s.issuer_calls.push(protected);
    let mut expired = resolve(s.clone());
    history(&mut expired, trigger, &[1, 1, 0]);
    let mut retained = resolve(s);
    history(&mut retained, trigger, &[0, 1, 1]);
    let m = market(11.0, 0.0, 0.0, 0.0, 0.0);
    let a = price_cb_with_daily_price_limits(&expired, &m, &limits()).unwrap();
    let b = price_cb_with_daily_price_limits(&retained, &m, &limits()).unwrap();
    close(a.clamped_cb_price, 130.0, 1e-8);
    close(a.expected_call_trigger_prob, 0.0, 1e-14);
    close(b.clamped_cb_price, 110.0, 1e-8);
    close(b.expected_call_trigger_prob, 1.0, 1e-14);
}

#[test]
fn consecutive_trigger_counts_exchange_closes_not_weekends() {
    let trigger = rule(4, 4);
    let mut s = spec();
    s.maturity_date = d(1, 8);
    s.conversion.window_end = d(1, 8);
    s.issuer_calls.push(call(d(1, 4), d(1, 8), Some(trigger)));
    let m = market(14.0, 0.0, 0.0, 0.0, 0.0);
    let a = price_cb_with_daily_price_limits(&resolve(s.clone()), &m, &limits()).unwrap();
    close(a.expected_call_trigger_prob, 0.0, 1e-14);
    s.maturity_date = d(1, 9);
    s.conversion.window_end = d(1, 9);
    s.issuer_calls[0].end_date = d(1, 9);
    let b = price_cb_with_daily_price_limits(&resolve(s), &m, &limits()).unwrap();
    close(b.expected_call_trigger_prob, 1.0, 1e-14);
}

#[test]
fn limit_lock_haircut_only_reduces_locked_conversion_proceeds() {
    let mut s = spec();
    s.maturity_date = d(1, 4);
    s.conversion.window_start = d(1, 4);
    s.conversion.window_end = d(1, 4);
    s.conversion.mandatory_conversion_date = Some(d(1, 4));
    let cfg = PriceLimitCbConfig {
        board_limit: BoardPriceLimit::StBoard5Pct,
        limit_lock_haircut_bps: 1000.0,
        ..limits()
    };
    let m = market(10.0, 2.0, 0.03, 0.01, 0.0);
    let step = cfg
        .one_step_transition(0.03, 0.01, 2.0, 1.0 / 365.0)
        .unwrap();
    let expected = 100.0
        * (-0.03_f64 / 365.0).exp()
        * (step.expected_gross_return()
            - 0.1 * (0.95 * step.limit_down_probability + 1.05 * step.limit_up_probability));
    let result = price_cb_with_daily_price_limits(&resolve(s), &m, &cfg).unwrap();
    close(result.clamped_cb_price, expected, 1e-8);
    close(
        result.unbounded_cb_price,
        100.0 * (-0.01_f64 / 365.0).exp(),
        1e-8,
    );
}

#[test]
fn bps_floor_removes_the_reset_uplift_without_raising_the_old_strike() {
    let mut s = spec();
    s.resets.push(reset(d(1, 3)));
    let c = resolve(s);
    let m = market(5.0, 0.8, 0.03, 0.0, 0.0);
    let low = evaluate_cb_bps_reset_trap(
        &c,
        &m,
        &BpsResetTrapConfig {
            audited_bps_per_share: 0.01,
            ..bps()
        },
    )
    .unwrap();
    close(
        low.bps_constrained_price,
        low.unconstrained_reset_price,
        1e-9,
    );
    assert!(low.unconstrained_reset_price > low.no_reset_price + 1.0);
    let trapped = evaluate_cb_bps_reset_trap(&c, &m, &bps()).unwrap();
    close(trapped.bps_constrained_price, trapped.no_reset_price, 1e-9);
    close(trapped.effective_reset_floor, 10.0, 1e-14);
    close(100.0 * m.spot / trapped.effective_reset_floor, 50.0, 1e-14);
    assert!(trapped.is_currently_broken_bps);
    assert!(trapped.reset_trap_value_loss > 1.0);
    close(
        trapped.reset_trap_value_loss,
        trapped.unconstrained_reset_price - trapped.bps_constrained_price,
        1e-12,
    );
    let above_old = evaluate_cb_bps_reset_trap(
        &c,
        &m,
        &BpsResetTrapConfig {
            audited_bps_per_share: 15.0,
            ..bps()
        },
    )
    .unwrap();
    close(
        above_old.bps_constrained_price,
        above_old.no_reset_price,
        1e-9,
    );
}

#[test]
fn bps_impairment_relaxes_future_resets_and_cost_is_an_issuer_hurdle() {
    let mut s = spec();
    s.resets.push(reset(d(2, 5)));
    let c = resolve(s);
    let m = market(5.0, 0.8, 0.05, 0.0, 0.0);
    let slow = evaluate_cb_bps_reset_trap(&c, &m, &bps()).unwrap();
    let impaired = evaluate_cb_bps_reset_trap(
        &c,
        &m,
        &BpsResetTrapConfig {
            annual_impairment_drag: 10.0,
            ..bps()
        },
    )
    .unwrap();
    assert!(impaired.bps_constrained_price > slow.bps_constrained_price);
    assert!(impaired.bps_constrained_price <= impaired.unconstrained_reset_price + 1e-10);
    assert!(slow.bps_constrained_price >= slow.no_reset_price - 1e-10);
    let prohibitive = evaluate_cb_bps_reset_trap(
        &c,
        &m,
        &BpsResetTrapConfig {
            issuer_reset_cost_bps: 1e9,
            ..bps()
        },
    )
    .unwrap();
    close(
        prohibitive.bps_constrained_price,
        prohibitive.no_reset_price,
        1e-9,
    );
    close(
        prohibitive.unconstrained_reset_price,
        prohibitive.no_reset_price,
        1e-9,
    );
}

#[test]
fn no_reset_opportunities_and_declared_average_floor_are_honored() {
    let m = market(5.0, 0.6, 0.02, 0.0, 0.0);
    let absent = evaluate_cb_bps_reset_trap(&resolve(spec()), &m, &bps()).unwrap();
    close(absent.bps_constrained_price, absent.no_reset_price, 1e-12);
    close(
        absent.unconstrained_reset_price,
        absent.no_reset_price,
        1e-12,
    );
    let mut s = spec();
    let mut r = reset(d(1, 3));
    r.statutory_floor = Some(StatutoryResetFloor {
        avg_20d_spot: Some(12.0),
        ..Default::default()
    });
    s.resets.push(r);
    let declared = evaluate_cb_bps_reset_trap(&resolve(s), &m, &bps()).unwrap();
    close(declared.effective_reset_floor, 12.0, 1e-14);
    close(
        declared.unconstrained_reset_price,
        declared.no_reset_price,
        1e-9,
    );
}

#[test]
fn structural_cash_uses_supported_recovery_before_discounting() {
    let mut s = micro_spec(d(1, 5), false);
    s.credit_support.secured = true;
    s.credit_support.recovery_rate = 0.85;
    let c = resolve(s);
    let m = market(0.01, 0.0, 0.03, 0.0, 0.8);
    let expected = 100.0 * (-(0.03_f64 + 0.8 * 0.15) * 2.0 / 365.0).exp();
    let prices = [
        price_cb_with_daily_price_limits(&c, &m, &limits())
            .unwrap()
            .clamped_cb_price,
        price_cb_with_dilution_and_small_balance_call(&c, &m, &dilution())
            .unwrap()
            .diluted_cb_price,
        evaluate_cb_bps_reset_trap(&c, &m, &bps())
            .unwrap()
            .no_reset_price,
    ];
    for price in prices {
        close(price, expected, 1e-10);
    }
}

#[test]
fn structural_cash_survives_underflow_of_cumulative_survival() {
    let c = resolve(micro_spec(d(1, 5), false));
    let mut m = market(1e-8, 0.0, 0.0, 0.0, 400_000.0);
    m.credit_recovery = Some(0.99999);
    assert_eq!(m.survival_probability(1.0 / 365.0), 0.0);
    let expected = 100.0 * (-400_000.0_f64 * (1.0 - 0.99999) * 2.0 / 365.0).exp();
    let price = price_cb_with_daily_price_limits(&c, &m, &limits()).unwrap();
    close(price.clamped_cb_price, expected, 1e-10);
}

#[test]
fn structural_first_close_limit_masses_use_the_ex_dividend_reference() {
    let c = resolve(micro_spec(d(1, 4), false));
    let mut m = market(10.0, 1.0, 0.01, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: d(1, 4),
        amount: 2.0,
    });
    let result = price_cb_with_daily_price_limits(&c, &m, &limits()).unwrap();
    let forward = 10.0 * (0.01_f64 / 365.0).exp() - 2.0;
    let expected = limits()
        .one_step_transition((forward / 8.0).ln() * 365.0, 0.0, 1.0, 1.0 / 365.0)
        .unwrap();
    close(
        result.daily_limit_down_prob,
        expected.limit_down_probability,
        1e-12,
    );
    close(
        result.daily_limit_up_prob,
        expected.limit_up_probability,
        1e-12,
    );
}

#[test]
fn structural_wide_limit_still_matches_the_martingale_moment() {
    let cfg = PriceLimitCbConfig {
        board_limit: BoardPriceLimit::Custom {
            down_limit: 0.99,
            up_limit: f64::MAX,
        },
        ..limits()
    };
    let step = cfg.one_step_transition(0.0, 0.0, 1.0, 1.0).unwrap();
    close(step.expected_gross_return(), 1.0, 2e-13);
    assert!(step.outcomes.iter().all(|x| x.gross_return.is_finite()));
}

#[test]
fn structural_dilution_is_invariant_to_a_common_issue_and_share_scale() {
    let c = resolve(micro_spec(d(1, 5), false));
    let m = market(20.0, 0.15, 0.0, 0.0, 0.0);
    let price = |scale| {
        price_cb_with_dilution_and_small_balance_call(
            &c,
            &m,
            &DilutionSmallBalanceConfig {
                existing_shares: scale,
                issue_notional: scale,
                current_remaining_notional: 0.75 * scale,
                ..dilution()
            },
        )
        .unwrap()
        .diluted_cb_price
    };
    close(price(1e308), price(1e8), 1e-9);
}

#[test]
fn structural_put_indicator_excludes_common_coupon_from_exercise_price() {
    let mut s = micro_spec(d(1, 5), false);
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 3),
        payment_date: d(1, 3),
        kind: CouponKind::Fixed { rate: 0.1 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    s.holder_puts
        .push(common::holder_put(d(1, 3), d(1, 3), 120.0, false, None));
    let put =
        evaluate_cb_bps_reset_trap(&resolve(s), &market(5.0, 0.0, 0.0, 0.0, 0.0), &bps()).unwrap();
    close(put.bps_constrained_price, 120.0 + 10.0 / 365.0, 1e-9);
    assert!(put.put_exercise_indicator_at_spot);
}

#[test]
fn resolved_cashflows_credit_puts_and_default_remain_binding() {
    let mut s = spec();
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(4, 3),
        payment_date: d(4, 3),
        kind: CouponKind::Fixed { rate: 0.04 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s.clone());
    let m = market(0.1, 0.0, 0.03, 0.0, 0.05);
    let time = (d(4, 3) - d(1, 3)) as f64 / 365.0;
    let terminal: f64 = c.events_on(d(4, 3)).iter().map(|e| e.cash_amount).sum();
    let expected = terminal * (-(0.03 + 0.05 * 0.6) * time).exp();
    close(
        price_cb_with_daily_price_limits(&c, &m, &limits())
            .unwrap()
            .clamped_cb_price,
        expected,
        1e-8,
    );
    close(
        evaluate_cb_bps_reset_trap(&c, &m, &bps())
            .unwrap()
            .no_reset_price,
        expected,
        1e-8,
    );
    close(
        price_cb_with_dilution_and_small_balance_call(&c, &m, &dilution())
            .unwrap()
            .diluted_cb_price,
        expected,
        1e-8,
    );
    s.holder_puts.push(HolderPutWindow {
        start_date: d(1, 3),
        end_date: d(1, 3),
        price: 120.0,
        notice_days: 0,
        clean_price: false,
        trigger: None,
    });
    let put = evaluate_cb_bps_reset_trap(&resolve(s.clone()), &m, &bps()).unwrap();
    assert!(put.put_exercise_indicator_at_spot);
    close(put.bps_constrained_price, 120.0, 1e-9);
    s.default_terms.default_date = Some(d(1, 3));
    let defaulted = price_cb_with_daily_price_limits(&resolve(s), &m, &limits()).unwrap();
    close(defaulted.clamped_cb_price, 40.0, 1e-9);
}

#[test]
fn thirty_close_put_trigger_is_path_state_not_a_spot_only_barrier() {
    let trigger = TriggerRule {
        threshold: 0.7,
        direction: TriggerDirection::AtMost,
        ..rule(30, 30)
    };
    let mut s = spec();
    s.holder_puts.push(HolderPutWindow {
        start_date: d(1, 3),
        end_date: d(1, 4),
        price: 120.0,
        notice_days: 0,
        clean_price: false,
        trigger: Some(trigger),
    });
    let mut seeded = resolve(s.clone());
    history(&mut seeded, trigger, &[1; 29]);
    let m = market(5.0, 0.0, 0.0, 0.0, 0.0);
    let active = price_cb_with_daily_price_limits(&seeded, &m, &limits()).unwrap();
    let empty = price_cb_with_daily_price_limits(&resolve(s), &m, &limits()).unwrap();
    close(active.clamped_cb_price, 120.0, 1e-8);
    close(empty.clamped_cb_price, 106.0, 1e-8);
}

#[test]
fn invalid_financial_inputs_and_unsupported_notice_fail_with_typed_errors() {
    let c = resolve(spec());
    let m = market(10.0, 0.4, 0.02, 0.0, 0.0);
    for cfg in [
        DilutionSmallBalanceConfig {
            existing_shares: 0.0,
            ..dilution()
        },
        DilutionSmallBalanceConfig {
            attrition_intensity: f64::NAN,
            ..dilution()
        },
        DilutionSmallBalanceConfig {
            current_remaining_notional: 2e9,
            ..dilution()
        },
        DilutionSmallBalanceConfig {
            supply_impact_bps_per_pct_float: -1.0,
            ..dilution()
        },
    ] {
        assert!(matches!(
            price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg),
            Err(CbError::InvalidInput(_))
        ));
    }
    for cfg in [
        BpsResetTrapConfig {
            audited_bps_per_share: -1.0,
            ..bps()
        },
        BpsResetTrapConfig {
            audited_bps_per_share: f64::NAN,
            ..bps()
        },
        BpsResetTrapConfig {
            bps_equity_beta: 1.01,
            ..bps()
        },
        BpsResetTrapConfig {
            share_par_value: 0.0,
            ..bps()
        },
    ] {
        assert!(matches!(
            evaluate_cb_bps_reset_trap(&c, &m, &cfg),
            Err(CbError::InvalidInput(_))
        ));
    }
    for board in [
        BoardPriceLimit::Custom {
            down_limit: 1.0,
            up_limit: 0.1,
        },
        BoardPriceLimit::Custom {
            down_limit: -0.1,
            up_limit: 0.1,
        },
        BoardPriceLimit::Custom {
            down_limit: 0.1,
            up_limit: f64::NAN,
        },
    ] {
        assert!(matches!(
            price_cb_with_daily_price_limits(
                &c,
                &m,
                &PriceLimitCbConfig {
                    board_limit: board,
                    ..limits()
                }
            ),
            Err(CbError::InvalidInput(_))
        ));
    }
    let mut bad_market = m.clone();
    bad_market.spot = f64::NAN;
    assert!(price_cb_with_daily_price_limits(&c, &bad_market, &limits()).is_err());
    let mut s = spec();
    let mut with_notice = call(d(1, 3), d(1, 4), None);
    with_notice.notice_days = 2;
    s.issuer_calls.push(with_notice);
    assert!(matches!(
        price_cb_with_daily_price_limits(&resolve(s), &m, &limits()),
        Err(CbError::UnsupportedClause(_))
    ));
}

#[test]
fn conditional_reset_counter_changes_a_persistent_conversion_strike() {
    let trigger = TriggerRule {
        threshold: 0.7,
        direction: TriggerDirection::AtMost,
        ..rule(2, 2)
    };
    let mut s = spec();
    s.maturity_date = d(1, 8);
    s.conversion.window_end = d(1, 8);
    s.conversion.window_start = d(1, 5);
    let mut r = reset(d(1, 4));
    r.trigger = Some(trigger);
    s.resets.push(r);
    let mut seeded = resolve(s.clone());
    history(&mut seeded, trigger, &[1]);
    let m = market(5.0, 0.0, 0.0, 0.0, 0.0);
    let active = price_cb_with_daily_price_limits(&seeded, &m, &limits()).unwrap();
    let inactive = price_cb_with_daily_price_limits(&resolve(s), &m, &limits()).unwrap();
    close(active.clamped_cb_price, 500.0, 1e-8);
    close(inactive.clamped_cb_price, 106.0, 1e-8);
}

#[test]
fn long_window_count_closure_conserves_mass_and_uses_count_over_window_expiry() {
    let trigger = rule(15, 30);
    let mut s = spec();
    s.maturity_redemption_pct = 150.0;
    s.issuer_calls.push(call(d(1, 3), d(1, 4), Some(trigger)));
    let mut c = resolve(s);
    let mut bits = vec![1; 14];
    bits.extend([0; 16]);
    history(&mut c, trigger, &bits);
    let result =
        price_cb_with_daily_price_limits(&c, &market(14.0, 0.0, 0.0, 0.0, 0.0), &limits()).unwrap();
    // This deliberately tests the disclosed count closure, not an exact 30-bit history.
    close(result.expected_call_trigger_prob, 16.0 / 30.0, 1e-12);
    close(
        result.clamped_cb_price,
        (140.0 * 16.0 + 150.0 * 14.0) / 30.0,
        1e-8,
    );
}

#[test]
fn corporate_dividend_is_not_double_counted_and_zero_stock_is_absorbing() {
    let mut s = spec();
    s.maturity_date = d(1, 5);
    s.conversion.window_start = d(1, 5);
    s.conversion.window_end = d(1, 5);
    s.conversion.mandatory_conversion_date = Some(d(1, 5));
    s.corporate_actions.push(CorporateAction::Dividend {
        ex_date: d(1, 4),
        amount_per_share: 1.0,
        source_id: "cash-dividend".into(),
    });
    let mut m = market(10.0, 0.0, 0.0, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: d(1, 4),
        amount: 1.0,
    });
    let adjusted = price_cb_with_daily_price_limits(&resolve(s.clone()), &m, &limits()).unwrap();
    close(adjusted.clamped_cb_price, 100.0, 1e-8);
    s.corporate_actions.clear();
    m.dividends[0].amount = 10.0;
    let zero = price_cb_with_daily_price_limits(&resolve(s), &m, &limits()).unwrap();
    close(zero.clamped_cb_price, 0.0, 1e-12);
}

#[test]
fn bps_beta_tracks_stress_but_share_par_remains_a_hard_floor() {
    let mut s = spec();
    s.maturity_redemption_pct = 70.0;
    s.resets.push(reset(d(2, 5)));
    let c = resolve(s);
    let m = market(5.0, 0.0, 0.0, 1.0, 0.0);
    let cfg = BpsResetTrapConfig {
        audited_bps_per_share: 7.0,
        spot_nodes: 161,
        ..bps()
    };
    let fixed = evaluate_cb_bps_reset_trap(&c, &m, &cfg).unwrap();
    let coupled = evaluate_cb_bps_reset_trap(
        &c,
        &m,
        &BpsResetTrapConfig {
            bps_equity_beta: 1.0,
            ..cfg.clone()
        },
    )
    .unwrap();
    close(fixed.bps_constrained_price, 70.0, 1e-6);
    assert!(coupled.bps_constrained_price > fixed.bps_constrained_price + 1.0);
    close(coupled.bps_constrained_price, 100.0 * 5.0 / 7.0, 0.15);
    let par_trap = evaluate_cb_bps_reset_trap(
        &c,
        &m,
        &BpsResetTrapConfig {
            bps_equity_beta: 1.0,
            share_par_value: 8.0,
            ..cfg
        },
    )
    .unwrap();
    close(
        par_trap.bps_constrained_price,
        par_trap.no_reset_price,
        1e-6,
    );
}

#[test]
fn unbounded_grid_refines_toward_a_european_cash_plus_call_oracle() {
    let mut s = spec();
    s.conversion.window_start = s.maturity_date;
    s.maturity_redemption_pct = 100.0;
    let c = resolve(s);
    let m = market(10.0, 0.4, 0.03, 0.01, 0.0);
    let t = (c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0;
    let exact = 100.0 * (-0.03 * t).exp()
        + 10.0 * ql_vol::black_scholes_price(10.0, 10.0, 0.4, t, 0.03, 0.01, true);
    let cfg = PriceLimitCbConfig {
        board_limit: BoardPriceLimit::Custom {
            down_limit: 0.99,
            up_limit: 5.0,
        },
        quadrature_nodes: 21,
        ..limits()
    };
    let coarse = price_cb_with_daily_price_limits(
        &c,
        &m,
        &PriceLimitCbConfig {
            spot_nodes: 81,
            ..cfg.clone()
        },
    )
    .unwrap();
    let fine = price_cb_with_daily_price_limits(
        &c,
        &m,
        &PriceLimitCbConfig {
            spot_nodes: 401,
            ..cfg
        },
    )
    .unwrap();
    assert!((fine.unbounded_cb_price - exact).abs() < (coarse.unbounded_cb_price - exact).abs());
    close(fine.unbounded_cb_price, exact, 0.2);
}

#[test]
fn structural_quadrature_recovers_the_standard_normal_twelfth_moment() {
    // At zero log drift the standardized log returns are Gaussian quadrature nodes.
    // These limits are over 36 sigma from the center, with negligible tail moments.
    for n in 7..=64 {
        let cfg = PriceLimitCbConfig {
            board_limit: BoardPriceLimit::Custom {
                down_limit: 0.9999,
                up_limit: 1e5,
            },
            drift_policy: TruncatedDriftPolicy::ClampedPhysicalCarry,
            quadrature_nodes: n,
            ..limits()
        };
        let step = cfg.one_step_transition(0.03125, 0.0, 0.25, 1.0).unwrap();
        let twelfth = step
            .outcomes
            .iter()
            .map(|x| x.probability * (x.gross_return.ln() / 0.25).powi(12))
            .sum::<f64>();
        assert!(
            (twelfth / 10395.0 - 1.0).abs() < 4e-14,
            "n={n}, moment={twelfth}"
        );
    }
}

#[test]
fn high_order_hermite_rule_preserves_the_lognormal_second_moment() {
    let cfg = PriceLimitCbConfig {
        board_limit: BoardPriceLimit::Custom {
            down_limit: 0.99999,
            up_limit: 1000.0,
        },
        quadrature_nodes: 64,
        ..limits()
    };
    let step = cfg.one_step_transition(0.03, 0.01, 0.4, 0.02).unwrap();
    let second: f64 = step
        .outcomes
        .iter()
        .map(|x| x.probability * x.gross_return.powi(2))
        .sum();
    close(second, ((2.0 * 0.02 + 0.4_f64.powi(2)) * 0.02).exp(), 1e-12);
}

#[test]
fn unconditional_root_reset_is_not_lost_by_the_balance_grid() {
    let mut s = spec();
    let mut r = reset(d(1, 3));
    r.reset_price = 5.0;
    s.resets.push(r);
    s.conversion.window_start = d(2, 5);
    let cfg = DilutionSmallBalanceConfig {
        existing_shares: 1e26,
        attrition_intensity: 0.0,
        ..dilution()
    };
    let result = price_cb_with_dilution_and_small_balance_call(
        &resolve(s),
        &market(10.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
    )
    .unwrap();
    close(result.diluted_cb_price, 200.0, 1e-9);
}

#[test]
fn a_new_call_window_cannot_reuse_pre_window_hits() {
    let mut s = spec();
    s.maturity_date = d(1, 9);
    s.conversion.window_end = d(1, 9);
    s.maturity_redemption_pct = 150.0;
    s.issuer_calls
        .push(call(d(1, 8), d(1, 9), Some(rule(3, 3))));
    let result =
        price_cb_with_daily_price_limits(&resolve(s), &market(14.0, 0.0, 0.0, 0.0, 0.0), &limits())
            .unwrap();
    close(result.expected_call_trigger_prob, 0.0, 1e-12);
    close(result.clamped_cb_price, 150.0, 1e-8);
}

#[test]
fn partial_redemption_preserves_cash_and_remaining_conversion_principal() {
    let mut s = spec();
    s.conversion.window_start = s.maturity_date;
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(2, 5),
            fraction: 0.4,
            source_id: "redemption".into(),
        });
    let c = resolve(s);
    let debt =
        price_cb_with_daily_price_limits(&c, &market(0.1, 0.0, 0.0, 0.0, 0.0), &limits()).unwrap();
    close(debt.clamped_cb_price, 40.0 + 60.0 * 1.06, 1e-8);
    let equity =
        price_cb_with_daily_price_limits(&c, &market(30.0, 0.0, 0.0, 0.0, 0.0), &limits()).unwrap();
    close(equity.clamped_cb_price, 40.0 + 60.0 / 10.0 * 30.0, 1e-8);
    assert!(matches!(
        price_cb_with_dilution_and_small_balance_call(
            &c,
            &market(10.0, 0.2, 0.0, 0.0, 0.0),
            &dilution()
        ),
        Err(CbError::UnsupportedClause(_))
    ));
}

#[test]
fn price_limit_put_scales_on_the_adjusted_amortization_date() {
    let m = market(6.0, 0.0, 0.0, 0.0, 0.0);
    for effective_date in [d(1, 6), d(1, 8)] {
        let mut s = micro_spec(d(1, 12), false);
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date,
                fraction: 0.25,
                source_id: "partial".into(),
            });
        s.holder_puts
            .push(common::holder_put(d(1, 8), d(1, 8), 120.0, false, None));
        let r = price_cb_with_daily_price_limits(&resolve(s), &m, &limits()).unwrap();
        close(r.clamped_cb_price, 25.0 + 0.75 * 120.0, 1e-8);
    }
}

#[test]
fn historical_dilution_is_conserved_across_unconditional_resets() {
    let m = market(20.0, 0.0, 0.0, 0.0, 0.0);
    let cfg = DilutionSmallBalanceConfig {
        attrition_intensity: 0.0,
        ..dilution()
    };
    let base = price_cb_with_dilution_and_small_balance_call(&resolve(spec()), &m, &cfg).unwrap();
    close(base.diluted_cb_price, 100.0 / 10.0 * 20.0 / 1.1, 1e-9);
    for date in [d(1, 3), d(2, 5)] {
        let mut s = spec();
        let mut r = reset(date);
        r.reset_price = 5.0;
        s.resets.push(r);
        let c = resolve(s);
        let result = price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg).unwrap();
        close(result.effective_dilution_ratio, 0.1, 1e-14);
        close(result.diluted_cb_price, 100.0 / 5.0 * 20.0 / 1.1, 1e-9);
        if date > d(1, 3) {
            assert!(matches!(
                price_cb_with_dilution_and_small_balance_call(&c, &m, &dilution()),
                Err(CbError::UnsupportedClause(_))
            ));
        }
    }
}

#[test]
fn small_balance_call_is_strict_and_interpolation_does_not_cross_its_boundary() {
    let mut s = spec();
    s.maturity_redemption_pct = 150.0;
    s.issuer_calls
        .push(call(d(1, 3), d(1, 4), Some(rule(1, 1))));
    let c = resolve(s);
    let m = market(12.0, 0.0, 0.0, 0.0, 0.0);
    for (remaining, active) in [
        (29_999_999.0, true),
        (30_000_000.0, false),
        (30_000_001.0, false),
    ] {
        let cfg = DilutionSmallBalanceConfig {
            existing_shares: 1e26,
            current_remaining_notional: remaining,
            small_balance_threshold: 30_000_000.0,
            attrition_intensity: 0.0,
            balance_buckets: 4,
            ..dilution()
        };
        let r = price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg).unwrap();
        assert_eq!(r.small_balance_already_active, active);
        close(r.diluted_cb_price, if active { 120.0 } else { 150.0 }, 1e-9);
        // Attrition moves the next-date balance into an interpolation interval
        // only one yuan below/above the threshold, even on a coarse grid.
        let next_balance = 29_999_999.0;
        let crossed = price_cb_with_dilution_and_small_balance_call(
            &c,
            &m,
            &DilutionSmallBalanceConfig {
                attrition_intensity: (remaining / next_balance).ln().max(0.0) * 365.0,
                ..cfg
            },
        )
        .unwrap();
        close(crossed.diluted_cb_price, 120.0, 1e-8);
    }
}

#[test]
fn supplied_statutory_reset_references_replace_spot_proxies() {
    let mut s = spec();
    let mut r = reset(d(1, 3));
    r.reset_price = 8.0;
    r.statutory_floor = Some(StatutoryResetFloor {
        avg_20d_spot: Some(7.0),
        prev_1d_spot: Some(8.0),
        audited_bps: Some(6.0),
        par_floor: Some(1.0),
    });
    s.resets.push(r);
    let m = market(12.0, 0.0, 0.0, 0.0, 0.0);
    let cfg = BpsResetTrapConfig {
        audited_bps_per_share: 6.0,
        ..bps()
    };
    let result = evaluate_cb_bps_reset_trap(&resolve(s.clone()), &m, &cfg).unwrap();
    close(result.effective_reset_floor, 8.0, 1e-12);
    close(result.no_reset_price, 120.0, 1e-9);
    close(result.bps_constrained_price, 150.0, 1e-9);
    for missing_ma in [true, false] {
        let mut missing = s.clone();
        let legal = missing.resets[0].statutory_floor.as_mut().unwrap();
        if missing_ma {
            legal.avg_20d_spot = None;
        } else {
            legal.prev_1d_spot = None;
        }
        let fallback = evaluate_cb_bps_reset_trap(&resolve(missing), &m, &cfg).unwrap();
        close(fallback.effective_reset_floor, 12.0, 1e-12);
        close(fallback.bps_constrained_price, 120.0, 1e-9);
    }
}

#[test]
fn excessive_seeded_trigger_rules_return_resource_limit_without_overflow() {
    let mut s = spec();
    let rules: Vec<_> = (0..9)
        .map(|i| TriggerRule {
            threshold: 1.1 + i as f64 * 0.1,
            ..rule(252, 252)
        })
        .collect();
    s.issuer_calls.push(call(d(1, 3), d(1, 4), Some(rules[0])));
    let mut c = resolve(s);
    let event = c
        .event_book
        .events
        .iter()
        .find(|event| matches!(event.kind, EventKind::IssuerCall { .. }))
        .unwrap()
        .clone();
    for (index, &rule) in rules.iter().enumerate().skip(1) {
        c.spec
            .spec
            .issuer_calls
            .push(call(d(1, 3), d(1, 4), Some(rule)));
        let mut extra = event.clone();
        extra.source_id = format!("additional-rule-{index}");
        if let EventKind::IssuerCall { trigger, .. } = &mut extra.kind {
            *trigger = Some(rule);
        }
        c.event_book.events.push(extra);
    }
    for rule in rules {
        history(&mut c, rule, &[1; 252]);
    }
    assert!(matches!(
        price_cb_with_daily_price_limits(&c, &market(12.0, 0.2, 0.0, 0.0, 0.0), &limits()),
        Err(CbError::ResourceLimit(_))
    ));
}

#[test]
fn incremental_conversion_capital_is_injected_once_in_the_public_rollback() {
    // The former inline-only oracle now exercises the actual public solver.
    let mut s = spec();
    s.maturity_date = d(1, 4);
    s.conversion.window_end = d(1, 4);
    s.maturity_redemption_pct = 100.0;
    let c = resolve(s);
    let dt = 1.0 / 365.0;
    let m = market(20.0, 0.0, 0.0, -1.2_f64.ln() / dt, 0.0);
    let cfg = DilutionSmallBalanceConfig {
        existing_shares: 500e6,
        issue_notional: 1e9,
        current_remaining_notional: 1e9,
        attrition_intensity: 2.0_f64.ln() / dt,
        balance_buckets: 3,
        tree_steps: 1,
        small_balance_threshold: 0.0,
        supply_impact_bps_per_pct_float: 0.0,
    };
    let report = price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg).unwrap();
    let expected_spot = (500e6 * 24.0 + 500e6) / (500e6 + 50e6);
    close(report.diluted_cb_price, 10.0 * expected_spot, 1e-8);
    let stationary = price_cb_with_dilution_and_small_balance_call(
        &c,
        &m,
        &DilutionSmallBalanceConfig {
            attrition_intensity: 0.0,
            ..cfg.clone()
        },
    )
    .unwrap();
    close(stationary.diluted_cb_price, 240.0, 1e-8);
    // Historical issuance is already in the denominator and raises no new cash.
    let history = price_cb_with_dilution_and_small_balance_call(
        &c,
        &m,
        &DilutionSmallBalanceConfig {
            current_remaining_notional: 500e6,
            attrition_intensity: 0.0,
            ..cfg
        },
    )
    .unwrap();
    close(history.diluted_cb_price, 240.0 / 1.1, 1e-8);
}

fn micro_spec(end: Date, eb: bool) -> ConvertibleBondSpec {
    let mut s = spec();
    s.instrument_class = if eb {
        InstrumentClass::Exchangeable
    } else {
        InstrumentClass::PublicOffering
    };
    s.maturity_date = end;
    s.conversion.window_end = end;
    s.maturity_redemption_pct = 100.0;
    s
}

fn pledge() -> EbPledgeLockupConfig {
    EbPledgeLockupConfig {
        lattice_steps: 1,
        ..Default::default()
    }
}

fn notice() -> RedemptionNoticeWindowConfig {
    RedemptionNoticeWindowConfig {
        notice_trade_sessions: 0,
        notice_conversion_sessions: 2,
        payment_settlement_sessions: 1,
        redemption_cash_override: Some(100.0),
        t1_delivery_lag_sessions: 0,
        ..Default::default()
    }
}

#[test]
fn pledge_release_preserves_monetary_and_full_exchange_coverage() {
    let mut cfg = ExchangeablePledgeSpec {
        pledged_shares: 10.0,
        escrow_cash: 100.0,
        spot_price: 30.0,
        conversion_price: 10.0,
        outstanding_principal: 100.0,
        unpaid_interest_reserve: 0.0,
        initial_coverage_ratio: 1.3,
        warning_coverage_ratio: 1.2,
        maintenance_coverage_ratio: 1.1,
        top_up_target_ratio: 1.3,
        equity_volatility: 0.2,
        risk_free_rate: 0.0,
        dividend_yield: 0.0,
        horizon_years: 1.0,
    };
    for (shares, release) in [(10.0, 0.0), (13.0, 3.0), (8.0, 0.0)] {
        cfg.pledged_shares = shares;
        let r = evaluate_exchangeable_bond_pledge_coverage(&cfg).unwrap();
        close(r.releasable_excess_shares, release, 1e-12);
        assert!(
            (shares - release) * cfg.spot_price + cfg.escrow_cash
                >= cfg.initial_coverage_ratio * cfg.outstanding_principal
        );
        assert!(shares - release >= (cfg.outstanding_principal / cfg.conversion_price).min(shares));
    }
    cfg.pledged_shares = 20.0;
    cfg.escrow_cash = 0.0;
    cfg.spot_price = 7.0;
    close(
        evaluate_exchangeable_bond_pledge_coverage(&cfg)
            .unwrap()
            .releasable_excess_shares,
        10.0 / 7.0,
        1e-12,
    );
}

#[test]
fn pledge_waterfall_excludes_locked_stock_and_legacy_secured_uplift() {
    let mut s = micro_spec(d(1, 5), true);
    s.credit_support.secured = true;
    let c = resolve(s);
    let cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 4.0,
        restricted_pledged_shares: 5.0,
        restricted_covenant_weight: 0.5,
        collateral_cash: 10.0,
        cure_sessions: 0,
        liquidation_haircut: 0.2,
        ..pledge()
    };
    let r = price_eb_with_pledge_and_lockup(&c, &market(10.0, 0.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    // 10 cash + 4*10*80% sale + 40% unsecured deficiency, not R+25%(1-R).
    close(r.pledge_protected_price, 65.2, 1e-12);
    close(r.unsecured_eb_price, 40.0, 1e-12);
    close(r.no_topup_eb_price, 65.2, 1e-12);
    close(r.lockup_illiquidity_discount, 24.0, 1e-12);
    close(r.collateral_protection_uplift, 25.2, 1e-12);
    close(r.effective_recovery_rate, 0.652, 1e-12);
    assert_eq!(r.liquidation_breach_probability, 1.0);
    assert_eq!(r.expected_cure_topup_value, 0.0);
}

#[test]
fn pledge_finite_capacity_is_consumed_across_cure_sessions_not_substeps() {
    let mut s = micro_spec(d(1, 5), true);
    s.conversion.window_start = d(1, 5);
    let c = resolve(s);
    let m = market(10.0, 0.0, 0.0, -(0.8_f64).ln() * 365.0, 0.0);
    let mut cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 11.0,
        sponsor_free_cash: 20.0,
        cure_sessions: 1,
        liquidation_haircut: 0.0,
        ..pledge()
    };
    let r = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
    // First breach consumes all 20. On the next close the assets are 70.4+20.
    close(r.expected_cure_topup_value, 20.0, 1e-10);
    close(r.pledge_protected_price, 90.4 + 0.4 * 9.6, 1e-10);
    close(r.no_topup_eb_price, 70.4 + 0.4 * 29.6, 1e-10);
    assert_eq!(r.liquidation_breach_probability, 1.0);
    cfg.lattice_steps = 4;
    let refined = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
    close(
        refined.pledge_protected_price,
        r.pledge_protected_price,
        1e-10,
    );
    close(refined.expected_cure_topup_value, 20.0, 1e-10);
    cfg.sponsor_free_cash = 0.0;
    cfg.sponsor_free_shares = 2.5; // At the first breach these shares are worth 20.
    let shares = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
    close(shares.expected_cure_topup_value, 20.0, 1e-10);
    close(shares.pledge_protected_price, 86.4 + 0.4 * 13.6, 1e-10);
}

#[test]
fn pledge_locked_shares_are_not_deliverable_until_the_unlock_close() {
    let c = resolve(micro_spec(d(1, 5), true));
    let m = market(20.0, 0.0, 0.0, 0.0, 0.0);
    let mut cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 0.0,
        restricted_pledged_shares: 10.0,
        restricted_covenant_weight: 1.0,
        collateral_cash: 100.0,
        ..pledge()
    };
    let locked = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
    close(locked.pledge_protected_price, 100.0, 1e-12);
    close(locked.lockup_illiquidity_discount, 100.0, 1e-12);
    for date in [d(1, 3), d(1, 5)] {
        cfg.restricted_unlock_date = Some(date);
        let r = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
        close(r.pledge_protected_price, 200.0, 1e-12);
        close(r.lockup_illiquidity_discount, 0.0, 1e-12);
    }
    cfg.restricted_unlock_date = Some(d(1, 8));
    assert_eq!(
        price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap(),
        locked
    );
}

#[test]
fn pledge_sponsor_default_preserves_stock_and_caps_explicit_recovery() {
    let mut s = micro_spec(d(1, 4), true);
    s.conversion.window_start = s.maturity_date;
    s.conversion.initial_price = 1000.0;
    s.conversion.initial_ratio = 0.1;
    let c = resolve(s);
    let mut cfg = EbPledgeLockupConfig {
        sponsor_hazard_rate: 10.0,
        equity_drop_on_sponsor_default: 0.8,
        ..pledge()
    };
    let q = (-10.0_f64 / 365.0).exp();
    let m = market(10.0, 0.0, 0.0, 0.0, 0.0);
    let r = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
    // E[S_next] = q*S_survive + (1-q)*20%*S_survive = S_today.
    let stock_mass = q + (1.0 - q) * 0.2;
    let sale = 23.4 / stock_mass;
    let recovery = sale + 0.4 * (100.0 - sale);
    close(
        r.pledge_protected_price,
        100.0 * q + recovery * (1.0 - q),
        1e-10,
    );
    close(r.unsecured_eb_price, 100.0 * q + 40.0 * (1.0 - q), 1e-10);
    close(r.effective_recovery_rate, recovery / 100.0, 1e-12);
    assert_eq!(r.liquidation_breach_probability, 0.0);
    cfg.equity_drop_on_sponsor_default = 0.0;
    close(
        price_eb_with_pledge_and_lockup(&c, &m, &cfg)
            .unwrap()
            .pledge_protected_price,
        100.0,
        1e-10,
    );
    for recovery in [0.0, 1.0] {
        let mut m = m.clone();
        m.credit_recovery = Some(recovery);
        let r = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
        close(
            r.unsecured_eb_price,
            100.0 * (q + recovery * (1.0 - q)),
            1e-10,
        );
        assert!(r.effective_recovery_rate <= 1.0);
    }
}

#[test]
fn structural_conversion_uses_election_principal_until_the_ex_date() {
    let m = market(14., 0., 0., 0., 0.);
    let cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 20.,
        collateral_cash: 500.,
        ..pledge()
    };
    // At one currency unit per day on full face, a later payment cannot halve today's accrual.
    for (exercise, repayment, expected) in [(8, 9, 146.), (8, 8, 123.), (9, 8, 120.), (10, 8, 124.)]
    {
        let mut s = micro_spec(d(1, 10), true);
        s.conversion.window_start = d(1, exercise);
        s.conversion.window_end = d(1, exercise);
        s.conversion.accrued_interest = true;
        s.coupons.push(CouponPeriod {
            start_date: s.issue_date,
            end_date: s.maturity_date,
            payment_date: s.maturity_date,
            kind: CouponKind::Fixed { rate: 3.65 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 1,
            fixing_date: None,
        });
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(1, repayment),
                fraction: 0.5,
                source_id: "half".into(),
            });
        let eb = price_eb_with_pledge_and_lockup(&resolve(s.clone()), &m, &cfg).unwrap();
        s.instrument_class = InstrumentClass::PublicOffering;
        let c = resolve(s);
        let limit = price_cb_with_daily_price_limits(&c, &m, &limits()).unwrap();
        let trap = evaluate_cb_bps_reset_trap(&c, &m, &bps()).unwrap();
        for price in [
            eb.pledge_protected_price,
            limit.clamped_cb_price,
            trap.no_reset_price,
        ] {
            close(price, expected, 1e-10);
        }
    }
}

#[test]
fn pledge_amortization_and_final_coupon_are_paid_exactly_once() {
    let mut s = micro_spec(d(1, 5), true);
    s.conversion.window_start = s.maturity_date;
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.5,
            source_id: "amortization".into(),
        });
    let cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 0.0,
        collateral_cash: 130.0,
        ..pledge()
    };
    let m = market(1.0, 0.0, 0.0, 0.0, 20.0);
    let r = price_eb_with_pledge_and_lockup(&resolve(s.clone()), &m, &cfg).unwrap();
    let q = (-20.0_f64 / 365.0).exp();
    close(r.pledge_protected_price, 100.0, 1e-10);
    close(
        r.unsecured_eb_price,
        50.0 * q + 50.0 * q * q + 40.0 * (1.0 - q) + 20.0 * (q - q * q),
        1e-10,
    );
    s.corporate_actions.clear();
    s.maturity_redemption_pct = 106.0;
    s.final_coupon_included_in_redemption = true;
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 5),
        payment_date: d(1, 5),
        kind: CouponKind::Fixed { rate: 0.05 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let r = price_eb_with_pledge_and_lockup(&resolve(s), &market(1.0, 0.0, 0.0, 0.0, 0.0), &cfg)
        .unwrap();
    close(r.pledge_protected_price, 106.0, 1e-12);
}

#[test]
fn pledge_dividend_modes_conserve_entitlements_and_reconcile_sources() {
    let mut s = micro_spec(d(1, 4), true);
    s.conversion.window_start = s.maturity_date;
    s.corporate_actions.push(CorporateAction::Dividend {
        ex_date: d(1, 4),
        amount_per_share: 1.0,
        source_id: "dividend".into(),
    });
    let c = resolve(s);
    let mut m = market(20.0, 0.0, 0.0, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: d(1, 4),
        amount: 1.0,
    });
    let mut cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 20.0,
        ..pledge()
    };
    for (mode, expected) in [
        (EbDividendPassThroughMode::ConversionPriceAdjust, 200.0),
        (EbDividendPassThroughMode::EscrowInCollateral, 190.0),
        (EbDividendPassThroughMode::PassThroughToHolder, 210.0),
    ] {
        cfg.dividend_mode = mode;
        let r = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
        close(r.pledge_protected_price, expected, 1e-10);
        close(r.pledge_protected_price, r.no_topup_eb_price, 1e-12);
        close(r.pledge_protected_price, r.unsecured_eb_price, 1e-12);
    }
    m.dividends[0].amount = 2.0;
    assert!(price_eb_with_pledge_and_lockup(&c, &m, &cfg).is_err());
}

#[test]
fn notice_is_irrevocable_and_last_trade_does_not_end_conversion() {
    let mut s = micro_spec(d(1, 12), false);
    s.maturity_redemption_pct = 150.0; // Revoking the notice would restore this larger claim.
    s.issuer_calls
        .push(call(d(1, 3), d(1, 10), Some(rule(1, 1))));
    let c = resolve(s);
    let cfg = notice();
    let low = market(5.0, 0.0, 0.0, 0.0, 0.0);
    let r = evaluate_cb_redemption_notice_window(&c, &low, &cfg).unwrap();
    close(r.irrevocable_notice_price, 100.0, 1e-12);
    assert_eq!(
        (
            r.forced_conversion_probability,
            r.redemption_cash_probability
        ),
        (0.0, 1.0)
    );
    assert!(
        evaluate_cb_redemption_notice_window(
            &c,
            &low,
            &RedemptionNoticeWindowConfig {
                already_announced: false,
                ..cfg.clone()
            }
        )
        .is_err()
    );
    let rising = market(9.0, 0.0, 0.0, -(1.1_f64).ln() * 365.0, 0.0);
    let r = evaluate_cb_redemption_notice_window(&c, &rising, &cfg).unwrap();
    close(r.irrevocable_notice_price, 108.9, 1e-10); // Friday conversion after Wednesday last trade.
    assert_eq!(r.forced_conversion_probability, 1.0);
    let later_trade = evaluate_cb_redemption_notice_window(
        &c,
        &rising,
        &RedemptionNoticeWindowConfig {
            notice_trade_sessions: 2,
            ..cfg.clone()
        },
    )
    .unwrap();
    assert_eq!(r, later_trade);
    let cutoff = evaluate_cb_redemption_notice_window(
        &c,
        &rising,
        &RedemptionNoticeWindowConfig {
            notice_conversion_sessions: 0,
            ..cfg
        },
    )
    .unwrap();
    close(cutoff.irrevocable_notice_price, 100.0, 1e-10);
}

#[test]
fn notice_post_conversion_cash_is_defaultable_until_payment() {
    let c = resolve(micro_spec(d(1, 12), false));
    let cfg = RedemptionNoticeWindowConfig {
        notice_conversion_sessions: 0,
        payment_settlement_sessions: 2,
        ..notice()
    };
    let r =
        evaluate_cb_redemption_notice_window(&c, &market(0.1, 0.0, 0.0, 0.0, 20.0), &cfg).unwrap();
    let q = (-20.0_f64 * 2.0 / 365.0).exp();
    close(
        r.irrevocable_notice_price,
        100.0 * (q + 0.4 * (1.0 - q)),
        1e-10,
    );
    close(r.redemption_cash_probability, q, 1e-12);
    assert_eq!(r.forced_conversion_probability, 0.0);
    close(r.bs_notice_proxy_price, 100.0, 1e-12);
    close(
        r.notice_path_dependency_gap,
        r.irrevocable_notice_price - 100.0,
        1e-12,
    );
}

#[test]
fn notice_t_plus_one_is_a_defaultable_delivery_claim_over_the_weekend() {
    let c = resolve_contract(
        micro_spec(d(1, 12), false).validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        d(1, 5),
        None,
    )
    .unwrap();
    let mut m = market(20.0, 0.0, 0.0, 0.0, 20.0);
    m.valuation_date = d(1, 5);
    m.discount_curve.reference_date = d(1, 5);
    m.credit_curve.as_mut().unwrap().reference_date = d(1, 5);
    m.equity_surface.as_mut().unwrap().valuation_date = d(1, 5);
    let cfg = RedemptionNoticeWindowConfig {
        notice_conversion_sessions: 0,
        t1_delivery_lag_sessions: 1,
        conversion_supply_impact_bps: 100.0,
        ..notice()
    };
    let r = evaluate_cb_redemption_notice_window(&c, &m, &cfg).unwrap();
    let delivery = 200.0 * (0.4 + 0.6 * (-20.0_f64 * 3.0 / 365.0).exp());
    close(r.irrevocable_notice_price, 0.99 * delivery, 1e-10);
    close(r.t1_delivery_execution_value, delivery - 200.0, 1e-10);
    close(r.supply_impact_haircut, 0.01 * delivery, 1e-10);
    assert_eq!(r.forced_conversion_probability, 1.0);
    assert_eq!(r.redemption_cash_probability, 0.0);
}

#[test]
fn microstructure_validation_and_exact_path_budgets_are_explicit() {
    let c = resolve(micro_spec(d(1, 5), true));
    let m = market(10.0, 0.2, 0.0, 0.0, 0.0);
    for cfg in [
        EbPledgeLockupConfig {
            sponsor_free_cash: -1.0,
            ..pledge()
        },
        EbPledgeLockupConfig {
            liquidation_haircut: f64::NAN,
            ..pledge()
        },
        EbPledgeLockupConfig {
            restricted_covenant_weight: 1.1,
            ..pledge()
        },
        EbPledgeLockupConfig {
            topup_target_ratio: 1.0,
            ..pledge()
        },
        EbPledgeLockupConfig {
            lattice_steps: 0,
            ..pledge()
        },
    ] {
        assert!(price_eb_with_pledge_and_lockup(&c, &m, &cfg).is_err());
    }
    let long = resolve(micro_spec(d(2, 5), true));
    assert!(matches!(
        price_eb_with_pledge_and_lockup(
            &long,
            &m,
            &EbPledgeLockupConfig {
                collateral_cash: 1000.0,
                ..pledge()
            }
        ),
        Err(CbError::ResourceLimit(_))
    ));
    for cfg in [
        RedemptionNoticeWindowConfig {
            notice_trade_sessions: 3,
            ..notice()
        },
        RedemptionNoticeWindowConfig {
            redemption_cash_override: Some(f64::NAN),
            ..notice()
        },
        RedemptionNoticeWindowConfig {
            conversion_supply_impact_bps: 10001.0,
            ..notice()
        },
        RedemptionNoticeWindowConfig {
            payment_settlement_sessions: usize::MAX,
            ..notice()
        },
    ] {
        assert!(evaluate_cb_redemption_notice_window(&long, &m, &cfg).is_err());
    }
}

#[test]
fn pledge_stochastic_breach_matches_an_independent_four_path_waterfall() {
    let mut s = micro_spec(d(1, 5), true);
    s.conversion.window_start = s.maturity_date;
    let c = resolve(s);
    let m = market(10.0, 3.0, 0.0, 0.0, 0.0);
    let cfg = EbPledgeLockupConfig {
        cure_sessions: 0,
        liquidation_haircut: 0.0,
        ..pledge()
    };
    let r = price_eb_with_pledge_and_lockup(&c, &m, &cfg).unwrap();
    let up = (3.0_f64 / (365.0_f64).sqrt()).exp();
    let p = 1.0 / (1.0 + up);
    let dd = 130.0 / (up * up);
    let recovery = dd + 0.4 * (100.0 - dd);
    let surviving = 2.0 * p * (1.0 - p) * 100.0 + p * p * 100.0 * up * up;
    close(
        r.pledge_protected_price,
        (1.0 - p).powi(2) * recovery + surviving,
        1e-10,
    );
    close(
        r.unsecured_eb_price,
        (1.0 - p).powi(2) * 40.0 + surviving,
        1e-10,
    );
    close(r.liquidation_breach_probability, (1.0 - p).powi(2), 1e-12);
    close(r.effective_recovery_rate, recovery / 100.0, 1e-12);
    assert_eq!(r.no_topup_eb_price, r.pledge_protected_price);
}

#[test]
fn notice_stochastic_election_matches_terminal_payoff_and_mass_conservation() {
    let mut s = micro_spec(d(1, 12), false);
    s.conversion.window_start = d(1, 4);
    s.maturity_redemption_pct = 150.0;
    s.issuer_calls
        .push(call(d(1, 3), d(1, 8), Some(rule(1, 1))));
    let mut c = resolve(s);
    c.state.soft_call_active = true; // Eligible board announcement at the initial close.
    let m = market(13.0, 6.0, 0.0, 0.0, 0.0);
    let cfg = RedemptionNoticeWindowConfig {
        already_announced: false,
        notice_conversion_sessions: 1,
        payment_settlement_sessions: 0,
        ..notice()
    };
    let r = evaluate_cb_redemption_notice_window(&c, &m, &cfg).unwrap();
    let up = (6.0 / (365.0_f64).sqrt()).exp();
    let p = 1.0 / (1.0 + up);
    // A one-day call on parity 130 with cash strike 100, both already discounted.
    close(r.bs_notice_proxy_price, 134.012_469_626_950_15, 1e-12);
    // The down branch fails the 130% trigger: cash is still 100, NOT restored maturity 150.
    close(
        r.irrevocable_notice_price,
        (1.0 - p) * 100.0 + p * 130.0 * up,
        1e-12,
    );
    close(r.forced_conversion_probability, p, 1e-12);
    close(r.redemption_cash_probability, 1.0 - p, 1e-12);
    close(
        r.forced_conversion_probability + r.redemption_cash_probability,
        1.0,
        1e-12,
    );
    assert_eq!(
        r,
        evaluate_cb_redemption_notice_window(
            &c,
            &m,
            &RedemptionNoticeWindowConfig {
                already_announced: true,
                ..cfg
            }
        )
        .unwrap()
    );
}

#[test]
fn notice_dividend_reset_and_coupon_are_ordered_and_entitlements_not_duplicated() {
    let mut s = micro_spec(d(1, 12), false);
    s.conversion.window_start = d(1, 4);
    s.corporate_actions.push(CorporateAction::Dividend {
        ex_date: d(1, 4),
        amount_per_share: 1.0,
        source_id: "div".into(),
    });
    let mut reset = reset(d(1, 4));
    reset.reset_price = 8.0;
    s.resets.push(reset);
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 4),
        payment_date: d(1, 4),
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s);
    let cfg = RedemptionNoticeWindowConfig {
        notice_conversion_sessions: 1,
        ..notice()
    };
    let m = market(20.0, 0.0, 0.0, 0.0, 0.0);
    let r = evaluate_cb_redemption_notice_window(&c, &m, &cfg).unwrap();
    close(r.irrevocable_notice_price, 100.0 / 8.0 * 19.0 + 0.2, 1e-10);
    assert!(matches!(
        evaluate_cb_redemption_notice_window(
            &c,
            &m,
            &RedemptionNoticeWindowConfig {
                t1_delivery_lag_sessions: 1,
                ..cfg
            }
        ),
        Err(CbError::UnsupportedClause(_))
    ));
}

#[test]
fn pledge_liquidation_keeps_same_close_amortization_and_coupon_cash() {
    let mut s = micro_spec(d(1, 5), true);
    s.conversion.window_start = s.maturity_date;
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.5,
            source_id: "half".into(),
        });
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 4),
        payment_date: d(1, 4),
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s);
    // Below the covenant on day zero, but liquidation waits one close.
    let cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 4.0,
        cure_sessions: 1,
        liquidation_haircut: 0.0,
        ..pledge()
    };
    let r = price_eb_with_pledge_and_lockup(&c, &market(10.0, 0.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    close(
        r.pledge_protected_price,
        50.0 + 0.2 + 40.0 + 0.4 * 10.0,
        1e-12,
    );
    assert_eq!(r.liquidation_breach_probability, 1.0);
}

#[test]
fn pledge_same_close_dividends_preserve_sequential_rounding() {
    let mut s = micro_spec(d(1, 4), true);
    s.conversion.window_start = s.maturity_date;
    s.conversion_settlement.price_decimals = 2;
    s.corporate_actions = ["a", "b"]
        .into_iter()
        .map(|id| CorporateAction::Dividend {
            ex_date: d(1, 4),
            amount_per_share: 0.011,
            source_id: id.into(),
        })
        .collect();
    let c = resolve(s);
    let r =
        price_eb_with_pledge_and_lockup(&c, &market(20.0, 0.0, 0.0, 0.0, 0.0), &pledge()).unwrap();
    // Sequential K: 10 → 9.99 → 9.98; aggregating the two dividends gives 9.99.
    close(
        r.pledge_protected_price,
        100.0 / 9.98 * (20.0 - 0.022),
        1e-10,
    );
}

#[test]
fn pledge_accrual_uses_resolved_amounts_without_second_principal_scaling() {
    let mut s = micro_spec(d(1, 5), true);
    s.default_terms.accrued_coupon = true;
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 2),
            fraction: 0.5,
            source_id: "historical".into(),
        });
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 5),
        payment_date: d(1, 5),
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve_contract(
        s.clone().validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        d(1, 3),
        Some(&CbHistoricalState {
            closes: &[],
            corporate_actions: &s.corporate_actions,
            observed_at: Timestamp("2024-01-03T16:00:00+08:00".into()),
            missing_observation_policy: MissingObservationPolicy::Skip,
        }),
    )
    .unwrap();
    let cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 0.0,
        cure_sessions: 0,
        ..pledge()
    };
    let r = price_eb_with_pledge_and_lockup(&c, &market(1.0, 0.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    close(r.pledge_protected_price, 0.4 * (50.0 + 0.05), 1e-12);
    let mut without_accrual = c.clone();
    without_accrual.spec.spec.default_terms.accrued_coupon = false;
    let r =
        price_eb_with_pledge_and_lockup(&without_accrual, &market(1.0, 0.0, 0.0, 0.0, 0.0), &cfg)
            .unwrap();
    close(r.pledge_protected_price, 0.4 * 50.0, 1e-12);
}

#[test]
fn notice_root_resets_preserve_ratio_and_are_idempotent_with_history() {
    for prices in [vec![], vec![8.0], vec![8.0, 5.0]] {
        let mut s = micro_spec(d(1, 12), false);
        s.conversion.initial_ratio = 12.0;
        for (i, price) in prices.iter().enumerate() {
            let mut r = reset(d(1, 3));
            r.reset_price = *price;
            r.source_id = format!("root-{i}");
            s.resets.push(r);
        }
        let c = resolve(s);
        let strike = prices.into_iter().fold(10.0, f64::min);
        let mut replayed = c.clone();
        replayed.state.conversion_price = strike;
        replayed.state.conversion_ratio *= 10.0 / strike;
        let m = market(20.0, 0.0, 0.0, 0.0, 0.0);
        let a = evaluate_cb_redemption_notice_window(&c, &m, &notice()).unwrap();
        let b = evaluate_cb_redemption_notice_window(&replayed, &m, &notice()).unwrap();
        assert_eq!(a, b);
        close(a.irrevocable_notice_price, 240.0 * 10.0 / strike, 1e-10);
        close(a.bs_notice_proxy_price, a.irrevocable_notice_price, 1e-10);
        let mut future = c.spec.spec.clone();
        let mut r = reset(d(1, 4));
        r.reset_price = 4.0;
        r.source_id = "future".into();
        future.resets.push(r);
        let a = evaluate_cb_redemption_notice_window(&resolve(future), &m, &notice()).unwrap();
        close(a.irrevocable_notice_price, 600.0, 1e-10);
        close(a.bs_notice_proxy_price, 240.0 * 10.0 / strike, 1e-10);
    }
}

#[test]
fn pledge_sponsor_default_only_recovers_contractual_accrual() {
    let mut s = micro_spec(d(1, 4), true);
    s.conversion.window_start = s.maturity_date;
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 4),
        payment_date: d(1, 4),
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let cfg = EbPledgeLockupConfig {
        unrestricted_pledged_shares: 0.0,
        cure_sessions: 10,
        sponsor_hazard_rate: 365.0,
        ..pledge()
    };
    for include in [false, true] {
        s.default_terms.accrued_coupon = include;
        let r = price_eb_with_pledge_and_lockup(
            &resolve(s.clone()),
            &market(1.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
        )
        .unwrap();
        let survival = (-1.0_f64).exp();
        close(
            r.pledge_protected_price,
            survival * 100.2 + (1.0 - survival) * 0.4 * (100.0 + if include { 0.2 } else { 0.0 }),
            1e-11,
        );
    }
}

#[test]
fn structural_borrow_pillars_use_interval_mass_and_reject_bad_domains() {
    let mut s = micro_spec(d(1, 4), false);
    s.conversion.window_start = s.maturity_date;
    let c = resolve(s);
    let mut m = market(30.0, 0.0, 0.0, 0.0, 0.0);
    let dt = 1.0 / 365.0;
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 0.1 * dt, 0.2 * dt, dt],
        values: vec![0.0, 0.8, 0.0, 0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let q = m.average_borrow_rate(0.0, dt);
    let flat = market(30.0, 0.0, 0.0, q, 0.0);
    let a = price_cb_with_daily_price_limits(&c, &m, &limits()).unwrap();
    let b = price_cb_with_daily_price_limits(&c, &flat, &limits()).unwrap();
    close(a.clamped_cb_price, b.clamped_cb_price, 1e-10);
    close(a.unbounded_cb_price, 300.0 * (-q * dt).exp(), 1e-9);
    close(a.daily_limit_down_prob, b.daily_limit_down_prob, 1e-14);
    m.borrow_curve.as_mut().unwrap().times[3] = 0.3 * dt;
    m.borrow_curve.as_mut().unwrap().extrapolation = CurveExtrapolation::Reject;
    assert!(price_cb_with_daily_price_limits(&c, &m, &limits()).is_err());
}

#[test]
fn bps_floors_and_candidates_obey_legal_ticks() {
    for decimals in [0_u8, 2, 4, 8] {
        let scale = 10.0_f64.powi(i32::from(decimals));
        for raw in [
            5.0,
            f64::from_bits(5.0_f64.to_bits() + 1),
            5.0 + 0.23 / scale,
        ] {
            for source in 0..3 {
                let mut s = micro_spec(d(1, 4), false);
                s.conversion_settlement.price_decimals = decimals;
                let mut rule = reset(d(1, 3));
                rule.statutory_floor = Some(StatutoryResetFloor {
                    avg_20d_spot: Some(if source == 2 { raw } else { 1.0 }),
                    prev_1d_spot: Some(1.0),
                    ..Default::default()
                });
                s.resets.push(rule);
                let cfg = BpsResetTrapConfig {
                    audited_bps_per_share: if source == 0 { raw } else { 1.0 },
                    share_par_value: if source == 1 { raw } else { 1.0 },
                    spot_nodes: 21,
                    steps_per_year: 1,
                    ..bps()
                };
                let r =
                    evaluate_cb_bps_reset_trap(&resolve(s), &market(4.0, 0.0, 0.0, 0.0, 0.0), &cfg)
                        .unwrap();
                let expected = if raw > 5.0 { 5.0 + 1.0 / scale } else { 5.0 };
                close(r.effective_reset_floor, expected, 1e-13);
                assert!(r.bps_constrained_price <= 100.0_f64.max(400.0 / expected) + 1e-8);
            }
        }
    }
    let mut s = micro_spec(d(1, 4), false);
    s.conversion_settlement.price_decimals = 255;
    assert!(
        evaluate_cb_bps_reset_trap(
            &resolve(s),
            &market(4.0, 0.0, 0.0, 0.0, 0.0),
            &BpsResetTrapConfig {
                audited_bps_per_share: 1e100,
                ..bps()
            }
        )
        .is_err()
    );
}

#[test]
fn bps_tick_projection_changes_the_executed_reset_not_only_the_report() {
    for (decimals, expected_floor) in [(0, 6.0), (2, 5.24), (4, 5.2301)] {
        let mut s = micro_spec(d(1, 4), false);
        s.conversion_settlement.price_decimals = decimals;
        let mut rule = reset(d(1, 3));
        rule.statutory_floor = Some(StatutoryResetFloor {
            avg_20d_spot: Some(1.0),
            prev_1d_spot: Some(1.0),
            ..Default::default()
        });
        s.resets.push(rule);
        let r = evaluate_cb_bps_reset_trap(
            &resolve(s),
            &market(8.0, 0.0, 0.0, 0.0, 0.0),
            &BpsResetTrapConfig {
                audited_bps_per_share: 5.23001,
                spot_nodes: 41,
                steps_per_year: 1,
                ..bps()
            },
        )
        .unwrap();
        close(r.effective_reset_floor, expected_floor, 1e-12);
        close(r.bps_constrained_price, 800.0 / expected_floor, 1e-9);
    }
}

#[test]
fn w7_f09_common_cash_survives_call_put_and_mandatory_conversion() {
    for kind in 0..3 {
        let mut s = micro_spec(d(1, 5), false);
        s.conversion.window_start = d(1, 4);
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(1, 4),
                fraction: 0.5,
                source_id: "w7-partial".into(),
            });
        s.coupons.push(CouponPeriod {
            start_date: d(1, 2),
            end_date: d(1, 4),
            payment_date: d(1, 4),
            kind: CouponKind::Fixed { rate: 1.825 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        });
        match kind {
            0 => s.issuer_calls.push(IssuerCallWindow {
                start_date: d(1, 4),
                end_date: d(1, 4),
                price: 100.0,
                notice_days: 0,
                hard_protection_until: None,
                trigger: None,
                clean_price: false,
                call_waivers: vec![],
            }),
            1 => s.holder_puts.push(HolderPutWindow {
                start_date: d(1, 4),
                end_date: d(1, 4),
                price: 300.0,
                notice_days: 0,
                trigger: None,
                clean_price: false,
            }),
            _ => s.conversion.mandatory_conversion_date = Some(d(1, 4)),
        }
        let c = resolve(s);
        let m = market(24.0, 0.0, 0.0, 0.0, 0.0);
        let expected = if kind == 1 { 201.0 } else { 171.0 };
        close(
            price_cb_with_daily_price_limits(&c, &m, &PriceLimitCbConfig::default())
                .unwrap()
                .clamped_cb_price,
            expected,
            1e-8,
        );
        close(
            price_joint_clause_reference(&c, &m, &JointClauseReferenceConfig::default())
                .unwrap()
                .total_price,
            expected,
            1e-8,
        );
    }
}

#[test]
fn w7_f22_cash_ex_date_limits_use_ex_reference_and_preserve_first_moment() {
    let mut s = micro_spec(d(1, 4), false);
    s.conversion.window_start = d(1, 4);
    s.conversion.mandatory_conversion_date = Some(d(1, 4));
    let c = resolve(s);
    let mut m = market(10.0, 3.0, 0.0, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: d(1, 4),
        amount: 2.0,
    });
    let cfg = LsmcConfig {
        num_paths: 1,
        steps_per_year: 1,
        daily_stock_price_limit_pct: Some(0.1),
        ..Default::default()
    };
    for seed in 0..50 {
        let r = price_lsmc_cb(&c, &m, &LsmcConfig { seed, ..cfg }).unwrap();
        assert!(
            (72.0 - 1e-10..=88.0 + 1e-10).contains(&r.total_price),
            "{}",
            r.total_price
        );
    }
    let r = price_cb_with_daily_price_limits(&c, &m, &PriceLimitCbConfig::default()).unwrap();
    close(r.clamped_cb_price, 80.0, 1e-8);
    m.discount_curve.discounts = m
        .discount_curve
        .times
        .iter()
        .map(|t| (-0.05 * t).exp())
        .collect();
    let expected = (10.0 * (0.05_f64 / 365.0).exp() - 2.0) * 10.0 * (-0.05_f64 / 365.0).exp();
    close(
        price_cb_with_daily_price_limits(&c, &m, &PriceLimitCbConfig::default())
            .unwrap()
            .clamped_cb_price,
        expected,
        1e-8,
    );
}

#[test]
fn w7_f23_intermediate_carry_humps_cannot_be_clipped_to_terminal_envelope() {
    for hump in [0.01, 100.0] {
        let mut s = micro_spec(d(1, 5), false);
        s.conversion.window_start = d(1, 5);
        s.conversion.mandatory_conversion_date = Some(d(1, 5));
        let c = resolve(s);
        let mut m = market(10.0, 0.0, 0.0, 0.0, 0.0);
        m.discount_curve.times = vec![1.0 / 365.0, 2.0 / 365.0, 1.0];
        m.discount_curve.discounts = vec![hump, 1.0, 1.0];
        let cfg = DilutionSmallBalanceConfig {
            attrition_intensity: 0.0,
            tree_steps: 8,
            balance_buckets: 2,
            small_balance_threshold: 0.0,
            ..Default::default()
        };
        let r = price_cb_with_dilution_and_small_balance_call(&c, &m, &cfg).unwrap();
        close(r.undiluted_cb_price, 100.0, 1e-9);
        close(r.diluted_cb_price, 100.0, 1e-9);
    }
}

fn w7_pool() -> EbPledgePoolConfig {
    let tranches = (0..2)
        .map(|i| EbTrancheTerms {
            id: format!("tranche-{i}"),
            units: 1,
            principal_minor_units: 10000,
            exchange_price_minor_units: 1000,
            conversion_start: d(1, 3),
            conversion_end: d(1, 5),
            maturity_date: d(1, 5),
            delivery_lag_sessions: 1,
            waterfall_rank: i as u16,
        })
        .collect();
    EbPledgePoolConfig {
        tranches,
        initial: EbPledgePoolState {
            lots: vec![EbShareLot {
                id: "lot-a".into(),
                pledged_shares: 15,
                reserved_shares: 0,
                unlock_date: None,
                judicially_frozen: false,
                freeze_release_date: None,
                covenant_weight: 1.0,
            }],
            active_units: vec![1, 1],
            collateral_cash_minor_units: 0,
            sponsor_free_shares: 0,
            sponsor_free_cash_minor_units: 0,
            cure_deadline: None,
            pending_deliveries: vec![],
            liquidation_started: false,
            underlying_defaulted: false,
            liquidation_claims_minor_units: vec![0; 2],
            last_session: None,
        },
        legal_events: vec![],
        allocation: EbAllocationRule::SubmissionFifo,
        maintenance_ratio: 0.5,
        liquidation_ratio: 0.0,
        topup_target_ratio: 1.5,
        cure_sessions: 2,
        topup_lot: 0,
        pending_exchange_rank: 0,
        include_reserved_in_coverage: true,
        pass_reserved_dividends_to_holders: true,
        max_joint_states: 10000,
    }
}
fn w7_session(date: Date) -> EbPoolSession {
    EbPoolSession {
        date,
        stock_price: 10.0,
        max_sale_shares: 100,
        liquidation_haircut: 0.0,
        impact_per_float: 0.0,
        free_float_shares: 1000,
        dividend_minor_units_per_share: 0,
        unsecured_cash_minor_units: 0,
    }
}
fn w7_submissions() -> Vec<EbExchangeSubmission> {
    vec![
        EbExchangeSubmission {
            date: d(1, 3),
            sequence: 2,
            tranche: 1,
            units: 1,
        },
        EbExchangeSubmission {
            date: d(1, 3),
            sequence: 1,
            tranche: 0,
            units: 1,
        },
    ]
}

#[test]
fn w7_k3b_competing_elections_reserve_and_deliver_exact_lots_once() {
    let cfg = w7_pool();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let a = advance_eb_pledge_pool(
        &cfg,
        &cfg.initial,
        &w7_session(d(1, 3)),
        &w7_submissions(),
        &cal,
    )
    .unwrap();
    assert_eq!(a.newly_reserved_shares_by_tranche, vec![10, 0]);
    assert_eq!(a.rejected_units_by_tranche, vec![0, 1]);
    assert_eq!(a.state.active_units, vec![0, 1]);
    assert_eq!(a.state.lots[0].reserved_shares, 10);
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(b.shares_delivered_by_tranche, vec![10, 0]);
    assert_eq!(b.state.lots[0].pledged_shares, 5);
    assert!(b.state.pending_deliveries.is_empty());
    assert!(advance_eb_pledge_pool(&cfg, &b.state, &w7_session(d(1, 4)), &[], &cal).is_err());
    let c = advance_eb_pledge_pool(&cfg, &b.state, &w7_session(d(1, 5)), &[], &cal).unwrap();
    assert_eq!(c.shares_delivered_by_tranche, vec![0, 0]);
    let mut reversed = w7_submissions();
    reversed.reverse();
    assert_eq!(
        a,
        advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &reversed, &cal).unwrap()
    );
}

#[test]
fn w7_k3b_unlock_does_not_release_freeze_or_erase_delayed_reservation() {
    let mut cfg = w7_pool();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let a = advance_eb_pledge_pool(
        &cfg,
        &cfg.initial,
        &w7_session(d(1, 3)),
        &w7_submissions()[1..],
        &cal,
    )
    .unwrap();
    cfg.legal_events = vec![
        EbLegalEvent::Freeze {
            date: d(1, 4),
            lot: 0,
        },
        EbLegalEvent::Unlock {
            date: d(1, 4),
            lot: 0,
        },
        EbLegalEvent::ReleaseFreeze {
            date: d(1, 5),
            lot: 0,
        },
    ];
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(b.shares_delivered_by_tranche, vec![0, 0]);
    assert_eq!(b.state.lots[0].reserved_shares, 10);
    assert!(b.state.lots[0].judicially_frozen);
    assert!(b.state.lots[0].unlock_date.is_none());
    let c = advance_eb_pledge_pool(&cfg, &b.state, &w7_session(d(1, 5)), &[], &cal).unwrap();
    assert_eq!(c.shares_delivered_by_tranche, vec![10, 0]);
    // The other tranche now matures in the shared transition: its unpaid debt
    // realizes the five unreserved shares, never the protected delivery.
    assert_eq!(c.state.lots[0].pledged_shares, 0);
    assert_eq!(c.cash_paid_by_tranche, vec![0.0, 50.0]);
}

#[test]
fn w7_k3b_cash_and_share_cures_round_only_the_exact_shortfall() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w7_pool();
    cfg.initial.lots[0].pledged_shares = 1;
    cfg.initial.lots[0].covenant_weight = 0.5;
    cfg.initial.collateral_cash_minor_units = 9849;
    cfg.initial.sponsor_free_cash_minor_units = 100;
    cfg.maintenance_ratio = 0.5;
    cfg.topup_target_ratio = 0.5;
    let mut session = w7_session(d(1, 3));
    session.stock_price = 3.;
    // 98.49 + 3 × 0.5 = 99.99 against a 100 yuan maintenance requirement.
    for (spot, fen) in [(3., 1), (3f64.next_down(), 2), (3f64.next_up(), 1)] {
        session.stock_price = spot;
        let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &session, &[], &cal).unwrap();
        assert_eq!(t.state.sponsor_free_cash_minor_units, 100 - fen);
        assert_eq!(t.state.cure_deadline, None);
    }

    cfg.initial.sponsor_free_cash_minor_units = 0;
    cfg.initial.sponsor_free_shares = 4;
    cfg.initial.collateral_cash_minor_units = 0;
    cfg.initial.lots[0].pledged_shares = 18;
    cfg.initial.lots[0].covenant_weight = 1.;
    cfg.maintenance_ratio = 1.1;
    cfg.topup_target_ratio = 1.1;
    session.stock_price = 11.;
    let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &session, &[], &cal).unwrap();
    assert_eq!(t.sponsor_share_topup, 2);
    assert_eq!(t.state.cure_deadline, None);
}
#[test]
fn w7_k3b_large_covenant_lot_does_not_require_a_full_decimal_product() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w8_one_pool();
    cfg.maintenance_ratio = 1.;
    cfg.topup_target_ratio = 1.;
    cfg.tranches[0].principal_minor_units = 99_984_758_522;
    cfg.initial.lots[0].pledged_shares = 1_000_000_001;
    cfg.initial.lots[0].covenant_weight = 0.9876543210987654;
    cfg.initial.sponsor_free_cash_minor_units = 2;
    let mut session = w7_session(d(1, 3));
    session.stock_price = 1.0123456789012344;
    // The collateral is 99,984,758,521.23149975... fen.
    let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &session, &[], &cal).unwrap();
    assert_eq!(t.state.sponsor_free_cash_minor_units, 1);
    assert_eq!(t.state.cure_deadline, None);
}
#[test]
fn w8_k3b_strict_coverage_preserves_exact_and_one_ulp_contacts() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w7_pool();
    cfg.initial.lots[0].pledged_shares = 20;
    cfg.liquidation_ratio = 1.1;
    cfg.maintenance_ratio = 1.1;
    cfg.topup_target_ratio = 1.1;
    let g = w8_game(cfg);
    for (spot, breach) in [
        (11., false),
        (11f64.next_up(), false),
        (11f64.next_down(), true),
    ] {
        let node = w8_node(d(1, 3), spot, vec![]);
        let t =
            advance_eb_pool_with_action(&g, &g.initial, &node, &EbSponsorCureAction::Defer, &cal)
                .unwrap();
        assert_eq!(t.state.covenant_history, [breach]);
        assert_eq!(t.state.pool.liquidation_started, breach);
        let t = advance_eb_pledge_pool(&g.pool, &g.pool.initial, &node.session, &[], &cal).unwrap();
        assert_eq!(t.state.liquidation_started, breach);
    }
}
#[test]
fn w7_k3b_cash_first_cure_is_finite_and_zero_price_cannot_cure_with_shares() {
    let mut cfg = w7_pool();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    cfg.maintenance_ratio = 1.0;
    cfg.initial.sponsor_free_cash_minor_units = 5000;
    cfg.initial.sponsor_free_shares = 10;
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    assert_eq!(a.sponsor_cash_topup, 50.0);
    assert_eq!(a.sponsor_share_topup, 10);
    assert_eq!(a.state.sponsor_free_shares, 0);
    assert_eq!(a.state.sponsor_free_cash_minor_units, 0);
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(b.sponsor_cash_topup, 0.0);
    assert_eq!(b.sponsor_share_topup, 0);
    let mut zero = w7_session(d(1, 3));
    zero.stock_price = 0.0;
    let z = advance_eb_pledge_pool(&cfg, &cfg.initial, &zero, &[], &cal).unwrap();
    assert_eq!(z.sponsor_share_topup, 0);
    assert_eq!(z.state.sponsor_free_shares, 10);
}

#[test]
fn w7_k3b_waterfall_has_seniority_pari_passu_and_zero_depth_oracles() {
    let mut cfg = w7_pool();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    cfg.initial.liquidation_started = true;
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    assert_eq!(a.cash_paid_by_tranche, vec![100.0, 50.0]);
    assert_eq!(a.sold_shares, 15);
    cfg.tranches[1].waterfall_rank = 0;
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    assert_eq!(a.cash_paid_by_tranche, vec![75.0, 75.0]);
    let mut blocked = w7_session(d(1, 3));
    blocked.max_sale_shares = 0;
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &blocked, &[], &cal).unwrap();
    assert_eq!(a.cash_paid_by_tranche, vec![0.0, 0.0]);
    assert_eq!(a.state.lots[0].pledged_shares, 15);
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(b.cash_paid_by_tranche, vec![75.0, 75.0]);
}

#[test]
fn w7_k3b_pro_rata_ids_overflow_and_exact_7500_share_quotient() {
    let mut cfg = w7_pool();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    cfg.allocation = EbAllocationRule::ProRata {
        remainder_priority: vec![1, 0],
    };
    let a = advance_eb_pledge_pool(
        &cfg,
        &cfg.initial,
        &w7_session(d(1, 3)),
        &w7_submissions(),
        &cal,
    )
    .unwrap();
    assert_eq!(a.newly_reserved_shares_by_tranche, vec![0, 10]);
    cfg.tranches[0].units = 81;
    cfg.tranches[0].exchange_price_minor_units = 108;
    cfg.initial.active_units[0] = 81;
    cfg.initial.lots[0].pledged_shares = 7500;
    let sub = EbExchangeSubmission {
        date: d(1, 3),
        sequence: 0,
        tranche: 0,
        units: 81,
    };
    let a = advance_eb_pledge_pool(
        &cfg,
        &cfg.initial,
        &w7_session(d(1, 3)),
        std::slice::from_ref(&sub),
        &cal,
    )
    .unwrap();
    assert_eq!(a.newly_reserved_shares_by_tranche[0], 7500);
    assert_eq!(a.state.pending_deliveries[0].residual_minor_units, 0);
    cfg.tranches[0].principal_minor_units = u128::MAX;
    assert!(
        advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[sub], &cal).is_err()
    );
}

#[test]
fn w7_pro_rata_whole_units_fit_the_pool_after_fractional_entitlement_rounding() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w7_pool();
    let mut subs = w7_submissions();
    cfg.initial.lots[0].pledged_shares = 3;
    cfg.initial.collateral_cash_minor_units = 20;
    for (i, t) in cfg.tranches.iter_mut().enumerate() {
        t.units = 4;
        t.principal_minor_units = 2;
        t.exchange_price_minor_units = 3;
        cfg.initial.active_units[i] = 4;
        subs[i].units = 4;
    }
    // Naive scaling gives three units each, requiring four shares. The first
    // tranche in the remainder order receives the only indivisible share.
    for first in [0, 1] {
        cfg.allocation = EbAllocationRule::ProRata {
            remainder_priority: vec![first, 1 - first],
        };
        let out =
            advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &subs, &cal).unwrap();
        assert_eq!(out.state.lots[0].reserved_shares, 3);
        assert_eq!(out.newly_reserved_shares_by_tranche[first], 2);
        assert_eq!(out.rejected_units_by_tranche[first], 0);
        assert_eq!(out.rejected_units_by_tranche[1 - first], 2);
        let paid =
            advance_eb_pledge_pool(&cfg, &out.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
        assert_eq!(
            paid.shares_delivered_by_tranche,
            out.newly_reserved_shares_by_tranche
        );
        assert_eq!(paid.cash_paid_minor_units_by_tranche[first], 2);
        assert_eq!(paid.cash_paid_minor_units_by_tranche[1 - first], 1);
        subs.reverse();
    }
}

#[test]
fn w7_fifo_counts_prior_fractional_entitlements_when_reserving_shares() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w8_one_pool();
    let strike = 1_000_000_000_000u64;
    cfg.tranches[0].units = 2 * strike;
    cfg.tranches[0].principal_minor_units = 1;
    cfg.tranches[0].exchange_price_minor_units = strike;
    cfg.initial.active_units[0] = 2 * strike;
    cfg.initial.collateral_cash_minor_units = u128::from(2 * strike);
    cfg.initial.lots[0].pledged_shares = 0;
    let mut subs = w7_submissions();
    for sub in &mut subs {
        sub.tranche = 0;
        sub.units = strike - 1;
    }
    let out =
        advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &subs, &cal).unwrap();
    assert_eq!(out.newly_reserved_shares_by_tranche, [0]);
    assert_eq!(out.rejected_units_by_tranche, [strike - 1]);
    assert_eq!(
        out.state.pending_deliveries[0].residual_minor_units,
        u128::from(strike - 1)
    );
}

#[test]
fn w7_k3b_conditional_pricing_retains_realization_tail_and_separates_defaults() {
    let mut cfg = w7_pool();
    cfg.legal_events = vec![
        EbLegalEvent::Freeze {
            date: d(1, 3),
            lot: 0,
        },
        EbLegalEvent::ReleaseFreeze {
            date: d(1, 5),
            lot: 0,
        },
    ];
    let mut contracts = vec![resolve(micro_spec(d(1, 5), true)); 2];
    for (c, t) in contracts.iter_mut().zip(&cfg.tranches) {
        c.spec.spec.id = InstrumentId::new(&t.id).unwrap();
        c.spec.spec.conversion.settlement_lag_days = t.delivery_lag_sessions;
    }
    let nodes = vec![
        EbPoolScenarioNode {
            session: w7_session(d(1, 3)),
            submissions: vec![],
            issuer_default: true,
            underlying_default: false,
            successors: vec![(1, 1.0)],
        },
        EbPoolScenarioNode {
            session: w7_session(d(1, 5)),
            submissions: vec![],
            issuer_default: false,
            underlying_default: false,
            successors: vec![],
        },
    ];
    let m = market(10.0, 0.0, 0.05, 0.0, 20.0); // Scenario issuer event replaces, never adds to, market hazard.
    let r = price_eb_multi_tranche_pledge_pool(&contracts, &m, &cfg, &nodes).unwrap();
    let df = (-0.05_f64 * 2.0 / 365.0).exp();
    close(r.price_per_unit_by_tranche[0], 100.0 * df, 1e-12);
    close(r.price_per_unit_by_tranche[1], 50.0 * df, 1e-12);
    let mut truncated = nodes[..1].to_vec();
    truncated[0].successors.clear();
    assert!(price_eb_multi_tranche_pledge_pool(&contracts, &m, &cfg, &truncated).is_err());
    let mut defaulted = nodes;
    defaulted[1].underlying_default = true;
    assert_eq!(
        price_eb_multi_tranche_pledge_pool(&contracts, &m, &cfg, &defaulted)
            .unwrap()
            .total_active_and_pending_value,
        0.0
    );
}

#[test]
fn w7_k3b_storage_permutations_preserve_ids_allocations_and_reserved_dividends() {
    let mut cfg = w7_pool();
    cfg.initial.lots[0].pledged_shares = 8;
    cfg.initial.lots.push(EbShareLot {
        id: "lot-b".into(),
        pledged_shares: 7,
        ..cfg.initial.lots[0].clone()
    });
    cfg.allocation = EbAllocationRule::TranchePriority(vec![1, 0]);
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let a = advance_eb_pledge_pool(
        &cfg,
        &cfg.initial,
        &w7_session(d(1, 3)),
        &w7_submissions(),
        &cal,
    )
    .unwrap();
    let mut reordered = cfg.clone();
    reordered.tranches.swap(0, 1);
    reordered.initial.lots.swap(0, 1);
    reordered.topup_lot = 1;
    reordered.allocation = EbAllocationRule::TranchePriority(vec![0, 1]);
    let submissions = w7_submissions()
        .into_iter()
        .map(|mut s| {
            s.tranche = 1 - s.tranche;
            s
        })
        .collect::<Vec<_>>();
    let b = advance_eb_pledge_pool(
        &reordered,
        &reordered.initial,
        &w7_session(d(1, 3)),
        &submissions,
        &cal,
    )
    .unwrap();
    assert_eq!(
        a.newly_reserved_shares_by_tranche[1],
        b.newly_reserved_shares_by_tranche[0]
    );
    for lot in &a.state.lots {
        let other = b.state.lots.iter().find(|l| l.id == lot.id).unwrap();
        assert_eq!(lot.reserved_shares, other.reserved_shares);
        assert_eq!(lot.pledged_shares, other.pledged_shares);
    }
    let mut session = w7_session(d(1, 4));
    session.dividend_minor_units_per_share = 10;
    let settled = advance_eb_pledge_pool(&cfg, &a.state, &session, &[], &cal).unwrap();
    assert_eq!(settled.cash_paid_by_tranche, vec![0.0, 1.0]);
    assert_eq!(settled.state.collateral_cash_minor_units, 50);
}

fn w8_pool_contracts(cfg: &EbPledgePoolConfig) -> Vec<ResolvedConvertibleBond> {
    cfg.tranches
        .iter()
        .map(|t| {
            let mut s = micro_spec(t.maturity_date, true);
            s.id = InstrumentId::new(&t.id).unwrap();
            s.conversion.window_start = t.conversion_start;
            s.conversion.window_end = t.conversion_end;
            s.conversion.settlement_lag_days = t.delivery_lag_sessions;
            s.face_per_unit = t.principal_minor_units as f64 / 100.0;
            s.conversion.initial_price = t.exchange_price_minor_units as f64 / 100.0;
            s.conversion.initial_ratio = s.face_per_unit / s.conversion.initial_price;
            resolve(s)
        })
        .collect()
}
fn w8_one_pool() -> EbPledgePoolConfig {
    let mut cfg = w7_pool();
    cfg.tranches.truncate(1);
    cfg.initial.active_units.truncate(1);
    cfg.initial.liquidation_claims_minor_units.truncate(1);
    cfg
}
fn w8_node(date: Date, stock: f64, successors: Vec<(usize, f64)>) -> EbPoolScenarioNode {
    EbPoolScenarioNode {
        session: EbPoolSession {
            stock_price: stock,
            ..w7_session(date)
        },
        submissions: vec![],
        issuer_default: false,
        underlying_default: false,
        successors,
    }
}
fn w8_game(cfg: EbPledgePoolConfig) -> EbTopupDividendGameConfig {
    let n = cfg.tranches.len();
    let initial = EbGamePoolState::from_pool(&cfg, vec![]).unwrap();
    EbTopupDividendGameConfig {
        pool: cfg,
        initial,
        settlement: EbGameSettlementConvention::AtomicAtDelivery,
        security: EbGameSecurityConvention::SharedCrossDefault,
        allow_strategic_default: true,
        sponsor_actions: vec![EbSponsorCureAction::Defer],
        holder_submission_choices: vec![],
        holder_move_order: (0..n).collect(),
        dividend_rules: vec![EbGameDividendRule::EscrowRetention; n],
        dividends: vec![],
        fund_dividend_shortfall_from_sponsor: false,
        breach_window_sessions: 1,
        breach_required_sessions: 1,
        max_joint_states: 100000,
    }
}

#[test]
fn w8_r2_f13_f14_funded_maturity_and_inclusive_final_exchange_share_one_transition() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w7_pool();
    cfg.tranches[0].maturity_date = d(1, 4);
    cfg.tranches[0].conversion_end = d(1, 4);
    cfg.initial.collateral_cash_minor_units = 10000;
    let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(t.cash_paid_by_tranche, vec![100.0, 0.0]);
    assert_eq!(t.state.active_units, vec![0, 1]);
    assert!(!t.state.liquidation_started);
    assert_eq!(t.state.lots[0].pledged_shares, 15);
    let contracts = w8_pool_contracts(&cfg);
    let nodes = vec![
        w8_node(d(1, 3), 10.0, vec![(1, 1.0)]),
        w8_node(d(1, 4), 10.0, vec![]),
    ];
    assert!(
        price_eb_multi_tranche_pledge_pool(
            &contracts,
            &market(10.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
            &nodes
        )
        .is_err()
    );
    let mut nodes = nodes;
    nodes[1].successors = vec![(2, 1.0)];
    nodes.push(w8_node(d(1, 5), 10.0, vec![]));
    assert_eq!(
        price_eb_multi_tranche_pledge_pool(
            &contracts,
            &market(10.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
            &nodes
        )
        .unwrap()
        .price_per_unit_by_tranche,
        vec![100.0, 100.0]
    );
    for lag in [0, 1] {
        let mut cfg = w8_one_pool();
        cfg.tranches[0].maturity_date = d(1, 3);
        cfg.tranches[0].conversion_end = d(1, 3);
        cfg.tranches[0].delivery_lag_sessions = lag;
        let sub = EbExchangeSubmission {
            date: d(1, 3),
            sequence: 1,
            tranche: 0,
            units: 1,
        };
        let mut nodes = vec![w8_node(d(1, 3), 20.0, vec![])];
        nodes[0].submissions = vec![sub];
        if lag > 0 {
            nodes[0].successors = vec![(1, 1.0)];
            nodes.push(w8_node(d(1, 4), 20.0, vec![]));
        }
        let r = price_eb_multi_tranche_pledge_pool(
            &w8_pool_contracts(&cfg),
            &market(20.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
            &nodes,
        )
        .unwrap();
        assert_eq!(r.price_per_unit_by_tranche, vec![200.0]);
        assert_eq!(r.exchange_shortfall_probability, 0.0);
        nodes[0].issuer_default = true;
        assert_eq!(
            price_eb_multi_tranche_pledge_pool(
                &w8_pool_contracts(&cfg),
                &market(20.0, 0.0, 0.0, 0.0, 0.0),
                &cfg,
                &nodes
            )
            .unwrap()
            .price_per_unit_by_tranche,
            vec![100.0]
        );
    }
}

#[test]
fn w8_r2_f15_explicit_sequence_reservations_preserve_legacy_fifo() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w7_pool();
    cfg.initial.lots[0].pledged_shares = 10;
    let mut b = cfg.initial.lots[0].clone();
    b.id = "lot-b".into();
    cfg.initial.lots.push(b);
    cfg.legal_events = vec![EbLegalEvent::Freeze {
        date: d(1, 4),
        lot: 0,
    }];
    let subs = vec![
        EbExchangeSubmission {
            date: d(1, 3),
            sequence: 1,
            tranche: 1,
            units: 1,
        },
        EbExchangeSubmission {
            date: d(1, 3),
            sequence: 2,
            tranche: 0,
            units: 1,
        },
    ];
    for (rule, oracle) in [
        (EbAllocationRule::SubmissionFifo, vec![0, 10]),
        (
            EbAllocationRule::SubmissionSequenceReservations,
            vec![10, 0],
        ),
    ] {
        cfg.allocation = rule;
        let a =
            advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &subs, &cal).unwrap();
        let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
        assert_eq!(b.shares_delivered_by_tranche, oracle);
        let mut permuted = subs.clone();
        permuted.reverse();
        assert_eq!(
            a,
            advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &permuted, &cal)
                .unwrap()
        );
    }
    let mut cfg = w8_one_pool();
    cfg.tranches[0].units = 2;
    cfg.tranches[0].exchange_price_minor_units = 3000;
    cfg.initial.active_units[0] = 2;
    cfg.initial.collateral_cash_minor_units = 2000;
    cfg.allocation = EbAllocationRule::SubmissionSequenceReservations;
    let subs = (0..2)
        .map(|i| EbExchangeSubmission {
            date: d(1, 3),
            sequence: i,
            tranche: 0,
            units: 1,
        })
        .collect::<Vec<_>>();
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &subs, &cal).unwrap();
    assert_eq!(a.newly_reserved_shares_by_tranche, vec![6]);
    assert_eq!(a.state.pending_deliveries.len(), 1);
    assert_eq!(a.state.pending_deliveries[0].residual_minor_units, 2000);
}

#[test]
fn w8_r2_f16_f17_residual_bounds_and_nonoverlapping_claim_phases() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w8_one_pool();
    cfg.initial.active_units[0] = 0;
    cfg.initial.pending_deliveries.push(EbPendingDelivery {
        tranche: 0,
        units: 1,
        lot_shares: vec![(0, 10)],
        delivery_date: d(1, 3),
        residual_minor_units: 999,
        residual_payment_date: d(1, 3),
        shares_delivered: true,
        residual_paid: false,
    });
    assert!(advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).is_err());
    cfg.tranches[0].exchange_price_minor_units = 3000;
    cfg.initial.pending_deliveries[0].lot_shares = vec![(0, 3)];
    cfg.initial.pending_deliveries[0].residual_minor_units = 500;
    cfg.initial.collateral_cash_minor_units = 300;
    let paid = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    assert_eq!(paid.cash_paid_by_tranche, vec![3.0]);
    assert_eq!(paid.state.pending_deliveries[0].residual_minor_units, 200);
    cfg.initial.pending_deliveries[0].residual_paid = true;
    assert!(advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).is_err());
    let mut cfg = w8_one_pool();
    cfg.initial.liquidation_claims_minor_units[0] = 10000;
    cfg.initial.collateral_cash_minor_units = 20000;
    for started in [false, true] {
        cfg.initial.liquidation_started = started;
        assert!(
            advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).is_err()
        );
    }
    cfg.initial.liquidation_claims_minor_units[0] = 0;
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    assert_eq!(a.cash_paid_by_tranche, vec![100.0]);
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(b.cash_paid_by_tranche, vec![0.0]);
}

#[test]
fn w8_r2_f18_adapter_rejects_unrepresented_contract_rights_and_mismatches() {
    let cfg = w8_one_pool();
    let contracts = w8_pool_contracts(&cfg);
    let m = market(20.0, 0.0, 0.0, 0.0, 0.0);
    let nodes = vec![
        w8_node(d(1, 3), 20.0, vec![(1, 1.0)]),
        w8_node(d(1, 5), 20.0, vec![]),
    ];
    assert!(price_eb_multi_tranche_pledge_pool(&contracts, &m, &cfg, &nodes).is_ok());
    for change in 0..8 {
        let mut bad = contracts.clone();
        let s = &mut bad[0].spec.spec;
        match change {
            0 => s.holder_puts.push(HolderPutWindow {
                start_date: d(1, 3),
                end_date: d(1, 5),
                price: 200.0,
                notice_days: 0,
                trigger: None,
                clean_price: false,
            }),
            1 => s.conversion.mandatory_conversion_date = Some(d(1, 4)),
            2 => s.conversion.settlement_lag_days = 2,
            3 => s.conversion.window_start = d(1, 4),
            4 => s.conversion.fractional_cash_in_lieu = false,
            5 => s.transfer_restrictions.restricted = true,
            6 => s.id = InstrumentId::new("wrong-id").unwrap(),
            _ => s.currency = Currency::Usd,
        }
        assert!(price_eb_multi_tranche_pledge_pool(&bad, &m, &cfg, &nodes).is_err());
    }
}

#[test]
fn w8_r2_f19_delayed_metric_counts_only_delivered_overdue_shares() {
    let mut cfg = w8_one_pool();
    cfg.initial.active_units[0] = 0;
    cfg.initial.lots[0].pledged_shares = 10;
    cfg.initial.lots[0].reserved_shares = 10;
    cfg.initial.lots[0].judicially_frozen = true;
    cfg.initial.pending_deliveries.push(EbPendingDelivery {
        tranche: 0,
        units: 1,
        lot_shares: vec![(0, 10)],
        delivery_date: d(1, 2),
        residual_minor_units: 0,
        residual_payment_date: d(1, 2),
        shares_delivered: false,
        residual_paid: true,
    });
    cfg.legal_events = vec![EbLegalEvent::ReleaseFreeze {
        date: d(1, 4),
        lot: 0,
    }];
    let mut nodes = vec![
        w8_node(d(1, 3), 10.0, vec![(1, 1.0)]),
        w8_node(d(1, 4), 10.0, vec![]),
    ];
    nodes[0].session.dividend_minor_units_per_share = 100;
    let r = price_eb_multi_tranche_pledge_pool(
        &w8_pool_contracts(&cfg),
        &market(10.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
        &nodes,
    )
    .unwrap();
    assert_eq!(r.total_active_and_pending_value, 110.0);
    assert_eq!(r.delayed_frozen_recovery_value, 100.0);
}

#[test]
fn w8_r2_f20_residual_cash_is_funded_and_reserved_atomically() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w8_one_pool();
    cfg.tranches[0].exchange_price_minor_units = 3000;
    cfg.tranches[0].delivery_lag_sessions = 0;
    let sub = EbExchangeSubmission {
        date: d(1, 3),
        sequence: 1,
        tranche: 0,
        units: 1,
    };
    for cash in [0, 999, 1000] {
        cfg.initial.collateral_cash_minor_units = cash;
        let original = cfg.initial.clone();
        let r = advance_eb_pledge_pool(
            &cfg,
            &cfg.initial,
            &w7_session(d(1, 3)),
            std::slice::from_ref(&sub),
            &cal,
        )
        .unwrap();
        assert_eq!(cfg.initial, original);
        if cash < 1000 {
            assert_eq!(r.state.active_units, vec![1]);
            assert_eq!(r.shares_delivered_by_tranche, vec![0]);
            assert_eq!(r.state.collateral_cash_minor_units, cash);
            assert!(r.state.pending_deliveries.is_empty());
        } else {
            assert_eq!(r.state.active_units, vec![0]);
            assert_eq!(r.shares_delivered_by_tranche, vec![3]);
            assert_eq!(r.cash_paid_by_tranche, vec![10.0]);
        }
    }
    cfg.initial.collateral_cash_minor_units = 0;
    cfg.initial.sponsor_free_cash_minor_units = 1000;
    cfg.tranches[0].delivery_lag_sessions = 1;
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[sub], &cal).unwrap();
    assert_eq!(a.state.sponsor_free_cash_minor_units, 0);
    assert_eq!(a.state.collateral_cash_minor_units, 1000);
    assert_eq!(a.sponsor_cash_topup, 10.0);
    cfg.legal_events = vec![
        EbLegalEvent::Freeze {
            date: d(1, 4),
            lot: 0,
        },
        EbLegalEvent::StartLiquidation { date: d(1, 4) },
    ];
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal).unwrap();
    assert_eq!(b.state.collateral_cash_minor_units, 1000);
    assert_eq!(b.cash_paid_by_tranche, vec![0.0]);
    assert_eq!(b.shares_delivered_by_tranche, vec![0]);
}

#[test]
fn w8_k3b_two_branch_sponsor_game_has_independent_wealth_oracle() {
    let mut pool = w8_one_pool();
    pool.tranches[0].maturity_date = d(1, 4);
    pool.tranches[0].conversion_end = d(1, 4);
    pool.initial.lots[0].pledged_shares = 10;
    pool.initial.sponsor_free_cash_minor_units = 3500;
    pool.maintenance_ratio = 1.2;
    pool.topup_target_ratio = 1.2;
    let mut cfg = w8_game(pool);
    let mut nodes = vec![
        w8_node(d(1, 3), 10.0, vec![(1, 0.5), (2, 0.5)]),
        w8_node(d(1, 4), 6.0, vec![]),
        w8_node(d(1, 4), 14.0, vec![]),
    ];
    nodes[0].session.liquidation_haircut = 0.2;
    for (fee, wealth, price) in [(100, 44.0, 90.0), (1500, 35.0, 80.0)] {
        cfg.sponsor_actions = vec![
            EbSponsorCureAction::StrategicDefault,
            EbSponsorCureAction::TopUp {
                cash_minor_units: 2000,
                share_lots: vec![],
                fee_minor_units: fee,
            },
            EbSponsorCureAction::Defer,
        ];
        // Defer is legally possible, but the deadline is immediate here.
        cfg.pool.cure_sessions = 0;
        let r = solve_eb_topup_dividend_game(
            &w8_pool_contracts(&cfg.pool),
            &market(10.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
            &nodes,
        )
        .unwrap();
        assert_eq!(r.sponsor_wealth, wealth);
        assert_eq!(r.price_per_unit_by_tranche, vec![price]);
        assert_eq!(r.maximum_unilateral_deviation_residual, 0.0);
        assert_eq!(
            matches!(r.initial_sponsor_action, EbSponsorCureAction::TopUp { .. }),
            fee == 100
        );
    }
    cfg.max_joint_states = 1;
    assert!(matches!(
        solve_eb_topup_dividend_game(
            &w8_pool_contracts(&cfg.pool),
            &market(10.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
            &nodes
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w8_k3b_mixed_cure_lot_eligibility_capacity_and_completion_target() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.initial.lots[0].pledged_shares = 10;
    pool.initial.sponsor_free_cash_minor_units = 1000;
    pool.maintenance_ratio = 1.2;
    pool.topup_target_ratio = 1.3;
    let mut cfg = w8_game(pool);
    cfg.initial.unpledged_lots = vec![EbShareLot {
        id: "source".into(),
        pledged_shares: 2,
        reserved_shares: 0,
        unlock_date: None,
        judicially_frozen: false,
        freeze_release_date: None,
        covenant_weight: 1.0,
    }];
    let node = w8_node(d(1, 3), 10.0, vec![]);
    let mixed = EbSponsorCureAction::TopUp {
        cash_minor_units: 1000,
        share_lots: vec![("source".into(), 2)],
        fee_minor_units: 0,
    };
    let r = advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &mixed, &cal).unwrap();
    assert_eq!(r.state.pool.cure_deadline, None);
    assert_eq!(r.state.pool.collateral_cash_minor_units, 1000);
    assert_eq!(r.state.unpledged_lots[0].pledged_shares, 0);
    assert_eq!(
        r.state
            .pool
            .lots
            .iter()
            .map(|l| l.pledged_shares)
            .sum::<u64>(),
        12
    );
    let partial = EbSponsorCureAction::TopUp {
        cash_minor_units: 500,
        share_lots: vec![("source".into(), 2)],
        fee_minor_units: 0,
    };
    let r = advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &partial, &cal).unwrap();
    assert!(r.state.pool.cure_deadline.is_some()); // 125% does not complete 130%.
    let original = cfg.initial.clone();
    cfg.initial.unpledged_lots[0].judicially_frozen = true;
    assert!(advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &mixed, &cal).is_err());
    assert_eq!(cfg.initial.pool, original.pool);
    cfg.initial = original;
    let over = EbSponsorCureAction::TopUp {
        cash_minor_units: 1001,
        share_lots: vec![],
        fee_minor_units: 0,
    };
    assert!(advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &over, &cal).is_err());
}

#[test]
fn w8_k3b_four_dividend_ledgers_record_ex_pay_and_threshold_equality() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for rule in [
        EbGameDividendRule::FullPassThrough,
        EbGameDividendRule::CumulativeExcess {
            threshold_minor_units_per_share: 100,
        },
        EbGameDividendRule::ConversionPriceAdjust,
        EbGameDividendRule::EscrowRetention,
    ] {
        let mut pool = w8_one_pool();
        pool.initial.lots[0].pledged_shares = 10;
        let mut cfg = w8_game(pool);
        cfg.dividend_rules = vec![rule.clone()];
        cfg.dividends = vec![EbGameDividendEvent {
            record_date: d(1, 3),
            ex_date: d(1, 4),
            payment_date: d(1, 5),
            minor_units_per_share: 100,
        }];
        let a = advance_eb_pool_with_action(
            &cfg,
            &cfg.initial,
            &w8_node(d(1, 3), 10.0, vec![]),
            &EbSponsorCureAction::Defer,
            &cal,
        )
        .unwrap();
        assert_eq!(a.dividend_source_minor_units, 0);
        assert_eq!(
            a.state.dividend_receivables[0].pool_source_minor_units,
            1000
        );
        assert_eq!(a.state.exchange_prices_minor_units, vec![1000]);
        let b = advance_eb_pool_with_action(
            &cfg,
            &a.state,
            &w8_node(d(1, 4), 9.0, vec![]),
            &EbSponsorCureAction::Defer,
            &cal,
        )
        .unwrap();
        assert_eq!(
            b.state.exchange_prices_minor_units,
            vec![if rule == EbGameDividendRule::ConversionPriceAdjust {
                900
            } else {
                1000
            }]
        );
        let c = advance_eb_pool_with_action(
            &cfg,
            &b.state,
            &w8_node(d(1, 5), 9.0, vec![]),
            &EbSponsorCureAction::Defer,
            &cal,
        )
        .unwrap();
        assert_eq!(c.dividend_source_minor_units, 1000);
        assert_eq!(
            c.dividend_cash_by_tranche_minor_units,
            vec![if rule == EbGameDividendRule::FullPassThrough {
                1000
            } else {
                0
            }]
        );
        let total = c.pool_transition.cash_paid_by_tranche[0]
            + c.dividend_cash_by_tranche_minor_units[0] as f64 / 100.0;
        assert_eq!(total, 100.0);
        assert!(c.state.dividend_receivables.is_empty());
    }
}

#[test]
fn w8_k3b_each_pending_delivery_needs_its_own_frozen_entitlement() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w7_pool();
    pool.initial.lots[0].pledged_shares = 20;
    let mut g = w8_game(pool);
    g.settlement = EbGameSettlementConvention::ConfirmedProtectedAtElection;
    let mut elect = w8_node(d(1, 3), 10., vec![]);
    elect.submissions = w7_submissions();
    let advance = |s: &EbGamePoolState, n: &EbPoolScenarioNode| {
        advance_eb_pool_with_action(&g, s, n, &EbSponsorCureAction::Defer, &cal)
    };
    let mut state = advance(&g.initial, &elect).unwrap().state;
    let settle = w8_node(d(1, 4), 10., vec![]);
    state.frozen_entitlements.reverse();
    assert_eq!(
        advance(&state, &settle)
            .unwrap()
            .pool_transition
            .shares_delivered_by_tranche,
        [10, 10]
    );
    state.frozen_entitlements[1] = state.frozen_entitlements[0].clone();
    assert!(advance(&state, &settle).is_err());
}

#[test]
fn w8_k3b_provisional_default_and_frozen_strike_entitlements_are_distinct() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.initial.lots[0].pledged_shares = 10;
    pool.tranches[0].delivery_lag_sessions = 2;
    let mut cfg = w8_game(pool);
    let mut node = w8_node(d(1, 3), 20.0, vec![]);
    node.submissions = vec![EbExchangeSubmission {
        date: d(1, 3),
        sequence: 1,
        tranche: 0,
        units: 1,
    }];
    let a =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert_eq!(a.state.provisional_exchanges.len(), 1);
    assert_eq!(a.pool_transition.shares_delivered_by_tranche, vec![0]);
    let mut default = w8_node(d(1, 4), 20.0, vec![]);
    default.issuer_default = true;
    let b =
        advance_eb_pool_with_action(&cfg, &a.state, &default, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert_eq!(b.pool_transition.cash_paid_by_tranche, vec![100.0]);
    assert_eq!(b.pool_transition.shares_delivered_by_tranche, vec![0]);
    assert!(b.state.provisional_exchanges.is_empty());
    cfg.settlement = EbGameSettlementConvention::ConfirmedProtectedAtElection;
    cfg.dividend_rules = vec![EbGameDividendRule::ConversionPriceAdjust];
    cfg.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 4),
        ex_date: d(1, 4),
        payment_date: d(1, 4),
        minor_units_per_share: 100,
    }];
    let a =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    let b = advance_eb_pool_with_action(
        &cfg,
        &a.state,
        &w8_node(d(1, 4), 19.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert_eq!(b.state.exchange_prices_minor_units, vec![900]);
    assert_eq!(b.state.frozen_entitlements[0].original_shares, 10);
    let c = advance_eb_pool_with_action(
        &cfg,
        &b.state,
        &w8_node(d(1, 5), 19.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert_eq!(c.pool_transition.shares_delivered_by_tranche, vec![10]);
}

#[test]
fn w8_k3b_mixed_plan_beats_both_pure_endpoints_in_finite_game() {
    let mut pool = w8_one_pool();
    pool.tranches[0].maturity_date = d(1, 4);
    pool.tranches[0].conversion_end = d(1, 4);
    pool.initial.lots[0].pledged_shares = 10;
    pool.initial.sponsor_free_cash_minor_units = 1000;
    pool.maintenance_ratio = 1.3;
    pool.topup_target_ratio = 1.3;
    pool.cure_sessions = 0;
    let mut cfg = w8_game(pool);
    cfg.initial.unpledged_lots = vec![EbShareLot {
        id: "source".into(),
        pledged_shares: 2,
        reserved_shares: 0,
        unlock_date: None,
        judicially_frozen: false,
        freeze_release_date: None,
        covenant_weight: 1.0,
    }];
    let cash = EbSponsorCureAction::TopUp {
        cash_minor_units: 1000,
        share_lots: vec![],
        fee_minor_units: 0,
    };
    let shares = EbSponsorCureAction::TopUp {
        cash_minor_units: 0,
        share_lots: vec![("source".into(), 2)],
        fee_minor_units: 0,
    };
    let mixed = EbSponsorCureAction::TopUp {
        cash_minor_units: 1000,
        share_lots: vec![("source".into(), 2)],
        fee_minor_units: 0,
    };
    cfg.sponsor_actions = vec![EbSponsorCureAction::Defer, cash, shares, mixed.clone()];
    let mut nodes = vec![
        w8_node(d(1, 3), 10.0, vec![(1, 1.0)]),
        w8_node(d(1, 4), 20.0, vec![]),
    ];
    nodes[0].session.liquidation_haircut = 1.0;
    let r = solve_eb_topup_dividend_game(
        &w8_pool_contracts(&cfg.pool),
        &market(10.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
        &nodes,
    )
    .unwrap();
    assert_eq!(r.initial_sponsor_action, mixed);
    assert_eq!(r.sponsor_wealth, 150.0);
    assert_eq!(r.price_per_unit_by_tranche, vec![100.0]);
}

#[test]
fn w8_k3b_n_of_m_latch_and_sequential_holder_grid_have_oracles() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.initial.lots[0].pledged_shares = 10;
    pool.maintenance_ratio = 1.2;
    pool.topup_target_ratio = 1.3;
    let mut cfg = w8_game(pool);
    cfg.breach_window_sessions = 3;
    cfg.breach_required_sessions = 2;
    let a = advance_eb_pool_with_action(
        &cfg,
        &cfg.initial,
        &w8_node(d(1, 3), 10.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert!(a.state.pool.cure_deadline.is_none());
    let b = advance_eb_pool_with_action(
        &cfg,
        &a.state,
        &w8_node(d(1, 4), 10.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert!(b.state.pool.cure_deadline.is_some());
    let mut pool = w8_one_pool();
    pool.tranches[0].delivery_lag_sessions = 0;
    pool.tranches[0].maturity_date = d(1, 3);
    pool.tranches[0].conversion_end = d(1, 3);
    pool.initial.lots[0].pledged_shares = 10;
    let mut cfg = w8_game(pool);
    cfg.holder_submission_choices = vec![vec![0, 1]];
    let nodes = vec![w8_node(d(1, 3), 20.0, vec![])];
    let r = solve_eb_topup_dividend_game(
        &w8_pool_contracts(&cfg.pool),
        &market(20.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
        &nodes,
    )
    .unwrap();
    assert_eq!(r.price_per_unit_by_tranche, vec![200.0]);
    assert_eq!(r.initial_holder_submissions[0].units, 1);
    assert_eq!(r.sponsor_wealth, 0.0);
    assert_eq!(r.maximum_unilateral_deviation_residual, 0.0);
}

#[test]
fn w8_k3b_cumulative_excess_pays_only_new_excess_and_preserves_source_cash() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.initial.lots[0].pledged_shares = 10;
    let mut cfg = w8_game(pool);
    cfg.dividend_rules = vec![EbGameDividendRule::CumulativeExcess {
        threshold_minor_units_per_share: 100,
    }];
    cfg.dividends = [(d(1, 3), 100), (d(1, 4), 50)]
        .into_iter()
        .map(|(date, amount)| EbGameDividendEvent {
            record_date: date,
            ex_date: date,
            payment_date: date,
            minor_units_per_share: amount,
        })
        .collect();
    let a = advance_eb_pool_with_action(
        &cfg,
        &cfg.initial,
        &w8_node(d(1, 3), 10.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert_eq!(a.dividend_cash_by_tranche_minor_units, vec![0]);
    assert_eq!(a.state.pool.collateral_cash_minor_units, 1000);
    let b = advance_eb_pool_with_action(
        &cfg,
        &a.state,
        &w8_node(d(1, 4), 10.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert_eq!(b.dividend_cash_by_tranche_minor_units, vec![500]);
    assert_eq!(b.state.pool.collateral_cash_minor_units, 1000);
    assert_eq!(
        b.state.cumulative_dividends_minor_units_per_share,
        vec![150]
    );
}

#[test]
fn w8_r2_f19_release_normal_delivery_dividend_and_residual_do_not_mix_diagnostics() {
    let mut cfg = w7_pool();
    cfg.tranches[0].exchange_price_minor_units = 3000;
    cfg.tranches[1].delivery_lag_sessions = 0;
    cfg.initial.active_units[0] = 0;
    cfg.initial.lots[0].pledged_shares = 13;
    cfg.initial.lots[0].reserved_shares = 3;
    cfg.initial.lots[0].judicially_frozen = true;
    cfg.initial.collateral_cash_minor_units = 1000;
    cfg.initial.pending_deliveries.push(EbPendingDelivery {
        tranche: 0,
        units: 1,
        lot_shares: vec![(0, 3)],
        delivery_date: d(1, 2),
        residual_minor_units: 1000,
        residual_payment_date: d(1, 2),
        shares_delivered: false,
        residual_paid: false,
    });
    cfg.legal_events = vec![EbLegalEvent::ReleaseFreeze {
        date: d(1, 4),
        lot: 0,
    }];
    let mut nodes = vec![
        w8_node(d(1, 3), 10.0, vec![(1, 1.0)]),
        w8_node(d(1, 4), 10.0, vec![]),
    ];
    nodes[1].session.dividend_minor_units_per_share = 100;
    nodes[1].submissions = vec![EbExchangeSubmission {
        date: d(1, 4),
        sequence: 1,
        tranche: 1,
        units: 1,
    }];
    let r = price_eb_multi_tranche_pledge_pool(
        &w8_pool_contracts(&cfg),
        &market(10.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
        &nodes,
    )
    .unwrap();
    assert_eq!(r.price_per_unit_by_tranche, vec![43.0, 100.0]);
    assert_eq!(r.delayed_frozen_recovery_value, 30.0);
}

#[test]
fn w8_k3b_blocked_realization_keeps_fixed_cash_discounting_and_requires_tail() {
    let mut pool = w8_one_pool();
    pool.initial.lots[0].judicially_frozen = true;
    pool.legal_events = vec![EbLegalEvent::ReleaseFreeze {
        date: d(1, 5),
        lot: 0,
    }];
    let cfg = w8_game(pool);
    let mut nodes = vec![
        w8_node(d(1, 3), 10.0, vec![(1, 1.0)]),
        w8_node(d(1, 5), 10.0, vec![]),
    ];
    nodes[0].issuer_default = true;
    let m = market(10.0, 0.0, 0.1, 0.0, 8.0);
    let r = solve_eb_topup_dividend_game(&w8_pool_contracts(&cfg.pool), &m, &cfg, &nodes).unwrap();
    let df = (-0.2_f64 / 365.0).exp();
    close(r.price_per_unit_by_tranche[0], 100.0 * df, 1e-12);
    close(r.sponsor_wealth, 50.0 * df, 1e-12);
    assert_eq!(r.delayed_frozen_recovery_value, 0.0);
    nodes.truncate(1);
    nodes[0].successors.clear();
    assert!(solve_eb_topup_dividend_game(&w8_pool_contracts(&cfg.pool), &m, &cfg, &nodes).is_err());
}

fn w9_sub(day: u8) -> Vec<EbExchangeSubmission> {
    vec![EbExchangeSubmission {
        date: d(1, day),
        sequence: 1,
        tranche: 0,
        units: 1,
    }]
}
#[test]
fn w9_f03_same_rank_maturity_is_pari_passu() {
    let mut cfg = w7_pool();
    cfg.initial.lots[0].pledged_shares = 0;
    cfg.initial.collateral_cash_minor_units = 10000;
    for t in &mut cfg.tranches {
        t.waterfall_rank = 0;
    }
    let r = advance_eb_pledge_pool(
        &cfg,
        &cfg.initial,
        &w7_session(d(1, 5)),
        &[],
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();
    assert_eq!(r.cash_paid_by_tranche, vec![50.0, 50.0]);
    let mut initial = cfg.initial.clone();
    initial.liquidation_started = true;
    let control = advance_eb_pledge_pool(
        &cfg,
        &initial,
        &w7_session(d(1, 5)),
        &[],
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();
    assert_eq!(control.cash_paid_by_tranche, vec![50.0, 50.0]);
}
#[test]
fn w9_f04_legal_default_restores_provisional_debt() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.initial.lots[0].pledged_shares = 10;
    pool.tranches[0].delivery_lag_sessions = 1;
    pool.legal_events
        .push(EbLegalEvent::StartLiquidation { date: d(1, 4) });
    let cfg = w8_game(pool);
    let mut node = w8_node(d(1, 3), 20.0, vec![]);
    node.submissions = w9_sub(3);
    let a =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    let b = advance_eb_pool_with_action(
        &cfg,
        &a.state,
        &w8_node(d(1, 4), 20.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert!(b.state.pool.liquidation_started);
    assert_eq!(b.pool_transition.shares_delivered_by_tranche, vec![0]);
    assert_eq!(b.pool_transition.cash_paid_by_tranche, vec![100.0]);
    let mut direct = w8_node(d(1, 4), 20.0, vec![]);
    direct.issuer_default = true;
    let control =
        advance_eb_pool_with_action(&cfg, &a.state, &direct, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert_eq!(control.pool_transition.cash_paid_by_tranche, vec![100.0]);
}
#[test]
fn w9_f05_same_close_cross_default_restores_new_provisional_debt() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w7_pool();
    pool.initial.lots[0].pledged_shares = 10;
    pool.tranches[1].conversion_end = d(1, 3);
    pool.tranches[1].maturity_date = d(1, 3);
    let cfg = w8_game(pool);
    let mut node = w8_node(d(1, 3), 20.0, vec![]);
    node.submissions = w9_sub(3);
    let a =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert!(a.state.pool.liquidation_started);
    assert!(a.state.provisional_exchanges.is_empty());
    let b = advance_eb_pool_with_action(
        &cfg,
        &a.state,
        &w8_node(d(1, 4), 10.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    )
    .unwrap();
    assert_eq!(a.state.pool.liquidation_claims_minor_units, vec![0, 0]);
    assert_eq!(a.pool_transition.cash_paid_by_tranche, vec![100.0, 100.0]);
    assert_eq!(a.state.pool.active_units, vec![0, 0]);
    assert_eq!(b.pool_transition.cash_paid_by_tranche, vec![0.0, 0.0]);
}
#[test]
fn w9_f06_skipped_cure_deadline_cannot_be_healed_late() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.tranches[0].conversion_end = d(1, 8);
    pool.tranches[0].maturity_date = d(1, 8);
    pool.initial.lots[0].pledged_shares = 10;
    pool.initial.last_session = Some(d(1, 3));
    pool.initial.cure_deadline = Some(d(1, 4));
    let cfg = w8_game(pool);
    let late = advance_eb_pool_with_action(
        &cfg,
        &cfg.initial,
        &w8_node(d(1, 5), 20.0, vec![]),
        &EbSponsorCureAction::Defer,
        &cal,
    );
    assert!(matches!(late, Err(CbPricingError::InvalidInput(_))));
    let mut due = w8_node(d(1, 4), 4.0, vec![]);
    due.session.max_sale_shares = 0;
    let on_time =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &due, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert!(on_time.state.pool.liquidation_started);
}
#[test]
fn w9_f07_fen_sale_proceeds_preserve_exact_ticks() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w8_one_pool();
    cfg.initial.lots[0].pledged_shares = 3;
    cfg.initial.liquidation_started = true;
    let mut s = w7_session(d(1, 3));
    s.stock_price = 0.29;
    let r = advance_eb_pledge_pool(&cfg, &cfg.initial, &s, &[], &cal).unwrap();
    assert_eq!(r.sold_shares, 3);
    assert_eq!(r.cash_paid_by_tranche, vec![0.87]);
}
#[test]
fn w9_f08_atomic_debt_remains_in_covenant() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut pool = w8_one_pool();
    pool.include_reserved_in_coverage = false;
    pool.initial.lots[0].pledged_shares = 10;
    pool.tranches[0].delivery_lag_sessions = 2;
    let cfg = w8_game(pool);
    let mut node = w8_node(d(1, 3), 4.0, vec![]);
    node.submissions = w9_sub(3);
    let r =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert_eq!(r.state.provisional_exchanges.len(), 1);
    assert_eq!(r.state.pool.cure_deadline, Some(d(1, 5)));
    node.submissions.clear();
    let control =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &node, &EbSponsorCureAction::Defer, &cal)
            .unwrap();
    assert_eq!(control.state.pool.cure_deadline, Some(d(1, 5)));
}
#[test]
fn w9_f09_ambiguous_unnamed_overlapping_freezes_are_rejected() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w8_one_pool();
    cfg.tranches[0].conversion_end = d(1, 8);
    cfg.tranches[0].maturity_date = d(1, 8);
    cfg.legal_events = vec![
        EbLegalEvent::Freeze {
            date: d(1, 3),
            lot: 0,
        },
        EbLegalEvent::Freeze {
            date: d(1, 4),
            lot: 0,
        },
        EbLegalEvent::ReleaseFreeze {
            date: d(1, 5),
            lot: 0,
        },
    ];
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    let b = advance_eb_pledge_pool(&cfg, &a.state, &w7_session(d(1, 4)), &[], &cal);
    assert!(matches!(b, Err(CbPricingError::InvalidInput(_))));
}
#[test]
fn w9_f13_absorbing_worthless_frozen_stock_finishes_without_tail() {
    let mut cfg = w8_one_pool();
    cfg.initial.lots[0].judicially_frozen = true;
    let mut node = w8_node(d(1, 3), 10.0, vec![]);
    node.issuer_default = true;
    node.underlying_default = true;
    let r = price_eb_multi_tranche_pledge_pool(
        &w8_pool_contracts(&cfg),
        &market(10.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
        &[node],
    );
    assert_eq!(r.unwrap().price_per_unit_by_tranche, vec![0.0]);
}

fn w9_judicial() -> (EbJudicialFreezeRolloverTerms, EbJudicialFreezeRolloverState) {
    let mut p = w8_one_pool();
    p.initial.lots[0].pledged_shares = 10;
    p.tranches[0].maturity_date = d(1, 12);
    p.tranches[0].conversion_end = d(1, 12);
    let pool = w8_game(p);
    let state = EbJudicialFreezeRolloverState::from_pool(&pool).unwrap();
    (
        EbJudicialFreezeRolloverTerms {
            pool,
            max_slices: 100,
            max_rolls: 3,
            max_explored_states: 10000,
        },
        state,
    )
}
fn w9_jnode(day: u8) -> EbJudicialFreezeRolloverNode {
    EbJudicialFreezeRolloverNode {
        pool_node: w8_node(d(1, day), 10.0, vec![]),
        legal_events: vec![],
        auction_bids: vec![],
        auction_settlement_date: d(1, day),
        court_release_date: d(1, day),
        authorized_disposal_cost_fen: 0,
        rollover_market_open: true,
        facility_offers: vec![],
    }
}
fn w9_jaction() -> EbJudicialFreezeRolloverAction {
    EbJudicialFreezeRolloverAction {
        action_id: "wait".into(),
        cure: EbSponsorCureAction::Defer,
        disposal_slice_id: None,
        disposal_quantity: 0,
        reserve_price_fen: 0,
        facility_offer_id: None,
    }
}
fn w9_order(id: &str, kind: EbJudicialOrderKind) -> EbJudicialOrder {
    EbJudicialOrder {
        order_id: id.into(),
        slice_id: "lot-a".into(),
        share_range: (0, 10),
        creditor_id: id.into(),
        kind,
        claim_cap_fen: 10000,
        freezes_fruits: false,
        pledgee_priority_recognized: true,
        expiry: EbJudicialExpiryRule::Never,
    }
}
fn w9_active(s: &EbJudicialFreezeRolloverState, id: &str) -> i64 {
    s.orders
        .iter()
        .filter(|o| o.order_id == id && o.kind == EbJudicialOrderKind::EffectiveFreeze)
        .map(|o| o.share_range.1 - o.share_range.0)
        .sum()
}
#[test]
fn w9_k3b_partial_queue_cascade_matches_independent_per_share_oracle_and_resume() {
    let (terms, initial) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut node = w9_jnode(3);
    node.legal_events = vec![
        EbJudicialLegalEvent::Issue(w9_order("A", EbJudicialOrderKind::EffectiveFreeze)),
        EbJudicialLegalEvent::Issue(w9_order(
            "C",
            EbJudicialOrderKind::WaitingFreeze { queue_order: 2 },
        )),
        EbJudicialLegalEvent::Issue(w9_order(
            "B",
            EbJudicialOrderKind::WaitingFreeze { queue_order: 1 },
        )),
    ];
    let start =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &node, &w9_jaction(), &cal)
            .unwrap();
    let mut oracle = vec![vec!["A", "B", "C"]; 10];
    let mut state = start.state;
    for (day, id, end) in [(4, "A", 4), (5, "A", 10), (8, "B", 3)] {
        let mut node = w9_jnode(day);
        node.legal_events = vec![EbJudicialLegalEvent::Release {
            order_id: id.into(),
            share_range: (0, end),
        }];
        let clone = state.clone();
        let t =
            advance_eb_judicial_freeze_rollover_state(&terms, &state, &node, &w9_jaction(), &cal)
                .unwrap();
        assert_eq!(
            t,
            advance_eb_judicial_freeze_rollover_state(&terms, &clone, &node, &w9_jaction(), &cal)
                .unwrap()
        );
        for share in &mut oracle[..end as usize] {
            share.retain(|o| *o != id);
        }
        for id in ["A", "B", "C"] {
            assert_eq!(
                w9_active(&t.state, id),
                oracle.iter().filter(|q| q.first() == Some(&id)).count() as i64
            );
        }
        assert!(t.state.pool.pool.lots.iter().all(|l| l.judicially_frozen));
        assert_eq!(t.share_conservation_residual, 0);
        assert_eq!(t.cash_conservation_residual_fen, 0);
        state = t.state;
    }
    assert_eq!(w9_active(&state, "B"), 7);
    assert_eq!(w9_active(&state, "C"), 3);
}
#[test]
fn w9_k3b_expiry_renewal_partial_scope_and_sparse_tail_admission() {
    let (terms, initial) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut a = w9_order("A", EbJudicialOrderKind::EffectiveFreeze);
    a.expiry = EbJudicialExpiryRule::Through(d(1, 4));
    let mut n = w9_jnode(3);
    n.legal_events = vec![
        EbJudicialLegalEvent::Issue(a),
        EbJudicialLegalEvent::Issue(w9_order(
            "B",
            EbJudicialOrderKind::WaitingFreeze { queue_order: 1 },
        )),
    ];
    let s = advance_eb_judicial_freeze_rollover_state(&terms, &initial, &n, &w9_jaction(), &cal)
        .unwrap()
        .state;
    let t =
        advance_eb_judicial_freeze_rollover_state(&terms, &s, &w9_jnode(4), &w9_jaction(), &cal)
            .unwrap();
    assert_eq!(w9_active(&t.state, "A"), 10); // inclusive through expiry
    let next = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &t.state,
        &w9_jnode(5),
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(w9_active(&next.state, "B"), 10);
    assert_eq!(next.promoted_shares, 10);
    assert!(
        advance_eb_judicial_freeze_rollover_state(&terms, &s, &w9_jnode(8), &w9_jaction(), &cal)
            .is_err()
    );
    let mut renew = w9_jnode(5);
    renew.legal_events = vec![EbJudicialLegalEvent::Renew {
        order_id: "A".into(),
        expiry: EbJudicialExpiryRule::Through(d(1, 7)),
    }];
    let renewed =
        advance_eb_judicial_freeze_rollover_state(&terms, &t.state, &renew, &w9_jaction(), &cal)
            .unwrap();
    assert_eq!(w9_active(&renewed.state, "A"), 10);
    let monday = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &renewed.state,
        &w9_jnode(8),
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(w9_active(&monday.state, "B"), 10);
    let mut partial = w9_jnode(3);
    let mut p = w9_order("partial", EbJudicialOrderKind::EffectiveFreeze);
    p.share_range = (2, 7);
    partial.legal_events = vec![EbJudicialLegalEvent::Issue(p)];
    let p =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &partial, &w9_jaction(), &cal)
            .unwrap();
    assert_eq!(w9_active(&p.state, "partial"), 5);
    assert_eq!(p.state.slices.len(), 3);
    assert_eq!(
        p.state
            .pool
            .pool
            .lots
            .iter()
            .filter(|l| !l.judicially_frozen)
            .map(|l| l.pledged_shares)
            .sum::<u64>(),
        5
    );
}
#[test]
fn w9_k3b_authorized_uniform_price_auction_controlled_proceeds_and_failed_settlement() {
    let (mut terms, mut initial) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    terms.pool.pool.tranches[0].principal_minor_units = 6000;
    terms.pool.initial.pool.active_units = vec![1];
    initial.tranches[0].principal_minor_units = 6000;
    let mut node = w9_jnode(3);
    let mut order = w9_order(
        "court",
        EbJudicialOrderKind::JudicialMark {
            disposal_authorized: true,
        },
    );
    order.claim_cap_fen = 4000;
    node.legal_events = vec![EbJudicialLegalEvent::Issue(order)];
    node.auction_bids = vec![
        EbJudicialAuctionBid {
            bidder_id: "one".into(),
            quantity: 5,
            price_fen: 1200,
            funded_cash_fen: 6000,
            pays_on_settlement: true,
        },
        EbJudicialAuctionBid {
            bidder_id: "two".into(),
            quantity: 5,
            price_fen: 1000,
            funded_cash_fen: 5000,
            pays_on_settlement: true,
        },
    ];
    node.authorized_disposal_cost_fen = 1000;
    node.auction_settlement_date = d(1, 4);
    node.court_release_date = d(1, 5);
    let action = EbJudicialFreezeRolloverAction {
        disposal_slice_id: Some("lot-a".into()),
        disposal_quantity: 8,
        ..w9_jaction()
    };
    let auction =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &node, &action, &cal).unwrap();
    assert_eq!(
        auction.auction_fills,
        vec![("one".into(), 5), ("two".into(), 3)]
    );
    assert_eq!(auction.settled_auction_fen, 0);
    assert_eq!(auction.state.pool.pool.collateral_cash_minor_units, 0);
    assert_eq!(auction.state.pool.pool.lots[0].pledged_shares, 10); // title has not passed
    let settled = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &auction.state,
        &w9_jnode(4),
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(settled.settled_auction_fen, 8000);
    assert_eq!(settled.auction_costs_fen, 1000);
    assert_eq!(settled.state.court_cash[0].controlled_proceeds_fen, 7000);
    assert_eq!(settled.state.pool.pool.lots[0].pledged_shares, 2);
    let mut release = w9_jnode(5);
    release.pool_node.issuer_default = true;
    release.legal_events = vec![EbJudicialLegalEvent::ReleaseControlledCash {
        cash_id: "lot-a:19725".into(),
    }];
    if let EbJudicialLegalEvent::ReleaseControlledCash { cash_id } = &mut release.legal_events[0] {
        *cash_id = settled.state.court_cash[0].cash_id.clone();
    }
    let paid = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &settled.state,
        &release,
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(
        paid.pool_transition
            .pool_transition
            .cash_paid_minor_units_by_tranche,
        vec![6000]
    );
    assert_eq!(paid.state.competing_creditor_recoveries_fen["court"], 1000);
    assert_eq!(paid.cash_conservation_residual_fen, 0);
    node.auction_bids[1].pays_on_settlement = false;
    let failed =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &node, &action, &cal).unwrap();
    let failed = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &failed.state,
        &w9_jnode(4),
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(failed.state.pool.pool.lots[0].pledged_shares, 10);
    assert!(failed.state.court_cash.is_empty());
}
#[test]
fn w9_k3b_mark_permission_fruits_and_escrow_do_not_cure_free_cash() {
    let (terms, initial) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut n = w9_jnode(3);
    let mut mark = w9_order(
        "mark",
        EbJudicialOrderKind::JudicialMark {
            disposal_authorized: false,
        },
    );
    mark.freezes_fruits = true;
    n.legal_events = vec![EbJudicialLegalEvent::Issue(mark)];
    n.pool_node.session.dividend_minor_units_per_share = 10;
    let t = advance_eb_judicial_freeze_rollover_state(&terms, &initial, &n, &w9_jaction(), &cal)
        .unwrap();
    assert_eq!(t.state.court_cash[0].controlled_proceeds_fen, 100);
    assert_eq!(t.state.pool.pool.collateral_cash_minor_units, 0);
    let sell = EbJudicialFreezeRolloverAction {
        disposal_slice_id: Some("lot-a".into()),
        disposal_quantity: 1,
        ..w9_jaction()
    };
    assert!(
        advance_eb_judicial_freeze_rollover_state(&terms, &t.state, &w9_jnode(4), &sell, &cal)
            .is_err()
    );
}
fn w9_offer(kind: EbRolloverFacilityKind) -> EbRolloverFacilityOffer {
    EbRolloverFacilityOffer {
        offer_id: "fund".into(),
        lender_id: "bank".into(),
        tranche: 0,
        kind,
        advance_fen: if kind == EbRolloverFacilityKind::Refinancing {
            10000
        } else {
            0
        },
        repayment_fen: 10600,
        fee_fen: 100,
        max_ltv: 1.0,
        spread_bps: 500,
        new_maturity: d(1, 5),
        waterfall_rank: 0,
    }
}
#[test]
fn w9_k3b_rollover_is_not_cash_refinancing_is_funded_and_new_debt_survives() {
    let (mut terms, mut initial) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    terms.pool.pool.tranches[0].maturity_date = d(1, 3);
    terms.pool.pool.tranches[0].conversion_end = d(1, 3);
    initial.tranches = terms.pool.pool.tranches.clone();
    initial.pool.pool.sponsor_free_cash_minor_units = 500;
    initial.lender_cash_fen.insert("bank".into(), 10000);
    let mut n = w9_jnode(3);
    n.facility_offers = vec![w9_offer(EbRolloverFacilityKind::Rollover)];
    let action = EbJudicialFreezeRolloverAction {
        facility_offer_id: Some("fund".into()),
        ..w9_jaction()
    };
    let roll =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &n, &action, &cal).unwrap();
    assert_eq!(roll.state.pool.pool.collateral_cash_minor_units, 0);
    assert_eq!(roll.state.pool.pool.active_units, vec![1]);
    assert_eq!(roll.state.tranches[0].principal_minor_units, 10600);
    assert_eq!(roll.state.tranches[0].maturity_date, d(1, 5));
    assert_eq!(roll.state.pool.pool.sponsor_free_cash_minor_units, 400);
    n.facility_offers = vec![w9_offer(EbRolloverFacilityKind::Refinancing)];
    let refinance =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &n, &action, &cal).unwrap();
    assert_eq!(refinance.state.pool.pool.active_units, vec![0, 1]);
    assert_eq!(refinance.state.lender_cash_fen["bank"], 0);
    assert_eq!(refinance.state.paid_by_tranche_fen[0], 10000);
    assert_eq!(refinance.refinanced_principal_fen, 10000);
    assert_eq!(refinance.cash_conservation_residual_fen, 0);
    initial.lender_cash_fen.insert("bank".into(), 9999);
    assert!(
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &n, &action, &cal).is_err()
    );
    n.rollover_market_open = false;
    assert!(
        advance_eb_judicial_freeze_rollover_state(&terms, &roll.state, &n, &action, &cal).is_err()
    );
}
#[test]
fn w9_exact_proceeds_cover_haircut_impact_and_prices_immediately_below_ticks() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for (price, haircut, impact, expected) in [
        (0.29, 0.0, 0.0, 87),
        (0.29, 0.1, 0.0, 78),
        (f64::from_bits(0.29f64.to_bits() - 1), 0.0, 0.0, 86),
        (0.001, 0.0, 0.0, 0),
    ] {
        let mut cfg = w8_one_pool();
        cfg.initial.lots[0].pledged_shares = 3;
        cfg.initial.liquidation_started = true;
        let mut n = w7_session(d(1, 3));
        n.stock_price = price;
        n.liquidation_haircut = haircut;
        n.impact_per_float = impact;
        let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &n, &[], &cal).unwrap();
        assert_eq!(t.cash_paid_minor_units_by_tranche, vec![expected]);
    }
    let mut cfg = w8_one_pool();
    cfg.initial.lots[0].pledged_shares = 3;
    cfg.initial.liquidation_started = true;
    let mut n = w7_session(d(1, 3));
    n.stock_price = 0.29;
    n.impact_per_float = 10.0;
    let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &n, &[], &cal).unwrap();
    assert_eq!(t.cash_paid_minor_units_by_tranche, vec![84]);
}

#[test]
fn w9_k3b_finite_refinancing_game_selects_funded_rollover_by_independent_wealth_oracle() {
    let (mut terms, mut initial) = w9_judicial();
    terms.pool.pool.tranches[0].maturity_date = d(1, 3);
    terms.pool.pool.tranches[0].conversion_end = d(1, 3);
    initial.tranches = terms.pool.pool.tranches.clone();
    initial.pool.pool.sponsor_free_cash_minor_units = 500;
    initial.lender_cash_fen.insert("bank".into(), 10000);
    let mut root = w9_jnode(3);
    root.pool_node.successors = vec![(1, 1.0)];
    let mut roll = w9_offer(EbRolloverFacilityKind::Rollover);
    roll.offer_id = "roll".into();
    let mut refinance = w9_offer(EbRolloverFacilityKind::Refinancing);
    refinance.offer_id = "refinance".into();
    refinance.repayment_fen = 11000;
    refinance.fee_fen = 200;
    root.facility_offers = vec![refinance, roll];
    let mut end = w9_jnode(5);
    end.pool_node.session.stock_price = 12.0;
    end.auction_bids = vec![EbJudicialAuctionBid {
        bidder_id: "buyer".into(),
        quantity: 10,
        price_fen: 1200,
        funded_cash_fen: 12000,
        pays_on_settlement: true,
    }];
    let roll_action = EbJudicialFreezeRolloverAction {
        action_id: "roll".into(),
        facility_offer_id: Some("roll".into()),
        ..w9_jaction()
    };
    let refinance_action = EbJudicialFreezeRolloverAction {
        action_id: "refinance".into(),
        facility_offer_id: Some("refinance".into()),
        ..w9_jaction()
    };
    let sale = EbJudicialFreezeRolloverAction {
        disposal_slice_id: Some("lot-a".into()),
        disposal_quantity: 10,
        ..w9_jaction()
    };
    let contracts = w8_pool_contracts(&terms.pool.pool);
    let mut cfg = EbJudicialFreezeRolloverGameConfig {
        terms,
        initial,
        sponsor_actions: vec![vec![refinance_action, roll_action], vec![sale]],
        max_actions_per_state: 4,
        max_depth: 8,
    };
    let m = market(10.0, 0.0, 0.0, 0.0, 0.0);
    let report = solve_eb_judicial_freeze_disposal_and_rollover_game(
        &contracts,
        &m,
        &cfg,
        &[root.clone(), end.clone()],
    )
    .unwrap();
    // Independent terminal arithmetic over the supplied two-offer menu:
    // refinance: 5-2+120-110 = 13; rollover: 5-1+120-106 = 18.
    assert_eq!(report.sponsor_wealth, 18.0);
    assert_eq!(report.value_by_tranche, vec![106.0]);
    assert_eq!(report.policy.last().unwrap().action.action_id, "roll");
    assert!(report.policy.last().unwrap().facility_accepted);
    assert_eq!(report.lender_wealth["bank"], 100.0);
    cfg.terms.max_explored_states = 1;
    assert!(matches!(
        solve_eb_judicial_freeze_disposal_and_rollover_game(&contracts, &m, &cfg, &[root, end]),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
#[test]
fn w9_atomic_zero_lag_default_restores_same_close_claims_and_all_ingress_agree() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for lag in [0, 1] {
        let mut p = w7_pool();
        p.initial.lots[0].pledged_shares = 10;
        p.tranches[0].delivery_lag_sessions = lag;
        p.tranches[1].conversion_end = d(1, 3);
        p.tranches[1].maturity_date = d(1, 3);
        let cfg = w8_game(p);
        let mut n = w8_node(d(1, 3), 20.0, vec![]);
        n.submissions = w9_sub(3);
        let t =
            advance_eb_pool_with_action(&cfg, &cfg.initial, &n, &EbSponsorCureAction::Defer, &cal)
                .unwrap();
        assert_eq!(
            t.pool_transition.cash_paid_minor_units_by_tranche,
            vec![10000, 10000]
        );
        assert_eq!(t.pool_transition.shares_delivered_by_tranche, vec![0, 0]);
        assert!(t.state.provisional_exchanges.is_empty());
    }
    let mut p = w8_one_pool();
    p.initial.lots[0].pledged_shares = 10;
    p.tranches[0].delivery_lag_sessions = 1;
    let mut cfg = w8_game(p);
    let mut n = w8_node(d(1, 3), 20.0, vec![]);
    n.submissions = w9_sub(3);
    let pending =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &n, &EbSponsorCureAction::Defer, &cal)
            .unwrap()
            .state;
    let mut direct = w8_node(d(1, 4), 20.0, vec![]);
    direct.issuer_default = true;
    let a = advance_eb_pool_with_action(&cfg, &pending, &direct, &EbSponsorCureAction::Defer, &cal)
        .unwrap();
    cfg.pool
        .legal_events
        .push(EbLegalEvent::StartLiquidation { date: d(1, 4) });
    direct.issuer_default = false;
    let b = advance_eb_pool_with_action(&cfg, &pending, &direct, &EbSponsorCureAction::Defer, &cal)
        .unwrap();
    assert_eq!(a.state, b.state);
    assert_eq!(a.pool_transition, b.pool_transition);
}

#[test]
fn w9_equal_rank_remainder_is_stable_under_ids_and_large_exact_proceeds() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = w7_pool();
    cfg.initial.lots[0].pledged_shares = 0;
    cfg.initial.collateral_cash_minor_units = 10001;
    for t in &mut cfg.tranches {
        t.waterfall_rank = 0;
    }
    let a = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 5)), &[], &cal).unwrap();
    assert_eq!(a.cash_paid_minor_units_by_tranche, vec![5001, 5000]);
    cfg.tranches.swap(0, 1);
    let b = advance_eb_pledge_pool(&cfg, &cfg.initial, &w7_session(d(1, 5)), &[], &cal).unwrap();
    assert_eq!(b.cash_paid_minor_units_by_tranche, vec![5000, 5001]);
    let mut cfg = w8_one_pool();
    let shares = 30_000_000_000_000_003u64;
    cfg.initial.lots[0].pledged_shares = shares;
    cfg.initial.liquidation_started = true;
    cfg.tranches[0].principal_minor_units = 10u128.pow(25);
    let mut session = w7_session(d(1, 3));
    session.max_sale_shares = shares;
    session.stock_price = 0.29;
    let t = advance_eb_pledge_pool(&cfg, &cfg.initial, &session, &[], &cal).unwrap();
    assert_eq!(
        t.cash_paid_minor_units_by_tranche,
        vec![u128::from(shares) * 29]
    );
}
#[test]
fn w9_coverage_conventions_do_not_confuse_protected_and_provisional_property() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for include in [false, true] {
        for settlement in [
            EbGameSettlementConvention::AtomicAtDelivery,
            EbGameSettlementConvention::ConfirmedProtectedAtElection,
        ] {
            let mut p = w8_one_pool();
            p.initial.lots[0].pledged_shares = 10;
            p.include_reserved_in_coverage = include;
            p.tranches[0].delivery_lag_sessions = 1;
            let mut cfg = w8_game(p);
            cfg.settlement = settlement;
            let mut n = w8_node(d(1, 3), 4.0, vec![]);
            n.submissions = w9_sub(3);
            let first = advance_eb_pool_with_action(
                &cfg,
                &cfg.initial,
                &n,
                &EbSponsorCureAction::Defer,
                &cal,
            )
            .unwrap();
            let counted = include || settlement == EbGameSettlementConvention::AtomicAtDelivery;
            assert_eq!(
                first.state.pool.cure_deadline,
                if counted { Some(d(1, 5)) } else { None }
            );
            let done = advance_eb_pool_with_action(
                &cfg,
                &first.state,
                &w8_node(d(1, 4), 4.0, vec![]),
                &EbSponsorCureAction::Defer,
                &cal,
            )
            .unwrap();
            assert_eq!(done.pool_transition.shares_delivered_by_tranche, vec![10]);
            assert!(done.state.pool.cure_deadline.is_none());
            assert!(done.state.provisional_exchanges.is_empty());
        }
    }
}
#[test]
fn w9_cure_strategic_and_explicit_default_share_the_same_atomic_barrier() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut p = w8_one_pool();
    p.initial.lots[0].pledged_shares = 10;
    p.tranches[0].delivery_lag_sessions = 1;
    let cfg = w8_game(p);
    let mut n = w8_node(d(1, 3), 20.0, vec![]);
    n.submissions = w9_sub(3);
    let mut state =
        advance_eb_pool_with_action(&cfg, &cfg.initial, &n, &EbSponsorCureAction::Defer, &cal)
            .unwrap()
            .state;
    state.pool.cure_deadline = Some(d(1, 4));
    let mut n = w8_node(d(1, 4), 4.0, vec![]);
    let cure =
        advance_eb_pool_with_action(&cfg, &state, &n, &EbSponsorCureAction::Defer, &cal).unwrap();
    let strategic = advance_eb_pool_with_action(
        &cfg,
        &state,
        &n,
        &EbSponsorCureAction::StrategicDefault,
        &cal,
    )
    .unwrap();
    n.issuer_default = true;
    let explicit =
        advance_eb_pool_with_action(&cfg, &state, &n, &EbSponsorCureAction::Defer, &cal).unwrap();
    assert_eq!(cure.pool_transition, strategic.pool_transition);
    assert_eq!(cure.pool_transition, explicit.pool_transition);
    assert_eq!(
        cure.pool_transition.cash_paid_minor_units_by_tranche,
        vec![4000]
    );
    assert_eq!(cure.pool_transition.shares_delivered_by_tranche, vec![0]);
}
#[test]
fn w9_legacy_initial_freeze_and_same_day_release_renewal_are_unambiguous() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut p = w8_one_pool();
    p.initial.lots[0].judicially_frozen = true;
    p.legal_events = vec![EbLegalEvent::Freeze {
        date: d(1, 3),
        lot: 0,
    }];
    assert!(advance_eb_pledge_pool(&p, &p.initial, &w7_session(d(1, 3)), &[], &cal).is_err());
    p.legal_events.push(EbLegalEvent::ReleaseFreeze {
        date: d(1, 3),
        lot: 0,
    });
    let t = advance_eb_pledge_pool(&p, &p.initial, &w7_session(d(1, 3)), &[], &cal).unwrap();
    assert!(t.state.lots[0].judicially_frozen);
}

#[test]
fn w9_k3b_partial_overlaps_promote_only_free_subranges_and_preserve_pending_claims() {
    let (mut terms, mut initial) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    terms.pool.pool.tranches[0].units = 2;
    terms.pool.pool.tranches[0].delivery_lag_sessions = 2;
    initial.tranches = terms.pool.pool.tranches.clone();
    initial.pool.pool.active_units[0] = 2;
    initial.pool.pool.lots[0].pledged_shares = 30;
    initial.slices[0].share_end = 30;
    let mut n = w9_jnode(3);
    n.pool_node.submissions = w9_sub(3);
    let pending =
        advance_eb_judicial_freeze_rollover_state(&terms, &initial, &n, &w9_jaction(), &cal)
            .unwrap();
    assert_eq!(pending.state.pool.provisional_exchanges.len(), 1);
    let mut n = w9_jnode(4);
    let mut a = w9_order("A", EbJudicialOrderKind::EffectiveFreeze);
    a.share_range = (10, 20);
    let mut b = w9_order("B", EbJudicialOrderKind::WaitingFreeze { queue_order: 1 });
    b.share_range = (15, 25);
    n.legal_events = vec![
        EbJudicialLegalEvent::Issue(a),
        EbJudicialLegalEvent::Issue(b),
    ];
    let split =
        advance_eb_judicial_freeze_rollover_state(&terms, &pending.state, &n, &w9_jaction(), &cal)
            .unwrap();
    assert_eq!(w9_active(&split.state, "A"), 10);
    assert_eq!(w9_active(&split.state, "B"), 5);
    assert_eq!(
        split
            .state
            .pool
            .pool
            .lots
            .iter()
            .map(|l| l.reserved_shares)
            .sum::<u64>(),
        10
    );
    assert_eq!(split.debt_conservation_residual_fen, 0);
    let delivered = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &split.state,
        &w9_jnode(5),
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(
        delivered
            .pool_transition
            .pool_transition
            .shares_delivered_by_tranche,
        vec![10]
    );
    assert_eq!(delivered.debt_conservation_residual_fen, 0);
    assert_eq!(delivered.share_conservation_residual, 0);
    assert_eq!(
        delivered
            .state
            .pool
            .pool
            .lots
            .iter()
            .map(|l| l.pledged_shares)
            .sum::<u64>(),
        20
    );
}

#[test]
fn w9_f13_transient_zero_quote_does_not_erase_frozen_property() {
    let mut cfg = w8_one_pool();
    cfg.initial.lots[0].judicially_frozen = true;
    let mut n = w8_node(d(1, 3), 0.0, vec![]);
    n.issuer_default = true;
    assert!(matches!(
        price_eb_multi_tranche_pledge_pool(
            &w8_pool_contracts(&cfg),
            &market(10.0, 0.0, 0.0, 0.0, 0.0),
            &cfg,
            &[n]
        ),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn w10_r2_f06_authorization_keeps_queue_occupancy_until_sale() {
    let (terms, s) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut n = w9_jnode(3);
    n.legal_events = vec![
        EbJudicialLegalEvent::Issue(w9_order("A", EbJudicialOrderKind::EffectiveFreeze)),
        EbJudicialLegalEvent::Issue(w9_order(
            "B",
            EbJudicialOrderKind::WaitingFreeze { queue_order: 1 },
        )),
    ];
    let t = advance_eb_judicial_freeze_rollover_state(&terms, &s, &n, &w9_jaction(), &cal).unwrap();
    let mut n = w9_jnode(4);
    n.legal_events = vec![EbJudicialLegalEvent::AuthorizeDisposal {
        order_id: "A".into(),
        pledgee_priority_recognized: true,
    }];
    let t = advance_eb_judicial_freeze_rollover_state(&terms, &t.state, &n, &w9_jaction(), &cal)
        .unwrap();
    assert_eq!(t.promoted_shares, 0);
    assert_eq!(w9_active(&t.state, "B"), 0);
    let mut n = w9_jnode(5);
    n.auction_bids = vec![EbJudicialAuctionBid {
        bidder_id: "buyer".into(),
        quantity: 10,
        price_fen: 1000,
        funded_cash_fen: 10000,
        pays_on_settlement: true,
    }];
    let a = EbJudicialFreezeRolloverAction {
        disposal_slice_id: Some("lot-a".into()),
        disposal_quantity: 10,
        ..w9_jaction()
    };
    let u = advance_eb_judicial_freeze_rollover_state(&terms, &t.state, &n, &a, &cal).unwrap();
    assert_eq!(u.settled_auction_fen, 10000);
    assert_eq!(u.share_conservation_residual, 0);
    assert_eq!(w9_active(&u.state, "B"), 0);
}
#[test]
fn w10_r2_f07_storage_order_cannot_select_competing_fruit_creditor() {
    let (terms, s) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for reverse in [false, true] {
        let mut a = w9_order("A", EbJudicialOrderKind::EffectiveFreeze);
        a.freezes_fruits = true;
        a.pledgee_priority_recognized = false;
        let mut b = w9_order("B", EbJudicialOrderKind::WaitingFreeze { queue_order: 1 });
        b.freezes_fruits = true;
        b.pledgee_priority_recognized = false;
        let mut n = w9_jnode(3);
        n.legal_events = vec![
            EbJudicialLegalEvent::Issue(a),
            EbJudicialLegalEvent::Issue(b),
        ];
        if reverse {
            n.legal_events.reverse();
        }
        n.pool_node.session.dividend_minor_units_per_share = 10;
        assert!(matches!(
            advance_eb_judicial_freeze_rollover_state(&terms, &s, &n, &w9_jaction(), &cal),
            Err(CbPricingError::UnsupportedClause(_))
        ));
        for event in &mut n.legal_events {
            if let EbJudicialLegalEvent::Issue(order) = event {
                order.creditor_id = "shared".into();
            }
        }
        let t =
            advance_eb_judicial_freeze_rollover_state(&terms, &s, &n, &w9_jaction(), &cal).unwrap();
        assert_eq!(t.state.court_cash[0].order_id, "A");
        let mut next = w9_jnode(4);
        next.legal_events = vec![EbJudicialLegalEvent::ReleaseControlledCash {
            cash_id: t.state.court_cash[0].cash_id.clone(),
        }];
        let released =
            advance_eb_judicial_freeze_rollover_state(&terms, &t.state, &next, &w9_jaction(), &cal)
                .unwrap();
        assert_eq!(
            released.state.competing_creditor_recoveries_fen["shared"],
            100
        );
        assert_eq!(released.cash_conservation_residual_fen, 0);
    }
}
#[test]
fn w10_r2_f08_released_order_cannot_be_resurrected() {
    let (terms, s) = w9_judicial();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut a = w9_order("A", EbJudicialOrderKind::EffectiveFreeze);
    a.expiry = EbJudicialExpiryRule::Through(d(1, 3));
    let mut n = w9_jnode(3);
    n.legal_events = vec![
        EbJudicialLegalEvent::Issue(a),
        EbJudicialLegalEvent::Issue(w9_order(
            "B",
            EbJudicialOrderKind::WaitingFreeze { queue_order: 1 },
        )),
    ];
    let t = advance_eb_judicial_freeze_rollover_state(&terms, &s, &n, &w9_jaction(), &cal).unwrap();
    let u = advance_eb_judicial_freeze_rollover_state(
        &terms,
        &t.state,
        &w9_jnode(4),
        &w9_jaction(),
        &cal,
    )
    .unwrap();
    assert_eq!(w9_active(&u.state, "B"), 10);
    let mut n = w9_jnode(5);
    n.legal_events = vec![EbJudicialLegalEvent::Renew {
        order_id: "A".into(),
        expiry: EbJudicialExpiryRule::Through(d(1, 8)),
    }];
    assert!(
        advance_eb_judicial_freeze_rollover_state(&terms, &u.state, &n, &w9_jaction(), &cal)
            .is_err()
    );
}
#[test]
fn w10_r2_f09_absorbing_default_delivers_title_but_no_stale_value() {
    let (mut terms, initial) = w9_judicial();
    terms.pool.settlement = EbGameSettlementConvention::ConfirmedProtectedAtElection;
    let mut root = w9_jnode(3);
    root.pool_node.submissions = vec![EbExchangeSubmission {
        date: d(1, 3),
        sequence: 1,
        tranche: 0,
        units: 1,
    }];
    root.pool_node.successors = vec![(1, 1.0)];
    let mut end = w9_jnode(4);
    end.pool_node.underlying_default = true;
    let contracts = w8_pool_contracts(&terms.pool.pool);
    let cfg = EbJudicialFreezeRolloverGameConfig {
        terms,
        initial,
        sponsor_actions: vec![vec![w9_jaction()]; 2],
        max_actions_per_state: 2,
        max_depth: 8,
    };
    let r = solve_eb_judicial_freeze_disposal_and_rollover_game(
        &contracts,
        &market(10.0, 0.0, 0.0, 0.0, 0.0),
        &cfg,
        &[root, end],
    )
    .unwrap();
    assert_eq!(r.value_by_tranche, vec![0.0]);
}
#[test]
fn w10_r2_f10_unresolved_competing_terminal_property_is_not_free_surplus() {
    let (mut terms, mut initial) = w9_judicial();
    terms.pool.pool.tranches[0].maturity_date = d(1, 3);
    terms.pool.pool.tranches[0].conversion_end = d(1, 3);
    initial.tranches = terms.pool.pool.tranches.clone();
    initial.pool.pool.collateral_cash_minor_units = 10000;
    let mut n = w9_jnode(3);
    n.legal_events = vec![EbJudicialLegalEvent::Issue(w9_order(
        "court",
        EbJudicialOrderKind::EffectiveFreeze,
    ))];
    let contracts = w8_pool_contracts(&terms.pool.pool);
    let cfg = EbJudicialFreezeRolloverGameConfig {
        terms,
        initial,
        sponsor_actions: vec![vec![w9_jaction()]],
        max_actions_per_state: 2,
        max_depth: 8,
    };
    assert!(
        matches!(solve_eb_judicial_freeze_disposal_and_rollover_game(&contracts,&market(10.0,0.0,0.0,0.0,0.0),&cfg,&[n]),Err(CbPricingError::UnsupportedClause(e)) if e=="terminal sponsor property remains under an unresolved competing judicial freeze claim")
    );
}
fn w10_eat(day: u8, phase: u16) -> InstitutionalInstant {
    InstitutionalInstant {
        date: d(1, day),
        phase,
        sequence: 0,
    }
}
fn w10_eratio(n: u128, d: u128) -> ExactRatio {
    ExactRatio {
        numerator: n,
        denominator: d,
    }
}
fn w10_property(start: i64, end: i64) -> EbPropertyIntervalV10 {
    EbPropertyIntervalV10 {
        lot_id: "lot-a".into(),
        start,
        end,
    }
}
fn w10_eb_cfg() -> EbJudicialFreezeRolloverGameConfigV10 {
    let (mut base, s) = w9_judicial();
    base.pool.pool.maintenance_ratio = 0.01;
    base.pool.pool.liquidation_ratio = 0.0;
    EbJudicialFreezeRolloverGameConfigV10 {
        base,
        initial: EbJudicialFreezeRolloverStateV10 {
            dividend_payees: Default::default(),
            pool: s.pool,
            tranches: s.tranches,
            slices: s.slices,
            unpledged_slices: vec![],
            orders: vec![],
            activations: vec![],
            permissions: vec![],
            court_claims: Default::default(),
            court_cash: vec![],
            fruit_entitlements: vec![],
            awards: vec![],
            bidder_accounts: Default::default(),
            lender_cash_fen: Default::default(),
            refinancing_lenders: Default::default(),
            holder_cash_accounts_fen: vec![0],
            holder_delivered_property: vec![vec![]],
            last_processed: None,
            last_interest_accrual_date: d(1, 3),
            rolls: 0,
        },
        activation_expiry_table: vec![],
        max_auctions_per_node: 8,
        max_awards: 100,
        max_actions_per_stage: 16,
        max_depth: 100,
    }
}
fn w10_enode(day: u8, phase: u16, kind: EbNodeKindV10) -> EbJudicialFreezeRolloverNodeV10 {
    let exchange = matches!(kind, EbNodeKindV10::ExchangeSession);
    EbJudicialFreezeRolloverNodeV10 {
        at: w10_eat(day, phase),
        kind,
        exchange_session: exchange.then(|| w7_session(d(1, day))),
        observed_mark_fen: w10_eratio(1000, 1),
        issuer_default: false,
        underlying_default: false,
        cash_settlement_open: true,
        securities_settlement_open: true,
        cash_account_gross_growth: w10_eratio(1, 1),
        legal_events: vec![],
        auctions: vec![],
        auction_settlements: vec![],
        facilities: vec![],
        stages: vec![],
        successors: vec![],
    }
}
fn w10_order(
    cfg: &mut EbJudicialFreezeRolloverGameConfigV10,
    id: &str,
    status: EbOrderStatusV10,
    expiry: EbFreezeExpiryV10,
) -> EbJudicialOrderV10 {
    cfg.initial.court_claims.insert(
        id.into(),
        EbCourtClaimV10 {
            claim_id: id.into(),
            creditor_id: format!("creditor-{id}"),
            cap_fen: 5000,
            recovered_fen: 0,
        },
    );
    EbJudicialOrderV10 {
        order_id: id.into(),
        claim_id: id.into(),
        registered_at: w10_eat(3, 0),
        scope: vec![w10_property(0, 10)],
        requested_shares: 10,
        initial_status: status,
        expiry,
        freezes_fruits: true,
    }
}
fn w10_plan() -> EbSponsorPlanV10 {
    EbSponsorPlanV10 {
        cash_topup_fen: 0,
        share_topups: vec![],
        fee_fen: 0,
        strategic_default: false,
        disposals: vec![],
        financing_package_id: None,
    }
}
fn w10_ezero(t: &EbJudicialFreezeRolloverTransitionV10) {
    assert_eq!(
        (t.cash_residual_fen, t.title_residual, t.debt_residual_fen),
        (0, 0, 0)
    );
}
fn w10_active(s: &EbJudicialFreezeRolloverStateV10, id: &str) -> i64 {
    s.activations
        .iter()
        .filter(|a| a.order_id == id && matches!(a.status, EbOrderStatusV10::EffectiveFreeze))
        .map(|a| a.property.end - a.property.start)
        .sum()
}
#[test]
fn w10_k3b_fragment_activation_clocks_and_branch_resume() {
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::Never,
    );
    let b = w10_order(
        &mut cfg,
        "B",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::ActivationRelative {
            rule_id: "duration".into(),
        },
    );
    for (start, end) in [(4, 6), (5, 8)] {
        cfg.activation_expiry_table.push(EbActivationExpiryRowV10 {
            rule_id: "duration".into(),
            activated_at: w10_eat(start, 0),
            legal_through: d(1, end),
            registry_release_at: w10_eat(end, 0),
        });
    }
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = vec![
        EbJudicialLegalEventV10::Issue(a),
        EbJudicialLegalEventV10::Issue(b),
    ];
    let t =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &[], &cal).unwrap();
    assert_eq!(w10_active(&t.state, "B"), 0);
    let mut n = w10_enode(4, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = vec![EbJudicialLegalEventV10::Release {
        order_id: "A".into(),
        scope: vec![w10_property(0, 4)],
    }];
    let u = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &n, &[], &cal).unwrap();
    assert_eq!(w10_active(&u.state, "B"), 4);
    w10_ezero(&u);
    let mut n = w10_enode(5, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = vec![EbJudicialLegalEventV10::Release {
        order_id: "A".into(),
        scope: vec![w10_property(4, 10)],
    }];
    let v = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &u.state, &n, &[], &cal).unwrap();
    let replay =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &u.state.clone(), &n, &[], &cal)
            .unwrap();
    assert_eq!(format!("{:?}", v.state), format!("{:?}", replay.state));
    assert_eq!(w10_active(&v.state, "B"), 10);
    let final_state = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &v.state,
        &w10_enode(6, 0, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(w10_active(&final_state.state, "B"), 6);
    assert!(final_state.state.pool.covenant_history.is_empty());
}
#[test]
fn w10_k3b_sunday_nominal_expiry_releases_at_monday_registry_close() {
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::Absolute {
            legal_through: d(1, 7),
            registry_release_at: w10_eat(8, 3),
        },
    );
    let b = w10_order(
        &mut cfg,
        "B",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = vec![
        EbJudicialLegalEventV10::Issue(a),
        EbJudicialLegalEventV10::Issue(b),
    ];
    let t =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &[], &cal).unwrap();
    let monday = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &t.state,
        &w10_enode(8, 1, EbNodeKindV10::ExchangeSession),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(w10_active(&monday.state, "A"), 10);
    assert_eq!(w10_active(&monday.state, "B"), 0);
    let close = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &monday.state,
        &w10_enode(8, 3, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(w10_active(&close.state, "A"), 0);
    assert_eq!(w10_active(&close.state, "B"), 10);
    assert_eq!(
        close.state.pool.covenant_history,
        monday.state.pool.covenant_history
    );
    let mut renew = w10_enode(9, 0, EbNodeKindV10::LegalOnly);
    renew.legal_events = vec![EbJudicialLegalEventV10::Renew {
        order_id: "A".into(),
        scope: vec![w10_property(0, 10)],
        registered_at: w10_eat(9, 0),
        expiry: EbFreezeExpiryV10::Never,
    }];
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &close.state, &renew, &[], &cal)
            .is_err()
    );
}
#[test]
fn w10_k3b_saturday_legal_nodes_cannot_trade_or_double_accrue() {
    let cfg = w10_eb_cfg();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let n = w10_enode(6, 0, EbNodeKindV10::LegalOnly);
    let t =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &[], &cal).unwrap();
    assert_eq!(t.state.pool.pool.last_session, None);
    assert!(t.state.pool.covenant_history.is_empty());
    let mut p = w10_plan();
    p.cash_topup_fen = 1;
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &n,
            &[EbJudicialActionV10::Sponsor(p)],
            &cal
        )
        .is_err()
    );
    let mut next = w10_enode(6, 1, EbNodeKindV10::LegalOnly);
    next.cash_account_gross_growth = w10_eratio(2, 1);
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &next, &[], &cal).is_err()
    );
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &w10_enode(6, 0, EbNodeKindV10::ExchangeSession),
            &[],
            &cal
        )
        .is_err()
    );
}
fn w10_auction_cfg() -> (
    EbJudicialFreezeRolloverGameConfigV10,
    EbJudicialFreezeRolloverNodeV10,
    EbSponsorPlanV10,
) {
    let mut cfg = w10_eb_cfg();
    cfg.initial.bidder_accounts.insert(
        "buyer".into(),
        EbBidderAccountV10 {
            bidder_id: "buyer".into(),
            cash_fen: 10000,
            committed_cash_fen: 0,
            purchased_property: vec![],
        },
    );
    let order = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::Never,
    );
    let rule = EbControlledProceedsRuleV10 {
        instruction_id: "permission".into(),
        controlling_order_id: "A".into(),
        property: vec![w10_property(0, 10)],
        ranked_claim_groups: vec![
            vec![EbCashClaimRefV10::CourtClaim("A".into())],
            vec![EbCashClaimRefV10::SponsorSurplus],
        ],
    };
    let mut n = w10_enode(3, 0, EbNodeKindV10::ExchangeSession);
    n.legal_events = vec![
        EbJudicialLegalEventV10::Issue(order),
        EbJudicialLegalEventV10::AuthorizeDisposal(rule),
    ];
    n.auctions = vec![EbAuctionBookV10 {
        auction_id: "auction".into(),
        sequence: 1,
        bids: vec![EbJudicialAuctionBid {
            bidder_id: "buyer".into(),
            quantity: 8,
            price_fen: 1000,
            funded_cash_fen: 10000,
            pays_on_settlement: true,
        }],
        settlement_deadline: w10_eat(5, 1),
        earliest_court_release: w10_eat(5, 2),
        cost_per_settled_share_fen: 125,
        nonrefundable_cost_fen: 0,
    }];
    let mut p = w10_plan();
    p.disposals = vec![EbDisposalRequestV10 {
        auction_id: "auction".into(),
        property: vec![w10_property(0, 10)],
        reserve_price_fen: 1000,
        authorization_id: Some("permission".into()),
    }];
    (cfg, n, p)
}
#[test]
fn w10_k3b_partial_dvp_exact_3_3000_375_2625_7_and_failure() {
    let (cfg, n, p) = w10_auction_cfg();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &n,
        &[EbJudicialActionV10::Sponsor(p)],
        &cal,
    )
    .unwrap();
    assert_eq!(t.state.bidder_accounts["buyer"].committed_cash_fen, 8000);
    assert_eq!(t.state.pool.pool.collateral_cash_minor_units, 0);
    let mut settle = w10_enode(4, 1, EbNodeKindV10::SettlementOnly);
    settle.auction_settlements = vec![EbAuctionSettlementV10 {
        award_id: t.state.awards[0].award_id.clone(),
        settled_property: vec![w10_property(0, 3)],
        cash_paid_fen: 3000,
        final_attempt: false,
    }];
    let u =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &settle, &[], &cal).unwrap();
    w10_ezero(&u);
    assert_eq!(u.newly_settled_shares, 3);
    assert_eq!(u.state.court_cash[0].balance_fen, 2625);
    assert_eq!(
        u.state
            .pool
            .pool
            .lots
            .iter()
            .map(|l| l.pledged_shares)
            .sum::<u64>(),
        7
    );
    assert_eq!(u.state.bidder_accounts["buyer"].cash_fen, 7000);
    assert_eq!(u.state.bidder_accounts["buyer"].committed_cash_fen, 5000);
    settle.at = w10_eat(5, 1);
    settle.auction_settlements[0].settled_property = vec![w10_property(3, 4)];
    settle.auction_settlements[0].cash_paid_fen = 1000;
    settle.auction_settlements[0].final_attempt = true;
    let v =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &u.state, &settle, &[], &cal).unwrap();
    assert_eq!(
        v.state
            .court_cash
            .iter()
            .map(|c| c.balance_fen)
            .sum::<u128>(),
        3500
    );
    assert_eq!(v.state.bidder_accounts["buyer"].committed_cash_fen, 0);
    assert_eq!(
        v.state
            .pool
            .pool
            .lots
            .iter()
            .map(|l| l.pledged_shares)
            .sum::<u64>(),
        6
    );
    w10_ezero(&v);
    let mut duplicate = settle;
    duplicate.at = w10_eat(5, 2);
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &v.state, &duplicate, &[], &cal)
            .is_err()
    );
}
#[test]
fn w10_k3b_dvp_rejects_underpayment_closed_settlement_and_overlap() {
    let (cfg, n, p) = w10_auction_cfg();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &n,
        &[EbJudicialActionV10::Sponsor(p.clone())],
        &cal,
    )
    .unwrap();
    let mut settle = w10_enode(4, 1, EbNodeKindV10::SettlementOnly);
    settle.auction_settlements = vec![EbAuctionSettlementV10 {
        award_id: t.state.awards[0].award_id.clone(),
        settled_property: vec![w10_property(0, 3)],
        cash_paid_fen: 2999,
        final_attempt: false,
    }];
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &settle, &[], &cal).is_err()
    );
    settle.auction_settlements[0].cash_paid_fen = 3000;
    settle.securities_settlement_open = false;
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &settle, &[], &cal).is_err()
    );
    let mut p = p;
    p.disposals.push(p.disposals[0].clone());
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &n,
            &[EbJudicialActionV10::Sponsor(p)],
            &cal
        )
        .is_err()
    );
}
#[test]
fn w10_k3b_shared_bidder_budget_and_explicit_auction_sequence() {
    let (mut cfg, mut n, mut p) = w10_auction_cfg();
    cfg.initial
        .bidder_accounts
        .get_mut("buyer")
        .unwrap()
        .cash_fen = 5000;
    n.auctions[0].bids[0].quantity = 4;
    n.auctions[0].cost_per_settled_share_fen = 0;
    let mut second = n.auctions[0].clone();
    second.auction_id = "second".into();
    second.sequence = 2;
    n.auctions.push(second);
    p.disposals[0].property = vec![w10_property(0, 4)];
    let mut r = p.disposals[0].clone();
    r.auction_id = "second".into();
    r.property = vec![w10_property(4, 10)];
    p.disposals.push(r);
    p.disposals.reverse();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &n,
        &[EbJudicialActionV10::Sponsor(p)],
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();
    assert_eq!(t.state.bidder_accounts["buyer"].committed_cash_fen, 5000);
    assert_eq!(t.state.awards[0].auction_id, "auction");
    assert_eq!(t.state.awards[0].property, vec![w10_property(0, 4)]);
    assert_eq!(t.state.awards[1].property, vec![w10_property(4, 5)]);
    w10_ezero(&t);
}
#[test]
fn w10_k3b_shared_court_cap_and_equal_rank_one_fen_remainders() {
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::Never,
    );
    let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = vec![EbJudicialLegalEventV10::Issue(a)];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut s = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &[], &cal)
        .unwrap()
        .state;
    let rule = EbControlledProceedsRuleV10 {
        instruction_id: "distribution".into(),
        controlling_order_id: "A".into(),
        property: vec![w10_property(0, 10)],
        ranked_claim_groups: vec![
            vec![EbCashClaimRefV10::CourtClaim("A".into())],
            vec![EbCashClaimRefV10::SponsorSurplus],
        ],
    };
    for id in ["cash1", "cash2"] {
        s.court_cash.push(EbControlledCashV10 {
            cash_id: id.into(),
            balance_fen: 3000,
            earliest_release: w10_eat(4, 0),
            restraining_orders: vec!["A".into()],
            proceeds_rule: Some(rule.clone()),
        });
    }
    let mut n = w10_enode(4, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = ["cash1", "cash2"]
        .iter()
        .map(|id| EbJudicialLegalEventV10::ReleaseControlledCash {
            cash_id: (*id).into(),
            amount_fen: 3000,
            instruction_id: "distribution".into(),
        })
        .collect();
    let t = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &s, &n, &[], &cal).unwrap();
    assert_eq!(t.state.court_claims["A"].recovered_fen, 5000);
    assert_eq!(t.state.pool.pool.sponsor_free_cash_minor_units, 1000);
    w10_ezero(&t);
    s.court_claims.insert(
        "B".into(),
        EbCourtClaimV10 {
            claim_id: "B".into(),
            creditor_id: "different".into(),
            cap_fen: 5000,
            recovered_fen: 0,
        },
    );
    s.court_cash.truncate(1);
    s.court_cash[0].balance_fen = 1;
    s.court_cash[0]
        .proceeds_rule
        .as_mut()
        .unwrap()
        .ranked_claim_groups = vec![vec![
        EbCashClaimRefV10::CourtClaim("B".into()),
        EbCashClaimRefV10::CourtClaim("A".into()),
    ]];
    n.legal_events.truncate(1);
    if let EbJudicialLegalEventV10::ReleaseControlledCash { amount_fen, .. } =
        &mut n.legal_events[0]
    {
        *amount_fen = 1;
    }
    let t = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &s, &n, &[], &cal).unwrap();
    assert_eq!(t.state.court_claims["A"].recovered_fen, 1);
    assert_eq!(t.state.court_claims["B"].recovered_fen, 0);
    w10_ezero(&t);
}

fn w10_financing_fixture(
    cash: u128,
) -> (
    EbJudicialFreezeRolloverGameConfigV10,
    EbJudicialFreezeRolloverNodeV10,
    Vec<EbJudicialActionV10>,
) {
    let mut cfg = w10_eb_cfg();
    let mut second = cfg.initial.tranches[0].clone();
    second.id = "second".into();
    cfg.initial.tranches.push(second.clone());
    cfg.base.pool.pool.tranches.push(second);
    cfg.initial.pool.pool.active_units.push(1);
    cfg.initial.pool.pool.liquidation_claims_minor_units.push(0);
    cfg.initial.pool.exchange_prices_minor_units.push(1000);
    cfg.initial
        .pool
        .cumulative_dividends_minor_units_per_share
        .push(0);
    cfg.initial.holder_cash_accounts_fen.push(0);
    cfg.initial.holder_delivered_property.push(vec![]);
    cfg.initial.slices[0].share_end = 30;
    cfg.initial.pool.pool.lots[0].pledged_shares = 30;
    cfg.initial.lender_cash_fen.insert("bank".into(), cash);
    cfg.base
        .pool
        .dividend_rules
        .push(EbGameDividendRule::EscrowRetention);
    let offers = (0..2)
        .map(|i| EbRolloverFacilityOffer {
            offer_id: format!("fund-{i}"),
            lender_id: "bank".into(),
            tranche: i,
            kind: EbRolloverFacilityKind::Refinancing,
            advance_fen: 10000,
            repayment_fen: 10600 + 200 * i as u128,
            fee_fen: 0,
            max_ltv: 1.0,
            spread_bps: 600,
            new_maturity: d(1, 15),
            waterfall_rank: 0,
        })
        .collect();
    let mut n = w10_enode(3, 0, EbNodeKindV10::ExchangeSession);
    n.facilities = vec![EbRefinancingPackageV10 {
        package_id: "joint".into(),
        offers,
        consent_order: vec![InstitutionalActor::EbLender("bank".into())],
        eligible_collateral: vec![w10_property(0, 30)],
        joint_max_ltv: w10_eratio(1, 1),
    }];
    let mut p = w10_plan();
    p.financing_package_id = Some("joint".into());
    let actions = vec![
        EbJudicialActionV10::Sponsor(p),
        EbJudicialActionV10::Consent {
            actor: InstitutionalActor::EbLender("bank".into()),
            package_id: "joint".into(),
            accept: true,
        },
    ];
    (cfg, n, actions)
}
#[test]
fn w10_k3b_joint_refinancing_15000_20000_21400_and_atomic_duplicate_rejection() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let (cfg, n, a) = w10_financing_fixture(15000);
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &a, &cal).is_err()
    );
    assert_eq!(cfg.initial.lender_cash_fen["bank"], 15000);
    let (cfg, n, a) = w10_financing_fixture(20000);
    let t =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &a, &cal).unwrap();
    assert_eq!(t.state.lender_cash_fen["bank"], 0);
    assert_eq!(t.state.holder_cash_accounts_fen, vec![10000, 10000]);
    assert_eq!(
        t.state
            .tranches
            .iter()
            .map(|t| t.principal_minor_units)
            .sum::<u128>(),
        21400
    );
    w10_ezero(&t);
    let mut bad = n;
    bad.facilities[0].offers[1].tranche = 0;
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &bad, &a, &cal).is_err()
    );
}
#[test]
fn w10_k3b_second_refinance_pays_current_lender_not_original_holder() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let (cfg, n, a) = w10_financing_fixture(20000);
    let t =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &a, &cal).unwrap();
    let mut s = t.state;
    s.lender_cash_fen.insert("new-bank".into(), 22000);
    let mut n = w10_enode(4, 0, EbNodeKindV10::ExchangeSession);
    let offers = (0..2)
        .map(|i| EbRolloverFacilityOffer {
            offer_id: format!("new-{i}"),
            lender_id: "new-bank".into(),
            tranche: i,
            kind: EbRolloverFacilityKind::Refinancing,
            advance_fen: s.tranches[i].principal_minor_units,
            repayment_fen: 11000,
            fee_fen: 0,
            max_ltv: 1.0,
            spread_bps: 100,
            new_maturity: d(1, 16),
            waterfall_rank: 0,
        })
        .collect();
    n.facilities = vec![EbRefinancingPackageV10 {
        package_id: "again".into(),
        offers,
        consent_order: vec![InstitutionalActor::EbLender("new-bank".into())],
        eligible_collateral: vec![w10_property(0, 30)],
        joint_max_ltv: w10_eratio(1, 1),
    }];
    let mut p = w10_plan();
    p.financing_package_id = Some("again".into());
    let a = [
        EbJudicialActionV10::Sponsor(p),
        EbJudicialActionV10::Consent {
            actor: InstitutionalActor::EbLender("new-bank".into()),
            package_id: "again".into(),
            accept: true,
        },
    ];
    let u = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &s, &n, &a, &cal).unwrap();
    assert_eq!(u.state.lender_cash_fen["bank"], 21400);
    assert_eq!(u.state.lender_cash_fen["new-bank"], 600);
    assert_eq!(u.state.holder_cash_accounts_fen, vec![10000, 10000]);
    w10_ezero(&u);
}
fn w10_eb_deviation_config() -> InstitutionalDeviationConfig {
    InstitutionalDeviationConfig {
        scope: DeviationScope::RootAndAllFeasibleSubgames,
        epsilon_cny: 1e-8,
        max_histories: 10000,
        max_action_evaluations: 10000,
        max_depth: 100,
    }
}
#[test]
fn w10_k3b_solver_independent_sponsor_deviation_and_nonzero_rate_cash() {
    let mut cfg = w10_eb_cfg();
    cfg.initial.pool.pool.active_units[0] = 0;
    cfg.initial.pool.pool.sponsor_free_cash_minor_units = 1000;
    let mut n = w10_enode(3, 0, EbNodeKindV10::ExchangeSession);
    let mut fee = w10_plan();
    fee.fee_fen = 100;
    n.stages = vec![EbJudicialStageV10 {
        actor: InstitutionalActor::EbSponsor,
        actions: vec![
            ("free".into(), EbJudicialActionV10::Sponsor(w10_plan())),
            ("fee".into(), EbJudicialActionV10::Sponsor(fee)),
        ],
    }];
    let contracts = w8_pool_contracts(&cfg.base.pool.pool);
    let m = market(10.0, 0.0, 0.05, 0.0, 0.0);
    let nodes = [n];
    let r = solve_eb_judicial_freeze_disposal_and_rollover_game_v10(&contracts, &m, &cfg, &nodes)
        .unwrap();
    assert!(r.independent_deviation_residual.is_none());
    assert!((r.actor_values_cny[&InstitutionalActor::EbSponsor] - 110.0).abs() < 1e-8);
    let verify = |p: &FrozenInstitutionalPolicy| {
        verify_eb_judicial_freeze_rollover_equilibrium_deviation(
            &contracts,
            &m,
            EbJudicialDeviationProblem::Extended {
                config: &cfg,
                nodes: &nodes,
                policy: p,
            },
            &w10_eb_deviation_config(),
        )
        .unwrap()
    };
    assert_eq!(verify(&r.policy).epsilon_equilibrium, Some(true));
    let mut bad = r.policy;
    bad.decisions[0].action_id = "fee".into();
    let v = verify(&bad);
    assert_eq!(v.epsilon_equilibrium, Some(false));
    let gain = v.maximum_root_gain.unwrap();
    assert!(gain.lower_cny <= 1.0 && gain.upper_cny >= 1.0);
    bad.decisions.clear();
    assert!(matches!(
        verify(&bad).coverage,
        DeviationCoverage::Incomplete { .. }
    ));
}
#[test]
fn w10_k3b_unvalued_financing_tail_budget_and_missing_activation_are_not_certified() {
    let (cfg, n, _) = w10_financing_fixture(20000);
    let contracts = w8_pool_contracts(&cfg.base.pool.pool);
    let m = market(10.0, 0.0, 0.0, 0.0, 0.0);
    let p = FrozenInstitutionalPolicy { decisions: vec![] };
    let v = verify_eb_judicial_freeze_rollover_equilibrium_deviation(
        &contracts,
        &m,
        EbJudicialDeviationProblem::Extended {
            config: &cfg,
            nodes: &[n],
            policy: &p,
        },
        &w10_eb_deviation_config(),
    )
    .unwrap();
    assert!(matches!(v.coverage, DeviationCoverage::Incomplete { .. }));
    assert_eq!(v.epsilon_equilibrium, None);
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::ActivationRelative {
            rule_id: "missing".into(),
        },
    );
    let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    n.legal_events.push(EbJudicialLegalEventV10::Issue(a));
    assert!(matches!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &n,
            &[],
            &ChinaExchangeCalendar::sse_2024().unwrap()
        ),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn w10_k3b_repaired_w9_reduction_13_vs_18_and_offpath_lender_consent() {
    let mut cfg = w10_eb_cfg();
    cfg.initial.tranches[0].maturity_date = d(1, 3);
    cfg.initial.tranches[0].conversion_end = d(1, 3);
    cfg.base.pool.pool.tranches = cfg.initial.tranches.clone();
    cfg.initial.pool.pool.sponsor_free_cash_minor_units = 500;
    cfg.initial.lender_cash_fen.insert("bank".into(), 10000);
    cfg.initial.bidder_accounts.insert(
        "buyer".into(),
        EbBidderAccountV10 {
            bidder_id: "buyer".into(),
            cash_fen: 12000,
            committed_cash_fen: 0,
            purchased_property: vec![],
        },
    );
    let mut root = w10_enode(3, 0, EbNodeKindV10::ExchangeSession);
    root.successors = vec![(1, 1.0)];
    for kind in [
        EbRolloverFacilityKind::Rollover,
        EbRolloverFacilityKind::Refinancing,
    ] {
        let mut o = w9_offer(kind);
        let id = if kind == EbRolloverFacilityKind::Rollover {
            "roll"
        } else {
            "refinance"
        };
        o.offer_id = id.into();
        if kind == EbRolloverFacilityKind::Refinancing {
            o.repayment_fen = 11000;
            o.fee_fen = 200;
        }
        root.facilities.push(EbRefinancingPackageV10 {
            package_id: id.into(),
            offers: vec![o],
            consent_order: if kind == EbRolloverFacilityKind::Rollover {
                vec![InstitutionalActor::EbHolder(0)]
            } else {
                vec![InstitutionalActor::EbLender("bank".into())]
            },
            eligible_collateral: vec![w10_property(0, 10)],
            joint_max_ltv: w10_eratio(1, 1),
        });
    }
    root.stages.push(EbJudicialStageV10 {
        actor: InstitutionalActor::EbSponsor,
        actions: ["roll", "refinance"]
            .iter()
            .map(|id| {
                let mut p = w10_plan();
                p.financing_package_id = Some((*id).into());
                ((*id).into(), EbJudicialActionV10::Sponsor(p))
            })
            .collect(),
    });
    for actor in [
        InstitutionalActor::EbLender("bank".into()),
        InstitutionalActor::EbHolder(0),
    ] {
        let actions = ["roll", "refinance"]
            .iter()
            .flat_map(|id| {
                [false, true].map(|accept| {
                    (
                        format!("{id}-{accept}"),
                        EbJudicialActionV10::Consent {
                            actor: actor.clone(),
                            package_id: (*id).into(),
                            accept,
                        },
                    )
                })
            })
            .collect();
        root.stages.push(EbJudicialStageV10 { actor, actions });
    }
    let mut tail = w10_enode(5, 0, EbNodeKindV10::ExchangeSession);
    tail.observed_mark_fen = w10_eratio(1200, 1);
    tail.auctions = vec![EbAuctionBookV10 {
        auction_id: "sale".into(),
        sequence: 0,
        bids: vec![EbJudicialAuctionBid {
            bidder_id: "buyer".into(),
            quantity: 10,
            price_fen: 1200,
            funded_cash_fen: 12000,
            pays_on_settlement: true,
        }],
        settlement_deadline: tail.at.clone(),
        earliest_court_release: tail.at.clone(),
        cost_per_settled_share_fen: 0,
        nonrefundable_cost_fen: 0,
    }];
    tail.auction_settlements = vec![EbAuctionSettlementV10 {
        award_id: "sale:buyer:fee=0".into(),
        settled_property: vec![w10_property(0, 10)],
        cash_paid_fen: 12000,
        final_attempt: true,
    }];
    let mut sale = w10_plan();
    sale.disposals = vec![EbDisposalRequestV10 {
        auction_id: "sale".into(),
        property: vec![w10_property(0, 10)],
        reserve_price_fen: 1200,
        authorization_id: None,
    }];
    tail.stages = vec![EbJudicialStageV10 {
        actor: InstitutionalActor::EbSponsor,
        actions: vec![("sale".into(), EbJudicialActionV10::Sponsor(sale))],
    }];
    let contracts = w8_pool_contracts(&cfg.base.pool.pool);
    let m = market(10.0, 0.0, 0.0, 0.0, 0.0);
    let nodes = [root, tail];
    let r = solve_eb_judicial_freeze_disposal_and_rollover_game_v10(&contracts, &m, &cfg, &nodes)
        .unwrap();
    assert!(
        (r.actor_values_cny[&InstitutionalActor::EbSponsor] - 18.0).abs() < 1e-8,
        "{:?} {:?}",
        r.actor_values_cny,
        r.policy
            .decisions
            .iter()
            .filter(|d| d.node == 0)
            .collect::<Vec<_>>()
    );
    assert!((r.actor_values_cny[&InstitutionalActor::EbHolder(0)] - 106.0).abs() < 1e-8);
    let budget = w10_eb_deviation_config();
    let verify = |p: &FrozenInstitutionalPolicy| {
        verify_eb_judicial_freeze_rollover_equilibrium_deviation(
            &contracts,
            &m,
            EbJudicialDeviationProblem::Extended {
                config: &cfg,
                nodes: &nodes,
                policy: p,
            },
            &budget,
        )
        .unwrap()
    };
    assert_eq!(verify(&r.policy).epsilon_equilibrium, Some(true));
    let mut bad = r.policy.clone();
    for d in &mut bad.decisions {
        if d.node == 0
            && d.actor == InstitutionalActor::EbLender("bank".into())
            && d.action_id == "refinance-true"
        {
            d.action_id = "refinance-false".into();
        }
    }
    let v = verify(&bad);
    assert_eq!(v.epsilon_equilibrium, Some(false));
    assert!(
        v.actors
            .iter()
            .find(|a| a.actor == InstitutionalActor::EbLender("bank".into()))
            .unwrap()
            .maximum_subgame_gain
            .as_ref()
            .unwrap()
            .lower_cny
            > 9.99
    );
}
#[test]
fn w10_k3b_legal_settlement_delivery_and_default_restore_do_not_count_closes() {
    let cfg = w10_eb_cfg();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let root = w10_enode(3, 0, EbNodeKindV10::ExchangeSession);
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &root,
        &[EbJudicialActionV10::Exchange {
            tranche: 0,
            units: 1,
        }],
        &cal,
    )
    .unwrap();
    assert_eq!(t.state.pool.pool.pending_deliveries.len(), 1);
    let settle = w10_enode(4, 0, EbNodeKindV10::SettlementOnly);
    let u =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &settle, &[], &cal).unwrap();
    assert_eq!(u.newly_settled_shares, 10);
    assert_eq!(u.state.pool.covenant_history, t.state.pool.covenant_history);
    assert_eq!(u.state.pool.pool.last_session, Some(d(1, 3)));
    w10_ezero(&u);
    let mut default = settle;
    default.issuer_default = true;
    let v =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &default, &[], &cal).unwrap();
    assert!(v.state.holder_delivered_property[0].is_empty());
    assert_eq!(v.state.pool.pool.liquidation_claims_minor_units[0], 10000);
    assert_eq!(v.state.pool.pool.lots[0].pledged_shares, 10);
    assert!(v.state.pool.provisional_exchanges.is_empty());
    w10_ezero(&v);
}

#[test]
fn w10_k3b_detached_holder_payment_keeps_the_fruit_phase() {
    let mut cfg = w10_eb_cfg();
    cfg.base.pool.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 3),
        ex_date: d(1, 4),
        payment_date: d(1, 5),
        minor_units_per_share: 10,
    }];
    cfg.base.pool.dividend_rules[0] = EbGameDividendRule::FullPassThrough;
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let advance = |s: &EbJudicialFreezeRolloverStateV10, day, phase| {
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            s,
            &w10_enode(day, phase, EbNodeKindV10::LegalOnly),
            &[],
            &cal,
        )
    };
    let recorded = advance(&cfg.initial, 3, 3).unwrap();
    let ex = advance(&recorded.state, 4, 0).unwrap();
    assert_eq!(ex.state.fruit_entitlements[0].payment_at, w10_eat(5, 3));
    assert_eq!(ex.state.fruit_entitlements[0].amount_fen, 0);
    let early = advance(&ex.state, 5, 0).unwrap();
    assert_eq!(early.state.holder_cash_accounts_fen, [0]);
    assert_eq!(early.state.pool.dividend_receivables.len(), 1);
    assert!(advance(&early.state, 5, 4).is_err());
    let paid = advance(&early.state, 5, 3).unwrap();
    let late = advance(&paid.state, 5, 4).unwrap();
    for t in [&paid, &late] {
        assert_eq!(t.state.holder_cash_accounts_fen, [100]);
        assert!(t.state.pool.dividend_receivables.is_empty());
        w10_ezero(t);
    }

    // Imported date-only receivables already identify the frozen creditor.
    let mut resumed = recorded.state;
    resumed.fruit_entitlements.clear();
    let resumed = advance(&resumed, 3, 4).unwrap();
    assert_eq!(resumed.state.pool.dividend_receivables.len(), 1);
    let resumed = advance(&resumed.state, 4, 0).unwrap();
    let resumed = advance(&resumed.state, 5, 0).unwrap();
    assert_eq!(resumed.state.holder_cash_accounts_fen, [100]);
    w10_ezero(&resumed);
}
#[test]
fn w10_k3b_recorded_fruit_survives_partial_sale_and_waiting_restraint() {
    let (mut cfg, n, p) = w10_auction_cfg();
    cfg.base.pool.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 3),
        ex_date: d(1, 4),
        payment_date: d(1, 5),
        minor_units_per_share: 10,
    }];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &n,
        &[EbJudicialActionV10::Sponsor(p)],
        &cal,
    )
    .unwrap();
    assert_eq!(t.state.fruit_entitlements[0].amount_fen, 100);
    let mut settle = w10_enode(4, 0, EbNodeKindV10::SettlementOnly);
    settle.auction_settlements = vec![EbAuctionSettlementV10 {
        award_id: t.state.awards[0].award_id.clone(),
        settled_property: vec![w10_property(0, 3)],
        cash_paid_fen: 3000,
        final_attempt: true,
    }];
    let u =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &settle, &[], &cal).unwrap();
    let v = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &u.state,
        &w10_enode(5, 0, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(
        v.state
            .court_cash
            .iter()
            .filter(|c| c.cash_id.starts_with("dividend:"))
            .map(|c| c.balance_fen)
            .sum::<u128>(),
        100
    );
    assert_eq!(v.state.pool.pool.collateral_cash_minor_units, 0);
    w10_ezero(&v);
}
#[test]
fn w10_k3b_timely_weekend_renewal_and_exact_cash_growth_discount() {
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::Absolute {
            legal_through: d(1, 7),
            registry_release_at: w10_eat(8, 3),
        },
    );
    let b = w10_order(
        &mut cfg,
        "B",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let mut root = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    root.legal_events = vec![
        EbJudicialLegalEventV10::Issue(a),
        EbJudicialLegalEventV10::Issue(b),
    ];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &root, &[], &cal)
        .unwrap();
    let mut renewal = w10_enode(7, 0, EbNodeKindV10::LegalOnly);
    renewal.legal_events = vec![EbJudicialLegalEventV10::Renew {
        order_id: "A".into(),
        scope: vec![w10_property(0, 10)],
        registered_at: w10_eat(7, 0),
        expiry: EbFreezeExpiryV10::Never,
    }];
    let u =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &renewal, &[], &cal).unwrap();
    let v = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &u.state,
        &w10_enode(8, 3, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(w10_active(&v.state, "A"), 10);
    assert_eq!(w10_active(&v.state, "B"), 0);
    let mut cfg = w10_eb_cfg();
    cfg.initial.pool.pool.active_units[0] = 0;
    cfg.initial.pool.pool.lots[0].pledged_shares = 0;
    cfg.initial.slices[0].share_end = 0;
    cfg.initial.pool.pool.sponsor_free_cash_minor_units = 1000;
    let mut root = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    root.successors = vec![(1, 1.0)];
    let mut tail = w10_enode(4, 0, EbNodeKindV10::LegalOnly);
    tail.cash_account_gross_growth = w10_eratio(11, 10);
    let m = market(10.0, 0.0, 0.05, 0.0, 0.0);
    let contracts = w8_pool_contracts(&cfg.base.pool.pool);
    let r = solve_eb_judicial_freeze_disposal_and_rollover_game_v10(
        &contracts,
        &m,
        &cfg,
        &[root, tail],
    )
    .unwrap();
    let oracle = 11.0 * (-0.05_f64 / 365.0).exp();
    assert!((r.actor_values_cny[&InstitutionalActor::EbSponsor] - oracle).abs() < 1e-10);
}

#[test]
fn w10_k3b_deliveries_keep_exact_tranche_and_lot_identity_across_splits() {
    for lag in [0, 1] {
        let (mut cfg, mut node, _) = w10_financing_fixture(20000);
        node.facilities.clear();
        for t in &mut cfg.initial.tranches {
            t.delivery_lag_sessions = lag;
        }
        cfg.base.pool.pool.tranches = cfg.initial.tranches.clone();
        cfg.initial.slices[0].share_end = 4;
        cfg.initial.pool.pool.lots[0].pledged_shares = 4;
        let mut second = cfg.initial.slices[0].clone();
        second.slice_id = "lot-b".into();
        second.lot_id = "lot-b".into();
        second.share_end = 16;
        cfg.initial.slices.push(second);
        let mut lot = cfg.initial.pool.pool.lots[0].clone();
        lot.id = "lot-b".into();
        lot.pledged_shares = 16;
        cfg.initial.pool.pool.lots.push(lot);
        let cal = ChinaExchangeCalendar::sse_2024().unwrap();
        let t = advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &node,
            &[
                EbJudicialActionV10::Exchange {
                    tranche: 1,
                    units: 1,
                },
                EbJudicialActionV10::Exchange {
                    tranche: 0,
                    units: 1,
                },
            ],
            &cal,
        )
        .unwrap();
        let state = if lag == 0 {
            t.state
        } else {
            advance_eb_judicial_freeze_rollover_state_v10(
                &cfg,
                &t.state,
                &w10_enode(4, 0, EbNodeKindV10::SettlementOnly),
                &[],
                &cal,
            )
            .unwrap()
            .state
        };
        for h in &state.holder_delivered_property {
            assert_eq!(
                h.iter()
                    .map(|l| l.property.end - l.property.start)
                    .sum::<i64>(),
                10
            );
        }
        assert_eq!(
            state.holder_delivered_property[1][0].property,
            w10_property(0, 4)
        );
        assert_eq!(
            state.holder_delivered_property[0][0].property.lot_id,
            "lot-b"
        );
        assert_eq!(
            state.holder_delivered_property[0][0].property.end
                - state.holder_delivered_property[0][0].property.start,
            10
        );
    }
}

#[test]
fn w10_k3b_dividend_pass_through_is_recorded_once_and_cannot_spend_frozen_fruits() {
    let mut cfg = w10_eb_cfg();
    cfg.base.pool.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 3),
        ex_date: d(1, 4),
        payment_date: d(1, 5),
        minor_units_per_share: 10,
    }];
    cfg.base.pool.dividend_rules = vec![EbGameDividendRule::FullPassThrough];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &w10_enode(3, 0, EbNodeKindV10::ExchangeSession),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(
        t.state.pool.dividend_receivables[0].holder_cash_minor_units,
        vec![100]
    );
    let u = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &t.state,
        &w10_enode(4, 0, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap();
    let v = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &u.state,
        &w10_enode(5, 0, EbNodeKindV10::SettlementOnly),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(v.state.holder_cash_accounts_fen[0], 100);
    assert_eq!(v.state.pool.pool.collateral_cash_minor_units, 0);
    w10_ezero(&v);
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::EffectiveFreeze,
        EbFreezeExpiryV10::Never,
    );
    let mut node = w10_enode(3, 0, EbNodeKindV10::ExchangeSession);
    node.legal_events.push(EbJudicialLegalEventV10::Issue(a));
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &node, &[], &cal)
            .is_err()
    );
    cfg.base.pool.fund_dividend_shortfall_from_sponsor = true;
    cfg.initial.pool.pool.sponsor_free_cash_minor_units = 100;
    let t = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &node, &[], &cal)
        .unwrap();
    assert_eq!(t.state.pool.pool.sponsor_free_cash_minor_units, 0);
    assert_eq!(
        t.state.pool.dividend_receivables[0].funded_shortfall_minor_units,
        100
    );
    w10_ezero(&t);
}

// Judicial freeze queue, disposal-authority, and reorganization invariant regressions.
#[test]
fn w11_stale_disposal_permission() {
    let (mut cfg, mut root, p) = w10_auction_cfg();
    let b = w10_order(
        &mut cfg,
        "B",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    root.legal_events.push(EbJudicialLegalEventV10::Issue(b));
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &root, &[], &cal)
        .unwrap();
    let mut n = w10_enode(4, 0, EbNodeKindV10::ExchangeSession);
    n.legal_events = vec![EbJudicialLegalEventV10::Release {
        order_id: "A".into(),
        scope: vec![w10_property(0, 10)],
    }];
    n.auctions = root.auctions;
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &t.state,
            &n,
            &[EbJudicialActionV10::Sponsor(p)],
            &cal
        )
        .is_err()
    );
}

#[test]
fn w11_partial_freeze_fruits() {
    for kind in [
        EbNodeKindV10::LegalOnly,
        EbNodeKindV10::ExchangeSession,
        EbNodeKindV10::SettlementOnly,
    ] {
        let mut cfg = w10_eb_cfg();
        cfg.base.pool.dividends = vec![EbGameDividendEvent {
            record_date: d(1, 3),
            ex_date: d(1, 3),
            payment_date: d(1, 3),
            minor_units_per_share: 10,
        }];
        let mut a = w10_order(
            &mut cfg,
            "A",
            EbOrderStatusV10::EffectiveFreeze,
            EbFreezeExpiryV10::Never,
        );
        a.requested_shares = 3;
        let mut n = w10_enode(3, 0, kind);
        n.legal_events = vec![EbJudicialLegalEventV10::Issue(a)];
        let t = advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &n,
            &[],
            &ChinaExchangeCalendar::sse_2024().unwrap(),
        )
        .unwrap();
        assert_eq!(w10_active(&t.state, "A"), 3);
        assert_eq!(t.state.court_cash[0].balance_fen, 30);
        assert_eq!(t.state.pool.pool.collateral_cash_minor_units, 70);
        w10_ezero(&t);
    }
}

#[test]
fn w11_exchange_closed_settlement() {
    let cfg = w10_eb_cfg();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &w10_enode(3, 0, EbNodeKindV10::ExchangeSession),
        &[EbJudicialActionV10::Exchange {
            tranche: 0,
            units: 1,
        }],
        &cal,
    )
    .unwrap();
    let mut n = w10_enode(4, 0, EbNodeKindV10::ExchangeSession);
    n.cash_settlement_open = false;
    n.securities_settlement_open = false;
    let u = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &t.state, &n, &[], &cal).unwrap();
    println!("CLOSED delivered={}", u.newly_settled_shares);
    assert_eq!(u.newly_settled_shares, 0);
    assert_eq!(u.state.pool.pool.pending_deliveries.len(), 1);
    w10_ezero(&u);
}

#[test]
fn w11_settlement_maturity_barrier() {
    let (mut cfg, _, _) = w10_financing_fixture(0);
    cfg.initial.tranches[1].maturity_date = d(1, 4);
    cfg.initial.tranches[1].conversion_end = d(1, 4);
    cfg.base.pool.pool.tranches = cfg.initial.tranches.clone();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &w10_enode(3, 0, EbNodeKindV10::ExchangeSession),
        &[EbJudicialActionV10::Exchange {
            tranche: 0,
            units: 1,
        }],
        &cal,
    )
    .unwrap();
    let u = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &t.state,
        &w10_enode(4, 0, EbNodeKindV10::SettlementOnly),
        &[],
        &cal,
    )
    .unwrap();
    let control = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &t.state,
        &w10_enode(4, 0, EbNodeKindV10::ExchangeSession),
        &[],
        &cal,
    )
    .unwrap();
    println!(
        "BARRIER legal_delivered={} claims={:?} exchange_delivered={} claims={:?}",
        u.newly_settled_shares,
        u.state.pool.pool.liquidation_claims_minor_units,
        control.newly_settled_shares,
        control.state.pool.pool.liquidation_claims_minor_units
    );
    assert_eq!(u.newly_settled_shares, 0);
    assert_eq!(
        u.state.pool.pool.liquidation_claims_minor_units,
        vec![10000, 10000]
    );
    assert_eq!(control.newly_settled_shares, 0);
    w10_ezero(&u);
}

#[test]
fn w11_sparse_dividend() {
    let mut cfg = w10_eb_cfg();
    cfg.base.pool.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 4),
        ex_date: d(1, 5),
        payment_date: d(1, 8),
        minor_units_per_share: 10,
    }];
    cfg.base.pool.dividend_rules = vec![EbGameDividendRule::ConversionPriceAdjust];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let root = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &w10_enode(3, 0, EbNodeKindV10::ExchangeSession),
        &[],
        &cal,
    )
    .unwrap();
    let direct = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &root.state,
        &w10_enode(9, 0, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    );
    assert!(direct.is_err());
    let mut state = root.state;
    for day in [4, 5, 8, 9] {
        state = advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &state,
            &w10_enode(day, 0, EbNodeKindV10::LegalOnly),
            &[],
            &cal,
        )
        .unwrap()
        .state;
    }
    assert_eq!(state.pool.pool.collateral_cash_minor_units, 100);
    assert_eq!(state.pool.exchange_prices_minor_units[0], 990);
}

#[test]
fn w11_fruit_payee_after_refinance() {
    let (mut cfg, mut n, actions) = w10_financing_fixture(20000);
    cfg.base.pool.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 3),
        ex_date: d(1, 4),
        payment_date: d(1, 5),
        minor_units_per_share: 10,
    }];
    cfg.base.pool.dividend_rules = vec![EbGameDividendRule::FullPassThrough; 2];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let first = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &w10_enode(3, 0, EbNodeKindV10::ExchangeSession),
        &[],
        &cal,
    )
    .unwrap();
    n.at = w10_eat(4, 0);
    n.exchange_session.as_mut().unwrap().date = d(1, 4);
    let second =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &first.state, &n, &actions, &cal)
            .unwrap();
    let paid = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &second.state,
        &w10_enode(5, 0, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap();
    println!(
        "RECIPIENT holders={:?} bank={} expected_holders=[10100,10100] bank=0",
        paid.state.holder_cash_accounts_fen, paid.state.lender_cash_fen["bank"]
    );
    assert_eq!(paid.state.lender_cash_fen["bank"], 0);
    assert_eq!(paid.state.holder_cash_accounts_fen, vec![10100, 10100]);
    assert!(paid.state.dividend_payees.is_empty());
    w10_ezero(&paid);
}

#[test]
fn w11_tied_judicial_queue() {
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "A",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let b = w10_order(
        &mut cfg,
        "B",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    for orders in [vec![a.clone(), b.clone()], vec![b, a]] {
        let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
        n.legal_events = orders
            .into_iter()
            .map(EbJudicialLegalEventV10::Issue)
            .collect();
        assert!(
            advance_eb_judicial_freeze_rollover_state_v10(
                &cfg,
                &cfg.initial,
                &n,
                &[],
                &ChinaExchangeCalendar::sse_2024().unwrap()
            )
            .is_err()
        );
    }
}

#[test]
fn w11_refinance_closed_settlement() {
    let (cfg, mut n, actions) = w10_financing_fixture(20000);
    n.kind = EbNodeKindV10::LegalOnly;
    n.exchange_session = None;
    n.cash_settlement_open = false;
    n.securities_settlement_open = false;
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &n,
            &actions,
            &ChinaExchangeCalendar::sse_2024().unwrap()
        )
        .is_err()
    );
}

fn r11_actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}
fn r11_limits() -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: w10_eratio(0, 1),
        max_histories: 10000,
        max_action_evaluations: 10000,
        max_depth: 64,
    }
}
fn r11_claim(id: &str, amount: u128, class: ReorgClassV11) -> ReorgClaimV11 {
    ReorgClaimV11 {
        claim_id: id.into(),
        creditor: r11_actor(id),
        debtor_id: "estate".into(),
        class,
        admitted_fen: amount,
        collateral_asset_ids: vec![],
        prior_recovered_fen: 0,
        deficiency_to_ordinary: false,
        voting_eligible: true,
    }
}
fn r11_node(day: u8, phase: ReorgPhaseV11) -> ReorgNodeV11 {
    ReorgNodeV11 {
        at: w10_eat(day, 0),
        phase,
        cash_open: true,
        securities_open: true,
        realize_assets: vec![],
        court: None,
        stages: vec![],
        successors: vec![],
    }
}
fn r11_fixture() -> ReorgConfigV11 {
    let mut eb = r11_claim("eb", 8000, ReorgClassV11::Secured("eb-security".into()));
    eb.collateral_asset_ids = vec!["trust-asset".into()];
    eb.deficiency_to_ordinary = true;
    let claims = vec![
        eb,
        r11_claim("cb", 6000, ReorgClassV11::Ordinary),
        r11_claim("trade", 2000, ReorgClassV11::Ordinary),
        r11_claim("employees", 1000, ReorgClassV11::Employee),
        r11_claim("tax", 1000, ReorgClassV11::Tax),
    ];
    let mut cash = claims
        .iter()
        .map(|c| (c.creditor.clone(), 0))
        .collect::<std::collections::BTreeMap<_, _>>();
    cash.insert(r11_actor("owner"), 0);
    cash.insert(r11_actor("investor"), 10000);
    ReorgConfigV11 {
        initial: ReorgStateV11 {
            last_processed: None,
            phase: ReorgPhaseV11::PreReorganization,
            domain_cash_fen: Default::default(),
            actor_cash_fen: cash,
            claims,
            asset_realized: Default::default(),
            selected_plan_id: None,
            ballots: vec![],
            voting_claims_fen: Default::default(),
            investment_escrow_fen: Default::default(),
            confirmed_plan_id: None,
            issued_equity_units: Default::default(),
            extinguished_fen_by_claim: Default::default(),
        },
        assets: vec![
            ReorgAssetV11 {
                asset_id: "trust-asset".into(),
                domain: PropertyDomainV11::EbTrust("trust".into()),
                cash_realization_fen: 6000,
                disposal_cost_fen: 0,
                beneficiary_claim_ids: vec!["eb".into()],
                resolved_rank_groups: vec![vec!["eb".into()]],
                statutory_exception_authority: None,
            },
            ReorgAssetV11 {
                asset_id: "estate-asset".into(),
                domain: PropertyDomainV11::DebtorEstate("estate".into()),
                cash_realization_fen: 10000,
                disposal_cost_fen: 0,
                beneficiary_claim_ids: vec![],
                resolved_rank_groups: vec![],
                statutory_exception_authority: None,
            },
        ],
        plans: vec![],
        debtor_id: "estate".into(),
        proposer: r11_actor("owner"),
        ballot_record_at: Default::default(),
        trust_residual_owner: std::collections::BTreeMap::from([(
            "trust".into(),
            r11_actor("owner"),
        )]),
        old_equity_votes: std::collections::BTreeMap::from([(r11_actor("owner"), 100)]),
        equity_pass_fraction: w10_eratio(2, 3),
        liquidation_estate_cost_fen: 1000,
        same_class_discrimination_authority: Default::default(),
        max_histories: 10000,
        max_actions_per_stage: 16,
        max_depth: 64,
    }
}
fn r11_court(day: u8) -> ResolvedCourtAssessmentV11 {
    ResolvedCourtAssessmentV11 {
        authority_id: "resolved-court".into(),
        plan_id: "plan".into(),
        at: w10_eat(day, 0),
        approves: true,
        business_feasible: true,
        equity_adjustment_fair: true,
        security_unimpaired: Default::default(),
        secured_delay_compensation_fen: Default::default(),
        refused_second_vote: [
            ReorgClassV11::Ordinary,
            ReorgClassV11::Employee,
            ReorgClassV11::Tax,
        ]
        .into_iter()
        .collect(),
    }
}
#[test]
fn w11_reorg_segregation_deficiency_and_conservation_oracle() {
    let mut cfg = r11_fixture();
    let before = cfg.initial.clone();
    let a = liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).unwrap();
    assert_eq!(a.paid_fen_by_claim["eb"], 7400);
    assert_eq!(a.paid_fen_by_claim["cb"], 4200);
    assert_eq!(a.paid_fen_by_claim["trade"], 1400);
    assert_eq!(a.ordinary_deficiency_fen["eb"], 2000);
    assert_eq!(a.paid_fen_by_claim.values().sum::<u128>() + 1000, 16000);
    assert_eq!((a.cash_residual_fen, a.recovery_cap_residual_fen), (0, 0));
    cfg.assets.reverse();
    cfg.initial.claims.reverse();
    let b = liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).unwrap();
    assert_eq!(a.paid_fen_by_claim, b.paid_fen_by_claim);
    assert!(before.asset_realized.is_empty());
    assert!(cfg.initial.asset_realized.is_empty());
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let n = r11_node(3, ReorgPhaseV11::Execution);
    let result = solve_cb_eb_reorganization_game_v11(&cfg, std::slice::from_ref(&n), &cal).unwrap();
    assert_eq!(
        result.values_fen[&r11_actor("eb")],
        ExactValueV11::new(7400, 1).unwrap()
    );
    assert!(result.certificate.is_none());
    assert_eq!(
        verify_cb_eb_reorganization_deviation_v11(&cfg, &[n], &cal, &result.policy, &r11_limits())
            .unwrap()
            .epsilon_equilibrium,
        Some(true)
    );
    let eb = cfg
        .initial
        .claims
        .iter_mut()
        .find(|c| c.claim_id == "eb")
        .unwrap();
    eb.prior_recovered_fen = 1000;
    let prior = liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).unwrap();
    assert_eq!(prior.ordinary_deficiency_fen["eb"], 1000);
    assert!(prior.paid_fen_by_claim["eb"] + 1000 <= 8000);
    cfg.assets
        .iter_mut()
        .find(|a| a.asset_id == "trust-asset")
        .unwrap()
        .beneficiary_claim_ids
        .push("cb".into());
    cfg.assets
        .iter_mut()
        .find(|a| a.asset_id == "trust-asset")
        .unwrap()
        .resolved_rank_groups[0]
        .push("cb".into());
    assert!(liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).is_err());
}
fn r11_voting_fixture(amounts: &[u128]) -> ReorgConfigV11 {
    let mut cfg = r11_fixture();
    cfg.initial.claims = amounts
        .iter()
        .enumerate()
        .map(|(i, q)| r11_claim(&format!("c{i}"), *q, ReorgClassV11::Ordinary))
        .collect();
    for c in &cfg.initial.claims {
        cfg.initial.actor_cash_fen.insert(c.creditor.clone(), 0);
    }
    cfg.assets
        .retain(|a| matches!(a.domain, PropertyDomainV11::DebtorEstate(_)));
    cfg.assets[0].cash_realization_fen = amounts.iter().sum::<u128>() * 7 / 10;
    cfg.liquidation_estate_cost_fen = 0;
    cfg.plans = vec![ReorgPlanV11 {
        plan_id: "plan".into(),
        debtor_id: "estate".into(),
        investor: r11_actor("investor"),
        new_money_fen: 0,
        investor_equity_units: 0,
        retained_equity_units: 0,
        post_plan_equity_value_fen: w10_eratio(0, 1),
        distributions: cfg
            .initial
            .claims
            .iter()
            .map(|c| ReorgDistributionV11 {
                claim_id: c.claim_id.clone(),
                cash_fen: c.admitted_fen * 7 / 10,
                new_equity_units: 0,
                debt_extinguished_fen: c.admitted_fen,
            })
            .collect(),
        administrative_cost_fen: 0,
    }];
    cfg.initial.selected_plan_id = Some("plan".into());
    cfg.ballot_record_at
        .insert(("plan".into(), 1), w10_eat(3, 0));
    cfg
}
#[test]
fn w11_reorg_article84_heads_amounts_absences_and_creditor_identity() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for (amounts, ballots, expected) in [
        (
            vec![4000, 2000, 4000],
            vec![(true, true), (true, true), (false, false)],
            false,
        ),
        (
            vec![6000, 2000, 2000],
            vec![(true, true), (true, false), (true, true)],
            true,
        ),
        (vec![8000, 2000], vec![(true, true), (true, false)], false),
        (
            vec![2000, 2000, 2000],
            vec![(true, true), (true, true), (true, false)],
            true,
        ),
    ] {
        let cfg = r11_voting_fixture(&amounts);
        let n = r11_node(3, ReorgPhaseV11::FirstBallot);
        let actions = ballots
            .iter()
            .enumerate()
            .map(|(i, (attends, yes))| {
                (
                    r11_actor(&format!("c{i}")),
                    ReorgActionV11::Vote {
                        class: ReorgClassV11::Ordinary,
                        attends: *attends,
                        yes: *yes,
                    },
                )
            })
            .collect::<Vec<_>>();
        let t =
            advance_cb_eb_reorganization_state_v11(&cfg, &cfg.initial, &n, &actions, &cal).unwrap();
        assert_eq!(t.class_passes[&ReorgClassV11::Ordinary], expected);
        assert!(
            advance_cb_eb_reorganization_state_v11(
                &cfg,
                &cfg.initial,
                &n,
                &[(
                    r11_actor("c0"),
                    ReorgActionV11::Vote {
                        class: ReorgClassV11::Ordinary,
                        attends: false,
                        yes: true
                    }
                )],
                &cal
            )
            .is_err()
        );
    }
    let mut cfg = r11_voting_fixture(&[3000, 3000, 2000]);
    cfg.initial.claims[1].creditor = r11_actor("c0");
    let votes = [
        (
            r11_actor("c0"),
            ReorgActionV11::Vote {
                class: ReorgClassV11::Ordinary,
                attends: true,
                yes: true,
            },
        ),
        (
            r11_actor("c2"),
            ReorgActionV11::Vote {
                class: ReorgClassV11::Ordinary,
                attends: true,
                yes: false,
            },
        ),
    ];
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::FirstBallot),
        &votes,
        &cal,
    )
    .unwrap();
    assert!(!t.class_passes[&ReorgClassV11::Ordinary]);
    assert_eq!(
        t.state.voting_claims_fen[&("plan".into(), 1, ReorgClassV11::Ordinary, r11_actor("c0"))],
        6000
    );
}
#[test]
fn w11_reorg_article87_exact_floor_beats_approving_court_boolean() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for (cash, eligible) in [(6999, false), (7000, true)] {
        let mut cfg = r11_voting_fixture(&[10000]);
        cfg.plans[0].distributions[0].cash_fen = cash;
        let vote = advance_cb_eb_reorganization_state_v11(
            &cfg,
            &cfg.initial,
            &r11_node(3, ReorgPhaseV11::FirstBallot),
            &[],
            &cal,
        )
        .unwrap();
        let mut court = r11_node(4, ReorgPhaseV11::CourtDecision);
        court.court = Some(r11_court(4));
        court.cash_open = false;
        court.securities_open = false;
        let confirmed =
            advance_cb_eb_reorganization_state_v11(&cfg, &vote.state, &court, &[], &cal).unwrap();
        assert_eq!(confirmed.cramdown_eligible, eligible);
        assert_eq!(confirmed.state.confirmed_plan_id.is_some(), eligible);
        let mut execution = r11_node(5, ReorgPhaseV11::Execution);
        if eligible {
            execution.realize_assets = vec!["estate-asset".into()];
        }
        let executed =
            advance_cb_eb_reorganization_state_v11(&cfg, &confirmed.state, &execution, &[], &cal)
                .unwrap();
        assert_eq!(executed.state.actor_cash_fen[&r11_actor("c0")], 7000);
    }
}
#[test]
fn w11_reorg_unified_d2e_denominator_and_atomic_execution() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for (extra, eligible) in [(0, true), (100, true), (101, false)] {
        let mut cfg = r11_fixture();
        cfg.plans = vec![ReorgPlanV11 {
            plan_id: "plan".into(),
            debtor_id: "estate".into(),
            investor: r11_actor("investor"),
            new_money_fen: 0,
            investor_equity_units: extra / 2,
            retained_equity_units: extra - extra / 2,
            post_plan_equity_value_fen: w10_eratio(6000, 1),
            administrative_cost_fen: 1000,
            distributions: vec![
                ReorgDistributionV11 {
                    claim_id: "cb".into(),
                    cash_fen: 2400,
                    new_equity_units: 60,
                    debt_extinguished_fen: 6000,
                },
                ReorgDistributionV11 {
                    claim_id: "trade".into(),
                    cash_fen: 800,
                    new_equity_units: 20,
                    debt_extinguished_fen: 2000,
                },
                ReorgDistributionV11 {
                    claim_id: "eb".into(),
                    cash_fen: 800,
                    new_equity_units: 20,
                    debt_extinguished_fen: 2000,
                },
                ReorgDistributionV11 {
                    claim_id: "employees".into(),
                    cash_fen: 1000,
                    new_equity_units: 0,
                    debt_extinguished_fen: 1000,
                },
                ReorgDistributionV11 {
                    claim_id: "tax".into(),
                    cash_fen: 1000,
                    new_equity_units: 0,
                    debt_extinguished_fen: 1000,
                },
            ],
        }];
        cfg.initial.selected_plan_id = Some("plan".into());
        cfg.ballot_record_at
            .insert(("plan".into(), 1), w10_eat(3, 0));
        let mut record = r11_node(3, ReorgPhaseV11::FirstBallot);
        record.realize_assets = vec!["trust-asset".into(), "estate-asset".into()];
        let state = advance_cb_eb_reorganization_state_v11(
            &cfg,
            &cfg.initial,
            &record,
            &[(
                r11_actor("employees"),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Employee,
                    attends: true,
                    yes: true,
                },
            )],
            &cal,
        )
        .unwrap()
        .state;
        assert_eq!(state.claims[0].prior_recovered_fen, 6000);
        let mut court = r11_node(4, ReorgPhaseV11::CourtDecision);
        court.court = Some(r11_court(4));
        let confirmed =
            advance_cb_eb_reorganization_state_v11(&cfg, &state, &court, &[], &cal).unwrap();
        assert_eq!(confirmed.cramdown_eligible, eligible);
        if eligible {
            let mut execution = r11_node(5, ReorgPhaseV11::Execution);
            execution.securities_open = false;
            assert!(
                advance_cb_eb_reorganization_state_v11(
                    &cfg,
                    &confirmed.state,
                    &execution,
                    &[],
                    &cal
                )
                .is_err()
            );
            assert!(confirmed.state.issued_equity_units.is_empty());
            execution.securities_open = true;
            let done = advance_cb_eb_reorganization_state_v11(
                &cfg,
                &confirmed.state,
                &execution,
                &[],
                &cal,
            )
            .unwrap();
            assert_eq!(
                done.state.issued_equity_units.values().sum::<u64>(),
                100 + extra
            );
            assert_eq!(done.state.actor_cash_fen[&r11_actor("eb")], 6800);
        }
    }
}
#[test]
fn w11_reorg_remainders_duplicate_realization_and_incomplete_tails() {
    let mut cfg = r11_voting_fixture(&[1, 1]);
    cfg.assets[0].cash_realization_fen = 1;
    cfg.plans.clear();
    cfg.initial.selected_plan_id = None;
    cfg.ballot_record_at.clear();
    let a = liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).unwrap();
    assert_eq!(a.paid_fen_by_claim["c0"], 1);
    assert_eq!(a.paid_fen_by_claim["c1"], 0);
    cfg.initial.claims.reverse();
    assert_eq!(
        a.paid_fen_by_claim,
        liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial)
            .unwrap()
            .paid_fen_by_claim
    );
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut n = r11_node(3, ReorgPhaseV11::PreReorganization);
    n.realize_assets = vec!["estate-asset".into()];
    let t = advance_cb_eb_reorganization_state_v11(&cfg, &cfg.initial, &n, &[], &cal).unwrap();
    n.at = w10_eat(4, 0);
    assert!(advance_cb_eb_reorganization_state_v11(&cfg, &t.state, &n, &[], &cal).is_err());
    n.at = w10_eat(3, 0);
    let cert = verify_cb_eb_reorganization_deviation_v11(
        &cfg,
        &[n.clone()],
        &cal,
        &ExactProfileV11 {
            choices: Default::default(),
        },
        &r11_limits(),
    )
    .unwrap();
    assert_eq!(cert.epsilon_equilibrium, None);
    assert!(matches!(cert.coverage, ExactCoverageV11::Incomplete { .. }));
    assert!(solve_cb_eb_reorganization_game_v11(&cfg, &[n], &cal).is_err());
}
#[test]
fn w11_reorg_full_game_verifies_and_refunds_unselected_escrow() {
    let cfg = r11_voting_fixture(&[10000]);
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut nodes = vec![
        r11_node(3, ReorgPhaseV11::FirstBallot),
        r11_node(4, ReorgPhaseV11::CourtDecision),
        r11_node(5, ReorgPhaseV11::Execution),
    ];
    nodes[0].stages = vec![ReorgStageV11 {
        actor: r11_actor("c0"),
        actions: vec![
            (
                "yes".into(),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true,
                },
            ),
            (
                "no".into(),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: false,
                },
            ),
        ],
    }];
    nodes[1].court = Some(r11_court(4));
    nodes[2].realize_assets = vec!["estate-asset".into()];
    for (i, n) in nodes.iter_mut().enumerate().take(2) {
        n.successors = vec![ExactEdgeV11 {
            child: i + 1,
            probability: w10_eratio(1, 1),
            discount: w10_eratio(1, 1),
        }];
    }
    let solved = solve_cb_eb_reorganization_game_v11(&cfg, &nodes, &cal).unwrap();
    assert_eq!(
        solved.values_fen[&r11_actor("c0")],
        ExactValueV11::new(7000, 1).unwrap()
    );
    assert_eq!(
        verify_cb_eb_reorganization_deviation_v11(
            &cfg,
            &nodes,
            &cal,
            &solved.policy,
            &r11_limits()
        )
        .unwrap()
        .epsilon_equilibrium,
        Some(true)
    );
    assert_eq!(solved.policy.choices.values().next().unwrap(), "no");
    let mut partial = solved.policy;
    partial.choices.clear();
    assert_eq!(
        verify_cb_eb_reorganization_deviation_v11(&cfg, &nodes, &cal, &partial, &r11_limits())
            .unwrap()
            .epsilon_equilibrium,
        None
    );
    let mut funded = cfg.clone();
    funded.initial.selected_plan_id = None;
    funded.ballot_record_at.clear();
    funded.plans[0].new_money_fen = 1000;
    let n = r11_node(3, ReorgPhaseV11::PreReorganization);
    let state = advance_cb_eb_reorganization_state_v11(
        &funded,
        &funded.initial,
        &n,
        &[(
            r11_actor("investor"),
            ReorgActionV11::CommitInvestment {
                plan_id: "plan".into(),
                accept: true,
            },
        )],
        &cal,
    )
    .unwrap()
    .state;
    assert_eq!(state.actor_cash_fen[&r11_actor("investor")], 9000);
    let done = advance_cb_eb_reorganization_state_v11(
        &funded,
        &state,
        &r11_node(4, ReorgPhaseV11::Execution),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(done.state.actor_cash_fen[&r11_actor("investor")], 10000);
    assert!(done.state.investment_escrow_fen.is_empty());
}

#[test]
fn w11_reorg_independent_deviation_replays_consent_and_court_fallback() {
    let mut cfg = r11_voting_fixture(&[10000]);
    cfg.plans[0].distributions[0].cash_fen = 6999;
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut nodes = vec![
        r11_node(3, ReorgPhaseV11::FirstBallot),
        r11_node(4, ReorgPhaseV11::CourtDecision),
        r11_node(5, ReorgPhaseV11::Execution),
    ];
    nodes[0].stages = vec![ReorgStageV11 {
        actor: r11_actor("c0"),
        actions: vec![
            (
                "yes".into(),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true,
                },
            ),
            (
                "no".into(),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: false,
                },
            ),
        ],
    }];
    nodes[1].court = Some(r11_court(4));
    nodes[2].realize_assets = vec!["estate-asset".into()];
    for (i, n) in nodes.iter_mut().enumerate().take(2) {
        n.successors = vec![ExactEdgeV11 {
            child: i + 1,
            probability: w10_eratio(1, 1),
            discount: w10_eratio(1, 1),
        }];
    }
    let result = solve_cb_eb_reorganization_game_v11(&cfg, &nodes, &cal).unwrap();
    assert_eq!(result.policy.choices.values().next().unwrap(), "no");
    let mut incumbent = result.policy;
    for a in incumbent.choices.values_mut() {
        *a = "yes".into();
    }
    let certificate =
        verify_cb_eb_reorganization_deviation_v11(&cfg, &nodes, &cal, &incumbent, &r11_limits())
            .unwrap();
    assert_eq!(certificate.epsilon_equilibrium, Some(false));
    let creditor = certificate
        .actors
        .iter()
        .find(|a| a.actor == r11_actor("c0"))
        .unwrap();
    assert_eq!(
        creditor.incumbent_root_fen,
        ExactValueV11::new(6999, 1).unwrap()
    );
    assert_eq!(creditor.root_gain_fen, w10_eratio(1, 1));
    let mut epsilon = r11_limits();
    epsilon.epsilon_fen = w10_eratio(1, 1);
    assert_eq!(
        verify_cb_eb_reorganization_deviation_v11(&cfg, &nodes, &cal, &incumbent, &epsilon)
            .unwrap()
            .epsilon_equilibrium,
        Some(true)
    );
}

#[test]
fn w11_disposal_rechecks_controller_at_dvp_and_clips_partial_release() {
    let (mut cfg, mut root, plan) = w10_auction_cfg();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let waiter = w10_order(
        &mut cfg,
        "B",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    root.legal_events
        .push(EbJudicialLegalEventV10::Issue(waiter));
    let award = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &root,
        &[EbJudicialActionV10::Sponsor(plan)],
        &cal,
    )
    .unwrap();
    let mut release = w10_enode(4, 0, EbNodeKindV10::SettlementOnly);
    release.legal_events = vec![EbJudicialLegalEventV10::Release {
        order_id: "A".into(),
        scope: vec![w10_property(0, 4)],
    }];
    let released =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &award.state, &release, &[], &cal)
            .unwrap();
    assert_eq!(
        released.state.permissions[0].property,
        vec![w10_property(4, 10)]
    );
    assert_eq!(w10_active(&released.state, "B"), 4);
    let mut settle = w10_enode(4, 1, EbNodeKindV10::SettlementOnly);
    settle.auction_settlements = vec![EbAuctionSettlementV10 {
        award_id: award.state.awards[0].award_id.clone(),
        settled_property: vec![w10_property(0, 3)],
        cash_paid_fen: 3000,
        final_attempt: false,
    }];
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &released.state, &settle, &[], &cal)
            .is_err()
    );
    assert_eq!(
        released.state.bidder_accounts["buyer"].committed_cash_fen,
        8000
    );
    settle.auction_settlements[0].settled_property = vec![w10_property(4, 7)];
    let permitted =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &released.state, &settle, &[], &cal)
            .unwrap();
    assert_eq!(permitted.newly_settled_shares, 3);
    w10_ezero(&permitted);
}
#[test]
fn w11_cash_free_legal_rollover_remains_available() {
    let (cfg, mut n, mut actions) = w10_financing_fixture(0);
    n.kind = EbNodeKindV10::LegalOnly;
    n.exchange_session = None;
    n.cash_settlement_open = false;
    n.securities_settlement_open = false;
    for o in &mut n.facilities[0].offers {
        o.kind = EbRolloverFacilityKind::Rollover;
        o.advance_fen = 0;
    }
    n.facilities[0].consent_order = vec![
        InstitutionalActor::EbHolder(0),
        InstitutionalActor::EbHolder(1),
    ];
    actions.truncate(1);
    for actor in &n.facilities[0].consent_order {
        actions.push(EbJudicialActionV10::Consent {
            actor: actor.clone(),
            package_id: "joint".into(),
            accept: true,
        });
    }
    let t = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &n,
        &actions,
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();
    assert_eq!(t.state.holder_cash_accounts_fen, vec![0, 0]);
    assert_eq!(t.state.lender_cash_fen["bank"], 0);
    assert_eq!(t.state.rolls, 1);
    w10_ezero(&t);
}
#[test]
fn w11_dividend_resume_requires_detached_payee_and_funded_plan_cannot_skip_a_shortfall() {
    let (mut cfg, _, _) = w10_financing_fixture(20000);
    cfg.base.pool.dividends = vec![EbGameDividendEvent {
        record_date: d(1, 3),
        ex_date: d(1, 4),
        payment_date: d(1, 5),
        minor_units_per_share: 10,
    }];
    cfg.base.pool.dividend_rules = vec![EbGameDividendRule::FullPassThrough; 2];
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut state = advance_eb_judicial_freeze_rollover_state_v10(
        &cfg,
        &cfg.initial,
        &w10_enode(3, 0, EbNodeKindV10::LegalOnly),
        &[],
        &cal,
    )
    .unwrap()
    .state;
    state.dividend_payees.clear();
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &state,
            &w10_enode(4, 0, EbNodeKindV10::LegalOnly),
            &[],
            &cal
        )
        .is_err()
    );
    let mut cfg = r11_voting_fixture(&[10000]);
    cfg.plans[0].new_money_fen = 1;
    cfg.plans[0].administrative_cost_fen = 1;
    let mut nodes = vec![
        r11_node(3, ReorgPhaseV11::FirstBallot),
        r11_node(4, ReorgPhaseV11::CourtDecision),
        r11_node(5, ReorgPhaseV11::Execution),
    ];
    nodes[0].stages = vec![ReorgStageV11 {
        actor: r11_actor("investor"),
        actions: vec![
            (
                "fund".into(),
                ReorgActionV11::CommitInvestment {
                    plan_id: "plan".into(),
                    accept: true,
                },
            ),
            ("refuse".into(), ReorgActionV11::Wait),
        ],
    }];
    nodes[1].court = Some(r11_court(4));
    nodes[2].realize_assets = vec!["estate-asset".into()];
    for (i, n) in nodes.iter_mut().enumerate().take(2) {
        n.successors = vec![ExactEdgeV11 {
            child: i + 1,
            probability: w10_eratio(1, 1),
            discount: w10_eratio(1, 1),
        }];
    }
    assert!(solve_cb_eb_reorganization_game_v11(&cfg, &nodes, &cal).is_err());
    let incomplete = verify_cb_eb_reorganization_deviation_v11(
        &cfg,
        &nodes,
        &cal,
        &ExactProfileV11 {
            choices: Default::default(),
        },
        &r11_limits(),
    )
    .unwrap();
    assert_eq!(incomplete.epsilon_equilibrium, None);
}

#[test]
fn w11_reorg_completed_liquidation_resumes_without_duplicate_costs_or_receipts() {
    let mut cfg = r11_fixture();
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::Execution),
        &[],
        &cal,
    )
    .unwrap();
    cfg.initial = t.state;
    let cash = cfg.initial.actor_cash_fen.clone();
    let resumed = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(4, ReorgPhaseV11::Execution),
        &[],
        &cal,
    )
    .unwrap();
    assert_eq!(resumed.state.actor_cash_fen, cash);
    assert_eq!(resumed.cash_residual_fen, 0);
    let solved =
        solve_cb_eb_reorganization_game_v11(&cfg, &[r11_node(4, ReorgPhaseV11::Execution)], &cal)
            .unwrap();
    assert_eq!(
        solved.values_fen[&r11_actor("eb")],
        ExactValueV11::new(7400, 1).unwrap()
    );
}

#[test]
fn w12_repair_asset_distribution_replayed() {
    let mut cfg = r11_voting_fixture(&[900]);
    cfg.ballot_record_at.clear();
    cfg.plans.clear();
    cfg.initial.selected_plan_id = None;
    cfg.liquidation_estate_cost_fen = 0;
    let mut sec = r11_claim("secured", 200, ReorgClassV11::Secured("mortgage".into()));
    sec.collateral_asset_ids = vec!["A".into()];
    cfg.initial.actor_cash_fen.insert(sec.creditor.clone(), 0);
    cfg.initial.claims.push(sec);
    cfg.assets[0].asset_id = "B".into();
    cfg.assets[0].cash_realization_fen = 900;
    cfg.assets.push(ReorgAssetV11 {
        asset_id: "A".into(),
        domain: PropertyDomainV11::DebtorEstate("estate".into()),
        cash_realization_fen: 100,
        disposal_cost_fen: 0,
        beneficiary_claim_ids: vec!["secured".into()],
        resolved_rank_groups: vec![vec!["secured".into()]],
        statutory_exception_authority: None,
    });
    let w = liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).unwrap();
    assert_eq!(w.paid_fen_by_claim["secured"], 100);
    assert_eq!(w.paid_fen_by_claim["c0"], 900);
    let mut n = r11_node(3, ReorgPhaseV11::Execution);
    n.realize_assets = vec!["A".into(), "B".into()];
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &n,
        &[],
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();

    assert_eq!(t.state.actor_cash_fen[&r11_actor("secured")], 100);
    assert_eq!(t.state.actor_cash_fen[&r11_actor("c0")], 900);
}
#[test]
fn w12_repair_equity_attending_denominator() {
    let mut cfg = r11_voting_fixture(&[100]);
    cfg.old_equity_votes =
        std::collections::BTreeMap::from([(r11_actor("owner"), 60), (r11_actor("investor"), 40)]);
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::FirstBallot),
        &[(
            r11_actor("owner"),
            ReorgActionV11::Vote {
                class: ReorgClassV11::Equity,
                attends: true,
                yes: true,
            },
        )],
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();

    assert!(t.class_passes[&ReorgClassV11::Equity]);
}
#[test]
fn w12_repair_second_round_discards_passed_class() {
    let mut cfg = r11_voting_fixture(&[100]);
    cfg.ballot_record_at
        .insert(("plan".into(), 2), w10_eat(4, 0));
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::FirstBallot),
        &[
            (
                r11_actor("c0"),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true,
                },
            ),
            (
                r11_actor("owner"),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Equity,
                    attends: true,
                    yes: false,
                },
            ),
        ],
        &cal,
    )
    .unwrap();
    assert!(t.class_passes[&ReorgClassV11::Ordinary]);
    let u = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &t.state,
        &r11_node(4, ReorgPhaseV11::SecondBallot),
        &[(
            r11_actor("owner"),
            ReorgActionV11::Vote {
                class: ReorgClassV11::Equity,
                attends: true,
                yes: true,
            },
        )],
        &cal,
    )
    .unwrap();

    assert!(u.class_passes[&ReorgClassV11::Ordinary]);
}
#[test]
fn w12_repair_empty_vote_record_unrepresentable() {
    let mut cfg = r11_voting_fixture(&[100]);
    cfg.old_equity_votes.clear();
    cfg.initial.claims[0].class = ReorgClassV11::NonVotingSocialInsurance;
    cfg.initial.claims[0].voting_eligible = false;
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::FirstBallot),
        &[],
        &cal,
    )
    .unwrap();
    let u = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &t.state,
        &r11_node(4, ReorgPhaseV11::SecondBallot),
        &[],
        &cal,
    );

    assert!(u.is_ok());
}
#[test]
fn w12_repair_cramdown_no_class_passed() {
    let mut cfg = r11_voting_fixture(&[100, 100]);
    cfg.initial.claims[0].class = ReorgClassV11::Employee;
    cfg.plans[0].distributions[0].cash_fen = 100;
    cfg.plans[0].distributions[1].cash_fen = 40;
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::FirstBallot),
        &[
            (
                r11_actor("c0"),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Employee,
                    attends: true,
                    yes: false,
                },
            ),
            (
                r11_actor("c1"),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: false,
                },
            ),
        ],
        &cal,
    )
    .unwrap();
    let mut n = r11_node(4, ReorgPhaseV11::CourtDecision);
    n.court = Some(r11_court(4));
    let u = advance_cb_eb_reorganization_state_v11(&cfg, &t.state, &n, &[], &cal).unwrap();

    assert!(!u.cramdown_eligible);
    assert!(u.class_passes.values().all(|x| !*x));
}
#[test]
fn w12_repair_cash_closed_execution_refunds() {
    let mut cfg = r11_voting_fixture(&[100]);
    cfg.assets[0].cash_realization_fen = 0;
    cfg.initial
        .actor_cash_fen
        .insert(r11_actor("investor"), 200);
    let p = &mut cfg.plans[0];
    p.new_money_fen = 100;
    p.investor_equity_units = 1;
    p.post_plan_equity_value_fen = w10_eratio(100, 1);
    p.distributions[0].cash_fen = 0;
    p.distributions[0].new_equity_units = 1;
    let mut other = cfg.plans[0].clone();
    other.plan_id = "other".into();
    cfg.plans.push(other);
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let t = advance_cb_eb_reorganization_state_v11(
        &cfg,
        &cfg.initial,
        &r11_node(3, ReorgPhaseV11::FirstBallot),
        &[
            (
                r11_actor("investor"),
                ReorgActionV11::CommitInvestment {
                    plan_id: "plan".into(),
                    accept: true,
                },
            ),
            (
                r11_actor("investor"),
                ReorgActionV11::CommitInvestment {
                    plan_id: "other".into(),
                    accept: true,
                },
            ),
            (
                r11_actor("c0"),
                ReorgActionV11::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true,
                },
            ),
        ],
        &cal,
    )
    .unwrap();
    let mut court = r11_node(4, ReorgPhaseV11::CourtDecision);
    court.court = Some(r11_court(4));
    court.realize_assets = vec![cfg.assets[0].asset_id.clone()];
    let t = advance_cb_eb_reorganization_state_v11(&cfg, &t.state, &court, &[], &cal).unwrap();
    assert_eq!(t.state.confirmed_plan_id.as_deref(), Some("plan"));
    let mut n = r11_node(5, ReorgPhaseV11::Execution);
    n.cash_open = false;
    assert!(advance_cb_eb_reorganization_state_v11(&cfg, &t.state, &n, &[], &cal).is_err());
    n.cash_open = true;
    let u = advance_cb_eb_reorganization_state_v11(&cfg, &t.state, &n, &[], &cal).unwrap();
    assert_eq!(u.state.actor_cash_fen[&r11_actor("investor")], 100);
}

fn r12_node(day: u8, phase: ReorgExecutionPhaseV12) -> ReorgExecutionNodeV12 {
    ReorgExecutionNodeV12 {
        at: w10_eat(day, 0),
        phase,
        cash_open: true,
        securities_open: true,
        realize_assets: vec![],
        court: None,
        complete_if_performed: false,
        operating_conditions_met: true,
        stages: vec![],
        successors: vec![],
    }
}
fn r12_installment(
    id: &str,
    claim: &str,
    cash: u128,
    day: u8,
    payer: PropertyDomainV11,
) -> ReorgExecutionInstallmentV12 {
    ReorgExecutionInstallmentV12 {
        obligation_id: id.into(),
        version: "plan".into(),
        payer,
        claim_id: claim.into(),
        beneficiary_actor: None,
        cash_fen: cash,
        due_at: w10_eat(day, 0),
        cure_through: Date::from_ymd(2025, 1, 3).unwrap(),
        predecessors: vec![],
    }
}
fn r12_config(
    amounts: &[u128],
    receipts: &[u128],
    cash: u128,
    promises: &[u128],
) -> ReorgExecutionConfigV12 {
    let mut base = r11_voting_fixture(amounts);
    base.assets.clear();
    base.initial.domain_cash_fen = std::collections::BTreeMap::from([(
        PropertyDomainV11::DebtorEstate("estate".into()),
        cash,
    )]);
    base.initial.confirmed_plan_id = Some("plan".into());
    base.initial.phase = ReorgPhaseV11::CourtDecision;
    base.initial.last_processed = Some(w10_eat(2, 0));
    base.initial.actor_cash_fen.insert(r11_actor("cost"), 0);
    base.initial.actor_cash_fen.insert(r11_actor("investor"), 0);
    for (i, c) in base.initial.claims.iter_mut().enumerate() {
        c.prior_recovered_fen = receipts[i];
        base.initial
            .actor_cash_fen
            .insert(c.creditor.clone(), receipts[i]);
        base.plans[0].distributions[i].cash_fen = promises[i];
    }
    let installments = promises
        .iter()
        .enumerate()
        .filter(|(_, q)| **q > 0)
        .map(|(i, q)| {
            r12_installment(
                &format!("pay{i}"),
                &format!("c{i}"),
                *q,
                3,
                PropertyDomainV11::DebtorEstate("estate".into()),
            )
        })
        .collect();
    ReorgExecutionConfigV12 {
        base,
        confirmed_plan_id: "plan".into(),
        regime: ReorgExecutionRegimeV12::GeneralEbl2018,
        installments,
        equity_lots: vec![],
        assets: vec![],
        securities: vec![],
        modifications: vec![],
        optional_investment: true,
        performance_actors: Default::default(),
        listed_reference_price_fen: None,
        listed_subscription_price_fen: None,
        listed_reserve_units: None,
        listed_original_shares: None,
        listed_control_actors: Default::default(),
        equity_recused: Default::default(),
        actors: vec![
            r11_actor("owner"),
            r11_actor("investor"),
            r11_actor("c0"),
            r11_actor("c1"),
        ],
        cost_recipient: r11_actor("cost"),
        max_histories: 100000,
        max_actions_per_stage: 16,
        max_depth: 128,
    }
}
fn r12_failure(day: u8) -> ReorgExecutionNodeV12 {
    let mut n = r12_node(day, ReorgExecutionPhaseV12::Liquidating);
    n.court = Some(
        ReorgExecutionCourtEventV12::TerminateExecutionAndDeclareBankruptcy {
            version: "plan".into(),
            at: n.at.clone(),
            authority_id: "court-93".into(),
        },
    );
    n
}
#[test]
fn w12_execution_confirmation_installments_failure_and_completion() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100], &[0], 60, &[60]);
    cfg.actors.retain(|a| a != &r11_actor("c1"));
    cfg.installments = vec![
        r12_installment(
            "first",
            "c0",
            30,
            3,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
        r12_installment(
            "second",
            "c0",
            30,
            4,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
    ];
    cfg.installments[1].predecessors = vec!["first".into()];
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    assert_eq!(initial.claims[0].discharged_fen, 0);
    let mut n = r12_node(3, ReorgExecutionPhaseV12::Performing);
    n.complete_if_performed = true;
    let t = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &initial,
        &n,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::Perform {
                obligation_id: "first".into(),
            },
        )],
        &cal,
    )
    .unwrap();
    let claim = &t.state.claims[0];
    assert_eq!(
        (
            claim.cash_satisfied_fen,
            claim.restorable_fen,
            claim.discharged_fen
        ),
        (30, 70, 0)
    );
    let failure =
        advance_cb_eb_reorg_execution_state_v12(&cfg, &t.state, &r12_failure(4), &[], &cal)
            .unwrap();
    assert_eq!(failure.reinstated_fen_by_claim["c0"], 70);
    n.at = w10_eat(4, 0);
    let done = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &t.state,
        &n,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::Perform {
                obligation_id: "second".into(),
            },
        )],
        &cal,
    )
    .unwrap();
    assert_eq!(done.state.phase, ReorgExecutionPhaseV12::Completed);
    assert_eq!(
        (
            done.state.claims[0].cash_satisfied_fen,
            done.state.claims[0].discharged_fen
        ),
        (60, 40)
    );
    assert_eq!(
        (
            done.cash_residual_fen,
            done.claim_residual_fen,
            done.asset_residual_fen
        ),
        (0, 0, 0)
    );
    n.at = w10_eat(5, 0);
    let again = advance_cb_eb_reorg_execution_state_v12(&cfg, &done.state, &n, &[], &cal).unwrap();
    assert_eq!(again.state.claims[0].cash_satisfied_fen, 60);
    let mut bad = cfg.base.initial.clone();
    bad.phase = ReorgPhaseV11::Execution;
    assert!(import_confirmed_reorg_execution_state_v12(&cfg, &bad).is_err());
}
#[test]
fn w12_execution_article93_waterfill_exact_tiny_remainders_and_permutation() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for (cash, expected) in [
        (0, (0, 0)),
        (20, (0, 20)),
        (60, (0, 60)),
        (80, (10, 70)),
        (140, (40, 100)),
    ] {
        let mut cfg = r12_config(&[100, 100], &[60, 0], cash, &[0, 0]);
        for reverse in [false, true] {
            if reverse {
                cfg.base.initial.claims.reverse();
            }
            let initial =
                import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
            let failed =
                advance_cb_eb_reorg_execution_state_v12(&cfg, &initial, &r12_failure(3), &[], &cal)
                    .unwrap()
                    .state;
            let result =
                liquidate_failed_reorg_execution_v12(&cfg, &failed, &w10_eat(4, 0), &cal).unwrap();
            assert_eq!(
                (
                    result.estate_paid_fen.get("c0").copied().unwrap_or(0),
                    result.estate_paid_fen.get("c1").copied().unwrap_or(0)
                ),
                expected
            );
            assert_eq!(
                (result.cash_residual_fen, result.recovery_residual_fen),
                (0, 0)
            );
            let repeat =
                liquidate_failed_reorg_execution_v12(&cfg, &result.state, &w10_eat(5, 0), &cal)
                    .unwrap();
            assert!(repeat.estate_paid_fen.is_empty());
        }
    }
    // c0 is already capped and sorts first. Its zero fractional remainder must
    // never steal the extra fen from c1/c2.
    let mut cfg = r12_config(&[1, 2, 2], &[1, 0, 0], 1, &[0, 0, 0]);
    cfg.actors.push(r11_actor("c2"));
    let s = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let s = advance_cb_eb_reorg_execution_state_v12(&cfg, &s, &r12_failure(3), &[], &cal)
        .unwrap()
        .state;
    let w = liquidate_failed_reorg_execution_v12(&cfg, &s, &w10_eat(4, 0), &cal).unwrap();
    assert_eq!(w.estate_paid_fen.get("c0"), None);
    assert_eq!(w.estate_paid_fen["c1"], 1);
    assert_eq!(w.estate_paid_fen["c2"], 0);
    assert_eq!(w.catch_up_targets_fen["c1"], ExactRatio::new(1, 2).unwrap());
}
fn r12_rescue() -> (
    ReorgExecutionConfigV12,
    ReorgExecutionStateV12,
    Vec<ReorgExecutionNodeV12>,
) {
    let mut cfg = r12_config(&[100, 100], &[0, 0], 40, &[60, 60]);
    cfg.base
        .initial
        .actor_cash_fen
        .insert(r11_actor("owner"), 20);
    cfg.base
        .initial
        .actor_cash_fen
        .insert(r11_actor("investor"), 60);
    cfg.base.plans[0].new_money_fen = 60;
    cfg.base.plans[0].investor_equity_units = 8;
    cfg.base.plans[0].retained_equity_units = 2;
    cfg.base.plans[0].post_plan_equity_value_fen = ExactRatio::integer(200);
    cfg.installments = vec![
        r12_installment(
            "trust",
            "c0",
            20,
            3,
            PropertyDomainV11::EbTrust("performance".into()),
        ),
        r12_installment(
            "a",
            "c0",
            40,
            3,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
        r12_installment(
            "b",
            "c1",
            60,
            3,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
    ];
    cfg.installments[1].predecessors = vec!["trust".into()];
    cfg.performance_actors = std::collections::BTreeMap::from([
        ("a".into(), r11_actor("c0")),
        ("b".into(), r11_actor("c1")),
    ]);
    cfg.equity_lots = vec![
        ReorgExecutionEquityLotV12 {
            lot_id: "retained".into(),
            owner: r11_actor("owner"),
            units: 2,
            retained: true,
            claim_id: None,
            satisfaction_credit_fen: 0,
            subscription_required_fen: 0,
            registration_at: w10_eat(2, 0),
            locked_through: d(1, 2),
            transferable_from: d(1, 3),
            registered: true,
        },
        ReorgExecutionEquityLotV12 {
            lot_id: "investor".into(),
            owner: r11_actor("investor"),
            units: 8,
            retained: false,
            claim_id: None,
            satisfaction_credit_fen: 0,
            subscription_required_fen: 60,
            registration_at: w10_eat(3, 0),
            locked_through: d(1, 3),
            transferable_from: d(1, 4),
            registered: false,
        },
    ];
    cfg.securities = vec![ReorgExecutionSecurityV12 {
        security_id: "performance".into(),
        provider: r11_actor("owner"),
        trustee: r11_actor("c0"),
        beneficiary_claim_ids: vec!["c0".into()],
        obligation_ids: vec!["trust".into()],
        property_ids: vec![],
        required_cash_fen: 20,
        posted_cash_fen: 0,
        paid_cash_fen: 0,
        released_cash_fen: 0,
        perfection_at: w10_eat(3, 0),
        perfected: false,
        judicially_blocked: false,
        survives_failure: true,
        secures_original_claim: false,
        release_consented: false,
        permitted_substitute: None,
    }];
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let stage = |a: &str, id: &str, action| ReorgExecutionStageV12 {
        actor: r11_actor(a),
        actions: vec![
            (id.into(), action),
            ("wait".into(), ReorgExecutionActionV12::Wait),
        ],
    };
    let mut n = r12_node(3, ReorgExecutionPhaseV12::Performing);
    n.complete_if_performed = true;
    n.stages = vec![
        stage(
            "owner",
            "post",
            ReorgExecutionActionV12::PostSecurity {
                security_id: "performance".into(),
            },
        ),
        stage("investor", "fund", ReorgExecutionActionV12::FundInvestment),
        stage(
            "investor",
            "register",
            ReorgExecutionActionV12::RegisterEquity {
                lot_id: "investor".into(),
            },
        ),
        stage(
            "c0",
            "perform",
            ReorgExecutionActionV12::Perform {
                obligation_id: "trust".into(),
            },
        ),
        stage(
            "c0",
            "perform",
            ReorgExecutionActionV12::Perform {
                obligation_id: "a".into(),
            },
        ),
        stage(
            "c1",
            "perform",
            ReorgExecutionActionV12::Perform {
                obligation_id: "b".into(),
            },
        ),
    ];
    n.successors = vec![ExactEdgeV11 {
        child: 1,
        probability: ExactRatio::integer(1),
        discount: ExactRatio::integer(1),
    }];
    (cfg, initial, vec![n, r12_failure(4)])
}
#[test]
fn w12_execution_four_actor_rescue_game_and_frozen_strategy_oracles() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let (cfg, initial, nodes) = r12_rescue();
    let solved = solve_cb_eb_reorg_execution_game_v12(&cfg, &initial, &nodes, &cal).unwrap();
    for (a, q) in [("owner", 40), ("investor", 160), ("c0", 60), ("c1", 60)] {
        assert_eq!(
            solved.values_fen[&r11_actor(a)],
            ExactValueV11::new(q, 1).unwrap(),
            "{a}"
        );
    }
    let mut limits = r11_limits();
    limits.max_histories = 100000;
    limits.max_action_evaluations = 100000;
    limits.max_depth = 128;
    assert_eq!(
        verify_cb_eb_reorg_execution_deviation_v12(
            &cfg,
            &initial,
            &nodes,
            &cal,
            &solved.policy,
            &limits
        )
        .unwrap()
        .epsilon_equilibrium,
        Some(true)
    );
    let mut bad = solved.policy.clone();
    for (k, a) in &mut bad.choices {
        if k.actor == r11_actor("owner") {
            *a = "wait".into();
        }
    }
    limits.scope = CertificateScopeV11::Root;
    let cert =
        verify_cb_eb_reorg_execution_deviation_v12(&cfg, &initial, &nodes, &cal, &bad, &limits)
            .unwrap();
    assert_eq!(
        cert.actors
            .iter()
            .find(|a| a.actor == r11_actor("owner"))
            .unwrap()
            .root_gain_fen,
        ExactRatio::integer(20)
    );
    let mut bad = solved.policy.clone();
    for (k, a) in &mut bad.choices {
        if k.actor == r11_actor("investor") && k.stage == 1 {
            *a = "wait".into();
        }
    }
    limits.scope = CertificateScopeV11::RootAndEveryFeasibleSubgame;
    let cert =
        verify_cb_eb_reorg_execution_deviation_v12(&cfg, &initial, &nodes, &cal, &bad, &limits)
            .unwrap();
    assert_eq!(
        cert.actors
            .iter()
            .find(|a| a.actor == r11_actor("investor"))
            .unwrap()
            .max_subgame_gain_fen,
        ExactRatio::integer(100)
    );
    limits.max_histories = 1;
    assert_eq!(
        verify_cb_eb_reorg_execution_deviation_v12(&cfg, &initial, &nodes, &cal, &bad, &limits)
            .unwrap()
            .epsilon_equilibrium,
        None
    );
}
#[test]
fn w12_execution_security_survives_failure_and_capability_closures() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let (cfg, initial, nodes) = r12_rescue();
    let post = vec![(
        r11_actor("owner"),
        ReorgExecutionActionV12::PostSecurity {
            security_id: "performance".into(),
        },
    )];
    let mut n = nodes[0].clone();
    n.cash_open = false;
    assert!(advance_cb_eb_reorg_execution_state_v12(&cfg, &initial, &n, &post, &cal).is_err());
    n.cash_open = true;
    n.securities_open = false;
    assert!(advance_cb_eb_reorg_execution_state_v12(&cfg, &initial, &n, &post, &cal).is_err());
    n.securities_open = true;
    let s = advance_cb_eb_reorg_execution_state_v12(&cfg, &initial, &n, &post, &cal)
        .unwrap()
        .state;
    let mut n = r12_node(4, ReorgExecutionPhaseV12::Performing);
    let release = vec![
        (
            r11_actor("c0"),
            ReorgExecutionActionV12::ConsentRelease {
                security_id: "performance".into(),
                approve: true,
            },
        ),
        (
            r11_actor("owner"),
            ReorgExecutionActionV12::ReleaseSecurity {
                security_id: "performance".into(),
            },
        ),
    ];
    assert!(advance_cb_eb_reorg_execution_state_v12(&cfg, &s, &n, &release, &cal).is_err());
    n.court = r12_failure(4).court;
    let failed = advance_cb_eb_reorg_execution_state_v12(&cfg, &s, &n, &[], &cal)
        .unwrap()
        .state;
    let w = liquidate_failed_reorg_execution_v12(&cfg, &failed, &w10_eat(5, 0), &cal).unwrap();
    assert_eq!(w.security_paid_fen["c0"], 20);
    assert_eq!(w.estate_paid_fen["c0"], 18);
    assert_eq!(w.estate_paid_fen["c1"], 22);
    assert_eq!(w.state.cash.actors[&r11_actor("c0")], 38);
}

#[test]
fn w12_permission_requires_strict_attending_heads_and_inclusive_unsecured_amount() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let owner = r11_actor("owner");
    for (yes, other, attends, approved) in [
        (50, 50, false, true),
        (49, 51, false, false),
        (51, 49, true, false),
        (51, 49, false, true),
    ] {
        let mut cfg = r12_config(&[yes, other], &[0, 0], 0, &[0, 0]);
        cfg.modifications.push(ReorgExecutionModificationV12 {
            old_version: "plan".into(),
            new_version: "new".into(),
            applicant: owner.clone(),
            exceptional_ground: true,
            authority_id: "authority".into(),
            meeting_at: w10_eat(3, 0),
            affected_classes: BTreeSet::from([ReorgClassV11::Ordinary]),
            installments: vec![],
            equity_lots: vec![],
            equity_value_fen: ExactRatio::integer(0),
        });
        let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
        let vote = |attends, yes| ReorgExecutionActionV12::Vote {
            class: ReorgClassV11::Ordinary,
            attends,
            yes,
        };
        let submitted = advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &initial,
            &r12_node(3, ReorgExecutionPhaseV12::ModificationRequested),
            &[
                (
                    owner.clone(),
                    ReorgExecutionActionV12::ProposeModification {
                        version: "new".into(),
                    },
                ),
                (r11_actor("c0"), vote(true, true)),
                (r11_actor("c1"), vote(attends, false)),
                (owner.clone(), ReorgExecutionActionV12::ApplyModification),
            ],
            &cal,
        );
        assert_eq!(
            submitted.is_ok(),
            approved,
            "yes {yes}, other attends {attends}"
        );
        if !approved {
            continue;
        }
        let failed = advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &submitted.unwrap().state,
            &r12_failure(4),
            &[],
            &cal,
        )
        .unwrap();
        assert_eq!(failed.reinstated_fen_by_claim["c0"], yes);
        let mut later = r12_node(5, ReorgExecutionPhaseV12::ModificationPermitted);
        let idle = advance_cb_eb_reorg_execution_state_v12(&cfg, &failed.state, &later, &[], &cal)
            .unwrap();
        assert!(idle.reinstated_fen_by_claim.is_empty());
        later.court = Some(ReorgExecutionCourtEventV12::PermitModification {
            version: "new".into(),
            at: later.at.clone(),
            authority_id: "late permission".into(),
        });
        assert!(
            advance_cb_eb_reorg_execution_state_v12(&cfg, &failed.state, &later, &[], &cal)
                .is_err()
        );
    }
}

#[test]
fn w12_execution_approved_principal_is_bounded_by_admission() {
    let mut cfg = r12_config(&[100], &[60], 0, &[40]);
    for (principal, valid) in [(40, true), (100, true), (101, false)] {
        cfg.base.plans[0].distributions[0].debt_extinguished_fen = principal;
        let result = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial);
        assert_eq!(result.is_ok(), valid, "principal {principal}");
    }
}

#[test]
fn w12_partial_approval_permits_payment_but_cannot_discharge_an_uncovered_debt() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let cfg = r12_config(&[100, 100], &[0, 0], 60, &[60, 0]);
    let first = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let pay = (
        r11_actor("owner"),
        ReorgExecutionActionV12::Perform {
            obligation_id: "pay0".into(),
        },
    );
    let paying = r12_node(3, ReorgExecutionPhaseV12::Performing);
    let mut final_node = r12_node(4, ReorgExecutionPhaseV12::Performing);
    final_node.complete_if_performed = true;
    let completed = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &first,
        &paying,
        std::slice::from_ref(&pay),
        &cal,
    )
    .unwrap()
    .state;
    let completed =
        advance_cb_eb_reorg_execution_state_v12(&cfg, &completed, &final_node, &[], &cal)
            .unwrap()
            .state;
    assert_eq!(completed.claims[0].discharged_fen, 40);
    assert_eq!(completed.claims[1].discharged_fen, 100);
    let next = r12_node(5, ReorgExecutionPhaseV12::Completed);
    for (index, approved) in [
        (0, Some(99)),
        (1, None),
        (1, Some(0)),
        (1, Some(40)),
        (1, Some(99)),
        (1, Some(100)),
    ] {
        let mut partial = cfg.clone();
        let rights = &mut partial.base.plans[0].distributions;
        if let Some(q) = approved {
            rights[index].debt_extinguished_fen = q;
        } else {
            rights.remove(index);
        }
        let start =
            import_confirmed_reorg_execution_state_v12(&partial, &partial.base.initial).unwrap();
        let paid = advance_cb_eb_reorg_execution_state_v12(
            &partial,
            &start,
            &paying,
            std::slice::from_ref(&pay),
            &cal,
        )
        .unwrap()
        .state;
        assert_eq!(paid.claims[0].restorable_fen, 40);
        let done = advance_cb_eb_reorg_execution_state_v12(&partial, &paid, &final_node, &[], &cal);
        let replay =
            advance_cb_eb_reorg_execution_state_v12(&partial, &completed, &next, &[], &cal);
        assert_eq!(done.is_ok(), approved == Some(100), "{index} {approved:?}");
        assert_eq!(
            replay.is_ok(),
            approved == Some(100),
            "{index} {approved:?}"
        );
    }
}

#[test]
fn w12_execution_rejects_reused_receipts_and_unbound_claim_rights() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100, 100], &[60, 0], 0, &[40, 0]);
    cfg.base.initial.claims[1].class = ReorgClassV11::Secured("security".into());
    cfg.base.initial.claims[1].deficiency_to_ordinary = false;
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let mut n = r12_node(3, ReorgExecutionPhaseV12::Performing);
    n.complete_if_performed = true;
    for mode in 0..3 {
        let mut stale = initial.clone();
        match mode {
            0 => {
                stale.performed.insert("pay0".into());
            }
            1 => stale.claims[1].deficiency_to_ordinary = true,
            _ => stale.claims[0].voting_eligible = !stale.claims[0].voting_eligible,
        }
        assert!(advance_cb_eb_reorg_execution_state_v12(&cfg, &stale, &n, &[], &cal).is_err());
    }
    let (mut cfg, _, _) = r12_rescue();
    cfg.securities[0].obligation_ids = vec!["a".into()];
    let payment =
        import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).and_then(|initial| {
            advance_cb_eb_reorg_execution_state_v12(
                &cfg,
                &initial,
                &n,
                &[
                    (
                        r11_actor("owner"),
                        ReorgExecutionActionV12::PostSecurity {
                            security_id: "performance".into(),
                        },
                    ),
                    (
                        r11_actor("owner"),
                        ReorgExecutionActionV12::Perform {
                            obligation_id: "trust".into(),
                        },
                    ),
                ],
                &cal,
            )
        });
    assert!(payment.is_err());
}

fn r12_split_subscription() -> ReorgExecutionConfigV12 {
    let (mut cfg, _, _) = r12_rescue();
    cfg.equity_lots[1].units = 4;
    cfg.equity_lots[1].subscription_required_fen = 30;
    let mut second = cfg.equity_lots[1].clone();
    second.lot_id = "investor-2".into();
    cfg.equity_lots.push(second);
    cfg
}

fn r12_register(id: &str) -> (ActorIdV11, ReorgExecutionActionV12) {
    (
        r11_actor("investor"),
        ReorgExecutionActionV12::RegisterEquity { lot_id: id.into() },
    )
}

#[test]
fn w12_execution_failure_refunds_only_uncommitted_subscriptions() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_split_subscription();
    let investor = r11_actor("investor");
    let estate = PropertyDomainV11::DebtorEstate("estate".into());
    cfg.installments
        .push(r12_installment("zero", "c1", 0, 3, estate.clone()));
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let key = (cfg.confirmed_plan_id.clone(), investor.clone());
    let register = [r12_register("investor-2"), r12_register("investor")];
    for (id, prior_payment, refunds) in [("zero", 0, [60, 30, 0]), ("b", 60, [0, 0, 0])] {
        let mut actions = vec![(investor.clone(), ReorgExecutionActionV12::FundInvestment)];
        actions.push((
            r11_actor("owner"),
            ReorgExecutionActionV12::Perform {
                obligation_id: id.into(),
            },
        ));
        for (lots, refund) in refunds.into_iter().enumerate() {
            if lots > 0 {
                actions.push(register[lots - 1].clone());
            }
            let t = advance_cb_eb_reorg_execution_state_v12(
                &cfg,
                &initial,
                &r12_node(3, ReorgExecutionPhaseV12::Performing),
                &actions,
                &cal,
            )
            .unwrap();
            let remaining = 100 - prior_payment - refund;
            assert_eq!(t.state.cash.operating[&estate], remaining);
            assert_eq!(t.state.cash.escrow.get(&key).copied().unwrap_or(0), refund);
            assert_eq!(t.cash_residual_fen, 0);
            let failed =
                advance_cb_eb_reorg_execution_state_v12(&cfg, &t.state, &r12_failure(4), &[], &cal)
                    .unwrap();
            let w = liquidate_failed_reorg_execution_v12(&cfg, &failed.state, &w10_eat(5, 0), &cal)
                .unwrap();
            assert_eq!(w.state.cash.actors[&investor], refund);
            assert_eq!(w.estate_paid_fen.values().sum::<u128>(), remaining);
            assert_eq!((w.cash_residual_fen, w.recovery_residual_fen), (0, 0));
        }
    }
}

#[test]
fn w12_registration_settles_only_the_unpaid_balance_of_the_registered_lots() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_split_subscription();
    let investor = r11_actor("investor");
    let estate = PropertyDomainV11::DebtorEstate("estate".into());
    let key = (cfg.confirmed_plan_id.clone(), investor.clone());
    let confirmed = &mut cfg.base.initial;
    confirmed.actor_cash_fen.insert(investor, 0);
    confirmed.investment_escrow_fen.insert(key.clone(), 60);
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let register = [r12_register("investor")];
    for released in [0, 10, 30, 40, 60] {
        let mut state = initial.clone();
        state.cash.escrow.insert(key.clone(), 60 - released);
        state.cash.operating.insert(estate.clone(), 40 + released);
        let mut node = r12_node(3, ReorgExecutionPhaseV12::Performing);
        node.cash_open = false;
        let result = advance_cb_eb_reorg_execution_state_v12(&cfg, &state, &node, &register, &cal);
        assert_eq!(result.is_ok(), released >= 30);
        node.cash_open = true;
        let mut paid =
            advance_cb_eb_reorg_execution_state_v12(&cfg, &state, &node, &register, &cal)
                .unwrap()
                .state;
        assert_eq!(paid.cash.operating[&estate], 40 + released.max(30));
        paid.cash.escrow.insert(key.clone(), 31);
        paid.cash.operating.insert(estate.clone(), 69);
        assert!(
            advance_cb_eb_reorg_execution_state_v12(&cfg, &paid, &r12_failure(4), &[], &cal)
                .is_err()
        );
    }
}

#[test]
fn w12_execution_registration_requires_positive_title_and_distinct_subscription_cash() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_split_subscription();
    let investor = r11_actor("investor");
    for cost in [30, 31] {
        cfg.equity_lots[2].subscription_required_fen = cost;
        let out = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).and_then(
            |initial| {
                advance_cb_eb_reorg_execution_state_v12(
                    &cfg,
                    &initial,
                    &r12_node(3, ReorgExecutionPhaseV12::Performing),
                    &[
                        (investor.clone(), ReorgExecutionActionV12::FundInvestment),
                        r12_register("investor"),
                        r12_register("investor-2"),
                    ],
                    &cal,
                )
            },
        );
        assert_eq!(out.is_ok(), cost == 30);
    }
    let mut zero = r12_config(&[100], &[0], 0, &[0]);
    zero.equity_lots.push(ReorgExecutionEquityLotV12 {
        lot_id: "zero".into(),
        owner: r11_actor("c0"),
        claim_id: Some("c0".into()),
        units: 0,
        subscription_required_fen: 0,
        satisfaction_credit_fen: 60,
        ..cfg.equity_lots[1].clone()
    });
    assert!(import_confirmed_reorg_execution_state_v12(&zero, &zero.base.initial).is_err());
}

#[test]
fn w12_execution_one_time_modification_civil_clocks_and_affected_revote() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100, 100], &[0, 0], 120, &[60, 60]);
    cfg.base.initial.claims[1].class = ReorgClassV11::Employee;
    cfg.base.initial.voting_claims_fen.insert(
        ("plan".into(), 1, ReorgClassV11::Employee, r11_actor("c1")),
        100,
    );
    cfg.base.initial.ballots.push(ReorgBallotV11 {
        plan_id: "plan".into(),
        round: 1,
        class: ReorgClassV11::Employee,
        creditor: r11_actor("c1"),
        attends: true,
        yes: true,
    });
    cfg.installments = vec![
        r12_installment(
            "past",
            "c0",
            30,
            3,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
        r12_installment(
            "future",
            "c0",
            30,
            5,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
        r12_installment(
            "employee",
            "c1",
            60,
            9,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
    ];
    let mut replacement = vec![
        r12_installment(
            "replacement",
            "c0",
            20,
            9,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
        r12_installment(
            "employee2",
            "c1",
            60,
            9,
            PropertyDomainV11::DebtorEstate("estate".into()),
        ),
    ];
    for o in &mut replacement {
        o.version = "modified".into();
    }
    cfg.modifications = vec![ReorgExecutionModificationV12 {
        old_version: "plan".into(),
        new_version: "modified".into(),
        applicant: r11_actor("owner"),
        exceptional_ground: true,
        authority_id: "2018-exception".into(),
        meeting_at: w10_eat(4, 0),
        affected_classes: [ReorgClassV11::Ordinary].into_iter().collect(),
        installments: replacement,
        equity_lots: vec![],
        equity_value_fen: ExactRatio::integer(0),
    }];
    let s = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let s = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &s,
        &r12_node(3, ReorgExecutionPhaseV12::Performing),
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::Perform {
                obligation_id: "past".into(),
            },
        )],
        &cal,
    )
    .unwrap()
    .state;
    let choices = vec![
        (
            r11_actor("owner"),
            ReorgExecutionActionV12::ProposeModification {
                version: "modified".into(),
            },
        ),
        (
            r11_actor("c0"),
            ReorgExecutionActionV12::Vote {
                class: ReorgClassV11::Ordinary,
                attends: true,
                yes: true,
            },
        ),
        (
            r11_actor("c1"),
            ReorgExecutionActionV12::Vote {
                class: ReorgClassV11::Employee,
                attends: true,
                yes: true,
            },
        ),
    ];
    let proposal = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &s,
        &r12_node(4, ReorgExecutionPhaseV12::ModificationRequested),
        &choices,
        &cal,
    )
    .unwrap()
    .state;
    let mut late = r12_node(15, ReorgExecutionPhaseV12::ModificationRequested);
    assert!(
        advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &proposal,
            &late,
            &[(
                r11_actor("owner"),
                ReorgExecutionActionV12::ApplyModification
            )],
            &cal
        )
        .is_err()
    );
    // Civil day 9 is Saturday: application is legal with both settlement systems closed.
    late.at = w10_eat(13, 0);
    late.cash_open = false;
    late.securities_open = false;
    let timely = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &proposal,
        &late,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::ApplyModification,
        )],
        &cal,
    )
    .unwrap()
    .state;
    assert_eq!(timely.application_at.unwrap().date, d(1, 13));
    let mut permission = r12_node(5, ReorgExecutionPhaseV12::ModificationPermitted);
    permission.court = Some(ReorgExecutionCourtEventV12::PermitModification {
        version: "modified".into(),
        at: permission.at.clone(),
        authority_id: "court-permit".into(),
    });
    let applied = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &proposal,
        &permission,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::ApplyModification,
        )],
        &cal,
    )
    .unwrap()
    .state;
    assert_eq!(applied.active_version, "plan");
    assert_eq!(applied.claims[0].cash_satisfied_fen, 30);
    let mut approval = r12_node(8, ReorgExecutionPhaseV12::ReplacementVoting);
    approval.court = Some(ReorgExecutionCourtEventV12::ApproveReplacement {
        version: "modified".into(),
        at: approval.at.clone(),
        authority_id: "court-adopt".into(),
        protected_floors_satisfied: true,
    });
    assert!(advance_cb_eb_reorg_execution_state_v12(&cfg, &applied, &approval, &[], &cal).is_err());
    // Consent in the ordinary class cannot defer an employee's unchanged
    // total cash amount by even one phase.
    let mut delayed = cfg.clone();
    delayed.modifications[0].installments[1].due_at = w10_eat(9, 1);
    let approve = |terms: &ReorgExecutionConfigV12| {
        advance_cb_eb_reorg_execution_state_v12(
            terms,
            &applied,
            &approval,
            &[(
                r11_actor("c0"),
                ReorgExecutionActionV12::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true,
                },
            )],
            &cal,
        )
    };
    assert!(approve(&delayed).is_err());
    let approved = approve(&cfg).unwrap();
    assert_eq!(approved.state.active_version, "modified");
    assert_eq!(approved.state.claims[0].promised_fen, 50);
    assert_eq!(approved.state.claims[0].unpaid_promise_fen, 20);
    assert!(approved.class_passes[&ReorgClassV11::Employee]);
    assert!(approved.state.performed.contains("past"));
    assert_eq!(approved.state.claims[0].cash_satisfied_fen, 30);
    assert!(
        advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &approved.state,
            &r12_node(9, ReorgExecutionPhaseV12::Performing),
            &[(
                r11_actor("owner"),
                ReorgExecutionActionV12::ProposeModification {
                    version: "modified".into()
                }
            )],
            &cal
        )
        .is_err()
    );
    approval.at.date = d(7, 8);
    approval.court = Some(ReorgExecutionCourtEventV12::ApproveReplacement {
        version: "modified".into(),
        at: approval.at.clone(),
        authority_id: "late-adopt".into(),
        protected_floors_satisfied: true,
    });
    assert!(
        advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &applied,
            &approval,
            &[(
                r11_actor("c0"),
                ReorgExecutionActionV12::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true
                }
            )],
            &cal
        )
        .is_err()
    );
}
#[test]
fn w12_execution_asset_provenance_and_uncapped_zero_fraction() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[200, 900], &[0, 0], 0, &[0, 0]);
    cfg.base.initial.claims[0].class = ReorgClassV11::Secured("mortgage".into());
    cfg.base.initial.claims[0].collateral_asset_ids = vec!["A".into()];
    cfg.base.assets = vec![
        ReorgAssetV11 {
            asset_id: "A".into(),
            domain: PropertyDomainV11::DebtorEstate("estate".into()),
            cash_realization_fen: 100,
            disposal_cost_fen: 0,
            beneficiary_claim_ids: vec!["c0".into()],
            resolved_rank_groups: vec![vec!["c0".into()]],
            statutory_exception_authority: None,
        },
        ReorgAssetV11 {
            asset_id: "B".into(),
            domain: PropertyDomainV11::DebtorEstate("estate".into()),
            cash_realization_fen: 900,
            disposal_cost_fen: 0,
            beneficiary_claim_ids: vec![],
            resolved_rank_groups: vec![],
            statutory_exception_authority: None,
        },
    ];
    cfg.assets = cfg
        .base
        .assets
        .iter()
        .map(|a| ReorgExecutionAssetV12 {
            asset_id: a.asset_id.clone(),
            domain: a.domain.clone(),
            residual_owner: r11_actor("owner"),
            gross_fen: a.cash_realization_fen,
            costs_fen: 0,
            rank_groups: a.resolved_rank_groups.clone(),
            realized: false,
            secured_paid_fen: 0,
            residual_transferred_fen: 0,
            remaining_proceeds_fen: 0,
        })
        .collect();
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let mut n = r12_node(3, ReorgExecutionPhaseV12::Performing);
    n.realize_assets = vec!["A".into(), "B".into()];
    let realized = advance_cb_eb_reorg_execution_state_v12(&cfg, &initial, &n, &[], &cal).unwrap();
    assert_eq!(realized.state.cash.actors[&r11_actor("c0")], 100);
    let failed =
        advance_cb_eb_reorg_execution_state_v12(&cfg, &realized.state, &r12_failure(4), &[], &cal)
            .unwrap()
            .state;
    let w = liquidate_failed_reorg_execution_v12(&cfg, &failed, &w10_eat(5, 0), &cal).unwrap();
    assert_eq!(w.state.cash.actors[&r11_actor("c0")], 100);
    assert_eq!(w.state.cash.actors[&r11_actor("c1")], 900);
    for a in &w.state.assets {
        assert_eq!(
            a.gross_fen,
            a.costs_fen
                + a.secured_paid_fen
                + a.residual_transferred_fen
                + a.remaining_proceeds_fen
        );
    }
    let cfg = r12_config(&[100, 100, 100], &[60, 0, 0], 1, &[0, 0, 0]);
    let s = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let s = advance_cb_eb_reorg_execution_state_v12(&cfg, &s, &r12_failure(3), &[], &cal)
        .unwrap()
        .state;
    let w = liquidate_failed_reorg_execution_v12(&cfg, &s, &w10_eat(4, 0), &cal).unwrap();
    assert_eq!(
        (
            w.estate_paid_fen["c0"],
            w.estate_paid_fen["c1"],
            w.estate_paid_fen["c2"]
        ),
        (0, 1, 0)
    );
}

#[test]
fn w12_execution_noncash_credit_and_listed_funding_locks_are_distinct() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100], &[0], 0, &[0]);
    cfg.actors.retain(|a| a != &r11_actor("c1"));
    cfg.base.plans[0].distributions[0].new_equity_units = 10;
    cfg.base.plans[0].post_plan_equity_value_fen = ExactRatio::integer(20);
    cfg.equity_lots = vec![ReorgExecutionEquityLotV12 {
        lot_id: "d2e".into(),
        owner: r11_actor("c0"),
        units: 10,
        retained: false,
        claim_id: Some("c0".into()),
        satisfaction_credit_fen: 60,
        subscription_required_fen: 0,
        registration_at: w10_eat(3, 0),
        locked_through: d(1, 3),
        transferable_from: d(1, 4),
        registered: false,
    }];
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    assert_eq!(initial.claims[0].conditional_reduction_fen, 40);
    let n = r12_node(3, ReorgExecutionPhaseV12::Performing);
    let s = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &initial,
        &n,
        &[(
            r11_actor("c0"),
            ReorgExecutionActionV12::RegisterEquity {
                lot_id: "d2e".into(),
            },
        )],
        &cal,
    )
    .unwrap()
    .state;
    assert_eq!(
        (
            s.claims[0].cash_satisfied_fen,
            s.claims[0].noncash_satisfied_fen,
            s.claims[0].restorable_fen
        ),
        (0, 60, 40)
    );
    let failed = advance_cb_eb_reorg_execution_state_v12(&cfg, &s, &r12_failure(4), &[], &cal)
        .unwrap()
        .state;
    assert_eq!(failed.claims[0].restorable_fen, 40);
    let (mut cfg, _, _) = r12_rescue();
    cfg.regime = ReorgExecutionRegimeV12::ListedEbl2018And2025;
    assert!(import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).is_err());
    cfg.listed_reference_price_fen = Some(ExactRatio::integer(10));
    cfg.listed_subscription_price_fen = Some(ExactRatio::new(15, 2).unwrap());
    cfg.listed_reserve_units = Some(8);
    cfg.listed_original_shares = Some(100);
    cfg.listed_control_actors.insert(r11_actor("investor"));
    assert!(import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).is_err());
    cfg.equity_lots[1].locked_through = Date::from_ymd(2027, 1, 3).unwrap();
    cfg.equity_lots[1].transferable_from = Date::from_ymd(2027, 1, 4).unwrap();
    assert!(import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).is_ok());
}

#[test]
fn w12_execution_original_security_does_not_release_on_debtor_discharge() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100], &[0], 60, &[60]);
    cfg.actors.retain(|a| a != &r11_actor("c1"));
    cfg.base
        .initial
        .actor_cash_fen
        .insert(r11_actor("owner"), 20);
    let (template, _, _) = r12_rescue();
    let mut sec = template.securities[0].clone();
    sec.secures_original_claim = true;
    sec.obligation_ids.clear();
    cfg.securities = vec![sec];
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let mut n = r12_node(3, ReorgExecutionPhaseV12::Performing);
    n.complete_if_performed = true;
    let s = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &initial,
        &n,
        &[
            (
                r11_actor("owner"),
                ReorgExecutionActionV12::PostSecurity {
                    security_id: "performance".into(),
                },
            ),
            (
                r11_actor("owner"),
                ReorgExecutionActionV12::Perform {
                    obligation_id: "pay0".into(),
                },
            ),
        ],
        &cal,
    )
    .unwrap()
    .state;
    assert_eq!(s.claims[0].discharged_fen, 40);
    assert_eq!(s.cash.trusts["performance"], 20);
    let n = r12_node(4, ReorgExecutionPhaseV12::Completed);
    assert!(
        advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &s,
            &n,
            &[
                (
                    r11_actor("c0"),
                    ReorgExecutionActionV12::ConsentRelease {
                        security_id: "performance".into(),
                        approve: true
                    }
                ),
                (
                    r11_actor("owner"),
                    ReorgExecutionActionV12::ReleaseSecurity {
                        security_id: "performance".into()
                    }
                )
            ],
            &cal
        )
        .is_err()
    );
}

fn w14_t_at(day: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: d(1, day),
        phase: 0,
        sequence: 0,
    }
}

fn w14_t_p(start: i64, end: i64) -> EbPropertyIntervalV10 {
    EbPropertyIntervalV10 {
        lot_id: "lot-a".into(),
        start,
        end,
    }
}

fn w14_trust_fixture() -> EbTrustConfigV13 {
    let lot = |property, trust| EbTrustLotV13 {
        property,
        domain: if trust {
            EbTrustPropertyDomainV13::SegregatedTrust("trust".into())
        } else {
            EbTrustPropertyDomainV13::SponsorOwn
        },
        registered_owner: ActorIdV11(if trust { "T" } else { "S" }.into()),
        residual_owner: ActorIdV11("S".into()),
        registered_at: w14_t_at(2),
        sale_from: d(1, 2),
        security_id: trust.then(|| "trust".into()),
        perfected_at: trust.then(|| w14_t_at(2)),
        eligible: true,
    };
    EbTrustConfigV13 {
        regime: EbTrustRegimeV13::SzsePublic,
        rule_date: Date::from_ymd(2023, 1, 1).unwrap(),
        csdc_profile: "wave14".into(),
        trust_id: "trust".into(),
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        roles: EbTrustRolesV13 {
            sponsor: ActorIdV11("S".into()),
            trustee: ActorIdV11("T".into()),
            trust_account: ActorIdV11("trust".into()),
            dividend_payer: ActorIdV11("payer".into()),
            tax_recipient: ActorIdV11("tax".into()),
        },
        tranches: vec![EbTrustTrancheV13 {
            tranche_id: "eb".into(),
            principal_per_unit_fen: ExactRatio::integer(100),
            exchange_price_fen: ExactRatio::integer(100),
            issue_date: Date::from_ymd(2023, 1, 1).unwrap(),
            exchange_from: d(1, 2),
            exchange_through: Date::from_ymd(2025, 12, 31).unwrap(),
            put_from: d(1, 2),
            put_through: Date::from_ymd(2025, 12, 31).unwrap(),
            put_per_unit_fen: 100,
            holdings: BTreeMap::from([(ActorIdV11("H".into()), 1)]),
        }],
        opening_lots: vec![lot(w14_t_p(0, 100), true), lot(w14_t_p(100, 120), false)],
        opening_cash: [
            ("S", 1000),
            ("T", 0),
            ("trust", 0),
            ("H", 0),
            ("buyer", 20_000),
            ("payer", 10_000),
            ("tax", 0),
        ]
        .into_iter()
        .map(|(id, cash)| (ActorIdV11(id.into()), cash))
        .collect(),
        maintenance: EbTrustMaintenanceTermsV13 {
            trigger: ExactRatio::new(3, 2).unwrap(),
            target: ExactRatio::new(3, 2).unwrap(),
            haircut: ExactRatio::integer(1),
            include_cash: true,
            trigger_on_equal: false,
            required_hits: 1,
            window: 1,
            cure_business_days: 1,
            permit_cash: true,
            permit_shares: true,
        },
        dividends: vec![],
        authorities: vec![],
        expiry_rows: vec![],
        share_topups: BTreeMap::new(),
        facilities: vec![],
        trades: vec![
            EbTrustTradeV13 {
                trade_id: "sale".into(),
                buyer: ActorIdV11("buyer".into()),
                property: vec![w14_t_p(0, 100)],
                total_fen: 10_000,
                at: w14_t_at(3),
            },
            EbTrustTradeV13 {
                trade_id: "sale-sponsor".into(),
                buyer: ActorIdV11("buyer".into()),
                property: vec![w14_t_p(100, 120)],
                total_fen: 1_000,
                at: w14_t_at(3),
            },
        ],
        default_trade_id: Some("sale".into()),
        default_discharge_authority: Some("resolved".into()),
        put_trade_id: Some("sale".into()),
        processing_fee_fen: 0,
        max_histories: 1000,
        max_actions_per_stage: 8,
        max_depth: 32,
    }
}

fn w14_trust_node(day: u8) -> EbTrustNodeV13 {
    EbTrustNodeV13 {
        at: w14_t_at(day),
        cash_open: true,
        securities_open: true,
        exchange_open: true,
        observe: false,
        mark_fen: ExactRatio::integer(130),
        authority_ids: vec![],
        stages: vec![],
        successors: vec![],
        require_closed: false,
        sponsor_going_concern_fen: ExactRatio::integer(6000),
    }
}

#[test]
fn w14_r2_f03_unperfected_and_pre_sale_put_default_rejected() {
    let c = w14_trust_fixture();
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let mut before_put = w14_trust_node(1);
    before_put.exchange_open = true;
    assert!(
        advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &before_put,
            &[(
                ActorIdV11("H".into()),
                EbTrustActionV13::Elect {
                    election_id: "put-before-open".into(),
                    tranche_id: "eb".into(),
                    kind: EbTrustElectionKindV13::Put,
                    units: 1,
                    settle_at: w14_t_at(1),
                },
            )]
        )
        .is_err()
    );
    assert!(
        advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &before_put,
            &[(ActorIdV11("S".into()), EbTrustActionV13::DeclareDefault,)]
        )
        .is_err()
    );
    assert!(
        advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &w14_trust_node(3),
            &[(
                ActorIdV11("S".into()),
                EbTrustActionV13::Realize {
                    trade_id: "sale-sponsor".into(),
                },
            )]
        )
        .is_err()
    );
    let mut locked = c.clone();
    locked.trades[0].at = w14_t_at(3);
    locked.opening_lots[0].sale_from = d(1, 4);
    let locked_state = initialize_eb_trust_margin_state_v13(&locked).unwrap();
    assert!(
        advance_eb_trust_margin_state_v13(
            &locked,
            &locked_state,
            &w14_trust_node(3),
            &[(
                ActorIdV11("S".into()),
                EbTrustActionV13::Realize {
                    trade_id: "sale".into(),
                },
            )]
        )
        .is_err()
    );
    let sale = advance_eb_trust_margin_state_v13(
        &c,
        &s,
        &w14_trust_node(3),
        &[(
            ActorIdV11("S".into()),
            EbTrustActionV13::Realize {
                trade_id: "sale".into(),
            },
        )],
    )
    .unwrap();
    assert!(
        sale.state.lots.iter().any(|lot| lot.domain
            == EbTrustPropertyDomainV13::BuyerDelivered(ActorIdV11("buyer".into())))
    );
}
#[test]
fn w14_r2_f04_partial_fruit_freeze_splits_claim() {
    let mut c = w14_trust_fixture();
    c.opening_lots.retain(|lot| lot.property == w14_t_p(0, 100));
    c.dividends = vec![EbTrustDividendTermsV13 {
        event_id: "div".into(),
        record_at: w14_t_at(3),
        ex_at: w14_t_at(3),
        pay_at: w14_t_at(6),
        gross_per_share_fen: 1,
        tax_per_share_fen: 0,
        record_beneficiaries: vec![(w14_t_p(0, 100), ActorIdV11("H".into()))],
        rule: EbGameDividendRule::FullPassThrough,
    }];
    let freeze = EbJudicialOrderV10 {
        order_id: "freeze".into(),
        claim_id: "court".into(),
        registered_at: w14_t_at(3),
        scope: vec![w14_t_p(0, 40)],
        requested_shares: 40,
        initial_status: EbOrderStatusV10::EffectiveFreeze,
        expiry: EbFreezeExpiryV10::Never,
        freezes_fruits: true,
    };
    c.authorities = vec![
        EbTrustAuthorityV13 {
            authority_id: "freeze".into(),
            at: w14_t_at(3),
            property: vec![w14_t_p(0, 40)],
            statutory_trust_exception: true,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![EbJudicialLegalEventV10::Issue(freeze)],
        },
        EbTrustAuthorityV13 {
            authority_id: "release".into(),
            at: w14_t_at(4),
            property: vec![w14_t_p(0, 40)],
            statutory_trust_exception: true,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![EbJudicialLegalEventV10::Release {
                order_id: "freeze".into(),
                scope: vec![w14_t_p(0, 40)],
            }],
        },
    ];
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let mut record = w14_trust_node(3);
    record.authority_ids = vec!["freeze".into()];
    let t = advance_eb_trust_margin_state_v13(&c, &s, &record, &[]).unwrap();
    let mut claims = t.state.dividend_claims.clone();
    claims.sort_by_key(|claim| claim.source.start);
    assert_eq!(claims.len(), 2);
    assert_eq!((claims[0].gross_fen, claims[1].gross_fen), (40, 60));
    assert_eq!(
        claims.iter().map(|claim| claim.gross_fen).sum::<u128>(),
        100
    );
    assert_eq!(
        claims[0].controlling_orders,
        BTreeSet::from(["freeze".into()])
    );
    assert!(claims[1].controlling_orders.is_empty());
    let mut release = w14_trust_node(4);
    release.authority_ids = vec!["release".into()];
    let released = advance_eb_trust_margin_state_v13(&c, &t.state, &release, &[]).unwrap();
    assert!(
        released
            .state
            .registry
            .activations
            .iter()
            .all(|activation| {
                activation.order_id != "freeze" || activation.property == w14_t_p(40, 100)
            })
    );
}
#[test]
fn w14_r2_f05_judicial_mark_blocks_waiting_promotion() {
    let mut cfg = w10_eb_cfg();
    let mark = w10_order(
        &mut cfg,
        "mark",
        EbOrderStatusV10::JudicialMark,
        EbFreezeExpiryV10::Never,
    );
    let wait = w10_order(
        &mut cfg,
        "wait",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut issue = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    issue.legal_events = vec![
        EbJudicialLegalEventV10::Issue(mark),
        EbJudicialLegalEventV10::Issue(wait),
    ];
    let held = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &issue, &[], &cal)
        .unwrap();
    assert!(held.state.activations.iter().any(|activation| {
        activation.order_id == "mark" && matches!(activation.status, EbOrderStatusV10::JudicialMark)
    }));
    assert!(held.state.activations.iter().any(|activation| {
        activation.order_id == "wait"
            && matches!(activation.status, EbOrderStatusV10::Waiting { .. })
    }));
    let mut release = w10_enode(4, 0, EbNodeKindV10::LegalOnly);
    release.legal_events = vec![EbJudicialLegalEventV10::Release {
        order_id: "mark".into(),
        scope: vec![w10_property(0, 10)],
    }];
    let promoted =
        advance_eb_judicial_freeze_rollover_state_v10(&cfg, &held.state, &release, &[], &cal)
            .unwrap();
    assert!(promoted.state.activations.iter().any(|activation| {
        activation.order_id == "wait"
            && matches!(activation.status, EbOrderStatusV10::EffectiveFreeze)
    }));
}
#[test]
fn w14_r2_f06_equal_queue_order_is_rejected_in_both_profiles() {
    let mut cfg = w10_eb_cfg();
    let a = w10_order(
        &mut cfg,
        "a",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let b = w10_order(
        &mut cfg,
        "b",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    n.legal_events = vec![
        EbJudicialLegalEventV10::Issue(a),
        EbJudicialLegalEventV10::Issue(b),
    ];
    let err = advance_eb_judicial_freeze_rollover_state_v10(&cfg, &cfg.initial, &n, &[], &cal)
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("overlapping waiting orders have unresolved equal priority")
    );
    let mut distinct_cfg = w10_eb_cfg();
    let a = w10_order(
        &mut distinct_cfg,
        "a",
        EbOrderStatusV10::Waiting { queue_order: 1 },
        EbFreezeExpiryV10::Never,
    );
    let b = w10_order(
        &mut distinct_cfg,
        "b",
        EbOrderStatusV10::Waiting { queue_order: 2 },
        EbFreezeExpiryV10::Never,
    );
    let mut distinct = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
    distinct.legal_events = vec![
        EbJudicialLegalEventV10::Issue(a),
        EbJudicialLegalEventV10::Issue(b),
    ];
    assert!(
        advance_eb_judicial_freeze_rollover_state_v10(
            &distinct_cfg,
            &distinct_cfg.initial,
            &distinct,
            &[],
            &cal
        )
        .is_ok()
    );
    let mut trust = w14_trust_fixture();
    let order = |id: &str, queue_order: u32| EbJudicialOrderV10 {
        order_id: id.into(),
        claim_id: "court".into(),
        registered_at: w14_t_at(3),
        scope: vec![w14_t_p(0, 100)],
        requested_shares: 100,
        initial_status: EbOrderStatusV10::Waiting { queue_order },
        expiry: EbFreezeExpiryV10::Never,
        freezes_fruits: false,
    };
    trust.authorities = vec![EbTrustAuthorityV13 {
        authority_id: "equal".into(),
        at: w14_t_at(3),
        property: vec![w14_t_p(0, 100)],
        statutory_trust_exception: true,
        court_claim_ids: BTreeSet::from(["court".into()]),
        events: vec![
            EbJudicialLegalEventV10::Issue(order("a", 1)),
            EbJudicialLegalEventV10::Issue(order("b", 1)),
        ],
    }];
    let state = initialize_eb_trust_margin_state_v13(&trust).unwrap();
    let mut tn = w14_trust_node(3);
    tn.authority_ids = vec!["equal".into()];
    let err = advance_eb_trust_margin_state_v13(&trust, &state, &tn, &[]).unwrap_err();
    assert!(
        err.to_string()
            .contains("overlapping waiting orders have unresolved equal priority")
    );
    trust.authorities[0].events[1] = EbJudicialLegalEventV10::Issue(order("b", 2));
    assert!(advance_eb_trust_margin_state_v13(&trust, &state, &tn, &[]).is_ok());
}
#[test]
fn w14_r2_f07_reorg_and_eb10_allocator_row_permutation() {
    for ids in [
        vec!["c0".to_string(), "c1".to_string(), "c2".to_string()],
        vec!["c2".to_string(), "c1".to_string(), "c0".to_string()],
    ] {
        let mut cfg = r11_voting_fixture(&[2, 1, 1]);
        cfg.assets[0].cash_realization_fen = 2;
        cfg.assets[0].statutory_exception_authority = Some("resolved".into());
        cfg.assets[0].beneficiary_claim_ids = ids.clone();
        cfg.assets[0].resolved_rank_groups = vec![ids];
        let liquidation = liquidate_segregated_reorg_estate_v11(&cfg, &cfg.initial).unwrap();
        assert_eq!(
            (
                liquidation.paid_fen_by_claim["c0"],
                liquidation.paid_fen_by_claim["c1"],
                liquidation.paid_fen_by_claim["c2"]
            ),
            (1, 1, 0)
        );
    }
    for claims in [
        vec!["a".to_string(), "b".to_string(), "c".to_string()],
        vec!["c".to_string(), "b".to_string(), "a".to_string()],
    ] {
        let mut cfg = w10_eb_cfg();
        let controlling = w10_order(
            &mut cfg,
            "ctrl",
            EbOrderStatusV10::EffectiveFreeze,
            EbFreezeExpiryV10::Never,
        );
        cfg.initial.court_claims.extend([
            (
                "a".into(),
                EbCourtClaimV10 {
                    claim_id: "a".into(),
                    creditor_id: "a".into(),
                    cap_fen: 2,
                    recovered_fen: 0,
                },
            ),
            (
                "b".into(),
                EbCourtClaimV10 {
                    claim_id: "b".into(),
                    creditor_id: "b".into(),
                    cap_fen: 1,
                    recovered_fen: 0,
                },
            ),
            (
                "c".into(),
                EbCourtClaimV10 {
                    claim_id: "c".into(),
                    creditor_id: "c".into(),
                    cap_fen: 1,
                    recovered_fen: 0,
                },
            ),
        ]);
        cfg.initial.court_cash.push(EbControlledCashV10 {
            cash_id: "cash".into(),
            balance_fen: 2,
            earliest_release: w14_t_at(3),
            restraining_orders: vec![],
            proceeds_rule: Some(EbControlledProceedsRuleV10 {
                instruction_id: "release".into(),
                controlling_order_id: "ctrl".into(),
                property: vec![w10_property(0, 10)],
                ranked_claim_groups: vec![
                    claims
                        .iter()
                        .map(|id| EbCashClaimRefV10::CourtClaim(id.clone()))
                        .collect(),
                ],
            }),
        });
        let mut n = w10_enode(3, 0, EbNodeKindV10::LegalOnly);
        n.legal_events = vec![
            EbJudicialLegalEventV10::Issue(controlling),
            EbJudicialLegalEventV10::ReleaseControlledCash {
                cash_id: "cash".into(),
                amount_fen: 2,
                instruction_id: "release".into(),
            },
        ];
        let result = advance_eb_judicial_freeze_rollover_state_v10(
            &cfg,
            &cfg.initial,
            &n,
            &[],
            &ChinaExchangeCalendar::sse_2024().unwrap(),
        )
        .unwrap();
        assert_eq!(
            (
                result.state.court_claims["a"].recovered_fen,
                result.state.court_claims["b"].recovered_fen,
                result.state.court_claims["c"].recovered_fen
            ),
            (1, 1, 0)
        );
    }
}
#[test]
fn w14_r2_f08_security_pari_passu_is_not_lexicographic() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100, 100], &[0, 0], 0, &[0, 0]);
    cfg.base
        .initial
        .actor_cash_fen
        .insert(r11_actor("owner"), 100);
    cfg.securities = vec![ReorgExecutionSecurityV12 {
        security_id: "shared".into(),
        provider: r11_actor("owner"),
        trustee: r11_actor("c0"),
        beneficiary_claim_ids: vec!["c0".into(), "c1".into()],
        obligation_ids: vec![],
        property_ids: vec![],
        required_cash_fen: 100,
        posted_cash_fen: 0,
        paid_cash_fen: 0,
        released_cash_fen: 0,
        perfection_at: w10_eat(3, 0),
        perfected: false,
        judicially_blocked: false,
        survives_failure: true,
        secures_original_claim: true,
        release_consented: false,
        permitted_substitute: None,
    }];
    let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    let posted = advance_cb_eb_reorg_execution_state_v12(
        &cfg,
        &initial,
        &r12_node(3, ReorgExecutionPhaseV12::Performing),
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::PostSecurity {
                security_id: "shared".into(),
            },
        )],
        &cal,
    )
    .unwrap()
    .state;
    let mut failed = posted;
    failed.phase = ReorgExecutionPhaseV12::FailedByCourt;
    let waterfall =
        liquidate_failed_reorg_execution_v12(&cfg, &failed, &w10_eat(4, 0), &cal).unwrap();
    assert_eq!(waterfall.security_paid_fen["c0"], 50);
    assert_eq!(waterfall.security_paid_fen["c1"], 50);
}
#[test]
fn w14_r2_f09_self_substitution_is_rejected() {
    let (mut cfg, _, _) = r12_rescue();
    cfg.securities[0].permitted_substitute = Some("performance".into());
    assert!(import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).is_err());
}
#[test]
fn w14_r2_f10_failed_plan_old_equity_payout() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut cfg = r12_config(&[100, 100], &[0, 0], 300, &[0, 0]);
    cfg.base.old_equity_votes =
        BTreeMap::from([(r11_actor("old-a"), 50), (r11_actor("old-b"), 50)]);
    cfg.base
        .initial
        .actor_cash_fen
        .insert(r11_actor("old-a"), 0);
    cfg.base
        .initial
        .actor_cash_fen
        .insert(r11_actor("old-b"), 0);
    let mut failed = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    failed.phase = ReorgExecutionPhaseV12::FailedByCourt;
    let waterfall =
        liquidate_failed_reorg_execution_v12(&cfg, &failed, &w10_eat(3, 0), &cal).unwrap();
    assert_eq!(waterfall.state.cash.actors[&r11_actor("old-a")], 50);
    assert_eq!(waterfall.state.cash.actors[&r11_actor("old-b")], 50);
    let mut no_equity = cfg.clone();
    no_equity.base.old_equity_votes.clear();
    let failed =
        import_confirmed_reorg_execution_state_v12(&no_equity, &no_equity.base.initial).unwrap();
    let mut failed = failed;
    failed.phase = ReorgExecutionPhaseV12::FailedByCourt;
    assert!(
        liquidate_failed_reorg_execution_v12(&no_equity, &failed, &w10_eat(3, 0), &cal).is_err()
    );
}
#[test]
fn w14_r2_f12_intermediate_installment_delay_requires_classes() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let build = |affected_classes: BTreeSet<ReorgClassV11>| {
        let mut cfg = r12_config(&[100], &[0], 0, &[60]);
        cfg.actors.retain(|actor| actor != &r11_actor("c1"));
        let mut replacement = r12_installment(
            "replacement",
            "c0",
            60,
            4,
            PropertyDomainV11::DebtorEstate("estate".into()),
        );
        replacement.version = "new".into();
        cfg.modifications = vec![ReorgExecutionModificationV12 {
            old_version: "plan".into(),
            new_version: "new".into(),
            applicant: r11_actor("owner"),
            exceptional_ground: true,
            authority_id: "authority".into(),
            meeting_at: w10_eat(3, 0),
            affected_classes,
            installments: vec![replacement],
            equity_lots: vec![],
            equity_value_fen: ExactRatio::integer(0),
        }];
        let initial = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
        let proposed = advance_cb_eb_reorg_execution_state_v12(
            &cfg,
            &initial,
            &r12_node(3, ReorgExecutionPhaseV12::Performing),
            &[
                (
                    r11_actor("owner"),
                    ReorgExecutionActionV12::ProposeModification {
                        version: "new".into(),
                    },
                ),
                (
                    r11_actor("c0"),
                    ReorgExecutionActionV12::Vote {
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: true,
                    },
                ),
            ],
            &cal,
        )
        .unwrap()
        .state;
        (cfg, proposed)
    };
    let (empty_cfg, empty_proposed) = build(BTreeSet::new());
    let mut permit = r12_node(5, ReorgExecutionPhaseV12::ModificationPermitted);
    permit.court = Some(ReorgExecutionCourtEventV12::PermitModification {
        version: "new".into(),
        at: permit.at.clone(),
        authority_id: "permission".into(),
    });
    let empty_applied = advance_cb_eb_reorg_execution_state_v12(
        &empty_cfg,
        &empty_proposed,
        &permit,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::ApplyModification,
        )],
        &cal,
    )
    .unwrap()
    .state;
    let mut reject = r12_node(6, ReorgExecutionPhaseV12::ReplacementVoting);
    reject.court = Some(ReorgExecutionCourtEventV12::ApproveReplacement {
        version: "new".into(),
        at: reject.at.clone(),
        authority_id: "approval".into(),
        protected_floors_satisfied: true,
    });
    assert!(
        advance_cb_eb_reorg_execution_state_v12(&empty_cfg, &empty_applied, &reject, &[], &cal)
            .is_err()
    );
    let (consented_cfg, consented_proposed) = build(BTreeSet::from([ReorgClassV11::Ordinary]));
    let consented_applied = advance_cb_eb_reorg_execution_state_v12(
        &consented_cfg,
        &consented_proposed,
        &permit,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::ApplyModification,
        )],
        &cal,
    )
    .unwrap()
    .state;
    let mut approve = r12_node(8, ReorgExecutionPhaseV12::ReplacementVoting);
    approve.court = Some(ReorgExecutionCourtEventV12::ApproveReplacement {
        version: "new".into(),
        at: approve.at.clone(),
        authority_id: "approval".into(),
        protected_floors_satisfied: true,
    });
    let approved = advance_cb_eb_reorg_execution_state_v12(
        &consented_cfg,
        &consented_applied,
        &approve,
        &[(
            r11_actor("c0"),
            ReorgExecutionActionV12::Vote {
                class: ReorgClassV11::Ordinary,
                attends: true,
                yes: true,
            },
        )],
        &cal,
    )
    .unwrap();
    assert_eq!(approved.state.active_version, "new");
}

#[test]
fn w13_execution_confirmation_and_complete_active_sets() {
    let cfg = r12_config(&[100, 100], &[0, 0], 120, &[60, 60]);
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for phase in [
        ReorgPhaseV11::PreReorganization,
        ReorgPhaseV11::FirstBallot,
        ReorgPhaseV11::SecondBallot,
        ReorgPhaseV11::Execution,
    ] {
        let mut bad = cfg.base.initial.clone();
        bad.phase = phase;
        assert!(import_confirmed_reorg_execution_state_v12(&cfg, &bad).is_err());
    }
    let mut bad = cfg.base.initial.clone();
    bad.last_processed = None;
    assert!(import_confirmed_reorg_execution_state_v12(&cfg, &bad).is_err());
    let mut extra = cfg.clone();
    extra.base.plans[0].distributions.pop();
    assert!(import_confirmed_reorg_execution_state_v12(&extra, &extra.base.initial).is_err());
    let s = import_confirmed_reorg_execution_state_v12(&cfg, &cfg.base.initial).unwrap();
    for mode in 0..5 {
        let mut bad = s.clone();
        match mode {
            0 => bad.installments.clear(),
            1 => {
                bad.installments.push(bad.installments[0].clone());
            }
            2 => bad.installments[0].cash_fen += 1,
            3 => bad.active_version = "invented".into(),
            _ => bad.claims[0].catch_up_basis_fen -= 1,
        };
        let mut n = r12_node(3, ReorgExecutionPhaseV12::Performing);
        n.complete_if_performed = true;
        assert!(advance_cb_eb_reorg_execution_state_v12(&cfg, &bad, &n, &[], &cal).is_err());
        bad.phase = ReorgExecutionPhaseV12::FailedByCourt;
        assert!(liquidate_failed_reorg_execution_v12(&cfg, &bad, &n.at, &cal).is_err());
    }
}
#[test]
fn w13_recourse_substitution_refund_and_completed_plan_barrier() {
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    for (guarantee, estate, expected) in [(100, 100, (100, 50, 50)), (40, 160, (100, 80, 20))] {
        let mut base = r12_config(&[100, 100], &[0, 0], estate, &[0, 0]);
        base.base
            .initial
            .actor_cash_fen
            .insert(r11_actor("g"), guarantee);
        base.actors.push(r11_actor("g"));
        base.securities.push(ReorgExecutionSecurityV12 {
            security_id: "guarantee".into(),
            provider: r11_actor("g"),
            trustee: r11_actor("g"),
            beneficiary_claim_ids: vec!["c0".into()],
            obligation_ids: vec![],
            property_ids: vec![],
            required_cash_fen: guarantee,
            posted_cash_fen: 0,
            paid_cash_fen: 0,
            released_cash_fen: 0,
            perfection_at: w10_eat(3, 0),
            perfected: false,
            judicially_blocked: false,
            survives_failure: true,
            secures_original_claim: true,
            release_consented: false,
            permitted_substitute: None,
        });
        let cfg = ReorgExecutionExtendedConfigV12 {
            base,
            prior_receipts: vec![],
            recourse: vec![ReorgSecurityRecourseTermsV12 {
                security_id: "guarantee".into(),
                claim_id: "c0".into(),
                authority_id: "resolved-art51-20".into(),
            }],
        };
        let s = import_confirmed_reorg_execution_state_extended_v12(&cfg, &cfg.base.base.initial)
            .unwrap();
        let posted = advance_reorg_execution_state_extended_v12(
            &cfg,
            &s,
            &r12_node(3, ReorgExecutionPhaseV12::Performing),
            &[(
                r11_actor("g"),
                ReorgExecutionActionV12::PostSecurity {
                    security_id: "guarantee".into(),
                },
            )],
            &cal,
        )
        .unwrap();
        let failed =
            advance_reorg_execution_state_extended_v12(&cfg, &posted, &r12_failure(4), &[], &cal)
                .unwrap();
        let w = liquidate_failed_reorg_execution_extended_v12(&cfg, &failed, &w10_eat(5, 0), &cal)
            .unwrap();
        let cash = &w.state.execution.cash.actors;
        assert_eq!(
            (
                cash[&r11_actor("c0")],
                cash[&r11_actor("c1")],
                cash[&r11_actor("g")]
            ),
            expected
        );
        assert_eq!(
            (
                w.waterfall.cash_residual_fen,
                w.waterfall.recovery_residual_fen
            ),
            (0, 0)
        );
        let again =
            liquidate_failed_reorg_execution_extended_v12(&cfg, &w.state, &w10_eat(8, 0), &cal)
                .unwrap();
        assert_eq!(again.state.execution.cash.actors, *cash);
        let mut completed = posted.clone();
        completed.execution.phase = ReorgExecutionPhaseV12::Completed;
        assert!(
            liquidate_failed_reorg_execution_extended_v12(&cfg, &completed, &w10_eat(5, 0), &cal)
                .is_err()
        );
    }
}
#[test]
fn w13_mixed_prior_receipts_require_an_exact_source_split() {
    let mut base = r12_config(&[100, 100], &[60, 0], 80, &[0, 0]);
    base.base.initial.claims[0].collateral_asset_ids = vec!["A".into()];
    base.base.initial.asset_realized.insert("A".into());
    base.base.assets.push(ReorgAssetV11 {
        asset_id: "A".into(),
        domain: PropertyDomainV11::DebtorEstate("estate".into()),
        cash_realization_fen: 20,
        disposal_cost_fen: 0,
        beneficiary_claim_ids: vec!["c0".into()],
        resolved_rank_groups: vec![vec!["c0".into()]],
        statutory_exception_authority: None,
    });
    base.assets.push(ReorgExecutionAssetV12 {
        asset_id: "A".into(),
        domain: PropertyDomainV11::DebtorEstate("estate".into()),
        residual_owner: r11_actor("owner"),
        gross_fen: 20,
        costs_fen: 0,
        rank_groups: vec![vec!["c0".into()]],
        realized: true,
        secured_paid_fen: 20,
        residual_transferred_fen: 0,
        remaining_proceeds_fen: 0,
    });
    assert!(import_confirmed_reorg_execution_state_v12(&base, &base.base.initial).is_err());
    let cfg = ReorgExecutionExtendedConfigV12 {
        base,
        prior_receipts: vec![ReorgPriorReceiptSplitV12 {
            claim_id: "c0".into(),
            collateral_fen: 20,
            group_fen: 40,
        }],
        recourse: vec![],
    };
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let s =
        import_confirmed_reorg_execution_state_extended_v12(&cfg, &cfg.base.base.initial).unwrap();
    assert_eq!(
        (
            s.execution.claims[0].catch_up_basis_fen,
            s.execution.claims[0].catch_up_received_fen
        ),
        (80, 40)
    );
    let s =
        advance_reorg_execution_state_extended_v12(&cfg, &s, &r12_failure(3), &[], &cal).unwrap();
    let w = liquidate_failed_reorg_execution_extended_v12(&cfg, &s, &w10_eat(4, 0), &cal).unwrap();
    assert_eq!(
        (
            w.waterfall.estate_paid_fen["c0"],
            w.waterfall.estate_paid_fen["c1"]
        ),
        (13, 67)
    );
}
#[test]
fn w13_submission_deadline_is_version_bound_not_approval_bound() {
    let mut base = r12_config(&[100], &[0], 0, &[60]);
    base.actors.retain(|a| a != &r11_actor("c1"));
    let mut replacement = r12_installment(
        "replacement",
        "c0",
        50,
        8,
        PropertyDomainV11::DebtorEstate("estate".into()),
    );
    replacement.version = "new".into();
    replacement.cure_through = d(7, 10);
    base.modifications = vec![ReorgExecutionModificationV12 {
        old_version: "plan".into(),
        new_version: "new".into(),
        applicant: r11_actor("owner"),
        exceptional_ground: true,
        authority_id: "exceptional".into(),
        meeting_at: w10_eat(4, 0),
        affected_classes: std::collections::BTreeSet::from([ReorgClassV11::Ordinary]),
        installments: vec![replacement],
        equity_lots: vec![],
        equity_value_fen: ExactRatio::integer(0),
    }];
    let cfg = ReorgExecutionExtendedConfigV12 {
        base,
        prior_receipts: vec![],
        recourse: vec![],
    };
    let cal = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut s =
        import_confirmed_reorg_execution_state_extended_v12(&cfg, &cfg.base.base.initial).unwrap();
    s = advance_reorg_execution_state_extended_v12(
        &cfg,
        &s,
        &r12_node(4, ReorgExecutionPhaseV12::ModificationRequested),
        &[
            (
                r11_actor("owner"),
                ReorgExecutionActionV12::ProposeModification {
                    version: "new".into(),
                },
            ),
            (
                r11_actor("c0"),
                ReorgExecutionActionV12::Vote {
                    class: ReorgClassV11::Ordinary,
                    attends: true,
                    yes: true,
                },
            ),
        ],
        &cal,
    )
    .unwrap();
    let mut n = r12_node(5, ReorgExecutionPhaseV12::ModificationPermitted);
    n.court = Some(ReorgExecutionCourtEventV12::PermitModification {
        version: "new".into(),
        at: n.at.clone(),
        authority_id: "permission".into(),
    });
    s = advance_reorg_execution_state_extended_v12(
        &cfg,
        &s,
        &n,
        &[(
            r11_actor("owner"),
            ReorgExecutionActionV12::ApplyModification,
        )],
        &cal,
    )
    .unwrap();
    let mut submitted = w10_eat(4, 0);
    submitted.date = d(7, 4);
    let timely = submit_reorg_replacement_plan_v12(&cfg, &s, "new", &submitted).unwrap();
    assert!(submit_reorg_replacement_plan_v12(&cfg, &timely, "new", &submitted).is_err());
    assert!(submit_reorg_replacement_plan_v12(&cfg, &s, "wrong", &submitted).is_err());
    submitted.date = d(7, 8);
    assert!(submit_reorg_replacement_plan_v12(&cfg, &s, "new", &submitted).is_err());
    n.at = submitted;
    n.phase = ReorgExecutionPhaseV12::ReplacementVoting;
    n.court = Some(ReorgExecutionCourtEventV12::ApproveReplacement {
        version: "new".into(),
        at: n.at.clone(),
        authority_id: "approval".into(),
        protected_floors_satisfied: true,
    });
    let vote = [(
        r11_actor("c0"),
        ReorgExecutionActionV12::Vote {
            class: ReorgClassV11::Ordinary,
            attends: true,
            yes: true,
        },
    )];
    assert!(advance_reorg_execution_state_extended_v12(&cfg, &s, &n, &vote, &cal).is_err());
    let approved =
        advance_reorg_execution_state_extended_v12(&cfg, &timely, &n, &vote, &cal).unwrap();
    assert_eq!(approved.execution.active_version, "new");
}
